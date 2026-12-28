"""Interpolate measured losses and evaluate the allocation regret of proposals."""
from __future__ import annotations

import contextlib
import json
import math
import os
import stat
import subprocess
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence, TYPE_CHECKING

from .contract_checks import strict_json_loads

if TYPE_CHECKING:
    from .quality_prefill_population import RateDomain


class RateSurfaceError(ValueError):
    """The supplied observations cannot define the requested surface."""


__all__ = [
    "SecondMomentRateSurface",
    "ChordRateSurface",
    "RateSurfaceError",
    "second_moment_probe_stats",
    "allocation_regret",
    "leave_one_anchor_out",
    "second_moment_surface_from_probes",
]


PROVENANCE_MEASURED = "measured"
PROVENANCE_INTERPOLATED = "interpolated"


# ---------------------------------------------------------------------------
# Rust core (rust/crates/pq-rate-surface-rs)
# ---------------------------------------------------------------------------
#
# The resolver supplies the required binary when PQ_RATE_SURFACE_RS is unset.
# Each public operation verifies its bytes once. Every failed request raises.

def _rs_open(path: str) -> int:
    """Open ``path`` without following a link in any component, relative to directory descriptors."""
    if path.startswith("//") or os.path.normpath(path) != path:
        raise RuntimeError("PQ_RATE_SURFACE_RS must be a normalized absolute path")
    *directories, name = path.strip("/").split("/")
    walk = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in directories:
            walk, parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=walk), walk
            os.close(parent)
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=walk)
    except OSError as exc:
        raise RuntimeError(f"PQ_RATE_SURFACE_RS cannot be opened without following links: {exc}") from exc
    finally:
        os.close(walk)


def _rs_may_execute(info: os.stat_result) -> bool:
    """Whether this process can execute a file with these mode bits (ACLs are not consulted)."""
    mode = info.st_mode
    if os.geteuid() == 0:
        return bool(mode & 0o111)
    if info.st_uid == os.geteuid():
        return bool(mode & 0o100)
    if info.st_gid == os.getegid() or info.st_gid in os.getgroups():
        return bool(mode & 0o010)
    return bool(mode & 0o001)


def _rs_read() -> bytes:
    """The verified bytes of the engine that :func:`prismaquant.rust_engines.locate_engine` finds.

    The variable must name a normalized absolute path whose components are no links, ending in a regular file this
    process may execute. ``PQ_RATE_SURFACE_RS_SHA256``, when present, must be 64 lowercase hex digits and match
    the bytes, and it is an error without the path. Any defect raises RuntimeError before the caller judges its input.
    """
    from .rust_engines import locate_engine

    path, pin = locate_engine("pq-rate-surface-rs")
    if pin is not None:
        from .digests import is_sha256hex

        if not is_sha256hex(pin):
            raise RuntimeError("PQ_RATE_SURFACE_RS_SHA256 must be 64 lowercase hex digits")
    if not os.path.isabs(path):
        raise RuntimeError("PQ_RATE_SURFACE_RS must be an absolute path")
    fd = _rs_open(path)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not _rs_may_execute(info):
            raise RuntimeError("PQ_RATE_SURFACE_RS is not a regular file that this process can execute")
        blocks, offset = [], 0
        while block := os.pread(fd, 1 << 20, offset):
            blocks.append(block)
            offset += len(block)
    finally:
        os.close(fd)
    data = b"".join(blocks)
    if pin is not None:
        from .digests import bytes_sha256hex

        if bytes_sha256hex(data) != pin:
            raise RuntimeError("PQ_RATE_SURFACE_RS does not match PQ_RATE_SURFACE_RS_SHA256")
    return data


@contextlib.contextmanager
def _rs_engine(data: bytes):
    """Run the verified bytes from a sealed descriptor."""
    from .rust_engines import seal_engine

    fd = seal_engine(data, "pq-rate-surface-rs")
    try:
        yield [f"/proc/self/fd/{fd}"], fd
    finally:
        os.close(fd)


def _rs_call(op: str, build, keys: set, data: bytes) -> dict:
    request = json.dumps({"op": op, **build()}, allow_nan=False).encode()
    with _rs_engine(data) as (argv, fd):
        done = subprocess.run(argv, input=request, capture_output=True, pass_fds=(fd,))
    if done.returncode:
        diagnostic = done.stderr.decode(errors="replace").strip()
        if done.returncode == 2 and diagnostic:
            raise RateSurfaceError(diagnostic)
        raise RuntimeError(f"pq-rate-surface-rs exit {done.returncode}: {diagnostic}")
    try:
        out = strict_json_loads(done.stdout.decode("utf-8"), duplicate=lambda _: ValueError("duplicate key"),
                                constant=lambda name: ValueError(f"{name} is not JSON"))
    except ValueError as exc:  # includes UnicodeDecodeError
        raise RuntimeError("pq-rate-surface-rs reply is not strict JSON") from exc
    if not isinstance(out, dict) or out.keys() != keys:
        raise RuntimeError(f"pq-rate-surface-rs reply is not an object with exactly the keys {sorted(keys)}")
    return out


def _rs_reply(out: dict, key: str, count: int, ok) -> list:
    """``out[key]`` must hold ``count`` values that ``ok(position, value)`` accepts, else the engine misreported."""
    values = out.get(key)
    if not isinstance(values, list) or len(values) != count or not all(ok(i, v) for i, v in enumerate(values)):
        raise RuntimeError(f"pq-rate-surface-rs reply has a malformed {key!r}")
    return values


def _rs_floats(values) -> list[float]:
    values = list(values)
    if any(type(v) is not float for v in values):
        raise TypeError("the Rust core takes float64 values")
    return values


def _rs_is_floats(count: int):
    return lambda _, row: (isinstance(row, list) and len(row) == count
                           and all(type(x) is float and math.isfinite(x) for x in row))


def _rs_is_index(bounds):
    return lambda i, v: type(v) is int and 0 <= v < bounds[i]


def _rs_predict(pairs, data) -> list[dict[int, float]]:
    """``surface.predict(rung)`` for every ``(surface, rungs)`` pair in one call."""
    def query(surface, rungs):
        for rung in rungs:
            _integer_rung(rung)
            if isinstance(surface, ChordRateSurface) and surface.domain is not None and rung not in surface.domain.rates:
                raise RateSurfaceError("rate outside the supplied domain")
            if not surface.anchor_q256[0] <= rung <= surface.anchor_q256[-1]:
                raise RateSurfaceError(f"rung {rung} is outside the measured envelope")
        if type(surface) is SecondMomentRateSurface:
            kind = dict(kind="moment", q=list(surface.anchor_q256), energy=_rs_floats(surface.anchor_weight_energy),
                        cross=_rs_floats(surface.anchor_cross_moment), activation=_rs_floats((surface.activation_energy,))[0],
                        probes=surface.probe_count, angular=[surface._angular(i) for i in range(len(surface.anchor_q256))])
        elif type(surface) is ChordRateSurface and surface.b2_fit is None:
            kind = dict(kind="chord", q=list(surface.anchor_q256), d=_rs_floats(map(float, surface.anchor_dloss)))
        else:
            raise TypeError("unsupported rate surface for Rust prediction")
        return dict(surface=kind, rungs=list(rungs))

    pairs = [(surface, list(rungs)) for surface, rungs in pairs]
    out = _rs_call("predict", lambda: dict(queries=[query(*pair) for pair in pairs]), {"predicted"}, data)
    rows = _rs_reply(out, "predicted", len(pairs), lambda i, row: _rs_is_floats(len(pairs[i][1]))(i, row))
    result = []
    for (surface, rungs), row in zip(pairs, rows, strict=True):
        prices = dict(zip(rungs, row, strict=True))
        if type(surface) is SecondMomentRateSurface and surface.observed_losses is not None:
            prices.update((q, v) for q, v in zip(surface.anchor_q256, surface.observed_losses) if q in prices)
        result.append(prices)
    return result


def _integer_rung(q256: int) -> int:
    if type(q256) is not int:
        raise RateSurfaceError("body_rate_q256 must be an integer")
    return q256


def _anchor_bracket(rates: tuple[int, ...], q256: int) -> tuple[int, int, float]:
    """Return the endpoint indices and the fraction across their interval."""
    _integer_rung(q256)
    if not rates[0] <= q256 <= rates[-1]:
        raise RateSurfaceError(
            f"rung {q256} is outside the measured envelope [{rates[0]}, {rates[-1]}]"
        )
    upper = next(i for i, rate in enumerate(rates) if rate >= q256)
    if rates[upper] == q256:
        return upper, upper, 0.0
    lower = upper - 1
    return lower, upper, (q256 - rates[lower]) / (rates[upper] - rates[lower])


def _log2_chord(low: float, high: float, weight: float) -> float:
    log_low = math.log2(low)
    change = weight * (math.log2(high) - log_low)
    try:
        return 2.0 ** (log_low + change)
    except OverflowError:
        # A finite endpoint's logarithm can round up to 1024.
        return low * 2.0 ** change


@dataclass(frozen=True, slots=True)
class ChordRateSurface:
    """One unit's monotone rate surface, interpolated between measured anchors."""

    unit_name: str
    family: str
    layout: str
    currency: str
    anchor_q256: tuple[int, ...]
    anchor_dloss: tuple[float, ...]
    anchor_stderr: tuple[float, ...]
    activation_contract: str | None = None
    domain: RateDomain | None = field(default=None, kw_only=True)
    b2_fit: object | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        for field_name in ("anchor_q256", "anchor_dloss", "anchor_stderr"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
        if len(self.anchor_q256) < 2:
            raise RateSurfaceError(
                "a rate surface needs at least two measured anchors; one "
                "anchor is a point, not a surface"
            )
        if not (
            len(self.anchor_q256)
            == len(self.anchor_dloss)
            == len(self.anchor_stderr)
        ):
            raise RateSurfaceError("anchor arrays must agree in length")
        if any(type(q) is not int for q in self.anchor_q256):
            raise RateSurfaceError("anchor rates must be integers")
        if any(not math.isfinite(s) or s < 0 for s in self.anchor_stderr):
            raise RateSurfaceError("anchor stderr must be finite and nonnegative")
        for left, right in zip(self.anchor_q256, self.anchor_q256[1:]):
            if left >= right:
                raise RateSurfaceError(
                    "anchor rates must be strictly increasing"
                )
        if self.domain is not None:
            from .quality_prefill_population import RateDomain
            if (not isinstance(self.domain, RateDomain) or self.domain.family != self.family
                    or not set(self.anchor_q256) <= set(self.domain.rates)):
                raise RateSurfaceError("the rate domain must cover every anchor in the same family")
        if self.currency in ("pact_v2_b2", "b2"):
            from .activation_operators import resolve_activation_contract
            from .pact_continuous_surface import fit_b2_decay

            if self.domain is None or self.activation_contract is None:
                raise RateSurfaceError("PACT B2 requires an explicit rate domain and activation contract")
            try:
                resolve_activation_contract(self.family, self.activation_contract)
            except (KeyError, ValueError) as exc:
                raise RateSurfaceError(f"invalid PACT B2 activation contract: {exc}") from exc
            losses = _finite_values(self.anchor_dloss, "PACT B2")
            if min(losses) < 0:
                raise RateSurfaceError("invalid PACT B2 observations")
            object.__setattr__(self, "b2_fit", fit_b2_decay(self.anchor_q256, losses))
            return
        for value in self.anchor_dloss:
            if not math.isfinite(value) or value <= 0.0:
                raise RateSurfaceError(
                    "anchor dloss must be positive and finite; a zero or "
                    "negative loss cannot be interpolated in log space"
                )
        for left, right in zip(self.anchor_dloss, self.anchor_dloss[1:]):
            if right >= left:
                raise RateSurfaceError(
                    "anchor dloss must strictly decrease as rate rises; a "
                    "non-monotone anchor set is a measurement problem, and "
                    "interpolating through it would launder it into a cost"
                )

    @property
    def q256_range(self) -> tuple[int, int]:
        return (self.anchor_q256[0], self.anchor_q256[-1])

    def predict(self, body_rate_q256: int) -> float:
        """Read a measured anchor or predict within its qualified envelope."""
        lower, upper, _ = _anchor_bracket(self.anchor_q256, body_rate_q256)
        if lower == upper:
            return self.anchor_dloss[lower]
        if self.domain is not None and body_rate_q256 not in self.domain.rates:
            raise RateSurfaceError("rate outside the supplied domain")
        if self.b2_fit is not None:
            return self.b2_fit.predict(body_rate_q256)
        return _rs_predict([(self, [body_rate_q256])], _rs_read())[0][body_rate_q256]

    def predict_stderr(self, body_rate_q256: int) -> float | None:
        """Keep measured anchor stderr separate from unmeasured chord uncertainty."""
        lower, upper, _ = _anchor_bracket(self.anchor_q256, body_rate_q256)
        return max(self.anchor_stderr[lower], self.anchor_stderr[upper])

    def provenance(self, body_rate_q256: int) -> str:
        return (
            PROVENANCE_MEASURED
            if body_rate_q256 in self.anchor_q256
            else PROVENANCE_INTERPOLATED
        )


def _finite_values(values: Sequence[float], field: str) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise RateSurfaceError(f"{field} requires a sequence of numbers")
    try:
        row = tuple(values)
        if all(not isinstance(value, bool) and math.isfinite(value) for value in row):
            return tuple(map(float, row))
    except (TypeError, ValueError, OverflowError):
        pass
    raise RateSurfaceError(f"{field} requires finite numbers")


_CAUCHY_SCHWARZ_REL_TOL = 64.0 * sys.float_info.epsilon


@dataclass(frozen=True, slots=True)
class SecondMomentRateSurface:
    """Estimate joint probe loss from weight energy and signed cross moments."""

    unit_name: str
    family: str
    layout: str
    currency: str
    activation_contract: str
    probe_count: int
    activation_energy: float
    anchor_q256: tuple[int, ...]
    anchor_weight_energy: tuple[float, ...]
    anchor_cross_moment: tuple[float, ...]
    anchor_stderr: tuple[float, ...]
    observed_losses: tuple[float, ...] | None = None
    anchor_angular: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for field in ("unit_name", "family", "layout", "currency", "activation_contract"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise RateSurfaceError(f"{field} requires a nonempty name")
        if type(self.probe_count) is not int or self.probe_count < 1:
            raise RateSurfaceError("probe_count must be a positive integer")
        activation, = _finite_values((self.activation_energy,), "activation_energy")
        if activation < 0:
            raise RateSurfaceError("activation_energy must be nonnegative")
        object.__setattr__(self, "activation_energy", activation)
        rates = self.anchor_q256
        if not isinstance(rates, tuple) or len(rates) < 2 or any(type(q) is not int for q in rates):
            raise RateSurfaceError("anchor_q256 requires at least two integer rungs")
        if any(left >= right for left, right in zip(rates, rates[1:])):
            raise RateSurfaceError("anchor rates must be strictly increasing")
        from .activation_operators import BF16_ACTIVATION_CONTRACT, resolve_activation_contract, validate_pact_rate

        try:
            resolve_activation_contract(self.family, self.activation_contract)
            for rate in rates:
                validate_pact_rate(self.family, rate)
        except (KeyError, ValueError) as exc:
            raise RateSurfaceError(f"{self.family}: invalid rate or activation_contract: {exc}") from exc
        if self.activation_contract == BF16_ACTIVATION_CONTRACT and activation > 0.0:
            raise RateSurfaceError("an unquantized route cannot carry positive activation_energy")
        for field in ("anchor_weight_energy", "anchor_cross_moment", "anchor_stderr"):
            values = _finite_values(getattr(self, field), field)
            if len(values) != len(rates):
                raise RateSurfaceError(f"{field} must have one value per anchor")
            object.__setattr__(self, field, values)
        if self.observed_losses is not None:
            direct = _finite_values(self.observed_losses, "observed_losses")
            if len(direct) != len(rates) or min(direct) < 0:
                raise RateSurfaceError("observed_losses must cover each anchor with a nonnegative loss")
            object.__setattr__(self, "observed_losses", direct)
        if self.anchor_angular is not None:
            angular = _finite_values(self.anchor_angular, "anchor_angular")
            if len(angular) != len(rates) or not all(0 <= x <= 2 for x in angular):
                raise RateSurfaceError("anchor_angular requires one signed cosine offset in [0, 2] per rung")
            object.__setattr__(self, "anchor_angular", angular)
        energies = self.anchor_weight_energy
        if energies[-1] <= 0 or any(left <= right for left, right in zip(energies, energies[1:])):
            raise RateSurfaceError("anchor weight energy must be positive and strictly decreasing")
        for energy, cross in zip(energies, self.anchor_cross_moment):
            bound = self._cross_bound(energy)
            if bound == 0.0:
                if cross != 0.0:
                    raise RateSurfaceError("anchor cross moment exceeds the Cauchy-Schwarz bound")
            elif not math.isfinite(bound) or abs(cross) / bound > 1.0 + _CAUCHY_SCHWARZ_REL_TOL:
                raise RateSurfaceError("anchor cross moment exceeds the Cauchy-Schwarz bound")
            # Fail closed at construction if any anchor loss exceeds finite float64.
            self._loss(energy, cross)
        if min(self.anchor_stderr) < 0:
            raise RateSurfaceError("anchor_stderr must be nonnegative")

    @property
    def q256_range(self) -> tuple[int, int]:
        return self.anchor_q256[0], self.anchor_q256[-1]

    @property
    def activation_floor(self) -> float:
        return self.activation_energy / (2 * self.probe_count)

    def _loss(self, energy: float, cross: float) -> float:
        count = self.probe_count
        try:
            loss = math.fsum((self.activation_energy, cross, cross, energy)) / (2 * count)
        except OverflowError:
            try:
                loss = math.fsum((self.activation_floor, cross / count, energy / (2 * count)))
            except OverflowError as exc:
                raise RateSurfaceError("second-moment loss exceeds the finite range") from exc
        if not math.isfinite(loss):
            raise RateSurfaceError("second-moment loss exceeds the finite range")
        return max(0.0, loss)

    @property
    def anchor_dloss(self) -> tuple[float, ...]:
        return self.observed_losses or tuple(self._loss(e, c) for e, c in zip(self.anchor_weight_energy, self.anchor_cross_moment))

    def _cross_bound(self, energy: float) -> float:
        return math.sqrt(self.activation_energy) * math.sqrt(energy)

    def _cosine(self, index: int) -> float:
        if self.activation_energy == 0:
            return 0.0
        bound = self._cross_bound(self.anchor_weight_energy[index])
        return min(1.0, max(-1.0, self.anchor_cross_moment[index] / bound))

    def _angular(self, index: int) -> float:
        return self.anchor_angular[index] if self.anchor_angular is not None else 1.0 + self._cosine(index)

    def predict_components(self, body_rate_q256: int) -> dict[str, float]:
        """Keep measured moments at anchors. Interpolate energy and cosine between them."""
        lo, hi, weight = _anchor_bracket(self.anchor_q256, body_rate_q256)
        energy, cosine = self.anchor_weight_energy[lo], self._cosine(lo)
        if lo == hi:
            cross = self.anchor_cross_moment[lo]
            loss = self.observed_losses[lo] if self.observed_losses is not None else self._loss(energy, cross)
        else:
            energy = _log2_chord(energy, self.anchor_weight_energy[hi], weight)
            cosine = (1.0 - weight) * cosine + weight * self._cosine(hi)
            cross = cosine * self._cross_bound(energy)
            # The signed residual adds to the activation vector. Near cancellation,
            # square the norm difference before adding the nonnegative angular loss.
            activation = self.activation_energy
            norm = math.sqrt(activation)
            delta = math.sqrt(energy) - norm
            if activation and all(abs(self.anchor_weight_energy[i]-activation) < 0.5*activation for i in (lo, hi)):
                logs = [math.log1p((self.anchor_weight_energy[i]-activation)/activation) for i in (lo, hi)]
                delta = norm * math.expm1(0.5*((1-weight)*logs[0] + weight*logs[1]))
            angular = (1-weight)*self._angular(lo) + weight*self._angular(hi)
            loss = delta/(2*self.probe_count)*delta + self._cross_bound(energy)/self.probe_count*angular
            if not math.isfinite(loss):
                raise RateSurfaceError("second-moment loss exceeds the finite range")
        return dict(predicted_dloss=loss, activation_floor=self.activation_floor,
                    weight_term=energy / (2 * self.probe_count), cross_term=cross / self.probe_count,
                    cross_cosine=cosine, weight_energy=energy, cross_moment=cross,
                    activation_energy=self.activation_energy, probe_count=self.probe_count)

    def predict(self, body_rate_q256: int) -> float:
        lo, hi, _ = _anchor_bracket(self.anchor_q256, body_rate_q256)
        if lo == hi:
            return self.anchor_dloss[lo]
        return _rs_predict([(self, [body_rate_q256])], _rs_read())[0][body_rate_q256]

    def predict_stderr(self, body_rate_q256: int) -> float:
        lo, hi, _ = _anchor_bracket(self.anchor_q256, body_rate_q256)
        return max(self.anchor_stderr[lo], self.anchor_stderr[hi])

    def provenance(self, body_rate_q256: int) -> str:
        lo, hi, _ = _anchor_bracket(self.anchor_q256, body_rate_q256)
        return PROVENANCE_MEASURED if lo == hi else PROVENANCE_INTERPOLATED


def _probe_dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    try:
        return math.fsum(a * b for a, b in zip(left, right))
    except (OverflowError, ValueError) as exc:
        raise RateSurfaceError("probe moment exceeds the finite range") from exc


def _probe_stderr(activation: tuple[float, ...], residual: tuple[float, ...]) -> float:
    count = len(activation)
    if count < 2:
        raise RateSurfaceError(
            "deriving anchor stderr from probes requires at least two probes; "
            "refusing to publish zero standard error from a single draw"
        )
    totals = tuple(a + r for a, r in zip(activation, residual))
    scale = max(map(abs, totals))
    if scale == 0:
        return 0.0
    # Scale before squaring. A single quadratic can exceed the range of its mean and SE.
    squares = [(total / scale) ** 2 for total in totals]
    mean = math.fsum(squares) / count
    stderr = math.hypot(*(s - mean for s in squares)) / math.sqrt(count * (count - 1))
    return 0.5 * scale * stderr * scale


def second_moment_probe_stats(
    activation: Sequence[float],
    residual: Sequence[float],
    *,
    divisor: int | None = None,
) -> tuple[float, float, float, float]:
    """Return stable (weight_energy, cross_moment, observed_loss, angular) for aligned signed probes."""
    count = len(activation) if divisor is None else divisor
    if count < 1:
        raise RateSurfaceError("probe divisor must be positive")
    joint = [a + r for a, r in zip(activation, residual, strict=True)]
    scale = max(map(abs, joint))
    loss = 0.0 if not scale else scale * (math.fsum((v / scale) ** 2 for v in joint) / (2 * count)) * scale
    norm = math.hypot(*activation)
    weight_norm = math.hypot(*residual)
    angular = (min(2.0, 0.5 * math.fsum((a / norm + r / weight_norm) ** 2 for a, r in zip(activation, residual)))
               if norm and weight_norm else 1.0)
    return _probe_dot(residual, residual), _probe_dot(activation, residual), loss, angular


def second_moment_surface_from_probes(
    unit_name: str, family: str, layout: str, currency: str, activation_contract: str,
    activation_probes: Sequence[float], weight_residual_probes: Mapping[int, Sequence[float]],
    anchor_stderr: Mapping[int, float] | None = None,
) -> SecondMomentRateSurface:
    """Sum aligned signed probes and estimate the sample standard error of their quadratic loss."""
    activation = _finite_values(activation_probes, "activation_probes")
    if not activation:
        raise RateSurfaceError("at least one activation probe is required")
    if anchor_stderr is None and len(activation) < 2:
        raise RateSurfaceError(
            "deriving anchor stderr from probes requires at least two probes; "
            "supply explicit anchor_stderr or at least two aligned probes"
        )
    if not isinstance(weight_residual_probes, Mapping) or any(type(q) is not int for q in weight_residual_probes):
        raise RateSurfaceError("weight_residual_probes requires integer rung keys")
    rates = tuple(sorted(weight_residual_probes))
    if anchor_stderr is not None and (
        not isinstance(anchor_stderr, Mapping) or any(type(q) is not int for q in anchor_stderr)
        or anchor_stderr.keys() != weight_residual_probes.keys()
    ):
        raise RateSurfaceError("anchor_stderr must name the same integer rungs as the residual probes")
    energies, crosses, errors, losses, angular = [], [], [], [], []
    for q in rates:
        residual = _finite_values(weight_residual_probes[q], f"weight_residual_probes[{q}]")
        if len(residual) != len(activation):
            raise RateSurfaceError(f"rung {q} must have one weight residual per activation probe")
        energy, cross, loss, ang = second_moment_probe_stats(activation, residual)
        losses.append(loss)
        angular.append(ang)
        energies.append(energy)
        crosses.append(cross)
        errors.append(_probe_stderr(activation, residual) if anchor_stderr is None else anchor_stderr[q])
    return SecondMomentRateSurface(unit_name, family, layout, currency, activation_contract,
                                   len(activation), _probe_dot(activation, activation), rates,
                                   tuple(energies), tuple(crosses), tuple(errors), tuple(losses), tuple(angular))


def leave_one_anchor_out(
    surface: ChordRateSurface | SecondMomentRateSurface,
    *, observed_dloss: Mapping[int, float] | None = None,
) -> dict[str, object]:
    """Predict each interior anchor from the remaining anchors.

    Second-moment surfaces report absolute error for every prediction and
    relative errors when both losses are positive. Keep both endpoints to
    avoid extrapolation. Use :func:`allocation_regret` to check the decision.
    Supply validated row losses to score holdouts against the original observations.
    Expanding a small measured loss into second moments can lose it to cancellation.
    """

    if len(surface.anchor_q256) < 3:
        return {
            "interior_anchors": 0,
            "note": "fewer than three anchors: nothing droppable",
        }
    errors: list[dict[str, float]] = []
    measured = surface.anchor_dloss
    for index in range(1, len(surface.anchor_q256) - 1):
        def omit(values):
            return values[:index] + values[index + 1:]

        anchors = dict(anchor_q256=omit(surface.anchor_q256), anchor_stderr=omit(surface.anchor_stderr))
        if isinstance(surface, SecondMomentRateSurface):
            kept = replace(surface, **anchors, anchor_weight_energy=omit(surface.anchor_weight_energy),
                           anchor_cross_moment=omit(surface.anchor_cross_moment),
                           anchor_angular=omit(surface.anchor_angular) if surface.anchor_angular is not None else None,
                           observed_losses=omit(surface.observed_losses) if surface.observed_losses is not None else None)
        else:
            kept = replace(surface, anchor_dloss=omit(measured), **anchors)
        rate = surface.anchor_q256[index]
        truth = measured[index]
        if observed_dloss is not None:
            truth, = _finite_values((observed_dloss.get(rate),), f"observed_dloss[{rate}]")
            if truth < 0 or (truth == 0 and isinstance(surface, ChordRateSurface) and surface.b2_fit is None):
                raise RateSurfaceError(f"invalid observed loss at rung {rate}")
        predicted = kept.predict(rate)
        row = dict(q256=float(rate), true_dloss=truth, predicted_dloss=predicted)
        errors.append(row)
        if isinstance(surface, SecondMomentRateSurface) or surface.b2_fit is not None:
            row["abs_error"] = abs(predicted - truth)
            if truth == 0.0 and predicted == 0.0:
                row["log2_error"] = 0.0
                row["rel_error_pct"] = 0.0
            elif truth == 0.0:
                row["log2_error"] = math.inf
                row["rel_error_pct"] = math.inf
            elif predicted == 0.0:
                row["log2_error"] = -math.inf
                row["rel_error_pct"] = -100.0
            else:
                row["log2_error"] = math.log2(predicted) - math.log2(truth)
                row["rel_error_pct"] = (predicted / truth - 1.0) * 100.0
        else:
            row["log2_error"] = math.log2(predicted / truth)
            row["rel_error_pct"] = (predicted / truth - 1.0) * 100.0
    magnitudes = sorted(abs(row["log2_error"]) for row in errors)
    return {
        "interior_anchors": len(errors),
        "max_abs_log2_error": max(magnitudes),
        "median_abs_log2_error": magnitudes[len(magnitudes) // 2],
        "per_anchor": errors,
    }


_UNSET = object()


def _greedy_allocate(score: Mapping[str, Mapping[int, float]],
                     unit_bytes: Mapping[str, Mapping[int, int]],
                     byte_budget: int, *, _engine=_UNSET) -> dict[str, int]:
    """Greedy marginal allocation: the rule the lambda path uses.

    Factored out of :func:`allocation_regret`.  Exact only for separable
    convex per-unit curves; the regret comparison stays valid because both
    arms run this same rule.
    """
    # A zero-byte upgrade dominates the higher-loss option at that same price.
    # Keep only the best option at each byte price.
    if any(len({unit_bytes[u][q] for q in row}) < len(row) for u, row in score.items()):
        score = {u: {q: row[q] for q in _distinct_prices(row, unit_bytes[u])} for u, row in score.items()}
    engine = _rs_read() if _engine is _UNSET else _engine
    names = sorted(score)
    _check_floor(sum(unit_bytes[n][min(score[n])] for n in names), byte_budget)

    def unit(name):
        rungs = sorted(score[name])
        return dict(rates=rungs, score=_rs_floats(float(score[name][r]) for r in rungs),
                    bytes=[unit_bytes[name][r] for r in rungs])

    out = _rs_call("greedy", lambda: dict(budget=byte_budget, units=[unit(name) for name in names]), {"chosen"}, engine)
    chosen = _rs_reply(out, "chosen", len(names), _rs_is_index([len(score[name]) for name in names]))
    assignment = {name: sorted(score[name])[i] for name, i in zip(names, chosen)}
    if sum(unit_bytes[name][rung] for name, rung in assignment.items()) > byte_budget:
        raise RuntimeError("pq-rate-surface-rs chose an assignment over the byte budget")
    return assignment


def _check_floor(spent, byte_budget):
    if spent > byte_budget:
        raise RateSurfaceError(f"the cheapest assignment already costs {spent} bytes, over the {byte_budget}-byte budget")


def _distinct_prices(row, sizes):
    cheapest = {}
    for q in sorted(row, key=lambda r: (row[r], r)):
        cheapest.setdefault(sizes[q], q)
    return cheapest.values()


def allocation_regret(
    surfaces: Mapping[str, ChordRateSurface | SecondMomentRateSurface],
    truth: Mapping[str, Mapping[int, float]],
    *,
    unit_bytes: Mapping[str, Mapping[int, int]],
    byte_budget: int,
) -> dict[str, object]:
    """The gate: what does interpolating COST the decision, not the estimate?

    Allocates a byte budget across units twice -- once on the interpolated
    surface, once on measured truth -- and reports the true objective of each.
    Both allocations are scored with TRUTH, so the number is the real cost of
    deciding on interpolated values.

    Greedy marginal allocation, which is the same rule the lambda path uses.
    It is exact only for separable CONVEX per-unit curves, and real trellis
    interiors are not reliably convex -- 142 of 196 tensors have native
    fractional rates sagging above their own chord.  The regret number stays
    valid because BOTH arms run the identical allocator, so the comparison
    isolates the interpolation; it is not a claim of optimal allocation.
    """
    engine = _rs_read()  # once per call; a broken PQ_RATE_SURFACE_RS fails here, before any input is judged

    if type(byte_budget) is not int or byte_budget <= 0:
        raise RateSurfaceError("byte_budget must be a positive integer")

    names = list(surfaces)
    if (not names or set(names) != set(truth) or set(names) != set(unit_bytes)
            or len({s.currency for s in surfaces.values()}) != 1
            or any(not row or row.keys() != unit_bytes[u].keys()
                   or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in row.values())
                   for u, row in truth.items())):
        raise RateSurfaceError("regret requires aligned, finite nonnegative truth in one currency")
    predicted_score = {n: {q: s.predict(q) for q in truth[n]} for n, s in surfaces.items()
                       if type(s) is ChordRateSurface and (s.b2_fit is not None)}
    native = [n for n in names if n not in predicted_score]
    if native:
        predicted_score.update(zip(native, _rs_predict([(surfaces[n], truth[n]) for n in native], engine), strict=True))
    on_interpolated = _greedy_allocate(predicted_score, unit_bytes, byte_budget, _engine=engine)
    on_truth = _greedy_allocate(truth, unit_bytes, byte_budget, _engine=engine)
    loss_interpolated = sum(
        truth[unit_name][rate] for unit_name, rate in on_interpolated.items()
    )
    loss_truth = sum(
        truth[unit_name][rate] for unit_name, rate in on_truth.items()
    )
    if loss_truth:
        regret = (loss_interpolated / loss_truth - 1.0) * 100.0
    else:
        regret = math.inf if loss_interpolated > 0 else 0.0
    return {
        "byte_budget": byte_budget,
        "true_loss_deciding_on_interpolated": loss_interpolated,
        "true_loss_deciding_on_truth": loss_truth,
        "regret_pct": regret,
        "assignment_agreement": sum(
            on_interpolated[unit] == on_truth[unit] for unit in on_truth
        )
        / len(on_truth),
        "assignment_interpolated": on_interpolated,
        "assignment_truth": on_truth,
    }
