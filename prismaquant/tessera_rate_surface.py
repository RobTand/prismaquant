"""Continuous trellis rate surface: dense rungs from sparse measured anchors.

This module does not qualify formats for serving. The production transfer
check uses the scalar allocator. The greedy diagnostic is for research.

The problem this closes
-----------------------
``tessera_formats`` addresses 761 integer E2M1 rungs and 1785 E4M3 rungs, and
``tessera_allocator`` can price and rank any of them exactly.  What was
missing is the step between: a rung has no cost until something *encodes* it,
and encoding every rung on every Linear is not affordable.  So the addressable
surface was continuous while the *measured* surface was five points.

``adaptive_trellis_rate_surface`` is the complement of this module, not a
substitute: it proposes **which rung to measure next** by bisecting hull
brackets around a target marginal price.  It never predicts an unmeasured
rung.  This module predicts, so that the allocator sees a dense menu; the two
compose as measure -> interpolate -> allocate -> propose the next anchor where
lambda* actually landed.

What it does NOT assume
-----------------------
No parametric rate law.  A global log-linear fit is wrong on this family and
the ladder shows exactly where: E4M3 wSNR runs 11.04/16.79/22.12/27.35/29.57
dB at rates 2-6, i.e. ~5.4 dB per bit until it saturates against the scalar
E4M3 ceiling, where the last step delivers 2.22.  A straight line through
those anchors overpredicts the top of the range badly. The generic,
unqualified surface uses a monotone log-loss screen.
A canonical surface instead uses the producer's qualified neighbour chord.
For aligned joint probes, the second-moment surface interpolates weight energy
and its cosine with the activation residual. All three surfaces use measured
anchors as their endpoints.
Derived quality remains proposal data and grants no serving qualification.

Gate on the decision, not the residual
--------------------------------------
The one-anchor campaign established this the expensive way: per-superblock
D(R2)->D(R3) transfer has a 0.32 log2 residual (~25% relative D) and yet
costs 0.04-0.23% allocation regret, because noise only misranks blocks that
were near-indifferent anyway.  A residual-style bar would have refused a
near-omniscient decision.  :func:`leave_one_anchor_out` is therefore a
diagnostic and :func:`allocation_regret` is the gate.

Currency
--------
``predicted_dloss`` means whatever objective measured the anchors, and a DP
that mixes objectives is meaningless.  A surface therefore carries a declared
``currency`` string, and :func:`rate_surface_solver_menu` refuses to build a
menu from surfaces that disagree about it.  Note for anyone wiring the
trellis ladder in directly: the ladder's weighted SSE uses a per-input-channel
activation second moment, which is an output-MSE proxy, **not** the AURA
KL-adjoint objective the production DP prices in.  Those are different
currencies and must not be mixed.

Provenance
----------
Every emitted candidate is stamped ``interpolated`` unless its rung exactly
matches a measured anchor, in which case it is stamped ``measured`` and
carries the anchor's own value.  An interpolated rung is a *proposal*: the
render encodes it for real and the held-out KL gate judges it, which is the
house rule (surrogates generate, real KL selects).  Nothing here may be
reported as a measurement.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import stat
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Sequence, TYPE_CHECKING

from tessera.errors import GrammarError
from tessera.manifest import BodyKind

from .contract_checks import strict_json_loads
from .tessera_formats import (
    SUPERBLOCK_WEIGHTS,
    TesseraFamily,
    TesseraFormatError,
    get_tessera_family,
    tessera_serving_route,
    validate_body_rate_q256,
    tessera_served_wire_recipe,
)

if TYPE_CHECKING:
    from tessera.export import WireRecipe
    from .tessera_allocator import TesseraAllocatorCandidate

__all__ = [
    "STACK_TRANSFER_REFERENCE_Q256",
    "SecondMomentRateSurface",
    "StackRateSample",
    "StackTransferLaw",
    "TesseraRateSurface",
    "allocation_regret",
    "densify_rate_surface",
    "fit_stack_transfer_law",
    "leave_one_anchor_out",
    "predict_stack_rates",
    "production_stack_transfer_regret_gate",
    "rate_surface_solver_menu",
    "second_moment_surface_from_probes",
    "selective_encode_plan",
    "stack_transfer_regret_gate",
    "uniform_column_schedule",
]


PROVENANCE_MEASURED = "measured"
PROVENANCE_INTERPOLATED = "interpolated"


# ---------------------------------------------------------------------------
# Rust core (rust/crates/pq-rate-surface-rs)
# ---------------------------------------------------------------------------
#
# ``PQ_RATE_SURFACE_RS`` names the ``pq-rate-surface-rs`` binary. Unset, every function
# below runs its Python reference. Set, the binary computes the same numbers bit for bit
# (differential-tested against this module) and REFUSES, with exit 2 only, whatever the
# reference would raise on or compute from non-finite values; a refusal returns None here and
# the Python reference runs, so it owns every exception. Every other outcome is loud: another
# exit status, an unreadable reply or a reply that does not fit the request raises RuntimeError.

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


def _rs_read() -> bytes | None:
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
def _rs_engine(data: bytes | None):
    """Yield ``(argv, fd)`` for a sealed copy of the verified bytes ``data``, or None when there is no engine."""
    if data is None:
        yield None
        return
    from .rust_engines import seal_engine

    fd = seal_engine(data, "pq-rate-surface-rs")
    try:
        yield [f"/proc/self/fd/{fd}"], fd
    finally:
        os.close(fd)


def _rs_call(op: str, build, keys: set, data: bytes | None) -> dict | None:
    """Run one request on the engine whose verified bytes are ``data`` (None: no engine configured)."""
    with _rs_engine(data) as engine:
        if engine is None:
            return None
        try:
            request = json.dumps({"op": op, **build()}, allow_nan=False).encode()
        except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
            return None  # data the Rust core does not take: the reference decides
        argv, fd = engine
        done = subprocess.run(argv, input=request, capture_output=True, pass_fds=(fd,))
    if done.returncode == 2:
        return None
    if done.returncode:
        raise RuntimeError(f"pq-rate-surface-rs exit {done.returncode}: {done.stderr.decode(errors='replace').strip()}")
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


def _rs_predict(pairs, data) -> list[dict[int, float]] | None:
    """``surface.predict(rung)`` for every ``(surface, rungs)`` pair in one call, or None to run Python."""
    def query(surface, rungs):
        anchors = (surface.anchor_q256, *((surface.anchor_weight_energy, surface.anchor_cross_moment)
                                          if type(surface) is SecondMomentRateSurface else (surface.anchor_dloss,)))
        if any(type(row) is not tuple for row in anchors):
            raise TypeError("list-backed anchors can change while the surface is priced")  # e.g. in a schedule callback
        if type(surface) is SecondMomentRateSurface:
            kind = dict(kind="moment", q=list(surface.anchor_q256), energy=_rs_floats(surface.anchor_weight_energy),
                        cross=_rs_floats(surface.anchor_cross_moment), activation=_rs_floats((surface.activation_energy,))[0],
                        probes=surface.probe_count, angular=[surface._angular(i) for i in range(len(surface.anchor_q256))])
        elif type(surface) is TesseraRateSurface and surface.allowability is None and surface.b2_fit is None:
            kind = dict(kind="chord", q=list(surface.anchor_q256), d=_rs_floats(surface.anchor_dloss))
        else:
            raise TypeError("a canonical or subclassed surface prices itself")
        return dict(surface=kind, rungs=list(rungs))

    pairs = [(surface, list(rungs)) for surface, rungs in pairs]
    out = _rs_call("predict", lambda: dict(queries=[query(*pair) for pair in pairs]), {"predicted"}, data)
    if out is None:
        return None
    rows = _rs_reply(out, "predicted", len(pairs), lambda i, row: _rs_is_floats(len(pairs[i][1]))(i, row))
    result = []
    for (surface, rungs), row in zip(pairs, rows, strict=True):
        prices = dict(zip(rungs, row, strict=True))
        if type(surface) is SecondMomentRateSurface and surface.observed_losses is not None:
            prices.update((q, v) for q, v in zip(surface.anchor_q256, surface.observed_losses) if q in prices)
        result.append(prices)
    return result


def uniform_column_schedule(
    columns: int,
    body_rate_q256: int,
    *,
    family: str | TesseraFamily,
    recipe: "WireRecipe | None" = None,
) -> tuple[int, ...]:
    """Return the flattest legal per-input-column schedule hitting a rate.

    Tessera's own wire (``prismaquant.tessera.v1``) carries one rate code per
    input column, shared across every output row -- ``Manifest`` refuses a
    schedule whose length is not ``geometry.columns``, and Bresenham placement
    plus ``superblock_quota_ok`` is what bounds the variation -- so the
    tensor-wide total lands within one physical body bit of the declared q256.
    (This paragraph cited ``gridbook.trellis.wire.v1`` until 2026-09-02.  That
    wire is the retired predecessor's, priced by ``trellis_footprint``, and it
    is not the authority for anything Tessera writes; the property is the same
    but it is Tessera's manifest that asserts it.)  That is
    what makes a continuous rate surface expressible at all: the achievable
    totals are the integers, so the rate resolution is ``256/columns`` q256
    per step -- 0.25 q256 on a 1024-column Linear.

    This is ``TesseraFamily.column_schedule`` -- ``bresenham_rate_schedule``
    -- asked directly, so the schedule offered is the schedule the encoder
    accepts, by construction rather than by a second implementation of its
    rule.  Flattest-legal is what the grammar returns: the two rates
    bracketing the root, spread deterministically.  There is deliberately no
    per-block floor on coded positions here: the grammar has none (a schedule
    is legal iff every rate is in ``1..cap`` and the quota closes), and the
    ``MIN_TRELLIS_STEPS = 8`` floor this helper used to carry was the retired
    Gridbook wire's ``STATE_MEMORY_BITS``, refused by no Tessera check --
    which is why it punched menu holes at exactly the high-rate rungs the
    allocator most wants (#161).  A rung this width cannot realise is refused
    by the grammar and re-raised in this module's error type, so every caller
    that guards with ``except TesseraFormatError`` keeps working.
    """

    spec = get_tessera_family(family)
    rate = validate_body_rate_q256(spec, body_rate_q256, recipe=recipe)
    if type(columns) is not int or columns <= 0:
        raise TesseraFormatError("columns must be a positive integer")
    if columns % SUPERBLOCK_WEIGHTS:
        raise TesseraFormatError(
            f"columns must be a multiple of {SUPERBLOCK_WEIGHTS}; a short "
            f"final block is legal on the wire but its rate accounting is "
            f"the caller's to declare, not this helper's to guess"
        )
    try:
        return spec.column_schedule(rate, columns, recipe=recipe)
    except GrammarError as exc:
        raise TesseraFormatError(
            f"{spec.name}: rung {rate} is not realisable over {columns} "
            f"columns -- {exc}"
        ) from exc


def _integer_rung(q256: int) -> int:
    if type(q256) is not int:
        raise TesseraFormatError("body_rate_q256 must be an integer")
    return q256


def _anchor_bracket(rates: tuple[int, ...], q256: int) -> tuple[int, int, float]:
    """Return the endpoint indices and the fraction across their interval."""
    _integer_rung(q256)
    if not rates[0] <= q256 <= rates[-1]:
        raise TesseraFormatError(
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
class TesseraRateSurface:
    """One unit's monotone rate surface, interpolated between measured anchors."""

    unit_name: str
    family: str
    layout: str
    currency: str
    anchor_q256: tuple[int, ...]
    anchor_dloss: tuple[float, ...]
    anchor_stderr: tuple[float, ...]
    allowability: object | None = None
    anchor_scopes: Mapping[int, Mapping] | None = None
    activation_contract: str | None = None
    b2_fit: tuple | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if len(self.anchor_q256) < 2:
            raise TesseraFormatError(
                "a rate surface needs at least two measured anchors; one "
                "anchor is a point, not a surface"
            )
        if not (
            len(self.anchor_q256)
            == len(self.anchor_dloss)
            == len(self.anchor_stderr)
        ):
            raise TesseraFormatError("anchor arrays must agree in length")
        if self.allowability is not None:
            from .rung_allowability import _quality_anchor_scope, _require_joint_anchor
            if self.allowability.format != self.family or self.anchor_scopes is None:
                raise TesseraFormatError("canonical quality requires the actual family and qualified anchor scopes")
            for index, rate in enumerate(self.anchor_q256):
                scope = self.anchor_scopes.get(rate)
                unit = _quality_anchor_scope(scope, "surface", self.family)
                if unit != self.unit_name or scope["currency"] != self.currency:
                    raise TesseraFormatError("quality surface differs from its actual unit or currency")
                if scope["format"] != get_tessera_family(self.family).format_name(rate):
                    raise TesseraFormatError("quality surface anchor differs from its actual format and rate")
                _require_joint_anchor(scope, self.anchor_dloss[index])
        if any(type(q) is not int for q in self.anchor_q256):
            raise TesseraFormatError("anchor rates must be integers")
        if any(not math.isfinite(s) or s < 0 for s in self.anchor_stderr):
            raise TesseraFormatError("anchor stderr must be finite and nonnegative")
        for left, right in zip(self.anchor_q256, self.anchor_q256[1:]):
            if left >= right:
                raise TesseraFormatError(
                    "anchor rates must be strictly increasing"
                )
        if self.currency in ("pact_v2_b2", "b2") and self.allowability is None:
            from .activation_operators import resolve_activation_contract
            from .pact_continuous_surface import continuous_domain, fit_b2_decay

            structure = "dense" if self.layout == "tight" else self.layout
            domain = continuous_domain(self.family, structure,
                                       resolve_activation_contract(self.family, self.activation_contract))
            losses = _finite_values(self.anchor_dloss, "PACT B2")
            if min(losses) < 0 or not set(self.anchor_q256) <= set(domain.rates):
                raise TesseraFormatError("invalid PACT B2 observations or rates")
            object.__setattr__(self, "b2_fit", (fit_b2_decay(self.anchor_q256, losses), domain))
            return
        for value in self.anchor_dloss:
            if not math.isfinite(value) or value < 0.0 or (self.allowability is None and value == 0.0):
                raise TesseraFormatError(
                    "anchor dloss must be positive and finite; a zero or "
                    "negative loss cannot be interpolated in log space"
                )
        for left, right in zip(self.anchor_dloss, self.anchor_dloss[1:]):
            if self.allowability is None and right >= left:
                raise TesseraFormatError(
                    "anchor dloss must strictly decrease as rate rises; a "
                    "non-monotone anchor set is a measurement problem, and "
                    "interpolating through it would launder it into a cost"
                )

    @property
    def q256_range(self) -> tuple[int, int]:
        return (self.anchor_q256[0], self.anchor_q256[-1])

    def predict(self, body_rate_q256: int) -> float:
        """Read a measured anchor or predict within its qualified envelope."""
        lower, upper, weight = _anchor_bracket(self.anchor_q256, body_rate_q256)
        if lower == upper:
            return self.anchor_dloss[lower]
        if self.b2_fit is not None:
            model, domain = self.b2_fit
            if body_rate_q256 not in domain.rates:
                raise TesseraFormatError("rate outside PACT B2 proposal grid")
            return model.predict(body_rate_q256)
        if self.allowability is not None:
            return float(self.canonical_price(body_rate_q256)["predicted_dloss"])
        return _log2_chord(self.anchor_dloss[lower], self.anchor_dloss[upper], weight)

    def canonical_price(self, body_rate_q256: int) -> dict | None:
        """Retain a proposal's quantity, original anchors, and anchor diagnostics."""
        if self.allowability is None or body_rate_q256 in self.anchor_q256:
            return None
        if type(body_rate_q256) is not int or not self.q256_range[0] < body_rate_q256 < self.q256_range[1]:
            raise TesseraFormatError("canonical quality rate is outside the measured envelope")
        upper = next(index for index, rate in enumerate(self.anchor_q256) if rate > body_rate_q256)
        lower = upper - 1
        result = self.allowability.chord_quality(body_rate_q256,
            lower_rung=self.anchor_q256[lower], upper_rung=self.anchor_q256[upper],
            lower_value=self.anchor_dloss[lower], upper_value=self.anchor_dloss[upper],
            lower_scope=self.anchor_scopes[self.anchor_q256[lower]],
            upper_scope=self.anchor_scopes[self.anchor_q256[upper]])
        from prismaquant.joint_aura_rows import JOINT_CURRENCY
        from .rung_allowability import CANONICAL_CHORD_SOURCE
        anchors = []
        for index in (lower, upper):
            scope = self.anchor_scopes[self.anchor_q256[index]]
            original = (dict(scope["joint_anchor"]) if self.currency == JOINT_CURRENCY
                        else {"predicted_dloss": self.anchor_dloss[index]})
            original["quality_scope"] = scope
            anchors.append({"format": scope["format"], "row": original})
        return {"predicted_dloss": result["value"], "cost_source": CANONICAL_CHORD_SOURCE,
                "cost_currency": self.currency, "quality_scope": result["provenance"]["quality_scope"],
                "canonical_quality": result, "canonical_anchors": anchors,
                "anchor_diagnostics": {"rungs": [self.anchor_q256[lower], self.anchor_q256[upper]],
                                       "stderr": [self.anchor_stderr[lower], self.anchor_stderr[upper]]}}

    def predict_stderr(self, body_rate_q256: int) -> float | None:
        """Keep measured anchor stderr separate from unmeasured chord uncertainty."""
        low, high = self.q256_range
        if not low <= body_rate_q256 <= high:
            raise TesseraFormatError(f"rung {body_rate_q256} is outside [{low}, {high}]")
        for index, rate in enumerate(self.anchor_q256):
            if rate == body_rate_q256:
                return self.anchor_stderr[index]
        if self.allowability is not None:
            return None
        upper = next(index for index, rate in enumerate(self.anchor_q256) if rate > body_rate_q256)
        return max(self.anchor_stderr[upper - 1], self.anchor_stderr[upper])

    def provenance(self, body_rate_q256: int) -> str:
        return (
            PROVENANCE_MEASURED
            if body_rate_q256 in self.anchor_q256
            else PROVENANCE_INTERPOLATED
        )


def _finite_values(values: Sequence[float], field: str) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TesseraFormatError(f"{field} requires a sequence of numbers")
    try:
        row = tuple(values)
        if all(not isinstance(value, bool) and math.isfinite(value) for value in row):
            return tuple(map(float, row))
    except (TypeError, ValueError, OverflowError):
        pass
    raise TesseraFormatError(f"{field} requires finite numbers")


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
                raise TesseraFormatError(f"{field} requires a nonempty name")
        if type(self.probe_count) is not int or self.probe_count < 1:
            raise TesseraFormatError("probe_count must be a positive integer")
        activation, = _finite_values((self.activation_energy,), "activation_energy")
        if activation < 0:
            raise TesseraFormatError("activation_energy must be nonnegative")
        object.__setattr__(self, "activation_energy", activation)
        rates = self.anchor_q256
        if not isinstance(rates, tuple) or len(rates) < 2 or any(type(q) is not int for q in rates):
            raise TesseraFormatError("anchor_q256 requires at least two integer rungs")
        if any(left >= right for left, right in zip(rates, rates[1:])):
            raise TesseraFormatError("anchor rates must be strictly increasing")
        routes = [tessera_serving_route(self.family, rung=q) for q in rates]
        contracts = {route.contract for route in routes}
        if len(contracts) != 1:
            raise TesseraFormatError(
                f"{self.family}: anchor rungs span multiple activation contracts {sorted(contracts)}"
            )
        from .activation_operators import FAMILY_ACTIVATIONS

        route = routes[0]
        compatible = (route.contract, *FAMILY_ACTIVATIONS.get(self.family, ()))
        if self.activation_contract not in compatible:
            raise TesseraFormatError(
                f"{self.family}: activation_contract {self.activation_contract!r} disagrees "
                f"with route contract {route.contract!r}"
            )
        if route.activation_source_format is None and activation > 0.0:
            raise TesseraFormatError(
                f"{self.family}: unquantized route {route.contract!r} cannot carry "
                f"positive activation_energy ({activation})"
            )
        for field in ("anchor_weight_energy", "anchor_cross_moment", "anchor_stderr"):
            values = _finite_values(getattr(self, field), field)
            if len(values) != len(rates):
                raise TesseraFormatError(f"{field} must have one value per anchor")
            object.__setattr__(self, field, values)
        if self.observed_losses is not None:
            direct = _finite_values(self.observed_losses, "observed_losses")
            if len(direct) != len(rates) or min(direct) < 0:
                raise TesseraFormatError("observed_losses must cover each anchor with a nonnegative loss")
            object.__setattr__(self, "observed_losses", direct)
        if self.anchor_angular is not None:
            angular = _finite_values(self.anchor_angular, "anchor_angular")
            if len(angular) != len(rates) or not all(0 <= x <= 2 for x in angular):
                raise TesseraFormatError("anchor_angular requires one signed cosine offset in [0, 2] per rung")
            object.__setattr__(self, "anchor_angular", angular)
        energies = self.anchor_weight_energy
        if energies[-1] <= 0 or any(left <= right for left, right in zip(energies, energies[1:])):
            raise TesseraFormatError("anchor weight energy must be positive and strictly decreasing")
        for energy, cross in zip(energies, self.anchor_cross_moment):
            bound = self._cross_bound(energy)
            if bound == 0.0:
                if cross != 0.0:
                    raise TesseraFormatError("anchor cross moment exceeds the Cauchy-Schwarz bound")
            elif not math.isfinite(bound) or abs(cross) / bound > 1.0 + _CAUCHY_SCHWARZ_REL_TOL:
                raise TesseraFormatError("anchor cross moment exceeds the Cauchy-Schwarz bound")
            # Fail closed at construction if any anchor loss exceeds finite float64.
            self._loss(energy, cross)
        if min(self.anchor_stderr) < 0:
            raise TesseraFormatError("anchor_stderr must be nonnegative")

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
                raise TesseraFormatError("second-moment loss exceeds the finite range") from exc
        if not math.isfinite(loss):
            raise TesseraFormatError("second-moment loss exceeds the finite range")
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
                raise TesseraFormatError("second-moment loss exceeds the finite range")
        return dict(predicted_dloss=loss, activation_floor=self.activation_floor,
                    weight_term=energy / (2 * self.probe_count), cross_term=cross / self.probe_count,
                    cross_cosine=cosine, weight_energy=energy, cross_moment=cross,
                    activation_energy=self.activation_energy, probe_count=self.probe_count)

    def predict(self, body_rate_q256: int) -> float:
        return self.predict_components(body_rate_q256)["predicted_dloss"]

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
        raise TesseraFormatError("probe moment exceeds the finite range") from exc


def _probe_stderr(activation: tuple[float, ...], residual: tuple[float, ...]) -> float:
    count = len(activation)
    if count < 2:
        raise TesseraFormatError(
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
        raise TesseraFormatError("probe divisor must be positive")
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
        raise TesseraFormatError("at least one activation probe is required")
    if anchor_stderr is None and len(activation) < 2:
        raise TesseraFormatError(
            "deriving anchor stderr from probes requires at least two probes; "
            "supply explicit anchor_stderr or at least two aligned probes"
        )
    if not isinstance(weight_residual_probes, Mapping) or any(type(q) is not int for q in weight_residual_probes):
        raise TesseraFormatError("weight_residual_probes requires integer rung keys")
    rates = tuple(sorted(weight_residual_probes))
    if anchor_stderr is not None and (
        not isinstance(anchor_stderr, Mapping) or any(type(q) is not int for q in anchor_stderr)
        or anchor_stderr.keys() != weight_residual_probes.keys()
    ):
        raise TesseraFormatError("anchor_stderr must name the same integer rungs as the residual probes")
    energies, crosses, errors, losses, angular = [], [], [], [], []
    for q in rates:
        residual = _finite_values(weight_residual_probes[q], f"weight_residual_probes[{q}]")
        if len(residual) != len(activation):
            raise TesseraFormatError(f"rung {q} must have one weight residual per activation probe")
        energy, cross, loss, ang = second_moment_probe_stats(activation, residual)
        losses.append(loss)
        angular.append(ang)
        energies.append(energy)
        crosses.append(cross)
        errors.append(_probe_stderr(activation, residual) if anchor_stderr is None else anchor_stderr[q])
    return SecondMomentRateSurface(unit_name, family, layout, currency, activation_contract,
                                   len(activation), _probe_dot(activation, activation), rates,
                                   tuple(energies), tuple(crosses), tuple(errors), tuple(losses), tuple(angular))


def densify_rate_surface(
    surface: TesseraRateSurface | SecondMomentRateSurface,
    shape: Sequence[int],
    *,
    q256_values: Sequence[int],
    alphabets: Mapping[int, Sequence[int]] | None = None,
    schedule_for: "callable | None" = None,
    target_profile: str | None = "research",
    qname: str | None = None,
    packed_expert: bool | None = None,
    sidecar_header_bytes: int = 0,
    allowability_scope: Mapping | None = None,
    tensor_parallel: int = 1,
    measured_wires: Mapping[int, str] | None = None,
) -> tuple[TesseraAllocatorCandidate, ...]:
    """Price a dense set of rungs from one interpolated surface.

    Each rung gets a real schedule and therefore an exact byte footprint --
    the rate is interpolated, the *bytes* never are.  ``schedule_for`` may
    override the flattest-legal default for callers holding per-column
    importance; it receives ``(columns, body_rate_q256)`` and must return a
    schedule the wire accepts.
    """
    engine = _rs_read()  # once per call; a broken PQ_RATE_SURFACE_RS fails here, before any input is judged

    dims = tuple(shape)
    if len(dims) != 2:
        raise TesseraFormatError("shape must be two dimensions")
    requested = map(_integer_rung, q256_values)
    if isinstance(surface, SecondMomentRateSurface):
        allowability = canonical_price = None
    else:
        allowability, canonical_price = surface.allowability, surface.canonical_price
        if allowability is not None and surface.anchor_scopes:
            if any(tuple(scope["shape"]) != dims for scope in surface.anchor_scopes.values()):
                raise TesseraFormatError("quality surface differs from the actual source shape")
    if measured_wires is not None and not measured_wires.keys() <= set(surface.anchor_q256):
        raise TesseraFormatError("rendered wire identity requires a measured anchor")
    columns = dims[1]
    from .tessera_allocator import build_tessera_allocator_candidate

    built: list[TesseraAllocatorCandidate] = []
    rungs = sorted(set(requested))
    priced = engine is not None and _rs_predict([(surface, rungs)], engine)
    for rate in rungs:
        structure = (allowability_scope or {}).get("kernel_kind")
        if isinstance(surface, TesseraRateSurface) and surface.b2_fit is not None:
            structure = structure or ("dense" if surface.layout == "tight" else surface.layout)
        wire = tessera_served_wire_recipe(surface.family, rate, structure=structure,
                                         refuse_unattested=False)
        if allowability is not None:
            actual = allowability.scope_for_unit(f"{surface.family}_R{rate}",
                unit=surface.unit_name, shape=dims, structure=structure,
                m=(allowability_scope or {}).get("m"), tensor_parallel=tensor_parallel,
                routing=(allowability_scope or {}).get("routing"))
            for axis in ("rows", "columns"):
                if (allowability_scope or {}).get(axis) not in (None, actual.get(axis)):
                    raise TesseraFormatError(f"quality surface {axis} differs from the actual unit shape")
            actual = {**actual, **(allowability_scope or {})}
            if actual.get("recipe") != wire.to_config() or not allowability.allows(rate, scope=actual):
                continue
        schedule = (
            schedule_for(columns, rate)
            if schedule_for is not None
            else uniform_column_schedule(
                columns, rate, family=surface.family, recipe=wire,
            )
        )
        if wire.body is BodyKind.WINDOW:
            alphabet_payload = alphabets
        else:
            used = set(schedule)
            missing = used - set(alphabets or {})
            if missing:
                raise TesseraFormatError(
                    f"rung {rate} needs alphabets for rates {sorted(missing)}; "
                    f"got {sorted(alphabets or {})}")
            alphabet_payload = {key: alphabets[key] for key in sorted(used)}
        canonical = canonical_price(rate) if canonical_price is not None else None
        built.append(
            build_tessera_allocator_candidate(
                surface.unit_name,
                dims,
                family=surface.family,
                body_rate_q256=rate,
                layout=surface.layout,
                schedule=schedule,
                alphabets=alphabet_payload,
                recipe=wire,
                predicted_dloss=((priced[0][rate] if priced else surface.predict(rate)) if canonical is None
                                 else canonical["predicted_dloss"]),
                predicted_dloss_stderr=surface.predict_stderr(rate),
                quality_provenance=canonical, cost_currency=surface.currency,
                wire_sha256=(measured_wires or {}).get(rate),
                target_profile=target_profile,
                qname=qname,
                packed_expert=packed_expert,
                sidecar_header_bytes=sidecar_header_bytes,
                variant_label=surface.provenance(rate),
            )
        )
    return tuple(built)


def rate_surface_solver_menu(
    densified: Mapping[str, Sequence[TesseraAllocatorCandidate]],
    *,
    currencies: Mapping[str, str],
    fail_on_denied: bool = False,
) -> dict[str, list]:
    """Hand a dense multi-unit surface to the unchanged global allocation DP.

    Refuses a menu whose units disagree about currency: a DP that ranks an
    AURA-priced unit against an output-MSE-priced one is not solving any
    stated objective.
    """

    declared = set(currencies.values())
    if len(declared) != 1:
        raise TesseraFormatError(
            f"rate surface menu mixes objectives {sorted(declared)}; one DP "
            f"prices in one currency"
        )
    missing = set(densified) - set(currencies)
    if missing:
        raise TesseraFormatError(
            f"units {sorted(missing)} have no declared currency"
        )
    from .tessera_allocator import tessera_solver_candidate_menu

    flat: list[TesseraAllocatorCandidate] = []
    for unit_name in sorted(densified):
        for record in densified[unit_name]:
            if record.unit_name != unit_name or record.cost_currency != currencies[unit_name]:
                raise TesseraFormatError("surface unit or measured currency differs from the requested solver menu")
            flat.append(record)
    return tessera_solver_candidate_menu(flat, fail_on_denied=fail_on_denied)


def leave_one_anchor_out(
    surface: TesseraRateSurface | SecondMomentRateSurface,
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
            if truth < 0 or (truth == 0 and isinstance(surface, TesseraRateSurface) and surface.b2_fit is None):
                raise TesseraFormatError(f"invalid observed loss at rung {rate}")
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

    Factored out of :func:`allocation_regret` so the stack regret gate runs
    the identical allocator rather than a second implementation of it.  Exact
    only for separable convex per-unit curves; the regret comparison stays
    valid because both arms run this same rule.
    """
    # A zero-byte upgrade dominates the higher-loss option at that same price.
    # Normalize the inputs before either engine sees them.
    if any(len({unit_bytes[u][q] for q in row}) < len(row) for u, row in score.items()):
        score = {u: {q: row[q] for q in _distinct_prices(row, unit_bytes[u])} for u, row in score.items()}
    # A caller that already read and verified the engine passes its bytes (or None) so the file is read once per call.
    engine = _rs_read() if _engine is _UNSET else _engine
    if engine is not None:
        names = sorted(score)

        def unit(name):
            rungs = sorted(score[name])
            return dict(rates=rungs, score=_rs_floats(score[name][r] for r in rungs),
                        bytes=[unit_bytes[name][r] for r in rungs])

        out = _rs_call("greedy", lambda: dict(budget=byte_budget, units=[unit(name) for name in names]), {"chosen"}, engine)
        if out is not None:
            chosen = _rs_reply(out, "chosen", len(names), _rs_is_index([len(score[name]) for name in names]))
            assignment = {name: sorted(score[name])[i] for name, i in zip(names, chosen)}
            if sum(unit_bytes[name][rung] for name, rung in assignment.items()) > byte_budget:
                raise RuntimeError("pq-rate-surface-rs chose an assignment over the byte budget")
            return assignment
    return _greedy_allocate_reference(score, unit_bytes, byte_budget)


def _distinct_prices(row, sizes):
    cheapest = {}
    for q in sorted(row, key=lambda r: (row[r], r)):
        cheapest.setdefault(sizes[q], q)
    return cheapest.values()


def _greedy_allocate_reference(score, unit_bytes, byte_budget):
    chosen: dict[str, int] = {}
    for unit_name in sorted(score):
        rates = sorted(score[unit_name])
        chosen[unit_name] = rates[0]
    spent = sum(
        unit_bytes[unit_name][rate] for unit_name, rate in chosen.items()
    )
    if spent > byte_budget:
        raise TesseraFormatError(
            f"the cheapest assignment already costs {spent} bytes, over "
            f"the {byte_budget}-byte budget"
        )
    while True:
        best_unit = None
        best_rate = None
        best_gain = 0.0
        for unit_name, rate in chosen.items():
            rates = sorted(score[unit_name])
            position = rates.index(rate)
            for candidate in rates[position + 1:]:
                delta_bytes = (
                    unit_bytes[unit_name][candidate]
                    - unit_bytes[unit_name][rate]
                )
                if delta_bytes <= 0 or spent + delta_bytes > byte_budget:
                    continue
                delta_loss = (
                    score[unit_name][rate] - score[unit_name][candidate]
                )
                gain = delta_loss / delta_bytes
                if gain > best_gain:
                    best_gain = gain
                    best_unit = unit_name
                    best_rate = candidate
        if best_unit is None:
            return chosen
        spent += (
            unit_bytes[best_unit][best_rate]
            - unit_bytes[best_unit][chosen[best_unit]]
        )
        chosen[best_unit] = best_rate


def allocation_regret(
    surfaces: Mapping[str, TesseraRateSurface | SecondMomentRateSurface],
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
        raise TesseraFormatError("byte_budget must be a positive integer")

    names = list(surfaces)
    if (not names or set(names) != set(truth) or set(names) != set(unit_bytes)
            or len({s.currency for s in surfaces.values()}) != 1
            or any(not row or row.keys() != unit_bytes[u].keys()
                   or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in row.values())
                   for u, row in truth.items())):
        raise TesseraFormatError("regret requires aligned, finite nonnegative truth in one currency")
    priced = engine is not None and _rs_predict([(surfaces[n], truth[n]) for n in names], engine)
    predicted_score = {
        unit_name: priced[i] if priced else {
            rate: surfaces[unit_name].predict(rate)
            for rate in truth[unit_name]
        }
        for i, unit_name in enumerate(names)
    }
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


# ---------------------------------------------------------------------------
# The stack transfer law
# ---------------------------------------------------------------------------
#
# Everything above this line prices ONE unit from ITS OWN anchors: a dense
# Linear measured at three rungs, interpolated between them.  A packed routed
# MoE stack is a different shape of problem and needs a different instrument.
#
# Why a second instrument. The original stack-uniform study treated a routed
# stack as one rate decision covering every expert in the layer; the runtime
# contract at that time did not license per-expert rates. Current per-unit
# allocation has its own capability gate. A census pays 3 x E x R encodes to
# resolve the stack. The offline regret study
# ``docs/results/glm_tessera_probe_reduction_regret_2026-09-10.md`` measured
# what happens if a stack is instead measured as a CENSUS at one reference
# rung plus a small expert SAMPLE at the others, with the missing rungs
# predicted per expert by
#
#     log2 mse_{e,p}(r) = a_{p,r} + b_{p,r} * log2 mse_{e,p}(reference)
#
# where ``b`` is pooled over the OTHER stacks (their per-stack spread is sd
# 0.02-0.03 over 28 stacks, so pooling costs nothing) and ``a`` is fitted per
# (stack, projection) from that stack's own sampled experts.  At a 3% sample
# this reproduced the omniscient allocation to 0.004% mean / 0.000% p90
# regret at the campaign's byte target and cut routed anchor-encode time by
# 66% before the selective encode of the winners (~45% net).
#
# ``TesseraRateSurface`` is NOT this and must not be asked to be: it
# interpolates one unit's own measured anchors and refuses to extrapolate.
# Dense units keep three anchors and keep that surface (report section 4).
#
# What this is not.  These are MODEL PREDICTIONS -- not measurements, and not
# sampling estimates.  The distinction has teeth here: a Horvitz-Thompson
# ``dloss_stderr`` describes the variance of a DESIGN over repeated draws and
# is meaningful only for a row whose value came from a draw.  A transfer-law
# row's value came from a regression, so it carries a model error under its
# own name and never an ``estimator`` or a ``dloss_stderr``
# (RobTand/prismaquant#495 part 3).

#: The rung a stack is censused at, and therefore the regressor every
#: prediction is made from.  Named rather than spelled at the call sites,
#: because the law is defined relative to whichever rung was censused.
STACK_TRANSFER_REFERENCE_Q256 = 960


def _check_positive_mse(stack, row, projections, where) -> None:
    for projection in projections:
        value = row.get(projection)
        if value is None:
            raise TesseraFormatError(
                f"{stack}: {where} is missing projection {projection!r}")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise TesseraFormatError(
                f"{stack}: {where} projection {projection!r} is {value!r}; the "
                "law is fitted in log2 space and a non-positive mse has no log")


@dataclass(frozen=True, slots=True)
class StackRateSample:
    """One packed stack's evidence: a census at one rung, a sample at others.

    ``reference_mse`` is expert -> projection -> ``output_mse`` at
    ``reference_q256`` over EVERY expert in the stack (the census tier).
    ``sampled_mse`` is q256 -> expert -> projection -> ``output_mse`` over the
    drawn experts only (the transfer-law tier).

    ``weights`` is the weight applied to EACH projection's mse, i.e. the
    production ``h_trace_per_expert[e] / roles`` that
    ``tessera_campaign._stack_member_weight`` applies, so that
    ``sum_e weights[e] * sum_p mse_{e,p}`` reproduces exactly the total
    ``_horvitz_thompson_stack`` estimates on the same evidence.  ``None`` means
    uniform 1.0, which is the study's ``uniform`` weighting and the only
    honest convention when no Fisher probe exists.
    """

    stack: str
    projections: tuple[str, ...]
    experts: tuple[int, ...]
    reference_q256: int
    reference_mse: "Mapping[int, Mapping[str, float]]"
    sampled_experts: tuple[int, ...]
    sampled_mse: "Mapping[int, Mapping[int, Mapping[str, float]]]"
    weights: "Mapping[int, float] | None" = None
    currency: str = ""

    def __post_init__(self) -> None:
        if not self.projections:
            raise TesseraFormatError(f"{self.stack}: a stack sample needs projections")
        if len(set(self.projections)) != len(self.projections):
            raise TesseraFormatError(f"{self.stack}: duplicate projection name")
        if not self.experts:
            raise TesseraFormatError(f"{self.stack}: a stack sample needs experts")
        if len(set(self.experts)) != len(self.experts):
            raise TesseraFormatError(f"{self.stack}: duplicate expert id")
        if not self.sampled_experts:
            raise TesseraFormatError(
                f"{self.stack}: no sampled experts; the per-stack intercept is "
                "fitted on the sample and cannot be fitted on nothing")
        if not set(self.sampled_experts) <= set(self.experts):
            raise TesseraFormatError(
                f"{self.stack}: sampled experts are not a subset of the frame")
        for expert in self.experts:
            row = self.reference_mse.get(expert)
            if not isinstance(row, Mapping):
                raise TesseraFormatError(
                    f"{self.stack}: expert {expert} has no reference row; the "
                    f"reference rung {self.reference_q256} must be a census, "
                    "because every expert's prediction is made from its own "
                    "measured reference value")
            _check_positive_mse(self.stack, row, self.projections,
                                f"reference {self.reference_q256}")
        if not self.sampled_mse:
            raise TesseraFormatError(f"{self.stack}: no sampled rungs to fit")
        for rate, by_expert in self.sampled_mse.items():
            if int(rate) == int(self.reference_q256):
                raise TesseraFormatError(
                    f"{self.stack}: rung {rate} is the reference; a rung cannot "
                    "be both the regressor and the prediction")
            for expert in self.sampled_experts:
                row = by_expert.get(expert)
                if not isinstance(row, Mapping):
                    raise TesseraFormatError(
                        f"{self.stack}: sampled expert {expert} has no row at "
                        f"rung {rate}; a rung measured on only some of the "
                        "drawn experts cannot fit this stack's intercept")
                _check_positive_mse(self.stack, row, self.projections,
                                    f"rung {rate}")

    @property
    def target_q256(self) -> tuple[int, ...]:
        return tuple(sorted(int(rate) for rate in self.sampled_mse))

    def weight(self, expert: int) -> float:
        return 1.0 if self.weights is None else float(self.weights[expert])

    def reference_total(self) -> float:
        """The weighted total at the censused rung -- the one measured total.

        Only the reference rung covers every expert, so this is the only total
        this record can state without a model.
        """
        return math.fsum(
            self.weight(e) * math.fsum(
                float(self.reference_mse[e][p]) for p in self.projections)
            for e in self.experts)


@dataclass(frozen=True, slots=True)
class StackTransferLaw:
    """Pooled per-projection slopes, and what their residuals were.

    ``slope[rate][projection]`` is the OLS slope of ``log2 mse(rate)`` on
    ``log2 mse(reference)`` over the pooled experts of every stack other than
    ``held_out`` -- ONE pooled centring, exactly as the study fitted it, not a
    fixed-effects fit.  ``residual_sd_log2`` is that fit's residual standard
    deviation in log2 units: the per-expert pointwise MODEL error, and not a
    sampling error of any design.
    """

    reference_q256: int
    target_q256: tuple[int, ...]
    projections: tuple[str, ...]
    slope: "Mapping[int, Mapping[str, float]]"
    residual_sd_log2: "Mapping[int, Mapping[str, float]]"
    pooled_rows: "Mapping[int, int]"
    pooled_stacks: tuple[str, ...]
    held_out: str | None
    currency: str = ""

    def as_dict(self) -> dict:
        """The JSON-portable form a cost row carries."""
        return {
            "reference_q256": int(self.reference_q256),
            "target_q256": [int(r) for r in self.target_q256],
            "projections": list(self.projections),
            "slope": {str(r): {p: float(v) for p, v in sorted(row.items())}
                      for r, row in sorted(self.slope.items())},
            "residual_sd_log2": {
                str(r): {p: float(v) for p, v in sorted(row.items())}
                for r, row in sorted(self.residual_sd_log2.items())},
            "pooled_rows": {str(r): int(n)
                            for r, n in sorted(self.pooled_rows.items())},
            "pooled_stacks": list(self.pooled_stacks),
            "held_out": self.held_out,
            "currency": self.currency,
        }


def _stack_rate_samples(stacks_measured) -> "dict[str, StackRateSample]":
    if isinstance(stacks_measured, Mapping):
        items = list(stacks_measured.values())
    else:
        items = list(stacks_measured)
    samples: dict[str, StackRateSample] = {}
    for sample in items:
        if not isinstance(sample, StackRateSample):
            raise TesseraFormatError(
                "fit_stack_transfer_law takes StackRateSample records; "
                f"got {type(sample).__name__}")
        if sample.stack in samples:
            raise TesseraFormatError(f"{sample.stack}: duplicate stack record")
        samples[sample.stack] = sample
    if not samples:
        raise TesseraFormatError("no stack records to fit a transfer law on")
    return samples


def fit_stack_transfer_law(
    stacks_measured: "Mapping[str, StackRateSample] | Sequence[StackRateSample]",
    hold_out: str | None = None,
) -> StackTransferLaw:
    """Pool per-projection slopes over every stack except ``hold_out``.

    The fit is the study's, reproduced rather than reinvented: for each target
    rung and projection, concatenate the sampled experts of all the OTHER
    stacks, centre ``log2 mse(reference)`` and ``log2 mse(rate)`` on one pooled
    mean each, and take ``sum(xc*yc) / sum(xc*xc)``.  The pooled centring is
    what leaves the intercept a per-stack quantity: the slope carries the
    cross-expert shape, the intercept carries each stack's own level.

    ``hold_out`` names the stack this law will be used to predict, which is
    what keeps a prediction out of its own fit.  The study fitted every
    reported number leave-one-stack-out and found the per-layer slope spread
    (sd 0.02-0.03 over 28 stacks) small enough that the hold-out costs nothing.

    Known sensitivity, stated rather than hidden.  ONE pooled centring is the
    study's estimator and is reproduced here because the regret it measured is
    this estimator's; but it is unbiased for ``b`` only when the pooled stacks'
    per-stack intercepts are uncorrelated with their per-stack MEAN reference
    level.  A population whose deeper layers sit both higher on the reference
    axis and higher in intercept would tilt the pooled slope toward the
    BETWEEN-stack relation, which is a different quantity from the
    within-stack one the prediction uses.  A within-stack (fixed-effects)
    centring would remove that, and would also change the estimator that was
    validated, so it is not done here.  What the study offers against the risk
    is evidence rather than an argument: the 28 per-layer slopes agree to sd
    0.02-0.03, which a strong between-stack tilt would not survive.  Any
    residual tilt inflates ``residual_sd_log2``, so the reported model error
    errs conservatively.
    """
    samples = _stack_rate_samples(stacks_measured)
    pooled = [s for name, s in samples.items() if name != hold_out]
    if not pooled:
        raise TesseraFormatError(
            "a pooled slope needs at least one stack other than the held-out "
            "one; a law fitted on the stack it predicts is not a hold-out")
    references = {int(s.reference_q256) for s in pooled}
    if len(references) != 1:
        raise TesseraFormatError(
            f"the pooled stacks disagree about the reference rung "
            f"({sorted(references)}); a slope regressed on two different "
            "regressors is not one slope")
    reference_q256 = references.pop()
    projections = pooled[0].projections
    for sample in pooled:
        if sample.projections != projections:
            raise TesseraFormatError(
                f"{sample.stack}: projections {sample.projections} differ from "
                f"{projections}; a per-projection slope needs one projection set")
    currencies = {s.currency for s in pooled}
    if len(currencies) != 1:
        raise TesseraFormatError(
            f"the pooled stacks disagree about the currency "
            f"({sorted(currencies)}); a law fitted across objectives prices "
            "nothing")
    targets = sorted(set.intersection(*(set(s.target_q256) for s in pooled)))
    if not targets:
        raise TesseraFormatError(
            "the pooled stacks share no target rung; there is nothing to fit")

    slope: dict[int, dict[str, float]] = {}
    residual: dict[int, dict[str, float]] = {}
    rows: dict[int, int] = {}
    for rate in targets:
        slope[rate], residual[rate] = {}, {}
        for projection in projections:
            xs: list[float] = []
            ys: list[float] = []
            for sample in pooled:
                for expert in sample.sampled_experts:
                    xs.append(math.log2(float(
                        sample.reference_mse[expert][projection])))
                    ys.append(math.log2(float(
                        sample.sampled_mse[rate][expert][projection])))
            count = len(xs)
            if count < 3:
                raise TesseraFormatError(
                    f"rung {rate} projection {projection!r}: {count} pooled "
                    "row(s); a slope and a residual spread need at least three")
            x_mean = math.fsum(xs) / count
            y_mean = math.fsum(ys) / count
            sxx = math.fsum((x - x_mean) ** 2 for x in xs)
            if sxx <= 0.0:
                raise TesseraFormatError(
                    f"rung {rate} projection {projection!r}: the reference "
                    "values have no spread, so no slope is identified")
            sxy = math.fsum((x - x_mean) * (y - y_mean)
                            for x, y in zip(xs, ys))
            b = sxy / sxx
            slope[rate][projection] = float(b)
            sse = math.fsum(((y - y_mean) - b * (x - x_mean)) ** 2
                            for x, y in zip(xs, ys))
            # n - 2: this fit estimated a slope and a pooled intercept.
            residual[rate][projection] = float(math.sqrt(sse / (count - 2)))
            rows[rate] = count
    return StackTransferLaw(
        reference_q256=reference_q256,
        target_q256=tuple(targets),
        projections=tuple(projections),
        slope={r: dict(v) for r, v in slope.items()},
        residual_sd_log2={r: dict(v) for r, v in residual.items()},
        pooled_rows=dict(rows),
        pooled_stacks=tuple(sorted(s.stack for s in pooled)),
        held_out=hold_out,
        currency=currencies.pop(),
    )


def predict_stack_rates(
    stack: StackRateSample,
    law: StackTransferLaw,
) -> dict:
    """The stack's total at each target rung, and what the model error is.

    Per target rung and projection the intercept is
    ``mean_{e in sample} (log2 mse_e(rate) - b * log2 mse_e(reference))``;
    every expert in the frame is then predicted from its OWN measured
    reference value, and the weighted per-expert predictions are summed.

    The error field, and why it is what it is
    -----------------------------------------
    Two errors ride on this prediction and they behave differently under the
    sum over E experts:

    * the per-expert residual, sd ``residual_sd_log2``.  It is idiosyncratic,
      so over a few hundred experts it largely averages away in the total.
    * the intercept error, sd ``residual_sd_log2 / sqrt(n)`` on ``n`` sampled
      experts.  It is COMMON to every expert in the stack -- one number shifts
      the whole predicted curve -- so it does not average away at all, and it
      is what the error on the stack TOTAL actually is.

    ``model_error`` therefore reports the common-mode term as
    ``stack_total_sd_log2`` (a root-sum-square over projections, each weighted
    by its share of the predicted total, because the projections' intercepts
    are fitted independently) and reports the pointwise per-expert term beside
    it under its own name, so neither can be read as the other.  Both are
    MODEL errors, in log2 units.  Neither is a sampling standard error and
    neither may be written to ``dloss_stderr``.

    No smearing correction.  ``sum_e 2^lhat`` underestimates ``E[sum_e mse]``
    by roughly ``exp((sigma ln2)^2 / 2)`` under lognormal residuals, and that
    factor is deliberately NOT applied: the regret the study measured is the
    regret of this uncorrected estimator, and a correction fitted on the same
    ``n`` points would move the number that was validated.  Its size is
    reported as ``smearing_factor_not_applied`` so a reader can see it.
    """
    return _predict_stack_rates(stack, law)


def _predict_stack_rates(stack, law, projection_losses=None):
    if int(stack.reference_q256) != int(law.reference_q256):
        raise TesseraFormatError(
            f"{stack.stack}: censused at {stack.reference_q256}, the law "
            f"regresses on {law.reference_q256}")
    if stack.projections != law.projections:
        raise TesseraFormatError(
            f"{stack.stack}: projections {stack.projections} are not the law's "
            f"{law.projections}")
    if stack.currency != law.currency:
        raise TesseraFormatError(
            f"{stack.stack}: currency {stack.currency!r} is not the law's "
            f"{law.currency!r}")
    if law.held_out is not None and law.held_out != stack.stack:
        raise TesseraFormatError(
            f"{stack.stack}: this law held out {law.held_out!r}; predicting one "
            "stack from a law fitted with a different hold-out mixes designs")
    if law.held_out is None and stack.stack in law.pooled_stacks:
        raise TesseraFormatError(
            f"{stack.stack}: the law pooled this stack's own experts; fit it "
            "with hold_out=<this stack> before predicting it")
    targets = [r for r in stack.target_q256 if r in law.target_q256]
    if not targets:
        raise TesseraFormatError(
            f"{stack.stack}: the law fits {list(law.target_q256)} and this "
            f"stack samples {list(stack.target_q256)}; no rung is predictable")

    sampled = list(stack.sampled_experts)
    n = len(sampled)
    predicted: dict[int, float] = {}
    per_expert: dict[int, dict[int, float]] = {}
    intercepts: dict[int, dict[str, float]] = {}
    errors: dict[int, dict] = {}
    for rate in targets:
        intercept: dict[str, float] = {}
        share: dict[str, float] = {}
        predictions: dict[int, dict[str, float]] = {e: {} for e in stack.experts}
        for projection in stack.projections:
            b = float(law.slope[rate][projection])
            value = math.fsum(
                math.log2(float(stack.sampled_mse[rate][e][projection]))
                - b * math.log2(float(stack.reference_mse[e][projection]))
                for e in sampled) / n
            intercept[projection] = float(value)
            for expert in stack.experts:
                predictions[expert][projection] = 2.0 ** (
                    value + b * math.log2(
                        float(stack.reference_mse[expert][projection])))
            share[projection] = math.fsum(
                stack.weight(e) * predictions[e][projection]
                for e in stack.experts)
        if projection_losses is not None:
            projection_losses[rate] = predictions
        total = math.fsum(share[p] for p in stack.projections)
        if not math.isfinite(total) or total <= 0.0:
            raise TesseraFormatError(
                f"{stack.stack}: predicted total {total!r} at rung {rate} is "
                "not a positive finite cost")
        predicted[rate] = float(total)
        per_expert[rate] = {
            int(e): float(math.fsum(predictions[e][p] for p in stack.projections))
            for e in stack.experts}
        intercepts[rate] = intercept
        pointwise = {p: float(law.residual_sd_log2[rate][p])
                     for p in stack.projections}
        common = math.sqrt(math.fsum(
            ((share[p] / total) * (pointwise[p] / math.sqrt(n))) ** 2
            for p in stack.projections))
        worst = max(pointwise.values())
        errors[rate] = {
            # The stack TOTAL's own error: the common-mode intercept term.
            "stack_total_sd_log2": float(common),
            # The per-expert pointwise model error, named so it cannot be read
            # as the line above.
            "per_expert_residual_sd_log2": dict(sorted(pointwise.items())),
            "intercept_sample_size": int(n),
            "smearing_factor_not_applied": float(
                math.exp((worst * math.log(2.0)) ** 2 / 2.0)),
            "kind": "transfer_law_model_error_log2",
            "is_sampling_error": False,
        }
    return {
        "stack": stack.stack,
        "reference_q256": int(stack.reference_q256),
        "predicted": predicted,
        "predicted_per_expert": per_expert,
        "intercept": intercepts,
        "slope": {rate: dict(law.slope[rate]) for rate in targets},
        "sample_experts": [int(e) for e in sampled],
        "intercept_sample_size": int(n),
        "model_error": errors,
        "currency": stack.currency,
    }


def _percentile(sorted_values: Sequence[float], percent: float) -> float:
    """Linear-interpolation percentile of an already sorted sample."""
    if not sorted_values:
        raise TesseraFormatError("no draws to take a percentile of")
    rank = (len(sorted_values) - 1) * percent / 100.0
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def stack_transfer_regret_gate(
    records: Mapping[str, StackRateSample],
    *,
    unit_bytes: Mapping[str, Mapping[int, int]],
    byte_budget: int,
    draws: int = 64,
    seed: int = 0,
    max_regret_pct: float = 0.1,
    budget_sensitivity: Sequence[float] = (0.5, 0.75, 1.0, 1.25),
) -> dict:
    """Greedy research diagnostic for the campaign's own data (PQ #495.5).

    For each stack a hold-out law is fitted over every OTHER stack and the
    base prediction made from this stack's own sample.  Each draw then
    resamples that stack's intercept experts WITH replacement, refits the
    intercept on the draw, and predicts every expert from its own measured
    reference value; the resampled totals are that draw's truth.  Both arms
    -- deciding on the base prediction, deciding on the draw's truth -- run
    the identical greedy allocator at the run's byte budget and both are
    scored on truth, so each draw's ``regret_pct`` is the cost of deciding on
    predicted values under intercept noise the campaign actually measured.

    The gate is p90 over ``draws`` (at least 50, per the study) against
    ``max_regret_pct``. The verdict is global, not per-stack. The offline
    reduced-schedule planner requests the full declared band for all stacks
    when this verdict fails; this helper emits no fallback work itself.
    ``sensitivity`` replays the same draws at scaled budgets and is REPORTED,
    never gated on.

    This is a decision instrument, not a measurement: it emits no price, and
    nothing here encodes, allocates, or serves.  No KL or served-quality claim
    rides on it.
    """
    engine = _rs_read()  # once per call; a broken PQ_RATE_SURFACE_RS fails here, before any input is judged
    samples = _stack_rate_samples(records)
    if len(samples) < 2:
        raise TesseraFormatError(
            "the regret gate needs at least two stack records: a pooled slope "
            "fitted on the stack it predicts is not a hold-out")
    factors = _validate_transfer_gate(byte_budget, draws, max_regret_pct, budget_sensitivity)
    reference, targets = _shared_transfer_rates(samples)
    menus = {name: tuple(sorted((reference, *targets))) for name in samples}
    for name, menu in menus.items():
        costs = unit_bytes.get(name) if isinstance(unit_bytes, Mapping) else None
        missing = [rate for rate in menu
                   if not isinstance(costs, Mapping) or costs.get(rate) is None]
        if missing:
            raise TesseraFormatError(
                f"{name}: no byte cost for rung(s) {missing}; regret at a byte "
                "budget is meaningless without the bytes")

    fitted = _rs_transfer_gate(samples, unit_bytes, draws, seed, reference, targets, byte_budget, factors, menus, engine)
    if fitted is None:
        base_predicted, truths = _transfer_score_draws(samples, draws, seed)
        draw_scores = list(truths)

        def regrets_at(budget: int) -> list[float]:
            values = []
            for truth in draw_scores:
                on_predicted = _greedy_allocate(base_predicted, unit_bytes, budget, _engine=engine)
                on_truth = _greedy_allocate(truth, unit_bytes, budget, _engine=engine)
                loss_predicted = math.fsum(
                    truth[unit][rate] for unit, rate in on_predicted.items())
                loss_truth = math.fsum(
                    truth[unit][rate] for unit, rate in on_truth.items())
                values.append((loss_predicted / loss_truth - 1.0) * 100.0)
            return sorted(values)

        ordered = regrets_at(byte_budget)
        cheapest = sum(min(unit_bytes[name][rate] for rate in menus[name])
                       for name in samples)
        sensitivity = {}
        for factor in factors:
            budgeted = max(1, int(byte_budget * factor))
            sensitivity[str(factor)] = (_regret_point(budgeted, regrets_at(budgeted)) if budgeted >= cheapest
                                        else {"byte_budget": budgeted, "feasible": False})
        assign = lambda: _greedy_allocate(base_predicted, unit_bytes, byte_budget, _engine=engine)
    else:
        ordered, sensitivity, assignment = fitted
        assign = lambda: assignment
    p90 = _percentile(ordered, 90.0)
    return {
        "schema": "prismaquant.stack_transfer_regret_gate.v1",
        "stacks": sorted(samples),
        "reference_q256": reference,
        "target_q256": targets,
        "currency": samples[sorted(samples)[0]].currency,
        "draws": draws,
        "seed": seed,
        "byte_budget": byte_budget,
        "max_regret_pct": float(max_regret_pct),
        "regrets_pct": ordered,
        "p50_regret_pct": _percentile(ordered, 50.0),
        "p90_regret_pct": p90,
        "max_regret_pct_observed": ordered[-1],
        "passes": bool(p90 <= max_regret_pct),
        "predicted_assignment": assign(),
        "sensitivity": sensitivity,
    }


def _regret_point(budget: int, curve: list[float]) -> dict:
    return {
        "byte_budget": budget,
        "feasible": True,
        "p50_regret_pct": _percentile(curve, 50.0),
        "p90_regret_pct": _percentile(curve, 90.0),
        "max_regret_pct": curve[-1],
    }


def _rs_payload(samples, targets, draws, seed, exact=False):
    """Stacks and resamples that every Rust transfer call takes, in sorted-name order.

    Raises TypeError (the reference decides) for a sample the Rust core would not treat as the reference
    does: a subclass may override ``reference_total``/``weight``, and stacks that disagree on projections,
    currency or target rungs make the reference predict rungs outside the shared menu. ``exact`` also demands
    plain ``int``/``float`` reference values: the production gate multiplies them without ``float()``, so a numeric
    string passes construction and fails there with a TypeError that only the reference may raise.
    """
    import random

    names = sorted(samples)
    first = samples[names[0]]
    if any(type(s) is not StackRateSample or s.projections != first.projections or s.currency != first.currency
           or s.target_q256 != tuple(targets) or type(s.reference_q256) is not int for s in samples.values()):
        raise TypeError("not a uniform population of plain StackRateSample records")
    rng = random.Random(seed)
    # choices() over positions consumes the same stream as choices() over the experts themselves.
    resamples = [[rng.choices(range(n), k=n) for n in (len(samples[name].sampled_experts) for name in names)]
                 for _ in range(draws)]
    if exact and any(type(v) not in (int, float) for s in samples.values() for row in s.reference_mse.values()
                     for v in row.values()):
        raise TypeError("reference values must be plain numbers")
    stacks = []
    for name in names:
        s = samples[name]
        place = {expert: index for index, expert in enumerate(s.experts)}
        stacks.append(dict(
            reference=[_rs_floats(float(s.reference_mse[e][p]) for p in s.projections) for e in s.experts],
            weights=_rs_floats(s.weight(e) for e in s.experts),
            sampled=[place[e] for e in s.sampled_experts],
            rows=[[_rs_floats(float(s.sampled_mse[r][e][p]) for p in s.projections) for e in s.sampled_experts]
                  for r in targets]))
    return names, stacks, resamples


def _rs_transfer(samples, unit_bytes, draws, seed, reference, targets, budgets, data):
    """Fit, resample and score the transfer gate in Rust: (sorted regret curve per budget, assignment)."""
    menu = sorted((reference, *targets))

    def build():
        names, stacks, resamples = _rs_payload(samples, targets, draws, seed)
        for name, stack in zip(names, stacks):
            stack["bytes"] = [unit_bytes[name][r] for r in menu]
            if len(set(stack["bytes"])) != len(menu):
                raise TypeError("equal byte prices require per-draw dominance checks")
        return dict(reference_q256=reference, targets=list(targets), menu=menu, budgets=budgets,
                    stacks=stacks, draws=resamples)

    out = _rs_call("transfer_regret", build, {"regrets", "predicted_assignment"}, data)
    if out is None:
        return None
    names = sorted(samples)
    curves = _rs_reply(out, "regrets", len(budgets), _rs_is_floats(draws))
    chosen = _rs_reply(out, "predicted_assignment", len(names), _rs_is_index([len(menu)] * len(names)))
    assignment = {name: menu[i] for name, i in zip(names, chosen)}
    if sum(unit_bytes[name][rung] for name, rung in assignment.items()) > budgets[0]:
        raise RuntimeError("pq-rate-surface-rs chose an assignment over the byte budget")
    return [sorted(curve) for curve in curves], assignment


def _rs_transfer_gate(samples, unit_bytes, draws, seed, reference, targets, byte_budget, factors, menus, data):
    """``stack_transfer_regret_gate`` curves and assignment from Rust, or None to run the reference."""
    if data is None:
        return None
    try:
        cheapest = sum(min(unit_bytes[name][rate] for rate in menus[name]) for name in samples)
        scaled = [(str(factor), max(1, int(byte_budget * factor))) for factor in factors]
    except (TypeError, ValueError, OverflowError):
        return None  # the reference raises, and in its own order: the primary budget is checked first
    out = _rs_transfer(samples, unit_bytes, draws, seed, reference, targets,
                       [byte_budget, *(b for _, b in scaled if b >= cheapest)], data)
    if out is None:
        return None
    (ordered, *curves), assignment = out
    curves = iter(curves)
    return ordered, {label: (_regret_point(budgeted, next(curves)) if budgeted >= cheapest
                             else {"byte_budget": budgeted, "feasible": False})
                     for label, budgeted in scaled}, assignment


def _rs_scores(samples, draws, seed, population, changed, reference, targets, data):
    """Per-unit, per-format score tables for the base evidence and each draw, as ``score_table`` builds them."""
    def build():
        names, stacks, resamples = _rs_payload(samples, targets, draws, seed, exact=True)
        stack_at = {name: i for i, name in enumerate(names)}
        expert_at = {name: {e: i for i, e in enumerate(s.experts)} for name, s in samples.items()}
        column_at = {name: {p: i for i, p in enumerate(s.projections)} for name, s in samples.items()}
        wanted = list(targets)
        units = [dict(rungs=[None if rate == reference else wanted.index(rate) for rate in menu.values()],
                      cells=[(stack_at[stack], expert_at[stack][expert], column_at[stack][projection])
                             for stack, expert, projection in population[unit]])
                 for unit, menu in changed.items()]
        return dict(target_count=len(targets), stacks=stacks, draws=resamples, units=units)

    out = _rs_call("transfer_scores", build, {"base", "draws"}, data)
    if out is None:
        return None
    widths = [len(menu) for menu in changed.values()]
    table_ok = lambda _, table: (isinstance(table, list) and len(table) == len(widths)
                                 and all(_rs_is_floats(w)(0, row) for w, row in zip(widths, table)))
    base, = _rs_reply(dict(base=[out.get("base")]), "base", 1, table_ok)
    tables = _rs_reply(out, "draws", draws, table_ok)
    named = lambda table: {unit: dict(zip(menu, row)) for (unit, menu), row in zip(changed.items(), table)}
    return named(base), [named(t) for t in tables]


def _validate_transfer_gate(byte_budget, draws, max_regret_pct, budget_sensitivity):
    if type(draws) is not int or draws < 50:
        raise TesseraFormatError(
            f"draws must be an integer of at least 50 (the study's floor), "
            f"got {draws!r}")
    if type(byte_budget) is not int or byte_budget <= 0:
        raise TesseraFormatError("byte_budget must be a positive integer")
    if not math.isfinite(max_regret_pct) or max_regret_pct < 0.0:
        raise TesseraFormatError("max_regret_pct must be a finite nonnegative number")
    factors = tuple(budget_sensitivity)
    if not factors or any(not math.isfinite(f) or f <= 0.0 for f in factors):
        raise TesseraFormatError("budget_sensitivity must be nonempty positive factors")
    return factors


def _shared_transfer_rates(samples):
    references = {int(sample.reference_q256) for sample in samples.values()}
    if len(references) != 1:
        raise TesseraFormatError(
            f"the stacks disagree about the reference rung ({sorted(references)})")
    targets = sorted(set.intersection(*(set(s.target_q256) for s in samples.values())))
    if not targets:
        raise TesseraFormatError("the stacks share no predictable target rung")
    return references.pop(), targets


def _transfer_score_draws(samples, draws, seed, *, per_projection=False):
    import random

    names = sorted(samples)
    laws = {name: fit_stack_transfer_law(samples, hold_out=name) for name in names}

    def scores(sample):
        law = laws[sample.stack]
        if per_projection:
            cells = {}
            _predict_stack_rates(sample, law, cells)
            return {sample.reference_q256: sample.reference_mse, **cells}
        return {sample.reference_q256: sample.reference_total(),
                **predict_stack_rates(sample, law)['predicted']}

    def truths():
        rng = random.Random(seed)
        for _ in range(draws):
            yield {name: scores(replace(samples[name], sampled_experts=tuple(rng.choices(
                samples[name].sampled_experts, k=len(samples[name].sampled_experts)))))
                for name in names}

    return {name: scores(samples[name]) for name in names}, truths()


def production_stack_transfer_regret_gate(
    records: Mapping[str, StackRateSample], *,
    problem,
    population: Mapping[str, Sequence[tuple[str, int, str]]],
    format_rates: Mapping[str, int],
    byte_budget: int, draws: int = 64, seed: int = 0, max_regret_pct: float = 0.1,
    budget_sensitivity: Sequence[float] = (0.5, 0.75, 1.0, 1.25),
) -> dict:
    """Check transfer regret with the production scalar solver.

    Map each transfer unit to its (stack, expert, projection) cells. Map each
    changed format to its evidence rung. Other units and formats keep their
    declared costs. Supply a ProductionScalarProblem for the common byte
    scope and legal menus. Global fallback can save less than selective fallback.
    """
    engine = _rs_read()  # once per call; a broken PQ_RATE_SURFACE_RS fails here, before any input is judged
    from .digests import canonical_json_sha256

    factors = _validate_transfer_gate(byte_budget, draws, max_regret_pct, budget_sensitivity)
    samples = dict(sorted(_stack_rate_samples(records).items())) if records else {}
    population = {name: tuple(sorted(map(tuple, cells))) for name, cells in sorted(population.items())}
    cells = [cell for unit in population.values() for cell in unit]
    if (not cells or len(set(cells)) != len(cells) or any(not unit for unit in population.values())
            or population.keys() - problem.legal_formats.keys()):
        raise TesseraFormatError('Map each transfer cell once to an admitted unit.')
    eligible = {name for name, _, _ in cells}
    if any(s.currency != problem.currency for s in samples.values()):
        raise TesseraFormatError('Use one loss currency for the allocation and evidence.')
    if any(expert not in samples[name].experts or projection not in samples[name].projections
           for name, expert, projection in cells if name in samples):
        raise TesseraFormatError('Map only cells in the declared evidence census.')
    changed = {n: {fmt: rate for fmt, rate in format_rates.items() if fmt in problem.legal_formats[n]}
               for n in population}
    if any(not menu for menu in changed.values()):
        raise TesseraFormatError('Map at least one admitted format per transfer unit.')

    scope = dict(byte_budget=byte_budget, **problem.budget_scope())
    result = dict(
        schema='prismaquant.production_stack_transfer_regret_gate.v1',
        solver_contract=problem.solver_contract, global_optimality_claimed=False,
        stacks=sorted(eligible), currency=problem.currency,
        byte_budget=byte_budget, budget_scope=scope, draws=draws, seed=seed,
        max_regret_pct=float(max_regret_pct),
        evidence_sha256=canonical_json_sha256(
            dict(samples={n: asdict(s) for n, s in samples.items()}, population=population,
                 format_rates=format_rates, problem=problem.evidence_inputs()), where='transfer evidence'),
        budget_sha256=canonical_json_sha256(scope, where='transfer budget'),
        status='insufficient_evidence', passes=False, sensitivity={},
    )
    if len(samples) < 2 or eligible - samples.keys():
        return result
    try:
        reference, targets = _shared_transfer_rates(samples)
        if any(rate not in (reference, *targets) for menu in changed.values() for rate in menu.values()):
            return result
        tables = _rs_scores(samples, draws, seed, population, changed, reference, targets, engine) if engine is not None else None
        base, truths = tables or _transfer_score_draws(samples, draws, seed, per_projection=True)
    except TesseraFormatError as exc:
        return dict(result, evidence_reason=str(exc))

    result.update(reference_q256=reference, target_q256=targets)

    def score_table(evidence):
        if tables:
            return evidence  # Rust summed the cells already
        return {n: {fmt: math.fsum(
                    samples[stack].weight(expert) * evidence[stack][rate][expert][projection]
                    for stack, expert, projection in population[n])
                    for fmt, rate in menu.items()}
                for n, menu in changed.items()}

    sensitivity_caps = {str(f): max(1, int(byte_budget * f)) for f in factors}
    solve_base, loss_base = problem.prepare(score_table(base))
    selections = {cap: solve_base(cap) for cap in sorted({byte_budget, *sensitivity_caps.values()})}
    regrets = {cap: [] for cap, selection in selections.items() if selection is not None}
    for truth in truths:
        if not regrets:
            break
        solve_truth, loss_truth = problem.prepare(score_table(truth))
        for cap in tuple(regrets):
            best = solve_truth(cap)
            if best is None:
                del regrets[cap]
                continue
            predicted = loss_truth(selections[cap].assignment)
            selected_on_truth = loss_truth(best.assignment)
            if selected_on_truth > 0.0:
                regrets[cap].append(max(0.0, (predicted / selected_on_truth - 1.0) * 100.0))
            else:
                regrets[cap].append(math.inf if predicted > 0.0 else 0.0)
    for values in regrets.values():
        values.sort()
    for label, cap in sensitivity_caps.items():
        point = dict(byte_budget=cap, feasible=cap in regrets)
        if cap in regrets:
            values = regrets[cap]
            point.update(p50_regret_pct=_percentile(values, 50), p90_regret_pct=_percentile(values, 90),
                         max_regret_pct=values[-1])
        result['sensitivity'][label] = point
    if byte_budget in regrets:
        selected = selections[byte_budget]
        ordered = regrets[byte_budget]
        p90 = _percentile(ordered, 90)
        passes = p90 <= max_regret_pct
        result.update(status='pass' if passes else 'regret_failure', passes=passes,
                      predicted_assignment=selected.assignment, predicted_bytes=selected.exact_bytes,
                      predicted_loss=loss_base(selected.assignment), regrets_pct=ordered,
                      p50_regret_pct=_percentile(ordered, 50), p90_regret_pct=p90,
                      max_regret_pct_observed=ordered[-1])
    else:
        result['status'] = 'infeasible'
    if result['passes']:
        missing = []
        for unit, fmt in selected.assignment.items():
            rate = changed.get(unit, {}).get(fmt)
            if rate is None:
                continue
            for stack, expert, projection in population[unit]:
                sample = samples[stack]
                measured = sample.reference_mse if rate == reference else sample.sampled_mse[rate]
                if projection not in measured.get(expert, {}):
                    missing.append((stack, expert, projection, rate))
        result['winner_completion'] = [
            dict(stack=stack, expert=expert, projection=projection, rate_q256=rate)
            for stack, expert, projection, rate in sorted(missing)
        ]
    else:
        result['fallback'] = dict(mode='full_missing_band', scope='global', rows=[
            dict(stack=name, expert=expert, rate_q256=rate)
            for name in sorted(eligible) for expert in sorted(samples[name].experts)
            for rate in samples[name].target_q256 if expert not in samples[name].sampled_mse[rate]
        ])
    return result


def selective_encode_plan(
    winners: Mapping[str, int],
    *,
    stack_experts: Mapping[str, Sequence[int]],
    measured_cells: Sequence[tuple[str, int, int]],
) -> dict:
    """The selective encode of the allocated winners, as data (PQ #495.4).

    After the scalar allocation picks one rate per stack, every stack whose
    winner is not already encoded on every expert needs its remaining experts
    encoded at that one rate before joint AURA runs
    (``load_measured_anchor_input`` admits exact measured wires only).  This
    function emits those missing ``(stack, expert, rate)`` cells; the driver
    encodes them on the existing anchor path and the repair loop re-solves on
    truth-where-known.  A winner the census already covers emits nothing: a
    reference-rate winner needs no pass by construction, not by special case.
    """
    if not isinstance(winners, Mapping) or not winners:
        raise TesseraFormatError("winners must name at least one stack rate")
    if not isinstance(stack_experts, Mapping):
        raise TesseraFormatError("stack_experts must map each stack to its experts")
    measured = set()
    for cell in measured_cells:
        if (not isinstance(cell, (tuple, list)) or len(cell) != 3
                or not isinstance(cell[0], str)
                or type(cell[1]) is not int or type(cell[2]) is not int):
            raise TesseraFormatError(
                f"measured cell {cell!r} is not a (stack, expert, rate) triple")
        measured.add((cell[0], cell[1], cell[2]))
    rows: list[dict[str, Any]] = []
    covered = 0
    for stack in sorted(winners):
        rate = winners[stack]
        if type(rate) is not int:
            raise TesseraFormatError(f"{stack}: winner rate {rate!r} is not an integer")
        experts = stack_experts.get(stack)
        if experts is None:
            raise TesseraFormatError(
                f"{stack}: no expert frame; a winner without a frame encodes nothing")
        unique = sorted(set(experts))
        if any(type(expert) is not int for expert in unique) or len(unique) != len(
                list(experts)):
            raise TesseraFormatError(f"{stack}: the expert frame is not unique integers")
        for expert in unique:
            if (stack, expert, rate) in measured:
                covered += 1
            else:
                rows.append({"stack": stack, "expert": expert,
                             "rate_q256": rate, "reason": "winner_not_encoded"})
    return {
        "schema": "prismaquant.stack_selective_encode_plan.v1",
        "winners": {stack: winners[stack] for stack in sorted(winners)},
        "rows": rows,
        "missing_cell_count": len(rows),
        "already_measured_cell_count": covered,
    }
