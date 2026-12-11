"""Stage 3 proposals in PACT B2 units (one half of dz.T F dz)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from math import exp, expm1, fsum, isfinite, log

import numpy as np
from scipy.optimize import brentq, isotonic_regression

from .activation_operators import (
    FAMILY_ACTIVATIONS, candidate_activation, candidate_format, resolve_activation_contract, weight_format,
)
from .digests import bytes_sha256hex, chunks_sha256hex


@dataclass(frozen=True)
class PACTDomain:
    """Published PACT continuous rate grid for one format family."""

    family: str
    rates: tuple[int, ...]
    transition_rates: tuple[int, ...] = ()


def pact_rate_domain(entry, structure, activation_contract, *, projection=None) -> PACTDomain:
    """Return every Tier 2 proposal rung the published rule and native layout permit."""
    from inspect import signature
    from tessera.errors import GrammarError
    from tessera.expert_classes import validate_gate_up_schedule
    from tessera.fragment_rates import FRAGMENT_RATES
    from tessera.metadata import FP8_T2
    from tessera.window_layout import WINDOW_GEMM_RATE_MAX
    from .lane_eligibility import _allowable_rung_tables

    family = entry["family"]
    if structure not in entry["structures"] or activation_contract not in entry["activation_contracts"]:
        raise ValueError(f"unsupported {family} structure or activation contract")
    tables = _allowable_rung_tables(entry, family)
    routed = structure == "routed_moe"
    arity = entry["allowable_rungs"]["code_arity"]
    kwargs = {"arity": arity} if "arity" in signature(validate_gate_up_schedule).parameters else {}
    rates = []
    for q, table in tables.items():
        if q % 16 or routed and max(table) > WINDOW_GEMM_RATE_MAX:
            continue
        if routed and activation_contract == FP8_T2 and (q % 256 or q // 256 not in FRAGMENT_RATES):
            continue
        if routed and arity > 1 and projection != "down_proj":
            try:
                validate_gate_up_schedule(q, q, 256, **kwargs)
            except GrammarError:
                continue
        rates.append(q)
    return PACTDomain(family, tuple(rates), ())


def sparse_pact_anchors(domain: PACTDomain, *, qualified_rates=None) -> tuple[int, ...]:
    """Probe both ends of the active band and the low-rate scale-plane knee."""
    knees = {
        "TESSERA_E2M1_K2": (128, 256, 384, 512, 640, 768, 896, 1024),
        "TESSERA_E4M3_K1": (256, 384, 512, 640, 768, 1024, 1408, 1792, 2048),
        "TESSERA_BF16_K1": (256, 384, 512, 640, 768, 1024, 1536, 2048, 2816, 3584),
    }
    rates = domain.rates if qualified_rates is None else tuple(q for q in domain.rates if q in qualified_rates)
    if len(rates) <= 8:
        return rates
    anchors = {rates[0], rates[-1], *set(knees[domain.family]).intersection(rates)}
    if len(anchors) == 2:
        anchors.add(min(rates[1:-1], key=lambda q: abs(2 * q - rates[0] - rates[-1])))
    return tuple(sorted(anchors))


def _parse_format_lane(fmt: str) -> tuple[str, str, int]:
    if not isinstance(fmt, str) or not fmt.startswith("TESSERA_"):
        raise ValueError(f"unknown Tessera catalog format {fmt!r}")
    base = weight_format(fmt)
    fam, sep, rate_str = base.rpartition("_R")
    if not sep or not rate_str.isdigit() or (len(rate_str) > 1 and rate_str.startswith("0")):
        raise ValueError(f"unknown Tessera catalog format {fmt!r}")
    if fam not in FAMILY_ACTIVATIONS:
        raise ValueError(f"unknown Tessera catalog format {fmt!r}")
    operator = resolve_activation_contract(fam, candidate_activation(fmt))
    if candidate_format(base, operator) != fmt:
        raise ValueError(f"noncanonical Tessera catalog format {fmt!r}")
    return fam, operator, int(rate_str)


def require_b2_measurement(row):
    """Legacy Stage 1 rows inherit the measured B2 currency from the shard."""
    if any(row.get(k, "b2") not in ("b2", "pact_v2_b2") for k in ("currency", "cost_currency")):
        raise ValueError("different B2 currency")
    if any(row.get(k, "measured") != "measured" for k in ("cost_source", "provenance", "variant_label")):
        raise ValueError("B2 price requires a measured observation")
    if row.get("components", ["W", "A", "WA"]) != ["W", "A", "WA"]:
        raise ValueError("different B2 components")


@lru_cache
def continuous_domain(family, structure, activation_contract, projection=None):
    from .tessera_runtime_contract import installed_runtime_snapshot

    snapshot = installed_runtime_snapshot()
    snapshot.require_exact_pin()
    return pact_rate_domain(snapshot.published_formats[family], structure, activation_contract, projection=projection)


@dataclass(frozen=True)
class DecayModel:
    """An identified alphabet floor or a chord between projected observations."""

    rates: tuple
    projected: tuple
    floor: float

    def predict(self, q):
        i = min(bisect_right(self.rates, q) - 1, len(self.rates) - 2)
        return _chord(q, self.rates[i], self.rates[i+1], self.projected[i], self.projected[i+1], self.floor)

    def stationary_points(self, price):
        """Solve each exponential segment at its byte price. Include all knots."""
        if not isfinite(price) or price < 0:
            raise ValueError("invalid resource price")
        yield from self.rates
        if price == 0:
            return
        for lo, hi, a, b in zip(self.rates, self.rates[1:], self.projected, self.projected[1:]):
            if a > b > self.floor:
                amplitude = a - self.floor
                decay = (log(amplitude) - log(b - self.floor)) / (hi - lo)
                if decay > 0:
                    root = lo + (log(amplitude) + log(decay) - log(price)) / decay
                    if lo < root < hi:
                        yield root

    def stationary(self, price):
        return min(self.stationary_points(price), key=lambda q: (self.predict(q) + price*q, q))


def _chord(q, lo, hi, a, b, floor=0.):
    t = (q-lo)/(hi-lo)
    if t == 0 or a == b:
        return a
    if t == 1:
        return b
    # A chord ending at zero has no finite log coordinate.
    return floor + exp((1-t)*log(a-floor) + t*log(b-floor)) if b > floor else (1-t)*a + t*b


def _floor_fit(q, y):
    if len(q) < 3 or not y[0] > y[-1] > 0:
        return None
    mid = min(range(1, len(q)-1), key=lambda i: abs(2*q[i]-q[0]-q[-1]))
    width = q[-1]-q[0]
    x = (q[mid]-q[0])/width
    drop = (y[0]-y[mid])/(y[0]-y[-1])
    # A zero floor gives the smallest exponent compatible with both endpoints.
    minimum = log(y[0])-log(y[-1])
    if minimum <= 0 or not expm1(-minimum*x)/expm1(-minimum) < drop < 1:
        return None
    if 2*(q[mid]-q[0]) == width:
        k = 2*log(drop/(1-drop))
    else:
        k = brentq(lambda z: expm1(-z*x)/expm1(-z)-drop, minimum, -log(1-drop)/x+1)
    amplitude = (y[0]-y[-1])/-expm1(-k)
    floor = y[0]-amplitude
    return floor if 0 <= floor <= y[-1] else None


def fit_b2_decay(q, raw):
    """Use held-out interior observations to choose between two monotone models."""
    q = tuple(q)
    y = tuple(map(float, isotonic_regression(raw, increasing=False).x))
    floor = _floor_fit(q, y)
    if floor is not None and len(q) > 3:
        floor_error = chord_error = 0.
        for i in range(1, len(q)-1):
            training = q[:i]+q[i+1:]
            # Project only training observations. The omitted probe stays independent.
            subset = tuple(map(float, isotonic_regression((*raw[:i], *raw[i+1:]), increasing=False).x))
            candidate = _floor_fit(training, subset)
            if candidate is None:
                floor = None
                break
            floor_error += abs(_chord(q[i], q[i-1], q[i+1], subset[i-1], subset[i], candidate)-raw[i])
            chord_error += abs(_chord(q[i], q[i-1], q[i+1], subset[i-1], subset[i])-raw[i])
        if floor_error > chord_error:
            floor = None
    return DecayModel(q, y, floor or 0.)


@dataclass(frozen=True)
class B2Curve:
    """Fit D(q) = floor + amplitude * exp(-decay * (q - q_min))."""

    unit: str
    family: str
    structure: str
    activation_contract: str
    rates: tuple[int, ...]
    anchors: tuple[tuple[int, float], ...]
    model: DecayModel
    wires: tuple

    @classmethod
    def fit(cls, unit, family, structure, activation_contract, rows):
        """Consume a Stage 1 per_unit row after the campaign has verified its pins."""
        projection = "down_proj" if structure == "routed_moe" and unit.rsplit(".",1)[-1] in ("down_proj","w2") else None
        domain = continuous_domain(family, structure, activation_contract, projection)
        anchors = []
        shape = None
        wires = {}
        for fmt, cell in rows.items():
            fam, operator, q = _parse_format_lane(fmt)
            if (fam, operator) != (family, activation_contract):
                continue
            require_b2_measurement(cell)
            value = cell["b2"]
            wires[q] = cell.get("wire_sha256")
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{unit}: B2 requires finite nonnegative observations")
            if q not in domain.rates or (shape is not None and cell["shape"] != shape):
                raise ValueError(f"{unit}: incompatible B2 anchor shape or rung R{q}")
            shape = cell["shape"]
            anchors.append((q, value))
        anchors.sort()
        if len(anchors) < 2 or len(dict(anchors)) != len(anchors):
            raise ValueError(f"{unit}: need at least two distinct B2 anchors")
        q, raw = zip(*anchors)
        model = fit_b2_decay(q, raw)
        return cls(unit, family, structure, activation_contract, tuple(r for r in domain.rates if q[0] <= r <= q[-1]),
                   tuple(anchors), model, tuple(sorted(wires.items())))

    def prediction(self, q):
        if type(q) is not int or q not in self.rates:
            raise ValueError(f"{self.unit}: R{q} outside measured or legal rate domain")
        i = bisect_right(self.model.rates, q) - 1
        if self.anchors[i][0] == q:
            return self.anchors[i][1]
        return self.model.predict(q)

    def kkt_rate(self, price_per_q):
        return self.model.stationary(price_per_q)

    def selection(self, q):
        raw = dict(self.anchors).get(q)
        return dict(format=candidate_format(f"{self.family}_R{q}", self.activation_contract),
                    b2_fit=self.prediction(q), measured_b2=raw, wire_sha256=dict(self.wires).get(q),
                    provenance="measured" if raw is not None else "interpolated")


@dataclass(frozen=True)
class Choice:
    """One indivisible assignment and its whole resource charge."""
    assignments: dict
    b2: float
    resident_bytes: int
    latency_ms: float | None = None


def water_fill(menus, byte_budget, *, latency_budget_ms=None):
    """Solve the byte relaxation by its KKT breakpoints, then polish feasible discrete moves."""
    if not menus or type(byte_budget) is not int or byte_budget < 0:
        raise ValueError("need nonempty menus and an integer byte cap")
    names = sorted(menus)
    rows = [list(menus[n]) for n in names]
    owners = set()
    for row in rows:
        if not row or not row[0].assignments:
            raise ValueError("empty block menu")
        keys = row[0].assignments.keys()
        if owners.intersection(keys):
            raise ValueError("overlapping block ownership")
        owners.update(keys)
        for c in row:
            if (c.assignments.keys() != keys or type(c.resident_bytes) is not int or c.resident_bytes < 0
                    or not isfinite(c.b2) or c.b2 < 0):
                raise ValueError("invalid block option")
    if latency_budget_ms is not None:
        if (not isfinite(latency_budget_ms) or latency_budget_ms < 0 or
                any(c.latency_ms is None or not isfinite(c.latency_ms) or c.latency_ms < 0 for row in rows for c in row)):
            raise ValueError("latency cap requires a verified whole-option latency on every rung")
        return _integer_allocation(names, rows, byte_budget, latency_budget_ms)

    hulls, events = [], []
    for i, row in enumerate(rows):
        hull = []
        for c in sorted(row, key=lambda v: (v.resident_bytes, v.b2)):
            if hull and (c.resident_bytes == hull[-1].resident_bytes or c.b2 >= hull[-1].b2):
                continue
            while len(hull) >= 2:
                a, b = hull[-2:]
                if ((a.b2-b.b2)*(c.resident_bytes-b.resident_bytes) >
                        (b.b2-c.b2)*(b.resident_bytes-a.resident_bytes)):
                    break
                hull.pop()
            hull.append(c)
        hulls.append(hull)
        for j, (a,b) in enumerate(zip(hull,hull[1:])):
            events.append((-(a.b2-b.b2)/(b.resident_bytes-a.resident_bytes), i, j+1))
    picks = [h[0] for h in hulls]
    left = byte_budget - sum(c.resident_bytes for c in picks)
    if left < 0:
        raise ValueError("infeasible byte cap")
    for negative_price, i, j in sorted(events):
        c = hulls[i][j]
        delta = c.resident_bytes-picks[i].resident_bytes
        if delta > left:
            if left == 0:
                return dict(zip(names, picks, strict=True))
            shadow = -negative_price
            lower_bound = fsum(c.b2 for c in picks) - shadow * left
            break
        picks[i], left = c, left-delta
    else:
        return dict(zip(names, picks, strict=True))
    # The KKT relaxation splits one block. A cheap off-hull choice can
    # still fit after rounding down. Compare all remaining marginal gains.
    while left:
        best, gain = None, 0.
        for i, row in enumerate(rows):
            for c in row:
                cost = c.resident_bytes-picks[i].resident_bytes
                if 0 < cost <= left and (ratio := (picks[i].b2-c.b2)/cost) > gain:
                    best, gain = (i, c, cost), ratio
        if best is None:
            break
        i, choice, cost = best
        picks[i] = choice
        left -= cost
    # Indivisible increments of unequal size can strand bytes. The dual gap
    # bounds the reduced cost of every option in a better integer solution.
    gap = fsum(c.b2 for c in picks) - lower_bound
    candidates = []
    for row, pick in zip(rows, picks, strict=True):
        priced = [c.b2 + shadow*c.resident_bytes for c in row]
        bound = min(priced) + max(0.,gap)
        candidates.append([c for c,cost in zip(row, priced, strict=True) if c is pick or cost <= np.nextafter(bound, np.inf)])
    if all(len(row) == 1 for row in candidates):
        return dict(zip(names, picks, strict=True))
    return _integer_allocation(names, candidates, byte_budget, None)


def _integer_allocation(names, rows, byte_cap, latency_cap):
    """Finish the discrete choice under all supplied caps."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    options = [c for row in rows for c in row]
    count = len(options)
    groups = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
    matrix = coo_matrix((np.ones(count), (groups, np.arange(count))), shape=(len(rows), count))
    loss = np.array([c.b2 for c in options])
    constraints = [LinearConstraint(matrix.tocsr(), 1, 1),
                   LinearConstraint([c.resident_bytes for c in options], -np.inf, byte_cap)]
    if latency_cap is not None:
        constraints.append(LinearConstraint([c.latency_ms for c in options], -np.inf, latency_cap))
    result = milp(loss / (max(loss) or 1), integrality=np.ones(count), bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 0.})
    if not result.success:
        raise ValueError(f"no verified allocation: {result.message}")
    picked = [c for c, x in zip(options, result.x, strict=True) if x > .5]
    if (len(picked) != len(rows) or sum(c.resident_bytes for c in picked) > byte_cap
            or latency_cap is not None and fsum(c.latency_ms for c in picked) > latency_cap):
        raise ValueError("integer result exceeds a cap")
    return dict(zip(names, picked, strict=True))


class WireCatalog:
    """Look up a physical weight wire across its activation variants."""

    def __init__(self, catalog, directory, lut_units=()):
        self.directory = directory
        self.lut_units = lut_units
        self.by_weight = {}
        self.cells = {}
        self.blobs = {}
        for fmt, units in catalog.items():
            self.by_weight.setdefault(weight_format(fmt), []).append(units)

    def _blob(self, part, table):
        from os import fstat

        path = self.directory / part["rel_path"]
        size, digest = part["blob_bytes"], part["blob_sha256"]
        if part["source_wire_sha256"] != digest or type(size) is not int or size <= 0:
            raise ValueError("invalid physical wire size or identity")
        key = path, size, digest, table
        if key not in self.blobs:
            try:
                with path.open("rb") as stream:
                    raw = stream.read() if table else None
                    actual = bytes_sha256hex(raw) if table else chunks_sha256hex(iter(lambda: stream.read(1 << 20), b""))
                    actual_size = fstat(stream.fileno()).st_size
            except FileNotFoundError:
                self.blobs[key] = None
            else:
                if actual_size != size or actual != digest:
                    raise ValueError(f"{path}: physical wire size or digest differs from catalog")
                table_key = None
                if table:
                    from tessera.unit_codec import parse_unit_metadata, served_table_sha256
                    table_key = served_table_sha256(parse_unit_metadata(raw))
                self.blobs[key] = size, table_key
        return self.blobs[key]

    def inspect(self, unit, fmt):
        """Return verified (bytes, table digest) per slice, or None for an incomplete wire."""
        weight = weight_format(fmt)
        key = unit, weight
        if key not in self.cells:
            aliases = [units[unit] for units in self.by_weight.get(weight, ()) if unit in units]
            slices = [r if isinstance(r, list) else [r] for r in aliases]
            table = (unit, weight.rsplit("_R", 1)[0]) in self.lut_units
            verified = []
            for alternatives in zip(*slices, strict=True):
                if len({(p["blob_bytes"], p["source_wire_sha256"], p["blob_sha256"]) for p in alternatives}) != 1:
                    raise ValueError(f"{unit}: activation variants bind different weight wires for {fmt}")
                copies = [self._blob(p, table) for p in alternatives]
                verified.append(next((v for v in copies if v is not None), None))
            self.cells[key] = tuple(verified) if verified and None not in verified else None
        return self.cells[key]


def plan_ondemand_wire_targets(assignments, existing_catalog, *, directory=None):
    """Return every missing physical wire across winning budgets and activation aliases."""
    from pathlib import Path
    wires = (existing_catalog if isinstance(existing_catalog, WireCatalog)
             else WireCatalog(existing_catalog, Path(".") if directory is None else directory))
    wanted = {(unit, weight_format(fmt)) for assignment in assignments for unit, fmt in assignment.items()}
    return sorted((unit, family, q) for unit, fmt in wanted if wires.inspect(unit, fmt) is None
                  for family, _, q in (_parse_format_lane(fmt),))
