"""Stage 3 proposals in PACT B2 units (one half of dz.T F dz)."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, exp, expm1, fsum, gcd, inf, isfinite, log, log1p, nextafter
from statistics import median, pstdev

import numpy as np
from scipy.optimize import brentq, isotonic_regression

from .activation_operators import (
    FAMILY_ACTIVATIONS, base_rate_format, candidate_activation, candidate_format, candidate_scale_group_k, resolve_activation_contract, weight_format,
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
        "TESSERA_E4M3_K1": (256, 384, 512, 640, 768, 896, 1024, 1408, 1792, 2048),
        "TESSERA_BF16_K1": (256, 384, 512, 640, 768, 896, 1024, 1536, 2048, 2816, 3584),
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
    fam, sep, rate_str = base_rate_format(base).rpartition("_R")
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
    if "b2_lower_bound" in row or row.get("status") == "early_stopped_lower_bound":
        raise ValueError("B2 price requires a complete measured observation")
    if any(row.get(k, "measured") != "measured" for k in ("cost_source", "provenance", "variant_label")):
        raise ValueError("B2 price requires a measured observation")
    if row.get("components", ["W", "A", "WA"]) != ["W", "A", "WA"]:
        raise ValueError("different B2 components")


def measurement_protocol(doc):
    """The probe protocol that B2 shards of one draw share. A completion-scoped draw adds its priced logit count."""
    require_b2_measurement(doc)
    completion = doc["token_scope"] == "completion"
    count = doc.get("completion_tokens")
    if ("completion_tokens" in doc) != completion or completion and (type(count) is not int or count < 1):
        raise ValueError("a completion-scoped B2 draw, and only one, records a positive completion_tokens")
    return tuple(doc[k] for k in ("total_seqs", "k_probes", "seed_base", "seq_len", "token_scope", "probe_distribution",
                                  "temperature", "components", *(("completion_tokens",) if completion else ())))


def weight_delta_contracts(doc):
    """``{format: render and subtraction precision contract}`` of every format a B2 shard prices (None: unversioned)."""
    formats = {fmt for menu in doc["per_unit"].values() for fmt in menu}
    contracts = doc.get("weight_delta_contracts")
    if contracts is None:
        return dict.fromkeys(formats, doc.get("weight_delta_contract"))
    if not formats <= contracts.keys():
        raise ValueError("a B2 shard prices a format with no precision contract")
    return {fmt: contracts[fmt] for fmt in formats}


def require_one_weight_delta(seen, doc, message, *, gate_estimator):
    """Shards of one decision may price different formats (a head menu, a body menu); a format they share has one
    precision contract. All formats share the gate estimator for the draw."""
    if doc.get("gate_estimator") != gate_estimator:
        raise ValueError(f"{message}: missing or different gate_estimator")
    for fmt, contract in weight_delta_contracts(doc).items():
        if seen.setdefault(fmt, contract) != contract:
            raise ValueError(message)


def observation_lower(row):
    """Read a complete price or a downward-rounded finite-schedule prefix."""
    if row.get("status") == "early_stopped_lower_bound":
        if (any(row.get(k, "b2") not in ("b2", "pact_v2_b2") for k in ("currency", "cost_currency"))
                or row.get("components", ["W", "A", "WA"]) != ["W", "A", "WA"]
                or row.get("cost_source") != row["status"] or "b2" in row
                or any(type(row.get(k)) is not int for k in ("completed_windows", "total_windows"))
                or not 0 < row["completed_windows"] < row["total_windows"]):
            raise ValueError("invalid partial B2 receipt")
        value = row["b2_lower_bound"]
    else:
        require_b2_measurement(row)
        value = row["b2"]
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError("invalid B2 observation")
    return value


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
    scale_groups: tuple[tuple[int, int], ...] = ()

    @classmethod
    def fit(cls, unit, family, structure, activation_contract, rows):
        """Consume a Stage 1 per_unit row after the campaign has verified its pins."""
        projection = "down_proj" if structure == "routed_moe" and unit.rsplit(".",1)[-1] in ("down_proj","w2") else None
        domain = continuous_domain(family, structure, activation_contract, projection)
        anchors = []
        shape = None
        wires, groups = {}, {}
        for fmt, cell in rows.items():
            fam, operator, q = _parse_format_lane(fmt)
            if (fam, operator) != (family, activation_contract):
                continue
            require_b2_measurement(cell)
            value = cell["b2"]
            wires[q] = cell.get("wire_sha256")
            if k := candidate_scale_group_k(fmt):
                groups[q] = k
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
        # A rate between two explicit recipes has no declared scale group.
        rates = q if groups else tuple(r for r in domain.rates if q[0] <= r <= q[-1])
        return cls(unit, family, structure, activation_contract, rates, tuple(anchors), model,
                   tuple(sorted(wires.items())), tuple(sorted(groups.items())))

    def format_at(self, q):
        return candidate_format(f"{self.family}_R{q}", self.activation_contract, scale_group_k=dict(self.scale_groups).get(q))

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
        return dict(format=self.format_at(q),
                    b2_fit=self.prediction(q), measured_b2=raw, wire_sha256=dict(self.wires).get(q),
                    provenance="measured" if raw is not None else "interpolated")


@dataclass(frozen=True)
class Choice:
    """One indivisible assignment and its whole resource charge."""
    assignments: dict
    b2: float
    resident_bytes: int
    latency_ms: float | None = None
    shared_backings: tuple = ()


MILP_TIME_LIMIT_SECONDS = 30.0


def water_fill(menus, byte_budget, *, latency_budget_ms=None, time_limit: float = MILP_TIME_LIMIT_SECONDS):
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
    if latency_budget_ms is not None or any(c.shared_backings for row in rows for c in row):
        return _integer_allocation(names, rows, byte_budget, latency_budget_ms, time_limit=time_limit)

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
    return _integer_allocation(names, candidates, byte_budget, None, fallback=picks, time_limit=time_limit)


def _integer_allocation(names, rows, byte_cap, latency_cap, *, fallback=(), time_limit: float = MILP_TIME_LIMIT_SECONDS):
    """Finish the discrete choice under all supplied caps."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, csr_matrix, vstack
    from .pact_highs import one_solver_thread

    options = [c for row in rows for c in row]
    count = len(options)
    shared = {}
    for c in options:
        for key, size in c.shared_backings:
            if type(size) is not int or size < 0 or shared.setdefault(key, size) != size:
                raise ValueError("invalid or conflicting shared backing size")
    columns = {k: count+i for i, k in enumerate(shared)}
    width = count + len(shared)
    groups = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
    one = coo_matrix((np.ones(count), (groups, np.arange(count))), shape=(len(rows), width))
    loss = np.array([c.b2 for c in options] + [0.] * len(shared))
    resources = [csr_matrix([c.resident_bytes for c in options] + list(shared.values()))]
    limits = [byte_cap]
    pairs = [(j, columns[k]) for j, c in enumerate(options) for k, _ in c.shared_backings]
    if pairs:
        # A selected option requires every backing it reads. Each backing has one budget column.
        matrix = coo_matrix((np.tile([1, -1], len(pairs)),
                             (np.repeat(np.arange(len(pairs)), 2), np.ravel(pairs))), shape=(len(pairs), width))
        resources.append(matrix)
        limits.extend([0] * len(pairs))
    if latency_cap is not None:
        resources.append(csr_matrix([c.latency_ms for c in options] + [0.] * len(shared)))
        limits.append(latency_cap)
    # SciPy tries to read three constraints as one dense (A, lb, ub) triple.
    constraints = [LinearConstraint(one, 1, 1), LinearConstraint(vstack(resources), -np.inf, limits)]

    def feasible(picked):
        if len(picked) != len(rows) or any(not any(c is option for option in row)
                                         for c, row in zip(picked, rows, strict=True)):
            return False
        used = {k for c in picked for k, _ in c.shared_backings}
        return (sum(shared[k] for k in used) + sum(c.resident_bytes for c in picked) <= byte_cap
                and (latency_cap is None or fsum(c.latency_ms for c in picked) <= latency_cap))

    if not isfinite(time_limit) or time_limit < 0:
        raise ValueError("MILP time limit must be finite and nonnegative")
    with one_solver_thread():
        result = milp(loss / (max(loss) or 1), integrality=np.ones(width), bounds=Bounds(0, 1),
                      constraints=constraints, options={"threads": 1, "mip_rel_gap": 0., "mip_abs_gap": 0., "time_limit": time_limit})
    if not result.success and result.status != 1:
        raise ValueError(f"no verified allocation: {result.message}")
    picked = ([c for c, x in zip(options, result.x[:count], strict=True) if x > .5]
              if result.x is not None and len(result.x) == width else [])
    verified = [picked] if feasible(picked) else []
    if (verified or result.status == 1) and feasible(fallback):
        verified.append(fallback)
    if not verified:
        raise ValueError(f"no verified allocation: {result.message}")
    best = min(verified, key=lambda p: fsum(c.b2 for c in p))
    return dict(zip(names, best, strict=True))


class WireCatalog:
    """Look up a physical weight wire across its activation variants."""

    def __init__(self, catalog, directory, lut_units=()):
        self.directory = directory
        self.lut_units = lut_units
        self.catalog = catalog
        self.cells = {}
        self.blobs = {}

    def _blob(self, part, table):
        from os import fstat

        path = self.directory / part["rel_path"]
        size, digest = part["blob_bytes"], part["blob_sha256"]
        from .pact_wire_catalog import stored_bytes
        key = path, size, digest, table, stored_bytes(part)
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
                self.blobs[key] = stored_bytes(part), table_key
        return self.blobs[key]

    def require_observed_identity(self, unit, fmt, digest):
        from .pact_wire_catalog import catalog_roles, role_digest
        roles = catalog_roles(self.catalog, fmt, unit)
        if role_digest([r["source_wire_sha256"] for r in roles]) != digest:
            raise ValueError(f"{unit}/{fmt}: B2 wire differs from catalog")

    def inspect(self, unit, fmt):
        """Return verified (bytes, table digest) per slice, or None for an incomplete wire."""
        weight = weight_format(fmt)
        key = unit, weight
        if key not in self.cells:
            from .pact_wire_catalog import physical_wire_copies
            table = (unit, weight.rsplit("_R", 1)[0]) in self.lut_units
            verified = []
            for alternatives in physical_wire_copies(self.catalog, fmt, unit):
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
    return sorted(wire_target(unit, fmt) for unit, fmt in wanted if wires.inspect(unit, fmt) is None)


def wire_target(unit, fmt):
    family, _, q = _parse_format_lane(fmt)
    k = candidate_scale_group_k(fmt)
    return (unit, family, q, k) if k else (unit, family, q)


@dataclass(frozen=True)
class FitScope:
    family: str
    activation_contract: str
    structure: str
    role: str
    fit_identity: str
    recipe: str

    def curve_lane(self):
        return self.family, self.activation_contract, "dense" if self.structure == "head" else self.structure

    def population(self):
        return self.family, self.activation_contract, self.structure, self.fit_identity, self.recipe


@dataclass(frozen=True)
class Estimate:
    center: float
    lower: float
    upper: float
    interval_type: str
    scale: float
    evidence_count: int
    scope: FitScope
    calibrated: bool
    extrapolation: bool
    coverage_mode: str = "exact"
    calibration_groups: int = 0
    min_train_q: int | None = None
    max_train_q: int | None = None
    train_layers: int = 0
    role_layers: int = 0


@dataclass(frozen=True)
class Pilot:
    """One measured alternative. The curve contains only the pilot's seed knots."""
    layer: int
    split: str
    scope: FitScope
    curve: B2Curve
    q: int
    loss: float
    resident_bytes: int
    decision: str
    option: str
    repeat_sd: float = 0.

    @property
    def exact(self):
        return self.q in self.curve.model.rates


def _gap(curve, q):
    rates = curve.model.rates
    hi = bisect_right(rates, q)
    return rates[hi] - rates[hi-1], q - rates[hi-1]


class PilotCalibration:
    """Fit, gate and calibrate on disjoint layers.

    Use group_split_conformal only for exchangeable layers with a fixed family
    of target cells per population. Adaptive selections need fresh holdouts.
    The default ranking_only bands give no coverage guarantee.
    """

    def __init__(self, pilots, *, prices=(0.,), coverage=.9, coverage_mode="ranking_only",
                 min_layers=2, min_samples=None, shrinkage=8., ridge=1., near_zero=1e-12):
        self.pilots = defaultdict(list)
        self.models = {}
        self.coverage_mode = coverage_mode
        self.coverage, self.min_layers, self.near_zero = coverage, min_layers, near_zero
        self.shrinkage, self.ridge, self.prices = shrinkage, ridge, tuple(prices)
        if not (0 < coverage < 1 and min_layers >= 2 and shrinkage >= 0 and ridge > 0 and near_zero > 0
                and coverage_mode in ("ranking_only", "group_split_conformal")
                and self.prices and all(isfinite(p) and p >= 0 for p in self.prices)):
            raise ValueError("invalid pilot calibration policy")
        default = ceil(1/(1-coverage)-1e-12) if coverage_mode == "ranking_only" else 2
        self.min_samples = min_samples if min_samples is not None else default
        if type(self.min_samples) is not int or self.min_samples < 2:
            raise ValueError("invalid minimum pilot evidence")
        splits, seen, uses = {}, {}, set()
        for row in pilots:
            c, s = row.curve, row.scope
            if (row.split not in {"fit", "gate", "calibrate"} or splits.setdefault(row.layer, row.split) != row.split
                    or (c.family, c.activation_contract, c.structure) != s.curve_lane() or not s.fit_identity
                    or not s.recipe or row.q not in c.rates or not isfinite(row.loss) or row.loss < 0
                    or row.exact and c.prediction(row.q) != row.loss or row.resident_bytes < 0
                    or not isfinite(row.repeat_sd) or row.repeat_sd < 0):
                raise ValueError("invalid or overlapping pilot evidence")
            key = (row.layer, s.fit_identity, c.unit, s.family, s.activation_contract, row.q)
            if row.split == "calibrate" and coverage_mode == "ranking_only" and not row.exact:
                # Direct empirical panels can compare distinct gap designs at the same rate.
                key += (_gap(c, row.q)[0],)
            value = s, c, row.loss, row.repeat_sd
            if seen.setdefault(key, value) != value:
                raise ValueError("conflicting pilot measurement")
            if row.split == "gate":
                key += (row.decision, row.option, row.resident_bytes)
            if key in uses:
                continue
            uses.add(key)
            self.pilots[s.population()].append(row)
        self.layers = {p: {r.layer for r in rows} for p, rows in self.pilots.items()}

    def _model(self, scope, layer):
        group = self.pilots[scope.population()]
        key = scope.population(), layer if layer in self.layers.get(scope.population(), ()) else None
        if key in self.models:
            return self.models[key]
        rows = [r for r in group if r.layer != layer]
        train = [r for r in rows if r.split == "fit" and not r.exact
                 and min(r.loss, r.curve.prediction(r.q)) > self.near_zero]
        role_layers = defaultdict(set)
        for r in train:
            role_layers[r.scope.role].add(r.layer)
        rates = [r.q for r in train]
        support = dict(min_train_q=min(rates, default=None), max_train_q=max(rates, default=None),
                       train_layers=len({r.layer for r in train}))
        intercept, knee = {}, None
        if support["train_layers"] >= self.min_layers:
            z = [log(r.loss) - log(r.curve.prediction(r.q)) for r in train]
            parent = median(z)
            intercept[None] = parent
            for role in role_layers:
                values = [v for r, v in zip(train, z) if r.scope.role == role]
                intercept[role] = (len(values)*median(values) + self.shrinkage*parent)/(len(values)+self.shrinkage)
            q = np.array(rates)
            knots = np.unique(q)
            if len(knots) >= 3:
                lo, width = knots[0], knots[-1] - knots[0]
                x = (q-lo)/width
                cuts = (np.unique(np.quantile(knots, [.25, .5, .75]))-lo)/width
                trend = np.column_stack((np.ones_like(x), x))
                hinges = np.maximum(0., x[:, None]-cuts)
                linear = np.linalg.lstsq(trend, hinges, rcond=None)[0]
                basis = hinges-trend @ linear
                y = np.array([v-intercept[r.scope.role] for r, v in zip(train, z)])
                chol = np.linalg.cholesky(basis.T @ basis + self.ridge*np.eye(len(cuts)))
                coef = np.linalg.solve(chol.T, np.linalg.solve(chol, basis.T @ y))
                def knee(q):
                    x = (q-lo)/width
                    return float((np.maximum(0., x-cuts) - [1., x] @ linear) @ coef)

        def correction(role, q):
            if knee and (role not in role_layers or not knots[0] <= q <= knots[-1]):
                return None
            return intercept.get(role, intercept.get(None, 0.)) + (knee(q) if knee else 0.)

        adjust = correction if self._passes_gate(rows, correction) else lambda role, q: 0.
        samples = []
        for r in rows:
            if r.split != "calibrate" or r.exact:
                continue
            shift = adjust(r.scope.role, r.q)
            if shift is None:
                continue
            center = r.curve.prediction(r.q)*exp(shift)
            additive = center <= self.near_zero
            if additive:
                error = abs(center-r.loss) + r.repeat_sd
            elif r.loss <= self.near_zero:
                error = inf
            elif self.coverage_mode == "group_split_conformal":
                # Rank exp(log error) - 1 directly. A log round trip can exclude the observed maximum.
                error = max(center/r.loss, r.loss/center)*(1+r.repeat_sd/r.loss) - 1
            else:
                error = abs(log(center)-log(r.loss)) + log1p(r.repeat_sd/r.loss)
            samples.append((r, additive, error))
        support["calibration_groups"] = len({r.layer for r, _, _ in samples})
        bands = (self._ranking_bands(samples) if self.coverage_mode == "ranking_only"
                 else self._conformal_bands(samples))
        self.models[key] = adjust, bands, support, role_layers
        return self.models[key]

    def _passes_gate(self, rows, correction):
        # A gate choice can contain multiple source members of one executable block.
        decisions = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r.split == "gate":
                decisions[r.layer, r.decision][r.option].append(r)
        delta = []
        for options in decisions.values():
            units = [sorted(r.curve.unit for r in group) for group in options.values()]
            if any(group != units[0] or len(set(group)) != len(group) for group in units):
                raise ValueError("incomplete pilot decision alternatives")
            losses = {}
            for opt, group in options.items():
                base = [r.curve.prediction(r.q) for r in group]
                losses[opt] = (fsum(base), fsum(v if r.exact else v*exp(correction(r.scope.role, r.q) or 0.)
                                               for v, r in zip(base, group)), fsum(r.loss for r in group),
                               sum(r.resident_bytes for r in group))
            for price in self.prices:
                def picked(index):
                    opt = min(losses, key=lambda o: (losses[o][index]+price*losses[o][3], o))
                    return losses[opt][2:]
                base_loss, base_bytes = picked(0)
                corrected_loss, corrected_bytes = picked(1)
                # Exclude the common byte charge before testing for a breakpoint tie.
                charge = price * (corrected_bytes - base_bytes)
                diff = (corrected_loss - base_loss) + charge
                scale = max(abs(base_loss), abs(corrected_loss), abs(charge))
                delta.append(0. if isfinite(diff) and abs(diff) <= 1e-12 * scale else diff)
        return len({layer for layer, _ in decisions}) >= self.min_layers and min(delta) < 0 and max(delta) <= 0

    def _conformal_bands(self, samples):
        # One dimensionless maximum per layer covers all roles, gaps and rates together.
        maxima, cells = defaultdict(float), defaultdict(set)
        for r, additive, error in samples:
            score = error/self.near_zero if additive else error
            maxima[r.layer] = max(maxima[r.layer], score)
            cells[r.scope.role, r.q, _gap(r.curve, r.q), additive].add(r.layer)
        groups = len(maxima)
        rank = ceil((groups+1)*self.coverage)
        if groups < max(rank, self.min_layers, self.min_samples):
            return {}
        score = sorted(maxima.values())[rank-1]
        if not isfinite(score):
            return {}
        return {key: (self.near_zero*score if key[-1] else score, groups)
                for key, layers in cells.items() if len(layers) == groups}

    def _ranking_bands(self, samples):
        panels = defaultdict(lambda: defaultdict(list))
        for r, additive, error in samples:
            gap, offset = _gap(r.curve, r.q)
            for role in (r.scope.role, None):
                panels[role, additive, gap][r.layer].append((offset, error))
        bands = defaultdict(dict)
        for (role, additive, gap), layers in panels.items():
            offsets, values = zip(*(pair for group in layers.values() for pair in group))
            if len(layers) >= self.min_layers and len(values) >= self.min_samples and inf not in values:
                medians = (median(v for _, v in group) for group in layers.values())
                scale = np.quantile(values, self.coverage, method="higher") + pstdev(medians)
                bands[role, additive][gap] = float(scale), len(values), gcd(gap, *offsets)
        return bands

    @staticmethod
    def _interpolate(bands, role, gap, offset, additive):
        for name in (role, None):
            cells = {g: v for g, v in bands.get((name, additive), {}).items() if not offset % v[2]}
            below, above = [g for g in cells if g <= gap], [g for g in cells if g >= gap]
            if below and above:
                left, right = max(below), min(above)
                a, b = cells[left], cells[right]
                if left == right:
                    return a[:2]
                scale = float(np.expm1(np.interp(gap, [left, right], np.log1p([a[0], b[0]]))))
                return scale, a[1]+b[1]

    def estimate(self, curve, q, scope, layer):
        if (curve.family, curve.activation_contract, curve.structure) != scope.curve_lane():
            raise ValueError("curve differs from pilot scope")
        rates = curve.model.rates
        outside = q < rates[0] or q > rates[-1]
        center = curve.prediction(min(max(q, rates[0]), rates[-1]))
        if q in rates:
            return Estimate(center, center, center, "exact", 0., 1, scope, True, False)
        adjust, bands, support, roles = self._model(scope, layer)
        provenance = dict(support, coverage_mode=self.coverage_mode, role_layers=len(roles.get(scope.role, ())))
        shift = None if outside else adjust(scope.role, q)
        if shift is not None:
            geometry = _gap(curve, q)
            center *= exp(shift)
            additive = center <= self.near_zero
            conformal = self.coverage_mode == "group_split_conformal"
            band = (bands.get((scope.role, q, geometry, additive)) if conformal else
                    self._interpolate(bands, scope.role, *geometry, additive))
            if band:
                scale, count = band
                if additive:
                    lower, upper = center-scale, center+scale
                else:
                    factor = 1+scale if conformal else exp(scale)
                    lower, upper = center/factor, center*factor
                    if conformal:
                        scale = log1p(scale)
                return Estimate(center, max(0., nextafter(lower, -inf)), nextafter(upper, inf),
                                "additive" if additive else "log", scale, count, scope, conformal, False, **provenance)
        return Estimate(center, 0., inf, "uncalibrated", inf, 0, scope, False, shift is None, **provenance)


def campaign_estimates(observations, blocks, fit_identity, pilot):
    """Bind pilot alternatives to the campaign's existing sensitivity rows."""
    format_lane = _parse_format_lane

    if not fit_identity:
        raise ValueError("pilot estimates need the campaign fit identity")
    recipes = pilot.get("recipes", {})
    policy = pilot.get("policy", {})
    if "release_prices" in pilot:
        if "prices" in policy:
            raise ValueError("conflicting pilot price sources")
        policy = dict(policy, prices=pilot["release_prices"])
    lanes = defaultdict(set)
    units = {}
    for block in blocks.values():
        for choice in block.get("choices", ()):
            for n, f in choice["assignment"].items():
                lanes[n, *format_lane(f)[:2]].add(f)
                units[n] = block
        for domain in block.get("relaxed_formats", ()):
            for n, formats in domain.items():
                units[n] = block
                for f in formats:
                    lanes[n, *format_lane(f)[:2]].add(f)
    def scope(n, f):
        family, op, _ = format_lane(f)
        return FitScope(family, op, units[n].get("structure", "dense"), n.rsplit(".", 1)[-1],
                        fit_identity, recipes.get(f, "unknown"))
    def fit(n, s, anchors):
        return B2Curve.fit(n, s.family, "routed_moe" if s.structure == "routed_moe" else "dense",
                           s.activation_contract, {f: observations[n][f] for f in anchors})

    pilots, definitions = [], {}
    for spec in pilot.get("alternatives", ()):
        n, f, anchors = spec["unit"], spec["format"], spec["anchors"]
        definition = frozenset(anchors), spec.get("repeat_sd", 0.)
        if definitions.setdefault((n, f), definition) != definition:
            raise ValueError("conflicting pilot measurement")
        s = scope(n, f)
        if (f not in lanes[n, s.family, s.activation_contract] or s.recipe == "unknown"
                or any(scope(n, a) != s for a in anchors)):
            raise ValueError("pilot crosses a recipe or legal lane")
        curve = fit(n, s, anchors)
        row = observations[n][f]
        require_b2_measurement(row)
        pilots.append(Pilot(units[n]["layer"], spec["split"], s, curve, format_lane(f)[2], row["b2"],
                            spec["resident_bytes"], spec["decision"], spec["option"], spec.get("repeat_sd", 0.)))
    calibration = PilotCalibration(pilots, **policy)
    estimates = {}
    for (n, family, op), formats in lanes.items():
        by_recipe = defaultdict(list)
        for f in formats:
            by_recipe[scope(n, f)].append(f)
        for s, menu in by_recipe.items():
            anchors = {f for f in menu if "b2" in observations.get(n, {}).get(f, {})}
            shaped = all("shape" in observations[n][f] for f in anchors)
            curve = fit(n, s, anchors) if len(anchors) > 1 and shaped else None
            for f in menu:
                q = format_lane(f)[2]
                if curve:
                    estimates[n, f] = calibration.estimate(curve, q, s, units[n]["layer"])
                elif f in anchors:
                    y = observation_lower(observations[n][f])
                    estimates[n, f] = Estimate(y, y, y, "exact", 0., 1, s, True, False)
                else:
                    nearest = min(anchors, key=lambda a: (abs(format_lane(a)[2]-q), a)) if anchors else None
                    prior = observation_lower(observations[n][nearest]) if nearest else 0.
                    rates = [format_lane(a)[2] for a in anchors]
                    outside = not rates or not min(rates) <= q <= max(rates)
                    estimates[n, f] = Estimate(prior, 0., inf, "uncalibrated", inf, 0, s, False, outside,
                                               calibration.coverage_mode)
    return estimates
