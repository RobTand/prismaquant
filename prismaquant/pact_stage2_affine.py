"""Fit an isolated, uniform block latency inside one measured Stage 2 cell."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt
from statistics import mean, stdev

from scipy.stats import t as student_t

from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .io_engine import ordered_io_windows
from .pact_continuous_surface import continuous_domain


PIN_READERS = 4  # Threads of one evidence walk, and the groups whose pins it can hold ahead.


@contextmanager
def read_ahead(read, groups):
    """Iterate over ``take`` for each group of pins, in order: ``take(i)`` is ``read(group[i])``, read on a pool thread.

    A failed read raises at its ``take``, thus where a serial walk reads that pin."""
    def submit(pool, group):
        futures = [pool.submit(read, pin) for pin in group]
        return lambda: lambda i: futures[i].result()
    with closing(ordered_io_windows(groups, submit, PIN_READERS)) as windows:
        yield (take for _, take in windows)


def affine_cell(module, phase, *, family, structure, activation_contract, launches, columns, role_order, role_rows):
    return dict(module=module, phase=phase, family=family, structure=structure, activation_contract=activation_contract,
                launch=list(launches[phase]), columns=columns, role_order=list(role_order), role_rows=list(role_rows))


CELL_FIELDS = ("family", "structure", "activation_contract", "launches", "columns", "role_order", "role_rows")


def arm_cell(module, phase, op):
    cell = affine_cell(module, phase, **{field: op[field] for field in CELL_FIELDS})
    k = (op.get("reference_scale_group_k") or (None,))[0] or op.get("default_scale_group_k")
    if k not in (None, 16):
        cell["scale_group_k"] = k
    return cell


def uniform_arm(op):
    rates = op["reference_rungs"]
    groups = op.get("reference_scale_group_k", (None,) * len(rates))
    return len(set(zip(rates, groups, strict=True))) == 1


def affine_observation(request, op, rows, layout, trial_refs, ms):
    if (layout != "uniform" or op["family"] != request["family"]
            or op["activation_contract"] != request["activation_contract"] or not uniform_arm(op)):
        raise ValueError("affine latency requires a uniform arm in the requested family and activation contract")
    name, phase = request["module"], request["phase"]
    ab = [(r["A"]["isolated"][name] + r["B"]["isolated"][name]) / 2 for r in rows]
    n = len(ab)
    if n < 8 or not all(isfinite(x) for x in ab):
        raise ValueError("invalid paired trial population")
    half = float(student_t.ppf(0.975, n - 1)) * stdev(ab) / sqrt(n)
    return (arm_cell(name, phase, op),
            dict(q256=op["reference_rungs"][0], ms=ms, ci95_halfwidth_ms=half,
                 trials_sha256=[r["sha256"] for r in trial_refs]))


def replay_affine_prices(records, receipt, evidence, synchronous, qualified_grids):
    """Reconstruct each labeled arm from its census and paired trials before pricing it."""
    from .pact_cpu_placement import require_single_l3

    by_arm = defaultdict(list)
    fitted = []
    for record in records:
        cell = record["cell"]
        if cell["scope_sha256"] != receipt.scope_digest:
            raise ValueError("affine timing scope differs")
        for arm, anchor in record["anchors"].items():
            by_arm[arm].append((cell, anchor))
    arms = {key.split("/")[1] for key in receipt.evidence if key.startswith("census/")}
    roster, degree = sorted(arms | by_arm.keys()), receipt.scope.tensor_parallel
    suffixes = [f"/rank-{rank}" for rank in range(degree)] if degree > 1 else [""]
    pin_keys = [[f"{kind}/{arm}{s}" for kind in ("census", "trials") for s in suffixes] if arm in by_arm
                else [f"census/{arm}{suffixes[0]}"] for arm in roster]
    with read_ahead(evidence, pin_keys) as takes:
        for arm, keys, take in zip(roster, pin_keys, takes):
            claims = by_arm.get(arm, [])
            first = take(0)
            if first["placement"]["layout"] == "uniform":
                by_module = {op["modules"][0]: op for op in first["operators"].values()}
                for record in records:
                    cell = record["cell"]
                    op = by_module.get(cell["module"])
                    if not op or op["family"] != cell["family"] or not uniform_arm(op):
                        continue
                    rates = [anchor["q256"] for anchor in record["anchors"].values()]
                    if (min(rates) <= op["reference_rungs"][0] <= max(rates)
                            and arm_cell(cell["module"], cell["phase"], op) | {"scope_sha256": receipt.scope_digest} == cell
                            and arm not in record["anchors"]):
                        raise ValueError(f"compatible measured affine arm {arm} omitted")
            if not claims:
                continue
            ranks, pins, operators = [], [], []
            for rank, (cid, tid) in enumerate(zip(keys[:degree], keys[degree:], strict=True)):
                census, trials = take(rank), take(degree + rank)
                if census["arm"] != arm or census["rank"] != rank or trials["census_sha256"] != receipt.evidence[cid].sha256:
                    raise ValueError("affine trial and census differ")
                require_single_l3(census.get("isolated_cpu_placement", []))
                if census["placement"]["layout"] != "uniform":
                    raise ValueError("affine timing requires a uniform arm")
                operators.append({op["modules"][0]: op for op in census["operators"].values()})
                pins.append({"sha256": receipt.evidence[tid].sha256})
                grouped = defaultdict(list)
                for row in trials["rows"]:
                    grouped[row["phase"]].append(row)
                ranks.append(grouped)
            for cell, anchor in claims:
                name, phase = cell["module"], cell["phase"]
                draws = []
                for rep, batch in enumerate(zip(*(rank[phase] for rank in ranks), strict=True)):
                    if any(r["rep"] != rep for r in batch):
                        raise ValueError("affine trial order differs")
                    draws.append({side: {"isolated": {name: max(r[side]["isolated"][name] for r in batch)}} for side in ("A", "B")})
                ms = mean(r[s]["isolated"][name] for r in draws for s in ("A", "B"))
                for rank_ops in operators:
                    actual_cell, actual_anchor = affine_observation(cell, rank_ops[name], draws, "uniform", pins, ms)
                    if (actual_cell | {"scope_sha256": receipt.scope_digest} != cell or actual_anchor != anchor
                            or ms != synchronous[arm][phase][name]):
                        raise ValueError("affine observation differs from sealed paired trials or geometry")
    for record in records:
        cell = record["cell"]
        model = AffineLatency.fit(cell, record["anchors"].values(), **record["tolerance"])
        if any(k in record and record[k] != v for k, v in model.residuals().items()):
            raise ValueError("affine residual differs from sealed paired trials")
        grid = sorted(qualified_grids[codec.sha256(cell)])
        if not all(a["q256"] in grid for a in model.anchors):
            raise ValueError("a latency anchor is outside its qualified launch or rank geometry")
        fitted.append(dict(record, prices=[model.price(q) for q in grid
                           if model.anchors[0]["q256"] <= q <= model.anchors[-1]["q256"]]))
    return fitted


@dataclass(frozen=True)
class AffineLatency:
    cell: dict
    anchors: tuple
    intercept: float
    slope: float
    max_residual_ms: float
    max_held_out_residual_ms: float

    def residuals(self):
        return dict(max_fitted_residual_ms=self.max_residual_ms, max_held_out_residual_ms=self.max_held_out_residual_ms)

    @classmethod
    def fit(cls, cell, observations, *, abs_tol_ms, rel_tol, ci_scale):
        domain = continuous_domain(cell["family"], cell["structure"], cell["activation_contract"])
        if (not all(type(x) in (float, int) and isfinite(x) and x >= 0
                    for x in (abs_tol_ms, rel_tol, ci_scale)) or not is_sha256hex(cell["scope_sha256"])
                or not cell["module"] or not cell["phase"] or len(cell["launch"]) != 2):
            raise ValueError("invalid affine latency scope or tolerances")
        anchors = sorted(observations, key=lambda a: a["q256"])
        if len(anchors) < 3 or len({a["q256"] for a in anchors}) != len(anchors):
            raise ValueError("affine verification needs two endpoints and a distinct interior observation")
        sources = set()
        for a in anchors:
            times = a["ms"], a["ci95_halfwidth_ms"]
            pins = a["trials_sha256"]
            if (type(a["q256"]) is not int or a["q256"] not in domain.rates
                    or not all(type(v) in (float,int) and isfinite(v) for v in times)
                    or times[0] <= 0 or times[1] < 0 or not isinstance(pins, (list,tuple)) or not pins
                    or not all(is_sha256hex(p) for p in pins) or len(set(pins)) != len(pins)
                    or sources.intersection(pins)):
                raise ValueError("invalid or reused latency anchor evidence")
            sources.update(pins)
        lo, hi = anchors[0], anchors[-1]
        if hi["ms"] < lo["ms"]:
            raise ValueError("negative endpoint latency slope")
        held_out = 0.
        for a in anchors[1:-1]:
            t = (a["q256"] - lo["q256"]) / (hi["q256"] - lo["q256"])
            pred = lo["ms"] + t * (hi["ms"] - lo["ms"])
            residual = abs(pred-a["ms"])
            # A/B draws pair only within an arm. Combine independent t half-widths at their full scale or higher.
            margin = max(1, ci_scale) * hypot((1-t) * lo["ci95_halfwidth_ms"], a["ci95_halfwidth_ms"],
                                              t * hi["ci95_halfwidth_ms"])
            if residual + margin > max(abs_tol_ms, rel_tol * a["ms"]):
                raise ValueError(f"R{a['q256']} held-out latency residual {residual} ms plus {margin} ms exceeds tolerance")
            held_out = max(held_out, residual)
        # Fit OLS only after every interior anchor passes the independent endpoint fit.
        count = len(anchors)
        x = fsum(a["q256"] for a in anchors)/count
        y = fsum(a["ms"] for a in anchors)/count
        slope = fsum((a["q256"]-x)*(a["ms"]-y) for a in anchors)/fsum((a["q256"]-x)**2 for a in anchors)
        intercept = y-slope*x
        if slope < 0 or intercept+slope*lo["q256"] <= 0:
            raise ValueError("affine fit has negative slope or nonpositive latency")
        fitted = max(abs(a["ms"] - (intercept + slope * a["q256"])) for a in anchors)
        return cls(deepcopy(cell), tuple(deepcopy(anchors)), intercept, slope, fitted, held_out)

    def price(self, q):
        domain = continuous_domain(self.cell["family"], self.cell["structure"], self.cell["activation_contract"])
        if (type(q) is not int or q not in domain.rates
                or not self.anchors[0]["q256"] <= q <= self.anchors[-1]["q256"]):
            raise ValueError(f"R{q} outside measured or legal latency domain")
        measured = next((a for a in self.anchors if a["q256"] == q), None)
        return dict(latency_ms=measured["ms"] if measured else self.intercept+self.slope*q,
                    latency_source="measured" if measured else "affine_verified",
                    cell=self.cell, q256=q, anchor_sha256=codec.sha256(self.anchors),
                    trials_sha256=[p for a in self.anchors for p in a["trials_sha256"]],
                    **self.residuals())
