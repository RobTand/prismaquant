"""Fit receipt-verified sparse pool costs and price routed triples for planning and release."""
from dataclasses import asdict, dataclass
from math import fsum

import numpy as np

from . import pact_routed_tiered_dp as dp, pact_sparse_surface as select, pqx_dsv41_sparse as layout
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .pact_campaign_prices import SparseReleaseCosts, _validate_doc_routing_evidence
from .pqx_b2_receipts import _VerifiedSparseCost, check
from .pqx_dsv41_contract import measured
from .pqx_dsv41_pool import encode_dsv41_json, need, plan_allows_v11, routed_format

URTQ = "URTQ1"


@dataclass(frozen=True)
class SparsePoolPrices:
    surface: select.Wave0Surface
    observed_b2: dict[int, np.ndarray]
    available_mask: dict[int, np.ndarray]
    planned_b2: dict[int, np.ndarray]
    theta: dict[int, np.ndarray]


def fit_sparse_pool(doc, price_cells, routing_prior_beta):
    """Fit only the frozen anchors and panel. Update theta with the acquired non-fill observations."""
    check.require(isinstance(doc, _VerifiedSparseCost) and DIRECT_ASCII_STRICT.sha256(doc) == doc.verified_sha256,
                  "unbound sparse costs: recompute from the pinned seal and B2 receipts")
    sparse = doc["sparse_evidence"]["seal"]
    plan, evidence = sparse["plan"], doc["evidence"]
    layout.check_sparse_manifest(sparse, plan)
    check.require(bytes_sha256hex(encode_dsv41_json(sparse)) == evidence["pool_manifest_sha256"]
                  and sparse["bound"] == evidence["bound"]
                  and plan["source_tensors_sha256"] == evidence["source_tensors_sha256"]
                  and plan["waves"][0]["b2_probes"] == doc["k_probes"] == evidence["b2"]["probes"],
                  "unbound sparse evidence")
    routed = {x for x in doc["per_unit"] if ".experts." in x}
    routing = _validate_doc_routing_evidence(doc, routed)
    check.require(len(routed) == plan["layers"] * plan["experts"] * 3 and len(routing["stacks"]) == plan["layers"],
                  "sparse expert roster differs from the plan")
    waves = plan["waves"]
    wave = waves[0]
    rungs, anchors = tuple(wave["tier_rungs"]), tuple(wave["anchor_rungs"])
    native = select.native_anchor_rungs(wave["codec_family"], rungs, anchors)
    config = select.SparsePanelConfig(anchors, seed=wave["panel_seed"], price_mode=wave["price_mode"],
                                      routing_prior_beta=routing_prior_beta, b2_probes=wave["b2_probes"])
    fmt = {q: routed_format(plan, layout.rate(q), allow_v11=plan_allows_v11(plan)) for q in rungs if q not in native}
    frozen, observed, acquired, admitted, exposure, fill = [], {}, {}, {}, {}, {}
    for layer in range(plan["layers"]):
        key, stack = str(layer), f"layers.{layer}.ffn.experts"
        record, panel = routing["stacks"][stack], wave["panel"][key]
        experts, projections = tuple(panel["expert_ids"]), tuple(record["projections"])
        common = tuple(map(tuple, doc["sparse_evidence"]["C_0"][key]))
        check.require(list(experts) == record["experts"] and projections == ("down", "gate", "up")
                      and record["cells"] == [[p, fmt[q]] for p, q in common],
                      f"{stack}: routing evidence differs from the panel or C_0")
        states = np.asarray(plan["cell_states"][key])
        acquired[layer] = states != layout.MISSING
        fill[layer] = np.zeros_like(acquired[layer])
        obs = observed[layer] = np.full((3, *states.shape), np.nan)
        obs[:, states == layout.NATIVE] = 0.0
        for ei, e in enumerate(experts):
            expected = {fmt[q] for i, q in enumerate(rungs) if states[ei, i] == layout.ENCODED}
            for pi, role in enumerate(("w2", "w1", "w3")):
                leaf = f"{stack}.{e}.{role}"
                menu = doc["per_unit"][leaf]
                check.require(menu.keys() == expected, f"{leaf}: sparse cells differ from the plan")
                for i, q in enumerate(rungs):
                    if states[ei, i] != layout.ENCODED:
                        continue
                    row = menu[fmt[q]]
                    if row["guard"]["reasons"]:
                        check.require("b2" not in row, f"{leaf}: rejected sparse cell has a score")
                    else:
                        check.require(measured(row.get("b2")), f"{leaf}: missing or invalid sparse score")
                        obs[pi, ei, i] = row["b2"]
        adm = admitted[layer] = np.isfinite(obs)
        span = np.asarray(record["span_exposure"])
        exposure[layer] = span.sum(axis=1)
        expected_common = [(p, q) for pi, p in enumerate(projections) for ri, q in enumerate(rungs)
                           if q in anchors and q not in native and adm[pi, exposure[layer][pi] > 0, ri].all()]
        check.require(common == tuple(expected_common), f"{stack}: inconsistent frozen C_0")
        check.require(all(exposure[layer][pi, ei] == routing["unit_exposure"][f"{stack}.{e}.{role}"]
                          for pi, role in enumerate(("w2", "w1", "w3")) for ei, e in enumerate(experts)),
                      f"{stack}: span exposure differs from the visits")
        panel_ids = set(panel["certainty"] + panel["random"])
        mask = np.array([[e in panel_ids or q in anchors for q in rungs] for e in experts])
        frozen.append(select.Wave0LayerEvidence(
            layer, projections, experts, tuple(record["span_weights"]), span, common, np.asarray(record["span_cell_b2"]),
            np.where(mask, obs, np.nan), mask, adm & mask, tuple(panel["certainty"]), tuple(panel["random"]), native))
    for manifest in waves:
        for unit in manifest["units"]:
            for e, q in unit["fill_cells"]:
                fill[unit["layer"]][e, rungs.index(q)] = True
    surface = select.fit_wave0_surface(frozen, rungs, config)
    prices, available, theta = price_cells(
        surface, observed, acquired, admitted, exposure, price_mode=config.price_mode, fill_mask_by_layer=fill)
    return SparsePoolPrices(surface, observed, available, prices, theta)


def _paired_distortion(menu, rates, distortion):
    """Keep the least favorable span ratio. Compare only complete measured URTQ1 triples."""
    adjusted = distortion.copy()
    for i, low in menu.items():
        for j, high in menu.items():
            if rates[j] > rates[i] and all(a < b for a, b in zip(low, high, strict=True)):
                adjusted[i] = min(adjusted[i], distortion[j] * max(a / b for a, b in zip(low, high, strict=True)))
    return adjusted


def _sparse_rate_menu(doc, prices, policy, planning, *, research=False):
    """Pool URTQ1 sensitivity across rates. Preserve fitted MXL1 prices and separate research arms."""
    surface = prices.surface
    plan = doc["sparse_evidence"]["seal"]["plan"]
    rungs, families = surface.tier_rungs, plan["waves"][0]["codec_family"]
    objective = dp.pooled_objective(policy["solve"])
    encoded = {q: f for q, f in families.items() if f != layout.NATIVE_MXFP4}
    need(encoded == plan.get("codec_family", dict.fromkeys(encoded, URTQ)), "unsupported sparse encoder family")
    distortion = np.array([dp.rate_distortion(layout.rate(q)) if str(q) in encoded else 0. for q in rungs])
    formats = {i: routed_format(plan, layout.rate(q), allow_v11=plan_allows_v11(plan))
               for i, q in enumerate(rungs) if distortion[i]}
    family = np.array([families[str(q)] for q in rungs])
    cubic = [i for i in formats if family[i] == URTQ]
    lattice = family == "MXL1"
    need(cubic or not objective, "flip_mu needs a URTQ1 rung")
    skip = {(u["layer"], e, q) for wave in plan["waves"] for u in wave["units"] for e, q in u["fill_cells"]}
    rows, masks, codecs, exposures = [], [], [], []
    for layer in surface.layers:
        stack = f"layers.{layer}.ffn.experts"
        per_projection = np.asarray(doc["routing_evidence"]["stacks"][stack]["span_exposure"]).sum(axis=1)
        visits = per_projection.sum(axis=0)
        visits = visits / (visits.sum() * len(surface.layers))
        beta = surface.routing_prior_beta
        adjusted = (1 - beta) * per_projection + beta * per_projection.mean(axis=1, keepdims=True)
        states = np.asarray(plan["cell_states"][str(layer)])
        for e, weight in enumerate(visits):
            allowed = prices.available_mask[layer][e].copy()
            if planning:
                missing = states[e] == layout.MISSING
                for i in np.flatnonzero(~missing & ~allowed):
                    missing[:i] &= family[:i] != family[i]
                allowed |= missing
            costs = sum((v[e] * prices.theta[layer][e]) * shape
                        for v, shape in zip(adjusted, surface.s_tilde[layer], strict=True))
            labels = family.tolist()
            if objective or research:
                paired = {}
                for i, fmt in formats.items():
                    if labels[i] == URTQ and prices.available_mask[layer][e, i] and (layer, e, rungs[i]) not in skip:
                        spans = (doc["per_unit"][f"{stack}.{e}.w{w}"][fmt]["span_b2"] for w in (2, 1, 3))
                        paired[i] = tuple(map(fsum, zip(*spans, strict=True)))
                # Each projection pools its own admitted observations. A rejected peer cannot erase those observations.
                levels = []
                for p in range(len(surface.projections)):
                    valid = [i for i in cubic if np.isfinite(prices.observed_b2[layer][p, e, i])
                             and (layer, e, rungs[i]) not in skip] or cubic
                    shapes = surface.s_tilde[layer][p]
                    sensitivity = adjusted[p, e] * prices.theta[layer][e]
                    levels.append(fsum(sensitivity * shapes[i] / distortion[i] for i in valid) / len(valid))
                level = fsum(levels)
                flip = objective["mu"] * weight if objective else 0.
                if objective:
                    pooled = level * _paired_distortion(paired, rungs, distortion) + flip * distortion
                    if lattice.any():
                        need(not flip or level > 0, "MXL1 flip cost needs positive URTQ1 sensitivity")
                        pooled[lattice] = costs[lattice] * (1 + flip / level if flip else 1)
                    costs = pooled
                if research and prices.available_mask[layer][e].any():
                    for q, d in policy.get("mxl1", {}).items():
                        i = rungs.index(int(q))
                        alternative = (level + flip) * d
                        if alternative < costs[i] or not allowed[i]:
                            costs[i], labels[i], allowed[i] = alternative, "MXL1", True
            need(np.isfinite(costs).all() and (costs >= 0).all(), "invalid sparse objective")
            rows.append(costs)
            masks.append(allowed)
            codecs.append(labels)
            exposures.append(weight)
    return np.array(rows), np.array(masks), codecs, exposures


def sparse_release_costs(doc, solve):
    """Price complete triples once. The release solver always binds all three projections to one rung."""
    beta = solve.get("routing_prior_beta", dp.DEFAULT_ROUTING_PRIOR_BETA)
    prices = fit_sparse_pool(doc, select.build_executable_sparse_prices, beta)
    plan = doc["sparse_evidence"]["seal"]["plan"]
    need(not layout.has_native(plan), "MXFP4_NATIVE is unsupported in a release solve")
    surface = prices.surface
    need(tuple(solve["tier_rungs"]) == surface.tier_rungs, "release rungs differ from the sealed sparse menu")
    result = SparseReleaseCosts(doc, per_unit=dict(doc["per_unit"]), not_encoded={})
    del result["sparse_evidence"]
    if not ("codec_family" in plan and "flip_mu" in solve) and all(
            layout.MISSING not in row for rows in plan["cell_states"].values() for row in rows):
        # A census has every raw span. The dense estimator can use all common cells.
        return result

    losses, mask, _, _ = _sparse_rate_menu(doc, prices, {"solve": solve}, False)
    formats = [routed_format(plan, layout.rate(q), allow_v11=plan_allows_v11(plan)) for q in surface.tier_rungs]
    routing = result.pop("routing_evidence")
    stacks, row = {}, 0
    for layer in surface.layers:
        stack = f"layers.{layer}.ffn.experts"
        stacks[stack] = dict(asdict(surface.moments_by_layer[layer]), cells=routing["stacks"][stack]["cells"],
                             monotonicity_inversions=int((np.diff(surface.s_tilde[layer]) > 0).sum()))
        for e, states in enumerate(plan["cell_states"][str(layer)]):
            missing = [f for f, state in zip(formats, states, strict=True) if state == layout.MISSING]
            for w in (1, 2, 3):
                name = f"{stack}.{e}.w{w}"
                if missing:
                    result["not_encoded"][name] = missing
                menu = result["per_unit"][name] = dict(doc["per_unit"][name])
                # Charge the joint loss on down. Gate and up add bytes only.
                for i in np.flatnonzero(mask[row]):
                    fmt = formats[i]
                    menu[fmt] = dict(menu[fmt], b2=float(losses[row, i]) if w == 2 else 0.)
            row += 1
    prior = result["routing_prior"] = dict(schema=dp.ROUTING_PRIOR_SCHEMA, source=dp.ROUTING_PRIOR_SOURCE,
                                          evidence_kind=dp.ROUTING_EVIDENCE_KIND, beta=beta, stacks=stacks)
    if objective := dp.pooled_objective(solve, sparse=True):
        prior["objective"] = objective
    return result
