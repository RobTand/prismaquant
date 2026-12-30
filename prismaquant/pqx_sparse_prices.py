"""Fit executable sparse prices from a pool that passed the receipt checks."""
from dataclasses import dataclass

import numpy as np

from . import pact_sparse_select as select, pqx_dsv41_sparse as layout
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .pact_campaign_prices import _validate_doc_routing_evidence
from .pact_routed_tiered_dp import DEFAULT_ROUTING_PRIOR_BETA
from .pqx_b2_pool import _VerifiedSparseCost, check
from .pqx_dsv41_contract import measured
from .pqx_dsv41_pool import encode_dsv41_json, plan_allows_v11
from .urtq_names import format_urtq_name


@dataclass(frozen=True)
class SparsePoolPrices:
    surface: select.Wave0Surface
    observed_b2: dict[int, np.ndarray]
    available_mask: dict[int, np.ndarray]
    planned_b2: dict[int, np.ndarray]
    theta: dict[int, np.ndarray]


def sparse_pool_prices(doc, *, routing_prior_beta=DEFAULT_ROUTING_PRIOR_BETA):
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
    fmt = {q: format_urtq_name(layout.rate(q), allow_v11=plan_allows_v11(plan)) for q in rungs if q not in native}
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
    prices, available, theta = select.build_executable_sparse_prices(
        surface, observed, acquired, admitted, exposure, price_mode=config.price_mode, fill_mask_by_layer=fill)
    return SparsePoolPrices(surface, observed, available, prices, theta)
