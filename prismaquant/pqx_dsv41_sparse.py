"""Routed DSV4.1 work and storage. The fleet DAG owns the jobs and their grants."""
from copy import deepcopy
from itertools import product

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_sparse_select import NATIVE_MXFP4, manifest_sha256

PLAN = "dsv41.dag.v6"
MANIFEST = "dsv41.pool_manifest.v2"
ENCODED, MISSING, NATIVE = "encoded", "not_encoded", "zero_encode_native"
_FROZEN = ("panel", "panel_seed", "anchor_rungs", "tier_rungs", "codec_family", "price_mode", "b2_probes")
require = Contract(ValueError, "DSV4.1 sparse pool: ").require


def rate(q):
    return q // 256 if q % 256 == 0 else q / 256


def routed_layout(waves, layers, experts, source_tensors_sha256):
    """Expand validated boxes once. Rows follow panel expert_ids and columns follow tier_rungs."""
    require(isinstance(waves, list) and waves, "missing Wave-0 manifest")
    units, states = [], {}
    for wave, manifest in enumerate(waves):
        pin = manifest_sha256(manifest)
        require(manifest["wave"] == wave and manifest["projections_per_expert"] == 3, "wave order or projection count")
        require("codec_family" in manifest and all(manifest[k] == waves[0][k] for k in _FROZEN),
                "a wave changed the frozen Wave-0 contract")
        if wave == 0:
            require(set(manifest["panel"]) == set(map(str, range(layers))), "panel layers differ from the capture")
            require(any(manifest["codec_family"][str(q)] != NATIVE_MXFP4 for q in manifest["anchor_rungs"]),
                    "rate-shape fitting needs an encoded anchor")
            cols = {q: i for i, q in enumerate(manifest["tier_rungs"])}
            initial = [NATIVE if manifest["codec_family"][str(q)] == NATIVE_MXFP4 else MISSING for q in cols]
            for layer, panel in manifest["panel"].items():
                require(panel["expert_ids"] == list(range(experts)), f"layer {layer}: incomplete DSV4.1 expert roster")
                states[layer] = [initial.copy() for _ in panel["expert_ids"]]
        for box in manifest["units"]:
            name, layer = box["unit_id"], box["layer"]
            for e, q in product(box["experts"], box["rates_q256"]):
                row = states[str(layer)][e]
                require(row[cols[q]] == MISSING, f"{name}: duplicate or native cell {(e, q)}")
                row[cols[q]] = ENCODED
            units.append(dict(id=name, kind="experts", layer=layer, expert_ids=box["experts"],
                              rates=list(map(rate, box["rates_q256"])), manifest_sha256=pin,
                              source_tensors_sha256=source_tensors_sha256, predicted_seconds=box["predicted_seconds"]))
    return units, states


def expert_file(leaf, rate):
    return f"e{int(leaf.split('.')[4]):03d}-R{int(rate * 256)}.safetensors"


def common_anchors(plan, cells, *, layer=None):
    """Freeze the encoded projection-rungs that passed every expert guard in Wave 0."""
    from .pqx_spec import resolve_moe_expert_role

    wave = plan["waves"][0]
    eligible = {q for q in wave["anchor_rungs"] if wave["codec_family"][str(q)] != NATIVE_MXFP4}
    layers = wave["panel"] if layer is None else [str(layer)]
    common = {l: set(product(("down", "gate", "up"), eligible)) for l in layers}
    for leaf, r, admitted in cells:
        if not admitted and ".ffn.experts." in leaf:
            common[leaf.split(".")[1]].discard((resolve_moe_expert_role(leaf)[2], int(r * 256)))
    require(all(common.values()), "no common encoded anchor for rate-shape fitting")
    return {l: [list(c) for c in sorted(group)] for l, group in common.items()}


def expert_rate_batch(manifest, unit_id):
    """One batch for a worker. Each entry identifies one rate of its v2 routed expert work manifest."""
    from .dag_federated_contracts import fed_format_urtq_name
    from .dag_federated_protocol_v2 import EXPERT_ROLE_ORDER, validate_rate_menu

    pin = manifest_sha256(manifest)
    unit = next((u for u in manifest["units"] if u["unit_id"] == unit_id), None)
    require(unit and manifest["projections_per_expert"] == len(EXPERT_ROLE_ORDER), "missing unit or wrong projection count")
    rates = unit["rates_q256"]
    require(all(manifest.get("codec_family", {}).get(str(q), "URTQ1") == "URTQ1" for q in rates),
            "unsupported federated codec family")
    labels = dict(zip(rates, map(fed_format_urtq_name, validate_rate_menu(list(map(rate, rates)))), strict=True))
    kinds = {tuple(cell): kind for kind, pairs in unit["cells_by_kind"].items() for cell in pairs}
    jobs = [dict(layer=unit["layer"], expert=e, rate_q256=q, rate_label=labels[q], provenance=kinds[e, q])
            for e, q in product(unit["experts"], rates)]
    return dict(kind="EXPERT_RATE_ENCODE", operation="routed_moe_encode", manifest_sha256=pin, unit_id=unit_id,
                predicted_seconds=unit["predicted_seconds"], jobs=jobs)


def unit_from_expert_rate_batch(manifest, batch):
    """Recover the exact packed unit. A partial, repeated, reordered or foreign cell invalidates the batch."""
    require(isinstance(batch, dict) and codec.encoded(batch) == codec.encoded(expert_rate_batch(manifest, batch.get("unit_id"))),
            "federated batch differs from the selective manifest")
    return deepcopy(next(u for u in manifest["units"] if u["unit_id"] == batch["unit_id"]))
