"""Routed DSV4.1 work and storage. The fleet DAG owns the jobs and their grants."""
from copy import deepcopy
from functools import lru_cache
from itertools import product
from pathlib import Path

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_selective_manifest import NATIVE_MXFP4, manifest_sha256
from .pqx_dsv41_pool import (
    _fmt_name, check, check_shared, dsv41_header, encode_dsv41_json, is_digest, is_sparse_plan,
    load_dsv41_json, make_plan, need, parse_dsv41_json, plan_allows_v11, routed_format,
)

PLAN = "dsv41.dag.v6"
MANIFEST = "dsv41.pool_manifest.v2"
ENCODED, MISSING, NATIVE = "encoded", "not_encoded", "zero_encode_native"
_FROZEN = ("panel", "panel_seed", "anchor_rungs", "tier_rungs", "codec_family", "price_mode", "b2_probes")
require = Contract(ValueError, "DSV4.1 sparse pool: ").require


def rate(q):
    return q // 256 if q % 256 == 0 else q / 256


def routed_unit(box, manifest_pin, source_pin):
    return dict(id=box["unit_id"], kind="experts", layer=box["layer"], expert_ids=box["experts"],
                rates=list(map(rate, box["rates_q256"])), manifest_sha256=manifest_pin,
                source_tensors_sha256=source_pin, predicted_seconds=box["predicted_seconds"])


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
            units.append(routed_unit(box, pin, source_tensors_sha256))
    return units, states


def make_sparse_plan(capture_plan, encode, waves, *, source_tensors_sha256):
    """Build a static v6 pool plan. Only packed URTQ1 and MXL1 cells need encoder work."""
    need(is_digest(source_tensors_sha256), "sparse plan requires the source tensor digest")
    layers, experts = check.integer(capture_plan["layers"], where="layers", minimum=1), encode["experts"]
    need(encode["menus"].keys() == {"head", "attn", "shared", "routed"}, "invalid sparse menus")
    units, states = routed_layout(waves, layers, experts, source_tensors_sha256)
    wave = waves[0]
    families = {q: f for q, f in wave["codec_family"].items() if f != NATIVE_MXFP4}
    need("codec_family" not in encode or encode["codec_family"] == families, "codec_family differs from sparse wave")
    if "MXL1" in families.values():
        encode = dict(encode, codec_family=families)
    fixed = make_plan(capture_plan, dict(encode, experts_per_unit=experts))
    routed = [rate(q) for q in wave["tier_rungs"] if wave["codec_family"][str(q)] != NATIVE_MXFP4]
    need(routed == fixed["menus"]["routed"], "sparse routed menu differs from the encoded rungs")
    for menu in ("head", "shared", "attn"):
        rates = fixed["menus"][menu]
        need(isinstance(rates, list) and rates and len({_fmt_name(r, allow_v11=plan_allows_v11(fixed)) for r in rates}) == len(rates),
             f"invalid sparse pool menu for {menu}")
    return dict(fixed, schema=PLAN, waves=waves, cell_states=states, source_tensors_sha256=source_tensors_sha256,
                units=[u for u in fixed["units"] if u["kind"] != "experts"] + units)


def rebuild_sparse_plan(plan, waves, capture_plan=None):
    encode = dict(experts=plan["experts"], o_groups=plan["groups"], menus=plan["menus"],
                  depth_layers=plan["depth_layers"], allow_v11=plan_allows_v11(plan))
    return make_sparse_plan(plan if capture_plan is None else capture_plan, encode, waves,
                            source_tensors_sha256=plan["source_tensors_sha256"])


def check_sparse_plan(plan, capture_plan):
    expected = rebuild_sparse_plan(plan, plan.get("waves"), capture_plan)
    need(codec.encoded(plan) == codec.encoded(expected), "sparse pool plan differs from selective manifests")
    need(set(plan["waves"][0]["codec_family"].values()) <= {"URTQ1", "MXL1", NATIVE_MXFP4}, "unsupported sparse encoder family")
    for r in plan["menus"]["routed"]:
        routed_format(plan, r, allow_v11=plan_allows_v11(plan))


def check_sparse_manifest(m, plan):
    need(is_sparse_plan(plan) and isinstance(m, dict) and m.get("schema") == MANIFEST and "base_pool" not in m
         and m.get("native_fallback") == [] and m.get("plan") == plan
         and bytes_sha256hex(encode_dsv41_json(m["plan"])) == m["bound"]["plan_sha256"]
         and set(m["units"]) == {u["id"] for u in plan["units"]}, "invalid sparse pool binding")
    check_sparse_plan(plan, plan)
    need(m.get("anchor_candidates") == anchor_candidates(plan) and "C_0" not in m
         and ("native_source" in m) == has_native(plan), "invalid frozen C_0 candidates or native source")


def native_shapes(plan, source, index_sha256):
    """Read each authenticated shard header once. The encoder verifies the tensor bytes as it reads them."""
    need(isinstance(source, dict) and is_digest(index_sha256), "missing native source pins")
    model = Path(source["shared"]["path"])
    record, _ = load_dsv41_json(source["tensors"], plan["source_tensors_sha256"])
    need(record.get("schema") == "dsv41.source_tensors.v1" and record.get("index_sha256") == index_sha256,
         "native source tensor record differs from checkpoint")
    index, _ = load_dsv41_json(model / "model.safetensors.index.json", index_sha256)
    shards, shapes = {}, {}
    for layer, expert, role in product(range(plan["layers"]), range(plan["experts"]), ("w1", "w2", "w3")):
        leaf = f"layers.{layer}.ffn.experts.{expert}.{role}"
        for suffix in (".weight", ".scale"):
            key = leaf + suffix
            file = index["weight_map"].get(key)
            need(file in source["shared"]["shards"] and Path(file).name == file
                 and is_digest(record["shards"].get(file)) and is_digest(record["tensors"].get(key)),
                 f"{key}: missing native tensor or shard digest")
            shards.setdefault(file, []).append(key)
    for file, keys in shards.items():
        header = dsv41_header(model / file)
        for key in keys:
            leaf, suffix = key.rsplit(".", 1)
            dtype, group = ("I8", 2) if suffix == "weight" else ("F8_E8M0", 32)
            row = header.get(key, {})
            shape = row.get("shape")
            need(row.get("dtype") == dtype and isinstance(shape, list) and len(shape) == 2
                 and all(type(d) is int and d > 0 for d in shape), f"{key}: invalid native MXFP4 dtype or shape")
            n, width = shape
            a, b = row["data_offsets"]
            logical = [n, width * group]
            need(logical[1] % 32 == 0 and b - a == n * width and shapes.setdefault(leaf, logical) == logical,
                 f"{key}: native MXFP4 needs two codes per byte and one scale per group of 32")
    check_shared(source["shared"], model)
    return shapes


def expert_file(leaf, rate):
    return f"e{int(leaf.split('.')[4]):03d}-R{int(rate * 256)}.safetensors"


def anchor_candidates(plan):
    """Only the B2 receipts can identify which experts are active for each projection."""
    wave = plan["waves"][0]
    eligible = [q for q in wave["anchor_rungs"] if wave["codec_family"][str(q)] != NATIVE_MXFP4]
    return [[p, q] for p in ("down", "gate", "up") for q in eligible]


def has_native(plan):
    return NATIVE_MXFP4 in plan["waves"][0]["codec_family"].values()


def expert_rate_batch(manifest, unit_id, *, allow_v11=False):
    """Verify a dispatch and recover the exact expert and rate pairs."""
    return _rate_batch(*_index(manifest), unit_id, allow_v11)


def _index(manifest):
    pin = manifest_sha256(manifest)
    require("codec_family" in manifest, "missing codec_family")
    require(manifest["projections_per_expert"] == 3, "wrong projection count")
    return pin, manifest["codec_family"], {u["unit_id"]: u for u in manifest["units"]}


@lru_cache(maxsize=4)
def _validated_manifest(sha256, raw):
    require(bytes_sha256hex(raw) == sha256, "selective manifest SHA-256 mismatch")
    return _index(parse_dsv41_json(raw, "selective manifest"))


def pinned_rate_batch(ref, unit_id, *, allow_v11, plan=None):
    """A cache hit needs both the file pin and byte equality with the previously validated read."""
    raw = Path(ref["path"]).read_bytes()
    return _rate_batch(*_validated_manifest(ref["sha256"], raw), unit_id, allow_v11, plan)


def _rate_batch(pin, families, units, unit_id, allow_v11, plan=None):
    unit = units.get(unit_id)
    require(unit, "missing unit")
    rates = unit["rates_q256"]
    codecs = (plan or {}).get("codec_family", {})
    require(all(families.get(str(q)) == codecs.get(str(q), "URTQ1") for q in rates),
            "unsupported sparse encoder family or unsupported federated codec family")
    labels = {q: routed_format(plan or {}, rate(q), allow_v11=allow_v11) for q in rates}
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
