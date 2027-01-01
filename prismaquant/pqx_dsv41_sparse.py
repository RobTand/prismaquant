"""Routed DSV4.1 work and storage. The fleet DAG owns the jobs and their grants."""
from copy import deepcopy
from functools import lru_cache
from itertools import product
from pathlib import Path

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_selective_manifest import NATIVE_MXFP4, manifest_sha256
from .pqx_dsv41_pool import (
    _fmt_name, check, check_shared, dsv41_header, encode_dsv41_json, is_digest, is_probe_plan, is_sparse_plan,
    load_dsv41_json, make_plan, menu_of, need, parse_dsv41_json, plan_allows_v11, rate, routed_format,
)

PLAN = "dsv41.dag.v6"
MANIFEST = "dsv41.pool_manifest.v2"
ENCODED, MISSING, NATIVE = "encoded", "not_encoded", "zero_encode_native"
SEED_CODE = "prior_seed_code_sha256"  # In ``bound`` of a pool with seeded units: one digest of the encoder identities that made them.
_FROZEN = ("panel", "panel_seed", "anchor_rungs", "tier_rungs", "codec_family", "price_mode", "b2_probes")
require = Contract(ValueError, "DSV4.1 sparse pool: ").require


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


def winner_unit(box, manifest_pin, source_pin):
    """The pool unit of one box of winners. ``rates`` is the union over its experts. A seed names the record that holds its cells."""
    rates = sorted({q for qs in box["expert_rates"].values() for q in qs})
    unit = dict(id=box["unit_id"], kind="experts", layer=box["layer"], expert_ids=sorted(map(int, box["expert_rates"])), rates=list(map(rate, rates)),
                expert_rates=box["expert_rates"], manifest_sha256=manifest_pin, source_tensors_sha256=source_pin)
    return unit | (dict(seed=dict(path=box["path"], sha256=box["sha256"])) if "sha256" in box else dict(predicted_seconds=box["predicted_seconds"]))


def seed_record(unit, codes, capture_sha256):
    """The record behind the seed of ``unit``, from its job or from a sealed pool. A routed unit has the digest of its source tensors, and the record must
    name the same one. A dense unit has none, because the prior B2 binds the source of its pool."""
    pin, source = unit["seed"], unit.get("source_tensors_sha256")
    r, _ = load_dsv41_json(**pin)
    pooled = r.get("schema") == "dsv41.pool_unit.v2"
    need(pooled or r.get("schema") == "dsv41.encode_unit.v1", f"{pin['path']}: not a unit record")
    need(r.get("env", {}).get("WSC_HOST", r["host"]) == r["host"], f"{pin['path']}: another producer host")
    code = r["code_sha256"] if "code_sha256" in r else r["bind"]["manifest_sha256"]  # A pool of one encoder names it only in the bind.
    need(code in codes and "verified" not in r and r["job"]["exit"] == 0
         and (r["bind"]["capture_manifest_sha256"] if pooled else r["capture"]["sha256"]) == capture_sha256, f"{pin['path']}: another encoder, capture or job")
    need(source is None or r.get("unit", {}).get("source_tensors_sha256") == source, f"{pin['path']}: the seed does not name the source tensors of this campaign")
    return dict(r, code_sha256=code)


def make_probe_plan(capture_plan, encode, dense_seeds, manifest=None, *, source_tensors_sha256):
    """The v6 pool plan of a probe campaign (#6661). The prior seed supplies the head and the dense units.

    ``manifest`` has the routed winners. It is ``None`` before the selection."""
    need(is_digest(source_tensors_sha256), "sparse plan requires the source tensor digest")
    fixed = make_plan(capture_plan, dict(encode, experts_per_unit=encode["experts"]))
    need("codec_family" in fixed and "numeric_contract" in fixed, "a probe plan needs codec_family and allow_v11")
    dense = [u for u in fixed["units"] if u["kind"] != "experts"]
    need(dense_seeds.keys() == {u["id"] for u in dense}, "the prior seed needs the head and each dense unit")
    units = [dict(u, seed=dict(dense_seeds[u["id"]])) for u in dense]
    if manifest is not None:
        pin = manifest_sha256(manifest)
        need(manifest["codec_family"] == fixed["codec_family"] and list(map(rate, manifest["tier_rungs"])) == fixed["menus"]["routed"],
             "the winners have another routed menu")
        units += [winner_unit(box, pin, source_tensors_sha256) for box in (*manifest["seeds"], *manifest["units"])]
        need(all(u["layer"] < fixed["layers"] and u["expert_ids"][-1] < fixed["experts"] for u in units if u["kind"] == "experts"), "a winner outside the model")
    return dict(fixed, schema=PLAN, probe_wave=manifest, source_tensors_sha256=source_tensors_sha256, units=units)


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
    return make_sparse_plan(plan if capture_plan is None else capture_plan, _encode_of(plan), waves,
                            source_tensors_sha256=plan["source_tensors_sha256"])


def _encode_of(plan):
    return dict(experts=plan["experts"], o_groups=plan["groups"], menus=plan["menus"],
                depth_layers=plan["depth_layers"], allow_v11=plan_allows_v11(plan))


def rebuild_probe_plan(plan, manifest, capture_plan=None):
    seeds = {u["id"]: u["seed"] for u in plan["units"] if u["kind"] != "experts"}
    return make_probe_plan(plan if capture_plan is None else capture_plan, dict(_encode_of(plan), codec_family=plan["codec_family"]), seeds, manifest,
                           source_tensors_sha256=plan["source_tensors_sha256"])


def release_roster(release, plan):
    """The digest of each logical unit of a release with its source, its slice and the full menu of the physical pool."""
    from .pqx_topology import pool_roster_sha256

    sources, experts = release["source_keys"].keys(), release["expert_units"].keys()
    need(sources.isdisjoint(experts) and sources | experts == release["units"].keys(), "inconsistent release roster")
    menus = {}
    for name in release["units"]:
        block, routed, _ = name.partition(".experts.")
        block = block + ".experts" if routed else name
        if block not in menus:
            rates = menu_of("head" if name == "lm_head" else name, plan["menus"])
            menus[block] = [routed_format(plan if routed else {}, r, allow_v11=plan_allows_v11(plan)) for r in sorted(rates)]
    return pool_roster_sha256(
        *(release[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")), menus)


def check_sparse_plan(plan, capture_plan):
    probe = is_probe_plan(plan)
    expected = rebuild_probe_plan(plan, plan["probe_wave"], capture_plan) if probe else rebuild_sparse_plan(plan, plan.get("waves"), capture_plan)
    need(codec.encoded(plan) == codec.encoded(expected), "sparse pool plan differs from selective manifests")
    families = (plan if probe else plan["waves"][0])["codec_family"]
    need(set(families.values()) <= {"URTQ1", "MXL1", NATIVE_MXFP4}, "unsupported sparse encoder family")
    for r in plan["menus"]["routed"]:
        routed_format(plan, r, allow_v11=plan_allows_v11(plan))


def check_sparse_manifest(m, plan):
    need(is_sparse_plan(plan) and isinstance(m, dict) and m.get("schema") == MANIFEST and "base_pool" not in m
         and m.get("native_fallback") == [] and m.get("plan") == plan
         and bytes_sha256hex(encode_dsv41_json(m["plan"])) == m["bound"]["plan_sha256"]
         and set(m["units"]) == {u["id"] for u in plan["units"]}, "invalid sparse pool binding")
    check_sparse_plan(plan, plan)
    fleet = m.get("fleet", {})
    need(isinstance(fleet, dict) and all(isinstance(x, str) and x for row in fleet.items() for x in row) and bool(fleet) is ("fleet" in m), "invalid producer fleet")
    if is_probe_plan(plan):
        need(plan["probe_wave"] is not None and fleet and not {"anchor_candidates", "C_0", "native_source"} & m.keys(), "a pool of probe winners names its producer fleet and has no anchor")
    else:
        need(m.get("anchor_candidates") == anchor_candidates(plan) and "C_0" not in m
             and ("native_source" in m) == has_native(plan), "invalid frozen C_0 candidates or native source")
    seed = m.get("prior_seed")
    need(any("seed" in u for u in plan["units"]) == (seed is not None) == (SEED_CODE in m["bound"]), "the seeded units have no prior_seed record")
    if seed is not None:
        codes = seed.get("code_sha256")
        need(seed.keys() == {"manifest_sha256", "code_sha256"} and is_digest(seed["manifest_sha256"]) and isinstance(codes, list) and codes
             and all(map(is_digest, codes)) and codes == sorted(set(codes)) and m["bound"][SEED_CODE] == codec.sha256(codes), "invalid prior_seed record")


def unit_codes(m, unit):
    """The encoder identities that may have made ``unit`` of a sparse pool: that of this campaign, or one of the prior seed."""
    return m["prior_seed"]["code_sha256"] if "seed" in unit else [m["bound"]["manifest_sha256"]]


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
    return not is_probe_plan(plan) and NATIVE_MXFP4 in plan["waves"][0]["codec_family"].values()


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


def pinned_winner_unit(ref, unit_id, source_pin):
    """The unit that a pinned manifest of winners gives to the encoder."""
    pin, _, units = _validated_manifest(ref["sha256"], Path(ref["path"]).read_bytes())
    require(unit_id in units, "missing unit")
    return winner_unit(units[unit_id], pin, source_pin)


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
