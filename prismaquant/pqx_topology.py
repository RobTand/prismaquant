"""Rank placement and served fixed bytes of a PQX release on one or two machines.

The ``release`` block of a model profile declares what splits. This module applies it to the units and the fixed tensors
of a Stage 0 plan. TP2 and EP2 both run at tensor parallel degree 2. EP2 gives each rank whole experts instead of shards.
"""
from fractions import Fraction
from math import prod

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT

check = Contract(ValueError, "PQX topology: ")
#: ``{topology: (ranks, tensor_parallel)}``.
TOPOLOGIES = {"tp1": (1, 1), "tp2": (2, 2), "ep2": (2, 2), "pp2": (2, 1)}


def topology_degree(spec):
    """The ``tensor_parallel`` that a Stage 0 spec must state. A spec without a topology has one rank."""
    name = spec.get("release_topology", "tp1")
    check.require(type(name) is str and name in TOPOLOGIES, f"unknown topology {name!r}")
    return TOPOLOGIES[name][1]


def pipeline_stages(text, count, release, head):
    """Two equal stages. Each layer reads the KV of the last source layer at or below it, so a stage starts at a source layer."""
    cut = count // 2
    check.require(count % 2 == 0 and cut in text.get(release.kv_source_layers, ()), f"no KV source layer starts a stage at layer {cut}")
    return dict(stages=[dict(layers=list(range(cut))), dict(layers=list(range(cut, count)), **dict(lm_head=True) if head else {})])


def place_units(units, routed, grouped, release, topology, experts):
    """Give each unit its shard axis or its owner rank. A unit without either is on every rank. PP2 owners come from the stages."""
    ranks, degree = TOPOLOGIES[topology]
    if degree == 1:
        return
    for name, unit in units.items():
        item, total = (routed[name]["expert"], experts) if topology == "ep2" and name in routed else grouped.get(name, (None, None))
        if item is not None:
            check.require(total % ranks == 0, f"{name}: {total} parts do not split over {ranks} ranks")
            unit["rank"] = item * ranks // total
        elif axis := release.tp_axes.get(name.rpartition(".")[2]):
            check.require(unit["in_features" if axis == "row" else "out_features"] % ranks == 0, f"{name}: uneven {axis} shard")
            unit["tp_axis"] = axis


def unit_shard_shape(unit, topology):
    """``(in_features, out_features)`` of a unit on one of its ranks."""
    n, axis = TOPOLOGIES[topology][1], unit.get("tp_axis")
    return unit["in_features"] // (n if axis == "row" else 1), unit["out_features"] // (n if axis == "column" else 1)


MX_TOKEN = "dsv41_native_mx_v1"


def native_wkv(must_understand):
    """Stage 0 checks producer support before testing the pinned reader's separate MX contract."""
    if MX_TOKEN not in must_understand:
        return False
    from . import pqx_runtime

    mx = getattr(pqx_runtime.contract_v2(), "DSV41_NATIVE_CONTRACT", {})
    fmt = "mxfp8_32x32"
    check.require(mx.get("schema") == "vllm_pqx.dsv41_native.v1" and mx.get("capability_token") == MX_TOKEN
                  and "sm_121a" in mx.get("targets", ()) and mx.get("routes", {}).get(fmt) == "native"
                  and mx.get("planes", {}).get(fmt) == ("F8_E4M3[N,K]", "F8_E8M0[N/32,K/32]"),
                  "the pinned runtime lacks mxfp8_32x32 for engram.wkv")
    return True


def fixed_conversions(sizes, pairs, must_understand):
    """The same widening decisions drive the budget and the fixed tensor copy plan.

    Stage 0 validates producer tokens first. Only a pinned reader with the named role
    can keep a source pair. A preserved pair has two ordinary fixed tensor owners.
    """
    preserve = native_wkv(must_understand)
    widened = {}
    for key in sizes.keys() & pairs.keys():
        desc = pairs[key]
        check.require(desc.scale_key in sizes, f"{key}: missing fixed scale")
        if preserve and key.endswith(".engram.wkv.weight"):
            check.require(desc.scale_key == key.removesuffix("weight") + "scale"
                          and (desc.weight_dtype, desc.scale_dtype, desc.block_shape, desc.scale_direction)
                          == ("F8_E4M3", "F8_E8M0", (32, 32), "multiply"), f"{key}: expected mxfp8_32x32")
        else:
            widened[key] = desc
    return widened, {d.scale_key for d in widened.values()}


def served_fixed_bytes(sizes, header, pairs, scales, release, topology):
    """``{tensor: (artifact bytes, bytes on each owner rank)}``. Only widened pairs lose their scales."""
    out, degree = {}, TOPOLOGIES[topology][1]
    for key, size in sizes.items():
        shape = list(pairs[key].logical_shape) if key in pairs else header[key]["shape"]
        wire = 0 if key in scales else 2 * prod(shape) if key in pairs else size
        split = degree if key.endswith(release.fixed_split) else 1
        check.require(split == 1 or shape[0] % split == 0, f"{key}: uneven fixed shard")
        out[key] = wire, wire // split
    return out


def kv_layout(text, count, release, topology):
    """Logical records for each rank. The engine also needs page padding, state and a null block."""
    ranks, degree = TOPOLOGIES[topology]
    latent, key = release.kv_record_bytes
    ratios, sources, span = text["compress_ratios"], text[release.kv_source_layers], count if degree == ranks else count // ranks
    layers = [range(count) if degree == ranks else range(r * span, (r + 1) * span) for r in range(ranks)]
    token = [sum(Fraction(latent + key, ratios[s]) for s in sources if s in own) for own in layers]
    check.require(all(n.denominator == 1 for n in map(Fraction, token)), "fractional KV bytes for a token")
    return dict(bytes_per_context_token=[int(n) for n in token], window_bytes_per_sequence=[len(own) * text["sliding_window"] * latent for own in layers])


def v1_cache_bytes(pages, tokens, sequences):
    """V1 SlidingWindowManager charges one extra block for alignment. Each request has one compressor state."""
    sliding = min(pages["max_sliding_blocks"], -(-tokens // pages["sliding_block_tokens"]) + 1)
    blocks = -(-tokens // pages["block_tokens"]) + pages["sliding_groups"] * sliding + 1
    return (sequences * blocks + 1) * pages["block_bytes"]


def pool_roster_sha256(config_sha256, index_sha256, units, sources, rows, routed, menus):
    """The identity of what a render pool holds: the checkpoint, each unit with its shape and source, and the menu of each block. It does
    not depend on the topology, so one pool and its B2 receipts serve the plans of all topologies."""
    return DIRECT_ASCII_STRICT.sha256(dict(
        config=config_sha256, index=index_sha256, shapes={n: [u["out_features"], u["in_features"]] for n, u in units.items()},
        sources=sources | {n: r["tensor"] for n, r in routed.items()}, rows=rows, menus=menus))


def check_roster(plan, topology):
    """The saved roster digest of a plan is that of its own units, sources and rows and of the menus of its topology document."""
    check.require(plan["roster_sha256"] == pool_roster_sha256(
        *(plan[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
        {b["module"]: [f for _, f in b["candidate_formats"]] for b in topology["blocks"]}), "the plan or its menus differ from the roster digest")


def check_expert_owners(units, roles, topology):
    """Each stack has the experts 0 to E - 1, and each expert is on the ranks that the topology gives it: a shard on every rank for TP2,
    one rank of two equal ranges for EP2, one stage for the whole stack for PP2, the only rank for TP1."""
    ranks, _ = TOPOLOGIES[topology]
    stacks = {}
    for name, (stack, expert, _) in roles.items():
        unit = units[name]
        stacks.setdefault(stack, {}).setdefault(expert, set()).add((unit.get("rank"), unit.get("tp_axis") is not None, "ranks" in unit))
    for stack, experts in stacks.items():
        n, stage = len(experts), next(iter(experts[min(experts)]))[0] if topology == "pp2" else None
        check.require(sorted(experts) == list(range(n)) and all(placed == {(
            e * ranks // n if topology == "ep2" else stage, topology == "tp2", False)} for e, placed in experts.items())
            and (topology != "ep2" or n % ranks == 0) and (topology != "pp2" or type(stage) is int),
            f"{stack}: the experts are not placed as {topology} places them")


def artifact_contract(sizes, pairs, scales, release, topology):
    """What the exporter must write: the config values that the runtime reads, the fixed tensors that change, and the MoE boundary token."""
    names = {}
    for key in sizes.keys() - scales:
        name = next((key.removesuffix(a) + b for a, b in release.fixed_names if key.endswith(a)), key)
        if name != key or key in pairs:
            names[key] = dict(name=name, dtype="BF16") if key in pairs else dict(name=name)
    return dict(config=dict(architectures=[release.architecture], tie_word_embeddings=False, text_config=dict(tie_word_embeddings=False)),
                fixed_tensors=dict(sorted(names.items())), moe_boundary=dict(release.moe_boundaries)[topology])


def mxl1_rank_bytes(unit, rate, ranks, *, runtime=None):
    """Charge the actual local exception count. Only a routed trellis occupies a slab slot."""
    from .mxl1 import layout_for, linear_bytes

    k, n = unit["in_features"], unit["out_features"]
    info = unit.get("mxl1")
    full = layout_for(k, n, rate, info)
    axis = unit.get("tp_axis", "replicated")
    routed = unit["structure"] == "routed_moe"
    if runtime:
        wire = runtime.mxl1_leaf_bytes(k, n, rate, span=info["span"], exceptions=info["exceptions"], routed=routed, wire=True)
        check.require(wire == full.disk_bytes, "MXL1 wire price differs from runtime")
    check.require(axis in ("row", "column", "replicated") and len(ranks) in (1, 2), "MXL1 placement")
    if axis == "replicated":
        inventory = [dict(span=info["span"], exceptions=info["exceptions"])] * len(ranks)
    else:
        check.require(len(ranks) == 2 and len(info.get(axis, ())) == 2 and k % 2 == n % 2 == 0, "MXL1 shard inventory")
        k, n = (k // 2, n) if axis == "row" else (k, n // 2)
        inventory = info[axis]
    check.require(not routed or n % 32 == 0, "MXL1 routed widths must be multiples of 32 on each rank")
    held = []
    for part in inventory:
        check.require(isinstance(part, dict) and part.keys() == {"span", "exceptions"} and type(part["span"]) is int
                      and part["span"] <= info["span"], "MXL1 rank plane")
        local = linear_bytes(k, n, rate, **part)
        size = local.resident_bytes + (-local.trellis_bytes % 256 if routed else 0)
        if runtime:
            check.require(size == runtime.mxl1_leaf_bytes(k, n, rate, routed=routed, **part), "MXL1 resident price differs from runtime")
        held.append(size)
    return full.disk_bytes, held
