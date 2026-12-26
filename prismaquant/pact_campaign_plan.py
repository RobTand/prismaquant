"""Plan PACT research menus from checkpoint headers, the profile and the Tessera producer."""
from collections import defaultdict
from dataclasses import asdict
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import chain, groupby
from math import copysign, isfinite, prod
from os.path import commonprefix
from pathlib import Path
from sys import float_info
import re

from .activation_operators import (
    candidate_activation, candidate_format, candidate_scale_group_k, family_default_scale_group_k,
    grid_activation_contract, grid_family, validate_routed_formats,
)
from .source_read_plan import _PACKED_BYTE_DTYPES, bind_source_scales, read_artifact_header, source_descriptor
from .lane_declarations import load_lane_spec
from .model_runtime import registered_model_buffers as _registered_model_buffers
from .pact_embedding import (
    HOST_BF16_FORMAT, UNDECLARED_HOST_REFUSAL, _embedding_resident_bytes as _embedding_resident_bytes,
    default_embedding_menu, embedding_entries, embedding_menu, host_pinned_modules, is_mcw1_format,
    is_raw_embedding_format, lookup_bytes, lookup_host_bytes, mcw1_plan_entry, rank_bytes, reference_format, selected_format,
)
from .pact_platform_tiers import allowed_formats_for_tier, resolve_unified_memory
from .output_head import independent_output_head, output_head_aliases
from .pact_v2_schedule_builder import BlockTopology, build_sequential_topology
from .tessera_export_surface import tessera_surface

from .pact_campaign_io import NEW_CAMPAIGN_EXPERTS, TEACHER_REFERENCE_MODES, campaign_experts, campaign_json, placement_feasible, read_pin, require, role_digest, wire_roles, write
from .pact_campaign_roles import (
    MCW1_FAMILY, MTP_COUNTS, QWEN_VL, censused_embedding_owner, censused_head_owner, format_lane, is_embedding_weight,
    WINDOW_POLICY_KEYS as WINDOW_POLICY_KEYS,
    mcw1_module_format, module_role_formats, optional_component, require_distinct_block_owners, resolve_platform_tier,
    tessera_supports_embedding_cached_export, tessera_supports_mcw1_embedding, tessera_supports_mtp_export,
    tessera_supports_qwen4_mtp_wires, tie_word_embeddings_flags, tier_admits,
)
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex, indent2_json_file_bytes, is_sha256hex


def _pqx_format_entry(fmt, **policy):
    from . import urtq_spec, exl3_lane
    from .urtq_lane import trellis_lane
    from .pqx_spec import NATIVE_LEAF_FORMATS

    if fmt in NATIVE_LEAF_FORMATS:  # A native PQX leaf: rendered by its wire-exact quantizer, priced by its wire shapes.
        bits = {
            "BF16": 16,
            "FP8_E4M3": 8,
            "FP8_E4M3_BLOCK": 8,
        }[fmt]
        native_meta = NATIVE_LEAF_FORMATS[fmt]
        qfmt = "bf16" if native_meta is None else native_meta[0]
        entry = dict(grid="native", q256=256 * bits, quant_format=qfmt)
        if native_meta is not None:
            entry["scale_strategy"] = native_meta[1]["scale_strategy"]
        return entry
    family, _, rung = (trellis_lane(fmt) or exl3_lane).format_lane(fmt)
    if family == urtq_spec.FAMILY:
        require(policy.get("compat_profile", "extended") == "extended", f"{fmt} requires the extended profile")
        words = urtq_spec.urtq_rate(urtq_spec.parse_urtq_format_name(fmt)).words
        return dict(grid=urtq_spec.CODEBOOK, q256=rung, quant_format=urtq_spec.QUANT_FORMAT, tile_words=words)
    entry = dict(grid="mul1", q256=rung)
    if family == exl3_lane.EXTENDED_FAMILY:
        d = exl3_lane.descriptor_for_format(fmt, **policy)
        entry.update(quant_format=d.quant_format, ka=d.ka, period16_mask=d.period16_mask, tile_words=d.tile_words,
                     scale_dtype=d.scale_dtype, rotation=d.rotation_dict)
    return entry


def format_entry(fmt):
    from .urtq_lane import trellis_lane

    fmt = candidate_format(fmt)
    if trellis_lane(fmt) is not None:  # A native PQX leaf is an entry of the PQX plan only (_pqx_format_entry).
        return _pqx_format_entry(fmt)
    family, _, rung = format_lane(fmt)
    from .tessera_formats import get_tessera_family
    spec = get_tessera_family(family)
    grid = spec.base if spec.arity == 1 else f"{spec.base}x{spec.arity}"
    result = {"grid": grid, "q256": rung}
    if k := candidate_scale_group_k(fmt):
        result["scale_group_k"] = k
    if (activation := candidate_activation(fmt)) is not None:
        result["activation_contract"] = activation
    return result


def embedding_format_entry(fmt):
    """The plan entry of a lookup format. Only the input embedding may take an MCW1 body (WIRE.md D6)."""
    return mcw1_plan_entry(fmt) if is_mcw1_format(fmt) else format_entry(fmt)


def activation_k_verdicts(formats, campaign):
    from .pact_campaign_io import runtime_command
    operators = {fmt: format_entry(fmt).get("activation_contract") for fmt in formats}
    return runtime_command(["-m", "tools.pact_runtime_rank_frames", "activation-k"],
                           dict(operators=operators, campaign=campaign))


def rank_shape(fmt, shape, degree, axis, structure, *, verdicts=None):
    geometry = legal_rank_shape(fmt, shape, degree, axis, structure)
    if verdicts is None:
        verdicts = activation_k_verdicts([fmt], dict(shape=shape, degree=degree, axis=axis, structure=structure))
    refusal = verdicts[fmt]["sharded_k" if degree > 1 and axis == "row" else "full_k"]
    if refusal is not None:
        raise ValueError(refusal)
    return geometry


@lru_cache(maxsize=4096)
def legal_rank_shape(fmt, shape, degree, axis, structure):
    from .tessera_formats import parse_tessera_format_name
    from .tessera_menu import shard_shape, tessera_tp_legal

    family, rung = parse_tessera_format_name(fmt, structure=structure)
    legal, reason = tessera_tp_legal(family, rung, shape, tp_degree=degree, parallel_kind=axis,
                                     structure=structure, require_attested_world=True)
    if not legal:
        raise ValueError(reason)
    return shard_shape(shape, degree, axis)


def wire_unit_shapes(plan):
    """Recover full encoder dimensions from the plan or checkpoint headers."""
    shapes = {name: (int(u["rows"]), int(u["cols"])) for name, u in plan.get("expert_units", {}).items()}
    degree = plan.get("tensor_parallel", 1)
    axes = plan.get("tp_axes", {})
    for name, (rows, cols) in plan.get("rank_shapes", {}).items():
        axis = axes.get(name)
        shapes.setdefault(name, (rows * degree if axis == "column" else rows,
                                 cols * degree if axis == "row" else cols))
    keys = plan.get("source_keys", {})
    missing = keys.keys() - shapes.keys()
    if missing and plan.get("model"):
        model = Path(plan["model"])
        if (model / "model.safetensors.index.json").is_file() or (model / "model.safetensors").is_file():
            header = read_artifact_header(model)
            shapes.update((name, _logical_shape(keys[name], header)) for name in missing)
    return shapes


def requested_formats(block, members, unit_formats=None):
    """Select legal evaluation cells in topology order."""
    menu = [fmt for _, fmt in block["candidate_formats"]]
    if unit_formats is None:
        return dict.fromkeys(members, menu)
    require(isinstance(unit_formats, dict) and unit_formats and unit_formats.keys() <= set(members),
            "wrong sparse shard members")
    selected = {}
    for name in members:
        if name in unit_formats:
            formats = unit_formats[name]
            legal = block.get("qualified_formats", {}).get(name, menu)
            require(isinstance(formats, list) and formats and len(formats) == len(set(formats))
                    and set(formats) <= set(legal), f"invalid sparse formats for {name}")
            selected[name] = [fmt for fmt in legal if fmt in formats]
    return selected


def refinement_domain(spec, base, topology, *, plan=None, serving_image=None):
    if "refinement_domain" not in spec:
        return {}
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    doc = read_pin(base, spec["refinement_domain"])
    if plan is None:
        plan = read_pin(base, spec["plan_inputs"])
    require(doc["schema"] == "prismaquant.pact_continuous_proposals.v1"
            and doc["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and doc["topology_sha256"] == plan["topology_sha256"] == spec["topology"]["sha256"]
            and doc["contract_sha256"] == load_tessera_serving_runtime_pin().contract_sha256
            and doc["scope_sha256"] and doc["serving_image"] and serving_image in (None, doc["serving_image"]),
            "different Stage 3 refinement domain")
    expected = {u for b in topology["blocks"] for u in b["members"]}
    domain = doc["qualified_formats"]
    require(domain.keys() == expected, "wrong qualified format roster")
    return domain


def require_group_name(block, module):
    group = block.get("group_name")
    require(isinstance(group, str) and group and "->" not in group,
            f"invalid or missing topology group_name for {module}")
    return group


def structural_edge_id(blocks, left, right):
    return f"{require_group_name(blocks[left], left)}->{require_group_name(blocks[right], right)}"


def assignment_menus(block, domain):
    seed = {fmt for _, fmt in block["candidate_formats"]}
    return {u: seed.union(domain[u]) if domain else seed for u in block["members"]}


def refinement_blocks(plan, topology, spec, base):
    blocks = producer_blocks(plan, topology)
    domain = refinement_domain(spec, base, topology, plan=plan)
    if not domain:
        return blocks
    return [b | {"qualified_formats": {u: domain[u] for u in b["members"]}}
            if b["module"] not in plan["fixed_members"] else b for b in blocks]


def producer_blocks(plan, topology):
    """Fixed Tessera frames need the same cached wires as solver-selected frames."""
    return [*topology["blocks"], *(
        {"module": name, "members": members, "candidate_formats": [(fmt, fmt)]}
        for name, members in plan["fixed_members"].items()
        for fmt in [topology["fixed_wire_manifest"][name]])]


def shared_files(spec, base, expected):
    """Bind dedicated shards to the checkpoint tensor names, dtypes and shapes."""
    import stat
    from .source_read_plan import read_tensor_header

    index = read_pin(base, spec["index"])["weight_map"]
    hashes = read_pin(base, spec["sha256sums"])
    root = (base / spec["sha256sums"]["path"]).resolve().parent
    require(index.keys() == expected.keys() and set(index.values()) == hashes.keys(),
            "shared-file index differs from fixed source tensors")
    by_file = defaultdict(set)
    for tensor, name in index.items():
        require(Path(name).name == name and name.endswith(".safetensors"), f"invalid shared shard {name}")
        by_file[name].add(tensor)
    from .ngram_source import validate_table_headers
    if any(row.get("dtype", "BF16") != "BF16" for row in expected.values()):
        validate_table_headers(expected, offload=True)
    mounts = {}
    for name, tensors in by_file.items():
        path = root / name
        require(stat.S_ISREG(path.lstat().st_mode), f"expected a regular shared shard at {path}")
        header = read_tensor_header(path)
        require(header.keys() == tensors and all(header[k]["dtype"] == expected[k].get("dtype", "BF16") and
                header[k]["shape"] == expected[k]["shape"] for k in tensors), f"wrong shared shard roster at {path}")
        mounts[name] = dict(source=str(path), sha256=hashes[name])
    return index, mounts


_FLOAT_PARAM_DTYPES = frozenset({
    "F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "C64", "C128",
})
_PERSISTENT_BUFFER_LEAVES = frozenset({
    "inv_freq", "causal_mask", "position_ids", "cos_cached", "sin_cached",
    "num_batches_tracked", "running_mean", "running_var",
    "expert_bias", "e_score_correction_bias",
})
_QUANTIZATION_AUX_LEAVES = frozenset({
    "scale", "weight_scale", "weight_scales", "weight_scale_inv",
    "input_scale", "input_scales", "input_scale_inv",
    "global_scale", "weight_global_scale", "input_global_scale", "output_global_scale",
    "activation_scale", "activation_scales", "activation_scale_inv",
    "output_scale", "output_scales", "output_scale_inv",
    "k_scale", "v_scale", "q_scale", "scale_inv",
    "weight_zero_point", "input_zero_point", "zero_point", "qzeros",
})
_QUANTIZATION_AUX_SUFFIXES = tuple(f"_{name}" for name in _QUANTIZATION_AUX_LEAVES if name != "scale")


def _logical_shape(key, header, config=None):
    row = header[key]
    if row.get("dtype") in _PACKED_BYTE_DTYPES:
        return source_descriptor(key, header, config).logical_shape
    return tuple(row["shape"])


def checkpoint_parameter_counts(header, *, config=None, file_backed=(), registered_params=(), registered_buffers=(),
                                tied=False, quantized_sources=(), head_aliases=()):
    """Count parameters by tensor name, excluding serialized buffers and tied duplicates."""
    quantized_set = set(quantized_sources)
    embed_shapes = {
        tuple(row["shape"])
        for k, row in header.items()
        if k.endswith("embed_tokens.weight")
    }
    counts = {}
    for k, row in header.items():
        leaf = k.rsplit(".", 1)[-1]
        if k in registered_buffers or leaf in ("scale", "weight_scale_inv") or row.get("dtype") == "F8_E8M0":
            continue
        if k not in registered_params:
            if (row.get("dtype") not in _FLOAT_PARAM_DTYPES and row.get("dtype") not in _PACKED_BYTE_DTYPES
                    and k not in quantized_set):
                continue
            if (leaf in _PERSISTENT_BUFFER_LEAVES
                    or leaf.endswith("_inv_freq") or leaf.endswith("_original_inv_freq")
                    or (k not in quantized_set and (
                        leaf in _QUANTIZATION_AUX_LEAVES
                        or leaf.endswith(_QUANTIZATION_AUX_SUFFIXES)
                    ))):
                continue
        if tied and k.endswith(".weight") and k.removesuffix(".weight") in head_aliases:
            require(k not in quantized_set, f"output head {k} shares the input embeddings")
            if tuple(row["shape"]) in embed_shapes:
                continue
        shape = (source_descriptor(k, header, config, quantizable=False).logical_shape
                 if k in file_backed else _logical_shape(k, header, config))
        counts[k] = prod(shape)
    return counts


def _head_source(model, profile):
    head = independent_output_head(model, profile)
    require(head is not None, "the output head must be untied and have exactly one checkpoint tensor")
    _, shards = head
    tensor, = (name for names in shards.values() for name in names)
    return tensor


def _bind_head_alias(mapping, aliases, recipe):
    bound = {recipe if name.removesuffix(".weight") in aliases else name: value
             for name, value in mapping.items()}
    require(len(bound) == len(mapping), "ambiguous output head aliases in the campaign spec")
    return bound


def _head_formats(formats, entries, shape, degree, owner, context):
    from .tessera_menu import require_head_candidate, snapshot_rung_admission
    from .tessera_runtime_contract import installed_runtime_snapshot

    snapshot = installed_runtime_snapshot()
    allowed, refusals = [], []
    for fmt in formats:
        entry = entries[fmt]
        try:
            require_head_candidate(entry["grid"], entry["q256"], entry.get("activation_contract"), owner, shape,
                                   tp_degree=degree, context=context)
            verdict = snapshot_rung_admission(fmt, snapshot, serving_context=context, tp_degree=degree)
            require(verdict.admitted, verdict.reason)
        except ValueError as exc:
            refusals.append(str(exc))
        else:
            allowed.append(fmt)
    require(allowed, f"no producer-supported head candidate for {owner}: {'; '.join(refusals)}")
    return allowed


def _mtp_layer_count(config):
    text = config.get("text_config", config)
    configs = (config, text) if text is not config else (config,)
    counts = [obj[key] for obj in configs for key in MTP_COUNTS if key in obj]
    for obj in configs:
        if "mtp" in obj:
            require(isinstance(obj["mtp"], dict) and "num_hidden_layers" in obj["mtp"], "invalid MTP layer config")
            counts.append(obj["mtp"]["num_hidden_layers"])
    values = set()
    for val in counts:
        require(type(val) is int and val >= 0, "invalid MTP layer count")
        values.add(val)
    require(len(values) <= 1, "MTP config layer counts disagree")
    return next(iter(values), 0)


def _plan_embedding(spec, config, header, fixed_patterns, degree):
    menus = spec.get("candidate_formats", {})
    if "embedding" in menus:
        require("embedding_format" not in spec, "cannot combine embedding_format and candidate_formats.embedding")
        formats = menus["embedding"]
    elif "embedding_format" in spec:
        formats = [spec["embedding_format"]]
    else:
        return None
    if formats == "auto":  # The menu of the declared memory topology (pact_embedding.default_embedding_menu).
        formats = list(default_embedding_menu(resolve_unified_memory((spec,))))
    require(isinstance(formats, list) and formats and all(isinstance(f, str) for f in formats)
            and len(formats) == len(set(formats)), "expected a nonempty, unique embedding format list")
    ties = tie_word_embeddings_flags(config)
    require(bool(ties) and all(v is False for v in ties),
            "embedding_format requires tie_word_embeddings explicitly false")
    text = config.get("text_config", config)
    matches = sorted(k for k in header if is_embedding_weight(k))
    require(len(matches) == 1, f"expected one input embedding tensor, found {matches}")
    tensor = matches[0]
    require(not any(fnmatchcase(tensor, p) for p in fixed_patterns), f"embedding {tensor} is in fixed_bf16")
    row = header[tensor]
    shape = tuple(row["shape"])
    require(row["dtype"] in {"BF16", "F16", "F32"} and len(shape) == 2 and min(shape) > 0,
            f"unsupported embedding tensor {tensor}")
    vocab, hidden = text.get("vocab_size"), text.get("hidden_size")
    if vocab is not None and hidden is not None:
        require(shape == (vocab, hidden), f"embedding shape {shape} differs from config {(vocab, hidden)}")
    if "lm_head.weight" in header:
        require(tuple(header["lm_head.weight"]["shape"]) == shape,
                f"lm_head.weight shape differs from embedding shape {shape}")
    owner, runtime = censused_embedding_owner(tuple(config["architectures"]), tensor)
    require(not any(map(is_raw_embedding_format, formats)) or row["dtype"] == "BF16",
            "raw BF16 requires a BF16 embedding source")
    if HOST_BF16_FORMAT in formats:
        # Unified memory prices the lookup at its physical size; an undeclared target proves no discrete GPU.
        unified = resolve_unified_memory((spec,))
        require(unified is not None, UNDECLARED_HOST_REFUSAL)
        formats = embedding_menu(dict(formats=formats), unified)
    sizes = {fmt: lookup_bytes(fmt, shape, degree) for fmt in formats}
    if "platform_tier" in spec:
        formats = list(allowed_formats_for_tier(spec["platform_tier"], formats))
        require(formats, "platform tier excludes all embedding formats")
    entries = {fmt: embedding_format_entry(fmt) for fmt in formats if not is_raw_embedding_format(fmt)}
    require(not entries or tessera_supports_embedding_cached_export(),
            "installed Tessera does not support embedding_gather with --cached-units/--partition")
    common = dict(tensor=tensor, owner=owner, runtime_module=runtime, shape=list(shape))
    if len(formats) == 1 and entries:
        fmt, = formats
        return dict(common, format=fmt, entry=entries[fmt], resident_bytes_by_rank=sizes[fmt])
    host = {fmt: lookup_host_bytes(fmt, shape, degree) for fmt in formats if fmt == HOST_BF16_FORMAT}
    return dict(common, formats=formats, entries=entries,
                reference_format=next(iter(entries), "BF16" if "BF16" in formats else HOST_BF16_FORMAT),
                resident_bytes_by_rank={fmt: sizes[fmt] for fmt in formats},
                **({"host_resident_bytes_by_rank": host} if host else {}))


def embedding_placement(emb, fmt, unified_memory):
    """The Tessera C10 placement of a raw lookup in plan.json, or None for a bare v89 entry."""
    if fmt == HOST_BF16_FORMAT:
        return "host_pinned"
    # Tessera can move a raw lookup to host RAM on a discrete GPU; this choice was priced in VRAM.
    discrete = unified_memory is False or unified_memory is None and HOST_BF16_FORMAT in emb.get("formats", ())
    return "device" if fmt == "BF16" and discrete else None


def _check_scale_shapes(members, source_shapes, rank_shapes, family, scale_group_k):
    from .tessera_formats import TesseraFormatError, weight_scale_bytes

    for unit in members:
        try:
            weight_scale_bytes(family, *rank_shapes.get(unit, source_shapes[unit]), scale_group_k)
        except TesseraFormatError as exc:
            raise ValueError(f"{exc} for {unit}") from exc


def _expert_request(entry, layout):
    # Project source slices before checking each candidate against the actual rank shape.
    return {k: v for k, v in entry.items() if k != "scale_group_k"} | dict(source_layout=layout)


def _plan_mtp_modules(spec, config, profile, structure, surface, header, degree, *, placement=None, scale_group_k=None):
    if "mtp_formats" not in spec:
        return None
    from .commingling_receipt import admit_family_rungs

    raw_formats = spec["mtp_formats"]
    require(isinstance(raw_formats, dict) and raw_formats, "mtp_formats must be a non-empty mapping")
    architectures = tuple(config.get("architectures") or ())
    require(tessera_supports_mtp_export(architectures),
            f"installed Tessera exporter does not support mtp_formats for {list(architectures)}")
    if set(architectures) & QWEN_VL:
        require(tessera_supports_qwen4_mtp_wires(),
                "installed Tessera does not serve quantized Qwen4 MTP mtp.layers.* wires")
    mtp_count = _mtp_layer_count(config)
    require(mtp_count > 0, "mtp_formats requires a checkpoint with MTP layers")
    mtp_formats = {k: candidate_format(v) for k, v in raw_formats.items()}
    if "platform_tier" in spec:
        tier = spec["platform_tier"]
        require(set(mtp_formats.values()) == set(allowed_formats_for_tier(tier, mtp_formats.values())),
                f"platform tier {tier} excludes an mtp_formats entry")
    mtp_entries_by_fmt = {fmt: format_entry(fmt) for fmt in set(mtp_formats.values())}
    for fmt in mtp_entries_by_fmt:
        format_lane(fmt)
    prefix = profile.mtp_layer_prefix() + "."
    packed_re, routed_re = surface.PACKED_EXPERT_ND, surface.ROUTED_EXPERT_2D
    mtp_dense, mtp_packed, mtp_routed = {}, {}, {}
    for name in header:
        if not name.startswith(prefix):
            continue
        layer_str, _, _ = name.removeprefix(prefix).partition(".")
        require(layer_str.isdigit() and 0 <= int(layer_str) < mtp_count, f"out-of-range MTP layer tensor {name}")
        shape = _logical_shape(name, header, config) if name.endswith(".weight") else tuple(header[name]["shape"])
        probe = name if name.endswith(".weight") else name + ".weight"
        if not name.endswith(".weight") and packed_re.match(probe):
            require(len(shape) >= 3, f"expected rank>=3 packed MTP expert tensor at {name}")
            mtp_packed[name] = shape
        elif name.endswith(".weight") and len(shape) >= 3 and packed_re.match(name):
            mtp_packed[name] = shape
        elif name.endswith(".weight") and len(shape) == 2:
            if routed_re.match(name):
                mtp_routed[name] = shape
            elif not surface.MOE_ROUTER.fullmatch(name):
                mtp_dense[name] = shape
    groups, source_keys, source_shapes = defaultdict(dict), {}, {}
    for tensor, shape in mtp_dense.items():
        unit = tensor.removesuffix(".weight")
        if profile.is_pinned_name(unit):
            continue
        group = structure.fused_group_for(unit) or unit
        groups[group][unit] = prod(shape)
        source_keys[unit] = tensor
        source_shapes[unit] = shape
    stacks_raw = {**dict.fromkeys(surface.expert_stacks(mtp_routed), surface.MOE_SOURCE_UNPACKED),
                  **dict.fromkeys(surface.packed_expert_stacks(mtp_packed), spec.get("packed_source_layout"))}
    layouts, expert_units = {}, {}
    if stacks_raw:
        sample_fmt = mtp_formats.get("routed_moe") or next(
            (mtp_formats[k] for k in stacks_raw if k in mtp_formats), next(iter(mtp_formats.values())))
        requests = {k: _expert_request(mtp_entries_by_fmt[sample_fmt], layout) for k, layout in stacks_raw.items()}
        projected = surface.project_expert_plan({**mtp_routed, **mtp_packed}, config, requests)["stacks"]
        for stack, record in projected.items():
            layouts[stack] = {"source": stack, "source_layout": record["source_layout"],
                              "layer": int(stack.removeprefix(prefix).split(".", 1)[0]),
                              "experts": len({u["expert"] for u in record["units"]})}
            for unit in record["units"]:
                uname = unit["tensor"].removesuffix(".weight")
                expert_units[uname] = unit
                source_shapes[uname] = (unit["rows"], unit["cols"])
                groups[stack][uname] = prod(source_shapes[uname])
    fused = {g.target_suffix: g.member_suffixes for g in structure.fused_groups}
    entries, members_out, formats_out, stacks_out, keys_out, units_out, runtime_out = {}, {}, {}, {}, {}, {}, {}
    q_sources, rank_shapes = set(), {}
    verdicts = activation_k_verdicts(mtp_entries_by_fmt, dict(spec=spec)) if placement else None
    for group, weights in sorted(groups.items()):
        _, role = group.removeprefix(prefix).split(".", 1)
        category = "routed_moe" if group in layouts else "dense"
        fmt = mtp_formats.get(group, mtp_formats.get(role, mtp_formats.get(category)))
        if fmt is None:
            continue
        members = tuple(weights)
        if role in fused:
            members = tuple(group.removesuffix(role) + suffix for suffix in fused[role])
            require(set(members) == weights.keys(), f"incomplete fused MTP group {group}")
        family, contract, q256 = format_lane(fmt)
        admit_family_rungs(family, category, contract, [q256])
        if placement:
            for unit in members:
                rank_shapes[unit] = rank_shape(fmt, source_shapes[unit], degree, placement.kind_for(unit), category,
                                               verdicts=verdicts)
        if k := candidate_scale_group_k(fmt) or family_default_scale_group_k(family, scale_group_k):
            _check_scale_shapes(members, source_shapes, rank_shapes, family, k)
        entry = dict(mtp_entries_by_fmt[fmt])
        formats_out[group] = fmt
        members_out[group] = list(members)
        runtime_out[group] = profile.to_vllm_internal_name(group)
        if group in layouts:
            stack = layouts[group]
            stacks_out[group] = stack
            entries[stack["source"]] = dict(entry, source_layout=stack["source_layout"])
            for uname in members:
                units_out[uname] = expert_units[uname]
            q_sources.update(k for k in (*mtp_packed, *mtp_routed) if k == stack["source"] or k.startswith(stack["source"] + "."))
        else:
            for uname in members:
                tensor = source_keys[uname]
                keys_out[uname] = tensor
                entries[tensor] = entry
                q_sources.add(tensor)
    require(entries, "mtp_formats matched no quantizable MTP modules")
    return dict(entries=entries, members=members_out, formats=formats_out, stacks=stacks_out,
                source_keys=keys_out, expert_units=units_out, runtime_modules=runtime_out,
                quantized_sources=sorted(q_sources), rank_shapes=rank_shapes)


def wire_scale_policy(plan, *requests):
    """Read the scale policy from the plan. Requests can echo planned values."""
    from .tessera_formats import LUT_SCALE_GROUP_K

    policy = {}
    for key, choices in (("scale_refit", (2, 3, 4)), ("scale_grid", ("po2", "ue4m3")),
                         ("scale_group_k", LUT_SCALE_GROUP_K)):
        value = plan.get(key)
        if value is not None:
            require(type(value) is type(choices[0]) and value in choices, f"invalid {key}")
            policy[key] = value
        for request in requests:
            if key in request:
                require(key in plan and type(request[key]) is type(value) and request[key] == value,
                        f"{key} differs from plan_inputs")
    return policy


#: LDLQ damping by wire topology, as measured: dense layers gain at 0.05, routed experts keep 1.0.
RECOMMENDED_LDLQ_SIGMA = {"dense": 0.05, "routed_moe": 1.0}


def _finite_wire_number(value):
    # Check the range before converting a JSON integer that could overflow float().
    return type(value) in (int, float) and abs(value) <= float_info.max


def wire_damping_policy(plan, *requests):
    """Read the per-topology LDLQ sigma from the plan. Requests can echo the planned value. Absent means Tessera's default."""
    def normal(value):
        if value == "role_aware":
            return dict(RECOMMENDED_LDLQ_SIGMA)
        require(isinstance(value, dict) and value and value.keys() <= RECOMMENDED_LDLQ_SIGMA.keys()
                and all(_finite_wire_number(v) and v > 0 for v in value.values()),
                "ldlq_sigma must be role_aware or a positive sigma per dense and routed_moe")
        return {k: float(v) for k, v in value.items()}

    policy = normal(plan["ldlq_sigma"]) if "ldlq_sigma" in plan else {}
    for request in requests:
        if "ldlq_sigma" in request:
            require(policy and normal(request["ldlq_sigma"]) == policy, "ldlq_sigma differs from plan_inputs")
    return policy


def export_ldlq_sigma(plan):
    """Return the base sigma and an optional routed override for body and MTP wires."""
    damping = wire_damping_policy(plan)
    if not damping:
        return None
    from tessera.activation_source import DEFAULT_LDLQ_SIGMA

    mtp = plan.get("mtp_plan") or {}
    dense = plan.get("source_keys") or mtp.get("source_keys")
    routed = plan.get("stacks") or mtp.get("stacks")
    require(dense or routed, "ldlq_sigma requires dense or routed wires")
    base = damping.get("dense" if dense else "routed_moe", DEFAULT_LDLQ_SIGMA)
    override = damping.get("routed_moe", DEFAULT_LDLQ_SIGMA)
    return base, override if routed and override != base else None


def require_export_damping(plan, manifest, *requests):
    """Tessera records a routed override only when it differs from the base sigma."""
    wire_damping_policy(plan, *requests)
    if "ldlq_sigma" not in plan:
        return
    base, routed = export_ldlq_sigma(plan)
    aware = manifest.get("activation_aware") if isinstance(manifest, dict) else None
    require(isinstance(aware, dict), "export ldlq_sigma requires activation_aware")
    for key, expected in (("ldlq_sigma", base), ("routed_ldlq_sigma", routed)):
        if expected is None:
            require(key not in aware, f"unexpected export {key}")
            continue
        value = aware.get(key)
        require(_finite_wire_number(value) and value > 0 and float(value) == expected,
                f"export {key} {value!r} differs from the planned {expected!r}")


def require_wire_damping(plan, catalog):
    """Each wire was encoded at the sigma of its planned topology (Tessera's default when unnamed).

    On a plan with ``ldlq_sigma``, only the plan's embedding owner may be weights-only (``calibration`` None).
    A calibrated wire that records no ``ldlq_sigma`` used Tessera's default."""
    from tessera.activation_source import DEFAULT_LDLQ_SIGMA

    damping = wire_damping_policy(plan)
    routed = set(plan["expert_units"]).union((plan.get("mtp_plan") or {}).get("expert_units", ())) if damping else set()
    embedding_owner = (plan.get("embedding") or {}).get("owner")
    for group in catalog.values():
        for unit, record in group.items():
            want = damping.get("routed_moe" if unit in routed else "dense", DEFAULT_LDLQ_SIGMA)
            for role in wire_roles(record):
                calibration = role.get("identity", {}).get("calibration")
                if calibration is None:
                    require(not damping or (embedding_owner is not None and unit == embedding_owner),
                            f"{unit}: uncalibrated wire cannot satisfy planned ldlq_sigma {want!r}")
                    continue
                require(isinstance(calibration, dict), f"{unit}: malformed wire calibration identity")
                settings = calibration.get("settings")
                require(settings is None or isinstance(settings, dict), f"{unit}: malformed wire calibration settings")
                sigma = (settings or {}).get("ldlq_sigma", DEFAULT_LDLQ_SIGMA)
                require(type(sigma) in (int, float) and sigma == want,
                        f"{unit}: wire ldlq_sigma {sigma!r} differs from the planned {want!r}")


WINDOW_SOURCE_GAUSSIAN = "gaussian"
WINDOW_SOURCE_STUDENT_T5 = "student_t5"
WINDOW_SOURCE_LAPLACE = "laplace"
WINDOW_SOURCE_AUTO_STUDENT_T5 = "auto_student_t5"
MAX_AUTO_WINDOW_SOURCES = 8
DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD = 0.5


def _concrete_window_source(source):
    if source in (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5, WINDOW_SOURCE_LAPLACE):
        return source
    match = re.fullmatch(r"student_t:((?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", source)
    require(match, f"invalid window_source {source!r}")
    nu = float(match[1])
    require(isfinite(nu) and nu > 2, "window_source requires finite student_t degrees of freedom above 2")
    if nu == 5:
        return WINDOW_SOURCE_STUDENT_T5
    return f"student_t:{int(nu)}" if nu.is_integer() and nu < 1e16 else f"student_t:{nu!r}"


def _window_source(value):
    if value is None:
        return WINDOW_SOURCE_GAUSSIAN
    require(type(value) is str, "window_source must be a string")
    import tessera.grammar as grammar
    from tessera.errors import GrammarError

    validate = getattr(grammar, "validate_window_source", None)
    if callable(validate):
        try:
            return validate(value, allow_auto=True)
        except (ValueError, GrammarError) as exc:
            require(False, f"invalid window_source: {exc}")
    # Tessera 1.89 has no validator. Planning still needs the canonical spelling.
    if value == WINDOW_SOURCE_AUTO_STUDENT_T5:
        return value
    if not value.startswith("auto:"):
        return _concrete_window_source(value)
    choices = value[5:].split(",")
    require(2 <= len(choices) <= MAX_AUTO_WINDOW_SOURCES, "invalid window_source candidate count")
    sources = tuple(map(_concrete_window_source, choices))
    require(len(set(sources)) == len(sources), "duplicate window_source candidate")
    if sources == (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5):
        return WINDOW_SOURCE_AUTO_STUDENT_T5
    return "auto:" + ",".join(sources)


def wire_window_policy(plan, *requests):
    """Canonicalize plan options and compare each partial request with the plan."""
    def normal(options):
        source = _window_source(options.get("window_source"))
        threshold = options.get("window_source_kurtosis_threshold")
        policy = {} if source == WINDOW_SOURCE_GAUSSIAN else {"window_source": source}
        if threshold is not None:
            require(source.startswith("auto") and _finite_wire_number(threshold),
                    "window_source_kurtosis_threshold requires a finite number and an auto window_source")
            if threshold != DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD:
                policy["window_source_kurtosis_threshold"] = float(threshold) or 0.0
        return policy

    policy = normal(plan)
    for request in requests:
        if echo := {k: request[k] for k in WINDOW_POLICY_KEYS if k in request}:
            require(normal(policy | echo) == policy, "window_source policy differs from plan_inputs")
    return policy


def expected_recipe_window_source(policy, recipe):
    """Only a window table with a sigma can use a non-Gaussian source."""
    if not policy:
        return {}
    config = recipe if isinstance(recipe, dict) else recipe.to_config()
    require(isinstance(config.get("body"), str), "window_source requires a recipe body")
    if config["body"] == "window" and (config.get("plane") == "channel" or config.get("sigma") is not None):
        return policy
    source = policy["window_source"]
    require(source == WINDOW_SOURCE_AUTO_STUDENT_T5 or
            (source.startswith("auto:") and WINDOW_SOURCE_GAUSSIAN in source[5:].split(",")),
            "window_source requires a window sigma or an auto policy with gaussian")
    return {}


def require_window_fields(record, expected, where):
    """Check exact field presence and canonical values in a manifest or a role identity."""
    require(isinstance(record, dict), f"{where} requires an object for window_source")
    for key in WINDOW_POLICY_KEYS:
        if key not in expected:
            require(key not in record, f"{where} has unexpected {key}")
            continue
        value = record.get(key)
        valid = (type(value) is str and value == expected[key] if key == "window_source" else
                 type(value) is float and isfinite(value) and value == expected[key]
                 and (value != 0.0 or copysign(1.0, value) > 0))
        require(valid, f"{where} {key} differs from the planned {expected[key]!r}")


def require_wire_window_source(plan, catalog):
    policy = wire_window_policy(plan)
    embedding = (plan.get("embedding") or {}).get("owner")
    for group in catalog.values():
        for unit, record in group.items():
            configured = policy and (embedding is None or unit != embedding)
            for role in wire_roles(record):
                recipe = role.get("identity", {}).get("recipe")
                if configured:
                    require(isinstance(recipe, dict), f"{unit}: window_source requires a wire recipe")
                if isinstance(recipe, dict):
                    expected = expected_recipe_window_source(policy, recipe) if configured else {}
                    require_window_fields(recipe, expected, unit)


def require_export_window_source(plan, manifest, *requests):
    require_window_fields(manifest, wire_window_policy(plan, *requests), "export")


def build_campaign_plan(spec, base, output):
    plan, topology = campaign_plan_documents(spec, base)
    write(output, "topology.json", codec.encoded(topology))
    write(output, "plan_inputs.json", codec.encoded(plan))


def _pqx_plan(spec, model, config, config_bytes, profile, structure, lane):
    """Plan PQX measurements from source headers. No runtime owner is qualified here."""
    from .pqx_spec import (
        _MOE_PROJ_ALIAS, COMPAT_STRICT, EXTENDED_SUPPORTED_TOKENS, PLE_MAX_DIM, VALID_COMPAT_PROFILES, pqx_fixed_bytes,
        pqx_stage_owners, resolve_cohort_capabilities, unit_allows_half_bits,
    )
    from .pqx_topology import (
        TOPOLOGIES, artifact_contract, kv_layout, pipeline_stages, place_units, pool_roster_sha256, served_fixed_bytes, unit_shard_shape,
    )
    from .source_read_plan import read_tensor_header

    compat_profile = spec.get("compat_profile", COMPAT_STRICT)
    must_understand = spec.get("must_understand", [] if compat_profile == COMPAT_STRICT else None)
    require(lane.export_container == "pqx" and type(compat_profile) is str and compat_profile in VALID_COMPAT_PROFILES,
            "unsupported PQX compat_profile")
    require(compat_profile != COMPAT_STRICT or must_understand == [], "strict PQX requires empty must_understand")
    resolve_cohort_capabilities(compat_profile, must_understand)
    require(type(must_understand) is list and len(must_understand) == len(set(must_understand))
            and set(must_understand) <= EXTENDED_SUPPORTED_TOKENS, "invalid or unsupported PQX must_understand")
    allowed = {"lane", "model", "tensor_parallel", "candidate_formats", "fixed_bf16", "packed_source_layout",
               "compat_profile", "must_understand", "experts", "output_head_formats", "q_half_bits", "excluded_components",
               "partition", "table_placements", "unified_memory", "release_topology"}
    require(spec.keys() <= allowed, f"unsupported PQX options: {sorted(spec.keys() - allowed)}")
    half = spec.get("q_half_bits", True)
    require(type(half) is bool, "invalid q_half_bits")
    require(isinstance(spec.get("fixed_bf16", []), list)
            and all(isinstance(p, str) for p in spec.get("fixed_bf16", [])), "invalid fixed_bf16")
    menus = spec["candidate_formats"]
    require(isinstance(menus, dict) and "dense" in menus, "PQX requires a dense menu")
    menus = _bind_head_alias(menus, output_head_aliases(profile), "lm_head")
    if "output_head_formats" in spec:
        require("lm_head" not in menus, "duplicate PQX head menu")
        menus["lm_head"] = spec["output_head_formats"]
    require(menus.keys() <= {"dense", "shared_experts", "routed_moe", "lm_head"}, "unsupported PQX menu")
    entries = {}
    for menu in menus.values():
        require(type(menu) is list and menu and all(type(f) is str for f in menu) and len(set(menu)) == len(menu),
                "empty, invalid or duplicate PQX candidates")
        for fmt in menu:
            entries[fmt] = _pqx_format_entry(fmt, compat_profile=compat_profile, must_understand=must_understand)
    count = profile.pact_layer_count(config)
    require(type(count) is int and count > 0, "PQX requires the decoder layer count")
    prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
    text = config.get("text_config", config)
    require(isinstance(text, dict), "invalid PQX text_config")
    ties = tie_word_embeddings_flags(config)
    counts = [c[k] for c in (config, text) for k in ("num_experts", "n_routed_experts") if c.get(k) is not None]
    require(all(type(n) is int and n > 0 for n in counts) and len(set(counts)) <= 1,
            "invalid or conflicting PQX expert counts")
    optional = dict(structure.optional_components or ())
    components = spec.get("excluded_components", [])
    require(type(components) is list and len(set(components)) == len(components) and set(components) <= optional.keys(),
            "invalid PQX excluded_components")
    # A topology plans the served release that the profile declares: its ranks, fixed bytes, KV layout and artifact names.
    release, layout_name = profile.release(), spec.get("release_topology")
    require(layout_name is None or release is not None and "partition" not in spec, "a PQX topology needs a profile release and no partition")
    if layout_name == "pp2":
        spec = spec | dict(partition=pipeline_stages(text, count, release, "lm_head" in menus))
    # Stage ownership and table placement are opt-in. Check their shape and prices before any source read.
    stages, owner, head_stage = (pqx_stage_owners(spec["partition"], count, "lm_head" in menus) if "partition" in spec
                                 else ([None], None, None))
    placements, uma = spec.get("table_placements", []), {k: spec[k] for k in ("unified_memory",) if k in spec}
    require(type(placements) is list and all(isinstance(p, dict) and type(p.get("tensor")) is str and type(p.get("kind")) is str
        and p.keys() <= {"tensor", "kind", "tier", "rank", "ranks", "bits", "mode"} for p in placements)
        and len({p["tensor"] for p in placements}) == len(placements), "invalid PQX table_placements")

    def fixed_bytes(wire, base, derive):
        tables = [{**p, **derive(p)} for p in placements]
        return pqx_fixed_bytes(dict(fixed_wire=wire, fixed_resident=base, tables=tables, **uma)), tables

    probe = dict(raw=dict(disk_bytes=1), embedding=dict(vocab_size=1, hidden_size=1), ngram=dict(rows=1, dim=PLE_MAX_DIM))
    fixed_bytes(0, [0] * (TOPOLOGIES[layout_name][0] if layout_name else len(stages)), lambda p: probe.get(p.get("kind"), {}))
    head = None
    if "lm_head" in menus:
        require(ties and not any(ties), "expected an untied head")
        head = _head_source(model, profile)
        require(not profile.is_pinned_name(head), "pinned output head")
    index = model / "model.safetensors.index.json"
    index_bytes = index.read_bytes() if index.exists() else None
    mapping = campaign_json(index_bytes)["weight_map"] if index_bytes is not None else None
    header = {}
    for shard in sorted(set(mapping.values()) if mapping is not None else {"model.safetensors"}):
        require(Path(shard).name == shard and shard.endswith(".safetensors"), "invalid PQX source shard")
        rows = read_tensor_header(model / shard)
        require(not header.keys() & rows.keys() and (mapping is None or all(mapping.get(k) == shard for k in rows)),
                f"duplicate or misplaced tensor in {shard}")
        header.update(rows)
    require(mapping is None or header.keys() == mapping.keys(), "incomplete PQX source index")
    if head:
        require(head in header and header[head]["shape"] == [text.get("vocab_size"), text.get("hidden_size")],
                "PQX head differs from model dimensions")
    cut = tuple(p for c in components for p in optional[c])
    strip = tuple(structure.text_only_strip_suffixes) if layout_name and "vision" in components else ()
    excluded = {k for k in header if k.startswith(cut) or k.endswith(strip)}
    fixed = {}
    for pattern in spec.get("fixed_bf16", ()):
        matches = {k for k in header if fnmatchcase(k, pattern)}
        require(matches and head not in matches and not fixed.keys() & matches and not excluded & matches
                and all(header[k]["dtype"] == "BF16" for k in matches), f"invalid fixed_bf16 group {pattern}")
        fixed.update(dict.fromkeys(matches, "PASSTHROUGH"))

    groups, units, sources, routed, stacks, leaves, bound = defaultdict(list), {}, {}, {}, {}, defaultdict(dict), {}
    source_rows, grouped = {}, {}
    selected = set()
    passthrough = profile.source_passthrough_prefixes()
    width, inner, experts = text.get("hidden_size"), text.get("moe_intermediate_size"), next(iter(counts), None)
    layout = spec.get("packed_source_layout")
    require("packed_source_layout" not in spec or layout == "out_first_chunked", "unsupported packed layout")
    backed = {k for k in header if any(fnmatchcase(k.removesuffix(".weight"), p) for p in structure.file_backed_tables or ())}
    pairs, scales = bind_source_scales(header, config, file_backed=backed, scale_suffix=structure.scale_suffix)
    skip = scales | excluded | backed
    expert_leaves = structure.unpacked_expert_projection_names or ("gate_proj", "up_proj", "down_proj")
    for key, row in sorted(header.items()):
        source = key.removesuffix(".weight")
        name = profile.live_to_recipe_name(source)
        if key != head and (not name.startswith(prefix) or key.startswith(passthrough) or key in skip):
            continue
        desc = pairs.get(key)
        shape, bound_units = list(desc.logical_shape) if desc else row["shape"], []
        stack, _, leaf = name.rpartition(".")
        if ".experts." in name:
            require(key not in fixed and (row["dtype"] in ("BF16", "F16") or desc) and "routed_moe" in menus,
                    f"invalid PQX expert source or menu at {key}")
            require(all(type(d) is int and d > 0 for d in (experts, inner, width)), "invalid expert dimensions")
            packed = len(shape) == 3
            if packed:
                require(layout and leaf in structure.packed_experts.param_names, f"unbound packed source {key}")
                projections = profile.packed_expert_projection_names(leaf)
                ids = range(experts)
                native = source.rsplit(".", 1)[0]
            else:
                stack, _, expert_id = stack.rpartition(".")
                require(layout is None and expert_id.isdecimal() and str(int(expert_id)) == expert_id and int(expert_id) < experts
                        and key.endswith(".weight"), f"invalid unpacked source {key}")
                projections, ids = (leaf,), (int(expert_id),)
                native = source.rsplit(".", 2)[0]
            roles = tuple(_MOE_PROJ_ALIAS.get(p) for p in projections)
            require(stack.endswith(".experts") and roles in (("gate", "up"), ("gate",), ("up",), ("down",))
                    and (packed or leaf in expert_leaves), f"unsupported expert layout {key}")
            rows, cols = (width, inner) if roles == ("down",) else (inner, width)
            require(shape == ([experts, rows * len(projections), cols] if packed else [rows, cols]),
                    f"wrong expert shape at {key}")
            layer = int(stack.removeprefix(prefix).split(".", 1)[0])
            record = dict(source=native, layer=layer, experts=experts, source_layout=layout or "unpacked")
            require(stacks.setdefault(stack, record) == record, f"mixed expert sources at {stack}")
            for e in ids:
                for j, (projection, role) in enumerate(zip(projections, roles)):
                    unit = f"{stack}.{e}.{projection}"
                    require(unit not in routed and leaves[stack].setdefault(role, projection) == projection,
                            f"duplicate expert projection {unit}")
                    selector = ("first_half", "second_half")[j] if len(projections) == 2 else "whole"
                    routed[unit] = dict(tensor=f"{native}.{e}.{projection}.weight" if packed else key, rows=rows, cols=cols,
                                        expert=e, projection=projection, group="w2" if role == "down" else "w13",
                                        source_layout=record["source_layout"])
                    if packed:
                        routed[unit].update(source_tensor=key, source_slice=dict(expert=e, selector=selector, transpose=False))
                    groups[layer, stack].append(unit)
                    units[unit] = dict(structure="routed_moe", in_features=cols, out_features=rows, allow_half_bits=half)
                    bound_units.append(unit)
        else:
            if key in fixed or profile.is_pinned_name(name):
                continue
            roster = profile.linear_leaves()
            if key != head and not (key.endswith(".weight") and ("proj" in leaf.split("_") or leaf in roster)):
                require(not (roster and len(shape) == 2), f"unrecognized PQX matrix {key}")
                continue
            require((row["dtype"] in ("BF16", "F16") or desc) and len(shape) == 2 and min(shape) > 0
                    and name not in units and source + ".bias" not in header, f"invalid PQX linear {key}")
            layer = count if key == head else int(name.removeprefix(prefix).split(".", 1)[0])
            # The integer-only attention rule of DeepSeek V4 covers packed mul1 half rates. URTQ1 has native half rates.
            packed = not (structure.id.startswith("deepseek_v4") and (".self_attn." in name or ".attn." in name))
            flags = dict(allow_half_bits=half and packed, **dict(native_half_bits=True) if half and not packed else {})
            n = text.get(release.grouped_linears[leaf]) if release and leaf in release.grouped_linears else None
            require(n is None or type(n) is int and n > 0 and shape[0] % n == 0, f"uneven PQX groups at {key}")
            for g in range(n or 1):  # Each group of a grouped linear has its own input, so it is one leaf.
                unit = f"{name}.g{g}" if n else release.leaf_names.get(name, name) if release else name
                rows = shape[0] // (n or 1)
                if n:
                    source_rows[unit], grouped[unit] = [g * rows, (g + 1) * rows], (g, n)
                sources[unit] = key
                groups[layer, unit].append(unit)
                units[unit] = dict(structure="dense", in_features=shape[1], out_features=rows, **flags)
                bound_units.append(unit)
        selected.add(key)
        if desc:
            selected.add(desc.scale_key)
            bound |= dict.fromkeys(bound_units, desc.scale_key)

    require(bool(stacks) == ("routed_moe" in menus) and (stacks or not layout), "unmatched PQX expert menu")
    if experts:
        first = structure.pact.dense_layer_end or 0
        require(sorted(s["layer"] for s in stacks.values()) == list(range(first, count)),
                "missing or duplicate PQX expert stacks")
    if layout_name:
        place_units(units, routed, grouped, release, layout_name, experts)
    layers = defaultdict(list)
    for (layer, module), members in sorted(groups.items()):
        is_head = sources.get(module) == head and head is not None
        require(is_head or 0 <= layer < count, f"invalid body layer {module}")
        shared = "shared_experts" in menus and ".shared_experts." in module
        role = "lm_head" if is_head else "shared_experts" if shared else units[members[0]]["structure"]
        if module in stacks:
            require(len(members) == 3 * experts, f"incomplete PQX stack {module}")
            members = [f"{module}.{e}.{leaves[module].get(p)}" for e in range(experts) for p in ("gate", "up", "down")]
            require(all(u in routed for u in members), f"missing expert projections at {module}")
        # An URTQ1 cell needs 16-aligned dimensions on each rank (urtq1_unaligned_shard).
        aligned = all(d % 16 == 0 for m in members for d in unit_shard_shape(units[m], layout_name or "tp1"))
        halves = {native: unit_allows_half_bits(units[members[0]], module, native=native) for native in (True, False)}
        formats = tuple((f, f) for f in menus[role] for native in (entries[f]["grid"] == "urtq1_cubic",)
                        if (halves[native] or entries[f]["q256"] % 256 == 0) and (aligned or not native))
        require(formats, f"no eligible PQX candidates at {module}")
        layers[layer].append(BlockTopology(layer, module, module, tuple(members), module, module, candidate_formats=formats))
    require(set(layers) == set(range(count + int(head is not None))), "incomplete PQX decoder")
    require("shared_experts" not in menus or any(".shared_experts." in n for n in units), "unmatched PQX shared expert menu")
    spans = {k: b - a for k, row in header.items() for a, b in (row["data_offsets"],)}

    def plane(key):
        return {key, *([pairs[key].scale_key] if key in pairs else [])}

    def layer_of(key):
        name = profile.live_to_recipe_name(key.removesuffix(".weight"))
        return int(name.removeprefix(prefix).split(".", 1)[0]) if name.startswith(prefix) else None

    def table_shape(p):
        t, kind, recipe = p["tensor"], p["kind"], profile.live_to_recipe_name
        shape = list(pairs[t].logical_shape) if t in pairs else header[t]["shape"]
        # Only a profile-declared lookup table or the input embedding at model width can leave the fixed bytes.
        lookup = t in backed and len(shape) == 2 and min(shape) > 0
        embed = (recipe(t) == recipe(profile.embedding_name() + ".weight") and shape == [text.get("vocab_size"), text.get("hidden_size")]
                 and t not in pairs and header[t]["dtype"] in ("BF16", "F16"))
        require(dict(raw=lookup or embed, ngram=lookup, embedding=embed)[kind], f"PQX {kind} table {t} is not an eligible lookup table")
        if kind == "raw":
            return dict(disk_bytes=sum(spans[k] for k in plane(t)))
        return dict(zip(("vocab_size", "hidden_size") if kind == "embedding" else ("rows", "dim"), shape))

    taken = selected | excluded | set(fixed)
    require(all(p["tensor"] in header.keys() - scales and not plane(p["tensor"]) & taken for p in placements),
            "PQX table tensor is absent, selected, excluded, fixed or a scale")
    tabled = {k for p in placements for k in plane(p["tensor"])}
    sizes = {k: n for k, n in spans.items() if k not in selected and k not in excluded and k not in tabled}
    require(not layout_name or not backed & sizes.keys(), "a served PQX release places each file-backed table")
    served = served_fixed_bytes(sizes, header, pairs, scales, release, layout_name) if layout_name else {k: (n, n) for k, n in sizes.items()}
    wire, claims = sum(n for n, _ in served.values()), {}
    base = [sum(n for _, n in served.values())] * (TOPOLOGIES[layout_name][0] if layout_name else 1)
    if owner is not None:
        # Each layer's fixed tensors follow its stage. A stage claims each other tensor and its scale explicitly.
        base = [0] * len(stages)
        if layout_name:  # The input embedding is on the first stage, and each other tensor outside the layers on the last.
            free, embed = sorted(k for k in sizes if layer_of(k) is None and k not in scales), profile.embedding_name() + ".weight"
            stages[0]["fixed"], stages[-1]["fixed"] = [k for k in free if k == embed], [k for k in free if k != embed]
        for s, stage in enumerate(stages):
            for k in stage.get("fixed", []):
                require(k in sizes and k not in scales and layer_of(k) is None and k not in claims,
                        f"invalid PQX stage fixed tensor {k}")
                claims |= dict.fromkeys(plane(k), s)
        for k, (_, n) in served.items():
            s = claims.get(k) if (layer := layer_of(k)) is None else owner.get(layer)
            require(s is not None, f"unowned PQX fixed tensor {k}")
            base[s] += n
        for (layer, _), members in groups.items():
            for unit in members:
                units[unit]["rank"] = head_stage if layer == count else owner[layer]
    (fixed_wire, fixed_resident), tables = fixed_bytes(wire, base, table_shape)
    total = sum(checkpoint_parameter_counts({k: row for k, row in header.items() if k not in excluded}, config=config,
                file_backed=backed, tied=any(ties), head_aliases=output_head_aliases(profile)).values())
    params = sum(u["in_features"] * u["out_features"] for u in units.values())
    require(params <= total, "PQX units exceed checkpoint inventory")
    topology = asdict(build_sequential_topology(layers.values(), lambda a, b: f"{a.module}->{b.module}",
                                               fixed_resident=fixed_resident, fixed_wire=fixed_wire))
    config_sha256, index_sha256 = bytes_sha256hex(config_bytes), bytes_sha256hex(index_bytes) if index_bytes is not None else None
    return dict(lane=lane.id, compat_profile=compat_profile, must_understand=list(must_understand), q_half_bits=half, gated=True,
                profile=profile.name, pact=asdict(structure.pact), model=str(model.resolve()), tensor_parallel=TOPOLOGIES[layout_name or "tp1"][1],
                architectures=config["architectures"], model_type=config.get("model_type"), config_sha256=config_sha256,
                index_sha256=index_sha256, topology_sha256=codec.sha256(topology),
                experts=spec.get("experts", NEW_CAMPAIGN_EXPERTS), stacks=stacks, expert_units=routed, units=units,
                rank_shapes={n: [u["out_features"], u["in_features"]] for n, u in units.items()},
                producer_modules={n: k.removesuffix(".weight") for n, k in sources.items()},
                output_head_tensor=head, source_keys=sources, format_entries=entries, passthrough=fixed,
                fixed_members={}, fixed_entries={}, shared_files={}, fixed_source_bytes=sizes,
                quantizable_params=params, total_unique_params=total, unquantizable_unique_params=total - params,
                **dict(source_scales=bound) if bound else {}, **dict(source_rows=source_rows) if source_rows else {},
                **dict(roster_sha256=pool_roster_sha256(config_sha256, index_sha256, units, sources, source_rows, routed, {
                    b.module: [f for _, f in b.candidate_formats] for b in chain.from_iterable(layers.values())}),
                       release_topology=layout_name, kv=kv_layout(text, count, release, layout_name),
                       artifact=artifact_contract(sizes, pairs, scales, release, layout_name)) if layout_name else {},
                **dict(excluded_source_bytes={k: spans[k] for k in header if k in excluded}) if components else {},
                **dict(fixed_wire=wire, fixed_resident=base, **uma, **dict(tables=tables) if tables else {},
                       **dict(partition=spec["partition"]) if owner is not None else {}) if owner is not None or tables or uma or layout_name
                else {}), topology


def campaign_plan_documents(spec, base):
    pqx = spec.get("lane") == "pqx"
    if pqx:
        require({"model", "tensor_parallel", "candidate_formats"} <= spec.keys(), "incomplete PQX Stage 0 spec")
        from .pqx_topology import topology_degree

        want = topology_degree(spec)
        require(type(spec["tensor_parallel"]) is int and spec["tensor_parallel"] == want, f"PQX requires tensor_parallel={want}")
    from .model_profiles import detect_profile

    plan_extra = {} if pqx else wire_scale_policy(spec)
    scale_group_k = plan_extra.get("scale_group_k")
    if not pqx and any(k in spec for k in ("unified_memory", "platform_tier", "target_platform", "platform")):
        resolved_uma = resolve_unified_memory((spec,))
        if "unified_memory" in spec:  # Declared only: an undeclared plan keeps its earlier bytes.
            plan_extra["unified_memory"] = resolved_uma
    degree = spec["tensor_parallel"]
    require(type(degree) is int and degree > 0, "tensor_parallel must be a positive integer")
    campaign_experts({"experts": spec.get("experts", NEW_CAMPAIGN_EXPERTS)})
    model = base / spec["model"]
    config_bytes = (model / "config.json").read_bytes()
    config = campaign_json(config_bytes)
    source_index = model / "model.safetensors.index.json"
    profile = detect_profile(str(model), config=config)
    structure = profile.structure_spec()
    if structure is None or not structure.pact.declared:
        raise ValueError(f"{profile.name} has no declared PACT scope")
    lane = load_lane_spec(spec["lane"])
    if pqx:
        return _pqx_plan(spec, model, config, config_bytes, profile, structure, lane)
    if lane.export_container != "tessera":
        raise ValueError(f"unsupported PACT campaign lane {lane.id}")
    placement = None
    if degree > 1:
        from .serving_profile_data import load_serving_profile_metadata

        placement = load_serving_profile_metadata(spec["serving_profile"]).tensor_parallel
        require(placement.world_size == degree, "serving profile and campaign world sizes differ")
    count = profile.pact_layer_count(config)
    require(count is not None, "PACT requires the decoder layer count")
    layer_prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
    menus = {k: v for k, v in spec["candidate_formats"].items() if k != "embedding"}
    manifest = spec.get("fixed_wire_manifest", {})
    if "platform_tier" in spec:
        tier = spec["platform_tier"]
        menus = {k: allowed_formats_for_tier(tier, formats) for k, formats in menus.items()}
        require(set(manifest.values()) == set(allowed_formats_for_tier(tier, manifest.values())),
                f"platform tier {tier} excludes a required format")
    fixed_patterns = spec.get("fixed_bf16", ())
    head_aliases = output_head_aliases(profile)
    pinned_head = any(map(profile.is_pinned_name, head_aliases))
    declared = {name: name.removesuffix(".weight") for name in menus.keys() | manifest.keys()}
    explicit_head = any(stem in head_aliases for stem in declared.values())
    surface = tessera_surface()
    head_tensor = head_recipe = head_runtime = None
    if explicit_head:
        head_tensor = _head_source(model, profile)
        require(not pinned_head, f"output head {head_tensor} is pinned")
        require(not any(fnmatchcase(head_tensor, p) for p in fixed_patterns),
                f"output head {head_tensor} is in fixed_bf16")
        try:
            _, dense, packed, routed = surface.quantizable(model, selected=(head_tensor,), config=config)
        except SystemExit as exc:
            raise ValueError(f"Tessera refused output head {head_tensor}: {exc}") from exc
    else:
        _, dense, packed, routed = surface.quantizable(model)
    admitted_heads = {tensor for tensor in dense if tensor.removesuffix(".weight") in head_aliases}
    if explicit_head or admitted_heads:
        from tessera.export_serving import construction_entry
        from .lane_eligibility import ServingContext
        from .pact_campaign_io import qualified_image

        head_tensor = head_tensor or _head_source(model, profile)
        require(admitted_heads == {head_tensor}, f"Tessera did not admit the exact output head {head_tensor}")
        head_recipe = profile.live_to_recipe_name(profile.live_output_head_name())
        census = construction_entry(config["architectures"])
        head_runtime = censused_head_owner(tuple(config["architectures"]), head_tensor)
        serving = (spec.get("environment") or {}).get("serving") or {}
        image = serving.get("image", census["runtime"]["image"])
        platform, = {cell["platform"] for cell in qualified_image(config, image)}
        head_context = ServingContext(platform, "dense", "resident", image, "eager")
        if explicit_head:
            menus = _bind_head_alias(menus, head_aliases, head_recipe)
            manifest = _bind_head_alias(manifest, head_aliases, head_recipe)
    if head_recipe or any(map(candidate_scale_group_k, chain(manifest.values(), *menus.values()))):
        menus = {key: [candidate_format(fmt) for fmt in formats] for key, formats in menus.items()}
        manifest = {name: candidate_format(fmt) for name, fmt in manifest.items()}
        if head_recipe in menus and head_recipe in manifest:
            common = spec["candidate_formats"].keys() & spec["fixed_wire_manifest"].keys()
            require(tuple(menus[head_recipe]) == (manifest[head_recipe],)
                    and any(declared[name] in head_aliases for name in common),
                    "conflicting output head declarations in candidate_formats and fixed_wire_manifest")
    header = read_artifact_header(model)
    for sources in (dense, routed):
        for key in sources:
            if header[key]["dtype"] in _PACKED_BYTE_DTYPES:
                sources[key] = _logical_shape(key, header, config)
    draft = set()
    prefix = structure.mtp_source_prefix
    if prefix and prefix.startswith(profile.body_layer_prefix() + "."):
        require(_mtp_layer_count(config) == 1, "expected one appended MTP layer")
        draft = {key for key in header if key.startswith(prefix)}
        require(draft & dense.keys(), f"missing appended MTP layer at {prefix}")
    # The profile declares these checkpoint keys source-precision, as the exporter copies them.
    source_only = profile.source_passthrough_prefixes()
    # Tessera selects routed weights by stack. Keep a whole draft or passthrough stack at source.
    for experts in (packed, routed):
        for key in [k for k in experts if k in draft or k.startswith(source_only)]:
            del experts[key]
    sizes = {k: row["data_offsets"][1] - row["data_offsets"][0] for k, row in header.items()}
    fixed = {}
    for pattern in fixed_patterns:
        matches = [k for k in dense if fnmatchcase(k, pattern)]
        if not matches or fixed.keys() & set(matches):
            raise ValueError(f"empty or overlapping fixed BF16 group {pattern}")
        for k in matches:
            if header[k]["dtype"] != "BF16" or sizes[k] != 2 * prod(dense[k]):
                raise ValueError(f"expected a two-byte source tensor at {k}")
            fixed[k] = sizes[k]
    from .ngram_source import table_patterns, table_tensors, validate_table_headers
    tables = table_patterns(spec.get("file_backed_tables"), config, profile)
    if tables is not None:
        rows = table_tensors(header, tables)
        validate_table_headers(rows, offload=True)
        fixed.update({k: sizes[k] for k in rows})
    shared = {}
    if offload := spec.get("disk_offload"):
        index, files = shared_files(offload, base, rows if tables else {k: header[k] for k in fixed})
        shared = dict(weight_map=index, files=files, payload_bytes=sum(fixed[k] for k in index))
        if "row_binding" in offload:
            shared["row_binding"] = read_pin(base, offload["row_binding"])
            if tables:
                require(shared["row_binding"].get("shard_sha256") == {k: v["sha256"] for k, v in files.items()},
                        "file-backed shard hashes differ from the row binding")
    entries = {fmt: format_entry(fmt) for formats in menus.values() for fmt in formats}
    if head_recipe in manifest:
        fmt = manifest[head_recipe]
        entries.setdefault(fmt, format_entry(fmt))
    groups = defaultdict(dict)
    producer_modules = {}
    passthrough = {}
    source_keys = {}
    source_shapes = {}
    for tensor, shape in dense.items():
        name = tensor.removesuffix(".weight")
        is_head = tensor == head_tensor
        recipe = head_recipe if is_head else profile.live_to_recipe_name(name)
        # Unselected routers stay BF16 in the producer even without a plan entry.
        if surface.MOE_ROUTER.fullmatch(tensor):
            continue
        if (tensor in draft or tensor in fixed or tensor.startswith(source_only)
                or (pinned_head if is_head else profile.is_pinned_name(recipe))):
            passthrough[tensor] = "PASSTHROUGH"
            continue
        producer = name
        group = recipe if is_head else structure.fused_group_for(recipe) or recipe
        if not is_head:
            # Retain the checkpoint namespace for fused owners.
            _, suffix = group.removeprefix(layer_prefix).split(".", 1)
            _, member = recipe.removeprefix(layer_prefix).split(".", 1)
            require(name.endswith(member), f"cannot map checkpoint owner for {name}")
            producer = name.removesuffix(member) + suffix
        require(producer_modules.setdefault(group, producer) == producer, "ambiguous checkpoint fusion")
        groups[group][recipe] = prod(shape)
        source_keys[recipe] = tensor
        source_shapes[recipe] = tuple(shape)
    stacks = {**dict.fromkeys(surface.expert_stacks(routed), surface.MOE_SOURCE_UNPACKED),
              **dict.fromkeys(surface.packed_expert_stacks(packed), spec.get("packed_source_layout"))}
    requests = {k: _expert_request(entries[menus["routed_moe"][0]], layout) for k, layout in stacks.items()}
    projected = surface.project_expert_plan({**routed, **packed}, config, requests)["stacks"]
    layouts, expert_units = {}, {}
    for stack, record in projected.items():
        group = profile.live_to_recipe_name(stack)
        layouts[group] = {"source": stack, "source_layout": record["source_layout"],
                          "layer": int(group.removeprefix(layer_prefix).split(".", 1)[0]),
                          "experts": len({u["expert"] for u in record["units"]})}
        for unit in record["units"]:
            name = profile.live_to_recipe_name(unit["tensor"].removesuffix(".weight"))
            expert_units[name] = unit
            source_shapes[name] = unit["rows"], unit["cols"]
            groups[group][name] = prod(source_shapes[name])

    if layouts and structure.pact.dense_layer_end is not None:
        require(min(s["layer"] for s in layouts.values()) == structure.pact.dense_layer_end,
                "first routed checkpoint layer differs from the profile")

    wrappers = {name: stem for name, stem in declared.items()
                if stem not in head_aliases and (stem in ("head", "lm_head") or stem.endswith(".lm_head"))}
    if wrappers:
        body = {name.removesuffix(".weight"): profile.live_to_recipe_name(name.removesuffix(".weight"))
                for name in dense if name != head_tensor}
        body.update({producer_modules.get(group, group): group for group in groups if group != head_recipe})
        body = {name: group for name, group in body.items() if group.startswith(layer_prefix)}
        body |= {group: group for group in body.values()}
        roles = {group.removeprefix(layer_prefix).split(".", 1)[1] for group in body.values()}
        for name, stem in wrappers.items():
            require(stem in body or stem in roles, f"unknown output head alias {name} for {profile.name}")
        aliases = {name: body.get(stem, stem) for name, stem in wrappers.items()}
        bound_menus, bound_manifest = ({aliases.get(name, name): value for name, value in mapping.items()}
                                       for mapping in (menus, manifest))
        require(len(bound_menus) == len(menus) and len(bound_manifest) == len(manifest),
                "ambiguous decoder declarations in the campaign spec")
        menus, manifest = bound_menus, bound_manifest

    fixed_entries, fixed_members = {}, {}
    require(manifest.keys() <= groups.keys(), "fixed frame absent from the checkpoint")
    rank_shapes = {}
    if placement:
        verdicts = activation_k_verdicts(entries, dict(spec=spec, config_sha256=bytes_sha256hex(config_bytes),
                                         index_sha256=file_sha256hex(source_index) if source_index.exists() else None))

    fused = {g.target_suffix: g.member_suffixes for g in structure.fused_groups}
    layers = defaultdict(list)
    body_layers = set()
    for group, weights in groups.items():
        is_head = group == head_recipe
        if is_head:
            layer, role = count, group
        else:
            require(group.startswith(layer_prefix), f"block is outside the body layer prefix: {group}")
            index, role = group.removeprefix(layer_prefix).split(".", 1)
            layer = int(index)
            body_layers.add(layer)
        members = tuple(weights)
        if role in fused:
            members = tuple(group.removesuffix(role) + suffix for suffix in fused[role])
            if set(members) != weights.keys():
                raise ValueError(f"incomplete fused group {group}")
        category = "routed_moe" if group in layouts else "dense"
        formats = menus.get(group, menus.get(role, menus[category]))
        if group in manifest:
            require(manifest[group] in entries, f"unknown fixed format for {group}")
            formats = [manifest[group]]
        if is_head:
            formats = _head_formats(formats, entries, source_shapes[group], degree, head_runtime, head_context)
        if placement:
            local = {}
            for unit in members:
                axis = placement.kind_for(unit)
                require(not is_head or axis == "column", f"output head {unit} needs TP column placement")
                if splits := structure.pact.tp_splits_for_role(unit.rsplit(".", 1)[-1]):
                    require(splits == (degree if axis == "row" else 1), f"PACT/serving K split differs for {unit}")
                allowed = {}
                for fmt in formats:
                    try:
                        allowed[fmt] = rank_shape(fmt, source_shapes[unit], degree, axis, category, verdicts=verdicts)
                    except ValueError:
                        continue
                formats = [fmt for fmt in formats if fmt in allowed]
                require(formats, f"no contract-supported TP{degree} candidate for {group}/{unit}")
                shape, = set(allowed.values())
                local[unit] = shape
            rank_shapes.update(local)
        for family, k in dict.fromkeys((grid_family(entries[f]["grid"]), entries[f].get("scale_group_k"))
                                      for f in formats):
            if k := k or family_default_scale_group_k(family, scale_group_k):
                _check_scale_shapes(members, source_shapes, rank_shapes, family, k)
        if group in manifest:
            fixed_members[group] = list(members)
            entry = entries[manifest[group]]
            if group in layouts:
                stack = layouts[group]
                fixed_entries[stack["source"]] = dict(entry, source_layout=stack["source_layout"])
            else:
                fixed_entries.update({source_keys[unit]: entry for unit in members})
            continue
        candidates = tuple((fmt, fmt) for fmt in formats)
        require(candidates and len(candidates) == len(set(candidates)), f"empty or duplicate menu for {group}")
        block = BlockTopology(layer, role, group, members, group, group, candidate_formats=candidates)
        layers[layer].append(block)
    if body_layers != set(range(count)):
        raise ValueError("the block roster differs from the source layer count")
    ordered = [sorted(layers[i], key=lambda b: b.module) for i in range(count)]
    if count in layers:
        ordered.append(layers[count])
    if head_recipe:
        choices = [{fmt for _, fmt in block.candidate_formats} for layer in ordered for block in layer]
        families = [{fmt.split("_R")[0] for fmt in menu} for menu in choices]
        require(choices and set.intersection(*families, *({fmt.split("_R")[0]} for fmt in manifest.values())),
                "output head requires a uniform bootstrap family")
        require(placement_feasible(families),
                "output head requires an alternating held-out placement for mixed families")
        require(set.intersection(*choices, *({fmt} for fmt in manifest.values())),
                "output head requires one exact format for a uniform control")
    embedding_plan = _plan_embedding(spec, config, header, fixed_patterns, degree)
    mtp_plan = _plan_mtp_modules(spec, config, profile, structure, surface, header, degree,
                                placement=placement, scale_group_k=scale_group_k)
    if {"scale_grid", "scale_group_k"} & plan_extra.keys():
        lookup = embedding_entries(embedding_plan) if embedding_plan else {}
        if scale_group_k not in (None, 16):
            require(all(entry.get("grid") != "E2M1x2" or entry.get("scale_group_k") == 16 for entry in lookup.values()),
                    "E2M1x2 embedding requires scale_group_k=16")
        planned = chain(lookup.values(), fixed_entries.values(), (mtp_plan or {}).get("entries", {}).values(),
                        (entries[fmt] for layer in ordered for block in layer for _, fmt in block.candidate_formats))
        require(any(entry.get("grid") == "E2M1x2" for entry in planned),
                "scale_grid and scale_group_k require an E2M1x2 format")
    quantized_sources = set(source_keys.values()) | set(packed) | set(routed)
    if embedding_plan is not None:
        quantized_sources.add(embedding_plan["tensor"])
    if mtp_plan is not None:
        quantized_sources.update(mtp_plan.pop("quantized_sources"))
        rank_shapes.update(mtp_plan.pop("rank_shapes"))  # The rank-frame slicer reads one table for all the units.
    fixed_source = {k: size for k, size in sizes.items() if k not in quantized_sources}
    # Count unique registered model parameters; serialized buffers remain in fixed_source_bytes.
    registered_params, registered_buffers, tied = _registered_model_buffers(model, config)
    parameters = checkpoint_parameter_counts(
        header, config=config, file_backed=rows if tables else (),
        registered_params=registered_params, registered_buffers=registered_buffers,
        tied=tied, quantized_sources=quantized_sources, head_aliases=head_aliases)
    optional_params = {"vision": 0, "mtp": 0}
    for key, n in parameters.items():
        component = "mtp" if key in draft else optional_component(key, config)
        if component:
            optional_params[component] += n
    unique_params = sum(parameters.values())
    quantizable_params = sum(sum(weights.values()) for name, weights in groups.items() if name not in manifest)
    if embedding_plan and "formats" in embedding_plan:
        quantizable_params += prod(embedding_plan["shape"])
    require(unique_params >= quantizable_params, "quantizable parameters exceed the checkpoint inventory")
    # Headers give a source estimate. Pricing replaces it with unique live storage on each rank.
    emb_resident = rank_bytes(embedding_plan, reference_format(embedding_plan))[0] if embedding_plan else 0
    resident = (sum(fixed_source.values()) - shared.get("payload_bytes", 0) + emb_resident,) if degree == 1 else tuple(read_pin(base, spec["fixed_resident_by_rank"], allow_size_only=True))
    require(len(resident) == degree and all(type(n) is int and n >= 0 for n in resident), "invalid rank placement")
    fixed_wire = spec.get("fixed_wire", None if manifest else 0)
    if "fixed_wire" in spec:
        require(type(fixed_wire) is int and fixed_wire >= 0, "fixed_wire must be a nonnegative integer")
    topology = build_sequential_topology(ordered, lambda a, b: f"{a.group_name}->{b.group_name}",
                                         fixed_resident=resident, fixed_wire_manifest=manifest, fixed_wire=fixed_wire)
    topology_doc = asdict(topology)
    runtime_modules = {module: head_runtime if module == head_recipe else profile.to_vllm_internal_name(module)
                       for module in groups}
    if embedding_plan is not None:
        plan_extra["embedding"] = embedding_plan
    if mtp_plan is not None:
        plan_extra["mtp_plan"] = mtp_plan
    block_owners(dict(producer_modules=producer_modules, runtime_modules=runtime_modules, stacks=layouts,
                      fixed_members=fixed_members, source_keys=source_keys, output_head_tensor=head_tensor,
                      **plan_extra),
                 topology_doc, config=config)
    from .prompt_encoder import checkpoint_reference_impl_files
    # The streamed teacher (pact_campaign_gold) binds the declared reference code by these digests.
    if reference := checkpoint_reference_impl_files(model, config):
        plan_extra["reference_impl_files"] = reference
    if tables:
        plan_extra["file_backed_tables"] = tables
    if "expert_parallel" in spec:
        ep = spec["expert_parallel"]
        require(type(ep) is int and ep > 0, "expert_parallel must be a positive integer")
        plan_extra["expert_parallel"] = ep
    if damping := wire_damping_policy(spec):  # an absent key keeps the legacy plan digest
        plan_extra["ldlq_sigma"] = damping
    if window := wire_window_policy(spec):
        plan_extra.update(window)
    # Stage 4 planning, the teacher worker and acceptance read a declared mode from plan_inputs.json.
    require(spec.get("teacher_reference_mode", TEACHER_REFERENCE_MODES[0]) in TEACHER_REFERENCE_MODES,
            "teacher_reference_mode must be resident_vllm or streamed_native")
    return dict(profile=profile.name, pact=asdict(structure.pact), topology_sha256=codec.sha256(topology_doc),
        config_sha256=bytes_sha256hex(config_bytes), index_sha256=file_sha256hex(source_index) if source_index.exists() else None,
        producer_modules=producer_modules, output_head_tensor=head_tensor,
        runtime_modules=runtime_modules, **plan_extra,
        lane=lane.id, architectures=config["architectures"], model_type=config.get("model_type"), engine_options=spec.get("engine_options", {}), environment=spec.get("environment"), model=str(model.resolve()), tensor_parallel=degree, rank_shapes=rank_shapes,
        **{k: spec[k] for k in ("platform_tier", "target_platform", "platform", "mixed_specs", "execution_mode", "graph_mode", "teacher_reference_mode")
           if k in spec},
        experts=spec.get("experts", NEW_CAMPAIGN_EXPERTS),
        # The producer states the TP axis of each unit, for the rank-local shape check of the writer (tessera#2406).
        **({"tp_activation_k": verdicts, "tp_axes": {unit: placement.kind_for(unit) for unit in rank_shapes}}
           if placement else {}),
        shared_files=shared, format_entries=entries, fixed_members=fixed_members, fixed_entries=fixed_entries, passthrough=passthrough, fixed_source_bytes=fixed_source,
        source_keys=source_keys, expert_units=expert_units, stacks=layouts, quantizable_params=quantizable_params,
        total_unique_params=unique_params, unquantizable_unique_params=unique_params - quantizable_params,
        optional_params=optional_params), topology_doc


def _checked_export_entry(entry, fmt, location):
    family, contract, q256 = format_lane(fmt)
    grid = entry["grid"]
    k = candidate_scale_group_k(fmt)
    require(not {"unit_q256", "unit_scale_group_k"}.intersection(entry) and grid_family(grid) == family
            and entry.get("scale_group_k") == k
            and ("scale_group_k" not in entry or type(entry["scale_group_k"]) is int)
            and type(entry["q256"]) is int and entry["q256"] == q256
            and grid_activation_contract(grid, entry.get("activation_contract")) == contract,
            f"plan entry differs from the assigned format at {location}")
    return entry


_QKVZ_WIRE_ROLES = (("in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2"), ("in_proj_z",))


def _qkvz_sources(plan, module, members, native):
    prefix = module.removesuffix("in_proj_qkvz")
    owners = [prefix + leaf for leaf in ("in_proj_qkv", "in_proj_z")]
    expected_native = plan.get("producer_modules", {}).get(module, module)
    require(native == expected_native and native.replace("model.language_model.", "model.", 1) == module
            and list(members) == owners, f"{module}: invalid QKVZ owners")
    source = native.removesuffix("in_proj_qkvz")
    keys = [source + leaf + ".weight" for leaf in ("in_proj_qkv", "in_proj_z")]
    require([plan["source_keys"].get(m) for m in members] == keys, f"{module}: invalid QKVZ source binding")
    return [(keys[0], role) for role in _QKVZ_WIRE_ROLES[0]] + [(keys[1], _QKVZ_WIRE_ROLES[1][0])]


def export_plan(spec, base, output):
    """Expand one solver assignment to the complete producer plan in checkpoint names."""
    inputs = read_pin(base, spec["plan_inputs"])
    topology = read_pin(base, spec["topology"])
    require(inputs["topology_sha256"] == spec["topology"]["sha256"], "different export topology")
    assignment = read_pin(base, spec["assignment"])
    entries = dict(inputs["passthrough"])
    require(all(entry in ("BF16", "PASSTHROUGH") for entry in entries.values()),
            "invalid passthrough plan entry")
    edition = resolve_platform_tier(spec.get("platform", inputs.get("platform_tier", "blackwell")))
    fixed = {}
    for block, fmt in topology.get("fixed_wire_manifest", {}).items():
        require(tier_admits(edition, fmt, fixed=True), f"{edition} excludes fixed format {fmt}")
        if fmt in ("BF16", "PASSTHROUGH"):
            continue
        stack = inputs["stacks"].get(block)
        tensors = ([stack["source"]] if stack is not None else
                   [inputs["source_keys"][unit] for unit in inputs["fixed_members"][block]])
        fixed.update(dict.fromkeys(tensors, fmt))
    require(inputs["fixed_entries"].keys() == fixed.keys() and entries.keys().isdisjoint(fixed),
            "fixed plan entry roster differs from topology")
    entries.update({tensor: _checked_export_entry(inputs["fixed_entries"][tensor], fmt, tensor)
                    for tensor, fmt in fixed.items()})
    expected = {unit for block in topology["blocks"] for unit in block["members"]}
    if (emb := inputs.get("embedding")) and "formats" in emb:
        expected.add(emb["owner"])
    require(assignment.keys() == expected, "export assignment differs from planned members")
    domain = refinement_domain(spec, base, topology, plan=inputs, serving_image=spec.get("image"))
    for index, block in enumerate(topology["blocks"]):
        members = block["members"]
        module = block["module"]
        if module.rsplit(".", 1)[-1] == "in_proj_qkvz":
            native = inputs.get("producer_modules", {}).get(module, module)
            _qkvz_sources(inputs, module, members, native)
            specs = inputs.get("mixed_specs", {})
            for key in (module, str(index)):
                rows = specs.get(key, [])
                for row in rows if isinstance(rows, list) else [rows]:
                    if row["kind"] == "dense_mixed":
                        require(row.get("member_wire_roles") == [list(g) for g in _QKVZ_WIRE_ROLES]
                                and row.get("role_names") == [r for g in _QKVZ_WIRE_ROLES for r in g],
                                f"{module}: invalid QKVZ slices")
        choices = {unit: assignment[unit] for unit in members}
        formats = set(choices.values())
        menus = assignment_menus(block, domain)
        require(all(f in menus[u] for u, f in choices.items()) and all(tier_admits(edition, fmt) for fmt in formats),
                f"export assignment outside menu for {block['module']}")
        stack = inputs["stacks"].get(block["module"])
        seed = {fmt for _, fmt in block["candidate_formats"]}
        entries_by_format = inputs["format_entries"]
        checked = {f: _checked_export_entry(entries_by_format[f] if f in seed or f in entries_by_format else format_entry(f),
                                            f, module) for f in formats}
        selected = {unit: checked[fmt] for unit, fmt in choices.items()}
        if len(formats) > 1:
            selected = {unit: dict(entry, activation_contract=format_lane(choices[unit])[1])
                        for unit, entry in selected.items()}
        first = selected[members[0]]
        if len(formats) > 1 or stack:
            from .commingling_receipt import admit_family_rungs
            from .activation_operators import grid_activation_contract
            from .tessera_formats import FUSED_MODULE_RUNG_FIELDS, fused_shared_signature
            require(all(entry.keys() <= {"grid", "q256", "activation_contract", "scale_group_k"} for entry in selected.values()),
                    "export format metadata differs from selected candidate")
            structure = "routed_moe" if stack else "dense"
            schemes = {fused_shared_signature(fmt, FUSED_MODULE_RUNG_FIELDS, structure=structure) for fmt in formats}
            require(None not in schemes and len(schemes) == 1, "mixed family or activation contract")
            family = choices[members[0]].split("_R")[0]
            contract = grid_activation_contract(first["grid"], first.get("activation_contract"))
            rates = [entry["q256"] for entry in selected.values()]
            admit_family_rungs(family, structure, contract, rates)
        if stack:
            entry = dict(first, source_layout=stack["source_layout"])
            if len(formats) > 1:
                from .pact_v2_mixed_domain import routed_profiles
                from .tessera_runtime_contract import packaged_routed_unit_capability
                units = inputs["expert_units"]
                default_k = family_default_scale_group_k(family, inputs.get("scale_group_k", 16))
                groups = [item.get("scale_group_k", default_k) for item in selected.values()]
                routed_profiles(family, members, units[members[0]]["cols"], rates, scale_groups=groups)
                if any("scale_group_k" in item for item in selected.values()):
                    entry["scale_group_k"] = groups[0]
                if len(set(groups)) > 1:
                    entry["unit_scale_group_k"] = {
                        units[m]["tensor"].removesuffix(".weight"): k for m, k in zip(members, groups, strict=True)
                        if k != groups[0]}
                _, capability = packaged_routed_unit_capability()
                entry[capability["plan_field"]] = {
                    units[m]["tensor"].removesuffix(".weight"): rate for m, rate in zip(members, rates, strict=True)
                    if rate != first["q256"]}
            entries[stack["source"]] = entry
        else:
            entries.update({inputs["source_keys"][unit]: entry for unit, entry in selected.items()})
    if emb := inputs.get("embedding"):
        unified = resolve_unified_memory((inputs, spec))
        fmt = selected_format(emb, assignment, unified)
        require("formats" not in emb or tier_admits(edition, fmt, fixed=True), f"{edition} excludes embedding format {fmt}")
        if placement := embedding_placement(emb, fmt, unified):
            entries[emb["tensor"]] = dict(passthrough="BF16", placement=placement)
        elif is_mcw1_format(fmt):
            require(embedding_entries(emb)[fmt] == mcw1_plan_entry(fmt), f"plan entry differs from {fmt} at {emb['tensor']}")
            entries[emb["tensor"]] = mcw1_plan_entry(fmt)
        elif fmt != "BF16":
            entries[emb["tensor"]] = _checked_export_entry(embedding_entries(emb)[fmt], fmt, emb["tensor"])
    if mtp := inputs.get("mtp_plan"):
        for mod, fmt in mtp["formats"].items():
            require(tier_admits(edition, fmt, fixed=True) and not is_mcw1_format(fmt),
                    f"{edition} excludes MTP format {fmt} at {mod}")
        entries.update(mtp["entries"])
    if "scale_group_k" in inputs and has_explicit_scale_groups(inputs):
        for tensor, entry in entries.items():
            if isinstance(entry, dict) and entry.get("grid") == "E2M1x2" and "scale_group_k" not in entry:
                entries[tensor] = dict(entry, scale_group_k=inputs["scale_group_k"])
    from tessera.serving_plan import validate_serving_plan
    from .tessera_formats import validate_scale_group
    # Older producer schemas cannot spell FP8 MX. Validate all other fields on those pins.
    mx = set()
    for name, item in entries.items():
        if not isinstance(item, dict) or item.get("grid") != "E4M3":
            continue
        if "unit_scale_group_k" in item:
            groups = item["unit_scale_group_k"]
            require(name.endswith(".experts") and isinstance(groups, dict) and groups and "scale_group_k" in item,
                    f"{name}: unit_scale_group_k requires an MX expert stack")
            for k in groups.values():
                validate_scale_group("TESSERA_E4M3_K1", k)
        if "scale_group_k" in item:
            validate_scale_group("TESSERA_E4M3_K1", item["scale_group_k"])
            mx.add(name)
    checked = entries
    if mx:
        try:
            validate_serving_plan({"probe.weight": dict(grid="E4M3", q256=1024, scale_group_k=128)})
        except ValueError:
            checked = entries | {name: {k: v for k, v in entries[name].items()
                                        if k not in ("scale_group_k", "unit_scale_group_k")} for name in mx}
    # Tessera d5fab080 cannot spell a lookup placement (C10). Validate all other fields on such a producer.
    if placed := [name for name, item in entries.items() if isinstance(item, dict) and "placement" in item]:
        try:
            validate_serving_plan({"model.embed_tokens.weight": dict(passthrough="BF16", placement="host_pinned")})
        except ValueError:
            checked = checked | dict.fromkeys(placed, "BF16")
    # Only the input embedding takes an MCW1 body (WIRE.md D6). Tessera d5fab080 cannot spell it (C11).
    lookup = [name for name, item in entries.items() if isinstance(item, dict) and item.get("body") == "MCW1"]
    require(lookup in ([], [(emb or {}).get("tensor")]), "only the input embedding may take an MCW1 body")
    if lookup:
        try:
            validate_serving_plan({"model.embed_tokens.weight": mcw1_plan_entry("TESSERA_MCW1_K7_R1024")})
        except ValueError:
            require(not tessera_supports_mcw1_embedding(), "the installed Tessera refuses its own MCW1 plan entry")
            checked = checked | dict.fromkeys(lookup, "BF16")
    validate_serving_plan(checked)
    write(output, "plan.json", indent2_json_file_bytes(entries))
    if shared := inputs["shared_files"]:
        write(output, "body-plan.json", indent2_json_file_bytes({k: v for k, v in entries.items() if k not in shared["weight_map"]}))


def has_explicit_scale_groups(plan):
    emb = plan.get("embedding")
    formats = chain(plan.get("format_entries", {}), embedding_entries(emb) if emb else (),
                    plan.get("mtp_plan", {}).get("formats", {}).values())
    return any(map(candidate_scale_group_k, formats))


def output_head_tensor(plan):
    if "output_head_tensor" in plan:
        return plan["output_head_tensor"]
    if plan.get("source_keys", {}).get("lm_head") == "lm_head.weight":
        return "lm_head.weight"
    return None


def is_output_head(info, plan):
    roles = info.get("source_roles") or info["roles"]
    return len(roles) == 1 and roles[0]["tensor"] == output_head_tensor(plan)


_EAGER_SHAPE = re.compile(r"M([1-9][0-9]*):N([1-9][0-9]*):K([1-9][0-9]*)")


def require_launch_geometry(name, info, record, m):
    shape = record.get("shape")
    match = _EAGER_SHAPE.fullmatch(shape) if isinstance(shape, str) else None
    require(match is not None and tuple(map(int, match.groups())) == (m, *info["local_shape"])
            and record["contract"] == info["contract"] and record["policy"] == info["family"] + ":resident",
            f"wrong native launch geometry or contract for {name}")


def local_geometry(info, plan):
    roles = info["source_roles"]
    if plan["tensor_parallel"] == 1:
        shapes = [(r["rows"], r["cols"]) for r in roles]
    else:
        rank_shapes = plan.get("rank_shapes", {})
        shapes = []
        for unit in info["member_order"]:
            require(unit in rank_shapes, f"missing rank shape for {unit}")
            shapes.append(rank_shapes[unit])
    return [rows for rows,_ in shapes], launch_shape(info, roles, shapes)


def launch_shape(info, roles, shapes):
    if "source_layout" in info:
        shapes = [s for r,s in zip(roles,shapes,strict=True) if r["expert"] == roles[0]["expert"] and r["group"] == "w13"]
    columns, = {cols for _,cols in shapes}
    return sum(rows for rows,_ in shapes), columns


def manifest_role_formats(info):
    from tessera.metadata import ROUTES
    from .tessera_formats import validate_scale_group

    if info.get("family") == MCW1_FAMILY:  # The lookup body has no Tessera route.
        return [mcw1_module_format(info)], "bf16_unquantized"
    for item in chain((info,), info.get("roles", ())):
        if "scale_group_k" in item:
            grid, = ROUTES[info["family"]]["grids"]
            validate_scale_group(grid_family(grid), item["scale_group_k"])
    if "role_formats" in info:
        formats = [info["role_formats"][m] for m in info["member_order"]]
        contract = info["contract"]
    else:
        route = ROUTES[info["family"]]
        contract = info.get("activation_contract") or route["activation_contract"]
        grid, = route["grids"]
        family = grid_family(grid)
        formats = []
        for role in info["roles"]:
            require(role.get("family", info["family"]) == info["family"] and role.get("grid", grid) == grid
                    and role.get("activation_contract", contract) == contract, "role differs from module family or contract")
            k = role.get("scale_group_k", info.get("scale_group_k")) if grid == "E4M3" else None
            formats.append(candidate_format(f"{family}_R{role['q256']}", contract, scale_group_k=k))
    if "source_layout" in info or info.get("structure") == "routed_moe":
        validate_routed_formats(formats)
    return formats, contract


def assignment_tag(formats):
    distinct = set(formats)
    return next(iter(distinct)) if len(distinct) == 1 else "mixed-" + codec.sha256(formats)


def manifest_format(info):
    formats, contract = manifest_role_formats(info)
    fmt, = set(formats)
    return fmt, contract


def require_tessera_plan(plan, stage):
    """Refuse non-Tessera plans explicitly before reading omitted Tessera-only keys."""
    lane = plan.get("lane", "tessera")
    require(lane == "tessera", f"{stage} requires a tessera plan, got lane={lane!r}")


def block_owners(plan, topology, *, config=None, contract=None):
    require_tessera_plan(plan, "block_owners")
    blocks = producer_blocks(plan, topology)
    members = {block["module"]: block["members"] for block in blocks}
    require(len(members) == len(blocks), "duplicate module in the block roster")
    dense, runtime = plan.get("producer_modules", {}), plan.get("runtime_modules", {})
    stacks = {block: row["source"] for block, row in plan.get("stacks", {}).items()}
    require(dense.keys() == members.keys() - stacks.keys() and stacks.keys() <= members.keys(),
            "producer module mapping differs from the block roster")
    require(runtime.keys() == members.keys(), "runtime module mapping differs from the block roster")
    owners = {block: (native, runtime[block]) for block, native in (dense | stacks).items()}
    require_distinct_block_owners(owners)
    output_head = output_head_tensor(plan)
    config = config or plan
    architectures = tuple(config.get("architectures", ()))
    from .model_profiles import profile_from_config
    profile = profile_from_config(config) if architectures else None
    head_names = output_head_aliases(profile) if profile else ("lm_head",)
    head_blocks = {}
    for block in dense:
        for unit in members[block]:
            tensor = plan["source_keys"][unit]
            if tensor == output_head or tensor.removesuffix(".weight") in head_names:
                require(tensor == output_head and len(members[block]) == 1,
                        f"output head source binding differs at {block}")
                head_blocks[block] = tensor
    for block, (native, actual) in owners.items():
        if block in head_blocks and architectures:
            expected = censused_head_owner(architectures, head_blocks[block], contract=contract)
            owners[block] = expected, actual
        else:
            expected = profile.to_vllm_internal_name(block) if profile else block
        require(actual == expected, f"runtime module differs from the profile or construction census at {block}")
    require_distinct_block_owners(owners)
    for block, native in dense.items():
        owner = block.split(".")
        for unit in members[block]:
            tensor = plan["source_keys"][unit]
            source = tensor.removesuffix(".weight").split(".")
            leaf = unit.split(".")
            shared = len(commonprefix((owner, leaf)))
            tail = leaf[shared:]
            if tensor == output_head:
                expected = source
            elif not tail:
                expected = source + owner[shared:]
            else:
                require(source[-len(tail):] == tail, f"source tensor differs from the plan at {unit}")
                expected = source[:-len(tail)] + owner[shared:]
            require(native == ".".join(expected), f"producer module differs from the source at {block}")
    if emb := plan.get("embedding"):
        if architectures:
            owner, expected_rt = censused_embedding_owner(architectures, emb["tensor"], contract=contract)
            require(emb["owner"] == owner and emb["runtime_module"] == expected_rt,
                    "embedding runtime module differs from construction census")
        owners[emb["owner"]] = emb["owner"], emb["runtime_module"]
    if mtp := plan.get("mtp_plan"):
        for mod, rt in mtp["runtime_modules"].items():
            expected_rt = profile.to_vllm_internal_name(mod) if profile else mod
            require(rt == expected_rt, f"MTP runtime module differs from profile at {mod}")
            owners[mod] = mod, rt
    require_distinct_block_owners(owners)
    return owners


def sidecar_formats(plan, modules=None):
    """Return the fixed formats of the input embedding and the MTP modules.

    These frames are outside the block roster. No measured forward dispatches them through a block operator:
    the embedding dispatches its own gather, and a serve without a draft model does not build the MTP modules.
    """
    emb, mtp = plan.get("embedding"), plan.get("mtp_plan")
    result = dict(mtp["formats"]) if mtp else {}
    if emb and "format" in emb:
        result[emb["owner"]] = emb["format"]
    elif emb and modules is not None and emb["owner"] in modules:
        result[emb["owner"]] = modules[emb["owner"]]["format"]
    return result


def dispatched_modules(plan, modules):
    """Remove the embedding and MTP sidecars from a mapping that has module names as keys."""
    sidecars = sidecar_formats(plan)
    owner = plan.get("embedding", {}).get("owner")
    return {name: value for name, value in modules.items() if name not in sidecars and name != owner}


def _merged_seal(manifest):
    """Tessera ``verify_digests`` of a merged export: True (the default, and every export before v90), False or None."""
    identity = manifest.get("export_identity")
    options = identity.get("options", {}) if type(identity) is dict else None
    return options.get("verify_digests", True) if type(options) is dict else None


def merged_file_binding(manifest, digests, checkpoint):
    """The ``files`` that bind a merged export: content digests, or exact sizes for an internal size-mode export."""
    if "merged_from" not in manifest or _merged_seal(manifest) is not False:
        return digests
    return {name: (Path(checkpoint) / name).stat().st_size for name in digests}


def require_merged_partition(manifest, files=None, *, require_digests=False):
    """Check the ``merged_from`` evidence of a merged serving export and bind it to the export's files.

    A sealed export records ``output_sha256`` for each part; ``files`` then maps each merged shard to its digest.
    An internal size-mode export records ``output_sizes``; ``files`` then maps each shard to its exact size. A
    release passes ``require_digests`` and refuses size-mode evidence, as Tessera ``serving_parts`` does.
    """
    parts = manifest["merged_from"]
    sealed = _merged_seal(manifest)
    require(not require_digests or sealed is True, "a release requires a digest-sealed merged export")
    field, valid = ("output_sha256", is_sha256hex) if sealed is True else ("output_sizes", lambda n: type(n) is int and n > 0)
    require(type(sealed) is bool and type(parts) is list and parts and all(
        type(row) is dict and row.keys() == {"index", "path", field}
        and type(row["index"]) is int and row["index"] == index
        and type(row["path"]) is str and row["path"] and type(row[field]) is dict
        and all(name.endswith(".safetensors") and name == name.rsplit("/", 1)[-1] and valid(value)
                for name, value in row[field].items())
        for index, row in enumerate(parts)) and len({row["path"] for row in parts}) == len(parts),
        "invalid merged_from partition evidence")
    if files is not None:
        shards = {f"part-{row['index']:05d}-{name}": value for row in parts for name, value in row[field].items()}
        require(type(files) is dict and all(map(valid, files.values())) and files == shards,
                "merged_from shard digests or sizes differ from the export binding")


def deployed(plan, topo, manifest, *, config=None, files=None, contract=None, require_digests=False, unified_memory=None):
    """Bind producer module and role names to profile units in producer order.

    ``unified_memory`` is the deployment topology that Stage 3 priced, for a plan that declares none."""

    require_tessera_plan(plan, "deployed")
    require("export_partition" not in manifest, "unfinished export_partition shard")
    if "merged_from" in manifest:
        require_merged_partition(manifest, files, require_digests=require_digests)
    require(topo is not None or not plan["fixed_members"], "fixed frames require a topology")
    expected = {b["module"]: b["members"] for b in topo["blocks"]} if topo is not None else {}
    fixed = {m: fmt for m, fmt in topo["fixed_wire_manifest"].items()
             if fmt not in ("BF16", "PASSTHROUGH")} if topo is not None else {}
    menus = {b["module"]: {f for _, f in b["candidate_formats"]} for b in (topo or {}).get("blocks", ())
             if b.get("candidate_formats")}
    extra_fixed = sidecar_formats(plan)
    emb = plan.get("embedding")
    if emb and "formats" in emb and emb["owner"] in manifest["modules"]:
        expected[emb["owner"]] = [emb["owner"]]
    by_roster = {tuple(members): m for m, members in (
        expected
        | {m: plan["fixed_members"][m] for m in fixed}
        | ({plan["embedding"]["owner"]: [plan["embedding"]["owner"]]} if plan.get("embedding") else {})
        | (plan["mtp_plan"]["members"] if plan.get("mtp_plan") else {})
    ).items()}
    if topo is None:
        dense = plan.get("producer_modules", {})
        stacks = plan.get("stacks", {})
        sources = dense | {module: info["source"] for module, info in stacks.items()}
        if emb := plan.get("embedding"):
            sources[emb["owner"]] = emb["owner"]
        if mtp := plan.get("mtp_plan"):
            sources.update({m: m for m in mtp["formats"]})
        head = output_head_tensor(plan)
        architectures = tuple((config or plan).get("architectures", ()))
        if head and architectures:
            target = censused_head_owner(architectures, head, contract=contract)
            for module, native in dense.items():
                if native == head.removesuffix(".weight"):
                    require(plan["runtime_modules"][module] == target,
                            f"runtime module differs from the construction census at {module}")
                    sources[module] = target
        by_source = {source: module for module, source in sources.items()}
        require(len(by_source) == len(sources), "ambiguous producer module mapping")
    else:
        owners = block_owners(plan, topo, config=config, contract=contract)
    source_keys = {v: k for k,v in plan["source_keys"].items()}
    source_keys.update({v["tensor"]: k for k,v in plan["expert_units"].items()})
    if emb := plan.get("embedding"):
        source_keys[emb["tensor"]] = emb["owner"]
    if mtp := plan.get("mtp_plan"):
        source_keys.update({v: k for k, v in mtp["source_keys"].items()})
        source_keys.update({v["tensor"]: k for k, v in mtp["expert_units"].items()})
    modules, assignment = {}, {}
    for native, info in manifest["modules"].items():
        roles = [source_keys[r["tensor"]] for r in info["roles"]]
        grouped = list(dict.fromkeys(roles))
        if topo is None:
            require(native in by_source, f"unexpected producer module {native}")
            module = by_source[native]
        else:
            module = by_roster[tuple(grouped)]
            require(native == owners[module][0], f"producer module differs from the plan at {module}")
        if module.rsplit(".", 1)[-1] == "in_proj_qkvz" or native.rsplit(".", 1)[-1] == "in_proj_qkvz":
            require(module.endswith("in_proj_qkvz"), "unexpected QKVZ producer module")
            slices = _qkvz_sources(plan, module, grouped, native)
            require([(r["tensor"], r.get("role")) for r in info["roles"]] == slices, f"{module}: invalid QKVZ slices")
        require(module not in modules, "ambiguous producer module")
        candidates = (fixed[module],) if module in fixed else menus.get(module, plan.get("format_entries", {}))
        if emb and module == emb["owner"]:
            candidates = embedding_entries(emb)
        elif mtp and module in mtp["formats"]:
            candidates = (mtp["formats"][module],)
        formats, activation_contract = module_role_formats(info, source_keys, candidates=candidates)
        fmt = assignment_tag([formats[unit] for unit in grouped])
        source_roles = []
        for tensor, parts in groupby(info["roles"], key=lambda r: r["tensor"]):
            parts = list(parts)
            first = parts[0]
            if len(parts) == 1:
                if "source_layout" not in info:
                    require(first.get("row_offset", 0) == 0 and first.get("padding_rows", 0) == 0
                            and first.get("source_rows", first["rows"]) == first["rows"],
                            f"incomplete exported dense slice for {tensor}")
                source_roles.append(first)
                continue
            total = 0
            for part in parts:
                require(part["row_offset"] == total and part["padding_rows"] == 0 and part["cols"] == first["cols"]
                        and part["q256"] == first["q256"] and part["source_rows"] == first["source_rows"],
                        f"invalid exported dense slices for {tensor}")
                total += part["rows"]
            require(total == first["source_rows"], f"incomplete exported dense slices for {tensor}")
            source_roles.append(dict(first, rows=total, cached_blob_sha256=role_digest([r["cached_blob_sha256"] for r in parts])))
        require(len(source_roles) == len(grouped), f"interleaved source rows at {module}")
        modules[module] = info | dict(source_module=native, member_order=grouped, source_roles=source_roles,
                                      format=fmt, role_formats=formats, contract=activation_contract)
        if topo is None or module in expected:
            assignment.update(formats)
        else:
            expected_fmt = (fixed | extra_fixed)[module]
            require(fmt == expected_fmt, f"wrong fixed format for {module}")
    pinned = manifest.get("host_pinned_modules", {})
    if emb and "formats" in emb:
        name = emb["owner"]
        fmt = assignment.setdefault(name, HOST_BF16_FORMAT if pinned else "BF16")
        selected_format(emb, assignment, resolve_unified_memory(
            (plan, {} if unified_memory is None else {"unified_memory": unified_memory})))
        if not is_raw_embedding_format(fmt):
            info = modules[name]
            require(info["structure"] == "embedding_gather" and [info["rows"], info["cols"]] == emb["shape"],
                    "embedding structure or shape differs from plan")
    require(pinned == ({} if not emb or assignment.get(emb["owner"]) != HOST_BF16_FORMAT else
                       host_pinned_modules(emb["tensor"], emb["shape"], plan["tensor_parallel"])),
            "host-pinned lookup differs from the plan")
    if topo is not None:
        require(modules.keys() == expected.keys() | fixed.keys() | extra_fixed.keys(), "incomplete export roster")
    return modules, assignment
