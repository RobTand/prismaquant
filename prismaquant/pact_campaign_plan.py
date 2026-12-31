"""Plan PACT research menus from checkpoint headers, the model profile and the PQX lane."""
from collections import defaultdict
from dataclasses import asdict
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import chain, product
from math import copysign, isfinite, prod
from pathlib import Path
from sys import float_info
import re

from .activation_operators import (
    candidate_activation, candidate_format, candidate_scale_group_k, grid_family, validate_routed_formats,
)
from .source_read_plan import _PACKED_BYTE_DTYPES, bind_source_scales, read_artifact_header, source_descriptor
from .lane_declarations import load_lane_spec
from .pact_embedding import HOST_BF16_FORMAT, embedding_entries
from .output_head import independent_output_head, output_head_aliases
from .pact_v2_schedule_builder import BlockTopology, build_sequential_topology

from .pact_campaign_io import (
    NEW_CAMPAIGN_EXPERTS, campaign_experts, campaign_json, read_pin, require, wire_roles, write,
)
from .pact_campaign_roles import format_lane, WINDOW_POLICY_KEYS as WINDOW_POLICY_KEYS, tie_word_embeddings_flags
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex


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
    if urtq_spec.is_mxl1_format_name(fmt):
        require(policy.get("compat_profile") == "extended" and urtq_spec.MXL1_TOKEN in policy.get("must_understand", ()),
                f"{fmt} requires the extended profile and MXL1 token")
        rung = urtq_spec.quantized_format_q256(fmt)
        return dict(grid="mxl1", q256=rung, quant_format="mxl1", tile_words=rung // 16)
    if urtq_spec.is_urtq_format_name(fmt):
        require(policy.get("compat_profile", "extended") == "extended", f"{fmt} requires the extended profile")
        v11 = urtq_spec.URTQ1_QUARTER_RATES_TOKEN in policy.get("must_understand", ())
        _, _, rung = trellis_lane(fmt).format_lane(fmt, allow_v11=v11)
        return dict(grid=urtq_spec.CODEBOOK, q256=rung, quant_format=urtq_spec.QUANT_FORMAT, tile_words=rung // 16)
    family, _, rung = exl3_lane.format_lane(fmt)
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
    grid = {"PQ_FP4": "E2M1x2", "PQ_FP4_K1": "E2M1", "PQ_FP8": "E4M3", "PQ_BF16": "BF16", "PQ_INT8": "INT8"}[family]
    result = {"grid": grid, "q256": rung}
    if k := candidate_scale_group_k(fmt):
        result["scale_group_k"] = k
    if (activation := candidate_activation(fmt)) is not None:
        result["activation_contract"] = activation
    return result


def embedding_format_entry(fmt):
    return format_entry(fmt)


def measure_activation_k(operators):
    from .activation_operators import BF16_ACTIVATION_CONTRACT, require_full_activation_k

    verdicts = {}
    for fmt, operator in operators.items():
        verdicts[fmt] = {}
        for label, sharded in (("full_k", False), ("sharded_k", True)):
            refusal = None
            if operator not in (None, BF16_ACTIVATION_CONTRACT):
                try:
                    require_full_activation_k(fmt, operator, sharded)
                except ValueError as exc:
                    refusal = str(exc)
            verdicts[fmt][label] = refusal
    return verdicts


def activation_k_verdicts(formats, campaign):
    return measure_activation_k({fmt: format_entry(fmt).get("activation_contract") for fmt in formats})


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
    format_lane(fmt)
    require(degree == 1, "rank sharding requires qualified runtime geometry")
    return shape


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
    from .pqx_runtime import PIN
    doc = read_pin(base, spec["refinement_domain"])
    if plan is None:
        plan = read_pin(base, spec["plan_inputs"])
    require(doc["schema"] == "prismaquant.pact_continuous_proposals.v1"
            and doc["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and doc["topology_sha256"] == plan["topology_sha256"] == spec["topology"]["sha256"]
            and doc["contract_sha256"] == PIN["contract_sha256"]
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
    """Fixed frames need the same cached wires as solver-selected frames."""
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


def embedding_placement(emb, fmt, unified_memory):
    """The placement of a raw lookup in plan.json, or None for a bare v89 entry."""
    if fmt == HOST_BF16_FORMAT:
        return "host_pinned"
    # The runtime can move a raw lookup to host RAM on a discrete GPU; this choice was priced in VRAM.
    discrete = unified_memory is False or unified_memory is None and HOST_BF16_FORMAT in emb.get("formats", ())
    return "device" if fmt == "BF16" and discrete else None


def wire_scale_policy(plan, *requests):
    """Read the scale policy from the plan. Requests can echo planned values."""
    from .activation_operators import LUT_SCALE_GROUP_K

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
DEFAULT_LDLQ_SIGMA = 1.0
RECOMMENDED_LDLQ_SIGMA = {"dense": 0.05, "routed_moe": DEFAULT_LDLQ_SIGMA}


def _finite_wire_number(value):
    # Check the range before converting a JSON integer that could overflow float().
    return type(value) in (int, float) and abs(value) <= float_info.max


def wire_damping_policy(plan, *requests):
    """Read the per-topology LDLQ sigma from the plan. Requests can echo the planned value. Absent means the encoder default."""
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


def require_wire_damping(plan, catalog):
    """Check each recorded damping value against the explicit plan."""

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


def _checkpoint_components(model, config, structure, parameters):
    """Count optional weights once and bind the reference code when the checkpoint includes it."""
    from .model_structure_metadata import checkpoint_capabilities
    from .pact_campaign_roles import MTP_COUNTS, OPTIONAL_HEADS, optional_component
    from .prompt_encoder import checkpoint_reference_impl_files

    metadata = {}
    draft = getattr(structure, "mtp_source_prefix", None)
    if draft or structure.optional_components or any(k in config.get("text_config", config) for k in MTP_COUNTS):
        counts = dict.fromkeys(OPTIONAL_HEADS, 0)
        for key, n in parameters.items():
            component = "mtp" if draft and key.startswith(draft) else optional_component(key, config)
            if component:
                counts[component] += n
        metadata["optional_params"] = counts
    if any((model / name).exists() for name in checkpoint_capabilities(config).reference_impl_files):
        metadata["reference_impl_files"] = checkpoint_reference_impl_files(model, config)
    return metadata


def _pqx_plan(spec, model, config, config_bytes, profile, structure, lane):
    """Plan PQX measurements from source headers. No runtime owner is qualified here."""
    from .pqx_spec import (
        _MOE_PROJ_ALIAS, COMPAT_STRICT, EXTENDED_SUPPORTED_TOKENS, PLE_MAX_DIM, VALID_COMPAT_PROFILES, pqx_fixed_bytes,
        pqx_stage_owners, resolve_cohort_capabilities, unit_allows_half_bits,
    )
    from .urtq_names import MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN, QUARTER_RATES
    from .pqx_topology import (
        TOPOLOGIES, artifact_contract, fixed_conversions, kv_layout, pipeline_stages, place_units, pool_roster_sha256, served_fixed_bytes, unit_shard_shape,
    )
    from .source_read_plan import read_tensor_header

    compat_profile = spec.get("compat_profile", COMPAT_STRICT)
    must_understand = spec.get("must_understand", [] if compat_profile == COMPAT_STRICT else None)
    require(lane.export_container == "pqx" and type(compat_profile) is str and compat_profile in VALID_COMPAT_PROFILES,
            "unsupported PQX compat_profile")
    require(compat_profile != COMPAT_STRICT or must_understand == [], "strict PQX requires empty must_understand")
    resolve_cohort_capabilities(compat_profile, must_understand)
    require(type(must_understand) is list and len(must_understand) == len(set(must_understand))
            and set(must_understand) <= EXTENDED_SUPPORTED_TOKENS | {URTQ1_QUARTER_RATES_TOKEN, MXL1_TOKEN}, "invalid or unsupported PQX must_understand")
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
    lattice = {f for f, row in entries.items() if row.get("quant_format") == "mxl1"}
    family = {}
    if lattice:
        routed_menu = menus.get("routed_moe", ())
        require(spec.get("release_topology") in ("tp1", "tp2") and "per_expert_mixed_k" in must_understand
                and not any(lattice.intersection(menu) for role, menu in menus.items() if role != "routed_moe")
                and all(entries[f].get("quant_format") in ("urtq1", "mxl1") for f in routed_menu),
                "MXL1 requires a DSV4.1 TP1 or TP2 routed menu")
        families = {str(entries[f]["q256"]): entries[f]["quant_format"].upper() for f in routed_menu}
        require(len(families) == len(routed_menu), "ambiguous routed codec at one tier rung")
        family = dict(codec_family=families)
    require(bool(lattice) == (MXL1_TOKEN in must_understand), "MXL1 menu and token disagree")
    require(all(entries[f].get("quant_format") != "urtq1" or entries[f]["q256"] / 256 not in QUARTER_RATES
                for f in menus.get("lm_head", ())), "the output head cannot use quarter rates")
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
    draft = getattr(structure, "mtp_source_prefix", None)
    if draft and draft.startswith(profile.body_layer_prefix() + "."):
        require(any(k.startswith(draft) and k.endswith(".weight") and ".experts." not in k
                    and len(row["shape"]) == 2 for k, row in header.items()), f"missing appended MTP layer at {draft}")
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
    source_stacks = defaultdict(set)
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
        if key != head and (not name.startswith(prefix) or key in skip):
            continue
        keep = key != head and key.startswith(passthrough)
        if keep and (".experts." not in name or (draft and key.startswith(draft))):
            if key.endswith(".weight"):
                fixed[key] = "PASSTHROUGH"
            continue
        desc = pairs.get(key)
        shape, bound_units = list(desc.logical_shape) if desc else row["shape"], []
        stack, _, leaf = name.rpartition(".")
        if ".experts." in name:
            require(key not in fixed and (row["dtype"] in ("BF16", "F16") or desc) and (keep or "routed_moe" in menus),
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
            if keep:
                require((native + ".").startswith(passthrough), f"partial PQX expert passthrough at {key}")
                slots = set(product(ids, roles))
                require(source_stacks[stack].isdisjoint(slots), f"duplicate expert projection {key}")
                source_stacks[stack].update(slots)
                continue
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

    if experts:
        first = structure.pact.dense_layer_end or 0
        require(sorted(s["layer"] for s in stacks.values()) == list(range(first, count)),
                "missing or duplicate PQX expert stacks")
    for stack, slots in source_stacks.items():
        require(len(slots) == 3 * experts, f"incomplete PQX stack {stack}")
        del stacks[stack]
    require(bool(stacks) == ("routed_moe" in menus) and (stacks or not layout), "unmatched PQX expert menu")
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
        if lattice and role == "routed_moe":
            for m in members:
                key = routed[m]["tensor"]
                k, n = unit_shard_shape(units[m], layout_name)
                require(k % 32 == n % 32 == 0 and header.get(key, {}).get("dtype") in ("I8", "U8")
                        and header.get(bound.get(m), {}).get("dtype") == "F8_E8M0", f"{m}: MXL1 requires aligned source MXFP4")
        # An URTQ1 cell needs 16-aligned dimensions on each rank (urtq1_unaligned_shard).
        aligned = all(d % 16 == 0 for m in members for d in unit_shard_shape(units[m], layout_name or "tp1"))
        halves = {native: unit_allows_half_bits(units[members[0]], module, native=native) for native in (True, False)}
        formats = tuple((f, f) for f in menus[role] for native in (entries[f]["grid"] in ("urtq1_cubic", "mxl1"),)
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
    if layout_name:
        widened, dropped = fixed_conversions(sizes, pairs, must_understand)
        served = served_fixed_bytes(sizes, header, widened, dropped, release, layout_name)
    else:
        served = {k: (n, n) for k, n in sizes.items()}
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
    parameters = checkpoint_parameter_counts({k: row for k, row in header.items() if k not in excluded}, config=config,
                file_backed=backed, tied=any(ties), head_aliases=output_head_aliases(profile))
    total = sum(parameters.values())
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
                output_head_tensor=head, source_keys=sources, format_entries=entries, passthrough=fixed, **family,
                fixed_members={}, fixed_entries={}, shared_files={}, fixed_source_bytes=sizes,
                quantizable_params=params, total_unique_params=total, unquantizable_unique_params=total - params,
                **_checkpoint_components(model, config, structure, parameters),
                **dict(source_scales=bound) if bound else {}, **dict(source_rows=source_rows) if source_rows else {},
                **dict(roster_sha256=pool_roster_sha256(config_sha256, index_sha256, units, sources, source_rows, routed, {
                    b.module: [f for _, f in b.candidate_formats] for b in chain.from_iterable(layers.values())}),
                       release_topology=layout_name, kv=kv_layout(text, count, release, layout_name),
                       artifact=artifact_contract(sizes, widened, dropped, release, layout_name)) if layout_name else {},
                **dict(excluded_source_bytes={k: spans[k] for k in header if k in excluded}) if components else {},
                **dict(fixed_wire=wire, fixed_resident=base, **uma, **dict(tables=tables) if tables else {},
                       **dict(partition=spec["partition"]) if owner is not None else {}) if owner is not None or tables or uma or layout_name
                else {}), topology


def campaign_plan_documents(spec, base):
    require(spec.get("lane", "pqx") == "pqx", "unsupported PACT campaign lane")
    require({"model", "tensor_parallel", "candidate_formats"} <= spec.keys(), "incomplete PQX Stage 0 spec")
    from .pqx_topology import topology_degree

    want = topology_degree(spec)
    require(type(spec["tensor_parallel"]) is int and spec["tensor_parallel"] == want, f"PQX requires tensor_parallel={want}")
    from .model_profiles import detect_profile

    campaign_experts({"experts": spec.get("experts", NEW_CAMPAIGN_EXPERTS)})
    model = base / spec["model"]
    config_bytes = (model / "config.json").read_bytes()
    config = campaign_json(config_bytes)
    profile = detect_profile(str(model), config=config)
    structure = profile.structure_spec()
    if structure is None or not structure.pact.declared:
        raise ValueError(f"{profile.name} has no declared PACT scope")
    return _pqx_plan(spec, model, config, config_bytes, profile, structure, load_lane_spec("pqx"))


def export_plan(spec, base, output):
    raise ValueError("PQX release compilation requires a verified pool and a physical allocation")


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
    from .activation_operators import resolve_activation_contract
    if "role_formats" in info:
        formats = [info["role_formats"][m] for m in info["member_order"]]
        contract = info["contract"]
    else:
        family = info["family"]
        contract = resolve_activation_contract(family, info.get("activation_contract"))
        grid = info["grid"]
        require(grid_family(grid) == family, "grid differs from module family")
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


def refuse_retired_plan(stage):
    raise ValueError(f"{stage} cannot use retired producer plans")


def block_owners(plan, topology, *, config=None, contract=None):
    refuse_retired_plan("block_owners")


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
    """The digest policy of a merged export: True (the default, and every export before v90), False or None."""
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
    release passes ``require_digests`` and refuses size-mode evidence.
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
    refuse_retired_plan("deployed")
