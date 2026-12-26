"""Platform and role identities for the PACT checkpoint catalog."""

from functools import lru_cache
import re

from .urtq_lane import trellis_lane
from .activation_operators import (
    candidate_format, family_default_scale_group_k, format_operator, grid_family, resolve_activation_contract, validate_routed_formats,
)
from .digests import DIRECT_ASCII_STRICT as codec
from .model_structure_metadata import checkpoint_capabilities, declared_checkpoint_capabilities
from .pact_embedding import EMBEDDING_OWNERS, HOST_BF16_FORMAT, embedding_owners
from .pact_platform_tiers import TIER_ORDER as EDITIONS, resolve_platform_tier, tier_admits_format


_FORMAT = re.compile(r"(PQ_(?:BF16|FP8|FP4(?:_K1)?|INT8))_R([1-9][0-9]*)(?:_S[1-9][0-9]*)?(?:@([a-z0-9_]+))?")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
MAX_ROUTED_CLASSES = 8
OPTIONAL_HEADS = ("vision", "mtp")
WINDOW_POLICY_KEYS = ("window_source", "window_source_kurtosis_threshold")
QWEN_VL = frozenset(arch for spec in declared_checkpoint_capabilities() if spec.serving.require_mtp_wire_lookup
                    for arch in spec.serving.vision_architectures)
MTP_COUNTS = ("mtp_num_hidden_layers", "num_mtp_layers", "num_nextn_predict_layers")
EMBEDDING_WEIGHTS = tuple(owner + ".weight" for owner in EMBEDDING_OWNERS)


def is_embedding_weight(name: str, config=None) -> bool:
    return name.endswith(".weight") and name.removesuffix(".weight") in embedding_owners(config)


def embedding_owner(name: str, config=None) -> str:
    if not is_embedding_weight(name, config):
        raise ValueError(f"{name}: expected an input embedding weight for {embedding_owners(config)}")
    return name.removesuffix(".weight")


def tie_word_embeddings_flags(config) -> list[bool]:
    """Collect explicit tie_word_embeddings booleans across root and text_config."""
    text = config.get("text_config", config)
    scopes = (config, text) if text is not config else (config,)
    ties = [scope["tie_word_embeddings"] for scope in scopes if "tie_word_embeddings" in scope]
    if any(type(v) is not bool for v in ties):
        raise ValueError("tie_word_embeddings must be a boolean")
    return ties


def requires_mtp_wire_lookup(config):
    architectures = set(config.get("architectures") or ())
    spec = checkpoint_capabilities({"architectures": tuple(architectures)})
    return spec.serving.require_mtp_wire_lookup and bool(architectures) and architectures <= set(spec.serving.vision_architectures)


def qwen4_mtp_shares_vocab(config) -> bool:
    """True when Qwen4ExpMTP shares target lm_head and embed_tokens without duplicating storage (#2753)."""
    if not requires_mtp_wire_lookup(config):
        return False
    if any(tie_word_embeddings_flags(config)):
        return False
    text = config.get("text_config", config)
    mtp_cfg = text.get("mtp") if isinstance(text.get("mtp"), dict) else config.get("mtp")
    mtp_cfg = mtp_cfg if isinstance(mtp_cfg, dict) else {}
    dedicated = text.get(
        "mtp_use_dedicated_embeddings",
        config.get("mtp_use_dedicated_embeddings", mtp_cfg.get("mtp_use_dedicated_embeddings", False)),
    )
    if type(dedicated) is not bool:
        raise ValueError("mtp_use_dedicated_embeddings must be a boolean")
    return not dedicated


def _mapped_module(vllm_module_name, entry, module, *, strict=True):
    """Map a module by its weight, as the loader maps it, so a dotless owner (``embed``) takes the model's rules.

    A target check (``strict=False``) keeps a dotless name that the mapper drops or renames off ``.weight``."""
    try:
        mapped = vllm_module_name(entry, module + ".weight")
    except ValueError:
        if strict:
            raise
        return module
    if mapped.endswith(".weight"):
        return mapped.removesuffix(".weight")
    if strict:
        raise ValueError(f"{module}.weight maps to {mapped!r}, not one <module>.weight")
    return module


def censused_embedding_owner(architectures, tensor, *, contract=None):
    """Return (producer_owner, runtime_owner) for an admitted untied embedding_gather weight (#2755)."""
    architectures = (architectures,) if isinstance(architectures, str) else tuple(architectures or ())
    owner = embedding_owner(tensor, {"architectures": architectures})
    entry, vllm_module_name = _serving_contract_mapper(architectures, contract)
    if entry is None:
        raise ValueError(f"{tensor}: no construction census entry for architectures {architectures!r}")
    runtime = _mapped_module(vllm_module_name, entry, owner)
    disagreed = any(row["prefix_pattern"] == runtime for row in entry.get("disagreements", ()))
    selected = entry.get("selected_targets")
    offered = (
        not disagreed
        and (selected is None or runtime in selected)
        and any(row["class"] == "VocabParallelEmbedding" and row["prefix_pattern"] == runtime
                for row in entry.get("offered_non_linear", ()))
    )
    if not offered:
        raise ValueError(f"{tensor}: no admitted VocabParallelEmbedding for {entry.get('architecture')!r} at {runtime!r}")
    return owner, runtime


def is_weight_only_embedding_format(fmt: str) -> bool:
    """True when fmt is a canonical weight-only embedding_gather format with no activation contract."""
    return isinstance(fmt, str) and "@" not in fmt and tier_admits("blackwell", fmt, fixed=True)


def _serving_contract_mapper(architectures, contract):
    """Require an explicit construction census and its loader name mapper."""
    if contract is None:
        raise ValueError("serving targets require an explicit construction census")
    return contract.construction_entry(architectures), contract.vllm_module_name


def validate_serving_targets(quantization, modules, *, architectures, contract=None):
    """Check the checkpoint names that the loader reads."""
    groups = quantization.get("config_groups") if isinstance(quantization, dict) else None
    if not isinstance(groups, dict) or len(groups) != len(modules):
        raise ValueError("config groups differ from the producer module roster")
    targets = set()
    for group in groups.values():
        names = group.get("targets") if isinstance(group, dict) else None
        if not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str):
            raise ValueError("each config group must name one producer target")
        targets.add(names[0])
    if targets != modules.keys():
        raise ValueError("config targets differ from the producer module roster")
    ignore = quantization.get("ignore", [])
    if not isinstance(ignore, list) or any(not isinstance(name, str) for name in ignore):
        raise ValueError("invalid quantization ignore list")
    if overlap := targets.intersection(ignore):
        raise ValueError(f"targets {sorted(overlap)} are both declared and ignored")
    if not architectures:
        return
    entry, vllm_module_name = _serving_contract_mapper(architectures, contract)
    if entry is None:
        return

    def mapped(name):
        if name.startswith("re:"):
            return name
        return vllm_module_name(entry, name) if "." in name else _mapped_module(vllm_module_name, entry, name, strict=False)

    runtime_targets = {mapped(name) for name in targets}
    if len(runtime_targets) != len(targets):
        raise ValueError("multiple declared targets map to the same runtime module")
    if overlap := runtime_targets.intersection(map(mapped, ignore)):
        raise ValueError(f"runtime targets {sorted(overlap)} are both declared and ignored")


def _mapped_head_owner(entry, tensor, *, vllm_module_name):
    offered = {
        row["prefix_pattern"]
        for row in (entry or {}).get("offered_non_linear", ())
        if row["class"] == "ParallelLMHead"
    }
    required = tensor.rsplit(".", 2)[-2:] == ["lm_head", "weight"]
    if offered and tensor.endswith(".weight"):
        try:
            owner, _, field = vllm_module_name(entry, tensor).rpartition(".")
        except ValueError:
            if required:
                raise
        else:
            if field == "weight" and owner in offered:
                return owner
    if required:
        architecture = (entry or {}).get("architecture")
        raise ValueError(f"{tensor}: no offered ParallelLMHead matches this key for architecture {architecture!r}")
    return None


def _resolve_head_owner(architectures, tensor, contract=None):
    entry, vllm_module_name = _serving_contract_mapper(architectures, contract)
    owner = _mapped_head_owner(entry, tensor, vllm_module_name=vllm_module_name)
    if owner is None:
        raise ValueError(f"construction census lacks an output head for {tensor}")
    return owner


@lru_cache(maxsize=128)
def _cached_head_owner(architectures, tensor):
    return _resolve_head_owner(architectures, tensor)


def censused_head_owner(architectures, tensor, *, contract=None):
    architectures = (architectures,) if isinstance(architectures, str) else tuple(architectures or ())
    if contract is not None:
        return _resolve_head_owner(architectures, tensor, contract)
    return _cached_head_owner(architectures, tensor)


def optional_component(tensor, config=None):
    groups = checkpoint_capabilities(config).optional_components if config is not None else None
    if groups is None:
        groups = (("vision", ("model.visual.",)), ("mtp", ("mtp.", "model.mtp.")))
    return next((name for name, prefixes in groups if tensor.startswith(prefixes)), None)


@lru_cache(maxsize=4096)
def format_lane(fmt):
    match = _FORMAT.fullmatch(fmt) if isinstance(fmt, str) else None
    if match is None:
        if (lane := trellis_lane(fmt)) is not None:
            return lane.format_lane(fmt)
        raise ValueError(f"unknown PACT catalog format {fmt!r}")
    family, q256, operator = match.groups()
    if candidate_format(fmt) != fmt:
        raise ValueError(f"noncanonical PACT catalog format {fmt!r}")
    family, operator = format_operator(fmt)
    return family, operator, int(q256)


def require_distinct_block_owners(owners):
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in owners.values()):
        raise ValueError("each block needs one producer and one runtime module owner")
    for index, kind in enumerate(("producer", "runtime")):
        names = [pair[index] for pair in owners.values()]
        if not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"invalid or duplicate {kind} module owner")


def tier_admits(edition, fmt, *, fixed=False, supported_operators=None):
    """Admit raw lookups only as fixed owners. Concrete devices require an operator table."""
    from .pact_platform_tiers import device_platform
    if device_platform(edition) is not None and supported_operators is None:
        raise ValueError(f"{edition} requires a caller-supplied supported_operators mapping")
    try:
        if not fixed or fmt not in ("BF16", "PASSTHROUGH", HOST_BF16_FORMAT):
            format_lane(fmt)
        return tier_admits_format(edition, fmt, supported_operators)
    except (TypeError, ValueError):
        return False


def block_format_key(role_formats):
    """Use the format for uniform blocks and the role-map digest otherwise."""
    formats = set(role_formats.values())
    return next(iter(formats)) if len(formats) == 1 else codec.sha256(role_formats)


def mixed_representative(formats):
    """The catalog representative must carry the strictest tier of any member."""
    return min(formats, key=lambda fmt: (tier_admits("fp8", fmt), fmt))


def routed_class_limit(max_classes):
    if type(max_classes) is not int or not 1 <= max_classes <= MAX_ROUTED_CLASSES:
        raise ValueError(f"max_classes must be in [1, {MAX_ROUTED_CLASSES}]")
    return max_classes


def routed_rungs(entries):
    experts = {}
    for expert, projection, q256 in entries:
        rates = experts.setdefault(expert, {})
        if type(expert) is not int or projection in rates:
            raise ValueError("invalid routed expert projection")
        rates[projection] = q256
    if not experts or experts.keys() != set(range(len(experts))) or any(
            row.keys() != set(PROJECTIONS) for row in experts.values()):
        raise ValueError("incomplete routed expert projections")
    return [tuple(experts[e][p] for p in PROJECTIONS) for e in range(len(experts))]


def validate_role_formats(role_formats, *, matrix=None):
    lanes = {format_lane(fmt)[:2] for fmt in role_formats.values()}
    if len(lanes) != 1:
        raise ValueError("block members must share one family and activation contract")
    if matrix is not None:
        validate_routed_formats(tuple(role_formats.values()))
        if any(gate != up for gate, up, _ in matrix):
            raise ValueError("gate and up need the same q256")


_ROLE_FIELDS = ("tensor", "role", "rows", "cols", "row_offset", "source_rows", "padding_rows",
                "expert", "group", "source_tensor", "source_slice", "source_layout", "scale_group_k")


def role_shape(role):
    return {k: role[k] for k in _ROLE_FIELDS if k in role}


def modeled_roles_digest(roles):
    return codec.sha256([role_shape(r) | {k: r[k] for k in
        ("q256", "cached_blob_sha256", "blob_bytes", "wire", "storage_expert") if k in r} for r in roles])


_FAMILY_TO_GRID = {"PQ_BF16": "BF16", "PQ_FP8": "E4M3", "PQ_FP4": "E2M1x2", "PQ_FP4_K1": "E2M1"}


def module_role_formats(module, unit_by_tensor, *, candidates=()):
    """Bind manifest roles to their canonical assignment units."""
    family = module["family"]
    grid = module["grid"] if "grid" in module else _FAMILY_TO_GRID.get(family)
    if grid is None:
        raise KeyError("grid")
    weight = grid_family(grid)
    if family != weight:
        raise ValueError("module grid differs from its family")
    contract = resolve_activation_contract(family, module.get("activation_contract"))
    formats = {}
    default_k = module.get("scale_group_k", family_default_scale_group_k(weight))
    groups = [r.get("scale_group_k", default_k) for r in module["roles"]]
    varied = any(k != groups[0] for k in groups)
    for role in module["roles"]:
        unit = unit_by_tensor[role["tensor"]]
        if role.get("family", family) != family or role.get("grid", grid) != grid or role.get("activation_contract", contract) != contract:
            raise ValueError(f"manifest role changes the lane at {unit}")
        if "scale_group_k" in role or "scale_group_k" in module:
            scale_group_k = role.get("scale_group_k", module.get("scale_group_k"))
            candidate_format(f"{weight}_R{role['q256']}", scale_group_k=scale_group_k)
            if not varied and module.get("scale_group_k", scale_group_k) != scale_group_k:
                raise ValueError(f"manifest role changes scale_group_k at {unit}")
        q256 = role["q256"]
        if type(q256) is not int or q256 <= 0:
            raise ValueError(f"invalid manifest q256 at {unit}")
        fmt = candidate_format(f"{weight}_R{q256}", contract)
        if "scale_group_k" in role or "scale_group_k" in module:
            scaled = candidate_format(fmt, scale_group_k=scale_group_k)
            if weight == "PQ_FP8" or scaled in candidates or (varied and fmt not in candidates):
                fmt = scaled
        if formats.setdefault(unit, fmt) != fmt:
            raise ValueError(f"dense slices disagree on q256 at {unit}")
    matrix = (routed_rungs((r["expert"], r["role"], r["q256"]) for r in module["roles"])
              if module.get("structure") == "routed_moe" else None)
    validate_role_formats(formats, matrix=matrix)
    return formats, contract


def dense_source_slices(info):
    """Bind every physical wire slice to the source member that supplies its B2."""
    from itertools import groupby

    groups = tuple((tensor, tuple(r["rows"] for r in group)) for tensor, group in
                   groupby(info["roles"], key=lambda role: role["tensor"]))
    sources = info["source_roles"]
    if ([tensor for tensor, _ in groups] != [r["tensor"] for r in sources]
            or len(sources) != len(info["member_order"])
            or len(set(info["member_order"])) != len(sources)):
        raise ValueError("dense member order differs from contiguous producer slices")
    return tuple(rows for _, rows in groups)
