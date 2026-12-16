"""Platform and role identities for the PACT checkpoint catalog."""

from functools import lru_cache
import os
import re
from types import MappingProxyType

from .activation_operators import (
    MCW1_FAMILY, candidate_format, e2m1_multiclass_supported, family_default_scale_group_k, grid_family, is_mcw1_format,
    mcw1_fields_format, resolve_activation_contract, validate_routed_formats,
)
from .digests import DIRECT_ASCII_STRICT as codec
from .model_structure_metadata import checkpoint_capabilities, declared_checkpoint_capabilities
from .pact_embedding import EMBEDDING_OWNERS, HOST_BF16_FORMAT, embedding_owners
from .pact_platform_tiers import TIER_ORDER as EDITIONS, format_family, resolve_platform_tier, tier_admits_format


_FORMAT = re.compile(r"(TESSERA_(?:BF16_K1|E4M3_K1|E2M1_K2))_R([1-9][0-9]*)(?:_S[1-9][0-9]*)?(?:@([a-z0-9_]+))?")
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


def _parse_qwen4_mtp_vocab_source(source: str) -> bool:
    import ast

    tree = ast.parse(source)
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return "_QWEN4_DRAFT_ARCHITECTURE" in names and "_Qwen4DraftLoad" in names


@lru_cache(maxsize=1)
def _tessera_qwen4_mtp_vocab_capable() -> bool:
    """Inspect Tessera's source without importing tessera.serving.mtp_draft_lifetime or torch."""
    from importlib.resources import files

    path = files("tessera").joinpath("serving", "mtp_draft_lifetime.py")
    return path.is_file() and _parse_qwen4_mtp_vocab_source(path.read_text(encoding="utf-8"))


def tessera_supports_qwen4_mtp_shared_vocab() -> bool:
    """True iff installed Tessera includes Qwen4ExpMTP target lm_head + embed_tokens sharing (#2753)."""
    return _tessera_qwen4_mtp_vocab_capable()


def _parse_qwen4_mtp_wires_source(source: str) -> bool:
    import ast

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_qwen4_mtp_lookup":
            pairs = set()
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Tuple) and len(sub.elts) == 2
                        and isinstance(sub.elts[0], ast.Constant) and isinstance(sub.elts[0].value, str)
                        and isinstance(sub.elts[1], ast.Attribute)):
                    pairs.add((sub.elts[0].value, sub.elts[1].attr))
            return ("wire", "target_scheme") in pairs and ("ignore", "ignore") in pairs
    return False


@lru_cache(maxsize=1)
def _tessera_qwen4_mtp_wires_capable() -> bool:
    """Inspect Tessera's source without importing tessera.serving.config or vllm."""
    from importlib.resources import files

    path = files("tessera").joinpath("serving", "config.py")
    return path.is_file() and _parse_qwen4_mtp_wires_source(path.read_text(encoding="utf-8"))


def tessera_supports_qwen4_mtp_wires() -> bool:
    """True iff installed Tessera serves quantized Qwen4ExpMTP mtp.layers.* wires (#2756)."""
    return _tessera_qwen4_mtp_wires_capable()


def _parse_mtp_export_architectures_source(source: str) -> dict[str, str]:
    import ast

    tree = ast.parse(source)
    has_selected_mtp = any(isinstance(n, ast.FunctionDef) and n.name == "selected_mtp" for n in tree.body)
    if not has_selected_mtp:
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MTP_DRAFT_ARCHITECTURES" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            return dict(value) if isinstance(value, dict) else {}
    return {}


@lru_cache(maxsize=1)
def _mtp_export_architectures() -> dict[str, str]:
    """Inspect Tessera's exporter for selected_mtp + MTP_DRAFT_ARCHITECTURES (#2747 PR 3)."""
    from importlib.resources import files

    path = files("tessera").joinpath("export_serving.py")
    return _parse_mtp_export_architectures_source(path.read_text(encoding="utf-8")) if path.is_file() else {}


def tessera_supports_mtp_export(architectures) -> bool:
    """True iff installed Tessera exports selected mtp.* weights for every architecture (#2747 PR 3)."""
    archs = (architectures,) if isinstance(architectures, str) else tuple(architectures or ())
    return bool(archs) and set(archs) <= set(_mtp_export_architectures())


def _parse_embedding_cached_export_source(export_source: str, parts_source: str) -> bool:
    import ast

    export_tree = ast.parse(export_source)
    strings = [n.value for n in ast.walk(export_tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    if any("embedding_gather does not support --partition" in s for s in strings):
        return False
    if not (any("embedding_gather does not support --require-lane" in s for s in strings)
            and any("tied_vocab does not support --partition" in s for s in strings)):
        return False
    parts_tree = ast.parse(parts_source)
    for node in ast.walk(parts_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "merge_serving_parts":
            return any(
                isinstance(c, ast.Constant) and c.value == "embedding_gather"
                for c in ast.walk(node)
            )
    return False


@lru_cache(maxsize=1)
def _tessera_embedding_cached_export_capable() -> bool:
    """Inspect Tessera's exporter for embedding_gather + --cached-units/--partition support (#2765)."""
    from importlib.resources import files

    root = files("tessera")
    export_path, parts_path = root.joinpath("export_serving.py"), root.joinpath("serving_parts.py")
    if not (export_path.is_file() and parts_path.is_file()):
        return False
    return _parse_embedding_cached_export_source(
        export_path.read_text(encoding="utf-8"), parts_path.read_text(encoding="utf-8"),
    )


def tessera_supports_embedding_cached_export() -> bool:
    """True iff installed Tessera exports embedding_gather alongside --cached-units/--partition (#2765)."""
    return _tessera_embedding_cached_export_capable()


def _parse_embed_placement_sources(structure: str, plan: str, config: str) -> bool:
    """Tessera C10: the plan states a placement, and the serving config honours each declared one."""
    import ast

    placements = any(isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EMBED_PLACEMENTS"
                                                          for t in node.targets)
                     and ast.literal_eval(node.value) == ("host_pinned", "device") for node in ast.parse(structure).body)
    functions = {node.name for node in ast.walk(ast.parse(plan)) if isinstance(node, ast.FunctionDef)}
    served = {node.name for node in ast.walk(ast.parse(config)) if isinstance(node, ast.FunctionDef)}
    return placements and "passthrough_placement" in functions and "embed_placement_for" in served


@lru_cache(maxsize=1)
def _tessera_embed_placement_capable() -> bool:
    """Inspect the installed Tessera source without importing tessera.serving or vllm."""
    from importlib.resources import files

    root = files("tessera")
    paths = (root.joinpath("structure.py"), root.joinpath("serving_plan.py"), root.joinpath("serving", "config.py"))
    return all(path.is_file() for path in paths) and _parse_embed_placement_sources(
        *(path.read_text(encoding="utf-8") for path in paths))


def tessera_supports_embed_placement() -> bool:
    """True iff the installed Tessera serves a declared embed_tokens placement (Tessera C10).

    Contract v89 shares its digest with C10, so the contract cannot answer: the served source does."""
    return _tessera_embed_placement_capable()


#: The D12 and C11 producer surface that PrismaQuant calls for an MCW1 lookup: {module: names it must define}.
MCW1_PRODUCER_SURFACE = {
    ("mcw1.py",): ("encode_mcw1", "decode_mcw1"),
    ("mcw1_wire.py",): ("parse_mcw1", "mcw1_slice_resident_bytes"),
    ("mcw1_plan.py",): ("normalize_mcw1_entry",),
    ("cached_unit.py",): ("mcw1_input_identity",),
    ("embedding_export.py",): ("plan_embedding", "pack_embedding"),
    ("resident_pricing.py",): ("mcw1_rank_resident_bytes", "mcw1_estimated_bytes"),
}
#: Modules that must spell the MCW1 body: the MCW1 plan normalizer, the exporter and the served gather (Tessera C11).
MCW1_BODY_SOURCES = (("mcw1_plan.py",), ("embedding_export.py",), ("serving", "embedding.py"))
#: Modules that must invoke the MCW1 plan validator entry point (Tessera C11 serving_plan delegates to mcw1_plan).
MCW1_VALIDATOR_CALLS = {("serving_plan.py",): ("normalize_mcw1_entry",)}


def _parse_mcw1_sources(sources) -> bool:
    """Tessera C11: each producer surface defines its names, each body source spells ``MCW1``, and serving_plan calls it."""
    import ast

    trees = {path: ast.parse(text) for path, text in sources.items()}
    defined = {path: {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} for path, tree in trees.items()}
    spelled = {path for path, tree in trees.items()
               if any(isinstance(n, ast.Constant) and n.value in ("MCW1", b"MCW1") for n in ast.walk(tree))}
    called = {path: {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                     for n in ast.walk(tree)
                     if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}
              for path, tree in trees.items()}
    return (all(set(names) <= defined.get(path, set()) for path, names in MCW1_PRODUCER_SURFACE.items())
            and set(MCW1_BODY_SOURCES) <= spelled
            and all(set(names) <= called.get(path, set()) for path, names in MCW1_VALIDATOR_CALLS.items()))


@lru_cache(maxsize=1)
def _tessera_mcw1_embedding_capable() -> bool:
    """Inspect the installed Tessera source without importing torch, tessera.serving or vllm."""
    from importlib.resources import files

    root = files("tessera")
    paths = {path: root.joinpath(*path) for path in (*MCW1_PRODUCER_SURFACE, *MCW1_BODY_SOURCES, *MCW1_VALIDATOR_CALLS)}
    return all(path.is_file() for path in paths.values()) and _parse_mcw1_sources(
        {key: path.read_text(encoding="utf-8") for key, path in paths.items()})


def tessera_supports_mcw1_embedding() -> bool:
    """True iff the installed Tessera encodes, exports, prices and serves an MCW1 lookup (Tessera C11).

    Contract v89 cannot: planning and pricing still work offline, and each live encode, export and package refuses."""
    return _tessera_mcw1_embedding_capable()


def tie_word_embeddings_flags(config) -> list[bool]:
    """Collect explicit tie_word_embeddings booleans across root and text_config (matching Tessera)."""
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
    if dedicated:
        return False
    return tessera_supports_qwen4_mtp_shared_vocab()


def _parse_selective_embedding_owners_source(source: str) -> dict[str, str]:
    import ast

    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SELECTIVE_EMBEDDING_OWNERS" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            return dict(value) if isinstance(value, dict) else {}
    return {}


@lru_cache(maxsize=1)
def _selective_embedding_owners() -> dict[str, str]:
    from importlib.resources import files

    path = files("tessera").joinpath("embedding_export.py")
    return _parse_selective_embedding_owners_source(path.read_text(encoding="utf-8")) if path.is_file() else {}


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
    selective = _selective_embedding_owners().get(entry.get("architecture")) == runtime
    if not (offered or selective):
        raise ValueError(f"{tensor}: no admitted VocabParallelEmbedding for {entry.get('architecture')!r} at {runtime!r}")
    return owner, runtime


def is_weight_only_embedding_format(fmt: str) -> bool:
    """True when fmt is a canonical weight-only embedding_gather format with no activation contract."""
    return isinstance(fmt, str) and "@" not in fmt and tier_admits("blackwell", fmt, fixed=True)


def _serving_contract_mapper(architectures, contract):
    """The censused entry and the name mapper; the packaged contract is loaded again only when its file or loader changes."""
    from importlib.resources import as_file
    from tessera.serving.contract import contract_path, construction_entry, load_serving_contract, vllm_module_name

    if contract is None:
        with as_file(contract_path()) as path:
            stat = os.stat(path)
        contract = _frozen_contract(os.fspath(path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size,
                                    load_serving_contract)
    return construction_entry(architectures, contract), vllm_module_name


@lru_cache(maxsize=1)
def _frozen_contract(path, dev, ino, mtime_ns, size, load):
    """A deeply read-only copy that no other caller of Tessera's contract can change."""
    def freeze(value):
        if isinstance(value, dict):
            return MappingProxyType({key: freeze(item) for key, item in value.items()})
        return tuple(map(freeze, value)) if isinstance(value, list) else value

    return freeze(load())


def validate_serving_targets(quantization, modules, *, architectures, contract=None):
    """Check the checkpoint names that the Tessera loader reads."""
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
    import tessera.export_serving as export_serving

    mapped = getattr(export_serving, "mapped_head_owner", None)
    offered = getattr(export_serving, "offered_head_owners", None)
    if mapped is not None and offered is not None:
        entry = export_serving.construction_entry(architectures, contract)
        owner = mapped(entry, tensor, offered(entry), required=True)
    else:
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
        raise ValueError(f"unknown Tessera catalog format {fmt!r}")
    family, q256, operator = match.groups()
    if candidate_format(fmt) != fmt:
        raise ValueError(f"noncanonical Tessera catalog format {fmt!r}")
    format_family(fmt)
    rate = int(q256)
    if rate > _common_body_ceiling(family):
        # Only the high rates depend on which body the producer selects.
        if parser := _structure_aware_rate_parser():
            parser(fmt, structure="dense")
        else:
            low, high = _producer_wire_bounds(family)
            if not low <= rate <= high:
                raise ValueError(f"{family} body_rate_q256 must be in [{low}, {high}], got {rate}")
    return family, resolve_activation_contract(family, operator), rate


@lru_cache(maxsize=3)
def _common_body_ceiling(family):
    from tessera.grammar import Q256_UNIT

    grid, arity = family.removeprefix("TESSERA_").split("_K")
    if grid.startswith("BF"):
        bits = int(grid[2:])
    else:
        exponent, mantissa = grid[1:].split("M")
        bits = 1 + int(exponent) + int(mantissa)
    # TCQ spends one bit from each tuple. WINDOW can also encode these rates.
    return bits * Q256_UNIT - Q256_UNIT // int(arity)


@lru_cache(maxsize=1)
def _structure_aware_rate_parser():
    from inspect import signature
    from .tessera_formats import parse_tessera_format_name

    return parse_tessera_format_name if "structure" in signature(parse_tessera_format_name).parameters else None


@lru_cache(maxsize=3)
def _producer_wire_bounds(family):
    from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
    from tessera.grammar import Q256_UNIT
    from tessera.manifest import BodyKind
    from tessera.wire_recipes import rung_ceiling, tcq_cap_q256, wire_recipe

    base, arity = family.removeprefix("TESSERA_").split("_K")
    grid = {"BF16": BF16_GRID, "E4M3": E4M3_GRID, "E2M1": E2M1_GRID}[base]
    if arity != "1":
        grid = tuple_grid(grid, int(arity))
    high = rung_ceiling(grid) if wire_recipe(grid).body == BodyKind.WINDOW else tcq_cap_q256(grid)
    return Q256_UNIT // grid.arity, high


def require_distinct_block_owners(owners):
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in owners.values()):
        raise ValueError("each block needs one producer and one runtime module owner")
    for index, kind in enumerate(("producer", "runtime")):
        names = [pair[index] for pair in owners.values()]
        if not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"invalid or duplicate {kind} module owner")


def tier_admits(edition, fmt, *, fixed=False):
    """``fixed`` admits the weight-only lookup formats. A block format must have a Tessera catalog lane (D6)."""
    try:
        if not fixed or fmt not in ("BF16", "PASSTHROUGH", HOST_BF16_FORMAT) and not is_mcw1_format(fmt):
            format_lane(fmt)
        return tier_admits_format(edition, fmt)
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
        if next(iter(lanes))[0] == "TESSERA_E2M1_K2" and len(set(matrix)) != 1 and not e2m1_multiclass_supported():
            raise ValueError("NVFP4 experts disagree on their rate schedule")


_ROLE_FIELDS = ("tensor", "role", "rows", "cols", "row_offset", "source_rows", "padding_rows",
                "expert", "group", "source_tensor", "source_slice", "source_layout", "scale_group_k")


_MCW1_FIELDS = ("family", "body", "kind", "k_hot", "k_cold", "split_row", "target_bpw", "alpha")


def role_shape(role):
    """An MCW1 role also binds its body; every other role keeps its earlier digest."""
    mcw1 = role.get("family") == MCW1_FAMILY or role.get("body") == "MCW1"
    return {k: role[k] for k in _ROLE_FIELDS + (_MCW1_FIELDS if mcw1 else ()) if k in role}


def modeled_roles_digest(roles):
    return codec.sha256([role_shape(r) | {k: r[k] for k in
        ("q256", "cached_blob_sha256", "blob_bytes", "wire", "storage_expert") if k in r} for r in roles])


def mcw1_module_format(module):
    """The canonical MCW1 format of one manifest module: one embed_tokens role of an untied input embedding (D6)."""
    roles = module.get("roles")
    if not (module.get("structure") == "embedding_gather" and module.get("body") == "MCW1"
            and isinstance(roles, list) and len(roles) == 1 and roles[0].get("role") == "embed_tokens"
            and isinstance(roles[0].get("tensor"), str) and is_embedding_weight(roles[0]["tensor"])):
        raise ValueError("an MCW1 module is one embed_tokens role of an input embedding_gather")
    role, = roles
    if {"grid", "q256"} & (module.keys() | role.keys()) or any(
            role[k] != module.get(k) for k in _MCW1_FIELDS if k in role):
        raise ValueError("an MCW1 module or role names a trellis grid or a different body")
    field = {k: module.get(k) for k in ("kind", "k_hot", "k_cold", "split_row", "target_bpw", "alpha")}
    rows, cols = role.get("rows"), role.get("cols")
    if (type(rows) is not int or type(cols) is not int or [rows, cols] != [module.get("rows"), module.get("cols")]
            or cols <= 0 or cols % 8 or type(field["split_row"]) is not int or not 0 <= field["split_row"] < rows):
        raise ValueError("invalid MCW1 module geometry")
    return mcw1_fields_format(**field)


def role_expert_metadata(roles, *, family="TESSERA_E2M1_K2", default_k=None, **kwargs):
    from .activation_operators import routed_expert_metadata

    if default_k is None:
        default_k = family_default_scale_group_k(family)

    def groups(field):
        matrix = routed_rungs((r["expert"], r["role"], r.get(field, default_k)) for r in roles)
        return {"w13": [list(row[:2]) for row in matrix], "w2": [list(row[2:]) for row in matrix]}

    return routed_expert_metadata(groups("q256"), groups("scale_group_k"), family=family, **kwargs)


def module_role_formats(module, unit_by_tensor, *, candidates=()):
    """Bind manifest roles to their canonical assignment units."""
    from tessera.metadata import ROUTES, module_activation_contract
    from .tessera_formats import TesseraFormatError, validate_scale_group, weight_scale_bytes

    family = module["family"]
    if family == MCW1_FAMILY:
        fmt = mcw1_module_format(module)
        return {unit_by_tensor[module["roles"][0]["tensor"]]: fmt}, "bf16_unquantized"
    contract = module_activation_contract(family, module, "catalog frame")
    grid, = ROUTES[family]["grids"]
    weight = grid_family(grid)
    if "scale_group_k" in module:
        validate_scale_group(weight, module["scale_group_k"])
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
            try:
                weight_scale_bytes(weight, role.get("rows"), role.get("cols"), scale_group_k)
            except TesseraFormatError as exc:
                raise ValueError(f"{exc} at {unit}") from exc
            if not varied and module.get("scale_group_k", scale_group_k) != scale_group_k:
                raise ValueError(f"manifest role changes scale_group_k at {unit}")
        q256 = role["q256"]
        if type(q256) is not int or q256 <= 0:
            raise ValueError(f"invalid manifest q256 at {unit}")
        fmt = candidate_format(f"{weight}_R{q256}", contract)
        if "scale_group_k" in role or "scale_group_k" in module:
            scaled = candidate_format(fmt, scale_group_k=scale_group_k)
            if weight == "TESSERA_E4M3_K1" or scaled in candidates or (varied and fmt not in candidates):
                fmt = scaled
        if formats.setdefault(unit, fmt) != fmt:
            raise ValueError(f"dense slices disagree on q256 at {unit}")
    matrix = (routed_rungs((r["expert"], r["role"], r["q256"]) for r in module["roles"])
              if module.get("structure") == "routed_moe" else None)
    validate_role_formats(formats, matrix=matrix)
    if varied and (matrix or "source_layout" in module):
        role_expert_metadata(module["roles"], family=weight, default_k=default_k)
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
