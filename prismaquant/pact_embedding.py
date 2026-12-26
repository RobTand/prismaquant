"""Weight-only PACT lookup geometry. The decoder topology does not own the vocabulary."""
from operator import index

from .activation_operators import HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, base_rate_format, validate_pact_rate
from .model_structure_metadata import checkpoint_capabilities, declared_checkpoint_capabilities

_STANDARD_OWNERS = ("model.embed_tokens", "model.language_model.embed_tokens")
EMBEDDING_OWNERS = _STANDARD_OWNERS + tuple(dict.fromkeys(
    spec.embedding_name for spec in declared_checkpoint_capabilities()
    if spec.embedding_name and spec.embedding_name not in _STANDARD_OWNERS))
UMA_HOST_REFUSAL = "BF16_HOST frees 0 B on unified memory, where the GPU and host share one pool"
UNDECLARED_HOST_REFUSAL = "BF16_HOST needs a declared discrete GPU (unified_memory: false)"
DEFAULT_UMA_EMBEDDING_FORMATS = ("BF16",)


def default_embedding_menu(unified_memory):
    if type(unified_memory) is not bool:
        raise ValueError("the default lookup menu needs a declared memory topology")
    return DEFAULT_UMA_EMBEDDING_FORMATS if unified_memory else RAW_EMBEDDING_FORMATS


def embedding_owners(config=None):
    if config is None:
        return EMBEDDING_OWNERS
    owner = checkpoint_capabilities(config).embedding_name
    return (owner,) if owner and owner not in _STANDARD_OWNERS else _STANDARD_OWNERS


def is_raw_embedding_format(fmt):
    return fmt in RAW_EMBEDDING_FORMATS


def _is_supported_embedding_format(fmt):
    if is_raw_embedding_format(fmt):
        return True
    if not isinstance(fmt, str) or "@" in fmt:
        return False
    try:
        base = base_rate_format(fmt)
    except ValueError:
        return False
    family, sep, tail = base.rpartition("_R")
    if not sep or not tail.isdigit():
        return False
    try:
        validate_pact_rate(family, int(tail))
    except ValueError:
        return False
    return True


def reference_format(emb):
    return emb["reference_format"] if "formats" in emb else emb["format"]


def embedding_menu(emb, unified_memory=None):
    """The lookup formats that one memory topology prices.

    Only a declared discrete GPU (``False``) prices a host lookup, beside a planned raw BF16 lookup or as listed.
    Unified memory frees nothing that way, and an undeclared topology proves nothing."""
    formats = list(emb["formats"])
    if not formats or not all(map(_is_supported_embedding_format, formats)):
        raise ValueError("unsupported embedding format")
    if unified_memory is False:
        return formats + [HOST_BF16_FORMAT] if "BF16" in formats and HOST_BF16_FORMAT not in formats else formats
    if formats == [HOST_BF16_FORMAT]:
        raise ValueError(UMA_HOST_REFUSAL if unified_memory else UNDECLARED_HOST_REFUSAL)
    return [fmt for fmt in formats if fmt != HOST_BF16_FORMAT]


def selected_format(emb, assignment, unified_memory=None):
    if "formats" not in emb:
        fmt = emb["format"]
        if fmt == HOST_BF16_FORMAT and unified_memory is not False:
            raise ValueError(UMA_HOST_REFUSAL if unified_memory else UNDECLARED_HOST_REFUSAL)
        if not _is_supported_embedding_format(fmt):
            raise ValueError(f"invalid embedding format {fmt}")
        return fmt
    fmt = assignment.get(emb["owner"])
    if fmt not in embedding_menu(emb, unified_memory):
        raise ValueError(UNDECLARED_HOST_REFUSAL if fmt == HOST_BF16_FORMAT and unified_memory is None else
                         UMA_HOST_REFUSAL if fmt == HOST_BF16_FORMAT else "missing or unplanned embedding assignment")
    return fmt


def embedding_entries(emb):
    return emb["entries"] if "formats" in emb else {emb["format"]: emb["entry"]}


def rank_bytes(emb, fmt):
    ranks = emb["resident_bytes_by_rank"]
    if "formats" not in emb:
        return ranks
    return [0] * len(ranks[emb["reference_format"]]) if fmt == HOST_BF16_FORMAT else ranks[fmt]


def world_shards(shards, degree):
    """World rank r holds the TP shard of its tp_rank, r % tp (pact_campaign_ranks.producer_parallelism).

    Each EP group of a TP x EP world holds one TP-sharded copy of the lookup."""
    if not shards or degree % len(shards):
        raise ValueError("world size is not a multiple of the tensor parallel degree")
    return tuple(shards[r % len(shards)] for r in range(degree))


def embedding_partition(rows, tp_size, rank):
    """Return padded device width and the half-open range of real rows."""
    padded = -(-int(rows) // 64) * 64
    if padded <= 0 or tp_size < 1 or padded % tp_size or not 0 <= rank < tp_size:
        raise ValueError(f"invalid rank {rank} or TP size {tp_size} for padded vocabulary {padded}")
    width = padded // tp_size
    return width, min(rank * width, rows), min((rank + 1) * width, rows)


def _embedding_dimension(value):
    try:
        if not isinstance(value, bool) and index(value) > 0:
            return index(value)
    except TypeError:
        pass
    raise ValueError(f"expected a positive embedding dimension, got {value!r}")


def embed_host_resident_bytes(rows, cols, tp_size, *, elem_bytes=2):
    """Pinned host memory contains only the real rows on each rank."""
    rows, cols, tp_size, elem_bytes = map(_embedding_dimension, (rows, cols, tp_size, elem_bytes))
    return [(stop - start) * cols * elem_bytes
            for _, start, stop in (embedding_partition(rows, tp_size, r) for r in range(tp_size))]


def host_pinned_record(tensor, shape, tp):
    """One pinned host table and its per-rank memory charges."""
    rows, cols = shape
    return dict(tensor=tensor, placement="host_pinned", dtype="bfloat16", rows=rows, cols=cols,
                resident_bytes=0, resident_bytes_by_rank=[0] * tp, host_resident_bytes=2 * rows * cols,
                host_resident_bytes_by_rank=embed_host_resident_bytes(rows, cols, tp))


def host_pinned_modules(tensor, shape, tp):
    return {tensor.removesuffix(".weight"): host_pinned_record(tensor, shape, tp)}


def lookup_bytes(fmt, shape, degree, *, carry_blob_bytes_by_rank=None):
    """Count the padded device partition even when a rank has no real rows."""
    if not is_raw_embedding_format(fmt) or carry_blob_bytes_by_rank is not None:
        raise ValueError(f"invalid raw embedding format or payload for {fmt}")
    rows, cols, degree = map(_embedding_dimension, (*shape, degree))
    width, _, _ = embedding_partition(rows, degree, 0)
    return [width * cols * 2 if fmt == "BF16" else 0] * degree


def lookup_host_bytes(fmt, shape, degree):
    zero = [0] * len(lookup_bytes(fmt, shape, degree))
    return embed_host_resident_bytes(*shape, degree) if fmt == HOST_BF16_FORMAT else zero


def lookup_wire_bytes(fmt, shape, blob_bytes):
    if not is_raw_embedding_format(fmt):
        raise ValueError(f"invalid embedding format {fmt}")
    rows, cols = shape
    return 2 * rows * cols


def recipe_states_format(recipe, entry, fmt):
    return is_raw_embedding_format(fmt) and entry.items() <= recipe.items()


def lookup_cost(costs, emb, fmt):
    """The B2 row of one lookup format. A host lookup serves the measured raw BF16 bytes unchanged."""
    rows = costs[emb["owner"]]
    row = rows[fmt] if fmt in rows or fmt != HOST_BF16_FORMAT else rows["BF16"]
    if is_raw_embedding_format(fmt) and not (row["b2"] == 0 and row["wire_sha256"] is None and row["shape"] == emb["shape"]):
        raise ValueError("invalid raw embedding price")
    return row


def stock_lookup_owners(receipt, lookup, config=None):
    """Release only the private stock backings of the verified reference lookup.

    A host-pinned reference has no CUDA backing: its stock owners can be absent, and the census must show 0 B."""
    runtime = lookup["runtime_module"]
    owner = lookup["owner"]
    # The census maps a dotless owner by its weight (DeepSeek V4.1 ``embed.weight`` -> ``model.embed_tokens``).
    leaf = owner.rsplit(".", 1)[-1] if "." in owner else "embed_tokens"
    if owner not in embedding_owners(config) or not (runtime == owner or runtime.endswith("." + leaf)):
        raise ValueError("invalid embedding owner")
    if len(lookup["shape"]) != 2 or any(type(x) is not int or x <= 0 for x in lookup["shape"]):
        raise ValueError("invalid embedding shape")
    owners = sorted((k, m) for k, op in receipt.scope.operators.items() if op.family == "stock"
                    for m in op.modules if m in (runtime, runtime + ".gather"))
    if not owners and lookup["reference_format"] != HOST_BF16_FORMAT or receipt.inventory_basis != "resident_tensors":
        raise ValueError("embedding lookup requires a complete stock census")
    for row in receipt.resident_inventory:
        keys = {(o.operator, o.module) for o in row.owners}
        if keys.intersection(owners) and not keys.issubset(owners):
            raise ValueError("embedding shares a backing outside its stock owner")
    measured = receipt.resident_bytes_by_rank(phase=next(iter(receipt.scope.phases)), selected=owners)
    if tuple(measured) != lookup_world_bytes(lookup, lookup["reference_format"], receipt.scope.tensor_parallel):
        raise ValueError("reference embedding resident bytes differ from the census")
    return owners


def _lookup_tp(lookup, world):
    tp = lookup.get("tensor_parallel", world)
    if type(tp) is not int or tp <= 0 or world % tp:
        raise ValueError("invalid embedding tensor parallel degree for the world")
    return tp


def lookup_world_bytes(lookup, fmt, world, *, carry_blob_bytes_by_rank=None):
    shards = lookup_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world),
                          carry_blob_bytes_by_rank=carry_blob_bytes_by_rank)
    return world_shards(shards, world)


def module_carry_bytes(module):
    return module.get("carry_blob_bytes_by_rank")


def served_reference_shards(emb, modules, world):
    fmt = reference_format(emb)
    return world_shards(encoded_rank_bytes(emb, fmt, module_carry_bytes(modules.get(emb["owner"], {}))), world)


def encoded_rank_bytes(emb, fmt, carry_blob_bytes_by_rank=None):
    planned = rank_bytes(emb, fmt)
    if not is_raw_embedding_format(fmt) or carry_blob_bytes_by_rank is not None and list(carry_blob_bytes_by_rank) != [0] * len(planned):
        raise ValueError(f"{fmt} has no carry blob")
    return planned


def lookup_world_host_bytes(lookup, fmt, world):
    """The pinned host bytes of one lookup format at each world rank, one TP-sharded copy in each EP group."""
    return world_shards(lookup_host_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world)), world)


def verify_lookup_storage(plan, assignment, backings, unified_memory=None, *, carry_blob_bytes_by_rank=None):
    """Each backing names its world rank. Each EP group holds one TP-sharded copy of the selected lookup.

    ``unified_memory`` is the deployment topology that Stage 3 priced. A host lookup must own no CUDA backing.
    """
    emb = plan.get("embedding", {})
    if "formats" not in emb and emb.get("format") != HOST_BF16_FORMAT:
        return
    fmt = selected_format(emb, assignment, plan.get("unified_memory", unified_memory))
    runtime = emb["runtime_module"]
    tp = plan["tensor_parallel"]
    measured = [0] * (tp * plan.get("expert_parallel", 1))
    for row in backings:
        rank = row["rank"]
        stock = f"rank{rank}/stock" if rank else "stock"
        matches = [o["operator"] == stock and o["module"] in (runtime, runtime + ".gather") for o in row["owners"]]
        if any(matches):
            if not all(matches):
                raise ValueError("shared embedding backing")
            measured[rank] += row["byte_count"]
    expected = encoded_rank_bytes(emb, fmt, carry_blob_bytes_by_rank)
    if tuple(measured) != world_shards(expected, len(measured)) or expected != lookup_bytes(
            fmt, emb["shape"], tp, carry_blob_bytes_by_rank=carry_blob_bytes_by_rank):
        raise ValueError("served embedding resident bytes differ from the selected format")
