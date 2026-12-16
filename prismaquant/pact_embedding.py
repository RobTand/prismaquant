"""Weight-only PACT lookup geometry. The decoder topology does not own the vocabulary."""
from .activation_operators import (
    HOST_BF16_FORMAT, RAW_EMBEDDING_FORMATS, base_rate_format, candidate_activation, candidate_scale_group_k,
    grid_family, validate_pact_rate,
)
from .model_structure_metadata import checkpoint_capabilities, declared_checkpoint_capabilities

_STANDARD_OWNERS = ("model.embed_tokens", "model.language_model.embed_tokens")
EMBEDDING_OWNERS = _STANDARD_OWNERS + tuple(dict.fromkeys(
    spec.embedding_name for spec in declared_checkpoint_capabilities()
    if spec.embedding_name and spec.embedding_name not in _STANDARD_OWNERS))
UMA_HOST_REFUSAL = "BF16_HOST frees 0 B on unified memory, where the GPU and host share one pool"
UNDECLARED_HOST_REFUSAL = "BF16_HOST needs a declared discrete GPU (unified_memory: false)"


def embedding_owners(config=None):
    if config is None:
        return EMBEDDING_OWNERS
    owner = checkpoint_capabilities(config).embedding_name
    return (owner,) if owner and owner not in _STANDARD_OWNERS else _STANDARD_OWNERS


def is_raw_embedding_format(fmt):
    return fmt in RAW_EMBEDDING_FORMATS


def reference_format(emb):
    return emb["reference_format"] if "formats" in emb else emb["format"]


def embedding_menu(emb, unified_memory=None):
    """The lookup formats that one memory topology prices.

    Only a declared discrete GPU (``False``) prices a host lookup, beside a planned raw BF16 lookup or as listed.
    Unified memory frees nothing that way, and an undeclared topology proves nothing."""
    formats = list(emb["formats"])
    if unified_memory is False:
        return formats + [HOST_BF16_FORMAT] if "BF16" in formats and HOST_BF16_FORMAT not in formats else formats
    if formats == [HOST_BF16_FORMAT]:
        raise ValueError(UMA_HOST_REFUSAL if unified_memory else UNDECLARED_HOST_REFUSAL)
    return [fmt for fmt in formats if fmt != HOST_BF16_FORMAT]


def selected_format(emb, assignment, unified_memory=None):
    if "formats" not in emb:
        return emb["format"]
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


def embed_host_resident_bytes(rows, cols, tp_size, *, elem_bytes=2):
    """The unpadded rows of each rank's vocabulary shard in pinned host RAM (Tessera ``vocab_shard``)."""
    try:
        from tessera.resident_pricing import embed_host_resident_bytes as attested
    except ImportError:
        from tessera.vocab_geometry import embedding_partition
        return [(stop - start) * cols * elem_bytes
                for _, start, stop in (embedding_partition(rows, tp_size, r) for r in range(tp_size))]
    return list(attested(rows, cols, tp_size, elem_bytes=elem_bytes))


def host_pinned_record(tensor, shape, tp):
    """One ``host_pinned_modules`` entry of a Tessera serving manifest (Tessera C10)."""
    rows, cols = shape
    return dict(tensor=tensor, placement="host_pinned", dtype="bfloat16", rows=rows, cols=cols,
                resident_bytes=0, resident_bytes_by_rank=[0] * tp, host_resident_bytes=2 * rows * cols,
                host_resident_bytes_by_rank=embed_host_resident_bytes(rows, cols, tp))


def host_pinned_modules(tensor, shape, tp):
    return {tensor.removesuffix(".weight"): host_pinned_record(tensor, shape, tp)}


def lookup_bytes(fmt, shape, degree):
    from tessera.grammar import require_column_groups
    from tessera.vocab_geometry import embedding_partition
    rows, cols = shape
    if is_raw_embedding_format(fmt):
        # Stock VocabParallelEmbedding allocates the padded partition, including the last rank.
        # A host-pinned lookup holds its rows in host RAM and no CUDA bytes.
        widths = [embedding_partition(rows, degree, r)[0] for r in range(degree)]
        return [width * cols * 2 if fmt == "BF16" else 0 for width in widths]
    if candidate_activation(fmt) is not None:
        raise ValueError("embedding_format cannot declare an activation contract")
    family, _, rate = base_rate_format(fmt).rpartition("_R")
    k = candidate_scale_group_k(fmt)
    if family == "TESSERA_E2M1_K2" and k not in (None, 16):
        raise ValueError("E2M1x2 embedding requires scale_group_k=16")
    grid = next((g for g in ("BF16", "E4M3", "E2M1x2") if grid_family(g) == family), None)
    if grid is None or not rate.isdecimal() or str(int(rate)) != rate:
        raise ValueError(f"invalid embedding format {fmt}")
    q256 = int(rate)
    validate_pact_rate(family, q256)
    if grid == "E2M1x2":
        if rows % 2:
            raise ValueError("incomplete E2M1x2 tuple in embedding rows")
        require_column_groups(cols, 16)
    return _embedding_resident_bytes(grid, q256, rows, cols, degree, scale_group_k=k)


def lookup_host_bytes(fmt, shape, degree):
    zero = [0] * len(lookup_bytes(fmt, shape, degree))
    return embed_host_resident_bytes(*shape, degree) if fmt == HOST_BF16_FORMAT else zero


def _embedding_resident_bytes(grid_name, q256, rows, cols, degree, *, scale_group_k=None):
    """Exact EmbeddingLayout resident bytes per rank without importing torch or tessera.serving."""
    from fractions import Fraction
    from tessera.alphabet import grid_for_name
    from tessera.grammar import bresenham_rate_schedule
    from tessera.manifest import BodyKind, ScalePlaneKind, body_rate_cap
    from tessera.vocab_geometry import embedding_partition
    from tessera.wire_recipes import served_recipe

    grid = grid_for_name(grid_name)
    recipe = served_recipe(grid, q256)
    if recipe.body != BodyKind.WINDOW or not 1 <= recipe.window_bits <= 16:
        raise ValueError(f"unsupported embedding recipe for {grid_name}@{q256}")
    rates = bresenham_rate_schedule(Fraction(q256 * grid.arity, 256), cols, cap=body_rate_cap(BodyKind.WINDOW, grid))
    out = []
    for rank in range(degree):
        _, start, stop = embedding_partition(rows, degree, rank)
        if start == stop:
            out.append(0)
            continue
        col = body = 0
        for rate in rates:
            begin = col + start // grid.arity * rate
            end = col + (-(-stop // grid.arity)) * rate
            body += 2 + (end + 7) // 8 - begin // 8
            col += rows // grid.arity * rate
        table = 4 * grid.arity * (1 << recipe.window_bits)
        if recipe.scale_plane == ScalePlaneKind.LUT:
            groups = cols // 16
            first, last = start * groups, stop * groups
            scales = (last + 1) // 2 - first // 2 + 4 * 16 + 8 * groups
        elif grid_name == "E4M3" and scale_group_k is not None:
            from .tessera_formats import mx_scale_bytes

            scales = mx_scale_bytes(stop - start, cols, scale_group_k)
        else:
            scales = 4 * (stop - start)
        out.append(body + table + scales + 9 * cols)
    return out


def lookup_wire_bytes(fmt, shape, blob_bytes):
    from tessera.fused_frame import frame_bytes
    rows, cols = shape
    if is_raw_embedding_format(fmt):
        return 2 * rows * cols
    if type(blob_bytes) is not int or blob_bytes <= 0:
        raise ValueError("missing embedding blob size")
    return blob_bytes + frame_bytes(["embed_tokens"])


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


def lookup_world_bytes(lookup, fmt, world):
    """The resident bytes of one lookup format at each world rank.

    A priced lookup names ``tensor_parallel`` when an expert parallel world holds more ranks than its TP degree."""
    return world_shards(lookup_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world)), world)


def lookup_world_host_bytes(lookup, fmt, world):
    """The pinned host bytes of one lookup format at each world rank, one TP-sharded copy in each EP group."""
    return world_shards(lookup_host_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world)), world)


def verify_lookup_storage(plan, assignment, backings, unified_memory=None):
    """Each backing names its world rank. Each EP group holds one TP-sharded copy of the selected lookup.

    ``unified_memory`` is the deployment topology that Stage 3 priced. A host lookup must own no CUDA backing."""
    emb = plan.get("embedding", {})
    if "formats" not in emb:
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
    expected = rank_bytes(emb, fmt)
    if tuple(measured) != world_shards(expected, len(measured)) or expected != lookup_bytes(fmt, emb["shape"], tp):
        raise ValueError("served embedding resident bytes differ from the selected format")
