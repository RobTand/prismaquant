"""Weight-only PACT lookup geometry. The decoder topology does not own the vocabulary."""
import struct

from .activation_operators import (
    HOST_BF16_FORMAT, MCW1_BLOCK_WEIGHTS, MCW1_FAMILY, MCW1_GUARD_BYTES, MCW1_K_MAX, MCW1_TILE_WEIGHTS,
    RAW_EMBEDDING_FORMATS, base_rate_format, candidate_activation, candidate_scale_group_k, format_mcw1_name,
    grid_family, has_variable_resident_bytes, is_mcw1_format, mcw1_plan_entry, mcw1_recipe_format, parse_mcw1_format,
    validate_pact_rate,
)
from .model_structure_metadata import checkpoint_capabilities, declared_checkpoint_capabilities

_STANDARD_OWNERS = ("model.embed_tokens", "model.language_model.embed_tokens")
EMBEDDING_OWNERS = _STANDARD_OWNERS + tuple(dict.fromkeys(
    spec.embedding_name for spec in declared_checkpoint_capabilities()
    if spec.embedding_name and spec.embedding_name not in _STANDARD_OWNERS))
UMA_HOST_REFUSAL = "BF16_HOST frees 0 B on unified memory, where the GPU and host share one pool"
UNDECLARED_HOST_REFUSAL = "BF16_HOST needs a declared discrete GPU (unified_memory: false)"
# The unified memory lookup menu: E8 bodies at 3 and 4 bits per weight beside the raw table (WIRE.md v1.4).
DEFAULT_UMA_EMBEDDING_FORMATS = ("TESSERA_MCW1_K5_R768", "TESSERA_MCW1_K7_R1024", "BF16")


def default_embedding_menu(unified_memory):
    """Unified memory prices E8 bodies and the raw table. A discrete GPU also frees the lookup to host RAM."""
    if unified_memory is None:
        raise ValueError("the default lookup menu needs a declared memory topology")
    return DEFAULT_UMA_EMBEDDING_FORMATS if unified_memory else ("BF16", HOST_BF16_FORMAT)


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


def _mcw1_k(cols, k):
    if type(cols) is not int or cols <= 0 or cols % MCW1_BLOCK_WEIGHTS or type(k) is not int or not 1 <= k <= MCW1_K_MAX:
        raise ValueError(f"MCW1 needs columns in whole {MCW1_BLOCK_WEIGHTS}-weight blocks and k in 1..{MCW1_K_MAX}")
    return k


def mcw1_row_stride_bytes(cols, k):
    """The u32-aligned label bytes of one row (WIRE.md A6)."""
    return 4 * ((cols * _mcw1_k(cols, k) + 63) // 64)


def mcw1_ntiles(cols):
    return (cols + MCW1_TILE_WEIGHTS - 1) // MCW1_TILE_WEIGHTS


def _mcw1_bands(rows, cols, k, k_hot, k_cold, split_row):
    if type(rows) is not int or rows <= 0 or type(split_row) is not int:
        raise ValueError("MCW1 needs positive rows")
    if k is not None:
        if k_hot not in (None, k) or k_cold not in (None, k) or split_row:
            raise ValueError("a uniform MCW1 body names one k")
        k_hot = k_cold = k
    if (k_hot == k_cold) != (split_row == 0) or not 0 <= split_row < rows:
        raise ValueError("a two-band MCW1 body needs two k values and 0 < split_row < rows")
    return mcw1_row_stride_bytes(cols, k_hot), mcw1_row_stride_bytes(cols, k_cold)


# Tile headers hold u32 offsets of 4-byte words, so one carry payload is at most 16 GiB - 4 B (Tessera D12).
MCW1_MAX_CARRY_WORDS = 0xFFFFFFFF


def _mcw1_carries(kind, carry, tp_size):
    if kind == 0:
        if carry is not None and list(carry) != [0] * tp_size:
            raise ValueError("a kind 0 MCW1 body has no carry blob")
        return [0] * tp_size
    if kind != 1 or carry is None or len(carry) != tp_size or any(
            type(n) is not int or n < 0 or n % 4 for n in carry) or sum(carry) > 4 * MCW1_MAX_CARRY_WORDS:
        raise ValueError("a kind 1 MCW1 body needs a carry payload of whole 4-byte words on each rank, "
                         f"at most {4 * MCW1_MAX_CARRY_WORDS} bytes in all")
    return list(carry)


def mcw1_rank_resident_bytes(rows, cols, tp_size, *, kind, k=None, k_hot=None, k_cold=None, split_row=0,
                             carry_blob_bytes_by_rank=None):
    """The resident bytes of each vocabulary rank: FP16 row scales, one guarded label buffer and,
    for kind 1, the tile headers and the guarded carry payload of the rank's rows."""
    if type(tp_size) is not int or tp_size <= 0:
        raise ValueError("invalid tensor parallel degree")
    if type(kind) is not int or kind not in (0, 1):
        raise ValueError("MCW1 kind must be 0 or 1")
    carry = _mcw1_carries(kind, carry_blob_bytes_by_rank, tp_size)
    try:
        from tessera.resident_pricing import mcw1_rank_resident_bytes as attested
    except ImportError:
        from tessera.vocab_geometry import embedding_partition
    else:
        return list(attested(rows, cols, tp_size, kind=kind, k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row,
                             carry_blob_bytes_by_rank=carry if kind else None))
    hot, cold = _mcw1_bands(rows, cols, k, k_hot, k_cold, split_row)
    out = []
    for rank in range(tp_size):
        _, start, stop = embedding_partition(rows, tp_size, rank)
        n = stop - start
        if n == 0:
            if carry[rank]:
                raise ValueError("an empty vocabulary rank holds no carries")
            out.append(0)
            continue
        n_hot = max(0, min(stop, split_row) - start) if split_row else n
        labels = n_hot * hot + (n - n_hot) * cold + MCW1_GUARD_BYTES  # one contiguous buffer, one guard
        tiles = 4 * (n * mcw1_ntiles(cols) + 1) + carry[rank] + MCW1_GUARD_BYTES if kind else 0
        out.append(2 * n + labels + tiles)
    return out


def mcw1_estimated_bytes(rows, cols, *, kind, k=None, k_hot=None, k_cold=None, split_row=0, target_bpw=None,
                         carry_frac=0.0, escape_per_row=0.0):
    """Stage 0 bytes of a whole table. A kind 1 body takes its rate target, or the carries of WIRE.md section 6."""
    try:
        from tessera.resident_pricing import mcw1_estimated_bytes as attested
    except ImportError:
        pass
    else:
        return attested(rows, cols, kind=kind, k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row,
                        target_bpw=target_bpw, carry_frac=carry_frac, escape_per_row=escape_per_row)
    bands = dict(k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row)
    if kind == 0:
        return mcw1_rank_resident_bytes(rows, cols, 1, kind=0, **bands)[0]
    floor, = mcw1_rank_resident_bytes(rows, cols, 1, kind=1, **bands, carry_blob_bytes_by_rank=[0])
    if target_bpw is not None:
        return max(floor, round(rows * cols * target_bpw / 8))
    blocks = cols // MCW1_BLOCK_WEIGHTS
    payload = 0
    for t in range(mcw1_ntiles(cols)):
        nb = min(blocks - t * (MCW1_TILE_WEIGHTS // MCW1_BLOCK_WEIGHTS), MCW1_TILE_WEIGHTS // MCW1_BLOCK_WEIGHTS)
        carries = round(carry_frac * nb)
        escapes = min(carries, round(escape_per_row * nb / blocks))
        payload += 4 * -(-(4 * -(-nb // 32) + carries + 8 * escapes) // 4) if carries else 0
    return mcw1_rank_resident_bytes(rows, cols, 1, kind=1, **bands, carry_blob_bytes_by_rank=[rows * payload])[0]


def mcw1_estimated_rank_resident_bytes(rows, cols, tp_size, *, kind, k=None, k_hot=None, k_cold=None, split_row=0,
                                       target_bpw=None, carry_frac=0.0, escape_per_row=0.0):
    """Stage 0 bytes of each rank. The estimated carry payload follows the rows of each rank in 4-byte words."""
    from tessera.vocab_geometry import embedding_partition

    bands = dict(k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row)
    if kind == 0:
        return mcw1_rank_resident_bytes(rows, cols, tp_size, kind=0, **bands)
    floor, = mcw1_rank_resident_bytes(rows, cols, 1, kind=1, **bands, carry_blob_bytes_by_rank=[0])
    words = -(-max(0, mcw1_estimated_bytes(rows, cols, kind=1, **bands, target_bpw=target_bpw, carry_frac=carry_frac,
                                           escape_per_row=escape_per_row) - floor) // 4)
    split = [4 * (words * stop // rows - words * start // rows)
             for _, start, stop in (embedding_partition(rows, tp_size, r) for r in range(tp_size))]
    return mcw1_rank_resident_bytes(rows, cols, tp_size, kind=1, **bands, carry_blob_bytes_by_rank=split)


def _mcw1_lookup_bytes(fmt, shape, degree, carry):
    spec = parse_mcw1_format(fmt)
    rows, cols = shape
    if spec.kind == 1 and carry is None:
        return mcw1_estimated_rank_resident_bytes(rows, cols, degree, kind=1, **spec.bands(), target_bpw=spec.target_bpw)
    return mcw1_rank_resident_bytes(rows, cols, degree, kind=spec.kind, **spec.bands(), carry_blob_bytes_by_rank=carry)


def lookup_bytes(fmt, shape, degree, *, carry_blob_bytes_by_rank=None):
    """Exact resident bytes of each TP rank. An MCW1 kind 1 body without its encoded carries is a Stage 0 estimate."""
    from tessera.grammar import require_column_groups
    from tessera.vocab_geometry import embedding_partition
    rows, cols = shape
    if is_mcw1_format(fmt):
        return _mcw1_lookup_bytes(fmt, shape, degree, carry_blob_bytes_by_rank)
    if carry_blob_bytes_by_rank is not None:
        raise ValueError(f"{fmt} has no carry blob")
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


_MCW1_HEADER = struct.Struct("<4sHHIIIBBBBIIIBBHQ9QI")  # Tessera D12 mcw1_wire: 256-byte header, v1.4


def _mcw1_unit_fallback(blob):
    """(N, D, kind, k_hot, k_cold, split_row, tile header words) of an MCW1 v1.4 unit, checked as D12 does
    for its header, plane layout, zero padding, guards and tile headers. ``tessera.mcw1_wire`` also checks
    each carry segment."""
    buf = memoryview(blob).cast("B")
    if len(buf) < 256:
        raise ValueError("an MCW1 unit has a 256-byte header")
    (magic, major, minor, flags, N, D, k, kind, had, reserved, ntile, stride_hot, split_row, k_hot, k_cold, reserved_band,
     cold_offset, *planes, stride_cold) = _MCW1_HEADER.unpack_from(buf)
    two_band = flags == 4
    if (magic, major, minor) != (b"MCW1", 1, 4) or flags not in (0, 4) or had or reserved or reserved_band or any(
            buf[_MCW1_HEADER.size:256]) or kind not in (0, 1) or two_band != (split_row > 0) or not 0 <= split_row < N:
        raise ValueError("invalid MCW1 v1.4 header")
    if two_band and (k or k_hot == k_cold) or not two_band and not k == k_hot == k_cold:
        raise ValueError("invalid MCW1 band fields")
    hot, cold = mcw1_row_stride_bytes(D, k_hot), mcw1_row_stride_bytes(D, k_cold)

    def align(n):
        return -(-n // 256) * 256
    labels = split_row * hot + (N - split_row) * cold + MCW1_GUARD_BYTES
    carry = planes[7] - MCW1_GUARD_BYTES if kind else 0
    want = [256, 2 * N, 256 + align(2 * N), labels]
    end = want[2] + align(labels)
    if kind:
        want += [end, 4 * (N * mcw1_ntiles(D) + 1), end + align(4 * (N * mcw1_ntiles(D) + 1)), carry + MCW1_GUARD_BYTES]
        end = want[6] + align(want[7])
    else:
        want += [0, 0, 0, 0]
    if ([ntile, stride_hot, stride_cold, cold_offset] != [mcw1_ntiles(D), hot, cold, split_row * hot]
            or planes != [*want, end] or len(buf) != end or carry < 0 or carry % 4 or carry > 4 * MCW1_MAX_CARRY_WORDS):
        raise ValueError("MCW1 plane layout differs from its header")
    spans = list(zip(want[::2], want[1::2]))[:4 if kind else 2]
    for (offset, size), (following, _) in zip(spans, spans[1:] + [(end, 0)]):
        if any(buf[offset + size:following]):
            raise ValueError("MCW1 alignment padding is not zero")
    if any(buf[want[2] + labels - MCW1_GUARD_BYTES:want[2] + labels]) or kind and any(buf[want[6] + carry:want[6] + want[7]]):
        raise ValueError("an MCW1 guard is not zero")
    words = struct.unpack_from(f"<{N * ntile + 1}I", buf, want[4]) if kind else ()
    if kind and (words[0] or 4 * words[-1] != carry or any(b < a for a, b in zip(words, words[1:]))):
        raise ValueError("MCW1 tile headers do not run from 0 to the carry payload")
    return N, D, kind, k_hot, k_cold, split_row, words


def mcw1_unit_rank_bytes(blob, tp_size):
    """(fields, carry payload bytes of each vocabulary rank) of an encoded MCW1 unit, read from its tile headers.

    Tessera D12 ``mcw1_wire.parse_mcw1`` parses the unit when it is installed."""
    from tessera.vocab_geometry import embedding_partition
    try:
        from tessera.mcw1_wire import mcw1_slice_resident_bytes, parse_mcw1
    except ImportError:
        planes, (N, D, kind, k_hot, k_cold, split_row, words) = None, _mcw1_unit_fallback(blob)
    else:
        planes = parse_mcw1(blob)
        h = planes.header
        N, D, kind, k_hot, k_cold, split_row = h.N, h.D, h.kind, h.k_hot, h.k_cold, h.split_row
        words = struct.unpack_from(f"<{N * h.ntile + 1}I", blob, h.hdr_offset) if kind else ()
    ntile = mcw1_ntiles(D)
    ranks = [embedding_partition(N, tp_size, r)[1:] for r in range(tp_size)]
    carry = [4 * (words[stop * ntile] - words[start * ntile]) if kind else 0 for start, stop in ranks]
    bands = dict(k_hot=k_hot, k_cold=k_cold, split_row=split_row) if split_row else dict(k=k_hot)
    if planes is not None and [mcw1_slice_resident_bytes(planes, start, stop) for start, stop in ranks] != \
            mcw1_rank_resident_bytes(N, D, tp_size, kind=kind, **bands, carry_blob_bytes_by_rank=carry):
        raise ValueError("Tessera D12 and PrismaQuant price the MCW1 ranks differently")
    return dict(rows=N, cols=D, kind=kind, k_hot=k_hot, k_cold=k_cold, split_row=split_row), carry


def lookup_wire_bytes(fmt, shape, blob_bytes):
    from tessera.fused_frame import frame_bytes
    rows, cols = shape
    if is_raw_embedding_format(fmt):
        return 2 * rows * cols
    if type(blob_bytes) is not int or blob_bytes <= 0:
        raise ValueError("missing embedding blob size")
    return blob_bytes + frame_bytes(["embed_tokens"])


def recipe_states_format(recipe, entry, fmt):
    """A cached unit's recipe states its lookup format: the plan entry fields, or the C11 MCW1 fields."""
    return mcw1_recipe_format(recipe) == fmt if is_mcw1_format(fmt) else entry.items() <= recipe.items()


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
    if has_variable_resident_bytes(lookup["reference_format"]) and lookup.get(
            "carry_blob_bytes_by_rank", {}).get(lookup["reference_format"]) is None:
        raise ValueError("an MCW1 reference lookup needs the carry bytes of its encoded wire")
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
    """The resident bytes of one lookup format at each world rank.

    A priced lookup names ``tensor_parallel`` when an expert parallel world holds more ranks than its TP degree,
    and the encoded carries of each MCW1 kind 1 format in ``carry_blob_bytes_by_rank``."""
    carry = carry_blob_bytes_by_rank
    if carry is None and has_variable_resident_bytes(fmt):
        carry = lookup.get("carry_blob_bytes_by_rank", {}).get(fmt)
        if carry is None and "blob_bytes" in lookup:
            raise ValueError(f"priced lookup {fmt} has no encoded carry bytes")
    return world_shards(lookup_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world), carry_blob_bytes_by_rank=carry), world)


def module_carry_bytes(module):
    """The carry payload bytes of each rank that an MCW1 manifest module states. A kind 0 body has none."""
    carry, ranks = module.get("carry_blob_bytes_by_rank"), module.get("resident_bytes_by_rank")
    return [0] * len(ranks) if carry is None and module.get("kind") == 0 and isinstance(ranks, list) else carry


def served_reference_shards(emb, modules, world):
    """The bytes of the reference lookup on each world rank of an export: the manifest carries of MCW1 kind 1."""
    fmt = reference_format(emb)
    return world_shards(encoded_rank_bytes(emb, fmt, module_carry_bytes(modules.get(emb["owner"], {}))), world)


def encoded_rank_bytes(emb, fmt, carry_blob_bytes_by_rank=None):
    """The TP rank bytes that an encoded lookup holds. Stage 0 states them, except the carries of MCW1 kind 1."""
    planned = rank_bytes(emb, fmt)
    if not has_variable_resident_bytes(fmt):
        if carry_blob_bytes_by_rank is not None and list(carry_blob_bytes_by_rank) != [0] * len(planned):
            raise ValueError(f"{fmt} has no carry blob")
        return planned
    if carry_blob_bytes_by_rank is None:
        raise ValueError(f"{fmt} needs the carry bytes of its encoded wire")
    return lookup_bytes(fmt, emb["shape"], len(planned), carry_blob_bytes_by_rank=carry_blob_bytes_by_rank)


def lookup_world_host_bytes(lookup, fmt, world):
    """The pinned host bytes of one lookup format at each world rank, one TP-sharded copy in each EP group."""
    return world_shards(lookup_host_bytes(fmt, lookup["shape"], _lookup_tp(lookup, world)), world)


def verify_lookup_storage(plan, assignment, backings, unified_memory=None, *, carry_blob_bytes_by_rank=None):
    """Each backing names its world rank. Each EP group holds one TP-sharded copy of the selected lookup.

    ``unified_memory`` is the deployment topology that Stage 3 priced. A host lookup must own no CUDA backing.
    A served MCW1 lookup, also a fixed one, holds the carry bytes of its manifest, ``carry_blob_bytes_by_rank``."""
    emb = plan.get("embedding", {})
    if "formats" not in emb and not is_mcw1_format(emb.get("format")):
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
