"""Verify pinned PQX pools and render Stage 1 candidates."""
from collections import defaultdict
from dataclasses import asdict
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
import os

from concurrent.futures import wait
from itertools import batched
from .activation_operators import ACTIVATION_OPERATORS, resolve_activation_contract
from .dag_federated_contracts import (
    DagModelFamily, TrustedPoolSealContract, resolve_mode_a_cell, validate_dag_stage_order,
    verify_b2_digest_pin, verify_rejection_payload_contract,
)
from .fold_alias import base_format, is_fold
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .io_engine import ENGINE, ordered_io_windows, submit_tracked
from .pqx_backend import validate_pqx_decoder
from .urtq_lane import pqx_format, render_production as render_urtq, trellis_lane
from .urtq_spec import QUANT_FORMAT as URTQ_FORMAT, urtq_linear_bytes, format_urtq_name, is_urtq_format_name
from .exl3_lane import descriptor_for_format, render_production as render_exl3
from .pqx_pool import CacheKey, PqxReader
from .pqx_spec import COMPAT_STRICT, NATIVE_LEAF_FORMATS, resolve_cohort_capabilities, trellis_linear_bytes
from .pact_campaign_io import bind_source, pin, read_pin, require, routed_hessian_policy, write
from .pact_campaign_plan import refinement_blocks, requested_formats


def shard_roster(plan, topo, spec, *, blocks=None):
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different wire topology")
    block, = [b for b in (blocks if blocks is not None else refinement_blocks(plan, topo, spec, Path("."))) if b["module"] == spec["block"]]
    start, end = spec["start"], spec["end"]
    require(0 <= start < end <= len(block["members"]), "invalid wire shard bounds")
    if "unit_formats" not in spec:
        return block, block["members"][start:end], [fmt for _, fmt in block["candidate_formats"]]
    selected = requested_formats(block, block["members"][start:end], spec["unit_formats"])
    return block, list(selected), list(dict.fromkeys(f for menu in selected.values() for f in menu))


def campaign_rosters(plan, topology, spec, stage, base=Path(".")):
    blocks = refinement_blocks(plan, topology, spec, base)
    fields = {"block", "start", "end"}
    if stage == "Stage 1":
        fields.add("wire_shard")
    if "shards" not in spec:
        return [(spec, *shard_roster(plan, topology, spec, blocks=blocks))]
    require(not fields & spec.keys(), f"bundled {stage} has single shard fields")
    items = spec["shards"]
    require(isinstance(items, list) and items, f"empty or invalid {stage} shards")
    common = {k: v for k, v in spec.items() if k != "shards"}
    rosters, seen = [], set()
    for item in items:
        require(isinstance(item, dict) and item.keys() - {"unit_formats"} == fields, f"invalid {stage} sub-shard")
        sub_spec = common | item
        block, members, formats = shard_roster(plan, topology, sub_spec, blocks=blocks)
        require(len(set(members)) == len(members) and seen.isdisjoint(members), f"overlapping {stage} shard members")
        require(stage != "wire-shard" or "unit_formats" in item or block["module"] not in plan["stacks"], "bundled wire shard contains a MoE stack")
        seen.update(members)
        rosters.append((sub_spec, block, members, formats))
    return rosters


def campaign_source(plan, spec, base, output, *, receipt=True):
    """Identify the source checkpoint and bind it to the plan. A teacher reload identifies it again
    (``receipt=False``): the job's one digest receipt is already written."""
    from .checkpoint_identity import source_identity
    from .streamed_model_identity import SourceDigestCache

    path = Path(spec["source_digest_cache"])
    path.mkdir(exist_ok=True, parents=True)
    source = Path(plan["model"])
    cache = SourceDigestCache(path, source=source)
    identity = source_identity(source, workers=1, digest_cache=cache)
    bind_source(plan, identity, read_pin(base, spec["source_files"]))
    if receipt:
        write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    return identity


def _hout_unit(plan, member):
    expert = plan["expert_units"].get(member)
    tensor = expert["tensor"] if expert else plan["source_keys"][member]
    return tensor.removesuffix(".weight")


def _wire_room(device, nbytes):
    """Whether a second wire input fits now beside the caller's. The chunk budget itself is read only once.

    The allocator returns its spare blocks before it fails, so they count as free. An eighth of the pool stays free."""
    import torch
    from .memory_management import cuda_memory_info

    info = cuda_memory_info(torch.device(device)) if torch.device(device).type == "cuda" else None
    if info is None:
        return True
    free, total = info
    return nbytes + total // 8 <= free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _copy_stream(device):
    """A discrete device gets its own stream for input copies. Unified memory copies nothing, so it keeps the caller's."""
    import torch
    from .memory_management import capability

    if torch.device(device).type != "cuda":
        return None, None
    current = torch.cuda.current_stream(device)
    return current, current if capability(device).unified else torch.cuda.Stream(device=device)


def _prefetch_chunks(chunks, prepare, device, *, charge=lambda chunk: 0, limit=0, admit=lambda chunk: True):
    """Keep two inputs: the caller's and the next one on the I/O worker. Join it before closing the source.

    ``charge(chunk)`` bounds both by ``limit`` bytes, and ``admit(chunk)`` reads the memory of the moment. An input
    that does not fit waits until the caller drops its own. No copy is in flight after the walk ends."""
    import torch
    from torch.utils._pytree import tree_iter

    # The worker alone reads the checkpoint and activation state. Native decode and hashing run on CPU.
    current, copies = _copy_stream(device)
    side = copies is not None and copies is not current

    def load(chunk):
        from traceback import clear_frames

        try:
            with torch.cuda.stream(copies):
                return [prepare(chunk), copies.record_event() if side else None]
        except BaseException as error:
            # A future retains its exception, including any partial input tensors.
            clear_frames(error.__traceback__)
            raise

    chunks, admitted = iter(chunks), []

    def feed():
        while admitted:
            yield admitted.pop()

    try:
        with closing(ordered_io_windows(feed(), lambda pool, chunk: lambda: pool.submit(load, chunk), workers=1)) as tasks:
            def start(chunk):
                admitted.append(chunk)
                return next(tasks)[1]

            following = next(chunks, None)
            held, pending = (0, None) if following is None else (charge(following), start(following))
            while pending is not None:
                result = pending.result()
                inputs, done = result
                result.clear()  # The finished future must not hold the input.
                if done is not None:  # The caller's kernels run after the copies, and the copies' memory outlives them.
                    current.wait_event(done)
                    for tensor in tree_iter(inputs):
                        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                            tensor.record_stream(current)
                    tensor = None  # The next load must not start beside the last leaf.
                following = next(chunks, None)
                ahead = 0 if following is None else charge(following)
                pending = start(following) if following is not None and held + ahead <= limit and admit(following) else None
                yield inputs
                del inputs
                if following is not None and pending is None:
                    pending = start(following)
                held = ahead
    finally:
        if side:  # The joined worker only queued its copies. They still read the sources that the caller closes next.
            copies.synchronize()


def _pqx_wire_pools(spec, base, shard, root):
    """Resolve each declaration relative to its owner. Keep the consumer's tier policies."""
    def resolve(owner, directory):
        entries = owner["pools"]
        require(isinstance(entries, (list, tuple)) and entries, "expected non-empty PQX pools")
        pools, paths = [], []
        for entry in entries:
            if isinstance(entry, str) or owner is spec and isinstance(entry, os.PathLike):
                require(os.fspath(entry), "empty PQX pool path")
                entry = (directory / entry).resolve()
                paths.append(str(entry))
            else:
                name = getattr(entry, "name", None)
                require(owner is spec and type(name) is str and name and callable(getattr(entry, "admits", None))
                        and hasattr(entry, "bytes_per_second"), "invalid PQX pool")
                if name not in ("device", "pinned"):
                    paths.append(os.path.realpath(name))
            pools.append(entry)
        return pools, paths

    if "pools" not in spec:
        return resolve(shard, root)[0] if "pools" in shard else root
    pools, paths = resolve(spec, base)
    if "pools" in shard:
        require(paths == resolve(shard, root)[1], "wire producer and B2 differ on pools")
    return pools


def validate_federated_stages(parents):
    validate_dag_stage_order(DagModelFamily.QWEN4_WIRE_CATALOG, parents)


def cache_wire_sha256(pool, leaf, fmt, record):
    """Bind the whole B2 file to the four planes in the signed receipt."""
    from .dag_federated_verify import B2CachePin

    path = Path(pool) / _pqx_wire_key(leaf, fmt, record).path
    require(path.stat().st_size == record["size"], "wrong B2 cache size")
    return B2CachePin(path, record["sha256"]).wire_sha256(fmt, record["shape"])


def record_federated_wire(catalog, cell, record, receipt, *, verifier_key, manifest_sha256, pool):
    """Attach the signed guard verdict to the assembled cache entry, including a rejected rate."""
    fmt = format_urtq_name(cell.rate)
    require(receipt.authentic(verifier_key) and receipt.verification_mode == "CANDIDATE"
            and (receipt.manifest_sha256, receipt.leaf_id, receipt.rate_label) == (manifest_sha256, cell.leaf, fmt)
            and receipt.wire_sha256 == cache_wire_sha256(pool, cell.leaf, fmt, record), "invalid verified wire")
    n, k = record["shape"]
    guard = record.get("guard", {})
    require(isinstance(guard.get("reasons"), list) and
            not (guard["reasons"] and receipt.fp64_row_collapse_guard_passed), "missing or inconsistent base guard")
    verify_rejection_payload_contract(cell, observed_wire_sha256=receipt.wire_sha256,
        observed_byte_size=urtq_linear_bytes(k, n, cell.rate).disk_bytes,
        trusted_guard_rejected=bool(guard["reasons"]))
    group = catalog.setdefault(fmt, {})
    require(cell.leaf not in group, "duplicate federated wire")
    group[cell.leaf] = dict(record, admitted=receipt.fp64_row_collapse_guard_passed, federated=dict(
        collected=asdict(cell), verified=asdict(receipt)))


def rebind_mode_a_catalog(candidate, trusted, selected, *, seal: TrustedPoolSealContract, pool_id, manifest_sha256,
                          verifier_key=None):
    """Check the actual scored row and cache pins before the export reads the new catalog."""
    from .dag_federated_protocol import ServerVerifiedReceipt, shipcard_eligible

    seal.verify_release_input(pool_id, manifest_sha256)
    routed = {leaf for group in candidate.values() for leaf, entry in group.items() if "federated" in entry}
    require(selected and routed <= selected.keys(), "incomplete Mode A assignment")
    require(all(not {"federated", "verified"} & entry.keys() for group in trusted.values() for entry in group.values()),
            "a trusted pool contains a volunteer record")
    for leaf, choice in selected.items():
        fmt = choice["format"]
        original, entry = candidate[fmt][leaf], trusted[fmt][leaf]
        _pqx_wire_key(leaf, fmt, entry)
        verify_b2_digest_pin(choice["b2_cache_sha256"], original["sha256"])
        candidate_wire, trusted_wire = original["sha256"], entry["sha256"]
        if leaf in routed:
            require("federated" in original, "missing candidate receipt")
            source = ServerVerifiedReceipt.parse(original["federated"]["verified"])
            result = ServerVerifiedReceipt.parse(choice["trusted_receipt"])
            candidate_wire = cache_wire_sha256(seal.candidate_pool_id, leaf, fmt, original)
            trusted_wire = cache_wire_sha256(pool_id, leaf, fmt, entry)
            require(verifier_key and source.authentic(verifier_key) and source.verification_mode == "CANDIDATE"
                    and source.fp64_row_collapse_guard_passed and source.leaf_id == leaf and source.rate_label == fmt
                    and source.wire_sha256 == candidate_wire
                    and (result.worker_claim_sha256 is None or result.worker_claim_sha256 == source.worker_claim_sha256)
                    and shipcard_eligible(result, verifier_key, manifest_sha256=source.manifest_sha256,
                        cell_id=source.cell_id, leaf_id=leaf, role=source.role, rate_label=fmt,
                        wire_sha256=trusted_wire), "wrong trusted leaf receipt")
        verify_b2_digest_pin(choice["candidate_wire_sha256"], candidate_wire)
        decision = resolve_mode_a_cell(candidate_wire, trusted_wire, **choice["verification"])
        require(decision.bound_wire_sha256 is not None and original.get("admitted", True) is True
                and entry.get("admitted") is True, f"{leaf}: unresolved or untrusted Mode A cell")
        row = choice["b2_row"]
        # The B2 row pins the whole cache file. The verifier signs its four raw planes.
        verify_b2_digest_pin(row["wire_sha256"], entry["sha256"])
        require(row["cache_key"] == entry["cache_key"] and row["cache_size"] == entry["size"],
                f"{leaf}: trusted B2 cache pin differs")
    return trusted


def stage1_wire_catalog(spec, base, plan, *, diags=None):
    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment", "fit_trace", "gate_trace", "hout_diags"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    require(routed_hessian_policy(spec) == routed_hessian_policy(shard["inputs"]),
            "wire producer and B2 differ on the routed Hessian policy")
    if plan["stacks"]:
        for key in ("route_capture", "routing_traces"):
            require(spec[key]["sha256"] == shard["inputs"][key]["sha256"], f"wire producer and B2 differ on {key}")
    require(plan.get("lane") == "pqx", "Stage 1 requires a PQX plan")
    policy = _pqx_wire_policy(plan)
    pools = _pqx_wire_pools(spec, base, shard, root)
    pool = PqxReader(pools)
    require(not shard["catalog"].keys() & NATIVE_LEAF_FORMATS.keys(), "a native PQX leaf has no producer record")

    def find(cell):
        name, fmt, record = cell
        key = _pqx_wire_key(name, fmt, record, **policy)
        pin_record = pool.get(key, size=record.get("size"), sha256=record.get("sha256"))
        if pin_record is None:
            raise FileNotFoundError(key.path)
        if "federated" in record:
            verified = record["federated"]["verified"]
            require(verified["leaf_id"] == name and verified["rate_label"] == fmt
                    and verified["fp64_row_collapse_guard_passed"] is record["admitted"],
                    "different verified catalog cell")
        return pin_record["size"]
    cells = ((name, fmt, record) for fmt, group in shard["catalog"].items() for name, record in group.items())
    # The shared I/O pool reads a window of entries. Every key and pin check still precedes the ordered join.
    for window in batched(cells, ENGINE.width):
        checks = []
        try:
            for cell in window:
                checks.append(submit_tracked(ENGINE, find, cell))
            for (_, _, record), check in zip(window, checks, strict=True):
                record["size"] = check.result()
        finally:  # After an error no check may still read the pool.
            wait([check for check in checks if not check.cancel()])
    return pools, shard["catalog"]


STAGE1_TILE_ELEMENTS = 1 << 24


def rank_local_activation(spec):
    operator = resolve_activation_contract(spec.family, spec.activation_contract)
    return ACTIVATION_OPERATORS[operator]["scale_scope"] == "per_row_rank_local_k"



#: Wire bytes read and hashed ahead of the serial GPU decode. A larger wire is read only when the
#: decode asks for it, inside the per-role staging that ``stage1_space`` charges.
STAGE1_WIRE_READ_AHEAD = 256 << 20


def render_groups(catalog, formats, name, root):
    """Formats that read the same ordered files can share one native projection."""
    groups = defaultdict(list)
    for fmt in formats:
        if pqx_format(fmt) and not trellis_lane(fmt):  # A native PQX leaf renders alone, with no producer file.
            groups[fmt, "native"].append((fmt, []))
            continue
        if trellis_lane(base := base_format(fmt)):  # A Stage 1b fold alias decodes with its encoder wire.
            record = catalog[base][name]
            groups[base, _pqx_wire_key(name, base, record)].append((fmt, [record]))
            continue
        raise ValueError(f"unsupported PQX format {fmt!r}")
    return groups.values()


def _pqx_wire_policy(plan):
    policy = dict(compat_profile=plan.get("compat_profile", COMPAT_STRICT), must_understand=plan.get("must_understand", ()))
    resolve_cohort_capabilities(**policy)
    return policy


def _pqx_wire_key(name, fmt, record, *, compat_profile=None, must_understand=()):
    key = CacheKey(**record["cache_key"])
    require(key.unit == name and record.get("file", key.path) == key.path, f"{name}/{fmt}: different PQX cache key or file")
    if is_urtq_format_name(fmt):
        require(key.quant_format == URTQ_FORMAT and format_urtq_name(key.rate) == fmt, f"{name}/{fmt}: different URTQ1 key")
        desc = None
    else:
        desc = descriptor_for_format(fmt, key.descriptor, compat_profile=compat_profile, must_understand=must_understand)
    for fields in (record, record.get("descriptor", {})) if desc is not None else ():
        require(isinstance(fields, Mapping), f"{name}: invalid PQX descriptor")
        desc.check_fields(fields)
        require(fields.get("suffix", desc.suffix) == desc.suffix, f"{name}: different PQX suffix")
    if "size" in record:
        require(type(record["size"]) is int and record["size"] > 0, f"{name}: invalid PQX file size")
    if "sha256" in record:
        require(is_sha256hex(record["sha256"]), f"{name}: invalid PQX sha256 pin")
    return key


def pqx_wires(weights, formats, root, catalog, *, backend=None, header_only=False, plan=None, fold=None):
    """Read and render each trellis cell. A Stage 1b alias (``pact_stage1b.fold_alias``) renders the entry that
    ``fold`` publishes from the encoder render, or nothing when that fold does not exist.

    Each URTQ1 cell carries the ``guard`` verdict of its render (``urtq_encode_fast.guard_render``), also ``header_only``."""
    policy = _pqx_wire_policy(plan) if plan is not None else {}
    pool = PqxReader(root)
    renders, cells = {}, defaultdict(dict)
    require(fold is not None or not any(map(is_fold, formats)), "a fold alias needs a Stage 1b folder")
    formats = sorted(formats, key=is_fold)  # Each encoder render precedes its fold.

    def read(pair):
        name, alias = pair
        fmt = base_format(alias)
        record = catalog[fmt][name]
        key = _pqx_wire_key(name, fmt, record, **policy)
        desc = None if key.quant_format == URTQ_FORMAT else key.descriptor
        if not header_only and backend is not None and desc is not None:
            validate_pqx_decoder(backend, desc)
        shape = list(weights[name].shape)
        layout = (urtq_linear_bytes(*reversed(shape), key.rate) if desc is None
                  else trellis_linear_bytes(*reversed(shape), desc.tile_words))
        require(record.get("shape", shape) == shape and record.get("in_pad", layout.in_pad) == layout.in_pad
                and record.get("out_pad", layout.out_pad) == layout.out_pad, f"{name}: different PQX source shape")
        fields = dict(size=record.get("size"), shape=shape, sha256=record.get("sha256"))
        pinned = header_only and desc is not None  # The guard of an URTQ1 cell needs its planes.
        entry = pool.get(key, **fields) if pinned else pool.read_tensors(key, **fields)
        if entry is None:
            raise FileNotFoundError(key.path)
        pin, tensors = (entry, None) if pinned else entry[:2]
        cell = dict(shape=shape, cache_key=asdict(key), cache_path=key.path, cache_size=pin["size"],
                    wire_sha256=record.get("sha256"))
        return name, alias, cell, tensors, key, desc

    def render(name, fmt, key, tensors, desc, cell):
        if desc is None:
            from .urtq_encode_fast import guard_render

            w_hat = render_urtq(weights[name], fmt, qname=name, levers=dict(urtq_tensors=tensors))
            cell["guard"] = guard_render(weights[name], w_hat, key.rate).record()
            return w_hat
        return render_exl3(weights[name], fmt, qname=name, levers=dict(
            exl3_tensors=tensors, exl3_backend=backend, exl3_version=key.encoder_version, exl3_descriptor=desc))

    pairs = ((n, f) for n in weights for f in formats)
    with closing(_prefetch_chunks(pairs, read, "cpu")) as entries:
        for name, alias, cell, tensors, key, desc in entries:
            fmt = base_format(alias)
            if header_only:
                if desc is None:
                    render(name, fmt, key, tensors, desc, cell)
                cells[name][alias] = cell
            elif alias == fmt:
                cells[name][fmt], renders[name, fmt] = cell, render(name, fmt, key, tensors, desc, cell)
            elif folded := fold(name, fmt, weights[name], key, tensors, renders[name, fmt]):
                fold_key, fold_tensors = folded
                record = fold.records[name, fmt]["fold"]
                cells[name][alias] = dict(cell, cache_key=record["cache_key"], cache_path=fold_key.path,
                                          cache_size=record["size"], wire_sha256=record["sha256"])
                renders[name, alias] = render(name, fmt, fold_key, fold_tensors, desc, cells[name][alias])
            del tensors
    return renders, cells


def native_cell(weight):
    return dict(shape=list(weight.shape), render="stock_quantizer")


def native_renders(weights, formats):
    """PQX native leaves (``BF16``, ``FP8_E4M3``, ``FP8_E4M3_BLOCK``)
    render through the exact Stage-3 wire encoder in the source dtype.

    No producer wire exists for them in Stage 1; Stage 3 emits the same wire-exact bytes."""
    from .pqx_native_encode import render_native_pqx_weight

    renders, cells = {}, defaultdict(dict)
    for name, weight in weights.items():
        for fmt in formats:
            renders[name, fmt] = render_native_pqx_weight(fmt, weight)
            cells[name][fmt] = native_cell(weight)
    return renders, cells


HEALTH_TILE_ELEMENTS = 1 << 20
MAX_ROW_H_ENERGY_RATIO = 10.0
MAX_ROW_PQX_ENERGY_RATIO = 20.0


def health_tile_rows(rows, cols, weighted):
    # Reuse the native quantizer's three FP32 buffers for the unweighted check.
    return max(1, min(rows if weighted else rows // 4, HEALTH_TILE_ELEMENTS // cols))


def _wire_health(name, fmt, weight, render, hessian=None, *, pqx=False):
    """Return a diagnostic for a damaged render. Check joint null rows in Euclidean space."""
    import torch

    rows, cols = weight.shape
    if hessian is not None:
        require(hessian.shape == (cols, cols), f"{name}: wrong Stage 0 Hessian shape")
        hessian = hessian.to(device=weight.device, dtype=torch.float32)
        # Reduce first so validation needs no Gram-sized temporary.
        require(torch.stack(torch.aminmax(hessian)).isfinite().all(), f"{name}: non-finite Stage 0 Hessian")

    def metrics(w, r, hw, hr):
        dot = lambda a, b: (a * b).sum(1)
        return torch.stack((dot(w, hw), dot(r, hr), dot(r - w, hr - hw), dot(r, hw)))

    def tile(w, r):
        w, r = w.float(), r.float()
        plain = metrics(w, r, w, r)
        if hessian is None:
            return plain
        hw, hr = (torch.cat((w, r)) @ hessian).chunk(2)
        return torch.cat((plain, metrics(w, r, hw, hr)))

    step = health_tile_rows(rows, cols, hessian is not None)
    values = torch.cat([tile(w, r) for w, r in zip(weight.detach().split(step), render.detach().split(step), strict=True)], 1)
    finite = values.isfinite().all(0)
    values.nan_to_num_(0, 0, 0)
    ref, actual, err, cross = values[:4]
    mean = ref.mean()
    tol = mean * 1e-16
    dead = ref <= tol
    collapsed = actual <= torch.maximum(tol, ref * 1e-16)
    leak = dead & ~collapsed
    distortion = (((cross < 0) & (err > mean)) | (err > MAX_ROW_PQX_ENERGY_RATIO * mean)
                  if pqx else (cross < 0) | (err > 4 * ref))
    bad = ~dead & (collapsed | distortion)
    weighted = torch.zeros_like(finite)
    if hessian is not None:
        # A live row can have negative FP32 energy in a rank-one Gram.
        h_ref, h_actual, h_err, _ = values[4:]
        h_mean = h_ref.clamp_min(0).mean()
        htol = h_mean * 1e-16
        weighted = ~dead & (h_mean > 0) & ((h_ref > htol) | (h_actual > htol))
        bad = torch.where(weighted, h_err > MAX_ROW_H_ENERGY_RATIO * h_mean, bad)
    bad |= ~finite | leak
    if count := int(bad.sum()):
        if hessian is not None:
            ref, actual, err, cross = torch.where(weighted, values[4:], values[:4])
            tol = torch.where(weighted, htol, tol)
        defined = finite & (ref > tol)
        live = defined & (actual > tol)
        rel = (err.clamp_min(0) / torch.where(defined, ref, 1)).sqrt()
        severity = rel.masked_fill(~defined, torch.finfo(rel.dtype).max).masked_fill(~finite, torch.inf)
        worst = severity.masked_fill(~bad, -1).argmax().item()
        mode = "H-weighted" if weighted[worst] else "unweighted"
        reason = ("non-finite" if not finite[worst] else "dead-row leak" if leak[worst] else
                  "row collapse" if collapsed[worst] else "sign-flip" if cross[worst] < 0 else
                  "rel_l2 blowup" if defined[worst] and rel[worst] > 2 else "row energy blowup")
        cosine = (f"{float(cross[worst] / ref[worst].sqrt() / actual[worst].sqrt()):.7g}"
                  if live[worst] else "undefined")
        relative = f"{float(rel[worst]):.7g}" if defined[worst] else "undefined"
        return (f"{name}/{fmt} {mode} wire health: row={worst} {reason}, cos={cosine}, "
                f"rel_l2={relative}, unhealthy={count}/{rows}")


def _check_renders(weights, renders, hessians, *, gram_keys=None, cells=None, pqx=False):
    """Check all physical renders of a wave with one device Gram at a time."""
    groups, owners = defaultdict(dict), {}
    for (name, fmt), render in renders.items():
        key = owners.setdefault(gram_keys.get(name), name) if gram_keys is not None else name
        groups[key].setdefault((name, id(render)), []).append(fmt)

    def check(owner, hessian):
        if hessian is not None:
            hessian = hessian.to(weights[owner].device)
        for (name, _), aliases in groups[owner].items():
            fmt = aliases[0]
            msg = _wire_health(name, fmt, weights[name], renders[name, fmt], hessian, pqx=pqx)
            if msg:
                if cells is None:
                    raise ValueError(msg)
                for alias in aliases:
                    cells[name][alias]["wire_health"] = msg

    if callable(hessians):
        with closing(_prefetch_chunks(groups, hessians, "cpu")) as entries:
            for name, hessian in zip(groups, entries, strict=True):
                check(name, hessian)
                del hessian
    else:
        for name in groups:
            check(name, (hessians or {}).get(name))


def scored_wires(weights, formats, root, catalog, source_keys, identities, role_views=None, *, exl3_backend=None,
                 fold=None, hessians=None, check_health=True):
    """Render each PQX candidate from the verified pool or its native source."""
    require(all(pqx_format(base_format(f)) for f in formats), "Stage 1 requires PQX formats")
    trellis = [f for f in formats if trellis_lane(base_format(f))]
    renders, cells = (pqx_wires(weights, trellis, root, catalog, backend=exl3_backend, fold=fold)
                      if trellis else ({}, {}))
    native, native_cells = native_renders(weights, [f for f in formats if not trellis_lane(base_format(f))])
    merged = defaultdict(dict)
    for source in (cells, native_cells):
        for name, row in source.items():
            merged[name] |= row
    renders.update(native)
    if check_health:
        _check_renders(weights, renders, hessians, cells=merged, pqx=True)
    return renders, merged
