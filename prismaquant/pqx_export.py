"""Export one solved PQX arm as a release: ``pact_campaign export-arm`` with ``lane: "pqx"``.

The spec pins ``tiered_frontier.json``. From there each input has a digest: the plan and the B2 costs in ``prices.json``, the assignment, and the
evidence of the pool. The exporter reads the pool records again and takes only the files that the solver priced. It never loads a pool tensor:
``compile_pqx_release`` hashes a pool file against its marker and then copies the selected byte ranges into the shard. Fixed tensors are
copied, renamed or widened as the ``artifact`` block of the plan says, and each file-backed table goes to its own file. ``source_sha256`` pins
the digest of each source shard. Each shard is hashed, and then pins the tensors that come from it. The last step computes the stored and
resident bytes from the tensor records of the written files. Both must equal the solved arm."""
from collections import Counter, defaultdict
from functools import partial
from math import inf
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock

from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256
from .io_engine import ordered_process_map, ordered_thread_map
from .model_profiles import detect_profile
from .pact_campaign_io import pin, read_pin, require, write
from .pqx_b2_pool import PLANES, pool_file_header, read_pool
from .pqx_compile import (PqxLeaf, Plane, _shard_digests, build_physical_owner_map, compile_pqx_release, read_checkpoint_headers, source_assets,
                          source_planes)
from .pqx_pool import _hash_span
from .pqx_spec import TORCH_TO_WIRE_DTYPE, resolve_moe_expert_role, unit_allows_half_bits
from .pqx_topology import TOPOLOGIES
from .safetensors_header import _read_shard_header
from .source_read_plan import weight_block_size
from .urtq_spec import check_urtq_tensors, leaf_descriptor, moe_plan_table_bytes, parse_urtq_format_name

SCHEMA = "prismaquant.pqx_export.v1"
_FIELDS = {"lane", "solved", "arm", "pool", "control", "model", "source_sha256", "shard_size_mb", "workers"}
_TORCH_NAME = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
_LAYER = re.compile(r"layers\.(\d+)\.")


def pool_file_planes(item):
    """``{tensor name: Plane}`` of the named tensors of one pool file, from its header."""
    path, names = item
    header, start = pool_file_header(path)
    require(names <= header.keys(), f"{path}: the pool file lacks {sorted(names - header.keys())[:1]}")
    return {n: Plane(header[n]["dtype"], tuple(header[n]["shape"]), path, *(start + b for b in header[n]["data_offsets"])) for n in sorted(names)}


def pool_tensor_digests(path, tensors_sha256, names):
    """``{tensor name: SHA-256}`` of the named tensors of a pool file, after one pass over all its bytes gives the digest of its marker.

    That digest covers the name, the type, the shape and the bytes of each tensor, in name order."""
    header, start = pool_file_header(path)
    whole, out = IncrementalSha256(), {}
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for name in sorted(header):
            row, one = header[name], IncrementalSha256() if name in names else None
            whole.update(f"{name}|{_TORCH_NAME[row['dtype']]}|{tuple(row['shape'])}|".encode())
            _hash_span(fd, *(start + b for b in row["data_offsets"]), whole, path, one)
            if one is not None:
                out[name] = one.hexdigest()
    finally:
        os.close(fd)
    require(whole.hexdigest() == tensors_sha256 and out.keys() == names, f"{path}: the bytes differ from the digest of the marker")
    return out


def widen_plane(weight, scale, block, path, *, rows=4096):
    """Decode a scaled E4M3 matrix to BF16 in ``path``, a bounded number of rows at a time. The result is exact, or it is refused.

    A finite E4M3 value has 4 significant bits and a size from 2^-9 to 448. With a scale from 2^-117 to 2^118 the product is a normal BF16 number."""
    import torch
    from .fp8_block_decode import dequant_fp8_block_weight

    (n, k), (down, across) = weight.shape, block
    require((weight.dtype, scale.dtype) == ("F8_E4M3", "F8_E8M0") and tuple(scale.shape) == (-(-n // down), -(-k // across)), f"{path}: unsupported scaled source")
    grid, rows = scale.shape[1], rows // down * down
    with open(weight.path, "rb") as values, open(scale.path, "rb") as scales, open(path, "xb") as output:
        values.seek(weight.begin), scales.seek(scale.begin)
        for lo in range(0, n, rows):
            m = min(rows, n - lo)
            w, s = (torch.frombuffer(bytearray(f.read(a * b)), dtype=torch.uint8).view(a, b) for f, a, b in ((values, m, k), (scales, -(-m // down), grid)))
            require(bool(((w & 127) != 127).all() and (s >= 10).all() and (s <= 245).all()), f"{path}: a value cannot be widened exactly")
            output.write(dequant_fp8_block_weight(w.view(torch.float8_e4m3fn), s, block).view(torch.uint8).numpy())
    return Plane("BF16", weight.shape, str(path), 0, 2 * n * k)


def _file_bytes(release):
    """``{tensor: stored bytes}`` of every tensor file of a release, the tables in folders included."""
    spans = {}
    for path in sorted(Path(release).rglob("*.safetensors")):
        header, _, _ = _read_shard_header(str(path))
        header.pop("__metadata__", None)
        require(spans.keys().isdisjoint(header), f"{path.name}: a tensor is in two files")
        spans |= {k: h["data_offsets"][1] - h["data_offsets"][0] for k, h in header.items()}
    return spans


def release_bytes(release, plan, memory_split, runtime=None):
    """``(stored payload bytes, resident bytes of each rank)`` of a written release for the topology of its plan.

    Every number comes from the tensor records of the files. The plan gives only the placement. ``memory_split`` ends the names of the
    fixed tensors that split over the tensor ranks. The pinned runtime holds each plane of a routed expert in a slab slot."""
    ranks, degree = TOPOLOGIES[plan["release_topology"]]
    spans, resident, experts = _file_bytes(release), [0] * ranks, defaultdict(Counter)
    slot, table = (lambda n: n), moe_plan_table_bytes
    if runtime:
        from . import pqx_runtime

        slot, table = pqx_runtime.contract().aligned_slab_slot, pqx_runtime.moe_table_bytes
    stored, stacks = sum(spans.values()), defaultdict(set)
    for name, unit in plan["units"].items():
        trellis, su, sv = (spans.pop(f"{name}.{p}") for p in ("ext.trellis", "su", "sv"))
        del spans[f"{name}.urtq1"]
        axis, role = unit.get("tp_axis"), resolve_moe_expert_role(name) if unit["structure"] == "routed_moe" else None
        parts = [trellis // (degree if axis else 1), su // (degree if axis == "row" else 1), sv // (degree if axis == "column" else 1)]
        held = sum(map(slot, parts)) if role else sum(parts)
        for r in [unit["rank"]] if "rank" in unit else range(ranks):
            resident[r] += held
            if role:
                stacks[role[0]].add(role[1])
                experts[role[0]][r] += role[2] == "down"
    for stack, counts in experts.items():
        for r, n in counts.items():
            resident[r] += table(n, 3, len(stacks[stack]))
    tables = {k for t in plan["tables"] for k in (t["tensor"], t["tensor"].removesuffix("weight") + "scale")}
    stages = plan.get("partition", {}).get("stages")
    for name, size in spans.items():
        if name not in tables:
            layer = _LAYER.match(name)
            owner = range(ranks) if stages is None else [next(i for i, s in enumerate(stages) if (int(layer[1]) in s["layers"] if layer else name in s["fixed"]))]
            for r in owner:
                resident[r] += size // (degree if name.endswith(memory_split) else 1)
    return stored, resident


def _deep(base, change):
    return base | {k: _deep(base.get(k, {}), v) if isinstance(v, dict) else v for k, v in change.items()}


def export_pqx_arm(spec, base, output):
    """Write ``output/release`` and the record ``output/export.json``."""
    require(spec.keys() <= _FIELDS and {"solved", "arm", "pool", "source_sha256"} <= spec.keys(), f"PQX export fields {sorted(spec)}")
    summary, root, workers = read_pin(base, spec["solved"]), pin(base, spec["solved"]).path.parent, spec.get("workers")
    arm = summary["arms"].get(spec["arm"], {})
    require("points" in arm, f"arm {spec['arm']} has no solution: {arm.get('status', 'unknown arm')}")
    require(arm["use"] == "release" or spec.get("control") is True, f"arm {spec['arm']} is a control; an export of it must say control: true")
    (point,) = arm["points"].values()
    assignment, plan = read_pin(root, point["assignment"]), read_pin(root, summary["prices"])["inputs"]
    (costs,) = (read_pin(root, ref) for ref in plan["sensitivity"])
    source, pool = Path(spec.get("model", plan["model"])), base / spec["pool"]
    config = read_pin(source, dict(path="config.json", sha256=plan["config_sha256"]))
    read_pin(source, dict(path="model.safetensors.index.json", sha256=plan["index_sha256"]))
    profile = detect_profile(str(source), config=config)
    release = profile.release()
    headers, _, starts, sizes = read_checkpoint_headers(source)
    held = source_planes(source, headers, starts)
    owners = build_physical_owner_map(plan, headers, strip_suffixes=profile.structure_spec().text_only_strip_suffixes)
    cells = read_pool(pool, plan, costs["evidence"], workers)
    require(assignment.keys() == plan["units"].keys(), "the assignment and the plan have different units")

    # The selected cell of each unit, by pool file: the file that the solver priced, with the shapes and the bytes of the format.
    wanted, chosen, digests = defaultdict(set), {}, {}
    for unit, fmt in assignment.items():
        row, name, digest = cells.get((unit, fmt), ({}, None, None))
        require(row.get("admitted") is True, f"{unit}|{fmt}: the pool does not admit the selected cell")
        require(costs["per_unit"][unit][fmt]["render"] == dict(file=name, tensors_sha256=digest), f"{unit}|{fmt}: the pool holds other bytes than those that were priced")
        path = str(pool / name)
        digests[path], chosen[unit] = digest, (row, path, {p: f"{row['leaf']}|{fmt}.{p}" for p in PLANES})
        wanted[path].update(chosen[unit][2].values())
    planes = dict(zip(wanted, ordered_process_map(pool_file_planes, wanted.items(), workers), strict=True))
    leaves, atoms, key_of, file_of = {}, defaultdict(list), {}, {}
    for unit, (row, path, names) in chosen.items():
        rate, leaf = parse_urtq_format_name(assignment[unit]), owners["recipe_to_leaf"][unit]
        entry, own = owners["expected_leaves"][leaf], {p: planes[path][n] for p, n in names.items()}
        check_urtq_tensors({p: dict(dtype=x.dtype, shape=list(x.shape)) for p, x in own.items()}, rate, row["scale_dtype"], [entry["out_f"], entry["in_f"]])
        require(type(rate) is int or unit_allows_half_bits(entry, leaf, native=True), f"{leaf}: fractional URTQ1 rate disabled")
        leaves[leaf] = PqxLeaf(leaf_descriptor(rate, row["scale_dtype"]), own, dict.fromkeys(own), entry["in_f"] * entry["out_f"])
        for p, n in names.items():
            key_of[path, n], file_of[f"{leaf}.{p}"] = f"{leaf}.{p}", path
            atoms[leaf, path].append(f"{leaf}.{p}")

    fixed_of = {name: entry["source"] for name, entry in owners["fixed_tensors"].items()}
    shard_of, sums = {k: name for name, shard in headers.items() for k in shard["tensors"]}, read_pin(base, spec["source_sha256"])
    require(sums.keys() == headers.keys(), "source_sha256 needs the digest of each source shard")
    locks, checked = {name: Lock() for name in headers}, {}

    def source_digests(name):
        """The digests of the plain tensors of one source shard, after its bytes match its pin. The shard is hashed once."""
        with locks[name]:
            if name not in checked:
                keys = {k for k in fixed_of.values() if shard_of[k] == name}
                checked[name] = _shard_digests(source / name, sizes[name], starts[name], headers[name], sums[name], keys)
            return checked[name]

    def authenticate(keys):
        plain = {k: source_digests(shard_of[fixed_of[k]])[fixed_of[k]] for k in keys if k in fixed_of}
        for path in dict.fromkeys(file_of[k] for k in keys if k in file_of):
            plain |= {key_of[path, n]: sha for n, sha in pool_tensor_digests(path, digests[path], wanted[path]).items()}
        return plain

    require(all(t["kind"] == "raw" for t in plan["tables"]), "only raw tables have an exporter")
    files, fixed, wide = defaultdict(dict), {}, {}
    for name, entry in owners["fixed_tensors"].items():
        table = next((re.sub(pattern, file, name) for pattern, file in release.table_files if re.fullmatch(pattern, name)), None)
        if "scale" in entry:
            wide[name] = held[entry["source"]], held[entry["scale"]]
        else:
            (fixed if table is None else files[table])[name] = held[entry["source"]]
    block = weight_block_size(config, str(source)) if wide else None

    # One section for each layer, so a stage reads few shards. The input embedding has a shard of its own, which can be on local storage.
    embedding, sections = profile.embedding_name() + ".", defaultdict(lambda: defaultdict(list))

    def section(key):
        layer = _LAYER.match(key)
        return int(layer[1]) + 1 if layer else 0 if key.startswith(embedding) else inf

    for (leaf, path), keys in atoms.items():  # All leaves of one pool file go to one shard, so each file is hashed once.
        sections[section(leaf + ".")][0, path] += keys
    for name in [*fixed, *wide]:
        sections[section(name)][1, name.rpartition(".")[0]].append(name)
    with TemporaryDirectory(dir=output, prefix=".widened-") as tmp:
        def widen(item):
            i, (name, pair) = item
            for key in owners["fixed_tensors"][name].values():
                source_digests(shard_of[key])
            return name, widen_plane(*pair, block, Path(tmp, str(i)))

        late = [*fixed, *(k for table in files.values() for k in table)]
        fixed |= ordered_thread_map(widen, enumerate(sorted(wide.items())), workers)
        artifact, encoder = plan["artifact"], profile.structure_spec().prompt_encoder
        result = compile_pqx_release(
            output / "release", leaves, config=_deep(config, artifact["config"]), private=dict(
                assignment_sha256=point["assignment"]["sha256"], roster_sha256=plan["roster_sha256"], solved_sha256=spec["solved"]["sha256"],
                pool_manifest_sha256=costs["evidence"]["pool_manifest_sha256"], capture=list(costs["evidence"]["bound"].values()), paths=[str(source), str(pool)]),
            passthrough=fixed, files=files, tokens=[artifact["moe_boundary"]], authenticate=authenticate, late=late,
            assets=source_assets(source) | {name: source / name for name in getattr(encoder, "identity_paths", ()) if (source / name).exists()},
            sections=[[keys for _, keys in sorted(parts.items())] for _, parts in sorted(sections.items())], shard_size_mb=spec.get("shard_size_mb", 4096), workers=workers)
    runtime = summary["inputs"].get("runtime")
    stored, resident = release_bytes(output / "release", plan, tuple(release.fixed_split), runtime)
    delta = [stored - arm["wire_bytes"], *(a - b for a, b in zip(resident, arm["resident_by_rank"], strict=True))]
    require(not any(delta), f"the release differs from the solved arm by {delta} stored and resident bytes")
    tiers = {t["tensor"]: t["tier"].removeprefix("local_") for t in plan["tables"]}
    return write(output, "export.json", codec.encoded(dict(
        schema=SCHEMA, arm=spec["arm"], use=arm["use"], topology=plan["release_topology"], runtime=runtime, inputs={k: v for k, v in spec.items() if k != "workers"},
        source_sha256=spec["source_sha256"]["sha256"], assignment_sha256=point["assignment"]["sha256"], bpp=arm["bpp"], routed_mean_bpw=arm["routed_mean_bpw"], must_understand=result["summary"]["must_understand"],
        stored_bytes=stored, resident_by_rank=resident, delta_bytes=delta, required_mem_available_bytes=arm["required_mem_available_bytes"], files=result["files"], tables=tiers,
        serve=dict(env=dict(PQX_RELEASE_SHA256=result["sha256sums_sha256"], PQX_EMBED_MODE=tiers.get(embedding + "weight", "resident"),
                            PQX_ENGRAM_MODE=next((t for k, t in tiers.items() if not k.startswith(embedding)), "nvme")), args=["--load-format", "pqx", "--language-model-only"]))))
