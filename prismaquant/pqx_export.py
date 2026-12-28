"""Export one solved PQX arm as a release: ``pact_campaign export-arm`` with ``lane: "pqx"``.

The spec pins ``tiered_frontier.json`` and repeats the digest that a person approved (``approved_solve_sha256``). The exporter then derives the arm again from the
priced schedule (``pqx_tiered_solve.verify_arm``), so the summary cannot say another assignment or another use. From there each input has a digest: the plan and the B2 costs in ``prices.json``, the
evidence of the pool, the decision record, and the map ``source_sha256`` with the digest of each source shard and of each copied file. The exporter reads the pool records again and takes only the files that the solver priced. It never loads a pool tensor:
``compile_pqx_release`` hashes a pool file against its marker and then copies the selected byte ranges into the shard. Fixed tensors are
copied, renamed or widened as the ``artifact`` block of the plan says, and each file-backed table goes to its own file. Each source shard is hashed, and then pins the tensors that
come from it. A widened tensor is pinned by the digest of the BF16 bytes that were made from the checked source bytes. The last step computes the stored and
resident bytes from the tensor records of the written files. Both must equal the solved arm, priced with the pinned runtime."""
from collections import Counter, defaultdict
from functools import partial
from math import inf
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock

from . import pqx_runtime
from .dag_federated_contracts import TrustedPoolSealContract
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .io_engine import ordered_process_map, ordered_thread_map
from .model_profiles import detect_profile
from .pact_campaign_io import pin, read_pin, require, write
from .prompt_encoder import read_inert_source_py
from .pqx_b2_pool import PLANES, pool_file_header, pool_tensor_digests, read_decision, read_pool
from .pqx_dsv41_mode_a import verify_mode_a_pool
from .pqx_release_compiler import (PqxLeaf, Plane, _read_regular, _regular_handle, _shard_digests, build_physical_owner_map, compile_pqx_release, read_checkpoint_headers,
                          source_assets, source_planes)
from .pqx_schedule import PQX_RUNTIME
from .pqx_spec import pqx_owner_ranks, resolve_moe_expert_role, unit_allows_half_bits
from .pqx_tiered_solve import verify_arm
from .pqx_topology import TOPOLOGIES
from .safetensors_header import _read_shard_header
from .source_read_plan import weight_block_size
from .urtq_names import allows_v11
from .urtq_spec import check_urtq_tensors, leaf_descriptor, moe_plan_table_bytes, parse_urtq_format_name

SCHEMA = "prismaquant.pqx_export.v2"
_NEEDED = {"solved", "approved_solve_sha256", "arm", "pool", "source_sha256"}
_FIELDS = {"lane", "control", "experiment", "model", "shard_size_mb", "workers", "mode_a", "verifier_public_key", *_NEEDED}
#: The values of ``PQX_EMBED_MODE`` and ``PQX_ENGRAM_MODE`` in the runtime, by the tier of a table in the plan. The runtime reads Engram rows from files only.
EMBED_MODES = {"resident": "resident", "host_pinned": "host_ram", "local_nvme": "nvme", "remote_rdma": "rdma"}
ENGRAM_MODES = {"local_nvme": "nvme", "remote_rdma": "rdma"}
_LAYER = re.compile(r"layers\.(\d+)\.")


def pool_file_planes(item):
    """``{tensor name: Plane}`` of the named tensors of one pool file, from its header."""
    path, names = item
    header, start = pool_file_header(path)
    require(names <= header.keys(), f"{path}: the pool file lacks {sorted(names - header.keys())[:1]}")
    return {n: Plane(header[n]["dtype"], tuple(header[n]["shape"]), path, *(start + b for b in header[n]["data_offsets"])) for n in sorted(names)}


def widen_plane(weight, scale, block, path, pins, *, rows=4096):
    """``(Plane, SHA-256)`` of a scaled E4M3 matrix, decoded to BF16 in ``path`` a bounded number of rows at a time. The result is exact, or it is refused.

    ``pins`` has the digests of the two source planes. They cover the bytes that this decoder used, so a file that changed after its shard was checked is refused.
    A finite E4M3 value has 4 significant bits and a size from 2^-9 to 448. With a scale from 2^-117 to 2^118 the product is a normal BF16 number."""
    import torch
    from .fp8_block_decode import dequant_fp8_block_weight

    (n, k), (down, across) = weight.shape, block
    require((weight.dtype, scale.dtype) == ("F8_E4M3", "F8_E8M0") and tuple(scale.shape) == (-(-n // down), -(-k // across)), f"{path}: unsupported scaled source")
    grid, rows, used, made = scale.shape[1], rows // down * down, (IncrementalSha256(), IncrementalSha256()), IncrementalSha256()
    with _regular_handle(weight.path) as values, _regular_handle(scale.path) as scales, open(path, "xb") as output:
        values.seek(weight.begin), scales.seek(scale.begin)
        for lo in range(0, n, rows):
            m = min(rows, n - lo)
            blocks = [bytearray(f.read(a * b)) for f, a, b in ((values, m, k), (scales, -(-m // down), grid))]
            for digest, raw in zip(used, blocks):
                digest.update(raw)
            w, s = (torch.frombuffer(raw, dtype=torch.uint8).view(-1, width) for raw, width in zip(blocks, (k, grid)))
            require(bool(((w & 127) != 127).all() and (s >= 10).all() and (s <= 245).all()), f"{path}: a value cannot be widened exactly")
            wide = dequant_fp8_block_weight(w.view(torch.float8_e4m3fn), s, block).contiguous().view(torch.uint8).numpy()
            made.update(wide)
            output.write(wide)
    require(tuple(digest.hexdigest() for digest in used) == tuple(pins), f"{weight.path}: the bytes that were widened differ from the checked source")
    return Plane("BF16", weight.shape, str(path), 0, 2 * n * k), made.hexdigest()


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
    fixed tensors that split over the tensor ranks. The pinned runtime holds each plane of a routed expert in a slab slot. A table is on its
    owner ranks when its tier is ``resident``, and on no rank in any other tier."""
    ranks, degree = TOPOLOGIES[plan["release_topology"]]
    spans, resident, experts = _file_bytes(release), [0] * ranks, defaultdict(Counter)
    slot, table = (lambda n: n), moe_plan_table_bytes
    if runtime:
        rc = pqx_runtime.contract_v2() if allows_v11(plan) else pqx_runtime.contract()
        slot, table = rc.aligned_slab_slot, rc.urtq1_moe_table_bytes
    stored, stacks = sum(spans.values()), defaultdict(set)
    for name, unit in plan["units"].items():
        trellis, su, sv = (spans.pop(f"{name}.{p}") for p in ("ext.trellis", "su", "sv"))
        del spans[f"{name}.urtq1"]
        axis, role = unit.get("tp_axis", "replicated"), resolve_moe_expert_role(name) if unit["structure"] == "routed_moe" else None
        parts = [trellis // (1 if axis == "replicated" else degree), su // (degree if axis == "row" else 1), sv // (degree if axis == "column" else 1)]
        held = sum(map(slot, parts)) if role else sum(parts)
        for r in pqx_owner_ranks(unit, ranks, name) or range(ranks):
            resident[r] += held
            if role:
                stacks[role[0]].add(role[1])
                experts[role[0]][r] += role[2] == "down"
    for stack, counts in experts.items():
        for r, n in counts.items():
            resident[r] += table(n, 3 if plan.get("gated", True) else 2, len(stacks[stack]))
    tables = {k: t for t in plan["tables"] for k in (t["tensor"], t["tensor"].removesuffix("weight") + "scale")}
    stages = plan.get("partition", {}).get("stages")
    for name, size in spans.items():
        layer, split = _LAYER.match(name), degree if name.endswith(memory_split) else 1
        if name in tables:
            owner, split = pqx_owner_ranks(tables[name], ranks, name) if tables[name]["tier"] == "resident" else (), 1
        elif stages is None:
            owner = range(ranks)
        else:
            owner = [next(i for i, s in enumerate(stages) if (int(layer[1]) in s["layers"] if layer else name in s["fixed"]))]
        for r in owner:
            resident[r] += size // split
    return stored, resident


def _deep(base, change):
    return base | {k: _deep(base.get(k, {}), v) if isinstance(v, dict) else v for k, v in change.items()}


def serve_modes(tables, embedding):
    """The table settings of the runtime for the tiers of a plan. One setting serves all Engram tables, so they need one tier."""
    embed = {t["tier"] for t in tables if t["tensor"].startswith(embedding)} or {"resident"}
    engram = {t["tier"] for t in tables if not t["tensor"].startswith(embedding)}
    require(len(embed) == 1 and embed <= EMBED_MODES.keys() and len(engram) <= 1 and engram <= ENGRAM_MODES.keys(), f"the runtime has no table settings for embed {sorted(embed)}, Engram {sorted(engram)}")
    return dict(PQX_EMBED_MODE=EMBED_MODES[embed.pop()], **{"PQX_ENGRAM_MODE": ENGRAM_MODES[t] for t in engram})


def check_source_files(source, sums, shards, needed, profile_id=None):
    """``{name: path}`` of the files that a release copies beside the tensors. The approved map has a digest for these files and the shards, and for nothing else."""
    assets = source_assets(source) | {name: source / name for name in needed}
    require(sums.keys() == {*shards, *assets} and all(is_sha256hex(v) for v in sums.values()),
            f"source_sha256 needs the SHA-256 of each source shard and each copied file, and of nothing else: {sorted(sums.keys() ^ {*shards, *assets})[:3]}")
    for name, path in sorted(assets.items()):
        resolved = path.resolve()
        require(resolved == source.resolve() / name and resolved.is_relative_to(source.resolve()) and path.is_file(),
                f"{name}: a release needs this file of the source, not behind a link")
        if name.lower().endswith(".py"):
            require(name in needed, f"{name}: unapproved Python asset")
            try:
                read_inert_source_py(source, name, sums[name], **({"profile_id": profile_id} if profile_id else {}))
            except ValueError as exc:
                raise ValueError(f"{name}: the source file differs from its approved digest or import policy ({exc})") from exc
        else:
            require(bytes_sha256hex(_read_regular(path)) == sums[name], f"{name}: the source file differs from its approved digest")
    return assets


def _release_decisions(spec, manifest, pool, evidence, selection):
    require(not manifest.get("federated_candidate"), "cannot export a volunteer candidate pool")
    if "mode_a" not in manifest and "mode_a" not in spec:
        return {}
    require("mode_a" in manifest and "mode_a" in spec and is_sha256hex(spec.get("verifier_public_key")),
            "missing trusted Stage 8 manifest, seal or verifier key")
    seal = TrustedPoolSealContract(**spec["mode_a"])
    for root in (str(pool.resolve()), evidence["bound"]["pool"]):
        seal.verify_release_input(root, evidence["pool_manifest_sha256"])
    return verify_mode_a_pool(manifest, seal, bytes.fromhex(spec["verifier_public_key"]), selection=selection)


def export_pqx_arm(spec, base, output):
    """Write ``output/release`` and the record ``output/export.json``."""
    require(spec.keys() <= _FIELDS and _NEEDED <= spec.keys(), f"PQX export fields {sorted(spec.keys() ^ _NEEDED)}")
    require(spec["solved"]["sha256"] == spec["approved_solve_sha256"], "the solve is not the approved one")
    summary, root, workers = read_pin(base, spec["solved"]), pin(base, spec["solved"]).path.parent, spec.get("workers")
    require("points" in summary["arms"].get(spec["arm"], {}), f"arm {spec['arm']} has no solution: {summary['arms'].get(spec['arm'], {}).get('status', 'unknown arm')}")
    plan, inputs = read_pin(root, summary["prices"])["inputs"], summary["inputs"]
    v11 = allows_v11(plan)
    identity = pqx_runtime.identity_v2 if v11 else pqx_runtime.identity
    require(inputs.get("runtime") == PQX_RUNTIME and summary["runtime"] == identity(), "a release needs a solve that is priced with the pinned runtime")
    arm, assignment = verify_arm(summary, root, plan, spec["arm"])
    require(arm["use"] == "release" or spec.get(arm["use"]) is True, f"arm {spec['arm']} has the use {arm['use']}, so its export must say {arm['use']}: true")
    (point,), (costs,) = arm["points"].values(), (read_pin(root, ref) for ref in plan["sensitivity"])
    decision = {k: v for k, v in summary["decision"].items() if k != "byte_count"}
    require(decision["sha256"] == inputs["b2_pool"]["decision"]["sha256"] and read_decision(root, decision, plan, inputs["plan_inputs"]["sha256"]) == costs["evidence"],
            "the decision record does not approve these prices")
    require(spec["source_sha256"]["sha256"] == inputs["b2_pool"]["source_sha256"]["sha256"], "the approved solve is for another source_sha256")
    source, pool = Path(spec.get("model", plan["model"])), base / spec["pool"]
    config = read_pin(source, dict(path="config.json", sha256=plan["config_sha256"]))
    read_pin(source, dict(path="model.safetensors.index.json", sha256=plan["index_sha256"]))
    profile = detect_profile(str(source), config=config)
    release = profile.release()
    headers, _, starts, sizes = read_checkpoint_headers(source)
    held, sums, encoder = source_planes(source, headers, starts), read_pin(base, spec["source_sha256"]), profile.structure_spec().prompt_encoder
    assets = check_source_files(source, sums, headers, {"tokenizer.json", *getattr(encoder, "identity_paths", ())},
                                profile.name)
    embedding = profile.embedding_name() + "."
    modes = serve_modes(plan["tables"], embedding)
    owners = build_physical_owner_map(plan, headers, strip_suffixes=profile.structure_spec().text_only_strip_suffixes)
    cells = read_pool(pool, plan, costs["evidence"], workers)
    pool_digest = costs["evidence"]["pool_manifest_sha256"]
    manifest = read_pin(pool, dict(path="POOL_MANIFEST.json", sha256=pool_digest))
    stage8, build = {}, {}
    if "mode_a" in manifest or "mode_a" in spec:
        build["trusted_pool_manifest_sha256"] = pool_digest
    decisions = _release_decisions(spec, manifest, pool, costs["evidence"],
        {cells[unit, fmt][0]["leaf"]: fmt for unit, fmt in assignment.items()} if build else None)

    # The selected cell of each unit, by pool file: the file that the solver priced, with the shapes and the bytes of the format.
    wanted, chosen, digests = defaultdict(set), {}, {}
    for unit, fmt in assignment.items():
        row, name, digest = cells.get((unit, fmt), ({}, None, None))
        require(row.get("admitted") is True, f"{unit}|{fmt}: the pool does not admit the selected cell")
        require(costs["per_unit"][unit][fmt]["render"] == dict(file=name, tensors_sha256=digest), f"{unit}|{fmt}: the pool holds other bytes than those that were priced")
        path = str(pool / name)
        if "mode_a" in manifest:
            stage8[path] = costs["per_unit"][unit][fmt]["render"], decisions
        digests[path], chosen[unit] = digest, (row, path, {p: f"{row['leaf']}|{fmt}.{p}" for p in PLANES})
        wanted[path].update(chosen[unit][2].values())
    planes = dict(zip(wanted, ordered_process_map(pool_file_planes, wanted.items(), max_workers=workers), strict=True))
    leaves, atoms, key_of, file_of = {}, defaultdict(list), {}, {}
    for unit, (row, path, names) in chosen.items():
        rate, leaf = parse_urtq_format_name(assignment[unit], allow_v11=v11), owners["recipe_to_leaf"][unit]
        entry, own = owners["expected_leaves"][leaf], {p: planes[path][n] for p, n in names.items()}
        check_urtq_tensors({p: dict(dtype=x.dtype, shape=list(x.shape)) for p, x in own.items()}, rate, row["scale_dtype"], [entry["out_f"], entry["in_f"]], allow_v11=v11)
        require(type(rate) is int or unit_allows_half_bits(entry, leaf, native=True), f"{leaf}: fractional URTQ1 rate disabled")
        leaves[leaf] = PqxLeaf(leaf_descriptor(rate, row["scale_dtype"], allow_v11=v11), own, dict.fromkeys(own), entry["in_f"] * entry["out_f"])
        for p, n in names.items():
            key_of[path, n], file_of[f"{leaf}.{p}"] = f"{leaf}.{p}", path
            atoms[leaf, path].append(f"{leaf}.{p}")

    fixed_of = {name: entry["source"] for name, entry in owners["fixed_tensors"].items()}
    shard_of, used = {k: name for name, shard in headers.items() for k in shard["tensors"]}, {k for entry in owners["fixed_tensors"].values() for k in entry.values()}
    locks, checked, widened = {name: Lock() for name in headers}, {}, {}

    def source_digests(name):
        """The digests of the tensors that a release takes from one source shard, scales too, after its bytes match its pin. The shard is hashed once."""
        with locks[name]:
            if name not in checked:
                keys = {k for k in used if shard_of[k] == name}
                checked[name] = _shard_digests(source / name, sizes[name], starts[name], headers[name], sums[name], keys)
            return checked[name]

    def authenticate(keys):
        plain = {k: widened[k] if k in widened else source_digests(shard_of[fixed_of[k]])[fixed_of[k]] for k in keys if k in fixed_of}
        for path in dict.fromkeys(file_of[k] for k in keys if k in file_of):
            plain |= {key_of[path, n]: sha for n, sha in pool_tensor_digests(path, digests[path], wanted[path], stage8.get(path)).items()}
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
    sections = defaultdict(lambda: defaultdict(list))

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
            pins = [source_digests(shard_of[key])[key] for key in (owners["fixed_tensors"][name][k] for k in ("source", "scale"))]
            return name, widen_plane(*pair, block, Path(tmp, str(i)), pins)

        for name, (plane, digest) in ordered_thread_map(widen, enumerate(sorted(wide.items())), max_workers=workers):
            fixed[name], widened[name] = plane, digest
        artifact = plan["artifact"]
        result = compile_pqx_release(
            output / "release", leaves, config=_deep(config, artifact["config"]), private=dict(
                assignment_sha256=point["assignment"]["sha256"], roster_sha256=plan["roster_sha256"], solved_sha256=spec["solved"]["sha256"], decision_sha256=summary["decision"]["sha256"],
                pool_manifest_sha256=pool_digest, capture=list(costs["evidence"]["bound"].values()), paths=[str(source), str(pool)], **build),
            passthrough=fixed, files=files, allow_v11=v11, tokens=[artifact["moe_boundary"]], authenticate=authenticate,
            late=[*fixed, *(k for table in files.values() for k in table)], assets=assets, asset_sha256=sums,
            sections=[[keys for _, keys in sorted(parts.items())] for _, parts in sorted(sections.items())], shard_size_mb=spec.get("shard_size_mb", 4096), workers=workers)
    stored, resident = release_bytes(output / "release", plan, tuple(release.fixed_split), PQX_RUNTIME)
    delta = [stored - arm["wire_bytes"], *(a - b for a, b in zip(resident, arm["resident_by_rank"], strict=True))]
    require(not any(delta), f"the release differs from the solved arm by {delta} stored and resident bytes")
    start = summary["deployment"]
    return write(output, "export.json", codec.encoded(dict(
        schema=SCHEMA, arm=spec["arm"], use=arm["use"], topology=plan["release_topology"], runtime=summary["runtime"], inputs={k: v for k, v in spec.items() if k != "workers"},
        source_sha256=spec["source_sha256"]["sha256"], decision_sha256=summary["decision"]["sha256"], assignment_sha256=point["assignment"]["sha256"], bpp=arm["bpp"], routed_mean_bpw=arm["routed_mean_bpw"],
        dense_mix=arm["dense_mix"], must_understand=result["summary"]["must_understand"], stored_bytes=stored, resident_by_rank=resident, delta_bytes=delta,
        conditions={k: inputs[k] for k in ("context_tokens", "sequences", "kv_cache_bytes")} | dict(
            required_mem_available_bytes=arm["required_mem_available_bytes"], envelope=summary["envelope"],
            memory_basis=arm["memory_basis"]) | {k: arm[k] for k in ("reserve_bytes", "reserve_floor_bytes", "reserve_basis", "mem_available_basis") if k in arm},
        files=result["files"], tables={t["tensor"]: t["tier"] for t in plan["tables"]}, **build,
        serve=dict(env=start["env"] | modes | dict(PQX_RELEASE_SHA256=result["sha256sums_sha256"]), args=["--load-format", "pqx", "--language-model-only", *start["args"]]))))
