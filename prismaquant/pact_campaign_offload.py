"""Compose regular-file checkpoint views for a body export and shared BF16 shards."""
from collections import defaultdict
from pathlib import Path
import os
import stat

from .digests import DIRECT_ASCII_STRICT as codec, file_range_sha256hex, file_sha256hex
from .pact_campaign_io import bind_source, campaign_json, pin, read_pin, require, write
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span

INDEX = "model.safetensors.index.json"


def shared_files(spec, base, expected):
    """Bind dedicated shards to the checkpoint's exact BF16 names and shapes."""
    index = read_pin(base, spec["index"])["weight_map"]
    hashes = read_pin(base, spec["sha256sums"])
    root = (base / spec["sha256sums"]["path"]).resolve().parent
    require(index.keys() == expected.keys() and set(index.values()) == hashes.keys(),
            "shared-file index differs from fixed BF16 tensors")
    by_file = defaultdict(set)
    for tensor, name in index.items():
        require(Path(name).name == name and name.endswith(".safetensors"), f"invalid shared shard {name}")
        by_file[name].add(tensor)
    mounts = {}
    for name, tensors in by_file.items():
        path = root / name
        require(stat.S_ISREG(path.lstat().st_mode), f"expected a regular shared shard at {path}")
        header = read_tensor_header(path)
        require(header.keys() == tensors and all(header[k]["dtype"] == "BF16" and
                header[k]["shape"] == expected[k]["shape"] for k in tensors), f"wrong shared shard roster at {path}")
        mounts[name] = dict(source=str(path), sha256=hashes[name])
    return index, mounts


def verify_shared_source(model, src, shared):
    """Prove whole-file identity or compare the tensor byte ranges of split shards."""
    for filename, ref in shared["files"].items():
        path = Path(ref["source"])
        require(file_sha256hex(path) == ref["sha256"], f"shared shard digest differs at {path}")
        keys = [k for k, f in shared["weight_map"].items() if f == filename]
        original = {model / src[k] for k in keys}
        if len(original) == 1 and next(iter(original)).name == filename:
            require(file_sha256hex(next(iter(original))) == ref["sha256"], f"source shard differs at {filename}")
            continue
        headers = {p: read_safetensors_header(str(p)) for p in {*original, path}}
        for key in keys:
            spans = [tensor_span(*headers[p], str(p), key) for p in (model / src[key], path)]
            digests = [file_range_sha256hex(p, start, end - start) for p, start, end in spans]
            require(digests[0] == digests[1], f"shared BF16 values differ for {key}")


def bind_shared_view(shared, checkpoint, active):
    for filename, ref in shared["files"].items():
        require(os.statvfs(checkpoint / filename).f_flag & os.ST_RDONLY, f"shared shard requires a read-only mount: {filename}")
        require(file_sha256hex(checkpoint / filename) == ref["sha256"], f"changed served BF16 rows in {filename}")
    for key, filename in shared["weight_map"].items():
        require(active[key] == filename and (checkpoint / filename).samefile(shared["files"][filename]["source"]),
                f"checkpoint did not mount the shared rows for {key}")


def bind_teacher_view(plan, checkpoint, file_hashes):
    """Bind the vLLM BF16 teacher's body and row files to the authenticated source."""
    source = Path(plan["model"])
    shared = plan["shared_files"]
    require(file_sha256hex(source / "config.json") == file_sha256hex(checkpoint / "config.json"),
            "BF16 teacher configuration differs")
    index = "model.safetensors.index.json"
    original = campaign_json((source / index).read_bytes())["weight_map"]
    active = campaign_json((checkpoint / index).read_bytes())["weight_map"]
    require(original.keys() == active.keys(), "BF16 teacher population differs")
    bind_shared_view(shared, checkpoint, active)
    # Unchanged body files bind by their whole-file digest. The split shard binds by tensor.
    verified = {}
    headers = {}
    for key in original.keys() - shared["weight_map"].keys():
        pair = source / original[key], checkpoint / active[key]
        if pair not in verified:
            verified[pair] = pair[0].samefile(pair[1]) or file_sha256hex(pair[1]) == file_hashes[original[key]]
        if verified[pair]:
            continue
        spans = []
        for path in pair:
            if path not in headers:
                headers[path] = read_safetensors_header(str(path))
            spans.append(tensor_span(*headers[path], str(path), key))
        require(all(headers[pair[0]][0][key][k] == headers[pair[1]][0][key][k] for k in ("dtype", "shape"))
                and len({file_range_sha256hex(path, start, end-start) for path, start, end in spans}) == 1,
                f"BF16 teacher body differs for {key}")


def passthrough_identity(root, mapping, keys):
    headers = {}
    records = {}
    for key in sorted(keys):
        require(key in mapping and Path(mapping[key]).name == mapping[key], f"missing passthrough {key}")
        path = root / mapping[key]
        if path not in headers:
            headers[path] = read_safetensors_header(str(path))
        header = headers[path]
        _, start, end = tensor_span(*header, str(path), key)
        row = header[0][key]
        records[key] = [row["dtype"], row["shape"], file_range_sha256hex(path, start, end-start)]
    return records


def bind_export(checkpoint, plan, binding):
    """Check the files that the loader will open against the completed export."""
    from tessera.checkpoint_identity import source_inventory

    mapping = source_inventory(checkpoint)
    shared = plan["shared_files"]
    require(mapping == binding["tensors"] | shared.get("weight_map", {})
            and file_sha256hex(checkpoint/"config.json") == binding["config_sha256"]
            and all(file_sha256hex(checkpoint/name) == sha for name,sha in binding["files"].items()),
            "served body or configuration differs from export")
    if shared:
        bind_shared_view(shared, checkpoint, mapping)


def body_source(spec, base, output):
    """Create the body-only source once. The OCI mounts supply the unmodified shards."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    plan = read_pin(base, spec["plan_inputs"])
    model = Path(plan["model"])
    shared = plan["shared_files"]
    skip = set(shared["weight_map"])
    src = campaign_json((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    require(skip and skip <= src.keys(), "offloaded tensors differ from source")
    from tessera.checkpoint_identity import source_identity
    original = source_identity(model, workers=1)
    bind_source(plan, original, read_pin(base, spec["source_files"]))
    verify_shared_source(model, src, shared)
    by_file = defaultdict(set)
    for tensor, name in src.items():
        require(Path(name).name == name, "source shard name must be flat")
        by_file[name].add(tensor)
    mapping, mounts = {}, {}
    total = 0
    for name, tensors in by_file.items():
        keep = tensors - skip
        if not keep:
            continue
        path = model / name
        header = read_tensor_header(path)
        require(header.keys() == tensors, f"source roster differs at {name}")
        total += sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keep)
        if keep != tensors:
            with safe_open(path, framework="pt", device="cpu") as handle:
                save_file({k: handle.get_tensor(k) for k in sorted(keep)}, output / name)
        else:
            mounts[name] = str(path)
        mapping.update(dict.fromkeys(keep, name))
    index = write(output, INDEX, codec.encoded(dict(metadata=dict(total_size=total), weight_map=mapping)))
    for path in model.iterdir():
        if path.suffix in (".json", ".txt", ".jinja", ".model") and path.name != "model.safetensors.index.json":
            mounts[path.name] = str(path)
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))
    write(output, "shared_proof.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files=spec["source_files"]["sha256"], body_index_sha256=index["sha256"], tensors=mapping,
          files={n: original["files"][n] if n in mounts else file_sha256hex(output/n) for n in set(mapping.values())},
          passthrough=passthrough_identity(model, src, plan["fixed_source_bytes"].keys() - skip),
          authenticated_shared_files={k:r["sha256"] for k,r in shared["files"].items()})))


def arm_view(spec, base, output):
    """Add shared shard mounts to an exported body without copying a tensor per arm."""
    plan = read_pin(base, spec["plan_inputs"])
    shared = plan["shared_files"]
    proof = read_pin(base,spec["shared_proof"])
    require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and proof["authenticated_shared_files"] == {k:r["sha256"] for k,r in shared["files"].items()},
            "shared shards do not match the authenticated body-source preparation")
    body = (base / spec["body"]).resolve()
    body_index = read_pin(body, spec["body_index"])
    mapping = dict(body_index["weight_map"])
    require(passthrough_identity(body, mapping, proof["passthrough"]) == proof["passthrough"], "body passthrough differs")
    require(mapping.keys().isdisjoint(shared["weight_map"]), "body export contains offloaded tensors")
    mounts = {p.name: str(p) for p in body.iterdir() if p.name != "model.safetensors.index.json" and p.is_file()}
    require(all(Path(n).name == n and n in mounts for n in mapping.values()), "incomplete body export")
    require(set(mounts).isdisjoint(shared["files"]), "shared shard collides with a body file")
    for name, ref in shared["files"].items():
        path = Path(ref["source"])
        require(stat.S_ISREG(path.lstat().st_mode) and file_sha256hex(path) == ref["sha256"],
                f"shared shard digest differs at {path}")
        mounts[name] = str(path)
    mapping.update(shared["weight_map"])
    body_bytes = sum(end - start for name in set(body_index["weight_map"].values())
                     for row in read_tensor_header(body / name).values() for start, end in [row["data_offsets"]])
    index = dict(metadata=dict(total_size=body_bytes + shared["payload_bytes"]),
                 weight_map=mapping)
    write(output, "model.safetensors.index.json", codec.encoded(index))
    write(output, "mounts.json", codec.encoded({k:dict(source=v, read_only=True) for k,v in mounts.items()}))


def export_arm(spec, base, output):
    """Adopt the exact scored wires in a normal Tessera checkpoint export."""
    import errno
    import os
    from shutil import copyfile
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from tessera.cached_unit import CACHE_SCHEMA
    from tessera.serving_parts import source_identity
    from tessera.source_digest_cache import SourceDigestCache
    from .pact_campaign_io import wire_roles
    from .tessera_reuse_authority import AUTHORITY_PATH
    from .pact_campaign_io import measured_environment
    from .pact_campaign_io import qualified_image

    plan = read_pin(base,spec["plan_inputs"])
    measured_environment(plan, spec, "serving")
    if plan.get("environment"):
        qualified_image(plan, spec["image"])
    table = read_pin(base,spec["catalog"])
    require(table["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"], "different shared wire catalog")
    assignment = read_pin(base,spec["assignment"])
    topology = read_pin(base,spec["topology"])
    for module, members in plan["fixed_members"].items():
        assignment.update(dict.fromkeys(members, topology["fixed_wire_manifest"][module]))
    hessian = pin(base,spec["hessian_reference"])
    require(hessian.sha256 == table["hessian_reference"]["sha256"] == file_sha256hex(hessian.path), "different fit capture")
    source = Path(spec["body_source"] if plan["shared_files"] else plan["model"])
    plan_path = output / ("body-plan.json" if plan["shared_files"] else "plan.json")
    cache_path = Path(spec["source_digest_cache"])
    cache_path.mkdir(exist_ok=True, parents=True)
    source_cache = SourceDigestCache(cache_path,source=source)
    source_id = source_identity(source,workers=1,digest_cache=source_cache)
    if plan["shared_files"]:
        proof = read_pin(base, spec["shared_proof"])
        require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
                and proof["source_files"] == table["source_files"]["sha256"]
                and source_id["config_sha256"] == plan["config_sha256"]
                and source_id["auxiliary_sha256"][INDEX] == proof["body_index_sha256"]
                and (source_id["tensors"], source_id["files"]) == (proof["tensors"], proof["files"]),
                "export body differs from authenticated source")
        passthrough = proof["passthrough"]
    else:
        bind_source(plan, source_id, read_pin(base, table["source_files"]))
        passthrough = passthrough_identity(source, source_id["tensors"], plan["fixed_source_bytes"])
    with TemporaryDirectory(dir=output,prefix=".cache-") as tmp:
        directory = Path(tmp)
        units = {}
        for name,fmt in assignment.items():
            for row in wire_roles(table["catalog"][fmt][name]):
                path = Path(row["rel_path"])
                target = f"unit-{len(units)}.tessera"
                try:
                    os.link(path, directory / target)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    copyfile(path, directory / target)
                identity = row["identity"]
                require(identity["unit"] not in units, "repeated producer unit")
                units[identity["unit"]] = dict(file=target,blob_sha256=row["blob_sha256"],blob_bytes=row["blob_bytes"],identity=identity)
        manifest = write(directory,"manifest.json",codec.encoded(dict(schema=CACHE_SCHEMA,source=source_id,units=units)))
        cmd = [sys.executable,"-m","tessera.export_serving",str(source),str(output/"checkpoint"),"--plan-json",str(plan_path),
               "--device","cpu","--cached-units",str(directory/manifest["path"]),"--hessian",str(hessian.path),
               "--producer-authority",str(AUTHORITY_PATH),"--source-digest-cache",str(cache_path),"--cached-intake-threads","1"]
        if ref := table["input_scales"]:
            scales = pin(base,ref)
            require(file_sha256hex(scales.path) == scales.sha256,"export input scales differ")
            cmd.extend(("--input-scales",str(scales.path)))
        subprocess.run(cmd,check=True)
    checkpoint = output / "checkpoint"
    exported = source_identity(checkpoint, workers=1)
    require(passthrough_identity(checkpoint, exported["tensors"], passthrough) == passthrough,
            "export changed a passthrough tensor")
    rank_frames = []
    if plan["tensor_parallel"] > 1:
        from .pact_campaign_plan import deployed
        from .pact_campaign_wire import producer_rank_frames
        modules, _ = deployed(plan, topology, campaign_json((checkpoint/"tessera_serving_manifest.json").read_bytes()))
        rank_frames = producer_rank_frames(plan, modules, checkpoint)
    write(output, "export_binding.json", codec.encoded(dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
          source_files_sha256=table["source_files"]["sha256"], rank_frames=rank_frames, manifest_sha256=file_sha256hex(checkpoint/"tessera_serving_manifest.json"),
          **{k:exported[k] for k in ("config_sha256", "files", "tensors")})))
    write(output,"source_digest_receipt.json",codec.encoded(source_cache.receipt()))
