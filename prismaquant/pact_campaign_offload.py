"""Compose regular-file checkpoint views for a body export and shared BF16 shards."""
from collections import defaultdict
from pathlib import Path
import stat

from .digests import DIRECT_ASCII_STRICT as codec, file_range_sha256hex, file_sha256hex
from .pact_campaign_io import read_json, read_pin, require, write
from .source_read_plan import read_safetensors_header, read_tensor_header, tensor_span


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


def body_source(spec, base, output):
    """Create the body-only source once. The OCI mounts supply the unmodified shards."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    plan = read_pin(base, spec["plan_inputs"])
    model = Path(plan["model"])
    shared = plan["shared_files"]
    skip = set(shared["weight_map"])
    src = read_json((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    require(skip and skip <= src.keys(), "offloaded tensors differ from source")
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
    write(output, "model.safetensors.index.json", codec.encoded(dict(metadata=dict(total_size=total), weight_map=mapping)))
    for path in model.iterdir():
        if path.suffix in (".json", ".txt", ".jinja", ".model") and path.name != "model.safetensors.index.json":
            mounts[path.name] = str(path)
    write(output, "mounts.json", codec.encoded(mounts))


def arm_view(spec, base, output):
    """Add shared shard mounts to an exported body without copying a tensor per arm."""
    plan = read_pin(base, spec["plan_inputs"])
    shared = plan["shared_files"]
    body = (base / spec["body"]).resolve()
    body_index = read_pin(body, spec["body_index"])
    mapping = dict(body_index["weight_map"])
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
    write(output, "mounts.json", codec.encoded(mounts))
