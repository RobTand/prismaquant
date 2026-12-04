"""Bind a row-only safetensors replica to its original checkpoint on the staging host."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from .file_identity import file_stat_signature
from .source_read_plan import read_safetensors_header, tensor_span


def _shards(root, index):
    table = json.loads((root / index).read_bytes())["weight_map"]
    files = {key: name for key, name in table.items() if ".ple_embedding.ngram_embedding." in key}
    if not files or any(Path(name).name != name or not name.endswith(".safetensors") for name in files.values()):
        raise ValueError(f"invalid n-gram index in {root}")
    return files


def _snapshot(root, files):
    # NFS clients share inode, size and timestamps with the server, but assign their own device ID.
    return {name: list(file_stat_signature((root / name).stat())[1:]) for name in set(files.values())}


def _layout(checkpoint, directory):
    source = _shards(checkpoint, "model.safetensors.index.json")
    replica = _shards(directory, "ngram.index.json")
    if source.keys() != replica.keys():
        raise ValueError("n-gram replica tensor names differ from the checkpoint")
    identity = {str(i): {"map": files, "stat": _snapshot(root, files)}
                for i, (root, files) in enumerate(((checkpoint, source), (directory, replica)))}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return source, replica, digest


def verify(checkpoint, directory):
    """Compare every tensor once before publishing the read-only NFS export."""
    source, replica, layout = _layout(checkpoint, directory)
    content = hashlib.sha256()
    with ExitStack() as stack:
        opened = {}
        for key in sorted(source):
            pieces = []
            for root, files in ((checkpoint, source), (directory, replica)):
                path = root / files[key]
                if path not in opened:
                    opened[path] = (stack.enter_context(path.open("rb")), read_safetensors_header(str(path)))
                stream, (header, base, size) = opened[path]
                _, start, end = tensor_span(header, base, size, path, key)
                stream.seek(start)
                pieces.append((stream, end - start, header[key]["shape"], header[key]["dtype"]))
            (left, size, *geometry), (right, other_size, *other_geometry) = pieces
            if (size, geometry) != (other_size, other_geometry):
                raise ValueError(f"n-gram replica geometry differs for {key}")
            content.update(key.encode() + b"\0")
            while size:
                count = min(size, 4 << 20)
                data = left.read(count)
                if len(data) != count or data != right.read(count):
                    raise ValueError(f"n-gram replica bytes differ for {key}")
                content.update(data)
                size -= count
    if _layout(checkpoint, directory)[2] != layout:
        raise ValueError("n-gram files changed during verification")
    return {"layout_sha256": layout, "content_sha256": content.hexdigest()}


def open_replica(checkpoint, directory):
    _, files, layout = _layout(checkpoint, directory)
    receipt = json.loads((directory / "row-binding.json").read_bytes())
    if layout != receipt["layout_sha256"] or len(bytes.fromhex(receipt["content_sha256"])) != 32:
        raise ValueError("n-gram binding differs from the checkpoint or replica; verify the staged files again")
    return files, receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.checkpoint, args.directory)))
