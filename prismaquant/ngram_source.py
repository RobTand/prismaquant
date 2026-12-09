"""Bind a row-only safetensors replica to its original checkpoint on the staging host."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import stat

from .digests import DIRECT_ASCII_SPACED_STRICT, IncrementalSha256, is_sha256hex
from .file_identity import file_stat_signature
from .safetensors_header import read_descriptor_header
from .source_read_plan import read_safetensors_header, tensor_span


def _shards_from_table(table, root):
    files = {key: name for key, name in table.items() if ".ple_embedding.ngram_embedding." in key}
    if not files or any(Path(name).name != name or not name.endswith(".safetensors") for name in files.values()):
        raise ValueError(f"invalid n-gram index in {root}")
    return files


def _shards(root, index):
    table = json.loads((root / index).read_bytes())["weight_map"]
    return _shards_from_table(table, root)


def _open_regular_fd(path: Path):
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"n-gram file is not a regular file: {path}")
        signature = file_stat_signature(info)
        if file_stat_signature(path.stat()) != signature:
            raise ValueError(f"n-gram file changed while opening: {path}")
        return fd, info, signature
    except BaseException:
        os.close(fd)
        raise


def _read_checked_json(path: Path):
    fd, info, signature = _open_regular_fd(path)
    try:
        raw = bytearray()
        while len(raw) < info.st_size:
            chunk = os.pread(fd, min(info.st_size - len(raw), 4 << 20), len(raw))
            if not chunk:
                raise ValueError(f"n-gram metadata ended early: {path}")
            raw.extend(chunk)
        if os.pread(fd, 1, info.st_size):
            raise ValueError(f"n-gram metadata changed during read: {path}")
        if (file_stat_signature(os.fstat(fd)) != signature
                or file_stat_signature(path.stat()) != signature):
            raise ValueError(f"n-gram metadata changed during read: {path}")
    finally:
        os.close(fd)
    return json.loads(raw), signature


def _file_generations(root, files):
    # NFS clients share inode, size and timestamps with the server, but assign their own device ID.
    return {name: list(file_stat_signature((root / name).stat())[1:]) for name in set(files.values())}


def _ngram_layout(checkpoint, directory):
    source = _shards(checkpoint, "model.safetensors.index.json")
    replica = _shards(directory, "ngram.index.json")
    if source.keys() != replica.keys():
        raise ValueError("n-gram replica tensor names differ from the checkpoint")
    identity = {str(i): {"map": files, "stat": _file_generations(root, files)}
                for i, (root, files) in enumerate(((checkpoint, source), (directory, replica)))}
    digest = DIRECT_ASCII_SPACED_STRICT.sha256(identity)
    return source, replica, digest


def _verify_replica_content_on_fds(replica, directory, fds, expected_sha256, *, source_authentication=None):
    resource_check = getattr(source_authentication, "resource_check", None)
    release_pages = bool(getattr(source_authentication, "release_read_pages", False))
    page = os.sysconf("SC_PAGE_SIZE") if release_pages else 0
    headers = {}
    content = IncrementalSha256()
    for key in sorted(replica):
        path = directory / replica[key]
        fd, signature = fds[path]
        if path not in headers:
            headers[path] = read_descriptor_header(fd)
        _, start, end = tensor_span(*headers[path], path, key)
        content.update(key.encode() + b"\0")
        offset = start
        advised = (start + page - 1) // page * page if release_pages else 0
        while offset < end:
            if resource_check is not None:
                resource_check(f"before_replica_hash:{path.name}")
            count = min(end - offset, 4 << 20)
            data = os.pread(fd, count, offset)
            if len(data) != count:
                raise ValueError(f"n-gram replica ended early for {key}")
            content.update(data)
            offset += count
            if release_pages:
                page_end = offset // page * page
                if page_end > advised:
                    os.posix_fadvise(fd, advised, page_end - advised, os.POSIX_FADV_DONTNEED)
                    advised = page_end
            if resource_check is not None:
                resource_check(f"after_replica_hash:{path.name}")
        if (file_stat_signature(os.fstat(fd)) != signature
                or file_stat_signature(path.stat()) != signature):
            raise ValueError(f"n-gram replica changed during verification: {path}")
    if content.hexdigest() != expected_sha256:
        raise ValueError("n-gram binding differs from replica content")


def verify_replica(checkpoint, directory):
    """Compare every tensor once before publishing the read-only NFS export."""
    source, replica, layout = _ngram_layout(checkpoint, directory)
    content = IncrementalSha256()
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
    if _ngram_layout(checkpoint, directory)[2] != layout:
        raise ValueError("n-gram files changed during verification")
    return {"layout_sha256": layout, "content_sha256": content.hexdigest()}


def open_replica_descriptors(checkpoint, directory, *, source_authentication=None,
                             expected_binding=None, verify_content=False):
    """Open replica shard descriptors and verify layout/binding on those exact held FDs."""
    checkpoint, directory = Path(checkpoint), Path(directory)
    if source_authentication is not None:
        source_table = source_authentication.read_json(checkpoint / "model.safetensors.index.json")["weight_map"]
    else:
        source_table = _read_checked_json(checkpoint / "model.safetensors.index.json")[0]["weight_map"]
    source = _shards_from_table(source_table, checkpoint)
    replica_doc, index_sig = _read_checked_json(directory / "ngram.index.json")
    replica = _shards_from_table(replica_doc["weight_map"], directory)
    receipt, binding_sig = _read_checked_json(directory / "row-binding.json")
    if source.keys() != replica.keys():
        raise ValueError("n-gram replica tensor names differ from the checkpoint")
    if source_authentication is not None:
        source_stats = {name: source_authentication.file_stat(checkpoint / name)
                        for name in sorted(set(source.values()))}
    else:
        source_stats = {name: (checkpoint / name).stat() for name in sorted(set(source.values()))}
    with ExitStack() as owned:
        fds = {}
        replica_generations = {}
        for name in sorted(set(replica.values())):
            path = directory / name
            fd, _, signature = _open_regular_fd(path)
            owned.callback(os.close, fd)
            fds[path] = (fd, signature)
            replica_generations[name] = list(signature[1:])
        identity = {
            "0": {"map": source, "stat": {name: list(file_stat_signature(st)[1:])
                                          for name, st in source_stats.items()}},
            "1": {"map": replica, "stat": replica_generations},
        }
        layout = DIRECT_ASCII_SPACED_STRICT.sha256(identity)
        if layout != receipt.get("layout_sha256") or not is_sha256hex(receipt.get("content_sha256")):
            raise ValueError("n-gram binding differs from the checkpoint or replica; verify the staged files again")
        if expected_binding is not None and expected_binding != receipt:
            raise ValueError("row replica differs from authenticated campaign binding")
        if verify_content:
            _verify_replica_content_on_fds(replica, directory, fds, receipt["content_sha256"],
                                           source_authentication=source_authentication)
        for path, (fd, signature) in fds.items():
            if (file_stat_signature(os.fstat(fd)) != signature
                    or file_stat_signature(path.stat()) != signature):
                raise ValueError(f"n-gram replica changed during verification: {path}")
        watched = ((directory / "ngram.index.json", index_sig),
                   (directory / "row-binding.json", binding_sig))
        for meta_path, meta_sig in watched:
            if file_stat_signature(meta_path.stat()) != meta_sig:
                raise ValueError(f"n-gram replica metadata changed during verification: {meta_path}")
        owned.pop_all()
        return replica, receipt, fds, watched


def open_replica(checkpoint, directory, *, source_authentication=None):
    files, receipt, fds, _ = open_replica_descriptors(
        checkpoint, directory, source_authentication=source_authentication)
    for fd, _ in fds.values():
        os.close(fd)
    return files, receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_replica(args.checkpoint, args.directory)))
