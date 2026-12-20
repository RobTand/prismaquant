"""Bind a row-only safetensors replica to its original checkpoint on the staging host."""
from contextlib import ExitStack
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import stat

from .digests import DIRECT_ASCII_SPACED_STRICT, IncrementalSha256, chunks_sha256hex, is_sha256hex
from .file_identity import file_stat_signature
from .safetensors_header import read_descriptor_header
from .source_read_plan import tensor_span


def table_patterns(explicit, config, profile=None):
    """Keep empty declarations for table_modules to reject."""
    def field(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    if explicit is not None:
        return explicit
    for source in (config, field(config, "text_config"), profile):
        if (patterns := field(source, "file_backed_tables")) is not None:
            return patterns


def table_modules(names, patterns, *, required=True):
    """Match whole dotted module paths, with or without a checkpoint wrapper prefix."""
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise ValueError("file_backed_tables must list module names or globs")
    selected = set()
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip("."):
            raise ValueError("invalid file_backed_tables pattern")
        pattern = pattern.lstrip(".")
        matches = {name for name in names if fnmatchcase(name, pattern) or fnmatchcase(name, "*." + pattern)}
        if required and not matches:
            raise ValueError(f"missing file-backed table {pattern}")
        selected.update(matches)
    return selected


def _table_module(key):
    name, _, leaf = key.rpartition(".")
    if leaf in ("weight", "scale"):
        stem, _, part = name.rpartition(".")
        return stem if part.startswith("shard_") else name


def table_tensors(table, patterns=None, *, required=True):
    modules = {key: name for key in table if (name := _table_module(key)) is not None}
    selected = table_modules(set(modules.values()), ("ngram_embedding",) if patterns is None else patterns,
                             required=required)
    return {key: table[key] for key, name in modules.items() if name in selected}


def table_parts(table, keys, profile=None):
    """Return weight and scale keys in row order. Match the complete roster."""
    if table + ".weight" in keys:
        names = [table + ".weight"]
    elif hasattr(profile, "embedding_shards"):
        names = [f"{table}.{suffix}" for suffix in profile.embedding_shards()]
    else:
        count = sum(key.endswith(".weight") for key in keys)
        names = [f"{table}.shard_{i}.weight" for i in range(count)]
    scales = [name.removesuffix(".weight") + ".scale" for name in names]
    if not names or keys not in (set(names), set(names + scales)):
        raise ValueError(f"incomplete or extra embedding shards for {table}")
    return [(name, scale if scale in keys else None) for name, scale in zip(names, scales)]


def validate_table_headers(headers, *, offload=False):
    """Validate the whole roster, including scale siblings stored in other shards."""
    for key, row in headers.items():
        stem, _, leaf = key.rpartition(".")
        weight = headers.get(stem + ".weight")
        scale = headers.get(stem + ".scale")
        if leaf not in ("weight", "scale") or not weight or len(weight["shape"]) != 2:
            raise ValueError(f"invalid table weight for {key}")
        rows, cols = weight["shape"]
        if not all(type(n) is int and n > 0 for n in (rows, cols)):
            raise ValueError(f"invalid table shape for {key}")
        if weight["dtype"] == "F8_E4M3":
            if (not scale or scale["dtype"] != "F8_E8M0" or cols % 32
                    or not all(type(n) is int for n in scale["shape"]) or list(scale["shape"]) != [rows, cols // 32]):
                raise ValueError(f"missing or invalid block-32 table scale for {key}")
        elif scale or weight["dtype"] not in (("BF16",) if offload else ("BF16", "F16", "F32")):
            raise ValueError(f"invalid table dtype or scale for {key}")
        if "data_offsets" in row:
            start, end = row["data_offsets"]
            width = {"BF16": 2, "F16": 2, "F32": 4}.get(row["dtype"], 1)
            if end - start != rows * row["shape"][1] * width:
                raise ValueError(f"invalid table payload for {key}")


def _patterns(checkpoint, patterns, owner=None, profile=None):
    if patterns is not None:
        return patterns
    path = checkpoint / "config.json"
    config = None
    if owner is not None or path.exists():
        config = owner.read_json(path) if owner is not None else _read_checked_json(path)[0]
    return table_patterns(None, config, profile)


def _shards_from_table(table, root, patterns):
    files = table_tensors(table, ("ple_embedding.ngram_embedding",) if patterns is None else patterns)
    if not files or any(Path(name).name != name or not name.endswith(".safetensors") for name in files.values()):
        raise ValueError(f"invalid n-gram index in {root}")
    return files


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


def _source_tables(checkpoint, patterns, owner):
    path = checkpoint / "model.safetensors.index.json"
    index = owner.read_json(path) if owner is not None else _read_checked_json(path)[0]
    return _shards_from_table(index["weight_map"], checkpoint, patterns)


def inspect_row_stores(checkpoint, *, file_backed_tables=None, profile=None,
                       source_authentication=None, offload=False) -> dict[str, dict]:
    """Read only table shard headers. Report logical row order and both planes' byte counts."""
    checkpoint = Path(checkpoint)
    patterns = _patterns(checkpoint, file_backed_tables, source_authentication, profile=profile)
    files = _source_tables(checkpoint, patterns, source_authentication)
    groups, headers, sizes = {}, {}, {}
    with ExitStack() as owned:
        opened = {}
        for name in sorted(set(files.values())):
            path = checkpoint / name
            if source_authentication is None:
                fd, _, signature = _open_regular_fd(path)
            else:
                fd, signature = source_authentication.dup_authenticated_descriptor(path)
            owned.callback(os.close, fd)
            opened[name] = fd, signature, read_descriptor_header(fd)
        for key, name in files.items():
            header, base, size = opened[name][2]
            _, start, end = tensor_span(header, base, size, checkpoint / name, key)
            headers[key] = header[key]
            sizes[key] = end - start
            groups.setdefault(_table_module(key), set()).add(key)
        validate_table_headers(headers, offload=offload)
        for name, (fd, signature, _) in opened.items():
            if (file_stat_signature(os.fstat(fd)) != signature
                    or file_stat_signature((checkpoint / name).stat()) != signature):
                raise ValueError(f"embedding shard changed during inspection: {name}")

    stores = {}
    for table, keys in sorted(groups.items()):
        parts = []
        weight_bytes = scale_bytes = 0
        formats = set()
        for weight, scale in table_parts(table, keys):
            rows, dim = headers[weight]["shape"]
            formats.add((headers[weight]["dtype"], dim, headers[scale]["dtype"] if scale else None))
            weight_bytes += sizes[weight]
            scale_bytes += sizes.get(scale, 0)
            parts.append(dict(shard=files[weight], weight=weight, rows=rows, scale_shard=files.get(scale), scale=scale))
        if len(formats) != 1:
            raise ValueError(f"inconsistent embedding shards for {table}")
        dtype, dim, scale_dtype = formats.pop()
        stores[table] = dict(rows=sum(p["rows"] for p in parts), dim=dim, dtype=dtype, scale_dtype=scale_dtype,
                             scale_cols=dim // 32 if scale_dtype else 0, weight_bytes=weight_bytes,
                             scale_bytes=scale_bytes, raw_bytes=weight_bytes + scale_bytes,
                             shards=sorted({files[key] for key in keys}), parts=parts)
    return stores


def _file_generations(root, files):
    # NFS clients share inode, size and timestamps with the server, but assign their own device ID.
    return {name: list(file_stat_signature((root / name).stat())[1:]) for name in set(files.values())}


def _ngram_layout(checkpoint, directory, patterns):
    source, replica = (_shards_from_table(_read_checked_json(root / index)[0]["weight_map"], root, patterns)
                       for root, index in ((checkpoint, "model.safetensors.index.json"), (directory, "ngram.index.json")))
    if source.keys() != replica.keys():
        raise ValueError("n-gram replica tensor names differ from the checkpoint")
    identity = {str(i): {"map": files, "stat": _file_generations(root, files)}
                for i, (root, files) in enumerate(((checkpoint, source), (directory, replica)))}
    digest = DIRECT_ASCII_SPACED_STRICT.sha256(identity)
    return source, replica, digest


def _verify_replica_content_on_fds(replica, directory, fds, receipt, *, source_authentication=None):
    resource_check = getattr(source_authentication, "resource_check", None)
    release_pages = bool(getattr(source_authentication, "release_read_pages", False))
    page = os.sysconf("SC_PAGE_SIZE") if release_pages else 0
    hashes = receipt.get("shard_sha256")
    headers = {}
    content = IncrementalSha256()
    for key in sorted(hashes if hashes else replica):
        path = directory / (key if hashes else replica[key])
        fd, signature = fds[path]
        if hashes:
            start, end = 0, signature[2]
            content = IncrementalSha256()
        else:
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
        if hashes and content.hexdigest() != hashes[key]:
            raise ValueError(f"n-gram replica shard digest differs at {key}")
    if not hashes and content.hexdigest() != receipt["content_sha256"]:
        raise ValueError("n-gram binding differs from replica content")


def verify_replica(checkpoint, directory, *, file_backed_tables=None, profile=None):
    """Compare every tensor once before publishing the read-only NFS export."""
    checkpoint, directory = Path(checkpoint), Path(directory)
    patterns = _patterns(checkpoint, file_backed_tables, profile=profile)
    source, replica, layout = _ngram_layout(checkpoint, directory, patterns)
    hashes = {}
    headers = {}
    content = IncrementalSha256()
    with ExitStack() as stack:
        opened = {}
        for key in sorted(source):
            pieces = []
            for root, files in ((checkpoint, source), (directory, replica)):
                path = root / files[key]
                if path not in opened:
                    stream = stack.enter_context(path.open("rb"))
                    opened[path] = (stream, read_descriptor_header(stream.fileno()))
                stream, (header, base, size) = opened[path]
                _, start, end = tensor_span(header, base, size, path, key)
                stream.seek(start)
                pieces.append((stream, end - start, header[key]["shape"], header[key]["dtype"]))
            (left, size, *geometry), (right, other_size, *other_geometry) = pieces
            if (size, geometry) != (other_size, other_geometry):
                raise ValueError(f"n-gram replica geometry differs for {key}")
            headers[key] = header[key]
            if patterns:
                continue
            content.update(key.encode() + b"\0")
            while size:
                count = min(size, 4 << 20)
                data = left.read(count)
                if len(data) != count or data != right.read(count):
                    raise ValueError(f"n-gram replica bytes differ for {key}")
                content.update(data)
                size -= count
        validate_table_headers(headers)
        if patterns:
            def digest(path):
                stream = opened[path][0]
                stream.seek(0)
                return chunks_sha256hex(iter(lambda: stream.read(4 << 20), b""))

            for name in sorted(set(replica.values())):
                keys = {k for k, shard in replica.items() if shard == name}
                originals = {source[k] for k in keys}
                path = directory / name
                if len(originals) != 1 or opened[path][1][0].keys() - {"__metadata__"} != keys:
                    raise ValueError(f"expected a dedicated source shard at {name}")
                hashes[name] = digest(path)
                if digest(checkpoint / originals.pop()) != hashes[name]:
                    raise ValueError(f"n-gram replica bytes differ for {name}")
    if _ngram_layout(checkpoint, directory, patterns)[2] != layout:
        raise ValueError("n-gram files changed during verification")
    if hashes:
        return dict(layout_sha256=layout, content_sha256=DIRECT_ASCII_SPACED_STRICT.sha256(hashes), shard_sha256=hashes)
    return {"layout_sha256": layout, "content_sha256": content.hexdigest()}


def open_replica_descriptors(checkpoint, directory, *, source_authentication=None,
                             expected_binding=None, verify_content=False, file_backed_tables=None, profile=None):
    """Open replica shard descriptors and verify layout/binding on those exact held FDs."""
    checkpoint, directory = Path(checkpoint), Path(directory)
    patterns = _patterns(checkpoint, file_backed_tables, source_authentication, profile=profile)
    source = _source_tables(checkpoint, patterns, source_authentication)
    replica_doc, index_sig = _read_checked_json(directory / "ngram.index.json")
    replica = _shards_from_table(replica_doc["weight_map"], directory, patterns)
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
        if bool(patterns) != ("shard_sha256" in receipt):
            raise ValueError("row binding and file-backed table declarations differ")
        if patterns:
            hashes = receipt["shard_sha256"]
            if (hashes.keys() != replica_generations.keys() or not all(map(is_sha256hex, hashes.values()))
                    or DIRECT_ASCII_SPACED_STRICT.sha256(hashes) != receipt["content_sha256"]):
                raise ValueError("invalid file-backed table shard hashes")
            headers = {path.name: read_descriptor_header(fd)[0] for path, (fd, _) in fds.items()}
            validate_table_headers({k: headers[name][k] for k, name in replica.items()})
        if verify_content:
            _verify_replica_content_on_fds(replica, directory, fds, receipt,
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


def open_replica(checkpoint, directory, *, source_authentication=None, file_backed_tables=None, profile=None):
    files, receipt, fds, _ = open_replica_descriptors(
        checkpoint, directory, source_authentication=source_authentication, file_backed_tables=file_backed_tables,
        profile=profile)
    for fd, _ in fds.values():
        os.close(fd)
    return files, receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--file-backed-table", action="append", help="Dotted module name or glob. Repeat for each table.")
    args = parser.parse_args()
    print(json.dumps(verify_replica(args.checkpoint, args.directory, file_backed_tables=args.file_backed_table)))
