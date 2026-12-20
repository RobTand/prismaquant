"""Bind a row-only safetensors replica to its original checkpoint on the staging host."""
from contextlib import AbstractContextManager, ExitStack
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import stat

from .digests import DIRECT_ASCII_SPACED_STRICT, IncrementalSha256, chunks_sha256hex, is_sha256hex
from .file_identity import file_stat_signature
from .safetensors_header import _strict_json_object, read_descriptor_header, validate_header_spans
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
        return stem if part.startswith("shard_") and part[6:].isdigit() else name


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


def _metadata(path, owner, watched):
    if owner is None:
        value, signature = _read_checked_json(path)
    else:
        value = owner.read_json(path, loads=lambda raw: _strict_json_object(raw, where=str(path)))
        signature = file_stat_signature(owner.file_stat(path))
    if watched is not None:
        watched.append((path, signature))
    return value


def _patterns(checkpoint, patterns, owner=None, profile=None, watched=None):
    if patterns is not None:
        return patterns
    path = checkpoint / "config.json"
    config = None
    if owner is not None or path.exists():
        config = _metadata(path, owner, watched)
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
    return _strict_json_object(raw, where=str(path)), signature


class _RowHeader(AbstractContextManager):
    """Read a borrowed descriptor and supply the capture owner's header proof."""

    def __init__(self, fd, where):
        def digest(prefix, blob):
            self.header_digest = chunks_sha256hex((prefix, blob)), len(prefix) + len(blob)

        self.layout = read_descriptor_header(
            fd, loads=lambda raw: _strict_json_object(raw, where=str(where)), consume=digest)
        header, base, size = self.layout
        validate_header_spans(header, data_bytes=size - base, where=str(where))

    def metadata(self):
        return self.layout[0]

    def __exit__(self, *exc):
        pass


class RowStoreFiles:
    """Hold the selected checkpoint generation until the last table binds."""

    def __init__(self, checkpoint, patterns, profile, owner):
        self.checkpoint, self.profile, self.owner = checkpoint, profile, owner
        self.watched, self.shards, self.pending = [], {}, {}
        self.patterns = _patterns(checkpoint, patterns, owner, profile, self.watched)
        index = _metadata(checkpoint / "model.safetensors.index.json", owner, self.watched)["weight_map"]
        self.files = _shards_from_table(index, checkpoint, self.patterns)
        self.groups = {}
        for key in self.files:
            self.groups.setdefault(_table_module(key), set()).add(key)
        self.prefixes = tuple(table + "." for table in self.groups)
        if any(key.startswith(self.prefixes) and key not in self.files for key in index):
            raise ValueError("unexpected tensor under a file-backed table")

    def table_keys(self, files, name, header):
        keys = {k for k, shard in files.items() if shard == name}
        if keys != {k for k in header if k.startswith(self.prefixes)}:
            raise ValueError(f"table tensors differ from the index in {name}")
        return keys

    def inspect(self, owned, offload=False):
        headers, sizes = {}, {}
        for name in sorted(set(self.files.values())):
            path = self.checkpoint / name
            if self.owner is None:
                cleanup = self.pending[path] = owned.enter_context(ExitStack())
                fd, _, signature = _open_regular_fd(path)
                cleanup.callback(os.close, fd)
                header = _RowHeader(fd, path).metadata()
            else:
                fd, signature = None, file_stat_signature(self.owner.file_stat(path))
                with self.owner.safe_open(_RowHeader, path, where=path) as reader:
                    header = reader.metadata()
            self.shards[path] = fd, signature
            for key in self.table_keys(self.files, name, header):
                headers[key] = header[key]
                start, end = header[key]["data_offsets"]
                sizes[key] = end - start
        validate_table_headers(headers, offload=offload)
        stores = _stores(self.files, self.groups, headers, sizes, self.profile)
        self.check()
        return stores

    def take_descriptor(self, path):
        """Transfer the inspected descriptor once. Duplicate it for each additional table."""
        fd, signature = self.shards[path]
        if path in self.pending:
            self.pending.pop(path).pop_all()
            return fd, signature
        return os.dup(fd), signature

    def check(self):
        for path, (fd, signature) in self.shards.items():
            if (fd is not None and file_stat_signature(os.fstat(fd)) != signature
                    or file_stat_signature(path.stat()) != signature):
                raise ValueError(f"embedding shard changed during inspection: {path}")
        for path, signature in self.watched:
            if file_stat_signature(path.stat()) != signature:
                raise ValueError(f"embedding metadata changed during inspection: {path}")


def inspect_row_stores(checkpoint, *, file_backed_tables=None, profile=None,
                       source_authentication=None, offload=False) -> dict[str, dict]:
    """Read only table shard headers. Report logical row order and both planes' byte counts."""
    checkpoint = Path(checkpoint)
    with ExitStack() as owned:
        return RowStoreFiles(checkpoint, file_backed_tables, profile, source_authentication).inspect(owned, offload)


def _stores(files, groups, headers, sizes, profile):
    stores = {}
    for table, keys in sorted(groups.items()):
        parts = []
        weight_bytes = scale_bytes = 0
        formats = set()
        for weight, scale in table_parts(table, keys, profile):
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


def _verify_replica_content_on_fds(replica, directory, fds, receipt, headers, *, source_authentication=None):
    resource_check = getattr(source_authentication, "resource_check", None)
    release_pages = bool(getattr(source_authentication, "release_read_pages", False))
    page = os.sysconf("SC_PAGE_SIZE") if release_pages else 0
    hashes = receipt.get("shard_sha256")
    content = IncrementalSha256()
    for key in sorted(hashes if hashes else replica):
        path = directory / (key if hashes else replica[key])
        fd, signature = fds[path]
        if hashes:
            start, end = 0, signature[2]
            content = IncrementalSha256()
        else:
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
                    opened[path] = (stream, _RowHeader(stream.fileno(), path).layout)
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


def open_replica_descriptors(checkpoint, directory, *, source_authentication=None, inspected=None,
                             expected_binding=None, verify_content=False, file_backed_tables=None, profile=None):
    """Open replica shard descriptors and verify layout/binding on those exact held FDs."""
    checkpoint, directory = Path(checkpoint), Path(directory)
    snapshot = inspected or RowStoreFiles(checkpoint, file_backed_tables, profile, source_authentication)
    patterns, source = snapshot.patterns, snapshot.files
    replica_doc, index_sig = _read_checked_json(directory / "ngram.index.json")
    replica = _shards_from_table(replica_doc["weight_map"], directory, patterns)
    receipt, binding_sig = _read_checked_json(directory / "row-binding.json")
    if source.keys() != replica.keys():
        raise ValueError("n-gram replica tensor names differ from the checkpoint")
    if inspected is None:
        for name in sorted(set(source.values())):
            path = checkpoint / name
            info = source_authentication.file_stat(path) if source_authentication is not None else path.stat()
            snapshot.shards[path] = None, file_stat_signature(info)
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
            "0": {"map": source, "stat": {path.name: list(sig[1:]) for path, (_, sig) in snapshot.shards.items()}},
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
        headers = {path: _RowHeader(fd, path).layout for path, (fd, _) in fds.items()}
        validate_table_headers({k: header[k] for path, (header, _, _) in headers.items()
                                for k in snapshot.table_keys(replica, path.name, header)})
        if verify_content:
            _verify_replica_content_on_fds(replica, directory, fds, receipt, headers,
                                           source_authentication=source_authentication)
        for path, (fd, signature) in fds.items():
            if (file_stat_signature(os.fstat(fd)) != signature
                    or file_stat_signature(path.stat()) != signature):
                raise ValueError(f"n-gram replica changed during verification: {path}")
        snapshot.check()
        watched = ((directory / "ngram.index.json", index_sig), (directory / "row-binding.json", binding_sig))
        for meta_path, meta_sig in watched:
            if file_stat_signature(meta_path.stat()) != meta_sig:
                raise ValueError(f"n-gram replica metadata changed during verification: {meta_path}")
        owned.pop_all()
        return replica, receipt, fds, (*snapshot.watched, *watched)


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
