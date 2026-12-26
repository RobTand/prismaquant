"""Read the requested embedding rows from immutable safetensors files."""
from bisect import bisect_left
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from threading import Lock
import weakref

import torch
from torch import nn

from . import io_rs, ngram_source
from .file_identity import file_stat_signature
from .io_rs import pread_span as _pread_into
from .mapped_weights import DescriptorShardReader

_DRAW_BYTES = 2 << 30
_INACTIVE = "embedding prefetch requires an active draw cache"


def _row_ids(ids):
    if ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
        raise TypeError("embedding row IDs must be integers")
    return ids.detach().to(device="cpu", dtype=torch.int64)


def _close_fd_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


class _BoundDescriptor:
    """One verified read-only file descriptor shared by RowEmbedding parts."""
    __slots__ = ("path", "fd", "signature", "_finalizer", "__weakref__")

    def __init__(self, path: Path, fd: int, signature: tuple[int, int, int, int, int]):
        self.path = Path(path)
        self.fd = fd
        self.signature = signature
        self._finalizer = weakref.finalize(self, _close_fd_quietly, fd)

    def require_unchanged(self, *, phase: str = "after binding") -> int:
        if not self._finalizer.alive:
            raise RuntimeError(f"embedding shard descriptor is closed: {self.path}")
        try:
            held = file_stat_signature(os.fstat(self.fd))
            live = file_stat_signature(os.stat(self.path))
        except OSError as exc:
            raise RuntimeError(f"embedding shard changed {phase}: {self.path}") from exc
        if held != self.signature or live != self.signature:
            raise RuntimeError(f"embedding shard changed {phase}: {self.path}")
        return self.fd

    def close(self) -> None:
        self._finalizer()


def _bind_descriptor(path, fd, signature):
    try:
        return _BoundDescriptor(path, fd, signature)
    except BaseException:
        os.close(fd)
        raise


def _plane_spans(groups, rows, plane, width):
    previous = None
    for first, planes, lo, hi in groups:
        bound, base = planes[plane]
        for i in range(lo, hi):
            offset = base + (rows[i] - first) * width
            if bound is previous and offset == start + i * width - begin:
                continue
            if previous is not None:
                yield _pread_into((previous.fd, plane), range(begin, i * width), start)
            previous, begin, start = bound, i * width, offset
    if previous is not None:
        yield _pread_into((previous.fd, plane), range(begin, len(rows) * width), start)


class RowEmbedding(nn.Module):
    def __init__(self, shape, parts, *, device, dtype, handles=None, watched_metadata=(), scale_parts=None, submit_read=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = shape
        if any(type(n) is not int or n <= 0 for n in (self.num_embeddings, self.embedding_dim)):
            raise ValueError("embedding dimensions must be positive integers")
        parts = tuple(parts)
        scales = tuple(scale_parts) if scale_parts is not None else (None,) * len(parts)
        if not parts or len(parts) != len(scales):
            raise ValueError("expected nonempty embedding parts and one scale entry per part")
        # HF uses weight.device to place its hash IDs. The table has no resident storage.
        self.register_buffer("weight", torch.empty(0, dtype=dtype, device=device), persistent=False)
        self.ends = []
        self.parts = []
        self.source_dtype = self.scale_dtype = self.block_size = None
        self.scale_cols = 0
        self.tensor_names = set()
        self._draw_cache = None
        self._watched_metadata = tuple((Path(path), sig) for path, sig in watched_metadata)
        descriptors = []
        total = 0
        with ExitStack() as owned:
            readers, seen = {}, set()

            def span(raw_path, name):
                path = Path(raw_path)
                if (path, name) in seen:
                    raise ValueError("duplicate embedding part")
                seen.add((path, name))
                if path not in readers:
                    if handles is not None:
                        if path not in handles:
                            raise ValueError(f"unbound embedding shard descriptor: {path}")
                        bound = handles[path]
                        fd = bound.require_unchanged(phase="after binding")
                    else:
                        fd, _, signature = ngram_source._open_regular_fd(path)
                        bound = _bind_descriptor(path, fd, signature)
                        owned.callback(bound.close)
                    reader = DescriptorShardReader(fd, "pt")
                    bound.require_unchanged(phase="after binding")
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    readers[path] = (reader, bound)
                    descriptors.append(bound)
                reader, bound = readers[path]
                self.tensor_names.add(name)
                return bound, reader.tensor_span(name)

            for (path, name), scale in zip(parts, scales, strict=True):
                bound, (start, _, source_dtype, dims, code) = span(path, name)
                planes = [(bound, start)]
                sibling = name.removesuffix(".weight") + ".scale"
                if scale_parts is None and name.endswith(".weight") and sibling in readers[Path(path)][0].keys():
                    scale = path, sibling
                if self.parts and (scale is None) != (self.scale_dtype is None):
                    raise ValueError("cannot mix scaled and unscaled embedding parts")
                headers = {"table.weight": dict(dtype=code, shape=dims)}
                if scale is not None:
                    if scale[1] != sibling:
                        raise ValueError(f"wrong scale sibling for {name}")
                    scale_bound, (offset, _, _, shape, scale_code) = span(*scale)
                    headers["table.scale"] = dict(dtype=scale_code, shape=shape)
                    planes.append((scale_bound, offset))
                ngram_source.validate_table_headers(headers)
                if dims[1] != self.embedding_dim or self.source_dtype not in (None, source_dtype):
                    raise ValueError(f"invalid embedding shard {name}: {dims}, {source_dtype}")
                self.source_dtype = source_dtype
                if scale is not None:
                    self.scale_dtype = torch.float8_e8m0fnu
                    self.scale_cols = shape[1]
                    self.block_size = self.embedding_dim // self.scale_cols
                self.parts.append((total, planes))
                total += dims[0]
                self.ends.append(total)
            if total != self.num_embeddings:
                raise ValueError(f"embedding has {total} source rows, expected {self.num_embeddings}")
            self._descriptors = tuple(descriptors)
            self.require_unchanged(phase="after binding")
            owned.pop_all()

    def _require_watched_metadata_unchanged(self, *, phase: str = "after binding") -> None:
        for path, signature in self._watched_metadata:
            try:
                live = file_stat_signature(os.stat(path))
            except OSError as exc:
                raise RuntimeError(f"embedding metadata changed {phase}: {path}") from exc
            if live != signature:
                raise RuntimeError(f"embedding metadata changed {phase}: {path}")

    def require_unchanged(self, *, phase: str = "after binding") -> None:
        for bound in self._descriptors:
            bound.require_unchanged(phase=phase)
        self._require_watched_metadata_unchanged(phase=phase)

    def close(self) -> None:
        for bound in self._descriptors:
            bound.close()

    def _table_identity(self):
        files = tuple(sorted((bound.path, bound.signature) for bound in self._descriptors))
        return (files, frozenset(self.tensor_names), self.num_embeddings, self.embedding_dim,
                self.source_dtype, self.scale_dtype, self.scale_cols, self.block_size, self._watched_metadata)

    def _row_layout(self):
        yield self.embedding_dim, self.source_dtype
        if self.scale_cols:
            yield self.scale_cols, self.scale_dtype

    def _read_rows(self, unique):
        rows = unique.tolist()
        buffers = [torch.empty((len(rows), cols), dtype=dtype, device="cpu") for cols, dtype in self._row_layout()]
        groups = []
        lo = 0
        for (first, planes), end in zip(self.parts, self.ends):
            hi = bisect_left(rows, end, lo)
            if hi > lo:
                groups.append((first, planes, lo, hi))
                lo = hi
        touched = dict.fromkeys(bound for _, planes, _, _ in groups for bound, _ in planes)
        for bound in touched or self._descriptors:
            bound.require_unchanged(phase="after binding")
        try:
            if groups:
                spans = (span for plane, buf in enumerate(buffers)
                         for span in _plane_spans(groups, rows, plane, buf.size(1) * buf.element_size()))
                io_rs.pread_batch([buf.view(torch.uint8).numpy() for buf in buffers], spans)
        finally:
            for bound in touched:
                bound.require_unchanged(phase="during lookup")
            self._require_watched_metadata_unchanged(phase="during lookup")
        return buffers

    def _raw_rows(self, unique, cache, *, prefetch=False):
        if len(unique):
            for row in (unique[0].item(), unique[-1].item()):
                if not 0 <= row < self.num_embeddings:
                    raise IndexError(f"embedding row {row} outside [0, {self.num_embeddings})")
        if cache is None:
            return self._read_rows(unique)
        return cache.lookup(self, unique, prefetch)

    def draw_cache(self, *, max_bytes=_DRAW_BYTES):
        return row_embedding_draw_cache(self, max_bytes=max_bytes)

    def prefetch(self, ids):
        """Gather a tensor or iterable of ID tensors. Return False if the draw cannot fit."""
        cache = self._draw_cache
        if cache is None:
            raise RuntimeError(_INACTIVE)
        self._require_watched_metadata_unchanged(phase="after binding")
        if torch.is_tensor(ids):
            ids = _row_ids(ids)
        else:
            parts = [_row_ids(part).reshape(-1) for part in ids]
            ids = torch.cat(parts) if parts else torch.empty(0, dtype=torch.long, device="cpu")
        return self._raw_rows(torch.unique(ids, sorted=True), cache, prefetch=True) is not None

    def forward(self, ids, *, submit_read=None):
        """Accept the teacher's submit_read binding. Rust schedules every read."""
        cache = self._draw_cache
        self._require_watched_metadata_unchanged(phase="after binding")
        unique, inverse = torch.unique(_row_ids(ids), sorted=True, return_inverse=True)
        buffers = self._raw_rows(unique, cache)
        rows = buffers[0]
        if self.scale_cols:
            blocks = rows.to(ids.device).float().view(len(unique), self.scale_cols, self.block_size)
            blocks.mul_(buffers[1].to(ids.device).float().unsqueeze(-1))
            rows = blocks.view_as(rows)
        result = rows.to(ids.device, self.weight.dtype)[inverse.to(ids.device).reshape(-1)]
        return result.view(*ids.shape, self.embedding_dim)


class _DrawCache:
    """Keep sorted prefetch rows and exact replay batches under one byte limit."""

    def __init__(self, tables, max_bytes):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self.hits = self.misses = self.bytes_cached = 0
        self._entries = {table: (table._table_identity(), {}) for table in tables}
        self._lock = Lock()

    def _registered(self, table, prefetch):
        entry = self._entries.get(table)
        if entry is None and prefetch:
            raise RuntimeError(_INACTIVE)
        return entry

    @staticmethod
    def _from_draw(draw, unique, prefetch):
        ids, buffers = draw
        if torch.equal(ids, unique):
            return buffers
        if prefetch:
            raise ValueError("a different draw is already prefetched for this table")
        if len(unique) < len(ids):
            positions = torch.searchsorted(ids, unique)
            if positions[-1] < len(ids) and torch.equal(ids[positions], unique):
                return [buf.view(torch.uint8).index_select(0, positions).view(buf.dtype) for buf in buffers]
        return None

    def lookup(self, table, unique, prefetch):
        with self._lock:
            entry = self._registered(table, prefetch)
            if entry is not None:
                identity, batches = entry
                draw = batches.get(None)
        if entry is None or not len(unique):
            return table._read_rows(unique)
        if identity != table._table_identity():
            raise RuntimeError("embedding table identity changed during draw")

        cached = self._from_draw(draw, unique, prefetch) if draw else None
        if cached is None:
            key = unique.numpy().tobytes()
            size = unique.nbytes + len(unique) * sum(cols * dtype.itemsize for cols, dtype in table._row_layout())
            with self._lock:
                cached = batches.get(key)
                if cached is None and self._registered(table, prefetch) is not None:
                    self.misses += 1
                fits = self.bytes_cached + size <= self.max_bytes
        if cached is not None:
            table.require_unchanged(phase="during lookup")
            with self._lock:
                if self._registered(table, prefetch) is not None:
                    if prefetch and draw is None:
                        cached = self._promote(batches, key, unique)
                    self.hits += 1
            return cached

        if prefetch and not fits:
            table.require_unchanged()
            buffers = None
        else:
            buffers = table._read_rows(unique)
        with self._lock:
            if self._registered(table, prefetch) is None:
                return buffers
            if draw is None and None in batches:
                cached = self._from_draw(batches[None], unique, prefetch)
                if cached is not None:
                    return cached
            if key in batches:
                return self._promote(batches, key, unique) if prefetch else batches[key]
            if self.bytes_cached + size > self.max_bytes:
                return None if prefetch else buffers
            if prefetch:
                batches[None] = unique.clone(), buffers
            else:
                batches[key] = buffers
            self.bytes_cached += size
        return buffers

    def _promote(self, batches, key, unique):
        if None in batches:
            return self._from_draw(batches[None], unique, True)
        batches[None] = unique.clone(), batches.pop(key)
        return batches[None][1]


@contextmanager
def row_embedding_draw_cache(model_or_tables, *, max_bytes=_DRAW_BYTES):
    """Share one byte budget across the model's row tables for this draw."""
    modules = model_or_tables.modules() if isinstance(model_or_tables, nn.Module) else model_or_tables
    if isinstance(modules, Mapping):
        modules = modules.values()
    tables = {table for table in modules if isinstance(table, RowEmbedding)}
    if any(table._draw_cache is not None for table in tables):
        raise RuntimeError("embedding draw cache already active")
    cache = _DrawCache(tables, max_bytes)
    try:
        for table in tables:
            table._draw_cache = cache
        yield cache
    finally:
        with cache._lock:
            for table in tables:
                table._draw_cache = None
            cache._entries.clear()
            cache.bytes_cached = 0


def _check_row_source(directory, source_authentication, replica_binding):
    from .staged_tier_policy import policy_is_active

    if policy_is_active() or (source_authentication is not None and (
            not source_authentication.is_recording
            or (bool(directory) and replica_binding is None))):
        raise ValueError("embedding row reads require a file-backed checkpoint outside a sealed source window")
    if replica_binding is not None and not directory:
        raise ValueError("row replica binding requires a replica directory")


def _open_row_tables(owned, checkpoint, layout, paths, *, device, dtype, profile, patterns,
                     directory, source_authentication, replica_binding, submit_read=None, inspected=None):
    tables, receipt = {}, None
    watched = inspected.watched if inspected is not None else ()
    excluded = set(paths.values())
    with ExitStack() as replicas:
        if directory:
            directory = Path(directory)
            external, binding, fds, watched = ngram_source.open_replica_descriptors(
                checkpoint, directory, profile=profile, file_backed_tables=patterns, inspected=inspected,
                source_authentication=source_authentication, expected_binding=replica_binding,
                verify_content=(source_authentication is not None or replica_binding is not None))
            for fd, _ in fds.values():
                replicas.callback(os.close, fd)
            if paths.keys() != external.keys():
                raise ValueError("file-backed tables differ from the replica")
            paths = {key: directory / name for key, name in external.items()}
            excluded.update(map(str, fds))
            receipt = dict(binding, directory=str(directory))

        def part(key):
            path = Path(paths[key])
            if handles is not None and path not in handles:
                if directory:
                    fd, signature = fds[path]
                    fd = os.dup(fd)
                elif source_authentication is None:
                    fd, signature = inspected.take_descriptor(path)
                else:
                    fd, signature = source_authentication.dup_authenticated_descriptor(path)
                handles[path] = _bind_descriptor(path, fd, signature)
                owned.callback(handles[path].close)
                if not directory and inspected is not None and signature != inspected.shards[path][1]:
                    raise ValueError(f"embedding shard changed after inspection: {path}")
            return path, key

        for name, (shape, pairs) in layout.items():
            # Each table can close independently, even when two tables share a shard.
            handles = {} if directory or inspected is not None or source_authentication is not None else None
            table = RowEmbedding(shape, [part(w) for w, _ in pairs], device=device, dtype=dtype,
                                 scale_parts=[part(s) if s is not None else None for _, s in pairs],
                                 handles=handles, watched_metadata=watched, submit_read=submit_read)
            owned.callback(table.close)
            tables[name] = table
    return tables, receipt, frozenset(excluded)


def open_row_embeddings(checkpoint, *, device="cpu", dtype=torch.bfloat16, file_backed_tables=None, profile=None,
                        source_authentication=None, replica_dir=None, replica_binding=None) -> dict[str, RowEmbedding]:
    """Open the checkpoint's row tables without a model. The caller closes each table."""
    _check_row_source(replica_dir, source_authentication, replica_binding)
    checkpoint = Path(checkpoint)
    with ExitStack() as owned:
        with ExitStack() as held:
            source = ngram_source.RowStoreFiles(checkpoint, file_backed_tables, profile, source_authentication)
            stores = source.inspect(held)
            paths = {key: checkpoint / name for key, name in source.files.items()}
            layout = {name: ((s["rows"], s["dim"]), [(p["weight"], p["scale"]) for p in s["parts"]])
                      for name, s in stores.items()}
            tables, _, _ = _open_row_tables(
                owned, checkpoint, layout, paths, device=device, dtype=dtype, profile=profile, patterns=source.patterns,
                directory=replica_dir, source_authentication=source_authentication, replica_binding=replica_binding,
                inspected=source)
            source.check()
        for table in tables.values():
            table.require_unchanged()
        owned.pop_all()
        return tables


def bind_row_embeddings(checkpoint, profile, model, weight_shard, weight_ckpt, device, dtype, *,
                        source_authentication, replica_binding=None, submit_read=None, file_backed_tables=None, config=None):
    if config is None:
        config = getattr(model, "config", None)
    patterns = ngram_source.table_patterns(file_backed_tables, config, profile)
    if patterns is None and not getattr(profile, "file_backed_embedding", None):
        return frozenset()
    modules = dict(model.named_modules())
    tables = ngram_source.table_modules(modules, [profile.file_backed_embedding] if patterns is None else patterns,
                                        required=patterns is not None or replica_binding is not None)
    if not tables:
        return frozenset()
    if any(not isinstance(modules[name], nn.Embedding) for name in tables):
        raise ValueError("expected an embedding for each file-backed table")
    directory = os.environ.get("PRISMAQUANT_NGRAM_DIR")
    _check_row_source(directory, source_authentication, replica_binding)
    layout, consumed = {}, set()
    for table in sorted(tables):
        keys = {key for key in weight_shard if key.startswith(table + ".")}
        pairs = ngram_source.table_parts(table, keys, profile)
        layout[table] = modules[table].weight.shape, [(weight_ckpt[w], weight_ckpt[s] if s else None) for w, s in pairs]
        consumed.update(keys)
    if patterns and consumed != ngram_source.table_tensors(weight_shard, patterns).keys():
        raise ValueError("file-backed checkpoint tables differ from the model")
    paths = {weight_ckpt[key]: weight_shard[key] for key in consumed}
    with ExitStack() as owned:
        bound_tables, receipt, excluded = _open_row_tables(
            owned, checkpoint, layout, paths, device=device, dtype=dtype, profile=profile, patterns=patterns,
            directory=directory, source_authentication=source_authentication, replica_binding=replica_binding,
            submit_read=submit_read)
        if receipt is not None:
            model._prismaquant_ngram_source = receipt
        for table, row_table in bound_tables.items():
            model.set_submodule(table, row_table)
        for key in consumed:
            del weight_ckpt[key], weight_shard[key]
        owned.pop_all()
    return excluded
