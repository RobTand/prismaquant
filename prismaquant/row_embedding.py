"""Read the requested embedding rows from immutable safetensors files."""
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import wait
from contextlib import ExitStack
import os
from pathlib import Path
import stat
import weakref

import torch
from torch import nn

from .file_identity import file_stat_signature
from .mapped_weights import DescriptorShardReader
from .ngram_source import table_modules, table_patterns, table_tensors, validate_table_headers
from .residency_shard_reader import _pread_into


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


def _open_bound_descriptor(path: Path) -> _BoundDescriptor:
    path = Path(path)
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"embedding shard is not a regular file: {path}")
        signature = file_stat_signature(info)
        if file_stat_signature(os.stat(path)) != signature:
            raise RuntimeError(f"embedding shard changed while opening: {path}")
    except BaseException:
        os.close(fd)
        raise
    return _BoundDescriptor(path, fd, signature)


class RowEmbedding(nn.Module):
    def __init__(self, shape, parts, *, device, dtype, handles=None, watched_metadata=(), scale_parts=None, submit_read=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = shape
        # HF uses weight.device to place its hash IDs. The table has no resident storage.
        self.register_buffer("weight", torch.empty(0, dtype=dtype, device=device), persistent=False)
        self.ends = []
        self.parts = []
        self.source_dtype = self.scale_dtype = self.block_size = None
        self.scale_cols = 0
        self.tensor_names = set()
        self._submit_read = submit_read
        self._watched_metadata = tuple((Path(path), sig) for path, sig in watched_metadata)
        descriptors = []
        total = 0
        with ExitStack() as owned:
            readers = {}

            def span(raw_path, name):
                path = Path(raw_path)
                if path not in readers:
                    if handles is not None:
                        if path not in handles:
                            raise ValueError(f"unbound embedding shard descriptor: {path}")
                        bound = handles[path]
                        fd = bound.require_unchanged(phase="after binding")
                    else:
                        bound = _open_bound_descriptor(path)
                        owned.callback(bound.close)
                        fd = bound.fd
                    reader = DescriptorShardReader(fd, "pt")
                    bound.require_unchanged(phase="after binding")
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    readers[path] = (reader, bound)
                    descriptors.append(bound)
                reader, bound = readers[path]
                self.tensor_names.add(name)
                return bound, reader.tensor_span(name)

            parts = tuple(parts)
            scales = scale_parts if scale_parts is not None else [None] * len(parts)
            for (path, name), scale in zip(parts, scales, strict=True):
                bound, (start, _, source_dtype, dims, code) = span(path, name)
                planes = [(bound, start)]
                sibling = name.removesuffix(".weight") + ".scale"
                if scale_parts is None and name.endswith(".weight") and sibling in readers[Path(path)][0].keys():
                    scale = path, sibling
                headers = {"table.weight": dict(dtype=code, shape=dims)}
                if scale is not None:
                    if scale[1] != sibling:
                        raise ValueError(f"wrong scale sibling for {name}")
                    scale_bound, (offset, _, _, shape, scale_code) = span(*scale)
                    headers["table.scale"] = dict(dtype=scale_code, shape=shape)
                    planes.append((scale_bound, offset))
                validate_table_headers(headers)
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
                raise RuntimeError(f"embedding replica metadata changed {phase}: {path}") from exc
            if live != signature:
                raise RuntimeError(f"embedding replica metadata changed {phase}: {path}")

    def require_unchanged(self, *, phase: str = "after binding") -> None:
        for bound in self._descriptors:
            bound.require_unchanged(phase=phase)
        self._require_watched_metadata_unchanged(phase=phase)

    def close(self) -> None:
        for bound in self._descriptors:
            bound.close()

    def forward(self, ids, *, submit_read=None):
        self._require_watched_metadata_unchanged(phase="after binding")
        unique, inverse = torch.unique(ids.detach().cpu(), sorted=True, return_inverse=True)
        rows = torch.empty((len(unique), self.embedding_dim), dtype=self.source_dtype, device="cpu")
        submit_read = submit_read or self._submit_read
        buffers = [rows]
        if self.scale_cols:
            buffers.append(torch.empty((len(unique), self.scale_cols), dtype=self.scale_dtype, device="cpu"))
        widths = [buf.size(1) * buf.element_size() for buf in buffers]
        reads = defaultdict(list)
        for i, row in enumerate(unique.tolist()):
            if not 0 <= row < self.num_embeddings:
                raise IndexError(f"embedding row {row} outside [0, {self.num_embeddings})")
            first, planes = self.parts[bisect_right(self.ends, row)]
            for plane, (bound, start) in enumerate(planes):
                spans = reads[bound, plane]
                width = widths[plane]
                offset = start + (row - first) * width
                if spans and spans[-1][1] == i and spans[-1][2] + (i - spans[-1][0]) * width == offset:
                    spans[-1] = (spans[-1][0], i + 1, spans[-1][2])
                else:
                    spans.append((i, i + 1, offset))

        def read_shard(key, requests):
            bound, plane = key
            width = widths[plane]
            payload = memoryview(buffers[plane].view(torch.uint8).numpy()).cast("B")
            fd = bound.require_unchanged(phase="after binding")
            for begin, end, offset in requests:
                _pread_into(fd, payload[begin * width:end * width], offset)
            bound.require_unchanged(phase="during lookup")

        if not reads:
            self.require_unchanged(phase="after binding")
        elif len(reads) > 1 and submit_read is not None:
            submitted = []
            try:
                for bound, requests in reads.items():
                    submitted.append(submit_read(read_shard, bound, requests))
            finally:
                wait(submitted)
            for job in submitted:
                job.result()
        else:
            for bound, requests in reads.items():
                read_shard(bound, requests)
        self._require_watched_metadata_unchanged(phase="during lookup")
        if self.scale_cols:
            blocks = rows.to(ids.device).float().view(len(unique), self.scale_cols, self.block_size)
            blocks.mul_(buffers[1].to(ids.device).float().unsqueeze(-1))
            rows = blocks.view_as(rows)
        return rows.to(ids.device, self.weight.dtype)[inverse.to(ids.device)]


def bind_row_embeddings(checkpoint, profile, model, weight_shard, weight_ckpt, device, dtype, *,
                        source_authentication, replica_binding=None, submit_read=None, file_backed_tables=None, config=None):
    from .staged_tier_policy import policy_is_active

    if config is None:
        config = getattr(model, "config", None)
    patterns = table_patterns(file_backed_tables, config, profile)
    if patterns is None and not getattr(profile, "file_backed_embedding", None):
        return frozenset()
    modules = dict(model.named_modules())
    tables = table_modules(modules, [profile.file_backed_embedding] if patterns is None else patterns,
                           required=patterns is not None or replica_binding is not None)
    if not tables:
        return frozenset()
    if any(not isinstance(modules[name], nn.Embedding) for name in tables):
        raise ValueError("expected an embedding for each file-backed table")
    directory = os.environ.get("PRISMAQUANT_NGRAM_DIR")
    if policy_is_active() or (source_authentication is not None and (
            not source_authentication.is_recording
            or (bool(directory) and replica_binding is None))):
        raise ValueError("embedding row reads require a file-backed checkpoint outside a sealed source window")
    if replica_binding is not None and not directory:
        raise ValueError("row replica binding requires PRISMAQUANT_NGRAM_DIR")
    excluded = set()
    with ExitStack() as owned:
        handles = None
        watched_metadata = ()
        if directory:
            from .ngram_source import open_replica_descriptors
            directory = Path(directory)
            external, binding, raw_fds, watched_metadata = open_replica_descriptors(
                Path(checkpoint), directory,
                source_authentication=source_authentication,
                expected_binding=replica_binding, file_backed_tables=patterns,
                verify_content=(source_authentication is not None or replica_binding is not None))
            handles = {}
            try:
                for rep_path, (fd, sig) in raw_fds.items():
                    bound = _BoundDescriptor(rep_path, fd, sig)
                    owned.callback(bound.close)
                    handles[rep_path] = bound
            except BaseException:
                for rep_path, (fd, _) in raw_fds.items():
                    if rep_path not in handles:
                        _close_fd_quietly(fd)
                raise
        elif source_authentication is not None:
            handles = {}
        bound_tables = {}
        consumed = set()

        def part(key):
            name, path = weight_ckpt[key], weight_shard[key]
            consumed.add(key)
            excluded.add(path)
            if directory:
                replica_path = directory / external[name]
                excluded.add(str(replica_path))
                return replica_path, name
            shard_path = Path(path)
            if source_authentication is not None and shard_path not in handles:
                dup_fd, sig = source_authentication.dup_authenticated_descriptor(shard_path)
                bound = _BoundDescriptor(shard_path, dup_fd, sig)
                owned.callback(bound.close)
                handles[shard_path] = bound
            return shard_path, name

        for table in sorted(tables):
            names = [table + ".weight"] if table + ".weight" in weight_shard else [
                f"{table}.{suffix}" for suffix in getattr(profile, "embedding_shards", tuple)()]
            scales = [key.removesuffix(".weight") + ".scale" for key in names]
            keys = {key for key in weight_shard if key.startswith(table + ".")}
            if not names or keys not in (set(names), set(names + scales)):
                raise ValueError(f"incomplete or extra embedding shards for {table}")
            row_table = RowEmbedding(
                modules[table].weight.shape, [part(key) for key in names], device=device, dtype=dtype,
                scale_parts=[part(key) if key in keys else None for key in scales],
                handles=handles, watched_metadata=watched_metadata, submit_read=submit_read)
            owned.callback(row_table.close)
            bound_tables[table] = row_table
        if patterns and consumed != table_tensors(weight_shard, patterns).keys():
            raise ValueError("file-backed checkpoint tables differ from the model")
        if directory:
            if {weight_ckpt[key] for key in consumed} != external.keys():
                raise ValueError("file-backed tables differ from the replica")
            model._prismaquant_ngram_source = {**binding, "directory": str(directory)}
        for table, row_table in bound_tables.items():
            model.set_submodule(table, row_table)
        for key in consumed:
            del weight_ckpt[key], weight_shard[key]
        owned.pop_all()
    return frozenset(excluded)
