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
    def __init__(self, shape, parts, *, device, dtype, handles=None, watched_metadata=()):
        super().__init__()
        self.num_embeddings, self.embedding_dim = shape
        # HF uses weight.device to place its hash IDs. The table has no resident storage.
        self.register_buffer("weight", torch.empty(0, dtype=dtype, device=device), persistent=False)
        self.ends = []
        self.parts = []
        self.source_dtype = None
        self._watched_metadata = tuple((Path(path), sig) for path, sig in watched_metadata)
        descriptors = []
        total = 0
        with ExitStack() as owned:
            readers = {}
            for raw_path, name in parts:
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
                start, _, source_dtype, dims, _ = reader.tensor_span(name)
                if (len(dims) != 2 or dims[1] != self.embedding_dim or dims[0] < 1
                        or source_dtype not in (torch.bfloat16, torch.float16, torch.float32)
                        or self.source_dtype not in (None, source_dtype)):
                    raise ValueError(f"invalid embedding shard {name}: {dims}, {source_dtype}")
                self.source_dtype = source_dtype
                self.parts.append((bound, start, total))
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
        payload = memoryview(rows.view(torch.uint8).numpy()).cast("B") if rows.numel() else None
        row_bytes = self.embedding_dim * rows.element_size()
        reads = defaultdict(list)
        for i, row in enumerate(unique.tolist()):
            if not 0 <= row < self.num_embeddings:
                raise IndexError(f"embedding row {row} outside [0, {self.num_embeddings})")
            bound, start, first = self.parts[bisect_right(self.ends, row)]
            spans = reads[bound]
            offset = start + (row - first) * row_bytes
            if spans and spans[-1][1] == i and spans[-1][2] + (i - spans[-1][0]) * row_bytes == offset:
                spans[-1] = (spans[-1][0], i + 1, spans[-1][2])
            else:
                spans.append((i, i + 1, offset))

        def read_shard(bound, requests):
            fd = bound.require_unchanged(phase="after binding")
            for begin, end, offset in requests:
                _pread_into(fd, payload[begin * row_bytes:end * row_bytes], offset)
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
        return rows.to(ids.device, self.weight.dtype)[inverse.to(ids.device)]


def bind_row_embeddings(checkpoint, profile, model, weight_shard, weight_ckpt, device, dtype, *, source_authentication, replica_binding=None):
    from .staged_tier_policy import policy_is_active

    tables = [(name, module) for name, module in model.named_modules()
              if name.endswith(profile.file_backed_embedding) and isinstance(module, nn.Embedding)]
    if not tables:
        return frozenset()
    directory = os.environ.get("PRISMAQUANT_NGRAM_DIR")
    if policy_is_active() or (source_authentication is not None and (
            not source_authentication.is_recording
            or (bool(directory) and replica_binding is None))):
        raise ValueError("Qwen4 embedding row reads require a file-backed checkpoint outside a sealed source window")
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
                expected_binding=replica_binding,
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
            model._prismaquant_ngram_source = {**binding, "directory": str(directory)}
        elif source_authentication is not None:
            handles = {}
        bound_tables = []
        for table, embedding in tables:
            names = [table + ".weight"] if table + ".weight" in weight_shard else [
                f"{table}.{suffix}" for suffix in profile.embedding_shards()]
            if set(names) != {key for key in weight_shard if key.startswith(table + ".")}:
                raise ValueError(f"incomplete or extra embedding shards for {table}")
            parts = []
            for key in names:
                name = weight_ckpt.pop(key)
                path = weight_shard.pop(key)
                excluded.add(path)
                if directory:
                    replica_path = directory / external[name]
                    excluded.add(str(replica_path))
                    parts.append((replica_path, name))
                else:
                    shard_path = Path(path)
                    if source_authentication is not None and shard_path not in handles:
                        dup_fd, sig = source_authentication.dup_authenticated_descriptor(shard_path)
                        bound = _BoundDescriptor(shard_path, dup_fd, sig)
                        owned.callback(bound.close)
                        handles[shard_path] = bound
                    parts.append((shard_path, name))
            row_table = RowEmbedding(
                embedding.weight.shape, parts, device=device, dtype=dtype,
                handles=handles, watched_metadata=watched_metadata)
            model.set_submodule(table, row_table)
            bound_tables.append(row_table)
        if handles is not None:
            used = {bound for row_table in bound_tables for bound in row_table._descriptors}
            for bound in handles.values():
                if bound not in used:
                    bound.close()
        owned.pop_all()
    return frozenset(excluded)
