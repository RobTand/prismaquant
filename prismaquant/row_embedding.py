"""Read the requested embedding rows from immutable safetensors files."""
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import wait
from contextlib import ExitStack
import os
from pathlib import Path

import torch
from torch import nn

from .file_identity import file_stat_signature
from .mapped_weights import DescriptorShardReader
from .residency_shard_reader import _pread_into


class RowEmbedding(nn.Module):
    def __init__(self, shape, parts, *, device, dtype):
        super().__init__()
        self.num_embeddings, self.embedding_dim = shape
        # HF uses weight.device to place its hash IDs. The table has no resident storage.
        self.register_buffer("weight", torch.empty(0, dtype=dtype, device=device), persistent=False)
        self.ends = []
        self.parts = []
        self.source_dtype = None
        total = 0
        with ExitStack() as stack:
            readers = {}
            for path, name in parts:
                if path not in readers:
                    source = stack.enter_context(open(path, "rb", buffering=0))
                    readers[path] = (DescriptorShardReader(source.fileno(), "pt"),
                                     file_stat_signature(os.fstat(source.fileno())))
                reader, signature = readers[path]
                start, _, source_dtype, dims, _ = reader.tensor_span(name)
                if (len(dims) != 2 or dims[1] != self.embedding_dim or dims[0] < 1
                        or source_dtype not in (torch.bfloat16, torch.float16, torch.float32)
                        or self.source_dtype not in (None, source_dtype)):
                    raise ValueError(f"invalid embedding shard {name}: {dims}, {source_dtype}")
                self.source_dtype = source_dtype
                self.parts.append((path, signature, start, total))
                total += dims[0]
                self.ends.append(total)
        if total != self.num_embeddings:
            raise ValueError(f"embedding has {total} source rows, expected {self.num_embeddings}")

    def forward(self, ids, *, submit_read=None):
        unique, inverse = torch.unique(ids.detach().cpu(), sorted=True, return_inverse=True)
        rows = torch.empty((len(unique), self.embedding_dim), dtype=self.source_dtype, device="cpu")
        payload = memoryview(rows.view(torch.uint8).numpy()).cast("B") if rows.numel() else None
        row_bytes = self.embedding_dim * rows.element_size()
        reads = defaultdict(list)
        for i, row in enumerate(unique.tolist()):
            if not 0 <= row < self.num_embeddings:
                raise IndexError(f"embedding row {row} outside [0, {self.num_embeddings})")
            path, signature, start, first = self.parts[bisect_right(self.ends, row)]
            spans = reads[path, signature]
            offset = start + (row - first) * row_bytes
            if spans and spans[-1][1] == i and spans[-1][2] + (i - spans[-1][0]) * row_bytes == offset:
                spans[-1] = (spans[-1][0], i + 1, spans[-1][2])
            else:
                spans.append((i, i + 1, offset))
        def read_shard(path, signature, requests):
            with open(path, "rb", buffering=0) as source:
                fd = source.fileno()
                if file_stat_signature(os.fstat(fd)) != signature:
                    raise RuntimeError(f"embedding shard changed after binding: {path}")
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                for begin, end, offset in requests:
                    _pread_into(fd, payload[begin * row_bytes:end * row_bytes], offset)
                if file_stat_signature(os.fstat(fd)) != signature:
                    raise RuntimeError(f"embedding shard changed during lookup: {path}")
        if len(reads) > 1 and submit_read is not None:
            submitted = []
            try:
                for binding, requests in reads.items():
                    submitted.append(submit_read(read_shard, *binding, requests))
            finally:
                wait(submitted)
            for job in submitted:
                job.result()
        else:
            for binding, requests in reads.items():
                read_shard(*binding, requests)
        return rows.to(ids.device, self.weight.dtype)[inverse.to(ids.device)]


def bind_row_embeddings(checkpoint, profile, model, weight_shard, weight_ckpt, device, dtype, *, source_authentication, replica_binding=None):
    from .staged_tier_policy import policy_is_active

    tables = [(name, module) for name, module in model.named_modules()
              if name.endswith(profile.file_backed_embedding) and isinstance(module, nn.Embedding)]
    if not tables:
        return frozenset()
    directory = os.environ.get("PRISMAQUANT_NGRAM_DIR")
    if policy_is_active() or (source_authentication is not None and not (
            source_authentication.is_recording and directory and replica_binding)):
        raise ValueError("Qwen4 embedding row reads require a file-backed checkpoint outside a sealed source window")
    if directory:
        from .ngram_source import open_replica
        directory = Path(directory)
        external, binding = open_replica(Path(checkpoint), directory)
        if replica_binding is not None and replica_binding != binding:
            raise ValueError("row replica differs from authenticated campaign binding")
        model._prismaquant_ngram_source = {**binding, "directory": str(directory)}
    excluded = set()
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
                path = directory / external[name]
            parts.append((path, name))
        model.set_submodule(table, RowEmbedding(embedding.weight.shape, parts, device=device, dtype=dtype))
    return frozenset(excluded)
