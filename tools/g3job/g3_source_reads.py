"""Read the source tensors that the requested G3 arms retain."""
import json
import math
import os
from pathlib import Path
import struct
import threading

import torch
from safetensors import safe_open
from safetensors.torch import _TYPES

from g3_arms import ARMS, plan_arms, source_indices


def shard_header(path, *, with_size=False):
    from g3_lib import read_range
    size = os.stat(path).st_size
    prefix = read_range(str(path), 0, 8)
    n = struct.unpack("<Q", prefix)[0]
    if n > 100_000_000 or n > size - 8:
        raise ValueError(f"{path}: invalid safetensors header length")
    raw = read_range(str(path), 8, n)
    entries = {}
    for name, row in json.loads(raw).items():
        if name == '__metadata__':
            continue
        start, end = row['data_offsets']
        dtype, shape = _TYPES[row['dtype']], row['shape']
        length = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if start < 0 or end - start != length or end + 8 + n > size:
            raise ValueError(f'{path}: corrupt tensor extent {name}')
        entries[name] = {'offset': 8 + n + start, 'bytes': length, 'dtype': dtype, 'shape': shape}
    return (entries, n) if with_size else entries


class SourceReads:
    def __init__(self, model, arms, by_layer):
        plan, _ = plan_arms(arms, by_layer)
        self.model = Path(model)
        from g3_residency import read_g3_input
        self.weight_map = json.loads(read_g3_input(self.model / "model.safetensors.index.json"))["weight_map"]
        headers = {s: shard_header(self.model / s, with_size=True) for s in dict.fromkeys(self.weight_map.values())}
        self.entries = {s: h[0] for s, h in headers.items()}
        self.header_sizes = {s: h[1] for s, h in headers.items()}
        candidates, retained = set(), set()
        for layer, rows in by_layer.items():
            needed = set(source_indices(arms, rows))
            decoded = set(plan[layer][0]["decode"])
            for i, row in enumerate(rows):
                name = row['qname'] + '.weight'
                if name not in self.weight_map:
                    continue
                shape = self.entries[self.weight_map[name]][name]['shape']
                complete = all(row.get(ARMS[arm][0] + '_rendered_shape') == shape
                               for arm in arms if ARMS[arm][0] is not None)
                if i not in needed and i in decoded and complete:
                    candidates.add(name)
                else:
                    retained.add(name)
        self.omitted = candidates - retained
        self.stats = {'omitted_tensors': 0, 'omitted_bytes': 0, 'source_tensors': 0, 'source_bytes': 0}
        self.lock = threading.Lock()

    def open(self, path, *, source_authentication=None, **kwargs):
        if source_authentication is not None:
            def factory(fd, **options):
                return _SourceOpen(self, path, options, descriptor=fd)
            return source_authentication.safe_open(factory, path, **kwargs)
        return _SourceOpen(self, path, kwargs)

    def install(self):
        from prismaquant import layer_streaming
        layer_streaming._source_safe_open = self.open
        layer_streaming._source_json = self.read_json

    def read_json(self, path, source_authentication=None):
        if source_authentication is not None:
            return source_authentication.read_json(path)
        from g3_residency import read_g3_input
        return json.loads(read_g3_input(path))


class _SourceOpen:
    def __init__(self, reads, path, kwargs, *, descriptor=None):
        if isinstance(path, int):
            raise TypeError("G3 source reads require the declared shard path")
        self.reads, self.path, self.kwargs = reads, path, kwargs
        self.descriptor = descriptor
        self.original = None
        self.header = reads.entries.get(os.path.relpath(path, reads.model))
        if descriptor is not None:
            reader = self._source_reader()
            self.header = {}
            for name in reader.keys():
                start, end, _, shape, code = reader.tensor_span(name)
                self.header[name] = dict(offset=start, bytes=end-start, dtype=_TYPES[code], shape=list(shape))
        elif self.header is None:
            self.header = shard_header(path)

    @property
    def header_digest(self):
        return self._source_reader().header_digest

    def _source_reader(self):
        if self.original is None:
            if self.descriptor is None:
                self.original = safe_open(self.path, **self.kwargs)
            else:
                from prismaquant.mapped_weights import DescriptorShardReader
                self.original = DescriptorShardReader(self.descriptor, **self.kwargs)
            self.original.__enter__()
        return self.original

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.original is not None:
            self.original.__exit__(*exc)

    def keys(self):
        return self.header.keys()

    def get_tensor(self, name):
        entry = self.header[name]
        omitted = name in self.reads.omitted
        with self.reads.lock:
            key = 'omitted' if omitted else 'source'
            self.reads.stats[key + '_tensors'] += 1
            self.reads.stats[key + '_bytes'] += entry['bytes']
        if omitted:
            return torch.empty(entry['shape'], dtype=entry['dtype'], device=self.kwargs.get('device', 'cpu'))
        from g3_residency import staged_range
        raw = staged_range(self.path, entry['offset'], entry['bytes'])
        if raw is not None:
            return torch.frombuffer(raw, dtype=entry["dtype"]).reshape(entry["shape"]).to(self.kwargs.get("device", "cpu"))
        return self._source_reader().get_tensor(name)
