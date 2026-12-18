"""Publish encoded EXL3 entries and decode them through the same read-only pool as Stage 1."""
import json

from .digests import DIRECT_ASCII_STRICT as codec
from .exl3_pool import SCHEMA, CacheKey, Exl3Reader, _safetensors_metadata, decode_linear_tensors


class Exl3Cache(Exl3Reader):
    @staticmethod
    def metadata(key, meta=None):
        return dict(schema=SCHEMA, key=key.text()) | ({} if meta is None else {"meta": codec.text(meta)})

    def put_tensors(self, key, tensors, meta=None):
        import numpy  # noqa: F401 -- safetensors.torch.save converts each tensor through numpy.
        import torch  # noqa: F401 -- safetensors.torch imports torch at runtime.
        from safetensors.torch import save
        return self.put_bytes(key, save(tensors, metadata=self.metadata(key, meta)))

    def put_bytes(self, key, payload):
        """Publish a whole safetensors file bound to ``key`` and return its pin record.

        An entry with the same key and size is kept. Another entry at the path refuses."""
        from pathlib import Path
        from .cost_stage_checkpoint import publish_new_bytes

        if _safetensors_metadata(lambda offset, size: payload[offset:offset + size], len(payload), key, key.path) is None:
            raise ValueError("payload metadata does not bind this cache key")
        if publish_new_bytes(Path(self.pool, key.path), payload, nofollow=True):
            return dict(path=key.path, size=len(payload))
        pin = self.get(key, size=len(payload))
        if pin is None:
            raise ValueError(f"{key.path} holds a different EXL3 cache entry")
        return pin

    def load_tensors(self, key, *, size=None):
        entry = self.read_tensors(key, size=size)
        if entry is None:
            return None
        _, tensors, meta = entry
        return tensors, json.loads(meta["meta"]) if "meta" in meta else None

    def decode_linear(self, key, in_features, out_features, *, size=None, dtype=None, device=None, backend=None):
        entry = self.load_tensors(key, size=size)
        if entry is None:
            raise FileNotFoundError(key.path)
        return decode_linear_tensors(entry[0], in_features, out_features, key.rate, dtype=dtype, device=device,
                                     backend=backend, exl3_version=key.exl3_version)
