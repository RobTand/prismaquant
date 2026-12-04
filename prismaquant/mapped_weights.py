"""Read CPU tensor storage through private mappings of held files."""
from __future__ import annotations

from collections.abc import Callable
from inspect import signature
import os

import torch

from .contract_checks import strict_json_loads
from .io_buffers import MemoryViewReader, private_file_view
from .safetensors_header import read_descriptor_header


def load_mapped_weights(raw):
    """Feed the sealed file's private storage to Torch's weights-only ZIP loader."""
    from torch import serialization

    with os.fdopen(raw.dup_sealed_fd(), "rb") as held:
        view = private_file_view(held.fileno(), raw.size) if raw.size else memoryview(b"")
    with MemoryViewReader(view, max_copy_bytes=raw.size) as reader:
        if not serialization._is_zipfile(reader):
            raise RuntimeError("PWC mapped weights require a torch.save ZIP archive")
        with serialization._open_zipfile_reader(reader) as archive:
            if serialization._is_torchscript_zip(archive):
                raise RuntimeError("PWC weights-only loading refuses TorchScript archives")
            # Do not call view.release(): Torch retains this view to keep the mapping alive.
            storage = torch.frombuffer(view, dtype=torch.uint8).untyped_storage()
            # Newer Torch also uses this keyword for sparse-storage validation.
            options = {"weights_only": True} if "weights_only" in signature(serialization._load).parameters else {}
            return serialization._load(archive, "cpu", serialization._weights_only_unpickler,
                                       overall_storage=storage, encoding="utf-8", **options)


try:
    # safetensors' own dtype table, so the reader reads the format's spelling
    # rather than asserting one of its own. Without it no tensor is served
    # from the stage; a hand-rolled table would drift silently.
    from safetensors.torch import _TYPES as _SAFETENSORS_DTYPES
except ImportError:  # pragma: no cover - a safetensors that moved the table
    _SAFETENSORS_DTYPES = None

# The Rust reader also recognizes packed formats absent from safetensors.torch._TYPES.
_EXTRA_DTYPE_BITS = {"F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "F8_E8M0": 8}


def _checked_shard_span(row, base, size, *, native=False):
    if type(row) is not dict or type(row.get("dtype")) is not str:
        return None
    code = row["dtype"]
    dtype = _SAFETENSORS_DTYPES.get(code)
    bits = dtype.itemsize * 8 if dtype is not None else (_EXTRA_DTYPE_BITS.get(code) if native else None)
    offsets, shape = row.get("data_offsets"), row.get("shape")
    if (bits is None or type(offsets) is not list or len(offsets) != 2
            or type(shape) is not list
            or any(type(dim) is not int or not 0 <= dim < 2**64 for dim in shape)):
        return None
    begin, end = offsets
    if (type(begin) is not int or type(end) is not int
            or not 0 <= begin <= end <= size - base):
        return None
    count = 1
    for dim in shape:
        count *= dim
        if count >= 2**64:
            return None
    if count * bits != (end - begin) * 8 or count * bits >= 2**64:
        return None
    return base + begin, base + end, dtype, tuple(shape)


class _ShardSlice:
    """Serve shape and dtype from the header until an index requests bytes."""

    def __init__(self, read, dtype, shape):
        self._read = read
        self._dtype = dtype
        self._shape = tuple(shape)

    def get_shape(self):
        return list(self._shape)

    def get_dtype(self):
        return self._dtype

    def __getitem__(self, index):
        return self._read(index)


class DescriptorShardReader:
    """PyTorch safetensors on a borrowed FD with owned or private mapped storage."""

    def __init__(self, fd, framework, device="cpu", *, own_cpu_bytes=False,
                 verify_bytes: Callable[[str, bytearray], None] | None = None,
                 consume_header: Callable[[bytes, bytes], None] | None = None):
        if framework not in ("pt", "pytorch"):
            raise ValueError("capture source requires a PyTorch safetensors reader")

        def decode(blob):
            return strict_json_loads(blob.decode("utf-8"), duplicate=ValueError, constant=ValueError)

        self._verify_bytes = verify_bytes
        self._own_cpu_bytes = own_cpu_bytes
        header, base, size = read_descriptor_header(fd, loads=decode, consume=consume_header)
        self._metadata = header.pop("__metadata__", None)
        if self._metadata is not None and (type(self._metadata) is not dict
                or any(type(v) is not str for v in self._metadata.values())):
            raise ValueError("invalid safetensors metadata")
        self._spans = {}
        for name, row in header.items():
            span = _checked_shard_span(row, base, size, native=True)
            if span is None:
                raise ValueError(f"invalid safetensors span for {name}")
            self._spans[name] = (*span, row["dtype"])
        cursor = base
        for start, end, *_ in sorted(self._spans.values(), key=lambda span: span[:2]):
            if cursor != start:
                raise ValueError("safetensors data offsets must cover the payload exactly")
            cursor = end
        if cursor != size:
            raise ValueError("safetensors payload length differs from its header")
        self._fd, self._size, self._device = fd, size, device
        self._mapping = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self._fd = self._mapping = None

    def keys(self):
        return sorted(self._spans)

    def metadata(self):
        return None if self._metadata is None else dict(self._metadata)

    def tensor_span(self, name):
        """Return the byte bounds, Torch dtype, shape, and safetensors dtype from the header."""
        return self._spans[name]

    def get_slice(self, name):
        _, _, _, shape, code = self.tensor_span(name)
        return _ShardSlice(lambda index: self._read(name, index), code, shape)

    def get_tensor(self, name):
        return self._read(name, Ellipsis)

    def _read(self, name, index):
        start, end, dtype, shape, code = self.tensor_span(name)
        if dtype is None:
            if code == "F4" and shape and shape[-1] % 2 == 0:
                dtype = getattr(torch, "float4_e2m1fn_x2", None)
                shape = (*shape[:-1], shape[-1] // 2)
            elif code == "F8_E8M0":
                dtype = getattr(torch, "float8_e8m0fnu", None)
            if dtype is None:
                raise ValueError(f"PyTorch cannot decode {code} with shape {shape}")
        if self._own_cpu_bytes:
            raw = bytearray(end - start)
            with memoryview(raw) as view:
                done = 0
                while done < len(raw):
                    moved = os.preadv(self._fd, [view[done:done + 16 * 1024**2]], start + done)
                    if moved <= 0:
                        raise OSError("source shard ended before the tensor's bytes")
                    done += moved
            if self._verify_bytes is not None:
                self._verify_bytes(name, raw)
            tensor = (torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(shape)
                      if raw else torch.empty(shape, dtype=dtype))
        elif start == end:
            tensor = torch.empty(shape, dtype=dtype)
        else:
            # Torch retains self._mapping until the last storage alias dies; never call .release() on it.
            if self._mapping is None:
                self._mapping = private_file_view(self._fd, self._size)
            tensor = torch.frombuffer(self._mapping, dtype=torch.uint8, offset=start, count=end - start)
            tensor = tensor.view(dtype).reshape(shape)
        if index is not Ellipsis:
            tensor = tensor[index]
            if self._own_cpu_bytes and tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
                tensor = tensor.clone()
        return tensor if self._device == "cpu" else tensor.to(self._device)
