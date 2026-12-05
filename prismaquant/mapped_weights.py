"""Read CPU tensor storage through private mappings of held files."""
from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from operator import index as integer_index
import os

import torch

from .contract_checks import strict_json_loads
from .digests import SOURCE_SLICE_BLOCK_BYTES, bytes_sha256hex, chunks_sha256hex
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


_EMPTY_MASK_AXIS = object()


def _normalize_slice_index(index):
    """Normalize a PyTorch slice index once for both meta layout and offset calculation."""
    import numpy as np

    if isinstance(index, tuple):
        parts = index
    elif isinstance(index, list) and len(index) < 32 and any(
        isinstance(item, (slice, list, tuple, range, np.ndarray, torch.Tensor))
        or item is None or item is Ellipsis
        for item in index
    ):
        parts = tuple(index)
    else:
        parts = (index,)

    normalized = []
    for part in parts:
        if isinstance(part, bool):
            part = torch.tensor(part, dtype=torch.bool, device="cpu")
        elif isinstance(part, range):
            part = torch.tensor(part, dtype=torch.long, device="cpu")
        elif isinstance(part, (list, tuple)):
            tensor = torch.as_tensor(part, device="cpu")
            if tensor.dtype.is_complex:
                raise TypeError("'complex' object cannot be interpreted as an integer")
            if tensor.dtype != torch.bool:
                tensor = tensor.to(dtype=torch.long)
            part = tensor
        elif isinstance(part, np.ndarray):
            tensor = torch.from_numpy(part)
            if tensor.dtype == torch.uint8:
                tensor = tensor.bool()
            elif tensor.dtype != torch.bool:
                tensor = tensor.to(dtype=torch.long)
            part = tensor
        elif torch.is_tensor(part):
            if part.device.type != "cpu":
                part = part.cpu()
            if part.dtype == torch.uint8:
                part = part.bool()
            elif part.dtype not in (torch.long, torch.int32, torch.bool):
                if (part.ndim == 0 and not part.dtype.is_floating_point
                        and not part.dtype.is_complex):
                    part = part.to(dtype=torch.long)
                else:
                    raise IndexError(
                        "tensors used as indices must be long, int, byte or bool tensors"
                    )
        normalized.append(part)
    return tuple(normalized)


def _select_meta(layout, parts):
    try:
        return layout[parts]
    except RuntimeError as err:
        msg = str(err)
        if ("broadcast" in msg or "shape mismatch" in msg
                or "tensors used as indices" in msg):
            raise IndexError(msg) from err
        raise


def _meta_slice_layout(parts, shape):
    """Resolve output shape and basic-view layout on meta tensors without expanding bool masks."""
    has_mask = any(torch.is_tensor(part) and part.dtype == torch.bool for part in parts)
    if not has_mask:
        with torch.inference_mode(False):
            layout = torch.empty(shape, dtype=torch.uint8, device="meta")
            return layout.stride(), _select_meta(layout, parts)

    used = sum(
        part.ndim if torch.is_tensor(part) and part.dtype == torch.bool else 1
        for part in parts
        if part is not None and part is not Ellipsis
    )
    if used > len(shape):
        raise IndexError(f"too many indices for tensor of dimension {len(shape)}")

    axis = 0
    expanded = False
    meta_shape, meta_parts = [], []
    for part in parts:
        if part is None:
            meta_parts.append(None)
        elif part is Ellipsis:
            if not expanded:
                span = len(shape) - used
                meta_shape.extend(shape[axis:axis + span])
                axis += span
                expanded = True
            meta_parts.append(Ellipsis)
        elif torch.is_tensor(part) and part.dtype == torch.bool:
            if part.ndim == 0:
                meta_shape.append(1)
                meta_parts.append(torch.empty((1 if bool(part.item()) else 0,),
                                              dtype=torch.long, device="meta"))
            else:
                expected = shape[axis:axis + part.ndim]
                if tuple(part.shape) != expected:
                    raise IndexError(
                        f"The shape of the mask {list(part.shape)} does not match "
                        f"the shape of the indexed tensor {list(shape)} at index {axis}"
                    )
                meta_shape.extend(expected)
                axis += part.ndim
                idx = torch.empty((int(part.count_nonzero().item()),), dtype=torch.long, device="meta")
                meta_parts.extend((idx,) * part.ndim)
        else:
            meta_shape.append(shape[axis])
            axis += 1
            meta_parts.append(
                torch.empty(part.shape, dtype=part.dtype, device="meta")
                if torch.is_tensor(part) else part
            )
    meta_shape.extend(shape[axis:])

    with torch.inference_mode(False):
        layout = torch.empty(shape, dtype=torch.uint8, device="meta")
        meta_layout = torch.empty(tuple(meta_shape), dtype=torch.uint8, device="meta")
        return layout.stride(), _select_meta(meta_layout, tuple(meta_parts))


def _compact_slice_offsets(parts, shape, strides, output_shape):
    """Validate index bounds in O(1) extra memory and compute offsets for non-empty slices."""
    empty = any(dim == 0 for dim in output_shape)
    components = []
    for part in parts:
        if torch.is_tensor(part) and part.dtype == torch.bool and part.ndim:
            if empty:
                components.extend((_EMPTY_MASK_AXIS,) * part.ndim)
            else:
                components.extend(part.nonzero(as_tuple=True))
            continue
        components.append(part)
    used = sum(part is not None and part is not Ellipsis and
               not (torch.is_tensor(part) and part.ndim == 0 and part.dtype == torch.bool)
               for part in components)
    if not any(part is Ellipsis for part in components):
        components.append(Ellipsis)

    # Validate bounds before deciding whether an empty output can skip coordinate construction.
    axes = iter(zip(shape, strides, strict=True))
    expanded = False
    compact, offsets, keys = [], [], []
    for part in components:
        if part is Ellipsis:
            if not expanded:
                expanded = True
                for _ in range(len(shape) - used):
                    size, stride = next(axes)
                    if not empty:
                        compact.append(size)
                        offsets.append((range(size), stride))
                        keys.append(slice(None))
        elif part is None:
            if not empty:
                keys.append(None)
        elif torch.is_tensor(part) and part.ndim == 0 and part.dtype == torch.bool:
            if not empty:
                compact.append(1)
                offsets.append(((0,), 0))
                keys.append([0] if bool(part.item()) else [])
        elif part is _EMPTY_MASK_AXIS:
            next(axes)
        else:
            size, stride = next(axes)
            if isinstance(part, slice):
                if not empty:
                    values, key = range(size)[part], slice(None)
            elif torch.is_tensor(part) and part.ndim:
                if part.numel():
                    lo, hi = int(part.amin().item()), int(part.amax().item())
                    if lo < -size or hi >= size:
                        raise IndexError(f"index out of bounds for dimension with size {size}")
                if not empty:
                    flat = part.reshape(-1).to(dtype=torch.long)
                    values = torch.where(flat < 0, flat + size, flat)
                    key = torch.arange(values.numel(), dtype=torch.long).reshape(part.shape)
            else:
                point = integer_index(part)
                if point < -size or point >= size:
                    raise IndexError(f"index {point} is out of bounds for dimension with size {size}")
                if not empty:
                    values, key = (point + size if point < 0 else point,), 0
            if not empty:
                compact.append(len(values))
                offsets.append((values, stride))
                keys.append(key)

    if empty:
        return None
    with torch.no_grad():
        positions = torch.zeros(output_shape, dtype=torch.long)
        for axis, (values, stride) in enumerate(offsets):
            if stride:
                grid = (values if torch.is_tensor(values) else torch.as_tensor(values, dtype=torch.long)).reshape(
                    (1,) * axis + (len(values),) + (1,) * (len(compact) - axis - 1))
                positions.add_(grid.expand(compact)[tuple(keys)], alpha=stride)
    return positions.numpy()


class DescriptorShardReader:
    """PyTorch safetensors on a borrowed FD with owned or private mapped storage."""

    def __init__(self, fd, framework, device="cpu", *, own_cpu_bytes=True,
                 verify_bytes: Callable[[str, str, int], None] | None = None):
        if framework not in ("pt", "pytorch"):
            raise ValueError("capture source requires a PyTorch safetensors reader")

        def decode(blob):
            return strict_json_loads(blob.decode("utf-8"), duplicate=ValueError, constant=ValueError)

        def record_digest(prefix, blob):
            self.header_digest = chunks_sha256hex((prefix, blob)), len(prefix) + len(blob)

        self._verify_bytes = verify_bytes
        self._own_cpu_bytes = own_cpu_bytes
        header, base, size = read_descriptor_header(fd, loads=decode, consume=record_digest)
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
            tensor = self._read_owned(name, index, start, end, dtype, shape)
        elif start == end:
            tensor = torch.empty(shape, dtype=dtype)
        else:
            # Torch retains self._mapping until the last storage alias dies; never call .release() on it.
            if self._mapping is None:
                self._mapping = private_file_view(self._fd, self._size)
            tensor = torch.frombuffer(self._mapping, dtype=torch.uint8, offset=start, count=end - start)
            tensor = tensor.view(dtype).reshape(shape)
        if not self._own_cpu_bytes and index is not Ellipsis:
            tensor = tensor[index]
        return tensor if self._device == "cpu" else tensor.to(self._device)

    def _fill_tensor_bytes(self, view, offset):
        while view:
            moved = os.preadv(self._fd, [view[:16 * 1024**2]], offset)
            if moved <= 0:
                raise OSError("source shard ended before the tensor's bytes")
            view = view[moved:]
            offset += moved

    def _read_owned(self, name, index, start, end, dtype, shape):
        if index is Ellipsis:
            raw = bytearray(end - start)
            self._fill_tensor_bytes(memoryview(raw), start)
            if self._verify_bytes is not None:
                self._verify_bytes(name, bytes_sha256hex(raw), len(raw))
        else:
            raw, shape = self._read_owned_slice(name, index, start, end, dtype.itemsize, shape)
        return (torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(shape)
                if raw else torch.empty(shape, dtype=dtype))

    def _read_owned_slice(self, name, index, start, end, width, shape):
        parts = _normalize_slice_index(index)
        # Inference tensors omit the view metadata used to resolve basic indices.
        strides, selected = _meta_slice_layout(parts, shape)
        if selected._base is not None and selected.is_contiguous():
            begin = selected.storage_offset() * width
            raw = bytearray(selected.numel() * width)
            if self._verify_bytes is None:
                self._fill_tensor_bytes(memoryview(raw), start + begin)
                return raw, selected.shape

            def copy_chunk(chunk, offset):
                first = max(begin, offset)
                last = min(begin + len(raw), offset + len(chunk))
                if first < last:
                    memoryview(raw)[first - begin:last - begin] = chunk[first - offset:last - offset]
        else:
            import numpy as np

            if selected._base is not None:
                if selected.numel() == 0:
                    positions = None
                else:
                    positions = np.full(selected.shape, selected.storage_offset(), dtype=np.int64)
                    for axis, (size, stride) in enumerate(zip(selected.shape, selected.stride(), strict=True)):
                        positions += (np.arange(size) * stride).reshape(
                            (1,) * axis + (size,) + (1,) * (selected.ndim - axis - 1))
            else:
                positions = _compact_slice_offsets(parts, shape, strides, selected.shape)
            if positions is None:
                raw = bytearray()

                def copy_chunk(_chunk, _offset):
                    pass
            else:
                positions = positions.ravel()
                order = positions.argsort()
                positions = positions[order]
                raw = bytearray(len(positions) * width)
                output = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)

                def copy_chunk(chunk, offset):
                    begin = offset // width
                    lo, hi = positions.searchsorted((begin, begin + len(chunk) // width))
                    block = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, width)
                    output[order[lo:hi]] = block[positions[lo:hi] - begin]

        scratch = memoryview(bytearray(min(end - start, (SOURCE_SLICE_BLOCK_BYTES // width) * width)))

        def selected_blocks():
            for offset in range(0, end - start, len(scratch) or 1):
                chunk = scratch[:end - start - offset]
                self._fill_tensor_bytes(chunk, start + offset)
                copy_chunk(chunk, offset)
                yield chunk

        if self._verify_bytes is not None:
            self._verify_bytes(name, chunks_sha256hex(selected_blocks()), end - start)
        else:
            for _ in selected_blocks():
                pass
        return raw, selected.shape
