"""Decode native FP8 source matrices with the checkpoint's block scales."""
from dataclasses import astuple, dataclass
import json
import threading
import weakref

import torch

from .mxfp4_widen import _check_geometry, _decode_e8m0, mxfp4_pair_table
from .source_read_plan import (SourceTensorDescriptor, bind_source_scales, check_fp8_scale_grid, source_descriptor,
                               weight_block_size)

FLOAT8_DTYPES = frozenset(
    dt for dt in (
        getattr(torch, name, None)
        for name in (
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
    ) if dt is not None
)

SAFETENSORS_DTYPE_TO_TORCH = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
                              "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}
_SOURCE_DTYPES = {value: name for name, value in SAFETENSORS_DTYPE_TO_TORCH.items()}
_SOURCE_DTYPES.update({torch.uint8: "U8", torch.int8: "I8"})
if (e8m0 := getattr(torch, "float8_e8m0fnu", None)) is not None:
    _SOURCE_DTYPES[e8m0] = "F8_E8M0"
_FLOATING_WEIGHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
SOURCE_ID_SCHEMA = "pq.source_weight.v1"
_SEAL_LOCK = threading.Lock()
_VERIFIED_SOURCES: dict[int, tuple] = {}
_VERIFIED_SHARED: dict[int, tuple] = {}


def source_plane_header(tensor):
    return dict(shape=tensor.shape, dtype=_SOURCE_DTYPES.get(tensor.dtype, str(tensor.dtype)))


def scale_values(scale):
    """Decode exponent bytes before any cast. Byte 0 is 2**-127 and 255 is NaN."""
    if scale.dtype in (torch.uint8, torch.int8, getattr(torch, "float8_e8m0fnu", None)):
        return _decode_e8m0(scale)
    if scale.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported block scale dtype {scale.dtype}")
    return scale


def _operands(weight, scale, cast_multiply_order):
    if cast_multiply_order not in ("f32_before_cast", "bf16_before_multiply"):
        raise ValueError(f"unsupported cast_multiply_order={cast_multiply_order!r}")
    dtype = torch.float32 if cast_multiply_order == "f32_before_cast" else torch.bfloat16
    device = weight.device if scale.device.type == "cpu" else scale.device
    return weight.to(device=device, dtype=dtype), scale_values(scale.to(device)).to(dtype)


def _apply_scale(values, factors, direction):
    if direction == "multiply":
        return values.mul_(factors)
    if direction == "divide":
        return values.div_(factors)
    raise ValueError(f"unsupported scale_direction={direction!r}")


def multiply_full_blocks(weight, scale, block, *, cast_multiply_order="f32_before_cast",
                         scale_direction="multiply"):
    """Decode complete tiles of a matrix or a batch. Only write to private storage."""
    *batch, rows, cols = weight.shape
    br, bc = block
    values, factors = _operands(weight, scale, cast_multiply_order)
    if values is weight:
        values = values.clone()
    tiles = values.reshape(*batch, rows // br, br, cols // bc, bc)
    factors = factors.reshape(*batch, rows // br, 1, cols // bc, 1)
    return _apply_scale(tiles, factors, scale_direction).reshape(weight.shape).bfloat16()


def dequant_fp8_block_weight(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block: tuple[int, int] = (128, 128),
    name: str = "<weight>",
    *, cast_multiply_order: str = "f32_before_cast", scale_direction: str = "multiply",
) -> torch.Tensor:
    """Apply the serialized grid in FP32 unless the consumer requires BF16 operands."""
    rows, cols = weight.shape
    br, bc = block
    check_fp8_scale_grid(name, tuple(weight.shape), tuple(scale_inv.shape), block)
    if not (rows % br or cols % bc):
        return multiply_full_blocks(weight, scale_inv, block, cast_multiply_order=cast_multiply_order,
                                    scale_direction=scale_direction)
    values, scale = _operands(weight, scale_inv, cast_multiply_order)
    if values is weight:
        values = values.clone()
    # Broadcast over K. A padded FP32 factor matrix can exceed the resident reservation.
    nr, nc = rows // br, cols // bc

    def apply_rows(tile, factors):
        if nc:
            full = tile[:, :nc * bc].unflatten(1, (nc, bc))
            _apply_scale(full, factors[:, :nc, None], scale_direction)
        if cols % bc:
            _apply_scale(tile[:, nc * bc:], factors[:, -1:], scale_direction)

    if nr:
        apply_rows(values[:nr * br], scale[:nr].repeat_interleave(br, dim=0))
    if rows % br:
        apply_rows(values[nr * br:], scale[-1:])
    return values.bfloat16()


def dequant_mxfp4_block_weight(weight, scale, *, cast_multiply_order="f32_before_cast",
                               scale_direction="multiply", pair_table=None):
    """Decode low-first E2M1 pairs with one exponent per 32 logical columns."""
    cols = _check_geometry(weight, scale)
    if scale.dtype in (torch.float32, torch.bfloat16):
        raise ValueError("MXFP4 requires E8M0 scales")
    if pair_table is None:
        pair_table = mxfp4_pair_table(weight.device)
    values = pair_table[weight.view(torch.uint8).int()].reshape(*weight.shape[:-1], cols // 32, 32)
    values, factors = _operands(values, scale, cast_multiply_order)
    return _apply_scale(values, factors.unsqueeze(-1), scale_direction).flatten(-2).bfloat16()


@dataclass(frozen=True)
class AuthenticatedSourceWeight:
    """A decoded source matrix. ``source_id`` binds every stored plane and the decode rule."""
    weight: torch.Tensor
    source_id: str
    descriptor: SourceTensorDescriptor
    authenticated: bool = True
    key = property(lambda self: self.descriptor.weight_key)
    scale_key = property(lambda self: self.descriptor.scale_key)
    logical_shape = property(lambda self: self.descriptor.logical_shape)


@dataclass(frozen=True)
class SharedSourceIdentity:
    """A shared Hessian identity bound to the exact member source ids that produced it."""
    source_id: str
    member_ids: frozenset[str]


def _seal_source_object(registry, obj, payload):
    obj_id, ref = id(obj), weakref.ref(obj)

    def _drop(key=obj_id, weak=ref):
        with _SEAL_LOCK:
            if registry.get(key, (None,))[0] is weak:
                registry.pop(key, None)

    with _SEAL_LOCK:
        registry[obj_id] = (ref, payload)
    weakref.finalize(obj, _drop)


def _lookup_sealed(registry, cls, obj):
    if type(obj) is not cls:
        return None
    with _SEAL_LOCK:
        entry = registry.get(id(obj))
    return entry[1] if entry is not None and entry[0]() is obj else None


def _plane_bytes_tensor(tensor):
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.to("cpu")
    if not t.is_contiguous() or (t.ndim > 0 and t.stride(-1) != 1):
        t = t.contiguous().reshape(-1)
    return t


def _plane_sha256(digest, tensor):
    """``digest`` hashes a tensor's exact host bytes, for example ``tensor_digests.tensor_sha256``."""
    value = digest(_plane_bytes_tensor(tensor))
    if type(value) is not str or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("the source digest must return a lowercase SHA-256 hex string")
    return value


def _record_id(record, digest):
    raw = json.dumps(record, separators=(",", ":")).encode()
    return _plane_sha256(digest, torch.tensor(list(raw), dtype=torch.uint8))


def source_weight_identity(descriptor, weight, scale=None, *, digest):
    """Hash each stored plane with the descriptor, including geometry, packing and arithmetic order."""
    planes = [[str(t.dtype), list(t.shape), _plane_sha256(digest, t)] for t in (weight, scale) if t is not None]
    return _record_id([SOURCE_ID_SCHEMA, astuple(descriptor), planes], digest)


def combine_source_ids(*source_ids, digest):
    """One verified identity for a Hessian that two or more distinct source units share."""
    if not all(type(s) is str and s for s in source_ids) or len(set(source_ids)) < max(2, len(source_ids)):
        raise ValueError("a shared source identity needs two or more distinct source ids")
    sid = _record_id([SOURCE_ID_SCHEMA, "shared", sorted(source_ids)], digest)
    shared = SharedSourceIdentity(sid, frozenset(source_ids))
    _seal_source_object(_VERIFIED_SHARED, shared, (sid, shared.member_ids))
    return shared


def verify_shared_source_identity(shared, member_id):
    """Verify ``shared`` was created by ``combine_source_ids`` and includes ``member_id``."""
    entry = _lookup_sealed(_VERIFIED_SHARED, SharedSourceIdentity, shared)
    if entry is None:
        raise ValueError("EXL3 hessian_source_id must match source_id or be a verified shared identity")
    sid, members = entry
    if shared.source_id != sid or shared.member_ids != members or member_id not in members:
        raise ValueError("EXL3 hessian_source_id does not contain this source_id")
    return sid


def verify_authenticated_source_weight(source):
    """Verify an authenticated source weight was not forged or mutated in place after authentication."""
    entry = _lookup_sealed(_VERIFIED_SOURCES, AuthenticatedSourceWeight, source)
    if entry is None:
        raise ValueError("EXL3 encode needs a weight tensor or an authenticated source weight")
    source_id, logical_shape, dtype, decoded_sha256, digest = entry
    tensor = source.weight
    if (source.authenticated is not True or source.source_id != source_id
            or not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype
            or tuple(tensor.shape) != logical_shape):
        raise ValueError("EXL3 authenticated source weight does not match its sealed record")
    snap = tensor.detach().clone()
    if _plane_sha256(digest, snap) != decoded_sha256:
        raise ValueError("EXL3 authenticated source weight was modified after authentication")
    return snap, source_id


def _authenticated(desc, weight, scale, digest, device):
    source_id = source_weight_identity(desc, weight, scale, digest=digest)
    if device is not None:
        weight, scale = weight.to(device), None if scale is None else scale.to(device)
    if scale is not None:
        factors = scale_values(scale)
        if not factors.isfinite().all() or desc.scale_direction == "divide" and (factors == 0).any():
            raise ValueError(f"{desc.weight_key}: scale plane {desc.scale_key} is not finite and nonzero")
        rule = dict(cast_multiply_order=desc.cast_multiply_order, scale_direction=desc.scale_direction)
        weight = (dequant_mxfp4_block_weight(weight, scale, **rule) if desc.packing_axis is not None else
                  dequant_fp8_block_weight(weight, scale, desc.block_shape, desc.weight_key, **rule))
    if (len(desc.logical_shape) != 2 or tuple(weight.shape) != desc.logical_shape
            or weight.dtype not in _FLOATING_WEIGHT_DTYPES or not weight.isfinite().all()):
        raise ValueError(f"{desc.weight_key}: decoded source is not a finite {desc.logical_shape} matrix")
    decoded_sha256 = _plane_sha256(digest, weight)
    source = AuthenticatedSourceWeight(weight, source_id, desc)
    _seal_source_object(_VERIFIED_SOURCES, source, (source_id, desc.logical_shape, weight.dtype, decoded_sha256, digest))
    return source


def authenticate_source_map(tensors, *, digest, config=None, file_backed=frozenset(), scale_suffix=None,
                            selected_keys=None, device=None, mxfp4_keys=None):
    """Pair every scale plane in ``tensors``, then decode the selected matrices. No unpaired plane is decoded."""
    header = {key: source_plane_header(t) for key, t in tensors.items()}
    pairs, scales = bind_source_scales(header, config, file_backed=file_backed, scale_suffix=scale_suffix,
                                       mxfp4_keys=mxfp4_keys)
    keys = [key for key in tensors if key not in scales] if selected_keys is None else selected_keys
    out = {}
    for key in keys:
        if key in scales:
            raise ValueError(f"{key}: cannot authenticate a scale plane as a source weight")
        desc = pairs.get(key) or source_descriptor(key, header, config,
                                                   mxfp4=None if mxfp4_keys is None else key in mxfp4_keys)
        out[key] = _authenticated(desc, tensors[key], desc.scale_key and tensors[desc.scale_key], digest, device)
    return out


def authenticate_source_weight(key, weight, scale=None, *, digest, scale_key=None, config=None, device=None,
                               mxfp4=None):
    """Authenticate one matrix. A scale plane must be the checkpoint companion that ``key`` names."""
    if (scale is None) != (scale_key is None):
        raise ValueError(f"{key}: pass a scale plane together with its key")
    if scale_key is not None and scale_key == key:
        raise ValueError(f"{key}: scale key must differ from weight key")
    if mxfp4 is True and scale is None:
        raise ValueError(f"{key}: declared MXFP4 requires a scale plane")
    tensors = {key: weight} if scale is None else {key: weight, scale_key: scale}
    mxfp4_keys = None if mxfp4 is None else (frozenset({key}) if mxfp4 else frozenset())
    source = authenticate_source_map(tensors, digest=digest, config=config, selected_keys=(key,), device=device,
                                     mxfp4_keys=mxfp4_keys)[key]
    if source.scale_key != scale_key:
        raise ValueError(f"{key}: scale plane {scale_key!r} is not paired with this matrix")
    return source
