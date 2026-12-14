"""Decode native FP8 source matrices with the checkpoint's block scales."""
import torch

from .mxfp4_widen import _check_geometry, _decode_e8m0, mxfp4_pair_table
from .source_read_plan import check_fp8_scale_grid, weight_block_size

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
