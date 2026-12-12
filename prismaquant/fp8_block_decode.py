"""Decode native FP8 source matrices with the checkpoint's block scales."""
import torch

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


def weight_block_size(cfg: dict, model_path: str) -> tuple[int, int]:
    """Read the declared grid only for weights with block scales."""
    qc = cfg.get("quantization_config") or {}
    if not qc.get("weight_block_size"):
        # Multimodal umbrellas may nest the quantization config.
        nested = (cfg.get("text_config") or {}).get("quantization_config") or {}
        if nested.get("weight_block_size"):
            qc = nested
    wbs = qc.get("weight_block_size")
    if not wbs:
        raise RuntimeError(
            f"checkpoint at {model_path!r} pairs fp8 weights with scale "
            f"tensors but config.json quantization_config.weight_block_size "
            f"is {'null/empty' if 'weight_block_size' in qc else 'absent'}; "
            f"refusing to assume a 128x128 dequant grid. Block-scaled fp8 "
            f"checkpoints must declare weight_block_size; per-tensor-scale "
            f"fp8 checkpoints are not supported by the block-dequant "
            f"streaming path."
        )
    try:
        pair = tuple(int(v) for v in wbs)
    except (TypeError, ValueError):
        pair = ()
    if len(pair) != 2 or pair[0] <= 0 or pair[1] <= 0:
        raise RuntimeError(
            f"checkpoint at {model_path!r} declares an unsupported "
            f"quantization_config.weight_block_size={wbs!r}; expected two "
            f"positive ints [out_block, in_block]."
        )
    return (pair[0], pair[1])


def check_fp8_scale_grid(
    name: str,
    weight_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    block: tuple[int, int],
) -> None:
    """Hard shape assertion for a block-scale grid vs its weight.

    A transposed `(in_blocks, out_blocks)` grid is numel-compatible with
    the expected `(out_blocks, in_blocks)` reshape, so without this check
    it reshapes silently and mis-scales every block."""
    out_dim, in_dim = int(weight_shape[0]), int(weight_shape[1])
    block_r, block_c = block
    expected = (-(-out_dim // block_r), -(-in_dim // block_c))
    if tuple(scale_shape) != expected:
        raise ValueError(
            f"fp8 weight_scale_inv for {name!r} has shape "
            f"{tuple(scale_shape)}; expected (out_blocks, in_blocks)="
            f"{expected} for weight {tuple(weight_shape)} at block "
            f"{tuple(block)}. A transposed (in_blocks, out_blocks) grid is "
            f"numel-compatible and would reshape silently, mis-scaling "
            f"every block — check the checkpoint's scale layout and its "
            f"declared quantization_config.weight_block_size."
        )


def multiply_full_blocks(weight, scale, block):
    """Multiply BF16 tiles by their BF16 scales for a matrix or a batch of matrices."""
    *batch, rows, cols = weight.shape
    br, bc = block
    tiles = weight.reshape(*batch, rows // br, br, cols // bc, bc)
    factors = scale.reshape(*batch, rows // br, 1, cols // bc, 1)
    return (tiles * factors).reshape(weight.shape)


def dequant_fp8_block_weight(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block: tuple[int, int] = (128, 128),
    name: str = "<weight>",
) -> torch.Tensor:
    """Round both operands to BF16 before multiplication, including partial blocks."""
    rows, cols = weight.shape
    br, bc = block
    check_fp8_scale_grid(name, tuple(weight.shape), tuple(scale_inv.shape), block)
    device = weight.device if scale_inv.device.type == "cpu" else scale_inv.device
    scale = scale_inv.to(device=device, dtype=torch.bfloat16)
    if rows % br or cols % bc:
        # A declared block can exceed the matrix. Expand only its used prefix.
        scale = scale.repeat_interleave(min(br, rows), dim=0)[:rows]
        scale = scale.repeat_interleave(min(bc, cols), dim=1)[:, :cols]
        return weight.to(device=device, dtype=torch.bfloat16) * scale
    return multiply_full_blocks(weight.to(device=device, dtype=torch.bfloat16), scale, block)
