"""Storage widths and byte counts for plain safetensors tensors."""
from __future__ import annotations

import math
import re

_ST_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "BOOL": 1,
}


def plain_source_dtype_tensor_payload_breakdown(
    source_dtype: str,
    shape: tuple[int, ...],
) -> dict:
    """Return the serialized payload of one plain safetensors tensor."""
    dtype = str(source_dtype).strip().upper()
    fp_alias = re.fullmatch(r"FP([0-9]+)", dtype)
    if fp_alias is not None:
        dtype = f"F{fp_alias.group(1)}"
    try:
        element_bytes = int(_ST_DTYPE_BYTES[dtype])
    except KeyError as exc:
        raise ValueError(f"source dtype {source_dtype!r} has no safetensors storage-width entry") from exc
    dims = tuple(int(dim) for dim in shape)
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError(f"source dtype {dtype} needs a positive tensor shape, got {dims}")
    n_params = int(math.prod(dims))
    return {
        "source_dtype": dtype,
        "shape": list(dims),
        "params": n_params,
        "tensor_payload_bytes": n_params * element_bytes,
        "element_storage_bytes": element_bytes,
    }
