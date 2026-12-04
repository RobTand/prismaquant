"""Shape and applicability contracts for allocation and serving."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FormatApplicability:
    legal: bool
    reason: str | None = None
    detail: str = ""
    provenance: dict[str, object] | None = None


#: The reason string a tensor-parallel shard refusal carries.  New reasons flow
#: through ``summarize_applicability_masks``'s ``summary`` and ``by_shape``
#: unchanged, so a TP refusal is countable per format without touching it.
TP_SHARD_REASON = "tensor_parallel_shard"


def _shape_from_stats(entry: dict) -> tuple[int, ...]:
    out_features = int(entry.get("out_features", 0) or 0)
    in_features = int(entry.get("in_features", 0) or 0)
    num_experts = int(entry.get("num_experts", 0) or 0)
    if num_experts > 0 and out_features > 0 and in_features > 0:
        return (num_experts, out_features, in_features)
    if out_features > 0 and in_features > 0:
        return (out_features, in_features)
    n_params = int(entry.get("n_params", 0) or 0)
    return (n_params,)
