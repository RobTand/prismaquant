"""Require prices for every mutable member of the bound expert projection."""
from __future__ import annotations

import pytest

from prismaquant.allocator_candidates import require_candidate_coverage
from prismaquant import expert_projection as tep
from prismaquant.expert_projection import bind_expert_projection
from prismaquant.stage_inputs import ExpertProjectionError

STACK = "model.layers.2.feed_forward.experts"
SHARD = "model.safetensors"
N = 256


def _units():
    return [f"{STACK}.{expert}.{role}" for expert in range(2) for role in ("w1", "w3", "w2")]


def _producer_projection() -> dict:
    """A source projection for one two-expert stack."""
    units, tensors = [], {}
    for expert in range(2):
        for role, projection, group in (("w1", "gate_proj", "w13"), ("w3", "up_proj", "w13"),
                                        ("w2", "down_proj", "w2")):
            tensor = f"{STACK}.{expert}.{role}.weight"
            units.append({
                "tensor": tensor,
                "source_tensor": tensor, "source_layout": tep.SOURCE_LAYOUT_UNPACKED,
                "source_slice": {"expert": expert, "selector": "whole", "transpose": False},
                "expert": expert, "projection": projection, "group": group,
                "rows": N, "cols": N,
            })
            tensors[tensor] = SHARD
    return {
        "schema": tep.PROJECTION_SCHEMA,
        "stacks": {STACK: {"source_layout": tep.SOURCE_LAYOUT_UNPACKED, "experts": 2, "units": units}},
        "source": {"config_sha256": "c" * 64, "auxiliary_sha256": {},
                   "files": {SHARD: "f" * 64}, "tensors": tensors},
    }


@pytest.mark.parametrize("missing", [None, []])
def test_allocation_requires_prices_for_each_mutable_projection(missing):
    declared = {STACK: {name: (N, N) for name in _units()}}
    bound = bind_expert_projection(_producer_projection(), declared=declared)
    candidates = {name: ["BF16"] for name in _units()}
    require_candidate_coverage(bound[STACK], candidates)
    omitted = _units()[-1]
    if missing is None:
        del candidates[omitted]
    else:
        candidates[omitted] = missing
    with pytest.raises(ValueError, match="candidate coverage incomplete") as exc:
        require_candidate_coverage(bound[STACK], candidates)
    assert omitted in str(exc.value)


def test_projection_refuses_a_different_declared_shape():
    declared = {name: (N, N) for name in _units()}
    declared[_units()[0]] = (N, N // 2)
    with pytest.raises(ExpertProjectionError):
        bind_expert_projection(_producer_projection(), declared={STACK: declared})



def test_expert_projection_refuses_an_empty_config_digest():
    projection = _producer_projection()
    declared = {STACK: {name: (N, N) for name in _units()}}
    bound = bind_expert_projection(projection, declared=declared)
    assert set(bound[STACK]) == set(_units())

    projection["source"]["config_sha256"] = ""
    with pytest.raises(ExpertProjectionError) as exc:
        bind_expert_projection(projection, declared=declared)
    assert str(exc.value) == "producer projection source.config_sha256 must be a sha256"
