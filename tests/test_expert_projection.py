"""Bind source geometry and membership to whole expert tensors."""
import json

import pytest
import torch

from prismaquant import expert_projection as tep
from prismaquant.expert_projection import (
    ExpertProjectionError, bind_expert_projection, carried_projection, carried_units,
)
from expert_projection_fixtures import STACK, _declared, _projection, case, require_projection_producer


def test_checked_projection_preserves_source_layout(monkeypatch):
    carried = require_projection_producer(monkeypatch)
    source, units, _ = carried_units(carried)
    assert set(source) == set(tep.SOURCE_IDENTITY_KEYS)
    for unit in units.values():
        assert unit["source_layout"] == "unpacked_per_expert"
        assert unit["source_tensor"] == unit["tensor"]


def test_bind_accepts_the_producers_whole_unpacked_units():
    bound = bind_expert_projection(_projection(), declared=_declared())
    assert set(bound) == {STACK}
    assert set(bound[STACK]) == set(_declared()[STACK])
    unit = bound[STACK][f"{STACK}.1.w2"]
    assert set(unit) == set(tep.UNIT_IDENTITY_KEYS)
    assert unit["source_slice"] == {"expert": 1, "selector": "whole", "transpose": False}
    assert (unit["rows"], unit["cols"]) == (4, 8)


def test_projection_binding_refuses_a_non_object_producer_record():
    declared = _declared()
    for projection in (None, [], 17):
        with pytest.raises(ExpertProjectionError) as error:
            bind_expert_projection(projection, declared=declared)
        assert str(error.value) == "producer projection is not an object"
        assert declared == _declared()


@pytest.mark.parametrize("mutate, expected", [
    (lambda p: p.update(schema="prismaquant.source_expert_projection.v0"), "schema"),
    (lambda p: p["stacks"][STACK].update(source_layout="out_first_chunked"),
     "does not slice packed sources"),
    (lambda p: p["stacks"][STACK]["units"][0].update(
        source_layout="out_first_chunked",
        source_tensor=f"{STACK}.gate_up_proj",
        source_slice={"expert": 0, "selector": "first_half", "transpose": False}),
     "second home for the producer's packed_expert_weight"),
    (lambda p: p["stacks"][STACK]["units"][0].update(
        source_slice={"expert": 0, "selector": "whole", "transpose": True}),
     "not the whole unpacked tensor"),
    (lambda p: p["stacks"][STACK]["units"][0].update(rows=16),
     r"geometry \[16, 4\] disagrees with the declared source unit \[8, 4\]"),
    (lambda p: p["stacks"][STACK]["units"].pop(), "does not cover declared units"),
    (lambda p: p["stacks"][STACK]["units"][0].update(
        tensor=f"{STACK}.9.w1.weight", source_tensor=f"{STACK}.9.w1.weight", expert=9,
        source_slice={"expert": 9, "selector": "whole", "transpose": False}),
     "the profile does not declare"),
    (lambda p: p["stacks"][STACK].update(experts=1), "experts .* disagree"),
    (lambda p: p["stacks"][STACK].update(experts=[0, 1]), "experts .* disagree"),
    (lambda p: p["stacks"].pop(STACK), "does not plan stacks"),
    (lambda p: p["source"].pop("tensors"), "source identity must carry exactly"),
    (lambda p: p["source"]["tensors"].pop(f"{STACK}.0.w1.weight"),
     "not in the hashed checkpoint roster"),
])
def test_bind_refuses_by_name(mutate, expected):
    projection = _projection()
    mutate(projection)
    with pytest.raises(ExpertProjectionError, match=expected):
        bind_expert_projection(projection, declared=_declared())


def test_bind_refuses_unrequested_stacks_unless_the_caller_selects_a_subset():
    other = "model.layers.4.feed_forward.experts"
    projection = _projection(stacks=(STACK, other))
    with pytest.raises(ExpertProjectionError, match="not requested"):
        bind_expert_projection(projection, declared=_declared())
    bound = bind_expert_projection(projection, declared=_declared(),
                                   allow_unrequested_stacks=True)
    assert set(bound) == {STACK}


# ---------------------------------------------------------------------------
# The carried block
# ---------------------------------------------------------------------------
def test_carried_projection_round_trips_and_refuses_edits():
    projection = _projection()
    bound = bind_expert_projection(projection, declared=_declared())
    carried = carried_projection(projection, bound)
    assert carried["schema"] == tep.CARRIED_PROJECTION_SCHEMA
    assert carried["producer"] == projection
    source, units, stack_of = carried_units(json.loads(json.dumps(carried)))
    assert source == projection["source"]
    assert set(units) == set(_declared()[STACK])
    assert set(stack_of.values()) == {STACK}
    edited = json.loads(json.dumps(carried))
    edited["stacks"][STACK][f"{STACK}.0.w1"]["rows"] = 16
    with pytest.raises(ExpertProjectionError, match="disagrees"):
        carried_units(edited)
    with pytest.raises(ExpertProjectionError, match="carries no producer expert projection"):
        carried_units({"schema": "something.else"})
    with pytest.raises(ExpertProjectionError, match="carries no producer expert projection"):
        carried_units(None)


def test_mapped_weights_are_exact_and_selected_checks_keep_the_whole_roster(case):
    source, units, _ = carried_units(case.carried)
    for name, unit in units.items():
        actual = tep.source_unit_weight(case.model, source, unit)
        torch.testing.assert_close(actual, case.weights[name], rtol=0, atol=0)
    name = next(iter(units))
    carried, checked = tep.project_capture_experts(case.population, weights={name: case.weights[name]},
        model_path=case.model, measured={name}, projection=case.carried)
    assert checked == {name: units[name]}
    assert carried == case.carried


def test_projected_unit_rejects_drift_in_a_live_weight(case):
    name = next(iter(case.weights))
    case.weights[name].zero_()
    with pytest.raises(RuntimeError, match="disagrees byte-for-byte") as refused:
        tep.project_capture_experts(case.population, weights=case.weights,
            model_path=case.model, projection=case.carried)
    assert name in str(refused.value)


@pytest.mark.parametrize("shard", ["../model.safetensors", "/model.safetensors", "", "."])
def test_mapped_source_cannot_leave_the_checkpoint(case, shard):
    source, units, _ = carried_units(case.carried)
    unit = next(iter(units.values()))
    source["tensors"][unit["tensor"]] = shard
    with pytest.raises(ExpertProjectionError, match="invalid shard name"):
        tep.source_unit_weight(case.model, source, unit)
