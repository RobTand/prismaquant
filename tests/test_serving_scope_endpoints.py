"""Bind explicit serving targets to each unit's topology."""
import argparse
import json

import pytest

from prismaquant import serving_scope as scope
from serving_scope_fixtures import DENSE, EXPERT, IMAGE, SHARED, _cli_scope


def _args(**changed):
    values = dict(serving_runtime_image=IMAGE, serving_execution_mode="eager",
                  serving_residency="resident", serving_platform="sm_121")
    values.update(changed)
    return argparse.Namespace(**values)


def _profile():
    from prismaquant.model_profiles import Qwen3Profile
    return Qwen3Profile()


def _stats():
    return {
        DENSE: dict(router_path=None, expert_id=None),
        EXPERT: dict(router_path="model.layers.0.mlp.gate", expert_id="0"),
        SHARED: dict(router_path=None, expert_id=None),
    }


def test_scope_cli_has_no_implicit_runtime_defaults():
    parser = argparse.ArgumentParser()
    scope.add_serving_scope_arguments(parser)
    assert scope.serving_target_from_args(parser.parse_args([])) is None
    assert scope.serving_target_from_args(parser.parse_args(_cli_scope())) == scope.ServingTarget(
        "sm_121", IMAGE, "eager", "resident")


@pytest.mark.parametrize("field", [
    "serving_runtime_image", "serving_execution_mode", "serving_residency",
    "serving_platform",
])
def test_partial_runtime_target_refuses_named_missing_field(field):
    with pytest.raises(ValueError, match=field.removeprefix("serving_")):
        scope.serving_target_from_args(_args(**{field: None}))


def test_platform_comes_from_selected_profile_not_probe_device():
    target = scope.serving_target_from_args(
        _args(serving_platform=None), target_platform="sm_121")
    assert target.platform == "sm_121"
    with pytest.raises(ValueError, match="platform.*conflict"):
        scope.serving_target_from_args(_args(), target_platform="sm_120")


def test_unit_topology_preserves_dense_shared_and_routed_split():
    contexts = scope.context_by_unit_from_stats(
        scope.serving_target_from_args(_args()), _stats(), _profile())
    assert {name: ctx.structure for name, ctx in contexts.items()} == {
        DENSE: "dense", EXPERT: "routed_moe", SHARED: "dense"}
    assert all(ctx.runtime_image == IMAGE for ctx in contexts.values())


def test_packed_expert_and_grouped_attention_are_not_the_same_structure():
    packed = "model.layers.0.mlp.experts.gate_up_proj"
    rows = {
        packed: dict(num_experts=2, _packed_experts_module="model.layers.0.mlp.experts",
                     router_path=None, expert_id=None),
        DENSE: dict(num_groups=2, router_path=None, expert_id=None),
    }
    contexts = scope.context_by_unit_from_stats(
        scope.serving_target_from_args(_args()), rows, _profile())
    assert contexts[packed].structure == "routed_moe"
    assert contexts[DENSE].structure == "dense"


@pytest.mark.parametrize("name,row", [
    (DENSE, {}),
    (EXPERT, dict(router_path=None, expert_id=None)),
    (DENSE, dict(router_path="router", expert_id=None)),
    (DENSE, dict(router_path=None, expert_id="0")),
])
def test_ambiguous_or_conflicting_unit_topology_is_not_guessed(name, row):
    with pytest.raises(ValueError, match=name):
        scope.context_by_unit_from_stats(
            scope.serving_target_from_args(_args()), {name: row}, _profile())


def test_scope_refuses_packed_topology_without_an_expert_count():
    stats = {EXPERT: dict(_packed_experts_module="model.layers.0.mlp.experts")}
    before = json.dumps(stats, sort_keys=True)
    with pytest.raises(ValueError) as error:
        scope.context_by_unit_from_stats(scope.serving_target_from_args(_args()), stats, _profile())
    assert str(error.value) == f"{EXPERT}: ambiguous packed expert topology; need _packed_experts_module and positive num_experts"
    assert json.dumps(stats, sort_keys=True) == before


def test_unscoped_legacy_call_does_not_require_new_topology_fields():
    assert scope.context_by_unit_from_stats(None, {"old.row": {}}, None) is None
