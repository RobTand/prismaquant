"""Verify packed expert splits, routed activation rows and Hessians."""
import pytest
import torch

from calibration_capture_fixtures import EXPERT_PREFIX, _mixed_model, _RoutedModel, _routed_tokens
from expert_projection_fixtures import case
from prismaquant.calibration_census import require_capture_population, resolve_capture_groups
from prismaquant.calibration_forward import capture_activation_statistics
from prismaquant.expert_projection import project_capture_experts


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_capture_packed_projections_uses_every_actual_routed_row(dtype):
    model = _RoutedModel().to(dtype=dtype)
    targets = [f"{EXPERT_PREFIX}.{expert}.{projection}"
               for expert in range(2) for projection in ("w1", "w3", "w2")]
    dense = "model.layers.0.attention"
    tokens = [batch.to(dtype=dtype) for batch in _routed_tokens()]
    rows, hessians, counts, max_abs = capture_activation_statistics(
        model, [dense, *targets], tokens, 1, "cpu", want_hessian=True)
    from prismaquant.routed_experts import profile_declared_packed_expert_projections

    observed = model.model.layers[2].feed_forward.experts.observed
    units = {unit.qname: unit for unit in profile_declared_packed_expert_projections(model)}
    assert set(units) == set(targets)
    for expert in range(2):
        for projection, input_kind in (("w1", "gate_up"),
                                       ("w3", "gate_up"), ("w2", "down")):
            name = f"{EXPERT_PREFIX}.{expert}.{projection}"
            actual = torch.cat(observed[expert][input_kind]).float()
            assert actual.shape[0] == 4  # The score cap must be binding.
            assert counts[name] == actual.shape[0]
            torch.testing.assert_close(rows[name], actual[:1])
            torch.testing.assert_close(hessians[name], actual.T @ actual)
            # The static-scale calibration input is the SAME accumulator a
            # dense Linear feeds: max|x| over every routed row, never over
            # the capped scoring prefix.
            assert max_abs[name] == pytest.approx(float(actual.abs().amax()))
            unit = units[name]
            packed = getattr(unit.module, unit.param_name)
            expected = (packed[expert] if projection == "w2" else
                        packed[expert, :4] if projection == "w1" else packed[expert, 4:])
            torch.testing.assert_close(unit.weight, expected)
            assert unit.weight.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    flat = torch.cat(tokens).reshape(-1, 4).float()
    assert counts[dense] == 8
    torch.testing.assert_close(hessians[dense], flat.T @ flat)
    assert max_abs[dense] == pytest.approx(float(flat.abs().amax()))
    assert not model.model.layers[2].feed_forward.experts._forward_pre_hooks
    assert not model.model.layers[0].attention._forward_pre_hooks


def test_packed_capture_subset_keeps_the_same_routed_rows_and_hessian():
    all_targets = [f"{EXPERT_PREFIX}.{expert}.{projection}"
                   for expert in range(2) for projection in ("w1", "w3", "w2")]
    selected = f"{EXPERT_PREFIX}.1.w2"
    tokens = _routed_tokens()
    whole = capture_activation_statistics(
        _RoutedModel(), all_targets, tokens, 2, "cpu", want_hessian=True)
    subset = capture_activation_statistics(
        _RoutedModel(), [selected], tokens, 2, "cpu", want_hessian=True)
    for index in (0, 1):
        torch.testing.assert_close(subset[index][selected], whole[index][selected])
    assert subset[2][selected] == whole[2][selected] == 4
    assert subset[3][selected] == whole[3][selected] > 0.0


def test_packed_capture_refuses_an_undeclared_unit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = _RoutedModel()
    targets = [f"{EXPERT_PREFIX}.0.w1", f"{EXPERT_PREFIX}.2.w1"]
    with pytest.raises(RuntimeError) as error:
        capture_activation_statistics(model, targets, _routed_tokens(), 1,
                                      "cpu", want_hessian=True)
    assert str(error.value) == (
        "campaign activation targets are not declared units: "
        "['model.layers.2.feed_forward.experts.2.w1']")


@pytest.mark.parametrize("want_hessian", [False, True])
def test_packed_capture_refuses_an_unobserved_expert(want_hessian):
    model = _RoutedModel()
    missing = f"{EXPERT_PREFIX}.1.w1"
    with pytest.raises(RuntimeError, match="no routed calibration rows") as error:
        capture_activation_statistics(model, [missing], [torch.ones(1, 3, 4)], 1,
                             "cpu", want_hessian=want_hessian)
    assert missing in str(error.value)
    assert not model.model.layers[2].feed_forward.experts._forward_pre_hooks


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_packed_stack_is_one_capture_group_within_the_stride(stride):
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile

    profile = Lfm2MoeProfile()
    population = require_capture_population(_mixed_model(), profile, stride)
    packed = {f"{EXPERT_PREFIX}.gate_up_proj": (2, 8, 4), f"{EXPERT_PREFIX}.down_proj": (2, 4, 4)}
    if stride == 3:
        assert not population.members and not population.packed_in_scope
        assert population.omitted_outside_layer_stride == packed
        return
    assert population.packed_in_scope == packed and not population.omitted_outside_layer_stride
    names = sorted(f"{EXPERT_PREFIX}.{e}.{role}" for e in (0, 1) for role in ("w1", "w2", "w3"))
    groups = resolve_capture_groups(population.qnames, profile=profile,
                                    expert_members={m.qname: m for m in population.members})
    assert groups == {f"s:{EXPERT_PREFIX}": names}
    assert sorted(population.declared[EXPERT_PREFIX]) == names


def test_census_projection_verifies_all_source_weights(case):
    carried, checked = project_capture_experts(case.population, weights=case.weights,
                                              model_path=case.model, projection=case.carried)
    assert carried == case.carried
    assert set(checked) == set(case.weights)
    for name, unit in checked.items():
        assert unit["source_tensor"] == name + ".weight"
        assert (unit["rows"], unit["cols"]) == tuple(case.weights[name].shape)


def test_refuse_a_packed_parameter_the_profile_does_not_split(monkeypatch):
    from prismaquant import routed_experts

    declared = routed_experts.profile_declared_packed_expert_projections

    def without_down(model, profile=None):
        return [member for member in declared(model, profile)
                if member.param_name != "down_proj"]

    monkeypatch.setattr(routed_experts, "profile_declared_packed_expert_projections", without_down)
    with pytest.raises(RuntimeError, match="cannot cover the packed expert population") as error:
        require_capture_population(_mixed_model(), None, 1)
    assert "model.layers.2.feed_forward.experts.down_proj (2, 4, 4)" in str(error.value)
    assert "gate_up_proj" not in str(error.value)
