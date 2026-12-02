"""Assignment representations and payload scopes stay explicit."""
import pytest

from prismaquant.assignment_space import AggregationPolicy, AssignmentSpace
from prismaquant.allocator_candidates import _FUSED_SIBLING_MARKER
from prismaquant.model_profiles import DefaultProfile


def space(*, stats=None, fixed_stats=None, accounting_stats=None,
          fixed_formats=None, packed=True, fused=True):
    return AssignmentSpace(
        stats=stats or {}, fixed_stats=fixed_stats or {},
        accounting_stats=accounting_stats or {}, fixed_formats=fixed_formats or {},
        aggregation=AggregationPolicy(packed=packed, fused=fused),
        profile=DefaultProfile(),
        format_rank={'NVFP4': 0, 'FP8_E4M3': 1, 'BF16': 2},
        legal_formats={},
    )


def test_per_name_lookup_skips_non_dicts_but_scope_overwrites_them():
    fixed = {'n_params': 8, 'weight_shape': (2, 4)}
    original = {'n_params': 12, 'weight_shape': (3, 4)}
    owner = space(stats={'q': None}, fixed_stats={'q': fixed, 'k': False},
                  accounting_stats={'q': original, 'k': original})
    assert owner.stats_for('q') is fixed
    assert owner.stats_for('k') is original
    assert owner.stats_for('missing') is None
    scope = owner.scope_stats()
    assert scope == {'q': None, 'k': False}
    scope['q'] = original
    assert owner.scope_stats()['q'] is None


def test_expansion_keeps_both_sides_of_real_serving_promotion():
    prefix = 'model.layers.0.self_attn'
    q, k, v = [prefix + '.' + leaf + '_proj' for leaf in ('q', 'k', 'v')]
    assignment = {q: 'NVFP4', k: 'FP8_E4M3', v: 'NVFP4'}
    owner = space(fixed_formats={'lm_head': 'BF16'})
    result = owner.expand(assignment)
    assert result.before_promotion == {**assignment, 'lm_head': 'BF16'}
    assert result.assignment == {q: 'FP8_E4M3', k: 'FP8_E4M3', v: 'FP8_E4M3',
                                 'lm_head': 'BF16'}
    result.before_promotion[q] = 'BF16'
    assert result.assignment[q] == 'FP8_E4M3'
    assert assignment[q] == 'NVFP4'


def test_in_place_promotion_cannot_blind_the_emitted_assignment_guard(monkeypatch):
    from prismaquant import assignment_space
    from prismaquant.allocator import validate_final_serving_promotion_noop

    def mutate_promotion(assignment, *args, **kwargs):
        assignment['q'] = 'BF16'
        return assignment

    monkeypatch.setattr(assignment_space, 'promote_serving_units', mutate_promotion)
    result = space().expand({'q': 'NVFP4'})
    with pytest.raises(SystemExit, match='final serving-unit promotion changed'):
        validate_final_serving_promotion_noop(result.before_promotion, result.assignment)


def test_unit_members_and_fixed_join_are_distinct_operations():
    names = ['model.layers.0.self_attn.' + leaf + '_proj' for leaf in ('q', 'k', 'v')]
    unit = 'model.layers.0.self_attn' + _FUSED_SIBLING_MARKER + 'qkv'
    owner = space(stats={unit: {'_fused_siblings': names}},
                  fixed_formats={'lm_head': 'BF16'})
    members = dict.fromkeys(names, 'FP8_E4M3')
    assert owner.unit_members(unit, 'FP8_E4M3') == members
    assert owner.expand({unit: 'FP8_E4M3'}, include_auxiliary=False).assignment == members
    assert owner.expand({unit: 'FP8_E4M3'}).assignment == {**members, 'lm_head': 'BF16'}


def test_exact_payload_uses_the_requested_parameter_scope():
    owner = space(stats={'body': {'n_params': 12, 'weight_shape': (3, 4)}},
                  fixed_stats={'lm_head': {'n_params': 8, 'weight_shape': (2, 4)}})
    body = owner.payload({'body': 'BF16'}, require_all_stats=True)
    complete = owner.payload({'body': 'BF16', 'lm_head': 'BF16'}, require_all_stats=True)
    assert body == {'bits_total': 192.0, 'quantizable_params': 12,
                    'bits_per_param': 16.0, 'missing_stats_names': []}
    assert complete['bits_total'] == 320.0
    assert complete['quantizable_params'] == 20
    assert owner.bits_total({'body': 'BF16'}) == body['bits_total']


def test_plain_nvfp4_payload_includes_global_scale_sidecars():
    assignment = {'body': 'NVFP4'}
    for weight_only, bits in ((False, 2368), (True, 2336)):
        entry = {'n_params': 512, 'weight_shape': (16, 32),
                 '_nvfp4_weight_only': weight_only}
        stats = {'body': dict(entry)}
        result = space(stats=stats).payload(assignment, require_all_stats=True)
        assert result == {'bits_total': bits, 'quantizable_params': 512,
                          'bits_per_param': bits / 512, 'missing_stats_names': []}
        assert stats == {'body': entry}
        assert assignment == {'body': 'NVFP4'}


def test_missing_payload_stats_refuse_or_remain_explicit():
    owner = space()
    with pytest.raises(AssertionError, match='no shape/stats'):
        owner.payload({'unknown': 'BF16'}, require_all_stats=True)
    assert owner.payload({'unknown': 'BF16'}, require_all_stats=False) == {
        'bits_total': 0.0, 'quantizable_params': 0,
        'bits_per_param': 0.0, 'missing_stats_names': ['unknown'],
    }


def test_a4_scale_spans_follow_dense_and_routed_writer_ownership():
    fmt = "TESSERA_E2M1_K2_R768"
    stats = {}
    for owner, structure in (("mlp", "dense"), ("mlp.experts.0", "routed_moe")):
        for role in ("gate_proj", "up_proj"):
            stats[f"model.layers.0.{owner}.{role}"] = {
                "out_features": 64, "in_features": 32, "unit_structure": structure,
                "_memory_bytes_by_format": {fmt: 20000}}
    from prismaquant.allocator import _build_bit_attribution

    assignment = dict.fromkeys(reversed(stats), fmt)
    result = space(stats=stats).bits_total(assignment)
    _, _, totals = _build_bit_attribution(assignment, {}, stats.get, {})
    assert totals["body_bits"] == result
    # The writer emits one dense .trellis_input_global_scale and two routed
    # .input_global_scale F32 scalars. Safetensors headers are outside this scope.
    assert result == (4 * 20000 + 3 * 4) * 8


@pytest.mark.parametrize("rung", [768, 896])
def test_candidate_scope_reaches_source_ceiling_and_exact_reports(rung):
    from prismaquant import allocator_candidates as ac

    fmt = f"TESSERA_E2M1_K2_R{rung}"
    spec = ac.fr.get_format(fmt)
    name = "model.layers.1.mlp.down_proj"
    row = {"out_features": 256, "in_features": 256, "n_params": 65536,
           "h_trace": 1, "unit_structure": "routed_moe"}
    costs = {name: {fmt: {"predicted_dloss": 0.1, "weight_mse": 0.1,
                          "output_mse": 0.1, "output_mse_measured": True}}}

    class Context:
        platform = "sm_121"
        residency = "resident"
        runtime_image = "example/test@sha256:" + "0" * 64
        execution_mode = "eager"
        kernel_build = None

        def __init__(self, structure):
            self.structure = structure

        def key(self):
            return (self.structure,)

        def as_dict(self):
            return {"platform": self.platform, "residency": self.residency,
                    "runtime_image": self.runtime_image, "execution_mode": self.execution_mode,
                    "structure": self.structure}

    for structure in (None, "dense", "routed_moe"):
        stats = {name: dict(row)}
        contexts = {name: Context(structure)} if structure else None
        build = ac.build_candidates(stats, costs, [spec], source_manifest={name: "bf16"},
                                    target_profile="research", context_by_unit=contexts,
                                    tessera_menu_mode="research")
        candidate, = build.candidates[name]
        if structure is None:
            research = candidate.memory_bytes
        elif rung == 768:
            # The table grows by 12,288 bytes. Two manifest varints also grow.
            assert candidate.memory_bytes == research + 12288 + 2
        else:
            assert candidate.memory_bytes > research + 12000
        exact = space(stats=stats).bits_total({name: fmt})
        assert exact == 8 * (candidate.memory_bytes + 4)
        del stats[name]["_memory_bytes_by_format"]
        assert space(stats=stats).bits_total({name: fmt}) == exact

    small = {**row, "out_features": 64, "in_features": 128, "n_params": 8192}
    for structure, expected in ((None, True), ("routed_moe", False)):
        verdict = ac.check_stats_format_applicability(
            small, spec, qname=name, source_kind="bf16", structure=structure)
        assert verdict.legal is expected

    with pytest.raises(ValueError, match="requires a unit structure"):
        ac.build_candidates({name: dict(row)}, costs, [spec],
                            target_profile="research", context_by_unit={})
