"""A4 grouping changes priced arithmetic, never original qualification."""
import copy
import hashlib
import json
import pickle
from types import SimpleNamespace

import pytest

from prismaquant import format_registry
from prismaquant.joint_aura import activation_identity
from prismaquant.joint_served_activation import (
    FORMAT, FORMAT_MAXIMA_KEY, derive_policy, verify_policy, activate_policy,
    bind_joint_served_quantizer, joint_activation_maxima, operator_policy_record, policy_group, require_priced_activation,
    static_activation_contract_for,
)
from prismaquant import nvfp4_activation_contract as contract


@pytest.mark.parametrize("structure", ["dense", "routed_moe"])
def test_served_window_activation_at_the_full_payload_rate(structure):
    dynamic = "@e2m1_group16_ue4m3_dynamic_t2"
    full = "TESSERA_E2M1_K2_R1024"
    reference = static_activation_contract_for(FORMAT, structure=structure)
    assert reference.measured_as_served
    assert static_activation_contract_for(full, structure=structure) == reference
    for fmt in (FORMAT + dynamic, full + dynamic):
        assert static_activation_contract_for(fmt, structure=structure) is None
        assert bind_joint_served_quantizer({"unit": [fmt]}, structure_by_qname={"unit": structure}) is None
    with pytest.raises(ValueError, match=r"\[128, 1024\], got 1152"):
        static_activation_contract_for("TESSERA_E2M1_K2_R1152" + dynamic, structure=structure)
    with pytest.raises(ValueError, match=r"\[128, 896\], got 1024"):
        static_activation_contract_for(full + dynamic)


def write(path, value, binary=False):
    raw = pickle.dumps(value) if binary else json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def policy_fixture(tmp_path, monkeypatch):
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant import model_profiles
    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: None)
    names = [f'model.language_model.layers.8.mlp.experts.{expert}.{role}_proj'
             for expert in range(2) for role in ('gate', 'up', 'down')]
    maxima = {name: float(index + 1) for index, name in enumerate(names)}
    census = write(tmp_path/'census.json', {'model': '/synthetic', 'unit_shapes': {n: [16, 16] for n in names}})
    cache = ProductionWeightCache(weights={}, levers={}, activation_max_abs=maxima,
                                  metadata={'inputs': {'census': census}})
    prepared = write(tmp_path/'prepared.json', {'status': 'complete',
        'calibration_input': {'shape': [512, 512], 'calibration_sha256': '1'*64},
        'production_cache': write(tmp_path/'cache.pkl', cache, True),
        'source_model_identity': {'synthetic': True},
        'formats_by_qname': {n: ['TESSERA_E4M3_K1_R1024', 'BF16'] for n in names}})
    policy = derive_policy(prepared)
    bound = write(tmp_path/'policy.json', policy)
    return bound, policy, cache, names


def test_rederives_complete_groups_and_refuses_forged_maximum(policy_fixture, tmp_path):
    bound, policy, cache, names = policy_fixture
    assert verify_policy(bound) == policy
    assert len(policy['executed_grouping']['groups']) == 2
    assert policy['effective_max_abs'][names[0]] == 5.0
    assert policy['effective_max_abs'][names[2]] == 6.0
    bad = copy.deepcopy(policy)
    bad['effective_max_abs'][names[0]] = 2.0
    with pytest.raises(ValueError, match='group maxima'):
        verify_policy(write(tmp_path/'forged.json', bad))


def test_format_scoped_view_preserves_all_old_metadata_and_a8_identity(policy_fixture, monkeypatch):
    bound, policy, cache, names = policy_fixture
    monkeypatch.setenv('PRISMAQUANT_PROD_ACT_SCALES', '0')
    before = copy.deepcopy(cache.activation_max_abs)
    cache.weights = {(n, FORMAT): '/synthetic' for n in names}
    old_metadata = copy.deepcopy(cache.metadata)
    old8 = activation_identity(format_registry.get_format('TESSERA_E4M3_K1_R1024'), before, names[0])
    activate_policy(cache, bound)
    view = joint_activation_maxima(cache)
    assert cache.activation_max_abs == before and cache.metadata == old_metadata
    assert activation_identity(format_registry.get_format('TESSERA_E4M3_K1_R1024'), view, names[0]) == old8
    a4 = activation_identity(format_registry.get_format(FORMAT), view, names[0])
    expected_scale = policy_group(policy, names[0], FORMAT)[1]['input_global_scale']
    assert a4['activation_max_abs'] == 5.0 and a4['input_global_scale'] == expected_scale


def test_price_receipt_and_allocator_use_actual_group_scale(policy_fixture, monkeypatch):
    from prismaquant.joint_served_activation import priced_static_scales
    bound, policy, cache, names = policy_fixture
    monkeypatch.setenv('PRISMAQUANT_PROD_ACT_SCALES', '0')
    cache.weights = {(n, FORMAT): '/synthetic' for n in names}
    activate_policy(cache, bound)
    name = names[0]
    qualified = activation_identity(format_registry.get_format(FORMAT), cache.activation_max_abs, name)
    priced = activation_identity(format_registry.get_format(FORMAT), joint_activation_maxima(cache), name)
    operator = {'activation': priced, 'served_activation_policy': operator_policy_record(bound, policy, name, FORMAT, qualified)}
    expected_scale = policy_group(policy, name, FORMAT)[1]['input_global_scale']
    assert require_priced_activation(bound, policy, name, FORMAT, qualified, operator) == expected_scale
    assert qualified['input_global_scale'] == 6.0
    rows = {name: {FORMAT: {'joint_operator_identity': operator, 'input_global_scale': expected_scale}}}
    selected = priced_static_scales({name: FORMAT}, rows,
        policy=policy['executed_grouping']['input_global_scale_policy'], served_activation_policy=bound)
    assert selected['units'][name] == expected_scale
    assert selected['served_activation_policy'] == bound
    assert selected['activation_scale_grouping'] == policy['executed_grouping']
    operator['activation'] = qualified
    with pytest.raises(ValueError, match='priced activation differs'):
        require_priced_activation(bound, policy, name, FORMAT, qualified, operator)


def test_missing_members_cannot_activate_group(policy_fixture):
    bound, policy, cache, names = policy_fixture
    cache.weights = {(n, FORMAT): '/synthetic' for n in names[:-1]}
    with pytest.raises(ValueError, match='candidate missing'):
        activate_policy(cache, bound)


def test_policy_refuses_dependency_mutation_during_verification(policy_fixture, monkeypatch):
    from pathlib import Path
    from prismaquant import joint_served_activation as owner
    bound, policy, cache, names = policy_fixture
    original = owner.derive_policy
    def racing_read(prepared):
        result = original(prepared)
        path = Path(policy['census']['path'])
        path.write_bytes(path.read_bytes() + b'\n')
        return result
    monkeypatch.setattr(owner, 'derive_policy', racing_read)
    with pytest.raises(ValueError, match='changed during verification'):
        owner.verify_policy(bound)


def test_handoff_keeps_qualified_activation_but_exports_priced_group_value(policy_fixture, tmp_path, monkeypatch):
    import torch
    from tessera.cached_unit import tensor_identity
    from prismaquant import joint_aura, joint_aura_rows, joint_catalog_extension
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.production_weight_cache import _cb_cache_tensor_identity
    from prismaquant.streamed_model_identity import _streamed_identity_record
    from prismaquant.tessera_joint_allocation import PREPARED_SCHEMA, bind_allocation_payload

    bound, policy, cache, names = policy_fixture
    cache.weights = {(n, FORMAT): '/synthetic' for n in names}
    activate_policy(cache, bound)
    source = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    original_weight = tensor_identity(source)
    source_weight = _cb_cache_tensor_identity(source)
    assert original_weight['sha256'] != source_weight['content_sha256']
    source_model = _streamed_identity_record(
        config_dict={'fixture': 'assignment diagnostics'}, mapping={'fixture.weight': 'fixture.safetensors'},
        shards=[{'path': '/fixture/fixture.safetensors', 'size': 1, 'sha256': 'a'*64}],
        checkpoint_weight_map=None, source_model='/fixture/model', resolved_commit=None)
    arithmetic = dict(joint_aura.arithmetic_identity(torch.float32), served_activation_policy=bound)
    probe = {'schema': 'prismaquant.joint_aura.probes.v2', 'seed_base': 237000, 'n_probes': 4,
             'calibration_sha256': 'c'*64, 'producer_source_sha256': 'd'*64,
             'source_model': source_model, 'distribution': 'rademacher', 'normalization': 'global_kl_fisher',
             'temperature': 1.0, 'arithmetic': arithmetic, 'calibration_shape': [2, 4],
             'calibration_dtype': 'torch.int64'}
    probe_digest = joint_aura_rows.joint_identity_sha256(probe)
    costs, cells, receipts, anchors = {}, {}, {}, {}
    for name in names:
        qualified = activation_identity(format_registry.get_format(FORMAT), cache.activation_max_abs, name)
        priced = activation_identity(format_registry.get_format(FORMAT), joint_activation_maxima(cache), name)
        rendered = dict(source_weight, content_sha256=joint_aura_rows.joint_identity_sha256(
            {'render': name, 'format': 'TESSERA_E4M3_K1_R1024'}))
        base = dict(schema='prismaquant.joint_aura.operator.v2', qname=name,
                    probe_identity_sha256=probe_digest, source_weight=source_weight, arithmetic=arithmetic)
        operators = {
            FORMAT: dict(base, format=FORMAT, rendered_weight=rendered, activation=priced,
                         served_activation_policy=operator_policy_record(bound, policy, name, FORMAT, qualified)),
            'BF16': dict(base, format='BF16', rendered_weight=source_weight,
                         activation=activation_identity(format_registry.get_format('BF16'), {}, name)),
        }
        costs[name] = {
            fmt: joint_aura_rows.make_joint_aura_entry(
                operator_identity=copy.deepcopy(operator), probe_identity=copy.deepcopy(probe),
                signed_components=[dict(weight=value, activation=0.0, mixed=0.0, total=value)
                                   for value in signed])
            for (fmt, operator), signed in zip(operators.items(), ([1., -2., 3., -4.], [0.] * 4))
        }
        record = {'blob_sha256': 'a'*64, 'identity': {'unit': name, 'source': original_weight}}
        cells[name, FORMAT] = dict(record=record, render_origin='encoded')
        receipts[name, FORMAT] = dict(source_weight=source_weight, rendered_weight=rendered,
            activation=qualified, wire_sha256=record['blob_sha256'], render_origin='encoded',
            render_comparison='independent_render_vs_wire',
            encoding_identity_sha256=canonical_json_sha256(record['identity'], where='fixture encoding'))
        anchors[name] = {FORMAT: dict(input_global_scale=qualified['input_global_scale'],
            hessian_identity={'supplied': True, 'applied': True}, tessera_family='TESSERA_E4M3_K1',
            tessera_body_rate_q256=1024, wire_bytes=16, activation_contract='fp8_e4m3',
            activation_quantized=True, output_mse=999.)}
    roster = {name: (FORMAT, 'BF16') for name in names}
    inputs = {'merged_cost': {'path': '/fixture/anchors.pkl', 'sha256': 'd'*64}}
    draw = dict(fit_ids_sha256='f'*64, seed=0, nsamples=2, seqlen=4)
    calibration = dict(calibration_sha256='c'*64, shape=[2, 4], provenance=draw)
    original = dict(model='/fixture/model', nsamples=2, seqlen=4, layer_stride=1, max_act_rows=4,
                    hessian=dict(supplied=True, capture_sha256='e'*64, calibration_identity=draw),
                    activation_static_scales={'units': {}, 'policy': 'fixture'}, wire_dir='/fixture/wire',
                    calibration_cache={'path': '/fixture/capture', 'sha256': '1'*64})
    data = SimpleNamespace(inputs=inputs, formats_by_qname=roster, cells=cells,
        payload={'costs': anchors, 'provenance': original},
        census={'unit_shapes': {name: [2, 2] for name in names}},
        manifest={'identity': {'units': {name: {'weight': original_weight} for name in names}}})
    census = dict(render_origins={'encoded': len(names), 'synthesized_from_wire': 0},
                  render_comparisons={'independent_render_vs_wire': len(names), 'wire_round_trip_only': 0})
    shared = dict(schema=PREPARED_SCHEMA, reader_identity={'fixture': 'reader'},
                  projection_backend=arithmetic['projection_backend'], **census)
    kwargs = dict(plan_sha256='2'*64, prepared_binding={'path': '/fixture/prepared.json', 'sha256': 'c'*64})
    prepared = dict(shared, status='complete', plan_sha256=kwargs['plan_sha256'],
        source_model_identity=source_model, calibration_input=calibration, measured_cells=len(names),
        formats_by_qname={name: list(fmts) for name, fmts in roster.items()}, served_activation_policy=bound)
    metadata = dict(shared, inputs=inputs, verified_cells=receipts)
    joint = dict(schema='prismaquant.aura_cost.v1', costs=costs, formats=[FORMAT, 'BF16'],
        stats={name: dict(h_trace=1., n_params=4, in_features=2, out_features=2) for name in names},
        provenance=dict(cost_mode='aura', joint_activation=True, served_activation_policy=bound,
            cost_currency='joint_aura_predicted_dloss', tessera_joint_anchors=dict(
                plan_sha256=kwargs['plan_sha256'], prepared=kwargs['prepared_binding'], inputs=inputs,
                calibration_input=calibration, measured_cells=len(names), **census)))
    # This test isolates the handoff from the independently tested full
    # capture/extension authenticator, and verifies that gate is still called.
    checked = []
    monkeypatch.setattr(joint_catalog_extension, 'require_extension', lambda *a, **k: checked.append(k))
    # A v2 extension embeds the original Stage A run header (PQ #993); the
    # gate receives exactly that header.
    header = {'synthetic': True}
    extension = {'schema': joint_catalog_extension.SCHEMA,
                 'inputs': {'original_prepared': policy['original_prepared'],
                            'extended_prepared': kwargs['prepared_binding'],
                            'extended_plan': {'sha256': kwargs['plan_sha256']}},
                 'adjoint_run_header': header}
    joint['provenance']['catalog_extension'] = write(tmp_path/'extension.json', extension)
    original = copy.deepcopy(metadata['verified_cells'])
    result = bind_allocation_payload(joint, data, prepared, metadata, **kwargs)
    assert checked and metadata['verified_cells'] == original
    assert checked[0]['run_header'] == header
    for name in names:
        expected = policy_group(policy, name, FORMAT)[1]['input_global_scale']
        assert result['costs'][name][FORMAT]['input_global_scale'] == expected
        assert result['costs'][name][FORMAT]['joint_operator_identity'] == joint['costs'][name][FORMAT]['joint_operator_identity']
        assert result['costs'][name][FORMAT]['predicted_dloss'] == joint['costs'][name][FORMAT]['predicted_dloss']


def test_alternate_reader_is_hash_bound_and_used_for_every_dependency(policy_fixture, monkeypatch):
    from pathlib import Path
    from prismaquant import joint_served_activation as owner
    bound, policy, cache, names = policy_fixture
    monkeypatch.setattr(owner, '_VERIFIED', {})
    reads = []
    def pinned_read(binding):
        reads.append(binding['path'])
        return Path(binding['path']).read_bytes()
    assert owner.verify_policy(bound, read_bound=pinned_read) == policy
    # The policy and all three of its calibrated dependencies came through the reader.
    assert set(reads) == {bound['path'], policy['original_prepared']['path'],
                          policy['original_cache']['path'], policy['census']['path']}

    monkeypatch.setattr(owner, '_VERIFIED', {})
    def drifting_read(binding):
        raw = Path(binding['path']).read_bytes()
        return raw + b' ' if binding['path'] == policy['census']['path'] else raw
    with pytest.raises(ValueError, match='alternate pinned reader changed bound content'):
        owner.verify_policy(bound, read_bound=drifting_read)


# -- several added routed A4 formats (PQ #1437) --------------------------------

R768 = 'TESSERA_E2M1_K2_R768'


def _prepared_binding(policy):
    return policy['original_prepared']


def test_an_unset_format_list_derives_the_v1_policy(policy_fixture):
    from prismaquant.joint_served_activation import SCHEMA, policy_formats
    bound, policy, cache, names = policy_fixture
    assert policy['schema'] == SCHEMA and policy['format'] == FORMAT and 'formats' not in policy
    assert policy_formats(policy) == (FORMAT,)
    assert derive_policy(_prepared_binding(policy)) == policy


def test_a_v2_policy_prices_every_listed_a4_format_at_the_group_scale(policy_fixture, tmp_path, monkeypatch):
    from prismaquant.joint_served_activation import SCHEMA_V2, policy_formats
    _bound, v1, cache, names = policy_fixture
    monkeypatch.setenv('PRISMAQUANT_PROD_ACT_SCALES', '0')
    policy = derive_policy(_prepared_binding(v1), formats=[R768, FORMAT])
    assert policy['schema'] == SCHEMA_V2 and policy['formats'] == [R768, FORMAT] and 'format' not in policy
    assert policy_formats(policy) == (R768, FORMAT)
    # The group maxima are the unit's, so they are the v1 policy's.
    assert policy['effective_max_abs'] == v1['effective_max_abs']
    bound = write(tmp_path/'policy-v2.json', policy)
    assert verify_policy(bound) == policy
    for fmt in (R768, FORMAT):
        assert policy_group(policy, names[0], fmt) == policy_group(v1, names[0], FORMAT)
    assert policy_group(policy, names[0], 'TESSERA_E4M3_K1_R1024') is None
    cache.weights = {(n, fmt): '/synthetic' for n in names for fmt in (R768, FORMAT)}
    activate_policy(cache, bound)
    view = joint_activation_maxima(cache)
    expected = policy_group(policy, names[0], R768)[1]['input_global_scale']
    for fmt in (R768, FORMAT):
        a4 = activation_identity(format_registry.get_format(fmt), view, names[0])
        assert a4['activation_max_abs'] == 5.0 and a4['input_global_scale'] == expected


def test_a_v2_policy_needs_every_format_for_every_member(policy_fixture, tmp_path):
    _bound, v1, cache, names = policy_fixture
    policy = derive_policy(_prepared_binding(v1), formats=[R768, FORMAT])
    bound = write(tmp_path/'policy-v2.json', policy)
    cache.weights = {(n, fmt): '/synthetic' for n in names for fmt in (R768, FORMAT)}
    del cache.weights[names[1], R768]
    with pytest.raises(ValueError, match=f'candidate missing for .*: {R768}'):
        activate_policy(cache, bound)


@pytest.mark.parametrize('formats, match', [
    ([FORMAT, R768], 'sorted unique'),
    ([R768, R768], 'sorted unique'),
    (['TESSERA_E4M3_K1_R1152'], 'not A4'),
    (['TESSERA_E4M3_K1_R1024'], 'not A4'),
])
def test_a_v2_policy_refuses_an_unsorted_or_non_a4_format_list(policy_fixture, formats, match):
    _bound, v1, _cache, _names = policy_fixture
    with pytest.raises(ValueError, match=match):
        derive_policy(_prepared_binding(v1), formats=formats)


def test_a_v2_policy_refuses_a_format_a_member_already_offers(policy_fixture, tmp_path):
    from pathlib import Path
    _bound, v1, _cache, _names = policy_fixture
    prepared = json.loads(Path(v1['original_prepared']['path']).read_bytes())
    prepared['formats_by_qname'] = {n: ['TESSERA_E4M3_K1_R1024', R768, 'BF16']
                                    for n in prepared['formats_by_qname']}
    offered = write(tmp_path/'prepared-offers-r768.json', prepared)
    with pytest.raises(ValueError, match='only price newly added'):
        derive_policy(offered, formats=[R768, FORMAT])
    assert derive_policy(offered, formats=[FORMAT])['formats'] == [FORMAT]


def test_verified_activation_policy_keeps_local_cache_checks(policy_fixture, monkeypatch):
    from prismaquant import joint_served_activation as served

    bound, policy, cache, names = policy_fixture
    monkeypatch.setenv("PRISMAQUANT_PROD_ACT_SCALES", "0")
    cache.weights = {(name, FORMAT): "/synthetic" for name in names}
    monkeypatch.setattr(served, "verify_policy", lambda *_: pytest.fail("policy was re-derived"))
    assert served.activate_verified_policy(cache, bound, policy) is policy
    assert joint_activation_maxima(cache)[FORMAT_MAXIMA_KEY][FORMAT] == policy["effective_max_abs"]
    cache.weights.pop((names[0], FORMAT))
    with pytest.raises(ValueError, match="new A4 candidate missing"):
        served.activate_verified_policy(cache, bound, policy)


# Stage B must register the served A4 arithmetic before pricing or caching.
def test_a4_requires_registered_operator_and_returns_exact_build(monkeypatch):
    calls = []
    identity = {"backend": "registered_op", "image_content_sha256": "a" * 64}
    def bind(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(as_record=lambda: identity)
    monkeypatch.setattr(contract, "bind_served_quantizer_identity", bind)
    result = bind_joint_served_quantizer({"q": ["BF16", "TESSERA_E2M1_K2_R896"]})
    assert result == identity
    assert len(calls) == 1 and calls[0]["require"] is True


def test_a4_registration_failure_is_not_a_model_fallback(monkeypatch):
    def refuse(**kwargs):
        raise contract.ServedQuantizerUnboundError("operator unavailable")
    monkeypatch.setattr(contract, "bind_served_quantizer_identity", refuse)
    with pytest.raises(contract.ServedQuantizerUnboundError, match="operator unavailable"):
        bind_joint_served_quantizer({"q": ["TESSERA_E2M1_K2_R896"]})


def test_a16_does_not_require_vllm_extension(monkeypatch):
    def unwanted(**kwargs):
        pytest.fail("A16 has no served static activation quantizer")
    monkeypatch.setattr(contract, "bind_served_quantizer_identity", unwanted)
    assert bind_joint_served_quantizer({"q": ["BF16", "TESSERA_BF16_K1_R1024"]}) is None


def test_source_build_retains_stage_a_derivative_and_admitted_prefetch(monkeypatch):
    from prismaquant import cost_streaming, model_profiles
    from prismaquant.joint_cost_quantum import build_quantum_source_runner
    prefetch = dict(max_cache_slots=2, prefetch_workers=1, prefetch_lookahead=1,
                    cache_headroom_gb=2, prefetch_min_available_gb=2,
                    require_prefetched_residency=True)
    derivative = {"schema": "prismaquant.glm_source_derivative.v1", "version": "fixture"}
    def build(path, **kwargs):
        assert path == "/source"
        assert kwargs["source_derivative"] == derivative
        assert {k: kwargs[k] for k in prefetch} == prefetch
        assert kwargs["attn_implementation"] == "eager"
        return "built"
    monkeypatch.setattr(cost_streaming, "build_streamed_causal_lm", build)
    monkeypatch.setattr(model_profiles, "detect_profile", lambda _: None)
    config = {"model": "/source", "execution": {"source_derivative": derivative},
              "source_prefetch": prefetch}
    assert build_quantum_source_runner(config, offload_folder="/offload") == "built"
    config.pop("source_prefetch")
    with pytest.raises(ValueError, match="complete source_prefetch"):
        build_quantum_source_runner(config, offload_folder="/offload")
