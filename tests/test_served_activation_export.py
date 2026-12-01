"""Bound policy values retain their export admission checks."""
import hashlib
import json
import pickle
from pathlib import Path

import pytest

from prismaquant import tessera_export_lane as export
from prismaquant import joint_served_activation as served
from prismaquant.nvfp4_activation_contract import LEGACY_INPUT_GLOBAL_SCALE_POLICY


def write(path, value, binary=False):
    raw = pickle.dumps(value) if binary else json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


@pytest.fixture(scope='module')
def priced_policy(tmp_path_factory):
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant import model_profiles, stage_inputs

    root = tmp_path_factory.mktemp('priced_policy')
    names = [f'model.language_model.layers.8.mlp.experts.{expert}.{role}_proj'
             for expert in range(2) for role in ('gate', 'up', 'down')]
    census = write(root/'census.json', {'model': '/synthetic', 'unit_shapes': {n: [16,16] for n in names}})
    cache = ProductionWeightCache(weights={}, levers={}, activation_max_abs={name: float(i+1) for i,name in enumerate(names)},
                                  metadata={'inputs': {'census': census}})
    prepared = write(root/'prepared.json', {'status': 'complete',
        'calibration_input': {'shape': [512,512], 'calibration_sha256': '1'*64},
        'production_cache': write(root/'cache.pkl', cache, True), 'source_model_identity': {'synthetic': True},
        'formats_by_qname': {n: ['TESSERA_E4M3_K1_R1024','BF16'] for n in names}})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_profiles, 'detect_profile', lambda _: None)
        patch.setattr(served, '_GROUP_INDEX', {})
        patch.setattr(stage_inputs, '_BOUND_BYTES', {})
        policy = served.derive_policy(prepared)
        units = tuple((name, served.policy_group(policy, name, served.FORMAT)[1]['input_global_scale'])
                      for name in names)
    return json.dumps(policy), units


@pytest.fixture
def selected_policy(tmp_path, monkeypatch, priced_policy):
    from prismaquant import model_profiles, stage_inputs

    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: None)
    monkeypatch.setattr(served, '_VERIFIED', {})
    monkeypatch.setattr(served, '_GROUP_INDEX', {})
    monkeypatch.setattr(stage_inputs, '_BOUND_BYTES', {})
    policy = json.loads(priced_policy[0])
    units = dict(priced_policy[1])
    bound = write(tmp_path/'policy.json', policy)
    payload = {name: {'data_type': 'tessera', 'bits': 4, 'tessera_format': served.FORMAT} for name in units}
    payload['__prismaquant__'] = {
        'tessera_hessian': {'supplied': False, 'text_sha256': 'a'*64, 'fit_ids_sha256': 'b'*64, 'fit_tokens': 4096},
        'tessera_activation_static_scales': {
            'schema': export.PRICED_STATIC_SCALES_SCHEMA, 'units': dict(units),
            'input_global_scale_policy': LEGACY_INPUT_GLOBAL_SCALE_POLICY,
            'activation_scale_grouping': policy['executed_grouping'], 'served_activation_policy': bound,
        },
    }
    path = tmp_path/'layer_config.json'
    path.write_text(json.dumps(payload))
    return path, bound, units


def _scales_file(tmp_path, units):
    from prismaquant.tessera_campaign import write_export_inputs

    _, scales, _ = write_export_inputs(
        tmp_path, hessians=None, hessian_rows={}, hessian_identity={},
        static_scales=units, static_scale_policy=LEGACY_INPUT_GLOBAL_SCALE_POLICY,
    )
    return scales


def test_canonical_executed_policy_admits_exact_priced_file(selected_policy, tmp_path):
    path, bound, units = selected_policy
    scales = _scales_file(tmp_path, units)
    result = export.require_priced_export_inputs(path, input_scales_path=scales)
    assert result['activation_scale_grouping'] == 'executed_group.v1'
    assert result['activation_scale_grouping_qualified'] is False
    assert result['served_activation_policy'] == bound
    assert result['activation_scale_pricing_input_equality_verified'] is True


@pytest.mark.parametrize('change', ['policy_bytes','foreign_member','wrong_group','wrong_scale','missing_policy'])
def test_executed_declaration_cannot_authorize_unbound_values(selected_policy,tmp_path,change):
    path, bound, units = selected_policy
    data=json.loads(path.read_text()); block=data['__prismaquant__']['tessera_activation_static_scales']
    if change=='policy_bytes': Path(bound['path']).write_text('{}')
    elif change=='foreign_member':
        old=next(iter(units)); new=old.replace('layers.8','layers.9')
        units[new]=units.pop(old); data[new]=data.pop(old); block['units']=units
    elif change=='wrong_group': block['activation_scale_grouping']['member_count']-=1
    elif change=='wrong_scale':
        name=next(iter(units)); units[name]*=2; block['units'][name]=units[name]
    else: del block['served_activation_policy']
    path.write_text(json.dumps(data)); scales=_scales_file(tmp_path,units)
    with pytest.raises((ValueError,RuntimeError)):
        export.require_priced_export_inputs(path,input_scales_path=scales)
