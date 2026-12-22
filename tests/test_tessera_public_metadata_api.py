"""The producer metadata API supplies facts without importing serving code."""
import copy
from pathlib import Path
import sys

import pytest
from tessera import metadata

from prismaquant import lane_eligibility as lane
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot, RuntimeContractSnapshot
from tests.tessera_producer_process import run_producer_script

_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def installed_metadata_bytes():
    return installed_runtime_snapshot().raw


@pytest.fixture
def fresh_snapshot(installed_metadata_bytes):
    return RuntimeContractSnapshot(installed_metadata_bytes, 'fresh-api-boundary')


def test_missing_api_version_refuses_the_table(monkeypatch, fresh_snapshot):
    monkeypatch.setattr(metadata, 'METADATA_API_VERSION', 'unknown')
    with pytest.raises(lane.LaneEligibilityError, match='incompatible Tessera metadata API'):
        fresh_snapshot.eligibility


def test_missing_public_capability_refuses_the_table(monkeypatch, fresh_snapshot):
    monkeypatch.delattr(metadata, 'parse_smoke_record')
    with pytest.raises(lane.LaneEligibilityError, match='callable.*parse_smoke_record'):
        fresh_snapshot.eligibility


def test_missing_public_module_refuses_without_a_serving_fallback(monkeypatch, fresh_snapshot):
    monkeypatch.setitem(sys.modules, 'tessera.metadata', None)
    with pytest.raises(lane.LaneEligibilityError, match='public metadata API'):
        fresh_snapshot.eligibility


def test_the_public_grammar_returns_caller_owned_record_rows():
    record = {'instrument': 'tools/smoke.py', 'rule': 'owned observed scoring rule',
              'reference': None, 'rows': [{'prompt': 'p', 'form': 'pure_greedy',
              'interface': 'raw_completion', 'status': 'recorded', 'reference_status': None}]}
    before = copy.deepcopy(record)
    result = metadata.parse_smoke_record(record, control=None, where='owned.record')
    result['rows'][0]['status'] = 'repetitive'
    assert record == before
    assert metadata.derive_smoke_status({'status': 'recorded', 'record': record}) == 'recorded'


def test_pinned_metadata_parses_in_a_fresh_serving_free_process(tmp_path):
    child = '''
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
snapshot = installed_runtime_snapshot()
assert len(snapshot.eligibility.cells) == 106
assert snapshot.sha256 == '30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef'
snapshot.require_exact_pin()
from types import SimpleNamespace
from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_T2
from prismaquant.commingling_receipt import _admit_rungs, _routed_library
_admit_rungs(SimpleNamespace(family='TESSERA_BF16_K1', structure='dense'), [2048, 2560, 3072, 3584])
_admit_rungs(SimpleNamespace(family='TESSERA_E4M3_K1', structure='routed_moe', activation_contract=FP8_T2),
             [512, 768, 1024, 1280])
assert _routed_library(('tessera::routed_window_classes', 'native_routed_window_classes_bf16'),
                       BF16_ACTIVATION_CONTRACT, uniform=False) == 'value'
from prismaquant.tessera_runtime_contract import TESSERA_DEV_PIN_COMMIT
from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
pin = load_tessera_serving_runtime_pin()
assert pin.commit == pin.producer_commit == TESSERA_DEV_PIN_COMMIT == 'fd7b0af2d198846d243c71414a763b6dd2ebd17e'
assert not any(name == 'tessera.serving' or name.startswith('tessera.serving.') for name in sys.modules)
print('PUBLIC-METADATA-OK')
'''
    assert run_producer_script(tmp_path, child) == 'PUBLIC-METADATA-OK'


@pytest.mark.parametrize('consumer', ['fused', 'image'])
def test_producer_consumers_execute_without_serving_or_tensor_imports(tmp_path, consumer):
    if consumer == 'fused':
        child = '''
from tessera.metadata import fused_module
from prismaquant.tessera_glm_ownership import glm_fused_sibling_group, glm_fused_sibling_leaf_mapping
expected = [
    ('gate_up_proj', ('gate_proj', 'up_proj')),
    ('in_proj_qkvbfg_a', ('q_proj', 'k_proj', 'v_proj', 'b_proj', 'f_a_proj', 'g_a_proj')),
    ('fused_qkv_a_proj', ('q_a_proj', 'kv_a_proj_with_mqa')),
    ('wk_weights_proj', ('wk', 'weights_proj')),
]
assert list(glm_fused_sibling_leaf_mapping().items()) == expected
for prefix in ('model.layers.0.', 'model.language_model.layers.0.'):
    attention = prefix + 'self_attn.'
    config = {'text_config': {'layer_types': ['linear_attention']}}
    for leaf in (*expected[1][1], 'forget_gate.f_a_proj'):
        assert glm_fused_sibling_group(attention + leaf, config=config) == attention + 'in_proj_qkvbfg_a'
        assert glm_fused_sibling_group(attention + leaf + '.weight', config=config) == attention + 'in_proj_qkvbfg_a'
    assert config == {'text_config': {'layer_types': ['linear_attention']}}
    for config in (None, {}, {'layer_types': ['full_attention']},
                   {'text_config': {'layer_types': ['deepseek_sparse_attention']}}):
        assert glm_fused_sibling_group(attention + 'q_proj', config=config) is None
    for leaf in expected[2][1]:
        assert glm_fused_sibling_group(attention + leaf) == attention + 'fused_qkv_a_proj'
        assert glm_fused_sibling_group(attention + leaf, config={'text_config': {'q_lora_rank': None}}) is None
    for leaf in expected[3][1]:
        assert glm_fused_sibling_group(attention + 'indexer.' + leaf) == attention + 'indexer.wk_weights_proj'
    assert glm_fused_sibling_group(attention + 'o_proj', config={'layer_types': ['linear_attention']}) is None
    assert glm_fused_sibling_group(prefix + 'mlp.shared_experts.gate_proj') == prefix + 'mlp.shared_experts.gate_up_proj'
    tensor = attention + 'q_proj.weight'
    architecture = 'Glm5NextForConditionalGeneration'
    assert fused_module(tensor)[0] == attention + 'qkv_proj'
    assert fused_module(tensor, architecture, tensor_names=[]) is None
    assert fused_module(tensor, architecture, tensor_names=[attention + 'b_proj.weight'])[0] == attention + 'in_proj_qkvbfg_a'
    assert fused_module(tensor, architecture, config={'layer_types': ['full_attention']},
                        tensor_names=[attention + 'b_proj.weight']) is None
'''
    else:
        child = '''
from copy import deepcopy
import json
import os
from pathlib import Path
from pytest import MonkeyPatch
from tessera import image_metadata as image
from prismaquant.shipcard import open_checkpoint_snapshot
from prismaquant.tessera_route_receipt import (
    _check_runtime_image_declaration, check_scoped_route_receipt, TesseraRouteReceiptError)
from test_tessera_scoped_route_receipt import fixture
requested = 'example/runtime@sha256:' + 'a' * 64
other = 'example/runtime@sha256:' + 'b' * 64
record = {'schema': 'tessera.runtime_image/1', 'refused': False,
          'resolved_reference': requested, 'repo_digests': [requested],
          'local_id': 'fixture-local-id'}
environment = {image.CENSUS_IMAGE_ENV: requested,
               image.CENSUS_DECLARATION_ENV: json.dumps(record)}
declaration = image.declared_reference(requested, env=environment)
assert declaration == {'schema': image.DECLARATION_SCHEMA, 'source': image.DECLARATION_SOURCE,
                       'image': requested, 'env': [image.CENSUS_IMAGE_ENV, image.CENSUS_DECLARATION_ENV],
                       'record': record}
before = deepcopy(declaration)
os.environ[image.CENSUS_IMAGE_ENV] = other
os.environ[image.CENSUS_DECLARATION_ENV] = 'not-json'
assert _check_runtime_image_declaration({'runtime_image_declaration': declaration}, requested) is None
assert declaration == before
with MonkeyPatch.context() as patch:
    for structure in ('dense', 'routed_moe'):
        data = fixture(Path.cwd(), patch, structure=structure)
        with open_checkpoint_snapshot(data[3]) as snapshot:
            verdict = check_scoped_route_receipt(
                data[0], data[1]["layer_config_json"], build=data[2], checkpoint_snapshot=snapshot)
        assert verdict['n_records'] == 2
        assert verdict['served_routes'] and verdict['served_decoders']
for updates, target, reason in (
    ({'refused': True, 'reason': 'image_absent'}, requested, 'image_declaration_refused'),
    ({'schema': 'unknown'}, requested, 'image_declaration_unreadable'),
    ({'resolved_reference': other}, requested, 'image_declaration_inconsistent'),
    ({'repo_digests': []}, requested, 'image_declaration_inconsistent'),
    ({}, other, 'image_declaration_mismatch'),
):
    changed = {**record, **updates}
    try:
        image.declared_reference(target, env={image.CENSUS_IMAGE_ENV: requested,
            image.CENSUS_DECLARATION_ENV: json.dumps(changed)})
    except image.RuntimeImageError as error:
        expected = f'{reason}: {error}'
        assert error.payload == {'refused': True, 'reason': reason, 'requested': target,
                                 **({'env': [image.CENSUS_DECLARATION_ENV]} if reason == 'image_declaration_unreadable'
                                    else {'declared': requested})}
    else:
        raise AssertionError('invalid declaration admitted')
    try:
        _check_runtime_image_declaration({'runtime_image_declaration': {**declaration, 'record': changed}}, target)
    except TesseraRouteReceiptError as error:
        assert str(error) == expected
        assert isinstance(error.__cause__, image.RuntimeImageError)
    else:
        raise AssertionError('invalid receipt declaration admitted')
for environment in ({}, {image.CENSUS_IMAGE_ENV: requested},
                    {image.CENSUS_DECLARATION_ENV: json.dumps(record)}):
    try:
        image.declared_reference(requested, env=environment)
    except image.RuntimeImageError as error:
        assert error.payload == {'refused': True, 'reason': 'image_declaration_missing',
                                 'requested': requested, 'env': [image.CENSUS_IMAGE_ENV, image.CENSUS_DECLARATION_ENV]}
    else:
        raise AssertionError('missing env pair admitted')
for raw in ('not-json', '[]', 'true', '{}'):
    try:
        image.declared_reference(requested, env={image.CENSUS_IMAGE_ENV: requested,
            image.CENSUS_DECLARATION_ENV: raw})
    except image.RuntimeImageError as error:
        assert error.payload == {'refused': True, 'reason': 'image_declaration_unreadable',
                                 'requested': requested, 'env': [image.CENSUS_DECLARATION_ENV]}
    else:
        raise AssertionError('malformed declaration admitted')
'''
    child += '''
assert not any(name == 'tessera.serving' or name.startswith('tessera.serving.') or
               name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'} for name in sys.modules)
print('PUBLIC-CONSUMER-OK')
'''
    assert run_producer_script(tmp_path, child, include_tests=True) == 'PUBLIC-CONSUMER-OK'


def test_package_keeps_the_serving_runtime_outside_the_dependency_boundary():
    """Production modules consume metadata without importing Tessera serving."""
    import ast

    def is_serving(name):
        return name == 'tessera.serving' or name.startswith('tessera.serving.')

    loader_imports = {
        "prismaquant.pact_checkpoint_files.verified_module_tensors":
            ("tessera.serving.scheme", ("validate_tessera_scheme",)),
        "prismaquant.pact_campaign_roles._serving_contract_mapper":
            ("tessera.serving.contract", ("contract_path", "construction_entry", "load_serving_contract", "vllm_module_name")),
    }
    violations = []
    for path in sorted((_ROOT / 'prismaquant').rglob('*.py')):
        module = ".".join(path.relative_to(_ROOT).with_suffix("").parts)
        tree = ast.parse(path.read_text())
        allowed = {
            node for fn in tree.body if isinstance(fn, ast.FunctionDef)
            for node in fn.body if isinstance(node, ast.ImportFrom)
            and loader_imports.get(f"{module}.{fn.name}") == (node.module, tuple(alias.name for alias in node.names))
        }
        for node in ast.walk(tree):
            if node in allowed:
                continue
            if isinstance(node, ast.Import):
                forbidden = any(is_serving(alias.name) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                forbidden = is_serving(node.module or '') or (
                    node.module == 'tessera' and any(is_serving('tessera.' + alias.name) for alias in node.names))
            elif isinstance(node, ast.Call) and any(
                    isinstance(arg, ast.Constant) and isinstance(arg.value, str) and is_serving(arg.value)
                    for arg in node.args):
                function = ast.unparse(node.func)
                forbidden = function.endswith(('.files', '.import_module')) or function == '__import__'
            else:
                continue
            if forbidden:
                violations.append(f'{path.relative_to(_ROOT)}:{node.lineno}')
    assert not violations, violations


@pytest.mark.parametrize('change', [{}, {'top_k': 1024}, {'regime': 'batch'}, {'grade': 'kl_full_vocab'}])
def test_graph_equality_records_never_claim_served_kl(change):
    entry = dict(kind='graph_equality', top_k=None, regime='decode',
                 execution_modes=['eager'], receipt='docs/measurements/2026-09-30-glm-nightly-cells-and-graph-equivalence.md')
    payload = dict(grade=change.get('grade', 'route_only'), kl=[entry],
                   smoke=dict(status='not_recorded', receipt=None))
    entry.update({k: v for k, v in change.items() if k != 'grade'})
    if change:
        with pytest.raises(lane.LaneEligibilityError):
            lane.parse_cell_evidence(payload, 'graph', cell_regime=entry['regime'], execution_modes=['eager'],
                                     schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V6)
    else:
        evidence = lane.parse_cell_evidence(payload, 'graph', cell_regime='decode', execution_modes=['eager'],
                                            schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V6)
        assert evidence.grade == 'route_only'


def test_cell_evidence_refuses_a_repeated_kl_receipt_without_changes():
    entry = dict(kind='graph_equality', top_k=None, regime='decode',
                 execution_modes=['eager'], receipt='docs/measurements/graph-equality.md')
    payload = dict(grade='route_only', kl=[entry, copy.deepcopy(entry)],
                   smoke=dict(status='not_recorded', receipt=None))
    before = copy.deepcopy(payload)
    with pytest.raises(lane.LaneEligibilityError) as error:
        lane.parse_cell_evidence(payload, 'graph', cell_regime='decode', execution_modes=['eager'],
                                 schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V6)
    assert str(error.value) == 'graph.kl repeats an entry; the field is a set of receipts'
    assert payload == before
