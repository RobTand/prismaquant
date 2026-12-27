"""Closed derivative identity and immutable original-capture compatibility."""
import copy
import hashlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import subprocess

import pytest
import torch

from prismaquant import glm_source_derivative as derivative
from prismaquant.joint_aura import source_execution_identity
from prismaquant.model_profiles.glm5_next import Glm5NextProfile
from prismaquant.model_profiles.default import DefaultProfile

EVIDENCE = Path(__file__).resolve().parents[1] / 'experiments/measurements/glm-derivative-contract-20260908'
DRIVER = Path(__file__).resolve().parents[1] / 'tools/build_glm_derivative_image.py'


@pytest.mark.parametrize("mode", ["help", "contract"])
def test_real_driver_bootstrap_works_without_package_or_torch(tmp_path, mode):
    blocker = tmp_path / "blocked"
    blocker.mkdir()
    for name in ("torch", "digests"):
        (blocker / (name + ".py")).write_text(
            "raise RuntimeError('ambient dependency must not be imported')\n")
    package = blocker / "prismaquant"
    package.mkdir()
    (package / "__init__.py").write_text(
        "raise RuntimeError('package initializer must not run')\n")
    probe = '''
import hashlib, json, runpy, sys
from pathlib import Path
scope = runpy.run_path(sys.argv[1])
contract = scope["_contract"]
assert "torch" not in sys.modules and "prismaquant" not in sys.modules
path = Path(sys.argv[2])
raw = path.read_bytes()
build = json.loads(raw)
assert scope["file_sha256hex"](path) == hashlib.sha256(raw).hexdigest()
binding = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
assert contract["bound_json"](binding, "actual image build") == build
assert scope["ORIGINAL_MODELING_SHA256"] == build["original_modeling_sha256"]
assert scope["CORRECTED_MODELING_SHA256"] == build["corrected_modeling_sha256"]
assert scope["_runtime_identity"]["image_content_sha256"](build["original_image"]) == scope["ORIGINAL_IMAGE_CONTENT_SHA256"]
try:
    scope["corrected_source"](b"not reviewed modeling source")
except ValueError as error:
    assert str(error) == "GLM source derivative: original modeling source differs"
else:
    raise AssertionError("unreviewed source bytes accepted")

'''
    command = ([sys.executable, str(DRIVER), "--help"] if mode == "help"
               else [sys.executable, "-c", probe, str(DRIVER),
                     str(EVIDENCE / "image-build-result.json")])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True,
                            env={"PYTHONPATH": str(blocker), "PYTHONSAFEPATH": "1",
                                 "PATH": "/usr/bin:/bin"})
    assert result.returncode == 0, result.stderr
    if mode == "help":
        assert "--base-archive" in result.stdout



def write_bound(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def fixture_policy(tmp_path):
    build = json.loads((EVIDENCE/'image-build-result.json').read_text())
    return dict(schema=derivative.SCHEMA, version=derivative.VERSION,
                image_build=write_bound(tmp_path/'build.json', build))


@pytest.fixture
def observed(tmp_path, monkeypatch):
    policy = fixture_policy(tmp_path)
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(_attn_implementation='eager')
    current = dict(declaration=derivative.declaration(), gates={'unit': {'lower_bound': -5}},
                   image_content_sha256=derivative.CORRECTED_IMAGE_CONTENT_SHA256)
    monkeypatch.setattr(derivative, '_observe', lambda *_: copy.deepcopy(current))
    monkeypatch.setenv('PRISMAQUANT_CONTAINER_CONTENT_SHA256', derivative.CORRECTED_IMAGE_CONTENT_SHA256)
    return model, policy, current


def test_original_runtime_identity_is_exact_v1_and_declaration_does_not_enable():
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(_attn_implementation='eager', _experts_implementation='eager')
    assert Glm5NextProfile().source_derivative_contract() == derivative.declaration()
    assert DefaultProfile().source_derivative_contract() is None
    assert source_execution_identity(model) == {
        'schema': 'prismaquant.joint_aura.source_execution.v1',
        'modules': {'': {'attention': 'eager', 'experts': 'eager'}}}


@pytest.mark.parametrize('changed', ['co_filename', 'co_flags', 'co_consts', 'nested_filename', 'none'])
def test_callable_auth_compares_source_metadata_flags_constants_and_nested_code(changed):
    import types
    source = 'def outer():\n    def inner():\n        return 7\n    return inner()\n'
    scope = {}
    exec(compile(source, '/pinned/source.py', 'exec', dont_inherit=True), scope)
    function = scope['outer']
    expected = derivative._code_at(compile(source, '/pinned/source.py', 'exec', dont_inherit=True), ('outer',))
    if changed == 'none':
        derivative._require_code(function, expected, 'fixture')
        return
    if changed == 'nested_filename':
        constants = tuple(value.replace(co_filename='/foreign.py') if isinstance(value, types.CodeType) else value
                          for value in expected.co_consts)
        expected = expected.replace(co_consts=constants)
    else:
        replacement = {'co_filename': '/foreign.py', 'co_flags': expected.co_flags ^ 0x1000000,
                       'co_consts': expected.co_consts + (99,)}[changed]
        expected = expected.replace(**{changed: replacement})
    with pytest.raises(ValueError, match='callable code changed'):
        derivative._require_code(function, expected, 'fixture')


def test_binding_is_model_local_and_enters_v2_identity(observed):
    model, policy, current = observed
    value = derivative.bind_source_derivative(model, Glm5NextProfile(), policy)
    before = source_execution_identity(model)
    assert before['schema'] == 'prismaquant.joint_aura.source_execution.v2'
    assert before['source_derivative'] == value
    value['gates']['unit']['lower_bound'] = -9
    policy['version'] = 'mutated caller dictionary'
    assert source_execution_identity(model) == before
    assert source_execution_identity(torch.nn.Linear(2, 2))['schema'].endswith('.v1')
    current['gates']['unit']['lower_bound'] = -4
    with pytest.raises(ValueError, match='execution changed'):
        source_execution_identity(model)


@pytest.mark.parametrize('mutation', ['image', 'profile', 'policy', 'build', 'config'])
def test_binding_refuses_unreviewed_inputs(observed, monkeypatch, mutation):
    model, policy, _ = observed
    profile = Glm5NextProfile()
    if mutation == 'image':
        monkeypatch.setenv('PRISMAQUANT_CONTAINER_CONTENT_SHA256', '0'*64)
    elif mutation == 'profile':
        profile = DefaultProfile()
    elif mutation == 'policy':
        policy['enable_anything'] = True
    else:
        build = json.loads(Path(policy['image_build']['path']).read_text())
        if mutation == 'build':
            build['changed_payload_files'].append('/extra.py')
        else:
            build['corrected_image']['Config']['Env'].append('UNREVIEWED=1')
        policy['image_build'] = write_bound(Path(policy['image_build']['path']), build)
    with pytest.raises(ValueError):
        derivative.bind_source_derivative(model, profile, policy)


def test_binding_refuses_later_manifest_mutation_or_removal(observed):
    model, policy, _ = observed
    derivative.bind_source_derivative(model, Glm5NextProfile(), policy)
    with pytest.raises(ValueError, match='cannot remove'):
        derivative.bind_source_derivative(model, Glm5NextProfile(), None)
    Path(policy['image_build']['path']).write_text('{}')
    with pytest.raises(ValueError, match='image build bytes changed'):
        source_execution_identity(model)


def test_closed_transform_refuses_other_source_bytes(monkeypatch):
    raw = ('before\n'+derivative.ORIGINAL_EXPRESSION+'\nafter\n').encode()
    expected = raw.replace(derivative.ORIGINAL_EXPRESSION.encode(), derivative.CORRECTED_EXPRESSION.encode())
    monkeypatch.setattr(derivative, 'ORIGINAL_MODELING_SHA256', hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(derivative, 'CORRECTED_MODELING_SHA256', hashlib.sha256(expected).hexdigest())
    assert derivative.corrected_source(raw) == expected
    with pytest.raises(ValueError, match='original modeling source differs'):
        derivative.corrected_source(raw+b'additional code')


def test_real_image_build_preserves_config_layers_and_source():
    build = json.loads((EVIDENCE/'image-build-result.json').read_text())
    assert derivative.validate_image_build(build) == build
    assert len(build['changed_payload_files']) == 1


def native_schedule_fixture():
    result = dict(backwards=[], replay_diagnostics=[], primary_outputs=[])
    for layer in (0, 3, 4):
        for row in (0, 511):
            output = dict(sha256=f'output-{layer}-{row}')
            result['primary_outputs'].append(dict(layer=layer, original_row=row,
                statistics=dict(nonfinite=0), identity=output))
            for seed in range(7000, 7004):
                for arm in ('unobserved_isolated_baseline', 'nonfinal_fork_replay', 'final_original_owner_replay'):
                    key = dict(layer=layer, original_row=row, seed=seed, arm=arm)
                    result['backwards'].append(dict(**key, output=output,
                        cotangent=dict(sha256=f'gradient-{layer}-{row}-{seed}'), stimulus=dict(sha256=f'stimulus-{seed}'),
                        activity=None if arm == 'unobserved_isolated_baseline' else dict(router='same-route')))
                    result['replay_diagnostics'].append(dict(**key, output_identity=output,
                        output_matches_primary=True, backward_completed=True, output=dict(nonfinite=0),
                        leaf_gradient=dict(nonfinite=0, finite_nonzero=1)))
    return result


def test_streamed_builder_checks_binding_and_shuts_down_on_refusal(monkeypatch):
    from prismaquant import cost_streaming, streaming_model
    calls = []
    authentication = object()
    context = SimpleNamespace(max_cache_slots=2)
    runner = SimpleNamespace(model=torch.nn.Linear(2, 2), shutdown=lambda: calls.append('shutdown'))
    def build_context(*args, **kwargs):
        assert kwargs['source_authentication'] is authentication
        calls.append('authenticated_context')
        return context
    monkeypatch.setattr(streaming_model, '_build_streaming_context', build_context)
    monkeypatch.setattr(cost_streaming, 'StreamedCausalLM', lambda *a, **k: runner)
    def bind(model, profile, policy):
        assert model is runner.model and policy == {'closed': 'requested'}
        calls.append('binding')
        raise ValueError('corrected runtime cannot use original execution')
    monkeypatch.setattr(derivative, 'bind_source_derivative', bind)
    with pytest.raises(ValueError, match='cannot use original'):
        cost_streaming.build_streamed_causal_lm('fixture', device=torch.device('cpu'), dtype=torch.bfloat16,
            offload_folder='unused', profile=Glm5NextProfile(), source_derivative={'closed': 'requested'},
            source_authentication=authentication)
    assert calls == ['authenticated_context', 'binding', 'shutdown']


@pytest.mark.parametrize('failure', ['constructor', 'lookahead'])
def test_streamed_builder_retires_context_when_runner_construction_fails(monkeypatch, failure):
    from prismaquant import cost_streaming, streaming_model
    calls = []
    context = SimpleNamespace(max_cache_slots=2, shutdown=lambda: calls.append('shutdown'))
    monkeypatch.setattr(streaming_model, '_build_streaming_context', lambda *a, **k: context)
    def constructor(*args, **kwargs):
        raise RuntimeError('constructor failed')
    monkeypatch.setattr(cost_streaming, 'StreamedCausalLM', constructor)
    with pytest.raises((RuntimeError, ValueError)):
        cost_streaming.build_streamed_causal_lm('fixture', device=torch.device('cpu'), dtype=torch.bfloat16,
            offload_folder='unused', profile=Glm5NextProfile(),
            prefetch_lookahead='invalid' if failure == 'lookahead' else 2)
    assert calls == ['shutdown']


# --- moved from test_recorded_cas_receipt.py ---------------------------------------
# Golden replay of an actual retained receipt, without the retired SDK.

def _recorded_receipt():
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "docs/measurements/artifacts/pq183-lfm-bound-2026-09-05/run09-cas-receipt.json").read_bytes())
