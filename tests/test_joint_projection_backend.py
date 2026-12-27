"""Fail-closed projection selection, prewarm and serialized arithmetic policy."""
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from prismaquant import joint_projection_contract
from prismaquant import aura_provenance
from prismaquant import joint_projection_backend as backend
from prismaquant import format_registry as fr
from prismaquant.joint_aura import SignedJointProjectionLease, arithmetic_identity
from prismaquant.joint_aura_rows import joint_identity_sha256
import hashlib
from prismaquant import stage_inputs
from prismaquant.digests import file_sha256hex
from prismaquant.joint_head_walk_quanta import PREPARED_SCHEMA
from prismaquant.joint_stage_b_head import read_joint_stage_plan
from prismaquant.joint_aura import make_joint_probe_identity


def selector(path='missing.so'):
    qualification, _ = joint_projection_contract.projection_qualification()
    return {'name': joint_projection_contract.FUSED_NAME,
            'binary': {'path': str(path), 'sha256': qualification['build']['binary_sha256']}}


def test_reference_remains_available_without_cuda_compiler_or_artifact(monkeypatch):
    monkeypatch.setattr(joint_projection_contract, 'projection_qualification', lambda: pytest.fail('reference read fused qualification'))
    monkeypatch.setattr(backend.kernel, 'load_backend', lambda: pytest.fail('reference compiled GPU code'))
    monkeypatch.setattr(backend, '_runtime_identity', lambda _: pytest.fail('reference inspected GPU runtime'))
    prepared = backend.prewarm_projection_backend(None, device='cpu')
    layer = torch.nn.Linear(8, 4, bias=False)
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8).requires_grad_()
    delta = torch.ones_like(layer.weight)
    with SignedJointProjectionLease({'unit': layer}, {'unit': {'BF16': fr.get_format('BF16')}},
                                    {('unit', 'BF16'): delta}, projection_backend=prepared) as lease:
        lease.begin_probe()
        layer(x).sum().backward()
        values = lease.finish_probe()['unit', 'BF16']
    assert values['weight'] == float((torch.ones((2, 4)).T @ x.detach() * delta).sum())
    assert values['activation'] == values['mixed'] == 0.0
    assert prepared.identity == arithmetic_identity(torch.float32)['projection_backend'] == joint_projection_contract.REFERENCE_IDENTITY


@pytest.mark.parametrize('config', ['fused_fp32_v1', {}, {'name': 'surprise'}, {'name': 'torch', 'enable': True},
    {'name': 'fused_fp32_v1'}, {'name': 'fused_fp32_v1', 'binary': {'path': '/tmp/x', 'sha256': 'a' * 64}},
    {'name': 'fused_fp32_v1', 'binary': {'path': '/tmp/x', 'sha256': None}}])
def test_selector_refuses_unknown_or_unqualified_inputs(config):
    with pytest.raises(ValueError):
        backend.normalize_projection_backend(config)


def test_projection_qualification_refuses_wrong_schema_or_status(tmp_path, monkeypatch):
    path = tmp_path / 'qualification.json'
    monkeypatch.setattr(joint_projection_contract, 'QUALIFICATION_PATH', path)
    for schema, status in (('wrong', 'qualified'), ('prismaquant.joint_projection_qualification.v1', 'pending')):
        raw = json.dumps({'schema': schema, 'status': status}).encode()
        path.write_bytes(raw)
        with pytest.raises(RuntimeError, match=r'\Ajoint projection backend has no qualified packaged runtime\Z'):
            joint_projection_contract.projection_qualification.__wrapped__()
        assert path.read_bytes() == raw
        assert list(tmp_path.iterdir()) == [path]


def test_fused_lease_refuses_missing_explicit_prewarm():
    layer = torch.nn.Linear(8, 4, bias=False)
    with pytest.raises(RuntimeError, match='explicitly prewarmed before the lease'):
        SignedJointProjectionLease({'unit': layer}, {'unit': {'BF16': fr.get_format('BF16')}},
            {('unit', 'BF16'): torch.zeros_like(layer.weight)}, projection_backend=selector())
    assert not layer._forward_hooks


@pytest.mark.parametrize('field', ['torch', 'torch_git', 'cuda', 'machine', 'device', 'headers', 'compiler'])
def test_prewarm_refuses_each_unqualified_runtime_dimension(monkeypatch, field):
    qualification, _ = joint_projection_contract.projection_qualification()
    actual = deepcopy(qualification['runtime'])
    actual[field] = 'different-runtime'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(backend, '_runtime_identity', lambda _: actual)
    monkeypatch.setattr(backend.importlib.util, 'module_from_spec', lambda _: pytest.fail('unqualified runtime loaded code'))
    with pytest.raises(RuntimeError, match='unqualified runtime identity: ' + field):
        backend.prewarm_projection_backend(selector(), device='cuda:0')


def qualify_mock_runtime(monkeypatch):
    qualification, _ = joint_projection_contract.projection_qualification()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(backend, '_runtime_identity', lambda _: deepcopy(qualification['runtime']))
    monkeypatch.setattr(backend.kernel, '_source_digest', lambda: qualification['build']['source_sha256'])
    monkeypatch.setattr(backend.importlib.util, 'module_from_spec', lambda _: pytest.fail('invalid input loaded code'))
    return qualification


@pytest.mark.parametrize('field', ['CUDA_FLAGS', 'CPP_FLAGS', 'source'])
def test_prewarm_refuses_changed_source_or_build_flags(monkeypatch, field):
    qualify_mock_runtime(monkeypatch)
    if field == 'source':
        monkeypatch.setattr(backend.kernel, '_source_digest', lambda: '0' * 64)
    else:
        monkeypatch.setattr(backend.kernel, field, getattr(backend.kernel, field) + ['unqualified'])
    with pytest.raises(RuntimeError, match='source/compiler flags differ'):
        backend.prewarm_projection_backend(selector(), device='cuda:0')


def test_binary_bytes_are_checked_before_loading(tmp_path, monkeypatch):
    qualify_mock_runtime(monkeypatch)
    path = tmp_path / 'foreign.so'
    path.write_bytes(b'not the hash-bound qualified binary')
    with pytest.raises(RuntimeError, match='binary bytes differ'):
        backend.prewarm_projection_backend(selector(path), device='cuda:0')


def test_missing_artifact_cannot_trigger_implicit_build(tmp_path, monkeypatch):
    qualify_mock_runtime(monkeypatch)
    monkeypatch.setattr(backend.kernel, 'load_backend', lambda: pytest.fail('missing artifact triggered JIT'))
    with pytest.raises(FileNotFoundError):
        backend.prewarm_projection_backend(selector(tmp_path / 'missing.so'), device='cuda:0')


def test_serialized_backend_identity_is_complete_and_changes_probe_contract():
    qualification, digest = joint_projection_contract.projection_qualification()
    identity = {'schema': joint_projection_contract.SCHEMA, 'name': joint_projection_contract.FUSED_NAME,
                'qualification_sha256': digest, 'build': qualification['build'],
                'runtime': qualification['runtime'], 'qualified_shapes': qualification['qualified_shapes'],
                'ineligible_layout': 'torch_reference'}
    joint_projection_contract.validate_projection_backend_identity(identity)
    fused = arithmetic_identity(torch.float32, SimpleNamespace(identity=identity))
    assert joint_identity_sha256(fused) != joint_identity_sha256(arithmetic_identity(torch.float32))
    for field in identity:
        invalid = deepcopy(identity)
        invalid.pop(field)
        with pytest.raises(ValueError, match='unqualified backend identity'):
            joint_projection_contract.validate_projection_backend_identity(invalid)


def test_legacy_v1_signed_rows_require_fresh_recomputation():
    from joint_aura_diagnostics_fixtures import _row
    from prismaquant.joint_aura_rows import validate_joint_aura_entry
    # This test uses the same valid row fixture as assignment diagnostics.
    row = _row("model.layers.0.mlp.down_proj", [1.0, 2.0])
    row['joint_operator_identity']['schema'] = 'prismaquant.joint_aura.operator.v1'
    row['joint_operator_identity_sha256'] = joint_identity_sha256(row['joint_operator_identity'])
    with pytest.raises(ValueError, match='legacy artifacts require fresh prepare and recompute'):
        validate_joint_aura_entry(row)


def test_loader_cannot_substitute_another_binary(tmp_path, monkeypatch):
    qualification = qualify_mock_runtime(monkeypatch)
    intended = tmp_path / 'qualified.so'
    intended.write_bytes(b'fixture, hash mocked below')
    foreign = tmp_path / 'substituted.so'
    foreign.write_bytes(b'foreign fixture')
    monkeypatch.setattr(backend, '_sha', lambda path: qualification['build']['binary_sha256']
                        if Path(path) == intended else '0' * 64)
    monkeypatch.setattr(backend.importlib.util, 'module_from_spec', lambda _: SimpleNamespace(__file__=str(foreign)))
    monkeypatch.setattr(backend.importlib.machinery.ExtensionFileLoader, 'exec_module', lambda *_: None)
    with pytest.raises(RuntimeError, match='actually loaded a different binary'):
        backend.prewarm_projection_backend(selector(intended), device='cuda:0')


def test_prewarmer_device_scope_cannot_be_reused_for_another_device():
    fused = backend._FusedProjection(None, torch.device('cuda:0'), {'qualified_shapes': [[2, 2]]},
                                    seal=backend._PREWARM_SEAL)
    with pytest.raises(RuntimeError, match='not prewarmed for this device'):
        backend.require_prewarmed_projection(fused, device='cuda:1')


def _plan(tmp_path):
    return {'schema': 'prismaquant.joint_aura.plan.v1', 'model': 'fixture', 'inputs': {}, 'output_root': str(tmp_path),
        'canonical_capture': {'path': 'fixture-capture', 'sha256': 'b' * 64},
        'calibration_input': {'path': 'fixture', 'sha256': 'a' * 64},
        'execution': {'n_calib_samples': 512, 'calib_seqlen': 512, 'probe_microbatch': 1,
                      'n_probes': 4, 'seed_base': 7000, 'token_scope': 'all', 'temperature': 1.0,
                      'production_act_scales': '0'}, 'profile_tool': 'cprofile',
        'max_render_bytes': 1024, 'max_gpu_bytes': 2048, 'min_free_gib': 0,
        'source_prefetch': {'max_cache_slots': 24, 'prefetch_workers': 4, 'prefetch_lookahead': 4,
                           'cache_headroom_gb': 4.0, 'prefetch_min_available_gb': 2.0,
                           'require_prefetched_residency': True}}


def test_plan_admits_reference_default_but_refuses_unknown_backend(tmp_path):
    config = _plan(tmp_path)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(config))
    assert read_joint_stage_plan(path, file_sha256hex(path)) == config
    config['execution']['projection_backend'] = {'name': 'unqualified'}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='unsupported joint projection backend'):
        read_joint_stage_plan(path, file_sha256hex(path))


def test_repeated_row_admission_uses_prewarmed_metadata_without_file_io(monkeypatch):
    joint_projection_contract.projection_qualification.cache_clear()
    qualification, digest = joint_projection_contract.projection_qualification()
    identity = {'schema': joint_projection_contract.SCHEMA, 'name': joint_projection_contract.FUSED_NAME,
                'qualification_sha256': digest, 'build': qualification['build'],
                'runtime': qualification['runtime'], 'qualified_shapes': qualification['qualified_shapes'],
                'ineligible_layout': 'torch_reference'}
    monkeypatch.setattr(Path, 'read_bytes', lambda _: pytest.fail('row admission reopened package metadata'))
    joint_projection_contract.validate_projection_backend_identity(identity)
    joint_projection_contract.validate_projection_backend_identity(deepcopy(identity))


def qualification_nvcc():
    return joint_projection_contract.projection_qualification()[0]['runtime']['compiler']['nvcc_version']


def test_plan_preflight_refuses_an_unqualified_image_without_a_device(tmp_path, monkeypatch):
    """Step 3a loads the plan in the campaign's own container, before the GB10."""
    qualification, _ = joint_projection_contract.projection_qualification()
    environment = {key: value for key, value in qualification['runtime'].items() if key != 'device'}
    config = _plan(tmp_path)
    config['execution']['projection_backend'] = selector()
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(config))
    # A CPU-only preflight container reads no device properties, so the device
    # block is the one axis it cannot compare; every other axis it can.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(backend, '_environment_identity', lambda: deepcopy(environment))
    assert read_joint_stage_plan(path, file_sha256hex(path)) == config
    unqualified = dict(environment, compiler={'nvcc_version': qualification_nvcc(),
                                              'cxx_version': 'c++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\n'})
    monkeypatch.setattr(backend, '_environment_identity', lambda: deepcopy(unqualified))
    with pytest.raises(RuntimeError, match='unqualified runtime identity: compiler'):
        read_joint_stage_plan(path, file_sha256hex(path))


def test_the_synthesize_stage_is_not_held_to_the_projection_runtime(tmp_path, monkeypatch):
    """#552's decode runs off the qualified box on purpose; it loads no backend."""
    config = _plan(tmp_path)
    config['execution']['projection_backend'] = selector()
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(backend, '_environment_identity',
                        lambda: pytest.fail('synthesize read the projection runtime identity'))
    assert read_joint_stage_plan(path, file_sha256hex(path), projection_runtime=False) == config


def test_refusal_names_the_qualified_and_the_executing_image(monkeypatch):
    qualification, _ = joint_projection_contract.projection_qualification()
    record = qualification['image']
    assert qualification['runtime']['image'] == record['content_sha256']
    monkeypatch.setenv(backend.CONTAINER_CONTENT_ENV, 'f' * 64)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(backend, '_environment_identity',
                        lambda: dict({key: value for key, value in qualification['runtime'].items()
                                      if key != 'device'}, image=backend.executing_image()))
    with pytest.raises(RuntimeError, match='unqualified runtime identity: image; qualified in image '
                       + re.escape(record['reference']) + r'.*executing in image content sha256 f{64}'):
        backend.require_qualified_environment()


def test_an_unlaunched_process_cannot_claim_the_qualified_image(monkeypatch):
    monkeypatch.delenv(backend.CONTAINER_CONTENT_ENV, raising=False)
    assert backend.executing_image() is None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='executing in image unidentified'):
        backend.require_qualified_environment()


class _RecordingBinary:
    """Stands in for the loaded fused binary and records the shapes it ran."""

    def __init__(self):
        self.shapes = []

    def mul_sum(self, left, right):
        self.shapes.append(tuple(left.shape))
        return (left * right).sum()


def _fused_on_cpu(binary, shapes=((2, 2),)):
    return backend._FusedProjection(binary, torch.device('cpu'),
                                    {'qualified_shapes': [list(shape) for shape in shapes]},
                                    seal=backend._PREWARM_SEAL)


def test_dev_mode_runs_an_unqualified_shape_on_the_reference_arithmetic(monkeypatch, capsys):
    # PQ #1176: the packaged qualification is a seal. It certifies that the
    # binary equals (left * right).sum() bit for bit on the shapes it lists.
    # With sealing off, an unlisted shape runs that reference arithmetic,
    # never the binary, and the difference is printed once per shape.
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '1')
    monkeypatch.setattr(backend.kernel, 'fast_path_eligible', lambda left, right: True)
    binary = _RecordingBinary()
    fused = _fused_on_cpu(binary)
    generator = torch.Generator().manual_seed(1176)
    left, right = (torch.randn(3, 4, generator=generator) for _ in range(2))
    square = torch.ones(2, 2)
    with torch.no_grad():
        results = [fused.product_sum(left, right) for _ in range(2)]
        fused.product_sum(square, square)
    reference = (left * right).sum()
    assert all(torch.equal(result, reference) for result in results)
    assert binary.shapes == [(2, 2)]
    printed = [line for line in capsys.readouterr().out.splitlines()
               if line.startswith('[DEV-MODE]')]
    assert len(printed) == 1
    assert '(3, 4)' in printed[0] and '(2, 2)' in printed[0]


def test_certified_mode_refuses_an_unqualified_shape_that_dev_mode_recorded(monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '1')
    fused = _fused_on_cpu(_RecordingBinary())
    operand = torch.ones(3, 4)
    with torch.no_grad():
        fused.product_sum(operand, operand)
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    with pytest.raises(RuntimeError, match='outside the packaged qualification'), torch.no_grad():
        fused.product_sum(operand, operand)


def test_certified_mode_refuses_an_unqualified_shape():
    fused = _fused_on_cpu(_RecordingBinary())
    operand = torch.ones(3, 4)
    with pytest.raises(RuntimeError, match='outside the packaged qualification'), torch.no_grad():
        fused.product_sum(operand, operand)


def test_dev_mode_still_refuses_operands_of_different_shapes(monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '1')
    fused = _fused_on_cpu(_RecordingBinary())
    with pytest.raises(RuntimeError, match='outside the packaged qualification'), torch.no_grad():
        fused.product_sum(torch.ones(2, 2), torch.ones(4, 1))


def test_dev_mode_reference_path_keeps_the_autograd_refusal(monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '1')
    fused = _fused_on_cpu(_RecordingBinary())
    operand = torch.ones(3, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match='no autograd registration'):
        fused.product_sum(operand, operand)


from cpu_staged_fixtures import (  # noqa: E402,F401
    empty_native_staged_inputs, native_staged_state,
)


# The public joint-plan loader parses the exact authenticated JSON bytes.
def _write_plan(tmp_path):
    expected = _plan(tmp_path)
    raw = json.dumps(expected).encode("utf-8")
    path = tmp_path / "plan.json"
    path.write_bytes(raw)
    return path, expected, raw, hashlib.sha256(raw).hexdigest()


def test_joint_plan_load_does_not_accept_path_replacement_after_real_hash(tmp_path, monkeypatch):
    path, expected, original_raw, digest = _write_plan(tmp_path)
    changed = deepcopy(expected)
    changed["model"] = "another-source-checkpoint"
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps(changed))
    swaps = []
    real_file_hash = stage_inputs.file_sha256hex
    real_bytes_hash = stage_inputs.bytes_sha256hex

    def replace_once():
        if not swaps:
            replacement.replace(path)
            swaps.append(path)

    def observe_file_hash(value):
        actual = real_file_hash(value)
        if Path(value) == path:
            replace_once()
        return actual

    def observe_owned_hash(raw):
        actual = real_bytes_hash(raw)
        if raw == original_raw:
            replace_once()
        return actual

    monkeypatch.setattr(stage_inputs, "file_sha256hex", observe_file_hash)
    monkeypatch.setattr(stage_inputs, "bytes_sha256hex", observe_owned_hash)

    try:
        loaded = read_joint_stage_plan(path, digest, projection_runtime=False)
    except ValueError as refused:
        assert any(word in str(refused).lower()
                   for word in ("checksum", "identity mismatch", "owned bytes", "changed"))
    else:
        assert loaded == expected, "joint plan parsed bytes that its supplied digest did not authenticate"

    assert swaps == [path], "the post-digest replacement observer did not run"
    assert json.loads(path.read_text()) == changed


def test_joint_plan_load_keeps_unchanged_public_intake(tmp_path):
    path, expected, _raw, digest = _write_plan(tmp_path)

    assert read_joint_stage_plan(path, digest, projection_runtime=False) == expected


def test_probe_identity_binds_exact_calibration_bytes_and_explicit_measurement_contract():
    calibration = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int64)
    probe = make_joint_probe_identity(
        calibration_ids=calibration, source_model={"model": "fixture"},
        n_probes=4, seed_base=237, token_scope="last", temperature=0.75,
        producer_source_sha256="a" * 64,
        source_execution={"attention": "eager"}, arithmetic={"projection": "fp32"})
    assert probe == {
        "schema": "prismaquant.joint_aura.probes.v2",
        "source_model": {"model": "fixture"},
        "calibration_sha256": "f190072c5052f4f440d4a607c25f5bced487c420806c9aab4ca5b0653e72da61",
        "calibration_shape": [2, 3], "calibration_dtype": "torch.int64",
        "n_probes": 4, "seed_base": 237,
        "token_scope": "last", "temperature": 0.75,
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "producer_source_sha256": "a" * 64,
        "source_execution": {"attention": "eager"}, "arithmetic": {"projection": "fp32"},
    }


def test_probe_identity_hashes_logical_token_order_of_a_noncontiguous_draw():
    tokens = torch.tensor([[0, 3], [1, 4], [2, 5]], dtype=torch.int64).t()
    assert not tokens.is_contiguous()
    probe = make_joint_probe_identity(
        calibration_ids=tokens, source_model={}, n_probes=4, seed_base=237,
        token_scope="all", temperature=1.0, producer_source_sha256="a" * 64,
        source_execution={}, arithmetic={})
    assert probe["calibration_sha256"] == "f190072c5052f4f440d4a607c25f5bced487c420806c9aab4ca5b0653e72da61"
    assert probe["calibration_shape"] == [2, 3]
