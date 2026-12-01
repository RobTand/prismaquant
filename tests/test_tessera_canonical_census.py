"""Canonical census provenance comes from the loaded model, not CLI labels."""
import importlib.metadata
import json
from types import SimpleNamespace

import pytest
import torch
import prismaquant


def fixture(monkeypatch,tmp_path):
    from transformers import AutoModelForCausalLM
    from prismaquant import model_profiles, tessera_calibration_forward, tessera_campaign as tc, tessera_render

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = torch.nn.Linear(256, 32, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.model.layers[0].proj.weight.copy_(
            torch.randn(32, 256, generator=torch.Generator().manual_seed(186)))
    model.config = SimpleNamespace(_attn_implementation='eager')
    unit = 'model.layers.0.proj'
    tokens = [torch.ones(1, 256, dtype=torch.long)]
    rows = torch.randn(4, 256, generator=torch.Generator().manual_seed(183))
    hessian = torch.eye(256)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: model)
    monkeypatch.delenv('PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE', raising=False)
    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: model_profiles.DefaultProfile())
    monkeypatch.setattr(tessera_render, 'tessera_encoder_hessian_status',
                        lambda: dict(accepted=True, reason='CPU test fixture', kwargs=[], recipe={}))
    monkeypatch.setattr(tc, '_calibration_tokens', lambda *a: (tokens, 'one draw'))
    monkeypatch.setattr(tessera_calibration_forward, 'capture_activation_statistics',
                        lambda *a, want_hessian, **kw: (
                            {unit: rows}, {unit: hessian} if want_hessian else {},
                            {unit: len(rows) if want_hessian else 0}, {unit: 3.0}))
    monkeypatch.setattr(tc, 'expand_menus_for_targets',
                        lambda weights, targets, **kw: {name: [] for name in targets})

    def cost_payload(anchors, *args, provenance, **kwargs):
        assert not anchors, "unverified checkpoint anchors reached the current cost payload"
        return {**provenance, 'costs': {}, 'formats': []}

    monkeypatch.setattr(tc, 'campaign_cost_payload', cost_payload)
    contract = dict(schema='prismaquant.pretrained_initialization.v1',
        scope='checkpoint_missing_state',status='completed',
        transformers_version=importlib.metadata.version('transformers'))
    calls = []
    def getter(actual):
        assert actual is model
        calls.append(actual)
        return dict(contract)
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',getter)
    path = tmp_path/'census.json'
    argv = ['--model', 'synthetic-current-model', '--out', str(tmp_path / 'cost.pkl'),
            '--cache-dir', str(tmp_path / 'cache'), '--checkpoint', str(tmp_path / 'campaign.anchors.json'),
            '--hessian', 'off', '--menu-mode', 'research', '--max-rounds', '1', '--census-out', str(path)]
    return tc, argv, model, contract, calls, path


def test_census_binds_actual_model_initialization_and_backend(monkeypatch,tmp_path):
    tc,argv,model,contract,calls,path = fixture(monkeypatch,tmp_path)
    assert tc.main([*argv,'--attention-implementation','eager']) == 0
    census = json.loads(path.read_text())
    assert calls == [model]
    assert census['model_load_contract'] == contract
    assert census['attention_implementation'] == 'eager'
    assert census['capture_runtime'] == dict(torch=torch.__version__,cuda=torch.version.cuda,
        transformers=importlib.metadata.version('transformers'))


def test_census_refuses_unrequested_backend(monkeypatch,tmp_path):
    tc,argv,model,contract,calls,path = fixture(monkeypatch,tmp_path)
    with pytest.raises(SystemExit,match='2'):
        tc.main(argv)
    assert not calls and not path.exists()
    model.config._attn_implementation = 'sdpa'
    with pytest.raises(RuntimeError,match='backend differs'):
        tc.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()


def test_census_refuses_model_without_initialization_evidence(monkeypatch,tmp_path):
    tc,argv,model,contract,calls,path = fixture(monkeypatch,tmp_path)
    def refuse(model):
        raise ValueError('Missing or invalid pretrained initialization contract')
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',refuse)
    with pytest.raises(ValueError,match='initialization contract'):
        tc.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()
