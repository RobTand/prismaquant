"""Loaded phases bind policy separately from raw wire and source custody."""
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import prismaquant
from prismaquant import model_profiles, tessera_calibration_forward, tessera_render
from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant import tessera_campaign as campaign
from prismaquant.tessera_campaign_cli import parse_campaign_arguments
from prismaquant.tessera_campaign_requests import (
    LoadedPricingRequest, ResidentCampaignWeights,
    SelectedCampaignWeights, loaded_campaign_request,
)


def _bound(extra=(), *, selected=False, stream=False):
    args = parse_campaign_arguments(['--model', 'fixture', '--out', 'cost.pkl',
        '--cache-dir', 'cache', '--menu-mode', 'research', '--campaign-identity-threads', '17', *extra])
    args.calibration_input_receipt = None
    return args, loaded_campaign_request(args, mode='research', selected_source=selected,
        streaming_head=stream, wire_dir=Path('cache/wire'), checkpoint=Path('anchors.json'),
        identity_threads=17)


def test_loaded_pricing_keeps_explicit_zero_and_false_controls_and_raw_wire_separate():
    args, request = _bound(['--seed=0', '--anchor-budget=0', '--deadline-seconds=0',
        '--publication-overlap-bytes=0', '--campaign-identity-bytes=0'])
    assert isinstance(request, LoadedPricingRequest)
    assert isinstance(request.source, ResidentCampaignWeights)
    assert request.recipe.anchor_budget == request.publication.deadline_seconds == 0
    assert request.publication.overlap_bytes == request.encoding.identity_bytes == 0
    assert request.recipe.placement.exhaustive_rate_grid is False
    assert request.publication.requested_identity_threads == 17
    assert request.seed is None and request.selection_requested is False
    assert args.seed == 0 and vars(args)['campaign_identity_threads'] == 17


@pytest.mark.parametrize('stream', [False, True])
def test_selected_request_carries_resolved_head_and_actual_capture_contract(stream):
    load_policy = dict(schema="prismaquant.verified_activation_load.v1",
                       max_buffer_bytes=1 << 20, max_scratch_bytes=1 << 20)
    reference_policy = dict(schema="tessera.hessian_reference_load.v1",
                            max_metadata_bytes=1 << 20, max_file_bytes=1 << 20,
                            max_hessian_bytes=1 << 20)
    extra = ['--streaming', '--units', 'selection.json', '--max-rounds', '1',
        '--calibration-cache', 'capture.json', '--calibration-cache-sha256', 'a'*64,
        '--calibration-census', 'census.json', '--row-head', 'stream' if stream else 'load-all',
        '--capture-load-policy', json.dumps(load_policy),
        '--export-hessian-reference-policy', json.dumps(reference_policy)]
    if not stream:
        extra.extend(['--seed-checkpoint', 'seed.json', '--seed-wire-dir', 'seed-wires'])
    args, request = _bound(extra, selected=True, stream=stream)
    assert isinstance(request.source, SelectedCampaignWeights)
    assert request.source.capture == 'capture.json' and request.source.capture_sha256 == 'a'*64
    assert request.source.census == 'census.json'
    assert request.source.snapshot_policy == 'whole-layer-v1'
    assert request.source.head == args.row_head == ('stream' if stream else 'load-all')
    assert request.source.load_policy == load_policy
    assert request.outputs.hessian_reference_policy == reference_policy
    if stream:
        assert request.seed is None
    else:
        assert request.seed.checkpoint == 'seed.json' and request.seed.wire_dir == 'seed-wires'


def test_encoder_kwargs_memo_refuses_zero_capacity():
    with pytest.raises(ValueError) as exc:
        cell_measurement.encoder_kwargs_memo(None, {}, "cpu", max_entries=0)
    assert str(exc.value) == 'encoder memo capacity must be positive or unbounded'


@pytest.mark.parametrize('hessian', ['require', 'off'])
def test_actual_loaded_census_keeps_shared_constructors_without_creating_h_source(
        monkeypatch, tmp_path, hessian):
    from prismaquant.production_weight_cache import ProductionWeightCache
    from transformers import AutoModelForCausalLM

    unit = 'model.layers.0.proj'
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.config = SimpleNamespace(_attn_implementation='eager')
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model.model.layers[0].proj = torch.nn.Linear(256, 32, bias=False, dtype=torch.bfloat16)
        model.model.layers[0].proj.weight.copy_(
            torch.randn(32, 256, generator=torch.Generator().manual_seed(186)))
    tokens = [torch.ones(1, 256, dtype=torch.long)]
    rows = torch.randn(4, 256, generator=torch.Generator().manual_seed(183))
    contract = dict(schema='prismaquant.pretrained_initialization.v1',
                    scope='checkpoint_missing_state', status='completed',
                    transformers_version=importlib.metadata.version('transformers'))

    def initialization(actual):
        assert actual is model
        return dict(contract)

    def calibration(*_args, want_hessian, **_kwargs):
        return ({unit: rows}, {unit: torch.eye(256)} if want_hessian else {},
                {unit: len(rows) if want_hessian else 0}, {unit: 3.0})

    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', lambda *a, **k: model)
    monkeypatch.delenv('PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE', raising=False)
    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: model_profiles.DefaultProfile())
    monkeypatch.setattr(prismaquant, 'pretrained_initialization_contract', initialization)
    monkeypatch.setattr(tessera_render, 'tessera_encoder_hessian_status', lambda: {
        'accepted': True, 'reason': 'CPU test fixture', 'kwargs': [], 'recipe': {}})
    monkeypatch.setattr(campaign, '_calibration_tokens', lambda *a: (tokens, 'one draw'))
    monkeypatch.setattr(tessera_calibration_forward, 'capture_activation_statistics', calibration)
    monkeypatch.setattr(campaign, 'expand_menus_for_targets',
                        lambda _weights, targets, **_kwargs: {name: [] for name in targets})

    events = []
    real_memo = cell_measurement.encoder_kwargs_memo
    def memo(source, *args, **kwargs):
        assert source is None
        events.append('memo')
        return real_memo(source, *args, **kwargs)
    real_init = ProductionWeightCache.__init__
    def initialize(self, *args, **kwargs):
        events.append('cache')
        return real_init(self, *args, **kwargs)
    real_census = campaign.run_census
    def publish(request, **kwargs):
        events.append('census')
        assert not kwargs['expert_targets']
        return real_census(request, **kwargs)
    def unexpected_h_source(*args, **kwargs):
        pytest.fail('census created an H-aware producer source')
    monkeypatch.setattr(cell_measurement, "encoder_kwargs_memo", memo)
    monkeypatch.setattr(ProductionWeightCache, '__init__', initialize)
    monkeypatch.setattr(campaign, 'run_census', publish)
    monkeypatch.setattr(campaign.th, 'activation_source', unexpected_h_source)
    output = tmp_path / 'census.json'
    argv = ['--model', 'synthetic-current-model', '--out', str(tmp_path / 'cost.pkl'),
            '--cache-dir', str(tmp_path / 'cache'), '--checkpoint', str(tmp_path / 'campaign.anchors.json'),
            '--hessian', hessian, '--menu-mode', 'research', '--max-rounds', '1',
            '--census-out', str(output), '--attention-implementation', 'eager']
    assert campaign.main(argv) == 0
    assert events == ['memo', 'cache', 'census']
    assert output.exists() and not (tmp_path/'cost.pkl').exists()
    assert not (tmp_path/'campaign.anchors.json').exists()
