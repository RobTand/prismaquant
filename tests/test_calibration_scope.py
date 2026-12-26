"""One loaded-model resolver separates selected units from their whole scope."""
import json

import pytest
import torch

from prismaquant import calibration_capture as campaign
from prismaquant.calibration_census import CAPTURE_UNITS_SCHEMA, CENSUS_SCHEMA, CaptureSelectionError
from prismaquant.model_profiles import DefaultProfile
from prismaquant.calibration_cli import capture_argument_parser, parse_capture_arguments
from prismaquant.calibration_requests import (
    CaptureMonolith, CaptureQuantum, CaptureRequest, CensusRequest,
    capture_scope_request, census_request, streamed_calibration_request,
)


NAMES = ['model.layers.0.proj', 'model.layers.1.proj']


def _model():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for layer in model.model.layers:
        layer.proj = torch.nn.Linear(4, 4, bias=False, device="meta")
    model.lm_head = torch.nn.Linear(4, 4, bias=False, device="meta")
    return model


def _request(tmp_path, extra=()):
    args = parse_capture_arguments(['--model', 'fixture', '--out', str(tmp_path/'cost.pkl'),
                                    '--cache-dir', str(tmp_path/'cache'), *extra])
    args.calibration_input_receipt = None
    return capture_scope_request(args)


def _resolve(request):
    return campaign.resolve_capture_scope(request, _model(), DefaultProfile())


def _selection(tmp_path, *, model='fixture'):
    path = tmp_path/'units.json'
    path.write_text(json.dumps({'schema': CAPTURE_UNITS_SCHEMA, 'model': model,
        'layer_stride': 1, 'groups': [{'key': 'u:'+NAMES[1], 'members': [NAMES[1]]}]}))
    return path


def test_whole_scope_retains_original_roster_and_explicit_empty_expert_population(tmp_path):
    scope = _resolve(_request(tmp_path))
    assert scope.roster.dense == tuple(NAMES)
    assert scope.roster.pinned == ()
    assert scope.population.members == ()
    assert scope.dense_targets == scope.census_dense_targets == NAMES
    assert scope.expert_targets == scope.census_expert_targets == []
    assert scope.selection is None
    assert scope.selected_groups == sorted(scope.scope_groups)
    assert not (tmp_path/'cache').exists()


def test_selection_narrows_capture_units_while_preserving_whole_scope(tmp_path):
    path = _selection(tmp_path)
    scope = _resolve(_request(tmp_path, ['--units', str(path)]))
    assert scope.dense_targets == [NAMES[1]]
    assert scope.census_dense_targets == NAMES
    assert scope.selected_groups == ['u:'+NAMES[1]]
    assert scope.scope_groups == {'u:'+name: [name] for name in NAMES}
    assert scope.selection['groups'] == [{'key': 'u:'+NAMES[1], 'members': [NAMES[1]]}]
    assert not (tmp_path/'cache').exists()


def test_census_selection_refusal_precedes_reading_the_selection(tmp_path):
    missing = tmp_path/'never-read-units.json'
    request = _request(tmp_path, ['--census-out', str(tmp_path/'census.json'),
                                 '--units', str(missing)])
    with pytest.raises(RuntimeError, match='whole scope.*cannot be narrowed'):
        _resolve(request)
    assert not missing.exists()
    assert not (tmp_path/'census.json').exists()


def test_selection_model_disagreement_refuses_before_capture_or_cache(tmp_path):
    path = _selection(tmp_path, model='another-source')
    with pytest.raises(CaptureSelectionError, match='model/layer_stride disagrees'):
        _resolve(_request(tmp_path, ['--units', str(path)]))
    assert not (tmp_path/'cache').exists()
    assert not (tmp_path/'cost.pkl').exists()


def test_scope_refuses_selection_with_no_anchor_groups(tmp_path):
    path = tmp_path/'units.json'
    path.write_text(json.dumps({
        'schema': CAPTURE_UNITS_SCHEMA,
        'model': 'fixture',
        'layer_stride': 1,
        'groups': [],
    }))
    request = _request(tmp_path, ['--units', str(path)])
    with pytest.raises(RuntimeError) as exc:
        _resolve(request)
    assert str(exc.value) == f"--units {path}: names no capture group"
    assert not (tmp_path/'cache').exists()
    assert not (tmp_path/'cost.pkl').exists()


# Campaign phases bind only their actual operation inputs.

BASE = ('--model', 'checkpoint', '--out', 'cost.pkl', '--cache-dir', 'cache')
_parse_args = capture_argument_parser().parse_args


def _parsed(extra):
    args = _parse_args([*BASE, *extra])
    args.calibration_input_receipt = None
    return args


def test_census_binds_draw_scope_and_destination_without_capture_options():
    args = _parsed(['--census-out', 'census.json', '--seed=0'])
    request = streamed_calibration_request(args)
    assert request == CensusRequest('checkpoint', 8, 512, 0, 1, None,
                                    'cache', 'census.json')
    assert not hasattr(request, 'capture_calibration_out')


@pytest.mark.parametrize('phase', [None, 'quantum'])
def test_capture_binds_its_actual_phase_and_draw_receipt(phase):
    args = _parsed(['--calibration-census', 'census.json',
                    '--capture-calibration-out', 'capture', '--max-act-rows=32'])
    receipt = {'provenance': {'source': 'owned-input', 'seed': 72}}
    args.calibration_input_receipt = receipt
    args.capture_chain = phase
    args.capture_layer_range = (1, 3) if phase else None
    request = streamed_calibration_request(args)
    assert isinstance(request, CaptureRequest)
    assert request.calibration_input_receipt == receipt
    assert request.max_act_rows == 32
    assert request.calibration_census == 'census.json'
    assert request.capture_calibration_out == 'capture'
    assert request.phase == (CaptureMonolith() if phase is None else CaptureQuantum((1, 3)))
    assert not hasattr(request, 'census_out')


@pytest.mark.parametrize('mode', ['prep', 'join'])
def test_model_running_request_refuses_bookend_modes(mode):
    args = _parsed(['--capture-calibration-out', 'capture', '--capture-chain', mode])
    with pytest.raises(ValueError, match='monolith or quantum'):
        streamed_calibration_request(args)


def test_census_request_requires_its_destination():
    with pytest.raises(ValueError, match='census request requires its output'):
        census_request(_parsed([]))


def _publish(tmp_path, expected, maximum=1.5):
    request = CensusRequest('checkpoint', 2, 4, 0, 1, None, 'cache',
                            str(tmp_path / 'results/census.json'))
    result = campaign.run_census(request, counts={'unit': 8}, maxima={'unit': maximum},
        groups={'group': ['unit']}, dense_targets=['unit'], expert_targets=[],
        shapes={'unit': (3, 4)}, identity={'text_sha256': 'a'*64, 'fit_ids_sha256': 'b'*64},
        expert_projection=None, model_load_contract=None,
        attention_implementation=None, capture_runtime=None, pinned_roster=None,
        expected_units=expected)
    return result, tmp_path / 'results/census.json'


@pytest.mark.parametrize("maximum", [float("nan"), float("inf"), -float("inf")])
def test_resident_census_refuses_nonfinite_json_before_publication(tmp_path, maximum):
    with pytest.raises(ValueError, match="Out of range float"):
        _publish(tmp_path, ["unit"], maximum)
    assert not (tmp_path / "results/census.json").exists()


def test_resident_census_publishes_exact_existing_record_bytes(tmp_path):
    maximum = 1.5
    result, path = _publish(tmp_path, ['unit'], maximum)
    assert result == 0
    expected = {'schema': CENSUS_SCHEMA, 'model': 'checkpoint', 'nsamples': 2,
        'seqlen': 4, 'seed': 0, 'layer_stride': 1, 'text_sha256': 'a'*64,
        'fit_ids_sha256': 'b'*64, 'counts': {'unit': 8}, 'max_abs': {'unit': maximum},
        'unit_shapes': {'unit': [3, 4]}, 'anchor_groups': {'group': ['unit']},
        'dense_targets': ['unit'], 'expert_targets': [], 'expert_projection': None}
    assert path.read_bytes() == (json.dumps(expected, indent=2, sort_keys=True) + '\n').encode()


def test_resident_census_refuses_unobserved_units_before_creating_output(tmp_path):
    with pytest.raises(RuntimeError, match='did not observe every unit.*missing unit-missing'):
        _publish(tmp_path, ['unit', 'unit-missing'])
    assert not (tmp_path / 'results').exists()
