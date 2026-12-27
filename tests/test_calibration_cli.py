"""The actual campaign parser is a cold authority for CLI syntax and defaults."""
from pathlib import Path
import subprocess
import sys

import pytest

from prismaquant import campaign_rows
from prismaquant.calibration_cli import parse_capture_arguments
from prismaquant.calibration_requests import (
    CaptureJoinRequest, CapturePrepRequest, capture_chain_bookend_request,
)


BASE = ['--model', 'checkpoint', '--out', 'cost.pkl', '--cache-dir', 'cache']


def test_actual_parser_modes_defaults_and_help_are_cold():
    root = Path(__file__).resolve().parents[1]
    script = '''
import sys
sys.path.insert(0, ROOT)
class NoNumericalRuntime:
    def find_spec(self, name, path=None, target=None):
        if name in {'prismaquant.allocator_solver', 'prismaquant.format_registry'} or name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'}:
            raise AssertionError('CLI imported numerical runtime: ' + name)
sys.meta_path.insert(0, NoNumericalRuntime())
from prismaquant.calibration_cli import capture_argument_parser, parse_capture_arguments
from prismaquant.calibration_requests import census_request, CensusRequest
parser = capture_argument_parser(description='campaign')
assert '--capture-chain' in parser.format_help()
args = parse_capture_arguments(['--model', 'm', '--out', 'o', '--cache-dir', 'c'])
assert args.attention_implementation is None and args.streaming_capture_policy == 'legacy'
assert (args.nsamples, args.seqlen, args.seed, args.pinned_roster_only) == (8, 512, 0, False)
args.census_out, args.calibration_input_receipt = 'census.json', None
request = census_request(args)
assert isinstance(request, CensusRequest) and request.census_out == 'census.json'
print('COLD-CAMPAIGN-CLI-OK')
'''.replace('ROOT', repr(str(root)))
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'COLD-CAMPAIGN-CLI-OK'


@pytest.mark.parametrize('extra', [
    ['--capture-chain', 'prep', '--capture-chain=join'],
    ['--capture-chain=join'],
    ['--attention-impl', 'eager', '--capture-chain', 'join'],
])
def test_existing_equal_duplicate_and_abbreviated_syntax(extra):
    assert parse_capture_arguments(BASE + extra).capture_chain == 'join'


@pytest.mark.parametrize('extra', [[], ['--attention-implementation', 'unknown'], ['--capture-chain', 'unknown']])
def test_required_paths_and_closed_mode_choices_still_refuse(extra):
    argv = extra if not extra else BASE + extra
    with pytest.raises(SystemExit) as error:
        parse_capture_arguments(argv)
    assert error.value.code == 2


def test_phase_binding_retains_explicit_zero_and_false():
    args = parse_capture_arguments(BASE + ['--capture-chain', 'prep',
        '--calibration-census', 'census.json', '--capture-calibration-out', 'capture',
        '--attention-implementation', 'eager', '--seed=0'])
    # Execution normalizes these values only after its existing ordered gates.
    args.calibration_input_receipt = None
    args.capture_chain_ranges = [(0, 1)]
    args.capture_chain_boundary_storage = {'schema': 'owned-boundary-policy'}
    request = capture_chain_bookend_request(args)
    assert isinstance(request, CapturePrepRequest)
    assert request.seed == 0
    assert request.pinned_roster_only is False
    assert request.capture_chain_ranges == [(0, 1)]
    assert request.capture_chain_boundary_storage == {'schema': 'owned-boundary-policy'}
    args.capture_chain = 'join'
    assert capture_chain_bookend_request(args) == CaptureJoinRequest('census.json', 'capture')


def test_bookend_binding_refuses_quantum_instead_of_guessing_a_phase():
    args = parse_capture_arguments(BASE + ['--capture-chain', 'quantum'])
    with pytest.raises(ValueError, match='prep or join'):
        capture_chain_bookend_request(args)


def test_explicit_planner_options_keep_absence_separate_from_zero_and_null():
    from prismaquant.calibration_cli import explicit_capture_options
    assert explicit_capture_options([]) == {}
    parsed = explicit_capture_options(['--seed=0', '--max-act-rows', '0',
                                        '--capture-load-policy=null'])
    assert parsed == {'seed': 0, 'max_act_rows': 0, 'capture_load_policy': None}
    assert 'pinned_roster_only' not in parsed
    assert explicit_capture_options(['--attention-impl', 'sdpa', '--attention-implementation=eager']) == {
        'attention_implementation': 'eager'}


def test_explicit_options_read_the_campaign_after_the_last_module_invocation():
    from prismaquant.calibration_cli import explicit_capture_options
    action = ['python3', '-m', 'prismaquant.pact_campaign_container', '--spec', '{}', '--',
              'python3', '-u', '-m', 'prismaquant.calibration_capture',
              '--calibration-census=actual-checkpoint', '--max-act-rows=4096']
    assert explicit_capture_options(action) == {
        'calibration_census': 'actual-checkpoint', 'max_act_rows': 4096}


def test_campaign_options_refuse_an_action_without_a_python_module():
    from prismaquant.calibration_cli import explicit_capture_options
    argv = ['python', 'campaign.py', '--nsamples', '8']
    with pytest.raises(ValueError) as error:
        explicit_capture_options(argv)
    assert str(error.value) == 'row argv runs no python module, so its demand cannot be derived'
    assert argv == ['python', 'campaign.py', '--nsamples', '8']


@pytest.mark.parametrize('option', ['--mod=other-checkpoint', '--out=other-cost',
                                    '--deadline-seconds=0'])
def test_spec_cannot_hide_dispatcher_owned_or_deadline_options_in_another_spelling(tmp_path, option):
    import json
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps({'model': 'm', 'cwd': str(tmp_path), 'python': 'python3',
                               'env': {}, 'campaign_argv': [option]}))
    with pytest.raises(RuntimeError, match='this tool owns per row|deadline-seconds'):
        campaign_rows.load_spec(path)
