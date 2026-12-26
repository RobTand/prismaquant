"""Bazel records time-budget warnings without a second pytest execution (#3216)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import indent
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('budget_warning_runner', ROOT / 'tools/bazel/python_runner.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def write_budget(root, seconds):
    path = root / runner.GATE_BUDGET_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'seconds': seconds, 'slow': {}}))


def report(root, elapsed=2.0, failed=False):
    write_budget(root, 1)
    junit = root / 'junit.xml'
    failure = '<failure message="test failed"/>' if failed else ''
    junit.write_text('<testsuites><testsuite><testcase file="tests/test_example.py" '
                     'classname="tests.test_example" name="test_one" '
                     f'time="{elapsed}">{failure}</testcase></testsuite></testsuites>')
    return junit


def test_every_overrun_warns_without_the_deleted_tolerance_api(tmp_path, monkeypatch):
    junit = report(tmp_path, elapsed=1.2)
    monkeypatch.syspath_prepend(str(ROOT / 'tools/ci'))
    import gate_run
    monkeypatch.delattr(gate_run, 'BUDGET_ENFORCEMENT_TOLERANCE', raising=False)
    assert runner.budget_overruns(tmp_path, junit, 'tests/test_example.py') == [
        {'nodeid': 'tests/test_example.py::test_one', 'seconds': 1.2, 'budget_seconds': 1}]


@pytest.mark.parametrize('value, expected', [
    (None, 600), ('', 600), ('  ', 600), ('bad', 600), ('1.5', 600), ('0', 600), ('-1', 600),
    ('1', 1), ('15', 1), ('60', 40), ('300', 280), ('900', 600),
])
def test_pytest_timeout_seconds(value, expected):
    environ = {} if value is None else {'TEST_TIMEOUT': value}
    assert runner.pytest_timeout_seconds(environ) == expected


@pytest.mark.parametrize('timeout, expected', [(None, '--timeout=600'), ('300', '--timeout=280')])
@pytest.mark.parametrize('record_mode', [None, 'record'])
@pytest.mark.parametrize('exit_status', [0, 1, 124])
def test_budget_policy_preserves_real_verdict_and_executes_once(tmp_path, monkeypatch, capsys,
                                                              record_mode, exit_status, timeout, expected):
    if timeout is None:
        monkeypatch.delenv('TEST_TIMEOUT', raising=False)
    else:
        monkeypatch.setenv('TEST_TIMEOUT', timeout)
    junit = report(tmp_path, failed=exit_status == 1)
    outputs = tmp_path / 'outputs'
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('PQ_BAZEL_LANE', raising=False)
    monkeypatch.delenv('TEST_TOTAL_SHARDS', raising=False)
    monkeypatch.delenv('TEST_SHARD_INDEX', raising=False)
    monkeypatch.setenv('TEST_TMPDIR', str(tmp_path))
    monkeypatch.setenv('TEST_UNDECLARED_OUTPUTS_DIR', str(outputs))
    monkeypatch.setenv('XML_OUTPUT_FILE', str(junit))
    if record_mode is None:
        monkeypatch.delenv('PQ_BAZEL_BUDGETS', raising=False)
    else:
        monkeypatch.setenv('PQ_BAZEL_BUDGETS', record_mode)
    monkeypatch.setattr(sys, 'argv', ['python_runner.py', 'tests/test_example.py'])
    monkeypatch.setitem(sys.modules, 'runtime', SimpleNamespace(
        checkout_of=None, prepare_remote_test=lambda root: (scratch, {'PYTHONPATH': ''})))
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_status)

    monkeypatch.setattr(runner.subprocess, 'run', execute)
    assert runner.main() == exit_status
    assert len(calls) == 1
    assert [arg for arg in calls[0] if arg.startswith('--timeout=')] == [expected]
    if exit_status == 0:
        inventory = json.loads((outputs / 'inventory.json').read_text())
        assert inventory['budget_warnings'] == [
            {'nodeid': 'tests/test_example.py::test_one', 'seconds': 2.0, 'budget_seconds': 1}]
        assert 'BUDGET_WARNING:' in capsys.readouterr().err
    else:
        assert not (outputs / 'inventory.json').exists()


def run_bazel_test(root, source, *, plugin='', publish=True, args=(), cpu_check=False):
    write_budget(root, 10)
    (root / 'test_example.py').write_text(source)
    if plugin:
        (root / 'runner_probe.py').write_text(plugin)
        args = ('-p', 'runner_probe', *args)
    private = root / 'private'
    private.mkdir()
    outputs = root / 'outputs' if publish else private
    junit = root / 'junit.xml'
    env = {'PATH': os.environ['PATH'], 'HOME': str(root), 'TEST_TMPDIR': str(private),
           'XML_OUTPUT_FILE': str(junit),
           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    if cpu_check:
        env['TL3B_CPU_CHECK'] = '1'
    if publish:
        env['TEST_UNDECLARED_OUTPUTS_DIR'] = str(outputs)
    run = subprocess.run([sys.executable, str(SPEC.origin), 'test_example.py', *args], cwd=root, env=env,
                         capture_output=True, text=True, timeout=60, check=False)
    return run, outputs, junit


def test_tl3b_outcomes_preserve_passing_inventory_and_junit(tmp_path):
    source = 'def test_pass():\n    assert True\n'
    run, outputs, junit = run_bazel_test(tmp_path, source)
    assert run.returncode == 0, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    sidecar.pop('durations')
    assert sidecar == json.loads('''{
        "schema": "prismaquant.tl3b_outcomes.v1",
        "assertion_fidelity": "tl3b_native",
        "outcomes": {"test_example.py::test_pass": "pass"},
        "reasons": [],
        "torch_import_phase": "none",
        "session_complete": true,
        "cpu_check": false,
        "exit_code": 0
    }''')
    node = 'test_example.py::test_pass'
    assert json.loads((outputs / 'inventory.json').read_text()) == {
        'file': 'test_example.py', 'shard': None, 'nodes': {node: 'passed'}, 'budget_warnings': []}
    case, = ET.parse(junit).iter('testcase')
    assert case.attrib['name'] == 'test_pass'
    assert case.find('properties/property').attrib == {'name': 'gate_nodeid', 'value': node}
    assert [child.tag for child in case] == ['properties']


@pytest.mark.parametrize('mode', ['default', 'env', 'flag'])
def test_tl3b_outcomes_keep_failures_and_device_skips_distinct(tmp_path, mode):
    cpu_check = mode != 'default'
    plugin = '''
def pytest_addoption(parser):
    parser.addoption('--cpu-check', action='store_true')
'''
    run, outputs, junit = run_bazel_test(tmp_path, r'''
from unittest import SkipTest
import pytest

@pytest.fixture(scope='module')
def device():
    pytest.skip('device unavailable')

@pytest.fixture
def broken_setup():
    raise AssertionError('setup assertion')

@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError('teardown error')

@pytest.mark.parametrize('value', [1], ids=['with space'])
def test_assert(value):
    assert value == 0, 'assertion failure'

def test_pytest_fail():
    pytest.fail('explicit failure')

def test_runtime():
    raise RuntimeError('runtime error\nsecond line')

def test_gpu_one(device):
    pass

def test_gpu_two(device):
    pass

def test_skip():
    raise SkipTest('device unavailable')

def test_setup(broken_setup):
    pass

def test_teardown(broken_teardown):
    pytest.skip('skip before teardown')

@pytest.mark.xfail(reason='known failure')
def test_xfail():
    raise RuntimeError('expected error')

@pytest.mark.xfail(reason='now passes')
def test_xpass():
    pass

@pytest.mark.xfail(reason='strict reason', strict=True)
def test_strict_xpass():
    pass
''', plugin=plugin, cpu_check=mode == 'env', args=('--cpu-check',) if mode == 'flag' else ())
    assert run.returncode == 1, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    assert sidecar['exit_code'] == 1
    assert sidecar['session_complete'] is True
    assert sidecar['cpu_check'] is cpu_check
    gpu_skip = 'gpu-skip' if cpu_check else 'skip'
    prefix = 'test_example.py::'
    assert sidecar['outcomes'] == {
        prefix + 'test_assert[with space]': 'fail', prefix + 'test_pytest_fail': 'fail',
        prefix + 'test_runtime': 'error', prefix + 'test_gpu_one': gpu_skip,
        prefix + 'test_gpu_two': gpu_skip, prefix + 'test_skip': 'skip',
        prefix + 'test_setup': 'error', prefix + 'test_teardown': 'error' if cpu_check else 'skip',
        prefix + 'test_xfail': 'skip', prefix + 'test_xpass': 'pass', prefix + 'test_strict_xpass': 'pass'}
    reasons = {(node.removeprefix(prefix), phase): (outcome, reason)
               for node, phase, outcome, reason in sidecar['reasons']}
    assert set(reasons) == {
        ('test_assert[with space]', 'call'), ('test_pytest_fail', 'call'), ('test_runtime', 'call'),
        ('test_gpu_one', 'setup'), ('test_gpu_two', 'setup'), ('test_skip', 'call'),
        ('test_setup', 'setup'), ('test_teardown', 'call'), ('test_teardown', 'teardown'), ('test_xfail', 'call'),
        ('test_xpass', 'call'), ('test_strict_xpass', 'call')}
    assert reasons['test_runtime', 'call'] == ('failed', 'RuntimeError: runtime error')
    assert reasons['test_gpu_two', 'setup'] == ('skipped', 'Skipped: device unavailable')
    assert reasons['test_teardown', 'teardown'] == ('error', 'RuntimeError: teardown error')
    assert reasons['test_xfail', 'call'][0] == 'xfailed'
    assert reasons['test_xpass', 'call'] == ('xpassed', 'now passes')
    assert reasons['test_strict_xpass', 'call'] == ('failed', '[XPASS(strict)] strict reason')
    assert not (outputs / 'inventory.json').exists()
    legacy = runner.outcomes(junit)
    assert legacy[prefix + 'test_assert[with space]'] == legacy[prefix + 'test_runtime'] == 'failed'
    assert legacy[prefix + 'test_gpu_two'] == 'skipped'


def test_tl3b_outcomes_record_collection_errors(tmp_path):
    source = 'raise RuntimeError("collection error")\n'
    run, outputs, junit = run_bazel_test(tmp_path / 'with', source)
    legacy, legacy_outputs, _ = run_bazel_test(tmp_path / 'without', source, publish=False)
    assert run.returncode == legacy.returncode != 0, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    path = 'test_example.py'
    node = path + '::<collection>'
    assert sidecar['exit_code'] == 2
    assert sidecar['session_complete'] is False
    assert sidecar['outcomes'] == {node: 'error'}
    assert sidecar['reasons'] == [[node, 'collect', 'error', 'RuntimeError: collection error']]
    assert sidecar['durations']['files'][path]['cases'] == 0
    assert sidecar['durations']['slowest_cases'] == []
    assert ET.parse(junit).find('.//testcase/error').get('message') == 'collection failure'
    assert not (outputs / 'inventory.json').exists()
    assert not (legacy_outputs / 'tl3b_outcomes.json').exists()


@pytest.mark.parametrize(('args', 'raw_rc', 'runner_rc'), [
    (('-k', 'no_matching_test'), 5, 0), (('--not-a-pytest-option',), 4, 4),
])
def test_tl3b_outcomes_keep_raw_empty_run_exit_code(tmp_path, args, raw_rc, runner_rc):
    run, outputs, _ = run_bazel_test(tmp_path, 'def test_one():\n    pass\n', args=args)
    assert run.returncode == runner_rc, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    assert sidecar['exit_code'] == raw_rc
    assert sidecar['session_complete'] is (raw_rc == 5)
    assert sidecar['assertion_fidelity'] == ('tl3b_native' if raw_rc == 5 else 'incomplete')
    assert sidecar['outcomes'] == {}
    assert (outputs / 'inventory.json').exists() == (runner_rc == 0)


def test_tl3b_outcomes_reject_partial_session(tmp_path):
    source = 'def test_first(): assert False\ndef test_second(): pass\n'
    run, outputs, _ = run_bazel_test(tmp_path, source, args=('-x',))
    assert run.returncode == 1, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    assert sidecar['outcomes'] == {'test_example.py::test_first': 'fail'}
    assert sidecar['session_complete'] is False


@pytest.mark.parametrize('snapshot_bytes', [None, b'{', b'\xff', b'{"session_complete": true}'])
def test_tl3b_outcomes_require_complete_snapshot_and_accepted_exit(tmp_path, snapshot_bytes):
    snapshot = tmp_path / 'snapshot.json'
    if snapshot_bytes is not None:
        snapshot.write_bytes(snapshot_bytes)
    readable = snapshot_bytes == b'{"session_complete": true}'
    runner.publish_tl3b_outcomes(tmp_path, snapshot, 2 if readable else 0)
    sidecar = json.loads((tmp_path / 'tl3b_outcomes.json').read_text())
    assert sidecar['assertion_fidelity'] == ('tl3b_native' if readable else 'incomplete')
    assert sidecar['session_complete'] is False


def test_tl3b_outcomes_sum_each_phase_and_rank_cases(tmp_path):
    plugin = '''
from itertools import count
import time
import pytest

ticks = count(step=2)
time.perf_counter = lambda: next(ticks)

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    seconds = {'setup': 0.125, 'call': 0.25, 'teardown': 0.5}[call.when]
    report.duration = seconds * (1 if item.name == 'test_fast' else 2)
    return report
'''
    run, outputs, _ = run_bazel_test(tmp_path, 'def test_fast(): pass\ndef test_slow(): pass\n', plugin=plugin)
    assert run.returncode == 0, run.stdout + run.stderr
    durations = json.loads((outputs / 'tl3b_outcomes.json').read_text())['durations']
    path = 'test_example.py'
    assert durations == {
        'files': {path: {'collect_s': 2, 'setup_s': 0.375, 'call_s': 0.75, 'teardown_s': 1.5,
                         'total_s': 4.625, 'cases': 2}},
        'slowest_cases': [
            {'nodeid': path + '::test_slow', 'setup_s': 0.25, 'call_s': 0.5, 'teardown_s': 1, 'total_s': 1.75},
            {'nodeid': path + '::test_fast', 'setup_s': 0.125, 'call_s': 0.25, 'teardown_s': 0.5, 'total_s': 0.875},
        ],
    }


TORCH_MODULE = "import sys\nfrom types import ModuleType\nsys.modules['torch'] = ModuleType('torch')\n"


@pytest.mark.parametrize(('phase', 'plugin', 'source'), [
    ('startup', TORCH_MODULE, 'def test_one(): pass\n'),
    ('collect', '', TORCH_MODULE + 'def test_one(): pass\n'),
    ('call', '', 'def test_one():\n' + indent(TORCH_MODULE, '    ')),
])
def test_tl3b_outcomes_detect_torch_import_phase(tmp_path, phase, plugin, source):
    run, outputs, _ = run_bazel_test(tmp_path, source, plugin=plugin)
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads((outputs / 'tl3b_outcomes.json').read_text())['torch_import_phase'] == phase


def test_tl3b_outcomes_bound_diagnostics_without_dropping_node_ids(tmp_path):
    run, outputs, _ = run_bazel_test(tmp_path, r'''
import pytest

@pytest.mark.parametrize('case', range(101))
def test_skip(case):
    pytest.skip('x' * 600 + '\nsecond line')
''')
    assert run.returncode == 0, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    assert sidecar['outcomes'] == {f'test_example.py::test_skip[{i}]': 'skip' for i in range(101)}
    assert len(sidecar['durations']['slowest_cases']) == 20
    assert len(sidecar['reasons']) == 100
    for _, phase, outcome, reason in sidecar['reasons']:
        assert (phase, outcome, reason) == ('call', 'skipped', 'Skipped: ' + 'x' * 503)


def test_tl3b_outcomes_record_timeout_after_diagnostics_cap(tmp_path):
    run, outputs, _ = run_bazel_test(tmp_path, '''
import pytest

@pytest.mark.parametrize('case', range(105))
def test_skip(case):
    pytest.skip('unavailable')

def test_late_timeout():
    pytest.fail('Timeout (>300.0s) from pytest-timeout')
''')
    assert run.returncode == 1, run.stdout + run.stderr
    sidecar = json.loads((outputs / 'tl3b_outcomes.json').read_text())
    assert len(sidecar['reasons']) == 100
    assert sidecar['outcomes']['test_example.py::test_late_timeout'] == 'fail'
    assert sidecar.get('timed_out') is True
