"""Run one gate test file as tools/ci/gate_run.py runs a hosted shard.

pytest runs from the repository root with pytest.ini and the conftest chain,
the gate's environment, pytest-timeout's 600 s and the gate's own_cgroup
exclusion, and its node-level deselects. A file whose every node is deselected
passes, as the gate accepts pytest's exit 5 for a complete collection. The
per-test budgets in tools/ci/gate_budget.json produce warnings without changing
the test verdict. A file Bazel shards
runs every TEST_TOTAL_SHARDS-th collected test. After the run,
test.outputs/inventory.json records each passing file's node outcomes.
When Bazel sets the outputs directory, tl3b_outcomes.json records native
pytest outcomes and times.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

SHARD_PLUGIN = '''
import os

def pytest_collection_modifyitems(config, items):
    index, total = int(os.environ['PQ_BAZEL_SHARD_INDEX']), int(os.environ['PQ_BAZEL_TOTAL_SHARDS'])
    keep = [item for position, item in enumerate(items) if position % total == index]
    config.hook.pytest_deselected(items=[item for item in items if item not in keep])
    items[:] = keep
'''
# gate_collect records each node's collected identity, which gate_run's
# budget timings read; a test defined in an imported module has no other.
IDENTITY_PLUGIN = '''
def pytest_collection_modifyitems(items):
    for item in items:
        item.user_properties.append(('gate_nodeid', item.nodeid))
'''
NO_TESTS_COLLECTED = 5
GATE_BUDGET_PATH = Path('tools/ci/gate_budget.json')


def write_json(path, data):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
        temporary.replace(path)
    except OSError as error:
        print(f'cannot write TL3b outcomes to {path}: {error}', file=sys.stderr)


def install_tl3b_outcomes(config, snapshot):
    """Read native reports in the existing pytest process."""
    from collections import defaultdict
    from heapq import nlargest
    from time import perf_counter
    from weakref import WeakSet

    import pytest

    def case_times():
        return {'setup_s': 0.0, 'call_s': 0.0, 'teardown_s': 0.0}

    class Recorder:
        def __init__(self):
            self.outcomes = {}
            self.reasons = []
            self.collection = defaultdict(float)
            self.cases = defaultdict(case_times)
            self.device_skips = WeakSet()
            self.torch_import_phase = 'none'

        def note_torch(self, phase):
            if self.torch_import_phase == 'none' and 'torch' in sys.modules:
                self.torch_import_phase = phase

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_collection(self):
            self.note_torch('startup')
            try:
                return (yield)
            finally:
                self.note_torch('collect')

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_make_collect_report(self, collector):
            test_file = collector.getparent(pytest.File)
            if test_file is None:
                return (yield)
            start = perf_counter()
            report = yield
            self.collection[test_file.nodeid] += perf_counter() - start
            return report

        def pytest_collectreport(self, report):
            if report.failed:
                nodeid = report.nodeid + '::<collection>'
                self.outcomes[nodeid] = 'error'
                self.save_reason(report, nodeid, 'collect', 'error')
            elif report.skipped:
                self.save_reason(report, report.nodeid, 'collect', 'skip')

        @pytest.hookimpl(wrapper=True)
        def pytest_fixture_setup(self, fixturedef):
            try:
                return (yield)
            except pytest.skip.Exception as skip:
                if fixturedef.argname == 'device':
                    self.device_skips.add(skip)
                raise

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            report = yield
            self.note_torch('call')
            nodeid, phase = item.nodeid, call.when
            self.cases[nodeid][phase + '_s'] += report.duration
            exc = call.excinfo
            outcome = 'pass'
            if exc is not None:
                pytest_skip = exc.errisinstance(pytest.skip.Exception)
                unittest = sys.modules.get('unittest')
                if (hasattr(report, 'wasxfail') or pytest_skip
                        or unittest is not None and exc.errisinstance(unittest.SkipTest)):
                    gpu_skip = phase == 'setup' and pytest_skip and exc.value in self.device_skips
                    outcome = 'gpu-skip' if gpu_skip else 'skip'
                elif phase == 'call' and exc.errisinstance((AssertionError, pytest.fail.Exception)):
                    outcome = 'fail'
                else:
                    outcome = 'error'
                self.save_reason(report, nodeid, phase, outcome)
            before = self.outcomes.get(nodeid, 'pass')
            if before == 'pass' or before in ('skip', 'gpu-skip') and outcome in ('error', 'fail'):
                self.outcomes[nodeid] = outcome
            return report

        def save_reason(self, report, nodeid, phase, outcome):
            if len(self.reasons) >= 100:
                return
            why = report.longrepr
            message = why[-1] if isinstance(why, tuple) else getattr(getattr(why, 'reprcrash', None), 'message', why)
            line = str(message or getattr(report, 'wasxfail', '')).partition('\n')[0]
            self.reasons.append([nodeid, phase, outcome, ' '.join(line[:512].split())])

        def durations(self):
            files = defaultdict(lambda: {'collect_s': 0.0, **case_times(), 'cases': 0})
            for path, seconds in self.collection.items():
                files[path]['collect_s'] = seconds
            for nodeid, phases in self.cases.items():
                file_times = files[nodeid.partition('::')[0]]
                file_times['cases'] += 1
                for phase, seconds in phases.items():
                    file_times[phase] += seconds
            for file_times in files.values():
                file_times['total_s'] = sum(seconds for phase, seconds in file_times.items() if phase != 'cases')
            slowest = nlargest(20, self.cases.items(), key=lambda case: sum(case[1].values()))
            return {'files': files, 'slowest_cases': [
                {'nodeid': nodeid, **phases, 'total_s': sum(phases.values())} for nodeid, phases in slowest]}

        @pytest.hookimpl(tryfirst=True)
        def pytest_sessionfinish(self):
            write_json(Path(snapshot), {'outcomes': self.outcomes, 'reasons': self.reasons,
                                        'durations': self.durations(), 'torch_import_phase': self.torch_import_phase})

    config.pluginmanager.register(Recorder(), 'bazel-tl3b-outcomes')


def publish_tl3b_outcomes(outputs, snapshot, status):
    try:
        data = json.loads(snapshot.read_text(encoding='utf-8'))
    except OSError as error:
        if not isinstance(error, FileNotFoundError):
            print(f'cannot read TL3b outcomes from {snapshot}: {error}', file=sys.stderr)
        data = {'outcomes': {}, 'reasons': [], 'durations': {'files': {}, 'slowest_cases': []},
                'torch_import_phase': 'none'}
    write_json(outputs / 'tl3b_outcomes.json', {'schema': 'prismaquant.tl3b_outcomes.v1',
                                               'assertion_fidelity': 'tl3b_native', **data, 'exit_code': status})


def outcomes(junit):
    """Node ID to passed, skipped or failed, from an xunit1 report."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ci'))
    from gate_run import gate_junit_identity

    found = {}
    for case in ET.parse(junit).iter('testcase'):
        _, node = gate_junit_identity(case)
        if node is None:
            continue
        if case.find('failure') is not None or case.find('error') is not None:
            found[node] = 'failed'
        elif case.find('skipped') is not None:
            found[node] = 'skipped' if found.get(node) != 'failed' else 'failed'
        else:
            found.setdefault(node, 'passed')
    return found


def budget_overruns(root, junit, path):
    """gate_run's per-test budgets. The gate checks separately that they never grow."""
    sys.path.insert(0, str(root / 'tools/ci'))
    import gate_run
    config = gate_run._budget_limits(json.loads((root / GATE_BUDGET_PATH).read_text()))
    return gate_run._budget_timings(junit, [path], config)


def file_verdict(status, nodes):
    """The file's exit status: a failed node fails it, and exit 5 with nothing failed passes."""
    if any(outcome == 'failed' for outcome in nodes.values()):
        return 1
    return 0 if status in (0, NO_TESTS_COLLECTED) else status


def main():
    # Import the sibling only in the runner. The pytest plugin keeps its import path.
    runner_path = Path(__file__).resolve()
    sys.path.insert(0, str(runner_path.parent))
    from runtime import checkout_of, prepare_remote_test

    root = Path.cwd().resolve()
    if os.environ.get('PQ_BAZEL_LANE') == 'runner':
        # Hosted shards run pytest in a git checkout with its own file modes.
        root = checkout_of(root)
    path, extra = sys.argv[1], sys.argv[2:]
    scratch, environment = prepare_remote_test(root)
    private = Path(os.environ['TEST_TMPDIR'])
    outputs = Path(os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR', private))
    junit = Path(os.environ.get('XML_OUTPUT_FILE') or outputs / 'junit.xml')
    snapshot = None
    identity = IDENTITY_PLUGIN
    if 'TEST_UNDECLARED_OUTPUTS_DIR' in os.environ:
        snapshot = scratch / 'tl3b.json'
        identity += f'''
from runpy import run_path

def pytest_configure(config):
    run_path({str(runner_path)!r})['install_tl3b_outcomes'](config, {str(snapshot)!r})
'''
    (private / 'bazel_identity.py').write_text(identity)
    environment['PYTHONPATH'] = str(private) + os.pathsep + environment['PYTHONPATH']
    plugins = ['-p', 'bazel_identity']
    if os.environ.get('TEST_TOTAL_SHARDS'):
        Path(os.environ['TEST_SHARD_STATUS_FILE']).touch()
        (private / 'bazel_shard.py').write_text(SHARD_PLUGIN)
        environment['PQ_BAZEL_SHARD_INDEX'] = os.environ['TEST_SHARD_INDEX']
        environment['PQ_BAZEL_TOTAL_SHARDS'] = os.environ['TEST_TOTAL_SHARDS']
        plugins += ['-p', 'bazel_shard']
    command = [sys.executable, '-m', 'pytest', path, '-q', '-ra', '--timeout=600', '-m', 'not own_cgroup',
               '--rootdir=' + str(root), '--junitxml=' + str(junit), '-o', 'junit_family=xunit1',
               '-o', 'cache_dir=' + str(private / 'pytest-cache'), *plugins, *extra]
    try:
        status = subprocess.run(command, cwd=root, env=environment, check=False).returncode
        if snapshot is not None:
            # Record pytest's status before the runner reads JUnit and sets its verdict.
            publish_tl3b_outcomes(outputs, snapshot, status)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    try:
        nodes = outcomes(junit)
    except (OSError, ET.ParseError) as error:
        print(f'no JUnit verdict for {path}: {error}', file=sys.stderr)
        return status or 1
    status = file_verdict(status, nodes)
    overruns = []
    if status == 0 and nodes:
        overruns = budget_overruns(root, junit, path)
        for row in overruns:
            print(f"BUDGET_WARNING: {row['nodeid']}: {row['seconds']:.3f}s > "
                  f"{row['budget_seconds']:.3f}s policy", file=sys.stderr)
    if status == 0:
        outputs.mkdir(parents=True, exist_ok=True)
        (outputs / 'inventory.json').write_text(json.dumps(
            {'file': path, 'shard': os.environ.get('TEST_SHARD_INDEX'), 'nodes': nodes,
             'budget_warnings': overruns}))
    return status


if __name__ == '__main__':
    sys.exit(main())
