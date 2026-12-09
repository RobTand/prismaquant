"""The cutover records failures and refuses empty architecture proofs."""
import importlib.util
import hashlib
import io
import json
import errno
import socket
import ssl
from pathlib import Path
import urllib.request
import urllib.error
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pq_bazel_execution', ROOT / 'tools/ci/bazel_gate.py')
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
LABEL = '//tests:test_consumer'


TABLE = """NONHERMETIC = {
    "//tests:test_owned": struct(
        tags = ["hosted"],
    ),
    "//tests:test_disk": struct(
        tags = ["gpu", "hosted-arm64"],
    ),
}"""
PLAN = {'schema': 'prismaquant.gate_plan.v1', 'mode': 'full', 'base_sha': 'b' * 40, 'head_sha': 'a' * 40,
        'population': {'version': 'full-population'},
        'selected': [{'path': 'tests/test_owned.py'}, {'path': 'tests/test_disk.py'}, {'path': 'tests/test_other.py'}],
        'deselect': ['tests/test_owned.py::test_known', 'tests/test_other.py::test_known']}


@pytest.mark.parametrize('architecture,wanted,deselect', [('amd64', 'tests/test_owned.py', 1), ('arm64', 'tests/test_disk.py', 0)])
def test_hosted_assignment_keeps_the_plan_and_only_its_lane_tag(architecture, wanted, deselect):
    found = gate.hosted_assignment(PLAN, architecture, TABLE)
    assert [row['path'] for row in found['selected']] == [wanted]
    assert found['population'] == PLAN['population'] and found['base_sha'] == 'b' * 40
    assert found['deselect'] == PLAN['deselect'][:deselect]


@pytest.mark.parametrize('architecture,table', [('other', TABLE), ('amd64', ''),
                                                 ('amd64', TABLE.replace('test_owned', 'test_missing'))])
def test_hosted_assignment_refuses_an_empty_or_unknown_lane(architecture, table):
    with pytest.raises(gate.GateError):
        gate.hosted_assignment(PLAN, architecture, table)


@pytest.mark.parametrize('fault', [None, 'malformed', 'occupied'])
def test_hosted_cli_writes_only_a_valid_assignment(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(gate, 'NONHERMETIC', tmp_path / 'table.bzl')
    gate.NONHERMETIC.write_text(TABLE)
    plan, output = tmp_path / 'plan.json', tmp_path / 'assigned.json'
    plan.write_text('{' if fault == 'malformed' else json.dumps(PLAN))
    if fault == 'occupied':
        output.write_text('preexisting private evidence')
    code = gate.main(['hosted', '--architecture', 'amd64', '--plan', str(plan), '--output', str(output)])
    assert code == (75 if fault else 0)
    if fault == 'occupied':
        assert output.read_text() == 'preexisting private evidence'
    elif fault:
        assert not output.exists()
    else:
        assert [row['path'] for row in json.loads(output.read_text())['selected']] == ['tests/test_owned.py']


def test_shard_output_reader_does_not_load_the_submission_controller(monkeypatch):
    real_spec = importlib.util.spec_from_file_location
    requested = []

    def load_reader(name, path, *args, **kwargs):
        assert Path(path).name != 'remote_gate.py', 'a shard reader cannot depend on its controller'
        return real_spec(name, path, *args, **kwargs)

    def read_output(request, *, timeout):
        requested.append(request)
        return io.BytesIO(b'own-inventory-output')

    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'reader-test-sentinel')
    monkeypatch.setattr(importlib.util, 'spec_from_file_location', load_reader)
    monkeypatch.setattr(urllib.request, 'urlopen', read_output)
    assert gate.fetch_artifact('bytestream://remote.buildbuddy.io/own-output') == b'own-inventory-output'
    assert len(requested) == 1
    assert json.loads(requested[0].data) == {'uri': 'bytestream://remote.buildbuddy.io/own-output'}


def events(*rows):
    return '\n'.join(json.dumps(row) for row in rows)


def summary(status='PASSED'):
    return {'id': {'testSummary': {'label': LABEL}}, 'testSummary': {'overallStatus': status}}


def result(*, local=False, remote=False, shard=0):
    return {'id': {'testResult': {'label': LABEL, 'run': 1, 'shard': shard, 'attempt': 1}},
            'testResult': {'status': 'PASSED', 'cachedLocally': local,
                           'executionInfo': {'cachedRemotely': remote}}}


def test_budget_warnings_preserve_a_passing_execution():
    run = gate.bep_run(events(result(), summary()), returncode=0)
    warnings = [{'nodeid': 'tests/test_consumer.py::test_one', 'seconds': 21, 'budget_seconds': 20}]
    found = gate.architecture_result({LABEL}, run, budget_warnings=warnings, require_execution=True)
    assert found['verdict'] == 'pass'
    assert found['budget_warnings'] == warnings
    assert found['executed_test_actions'] == 1
    assert found['failed'] == []
    assert 'reruns' not in found


@pytest.mark.parametrize('status', ['FAILED', 'TIMEOUT', 'INCOMPLETE', 'NO_STATUS'])
def test_hard_failures_never_turn_into_warnings(status):
    run = gate.bep_run(events(result(), summary(status)), returncode=3)
    found = gate.architecture_result({LABEL}, run)
    assert found['verdict'] == 'fail'
    assert found['failed'] == [LABEL]


def test_missing_selected_status_fails_even_if_bazel_exits_zero():
    run = gate.bep_run(events(result()), returncode=0)
    assert gate.architecture_result({LABEL}, run)['failed'] == [LABEL]


def test_build_failure_cannot_hide_behind_passing_tests():
    run = gate.bep_run(events(result(), summary()), returncode=1)
    assert gate.architecture_result({LABEL}, run)['verdict'] == 'fail'


@pytest.mark.parametrize('rows', [(), (summary(),), (result(local=True), summary()),
                                  (result(remote=True), summary())])
def test_postmerge_requires_executed_tests_on_each_architecture(rows):
    run = gate.bep_run(events(*rows), returncode=0)
    found = gate.architecture_result({LABEL}, run, require_execution=True)
    assert found['verdict'] == 'fail'
    assert found['executed_test_actions'] == 0


def test_normal_selection_can_reuse_successful_test_cache():
    run = gate.bep_run(events(result(local=True), summary()), returncode=0)
    assert gate.architecture_result({LABEL}, run)['verdict'] == 'pass'


def test_empty_docs_selection_is_explicitly_skipped():
    assert gate.architecture_result(set(), gate.bep_run('', returncode=0))['verdict'] == 'skipped'


def test_shards_count_once_and_terminal_failure_cannot_be_overwritten():
    run = gate.bep_run(events(result(shard=0), result(shard=0), result(shard=1),
                              summary('TIMEOUT'), summary()), returncode=0)
    assert run['executed_test_actions'] == 2
    assert gate.architecture_result({LABEL}, run)['failed'] == [LABEL]


def test_malformed_bep_is_an_evidence_failure():
    with pytest.raises(gate.GateError, match='build events'):
        gate.bep_run('{', returncode=0)


def shard_record(index, labels, *, status='COMPLETE_INVOCATION_STATUS', cached=False):
    run = {'statuses': {label: 'PASSED' for label in labels}, 'invocation': f'child-{index}',
           'returncode': 0, 'executed_by_label': {label: 0 if cached else 1 for label in labels}}
    return {'index': index, 'invocation_status': status, 'run': run, 'budget_warnings': []}


def test_full_partition_is_deterministic_disjoint_and_covers_the_query():
    labels = [f'//tests:test_{number:04}' for number in range(1376)]
    shards = gate.partition_population(labels, shard_count=8)
    assert shards == gate.partition_population(reversed(labels), shard_count=8)
    assert len(shards) == 8
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert gate.check_partition(labels, shards) is None
    assert sorted(label for shard in shards for label in shard) == labels


@pytest.mark.parametrize('shards', [[], [[LABEL], [LABEL]], [['//tests:test_foreign']]])
def test_partition_refuses_missing_duplicate_or_foreign_targets(shards):
    with pytest.raises(gate.GateError, match='partition'):
        gate.check_partition([LABEL], shards)


@pytest.mark.parametrize('count', [0, -1])
def test_full_partition_requires_a_nonempty_query_and_valid_shard_count(count):
    with pytest.raises(gate.GateError, match='partition'):
        gate.partition_population([LABEL], shard_count=count)
    with pytest.raises(gate.GateError, match='population'):
        gate.partition_population([], shard_count=8)


def test_complete_shards_aggregate_budget_warnings_without_rerunning():
    labels = [LABEL, '//tests:test_second']
    shards = gate.partition_population(labels, shard_count=2)
    records = [shard_record(index, shard) for index, shard in enumerate(shards)]
    warning = {'nodeid': 'tests/test_second.py::test_one', 'seconds': 21, 'budget_seconds': 20}
    records[1]['budget_warnings'] = [warning]
    found = gate.aggregate_shards(labels, shards, records, require_execution=True)
    assert found['verdict'] == 'pass'
    assert found['executed_test_actions'] == 2
    assert found['budget_warnings'] == [warning]
    assert len(found['shards']) == 2


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'disconnected', 'wrong_population'])
def test_sharded_full_fails_closed_on_missing_or_incomplete_evidence(fault):
    labels = [LABEL, '//tests:test_second']
    shards = gate.partition_population(labels, shard_count=2)
    records = [shard_record(index, shard) for index, shard in enumerate(shards)]
    if fault == 'missing':
        records.pop()
    elif fault == 'duplicate':
        records[1]['index'] = 0
    elif fault == 'disconnected':
        records[1]['invocation_status'] = 'DISCONNECTED_INVOCATION_STATUS'
    else:
        records[1]['run']['statuses'] = {'//tests:test_foreign': 'PASSED'}
    with pytest.raises(gate.GateError):
        gate.aggregate_shards(labels, shards, records)


@pytest.mark.parametrize('fault', ['timeout', 'cache_only'])
def test_full_shards_preserve_hard_failures_and_execution_requirement(fault):
    shards = [[LABEL]]
    records = [shard_record(0, shards[0], cached=fault == 'cache_only')]
    if fault == 'timeout':
        records[0]['run']['statuses'][LABEL] = 'TIMEOUT'
    assert gate.aggregate_shards([LABEL], shards, records, require_execution=True)['verdict'] == 'fail'


def test_full_partition_distributes_tests_and_includes_non_test_build_targets():
    tests = {f'//tests:test_{number:04}' for number in range(16)}
    libraries = {label + '_lib' for label in tests}
    population = tests | libraries
    shards = gate.partition_population(population, tests=tests, shard_count=4)
    assert sorted(label for shard in shards for label in shard) == sorted(population)
    assert [len(set(shard) & tests) for shard in shards] == [4] * 4
    assert shards == gate.partition_population(reversed(sorted(population)),
                                               tests=tests, shard_count=4)


def test_test_population_must_belong_to_full_build_population():
    with pytest.raises(gate.GateError, match='population'):
        gate.partition_population([LABEL], tests={LABEL, '//tests:foreign'})


def test_full_partition_balances_measured_test_time_and_keeps_every_build_target():
    tests = [f'//tests:test_{index}' for index in range(8)]
    durations = dict(zip(tests, [40, 39, 38, 37, 4, 3, 2, 1]))
    libraries = [f'//:library_{index}' for index in range(8)]
    population = tests + libraries
    shards = gate.partition_population(population, tests=tests, shard_count=4, durations=durations)
    assert [sum(durations.get(label, 0) for label in shard) for shard in shards] == [41] * 4
    assert sorted(label for shard in shards for label in shard) == sorted(population)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert shards == gate.partition_population(reversed(population), tests=reversed(tests),
                                               shard_count=4, durations=durations)


def test_shards_split_test_time_by_pool_rate():
    tests = [f'//tests:test_{index}' for index in range(22)]
    durations = dict.fromkeys(tests, 10)
    # One cloud and one self-hosted shard: cloud runs about 10 times faster, so it takes 20 of 22 equal tests.
    shards = gate.partition_population(tests, tests=tests, shard_count=2, durations=durations, cloud=True)
    assert [len(shard) for shard in shards] == [20, 2]
    # Two tests would both finish first on cloud, but each shard keeps one test.
    shards = gate.partition_population(tests[:2], tests=tests[:2], shard_count=2, durations=durations, cloud=True)
    assert [len(shard) for shard in shards] == [1, 1]
    # Without the cloud pool every shard has one rate.
    shards = gate.partition_population(tests, tests=tests, shard_count=2, durations=durations)
    assert [len(shard) for shard in shards] == [11, 11]


def test_cloud_shards_take_the_longest_tests_and_their_pool_rate_share():
    tests = [f'//tests:test_{index}' for index in range(1, 61)]
    durations = {label: index for index, label in enumerate(tests, 1)}
    shards = gate.partition_population(tests, tests=tests, shard_count=6, durations=durations, cloud=True)
    assert [gate.cloud_shard(index, 6) for index in range(6)] == [True, True, False, False, False, False]
    assert {tests[-1], tests[-2]} <= set(shards[0] + shards[1])
    # Both pools finish together: cloud's share of the time is its share of the summed pool rates, within one test.
    cloud = sum(durations[label] for shard in shards[:2] for label in shard)
    share = gate.POOL_RATES[True] / (gate.POOL_RATES[True] + gate.POOL_RATES[False])
    assert abs(cloud - share * sum(durations.values())) <= max(durations.values())
    assert [gate.cloud_shard(index, count) for count in (1, 2, 3, 6) for index in range(count)] == [
        True, True, False, True, False, False, True, True, False, False, False, False]
    assert not gate.cloud_shard(-1, 1)


def test_single_cloud_shard_takes_every_test_without_float_rounding_failure():
    tests = [f'//tests:test_{index}' for index in range(3)]
    for durations in ([2.8, 1.7, 1.4], [0.1, 0.2, 0.3]):
        shards = gate.partition_population(tests, tests=tests, shard_count=1,
                                           durations=dict(zip(tests, durations)), cloud=True)
        assert shards == [tests]


def test_full_partition_uses_median_for_untimed_tests_and_count_without_timings():
    tests = [f'//tests:test_{index}' for index in range(8)]
    durations = dict.fromkeys(tests[:4], 40)
    shards = gate.partition_population(tests, tests=tests, shard_count=4, durations=durations)
    assert [len(shard) for shard in shards] == [2] * 4
    assert [len(set(shard) & durations.keys()) for shard in shards] == [1] * 4
    assert gate.partition_population(tests, tests=tests, shard_count=4, durations={}) == (
        gate.partition_population(tests, tests=tests, shard_count=4))


def test_full_shards_verify_only_test_statuses_but_build_failures_still_fail():
    population = [LABEL, '//prismaquant:library']
    shards = [[LABEL], ['//prismaquant:library']]
    records = [shard_record(0, [LABEL]), shard_record(1, [])]
    passed = gate.aggregate_shards(population, shards, records, test_population={LABEL},
                                   require_execution=True)
    assert passed['verdict'] == 'pass'
    assert passed['executed_test_actions'] == 1
    records[1]['run']['returncode'] = 1
    assert gate.aggregate_shards(population, shards, records, test_population={LABEL},
                                 require_execution=True)['verdict'] == 'fail'


def test_full_build_population_cannot_hide_a_missing_test_status():
    population = [LABEL, '//prismaquant:library']
    records = [shard_record(0, [])]
    found = gate.aggregate_shards(population, [population], records, test_population={LABEL})
    assert found['verdict'] == 'fail'
    assert found['shards'][0]['failed'] == [LABEL]


def test_a_stopped_shard_names_only_tests_that_ran_and_failed():
    ran, unrun = '//tests:test_ran', '//tests:test_unrun'
    run = {'statuses': {ran: 'TIMEOUT', unrun: 'NO_STATUS'}, 'invocation': 'child',
           'returncode': 3, 'executed_by_label': {ran: 1}}
    found = gate.architecture_result({ran, unrun, LABEL}, run)
    assert (found['verdict'], found['failed']) == ('fail', [ran])


def test_a_shard_that_bazel_left_without_results_has_no_verdict_and_names_no_test():
    # Queue gate 44052361479: exit 34, "No registered executors", 181 passed, 44 never ran, none failed.
    run = {'statuses': {LABEL: 'PASSED', '//tests:test_unrun': 'NO_STATUS'}, 'invocation': 'child',
           'returncode': 34, 'executed_by_label': {LABEL: 1}}
    with pytest.raises(gate.GateError, match='exited 34 before 1 selected tests had a result'):
        gate.architecture_result({LABEL, '//tests:test_unrun'}, run)


def test_a_red_shard_ends_the_aggregate_but_a_pass_needs_every_shard():
    labels = [LABEL, '//tests:test_second']
    shards = gate.partition_population(labels, shard_count=2)
    red = shard_record(1, shards[1])
    red['run']['statuses'] = {shards[1][0]: 'FAILED'}
    found = gate.aggregate_shards(labels, shards, [red])
    assert (found['verdict'], found['shards'][0]['failed']) == ('fail', shards[1])
    with pytest.raises(gate.GateError, match='missing'):
        gate.aggregate_shards(labels, shards, [shard_record(1, shards[1])])


@pytest.mark.parametrize('mode', ['main', 'pr'])
@pytest.mark.parametrize('status,code,verdict', [('PASSED', 0, 'pass'), ('TIMEOUT', 3, 'fail')])
def test_remote_shard_executes_once_with_private_bep_and_preserves_timeout(
        tmp_path, monkeypatch, status, code, verdict, mode):
    monkeypatch.setenv('MERGIFY_TOKEN', 'must-not-reach-bazel')
    monkeypatch.setenv('UNRELATED_SECRET', 'must-not-reach-bazel')
    manifest = {'mode': mode, 'base': 'b' * 40, 'head': 'a' * 40,
                'branch': 'main', 'architecture': 'arm64', 'index': 0,
                'targets': [LABEL, '//prismaquant:library'], 'tests': [LABEL],
                'require_execution': True}
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert '--config=remote-arm64' in command
        assert [arg for arg in command if arg.startswith('--jobs=')] == ['--jobs=16']
        assert '--nocache_test_results' in command and '--noremote_accept_cached' in command
        assert '--flaky_test_attempts=1' in command
        # A record lists every failure; a PR or queue shard stops at its first failed test.
        assert (['--keep_going'] if mode == 'main' else ['--nokeep_going', '--notest_keep_going']) == [
            arg for arg in command if arg.endswith('keep_going')]
        assert 'MERGIFY_TOKEN' not in kwargs['env'] and 'UNRELATED_SECRET' not in kwargs['env']
        path = Path(next(arg.split('=', 1)[1] for arg in command
                         if arg.startswith('--build_event_json_file=')))
        assert not path.is_relative_to(tmp_path / 'upload')
        path.write_text(events(result(), summary(status)))
        from types import SimpleNamespace
        return SimpleNamespace(returncode=code)
    found = gate.execute_shard(manifest, root=tmp_path, runner=run)
    assert len(calls) == 1
    assert found['verdict'] == verdict
    assert found['targets'] == manifest['targets']
    assert found['architecture'] == 'arm64'
    assert found['run']['statuses'] == {LABEL: status}
    assert found['budget_warnings'] == []


def inventory_zip(payload):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('inventory.json', json.dumps(payload))
    return buffer.getvalue()


def output_event(uri='bytestream://remote.buildbuddy.io/own-output', name='test.outputs__outputs.zip'):
    return {'id': {'testResult': {'label': LABEL}}, 'testResult': {
        'testActionOutput': [{'name': name, 'uri': uri}]}}


def test_inventory_warnings_and_nodes_are_collected_once_from_own_bep_outputs():
    warning = {'nodeid': 'tests/test_consumer.py::test_one', 'seconds': 21, 'budget_seconds': 20}
    calls = []
    def fetch(uri):
        calls.append(uri)
        return inventory_zip({'file': 'tests/test_consumer.py',
                              'nodes': {warning['nodeid']: 'passed'}, 'budget_warnings': [warning]})
    found = gate.inventory_evidence(events(output_event(), output_event()), fetch)
    assert found['budget_warnings'] == [warning]
    assert found['nodes'] == {warning['nodeid']: 'passed'}
    assert calls == ['bytestream://remote.buildbuddy.io/own-output']


@pytest.mark.parametrize('raw', [b'not a zip', inventory_zip({'budget_warnings': 'invalid'})],
                         ids=['not-a-zip', 'invalid-budget-warnings'])
def test_malformed_inventory_is_an_evidence_failure(raw):
    with pytest.raises(gate.GateError, match='inventory'):
        gate.inventory_evidence(events(output_event()), lambda uri: raw)


def test_native_tests_without_python_inventory_have_no_budget_warnings():
    assert gate.inventory_evidence(events(result(), summary()), lambda uri: b'') == {
        'nodes': {}, 'budget_warnings': []}


@pytest.mark.parametrize('name', ['test.outputs/outputs.zip', 'test.outputs/inventory.json'])
def test_inventory_accepts_bazel_zip_and_direct_output_names(name):
    receipt = {'nodes': {'tests/test_one.py::test_one': 'passed'}, 'budget_warnings': []}
    raw = json.dumps(receipt).encode() if name.endswith('inventory.json') else inventory_zip(receipt)
    assert gate.inventory_evidence(events(output_event(name=name)), lambda uri: raw) == receipt


def test_remote_shard_includes_warnings_and_node_receipts_without_retry(tmp_path):
    warning = {'nodeid': 'tests/test_consumer.py::test_one', 'seconds': 21, 'budget_seconds': 20}
    payload = inventory_zip({'nodes': {warning['nodeid']: 'passed'}, 'budget_warnings': [warning]})
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'bbrun/cutover',
                'architecture': 'amd64', 'index': 0, 'targets': [LABEL], 'tests': [LABEL],
                'require_execution': False}
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        path = Path(next(arg.split('=', 1)[1] for arg in command
                         if arg.startswith('--build_event_json_file=')))
        path.write_text(events(result(), summary(), output_event()))
        from types import SimpleNamespace
        return SimpleNamespace(returncode=0)
    found = gate.execute_shard(manifest, root=tmp_path, runner=run, fetch=lambda uri: payload)
    assert found['verdict'] == 'pass'
    assert found['budget_warnings'] == [warning]
    assert found['nodes'] == {warning['nodeid']: 'passed'}
    assert len(calls) == 1


def log_event(label, uri, status='FAILED'):
    return {'id': {'testResult': {'label': label, 'run': 1, 'shard': 0, 'attempt': 1}},
            'testResult': {'status': status, 'testActionOutput': [{'name': 'test.log', 'uri': uri}]}}


def test_failed_test_log_excerpt_keeps_error_lines_and_tail_and_survives_fetch_failure(tmp_path):
    from types import SimpleNamespace
    other = '//tests:test_other'
    tail = [f'line {number}' for number in range(30)]
    manifest = {'mode': 'main', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'main',
                'architecture': 'arm64', 'index': 0, 'targets': [LABEL, other],
                'tests': [LABEL, other], 'require_execution': False}

    def run(command, **kwargs):
        path = Path(next(arg.split('=', 1)[1] for arg in command
                         if arg.startswith('--build_event_json_file=')))
        path.write_text(events(log_event(LABEL, 'bytestream://own-log'), summary('FAILED'),
                               log_event(other, 'bytestream://lost-log', status='TIMEOUT')))
        return SimpleNamespace(returncode=3)

    def fetch(uri, limit):
        assert limit == 1 << 20
        if uri == 'bytestream://lost-log':
            raise OSError(errno.EIO, 'private')
        return '\n'.join(['header', 'E   AssertionError: seeded', *tail]).encode()

    found = gate.execute_shard(manifest, root=tmp_path, runner=run, fetch=fetch)
    assert found['verdict'] == 'fail' and found['failed'] == [LABEL, other]
    assert found['excerpts'] == {LABEL: '\n'.join(['E   AssertionError: seeded', *tail[10:]]),
                                 other: 'excerpt unavailable'}


def test_failure_excerpts_keep_whole_first_error_lines_cut_the_tail_and_skip_passed_results():
    labels = [f'//tests:test_{index}' for index in range(7)]
    text = events(*(log_event(label, 'bytestream://' + label) for label in labels),
                  log_event(LABEL, 'bytestream://passed', status='PASSED'))
    log = [f'FAILED {number} ' + 'x' * 200 for number in range(100)]
    found = gate.failure_excerpts(text, ['//tests:a_build_failure', LABEL, *labels],
                                  lambda uri, limit: '\n'.join(log).encode())
    assert sorted(found) == labels[:5]
    for excerpt in found.values():
        assert excerpt.splitlines() == log[:len(excerpt.splitlines())]
        assert 4096 - 211 < len(excerpt) <= 4096
    assert gate.failure_excerpts(text, labels[:1], lambda uri, limit: b'E' * 5000) == {
        labels[0]: 'E' * 4096}
    wide = [('\u00e9' * 120 + str(number)) for number in range(30)]
    found = gate.failure_excerpts(text, labels[:1], lambda uri, limit: '\n'.join(wide).encode())[labels[0]]
    assert found.split('\n') == wide[10:10 + len(found.split('\n'))] and len(found.split('\n')) < 20
    assert 4096 - 245 < len(found.encode()) <= 4096
    assert gate.failure_excerpts(text, labels[:1], lambda uri, limit: ('a' + '\u00e9' * 3000).encode()) == {
        labels[0]: 'a' + '\u00e9' * 2047}


HOSTILE = ['E   AssertionError: seeded', '##[add-mask]excerpt-mask', '##[error]forged',
           '::stop-commands::token', 'mid ::error::forged', 'carriage\r::warning::forged',
           '\x1b[31m::notice::red\x1b[0m', 'triple:::colon #[x ###[y']


def test_failure_excerpts_leave_no_workflow_command_control_character_or_carriage_return():
    text = events(log_event(LABEL, 'bytestream://own-log'))
    found = gate.failure_excerpts(text, [LABEL], lambda uri, limit: '\n'.join(HOSTILE).encode())[LABEL]
    assert len(found.split('\n')) == len(HOSTILE) + 1
    assert not any(token in found for token in ('::', '##[', '\r', '\x1b'))
    assert 'excerpt-mask' in found and 'forged' in found


def test_excerpt_fetch_streams_a_bounded_prefix_then_reconnects(inventory_transport, tmp_path, monkeypatch):
    import http.client
    state, read, received = inventory_transport, http.client.HTTPResponse.read1, []

    def counted(self, amount=-1):
        received.append(len(chunk := read(self, amount)))
        return chunk

    monkeypatch.setattr(http.client.HTTPResponse, 'read1', counted)
    big = b'E   AssertionError: large log\n' * 120000
    uri = ('bytestream://remote.buildbuddy.io/instance/blobs/'
           + hashlib.sha256(big).hexdigest() + '/' + str(len(big)))
    inventory = next(iter(state.payloads))
    state.payloads[uri] = big
    with gate.InventoryFetcher() as fetch:
        assert fetch(uri, limit=1 << 20) == big[:1 << 20]
        assert fetch.connection is None and sum(received) <= (1 << 20) + 1
        assert fetch(inventory) == state.payloads[inventory]
    assert state.connections == 2
    local = tmp_path / 'test.log'
    local.write_bytes(big)
    assert gate.fetch_artifact(local.as_uri(), 1 << 20) == big[:1 << 20]


@pytest.mark.parametrize('fault', ['io', 'dns', 'no-uri'])
def test_unreadable_test_log_keeps_the_fail_verdict_and_its_publication(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace
    upload = tmp_path / 'upload'
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'probe',
                'architecture': 'amd64', 'index': 0, 'targets': [LABEL], 'tests': [LABEL],
                'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps({'manifest_sha256': 'c' * 64,
                                                     'partition_sha256': 'd' * 64}))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'excerpt-cli-sentinel')
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)
    failed = log_event(LABEL, 'bytestream://own-log')
    if fault == 'no-uri':
        del failed['testResult']['testActionOutput'][0]['uri']

    def native(command, **_):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events(failed, summary('FAILED')))
        return SimpleNamespace(returncode=3)

    def fetch(uri, limit):
        raise (OSError(errno.EIO, 'private') if fault == 'io' else
               gate.ShardEvidenceError('inventory-remote-fetch', 'network-dns'))

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native, fetch=None if fault == 'no-uri' else fetch))
    assert gate.main(['shard']) == 1
    found = json.loads((upload / 'gate-result.json').read_text())
    assert found['verdict'] == 'fail' and found['excerpts'] == {LABEL: 'excerpt unavailable'}


@pytest.mark.parametrize('mode,refuse', [('main', False), ('pr', False), ('main', True)],
                         ids=['main', 'pr', 'scan-refusal'])
def test_failed_test_excerpt_reaches_only_the_main_shard_log(tmp_path, monkeypatch, capsys, mode, refuse):
    from types import SimpleNamespace
    upload = tmp_path / 'upload'
    manifest = {'mode': mode, 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'probe',
                'architecture': 'arm64', 'index': 0, 'targets': [LABEL], 'tests': [LABEL],
                'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps({'manifest_sha256': 'c' * 64,
                                                     'partition_sha256': 'd' * 64}))
    secret = 'shard-excerpt-secret-sentinel'
    monkeypatch.setenv('BUILDBUDDY_API_KEY', secret)
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)

    def native(command, *, stdout, **_):
        stdout.write('Private Bazel diagnostic.\n')
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events(log_event(LABEL, 'bytestream://own-log'), summary('FAILED')))
        return SimpleNamespace(returncode=3)

    def fetch(uri, limit):
        log = 'E   AssertionError: Test failed.\n::notice::Test output.'
        return (log + ('\n' + secret if refuse else '')).encode()

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native, fetch=fetch))
    code = gate.main(['shard'])
    out, err = capsys.readouterr()
    if refuse:
        assert code == 75 and not list(upload.iterdir())
        assert 'shard refused at publication' in err
        assert 'Test failed.' not in out + err and secret not in out + err
        return
    published = json.loads((upload / 'gate-result.json').read_text())
    expected = ['E   AssertionError: Test failed.', ': :notice: :Test output.']
    assert code == 1 and published['verdict'] == 'fail'
    assert published['excerpts'] == {LABEL: '\n'.join(expected)}
    assert not err
    if mode == 'main':
        assert out.splitlines() == [f'::error::failed test {LABEL} on arm64',
                                    *['| ' + line for line in published['excerpts'][LABEL].splitlines()]]
    else:
        assert not out


SIX = [f'//tests:test_{index}' for index in range(6)]


def test_main_mode_prints_an_excerpt_for_each_failed_test(tmp_path, monkeypatch, capsys):
    upload = tmp_path / 'upload'
    manifest = {'mode': 'main', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'main',
                'architecture': 'arm64', 'index': 0, 'targets': SIX, 'tests': SIX,
                'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps({'manifest_sha256': 'c' * 64,
                                                     'partition_sha256': 'd' * 64}))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'shard-excerpt-test-sentinel')
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)
    logs = {f'bytestream://log-{index}': f'Test {index} failed.' for index in range(len(SIX))}

    def native(command, **_):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events(*(log_event(label, uri) for label, uri in zip(SIX, logs))))
        return gate.subprocess.CompletedProcess(command, 3)

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native, fetch=lambda uri, limit: logs[uri].encode()))
    assert gate.main(['shard']) == 1
    assert capsys.readouterr().out.splitlines() == [
        line for label, excerpt in zip(SIX, logs.values())
        for line in (f'::error::failed test {label} on arm64', f'| {excerpt}')]
    record = json.loads((upload / 'gate-result.json').read_text())
    record['invocation_status'] = 'COMPLETE_INVOCATION_STATUS'
    assert gate.aggregate_shards(SIX, [SIX], [record])['shards'][0]['excerpts'] == dict(zip(SIX, logs.values()))


@pytest.mark.parametrize('excerpts,valid', [
    (None, True), ({SIX[0]: 'E   AssertionError: seeded\nexcerpt unavailable'}, True),
    ({SIX[0]: '\u00e9' * 2048}, True), ({SIX[0]: 3}, False), (['x'], False),
    ({SIX[0]: '\u00e9' * 2049}, False), ({'//tests:foreign': 'x'}, False),
    (dict.fromkeys(SIX, 'x'), False), ({SIX[0]: 'mid ::error::forged'}, False),
    ({SIX[0]: '##[add-mask]x'}, False), ({SIX[0]: 'a\rb'}, False)])
def test_shard_excerpts_reach_the_aggregate_or_refuse_when_malformed(excerpts, valid):
    record = shard_record(0, SIX)
    record['run']['statuses'] = dict.fromkeys(SIX, 'FAILED')
    if excerpts is not None:
        record['excerpts'] = excerpts
    if not valid:
        with pytest.raises(gate.GateError, match='excerpts'):
            gate.aggregate_shards(SIX, [SIX], [record])
    else:
        assert gate.aggregate_shards(SIX, [SIX], [record])['shards'][0]['excerpts'] == (excerpts or {})


@pytest.mark.parametrize('status,code', [('PASSED', 0), ('FAILED', 3)])
def test_excerpts_skip_null_or_partial_events_and_read_logs_only_for_failures(tmp_path, status, code):
    from types import SimpleNamespace
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'probe',
                'architecture': 'amd64', 'index': 0, 'targets': [LABEL], 'tests': [LABEL],
                'require_execution': False}
    calls = []

    def run(command, **_):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events({'id': {'testResult': None}}, {'id': {'testResult': {'label': LABEL}}},
                               log_event(LABEL, 'bytestream://own-log', status), summary(status)))
        return SimpleNamespace(returncode=code)

    def fetch(uri, limit):
        calls.append(uri)
        return b'E   AssertionError: seeded'

    found = gate.execute_shard(manifest, root=tmp_path, runner=run, fetch=fetch)
    assert found['verdict'] == ('pass' if status == 'PASSED' else 'fail')
    assert found['excerpts'] == ({} if status == 'PASSED' else {LABEL: 'E   AssertionError: seeded'})
    assert calls == ([] if status == 'PASSED' else ['bytestream://own-log'])


@pytest.mark.parametrize('fault', [None, 'digest', 'head', 'union', 'partition', 'inline'])
def test_immutable_manifest_loading_checks_digest_source_union_and_partition(fault):
    document = {'schema': 'prismaquant.bazel-shards.v1', 'mode': 'main',
                'base': 'b' * 40, 'head': 'a' * 40,
                'architectures': {'amd64': {'population': [LABEL, '//prismaquant:library'],
                    'tests': [LABEL], 'shards': [[LABEL], ['//prismaquant:library']]}}}
    if fault == 'head':
        document['head'] = 'd' * 40
    if fault == 'union':
        document['architectures']['amd64']['shards'][1] = [LABEL]
    if fault == 'inline':
        document['inline'] = True
    raw = json.dumps(document).encode()
    reference = {'mode': 'main', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'main',
                 'architecture': 'amd64', 'index': 0, 'require_execution': True,
                 'manifest_uri': 'bytestream://remote.buildbuddy.io/own-manifest',
                 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
                 'partition_sha256': hashlib.sha256((LABEL + '\n').encode()).hexdigest()}
    if fault == 'digest':
        reference['manifest_sha256'] = 'e' * 64
    if fault == 'partition':
        reference['partition_sha256'] = 'f' * 64
    if fault:
        with pytest.raises(gate.GateError, match='manifest|partition'):
            gate.load_shard_manifest(reference, lambda uri: raw)
    else:
        found = gate.load_shard_manifest(reference, lambda uri: raw)
        assert found['targets'] == [LABEL]
        assert found['tests'] == [LABEL]
        assert found['require_execution'] is True
        assert found['manifest_sha256'] == reference['manifest_sha256']


@pytest.mark.parametrize('scan_fault', [None, 'missing_key', 'leak', 'unscannable'])
def test_shard_cli_uploads_only_its_scanned_result(tmp_path, monkeypatch, scan_fault):
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    document = {'schema': 'prismaquant.bazel-shards.v1', 'mode': 'main',
        'base': 'b' * 40, 'head': 'a' * 40, 'architectures': {'amd64': {
            'population': [LABEL], 'tests': [LABEL], 'shards': [[LABEL]]}}}
    raw = json.dumps(document).encode()
    reference = {'mode': 'main', 'base': 'b' * 40, 'head': 'a' * 40, 'branch': 'main',
        'architecture': 'amd64', 'index': 0, 'require_execution': True,
        'manifest_uri': 'bytestream://remote.buildbuddy.io/own-manifest',
        'manifest_sha256': hashlib.sha256(raw).hexdigest(),
        'partition_sha256': hashlib.sha256((LABEL + '\n').encode()).hexdigest()}
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps(reference))
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(tmp_path / 'upload'))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'pq-scan-controller-sentinel')
    if scan_fault == 'missing_key':
        monkeypatch.delenv('BUILDBUDDY_API_KEY')
    monkeypatch.setattr(gate, 'fetch_artifact', lambda uri: raw, raising=False)
    calls = []
    def execute(manifest):
        calls.append(manifest)
        if scan_fault == 'unscannable':
            (tmp_path / 'upload' / 'execution_log.binpb.zst').write_bytes(b'\x28\xb5\x2f\xfd')
        return {'schema': gate.SCHEMA, 'mode': 'main', 'head': 'a' * 40,
                'verdict': 'pass', 'targets': [LABEL], 'budget_warnings': [],
                'error': 'pq-scan-controller-sentinel' if scan_fault == 'leak' else None}
    monkeypatch.setattr(gate, 'execute_shard', execute)
    original_write_bytes = Path.write_bytes
    def stage_receipt(path, content):
        if path.name == 'gate-result.json':
            assert not path.is_relative_to(tmp_path / 'upload')
            assert not list((tmp_path / 'upload').iterdir())
        return original_write_bytes(path, content)
    monkeypatch.setattr(Path, 'write_bytes', stage_receipt)
    code = gate.main(['shard'])
    assert len(calls) == 1
    if scan_fault:
        assert code == 75
        assert list((tmp_path / 'upload').iterdir()) == []
    else:
        assert code == 0
        files = list((tmp_path / 'upload').iterdir())
        assert [path.name for path in files] == ['gate-result.json']
        found = json.loads(files[0].read_text())
        assert found['manifest_sha256'] == reference['manifest_sha256']
        assert found['partition_sha256'] == reference['partition_sha256']


@pytest.mark.parametrize('mode,include_test,build_exit,passes,build_count,amd64_jobs', [
    ('pr', False, 0, True, 1, [16]), ('pr', True, 0, True, 1, [16, 16]),
    # Six concurrent shards: two cloud x64 shards share 16 jobs, four self-hosted shards share 36.
    ('pr', True, 0, True, 5, [8, 8, 9, 9, 9, 9]),
    ('main', True, 0, True, 1, [16, 16]), ('main', False, 0, False, 1, [16]),
    ('pr', True, 1, False, 1, [16, 16]),
])
def test_build_only_partitions_survive_the_cli_and_controller_handoff(
        tmp_path, monkeypatch, mode, include_test, build_exit, passes, build_count, amd64_jobs):
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    from argparse import Namespace
    from types import SimpleNamespace
    from tools.ci import remote_gate
    population = [f'//prismaquant:library_{index}' for index in range(build_count)]
    if include_test:
        population.append(LABEL)
    row = {'population': population, 'tests': [LABEL] if include_test else [],
           'shards': [[label] for label in population]}
    document = {'schema': 'prismaquant.bazel-shards.v1', 'mode': mode,
        'base': 'b' * 40, 'head': 'a' * 40, 'selection': 'impacted',
        'scopes': ['//prismaquant'], 'all_scopes': False, 'reason': [],
        'hosted': [], 'hosted_arm64': [],
        'architectures': {arch: row for arch in (
            ('amd64', 'arm64') if mode == 'main' else ('amd64',))}}
    raw = json.dumps(document).encode()
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'build-only-upload-sentinel')
    calls, records = [], {}
    execute = gate.execute_shard
    def run_partition(manifest):
        def bazel(command, **kwargs):
            amd64 = manifest['architecture'] == 'amd64'
            jobs = amd64_jobs[manifest['index']] if amd64 else 16
            assert [arg for arg in command if arg.startswith('--jobs=')] == [f'--jobs={jobs}']
            cloud = mode == 'pr' and amd64 and gate.cloud_shard(manifest['index'], len(amd64_jobs))
            assert (set(gate.CLOUD_HEADERS) <= set(command)) is cloud
            calls.append((list(manifest['tests']), command[1]))
            report = Path(next(word.split('=', 1)[1] for word in command
                               if word.startswith('--build_event_json_file=')))
            if manifest['tests']:
                report.write_text(events(summary(), result()))
                return SimpleNamespace(returncode=0)
            report.write_text(events({'id': {'started': {}}, 'started': {'uuid': 'build-only'}}))
            return SimpleNamespace(returncode=build_exit if command[1] == 'build' else 4)
        return execute(manifest, root=tmp_path, runner=bazel)
    monkeypatch.setattr(gate, 'execute_shard', run_partition)
    class NativeBoundaries:
        def call(self, method, body, **kwargs):
            if method == 'Run':
                identity = 'runner-' + str(len(records))
                upload = tmp_path / identity
                with monkeypatch.context() as scoped:
                    scoped.setenv('PQ_BAZEL_SHARD', body['env']['PQ_BAZEL_SHARD'])
                    scoped.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
                    scoped.setattr(gate, 'fetch_artifact', lambda uri: raw)
                    code = gate.main(['shard'])
                records[identity] = {'code': code, 'result': (upload / 'gate-result.json').read_bytes()}
                return {'invocation_id': identity}
            if method == 'GetInvocation':
                identity = body['selector']['invocation_id']
                return {'invocation': [{'invocationId': identity,
                    'invocationStatus': 'COMPLETE_INVOCATION_STATUS',
                    'success': records[identity]['code'] == 0,
                    'artifacts': [{'name': 'gate-result.json', 'uri': 'bytestream://' + identity}]}]}
            if method == 'GetFile':
                return records[body['uri'].removeprefix('bytestream://')]['result']
            if method == 'CancelExecutions':
                return {}
            raise AssertionError(method)
    args = Namespace(mode=mode, base='b' * 40, head='a' * 40, branch='probe',
                     repo='https://github.com/RobTand/prismaquant', timeout=20)
    try:
        found = remote_gate.run_manifest(NativeBoundaries(), args,
            'bytestream://manifest', raw, clock=lambda: 1)
    except remote_gate.RemoteError:
        assert not passes
    else:
        assert (found['verdict'] == 'pass') is passes
    if passes:
        assert any(not tests and operation == 'build' for tests, operation in calls)
        assert all(operation == 'test' for tests, operation in calls if tests)
        assert all(record['code'] == 0 for record in records.values())


@pytest.mark.parametrize('fault,phase,category', [
    ('native', 'native-execution', 'runtime'),
    ('missing_bep', 'bep-read', 'missing-file'),
    ('invalid_bep', 'bep-parse', 'invalid-json'),
    ('timeout', 'inventory-remote-fetch', 'timeout'),
    ('http', 'inventory-remote-fetch', 'http-429'),
    ('local', 'inventory-local-read', 'io-directory'),
    ('local_late', 'inventory-local-read', 'io-directory'),
    ('reset', 'inventory-remote-fetch', 'network-reset'),
    ('ssl', 'inventory-remote-fetch', 'ssl-certificate'),
    ('invalid_zip', 'inventory-parse', 'invalid-zip'),
    ('invalid_receipt', 'inventory-validate', 'invalid-evidence'),
])
def test_shard_refusal_names_fixed_phase_and_category_without_private_values(
        tmp_path, monkeypatch, capsys, fault, phase, category):
    from types import SimpleNamespace
    sentinel = 'private-value-must-never-be-logged'
    upload = tmp_path / 'upload'
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40,
                'branch': 'probe', 'architecture': 'amd64', 'index': 0,
                'targets': [LABEL], 'tests': [LABEL], 'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', '{}')
    monkeypatch.setenv('BUILDBUDDY_API_KEY', sentinel)
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)
    native_calls = []
    local_output = tmp_path / sentinel
    local_output.mkdir()
    output_uri = local_output.as_uri() if fault.startswith('local') else 'bytestream://remote.buildbuddy.io/own-output'
    first_output = tmp_path / 'good-output.zip'
    first_output.write_bytes(inventory_zip({'nodes': {}}))
    output_rows = ([output_event(first_output.as_uri()), output_event(first_output.as_uri())]
                   if fault == 'local_late' else [])
    output_rows.append(output_event(output_uri))
    output_rows.append(output_event('bytestream://remote.buildbuddy.io/later-output'))

    def native(command, **kwargs):
        native_calls.append(command)
        if fault == 'native':
            raise RuntimeError(sentinel)
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        if fault != 'missing_bep':
            path.write_text('{' + sentinel if fault == 'invalid_bep' else
                            events(result(remote=True), summary(), *output_rows))
        return SimpleNamespace(returncode=0)

    def fetch(uri):
        if fault == 'timeout':
            raise TimeoutError(sentinel)
        if fault in ('http', 'reset', 'ssl'):
            # The real client hides network exception text. Its category must
            # survive that boundary without exposing the private URL or value.
            def unavailable(request, **kwargs):
                if fault == 'http':
                    raise urllib.error.HTTPError(sentinel, 429, sentinel, None, None)
                reason = (ConnectionResetError(errno.ECONNRESET, sentinel) if fault == 'reset'
                          else ssl.SSLCertVerificationError(1, sentinel))
                raise urllib.error.URLError(reason) from None
            monkeypatch.setattr(urllib.request, 'urlopen', unavailable)
            return gate.fetch_artifact(uri)
        if fault.startswith('local'):
            return gate.fetch_artifact(uri)
        if fault == 'invalid_zip':
            return sentinel.encode()
        return inventory_zip({'nodes': {sentinel: 'unknown'}})

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native, fetch=fetch))
    assert gate.main(['shard']) == 75
    captured = capsys.readouterr()
    expected = f'shard refused at {phase}; category={category}; upload refused\n'
    if phase.startswith('inventory-'):
        local = 2 if fault == 'local_late' else int(fault == 'local')
        remote = 1 if fault.startswith('local') else 2
        index = 2 if fault == 'local_late' else 1
        expected += (f'inventory sources: local={local} remote={remote}; '
                     f'failed at index {index} of {local + remote}\n')
    assert captured.err == expected
    assert sentinel not in captured.out + captured.err
    assert len(native_calls) == 1
    assert list(upload.iterdir()) == []


def test_shard_refusal_reports_bazel_abort_without_private_values(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    sentinel = 'private-value-must-never-be-logged'
    upload = tmp_path / 'upload'
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40,
                'branch': 'probe', 'architecture': 'amd64', 'index': 0,
                'targets': [LABEL], 'tests': [LABEL], 'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', '{}')
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)

    def native(command, **kwargs):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events({'id': {'started': {}}, 'started': {'uuid': 'child'}}))
        kwargs['stdout'].write(f'INFO: DEADLINE_EXCEEDED\nERROR: UNAVAILABLE: {sentinel}\n')
        return SimpleNamespace(returncode=38)

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native))
    assert gate.main(['shard']) == 75
    captured = capsys.readouterr()
    assert sentinel not in captured.out + captured.err
    assert list(upload.iterdir()) == []
    assert captured.err == ('shard refused at result-validation; category=invalid-evidence; '
                            'bazel_exit=38; error_class=UNAVAILABLE; upload refused\n')


def test_aborted_run_refusal_always_names_error_class(tmp_path, monkeypatch, capsys):
    sentinel = 'private-value-must-never-be-logged'
    manifest = {'mode': 'pr', 'head': 'a' * 40, 'branch': 'probe',
                'architecture': 'amd64', 'index': 0, 'targets': [LABEL], 'tests': [LABEL],
                'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(tmp_path / 'upload'))
    monkeypatch.setenv('PQ_BAZEL_SHARD', '{}')
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)

    def native(command, **kwargs):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events({'id': {'started': {}}, 'started': {'uuid': 'child'}}))
        kwargs['stdout'].write(f'ERROR: {sentinel}\n')
        return gate.subprocess.CompletedProcess(command, 38)

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native))
    assert gate.main(['shard']) == 75
    refusal = capsys.readouterr().err
    assert '; bazel_exit=38;' in refusal
    assert sentinel not in refusal
    assert '; error_class=' in refusal


@pytest.mark.parametrize('error,category', [
    (OSError(errno.EIO, 'private'), 'io-device'),
    (OSError(errno.ELOOP, 'private'), 'io-symlink-loop'),
    (OSError(errno.ENOSPC, 'private'), 'io-no-space'),
    (OSError(errno.EMFILE, 'private'), 'io-fd-limit'),
    (OSError(errno.ENFILE, 'private'), 'io-fd-limit'),
    (OSError(errno.ESTALE, 'private'), 'io-stale'),
    (OSError(errno.ENOMEM, 'private'), 'io-resource-limit'),
    (OSError(errno.EINVAL, 'private'), 'io'),
    (socket.gaierror(socket.EAI_AGAIN, 'private'), 'network-dns'),
    (ConnectionRefusedError(errno.ECONNREFUSED, 'private'), 'network-refused'),
    (ConnectionAbortedError(errno.ECONNABORTED, 'private'), 'network-aborted'),
    (BrokenPipeError(errno.EPIPE, 'private'), 'network-broken-pipe'),
    (OSError(errno.ENETUNREACH, 'private'), 'network-unreachable'),
    (OSError(errno.EHOSTUNREACH, 'private'), 'network-unreachable'),
    (ssl.SSLEOFError(1, 'private'), 'ssl-eof'),
    (ssl.SSLError(1, 'private'), 'ssl-protocol'),
])
def test_inventory_error_categories_are_allowlisted_and_survive_masked_transport(error, category):
    assert gate.refusal_category(error) == category
    try:
        raise urllib.error.URLError(error) from None
    except urllib.error.URLError:
        try:
            raise RuntimeError('masked private transport') from None
        except RuntimeError as masked:
            assert gate.refusal_category(masked) == category


def test_inventory_progress_does_not_change_successful_duplicate_or_mixed_source_reads(tmp_path):
    first = tmp_path / 'inventory.zip'
    first.write_bytes(inventory_zip({'nodes': {'first': 'passed'}}))
    text = events(output_event(first.as_uri()), output_event(first.as_uri()), output_event())
    calls = []

    def fetch(uri):
        calls.append(uri)
        return (gate.fetch_artifact(uri) if uri.startswith('file://')
                else inventory_zip({'nodes': {'second': 'skipped'}}))

    assert gate.inventory_evidence(text, fetch) == {
        'nodes': {'first': 'passed', 'second': 'skipped'}, 'budget_warnings': []}
    assert len(calls) == 2


def test_manifest_transport_refusal_keeps_manifest_phase(tmp_path, monkeypatch, capsys):
    upload = tmp_path / 'upload'
    sentinel = 'private-manifest-transport'
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps({'manifest_uri': 'bytestream://private-manifest'}))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', sentinel)
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)

    def unavailable(request, **kwargs):
        raise urllib.error.URLError(ConnectionResetError(errno.ECONNRESET, sentinel)) from None

    monkeypatch.setattr(urllib.request, 'urlopen', unavailable)
    assert gate.main(['shard']) == 75
    captured = capsys.readouterr()
    assert captured.err == 'shard refused at manifest; category=network-reset; upload refused\n'
    assert sentinel not in captured.out + captured.err
    assert list(upload.iterdir()) == []


@pytest.fixture(scope='module')
def inventory_payloads():
    payloads = []
    for index in range(1, 749):
        raw = inventory_zip({'nodes': {f'node-{index}': 'passed'}})
        uri = ('bytestream://remote.buildbuddy.io/instance/blobs/'
               + hashlib.sha256(raw).hexdigest() + '/' + str(len(raw)))
        payloads.append((uri, raw))
    return tuple(payloads)


@pytest.fixture
def inventory_transport(monkeypatch, inventory_payloads):
    """Exercise real HTTP framing, connection reuse and DNS lookup boundaries."""
    import http.client
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace
    import threading

    payloads = dict(inventory_payloads)
    state = SimpleNamespace(payloads=payloads, requests=[], connections=0, dns=0,
                            failures=0, error=None, corrupt=False, elapsed=0., sleeps=[])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        wbufsize = 64 * 1024

        def do_POST(self):
            assert self.path == '/api/v1/GetFile'
            assert self.headers['x-buildbuddy-api-key'] == 'private-transport-sentinel'
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state.requests.append(request['uri'])
            raw = payloads[request['uri']]
            if state.corrupt:
                raw = b'x' * len(raw)
            self.send_response(200)
            self.send_header('Content-Length', str(len(raw)))
            # A server-initiated close forces a real reconnect at source 743.
            if len(state.requests) == 742:
                self.send_header('Connection', 'close')
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    server.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    original_dns = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if (host, port) == server.server_address:
            state.dns += 1
            if len(state.requests) == 742 and state.failures:
                state.failures -= 1
                if state.error == 'deadline':
                    state.elapsed = 120.
                elif state.error == 'short-budget':
                    state.elapsed = 119.95
                if state.error == 'reset':
                    raise ConnectionResetError(errno.ECONNRESET, 'private-transport-sentinel')
                code = (socket.EAI_NONAME if state.error == 'permanent' else
                        -987654 if state.error == 'unknown-eai' else socket.EAI_AGAIN)
                raise socket.gaierror(code, 'private-transport-sentinel')
        return original_dns(host, port, *args, **kwargs)

    class Connection(http.client.HTTPConnection):
        def __init__(self, host, timeout=120, **_):
            assert host == 'app.buildbuddy.io'
            assert 0 < timeout <= 120
            state.connections += 1
            super().__init__(*server.server_address, timeout=timeout)

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.elapsed = 120. if state.error == 'oversleep' else state.elapsed + seconds

    monkeypatch.setattr(socket, 'getaddrinfo', resolve)
    monkeypatch.setattr(http.client, 'HTTPSConnection', Connection)
    monkeypatch.setattr(gate, 'time', SimpleNamespace(
        monotonic=lambda: state.elapsed, sleep=sleep), raising=False)
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'private-transport-sentinel')
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_inventory_reuses_one_connection_until_server_closes_it(inventory_transport, tmp_path):
    from types import SimpleNamespace
    state = inventory_transport
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40,
                'branch': 'probe', 'architecture': 'amd64', 'index': 0,
                'targets': [LABEL], 'tests': [LABEL], 'require_execution': False}

    def native(command, **_):
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events(result(remote=True), summary(),
                               *(output_event(uri) for uri in list(state.payloads)[:741])))
        return SimpleNamespace(returncode=0)

    found = gate.execute_shard(manifest, root=tmp_path, runner=native)
    assert len(found['nodes']) == 741
    assert len(state.requests) == 741
    assert state.connections == state.dns == 1


@pytest.mark.parametrize('fault,failures,passes,attempts,eai', [
    ('again', 1, True, 2, 'EAI_AGAIN'),
    ('again', 2, True, 3, 'EAI_AGAIN'),
    ('again', 3, False, 3, 'EAI_AGAIN'),
    ('permanent', 3, False, 3, 'EAI_NONAME'),
    ('unknown-eai', 3, False, 3, 'EAI_UNKNOWN'),
    ('deadline', 1, False, 1, 'EAI_AGAIN'),
    ('short-budget', 1, False, 1, 'EAI_AGAIN'),
    ('oversleep', 1, False, 1, 'EAI_AGAIN'),
    ('reset', 1, False, 1, None),
])
def test_inventory_late_dns_recovery_and_refusal_at_real_transport_boundary(
        inventory_transport, tmp_path, monkeypatch, capsys, fault, failures, passes, attempts, eai):
    from types import SimpleNamespace
    state = inventory_transport
    state.failures, state.error = failures, fault
    upload = tmp_path / 'upload'
    manifest = {'mode': 'pr', 'base': 'b' * 40, 'head': 'a' * 40,
                'branch': 'probe', 'architecture': 'amd64', 'index': 0,
                'targets': [LABEL], 'tests': [LABEL], 'require_execution': False}
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('PQ_BAZEL_SHARD', json.dumps({
        'manifest_sha256': 'd' * 64, 'partition_sha256': 'e' * 64}))
    monkeypatch.setattr(gate.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(gate.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(gate, 'load_shard_manifest', lambda reference, fetch: manifest)
    calls = []

    def native(command, **_):
        calls.append(command)
        path = Path(next(word.split('=', 1)[1] for word in command
                         if word.startswith('--build_event_json_file=')))
        path.write_text(events(result(remote=True), summary(),
                               *(output_event(uri) for uri in state.payloads)))
        return SimpleNamespace(returncode=0)

    execute = gate.execute_shard
    monkeypatch.setattr(gate, 'execute_shard', lambda document: execute(
        document, root=tmp_path, runner=native))
    assert gate.main(['shard']) == (0 if passes else 75)
    captured = capsys.readouterr()
    assert 'private-transport-sentinel' not in captured.out + captured.err
    assert 'bytestream://' not in captured.out + captured.err
    assert 'app.buildbuddy.io' not in captured.out + captured.err
    assert len(calls) == 1
    assert state.dns == 1 + attempts
    assert len(state.sleeps) == (1 if fault == 'oversleep' else attempts - 1 if eai else 0)
    assert state.elapsed <= 120
    if passes:
        receipt = json.loads((upload / 'gate-result.json').read_text())
        assert receipt['verdict'] == 'pass'
        assert len(receipt['nodes']) == 748
        assert len(state.requests) == len(set(state.requests)) == 748
        assert [p.name for p in upload.iterdir()] == ['gate-result.json']
        assert captured.err == ''
    else:
        assert list(upload.iterdir()) == []
        assert len(state.requests) == 742
        category = 'network-dns' if eai else 'network-reset'
        detail = f'; eai={eai}; attempts={attempts}' if eai else ''
        assert captured.err == (
            f'shard refused at inventory-remote-fetch; category={category}{detail}; upload refused\n'
            'inventory sources: local=0 remote=748; failed at index 743 of 748\n')


def test_inventory_transport_checks_digest_before_accepting_bytes(inventory_transport):
    state = inventory_transport
    state.corrupt = True
    with gate.InventoryFetcher() as fetch:
        with pytest.raises(gate.ShardEvidenceError) as failure:
            gate.inventory_evidence(events(output_event(next(iter(state.payloads)))), fetch)
    assert failure.value.category == 'invalid-evidence'
    assert state.dns == len(state.requests) == 1
    assert state.sleeps == []


@pytest.mark.parametrize('uri', [
    'bytestream://remote.buildbuddy.io/not-content-addressed',
    'bytestream://remote.buildbuddy.io/blobs/' + 'a' * 64 + '/1?private=value',
    'https://private-host/blobs/' + 'a' * 64 + '/1',
])
def test_inventory_transport_refuses_nonimmutable_sources_before_network(inventory_transport, uri):
    with gate.InventoryFetcher() as fetch:
        with pytest.raises(gate.GateError):
            fetch(uri)
    assert inventory_transport.dns == 0
    assert inventory_transport.requests == []
