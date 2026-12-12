"""The cutover Remote Bazel controller fails closed on its own run evidence."""
from __future__ import annotations

from argparse import Namespace
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pq_remote_gate', ROOT / 'tools/ci/remote_gate.py')
remote = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(remote)
HEAD = 'a' * 40
BASE = 'b' * 40


def refs_event(body=None, head=HEAD, base=BASE):
    return {'pull_request': {'base': {'sha': base},
                             'head': {'sha': head, 'ref': 'mergify/merge-queue/test'},
                             'merge_commit_sha': 'c' * 40, 'body': body}}


def test_canary_uses_event_base_and_checked_out_pr_head():
    event = refs_event(f'```yaml\nchecking_base_sha: {"d" * 40}\n```')
    assert remote.resolve_git_refs(event, 'pr') == (BASE, HEAD)


@pytest.mark.parametrize('field,value', [
    ('base', None), ('base', BASE.upper()), ('base', BASE[:-1]),
    ('head', HEAD + '0'), ('head', HEAD + '\n'), ('head', 1),
])
def test_pr_refs_require_full_lowercase_shas(field, value):
    event = refs_event(**{field: value})
    with pytest.raises(remote.RemoteError):
        remote.resolve_git_refs(event, 'pr')
    if field == 'head':
        with pytest.raises(remote.RemoteError):
            remote.resolve_git_refs(event, 'batch')


def test_batch_fetches_note_for_event_head_then_uses_body_if_remote_note_disappears(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                                        '-c', 'commit.gpgsign=false', *args], text=True).strip()

    monkeypatch.chdir(tmp_path)
    git('init', '-q')
    git('commit', '--allow-empty', '-qm', 'batch head')
    head = git('rev-parse', 'HEAD')
    event = refs_event(f'Batch\r\n```yaml\r\n---\r\nchecking_base_sha: "{BASE}"\r\n...\r\n```\r\n',
                       head=head, base='e' * 40)
    ref = 'refs/notes/mergify/' + event['pull_request']['head']['ref']
    git('notes', '--ref=' + ref, 'add', '-m', f"checking_base_sha: '{'d' * 40}'", head)
    git('clone', '-q', '--no-local', '.', 'checkout')
    monkeypatch.chdir(tmp_path / 'checkout')
    assert remote.resolve_git_refs(event, 'batch') == ('d' * 40, head)
    git('-C', '..', 'notes', '--ref=' + ref, 'add', '-f', '-m', 'checking_base_sha: invalid', head)
    with pytest.raises(remote.RemoteError, match='checking_base_sha'):
        remote.resolve_git_refs(event, 'batch')
    git('-C', '..', 'update-ref', '-d', ref)
    assert remote.resolve_git_refs(event, 'batch') == (BASE, head)


@pytest.mark.parametrize('body', [
    None, f'checking_base_sha: {BASE}', f'```text\nchecking_base_sha: {BASE}\n```',
    f'```yaml\nchecking_base_sha: {BASE}', f'```yaml\nnested:\n  checking_base_sha: {BASE}\n```',
    f'```yaml\nchecking_base_sha: {BASE.upper()}\n```', f'```yaml\nchecking_base_sha:{BASE}\n```',
    f'```yaml\nchecking_base_sha: "{BASE}\n```',
    f'```yaml\nchecking_base_sha: {BASE}\nchecking_base_sha: {HEAD}\n```',
])
def test_batch_refuses_invalid_metadata_even_with_a_valid_pr_base(body, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(remote.RemoteError, match='checking_base_sha'):
        remote.resolve_git_refs(refs_event(body), 'batch')


def test_batch_rejects_invalid_note_ref_before_using_body():
    event = refs_event(f'```yaml\nchecking_base_sha: {BASE}\n```')
    event['pull_request']['head']['ref'] += ':refs/heads/other'
    with pytest.raises(remote.RemoteError, match='ref'):
        remote.resolve_git_refs(event, 'batch')


def test_git_refs_cli_appends_outputs_only_after_validation(tmp_path, monkeypatch):
    output, event = tmp_path / 'outputs', tmp_path / 'event.json'
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    output.write_text('prior=value\n')
    command = [sys.executable, '-I', '-S', str(SPEC.origin), 'git-refs', '--event', str(event),
               '--base-mode', 'pr']
    event.write_text(json.dumps(refs_event()))
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f'base={BASE}\nhead={HEAD}\n'
    expected = 'prior=value\n' + result.stdout
    assert output.read_text() == expected
    for payload in ('{', '{}', json.dumps(refs_event(head=HEAD + '\nunwanted=true'))):
        event.write_text(payload)
        result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
        assert result.returncode != 0 and result.stdout == '' and 'unwanted' not in result.stderr
        assert output.read_text() == expected
    monkeypatch.delenv('GITHUB_OUTPUT')
    command[-1] = 'batch'
    event.write_text(json.dumps(refs_event(f'```yaml\nchecking_base_sha: {BASE}\n```', base='c' * 40)))
    assert subprocess.check_output(command, cwd=tmp_path, text=True) == f'base={BASE}\nhead={HEAD}\n'


def arguments(mode='pr'):
    return Namespace(mode=mode, base=BASE, head=HEAD, branch='bbrun/cutover',
                     repo='https://github.com/RobTand/prismaquant', timeout=90)


@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_runner_keeps_its_cloud_placement_and_four_cpu_size(mode, monkeypatch):
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'remote-controller-sentinel')
    request = remote.run_request(arguments(mode))
    assert request['commit_sha'] == HEAD
    assert request['platform_properties'] == {
        'EstimatedCPU': '4', 'EstimatedMemory': '8GB', 'EstimatedFreeDiskBytes': '50GB',
        'container-image': remote.IMAGE, 'workload-isolation-type': 'firecracker',
        'recycle-runner': 'true'}
    assert 'remote-controller-sentinel' not in json.dumps(request)
    assert request['steps'][0]['run'].startswith(
        'python3 tools/ci/bazel_selection.py plan --mode ' + mode)
    assert request['wait_until'] == 'STARTED'
    assert request.get('env', {}).get('PYTHONDONTWRITEBYTECODE') == '1'


def test_empty_refs_cannot_start_a_remote_gate():
    args = arguments()
    args.base = ''
    with pytest.raises(remote.RemoteError, match='base'):
        remote.run_request(args)


@pytest.mark.parametrize('success,code', [(True, 0), (False, 3), (False, 36)])
def test_terminal_run_is_not_retried_and_completion_does_not_require_success(success, code):
    record = {'invocationId': 'own-run', 'invocationStatus': 'COMPLETE_INVOCATION_STATUS',
              'success': success, 'bazelExitCode': code}
    class Client:
        def call(self, method, body):
            assert method == 'GetInvocation' and body['selector']['invocation_id'] == 'own-run'
            return {'invocation': [record]}
    assert remote.await_invocation(Client(), 'own-run', 100, clock=lambda: 1) == record


def test_a_submission_acknowledgement_is_not_a_pass():
    class Client:
        def call(self, method, body):
            return {'invocation': []}
    with pytest.raises(remote.RemoteError, match='finish'):
        remote.await_invocation(Client(), 'ack-only', 0, clock=lambda: 1)


@pytest.mark.parametrize('identity', ['own-run', 'foreign-run'])
def test_public_api_nested_invocation_id_must_match(identity):
    record = {'id': {'invocationId': identity}, 'invocationStatus': 'COMPLETE_INVOCATION_STATUS',
              'success': True, 'bazelExitCode': 0}
    class Client:
        def call(self, method, body):
            return {'invocation': [record]}
    if identity == 'own-run':
        assert remote.await_invocation(Client(), 'own-run', 100, clock=lambda: 1) == record
    else:
        with pytest.raises(remote.RemoteError, match='wrong invocation'):
            remote.await_invocation(Client(), 'own-run', 100, clock=lambda: 1)


@pytest.mark.parametrize('raw', [None, b'not JSON', b'{}',
    json.dumps({'schema': 'prismaquant.bazel-gate.v1', 'head': BASE, 'verdict': 'pass'}).encode()])
def test_missing_or_wrong_head_results_fail(raw):
    with pytest.raises(remote.RemoteError):
        remote.parse_result(raw, HEAD)


def test_budget_warnings_survive_a_passing_result():
    result = {'schema': 'prismaquant.bazel-gate.v1', 'head': HEAD, 'mode': 'pr',
              'verdict': 'pass', 'budget_warnings': [
                  {'nodeid': 'tests/test_one.py::test_one', 'seconds': 2, 'budget_seconds': 1}]}
    assert remote.parse_result(json.dumps(result).encode(), HEAD) == result


def shard_result(index=0):
    return {'schema': remote.SCHEMA, 'head': HEAD, 'base': BASE, 'mode': 'pr', 'verdict': 'pass',
            'architecture': 'amd64', 'index': index, 'targets': [f'//tests:test_{index}'],
            'manifest_sha256': 'c' * 64,
            'partition_sha256': hashlib.sha256(f'//tests:test_{index}\n'.encode()).hexdigest(),
            'budget_warnings': [],
            'run': {'statuses': {f'//tests:test_{index}': 'PASSED'}, 'returncode': 0,
                    'invocation': f'child-{index}',
                    'executed_by_label': {f'//tests:test_{index}': 1}}}


def execution(invocation, **row):
    return {'execution': [{'executionId': 'run', 'actionMnemonic': 'RemoteBazelRun', 'stage': 'COMPLETED',
                           'invocationId': invocation, **row}]}


def cancelled(body):
    return execution(body['execution_lookup']['invocation_id'], status={'code': 1})


def verified_shard(index):
    return {**shard_result(index), 'runner_invocation': f'parent-{index}',
            'invocation_status': 'COMPLETE_INVOCATION_STATUS'}


class ShardClient:
    def __init__(self, *, status='COMPLETE_INVOCATION_STATUS', missing=False, wrong_head=False):
        self.calls = []
        self.environments = []
        self.status, self.missing, self.wrong_head = status, missing, wrong_head

    def call(self, method, body, **kwargs):
        self.calls.append(method)
        index = self.calls.count('Run') - 1
        if method == 'Run':
            self.environments.append(body['env'])
            return {'invocation_id': f'parent-{index}'}
        if method == 'GetInvocation':
            assert body['selector']['invocation_id'] == f'parent-{index}'
            return {'invocation': [{'invocationId': f'parent-{index}',
                'invocationStatus': self.status, 'success': True, 'bazelExitCode': 0,
                'artifacts': [] if self.missing else [
                    {'name': remote.RESULT, 'uri': f'bytestream://own-result-{index}'}]}]}
        if method == 'GetFile':
            assert body['uri'] == f'bytestream://own-result-{index}'
            row = shard_result(index)
            if self.wrong_head:
                row['head'] = BASE
            return json.dumps(row).encode()
        if method == 'CancelExecutions':
            return {}
        if method == 'GetExecution':
            return cancelled(body)
        raise AssertionError(method)


def shard_requests():
    return [remote.shard_request(arguments(), 'amd64', index,
                                 'bytestream://remote.buildbuddy.io/own-selection-manifest',
                                 'c' * 64, shard_result(index)['partition_sha256'])
            for index in range(2)]


def test_full_runs_use_serial_subhour_requests_and_own_result_artifacts():
    client = ShardClient()
    requests = shard_requests()
    assert all(request['timeout'] == '55m' for request in requests)
    assert all(request['platform_properties'] == remote.run_request(arguments())[
        'platform_properties'] for request in requests)
    assert all('//tests:test_' not in json.dumps(request) for request in requests)
    assert all(len(json.dumps(request)) < 2000 for request in requests)
    found = remote.submit_shards(client, requests, HEAD, clock=lambda: 1)
    assert found == [verified_shard(0), verified_shard(1)]
    assert client.calls == ['Run', 'GetInvocation', 'GetFile'] * 2
    assert [env.get('PYTHONDONTWRITEBYTECODE') for env in client.environments] == ['1', '1']


@pytest.mark.parametrize('fault', ['missing', 'disconnected', 'wrong_head'])
def test_incomplete_shard_stops_without_submitting_another_or_retrying(fault):
    client = ShardClient(missing=fault == 'missing', wrong_head=fault == 'wrong_head',
        status='DISCONNECTED_INVOCATION_STATUS' if fault == 'disconnected'
               else 'COMPLETE_INVOCATION_STATUS')
    with pytest.raises(remote.RemoteError):
        remote.submit_shards(client, shard_requests(), HEAD, clock=lambda: 1)
    assert client.calls.count('Run') == 1


@pytest.mark.parametrize('field,value', [('index', 1), ('architecture', 'arm64'),
                                        ('targets', ['//tests:foreign']), ('base', 'd' * 40)])
def test_shard_result_must_match_the_exact_requested_partition(field, value):
    class WrongPartition(ShardClient):
        def call(self, method, body, **kwargs):
            result = super().call(method, body, **kwargs)
            if method == 'GetFile':
                row = json.loads(result)
                row[field] = value
                return json.dumps(row).encode()
            return result
    client = WrongPartition()
    with pytest.raises(remote.RemoteError, match='partition|base'):
        remote.submit_shards(client, shard_requests(), HEAD, clock=lambda: 1)
    assert client.calls.count('Run') == 1


class BoundedFallbackClient:
    """Own admitted IDs remain active until their own terminal evidence is read or they are cancelled."""
    def __init__(self, fail_first=False, maximum=2, running=(), red=()):
        self.active = set()
        self.events = []
        self.fail_first = fail_first
        self.maximum = maximum
        self.running, self.red = set(running), set(red)

    def call(self, method, body, **kwargs):
        if method == 'Run':
            shard = json.loads(body['env']['PQ_BAZEL_SHARD'])
            index, self.mode = shard['index'], shard['mode']
            self.active.add(index)
            self.events.append(('submit', index))
            assert len(self.active) <= self.maximum, 'too many admitted fallback shards'
            return {'invocation_id': f'parent-{index}'}
        if method == 'GetInvocation' and body.get('include_child_invocations'):
            identity = body['selector']['invocation_id']
            return {'invocation': [{'invocationId': identity, 'childInvocations': [
                {'invocationId': identity.replace('parent-', 'child-')}]}]}
        if method == 'GetInvocation':
            index = int(body['selector']['invocation_id'].removeprefix('parent-'))
            if index in self.running:
                self.running.discard(index)
                self.events.append(('running', index))
                return {'invocation': [{'invocationId': f'parent-{index}',
                                        'invocationStatus': 'PARTIAL_INVOCATION_STATUS'}]}
            self.events.append(('terminal', index))
            return {'invocation': [{'invocationId': f'parent-{index}',
                'invocationStatus': ('DISCONNECTED_INVOCATION_STATUS'
                    if self.fail_first and index == 0 else 'COMPLETE_INVOCATION_STATUS'),
                'success': True, 'bazelExitCode': 0,
                'artifacts': [{'name': remote.RESULT, 'uri': f'bytestream://result-{index}'}]}]}
        if method == 'GetFile':
            index = int(body['uri'].removeprefix('bytestream://result-'))
            self.active.remove(index)
            self.events.append(('evidence', index))
            row = {**shard_result(index), 'mode': self.mode}
            if index in self.red:
                row['verdict'] = 'fail'
                row['run']['statuses'][f'//tests:test_{index}'] = 'FAILED'
            return json.dumps(row).encode()
        if method == 'CancelExecutions' and body['invocation_id'].startswith('child-'):
            self.events.append(('cancel-child', int(body['invocation_id'].removeprefix('child-'))))
            return {}
        if method == 'CancelExecutions':
            index = int(body['invocation_id'].removeprefix('parent-'))
            self.active.remove(index)
            self.events.append(('cancel', index))
            return {}
        if method == 'GetExecution':
            return cancelled(body)
        raise AssertionError(method)


def fallback_requests(count=3, *, mode='pr', selection='fallback'):
    return [remote.shard_request(arguments(mode), 'amd64', index,
        'bytestream://remote.buildbuddy.io/own-selection-manifest', 'c' * 64,
        shard_result(index)['partition_sha256'], selection=selection) for index in range(count)]


class PollClient(BoundedFallbackClient):
    def __init__(self, *scripts, executions=()):
        super().__init__()
        self.scripts = [iter(script) for script in scripts]
        self.executions, self.polls, self.timeouts = list(executions), [], []

    def call(self, method, body, **kwargs):
        if method == 'GetExecution':
            self.timeouts.append(kwargs['timeout'])
            reply = self.executions.pop(0) if self.executions else {}
            if reply == 'error':
                raise remote.RemoteError('BuildBuddy GetExecution request failed')
            return reply
        if method == 'GetInvocation' and body.get('include_artifacts'):
            invocation = body['selector']['invocation_id']
            self.polls.append(invocation)
            reply = next(self.scripts[int(invocation.removeprefix('parent-'))])
            if reply == 'error':
                raise remote.RemoteError('BuildBuddy GetInvocation request failed')
            if reply != 'complete':
                return reply
        return super().call(method, body, **kwargs)


PARTIAL = {'invocation': [{'invocationId': 'parent-0', 'invocationStatus': 'PARTIAL_INVOCATION_STATUS'}]}
LOST = {'invocation': [{'invocationId': 'parent-0', 'invocationStatus': 'DISCONNECTED_INVOCATION_STATUS'}]}
CANCELLED = execution('parent-0', status={'code': 1})
RECOVERY = ['error'] * 3 + [PARTIAL] + ['error'] * 3 + ['complete']


def test_plan_poll_recovers_after_each_clean_reply_within_deadline():
    client, sleeps = PollClient(RECOVERY), []
    record = remote.await_invocation(client, 'parent-0', 20, interval=3,
                                     clock=lambda: sum(sleeps), sleep=sleeps.append)
    assert (record['invocationId'], record['invocationStatus']) == ('parent-0', 'COMPLETE_INVOCATION_STATUS')
    assert sleeps == [3] * 6 + [2]


@pytest.mark.parametrize('deadline, waits', [(100, [15] * 3), (0, [])])
def test_plan_poll_refuses_consecutive_request_failures(deadline, waits):
    client, sleeps = PollClient(['error'] * 4), []
    with pytest.raises(remote.RemoteError, match='GetInvocation request failed'):
        remote.await_invocation(client, 'parent-0', deadline, clock=lambda: sum(sleeps), sleep=sleeps.append)
    assert sleeps == waits
    assert client.polls == ['parent-0'] * (1 + len(waits))


@pytest.mark.parametrize('script, executions, deadline, waits, failure', [
    ([LOST, LOST, 'complete'], [], 3600, [2, 2], None),
    ([LOST, PARTIAL, 'complete'], [], 3600, [2, 15], None),
    ([LOST, 'complete'], [execution('parent-0')], 3600, [2], None),  # no status key proves nothing
    ([LOST], [CANCELLED], 3600, [], 'disconnected: invocation cancelled$'),
    ([LOST], [execution('parent-0', status={'code': 14})], 3600, [], 'disconnected: RPC status 14$'),
    ([LOST], [execution('parent-0', exitCode=3)], 3600, [], 'disconnected: exit code 3$'),
    ([LOST] * 5, [], 3600, [2] * 5, 'parent-0 disconnected$'),
    ([LOST, PARTIAL, LOST], [], 3600, [2, 15], 'parent-0 disconnected$'),  # the first window is reused
    ([LOST] * 3, [], 5, [2, 2, 1], 'parent-0 disconnected$'),
    ([LOST] + ['error'] * 4, ['error'] * 5, 3600, [2] * 5, 'parent-0 disconnected$'),
    ([LOST] * 5, [execution('other', status={'code': 1}), {'execution': CANCELLED['execution'] * 2},
                  execution('parent-0', status={'code': 1}, stage='EXECUTING'),
                  {**CANCELLED, 'nextPageToken': 'more'}, execution('parent-0', status={'code': True})],
     3600, [2] * 5, 'parent-0 disconnected$'),
    ([LOST, {'invocation': [{'invocationId': 'other'}]}], [], 3600, [2], 'wrong invocation ID'),
])
def test_a_disconnect_reconciles_within_one_bounded_window(script, executions, deadline, waits, failure):
    client, sleeps = PollClient(script, executions=executions), []
    def wait():
        return remote.await_invocation(client, 'parent-0', deadline, clock=lambda: sum(sleeps), sleep=sleeps.append)
    if failure:
        with pytest.raises(remote.RemoteError, match=failure):
            wait()
    else:
        assert wait()['invocationStatus'] == 'COMPLETE_INVOCATION_STATUS'
    assert sleeps == waits
    assert all(0 < timeout <= remote.RECONCILE_INTERVAL for timeout in client.timeouts)


@pytest.mark.parametrize('recovers', [True, False])
def test_each_shard_reconciles_its_own_disconnect_without_resubmitting(recovers):
    lost = {'invocation': [{'invocationId': 'parent-1', 'invocationStatus': 'DISCONNECTED_INVOCATION_STATUS'}]}
    client, sleeps = PollClient([{'invocation': []}] * (3 if recovers else 6) + ['complete'],
                                [lost, lost, 'complete'] if recovers else [lost] * 5), []
    def run():
        return remote.submit_shards(client, fallback_requests(2), HEAD, concurrency=2,
                                    clock=lambda: sum(sleeps), sleep=sleeps.append)
    if recovers:
        assert run() == [verified_shard(1), verified_shard(0)]
        assert sleeps == [2, 2, 3]
    else:
        with pytest.raises(remote.RemoteError, match='parent-1 disconnected$'):
            run()
        assert sleeps == [2] * 5 and client.polls.count('parent-0') == 6
    assert [event for event in client.events if event[0] == 'submit'] == [('submit', 0), ('submit', 1)]


def test_shard_poll_recovers_independently_while_sibling_finishes():
    client, sleeps = PollClient(RECOVERY, ['error'] * 3 + ['complete']), []
    records = remote.submit_shards(client, fallback_requests(2), HEAD, concurrency=2,
                                   clock=lambda: sum(sleeps), sleep=sleeps.append)
    assert records == [verified_shard(1), verified_shard(0)]
    assert client.events == [('submit', 0), ('submit', 1), ('terminal', 1), ('evidence', 1),
                             ('terminal', 0), ('evidence', 0)]
    assert sleeps == [3] * 7


def test_shard_poll_exhaustion_cancels_pending_runs_even_if_sibling_answers():
    client, sleeps = PollClient(['error'] * 4, [{'invocation': []}] * 3), []
    with pytest.raises(remote.RemoteError, match='GetInvocation request failed'):
        remote.submit_shards(client, fallback_requests(), HEAD, concurrency=2,
                             clock=lambda: sum(sleeps), sleep=sleeps.append)
    assert client.polls == ['parent-0', 'parent-1'] * 3 + ['parent-0']
    assert sleeps == [3] * 3
    assert client.events == [('submit', 0), ('submit', 1), ('cancel-child', 0), ('cancel', 0),
                             ('cancel-child', 1), ('cancel', 1)]


def test_shard_poll_wait_stops_at_its_deadline():
    client, sleeps = PollClient(['error'] * 2), []
    def clock():
        return 3479 + sum(sleeps) if client.polls else 0
    with pytest.raises(remote.RemoteError, match='GetInvocation request failed'):
        remote.submit_shards(client, fallback_requests(1), HEAD, clock=clock, sleep=sleeps.append)
    assert sleeps == [1]
    assert client.polls == ['parent-0'] * 2


@pytest.mark.parametrize('shard', [False, True], ids=['plan', 'shard'])
@pytest.mark.parametrize('reply, message', [
    ({'invocation': [{'invocationId': 'other'}]}, 'wrong invocation ID'),
    ({'invocation': [{}, {}]}, 'ambiguous'),
    (PARTIAL, 'deadline'),
])
def test_poll_refuses_invalid_or_expired_evidence_immediately(shard, reply, message):
    client, sleeps = PollClient([reply]), []
    def clock():
        return 58 * 60 if client.polls and message == 'deadline' else 0
    with pytest.raises(remote.RemoteError, match=message):
        if shard:
            remote.submit_shards(client, fallback_requests(1), HEAD, clock=clock, sleep=sleeps.append)
        else:
            remote.await_invocation(client, 'parent-0', 58 * 60, clock=clock, sleep=sleeps.append)
    assert client.polls == ['parent-0']
    assert sleeps == []


def test_fallback_may_admit_two_shards_and_checks_both_before_the_next_batch():
    client = BoundedFallbackClient()
    found = remote.submit_shards(client, fallback_requests(), HEAD,
                                 concurrency=2, clock=lambda: 1)
    assert found == [verified_shard(0), verified_shard(1), verified_shard(2)]
    assert client.events == [('submit', 0), ('submit', 1), ('terminal', 0),
        ('evidence', 0), ('terminal', 1), ('evidence', 1),
        ('submit', 2), ('terminal', 2), ('evidence', 2)]
    assert not client.active


def test_fallback_admits_six_shards_before_waiting_and_keeps_the_timeout_cap():
    client = BoundedFallbackClient(maximum=6)
    requests = fallback_requests(count=7)
    assert all(request['timeout'] == '55m' for request in requests)
    records = remote.submit_shards(client, requests, HEAD, concurrency=6, clock=lambda: 1)
    assert client.events[:6] == [('submit', index) for index in range(6)]
    assert client.events[6:18] == [event for index in range(6)
                                  for event in [('terminal', index), ('evidence', index)]]
    assert client.events[18:] == [('submit', 6), ('terminal', 6), ('evidence', 6)]
    assert records == [verified_shard(index) for index in range(7)]


@pytest.mark.parametrize('concurrency,mode,selection', [
    (0, 'pr', 'fallback'), (7, 'pr', 'fallback'), (7, 'pr', 'impacted'),
    (2, 'main', 'fallback'), (6, 'main', 'fallback'),
])
def test_concurrency_above_one_is_bounded_and_exclusive_to_pr_gates(
        concurrency, mode, selection):
    client = BoundedFallbackClient()
    with pytest.raises(remote.RemoteError, match='concurrency|fallback'):
        remote.submit_shards(client, fallback_requests(mode=mode, selection=selection),
                             HEAD, concurrency=concurrency, clock=lambda: 1)
    assert client.events == []


def test_second_acknowledgement_write_failure_cancels_both_families(monkeypatch):
    client = BoundedFallbackClient()

    def record(invocation):
        if invocation == 'parent-1':
            raise OSError('receipt full')

    monkeypatch.setattr(remote, 'record_run', record)
    with pytest.raises(OSError, match='receipt full'):
        remote.submit_shards(client, fallback_requests(), HEAD, concurrency=2)
    assert client.events == [('submit', 0), ('submit', 1), ('cancel-child', 0), ('cancel', 0),
                             ('cancel-child', 1), ('cancel', 1)]
    assert not client.active


def test_fallback_parallel_failure_cancels_every_admitted_shard_and_stops():
    client = BoundedFallbackClient(fail_first=True)
    with pytest.raises(remote.RemoteError):
        remote.submit_shards(client, fallback_requests(), HEAD,
                             concurrency=2, clock=lambda: 1)
    # A disconnected runner gives no record, but its remote actions can still hold executor slots.
    assert client.events == [('submit', 0), ('submit', 1), ('terminal', 0), ('cancel-child', 0),
                             ('cancel', 0), ('cancel-child', 1), ('cancel', 1)]


def test_first_red_pr_shard_ends_the_gate_and_cancels_running_siblings(tmp_path, monkeypatch):
    monkeypatch.setenv('REMOTE_SHARDS', str(tmp_path / 'remote-shards.txt'))
    client = BoundedFallbackClient(maximum=6, running={0, 2}, red={1})
    records = remote.submit_shards(client, fallback_requests(count=7), HEAD, concurrency=6,
                                   clock=lambda: 1, sleep=lambda seconds: None)
    assert [record['index'] for record in records] == [1]
    # The Bazel child goes first: its remote actions outlive a killed runner.
    assert client.events[6:] == [('running', 0), ('terminal', 1), ('evidence', 1)] + [
        event for index in (0, 2, 3, 4, 5) for event in [('cancel-child', index), ('cancel', index)]]
    assert not client.active
    # A cancelled workflow's cancelled() step reads the admitted shards from this record.
    assert (tmp_path / 'remote-shards.txt').read_text().split() == [f'parent-{index}' for index in range(6)]


def test_shards_are_read_as_they_end_and_an_interrupt_cancels_the_rest():
    client = BoundedFallbackClient(running={0})
    def interrupt(seconds):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        remote.submit_shards(client, fallback_requests(count=2), HEAD, concurrency=2,
                             clock=lambda: 1, sleep=interrupt)
    assert client.events == [('submit', 0), ('submit', 1), ('running', 0), ('terminal', 1),
                             ('evidence', 1), ('cancel-child', 0), ('cancel', 0)]


def test_cancel_uses_the_buildbuddy_rpc_service_and_a_failure_never_hides_the_verdict(
        monkeypatch, capsys):
    from tools.ci import bazel_artifacts
    urls = []
    def urlopen(request, timeout):
        urls.append(request.full_url)
        raise bazel_artifacts.urllib.error.URLError('offline')
    monkeypatch.setattr(bazel_artifacts.urllib.request, 'urlopen', urlopen)
    client = bazel_artifacts.BuildBuddy('cancel-sentinel')
    with pytest.raises(remote.RemoteError):
        client.call('CancelExecutions', {'invocation_id': 'parent-0'})
    with pytest.raises(remote.RemoteError):
        client.call('GetExecution', {'execution_lookup': {'invocation_id': 'parent-0'}})
    remote.cancel_runs(client, ['parent-0'])
    assert urls[:2] == ['https://app.buildbuddy.io/rpc/BuildBuddyService/' + method
                        for method in ('CancelExecutions', 'GetExecution')]
    assert urls[2] == bazel_artifacts.API + 'GetInvocation'
    assert capsys.readouterr().out == 'Remote Bazel run not cancelled: parent-0\n'


def test_a_red_record_shard_keeps_the_record_going():
    client = BoundedFallbackClient(red={0})
    records = remote.submit_shards(client, fallback_requests(count=2, mode='main'), HEAD,
                                   clock=lambda: 1)
    assert [record['verdict'] for record in records] == ['fail', 'pass']
    assert ('cancel', 1) not in client.events


def test_fallback_remains_serial_unless_the_controller_explicitly_selects_two():
    client = BoundedFallbackClient()
    remote.submit_shards(client, fallback_requests(count=2), HEAD, clock=lambda: 1)
    assert client.events == [('submit', 0), ('terminal', 0), ('evidence', 0),
                             ('submit', 1), ('terminal', 1), ('evidence', 1)]


def test_shard_enters_the_gate_before_its_python314_bootstrap():
    request = remote.shard_request(arguments(), 'amd64', 0,
        'bytestream://remote.buildbuddy.io/manifest', 'c' * 64, 'd' * 64)
    assert request['steps'] == [{'run': 'python3 tools/ci/bazel_gate.py shard'}]
    assert request['wait_until'] == 'QUEUED'  # a Run does not wait for its runner to start
    assert request['env'].get('PYTHONDONTWRITEBYTECODE') == '1'


def test_verified_shard_records_feed_the_exact_union_aggregator():
    from tools.ci.bazel_gate import aggregate_shards

    records = remote.submit_shards(ShardClient(), shard_requests(), HEAD, clock=lambda: 1)
    labels = [f'//tests:test_{index}' for index in range(2)]
    assert [record['invocation_status'] for record in records] == [
        'COMPLETE_INVOCATION_STATUS', 'COMPLETE_INVOCATION_STATUS']
    assert [record['runner_invocation'] for record in records] == ['parent-0', 'parent-1']
    summary = aggregate_shards(labels, [[label] for label in labels], records,
                               require_execution=True)
    assert summary['verdict'] == 'pass'
    assert summary['executed_test_actions'] == 2


def controller_manifest(mode='pr', selection='fallback'):
    labels = [f'//tests:test_{index}' for index in range(6)]
    architectures = {}
    for architecture in ('amd64', 'arm64') if mode == 'main' else ('amd64',):
        count = 6 if mode == 'pr' else 4
        population = [] if selection == 'irrelevant' else labels
        architectures[architecture] = {'population': population, 'tests': population,
            'shards': [population[index::count] for index in range(count)] if population else []}
    return {'schema': 'prismaquant.bazel-shards.v1', 'mode': mode, 'base': BASE,
        'head': HEAD, 'selection': selection, 'scopes': ['//tests'],
        'all_scopes': selection == 'fallback' or mode == 'main', 'reason': [],
        'hosted': [], 'hosted_arm64': [], 'architectures': architectures}


class ManifestClient:
    def __init__(self, document, *, cached_arm64=False):
        self.document, self.cached_arm64 = document, cached_arm64
        self.references, self.active, self.events = {}, set(), []
        self.max_active = 0

    def call(self, method, body, **kwargs):
        if method == 'Run':
            reference = json.loads(body['env']['PQ_BAZEL_SHARD'])
            identity = f"parent-{reference['architecture']}-{reference['index']}"
            self.references[identity] = reference
            self.active.add(identity)
            self.max_active = max(self.max_active, len(self.active))
            self.events.append(('submit', identity))
            return {'invocation_id': identity}
        if method == 'GetInvocation':
            identity = body['selector']['invocation_id']
            assert identity in self.active
            self.events.append(('terminal', identity))
            return {'invocation': [{'invocationId': identity,
                'invocationStatus': 'COMPLETE_INVOCATION_STATUS', 'success': True,
                'bazelExitCode': 0, 'artifacts': [
                    {'name': remote.RESULT, 'uri': 'bytestream://' + identity}]}]}
        if method == 'GetFile':
            identity = body['uri'].removeprefix('bytestream://')
            reference = self.references[identity]
            self.active.remove(identity)
            self.events.append(('evidence', identity))
            architecture, index = reference['architecture'], reference['index']
            row = self.document['architectures'][architecture]
            labels = row['shards'][index]
            tests = set(labels) & set(row['tests'])
            executed = 0 if self.cached_arm64 and architecture == 'arm64' else 1
            return json.dumps({'schema': remote.SCHEMA, 'mode': reference['mode'],
                'base': BASE, 'head': HEAD, 'architecture': architecture, 'index': index,
                'manifest_sha256': reference['manifest_sha256'],
                'partition_sha256': reference['partition_sha256'],
                'targets': labels, 'verdict': 'pass', 'budget_warnings': [],
                'run': {'statuses': {label: 'PASSED' for label in tests},
                    'invocation': 'child-' + identity, 'returncode': 0,
                    'executed_by_label': {label: executed for label in tests}}}).encode()
        if method == 'CancelExecutions':
            return {}
        if method == 'GetExecution':
            return cancelled(body)
        raise AssertionError(method)


@pytest.mark.parametrize('mode,selection,maximum', [
    ('pr', 'fallback', 6), ('pr', 'impacted', 3), ('main', 'fallback', 1),
])
def test_manifest_controller_runs_exact_partitions_with_only_pr_overlap(mode, selection, maximum):
    document = controller_manifest(mode, selection)
    if selection == 'impacted':
        row = document['architectures']['amd64']
        row['shards'] = [row['population'][index:index + 2] for index in range(0, 6, 2)]
    raw = json.dumps(document).encode()
    client = ManifestClient(document)
    found = remote.run_manifest(client, arguments(mode),
        'bytestream://remote.buildbuddy.io/manifest', raw, clock=lambda: 1)
    assert found['verdict'] == 'pass'
    assert found['scopes'] == document['scopes']
    assert found['all_scopes'] == document['all_scopes']
    assert client.max_active == maximum
    if selection == 'impacted':
        assert len(client.references) == 3
    assert not client.active
    assert set(found['architectures']) == set(document['architectures'])
    for reference in client.references.values():
        assert reference['manifest_sha256'] == hashlib.sha256(raw).hexdigest()
        assert reference['require_execution'] is (mode == 'main')


def test_manifest_controller_makes_unread_docs_an_explicit_empty_selection():
    document = controller_manifest(selection='irrelevant')
    client = ManifestClient(document)
    found = remote.run_manifest(client, arguments(), 'bytestream://remote.buildbuddy.io/manifest',
                                json.dumps(document).encode(), clock=lambda: 1)
    assert found['verdict'] == 'skipped'
    assert client.events == []


@pytest.mark.parametrize('fault', ['duplicate', 'missing', 'wrong_head', 'missing_arm64'])
def test_manifest_controller_validates_the_whole_union_before_any_submission(fault):
    document = controller_manifest(mode='main')
    row = document['architectures']['arm64']
    if fault == 'duplicate':
        row['shards'][1] = row['shards'][0]
    elif fault == 'missing':
        row['shards'].pop()
    elif fault == 'wrong_head':
        document['head'] = 'd' * 40
    else:
        del document['architectures']['arm64']
    client = ManifestClient(document)
    with pytest.raises(remote.RemoteError):
        remote.run_manifest(client, arguments('main'), 'bytestream://remote.buildbuddy.io/manifest',
                            json.dumps(document).encode(), clock=lambda: 1)
    assert client.events == []


def test_manifest_controller_refuses_a_cache_only_postmerge_architecture():
    document = controller_manifest(mode='main')
    client = ManifestClient(document, cached_arm64=True)
    found = remote.run_manifest(client, arguments('main'),
        'bytestream://remote.buildbuddy.io/manifest', json.dumps(document).encode(), clock=lambda: 1)
    assert found['verdict'] == 'fail'
    assert found['architectures']['arm64']['error'] == 'architecture ran no test actions'


class PlannedGateClient(ManifestClient):
    def __init__(self, document, fault=None):
        super().__init__(document)
        self.fault, self.plan_calls = fault, []
        self.cancelled = []
        self.manifest_bytes = json.dumps(document).encode()

    def call(self, method, body, **kwargs):
        if method == 'CancelExecutions':
            self.cancelled.append(body['invocation_id'])
            return {}
        if method == 'GetExecution':
            return cancelled(body)
        if (method == 'GetInvocation' and body.get('include_child_invocations')
                and body['selector']['invocation_id'] == 'plan-parent'):
            return {'invocation': [{'id': {'invocationId': 'plan-parent'},
                                    'childInvocations': [{'invocationId': 'plan-bazel-child'}]}]}
        if (method == 'Run'
                and body['steps'][0]['run'].startswith('python3 tools/ci/bazel_selection.py plan ')):
            self.plan_calls.append(method)
            assert not self.events
            assert body['commit_sha'] == HEAD
            return {'invocation_id': 'plan-parent'}
        if method == 'GetInvocation' and body['selector']['invocation_id'] == 'plan-parent':
            self.plan_calls.append(method)
            artifacts = [{'name': remote.RESULT, 'uri': 'bytestream://plan-receipt'},
                         {'name': 'shard-manifest.json', 'uri': 'bytestream://manifest'}]
            if self.fault == 'missing':
                artifacts.pop()
            if self.fault == 'duplicate':
                artifacts.append(artifacts[-1])
            return {'invocation': [{'invocationId': 'plan-parent', 'commitSha': HEAD,
                'invocationStatus': 'DISCONNECTED_INVOCATION_STATUS'
                    if self.fault == 'disconnected' else 'COMPLETE_INVOCATION_STATUS',
                'success': True, 'bazelExitCode': 0, 'artifacts': artifacts}]}
        if method == 'GetFile' and body['uri'] in (
                'bytestream://plan-receipt', 'bytestream://manifest'):
            self.plan_calls.append(method)
            if body['uri'] == 'bytestream://manifest':
                return self.manifest_bytes + (b' ' if self.fault == 'digest' else b'')
            result = {key: self.document[key] for key in (
                'mode', 'base', 'head', 'selection', 'scopes', 'all_scopes',
                'reason', 'hosted', 'hosted_arm64')}
            result.update({'schema': remote.SCHEMA, 'operation': 'plan', 'verdict': 'pass',
                'manifest_sha256': hashlib.sha256(self.manifest_bytes).hexdigest()})
            if self.fault in ('base', 'head'):
                result[self.fault] = 'd' * 40
            if self.fault == 'mode':
                result['mode'] = 'main'
            if self.fault == 'operation':
                result['operation'] = 'shard'
            if self.fault == 'scopes':
                result['scopes'] = ['//foreign']
            return json.dumps(result).encode()
        assert self.plan_calls == ['Run', 'GetInvocation', 'GetFile', 'GetFile'], \
            'test shards started before complete own plan verification'
        return super().call(method, body, **kwargs)


@pytest.mark.parametrize('mode', ['pr', 'main'])
def test_complete_gate_uses_only_its_own_verified_plan_before_any_shard(mode, monkeypatch):
    document = controller_manifest(mode)
    client = PlannedGateClient(document)
    intervals, await_invocation = [], remote.await_invocation
    def awaited(client, invocation, deadline, *, interval=15, **kwargs):
        intervals.append(interval)
        return await_invocation(client, invocation, deadline, interval=interval, **kwargs)
    monkeypatch.setattr(remote, 'await_invocation', awaited)
    found = remote.run_gate(client, arguments(mode), clock=lambda: 1)
    # Shards start when the plan ends, so only the plan is polled every 2 s.
    assert intervals[0] == 2 and set(intervals[1:]) <= {15}
    assert found['verdict'] == 'pass'
    assert found['plan_invocation'] == 'plan-parent'
    assert found['manifest_sha256'] == hashlib.sha256(client.manifest_bytes).hexdigest()
    assert found['hosted'] == document['hosted']
    assert found['hosted_arm64'] == document['hosted_arm64']
    assert set(found['architectures']) == set(document['architectures'])
    assert not client.active


@pytest.mark.parametrize('include_test,exit_code,fault', [
    (True, 0, None), (False, 0, None), (True, 3, None), (False, 1, None),
    (True, 0, 'manifest'), (True, 0, 'partition'), (True, 0, 'missing'),
    (True, 0, 'verdict'), (True, 0, 'statuses'), (True, 0, 'leak'),
    (True, 0, 'planner-exit'), (True, 0, 'shard-verdict'), (True, 0, 'shard-manifest'),
    (True, 0, 'diagnostics'), (True, 0, 'diagnostics-leak'),
])
def test_inline_gate_runs_one_bazel_command_and_verifies_its_scanned_receipt(
        tmp_path, monkeypatch, capsys, include_test, exit_code, fault):
    from tools.ci import bazel_gate, bazel_selection

    test, hosted, build = '//tests:test_inline', '//tests:test_hosted', '//:library'
    tests = [test, *(f'//tests:test_{index}' for index in range(11))]
    selected = [test] if include_test else []
    upload = tmp_path / 'plan-upload'
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'inline-scan-sentinel')
    monkeypatch.setattr(remote.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(remote.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(bazel_selection, 'plan_revisions', lambda root, directory, **kwargs:
        bazel_selection.selection_manifest(
            {'selection': 'impacted', 'selected': [*selected, hosted], 'build': [build]},
            {'amd64': {'targets': tests + [build], 'tests': tests}}, hosted={hosted}, **kwargs))
    commands = []
    diagnostics = fault in ('diagnostics', 'diagnostics-leak')
    inventory_uri = 'bytestream://private-inventory-uri'

    def bazel(command, **kwargs):
        commands.append(command[:2])
        assert not list(upload.iterdir())
        assert '--config=remote' in command and '--jobs=16' in command
        options = dict(word.split('=', 1) for word in command if '=' in word)
        assert Path(options['--target_pattern_file']).read_text().splitlines() == [build, *selected]
        events = [{'id': {'started': {}}, 'started': {
            'uuid': 'inline-scan-sentinel' if fault == 'leak' else 'own-bazel-invocation'}}]
        if include_test:
            events.append({'id': {'testSummary': {'label': test}},
                           'testSummary': {'overallStatus': 'FAILED' if exit_code else 'PASSED'}})
        if diagnostics:
            events.append({'testResult': {'testActionOutput': [
                {'name': 'test.outputs/inventory.json', 'uri': inventory_uri}]}})
            kwargs['stdout'].write('ERROR: UNAVAILABLE ' + inventory_uri + '\n')
        Path(options['--build_event_json_file']).write_text('\n'.join(map(json.dumps, events)))
        return SimpleNamespace(returncode=34 if diagnostics else exit_code)

    def fetch(uri):
        assert diagnostics and uri == inventory_uri
        error = bazel_gate.ShardEvidenceError('inventory-remote-fetch', 'network-dns')
        error.dns_detail = ('EAI_AGAIN', 3)
        if fault == 'diagnostics-leak':
            raise error from RuntimeError('inline-scan-sentinel')
        raise error

    monkeypatch.setattr(bazel_selection, 'execute_shard', lambda manifest, **kwargs:
                        bazel_gate.execute_shard(manifest, runner=bazel, fetch=fetch, **kwargs))
    runs = []

    class Client:
        def call(self, method, body, **kwargs):
            if method == 'Run':
                command = shlex.split(body['steps'][0]['run'])
                assert command[:3] == ['python3', 'tools/ci/bazel_selection.py', 'plan']
                assert not runs
                runs.append(bazel_selection.main(command[2:]))
                return {'invocation_id': 'plan-parent'}
            if method == 'GetInvocation':
                return {'invocation': [{'invocationId': 'plan-parent', 'commitSha': HEAD,
                    'invocationStatus': 'COMPLETE_INVOCATION_STATUS', 'success': runs[0] == 0,
                    'bazelExitCode': 1 if fault == 'planner-exit' else runs[0],
                    'artifacts': [{'name': path.name, 'uri': 'bytestream://' + path.name}
                                  for path in upload.iterdir()]}]}
            assert method == 'GetFile'
            name = body['uri'].removeprefix('bytestream://')
            raw = (upload / name).read_bytes()
            if name == 'shard-manifest.json':
                return raw + b' ' if fault == 'manifest' else raw
            receipt = json.loads(raw)
            if fault == 'missing':
                del receipt['inline_shard']
            if fault == 'partition':
                receipt['inline_shard']['partition_sha256'] = '0' * 64
            if fault == 'shard-manifest':
                receipt['inline_shard']['manifest_sha256'] = '0' * 64
            if fault == 'shard-verdict':
                receipt['inline_shard']['verdict'] = 'fail'
            if fault == 'verdict':
                receipt['inline_shard']['run']['returncode'] = 1
            if fault == 'statuses':
                receipt['inline_shard']['run']['statuses']['//tests:foreign'] = 'PASSED'
            return json.dumps(receipt).encode()

    if fault:
        message = {'planner-exit': 'plan receipt does not match its source and manifest',
                   'shard-verdict': 'inline shard verdict does not match its plan receipt',
                   'shard-manifest': 'shard result has the wrong partition'}.get(fault)
        with pytest.raises(remote.RemoteError, match=message):
            remote.run_gate(Client(), arguments(), clock=lambda: 1)
    else:
        result = remote.run_gate(Client(), arguments(), clock=lambda: 1)
        assert result['verdict'] == ('fail' if exit_code else 'pass')
        assert result['hosted'] == [hosted]
        assert result['tests'] == {'amd64': len(selected)}
        shard, = result['architectures']['amd64']['shards']
        assert shard['invocation'] == 'own-bazel-invocation'
        assert shard['bazel_exit_code'] == exit_code
        assert shard['failed'] == (selected if exit_code else [])
    assert runs == [75 if diagnostics or fault == 'leak' else int(bool(exit_code))]
    assert commands == [['bazel', 'test' if include_test else 'build']]
    if diagnostics:
        captured = capsys.readouterr()
        assert ('plan refused at inventory-remote-fetch; category=network-dns; eai=EAI_AGAIN; '
                'attempts=3; bazel_exit=34; error_class=UNAVAILABLE; upload refused\n'
                'inventory sources: local=0 remote=1; failed at index 1 of 1\n') in captured.err
        assert inventory_uri not in captured.err + captured.out
        assert 'inline-scan-sentinel' not in captured.err + captured.out
        if fault == 'diagnostics-leak':
            assert 'Artifact secret detected; upload refused' in captured.out
    if fault == 'diagnostics':
        path, = upload.iterdir()
        assert path.name == 'plan-refusal.json'
        assert json.loads(path.read_text())['phase'] == 'inventory-remote-fetch'
    if fault in ('leak', 'diagnostics-leak'):
        assert not list(upload.iterdir())


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'disconnected', 'digest',
    'base', 'head', 'mode', 'operation', 'scopes'])
def test_invalid_plan_cannot_start_test_shards_or_retry(fault):
    client = PlannedGateClient(controller_manifest(), fault)
    with pytest.raises(remote.RemoteError):
        remote.run_gate(client, arguments(), clock=lambda: 1)
    assert client.plan_calls.count('Run') == 1
    assert client.events == []


def test_interrupt_cancels_the_planner_and_its_bazel_child(tmp_path, monkeypatch):
    recorded = tmp_path / 'remote-shards.txt'
    monkeypatch.setenv('REMOTE_SHARDS', str(recorded))

    class InterruptedPlan(PlannedGateClient):
        def call(self, method, body, **kwargs):
            if method == 'GetInvocation' and not body.get('include_child_invocations'):
                assert recorded.read_text() == 'plan-parent\n'
                raise KeyboardInterrupt
            return super().call(method, body, **kwargs)

    client = InterruptedPlan(controller_manifest())
    with pytest.raises(KeyboardInterrupt):
        remote.run_gate(client, arguments(), clock=lambda: 1)
    assert client.cancelled == ['plan-bazel-child', 'plan-parent']
    assert client.events == []


@pytest.mark.parametrize('fault', [None, 'fail', 'disconnected', 'deadline', 'missing',
    'head', 'schema', 'partition', 'runner', 'leak', 'unscannable'])
def test_controller_cli_publishes_scanned_results_and_readiness_only_after_own_proof(
        tmp_path, monkeypatch, capsys, fault):
    monkeypatch.setattr(remote.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(remote.artifacts, 'scan_runtime_available', lambda: True)
    upload = tmp_path / 'upload'
    output = tmp_path / 'github-output'
    summary = tmp_path / 'summary'
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'controller-cli-secret-sentinel')
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(summary))
    run_gate = remote.run_gate
    class Client(PlannedGateClient):
        def call(self, method, body, **kwargs):
            result = super().call(method, body, **kwargs)
            if method == 'GetInvocation' and body['selector']['invocation_id'] != 'plan-parent':
                record = result['invocation'][0]
                record.update(success=fault not in ('fail', 'runner'),
                              bazelExitCode=3 if fault in ('fail', 'runner') else 0)
                if fault in ('disconnected', 'deadline'):
                    record['invocationStatus'] = ('DISCONNECTED_INVOCATION_STATUS'
                        if fault == 'disconnected' else 'PARTIAL_INVOCATION_STATUS')
                if fault == 'missing':
                    record['artifacts'] = []
            if method == 'GetFile' and body['uri'].startswith('bytestream://parent-'):
                row = json.loads(result)
                if fault == 'fail':
                    row.update(verdict='fail')
                    row['run'].update(returncode=3, statuses={label: 'FAILED' for label in row['targets']})
                if fault in ('head', 'schema', 'partition'):
                    row['partition_sha256' if fault == 'partition' else fault] = 'wrong'
                row['budget_warnings'] = (['controller-cli-secret-sentinel'] if fault == 'leak' else
                    [{'nodeid': 'test_one', 'seconds': 2, 'budget_seconds': 1}])
                result = json.dumps(row).encode()
            return result

    def own_gate(client, args):
        if fault == 'unscannable':
            (upload / 'execution_log.binpb.zst').write_bytes(b'\x28\xb5\x2f\xfd')
        clock = iter(range(0, 100000, 4000) if fault == 'deadline' else [1] * 100).__next__
        return run_gate(Client(controller_manifest()), args, clock=clock)

    monkeypatch.setattr(remote, 'run_gate', own_gate)
    code = remote.main(['pr', '--base', BASE, '--head', HEAD,
        '--branch', 'bbrun/cutover', '--output', str(upload)])
    annotations = [line for line in capsys.readouterr().out.splitlines() if line.startswith('::error::')]
    if fault not in (None, 'fail'):
        assert code == 75 and list(upload.iterdir()) == []
        assert not output.exists() and not summary.exists()
    else:
        assert code == (1 if fault == 'fail' else 0)
        assert {path.name for path in upload.iterdir()} == {'result.json'}
        result = json.loads((upload / 'result.json').read_text())
        assert result['verdict'] == ('fail' if fault == 'fail' else 'pass')
        assert result['scopes'] == ['//tests'] and result['all_scopes'] is True
        # The first red shard ends a PR gate; its five siblings are cancelled, not read.
        assert result['budget_warnings'] == [
            {'nodeid': 'test_one', 'seconds': 2, 'budget_seconds': 1}] * (1 if fault == 'fail' else 6)
        assert output.read_text() == 'scopes_ready=true\n'
        assert 'Bazel verdict: ' + result['verdict'] in summary.read_text()
        assert ('Selection: fallback, 6 tests on amd64\n\nBudget warnings: '
                in summary.read_text())
    assert annotations == (['::error::failed test //tests:test_0 on amd64'] if fault == 'fail' else [])


@pytest.mark.parametrize('stage', ['await', 'fetch', 'validate'])
@pytest.mark.parametrize('operation', ['plan', 'shard'])
def test_remote_evidence_refusal_reports_fixed_subphase_without_private_values(
        capsys, operation, stage):
    class BrokenShard(ShardClient):
        def call(self, method, body, **kwargs):
            if method == ('GetInvocation' if stage == 'await' else 'GetFile'):
                if stage != 'validate':
                    raise remote.RemoteError('private-value/path-token')
                return b'{"private-value/path-token":true}'
            return super().call(method, body, **kwargs)

    class BrokenPlan(PlannedGateClient):
        def call(self, method, body, **kwargs):
            if method == ('GetInvocation' if stage == 'await' else 'GetFile'):
                if stage != 'validate':
                    raise remote.RemoteError('private-value/path-token')
                return b'{"private-value/path-token":true}'
            return super().call(method, body, **kwargs)

    with pytest.raises(remote.RemoteError):
        if operation == 'shard':
            client = BrokenShard()
            remote.submit_shards(client, shard_requests(), HEAD, clock=lambda: 1, sleep=lambda _: None)
            raise AssertionError('refused shard cannot pass')
        else:
            client = BrokenPlan(controller_manifest())
            remote.run_gate(client, arguments(), clock=lambda: 1, sleep=lambda _: None)
            raise AssertionError('refused plan cannot pass')
    output = capsys.readouterr()
    assert 'Remote evidence refused at ' + operation + '-' + stage in output.err
    assert 'private-value/path-token' not in output.out + output.err
    assert ('Private detail: BuildBuddy invocation '
            + ('parent-0' if operation == 'shard' else 'plan-parent')
            + (' artifact plan-refusal.json' if operation + stage == 'planawait' else '\n')
            ) in output.err
    calls = client.calls if operation == 'shard' else client.plan_calls
    assert calls.count('Run') <= 1


@pytest.mark.parametrize('phase', ['manifest-validate', 'shard-validate'])
def test_manifest_and_aggregate_refusals_report_fixed_validation_phase(capsys, phase):
    document = controller_manifest()
    if phase == 'manifest-validate':
        document['architectures']['amd64']['shards'][1].append('//tests:private-value')

    class WrongPopulation(ManifestClient):
        def call(self, method, body, **kwargs):
            result = super().call(method, body, **kwargs)
            if method == 'GetFile':
                row = json.loads(result)
                row['run']['statuses']['//tests:private-value'] = 'PASSED'
                return json.dumps(row).encode()
            return result

    client = WrongPopulation(document)
    with pytest.raises(remote.RemoteError):
        remote.run_manifest(client, arguments(), 'bytestream://private-value',
                            json.dumps(document).encode(), clock=lambda: 1)
    output = capsys.readouterr()
    assert 'Remote evidence refused at ' + phase in output.err
    assert 'private-value' not in output.out + output.err
    if phase == 'manifest-validate':
        assert client.events == []
    else:
        assert not client.active
        assert len(client.references) == 6


@pytest.mark.parametrize('leak', [False, True])
def test_failed_test_excerpt_prints_its_scanned_text_without_workflow_commands(
        tmp_path, monkeypatch, capsys, leak):
    from tools.ci.bazel_gate import aggregate_shards, failure_excerpts
    monkeypatch.setattr(remote.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(remote.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'excerpt-secret-sentinel')
    for name in ('GITHUB_OUTPUT', 'GITHUB_STEP_SUMMARY', 'MERGIFY_TOKEN', 'GITHUB_TOKEN'):
        monkeypatch.delenv(name, raising=False)
    label, upload = '//tests:test_0', tmp_path / 'upload'
    log = ['E   AssertionError: seeded', '##[add-mask]excerpt-mask', '##[error]forged',
           '::stop-commands::token', 'mid ::error::forged', 'carriage\r::warning::forged',
           '\x1b[31m::notice::red\x1b[0m'] + (['excerpt-secret-sentinel'] if leak else [])
    bep = json.dumps({'id': {'testResult': {'label': label}}, 'testResult': {
        'status': 'FAILED', 'testActionOutput': [{'name': 'test.log', 'uri': 'bytestream://log'}]}})
    record = {'index': 0, 'invocation_status': 'COMPLETE_INVOCATION_STATUS', 'budget_warnings': [],
              'run': {'statuses': {label: 'FAILED'}, 'invocation': 'child', 'returncode': 3,
                      'executed_by_label': {label: 1}},
              'excerpts': failure_excerpts(bep, [label], lambda uri, limit: '\n'.join(log).encode())}
    summary = aggregate_shards([label], [[label]], [record])
    monkeypatch.setattr(remote, 'run_gate', lambda client, args: {
        'verdict': 'fail', 'scopes': [], 'all_scopes': True, 'budget_warnings': [],
        'architectures': {'arm64': summary}})
    code = remote.main(['main', '--base', BASE, '--head', HEAD, '--branch', 'main',
                        '--output', str(upload)])
    out = capsys.readouterr().out.splitlines()
    if leak:
        assert code == 75 and list(upload.iterdir()) == []
        assert not any(line.startswith(('::', '| ')) or 'sentinel' in line for line in out)
        return
    published = json.loads((upload / 'result.json').read_text())
    assert code == 1
    assert out[0] == f'::error::failed test {label} on arm64'
    assert [line.removeprefix('| ') for line in out[1:]] == published['architectures'][
        'arm64']['shards'][0]['excerpts'][label].split('\n')
    assert len(out) == 1 + len(log) + 1
    assert not any(token in line for line in out[1:] for token in ('::', '##[', '\r', '\x1b'))
