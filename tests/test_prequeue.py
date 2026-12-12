from pathlib import Path


def test_merge_queue_requires_prequeue():
    config = Path('.mergify.yml').read_text()
    admission = config.split('    queue_conditions:\n', 1)[1].split('    merge_conditions:', 1)[0]
    assert '      - check-success = prequeue\n' in admission


def test_merge_queue_checks_two_drafts_in_parallel():
    config = Path('.mergify.yml').read_text()
    merge_queue = config.split('\nmerge_queue:\n', 1)[1].split('\n\n', 1)[0]
    assert '  max_parallel_checks: 2' in merge_queue.splitlines()


def test_status_follows_complete_uncached_gate_evidence(tmp_path, monkeypatch):
    import json

    from tools.ci import bazel_gate, bbrun, prequeue

    base, head = 'b' * 40, 'a' * 40
    first, second = '//tests:test_a', '//tests:test_b'
    library = '//:support'
    hosted = 'tests/test_hosted.py'
    assignment = {'schema': 'prismaquant.gate_plan.v1', 'mode': 'full',
                  'base_sha': base, 'head_sha': head, 'selected': [{'path': hosted}],
                  'deselect': [hosted + '::test_other'], 'population': {'version': 'fixture'}}
    plan = {
        'schema': 'prismaquant.bazel-shards.v1', 'mode': 'pr', 'base': base, 'head': head,
        'selection': 'fallback', 'reason': ['gate input'], 'hosted': ['//tests:test_hosted'],
        'architectures': {'amd64': {'population': [first, second, library], 'tests': [first, second],
                                    'shards': [[first, second], [library]]}},
        'hosted_plan': {**assignment, 'shadow_selected': [{'path': 'tests/test_shadow.py'}],
                        'population': {**assignment['population'], 'size': 2}},
    }

    class Executor:
        def __init__(self, case):
            self.case = case
            self.commands, self.cancelled, self.events = [], [], []

        def cancel(self, invocation):
            self.cancelled.append(invocation)
            if self.case == 'interrupt':
                raise bbrun.RemoteError('cancel failed')
            return {'children_verified': True, 'outcomes': {invocation: 'terminal'}}

        def start(self, mode, command, cloud):
            self.commands.append((mode, command, cloud))
            self.events.append('start')
            return str(len(self.commands))

        def finish(self, name, invocation, filename):
            self.events.append('finish')
            assert invocation == {'plan': '1', 'shard-1': '2', 'shard-2': '3', 'hosted': '4'}[name]
            if name == 'plan':
                return 0, plan
            if name == 'shard-1' and self.case == 'timeout':
                raise bbrun.RemoteError('BuildBuddy run 2 did not finish')
            if name == 'shard-1' and self.case == 'interrupt':
                raise KeyboardInterrupt
            if name == 'hosted':
                return 0, {'schema': 'prismaquant.gate_result.v1', 'mode': 'full',
                           'base_sha': base, 'head_sha': head, 'files': [hosted],
                           'collection': {'collection_failed': False},
                           'execution_coverage': {'selected': [hosted + '::test_ok'], 'executed': [hosted + '::test_ok']},
                           'verdict': 'fail' if self.case == 'hosted' else 'pass', 'pytest_exit_code': 0}
            labels = [first, second] if name == 'shard-1' else []
            evidence = {'head': head, 'invocation': invocation, 'returncode': 0,
                        'executed_by_label': dict.fromkeys(labels, 1), 'cached_labels': [],
                        'statuses': dict.fromkeys(labels, 'PASSED'),
                        'expected_by_label': dict.fromkeys(labels, [1, 1]),
                        'fresh_passes': dict.fromkeys(labels, [[1, 1, 1]])}
            if name == 'shard-1':
                if self.case == 'cached':
                    evidence['cached_labels'].append(second)
                if self.case == 'failed':
                    evidence['statuses'][second] = 'FAILED'
                if self.case == 'missing':
                    del evidence['executed_by_label'][second]
                if self.case == 'wrong-head':
                    evidence['head'] = base
            if name == 'shard-2' and self.case == 'build':
                return 1, evidence
            return 0, evidence

    # The gate's test flags are what a test shard adds to a build-only shard.
    make_private = bazel_gate.tempfile.mkdtemp
    monkeypatch.setattr(bazel_gate.tempfile, 'mkdtemp', lambda prefix: make_private(prefix=prefix, dir=tmp_path))

    def shard_command(tests):
        class Stop(Exception):
            pass

        def stop(command, **_):
            raise Stop(command)
        manifest = {'mode': 'pr', 'base': base, 'head': head, 'branch': 'b', 'architecture': 'amd64', 'index': 0,
                    'targets': [first], 'tests': tests, 'require_execution': False}
        try:
            bazel_gate.execute_shard(manifest, root=tmp_path, runner=stop)
        except Stop as stopped:
            return stopped.args[0]
        raise AssertionError('the gate did not run its command')

    gate_test_flags = {flag for flag in set(shard_command([first])) - set(shard_command([]))
                       if flag.startswith('--') and str(tmp_path) not in flag} - {'--notest_keep_going'}  # not per-shard paths
    assert gate_test_flags

    for case in ('pass', 'failed', 'cached', 'missing', 'wrong-head', 'hosted', 'build', 'timeout', 'interrupt'):
        output = tmp_path / case
        output.mkdir()
        executor = Executor(case)
        statuses = []

        def post(tested, sha, state, invocation):
            receipt = json.loads((output / 'receipt.json').read_text())
            assert (receipt['base'], receipt['head'], receipt['state']) == (tested, sha, state)
            statuses.append((tested, sha, state, invocation))

        expected = 'success' if case == 'pass' else 'failure'
        if case == 'interrupt':
            try:
                prequeue.prequeue(base, head, output, executor, post)
            except KeyboardInterrupt:
                # A failed cancellation must not replace the interrupt.
                assert (sorted(executor.cancelled), statuses) == (['2', '3', '4'], [])
                receipt = json.loads((output / 'receipt.json').read_text())
                assert receipt['unresolved'] == ['2', '3', '4']
                assert receipt['cleanup']['2']['outcomes'] == {'2': 'unconfirmed'}
                continue
            raise AssertionError('the interrupt did not reach the caller')
        assert prequeue.prequeue(base, head, output, executor, post) == (case != 'pass')
        assert statuses == [(base, head, expected, '1')]
        # Only a run that did not finish is cancelled.
        assert executor.cancelled == (['2'] if case == 'timeout' else [])
        # The plan runs alone; then every shard and the hosted lane start before the first of them finishes.
        assert executor.events == ['start', 'finish'] + ['start'] * 3 + ['finish'] * 3
        _, test, build, exception = executor.commands
        assert test[0] == 'test' and test[1][-2:] == [first, second]
        # The gate's pool split: the heavier shard runs on cloud x64, beside a self-hosted shard.
        assert [command[2] for command in executor.commands] == [False, True, False, False]
        # A gate cloud shard sends the headers that bbrun --cloud sends for a prequeue cloud shard.
        assert bazel_gate.CLOUD_HEADERS == bbrun.pool_headers(cloud=True)
        # The shard writes the remote action-cache entry that the queue gate reads: same test flags as the gate.
        # A recycled runner's local action cache must not stand in for that execution (#5856).
        assert {'--noremote_accept_cached', '--nouse_action_cache', *gate_test_flags} <= set(test[1])
        assert '--nocache_test_results' not in test[1]
        assert build[0] == 'build' and build[1][-1] == library and '--nouse_action_cache' not in build[1]
        assert json.loads(exception[1][-1]) == assignment


def test_single_shard_prequeue_runs_on_cloud(monkeypatch):
    from tools.ci import prequeue

    base, head, test = 'b' * 40, 'a' * 40, '//tests:test_a'
    plan = {'schema': 'prismaquant.bazel-shards.v1', 'mode': 'pr', 'base': base, 'head': head,
            'selection': 'impacted', 'reason': [], 'hosted': [],
            'architectures': {'amd64': {'population': [test], 'tests': [test], 'shards': [[test]]}},
            'hosted_plan': {'schema': 'prismaquant.gate_plan.v1', 'mode': 'full', 'base_sha': base,
                            'head_sha': head, 'selected': [{'path': 'tests/test_x.py'}], 'deselect': [],
                            'population': {'version': 'fixture', 'size': 1}}}
    jobs = prequeue.plan_jobs(plan, base, head)
    assert [(job[0], job[-1]) for job in jobs] == [('shard-1', True), ('hosted', False)]


def test_base_is_the_merge_base_with_origin_main(tmp_path, monkeypatch):
    import itertools
    import subprocess

    from tools.ci import prequeue

    base, narrow, head = 'b' * 40, 'c' * 40, 'a' * 40  # narrow: a later ancestor of head, such as HEAD~1
    answers = {('rev-parse', 'HEAD'): head, ('status', '--porcelain', '--untracked-files=no'): '',
               ('symbolic-ref', '--short', 'HEAD'): 'topic', ('fetch', '-q', 'origin', 'main'): '',
               ('merge-base', 'origin/main', head): base, ('merge-base', narrow, head): narrow}
    outputs, tested = itertools.count(), []

    def git(*args):
        if answers[args] is None:
            raise subprocess.CalledProcessError(128, ['git', *args])
        return answers[args]

    def run(*argv):
        tested.clear()
        try:
            code = prequeue.main([*argv, '--head', head, '--dry-run', '--output', str(tmp_path / str(next(outputs)))])
        except SystemExit as stop:
            code = stop.code
        return code, tested[:]

    monkeypatch.setattr(prequeue, 'worktree_git', git)
    monkeypatch.setattr(prequeue, 'prequeue', lambda base, *_: tested.append(base) or 0)
    assert run('--base', narrow) == (2, [])
    assert run('--base', base) == (0, [base])
    assert run() == (0, [base])
    answers[('fetch', '-q', 'origin', 'main')] = None
    assert run('--base', base) == (1, [])  # A stale origin/main is never the base.


def test_status_names_the_tested_range(monkeypatch, capsys):
    from tools.ci import prequeue

    base, head = '0123456789ab' + 'b' * 28, 'fedcba987654' + 'a' * 28
    posted = []
    monkeypatch.setattr(prequeue.subprocess, 'run', lambda command, **_: posted.append(command))
    prequeue.publish_status(base, head, 'success', 'invocation', dry_run=False)
    assert 'description=PrismaQuant merge gate selection 0123456789ab..fedcba987654' in posted[0]
    assert posted[0][posted[0].index('--method') + 2] == f'repos/RobTand/prismaquant/statuses/{head}'
    prequeue.publish_status(base, head, 'failure', None, dry_run=True)
    assert capsys.readouterr().out == 'Dry run: prequeue = failure (PrismaQuant merge gate selection 0123456789ab..fedcba987654)\n'
    assert len(posted) == 1


def test_cached_bazel_result_fails_prequeue():
    import json

    from tools.ci import bazel_gate, prequeue

    base, head, label = 'b' * 40, 'a' * 40, '//tests:test_a'

    def receipt(second_cached=False, *, runs=1, shards=2, change=lambda rows: None):
        def result(shard, cached):
            return {'id': {'testResult': {'label': label, 'run': 1, 'shard': shard, 'attempt': 1}},
                    'testResult': {'status': 'PASSED', 'executionInfo': {'cachedRemotely': cached}}}
        events = [{'id': {'started': {}}, 'started': {'uuid': 'invocation'}}, result(1, False), result(2, second_cached),
                  {'id': {'testSummary': {'label': label}},
                   'testSummary': {'overallStatus': 'PASSED', 'runCount': runs, 'shardCount': shards}}]
        change(events)
        run = bazel_gate.bep_run('\n'.join(map(json.dumps, events)), returncode=0)
        return {**run, 'head': head}

    assert prequeue.prequeue_result_passed(receipt(False), 'test', [label], base, head)
    # The label also has a fresh shard, so only the cached shard can fail the run.
    cached = receipt(True)
    assert (cached['cached_labels'], cached['executed_by_label']) == ([label], {label: 1})
    assert not prequeue.prequeue_result_passed(cached, 'test', [label], base, head)
    for invalid in (receipt(shards=3), receipt(runs=2), receipt(change=lambda rows: rows.insert(1, rows[1])),
                    receipt(change=lambda rows: rows[2]['id']['testResult'].update(shard=1)),
                    receipt(change=lambda rows: rows[2]['id']['testResult'].update(attempt=2)),
                    receipt(change=lambda rows: rows[1]['testResult'].update(status='NO_STATUS')),
                    receipt(change=lambda rows: rows[1]['testResult'].update(status='UNKNOWN'))):
        assert not prequeue.prequeue_result_passed(invalid, 'test', [label], base, head)
    two_runs = receipt(runs=2, shards=0, change=lambda rows: rows[2]['id']['testResult'].update(run=2, shard=1))
    assert prequeue.prequeue_result_passed(two_runs, 'test', [label], base, head)


def test_finish_survives_a_transient_disconnect_and_keeps_its_source_checks(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from tools.ci import bbrun, prequeue

    head, now, evidence = 'a' * 40, [0.0], {'head': 'a' * 40, 'returncode': 0}
    monkeypatch.setattr(bbrun, 'time', SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))

    class Client:
        key = 'prequeue-offline-key'

        def __init__(self, source):
            self.source, self.calls = source, []

        def call(self, method, body, timeout=120, raw=False, strict=False):
            self.calls.append(method)
            if method == 'GetInvocation' and body.get('include_child_invocations'):
                state = 'DISCONNECTED' if self.calls.count(method) == 1 else 'COMPLETE'
                return {'invocation': [{'invocationStatus': state + '_INVOCATION_STATUS',
                                        'success': True, 'bazelExitCode': 'OK'}]}
            if method == 'GetInvocation':
                return {'invocation': [{'commitSha': self.source,
                                        'artifacts': [{'name': 'receipt.json', 'uri': 'bytestream://receipt'}]}]}
            return {'GetExecution': {}, 'GetLog': {'log': {'contents': 'log\n'}},
                    'GetFile': json.dumps(evidence).encode()}[method]

    remote = prequeue.Remote(head, 'topic', tmp_path)
    remote.client = Client(head)
    assert remote.finish('shard-1', 'run', 'receipt.json') == (0, evidence)
    assert remote.client.calls == ['GetInvocation', 'GetExecution', 'GetInvocation', 'GetLog',
                                   'GetInvocation', 'GetFile']
    assert now[0] == bbrun.RECONCILE_INTERVAL
    remote.client = Client('b' * 40)
    try:
        remote.finish('shard-1', 'run', 'receipt.json')
    except bbrun.RemoteError as error:
        assert 'wrong source head' in str(error)
    else:
        raise AssertionError('a wrong source head passed')


def test_concurrent_shards_share_their_pool_task_budget():
    from tools.ci import bazel_gate, prequeue

    base, head = 'b' * 40, 'a' * 40
    tests = [f'//tests:test_{index}' for index in range(6)]
    plan = {'schema': 'prismaquant.bazel-shards.v1', 'mode': 'pr', 'base': base, 'head': head,
            'selection': 'fallback', 'reason': [], 'hosted': [],
            'architectures': {'amd64': {'population': tests, 'tests': tests, 'shards': [[test] for test in tests]}},
            'hosted_plan': {'schema': 'prismaquant.gate_plan.v1', 'mode': 'full', 'base_sha': base,
                            'head_sha': head, 'selected': [{'path': 'tests/test_x.py'}], 'deselect': [],
                            'population': {'version': 'fixture', 'size': 1}}}
    shards = prequeue.plan_jobs(plan, base, head)[:-1]
    jobs = [(cloud, int(next(flag for flag in command if flag.startswith('--jobs='))[7:]))
            for _, _, command, _, _, cloud in shards]
    assert jobs == [(True, 8)] * 2 + [(False, 9)] * 4
    # bbrun accepts every planned shard command, with Remote.start's arguments.
    from tools.ci import bbrun
    for _, mode, command, _, _, cloud in shards:
        args = bbrun.parse_args([mode, '--repo', prequeue.URL, '--commit', head, '--branch', 'b', '--timeout', '55',
                                 '--detach', '--bazel-receipt', prequeue.PROGRAM, *(['--cloud'] if cloud else []),
                                 '--', *command])
        assert bbrun.build_run_request(args)['commit_sha'] == head
    assert sum(count for cloud, count in jobs if cloud) <= bazel_gate.CLOUD_TASK_BUDGET
    assert sum(count for cloud, count in jobs if not cloud) <= bazel_gate.AMD64_TASK_BUDGET


def test_interrupted_prequeue_tracks_owned_children_and_unconfirmed_runner(tmp_path, monkeypatch):
    import json
    from tools.ci import bbrun, prequeue

    parent, child, foreign = [f'00000000-0000-0000-0000-{n:012}' for n in range(1, 4)]
    head = 'a' * 40
    cancelled = []

    class Client:
        def call(self, method, body, **kwargs):
            if method == 'CancelExecutions':
                cancelled.append(body['invocation_id'])
                if during_cancel:
                    raise KeyboardInterrupt
                return {}
            target = body['selector']['invocation_id']
            return {'invocation': [{'id': {'invocationId': target}, 'repoUrl': prequeue.URL,
                                    'commitSha': 'b' * 40 if target == foreign else head,
                                    'invocationStatus': 'PARTIAL_INVOCATION_STATUS',
                                    'childInvocations': [{'invocationId': child}, {'invocationId': foreign}]}]}

    remote = prequeue.Remote(head, 'topic', tmp_path)
    remote.client = Client()
    monkeypatch.setattr(remote, 'start', lambda *_: parent)

    def interrupt(*args):
        if during_cancel:
            raise bbrun.RemoteError('runner unavailable')
        raise KeyboardInterrupt

    monkeypatch.setattr(remote, 'finish', interrupt)
    monkeypatch.setattr(bbrun, 'cancel', lambda client, args: cancelled.append(args.invocation_id) or 2)
    for during_cancel in (False, True):
        cancelled.clear()
        try:
            prequeue.prequeue('b' * 40, head, tmp_path, remote, None)
        except KeyboardInterrupt:
            receipt = json.loads((tmp_path / 'receipt.json').read_text())
            assert receipt['state'] == 'failure' and cancelled == [child, parent]
            assert receipt['unresolved'] == [parent, child, foreign]
            assert receipt['cleanup'][parent]['interrupted'] is during_cancel
            assert receipt['cleanup'][parent]['outcomes'] == {
                child: 'unconfirmed', parent: 'unconfirmed', foreign: 'refused'}
        else:
            raise AssertionError('lost interrupt')
