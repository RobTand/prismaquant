from pathlib import Path


def test_merge_queue_requires_prequeue():
    config = Path('.mergify.yml').read_text()
    admission = config.split('    queue_conditions:\n', 1)[1].split('    merge_conditions:', 1)[0]
    assert '      - check-success = prequeue\n' in admission


def test_status_follows_complete_uncached_gate_evidence(tmp_path):
    import json

    from tools.ci import bbrun, prequeue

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
            self.commands, self.cancelled = [], []

        def cancel(self, invocation):
            self.cancelled.append(invocation)
            if self.case == 'interrupt':
                raise bbrun.RemoteError('cancel failed')

        def start(self, mode, command):
            self.commands.append((mode, command))
            return str(len(self.commands))

        def finish(self, name, invocation, filename):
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
                           'verdict': 'fail' if self.case == 'hosted' else 'pass', 'pytest_exit_code': 0}
            labels = [first, second] if name == 'shard-1' else []
            evidence = {'head': head, 'invocation': invocation, 'returncode': 0,
                        'executed_by_label': dict.fromkeys(labels, 1), 'cached_labels': [],
                        'statuses': dict.fromkeys(labels, 'PASSED')}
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

    for case in ('pass', 'failed', 'cached', 'missing', 'wrong-head', 'hosted', 'build', 'timeout', 'interrupt'):
        output = tmp_path / case
        output.mkdir()
        executor = Executor(case)
        statuses = []

        def post(sha, state, invocation):
            receipt = json.loads((output / 'receipt.json').read_text())
            assert (receipt['head'], receipt['base'], receipt['state']) == (sha, base, state)
            statuses.append((sha, state, invocation))

        expected = 'success' if case == 'pass' else 'failure'
        if case == 'interrupt':
            try:
                prequeue.prequeue(base, head, output, executor, post)
            except KeyboardInterrupt:
                # A failed cancellation must not replace the interrupt.
                assert (sorted(executor.cancelled), statuses) == (['2', '3'], [])
                continue
            raise AssertionError('the interrupt did not reach the caller')
        assert prequeue.prequeue(base, head, output, executor, post) == (case != 'pass')
        assert statuses == [(head, expected, '1')]
        # Only a run that did not finish is cancelled.
        assert executor.cancelled == (['2'] if case == 'timeout' else [])
        _, test, build, exception = executor.commands
        assert test[0] == 'test' and test[1][-2:] == [first, second]
        assert {'--noremote_accept_cached', '--nocache_test_results'} <= set(test[1])
        assert build[0] == 'build' and build[1][-1] == library
        assert json.loads(exception[1][-1]) == assignment

