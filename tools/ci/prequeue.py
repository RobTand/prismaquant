#!/usr/bin/env python3
"""Run PrismaQuant's merge gate selection before queue admission."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __package__ in ('', None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prismaquant.digests import DIRECT_ASCII_INDENT2_LAX
from tools.ci import bazel_gate, bazel_selection, bbrun

REPO = 'RobTand/prismaquant'
URL = 'https://github.com/' + REPO
PROGRAM = 'tools/ci/prequeue.py'
ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
          subprocess.SubprocessError)


def worktree_git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def write_prequeue_json(path, value):
    path.write_text(DIRECT_ASCII_INDENT2_LAX.text(value) + '\n')


def worker(operation, first, second):
    upload = Path(os.environ['BUILDBUDDY_ARTIFACTS_DIRECTORY'])
    if operation == 'bep':
        run = bazel_gate.bep_run(Path(first).read_text(), returncode=int(second))
        write_prequeue_json(upload / 'bazel-result.json', {**run, 'head': worktree_git('rev-parse', 'HEAD')})
        return
    with tempfile.TemporaryDirectory(prefix='pq-prequeue-plan-') as directory:
        root, private = Path.cwd(), Path(directory)
        document = bazel_selection.plan_revisions(root, private, base=first, head=second, mode='pr')
        # The batch gate always runs the amd64 hosted assignment from the full plan.
        full = private / 'full.json'
        subprocess.run([sys.executable, '-B', 'tools/ci/gate_select.py', '--mode', 'full',
                        '--base', first, '--head', second, '--output', str(full)], check=True)
        hosted = bazel_gate.hosted_assignment(json.loads(full.read_text()), 'amd64',
                                              bazel_gate.NONHERMETIC.read_text())
        document['hosted_plan'] = hosted
        write_prequeue_json(upload / 'prequeue-plan.json', document)


def plan_jobs(plan, base, head):
    if (plan['schema'] != 'prismaquant.bazel-shards.v1'
            or (plan['mode'], plan['base'], plan['head']) != ('pr', base, head)
            or plan['selection'] not in ('impacted', 'irrelevant', 'fallback')
            or set(plan['architectures']) != {'amd64'}):
        raise bbrun.RemoteError('Invalid prequeue plan source or schema')
    row = plan['architectures']['amd64']
    population, tests, shards = [row[key] for key in ('population', 'tests', 'shards')]
    if (len(set(population)) != len(population) or len(set(tests)) != len(tests)
            or not set(tests) <= set(population)
            or any(not re.fullmatch(r'//[^:\s]*:[^:\s]+', label) for label in population)):
        raise bbrun.RemoteError('Invalid prequeue build or test population')
    if population or shards or plan['selection'] != 'irrelevant':
        bazel_gate.check_partition(population, shards)
    hosted = plan['hosted_plan']
    files = [row['path'] for row in hosted['selected']]
    if (hosted['schema'] != 'prismaquant.gate_plan.v1'
            or (hosted['mode'], hosted['base_sha'], hosted['head_sha']) != ('full', base, head)
            or not files or len(set(files)) != len(files)
            or not set(plan['hosted']) <= {'//' + path[:-3].replace('/', ':', 1) for path in files}):
        raise bbrun.RemoteError('Invalid hosted exception assignment')
    jobs = []
    # The gate's pool split. Pool headers are not in the action digest, so the split only places work.
    cloud = [bazel_gate.cloud_shard(index, len(shards)) for index in range(len(shards))]
    for index in range(len(shards)):
        targets = shards[index]
        selected = sorted(set(tests).intersection(targets))
        mode = 'test' if selected else 'build'
        # All shards run at once, so each pool's shards share its task budget.
        jobs_flag = '--jobs=%d' % bazel_gate.pool_jobs(cloud[index], cloud.count(cloud[index]))
        command = ['bazel', mode, '--config=remote', '--config=ci', jobs_flag, '--keep_going',
                   '--noremote_accept_cached', '--build_metadata=COMMIT_SHA=' + head]
        if selected:
            # The gate's test flags give the same action digest, so this fresh execution fills the cache the queue reads.
            # --nouse_action_cache, outside the digest, stops a recycled runner's local cache serving a test (#5856).
            command += ['--flaky_test_attempts=1', '--zip_undeclared_test_outputs', '--nouse_action_cache']
        jobs.append((f'shard-{index + 1}', mode, command + targets, 'bazel-result.json', selected, cloud[index]))
    # Keep the hosted assignment and omit the full plan's diagnostics from the remote command.
    assignment = {key: hosted[key] for key in ('schema', 'mode', 'base_sha', 'head_sha', 'selected', 'deselect')}
    assignment['population'] = {'version': hosted['population']['version']}
    jobs.append(('hosted', 'step', ['bash', 'tools/ci/prequeue_hosted.sh', head, json.dumps(assignment)],
                 'hosted-result.json', sorted(files), False))
    print(f"{plan['selection']} ({', '.join(plan['reason'])}): {len(population)} targets, "
          f"{len(tests)} amd64 Bazel tests, {len(files)} hosted files", flush=True)
    return jobs


def prequeue_result_passed(receipt, mode, selected, base, head):
    if mode == 'step':
        coverage = receipt.get('execution_coverage', {})
        return (receipt.get('schema') == 'prismaquant.gate_result.v1'
                and (receipt['mode'], receipt['base_sha'], receipt['head_sha']) == ('full', base, head)
                and receipt['verdict'] == 'pass' and type(receipt['pytest_exit_code']) is int and receipt['pytest_exit_code'] == 0
                and sorted(receipt['files']) == selected
                and receipt.get('collection', {}).get('collection_failed') is False
                and isinstance(coverage.get('selected'), list)
                and coverage['selected'] == coverage.get('executed'))
    return (receipt['head'] == head and receipt['invocation']
            and type(receipt['returncode']) is int and receipt['returncode'] == 0
            and not receipt['cached_labels']
            and receipt['statuses'] == dict.fromkeys(selected, 'PASSED')
            and bazel_gate.complete_fresh_run(receipt, selected))


class Remote:
    def __init__(self, head, branch, output):
        self.head, self.branch, self.output = head, branch, output
        self.client = None

    def start(self, mode, command, cloud=False):
        if self.client is None:
            self.client = bbrun.connect()
        options = ['--full-history'] if mode == 'step' else ['--bazel-receipt', PROGRAM]
        options += ['--cloud'] if cloud else []
        args = bbrun.parse_args([mode, '--repo', URL, '--commit', self.head, '--branch', self.branch,
                                 '--timeout', '55', '--detach', *options, '--', *command])
        return bbrun.submit_run(self.client, args)

    def finish(self, name, invocation, filename):
        record = bbrun.wait(self.client, invocation, time.monotonic() + 60 * 60)
        if record is None:
            raise bbrun.RemoteError(f'BuildBuddy run {invocation} did not finish')
        code = bbrun.report(self.client, invocation, record, self.output / (name + '.log'),
                           deadline=time.monotonic() + 120, print_log=False)
        if code == 2 or record.get('invocationStatus') != 'COMPLETE_INVOCATION_STATUS':
            raise bbrun.RemoteError(f'BuildBuddy run {invocation} has unresolved execution')
        detail = bbrun.status(self.client, invocation, artifacts=True)
        if detail.get('commitSha') != self.head:
            raise bbrun.RemoteError(f'BuildBuddy run {invocation} has the wrong source head')
        evidence = [item['uri'] for item in detail['artifacts'] if item['name'] == filename]
        if len(evidence) != 1:
            raise bbrun.RemoteError(f'BuildBuddy run {invocation} did not publish {filename}')
        raw = bbrun.fetch_file(self.client, evidence[0])
        (self.output / filename.replace('.json', f'.{name}.json')).write_bytes(raw)
        return code, json.loads(raw)

    def cancel(self, invocation):
        source = URL, self.head

        def cancel_one(target):
            args = bbrun.parse_args(['cancel', target, '--expect-commit', self.head, '--expect-repo', URL])
            if target == invocation:
                return {0: 'terminal', 1: 'refused', 2: 'unconfirmed'}[bbrun.cancel(self.client, args)]
            # Bazel children own many actions. The runner's single-execution check cannot apply.
            def state():
                record = bazel_gate.cancellation_record(self.client, target, source=source)
                return bbrun.cancel_field(record, 'invocationStatus', 'invocation_status')

            before = state()
            if before == 'COMPLETE_INVOCATION_STATUS':
                return 'terminal'
            if before not in ('PARTIAL_INVOCATION_STATUS', 'DISCONNECTED_INVOCATION_STATUS'):
                return 'refused'
            self.client.call('CancelExecutions', {'invocation_id': target}, timeout=15, strict=True)
            return 'terminal' if state() == 'COMPLETE_INVOCATION_STATUS' else 'unconfirmed'

        return bazel_gate.cancel_tree(self.client, invocation, cancel_one, source=source)


def prequeue(base, head, output, remote, post):
    receipt = {'schema': 'prismaquant.prequeue.v1', 'base': base, 'head': head,
               'state': 'failure', 'runs': {}}
    runs, live = receipt['runs'], set()

    def start(mode, command, cloud=False):
        invocation = remote.start(mode, command, cloud)
        live.add(invocation)
        return invocation

    def finish(name, invocation, filename):
        result = remote.finish(name, invocation, filename)
        live.remove(invocation)
        return result

    try:
        runs['plan'] = {'invocation': start('step', ['python3', '-B', PROGRAM, 'plan', base, head])}
        code, plan = finish('plan', runs['plan']['invocation'], 'prequeue-plan.json')
        runs['plan']['exit_code'] = code
        if code:
            raise bbrun.RemoteError('Prequeue planning failed')
        jobs = plan_jobs(plan, base, head)
        receipt.update(selection=plan['selection'], reason=plan['reason'],
                       population=plan['architectures']['amd64']['population'])
        for name, mode, command, filename, selected, cloud in jobs:
            recorded = runs[name] = {'selected': selected, 'passed': False, 'cloud': cloud}
            try:
                recorded['invocation'] = start(mode, command, cloud)
            except ERRORS as error:
                recorded['error'] = str(error)
        for name, mode, command, filename, selected, _ in jobs:
            recorded = runs[name]
            if 'invocation' not in recorded:
                continue
            try:
                code, evidence = finish(name, recorded['invocation'], filename)
                recorded.update(exit_code=code, evidence=evidence,
                                passed=code == 0 and bool(prequeue_result_passed(evidence, mode, selected, base, head)))
                if mode != 'step':
                    executed = len(evidence['executed_by_label'])
                    print(f'{name}: Executed {executed} out of {len(selected)} tests', flush=True)
            except ERRORS as error:
                recorded['error'] = str(error)
        if all(runs[name]['passed'] for name, *_ in jobs):
            receipt['state'] = 'success'
    except ERRORS as error:
        receipt['error'] = str(error)
    finally:
        interrupted = sys.exc_info()[0] is not None
        cleanup_interrupt = None
        cleanup = receipt['cleanup'] = {}
        for invocation in sorted(live):
            try:
                result = remote.cancel(invocation)
                cleanup[invocation] = result
                if result.get('interrupted'):
                    cleanup_interrupt = KeyboardInterrupt()
                for target, outcome in result['outcomes'].items():
                    if outcome != 'terminal':
                        live.add(target)
                if result['children_verified'] and result['outcomes'][invocation] == 'terminal':
                    live.remove(invocation)
            except (Exception, SystemExit, KeyboardInterrupt) as error:
                if isinstance(error, KeyboardInterrupt):
                    cleanup_interrupt = error
                cleanup[invocation] = {'error': type(error).__name__, 'outcomes': {invocation: 'unconfirmed'}}
        receipt['unresolved'] = sorted(live)
        path = output / 'receipt.json'
        try:
            write_prequeue_json(path, receipt)
        except OSError:
            if not interrupted and cleanup_interrupt is None:
                raise
            print(f'Could not save cleanup receipt. Unresolved runs: {sorted(live)}', file=sys.stderr)
        if cleanup_interrupt is not None and not interrupted:
            raise cleanup_interrupt
    print(f'Prequeue receipt: {path}', flush=True)
    post(base, head, receipt['state'], runs.get('plan', {}).get('invocation'))
    return int(receipt['state'] != 'success')


def publish_status(base, head, state, invocation, *, dry_run):
    # Readers check the tested range against the PR's merge base.
    description = f'PrismaQuant merge gate selection {base[:12]}..{head[:12]}'
    if dry_run:
        print(f'Dry run: prequeue = {state} ({description})', flush=True)
        return
    command = ['gh', 'api', '--method', 'POST', f'repos/{REPO}/statuses/{head}',
               '-f', 'context=prequeue', '-f', 'state=' + state, '-f', 'description=' + description]
    if invocation:
        command += ['-f', 'target_url=https://app.buildbuddy.io/invocation/' + invocation]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] in ('bep', 'plan'):
        worker(*argv)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', help='Default: the merge base of --head and origin/main, which is the only accepted value.')
    parser.add_argument('--head', required=True)
    parser.add_argument('--branch', help='Remote ref containing the head SHA. Default: current branch.')
    parser.add_argument('--output', type=Path, help='New directory for the receipt and logs.')
    parser.add_argument('--dry-run', action='store_true', help='Run all tests and print the status without posting it.')
    args = parser.parse_args(argv)
    try:
        if (not re.fullmatch('[0-9a-f]{40}', args.head) or worktree_git('rev-parse', 'HEAD') != args.head
                or worktree_git('status', '--porcelain', '--untracked-files=no')):
            parser.error('Use a clean checkout of the full --head SHA')
        # A later ancestor would shrink the selection, so the queue's base is the only base.
        worktree_git('fetch', '-q', 'origin', 'main')
        base = worktree_git('merge-base', 'origin/main', args.head)
        if args.base not in (None, base):
            parser.error(f'--base must be {base}, the merge base of --head and origin/main')
        branch = args.branch or worktree_git('symbolic-ref', '--short', 'HEAD')
        if args.output is None:
            parent = Path(worktree_git('rev-parse', '--git-path', 'prequeue/' + args.head))
            parent.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(dir=parent))
        else:
            output = args.output.resolve()
            output.mkdir(parents=True)
        return prequeue(base, args.head, output, Remote(args.head, branch, output),
                        lambda *status: publish_status(*status, dry_run=args.dry_run))
    except ERRORS as error:
        print(f'Prequeue failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
