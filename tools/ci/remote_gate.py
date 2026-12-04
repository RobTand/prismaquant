#!/usr/bin/env python3
"""Remote Bazel requests and exact-run evidence for the PrismaQuant cutover."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prismaquant.digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex
from tools.ci import bazel_artifacts as artifacts
from tools.ci.bazel_artifacts import BuildBuddy, REFUSAL_DETAIL, RemoteError
from tools.ci.bazel_gate import GateError, aggregate_shards, check_partition, partition_digest

IMAGE = ('docker://gcr.io/flame-public/rbe-ubuntu24-04@sha256:'
         '5f0c01e5f6d79e58d7a996330de33aa38ce599bf8431eaf27521e7602daadf50')
SCHEMA = 'prismaquant.bazel-gate.v1'
RESULT = 'gate-result.json'
GIT_SHA = r'[0-9a-f]{40}'
POLL_RETRIES = 3
DONE = 'COMPLETE_INVOCATION_STATUS'
LOST = 'DISCONNECTED_INVOCATION_STATUS'
PARTIAL = 'PARTIAL_INVOCATION_STATUS'
RECONCILE_SECONDS = 10
RECONCILE_INTERVAL = 2


def _require_git_sha(value):
    if not isinstance(value, str) or not re.fullmatch(GIT_SHA, value):
        raise RemoteError('Gate revisions must be full lowercase Git SHAs')
    return value


def _batch_base(head_ref, head, body):
    def git(*args):
        return subprocess.run(['git', *args], capture_output=True)

    if not isinstance(head_ref, str) or '\0' in head_ref:
        raise RemoteError('Invalid Mergify note ref')
    ref = 'refs/notes/mergify/' + head_ref
    if git('check-ref-format', ref).returncode:
        raise RemoteError('Invalid Mergify note ref')
    metadata = None
    if git('fetch', '--no-tags', '--quiet', 'origin', f'+{ref}:{ref}').returncode == 0:
        note = git('notes', '--ref=' + ref, 'show', head)
        if note.returncode == 0:
            metadata = note.stdout.decode('utf-8')
    if metadata is None and isinstance(body, str):
        block = re.search(r'^```yaml[ \t]*\r?\n(.*?)^```[ \t]*\r?$', body, re.MULTILINE | re.DOTALL)
        metadata = block[1] if block else None
    # Mergify emits this scalar once, at the top level of its YAML mapping.
    values = re.findall(r'^checking_base_sha[ \t]*:(.*)$', metadata or '', re.MULTILINE)
    if len(values) == 1:
        match = re.fullmatch(rf"""[ \t]+(["']?)({GIT_SHA})\1[ \t]*\r?""", values[0])
        if match:
            return match[2]
    raise RemoteError('Invalid or missing Mergify checking_base_sha')


def resolve_git_refs(event, base_mode):
    """Select the base for the PR head that gate.yml checks out."""
    try:
        pr = event['pull_request']
        head = _require_git_sha(pr['head']['sha'])
        if base_mode == 'pr':
            return _require_git_sha(pr['base']['sha']), head
        if base_mode == 'batch':
            return _batch_base(pr['head']['ref'], head, pr.get('body')), head
    except (KeyError, TypeError) as error:
        raise RemoteError('Missing pull request refs') from error
    raise RemoteError('Unknown gate base mode')


@contextlib.contextmanager
def _evidence_phase(phase, invocation=None, artifact=None):
    try:
        yield
    except (RemoteError, OSError, ValueError, KeyError, TypeError, RuntimeError):
        print('Remote evidence refused at ' + phase, file=sys.stderr)
        if invocation:
            print('Private detail: BuildBuddy invocation ' + invocation
                  + (' artifact ' + artifact if artifact else ''), file=sys.stderr)
        raise


def run_request(args):
    if not args.base or not args.head:
        raise RemoteError('empty base or head: queue-aware refs are unavailable')
    command = ['tools/ci/bazel_selection.py', 'plan', '--mode', args.mode,
               '--base', args.base, '--head', args.head,
               '--branch', args.branch]
    return {'repo': args.repo, 'branch': args.branch, 'commit_sha': args.head,
            'steps': [{'run': 'python3 ' + shlex.join(command)}],
            'env': {'PYTHONDONTWRITEBYTECODE': '1'},
            'platform_properties': {
                'EstimatedCPU': '4', 'EstimatedMemory': '8GB', 'EstimatedFreeDiskBytes': '50GB',
                'container-image': IMAGE, 'workload-isolation-type': 'firecracker',
                'recycle-runner': 'true'},
            'timeout': f'{args.timeout}m', 'wait_until': 'STARTED'}


def shard_request(args, architecture, index, manifest_uri, manifest_sha256,
                  partition_sha256, *, require_execution=False, selection='impacted'):
    """One bounded runner drives remote actions for exactly one partition."""
    if (architecture not in ('amd64', 'arm64') or index < 0
            or selection not in ('impacted', 'irrelevant', 'fallback')):
        raise RemoteError('invalid shard partition')
    if (not manifest_uri.startswith('bytestream://')
            or any(not re.fullmatch('[0-9a-f]{64}', value)
                   for value in (manifest_sha256, partition_sha256))):
        raise RemoteError('invalid immutable shard manifest reference')
    request = run_request(args)
    manifest = {'mode': args.mode, 'base': args.base, 'head': args.head,
                'branch': args.branch, 'architecture': architecture, 'index': index,
                'manifest_uri': manifest_uri, 'manifest_sha256': manifest_sha256,
                'partition_sha256': partition_sha256,
                'require_execution': require_execution, 'selection': selection}
    request['steps'] = [{'run': 'python3 tools/ci/bazel_gate.py shard'}]
    request['env']['PQ_BAZEL_SHARD'] = json.dumps(manifest, separators=(',', ':'))
    # Each Run returns once queued; the controller awaits every shard's own completion.
    request['timeout'], request['wait_until'] = '55m', 'QUEUED'
    return request


def record_run(invocation):
    # A cancelled workflow kills this process. Its cleanup step reads the run IDs.
    if recorded := os.environ.get('REMOTE_SHARDS'):
        with open(recorded, 'a') as stream:
            stream.write(invocation + '\n')


def _check_poll_retries(retries):
    if type(retries) is not int or retries < 0:
        raise RemoteError('poll retries must be a non-negative integer')


def submit_shards(client, requests, head, *, concurrency=1, clock=time.monotonic,
                  sleep=time.sleep, poll_retries=POLL_RETRIES):
    """Retry failed polls within each batch without retrying shard runs."""
    _check_poll_retries(poll_retries)
    if type(concurrency) is not int or not 1 <= concurrency <= 6:
        raise RemoteError('shard concurrency must be between one and six')
    planned = [(request, json.loads(request['env']['PQ_BAZEL_SHARD']))
               for request in requests]
    if concurrency > 1 and (not planned or any(expected['mode'] != 'pr' for _, expected in planned)):
        raise RemoteError('concurrency above one is allowed only for a PR gate')
    fail_fast, results = any(expected['mode'] == 'pr' for _, expected in planned), []
    for start in range(0, len(planned), concurrency):
        pending, error = [], None
        poll_errors, reconcile = {}, {}
        batch = planned[start:start + concurrency]
        for request, expected in batch:
            try:
                shard = json.dumps({**expected, 'concurrent_shards': len(batch)}, separators=(',', ':'))
                environment = {**request['env'], 'PQ_BAZEL_SHARD': shard}
                response = client.call('Run', {**request, 'env': environment})
                invocation_id = response.get('invocationId', response.get('invocation_id'))
                if not invocation_id:
                    raise RemoteError('shard submission returned no acknowledgement ID')
                print('Remote Bazel shard: ' + invocation_id, flush=True)
                record_run(invocation_id)
                pending.append((invocation_id, expected, clock() + 58 * 60))
            except RemoteError as failure:
                error = failure
                break
        red = error is not None
        try:
            # Read each admitted run's own evidence as it ends. An error, or in a PR gate the first
            # shard that does not pass, ends the wait; the finally cancels every shard still pending.
            while pending and not (error or fail_fast and red):
                for item in list(pending):
                    invocation_id, expected, deadline = item
                    try:
                        with _evidence_phase('shard-await', invocation_id):
                            record = poll_invocation(client, invocation_id, deadline, clock=clock,
                                                     errors=poll_errors, retries=poll_retries,
                                                     reconcile=reconcile)
                        if record is None:
                            continue
                        pending.remove(item)
                        results.append(verify_shard_record(client, record, invocation_id,
                                                           expected, head))
                        red = red or results[-1]['verdict'] == 'fail'
                    except RemoteError as failure:  # a shard still pending gave no record: cancel it too
                        error, red = error or failure, True
                    if error or fail_fast and red:
                        break
                else:
                    if pending:
                        deadline = min(due for _, _, due in pending)
                        sleep(_next_poll(3, deadline, [reconcile[invocation_id] for invocation_id, _, _
                                                       in pending if invocation_id in reconcile], clock))
        finally:
            cancel_runs(client, [invocation_id for invocation_id, _, _ in pending])
        if error:
            raise error
        if fail_fast and red:
            break
    return results


def cancel_runs(client, invocation_ids):
    """Stop own admitted runs and their Bazel children, whose remote actions outlive a killed
    runner. Each cancel stands alone; a failed one names the run and never hides the verdict."""
    for invocation_id in invocation_ids:
        targets = [invocation_id]
        try:
            record = client.call('GetInvocation', {'selector': {'invocation_id': invocation_id},
                'include_child_invocations': True}, timeout=30)['invocation'][0]
            targets[:0] = [row['invocationId'] for row in record.get('childInvocations', [])]
        except (RemoteError, LookupError, TypeError):
            pass
        failed = []
        for target in targets:
            try:
                client.call('CancelExecutions', {'invocation_id': target}, timeout=60)
            except RemoteError:
                failed.append(target)
        print(('Remote Bazel run not cancelled: ' if failed else 'Remote Bazel run cancelled: ')
              + invocation_id, flush=True)


def run_manifest(client, args, manifest_uri, raw_manifest, *, inline_evidence=None,
                 clock=time.monotonic, sleep=time.sleep):
    """Validate every partition before submitting any run, then join own results."""

    with _evidence_phase('manifest-validate'):
        try:
            document = json.loads(raw_manifest)
            if (document['schema'] != 'prismaquant.bazel-shards.v1'
                    or args.mode not in ('pr', 'main')
                    or any(document[key] != getattr(args, key)
                           for key in ('mode', 'base', 'head'))
                    or document['selection'] not in ('impacted', 'fallback', 'irrelevant')):
                raise RemoteError('manifest has the wrong source, mode or schema')
            architectures = ('amd64', 'arm64') if args.mode == 'main' else ('amd64',)
            if set(document['architectures']) != set(architectures):
                raise RemoteError('manifest has the wrong architecture population')
            inline = document.get('inline', False)
            if (type(inline) is not bool or inline != (inline_evidence is not None)
                    or (inline and (args.mode != 'pr' or document['selection'] != 'impacted'
                        or len(document['architectures']['amd64']['shards']) != 1))):
                raise RemoteError('manifest has invalid inline execution evidence')
            if (not isinstance(document['scopes'], list)
                    or any(not isinstance(scope, str) for scope in document['scopes'])
                    or type(document['all_scopes']) is not bool
                    or not isinstance(document['reason'], list)):
                raise RemoteError('manifest has invalid scope evidence')
            for row in document['architectures'].values():
                population, tests, shards = (row[key] for key in ('population', 'tests', 'shards'))
                if (not isinstance(population, list) or not isinstance(tests, list)
                        or not isinstance(shards, list)
                        or any(not isinstance(label, str) for label in population + tests)
                        or len(population) != len(set(population))
                        or len(tests) != len(set(tests)) or not set(tests) <= set(population)):
                    raise RemoteError('manifest has an invalid build or test population')
                if population:
                    check_partition(population, shards)
                elif shards or tests or args.mode != 'pr' or document['selection'] == 'fallback':
                    raise RemoteError('manifest has an invalid empty population')
        except (ValueError, TypeError, AttributeError, KeyError, GateError) as error:
            raise RemoteError('invalid shard manifest') from error

    manifest_sha256 = bytes_sha256hex(raw_manifest)
    results = {}
    concurrency = 6 if args.mode == 'pr' else 1
    for architecture in architectures:
        row = document['architectures'][architecture]
        if not row['population']:
            results[architecture] = {'verdict': 'skipped', 'shards': [],
                'executed_test_actions': 0, 'budget_warnings': [], 'error': None}
            continue
        if inline:
            shard, record, invocation = inline_evidence
            expected = {'mode': args.mode, 'base': args.base, 'architecture': architecture, 'index': 0,
                        'manifest_sha256': manifest_sha256,
                        'partition_sha256': partition_digest(row['shards'][0])}
            with _evidence_phase('shard-validate', invocation):
                records = [verify_shard_result(record, invocation, expected, shard)]
        else:
            requests = [shard_request(args, architecture, index, manifest_uri,
                manifest_sha256, partition_digest(labels), require_execution=args.mode == 'main',
                selection=document['selection']) for index, labels in enumerate(row['shards'])]
            records = submit_shards(client, requests, args.head, concurrency=concurrency,
                                    clock=clock, sleep=sleep)
        with _evidence_phase('shard-validate'):
            try:
                results[architecture] = aggregate_shards(row['population'], row['shards'],
                    records, require_execution=args.mode == 'main', test_population=row['tests'])
            except (GateError, KeyError, TypeError) as error:
                raise RemoteError('shard evidence does not cover its manifest') from error
            if inline and results[architecture]['verdict'] != records[0]['verdict']:
                raise RemoteError('inline shard verdict does not match its outcomes')
    verdicts = {result['verdict'] for result in results.values()}
    return {'schema': SCHEMA, 'mode': args.mode, 'base': args.base, 'head': args.head,
            'selection': document['selection'], 'scopes': document['scopes'],
            'all_scopes': document['all_scopes'], 'reason': document['reason'],
            'tests': {architecture: len(row['tests']) for architecture, row in document['architectures'].items()},
            'manifest_sha256': manifest_sha256, 'architectures': results,
            'verdict': 'fail' if 'fail' in verdicts else 'pass' if 'pass' in verdicts else 'skipped',
            'budget_warnings': [warning for result in results.values()
                                for warning in result['budget_warnings']]}


def run_gate(client, args, *, clock=time.monotonic, sleep=time.sleep):
    """Read this planner's complete, source-bound manifest before any test Run."""
    response = client.call('Run', run_request(args))
    invocation = response.get('invocationId', response.get('invocation_id'))
    if not invocation:
        raise RemoteError('plan submission returned no acknowledgement ID')
    print('Remote Bazel plan: ' + invocation, flush=True)
    record = None
    try:
        with _evidence_phase('plan-await', invocation, REFUSAL_DETAIL):
            record_run(invocation)
            record = await_invocation(client, invocation, clock() + args.timeout * 60,
                                      interval=2, clock=clock, sleep=sleep)
    finally:
        if record is None:
            cancel_runs(client, [invocation])
    with _evidence_phase('plan-validate', invocation):
        if record.get('commitSha') != args.head:
            raise RemoteError('plan runner has the wrong source head')
        artifacts = {}
        for name in (RESULT, 'shard-manifest.json'):
            rows = [row for row in record.get('artifacts', []) if row.get('name') == name]
            if (len(rows) != 1 or not isinstance(rows[0].get('uri'), str)
                    or not rows[0]['uri'].startswith('bytestream://')):
                raise RemoteError('plan has no unique own ' + name + ' artifact')
            artifacts[name] = rows[0]['uri']
    with _evidence_phase('plan-fetch', invocation):
        receipt_raw = client.call('GetFile', {'uri': artifacts[RESULT]}, raw=True)
        raw = client.call('GetFile', {'uri': artifacts['shard-manifest.json']}, raw=True)
    with _evidence_phase('plan-validate', invocation):
        receipt = parse_result(receipt_raw, args.head)
        inline_evidence = None
        try:
            manifest = json.loads(raw)
            inline = 'inline_shard' in receipt
            if (receipt.get('operation') != 'plan' or receipt.get('error')
                    or manifest.get('inline', False) is not inline
                    or receipt.get('verdict') not in (('pass', 'fail') if inline else ('pass',))
                    or (receipt['verdict'] == 'pass') != succeeded(record)
                    or receipt.get('mode') != args.mode or receipt.get('base') != args.base
                    or receipt.get('manifest_sha256') != bytes_sha256hex(raw)
                    or any(receipt.get(key) != manifest[key] for key in (
                        'mode', 'base', 'head', 'selection', 'scopes', 'all_scopes',
                        'reason', 'hosted', 'hosted_arm64'))):
                raise RemoteError('plan receipt does not match its source and manifest')
            if inline:
                shard = _validate_result(receipt['inline_shard'], args.head)
                if shard['verdict'] != receipt['verdict']:
                    raise RemoteError('inline shard verdict does not match its plan receipt')
                inline_evidence = (shard, record, invocation)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise RemoteError('plan manifest is unavailable or malformed') from None
    result = run_manifest(client, args, artifacts['shard-manifest.json'], raw,
                          inline_evidence=inline_evidence, clock=clock, sleep=sleep)
    result.update({'plan_invocation': invocation, 'hosted': manifest['hosted'],
                   'hosted_arm64': manifest['hosted_arm64']})
    return result


def verify_shard_record(client, record, invocation_id, expected, head):
    with _evidence_phase('shard-validate', invocation_id):
        artifacts = [row for row in record.get('artifacts', []) if row.get('name') == RESULT]
        if len(artifacts) != 1:
            raise RemoteError('shard has no unique own result artifact')
    with _evidence_phase('shard-fetch', invocation_id):
        raw = client.call('GetFile', {'uri': artifacts[0]['uri']}, raw=True)
    with _evidence_phase('shard-validate', invocation_id):
        result = parse_result(raw, head)
        return verify_shard_result(record, invocation_id, expected, result)


def verify_shard_result(record, invocation_id, expected, result):
    if type(result.get('index')) is not int or any(result.get(key) != expected[key] for key in (
            'architecture', 'index', 'manifest_sha256', 'partition_sha256')):
        raise RemoteError('shard result has the wrong partition')
    targets = result.get('targets')
    if (not isinstance(targets, list) or not targets
            or any(not isinstance(label, str) for label in targets)
            or partition_digest(targets) != expected['partition_sha256']):
        raise RemoteError('shard result has the wrong partition population')
    if result.get('base') != expected['base']:
        raise RemoteError('shard result has the wrong source base')
    if result['mode'] != expected['mode'] or result.get('error'):
        raise RemoteError('shard result does not establish its requested mode')
    if not succeeded(record) and result['verdict'] != 'fail':
        raise RemoteError(f'remote run {invocation_id} failed')
    return {**result, 'runner_invocation': invocation_id,
            'invocation_status': record['invocationStatus']}


def succeeded(record):
    code = record.get('bazelExitCode', record.get('bazel_exit_code'))
    return (record.get('invocationStatus') == DONE
            and record.get('success') is True and code in (None, 0, 'OK', 'SUCCESS'))


def _execution_failure(reply, invocation_id):
    """Name the failure that this run's one completed RemoteBazelRun execution proves, or None."""
    rows = (reply.get('execution') if isinstance(reply, dict) and not reply.get('nextPageToken')
            and not reply.get('next_page_token') else None)
    row = rows[0] if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) else {}
    execution_id, status = row.get('executionId'), row.get('status', {})
    if (row.get('actionMnemonic') != 'RemoteBazelRun' or row.get('stage') not in ('COMPLETED', 4)
            or not isinstance(execution_id, str) or not execution_id.strip()
            or any(row.get(key, invocation_id) != invocation_id for key in ('invocationId', 'invocation_id'))):
        return None
    code, exit_code = status.get('code', 0) if isinstance(status, dict) else None, row.get('exitCode', 0)
    if type(code) is not int or type(exit_code) is not int:
        return None
    if code:
        return 'invocation cancelled' if code == 1 else f'RPC status {code}'
    return f'exit code {exit_code}' if exit_code else None


def poll_invocation(client, invocation_id, deadline, *, clock=time.monotonic, errors=None, retries=0,
                    reconcile=None):
    """Return the run's terminal record, or None when the caller should poll again.

    Without reconcile, a disconnect fails at once. With it, the first disconnect opens the run's one
    window, reconcile[id] = [until, open]. A partial status closes it; a later disconnect reopens it."""
    window = None if reconcile is None else reconcile.get(invocation_id)

    def bounded():
        if (left := window[0] - clock()) <= 0:
            raise RemoteError(f'remote run {invocation_id} disconnected')
        return {'timeout': min(left, RECONCILE_INTERVAL)}

    reconciling = bool(window and window[1])
    timeout = bounded() if reconciling else {}
    try:
        response = client.call('GetInvocation', {'selector': {'invocation_id': invocation_id},
                                                 'include_artifacts': True}, **timeout)
    except RemoteError:
        if not reconciling:  # A blip during reconciliation waits for the window.
            if errors is None or retries <= 0:
                raise
            errors[invocation_id] = errors.get(invocation_id, 0) + 1
            if errors[invocation_id] > retries or clock() >= deadline:
                raise
            return None
        response = {}
    else:
        if errors is not None:
            errors[invocation_id] = 0
    records = response.get('invocation', [])
    if len(records) > 1:
        raise RemoteError('remote run evidence is ambiguous')
    record = records[0] if records else {}
    identities = {record.get('invocationId'), record.get('invocation_id'), record.get('id', {}).get('invocationId')}
    if record and identities - {None} != {invocation_id}:
        raise RemoteError('remote run evidence has the wrong invocation ID')
    status = record.get('invocationStatus')
    if status == DONE:
        return record
    if status == LOST:
        if reconcile is None:
            raise RemoteError(f'remote run {invocation_id} disconnected')
        window = reconcile.setdefault(invocation_id, [min(deadline, clock() + RECONCILE_SECONDS), True])
        window[1] = True
    elif status == PARTIAL and window:
        window[1] = False
    if window and window[1]:
        timeout = bounded()
        try:
            evidence = client.call('GetExecution', {'execution_lookup': {'invocation_id': invocation_id}},
                                   **timeout)
        except RemoteError:
            evidence = {}
        if failure := _execution_failure(evidence, invocation_id):
            raise RemoteError(f'remote run {invocation_id} disconnected: {failure}')
    elif clock() >= deadline:
        raise RemoteError(f'remote run {invocation_id} did not finish before its deadline')
    return None


def _next_poll(seconds, deadline, windows, clock):
    """Wait a normal interval, but never past the deadline or an open window's next poll."""
    now = clock()
    return max(0, min(seconds, deadline - now,
                      *(min(RECONCILE_INTERVAL, until - now) for until, open_ in windows if open_)))


def await_invocation(client, invocation_id, deadline, *, interval=15,
                     clock=time.monotonic, sleep=time.sleep, retries=POLL_RETRIES):
    _check_poll_retries(retries)
    errors, reconcile = {}, {}
    while (record := poll_invocation(client, invocation_id, deadline, clock=clock, errors=errors,
                                     retries=retries, reconcile=reconcile)) is None:
        sleep(_next_poll(interval, deadline, reconcile.values(), clock))
    return record


def parse_result(raw, head):
    if raw is None:
        raise RemoteError(f'remote run left no {RESULT}')
    try:
        result = json.loads(raw)
    except (ValueError, TypeError):
        raise RemoteError(f'{RESULT} is not valid JSON') from None
    return _validate_result(result, head)


def _validate_result(result, head):
    if not isinstance(result, dict) or result.get('schema') != SCHEMA or result.get('head') != head:
        raise RemoteError(f'{RESULT} has the wrong schema or head')
    if result.get('mode') not in ('pr', 'main'):
        raise RemoteError(f'{RESULT} has no valid mode')
    if not result.get('error') and result['mode'] == 'pr' and result.get('verdict') not in (
            'pass', 'fail', 'skipped'):
        raise RemoteError(f'{RESULT} has no valid test verdict')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    refs = modes.add_parser('git-refs', help='Resolve the base and head for a PR gate')
    refs.add_argument('--event', type=Path, required=True)
    refs.add_argument('--base-mode', choices=('pr', 'batch'), required=True)
    gate = modes.add_parser('pr', aliases=['main'])
    gate.add_argument('--base', required=True)
    gate.add_argument('--head', required=True)
    gate.add_argument('--branch', required=True)
    gate.add_argument('--repo', default='https://github.com/RobTand/prismaquant')
    gate.add_argument('--timeout', type=int, default=55, choices=range(1, 56))
    gate.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == 'git-refs':
        try:
            base, head = resolve_git_refs(json.loads(args.event.read_bytes()), args.base_mode)
            lines = f'base={base}\nhead={head}\n'
            if output := os.environ.get('GITHUB_OUTPUT'):
                with Path(output).open('a') as stream:
                    stream.write(lines)
            print(lines, end='')
            return 0
        except RemoteError as error:
            print(error, file=sys.stderr)
        except (OSError, ValueError):
            print('Cannot read or publish gate refs', file=sys.stderr)
        return 1
    upload = args.output
    phase = 'upload-precondition'
    try:
        _require_git_sha(args.base)
        _require_git_sha(args.head)
        upload.mkdir(parents=True, exist_ok=True)
        if upload.is_symlink() or list(upload.iterdir()):
            raise RemoteError('controller upload directory is not empty')
        phase = 'scanner-runtime'
        artifacts.require_scan_python()
        phase = 'remote-evidence'
        result = run_gate(BuildBuddy(os.environ.get('BUILDBUDDY_API_KEY')), args)
        keys = ['BUILDBUDDY_API_KEY'] + [name for name in (
            'GITHUB_TOKEN', 'MERGIFY_TOKEN') if os.environ.get(name)]
        phase = 'publication'
        artifacts.publish_json(upload, {
            'result.json': DIRECT_ASCII_SPACED_LAX.encoded(result) + b'\n'}, keys)
        if output := os.environ.get('GITHUB_OUTPUT'):
            with Path(output).open('a') as stream:
                stream.write('scopes_ready=true\n')
        if summary := os.environ.get('GITHUB_STEP_SUMMARY'):
            with Path(summary).open('a') as stream:
                stream.write('Bazel verdict: ' + result['verdict'] + '\n\n')
                stream.write(f"Selection: {result['selection']}, " + ', '.join(
                    f'{count} tests on {architecture}' for architecture, count in result['tests'].items()) + '\n\n')
                stream.write('Budget warnings: ' + str(len(result['budget_warnings'])) + '\n')
        if result['verdict'] == 'fail':
            for architecture, record in result['architectures'].items():
                for shard in record['shards']:
                    for label in shard['failed']:
                        print('::error::failed test ' + label + ' on ' + architecture)
                        # A fixed prefix keeps test output from reading as a workflow command.
                        for line in shard['excerpts'].get(label, '').splitlines():
                            print('| ' + line)
        return 0 if result['verdict'] in ('pass', 'skipped') else 1
    except (RemoteError, RuntimeError, OSError, ValueError, KeyError, TypeError):
        if upload.is_symlink():
            upload.unlink()
        elif upload.exists():
            shutil.rmtree(upload)
        upload.mkdir(parents=True, exist_ok=True)
        print('Remote gate refused at ' + phase + '; upload refused', file=sys.stderr)
        return 75


if __name__ == '__main__':
    raise SystemExit(main())
