"""Read private Bazel evidence for the cutover's per-architecture records."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import argparse
import errno
import io
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
from statistics import median
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.parse import unquote, urlsplit
from urllib.error import HTTPError, URLError
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci import bazel_artifacts as artifacts
from prismaquant.digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex, text_sha256hex

SCHEMA = 'prismaquant.bazel-gate.v1'
NONHERMETIC = Path(__file__).resolve().parents[2] / 'tools/bazel/nonhermetic.bzl'
EXCERPT_LABELS, EXCERPT_BYTES, EXCERPT_READ = 5, 4096, 1 << 20
BAZEL_ERROR_CLASS = re.compile(
    r'\b(?:CANCELLED|UNKNOWN|INVALID_ARGUMENT|DEADLINE_EXCEEDED|NOT_FOUND|ALREADY_EXISTS|'
    r'PERMISSION_DENIED|RESOURCE_EXHAUSTED|FAILED_PRECONDITION|ABORTED|OUT_OF_RANGE|'
    r'UNIMPLEMENTED|INTERNAL|UNAVAILABLE|DATA_LOSS|UNAUTHENTICATED|'
    r'Build did NOT complete successfully|Server terminated abruptly|Bazel ran out of memory and crashed)\b')
# dl380g10 has 40 physical cores; the rest of the host uses some (Fleet lead 3, 2026-11-19: load1 101 at 52 actions).
AMD64_TASK_BUDGET = 36
# BuildBuddy's free cloud x64 executors: 16 of their 20 cores.
CLOUD_TASK_BUDGET = 16
# bbrun.pool_headers(cloud=True); tests/test_prequeue.py keeps the two equal.
CLOUD_HEADERS = ['--remote_exec_header=x-buildbuddy-platform.use-self-hosted-executors=false',
                 '--remote_exec_header=x-buildbuddy-platform.Pool=default']
# Pool throughput in gate_durations.json seconds per wall second, keyed by cloud: each pool's estimated seconds
# over its median shard wall time, with all six shards concurrent at 8 cloud and 9 self-hosted jobs (fallback
# prequeue Flux f7FLKbXEJGF, 2026-12-09 04:31-05:13Z): cloud x64 25,029.7 s in 587.4 s; selfhosted-amd64
# 10,319.5 s in 2,410.9 s.
POOL_RATES = {True: 25029.7 / 587.4, False: 10319.5 / 2410.9}


def cloud_shard(index, count):
    """The lowest third of an amd64 PR run's shards, at least one, runs on cloud x64."""
    return 0 <= index < max(1, count // 3)


def pool_jobs(cloud, peers):
    """Concurrent shards of one pool share its task budget, with at most 16 jobs for each shard."""
    if peers < 1:
        raise GateError('a pool needs at least one shard')
    return max(1, min(16, (CLOUD_TASK_BUDGET if cloud else AMD64_TASK_BUDGET) // peers))


class GateError(RuntimeError):
    """The gate cannot establish complete build or test evidence."""


class ShardEvidenceError(GateError):
    """A fixed diagnostic identity, separate from private exception details."""

    def __init__(self, phase, category):
        super().__init__('shard evidence unavailable at ' + phase)
        self.phase, self.category = phase, category
        self.inventory_progress = None
        self.dns_detail = None
        self.bazel_exit = None
        self.error_classes = ()


def refusal_category(error):
    category = 'runtime'
    for _ in range(8):
        if isinstance(error, TimeoutError) or (
                isinstance(error, URLError) and isinstance(error.reason, TimeoutError)):
            return 'timeout'
        if isinstance(error, HTTPError):
            return {403: 'http-403', 404: 'http-404', 429: 'http-429'}.get(
                error.code, 'http-server' if 500 <= error.code < 600 else 'http')
        if isinstance(error, ssl.SSLCertVerificationError):
            return 'ssl-certificate'
        if isinstance(error, ssl.SSLEOFError):
            return 'ssl-eof'
        if isinstance(error, ssl.SSLError):
            return 'ssl-protocol'
        if isinstance(error, socket.gaierror):
            return 'network-dns'
        if isinstance(error, FileNotFoundError):
            return 'missing-file'
        if isinstance(error, PermissionError):
            return 'permission'
        if isinstance(error, json.JSONDecodeError):
            return 'invalid-json'
        if isinstance(error, zipfile.BadZipFile):
            return 'invalid-zip'
        if isinstance(error, OSError):
            known = {
                errno.EISDIR: 'io-directory', errno.ELOOP: 'io-symlink-loop',
                errno.ENOSPC: 'io-no-space', errno.EMFILE: 'io-fd-limit',
                errno.ENFILE: 'io-fd-limit', errno.ENOMEM: 'io-resource-limit',
                errno.ESTALE: 'io-stale', errno.EIO: 'io-device',
                errno.ECONNRESET: 'network-reset', errno.ECONNREFUSED: 'network-refused',
                errno.ECONNABORTED: 'network-aborted', errno.EPIPE: 'network-broken-pipe',
                errno.ENETUNREACH: 'network-unreachable', errno.EHOSTUNREACH: 'network-unreachable',
            }.get(error.errno)
            if known:
                return known
            category = 'io'
        elif isinstance(error, (GateError, ValueError, TypeError, KeyError, AttributeError)):
            category = 'invalid-evidence'
        reason = error.reason if isinstance(error, URLError) else None
        error = reason if isinstance(reason, BaseException) else error.__cause__ or error.__context__
        if error is None:
            break
    return category


@contextmanager
def evidence_phase(phase):
    try:
        yield
    except ShardEvidenceError:
        raise
    except (GateError, ValueError, TypeError, KeyError, AttributeError, OSError,
            RuntimeError, zipfile.BadZipFile) as error:
        raise ShardEvidenceError(phase, refusal_category(error)) from None


def hosted_assignment(plan, architecture, table):
    """Narrow the full hosted plan to the files nonhermetic.bzl routes to this hosted lane."""
    tag = {'amd64': '"hosted"', 'arm64': '"hosted-arm64"'}.get(architecture)
    paths = {label[2:].replace(':', '/') + '.py' for label, tags in
             re.findall(r'"(//tests:[\w/]+)": struct\(\s*tags = \[([^\]]*)\]', table) if tag and tag in tags}
    rows = {row['path']: row for row in plan['selected']}
    if not paths or not paths <= rows.keys():
        raise GateError('hosted lane is empty or outside the existing test population')
    return {**plan, 'selected': [rows[path] for path in sorted(paths)],
            'deselect': [node for node in plan['deselect'] if node.split('::', 1)[0] in paths]}


def estimated_test_durations(tests, durations):
    measured = {label: seconds for label, seconds in (durations or {}).items()
                if label in tests and seconds > 0}
    if not measured:
        return {}
    default = median(measured.values())
    return {label: measured.get(label, default) for label in tests}


def partition_population(population, *, shard_count=8, tests=None, durations=None, cloud=False):
    """Balance measured test time when available, otherwise stride by count.

    Each shard runs at its pool's rate divided among that pool's shards. Longest first, each
    test goes to the shard that would finish it first, so cloud x64 takes the longest tests."""
    labels = sorted(set(population))
    if not labels:
        raise GateError('full population is empty')
    if shard_count < 1:
        raise GateError('partition needs a positive shard count')
    count = min(shard_count, len(labels))
    if tests is None:
        shards = [labels[index::count] for index in range(count)]
    else:
        tests = set(tests)
        if not tests <= set(labels):
            raise GateError('test population is outside the queried build population')
        # Tests and their libraries often alternate in label order. Striding
        # that order as one list can put all tests into a single shard.
        shards = [[] for _ in range(count)]
        estimated = estimated_test_durations(tests, durations)
        if estimated:
            pools = [cloud and cloud_shard(index, count) for index in range(count)]
            speeds = [POOL_RATES[pool] / pools.count(pool) for pool in pools]
            loads = [0] * count
            ordered = sorted(tests, key=lambda label: (-estimated[label], label))
            for position, label in enumerate(ordered):
                # The last tests fill empty shards, so a slow pool's shard is never left without work.
                empty = [index for index in range(count) if not shards[index]]
                index = min(empty if len(ordered) - position <= len(empty) else range(count), key=lambda index: (
                    (loads[index] + estimated[label]) / speeds[index], len(shards[index]), index))
                shards[index].append(label)
                loads[index] += estimated[label]
            for label in sorted(set(labels) - tests):
                index = min(range(count), key=lambda index: (len(shards[index]), index))
                shards[index].append(label)
        else:
            for index, label in enumerate(sorted(tests) + sorted(set(labels) - tests)):
                shards[index % count].append(label)
        shards = [sorted(shard) for shard in shards]
    check_partition(labels, shards)
    return shards


def check_partition(population, shards):
    counts = Counter(label for shard in shards for label in shard)
    if (not shards or any(not shard for shard in shards)
            or counts != Counter(set(population))):
        raise GateError('partition does not cover the queried population exactly once')


def aggregate_shards(population, shards, records, *, require_execution=False,
                     test_population=None):
    """Every planned shard needs its own complete invocation and exact test evidence."""
    check_partition(population, shards)
    tests = set(population if test_population is None else test_population)
    if not tests <= set(population):
        raise GateError('test population is outside the queried build population')
    indexes = Counter(record['index'] for record in records)
    if max(indexes.values(), default=0) > 1 or not set(indexes) <= set(range(len(shards))):
        raise GateError('missing or duplicate shard records')
    results = []
    for record in sorted(records, key=lambda record: record['index']):
        if record['invocation_status'] != 'COMPLETE_INVOCATION_STATUS':
            raise GateError('shard invocation is incomplete or disconnected')
        run = record['run']
        selected_tests = set(shards[record['index']]) & tests
        # A stopped shard has no status for tests it did not run; those count as not passed.
        if (not isinstance(run['statuses'], dict) or type(run['returncode']) is not int
                or not isinstance(run['executed_by_label'], dict)
                or not set(run['statuses']) <= selected_tests):
            raise GateError('shard evidence has a different test population')
        result = architecture_result(selected_tests, run,
                                     budget_warnings=record['budget_warnings'])
        excerpts = record.get('excerpts', {})
        if (not isinstance(excerpts, dict) or not set(excerpts) <= set(result['failed'])
                or (record.get('mode') != 'main' and len(excerpts) > EXCERPT_LABELS)
                or any(type(text) is not str or len(text.encode()) > EXCERPT_BYTES
                       or any(inert(line) != line for line in text.split('\n'))
                       for text in excerpts.values())):
            raise GateError('shard failure excerpts are malformed')
        results.append({**result, 'excerpts': excerpts})
    executed = sum(result['executed_test_actions'] for result in results)
    missing_execution = require_execution and executed == 0
    failed = any(result['verdict'] == 'fail' for result in results)
    if len(indexes) != len(shards) and not failed:
        raise GateError('missing or duplicate shard records')
    return {'verdict': 'fail' if missing_execution or failed else 'pass',
            'shards': results,
            'executed_test_actions': executed,
            'error': 'architecture ran no test actions' if missing_execution else None,
            'budget_warnings': [warning for result in results for warning in result['budget_warnings']]}


def cancellation_record(client, invocation, *, children=False, source=None):
    """Bind the lookup to one acknowledged invocation before following any child IDs."""
    request = {'selector': {'invocation_id': invocation}, 'include_child_invocations': children}
    response = client.call('GetInvocation', request, timeout=15, **({'strict': True} if source else {}))
    if response.get('nextPageToken') or response.get('next_page_token'):
        raise GateError('incomplete invocation evidence')
    record, = response['invocation']
    identities = {row[key] for row in (record, record.get('id', {}))
                  for key in ('invocationId', 'invocation_id') if key in row}
    if identities != {invocation}:
        raise GateError('wrong invocation identity')
    if source:
        for field, alias, value in (('repoUrl', 'repo_url', source[0]), ('commitSha', 'commit_sha', source[1])):
            if {record[k] for k in (field, alias) if k in record} != {value}:
                raise GateError('wrong invocation source')
    return record


def cancel_tree(client, invocation, cancel, *, source=None):
    """Cancel each known child once before its runner. Track discovery failures separately."""
    outcomes = {}
    discovered = interrupted = False
    try:
        record = cancellation_record(client, invocation, children=True, source=source)
        children = record.get('childInvocations', record.get('child_invocations', []))
        if not isinstance(children, list) or ('child_invocations' in record and children != record['child_invocations']):
            raise GateError('ambiguous child list')
        for child in children:
            target = child.get('invocationId', child.get('invocation_id'))
            if (not isinstance(target, str) or not target or target == invocation
                    or child.get('invocation_id', target) != target):
                raise GateError('invalid child identity')
            outcomes[target] = 'unconfirmed'
        discovered = True
    except KeyboardInterrupt:
        interrupted = True
    except (Exception, SystemExit):
        pass
    outcomes[invocation] = 'unconfirmed'
    for target in outcomes:
        try:
            outcomes[target] = cancel(target)
        except KeyboardInterrupt:
            interrupted = True
        except (GateError, SystemExit):
            outcomes[target] = 'refused'
        except Exception:
            pass
    return {'children_verified': discovered, 'outcomes': outcomes, 'interrupted': interrupted}


def bep_run(text, *, returncode):
    statuses, executed, cached = {}, set(), set()
    expected, fresh = {}, {}
    invocation = None
    try:
        for line in text.splitlines():
            event = json.loads(line)
            identity = event.get('id', {})
            if 'started' in identity:
                invocation = event.get('started', {}).get('uuid')
            summary = identity.get('testSummary')
            if summary:
                label = summary['label']
                detail = event.get('testSummary', {})
                status = detail.get('overallStatus', 'NO_STATUS')
                # Bazel encodes an unsharded test as zero shards and omits zero protobuf fields.
                runs, shards = detail.get('runCount'), detail.get('shardCount', 0)
                if (label in expected or type(runs) is not int or runs < 1
                        or type(shards) is not int or shards < 0
                        or detail.get('totalNumCached')
                        or detail.get('totalRunCount', runs * (shards or 1)) != runs * (shards or 1)
                        or detail.get('attemptCount', 1) not in (1, runs)):
                    expected[label] = None
                else:
                    expected[label] = [runs, shards or 1]
                # Conflicting terminal records cannot erase an observed failure.
                if statuses.get(label, 'PASSED') == 'PASSED':
                    statuses[label] = status
            result = identity.get('testResult')
            if result:
                evidence = event.get('testResult', {})
                # A test that ran and failed is named even when a stopped run left it no summary.
                label, status = result['label'], evidence.get('status', 'NO_STATUS')
                if status not in ('PASSED', 'NO_STATUS') and statuses.get(label, 'PASSED') == 'PASSED':
                    statuses[label] = status
                if evidence.get('cachedLocally') or evidence.get('executionInfo', {}).get('cachedRemotely'):
                    cached.add(label)
                else:
                    run, shard, attempt = result.get('run'), result.get('shard', 0), result.get('attempt')
                    if status != 'NO_STATUS':
                        executed.add((label, run, shard, attempt))
                    # Output-only events are not passes. They cannot supply prequeue evidence.
                    if status == 'PASSED':
                        fresh.setdefault(label, []).append([run, shard, attempt])
                    else:
                        expected[label] = None
    except (ValueError, TypeError, AttributeError, KeyError):
        raise GateError('Bazel build events are malformed or incomplete') from None
    counts = dict(Counter(row[0] for row in executed))
    return {'statuses': statuses, 'invocation': invocation, 'returncode': returncode,
            'executed_test_actions': len(executed), 'executed_by_label': counts,
            'cached_labels': sorted(cached), 'expected_by_label': expected, 'fresh_passes': fresh}


def complete_fresh_run(receipt, selected):
    expected, fresh = receipt.get('expected_by_label'), receipt.get('fresh_passes')
    counts = receipt['executed_by_label']
    if any(not isinstance(field, dict) or field.keys() != set(selected) for field in (counts, expected, fresh)):
        return False
    for label, shape in expected.items():
        if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
            return False
        runs, shards = shape
        rows = fresh[label]
        if (type(counts[label]) is not int or counts[label] != runs * shards
                or not isinstance(rows, list) or len(rows) != counts[label]
                or any(not isinstance(row, list) or len(row) != 3 or any(type(n) is not int for n in row)
                       for row in rows)):
            return False
        for index, (run, shard, attempt) in enumerate(sorted(rows)):
            if (run, shard, attempt) != (index // shards + 1, index % shards + 1, 1):
                return False
    return True


def architecture_result(population, run, *, budget_warnings=(), require_execution=False):
    failed = sorted(label for label in population if run['statuses'].get(label) != 'PASSED')
    ran = [label for label in failed if run['statuses'].get(label, 'NO_STATUS') != 'NO_STATUS']
    if failed and not ran and run['returncode'] not in (0, 1, 3):  # 1: build failed, 3: tests failed
        raise GateError(f"Bazel exited {run['returncode']} before {len(failed)} selected tests had a result")
    executed = sum(run['executed_by_label'].get(label, 0) for label in population)
    missing_execution = require_execution and executed == 0
    if failed or run['returncode'] or missing_execution:
        verdict = 'fail'
    else:
        verdict = 'pass' if population else 'skipped'
    return {'verdict': verdict, 'failed': ran or failed, 'invocation': run['invocation'],
            'bazel_exit_code': run['returncode'], 'executed_test_actions': executed,
            'budget_warnings': list(budget_warnings),
            'error': 'architecture ran no test actions' if missing_execution else None}


def partition_digest(targets):
    return text_sha256hex('\n'.join(targets) + '\n')


def load_shard_manifest(reference, fetch):
    """Resolve a compact immutable reference before admitting any Bazel command."""
    try:
        raw = fetch(reference['manifest_uri'])
        if bytes_sha256hex(raw) != reference['manifest_sha256']:
            raise GateError('shard manifest digest does not match its reference')
        document = json.loads(raw)
        if (document['schema'] != 'prismaquant.bazel-shards.v1'
                or any(document[key] != reference[key] for key in ('mode', 'base', 'head'))):
            raise GateError('shard manifest has the wrong source or schema')
        if document.get('inline', False) is not False:
            raise GateError('inline manifest cannot start a child shard')
        architecture = document['architectures'][reference['architecture']]
        population, tests, shards = (architecture[key] for key in ('population', 'tests', 'shards'))
        if (len(population) != len(set(population)) or not set(tests) <= set(population)):
            raise GateError('shard manifest has an invalid build or test population')
        check_partition(population, shards)
        index = reference['index']
        if type(index) is not int or not 0 <= index < len(shards):
            raise GateError('shard manifest has no requested partition')
        targets = shards[index]
        if partition_digest(targets) != reference['partition_sha256']:
            raise GateError('shard manifest partition digest does not match')
        return {**reference, 'targets': targets, 'tests': sorted(set(targets) & set(tests)), 'shards': len(shards)}
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise GateError('shard manifest is malformed or unavailable') from None


def inventory_evidence(text, fetch):
    """Read Python node receipts from only the output URIs in this run's BEP."""
    sources, nodes, warnings = {}, {}, []
    with evidence_phase('inventory-bep-parse'):
        for line in text.splitlines():
            event = json.loads(line)
            for output in event.get('testResult', {}).get('testActionOutput', []):
                name = output.get('name')
                if name in ('test.outputs__outputs.zip', 'test.outputs/outputs.zip',
                            'test.outputs/inventory.json'):
                    uri = output['uri']
                    if not isinstance(uri, str):
                        raise GateError('invalid inventory source')
                    sources.setdefault(uri, name)
    local = sum(uri.startswith('file://') for uri in sources)
    remote = sum(uri.startswith('bytestream://') for uri in sources)
    for index, (uri, name) in enumerate(sources.items(), start=1):
        try:
            phase = ('inventory-local-read' if uri.startswith('file://') else
                     'inventory-remote-fetch' if uri.startswith('bytestream://') else
                     'inventory-fetch')
            with evidence_phase(phase):
                raw = fetch(uri)
            with evidence_phase('inventory-parse'):
                if name.endswith('inventory.json'):
                    receipts = [json.loads(raw)]
                else:
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        receipts = [json.loads(archive.read(member)) for member in archive.namelist()
                                    if Path(member).name == 'inventory.json']
            with evidence_phase('inventory-validate'):
                for receipt in receipts:
                    found_nodes, found_warnings = receipt.get('nodes', {}), receipt.get('budget_warnings', [])
                    if not isinstance(found_nodes, dict) or not isinstance(found_warnings, list):
                        raise ValueError('invalid inventory structure')
                    for node, status in found_nodes.items():
                        if not isinstance(node, str) or status not in ('passed', 'skipped', 'failed'):
                            raise ValueError('invalid inventory node')
                        if nodes.get(node) != 'failed':
                            nodes[node] = status
                    for row in found_warnings:
                        if (not isinstance(row, dict) or not isinstance(row.get('nodeid'), str)
                                or any(type(row.get(key)) not in (int, float)
                                       for key in ('seconds', 'budget_seconds'))):
                            raise ValueError('invalid budget warning')
                        warnings.append({key: row[key] for key in ('nodeid', 'seconds', 'budget_seconds')})
        except ShardEvidenceError as error:
            error.inventory_progress = (local, remote, index, len(sources))
            raise
    return {'nodes': nodes, 'budget_warnings': warnings}


def execute_shard(manifest, *, root=None, runner=subprocess.run, fetch=None):
    """Execute one immutable build partition, keeping diagnostics out of uploads."""
    root = Path(root or Path(__file__).resolve().parents[2])
    architecture = manifest['architecture']
    targets, tests = manifest['targets'], manifest['tests']
    if (architecture not in ('amd64', 'arm64') or not targets
            or len(set(targets)) != len(targets) or not set(tests) <= set(targets)
            or any(not re.fullmatch(r'//[^\s]*:[^\s]+', label) for label in targets)
            or not re.fullmatch('[0-9a-f]{40}', manifest['head'])):
        raise GateError('invalid immutable shard manifest')
    environment = artifacts.child_environment()
    # Only Bazel's client receives its remote-auth key. Neither this key nor
    # any other controller credential is forwarded to the test action env.
    if os.environ.get('BUILDBUDDY_API_KEY'):
        environment['BUILDBUDDY_API_KEY'] = os.environ['BUILDBUDDY_API_KEY']
    private = Path(tempfile.mkdtemp(prefix='pq-bazel-shard-'))
    patterns, bep = private / 'targets.txt', private / 'events.jsonl'
    patterns.write_text('\n'.join(targets) + '\n')
    config = 'remote' if architecture == 'amd64' else 'remote-arm64'
    count = manifest.get('shards', 1)
    # Records run one shard at a time and feed gate_durations.json, so they stay on one pool.
    def on_cloud(index):
        return manifest['mode'] == 'pr' and architecture == 'amd64' and cloud_shard(index, count)
    cloud = on_cloud(manifest['index'])
    # Concurrent shards share their pool's budget. A record shard keeps 16, so that it leaves room for gates.
    peers = min(manifest.get('concurrent_shards', 1), sum(on_cloud(i) == cloud for i in range(count)))
    jobs = pool_jobs(cloud, peers) if architecture == 'amd64' else 16
    command = ['bazel', 'test' if tests else 'build', '--config=' + config, '--config=ci', f'--jobs={jobs}',
               *(CLOUD_HEADERS if cloud else []),
               '--spawn_strategy=remote,local', '--remote_local_fallback=false',
               # A PR or queue shard stops at its first failed test; a record lists every failure.
               '--keep_going' if manifest['mode'] == 'main' else '--nokeep_going',
               '--build_event_json_file=' + str(bep),
               '--target_pattern_file=' + str(patterns),
               '--build_metadata=COMMIT_SHA=' + manifest['head'],
               '--build_metadata=BRANCH_NAME=' + manifest['branch']]
    if tests:
        command += ['--flaky_test_attempts=1', '--zip_undeclared_test_outputs',
                    *(['--notest_keep_going'] if manifest['mode'] != 'main' else [])]
    if manifest['require_execution']:
        command += ['--noremote_accept_cached', '--nocache_test_results']
    log = private / 'bazel.log'
    with evidence_phase('native-execution'):
        with log.open('w') as diagnostic:
            outcome = runner(command, cwd=root, env=environment, stdout=diagnostic,
                             stderr=subprocess.STDOUT, check=False)
    try:
        with evidence_phase('bep-read'):
            text = bep.read_text()
        with evidence_phase('bep-parse'):
            run = bep_run(text, returncode=outcome.returncode)
        with InventoryFetcher() as own_fetch:
            fetch = fetch or own_fetch
            inventory = inventory_evidence(text, fetch)
            with evidence_phase('result-validation'):
                result = architecture_result(tests, run, budget_warnings=inventory['budget_warnings'],
                                             require_execution=manifest['require_execution'] and bool(tests))
            excerpts = failure_excerpts(text, result['failed'], fetch, main=manifest['mode'] == 'main')
    except ShardEvidenceError as error:
        if outcome.returncode not in (0, 1, 3):
            error.bazel_exit = outcome.returncode
            try:
                with log.open(encoding='utf-8', errors='replace') as diagnostic:
                    error.error_classes = sorted({name for line in diagnostic
                                                  if line.startswith(('ERROR:', 'FATAL:'))
                                                  for name in BAZEL_ERROR_CLASS.findall(line)})
            except OSError:
                pass
        raise
    if not tests and result['verdict'] == 'skipped':
        result['verdict'] = 'pass'
    return {'schema': SCHEMA, 'mode': manifest['mode'], 'head': manifest['head'],
            'base': manifest['base'], 'architecture': architecture,
            'index': manifest['index'], 'targets': targets, 'run': run,
            'nodes': inventory['nodes'], 'excerpts': excerpts, **result}


def inert(line):
    """No control character, and no '::' or '##[' that the runner could read as a command."""
    return re.sub(':(?=:)', ': ', re.sub(r'#\[', '# [', re.sub(r'[\x00-\x08\x0a-\x1f\x7f-\x9f]', '', line)))


def failure_excerpts(text, failed, fetch, *, main=False):
    logs = {}
    for line in text.splitlines() if failed else ():
        try:  # bep_run judges the build events; an excerpt skips an event it cannot read.
            event = json.loads(line)
            label, evidence = event['id']['testResult']['label'], event['testResult']
            if label in failed and evidence.get('status') != 'PASSED':
                logs.update({label: row.get('uri') for row in evidence['testActionOutput']
                             if row.get('name') == 'test.log'})
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    excerpts = {}
    for label, uri in sorted(logs.items())[:None if main else EXCERPT_LABELS]:
        try:  # The test already failed; an unreadable log cannot change that verdict.
            lines = fetch(uri, limit=EXCERPT_READ).decode('utf-8', 'replace').splitlines()
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            excerpts[label] = 'excerpt unavailable'
            continue
        errors = [line for line in lines[:-20] if re.search('Error|FAILED|Traceback|assert', line)]
        kept = []
        for line in map(inert, errors[:20] + lines[-20:]):
            if len('\n'.join(kept + [line]).encode()) > EXCERPT_BYTES:
                kept = kept or [line.encode()[:EXCERPT_BYTES].decode('utf-8', 'ignore')]
                break
            kept.append(line)
        excerpts[label] = '\n'.join(kept)
    return excerpts


def fetch_artifact(uri, limit=None):
    """A limit caps only a local read; InventoryFetcher caps its own remote stream."""
    if uri.startswith('file://'):
        with open(unquote(urlsplit(uri).path), 'rb') as stream:
            return stream.read(limit)
    if not uri.startswith('bytestream://'):
        raise GateError('artifact has an unsupported URI')
    return artifacts.BuildBuddy(os.environ.get('BUILDBUDDY_API_KEY')).call(
        'GetFile', {'uri': uri}, raw=True)



class InventoryFetcher:
    """One inventory's fixed-host TLS connection; retry only immutable DNS reads."""

    def __init__(self):
        self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def remaining(self, deadline, sock=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('inventory fetch deadline exhausted')
        if self.connection is not None:
            self.connection.timeout = remaining
            sock = sock or self.connection.sock
        if sock is not None:
            sock.settimeout(remaining)
        return remaining

    def __call__(self, uri, limit=None):
        """With a limit, return an unverified prefix of at most limit bytes."""
        if uri.startswith('file://'):
            return fetch_artifact(uri, limit)
        parsed = urlsplit(uri)
        identity = re.fullmatch(r'.*/blobs/([0-9a-f]{64})/(0|[1-9][0-9]*)', parsed.path)
        if (parsed.scheme != 'bytestream' or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or not identity):
            raise GateError('inventory source is not immutable')
        digest, size = identity[1], int(identity[2])
        want = size if limit is None else min(size, limit)
        key = os.environ.get('BUILDBUDDY_API_KEY')
        if not key:
            raise GateError('inventory fetch key unavailable')
        body = json.dumps({'uri': uri}).encode()
        deadline = time.monotonic() + 120
        for attempt in range(1, 4):
            try:
                remaining = self.remaining(deadline)
                if self.connection is None:
                    self.connection = http.client.HTTPSConnection(
                        'app.buildbuddy.io', timeout=remaining)
                self.connection.request('POST', '/api/v1/GetFile', body=body,
                    headers={'x-buildbuddy-api-key': key, 'Content-Type': 'application/json'})
                self.remaining(deadline)
                sock = self.connection.sock
                with self.connection.getresponse() as response:
                    if response.status != 200:
                        raise HTTPError('https://app.buildbuddy.io/api/v1/GetFile',
                                        response.status, 'inventory fetch refused', None, None)
                    chunks, received = [], 0
                    while not response.isclosed() and received <= want:
                        self.remaining(deadline, sock)
                        chunk = response.read1(min(65536, want + 1 - received))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        received += len(chunk)
                    if time.monotonic() >= deadline:
                        raise TimeoutError('inventory fetch deadline exhausted')
                raw = b''.join(chunks)
                if want < size:  # The unread rest of the body makes this connection unusable.
                    self.close()
                    return raw[:want]
                if len(raw) != size or bytes_sha256hex(raw) != digest:
                    raise GateError('inventory artifact digest or size mismatch')
                return raw
            except socket.gaierror as error:
                self.close()
                backoff = 0.1 * attempt
                if attempt < 3 and deadline - time.monotonic() > backoff:
                    time.sleep(backoff)
                    if time.monotonic() < deadline:
                        continue
                names = ('EAI_AGAIN', 'EAI_NONAME', 'EAI_FAIL', 'EAI_NODATA',
                         'EAI_FAMILY', 'EAI_ADDRFAMILY', 'EAI_SERVICE', 'EAI_SOCKTYPE',
                         'EAI_MEMORY', 'EAI_SYSTEM', 'EAI_BADFLAGS', 'EAI_OVERFLOW')
                subtype = next((name for name in names if error.errno is not None
                                and getattr(socket, name, None) == error.errno), 'EAI_UNKNOWN')
                failure = ShardEvidenceError('inventory-remote-fetch', 'network-dns')
                failure.dns_detail = (subtype, attempt)
                raise failure from None
            except http.client.HTTPException:
                raise GateError('inventory HTTP evidence unavailable') from None


def refuse_runner(upload, operation, phase, error, *, keys=()):
    """Report fixed diagnostics and scan any private refusal detail before upload."""
    if upload.is_symlink():
        upload.unlink()
    elif upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True, exist_ok=True)
    detail, progress = '', None
    if isinstance(error, ShardEvidenceError):
        phase = error.phase
        detail = '; category=' + error.category
        progress = error.inventory_progress
        if error.dns_detail is not None:
            subtype, attempts = error.dns_detail
            detail += f'; eai={subtype}; attempts={attempts}'
        if error.bazel_exit is not None:
            detail += f'; bazel_exit={error.bazel_exit}'
            detail += '; error_class=' + ','.join(error.error_classes)
    elif operation == 'shard' or phase == 'inline-execution':
        detail = '; category=' + refusal_category(error)
    print(f'{operation} refused at {phase}{detail}; upload refused',
          file=sys.stderr)
    if progress is not None:
        local, remote, index, total = progress
        print(f'inventory sources: local={local} remote={remote}; '
              f'failed at index {index} of {total}', file=sys.stderr)
    if keys:
        name = artifacts.REFUSAL_DETAIL
        try:
            artifacts.publish_json(upload, {name: json.dumps({'phase': phase,
                'error': ''.join(traceback.format_exception(error))}).encode()}, keys)
        except (RuntimeError, OSError):
            (upload / name).unlink(missing_ok=True)
        else:
            print('Private detail: invocation artifact ' + name, file=sys.stderr)
    return 75


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    commands.add_parser('shard')
    hosted = commands.add_parser('hosted')
    hosted.add_argument('--architecture', choices=['amd64', 'arm64'], required=True)
    hosted.add_argument('--plan', type=Path, required=True)
    hosted.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == 'hosted':
        try:
            assignment = hosted_assignment(json.loads(args.plan.read_text()), args.architecture,
                                           NONHERMETIC.read_text())
            with args.output.open('xb') as stream:
                stream.write(DIRECT_ASCII_SPACED_LAX.encoded(assignment) + b'\n')
        except (GateError, ValueError, TypeError, KeyError, OSError):
            print('hosted assignment evidence unavailable or invalid', file=sys.stderr)
            return 75
        return 0
    directory = os.environ.get('BUILDBUDDY_ARTIFACTS_DIRECTORY')
    if not directory:
        print('shard upload directory unavailable', file=sys.stderr)
        return 75
    upload = Path(directory)
    phase = 'upload-precondition'
    try:
        upload.mkdir(parents=True, exist_ok=True)
        if upload.is_symlink() or list(upload.iterdir()):
            raise GateError('shard upload directory is not empty')
        phase = 'scanner-runtime'
        artifacts.require_scan_python()
        phase = 'manifest'
        reference = json.loads(os.environ['PQ_BAZEL_SHARD'])
        manifest = load_shard_manifest(reference, fetch_artifact)
        phase = 'execution'
        result = execute_shard(manifest)
        result.update({key: reference[key] for key in ('manifest_sha256', 'partition_sha256')})
        keys = ['BUILDBUDDY_API_KEY'] + [name for name in ('GITHUB_TOKEN', 'MERGIFY_TOKEN')
                                       if os.environ.get(name)]
        phase = 'publication'
        artifacts.publish_json(upload, {
            'gate-result.json': DIRECT_ASCII_SPACED_LAX.encoded(result) + b'\n'}, keys)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        return refuse_runner(upload, 'shard', phase, error)
    if result['mode'] == 'main' and result['verdict'] == 'fail':
        for label in result['failed']:
            print(f"::error::failed test {label} on {result['architecture']}")
            for line in result['excerpts'].get(label, '').splitlines():
                print('| ' + line)
    return 0 if result['verdict'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
