"""Pure selection decisions for the Remote Bazel cutover gate."""
from __future__ import annotations

from pathlib import Path
import argparse
import ast
import contextlib
from fractions import Fraction
import json
from math import ceil
import os
import re
import shutil
import subprocess
from subprocess import Popen
import sys
import tempfile
import time
import traceback
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci.bazel_gate import (
    GateError, estimated_test_durations, execute_shard, partition_digest, partition_population,
)
from tools.ci import bazel_artifacts as artifacts
from tools.ci.bazel_artifacts import child_environment
from prismaquant.digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex

GATE_INPUTS = {
    '.github/workflows/gate.yml', '.github/workflows/bazel-hosted.yml', '.bazelrc', '.bazelversion', '.bazelignore',
    'MODULE.bazel', 'MODULE.bazel.lock', 'tools/ci/bazel_selection.py',
    'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py',
    'tools/ci/bazel_artifacts.py', 'tools/ci/check_no_secret_leak.py',
}
BAZEL_DIFF_URL = 'https://github.com/Tinder/bazel-diff/releases/download/v42.0.0/bazel-diff_deploy.jar'
BAZEL_DIFF_SHA256 = '0170b70fe2f24477ab056c11f5c3240d8b45a1dca5ab73ad252c096679c5500c'
DURATIONS_PATH = 'tools/ci/gate_durations.json'
CYCLE_PATH = 'tools/ci/cycle_members.json'  # tools/bazel/build_files.py writes it
BUILD_LANGUAGE = {'BUILD', 'REPO', 'WORKSPACE'}  # with or without the .bazel suffix
GENERATED_BUILD_FILES = {'BUILD.bazel', 'tests/BUILD.bazel'}
# The direct path reads every main-repository target (rules and files); deps(//...) also fetches every external
# repository, which only the bazel-diff hashes need (#4228: a cold plan 146 s -> 22 s, the same selections).
MAIN_QUERY, DEPS_QUERY = '//...:all-targets union buildfiles(//...)', 'deps(//...) union buildfiles(//...)'
# The one switch (docs/bazel.md, "Selection"): True selects the tests one import away from each modified
# file; False selects its whole reverse closure.
DIRECT = True
# Whole-repository readers whose tree comes through a product module that their py_test names or launches:
# one step cannot see it, so they keep their whole closure (PQ+T lead, 2026-11-17).
CLOSURE_TESTS = frozenset({'//tests:test_exl3_replay_cli'})


class SelectionError(RuntimeError):
    """The gate cannot establish a valid selection request."""


def fallback_files(paths):
    return sorted(path for path in paths if path in GATE_INPUTS
                  or path.startswith('tools/bazel/')
                  or path.endswith('.bzl'))


def everything(reason, tests):
    return {'selection': 'fallback', 'reason': sorted(reason), 'selected': sorted(tests),
            'build': ['//...'], 'scopes': [], 'all_scopes': True}


def gate_decision(changed, deleted, impacted, used_sources, tests, *, detection_error=None):
    """Missing impact evidence selects the full suite; unread files select none.

    Lock and project metadata use graph evidence, including fine-grained wheel
    hashes. Other workflows and documentation select their actual consumers.
    Unmapped Python files may be missing generated BUILD inputs, so fail closed.
    """
    if not changed and not deleted:
        raise SelectionError('empty diff: base/head changed-file evidence is unavailable')
    if detection_error:
        return everything(['selection error: ' + detection_error], tests)
    forced = fallback_files(changed | deleted)
    if forced:
        return everything(forced, tests)
    unmapped = {path for path in changed - deleted
                if path.endswith('.py') and path not in used_sources
                and not path.startswith('.github/')}
    if unmapped:
        return everything(['unmapped Python: ' + path for path in unmapped], tests)
    relevant = (changed & used_sources) | deleted
    if relevant and not impacted:
        return everything(['missing impact: ' + path for path in relevant], tests)
    internal = {label for label in impacted if label.startswith('//')}
    return {'selection': 'impacted' if impacted else 'irrelevant', 'reason': [],
            'selected': sorted(impacted & tests), 'build': sorted(internal - tests),
            'scopes': sorted({label.split(':', 1)[0] for label in internal}),
            'all_scopes': False}


def generate_hashes_command(java, jar, root, bazel, hashes, edges, wheel_repositories):
    """Explicit wheel repositories prevent treating the entire pip hub as opaque."""
    return [str(java), '-jar', str(jar), 'generate-hashes', '--workspacePath', str(root),
            '--bazelPath', str(bazel), '--bazelCommandOptions=--config=ci', '--excludeExternalTargets', '--includeTargetType',
            '--fineGrainedHashExternalReposFile', str(wheel_repositories),
            '--depEdgesFile', str(edges), str(hashes)]


def bazel_diff_jar(directory, *, fetch=None):
    """Only the pinned v42 bytes may enter the selection runner's Java process."""
    path = Path(directory) / 'bazel-diff-v42.0.0.jar'
    try:
        if path.is_file() and bytes_sha256hex(path.read_bytes()) == BAZEL_DIFF_SHA256:
            return path
        if fetch is None:
            with urllib.request.urlopen(BAZEL_DIFF_URL, timeout=120) as response:
                content = response.read()
        else:
            content = fetch(BAZEL_DIFF_URL)
        if bytes_sha256hex(content) != BAZEL_DIFF_SHA256:
            raise SelectionError('bazel-diff v42 checksum mismatch')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path
    except (OSError, ValueError, TypeError):
        raise SelectionError('bazel-diff v42 download is unavailable') from None


def wheel_repositories(labels):
    """Hash individual canonical wheel repos rather than only their shared hub."""
    repositories = set()
    for label in labels:
        match = re.match(r'^@@?(rules_python\+\+pip\+pq_pip_[A-Za-z0-9_.+-]+)//', label)
        if match:
            repositories.add(match[1])
    return sorted(repositories)


def main_label(label):
    return label.removeprefix('@') if label.startswith('@//') else label


def query_population(rows, architecture):
    """Read Bazel query records once, preserving build rules, lane routes and the
    consumers of each rule (by label) and source file (by repository path)."""
    if architecture not in ('amd64', 'arm64'):
        raise SelectionError('query has an unsupported architecture')
    rules, paths, labels, inputs, generating = {}, {}, [], {}, {}
    try:
        for row in rows:
            item = (row.get('rule') or row.get('sourceFile') or row.get('generatedFile')
                    or row.get('packageGroup'))
            label = item['name']
            if not isinstance(label, str):
                raise ValueError('invalid label')
            label = main_label(label)
            labels.append(label)
            if not label.startswith('//'):
                continue
            if not re.fullmatch(r'//[^:\s]*:[^:\s]+', label):
                raise ValueError('invalid internal label')
            if 'sourceFile' in row:
                path = label[2:].replace(':', '/').lstrip('/')
                if '\\' in path or any(part in ('.', '..') for part in path.split('/')):
                    raise ValueError('invalid source path')
                paths[label] = path
            elif 'rule' in row:
                kind = item['ruleClass']
                tags = next((attr.get('stringListValue',
                                     [] if attr.get('type') == 'STRING_LIST' else None)
                             for attr in item.get('attribute', []) if attr['name'] == 'tags'), [])
                if (not isinstance(kind, str) or not kind or not isinstance(tags, list)
                        or any(not isinstance(tag, str) for tag in tags) or label in rules):
                    raise ValueError('invalid rule record')
                rules[label] = kind, set(tags)
                inputs[label] = [main_label(name) for name in item.get('ruleInput', [])]
            elif 'generatedFile' in row:
                generating[label] = main_label(item['generatingRule'])
        consumers = {}
        for rule, names in inputs.items():
            for name in names:
                consumers.setdefault(paths.get(name, generating.get(name, name)), set()).add(rule)
        targets = {label for label, (_, tags) in rules.items()
                   if 'manual' not in tags and not (architecture == 'arm64'
                       and tags & {'runner', 'hosted-arm64'})}
        tests = {label for label in targets if rules[label][0].endswith('_test')}
        if not targets or not tests:
            raise ValueError('empty build or test population')
        return {'targets': sorted(targets), 'tests': sorted(tests),
                'excluded': sorted(label for label, (_, tags) in rules.items()
                                   if 'manual' in tags and 'gate-lane-hosted' not in tags),
                'hosted': sorted(label for label, (_, tags) in rules.items()
                                 if 'gate-lane-hosted' in tags),
                'hosted_arm64': sorted(label for label, (_, tags) in rules.items()
                                       if 'hosted-arm64' in tags),
                'used_sources': sorted(paths.values()), 'consumers': consumers,
                'filegroups': sorted(label for label, (kind, _) in rules.items() if kind == 'filegroup'),
                'wheel_repositories': wheel_repositories(labels)}
    except (AttributeError, KeyError, TypeError, ValueError):
        raise SelectionError('query population is incomplete or malformed') from None


def impacted_targets_command(java, jar, root, bazel, base_hashes, head_hashes, output):
    return [str(java), '-jar', str(jar), 'get-impacted-targets',
            '--workspacePath', str(root), '--bazelPath', str(bazel),
            '--targetType', 'Rule',
            '--startingHashes', str(base_hashes), '--finalHashes', str(head_hashes),
            '--output', str(output)]


def compare_graphs(base_graph, head_graph, changed, deleted, directory, *,
                   java, jar, root, bazel='bazel', runner=subprocess.run):
    """Keep a queried head population even when base hashes or impact fail."""
    try:
        population = head_graph['population']
        tests, used_sources = set(population['tests']), set(population['used_sources'])
        if not tests:
            raise ValueError('empty head test population')
    except (KeyError, TypeError, ValueError):
        raise SelectionError('queried head population is unavailable') from None
    if fallback_files(changed | deleted):
        return gate_decision(changed, deleted, set(), used_sources, tests)
    try:
        if base_graph is None:
            raise SelectionError('base graph is unavailable')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / 'impacted.txt'
        # Stale evidence cannot turn a missing output into an empty selection.
        output.unlink(missing_ok=True)
        result = runner(impacted_targets_command(java, jar, root, bazel, base_graph['hashes'],
            head_graph['hashes'], output), cwd=directory, env=child_environment(),
            text=True, capture_output=True, check=False)
        if result.returncode:
            raise SelectionError('graph comparison failed')
        labels = output.read_text().split()
        if any(not re.fullmatch(r'@{0,2}[^\s/]*//[^:\s]*:[^:\s]+', label)
               for label in labels):
            raise SelectionError('graph comparison returned invalid labels')
        impacted = {label[1:] if label.startswith('@//') else label for label in labels}
        impacted -= set(population['excluded'])
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError, SelectionError):
        return gate_decision(changed, deleted, set(), used_sources, tests,
                             detection_error='graph comparison unavailable')
    return gate_decision(changed, deleted, impacted, used_sources, tests)


def reverse_closure(consumers, modified, through=lambda node: True):
    """Find rules that depend on the input nodes. Follow edges from nodes that `through` accepts."""
    found, frontier = set(), set(modified)
    while frontier:
        frontier = set().union(*(consumers.get(node, ()) for node in frontier if through(node))) - found
        found |= frontier
    return found


def direct_impact(population, modified, members=None):
    """For each modified file: the rules that read it, their direct importers and the test-side rules above
    them (filegroups pass through), plus the tests named after it. A test-side file, or a file that no test
    names or imports, keeps its whole reverse closure. A member of an import-cycle target counts its own
    importers from `members` (CYCLE_PATH) and theirs, not the whole target's, unless the table gives a reason
    (docs/bazel.md, "Selection"). Returns the impacted rules, the same with one import for members (the shadow),
    and each modified member's rule."""
    consumers, tests, groups = population['consumers'], set(population['tests']), set(population['filegroups'])
    members = members or {}

    def climb(rules, through=groups.__contains__):
        return rules | reverse_closure(consumers, rules, lambda node: through(node) or node.startswith('//tests'))

    def near(path, through, skip=None):
        readers = consumers.get(path, set()) - {skip}
        readers |= reverse_closure(consumers, readers, through)
        # A py_test's deps on product rules are programs it launches, not imports: its own library imports.
        return climb(readers | {rule for node in readers for rule in consumers.get(node, ())
                                if rule not in tests or node.startswith('//tests')}, through)

    def test_side(rules, programs=True):  # a py_test in the table names, launches or reads the member
        return {rule for rule in rules if rule.startswith('//tests') and (programs or rule not in tests)}

    impacted, shadow, rules = set(), set(), {}
    for path in modified:
        name = 'test_' + Path(path).stem
        named = {label for label in tests if path.endswith('.py') and (label.split(':')[1] + '_').startswith(name + '_')}
        member = members.get(path)
        if member and not member['whole']:
            one = test_side(member['importers'])
            two = one | {rule for other in member['importers'] for rule in test_side(
                members[other]['importers'] if other in members else consumers.get(other, ()), other in members)}
            base = near(path, groups.__contains__, member['target']) | named
            if (found := base | climb(two)) & tests:
                impacted |= found
                shadow |= base | climb(one)
                rules[path] = f'module-level, cycle member: {len(found & tests)} tests'
                continue
        if path.startswith('tests/') or path.endswith('conftest.py') or not near(path, lambda node: False) & tests:
            found = reverse_closure(consumers, {path})
        else:
            found = near(path, groups.__contains__) | named
        impacted |= found
        shadow |= found
        if member:
            rules[path] = f'whole target ({member["whole"] or "no test within two imports"}): {len(found & tests)} tests'
    return impacted, shadow, rules


def query_revision(root, directory, architecture, *, bazel='bazel', runner=subprocess.run, expression=DEPS_QUERY):
    """Freeze the queried population before optional hash evidence can fail."""
    directory = Path(directory)
    phase = 'output-precondition'
    try:
        directory.mkdir(parents=True, exist_ok=True)
        phase = 'command'
        started = time.monotonic()
        queried = runner([bazel, 'query', expression,
                          '--output=streamed_jsonproto', '--keep_going=false',
                          '--config=ci'], cwd=root, env=child_environment(), text=True,
                         capture_output=True, check=False)
        if queried.returncode:
            raise SelectionError('revision graph query failed:\n' + queried.stderr)
        def rows():
            nonlocal phase
            for line in queried.stdout.splitlines():
                phase = 'json'
                row = json.loads(line)
                phase = 'population'
                yield row
        phase = 'population'
        population = query_population(rows(), architecture)
        print(f'Plan query {expression!r}: {time.monotonic() - started:.1f} s', file=sys.stderr)
        phase = 'query-record'
        query = directory / 'query.jsonl'
        query.write_text(queried.stdout)
        return {'population': population, 'query': query}
    except (OSError, ValueError, TypeError, AttributeError, SelectionError) as error:
        print('Revision query refused at ' + phase, file=sys.stderr)
        raise SelectionError('revision graph query is incomplete or unavailable') from error


def collect_revision(root, directory, architecture, *, java, jar, bazel='bazel',
                     runner=subprocess.run, queried=None):
    """Capture one revision inside Remote Bazel; callers keep this directory private."""
    directory = Path(directory)
    hashes, edges, wheels = [directory / name for name in
        ('hashes.json', 'edges.json', 'wheel-repositories.txt')]
    try:
        graph = queried or query_revision(root, directory, architecture,
                                          bazel=bazel, runner=runner)
        population = graph['population']
        if not population['wheel_repositories']:
            raise SelectionError('query produced no canonical wheel repositories')
        wheels.write_text('\n'.join('@@' + name for name in population['wheel_repositories']) + '\n')
        generated = runner(generate_hashes_command(java, jar, root, bazel, hashes, edges, wheels),
                           cwd=root, env=child_environment(), text=True,
                           capture_output=True, check=False)
        if generated.returncode:
            raise SelectionError('revision graph hashes failed')
        document = json.loads(hashes.read_text())
        hashed = document.get('hashes', document)
        if (not isinstance(hashed, dict) or not hashed
                or not isinstance(json.loads(edges.read_text()), dict)):
            raise SelectionError('revision graph hashes or edges are incomplete')
        return {**graph, 'hashes': hashes, 'edges': edges}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SelectionError):
        raise SelectionError('revision graph is incomplete or unavailable') from None


RULE_BLOCK = re.compile(r'(?ms)^\w+\(\n    name = "([^"]+)",\n.*?^\)$')


def rule_changes(population, changed, builds):
    """The direct path's inputs: the changed files, plus the sources of each generated rule block that differs
    between base and head (`builds` maps a BUILD path to its two texts), and the changed test rules themselves."""
    consumers, tests = population['consumers'], set(population['tests'])
    inputs, rule_tests = set(changed), set()
    for path, (old, new) in builds.items():
        if RULE_BLOCK.sub('', old).split() != RULE_BLOCK.sub('', new).split():
            raise SelectionError(f'{path} changes outside its rule blocks')
        before, after = ({m[1]: m[0] for m in RULE_BLOCK.finditer(build)} for build in (old, new))
        for name in before.keys() | after.keys():
            block = after.get(name, '')
            if block == before.get(name):
                continue
            label = f'//{path.rpartition("/")[0]}:{name}'
            if label in tests:
                rule_tests.add(label)
            elif label in population['filegroups']:
                inputs.update(src for src in population['used_sources'] if label in consumers.get(src, ()))
            elif srcs := re.search(r'(?ms)^    srcs = (\[.*?\]),$', block):
                inputs.update((Path(path).parent / src).as_posix() for src in ast.literal_eval(srcs[1]))
    return inputs, rule_tests


def plan_revisions(root, directory, *, base, head, mode, java=None, jar=None,
                   bazel='bazel', runner=subprocess.run):
    """Plan in the Remote Bazel runner from immutable Git and private graph inputs."""
    if (mode not in ('pr', 'main')
            or any(not re.fullmatch('[0-9a-f]{40}', revision) for revision in (base, head))):
        raise SelectionError('invalid planner mode or source revisions')
    root, directory = Path(root), Path(directory)

    def git(*arguments):
        result = runner(['git', *arguments], cwd=root, env=child_environment(),
            text=True, capture_output=True, check=False)
        if result.returncode:
            raise SelectionError('Git revision evidence is unavailable')
        return result.stdout

    if git('rev-parse', 'HEAD').strip() != head:
        raise SelectionError('planner checkout has the wrong head')
    status = None
    if mode == 'pr':
        with contextlib.suppress(SelectionError):
            try:
                git('cat-file', '-e', base + '^{commit}')
            except SelectionError:
                git('fetch', '--no-tags', 'origin', base)
            entries = git('diff', '--no-renames', '--name-status', '-z', base, head, '--').split('\0')
            status = dict(zip(entries[1::2], entries[0::2]))
    changed = {path for path, letter in (status or {}).items() if letter != 'D'}
    deleted = set(status or {}) - changed
    direct = (bool(status) and set(status.values()) <= {'M', 'A'} and not fallback_files(changed)
              and not any(Path(path).name.removesuffix('.bazel') in BUILD_LANGUAGE
                          for path in changed - GENERATED_BUILD_FILES)
              and not any(row.startswith('120000 ') for row in git('ls-files', '-s').splitlines()))

    # Files let the BUILD check write while the planner waits for Bazel.
    directory.mkdir(parents=True, exist_ok=True)
    build = build_error = query_error = None
    with tempfile.TemporaryFile(dir=directory) as out, tempfile.TemporaryFile(mode='w+t', dir=directory) as err:
        try:
            try:
                build = Popen([sys.executable, '-B', 'tools/bazel/build_files.py', '--check'],
                              cwd=root, env=child_environment(), stdout=out, stderr=err)
            except OSError as error:
                build_error = error
            try:
                head_query = query_revision(root, directory / 'head', 'amd64', bazel=bazel, runner=runner,
                                            expression=MAIN_QUERY if direct else DEPS_QUERY)
            except Exception as error:
                query_error = error
            if build is not None and build.wait():
                err.seek(0)
                build_error = SelectionError(f'BUILD check failed: {err.read().strip()}')
        except Exception as error:
            build_error = error
        finally:
            if build is not None and build.returncode is None:
                try:
                    build.kill()
                finally:
                    build.wait()
    if build_error is not None and query_error is not None:
        raise SelectionError(f'{build_error}\n{query_error}') from ExceptionGroup(
            'HEAD planning failed', [build_error, query_error])
    if build_error is not None:
        raise build_error
    if query_error is not None:
        raise query_error
    population = head_query['population']
    if mode == 'main':
        decision = everything(['post-merge full record'], population['tests'])
    else:
        try:
            if status is None:
                raise SelectionError('Git revision evidence is unavailable')
            if not status:
                raise SelectionError('empty source diff')
            if fallback_files(changed | deleted):
                decision = everything(fallback_files(changed | deleted), population['tests'])
            elif direct:
                consumers = population['consumers']
                used_sources, tests = set(population['used_sources']), set(population['tests'])
                inputs, rule_tests = rule_changes(population, changed, {
                    path: (git('show', f'{base}:{path}') if status[path] == 'M' else '', git('show', f'{head}:{path}'))
                    for path in changed & GENERATED_BUILD_FILES})
                closure = reverse_closure(consumers, inputs) | rule_tests
                members = json.loads((root / CYCLE_PATH).read_text())['members']
                impacted, shadow, rules = direct_impact(population, inputs, members) if DIRECT else (closure, closure, {})
                required = rule_tests | (closure & (set(population['hosted']) | CLOSURE_TESTS))
                excluded = set(population['excluded'])
                eligible = tests - excluded
                decision = {**gate_decision(changed, deleted, (impacted | required) - excluded, used_sources, tests),
                            'closure': sorted(closure & eligible),
                            **({'rules': rules, 'shadow_v1': sorted((shadow | required) & eligible)} if rules else {})}
            else:
                if jar is None:
                    jar = bazel_diff_jar(directory)
                if java is None:
                    info = runner([bazel, 'info', 'java-home', '--config=ci'],
                        cwd=root, env=child_environment(), text=True,
                        capture_output=True, check=False)
                    if info.returncode or not Path(info.stdout.strip()).is_absolute():
                        raise SelectionError('Bazel Java runtime is unavailable')
                    java = Path(info.stdout.strip()) / 'bin/java'
                after = collect_revision(root, directory / 'head', 'amd64',
                    java=java, jar=jar, bazel=bazel, runner=runner, queried=head_query)
                # The base half reuses the head workspace and its warm Bazel server.
                try:
                    git('read-tree', '--reset', '-u', base)
                    before = collect_revision(root, directory / 'base', 'amd64',
                        java=java, jar=jar, bazel=bazel, runner=runner)
                finally:
                    git('read-tree', '--reset', '-u', head)
                decision = compare_graphs(before, after, changed, deleted, directory,
                                          java=java, jar=jar, root=root, bazel=bazel, runner=runner)
        except (SelectionError, OSError, ValueError, TypeError, subprocess.SubprocessError):
            decision = everything(['source or graph evidence unavailable'], population['tests'])
    pin_change = mode == 'pr' and bool((changed | deleted) & {
        'prismaquant/tessera_runtime/tessera_serving_runtime_pin.json',
        'prismaquant/tessera_serving_runtime_pin.py',
        'prismaquant/tessera_legal_domain.py',
        'prismaquant/tessera_runtime_contract.py',
    })
    scope_test = '//tests:test_tessera_lane_v12'
    if pin_change and scope_test in population['tests']:
        decision['selected'] = sorted(set(decision['selected']) | {scope_test})
        if decision['selection'] == 'irrelevant':
            decision['selection'] = 'impacted'
    populations = {'amd64': population}
    if mode == 'main':
        populations['arm64'] = query_population(
            (json.loads(line) for line in head_query['query'].read_text().splitlines()), 'arm64')
    durations = {}
    timing_file = root / DURATIONS_PATH
    if mode == 'pr' and timing_file.is_file():
        files = json.loads(timing_file.read_text())['files']
        durations = {label: files[path] for label in population['tests']
                     if (path := label[2:].replace(':', '/') + '.py') in files}
    document = selection_manifest(decision, populations, hosted=population['hosted'],
        hosted_arm64=population['hosted_arm64'], base=base, head=head, mode=mode, durations=durations)
    if pin_change:
        row = document['architectures']['amd64']
        if scope_test not in row['tests'] or not any(scope_test in shard for shard in row['shards']):
            raise SelectionError(f'A Tessera pin change requires a runnable test: {scope_test}')
    return document


def verdict_of(selected, statuses):
    failed = sorted(label for label in selected if statuses.get(label) != 'PASSED')
    return ('fail' if failed else 'pass' if selected else 'skipped'), failed


def selection_manifest(decision, populations, *, hosted, base, head, mode,
                       hosted_arm64=frozenset(), shard_counts=None, durations=None):
    """Freeze selection and lane routes before any test shard is submitted."""
    if (mode not in ('pr', 'main')
            or any(not re.fullmatch('[0-9a-f]{40}', revision) for revision in (base, head))):
        raise SelectionError('invalid manifest mode or source revisions')
    shard_counts = {'amd64': 6 if mode == 'pr' else 4, 'arm64': 4} if shard_counts is None else shard_counts
    hosted, hosted_arm64 = set(hosted), set(hosted_arm64)
    full = mode == 'main' or decision['selection'] == 'fallback'
    selected = set(decision.get('selected', ()))
    requested = selected | set(decision.get('build', ()))
    document = {'schema': 'prismaquant.bazel-shards.v1', 'mode': mode,
                'base': base, 'head': head, 'selection': decision['selection'],
                'scopes': sorted(set(decision.get('scopes', ()))),
                'all_scopes': mode == 'main' or decision.get('all_scopes', decision['selection'] == 'fallback'),
                'reason': list(decision.get('reason', ())),
                # For the record's shadow checks
                **{key: decision[key] for key in ('closure', 'rules', 'shadow_v1') if key in decision},
                'hosted': sorted(hosted if full else hosted & requested),
                'hosted_arm64': sorted(hosted_arm64) if mode == 'main' else [],
                'architectures': {}}
    for architecture in ('amd64', 'arm64') if mode == 'main' else ('amd64',):
        if architecture not in populations:
            raise SelectionError('missing queried architecture population: ' + architecture)
        row = populations[architecture]
        population, tests = set(row['targets']), set(row['tests'])
        if (not population or len(population) != len(row['targets'])
                or not tests <= population or population & hosted
                or (architecture == 'arm64' and population & hosted_arm64)):
            raise SelectionError('invalid queried build population or hosted overlap')
        action_requested = requested - hosted
        if not full and not action_requested <= population:
            raise SelectionError('selection contains targets outside the queried population')
        labels = population if full else action_requested
        selected_tests = tests & labels
        try:
            count, costs = shard_counts[architecture], durations
            if not full and labels:
                # Keep exact decimal costs at the budget boundary.
                costs = estimated_test_durations(tests, {
                    label: Fraction(str(seconds)) for label, seconds in (durations or {}).items()
                    if seconds > 0})
                by_count = ceil(len(selected_tests) * count / len(tests)) if selected_tests else 0
                by_time = ceil(count * sum(costs[label] for label in selected_tests)
                               / sum(costs.values())) if costs else 0
                demand = max(by_count, by_time)
                if demand <= 1:
                    document['inline'] = True
                count = min(count, max(1, min(len(selected_tests), demand)))
            shards = partition_population(labels, tests=selected_tests,
                shard_count=count, durations=costs) if labels else []
        except (GateError, KeyError) as error:
            raise SelectionError('cannot partition queried population') from error
        document['architectures'][architecture] = {
            'population': sorted(labels), 'tests': sorted(selected_tests), 'shards': shards}
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['plan'])
    parser.add_argument('--mode', choices=['pr', 'main'], required=True)
    parser.add_argument('--base', required=True)
    parser.add_argument('--head', required=True)
    parser.add_argument('--branch', required=True)
    args = parser.parse_args(argv)
    directory = os.environ.get('BUILDBUDDY_ARTIFACTS_DIRECTORY')
    if not directory:
        print('plan upload directory unavailable', file=sys.stderr)
        return 75
    upload = Path(directory)
    keys = ['BUILDBUDDY_API_KEY'] + [name for name in (
        'GITHUB_TOKEN', 'MERGIFY_TOKEN') if os.environ.get(name)]
    phase = 'upload-precondition'
    try:
        upload.mkdir(parents=True, exist_ok=True)
        if upload.is_symlink() or list(upload.iterdir()):
            raise SelectionError('plan upload directory is not empty')
        phase = 'scanner-runtime'
        artifacts.require_scan_python()
        phase = 'planning'
        with tempfile.TemporaryDirectory(prefix='pq-private-plan-') as private:
            root = Path.cwd()
            manifest = plan_revisions(root, Path(private),
                base=args.base, head=args.head, mode=args.mode)
            raw = DIRECT_ASCII_SPACED_LAX.encoded(manifest) + b'\n'
            result = {key: manifest[key] for key in (
                'mode', 'base', 'head', 'selection', 'scopes', 'all_scopes',
                'reason', 'hosted', 'hosted_arm64')}
            result.update({'schema': 'prismaquant.bazel-gate.v1',
                'operation': 'plan', 'verdict': 'pass',
                'manifest_sha256': bytes_sha256hex(raw)})
            if manifest.get('inline'):
                phase = 'inline-execution'
                row = manifest['architectures']['amd64']
                targets, = row['shards']
                shard = execute_shard({'mode': args.mode, 'base': args.base, 'head': args.head,
                    'branch': args.branch, 'architecture': 'amd64', 'index': 0,
                    'targets': targets, 'tests': row['tests'], 'require_execution': False}, root=root)
                shard.update(manifest_sha256=result['manifest_sha256'], partition_sha256=partition_digest(targets))
                result.update(verdict=shard['verdict'], inline_shard=shard)
            phase = 'publication'
            artifacts.publish_json(upload, {
                'shard-manifest.json': raw,
                'gate-result.json': DIRECT_ASCII_SPACED_LAX.encoded(result) + b'\n'}, keys)
        return 0 if result['verdict'] == 'pass' else 1
    except (SelectionError, ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        if upload.is_symlink():
            upload.unlink()
        elif upload.exists():
            shutil.rmtree(upload)
        upload.mkdir(parents=True, exist_ok=True)
        print('plan refused at ' + phase + '; upload refused', file=sys.stderr)
        if phase == 'planning':
            with contextlib.suppress(RuntimeError, OSError):
                artifacts.publish_json(upload, {artifacts.REFUSAL_DETAIL: json.dumps({'phase': phase,
                    'error': ''.join(traceback.format_exception(error))}).encode()}, keys)
                print('Private detail: invocation artifact ' + artifacts.REFUSAL_DETAIL, file=sys.stderr)
        return 75


if __name__ == '__main__':
    raise SystemExit(main())
