"""Cutover selection falls back safely and preserves wheel-level impact."""
from __future__ import annotations

from functools import cache
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
from prismaquant.digests import bytes_sha256hex

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pq_bazel_selection', ROOT / 'tools/ci/bazel_selection.py')
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)
TESTS = {'//tests:test_consumer', '//tests:test_unrelated'}
BUILD_CHECK = ['tools/bazel/build_files.py', '--check']


def decision(changed, *, impacted=frozenset(), used=frozenset(), deleted=frozenset(), error=None):
    return selection.gate_decision(set(changed), set(deleted), set(impacted), set(used), TESTS,
                                   detection_error=error)


@pytest.mark.parametrize('path', [
    '.github/workflows/gate.yml', '.github/workflows/bazel-hosted.yml', '.bazelrc', '.bazelversion', '.bazelignore',
    'MODULE.bazel', 'MODULE.bazel.lock', 'tools/example/defs.bzl', 'tools/bazel/runtime.py',
    'tools/ci/bazel_selection.py', 'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py',
])
def test_gate_and_bazel_inputs_select_everything(path):
    found = decision({path})
    assert found['selection'] == 'fallback'
    assert found['selected'] == sorted(TESTS)
    assert found['build'] == ['//...']
    assert found['all_scopes'] is True


@pytest.mark.parametrize('path', ['tools/ci/bazel_artifacts.py', 'tools/ci/check_no_secret_leak.py'])
def test_artifact_boundary_changes_force_full_coverage_even_with_narrow_graph_evidence(path):
    found = decision({path}, impacted={'//tests:test_consumer'}, used={path})
    assert found['selection'] == 'fallback'
    assert found['selected'] == sorted(TESTS)
    assert found['all_scopes'] is True


@pytest.mark.parametrize('path', [
    'README.md', 'docs/bazel.md', '.github/workflows/ci.yml', '.github/scripts/check.py',
    '.mergify.yml',
])
def test_unread_other_workflows_and_docs_select_no_tests(path):
    found = decision({path})
    assert found['selected'] == []
    assert found['selection'] == 'irrelevant'
    assert found['all_scopes'] is False


def test_docs_read_by_a_test_select_their_consumer():
    found = decision({'docs/schema.md'}, impacted={'//tests:test_consumer'}, used={'docs/schema.md'})
    assert found['selected'] == ['//tests:test_consumer']


@pytest.mark.parametrize('path', ['uv.lock', 'pyproject.toml', 'pytest.ini', 'BUILD.bazel', 'tests/BUILD.bazel', 'tools/example/BUILD'])
def test_lock_metadata_and_build_files_use_proven_consumers(path):
    found = decision({path}, impacted={'//tests:test_consumer'}, used={path})
    assert found['selection'] == 'impacted'
    assert found['selected'] == ['//tests:test_consumer']
    assert found['all_scopes'] is False


def test_a_changed_wheel_keeps_unrelated_wheel_consumers_unselected():
    found = decision({'uv.lock'}, impacted={'@@pq_pip_numpy//:pkg', '//:numeric',
                                         '//tests:test_consumer'}, used={'uv.lock'})
    assert found['selected'] == ['//tests:test_consumer']
    assert found['build'] == ['//:numeric']
    assert found['scopes'] == ['//', '//tests']


def test_query_population_preserves_build_rules_and_architecture_lanes():
    def rule(label, kind='py_test', tags=()):
        return {'rule': {'name': label, 'ruleClass': kind,
                         'attribute': [{'name': 'tags', 'stringListValue': list(tags)}]}}
    rows = [rule('//:core', 'py_library'), rule('//tests:cpu'),
            rule('//tests:mixed_gpu', tags=['gpu']),
            rule('//tests:runner', tags=['runner', 'no-remote-exec']),
            rule('//tests:disk', tags=['hosted-arm64']),
            rule('//tests:hosted', tags=['manual', 'gate-lane-hosted']),
            rule('//tests:deferred', tags=['manual', 'gate-lane-root']),
            rule('@@rules_python++pip+pq_pip_numpy//:pkg', 'py_library'),
            {'sourceFile': {'name': '//prismaquant:core.py'}},
            {'sourceFile': {'name': '//:README.md'}}]
    amd = selection.query_population(rows, 'amd64')
    arm = selection.query_population(list(reversed(rows)), 'arm64')
    assert amd['targets'] == ['//:core', '//tests:cpu', '//tests:disk',
                             '//tests:mixed_gpu', '//tests:runner']
    assert amd['tests'] == ['//tests:cpu', '//tests:disk', '//tests:mixed_gpu', '//tests:runner']
    assert arm['targets'] == ['//:core', '//tests:cpu', '//tests:mixed_gpu']
    assert arm['tests'] == ['//tests:cpu', '//tests:mixed_gpu']
    for population in (amd, arm):
        assert population['hosted'] == ['//tests:hosted']
        assert population['hosted_arm64'] == ['//tests:disk']
        assert population['used_sources'] == ['README.md', 'prismaquant/core.py']
        assert population['wheel_repositories'] == ['rules_python++pip+pq_pip_numpy']


@pytest.mark.parametrize('architecture', ['amd64', 'arm64'])
def test_query_population_accepts_protobuf_json_omitted_empty_tag_values(architecture):
    rows = [
        {'rule': {'name': '//:core', 'ruleClass': 'py_library',
                  'attribute': [{'name': 'tags', 'type': 'STRING_LIST'}]}},
        {'rule': {'name': '//tests:cpu', 'ruleClass': 'py_test',
                  'attribute': [{'name': 'tags', 'type': 'STRING_LIST'}]}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                  'ruleClass': 'py_library'}},
    ]
    population = selection.query_population(rows, architecture)
    assert population['targets'] == ['//:core', '//tests:cpu']
    assert population['tests'] == ['//tests:cpu']
    assert population['hosted'] == [] and population['hosted_arm64'] == []


@pytest.mark.parametrize('architecture', ['amd64', 'arm64'])
def test_query_population_keeps_package_groups_as_dependency_records(architecture):
    rows = [
        {'type': 'PACKAGE_GROUP', 'packageGroup': {'name': '//visibility:public'}},
        {'type': 'PACKAGE_GROUP', 'packageGroup': {'name': '//visibility:private'}},
        {'rule': {'name': '//:core', 'ruleClass': 'py_library'}},
        {'rule': {'name': '//tests:cpu', 'ruleClass': 'py_test'}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                  'ruleClass': 'py_library'}},
    ]
    population = selection.query_population(rows, architecture)
    assert population['targets'] == ['//:core', '//tests:cpu']
    assert population['tests'] == ['//tests:cpu']
    assert population['wheel_repositories'] == ['rules_python++pip+pq_pip_numpy']


@pytest.mark.parametrize('phase', ['command', 'json', 'population'])
def test_revision_query_refusal_names_check_without_private_diagnostics(
        tmp_path, monkeypatch, capsys, phase):
    def query(command, **kwargs):
        return SimpleNamespace(returncode=1 if phase == 'command' else 0,
            stdout='private-path-token-query' if phase == 'json' else '{}',
            stderr='private-path-token-query')
    with pytest.raises(selection.SelectionError):
        selection.query_revision(tmp_path, tmp_path / 'private', 'amd64', runner=query)
    output = capsys.readouterr()
    assert 'Revision query refused at ' + phase in output.err
    assert 'private-path-token-query' not in output.err + output.out
    if phase != 'command':
        return
    monkeypatch.setattr(selection.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(selection.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(selection, 'plan_revisions', lambda root, directory, **kwargs:
                        selection.query_revision(root, directory, 'amd64', runner=query))
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(tmp_path / 'upload'))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'plan-test-secret-sentinel')
    assert selection.main(['plan', '--mode', 'pr', '--base', 'b' * 40,
                           '--head', 'a' * 40, '--branch', 'bbrun/cutover']) == 75
    output = capsys.readouterr()
    assert 'Private detail: invocation artifact plan-refusal.json' in output.err
    assert 'private-path-token-query' not in output.err + output.out
    detail = json.loads((tmp_path / 'upload/plan-refusal.json').read_text())
    assert detail['phase'] == 'planning' and 'private-path-token-query' in detail['error']


@pytest.mark.parametrize('rows', [
    [], [{'rule': {'name': '//tests:missing_kind'}}],
    [{'rule': {'name': '//tests:bad', 'ruleClass': 'py_test',
               'attribute': [{'name': 'tags', 'stringListValue': 'manual'}]}}],
    [{'sourceFile': {'name': '//:../outside.py'}}],
])
def test_missing_or_malformed_query_population_cannot_select_an_empty_pass(rows):
    with pytest.raises(selection.SelectionError, match='query'):
        selection.query_population(rows, 'amd64')


@pytest.mark.parametrize('path', ['prismaquant/new_module.py', 'tests/test_new.py'])
def test_an_unmapped_python_file_falls_back_instead_of_passing_empty(path):
    found = decision({path})
    assert found['selection'] == 'fallback'
    assert found['selected'] == sorted(TESTS)


def test_an_empty_impact_for_a_read_input_falls_back():
    assert decision({'tests/fixtures/values.json'}, used={'tests/fixtures/values.json'})['build'] == ['//...']


def test_graph_failure_falls_back_to_all_tests():
    found = decision({'README.md'}, error='bazel-diff did not produce a complete graph')
    assert found['build'] == ['//...']
    assert found['all_scopes'] is True


def test_deleted_inputs_keep_their_impacted_tests():
    found = decision(set(), deleted={'prismaquant/old.py'}, impacted={'//tests:test_consumer'})
    assert found['selected'] == ['//tests:test_consumer']


def test_missing_changed_refs_are_not_an_empty_pass():
    with pytest.raises(selection.SelectionError, match='empty diff'):
        decision(set())


def test_v42_hashes_each_actual_wheel_repository_and_keeps_edges_private(tmp_path):
    hashes = tmp_path / 'hashes.json'
    edges = tmp_path / 'edges.json'
    repos = tmp_path / 'wheel-repos.txt'
    command = selection.generate_hashes_command('java', tmp_path / 'v42.jar', ROOT,
                                                'bazel', hashes, edges, repos)
    assert command[:4] == ['java', '-jar', str(tmp_path / 'v42.jar'), 'generate-hashes']
    assert command[command.index('--fineGrainedHashExternalReposFile') + 1] == str(repos)
    assert command[command.index('--depEdgesFile') + 1] == str(edges)
    assert command[-1] == str(hashes)
    assert '--fineGrainedHashExternalRepos' not in command
    assert '--includeTargetType' in command
    assert '--bazelCommandOptions=--config=ci' in command


def test_missing_test_status_fails_and_budget_warning_cannot_change_status():
    verdict, failed = selection.verdict_of(TESTS, {'//tests:test_consumer': 'PASSED'})
    assert verdict == 'fail'
    assert failed == ['//tests:test_unrelated']
    assert selection.verdict_of({'//tests:test_consumer'}, {'//tests:test_consumer': 'PASSED'}) == ('pass', [])


def test_selection_manifest_preserves_exact_action_population_and_hosted_routes():
    populations = {
        'amd64': {'targets': ['//:core', '//tests:one', '//tests:two'],
                  'tests': ['//tests:one', '//tests:two']},
        'arm64': {'targets': ['//:core', '//tests:one'], 'tests': ['//tests:one']},
    }
    decision = selection.everything(['graph error'], {'//tests:one', '//tests:two', '//tests:hosted'})
    found = selection.selection_manifest(
        decision, populations, hosted={'//tests:hosted'},
        base='b' * 40, head='a' * 40, mode='pr', shard_counts={'amd64': 2})
    assert set(found['architectures']) == {'amd64'}
    assert found['hosted'] == ['//tests:hosted']
    row = found['architectures']['amd64']
    assert row['population'] == ['//:core', '//tests:one', '//tests:two']
    assert row['tests'] == ['//tests:one', '//tests:two']
    assert sorted(label for shard in row['shards'] for label in shard) == row['population']
    assert len(row['shards']) == 2


def test_postmerge_manifest_always_covers_both_architectures_and_hosted_arm64():
    populations = {
        'amd64': {'targets': ['//tests:one', '//tests:disk'],
                  'tests': ['//tests:one', '//tests:disk']},
        'arm64': {'targets': ['//tests:one'], 'tests': ['//tests:one']},
    }
    irrelevant = {'selection': 'irrelevant', 'selected': [], 'build': []}
    found = selection.selection_manifest(
        irrelevant, populations, hosted={'//tests:hosted'}, hosted_arm64={'//tests:disk'},
        base='b' * 40, head='a' * 40, mode='main', shard_counts={'amd64': 2, 'arm64': 4})
    assert set(found['architectures']) == {'amd64', 'arm64'}
    assert found['hosted'] == ['//tests:hosted']
    assert found['hosted_arm64'] == ['//tests:disk']
    assert found['architectures']['amd64']['population'] == ['//tests:disk', '//tests:one']
    assert found['architectures']['arm64']['population'] == ['//tests:one']


@pytest.mark.parametrize('size,heavy_seconds,children', [
    (0, 1, 0), (5, 1, 0), (30, 0.1, 0), (31, 1, 2),
    (61, 1, 3), (5, 80, 2), (1, 80, 1), (180, 1, 6),
])
def test_impacted_pr_uses_only_the_needed_remote_runners(size, heavy_seconds, children):
    tests = [f'//tests:test_{index:03d}' for index in range(180)]
    builds = ['//:lib_a', '//:lib_b']
    hosted = '//tests:test_hosted'
    selected = tests[:size]
    found = selection.selection_manifest(
        {'selection': 'impacted', 'selected': [*selected, hosted], 'build': builds},
        {'amd64': {'targets': tests + builds, 'tests': tests}}, hosted={hosted},
        base='b' * 40, head='a' * 40, mode='pr',
        durations={**dict.fromkeys(tests, 0.1 if heavy_seconds == 0.1 else 1), tests[0]: heavy_seconds})
    row = found['architectures']['amd64']
    assert (0 if found.get('inline') else len(row['shards'])) == children
    assert found['hosted'] == [hosted]
    assert row['tests'] == selected
    assert sorted(label for shard in row['shards'] for label in shard) == builds + selected
    if selected:
        assert all(set(shard).intersection(selected) for shard in row['shards'])
    else:
        assert len(row['shards']) == 1


def test_empty_docs_plan_and_partial_selection_keep_their_exact_scope():
    populations = {'amd64': {'targets': ['//:core', '//tests:test_consumer',
                                        '//tests:test_unrelated'], 'tests': sorted(TESTS)}}
    for changed, impacted, expected in [({'README.md'}, set(), []),
            ({'prismaquant/core.py'}, {'//:core', '//tests:test_consumer'},
             ['//:core', '//tests:test_consumer'])]:
        selected = decision(changed, impacted=impacted, used={'prismaquant/core.py'})
        found = selection.selection_manifest(selected, populations, hosted=set(),
            base='b' * 40, head='a' * 40, mode='pr', shard_counts={'amd64': 2})
        assert found['architectures']['amd64']['population'] == expected
        assert found.get('inline', False) is bool(expected)
        assert found['architectures']['amd64']['shards'] == ([expected] if expected else [])


@pytest.mark.parametrize('fault', ['missing_arch', 'unknown_selected', 'foreign_test', 'overlap'])
def test_selection_manifest_refuses_incomplete_or_contradictory_population(fault):
    populations = {'amd64': {'targets': ['//tests:one'], 'tests': ['//tests:one']}}
    selected = {'selection': 'fallback', 'selected': ['//tests:one'], 'build': ['//...']}
    hosted = set()
    mode = 'main' if fault == 'missing_arch' else 'pr'
    if fault == 'unknown_selected':
        selected = {'selection': 'impacted', 'selected': ['//tests:missing'], 'build': []}
    if fault == 'foreign_test':
        populations['amd64']['tests'].append('//tests:foreign')
    if fault == 'overlap':
        hosted.add('//tests:one')
    with pytest.raises(selection.SelectionError):
        selection.selection_manifest(selected, populations, hosted=hosted,
            base='b' * 40, head='a' * 40, mode=mode, shard_counts={'amd64': 2, 'arm64': 4})


def test_wheel_repository_inventory_keeps_each_canonical_package_separate():
    found = selection.wheel_repositories([
        '@@rules_python++pip+pq_pip_linux_amd64_numpy//:pkg',
        '@@rules_python++pip+pq_pip_linux_amd64_torch//:pkg',
        '@@rules_python++pip+pq_pip_linux_arm64_numpy//:pkg',
        '@@rules_python++pip+pq_pip_linux_amd64_numpy//:site-packages/numpy/__init__.py',
        '@@rules_python++pip+pq_pip//numpy:pkg',
        '@@rules_python+//python:defs.bzl', '//tests:test_consumer',
    ])
    assert found == ['rules_python++pip+pq_pip_linux_amd64_numpy',
                     'rules_python++pip+pq_pip_linux_amd64_torch',
                     'rules_python++pip+pq_pip_linux_arm64_numpy']


@pytest.mark.parametrize('labels', [[], ['//tests:test_consumer'],
    ['@@rules_python++pip+pq_pip//numpy:pkg']])
def test_missing_canonical_wheel_inventory_refuses_opaque_hub_selection(tmp_path, labels):
    # Only bazel-diff needs the wheels; a main-repository query for the direct path names none.
    assert selection.wheel_repositories(labels) == []
    population = {'wheel_repositories': selection.wheel_repositories(labels)}
    with pytest.raises(selection.SelectionError, match='revision graph'):
        selection.collect_revision(ROOT, tmp_path, 'amd64', java='java', jar=tmp_path / 'v42.jar',
                                   runner=None, queried={'population': population, 'query': tmp_path / 'q'})


def test_bazel_diff_impact_query_uses_both_private_graph_snapshots(tmp_path):
    command = selection.impacted_targets_command('java', tmp_path / 'v42.jar',
        tmp_path / 'head-source', tmp_path / 'pinned-bazel',
        tmp_path / 'base.json', tmp_path / 'head.json', tmp_path / 'impacted.txt')
    assert command == ['java', '-jar', str(tmp_path / 'v42.jar'), 'get-impacted-targets',
        '--workspacePath', str(tmp_path / 'head-source'),
        '--bazelPath', str(tmp_path / 'pinned-bazel'),
        '--targetType', 'Rule',
        '--startingHashes', str(tmp_path / 'base.json'),
        '--finalHashes', str(tmp_path / 'head.json'),
        '--output', str(tmp_path / 'impacted.txt')]


def test_revision_graph_retains_wheel_hashes_and_source_edges_privately(tmp_path, monkeypatch):
    rows = [
        {'rule': {'name': '//tests:test_consumer', 'ruleClass': 'py_test'}},
        {'sourceFile': {'name': '//prismaquant:core.py'}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                  'ruleClass': 'py_library'}},
    ]
    calls = []
    monkeypatch.setenv('MERGIFY_TOKEN', 'test-controller-only')
    monkeypatch.setenv('GITHUB_TOKEN', 'test-controller-only')

    def remote_command(command, **kwargs):
        calls.append(command)
        assert kwargs['cwd'] == ROOT
        assert 'MERGIFY_TOKEN' not in kwargs['env']
        assert 'GITHUB_TOKEN' not in kwargs['env']
        if command[1] == 'query':
            return SimpleNamespace(returncode=0, stdout='\n'.join(map(json.dumps, rows)))
        assert command[3] == 'generate-hashes'
        wheel_file = Path(command[command.index('--fineGrainedHashExternalReposFile') + 1])
        assert wheel_file.read_text() == '@@rules_python++pip+pq_pip_numpy\n'
        Path(command[-1]).write_text(json.dumps({'hashes': {'//tests:test_consumer': 'Rule#abc'},
                                               'metadata': {'moduleGraphJson': '{}'}}))
        Path(command[command.index('--depEdgesFile') + 1]).write_text(
            json.dumps({'//tests:test_consumer': ['//prismaquant:core.py']}))
        return SimpleNamespace(returncode=0, stdout='private diagnostic')

    graph = selection.collect_revision(ROOT, tmp_path, 'amd64', java='java',
        jar=tmp_path / 'v42.jar', runner=remote_command)
    assert graph['population']['tests'] == ['//tests:test_consumer']
    assert graph['population']['used_sources'] == ['prismaquant/core.py']
    assert graph['hashes'].parent == graph['edges'].parent == graph['query'].parent == tmp_path
    assert json.loads(graph['hashes'].read_text())['hashes']['//tests:test_consumer'] == 'Rule#abc'
    assert json.loads(graph['query'].read_text().splitlines()[0]) == rows[0]
    assert calls[0][:3] == ['bazel', 'query', 'deps(//...) union buildfiles(//...)']
    assert '--output=streamed_jsonproto' in calls[0]
    assert '--keep_going=false' in calls[0]


def test_v42_adapter_qualifies_the_native_sdist_repository_failure_shape(tmp_path):
    # Native ffaecdd3 refused the bare repo as an invalid package path.
    repo = 'rules_python++pip+pq_pip_312__sdist_52ec077b'
    rows = [{'rule': {'name': '//tests:consumer', 'ruleClass': 'py_test'}},
            {'rule': {'name': '@@' + repo + '//:pkg', 'ruleClass': 'py_library'}}]
    population = selection.query_population(rows, 'amd64')
    assert population['wheel_repositories'] == [repo]

    def hashes(command, **kwargs):
        wheels = Path(command[command.index('--fineGrainedHashExternalReposFile') + 1])
        patterns = [line + '//...:all-targets' for line in wheels.read_text().splitlines()]
        assert patterns == ['@@' + repo + '//...:all-targets']
        Path(command[-1]).write_text('{"//tests:consumer":"Rule#hash"}')
        Path(command[command.index('--depEdgesFile') + 1]).write_text('{}')
        return SimpleNamespace(returncode=0)

    selection.collect_revision(ROOT, tmp_path, 'amd64', java='java',
        jar=tmp_path / 'v42.jar', runner=hashes,
        queried={'population': population, 'query': tmp_path / 'query.jsonl'})


@pytest.mark.parametrize('fault', ['query_exit', 'query_invalid', 'missing_hashes', 'empty_hashes'])
def test_revision_graph_refuses_partial_external_evidence(tmp_path, fault):
    def incomplete(command, **kwargs):
        if command[1] == 'query':
            rows = [{'rule': {'name': '//tests:test_consumer', 'ruleClass': 'py_test'}},
                    {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                              'ruleClass': 'py_library'}}]
            return SimpleNamespace(returncode=1 if fault == 'query_exit' else 0,
                stdout='invalid' if fault == 'query_invalid' else '\n'.join(map(json.dumps, rows)))
        Path(command[command.index('--depEdgesFile') + 1]).write_text('{}')
        if fault == 'empty_hashes':
            Path(command[-1]).write_text('{"hashes": {}}')
        return SimpleNamespace(returncode=0, stdout='')

    with pytest.raises(selection.SelectionError, match='graph'):
        selection.collect_revision(ROOT, tmp_path, 'amd64', java='java',
            jar=tmp_path / 'v42.jar', runner=incomplete)


@pytest.mark.parametrize('cached', [None, b'wrong jar', b'pinned v42 jar'])
def test_v42_jar_is_hash_checked_before_use_or_reuse(tmp_path, monkeypatch, cached):
    content = b'pinned v42 jar'
    monkeypatch.setattr(selection, 'BAZEL_DIFF_SHA256', bytes_sha256hex(content))
    path = tmp_path / 'bazel-diff-v42.0.0.jar'
    if cached is not None:
        path.write_bytes(cached)
    requested = []

    def download(url):
        requested.append(url)
        return content

    assert selection.bazel_diff_jar(tmp_path, fetch=download) == path
    assert path.read_bytes() == content
    assert requested == ([] if cached == content else [selection.BAZEL_DIFF_URL])


def test_unverified_jar_is_never_written_or_executed(tmp_path):
    with pytest.raises(selection.SelectionError, match='checksum'):
        selection.bazel_diff_jar(tmp_path, fetch=lambda url: b'untrusted jar')
    assert not (tmp_path / 'bazel-diff-v42.0.0.jar').exists()


@pytest.mark.parametrize('module', ['bazel_selection.py', 'bazel_gate.py', 'remote_gate.py'])
def test_gate_modules_load_without_repository_pythonpath(tmp_path, module):
    # Run's allowlisted child environment intentionally omits PYTHONPATH.
    loaded = subprocess.run([sys.executable, '-I', '-c',
        'import runpy,sys;runpy.run_path(sys.argv[1],run_name="pq_gate_import_probe")',
        str(ROOT / 'tools/ci' / module)], cwd=tmp_path, env={},
        text=True, capture_output=True, check=False)
    assert loaded.returncode == 0, loaded.stderr


@pytest.mark.parametrize('changed,impacted,used,expected_scopes,all_scopes', [
    ({'prismaquant/core.py'}, {'//:core', '//tests:test_consumer'},
     {'prismaquant/core.py'}, ['//', '//tests'], False),
    ({'MODULE.bazel'}, set(), set(), [], True),
])
def test_manifest_preserves_mergify_scope_selection(
        changed, impacted, used, expected_scopes, all_scopes):
    selected = decision(changed, impacted=impacted, used=used)
    populations = {'amd64': {'targets': ['//:core', *sorted(TESTS)],
                             'tests': sorted(TESTS)}}
    found = selection.selection_manifest(selected, populations, hosted=set(),
        base='b' * 40, head='a' * 40, mode='pr')
    assert found['scopes'] == expected_scopes
    assert found['all_scopes'] is all_scopes
    assert found['reason'] == selected['reason']


@pytest.mark.parametrize('changed', ['uv.lock', 'prismaquant/core.py'])
def test_graph_comparison_uses_v42_results_and_keeps_wheel_selection_narrow(tmp_path, changed):
    population = {'tests': sorted(TESTS), 'used_sources': [changed], 'excluded': []}
    base = {'hashes': tmp_path / 'base.json'}
    head = {'hashes': tmp_path / 'head.json', 'population': population}

    def compare(command, **kwargs):
        assert command[3] == 'get-impacted-targets'
        assert command[command.index('--startingHashes') + 1] == str(base['hashes'])
        assert command[command.index('--finalHashes') + 1] == str(head['hashes'])
        assert '--targetType' in command and command[command.index('--targetType') + 1] == 'Rule'
        assert 'BUILDBUDDY_API_KEY' not in kwargs['env']
        assert 'MERGIFY_TOKEN' not in kwargs['env']
        Path(command[command.index('--output') + 1]).write_text('@//tests:test_consumer\n')
        return SimpleNamespace(returncode=0)

    found = selection.compare_graphs(base, head, {changed}, set(), tmp_path,
        java='java', jar=tmp_path / 'v42.jar', root=tmp_path / 'head-source',
        bazel=tmp_path / 'pinned-bazel', runner=compare)
    assert found['selection'] == 'impacted'
    assert found['selected'] == ['//tests:test_consumer']
    assert found['all_scopes'] is False


@pytest.mark.parametrize('fault', ['base_missing', 'diff_exit', 'invalid_output', 'output_missing'])
def test_graph_comparison_errors_fall_back_to_the_complete_queried_head(tmp_path, fault):
    head = {'hashes': tmp_path / 'head.json',
        'population': {'tests': sorted(TESTS), 'used_sources': ['prismaquant/core.py'], 'excluded': []}}
    base = None if fault == 'base_missing' else {'hashes': tmp_path / 'base.json'}

    def failed_comparison(command, **kwargs):
        assert base is not None, 'missing base cannot start a comparison'
        if fault == 'invalid_output':
            Path(command[command.index('--output') + 1]).write_text('not-a-bazel-label\n')
        return SimpleNamespace(returncode=1 if fault == 'diff_exit' else 0)

    found = selection.compare_graphs(base, head, {'prismaquant/core.py'}, set(), tmp_path,
        java='java', jar=tmp_path / 'v42.jar', root=tmp_path / 'head-source',
        runner=failed_comparison)
    assert found['selection'] == 'fallback'
    assert found['selected'] == sorted(TESTS)
    assert found['build'] == ['//...']
    assert found['all_scopes'] is True


def test_impacted_hosted_consumer_survives_query_to_manifest_routing():
    hosted = '//tests:test_hosted_consumer'
    population = selection.query_population([
        {'rule': {'name': '//tests:test_consumer', 'ruleClass': 'py_test'}},
        {'rule': {'name': hosted, 'ruleClass': 'py_test', 'attribute': [
            {'name': 'tags', 'stringListValue': ['manual', 'gate-lane-hosted']}]}},
        {'sourceFile': {'name': '//prismaquant:core.py'}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                  'ruleClass': 'py_library'}},
    ], 'amd64')
    selected = selection.gate_decision({'prismaquant/core.py'}, set(), {hosted},
        set(population['used_sources']), set(population['tests']))
    found = selection.selection_manifest(selected, {'amd64': population},
        hosted=population['hosted'], base='b' * 40, head='a' * 40, mode='pr')
    assert found['hosted'] == [hosted]
    assert found['architectures']['amd64']['population'] == []
    assert found['scopes'] == ['//tests']
    assert found['selection'] == 'impacted'


@pytest.mark.parametrize('unknown', [False, True])
def test_impacted_quarantined_rule_is_excluded_but_hosted_and_unknown_routes_are_preserved(
        tmp_path, unknown):
    hosted, quarantined = '//tests:hosted', '//tests:g3job/test_g3'
    population = selection.query_population([
        {'rule': {'name': '//tests:cpu', 'ruleClass': 'py_test'}},
        {'rule': {'name': hosted, 'ruleClass': 'py_test', 'attribute': [
            {'name': 'tags', 'stringListValue': ['manual', 'gate-lane-hosted']}]}},
        {'rule': {'name': quarantined, 'ruleClass': 'py_test', 'attribute': [
            {'name': 'tags', 'stringListValue': ['manual', 'gate-issue-3181']}]}},
        {'sourceFile': {'name': '//tools:tessera_campaign_container.py'}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg',
                  'ruleClass': 'py_library'}},
    ], 'amd64')
    impacted = ['//tests:cpu', hosted, quarantined]
    if unknown:
        impacted.append('//tests:unknown')

    def compare(command, **kwargs):
        Path(command[command.index('--output') + 1]).write_text('\n'.join(impacted) + '\n')
        return SimpleNamespace(returncode=0)

    decision = selection.compare_graphs({'hashes': tmp_path / 'base.json'},
        {'hashes': tmp_path / 'head.json', 'population': population},
        {'tools/tessera_campaign_container.py'}, set(), tmp_path,
        java='java', jar=tmp_path / 'v42.jar', root=tmp_path, runner=compare)
    if unknown:
        with pytest.raises(selection.SelectionError, match='outside the queried population'):
            selection.selection_manifest(decision, {'amd64': population},
                hosted=population['hosted'], base='b' * 40, head='a' * 40, mode='pr')
    else:
        manifest = selection.selection_manifest(decision, {'amd64': population},
            hosted=population['hosted'], base='b' * 40, head='a' * 40, mode='pr')
        assert manifest['hosted'] == [hosted]
        assert manifest['architectures']['amd64']['population'] == ['//tests:cpu']
        assert manifest['architectures']['amd64']['tests'] == ['//tests:cpu']
        assert manifest['selection'] == 'impacted'


def _planning_repository(root, extra):
    def git(*args):
        return subprocess.run(['git', *args], cwd=root, check=True,
            text=True, capture_output=True).stdout.strip()
    source = root / 'prismaquant/core.py'
    source.parent.mkdir(parents=True)
    git('init', '--quiet')
    (root / 'BUILD.bazel').write_text('base\n')
    (root / 'prismaquant/BUILD.bazel').write_text('base\n')
    (root / 'tests').mkdir()
    (root / 'tests/BUILD.bazel').write_text('base\n')
    (root / 'old.txt').write_text('old\n')
    if extra == 'symlink':
        (root / 'link.py').symlink_to('prismaquant/core.py')
    durations = root / selection.DURATIONS_PATH
    if extra == 'test_shards':
        durations.parent.mkdir(parents=True)
    pin = root / extra if extra and extra.startswith('prismaquant/') else None
    if pin:
        pin.parent.mkdir(parents=True, exist_ok=True)
    for content in ('base\n', 'head\n'):
        source.write_text('base\n' if extra == 'test_shards' else content)
        if pin:
            pin.write_text(content)
        if extra == 'test_shards':
            shards = '    shard_count = 8,\n' if content == 'base\n' else ''
            (root / 'tests/BUILD.bazel').write_text(
                'pq_py_test(\n    name = "test_unrelated",\n'
                '    path = "tests/test_unrelated.py",\n    library = ":test_unrelated_lib",\n'
                f'{shards}    timeout = "moderate",\n)\n')
            seconds = 481.9 if content == 'base\n' else 30
            durations.write_text(json.dumps({'files': {'tests/test_unrelated.py': seconds}}))
        elif content == 'head\n' and extra == 'build':
            (root / 'prismaquant/BUILD.bazel').write_text('head\n')
        elif content == 'head\n' and extra == 'added_test':
            (root / 'BUILD.bazel').write_text('base\nfilegroup(\n    name = "added",\n)\n')
            (root / 'tests/BUILD.bazel').write_text('base\npq_py_test(\n    name = "test_new",\n    path = "tests/test_new.py",\n)\n')
            (root / 'tests/test_new.py').write_text('def test_new():\n    assert True\n')
        elif content == 'head\n' and extra == 'build_header':
            (root / 'tests/BUILD.bazel').write_text('head\n')
        elif content == 'head\n' and extra == 'delete':
            (root / 'old.txt').unlink()
        elif content == 'head\n' and extra == 'rename':
            (root / 'old.txt').rename(root / 'new.txt')
        elif content == 'head\n' and extra == 'fallback':
            (root / 'MODULE.bazel').write_text('head\n')
        git('add', '--all')
        git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
            'commit', '--quiet', '-m', content.strip())
    return root, tuple(reversed(git('log', '-2', '--format=%H').splitlines()))


@pytest.fixture(scope='module')
def planning_seed(tmp_path_factory):
    @cache
    def prepare(extra):
        return _planning_repository(tmp_path_factory.mktemp('bazel-planning'), extra)
    return prepare


@pytest.fixture
def planning_history(tmp_path, request, monkeypatch, planning_seed):
    extra = getattr(request, 'param', None)
    if extra == 'check_build':
        extra = 'build'
    else:
        monkeypatch.setattr(selection, 'Popen', lambda *args, **kwargs:
                            SimpleNamespace(returncode=0, wait=lambda: 0))
    seed, revisions = planning_seed(extra)
    return shutil.copytree(seed, tmp_path / 'repo', symlinks=True), revisions


@pytest.mark.parametrize('timed', [False, True])
def test_fallback_planner_maps_measured_file_times_into_six_balanced_shards(
        tmp_path, planning_history, monkeypatch, timed):
    root, (_, head) = planning_history
    tests = [f'//tests:test_pq_fallback_cost_{index}' for index in range(12)]
    files = {'tests/' + f'test_pq_fallback_cost_{index}.py': seconds
             for index, seconds in enumerate([40, 39, 38, 37, 36, 35, 6, 5, 4, 3, 2, 1])}
    if timed:
        timing_file = root / selection.DURATIONS_PATH
        timing_file.parent.mkdir(parents=True)
        timing_file.write_text(json.dumps({'files': files}))
    population = selection.query_population([
        *[{'rule': {'name': label, 'ruleClass': 'py_test'}} for label in tests],
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg', 'ruleClass': 'py_library'}},
    ], 'amd64')
    monkeypatch.setattr(selection, 'query_revision', lambda *args, **kwargs: {'population': population})
    # An empty source diff takes the full fallback without launching an impact query.
    document = selection.plan_revisions(root, tmp_path / 'private', base=head, head=head, mode='pr')
    row = document['architectures']['amd64']
    assert document['selection'] == 'fallback'
    assert len(row['shards']) == 6
    assert sorted(label for shard in row['shards'] for label in shard) == sorted(tests)
    if timed:
        assert [sum(files[label[2:].replace(':', '/') + '.py'] for label in shard)
                for shard in row['shards']] == [41] * 6
    else:
        assert [len(shard) for shard in row['shards']] == [2] * 6


@pytest.mark.parametrize('planning_history', ['check_build'], indirect=True)
@pytest.mark.parametrize('mode,fault', [
    ('pr', None), ('pr', 'missing_base'), ('pr', 'hash_failure'), ('pr', 'base_hash_failure'),
    ('pr', 'comparison_failure'), ('main', None), ('pr', 'stale_build'), ('pr', 'head_query'), ('pr', 'both'),
    ('pr', 'launch_and_query'), ('pr', 'interrupted'),
])
def test_revision_planner_binds_real_git_sources_and_retains_full_fallback(
        tmp_path, planning_history, monkeypatch, capsys, mode, fault):
    root, (base, head) = planning_history
    if fault == 'missing_base':
        base = 'c' * 40
    calls, hashed_sources, outputs = [], [], []
    head_done = False
    launch_fails, interrupted = fault == 'launch_and_query', fault == 'interrupted'
    build_fails, query_fails = fault in ('stale_build', 'both'), fault in ('head_query', 'both', 'launch_and_query')
    build_stderr, query_stderr = 'Generated files are stale: BUILD.bazel', 'private HEAD query diagnostic'
    source = root / 'prismaquant/core.py'
    rows = [
        {'rule': {'name': label, 'ruleClass': 'py_test'}} for label in sorted(TESTS)
    ] + [{'sourceFile': {'name': '//prismaquant:core.py'}},
         {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg', 'ruleClass': 'py_library'}}]

    class BuildCheck:
        returncode = None
        killed = False

        def wait(self):
            assert head_done and self.killed == interrupted
            self.returncode = -9 if self.killed else int(build_fails)
            return self.returncode

        def kill(self):
            self.killed = True

    build = BuildCheck()

    def start_check(command, *, cwd, env, stdout, stderr):
        assert command == [sys.executable, '-B', *BUILD_CHECK]
        assert cwd == root and env == selection.child_environment()
        assert source.read_text() == 'head\n'
        assert stdout.seekable() and stderr.seekable()
        outputs.extend((stdout, stderr))
        if launch_fails:
            raise OSError(build_stderr)
        os.write(stderr.fileno(), (build_stderr + '\n').encode())
        return build

    def assert_joined():
        assert head_done and (launch_fails or build.returncode is not None)
        assert all(handle.closed for handle in outputs)

    def planning_command(command, **kwargs):
        calls.append(command)
        assert not {'BUILDBUDDY_API_KEY', 'MERGIFY_TOKEN', 'GITHUB_TOKEN'} & set(kwargs['env'])
        if command[0] == 'git':
            if command[1] == 'fetch':
                assert not outputs
                return SimpleNamespace(returncode=1)
            if command[1] == 'read-tree':
                assert_joined()
                assert not (build_fails or query_fails)
            return subprocess.run(command, **kwargs)
        if command[1] == 'query':
            if not head_done:
                assert len(outputs) == 2 and build.returncode is None
                assert source.read_text() == 'head\n'
                if interrupted:
                    raise KeyboardInterrupt
                if query_fails:
                    return SimpleNamespace(returncode=1, stderr=query_stderr)
            else:
                assert_joined()
                assert source.read_text() == 'base\n'
            return SimpleNamespace(returncode=0, stdout='\n'.join(map(json.dumps, rows)))
        if command[3] == 'generate-hashes':
            assert_joined()
            hashed_sources.append(source.read_text())
            Path(command[-1]).write_text('{"hashes": {"//tests:test_consumer": "Rule#hash"}}')
            Path(command[command.index('--depEdgesFile') + 1]).write_text('{}')
            failed = fault == 'hash_failure' or (fault, hashed_sources[-1]) == ('base_hash_failure', 'base\n')
            return SimpleNamespace(returncode=int(failed))
        assert command[3] == 'get-impacted-targets'
        assert command[command.index('--workspacePath') + 1] == str(root)
        assert command[command.index('--bazelPath') + 1] == 'bazel'
        Path(command[command.index('--output') + 1]).write_text('//tests:test_consumer\n')
        return SimpleNamespace(returncode=1 if fault == 'comparison_failure' else 0)

    query, plan, publish = selection.query_revision, selection.plan_revisions, selection.artifacts.publish_json

    def observe_query(root, directory, *args, **kwargs):
        nonlocal head_done
        try:
            return query(root, directory, *args, **kwargs)
        finally:
            if directory.name == 'head':
                head_done = True

    def plan_fixture(_root, directory, **kwargs):
        return plan(root, directory, **kwargs, java='java', jar=tmp_path / 'v42.jar', runner=planning_command)

    def publish_after_readers(*args):
        assert_joined()
        return publish(*args)

    upload = tmp_path / 'upload'
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'plan-test-secret-sentinel')
    monkeypatch.setattr(selection.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(selection.artifacts, 'scan_runtime_available', lambda: True)
    monkeypatch.setattr(selection.artifacts, 'publish_json', publish_after_readers)
    monkeypatch.setattr(selection, 'Popen', start_check)
    monkeypatch.setattr(selection, 'query_revision', observe_query)
    monkeypatch.setattr(selection, 'plan_revisions', plan_fixture)
    args = ['plan', '--mode', mode, '--base', base, '--head', head, '--branch', 'bbrun/cutover']
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            selection.main(args)
        assert_joined()
        assert build.killed and not hashed_sources and not list(upload.iterdir())
        return

    code = selection.main(args)
    assert source.read_text() == 'head\n'
    assert subprocess.run(['git', 'status', '--porcelain'], cwd=root, check=True,
                          text=True, capture_output=True).stdout == ''
    if build_fails or query_fails:
        assert code == 75 and not hashed_sources
        assert {path.name for path in upload.iterdir()} == {'plan-refusal.json'}
        detail = json.loads((upload / 'plan-refusal.json').read_text())['error']
        diagnostics = [build_stderr if launch_fails else f'BUILD check failed: {build_stderr}', query_stderr]
        assert [message in detail for message in diagnostics] == [build_fails or launch_fails, query_fails]
        if query_fails and (build_fails or launch_fails):
            assert detail.index(diagnostics[0]) < detail.index(query_stderr)
        assert (diagnostics[0] + '\nrevision graph query is incomplete or unavailable' in detail) == (
            query_fails and (build_fails or launch_fails))
        output = capsys.readouterr()
        assert all(message not in output.out + output.err for message in (build_stderr, query_stderr))
        return

    assert code == 0
    # Compare the published bytes with the expected manifest for this fixture.
    full = bool(fault or mode == 'main')
    tests = sorted(TESTS) if full else ['//tests:test_consumer']
    reason = {'main': ['post-merge full record'], 'comparison_failure': ['selection error: graph comparison unavailable']}
    expected = {'schema': 'prismaquant.bazel-shards.v1', 'mode': mode, 'base': base, 'head': head,
        'selection': 'fallback' if full else 'impacted', 'scopes': [] if full else ['//tests'],
        'all_scopes': full, 'reason': reason.get(fault or mode, ['source or graph evidence unavailable'] if full else []),
        'hosted': [], 'hosted_arm64': [], 'architectures': {
            arch: {'population': tests, 'tests': tests, 'shards': [[label] for label in tests]}
            for arch in (('amd64', 'arm64') if mode == 'main' else ('amd64',))}}
    assert (upload / 'shard-manifest.json').read_bytes() == (json.dumps(expected, sort_keys=True) + '\n').encode()
    if mode == 'pr' and fault in (None, 'comparison_failure', 'base_hash_failure'):
        # The base half runs in the head workspace, which then returns to head.
        assert hashed_sources == ['head\n', 'base\n']
    if mode == 'main':
        assert not hashed_sources
        assert not any(command[0] == 'java' for command in calls)


@pytest.fixture
def revision_plan(tmp_path, planning_history):
    root, (base, head) = planning_history
    rows = [
        {'sourceFile': {'name': '//prismaquant:core.py'}},
        {'rule': {'name': '//prismaquant:gen', 'ruleClass': 'genrule',
                  'ruleInput': ['@//prismaquant:core.py']}},
        {'generatedFile': {'name': '//prismaquant:core.json', 'generatingRule': '@//prismaquant:gen'}},
        {'rule': {'name': '//tests:test_consumer', 'ruleClass': 'py_test',
                  'ruleInput': ['//prismaquant:core.json']}},
        {'rule': {'name': '//tests:test_manual', 'ruleClass': 'py_test',
                  'ruleInput': ['//prismaquant:core.py'],
                  'attribute': [{'name': 'tags', 'stringListValue': ['manual']}]}},
        {'rule': {'name': '//tests:test_unrelated', 'ruleClass': 'py_test'}},
        {'rule': {'name': '@@rules_python++pip+pq_pip_numpy//:pkg', 'ruleClass': 'py_library'}},
    ]
    for build, reader in (('//:BUILD.bazel', 'test_root_build'), ('//tests:BUILD.bazel', 'test_package_build')):
        rows.extend([{'sourceFile': {'name': build}},
                     {'rule': {'name': f'//tests:{reader}', 'ruleClass': 'py_test', 'ruleInput': [build]}}])
    new_test = root / 'tests/test_new.py'
    tools, queries = [], []

    def planning_command(command, **kwargs):
        if command[0] == 'git':
            return subprocess.run(command, **kwargs)
        if command[1] == 'query':
            queries.append(command[2])
            targets = rows
            if new_test.is_file():
                targets = rows + [{'sourceFile': {'name': '//tests:test_new.py'}},
                                  {'rule': {'name': '//tests:test_new', 'ruleClass': 'py_test',
                                            'ruleInput': ['//tests:test_new.py']}}]
            return SimpleNamespace(returncode=0, stdout='\n'.join(map(json.dumps, targets)))
        tools.append(command[3])
        if command[3] == 'generate-hashes':
            Path(command[-1]).write_text('{"hashes": {"//tests:test_consumer": "Rule#hash"}}')
            Path(command[command.index('--depEdgesFile') + 1]).write_text('{}')
        else:
            Path(command[command.index('--output') + 1]).write_text('//tests:test_consumer\n')
        return SimpleNamespace(returncode=0)

    table = root / selection.CYCLE_PATH
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(json.dumps({'members': {'prismaquant/core.py': {
        'target': '//prismaquant:gen', 'whole': None,
        'importers': ['//tests:test_consumer'] if new_test.is_file() else []}}}))
    found = selection.plan_revisions(root, tmp_path / 'private', base=base, head=head,
        mode='pr', java='java', jar=tmp_path / 'v42.jar', runner=planning_command)
    return found, tools, queries


def test_modified_only_diff_selects_the_head_reverse_closure_without_bazel_diff(revision_plan):
    found, tools, queries = revision_plan
    assert not tools
    assert found['selection'] == 'impacted'
    assert found['architectures']['amd64']['population'] == ['//prismaquant:gen', '//tests:test_consumer']
    assert found['rules'] == {'prismaquant/core.py': 'whole target (no test within two imports): 1 tests'}
    assert found['shadow_v1'] == ['//tests:test_consumer']
    assert queries == [selection.MAIN_QUERY]


@pytest.mark.parametrize('planning_history', [
    'prismaquant/tessera_runtime/tessera_serving_runtime_pin.json',
    'prismaquant/tessera_runtime_contract.py',
], ids=['serving', 'development'], indirect=True)
def test_tessera_pin_change_requires_v12_scope_proof_in_pr_plan(
        tmp_path, planning_history, request, monkeypatch):
    root, (base, head) = planning_history
    pin = request.node.callspec.params['planning_history']
    lane = '//tests:test_tessera_lane_v12'
    consumer = '//tests:test_consumer'
    rows = [
        {'sourceFile': {'name': '//prismaquant:core.py'}},
        {'sourceFile': {'name': '//' + pin.replace('/', ':', 1)}},
        {'rule': {'name': consumer, 'ruleClass': 'py_test', 'ruleInput': ['//prismaquant:core.py']}},
    ]
    table = root / selection.CYCLE_PATH
    table.parent.mkdir(parents=True)
    table.write_text('{"members": {}}')

    def plan(kind=None, tags=()):
        targets = rows + ([{'rule': {'name': lane, 'ruleClass': kind,
            'attribute': [{'name': 'tags', 'stringListValue': list(tags)}]}}] if kind else [])
        population = selection.query_population(targets, 'amd64')
        monkeypatch.setattr(selection, 'query_revision', lambda *args, **kwargs: {'population': population})
        return selection.plan_revisions(root, tmp_path / 'private', base=base, head=head, mode='pr')

    document = plan('py_test')
    assert document['selection'] == 'impacted'
    row = document['architectures']['amd64']
    assert row['tests'] == [consumer, lane]
    assert any(lane in shard for shard in row['shards'])
    for kind, tags in [(None, ()), ('py_library', ()), ('py_test', ('manual',)),
                       ('py_test', ('manual', 'gate-lane-hosted'))]:
        with pytest.raises(selection.SelectionError, match=lane):
            plan(kind, tags)


@pytest.mark.parametrize('planning_history', ['added_test'], indirect=True)
def test_direct_path_selects_the_added_test_file(revision_plan):
    found, _, queries = revision_plan
    assert '//tests:test_new' in found['architectures']['amd64']['tests'], (
        'an added test that the gate does not run is a hole in the gate')
    assert found['selection'] == 'impacted'
    assert queries == [selection.MAIN_QUERY]


@pytest.mark.parametrize('planning_history', ['added_test'], indirect=True)
def test_direct_path_selects_generated_build_readers_and_uses_cycle_table(revision_plan):
    found, tools, queries = revision_plan
    assert queries == [selection.MAIN_QUERY]
    assert not tools
    assert found['architectures']['amd64']['tests'] == [
        '//tests:test_consumer', '//tests:test_new', '//tests:test_package_build', '//tests:test_root_build']
    assert found['rules'] == {'prismaquant/core.py': 'module-level, cycle member: 1 tests'}


@pytest.mark.parametrize('planning_history', ['test_shards'], indirect=True)
def test_direct_path_selects_test_with_changed_shard_count(revision_plan):
    found, tools, queries = revision_plan
    assert queries == [selection.MAIN_QUERY]
    assert not tools
    assert found['selection'] == 'impacted'
    assert found['architectures']['amd64']['tests'] == [
        '//tests:test_package_build', '//tests:test_unrelated'
    ], 'A shard_count change must select the test and the BUILD file reader.'


@pytest.mark.parametrize('planning_history', ['build_header'], indirect=True)
def test_generated_build_change_outside_rule_blocks_selects_the_full_suite(revision_plan):
    found, tools, _ = revision_plan
    assert not tools
    assert found['selection'] == 'fallback', 'a BUILD change that no rule block shows must not shrink the gate'


@pytest.mark.parametrize('planning_history', ['build', 'delete', 'rename', 'symlink'], indirect=True)
def test_other_graph_changes_use_bazel_diff(revision_plan):
    _, tools, queries = revision_plan
    assert tools == ['generate-hashes', 'generate-hashes', 'get-impacted-targets']
    assert queries == [selection.DEPS_QUERY] * 2


@pytest.mark.parametrize('planning_history', ['fallback'], indirect=True)
def test_added_fallback_file_still_selects_the_full_suite(revision_plan):
    found, tools, queries = revision_plan
    assert queries == [selection.DEPS_QUERY]
    assert not tools
    assert found['selection'] == 'fallback'
    assert found['reason'] == ['MODULE.bazel']


@pytest.mark.parametrize('layout', ['file list', 'filegroup'])
def test_a_new_test_file_selects_the_whole_tree_readers_in_both_build_layouts(layout):
    def rule(label, kind, *inputs):
        return {'rule': {'name': label, 'ruleClass': kind, 'ruleInput': list(inputs)}}
    closure = min(selection.CLOSURE_TESTS).split(':')[1]  # a whole-repository reader with the whole closure
    files = ['//tests:test_new.py', '//tests:test_old.py', '//tests:test_reader.py', f'//tests:{closure}.py']
    group = [rule('//tests:test_files', 'filegroup', *files)] if layout == 'filegroup' else []
    data = ['//tests:test_files'] if group else files
    rows = [{'sourceFile': {'name': name}} for name in files + ['//:prismaquant/core.py']] + group + [
        rule('//:prismaquant/core', 'py_library', '//:prismaquant/core.py'),
        *[rule(f'//tests:{name}_lib', 'py_library', f'//tests:{name}.py', '//:prismaquant/core')
          for name in ('test_new', 'test_old', 'test_reader', closure)],
        rule('//tests:test_new', 'py_test', '//tests:test_new_lib'), rule('//tests:test_old', 'py_test', '//tests:test_old_lib'),
        rule('//tests:test_reader', 'py_test', '//tests:test_reader_lib', *data),
        rule(f'//tests:{closure}', 'py_test', f'//tests:{closure}_lib', *data),
        rule('@@rules_python++pip+pq_pip_numpy//:pkg', 'py_library')]
    population = selection.query_population(rows, 'amd64')
    tests = set(population['tests'])
    assert selection.direct_impact(population, {'tests/test_new.py'})[0] & tests == {
        '//tests:test_new', '//tests:test_reader', f'//tests:{closure}'}
    # A closure test keeps the whole closure of a product file in both layouts.
    assert f'//tests:{closure}' in selection.reverse_closure(population['consumers'], {'prismaquant/core.py'})


def test_direct_selection_takes_one_import_and_the_test_side_above_it():
    def rule(label, kind, *inputs):
        return {'rule': {'name': label, 'ruleClass': kind, 'ruleInput': list(inputs)}}
    rows = [{'sourceFile': {'name': name}} for name in ('//:prismaquant/a.py', '//:prismaquant/b.py',
            '//:prismaquant/lonely.py', '//:prismaquant/spec.json', '//tests/unit:conftest.py')] + [
        rule('//:prismaquant/a', 'py_library', '//:prismaquant/a.py'),
        rule('//:prismaquant/b', 'py_library', '//:prismaquant/b.py', '//:prismaquant/a', '//:prismaquant/spec.json'),
        rule('//:prismaquant/lonely', 'py_library', '//:prismaquant/lonely.py'),
        rule('//:prismaquant/c', 'py_library', '//:prismaquant/lonely', '//:prismaquant/b'),
        rule('//:files', 'filegroup', '//:prismaquant/a.py'),
        rule('//tests/unit:conftest', 'py_library', '//tests/unit:conftest.py'),
        rule('//tests:helper', 'py_library', '//:prismaquant/a'),
        rule('//tests:test_a_lib', 'py_library', '//:prismaquant/a'),
        rule('//tests:test_a', 'py_test', '//tests:test_a_lib', '//tests/unit:conftest'),
        rule('//tests:test_a_names', 'py_test', '//tests/unit:conftest'),
        rule('//tests:test_b_lib', 'py_library', '//:prismaquant/b'),
        rule('//tests:test_b', 'py_test', '//tests:test_b_lib', '//tests/unit:conftest'),
        rule('//tests:test_c', 'py_test', '//:prismaquant/c', '//tests/unit:conftest'),
        rule('//tests:test_helped', 'py_test', '//tests:helper', '//tests/unit:conftest'),
        rule('//tests:test_reader', 'py_test', '//:files', '//tests/unit:conftest'),
        rule('//tests:test_launcher', 'py_test', '//:prismaquant/b', '//tests/unit:conftest'),
        rule('@@rules_python++pip+pq_pip_numpy//:pkg', 'py_library')]
    population = selection.query_population(rows, 'amd64')
    tests = lambda path: sorted(selection.direct_impact(population, {path})[0] & set(population['tests']))
    # One import from a (test_b is two away), the test-side helper above it, the whole-tree reader and its name.
    assert tests('prismaquant/a.py') == ['//tests:test_a', '//tests:test_a_names', '//tests:test_helped',
                                         '//tests:test_reader']
    assert tests('prismaquant/spec.json') == ['//tests:test_b']  # a data file of a module that a test imports
    assert tests('prismaquant/b.py') == ['//tests:test_b']  # test_launcher starts b as a program
    assert tests('prismaquant/lonely.py') == ['//tests:test_c']  # no test imports it: its whole closure
    assert tests('tests/unit/conftest.py') == population['tests']  # a test-side file: its whole closure


def test_a_cycle_member_selects_two_imports_from_its_own_table_unless_the_table_gives_a_reason():
    def rule(label, kind, *inputs):
        return {'rule': {'name': label, 'ruleClass': kind, 'ruleInput': list(inputs)}}
    cycle = '//:prismaquant/cycle'
    rows = [{'sourceFile': {'name': f'//:prismaquant/{name}.py'}} for name in 'mnoqw'] + [
        rule(cycle, 'py_library', '//:prismaquant/m.py', '//:prismaquant/n.py', '//:prismaquant/q.py',
             '//:prismaquant/w.py'),
        rule('//:prismaquant/o', 'py_library', '//:prismaquant/o.py', cycle),
        *[rule(f'//tests:test_{name}_lib', 'py_library', imported) for name, imported in (
            ('m', cycle), ('n', cycle), ('w', cycle), ('o', '//:prismaquant/o'), ('runs', cycle), ('starts_o', cycle))],
        *[rule(f'//tests:test_{name}', 'py_test', f'//tests:test_{name}_lib') for name in ('m', 'n', 'o', 'w', 'runs')],
        rule('//tests:test_starts_o', 'py_test', '//tests:test_starts_o_lib', '//:prismaquant/o'),
        rule('@@rules_python++pip+pq_pip_numpy//:pkg', 'py_library')]
    population = selection.query_population(rows, 'amd64')
    row = lambda whole, *importers: {'target': cycle, 'whole': whole, 'importers': list(importers)}
    # test_runs launches m (the table names its py_test); test_starts_o launches o, which is not an import of o.
    members = {'prismaquant/m.py': row(None, '//:prismaquant/o', '//tests:test_m_lib', '//tests:test_runs',
                                       'prismaquant/n.py'),
               'prismaquant/n.py': row(None, '//tests:test_n_lib'), 'prismaquant/q.py': row(None),
               'prismaquant/w.py': row('package __init__', '//tests:test_w_lib')}
    found = lambda path: [sorted(rules & set(population['tests'])) if isinstance(rules, set) else rules
                          for rules in selection.direct_impact(population, {path}, members)]
    # Two imports: test_n through n, test_o through o; the shadow (one import) holds test_m and test_runs.
    assert found('prismaquant/m.py') == [
        ['//tests:test_m', '//tests:test_n', '//tests:test_o', '//tests:test_runs'], ['//tests:test_m', '//tests:test_runs'],
        {'prismaquant/m.py': 'module-level, cycle member: 4 tests'}]
    target = ['//tests:test_m', '//tests:test_n', '//tests:test_runs', '//tests:test_starts_o', '//tests:test_w']
    assert found('prismaquant/w.py') == [target, target, {'prismaquant/w.py': 'whole target (package __init__): 5 tests'}]
    assert found('prismaquant/q.py') == [target, target,
                                        {'prismaquant/q.py': 'whole target (no test within two imports): 5 tests'}]


@pytest.mark.parametrize('fault', [None, 'leak', 'unscannable'])
def test_remote_plan_cli_publishes_only_scanned_manifest_and_matching_receipt(
        tmp_path, monkeypatch, fault):
    monkeypatch.setattr(selection.artifacts, 'require_scan_python', lambda: None)
    monkeypatch.setattr(selection.artifacts, 'scan_runtime_available', lambda: True)
    upload = tmp_path / 'upload'
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'plan-test-secret-sentinel')
    document = {'schema': 'prismaquant.bazel-shards.v1', 'mode': 'pr',
        'base': 'b' * 40, 'head': 'a' * 40, 'selection': 'fallback',
        'scopes': [], 'all_scopes': True, 'reason': [],
        'hosted': [], 'hosted_arm64': [], 'architectures': {'amd64': {
            'population': sorted(TESTS), 'tests': sorted(TESTS),
            'shards': [[label] for label in sorted(TESTS)]}}}
    calls = []
    def plan_sources(root, directory, **kwargs):
        assert not list(upload.iterdir())
        calls.append(kwargs)
        if fault == 'leak':
            document['reason'] = ['plan-test-secret-sentinel']
        if fault == 'unscannable':
            (upload / 'execution_log.binpb.zst').write_bytes(b'\x28\xb5\x2f\xfd')
        return document
    monkeypatch.setattr(selection, 'plan_revisions', plan_sources)
    code = selection.main(['plan', '--mode', 'pr', '--base', 'b' * 40,
        '--head', 'a' * 40, '--branch', 'bbrun/cutover'])
    assert len(calls) == 1 and calls[0]['head'] == 'a' * 40
    if fault:
        assert code == 75
        assert list(upload.iterdir()) == []
    else:
        assert code == 0
        assert {path.name for path in upload.iterdir()} == {'shard-manifest.json', 'gate-result.json'}
        raw = (upload / 'shard-manifest.json').read_bytes()
        assert json.loads(raw) == document
        receipt = json.loads((upload / 'gate-result.json').read_text())
        assert receipt['operation'] == 'plan'
        assert receipt['head'] == document['head'] and receipt['base'] == document['base']
        assert receipt['manifest_sha256'] == bytes_sha256hex(raw)


def test_v42_impact_adapter_supplies_the_required_workspace_and_bazel(tmp_path):
    # Native v42 declares --workspacePath required even for precomputed hashes.
    command = selection.impacted_targets_command('java', tmp_path / 'v42.jar',
        tmp_path / 'head-source', tmp_path / 'pinned-bazel',
        tmp_path / 'base.json', tmp_path / 'head.json', tmp_path / 'impacted.txt')
    assert command[command.index('--workspacePath') + 1] == str(tmp_path / 'head-source')
    assert command[command.index('--bazelPath') + 1] == str(tmp_path / 'pinned-bazel')
