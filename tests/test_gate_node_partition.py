"""Heavy-file splitting keeps live pytest nodes covered exactly once."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'tools/ci/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


partition, runner, actions = [load(name) for name in ('gate_partition', 'gate_run', 'gate_actions')]
FILE = 'tests/test_heavy.py'
NODES = {f'{FILE}::test_case[{i}]': seconds for i, seconds in enumerate([90, 80, 70, 60, 50, 40])}


def assignments():
    return partition.shards([FILE, 'tests/test_light.py'], {FILE: 390, 'tests/test_light.py': 3},
                            3, unknown_seconds=2, node_durations=NODES)


@pytest.fixture
def gate_root(tmp_path, monkeypatch):
    (tmp_path / 'tests').mkdir()
    budget = tmp_path / 'tools/ci/gate_budget.json'
    budget.parent.mkdir(parents=True)
    budget.write_text('{"seconds":20,"slow":{}}')
    (tmp_path / 'pytest.ini').write_text('[pytest]\nmarkers = own_cgroup\n')
    return tmp_path


def test_heavy_file_splits_but_ordinary_files_stay_whole():
    rows = assignments()
    owners = rows[0]['node_partition']['owners'][FILE]
    assert set(owners) == set(NODES)
    assert set(owners.values()) == {0, 1, 2}
    assert max(row['estimated_seconds'] for row in rows) <= 140
    assert sum('tests/test_light.py' in row['files'] for row in rows) == 1
    assert all(FILE in row['files'] for row in rows)


def test_all_shards_recompute_identical_assignment_despite_input_order_and_hash_seed(tmp_path):
    expected = assignments()
    assert expected == partition.shards(['tests/test_light.py', FILE], {'tests/test_light.py': 3, FILE: 390},
        3, unknown_seconds=2, node_durations=dict(reversed(list(NODES.items()))))
    population = tmp_path / 'files.txt'; population.write_text(FILE + '\ntests/test_light.py\n')
    costs = tmp_path / 'costs.json'; costs.write_text(json.dumps({'files': {FILE: 390, 'tests/test_light.py': 3}, 'nodes': NODES}))
    for index in range(3):
        output = tmp_path / f'assignment-{index}.json'
        run = subprocess.run([sys.executable, str(ROOT / 'tools/ci/gate_partition.py'), 'shard',
            '--files-from', str(population), '--durations', str(costs), '--shards', '3', '--index', str(index),
            '--output-files', str(tmp_path / 'assigned.txt'), '--output-assignment', str(output)],
            capture_output=True, text=True, check=False, env={**os.environ, 'PYTHONHASHSEED': str(index)})
        assert run.returncode == 0, run.stderr
        assert json.loads(output.read_text()) == expected[index]


@pytest.mark.parametrize('changed', ['added', 'removed'])
def test_live_collection_runs_each_node_once_after_duration_inventory_changes(gate_root, changed):
    cases = list(range(7)) if changed == 'added' else list(range(5))
    (gate_root / FILE).write_text('import pytest\n'
        f'@pytest.mark.parametrize("case", {cases!r}, ids=str)\n'
        'def test_case(case): assert case >= 0\n')
    (gate_root / 'tests/test_light.py').write_text('def test_light(): pass\n')
    plan = {'mode': 'full', 'head_sha': 'head', 'base_sha': None, 'population': {'version': 'population'},
            'selected': [{'path': FILE}, {'path': 'tests/test_light.py'}], 'deselect': []}
    rows, records, executed = assignments(), {}, []
    for row in rows:
        index = row['index']; output = gate_root / f'result-{index}.json'; junit = gate_root / f'junit-{index}.xml'
        code = runner.run_plan(plan, assignment=row, root=gate_root, output=output, junit=junit,
                               workers=1, affinity={0})
        assert code == 0, output.read_text()
        records[index] = json.loads(output.read_text())
        executed.extend(runner.gate_junit_identity(case)[1] for case in ET.parse(junit).iter('testcase'))
    expected = {f'{FILE}::test_case[{i}]' for i in cases} | {'tests/test_light.py::test_light'}
    assert set(executed) == expected and len(executed) == len(expected)
    result = actions.assess_attempts(plan, rows, {1: records})
    assert result['exit_code'] == 0
    assert result['node_coverage'] == {'split_files': 1, 'nodes': len(cases), 'exactly_once': True}
    # Both missing and duplicate execution must invalidate an otherwise passing shard.
    owner = next(index for index, record in records.items() if record['node_coverage']['executed'])
    original = records[owner]['node_coverage']['executed'][:]
    for corrupted in [original[1:], original + original[:1]]:
        records[owner]['node_coverage']['executed'] = corrupted
        assert actions.assess_attempts(plan, rows, {1: records})['exit_code'] == 75
    records[owner]['node_coverage']['executed'] = original
    # Collection drift between architectures is a missing verdict, never a pass.
    records[owner]['node_coverage']['collected'][FILE].append(FILE + '::test_architecture_only')
    assert actions.assess_attempts(plan, rows, {1: records})['exit_code'] == 75


def test_shared_file_budget_warns_across_split_shards():
    rows = assignments()
    plan = {'mode': 'full', 'head_sha': 'head', 'base_sha': None, 'population': {'version': 'population'},
            'selected': [{'path': FILE}, {'path': 'tests/test_light.py'}], 'deselect': []}
    collected = {FILE: sorted(NODES)}
    records = {}
    for row in rows:
        owned = partition.assigned_nodes(collected, row['node_partition'])
        records[row['index']] = {
            'mode': 'full', 'head_sha': 'head', 'base_sha': None, 'population_version': 'population',
            'files': row['files'], 'node_partition': row['node_partition'],
            'node_coverage': {'collected': collected, 'executed': owned},
            'execution_coverage': {'selected': owned, 'executed': owned},
            'verdict': 'pass', 'pytest_exit_code': 0,
            'budget': {'status': 'pass', 'enforced': True, 'file_limits': {FILE: 100},
                       'file_totals': {FILE: 60}}}
    result = actions.assess_attempts(plan, rows, {1: records})
    assert result['exit_code'] == 0
    assert result['retry_indices'] == []
    assert result['budget_warnings'] == [{'nodeid': FILE, 'seconds': 180, 'budget_seconds': 100}]


def test_new_nodes_without_any_recorded_node_cost_still_have_one_owner():
    rows = partition.shards([FILE, 'light'], {FILE: 300, 'light': 1}, 3,
                            unknown_seconds=1, node_durations={})
    nodes = [f'{FILE}::test_added[{i}]' for i in range(20)]
    owned = [node for row in rows for node in partition.assigned_nodes({FILE: nodes}, row['node_partition'])]
    assert sorted(owned) == sorted(nodes)


def test_split_cgroup_and_quarantine_keep_exact_execution_coverage(gate_root):
    (gate_root / FILE).write_text('import pytest\n'
        'def test_plain(): pass\n'
        '@pytest.mark.own_cgroup\ndef test_scoped(): pass\n'
        'def test_quarantined(): assert False\n')
    names = [FILE + '::test_' + name for name in ('plain', 'scoped', 'quarantined')]
    rows = partition.shards([FILE], {FILE: 30}, 3, unknown_seconds=1,
                            node_durations=dict.fromkeys(names, 10))
    plan = {'mode': 'full', 'head_sha': 'head', 'base_sha': None, 'population': {'version': 'population'},
            'selected': [{'path': FILE}], 'deselect': [names[2]]}
    records = {}
    def execute(command, **kwargs):
        if command[0] == 'sudo':
            command = command[command.index('env') + 1:]
            # Preserve the actual serial-phase environment, without needing sudo in PB.
            environment = dict(kwargs['env'])
            while '=' in command[0]:
                key, value = command.pop(0).split('=', 1); environment[key] = value
            kwargs['env'] = environment
        return subprocess.run(command, **kwargs)
    for row in rows:
        output = gate_root / f"result-{row['index']}.json"
        code = runner.run_plan(plan, assignment=row, root=gate_root, output=output,
            junit=gate_root / f"junit-{row['index']}.xml", workers=1, affinity={0}, execute=execute)
        assert code == 0, output.read_text()
        records[row['index']] = json.loads(output.read_text())
    result = actions.assess_attempts(plan, rows, {1: records})
    assert result['exit_code'] == 0
    assert result['node_coverage']['nodes'] == 2
    assert sorted(node for record in records.values() for node in record['execution_coverage']['executed']) == sorted(names[:2])


# --- moved from test_gate_partition.py ------------------------------------------------
# Duration balancing preserves coverage and uses both hosted architectures.

def test_longest_files_balance_deterministically():
    files = ['a', 'b', 'c', 'd']
    rows = partition.shards(files, dict(zip(files, [10, 9, 2, 1])), 2, unknown_seconds=3)
    assert [row['files'] for row in rows] == [['a', 'd'], ['b', 'c']]
    assert [row['estimated_seconds'] for row in rows] == [11, 11]


def test_partition_refuses_invalid_duration_values_without_input_changes():
    for value in (True, False, -1.0, float('nan'), float('inf'), '1'):
        files, durations = ['a'], {'a': value}
        before = repr(durations)
        with pytest.raises(ValueError) as error:
            partition.shards(files, durations, 1, unknown_seconds=1)
        assert str(error.value) == 'durations must be finite nonnegative numbers, not booleans'
        assert files == ['a']
        assert repr(durations) == before


def test_large_selection_fans_out_and_unknown_cost_is_conservative():
    files = [str(i) for i in range(30)]
    costs = {path: 100 for path in files}
    assert partition.selection_shard_count(files, costs, 12, workers=4, single_shard_seconds=90) == 12
    assert partition.default_unknown_seconds({'a': 2, 'b': 19}) == 19


def test_empty_selection_has_a_valid_noop_assignment():
    rows = partition.shards([], {}, 1, unknown_seconds=1)
    assert rows[0]['files'] == []


def test_runner_weighting_gives_x64_less_work_and_lowers_expected_tail():
    files = [f'tests/test_{i:02}.py' for i in range(20)]
    costs = dict.fromkeys(files, 100)
    ordinary = partition.shards(files, costs, 2, unknown_seconds=1)
    weighted = partition.shards(files, costs, 2, unknown_seconds=1, runner_factors=[1 / 1.6, 1])
    assert len(weighted[0]['files']) > len(weighted[1]['files'])
    assert max(row['estimated_seconds'] for row in weighted) < max(row['estimated_seconds'] for row in ordinary)
    swapped = partition.shards(files, costs, 2, unknown_seconds=1, runner_factors=[1, 1 / 1.6])
    assert len(swapped[1]['files']) > len(swapped[0]['files'])


def test_every_shard_recomputes_weighted_assignment_from_the_actual_matrix(tmp_path):
    import json
    files = ['tests/test_heavy.py', 'tests/test_light.py']
    costs = {files[0]: 300, files[1]: 10}
    nodes = {f'{files[0]}::test_{i}': 50 for i in range(6)}
    population = tmp_path / 'files.txt'; population.write_text('\n'.join(files) + '\n')
    durations = tmp_path / 'costs.json'; durations.write_text(json.dumps({'files': costs, 'nodes': nodes}))
    matrix = tmp_path / 'matrix.json'
    common = ['--files-from', str(population), '--durations', str(durations), '--shards', '2']
    assert partition.main(['matrix', *common, '--runners', 'ubuntu-24.04-arm,ubuntu-24.04', '--output', str(matrix)]) == 0
    recorded = json.loads(matrix.read_text())
    assert recorded['runner_cost_factors'] == [1 / 1.6, 1]
    expected = partition.shards(files, costs, 2, unknown_seconds=partition.default_unknown_seconds(costs),
                                node_durations=nodes, runner_factors=recorded['runner_cost_factors'])
    for index in range(2):
        output = tmp_path / f'assignment-{index}.json'
        assert partition.main(['shard', *common, '--matrix', str(matrix), '--index', str(index),
            '--output-files', str(tmp_path / 'assigned.txt'), '--output-assignment', str(output)]) == 0
        assert json.loads(output.read_text()) == expected[index]


def test_one_heavy_selected_file_can_use_its_recorded_node_parallelism():
    path = 'tests/test_heavy.py'
    nodes = {f'{path}::test_case[{i}]': 100 for i in range(4)}
    assert partition.selection_shard_count([path], {path: 400}, 12,
        workers=4, single_shard_seconds=90, node_durations=nodes) == 4


def test_selection_matrix_splits_a_single_heavy_file(tmp_path):
    import json
    path = 'tests/test_heavy.py'
    population = tmp_path / 'files.txt'; population.write_text(path + '\n')
    durations = tmp_path / 'costs.json'; durations.write_text(json.dumps({
        'files': {path: 400}, 'nodes': {f'{path}::test_case[{i}]': 100 for i in range(4)}}))
    output = tmp_path / 'matrix.json'
    assert partition.main(['matrix', '--files-from', str(population), '--durations', str(durations),
        '--shards', '12', '--single-shard-seconds', '90', '--runners',
        'ubuntu-24.04-arm,ubuntu-24.04', '--output', str(output)]) == 0
    matrix = json.loads(output.read_text())
    assert matrix['shards'] == 4


def test_dedicated_graph_check_has_no_shard_owner_or_cost():
    path = 'tests/test_graph_impact.py'
    live = path + '::test_graph_impact_gate'
    unit = path + '::test_vendored_core_hash'
    rows = partition.shards([path], {path: 175}, 2, unknown_seconds=1,
                            node_durations={live: 170, unit: 5}, excluded=[live])
    assert sum(row['estimated_seconds'] for row in rows) == 5
    assert all(live not in row.get('node_partition', {}).get('owners', {}).get(path, {})
               for row in rows)
    collected = {path: [live, unit]}
    assigned = [node for row in rows for node in partition.assigned_nodes(collected, row['node_partition'], [live])]
    assert assigned == [unit]


def test_matrix_and_shard_use_plan_exclusions_consistently(tmp_path):
    import json
    path = 'tests/test_graph_impact.py'
    live, unit = path + '::test_graph_impact_gate', path + '::test_vendored_core_hash'
    population = tmp_path / 'files.txt'; population.write_text(path + '\n')
    durations = tmp_path / 'costs.json'
    durations.write_text(json.dumps({'files': {path: 175}, 'nodes': {live: 170, unit: 5}}))
    plan = tmp_path / 'plan.json'; plan.write_text(json.dumps({'deselect': [live]}))
    common = ['--files-from', str(population), '--durations', str(durations), '--shards', '2',
              '--plan', str(plan)]
    matrix = tmp_path / 'matrix.json'
    assert partition.main(['matrix', *common, '--runners', 'ubuntu-24.04', '--output', str(matrix)]) == 0
    assert json.loads(matrix.read_text())['total_estimated_seconds'] == 5
    for index in range(2):
        output = tmp_path / f'assignment-{index}.json'
        assert partition.main(['shard', *common, '--matrix', str(matrix), '--index', str(index),
            '--output-files', str(tmp_path / 'assigned.txt'), '--output-assignment', str(output)]) == 0
        row = json.loads(output.read_text())
        assert live not in row.get('node_partition', {}).get('owners', {}).get(path, {})
