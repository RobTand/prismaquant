"""The Bazel graph generator reads PrismaQuant's dependency evidence soundly (#3216).

A test that needs a file must depend on it: remote executors only stage what
the graph declares. These tests pin each evidence rule on a small tree.
"""
from __future__ import annotations

import ast
from glob import glob
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.ci.record_durations import record_durations

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('bazel_build_files', ROOT / 'tools/bazel/build_files.py')
build_files = importlib.util.module_from_spec(SPEC)
sys.modules['bazel_build_files'] = build_files
SPEC.loader.exec_module(build_files)


def write(root, sources):
    for path, text in sources.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return sorted(sources)


def test_bazel_tools_globs_exclude_generated_files(tmp_path):
    build = ROOT / 'tools/bazel/BUILD.bazel'
    write(tmp_path, {'BUILD.bazel': '', 'runtime.py': '',
                     '__pycache__/foo.cpython-312.pyc': ''})
    exclusions, exported, groups = [], [], {}

    def expand(include, exclude=()):
        exclusions.append(list(exclude))
        assert include == ['**']
        files = glob('**/*', root_dir=tmp_path, recursive=True)
        excluded = {path for pattern in exclude
                    for path in glob(pattern, root_dir=tmp_path, recursive=True)}
        return sorted(path for path in files if path not in excluded and (tmp_path / path).is_file())

    scope = dict.fromkeys(('load', 'package', 'platform', 'py_library', 'pq_crate', 'rust_bins', 'select'), lambda *args, **kwargs: None)
    scope.update(glob=expand, exports_files=exported.extend,
                 filegroup=lambda name, srcs: groups.update({name: srcs}))
    exec(compile(build.read_text(), str(build), 'exec'), scope)

    assert exported == ['BUILD.bazel', 'runtime.py']
    assert groups['files'] == ['runtime.py']
    assert exclusions == [build_files.GLOB_EXCLUDE] * 2


def evidence(tmp_path, sources, **options):
    return build_files.Evidence(tmp_path, write(tmp_path, sources), **options)


def graph(tmp_path, sources, **options):
    return build_files.Graph(evidence(tmp_path, sources, **options))


def git(root, *args):
    return subprocess.run(['git', *args], cwd=root, capture_output=True, check=True).stdout


@pytest.fixture
def indexed_repository(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    git(root, 'init', '-q')
    git(root, 'config', 'user.email', 'test@example.invalid')
    git(root, 'config', 'user.name', 'Test')
    write(root, {
        '.gitignore': 'ignored-root.json\n',
        'tools/__init__.py': '',
        'tools/scan.py': ("from pathlib import Path\n"
                          "ROOT = Path(__file__).resolve().parents[1]\n"
                          "TABLE = ROOT / 'fixture.json'\n"
                          "FILES = sorted(ROOT.rglob('*'))\n"),
        'fixture.json': '{"tracked": true}\n',
        'tests/test_scan.py': 'from tools import scan\n',
        'tools/ci/gate_durations.json': '{"files": {}}\n',
    })
    git(root, 'add', '.')
    git(root, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixed graph inputs')
    return root


def generate_graph_json(root, output):
    # Exercise the real CLI entry point, including discovery and hosted_plan.
    assert build_files.main(['--root', str(root), '--graph-json', str(output)]) == 0
    return output.read_bytes()


@pytest.mark.parametrize('name', ['.closure.x.json', 'result.x.txt'])
def test_untracked_root_files_leave_the_graph_json_byte_identical(indexed_repository, tmp_path, name):
    root = indexed_repository
    output = tmp_path / 'graph.json'  # Not an input to the miniature repository.
    before = generate_graph_json(root, output)
    record = json.loads(before)
    assert 'fixture.json' in record['data']['tools/scan.py']
    assert 'fixture.json' in record['tests']['tests/test_scan.py']['own_data']
    write(root, {name: 'unrelated admission bookkeeping\n'})
    assert git(root, 'ls-files', '--others', '--exclude-standard', '-z') == name.encode() + b'\0'
    assert generate_graph_json(root, output) == before


def test_repository_files_lists_the_index_and_never_untracked_files(indexed_repository):
    root = indexed_repository
    committed = set(build_files.repository_files(root))
    added = {
        'tools/staged.py': 'VALUE = 1\n',
        'space and\nnewline.txt': 'NUL-delimited Git paths survive intact\n',
        'BUILD.bazel': '# excluded\n',
        'nested/BUILD.bazel': '# also excluded\n',
        'bazel-output/file.txt': 'excluded prefix\n',
        'deleted.txt': 'tracked, but absent from the worktree\n',
        'directory.txt': 'tracked, but replaced by a directory\n',
    }
    write(root, added)
    (root / 'link.txt').symlink_to('fixture.json')
    git(root, 'add', *added, 'link.txt')
    (root / 'deleted.txt').unlink()
    (root / 'directory.txt').unlink()
    (root / 'directory.txt').mkdir()
    write(root, {'untracked.py': '', 'untracked.json': '{}', 'untracked.txt': ''})
    assert set(build_files.repository_files(root)) == committed | {'tools/staged.py', 'space and\nnewline.txt'}


def test_tracked_fixture_and_staged_module_participate_in_the_graph(indexed_repository, tmp_path):
    root = indexed_repository
    write(root, {'tools/staged.py': 'VALUE = 1\n',
                 'tests/test_scan.py': 'from tools import scan, staged\n'})
    git(root, 'add', 'tools/staged.py')
    assert git(root, 'ls-tree', '-r', '--name-only', 'HEAD', 'tools/staged.py') == b''
    assert git(root, 'diff', '--cached', '--name-only') == b'tools/staged.py\n'
    record = json.loads(generate_graph_json(root, tmp_path / 'graph.json'))
    assert 'tools/staged.py' in record['modules']
    assert 'tools/staged.py' in record['edges']['tests/test_scan.py']
    discovered = build_files.Graph(build_files.Evidence(root, build_files.repository_files(root)))
    assert 'tools/staged.py' in discovered.test_files('tests/test_scan.py')
    assert 'fixture.json' in record['data']['tools/scan.py']


def test_ignored_root_file_leaves_the_graph_json_byte_identical(indexed_repository, tmp_path):
    root = indexed_repository
    output = tmp_path / 'graph.json'
    before = generate_graph_json(root, output)
    write(root, {'ignored-root.json': '{"ignored": true}\n'})
    assert git(root, 'check-ignore', 'ignored-root.json') == b'ignored-root.json\n'
    assert generate_graph_json(root, output) == before


def test_deleted_tracked_fixture_is_not_listed_and_generation_succeeds(indexed_repository, tmp_path):
    root = indexed_repository
    output = tmp_path / 'graph.json'
    before = json.loads(generate_graph_json(root, output))
    assert 'fixture.json' in before['data']['tools/scan.py']
    (root / 'fixture.json').unlink()
    assert git(root, 'ls-files', '--error-unmatch', 'fixture.json') == b'fixture.json\n'
    assert 'fixture.json' not in build_files.repository_files(root)
    after = json.loads(generate_graph_json(root, output))
    assert 'fixture.json' not in after['data'].get('tools/scan.py', [])
    assert 'fixture.json' not in after['tests']['tests/test_scan.py']['own_data']


def test_an_import_cycle_becomes_one_strongly_connected_component():
    edges = {'a': {'b'}, 'b': {'c'}, 'c': {'a'}, 'd': {'a'}}
    assert build_files.strongly_connected(['a', 'b', 'c', 'd'], edges) == [['a', 'b', 'c'], ['d']]


def test_import_statements_anywhere_are_edges_and_bare_strings_are_not(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_a.py': ('import helper\n'
                            'def test_x():\n    from prismaquant import core\n'
                            "PATCHED = ('prismaquant.pool', 'launch')\n"),
        'tests/test_b.py': ("import importlib\nNAMES = ('prismaquant.pool', 'launch')\n"
                            'MODULES = [importlib.import_module(name) for name in NAMES]\n'),
        'tests/helper.py': '', 'prismaquant/__init__.py': '', 'prismaquant/core.py': '',
        'prismaquant/pool.py': '', 'tools/launch.py': ''})
    modules, _ = found.of('tests/test_a.py')
    assert modules == {'tests/helper.py', 'prismaquant/__init__.py', 'prismaquant/core.py'}
    assert found.test_modules('tests/test_a.py') == set()
    # A test that imports by name gets the modules it names, on its own target only.
    assert found.of('tests/test_b.py')[0] == set()
    assert found.test_modules('tests/test_b.py') == {'prismaquant/__init__.py', 'prismaquant/pool.py',
                                                      'tools/launch.py'}


def test_a_path_that_reaches_a_launch_counts_and_a_named_path_does_not(tmp_path):
    found = evidence(tmp_path, {
        'tools/worker.py': ("import subprocess, sys\nfrom pathlib import Path\n"
                            "EXEC = Path(__file__).resolve().parent / 'fleet/resource_exec.py'\n"
                            "def run():\n    subprocess.run([sys.executable, str(EXEC)], check=True)\n"),
        'tools/named.py': ("from pathlib import Path\n"
                           "EXEC = Path(__file__).resolve().parent / 'fleet/resource_exec.py'\n"
                           "print('would run', EXEC)\n"),
        'tools/fleet/resource_exec.py': 'from prismaquant import pool\n',
        'prismaquant/pool.py': ''})
    assert found.run_by_path({'tools/worker.py'}) == {'tools/fleet/resource_exec.py'}
    assert found.run_by_path({'tools/named.py'}) == set()
    # A launched program is the test's input, never a library edge.
    assert found.of('tools/worker.py')[0] == set()


def test_with_the_launch_rule_off_every_exact_production_path_counts(tmp_path):
    found = evidence(tmp_path, {
        'tools/named.py': ("from pathlib import Path\n"
                           "EXEC = Path(__file__).resolve().parent / 'fleet/resource_exec.py'\n"),
        'tools/fleet/resource_exec.py': ''}, launch_rule=False)
    assert found.run_by_path({'tools/named.py'}) == {'tools/fleet/resource_exec.py'}


def test_a_launch_whose_arguments_cannot_be_followed_counts_every_path_and_is_uncertain(tmp_path):
    found = evidence(tmp_path, {
        'tools/runner.py': ("import subprocess\nfrom pathlib import Path\n"
                            "HELPER = Path(__file__).with_name('helper.py')\n"
                            "def run(argv):\n    subprocess.run(argv, check=True)\n"),
        'tools/helper.py': ''})
    assert found.run_by_path({'tools/runner.py'}) == {'tools/helper.py'}
    assert 'launch arguments not followed' in found.uncertain['tools/runner.py']


def test_git_argv_and_receipt_comparison_do_not_launch_source_files(tmp_path):
    tests = graph(tmp_path, {
        'tools/provenance.py': ('"""Run python -m tools.child to read the receipt."""\n'
                                'import subprocess\n'
                                'def git(*args):\n    subprocess.run(["git", *args], check=True)\n'
                                'def matches(argv):\n    return argv == ["python", "-m", "tools.child"]\n'
                                'def instructions(path):\n    print(f"To read it, run python -m tools.child {path}")\n'
                                'SOURCES = ("tools/child.py",)\n'),
        'tools/child.py': 'import tools.child_dep\n', 'tools/child_dep.py': '',
        'tests/test_receipt.py': 'import tools.provenance\n',
        'tests/test_child.py': ('import subprocess, sys\n'
                                'subprocess.run([sys.executable, "-m", "tools.child"], check=True)\n')})
    receipt = tests.test_files('tests/test_receipt.py')
    assert 'tools/child.py' in receipt
    assert 'tools/child_dep.py' not in receipt
    assert 'tools/child_dep.py' in tests.test_files('tests/test_child.py')


def test_package_loader_needs_only_the_initializer_in_its_directory(tmp_path):
    found = evidence(tmp_path, {
        'prismaquant/loader.py': ('from importlib.util import spec_from_file_location\n'
                                  'from pathlib import Path\n'
                                  'ROOT = Path(__file__).parent / "actual"\n'
                                  'spec_from_file_location("actual", ROOT / "__init__.py")\n'),
        'prismaquant/actual/__init__.py': '', 'archive/irrelevant/__init__.py': ''})
    edges, _ = found.of('prismaquant/loader.py')
    assert edges == {'prismaquant/actual/__init__.py'}
    assert 'archive/irrelevant/__init__.py' not in found.runs('prismaquant/loader.py')


def test_a_handwritten_file_loaded_by_path_brings_what_it_loads(tmp_path):
    # graph_impact_imports loads tools/bazel/build_files.py, which loads tools/ci/gate_select.py (#5669).
    loads = ('from importlib.util import spec_from_file_location\nfrom pathlib import Path\n'
             'ROOT = Path(__file__).resolve().parents[2]\nspec_from_file_location("x", ROOT / {!r})\n')
    found = evidence(tmp_path, {'tools/ci/imports.py': loads.format('tools/bazel/generator.py'),
                                'tools/bazel/generator.py': loads.format('tools/ci/selector.py'),
                                'tools/ci/selector.py': 'import json\n'})
    assert 'tools/ci/selector.py' in found.of('tools/ci/imports.py')[0]


def test_bare_file_names_count_only_when_a_path_is_built_from_them():
    tree = ast.parse(
        "SCRIPTS = ('worker_loop.py', 'tier_loop.py')\n"
        "DEPENDENCIES = ('resource_broker.py',)\n"
        "def busy(name):\n    return name in SCRIPTS\n"
        "def copy(source, target):\n    for dependency in DEPENDENCIES:\n"
        "        (target / dependency).write_bytes((source / dependency).read_bytes())\n")
    assert build_files.path_built_names(tree) == {'resource_broker.py'}


def test_a_built_basename_keeps_all_nested_modules_with_that_name(tmp_path):
    name = 'indexed_child.py'
    matches = {f'prismaquant/left/{name}', f'tools/right/nested/{name}'}
    found = evidence(tmp_path, {**dict.fromkeys(matches | {name, 'tools/indexed_child_data.py'}, ''),
                                'prismaquant/parent.py': f'from pathlib import Path\nPath(parent) / {name!r}\n'})
    assert found.runs('prismaquant/parent.py') == matches


def test_a_module_launched_with_dash_m_is_a_program_in_production_and_an_edge_in_tests(tmp_path):
    found = evidence(tmp_path, {
        'prismaquant/__init__.py': '',
        'prismaquant/campaign.py': ("import subprocess, sys\n"
                                    "def run():\n"
                                    "    subprocess.run([sys.executable, '-m', 'prismaquant.child'], check=True)\n"),
        'prismaquant/child.py': 'from prismaquant import heavy\n', 'prismaquant/heavy.py': '',
        'tests/test_cli.py': ("import subprocess, sys\n"
                              "def test_cli():\n"
                              "    subprocess.run(f'{sys.executable} -m prismaquant.child --help', shell=True)\n")})
    assert found.of('prismaquant/campaign.py')[0] == set()
    assert found.run_by_path({'prismaquant/campaign.py'}) >= {'prismaquant/child.py'}
    assert found.of('tests/test_cli.py')[0] == {'prismaquant/__init__.py', 'prismaquant/child.py'}
    tests = build_files.Graph(found)
    assert {'prismaquant/child.py', 'prismaquant/heavy.py'} <= tests.test_files('tests/test_cli.py')


def test_snippets_dynamic_imports_and_pytest_plugins_are_edges(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_a.py': ('import importlib, textwrap\n'
                            'CHILD = textwrap.dedent("""\n    from prismaquant import pool\n    pool.run()\n""")\n'
                            "SCRIPT = f'from queue_host import install; install({1!r})'\n"
                            "importlib.import_module('prismaquant.core')\n"),
        'tests/conftest.py': 'pytest_plugins = ("prismaquant.bound",)\n',
        'tests/queue_host.py': '', 'prismaquant/pool.py': '', 'prismaquant/core.py': '',
        'prismaquant/bound.py': ''})
    assert found.of('tests/test_a.py')[0] == {'prismaquant/pool.py', 'prismaquant/core.py', 'tests/queue_host.py'}
    assert found.of('tests/conftest.py')[0] == {'prismaquant/bound.py'}


def test_a_snippet_keeps_outer_import_and_path_evidence(tmp_path):
    code = ("import importlib as loader\n"
            "loader.import_module('indexed_lib.worker')\n"
            "root = 'fixture-index/other'\n"
            "def run(root, leaf):\n"
            "    return root / 'fixture-index' / 'nested' / leaf\n")
    outer, snippet = 'tests/test_direct_index.py', 'tests/test_snippet_index.py'
    files = {'fixture-index/nested/input.json', 'fixture-index/nested/deep/input.json'}
    found = evidence(tmp_path, {outer: code, snippet: f'CODE = {code!r}\n',
                                'indexed_lib/worker.py': '', **dict.fromkeys(files, ''),
                                'fixture-index/nested-neighbor/input.json': ''})
    for path in (outer, snippet):
        assert found.of(path) == ({'indexed_lib/worker.py'}, files)
        assert '**/fixture-index/nested/**' in found.facts[path].references


@pytest.mark.parametrize('plugins', ['("prismaquant.bound",)', '["prismaquant.bound"]'])
def test_annotated_pytest_plugins_tuple_and_list_give_the_same_edge_as_the_unannotated_control(tmp_path, plugins):
    found = evidence(tmp_path, {
        'tests/plain/conftest.py': f'pytest_plugins = {plugins}\n',
        'tests/annotated/conftest.py': f'pytest_plugins: tuple[str, ...] = {plugins}\n',
        'prismaquant/bound.py': '',
    })
    expected = {'prismaquant/bound.py'}
    assert found.of('tests/plain/conftest.py')[0] == expected
    assert found.of('tests/annotated/conftest.py')[0] == expected


def test_an_annotated_pytest_plugins_string_is_an_edge(tmp_path):
    found = evidence(tmp_path, {
        'tests/plain/conftest.py': 'pytest_plugins = "prismaquant.bound"\n',
        'tests/annotated/conftest.py': 'pytest_plugins: str = "prismaquant.bound"\n',
        'prismaquant/bound.py': '',
    })
    expected = {'prismaquant/bound.py'}
    assert found.of('tests/plain/conftest.py')[0] == expected
    assert found.of('tests/annotated/conftest.py')[0] == expected


def test_an_annotated_plugins_imports_reach_the_consuming_test_and_an_unrelated_module_does_not(tmp_path):
    tests = graph(tmp_path, {
        'tests/conftest.py': 'pytest_plugins: tuple[str, ...] = ("prismaquant.bound",)\n',
        'tests/test_a.py': 'def test_a():\n    pass\n',
        'prismaquant/bound.py': 'import prismaquant.helper\n',
        'prismaquant/helper.py': '',
        'prismaquant/unrelated.py': '',
    })
    files = tests.test_files('tests/test_a.py')
    assert {'tests/test_a.py', 'tests/conftest.py', 'prismaquant/bound.py', 'prismaquant/helper.py'} <= files
    assert 'prismaquant/unrelated.py' not in files


@pytest.mark.parametrize('declaration', [
    'pytest_plugins: tuple[str, ...]',
    'pytest_plugins: tuple[str, ...] = runtime_plugins',
    'pytest_plugins: tuple[str, ...] = load_plugins()',
])
def test_a_bare_or_non_literal_annotated_pytest_plugins_adds_no_edge_beside_a_valued_one(tmp_path, declaration):
    prefix = 'runtime_plugins = ("prismaquant.unrelated",)\n' + declaration + '\n'
    found = evidence(tmp_path, {
        'tests/empty/conftest.py': prefix,
        'tests/valued/conftest.py': prefix + 'pytest_plugins: tuple[str, ...] = ("prismaquant.bound",)\n',
        'prismaquant/bound.py': '',
        'prismaquant/unrelated.py': '',
    })
    assert found.of('tests/empty/conftest.py')[0] == set()
    assert found.of('tests/valued/conftest.py')[0] == {'prismaquant/bound.py'}


def test_paths_to_tools_are_edges_and_paths_to_tests_or_globs_are_data(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_a.py': ('from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n'
                            "TOOL = ROOT / 'tools/launch.py'\nOTHER = ROOT / 'tests/test_b.py'\n"
                            "FIXTURES = sorted((ROOT / 'tests/fixtures').glob('*.json'))\n"),
        'tests/test_b.py': '', 'tools/launch.py': '',
        'tests/fixtures/one.json': '', 'tests/fixtures/two.json': ''})
    modules, data = found.of('tests/test_a.py')
    assert modules == {'tools/launch.py'}
    assert {'tests/test_b.py', 'tests/fixtures/one.json', 'tests/fixtures/two.json'} <= data


def test_a_test_that_runs_a_child_pytest_needs_the_named_test_files_imports(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_parent.py': ('import subprocess, sys\nfrom pathlib import Path\n'
                                 "CHILD = Path(__file__).with_name('test_child.py')\n"
                                 "def test_run():\n"
                                 "    subprocess.run([sys.executable, '-m', 'pytest', str(CHILD)], check=True)\n"),
        'tests/test_child.py': 'from prismaquant import core\n', 'prismaquant/core.py': ''})
    assert found.test_modules('tests/test_parent.py') == {'tests/test_child.py'}
    assert 'prismaquant/core.py' in build_files.Graph(found).test_files('tests/test_parent.py')


def test_a_tool_module_resolves_from_the_directory_a_conftest_puts_on_sys_path(tmp_path):
    found = evidence(tmp_path, {
        'tests/g3job/conftest.py': ('import sys\nfrom pathlib import Path\n'
                                    'HARNESS = Path(__file__).resolve().parents[2] / "tools" / "g3job"\n'
                                    'sys.path.insert(0, str(HARNESS))\n'),
        'tests/g3job/test_a.py': 'from g3_policy import rules\n',
        'tools/g3job/g3_policy/__init__.py': '', 'tools/g3job/g3_policy/rules.py': ''})
    assert found.of('tests/g3job/test_a.py')[0] == {'tools/g3job/g3_policy/__init__.py',
                                                    'tools/g3job/g3_policy/rules.py'}


def test_a_directory_put_on_sys_path_outside_tools_makes_its_modules_importable(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_probe.py': ('import sys\nfrom pathlib import Path\n'
                                "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'docs/probes'))\n"
                                'import native_probe\n'),
        'docs/probes/native_probe.py': 'from prismaquant import core\n', 'prismaquant/core.py': ''})
    assert found.of('tests/test_probe.py')[0] == {'docs/probes/native_probe.py'}
    assert found.of('docs/probes/native_probe.py')[0] == {'prismaquant/core.py'}


def test_a_sys_path_entry_that_cannot_be_resolved_is_uncertain(tmp_path):
    found = evidence(tmp_path, {'tools/child.py': 'import sys\nsys.path.insert(0, sys.argv[1])\n'})
    assert 'sys.path entry not followed' in found.uncertain['tools/child.py']


def test_experiments_modules_resolve_by_their_repository_path(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_exp.py': 'from experiments.kl_sweep import runner\n',
        'experiments/kl_sweep/runner.py': 'from prismaquant import core\n', 'prismaquant/core.py': ''})
    assert found.of('tests/test_exp.py')[0] == {'experiments/kl_sweep/runner.py'}
    assert 'prismaquant/core.py' in build_files.Graph(found).test_files('tests/test_exp.py')


def test_a_lazy_package_export_resolves_to_the_module_that_defines_it(tmp_path):
    found = evidence(tmp_path, {
        'prismaquant/__init__.py': ('from importlib import import_module\n'
                                    '_LAZY_EXPORTS = {"FormatSpec": ".format_registry"}\n'
                                    'def __getattr__(name):\n'
                                    '    return getattr(import_module(_LAZY_EXPORTS[name], __name__), name)\n'),
        'prismaquant/format_registry.py': '', 'prismaquant/other.py': '',
        'tests/test_lazy.py': 'from prismaquant import FormatSpec\n',
        'tests/test_plain.py': 'from prismaquant import other\n'})
    assert found.of('tests/test_lazy.py')[0] == {'prismaquant/__init__.py', 'prismaquant/format_registry.py'}
    assert found.of('tests/test_plain.py')[0] == {'prismaquant/__init__.py', 'prismaquant/other.py'}
    # The table itself is followed, so the package's own non-literal import is not uncertain.
    assert 'prismaquant/__init__.py' not in found.uncertain


def test_a_non_literal_dynamic_import_is_uncertain(tmp_path):
    found = evidence(tmp_path, {'prismaquant/plugins.py': ('import importlib\n'
                                                           'def load(name):\n'
                                                           '    return importlib.import_module(name)\n')})
    assert 'dynamic import not followed' in found.uncertain['prismaquant/plugins.py']


def test_production_tree_reads_reach_only_tests_that_import_the_module(tmp_path):
    found = evidence(tmp_path, {
        'tools/scan.py': ('from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n'
                          "TABLE = Path(__file__).with_name('table.json')\n"
                          "FILES = sorted((ROOT / 'docs').rglob('*.md'))\n"),
        'tools/table.json': '{}', 'docs/a.md': '', 'docs/b.md': '',
        'tests/test_scan.py': 'import scan\n', 'tests/helper.py': 'import scan\n'})
    _, data = found.of('tools/scan.py')
    assert data - {'tools/scan.py'} == {'tools/table.json'}
    assert found.test_data('tests/test_scan.py', found.of('tests/test_scan.py')[0]) >= {'docs/a.md', 'docs/b.md'}


def test_conftest_contributes_imports_and_exact_paths_only(tmp_path):
    found = evidence(tmp_path, {
        'tests/conftest.py': ('from pathlib import Path\nimport helper\n'
                              'def pytest_terminal_summary(terminalreporter):\n'
                              '    root = Path(__file__).resolve().parents[1]\n'
                              '    for name in terminalreporter.files:\n        (root / name).read_bytes()\n'),
        'tests/helper.py': '', 'docs/a.md': ''})
    modules, data = found.of('tests/conftest.py')
    assert modules == {'tests/helper.py'} and data <= {'tests/conftest.py'}


def test_every_conftest_from_tests_down_to_the_test_applies(tmp_path):
    tests = graph(tmp_path, {
        'tests/conftest.py': 'from prismaquant import shared\n',
        'tests/g3job/conftest.py': 'from prismaquant import harness\n',
        'tests/test_top.py': '', 'tests/g3job/test_deep.py': '',
        'prismaquant/shared.py': '', 'prismaquant/harness.py': ''})
    assert tests.conftests_for('tests/test_top.py') == ['tests/conftest.py']
    assert tests.conftests_for('tests/g3job/test_deep.py') == ['tests/conftest.py', 'tests/g3job/conftest.py']
    assert 'prismaquant/harness.py' not in tests.test_files('tests/test_top.py')
    assert {'prismaquant/shared.py', 'prismaquant/harness.py', 'tests/g3job/conftest.py',
            'tests/g3job/test_deep.py'} <= tests.test_files('tests/g3job/test_deep.py')


def test_a_test_file_holds_its_closure_its_library_data_and_never_another_tests_own_inputs(tmp_path):
    tests = graph(tmp_path, {
        'tests/test_a.py': 'from test_b import HELPER\n',
        'tests/test_b.py': ("import importlib\nHELPER = 1\n"
                            "importlib.import_module(('prismaquant.pool', 'x')[0])\n"
                            "NAMES = ('prismaquant.pool',)\n"),
        'prismaquant/__init__.py': '', 'prismaquant/pool.py': '',
        'prismaquant/reader.py': ("from pathlib import Path\n"
                                  "TABLE = Path(__file__).with_name('table.json')\n"),
        'prismaquant/table.json': '{}',
        'tests/test_c.py': 'from prismaquant import reader\n'})
    assert 'tests/test_b.py' in tests.test_files('tests/test_a.py')
    assert 'prismaquant/pool.py' in tests.test_files('tests/test_b.py')
    assert 'prismaquant/pool.py' not in tests.test_files('tests/test_a.py')
    assert 'prismaquant/table.json' in tests.test_files('tests/test_c.py')


def test_federated_fixture_and_deploy_runfiles(tmp_path):
    fixture = 'tests/dag_fixtures/federated_expert.py'
    golden = 'tests/dag_fixtures/dag_federated_v2_golden.json'
    script = 'deploy/boinc-server/init-project.sh'
    worker = 'tests/test_pq_worker_sandbox.py'
    suites = ('tests/test_federated_e2e_zero_r2.py', 'tests/test_dag_federated_enrollment_and_edge.py')
    tests = graph(tmp_path, {
        'tests/__init__.py': '', 'tests/dag_fixtures/__init__.py': '', golden: '{}', script: '',
        fixture: 'from pathlib import Path\nPath(__file__).with_name("dag_federated_v2_golden.json").read_bytes()',
        worker: 'from pathlib import Path\n(Path(__file__).absolute().parents[1] / "deploy").rglob("*")',
        **{suite: 'from tests.dag_fixtures.federated_expert import golden' for suite in suites}})
    for suite in suites:
        assert build_files.is_test(suite) and {fixture, golden} <= tests.test_files(suite)
    assert script in tests.test_files(worker)


def test_the_graph_record_names_edges_cycles_tests_and_uncertain_modules(tmp_path):
    tests = graph(tmp_path, {
        'tests/conftest.py': '', 'tests/test_a.py': 'from tools import alpha\n',
        'tools/__init__.py': '', 'tools/alpha.py': 'from tools import beta\n',
        'tools/beta.py': 'from tools import alpha\nimport importlib\nimportlib.import_module(beta)\n'})
    record = json.loads(json.dumps(build_files.graph_record(tests, population=['tests/test_a.py'])))
    assert record['schema'] == 'prismaquant.bazel_graph.v1'
    assert record['edges']['tools/alpha.py'] == ['tools/__init__.py', 'tools/beta.py']
    assert record['cycles'] == [['tools/alpha.py', 'tools/beta.py']]
    assert record['tests']['tests/test_a.py']['conftests'] == ['tests/conftest.py']
    assert record['tests']['tests/test_a.py']['in_population'] is True
    assert record['uncertain'] == {'tools/beta.py': ['dynamic import not followed']}


def test_long_files_are_sharded_and_given_a_long_timeout_only_when_needed():
    slow = build_files.test_attributes('tests/test_slow.py', {'files': {'tests/test_slow.py': 170.2}})
    assert slow['shard_count'] == 3 and slow['timeout'] == 'moderate'
    quick = build_files.test_attributes('tests/test_in.py', {'files': {'tests/test_in.py': 3.0}, 'slowest_shard': {'tests/test_in.py': 120.0}})
    assert 'shard_count' not in quick and quick['timeout'] == 'long'  # a measured shard ran 120 s somewhere


def test_record_durations_sums_shard_times_and_keeps_the_largest_total(tmp_path):
    table, first, second = (tmp_path / name for name in ('durations.json', 'first.log', 'second.log'))
    table.write_text('{"files": {"tests/test_old.py": 3}, "nodes": {"tests/test_one.py::test_a": 1}}')
    first.write_text('\x1b[32m//tests:test_two  PASSED\x1b[0m in 3.0s\n'
                     '  Stats over 2 runs: max = 3.0s, min = 2.0s, avg = 2.5s, dev = 0.5s\n'
                     '//tests:test_one  PASSED in 1.2s\n')
    second.write_text('//tests:test_two  PASSED in 4.0s\n')
    record_durations(table, [first, second])
    result = json.loads(table.read_text())
    assert 'first, second' in result.pop('source')
    assert result == {'files': {'tests/test_one.py': 1.2, 'tests/test_two.py': 5.0},
                      'nodes': {'tests/test_one.py::test_a': 1}}
    second.write_text('//tests:test_two  FAILED in 4.0s\n')
    with pytest.raises(SystemExit, match='test_two FAILED'):  # a failed test would lose its shards and timeout
        record_durations(table, [first, second])


def test_a_test_importing_another_test_depends_on_its_library_not_its_test():
    assert build_files.library_name('tests/test_b.py') == 'test_b_lib'
    assert build_files.library_name('tests/helper.py') == 'helper'
    assert build_files.library_name('prismaquant/allocator.py') == 'prismaquant/allocator'


def test_whole_directories_compress_to_one_filegroup_and_the_rest_stay_files():
    files = ['tests/fixtures/a.json', 'tests/fixtures/b.json', 'tests/test_x.py', 'docs/one.md', 'docs/two.md']
    trees = build_files.Trees(files)
    labels = trees.labels({'tests/fixtures/a.json', 'tests/fixtures/b.json', 'docs/one.md'}, 'tests')
    assert labels == ['//:docs/one.md', ':files/fixtures']
    assert trees.used == {'tests': {'fixtures'}}


def test_a_module_depends_on_the_pip_distributions_it_imports(tmp_path):
    found = evidence(tmp_path, {
        'tools/bazel/pip_modules.json': json.dumps({'torch': ['torch'], 'yaml': ['pyyaml'], 'PIL': ['pillow']}),
        'prismaquant/loader.py': 'import yaml\ndef later():\n    import torch.nn\n',
        'prismaquant/plain.py': 'import json\n',
        'tests/test_cli.py': 'import subprocess\nsubprocess.run(["python", "-m", "PIL.Image"])\n'})
    assert found.packages('prismaquant/loader.py') == {'pyyaml', 'torch'}
    assert found.packages('prismaquant/plain.py') == set()
    assert found.packages('tests/test_cli.py') == {'pillow'}
    assert build_files.pip_label('pyyaml') == '@pq_pip//pyyaml'
    assert build_files.pip_label('example-quant') == '@pq_pip//example_quant'


SMALL = {
    'pytest.ini': '[pytest]\ntestpaths = tests\n',
    'tools/ci/gate_durations.json': json.dumps({'files': {'tests/test_slow.py': 100.0}}),
    'tools/bazel/pip_modules.json': json.dumps({'yaml': ['pyyaml']}),
    'tools/bazel/test_inputs.bzl': 'TEST_INPUTS = {}\n',
    'tests/conftest.py': 'from prismaquant import core\n',
    'tests/g3job/conftest.py': 'import sys\n',
    'tests/g3job/test_deep.py': 'def test_deep(): pass\n',
    'tests/test_slow.py': 'import yaml\nfrom prismaquant import runner\ndef test_flaky(): pass\n',
    'tests/test_held.py': 'def test_held(): pass\n',
    'prismaquant/__init__.py': '', 'prismaquant/core.py': '',
    'prismaquant/runner.py': ("import subprocess, sys\n"
                              "def run():\n    subprocess.run([sys.executable, '-m', 'prismaquant.child'])\n"),
    'prismaquant/child.py': 'import yaml\n',
}


def test_generated_packages_hold_libraries_tests_and_shards(tmp_path):
    files = write(tmp_path, SMALL)
    generated = build_files.generate(tmp_path, files)
    assert set(generated) == {'', 'tests'}
    root, tests = generated[''], generated['tests']
    assert root.startswith(build_files.HEADER) and tests.startswith(build_files.HEADER)
    assert 'name = "prismaquant/child",' in root and '"@pq_pip//pyyaml"' in root
    slow = tests[tests.index('name = "test_slow"'):].split('\n)\n', 1)[0]
    # Keep the conftest, the launched program, and the shards.
    assert '":conftest"' in slow and '"//:prismaquant/child"' in slow
    assert 'shard_count = 2' in slow
    deep = tests[tests.index('name = "g3job/test_deep"'):].split('\n)\n', 1)[0]
    assert '":conftest"' in deep and '":g3job/conftest"' in deep
    held = tests[tests.index('name = "test_held"'):].split('\n)\n', 1)[0]
    assert '"manual"' not in held


def test_an_import_cycle_across_packages_refuses_generation(tmp_path):
    sources = dict(SMALL, **{'prismaquant/core.py': 'import tests.helper\n',
                             'tests/helper.py': 'from prismaquant import core\n'})
    with pytest.raises(build_files.GenerationError) as error:
        build_files.generate(tmp_path, write(tmp_path, sources))
    assert str(error.value) == (
        'import cycle: prismaquant/core.py -> tests/helper.py -> prismaquant/core.py\n'
        'members: prismaquant/core.py, tests/helper.py'
    )


def test_an_import_cycle_in_one_package_refuses_generation(tmp_path):
    sources = dict(SMALL, **{
        'prismaquant/a.py': 'from prismaquant import b\n',
        'prismaquant/b.py': 'def run():\n    from prismaquant import c\n',
        'prismaquant/c.py': 'from prismaquant import a, b\n',
    })
    with pytest.raises(build_files.GenerationError) as error:
        build_files.generate(tmp_path, write(tmp_path, sources))
    assert str(error.value) == (
        'import cycle: prismaquant/b.py -> prismaquant/c.py -> prismaquant/b.py\n'
        'members: prismaquant/a.py, prismaquant/b.py, prismaquant/c.py'
    )


def test_two_targets_with_one_name_refuse_generation():
    with pytest.raises(build_files.GenerationError, match='x_lib'):
        build_files.render_package('tests', [('x_lib', 'pq_py_library', {}), ('x_lib', 'pq_py_library', {})])


def write_current_build_outputs(root):
    write(root, {'tools/bazel/BUILD.bazel': '# Handwritten.\n'})
    git(root, 'add', 'tools/bazel/BUILD.bazel')
    assert build_files.main(['--root', str(root)]) == 0
    git(root, 'add', 'BUILD.bazel', 'tests/BUILD.bazel')
    assert build_files.main(['--check', '--root', str(root)]) == 0


def test_check_names_each_stale_build_file_and_the_fix(tmp_path, monkeypatch):
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/BUILD.bazel').write_text('old\n')
    monkeypatch.setattr(build_files, 'generate', lambda root, graph: {'tests': 'new\n', '': 'root\n'})
    with pytest.raises(SystemExit) as stopped:
        build_files.main(['--check', '--root', str(tmp_path)])
    assert 'BUILD.bazel' in str(stopped.value) and 'tests/BUILD.bazel' in str(stopped.value)
    assert 'tools/bazel/generate.sh' in str(stopped.value)
    assert (tmp_path / 'tests/BUILD.bazel').read_text() == 'old\n'


@pytest.mark.parametrize('tracked', [True, False], ids=['tracked', 'untracked'])
def test_check_rejects_retired_generated_build(indexed_repository, tracked):
    root = indexed_repository
    write_current_build_outputs(root)
    path = 'retired/BUILD.bazel'
    write(root, {path: 'package(default_visibility = ["//visibility:private"])\n'})
    if tracked:
        git(root, 'add', path)
    with pytest.raises(SystemExit, match=path):
        build_files.main(['--check', '--root', str(root)])


def test_check_rejects_untracked_current_output(indexed_repository):
    root = indexed_repository
    write_current_build_outputs(root)
    git(root, 'rm', '--cached', 'tests/BUILD.bazel')
    with pytest.raises(SystemExit, match='tests/BUILD.bazel'):
        build_files.main(['--check', '--root', str(root)])


def test_check_reports_generation_error(indexed_repository):
    root = indexed_repository
    write(root, {'tools/bazel/test_inputs.bzl': 'TEST_INPUTS = {\n    "//tests:test_scan": struct(\n'
                 '        modules = ["tools/missing.py"],\n    ),\n}\n'})
    with pytest.raises(SystemExit, match='Cannot generate BUILD files: .*tools/missing.py'):
        build_files.main(['--check', '--root', str(root)])


def test_a_target_that_reads_every_test_file_takes_one_glob_and_targets_are_in_hash_order():
    trees = build_files.Trees(['tests/test_a.py', 'tests/test_b.py', 'tests/test_c.py', 'tests/helper.py'])
    # The reader's own module and the test modules it imports are its sources, so they may be missing from its data.
    assert trees.labels({'tests/test_b.py'}, 'tests', {'tests/test_a.py', 'tests/test_c.py'}) == [':test_files']
    assert trees.labels({'tests/test_b.py'}, 'tests') == ['test_b.py']
    assert trees.used_tests == {'tests': {''}}
    names = ['test_b', 'test_a', 'test_a_lib']
    text = build_files.render_package('tests', [(name, 'filegroup', {}) for name in names])
    assert text.splitlines()[1] == '# Targets are in the order of the SHA-256 of their names, so that new ones land apart.'
    assert [line.split('"')[1] for line in text.splitlines() if line.startswith('    name')] == sorted(
        names, key=build_files.text_sha256hex)


def test_committed_build_files_carry_the_generated_header():
    for path in [ROOT / 'BUILD.bazel', ROOT / 'tests/BUILD.bazel']:
        assert path.read_text().startswith(build_files.HEADER), path


def test_files_a_module_globs_below_its_own_directory_are_library_data(tmp_path):
    found = evidence(tmp_path, {
        'prismaquant/lane_spec.py': ('from pathlib import Path\n'
                                     '_SPEC_DIR = Path(__file__).resolve().parent / "lane_specs"\n'
                                     'SPECS = sorted(_SPEC_DIR.glob("*.json"))\n'
                                     'SOURCES = sorted(Path(__file__).parent.glob("*.py"))\n'),
        'prismaquant/lane_specs/example.json': '{}', 'prismaquant/other.py': ''})
    _, data = found.of('prismaquant/lane_spec.py')
    assert 'prismaquant/lane_specs/example.json' in data
    # A scan of the module's own directory stays a tree read of direct importers.
    assert 'prismaquant/other.py' not in data


PLUGINS = {'prismaquant/example_lane.py', 'prismaquant/family_lane.py'}


@pytest.mark.parametrize('operand,expected', [
    ('spec.plugin', PLUGINS),
    ('family.plugin', PLUGINS),  # A format family's own plugin (the EXL3 family of the pqx lane).
    ('name', PLUGINS | {'prismaquant/evaluator.py'}),
])
def test_lane_plugin_reads_only_its_field_and_other_loaders_keep_all_data_names(tmp_path, operand, expected):
    found = evidence(tmp_path, {
        'prismaquant/lane_spec.py': ('from importlib import import_module\nfrom pathlib import Path\n'
                                     '_SPEC_DIR = Path(__file__).resolve().parent / "lane_specs"\n'
                                     'SPECS = list(_SPEC_DIR.glob("*.json"))\n'
                                     f'def plugin(spec, family, name): return import_module({operand})\n'),
        'prismaquant/lane_specs/example.json': ('{"plugin":"prismaquant.example_lane",'
                                                '"format_families":[{"id":"f","plugin":"prismaquant.family_lane"}],'
                                                '"kl_evaluator":{"entrypoint":"prismaquant.evaluator:main"}}'),
        'prismaquant/example_lane.py': '', 'prismaquant/family_lane.py': '', 'prismaquant/evaluator.py': ''})
    assert found.of('prismaquant/lane_spec.py')[0] == expected


PROFILE_LOADER = """from importlib import import_module
from pathlib import Path
specs = list((Path(__file__).parent / "serving_profile_specs").glob("*.json"))
_LEGACY_RUNTIME_VALIDATORS = {"old": "pkg.legacy.check"}

class ServingFormatRule:
    @classmethod
    def from_dict(cls, payload):
        return (_declared_formats((), payload.get("allow_formats_from", ())),
                _declared_formats((), payload.get("deny_formats_from", ())))

class ShapeRule:
    @classmethod
    def from_dict(cls, payload):
        return _declared_formats((), payload.get("formats_from", ()))

class RuntimeShapeValidatorRule:
    @classmethod
    def from_dict(cls, payload):
        return cls(callable_path=(payload.get("callable") or payload.get("callable_path")))
    def check(self):
        return _runtime_shape_validator_accepts(self.id, callable_path=self.callable_path)

class ExportLaneSpec:
    @classmethod
    def from_dict(cls, payload):
        return cls(codec_formats_from=tuple(str(v) for v in payload.get("codec_formats_from", ())))
    def emittable_formats(self):
        return [x for path in self.codec_formats_from for x in _declared_exporter_formats(path, self.id)]

class ServingLaneSpec:
    @classmethod
    def from_dict(cls, payload):
        return _declared_formats((), payload.get("formats_from", ()))

class ServingProfile:
    @classmethod
    def _from_spec(cls, payload):
        return (tuple(ServingFormatRule.from_dict(e) for e in payload.get("format_rules", ())),
                tuple(ShapeRule.from_dict(e) for e in payload.get("shape_rules", ())),
                tuple(RuntimeShapeValidatorRule.from_dict(e) for e in payload.get("runtime_shape_validators", ())),
                tuple(ServingLaneSpec.from_dict(e) for e in payload.get("serving_lanes", ())),
                ExportLaneSpec.from_dict(payload["export_lane"]) if payload.get("export_lane") else None)

def _declared_format_source(path):
    if ":" in path:
        module_name, attr = path.split(":", 1)
    else:
        module_name, attr = path.rsplit(".", 1)
    return getattr(import_module(module_name), attr)

def _declared_formats(literal, sources):
    return [x for source in sources for x in _declared_format_source(str(source))]

def _declared_exporter_formats(path, lane_id):
    return _declared_format_source(path)

def _runtime_shape_validator_accepts(validator_id, *, callable_path=None):
    path = callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)
    return _load_runtime_validator(path)

def _load_runtime_validator(callable_path):
    module_name, attr = callable_path.split(":", 1)
    return getattr(import_module(module_name), attr)
"""


def profile_deps(tmp_path, spec, names, source=PROFILE_LOADER, extra_files=()):
    loader = 'prismaquant/serving_profiles.py'
    files = {f'pkg/{name}.py': '' for name in names.split()}
    files.update({loader: source, 'prismaquant/serving_profile_specs/test.json': spec})
    files.update(extra_files)
    return evidence(tmp_path, files).of(loader)[0]


def test_rust_profile_fields_match_the_python_proof():
    rust = (ROOT / 'rust/crates/pq-graph-rs/src/profile.rs').read_text()
    fields = re.search(r'SPEC_FIELDS: &\[\(&str, &str, &\[&str\]\)\] = &\[(.*?)\];', rust, re.S)
    assert fields is not None
    rust_fields = ast.literal_eval('[' + fields[1].replace('&[', '[') + ']')
    python_fields = [(section, cls, list(keys)) for section, cls, keys in build_files.SERVING_PROFILE_SPEC_FIELDS]
    assert rust_fields == python_fields, 'Rust serving profile fields differ from Python'


# rust/crates/pq-graph-rs/verify-fixtures.sh runs this corpus through both generators.
PROFILE_SPEC = json.dumps({
    'description': 'pkg.description', 'detail': 'pkg.detail', 'schema': 'pkg.schema',
    'export_lane': {'exporter': 'pkg.exporter', 'codec_formats_from': ['pkg.codec:FORMATS']},
    'format_rules': [{'allow_formats_from': ['pkg.allow.FORMATS'], 'deny_formats_from': ['pkg.deny:F']}],
    'shape_rules': [{'formats_from': ['pkg.shape:F']}], 'serving_lanes': [{'formats_from': ['pkg.lane.F']}],
    'runtime_shape_validators': [{'callable': 'pkg.direct:fn'}, {'callable_path': 'pkg.path.fn'}, {'id': 'old'}]})
PROFILE_MODULES = 'codec allow deny shape lane direct path legacy'
PROFILE_DECOYS = 'description detail schema exporter display other'
RETURN_IMPORT = '    return getattr(import_module(module_name), attr)\n'
TRY_IMPORT = '    try:\n    ' + RETURN_IMPORT + '    except{} ImportError:\n        raise\n'
SHAPE_SOURCES = '_declared_formats((), payload.get("formats_from", ()))'
VALIDATOR_DEF = 'def _runtime_shape_validator_accepts(validator_id, *, callable_path=None):\n'
VALIDATOR_ASSIGN = '    path = callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)\n'
VALIDATOR_RETURN = '    return _load_runtime_validator(path)\n'
PROVED_PROFILE_LOADERS = [
    PROFILE_LOADER,
    PROFILE_LOADER + 'async def _declared_formats(literal, sources): pass\n',
    PROFILE_LOADER + 'async def _load_runtime_validator(path): pass\n',
    PROFILE_LOADER.replace('def _declared_format_source(path):\n', 'def _declared_format_source(path):\n    "Doc."\n'),
    PROFILE_LOADER.replace('path.rsplit(".", 1)', 'path.rsplit(".", 0x1)'),
    PROFILE_LOADER.replace(SHAPE_SOURCES, '_declared_formats((), sources=payload["formats_from"])'),
    PROFILE_LOADER.replace('_LEGACY_RUNTIME_VALIDATORS = {', '_LEGACY_RUNTIME_VALIDATORS: dict = {'),
    PROFILE_LOADER.replace(RETURN_IMPORT, TRY_IMPORT.format('')),
    PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts(validator_id, callable_path=None):\n'),
]
UNPROVEN_PROFILE_LOADERS = [
    PROFILE_LOADER + 'def other(module_name): return import_module(module_name)',
    PROFILE_LOADER + 'def other(other): return __import__(other)',
    PROFILE_LOADER + 'def extra(p): return _declared_format_source(p["new_from"])',
    PROFILE_LOADER + 'alias = _declared_format_source\n',
    'import pkgutil\n' + PROFILE_LOADER,
    'import importlib\n' + PROFILE_LOADER,
    PROFILE_LOADER.replace('{"old": "pkg.legacy.check"}', 'dict(old="pkg.legacy.check")'),
    PROFILE_LOADER + '_LEGACY_RUNTIME_VALIDATORS.update({"x": "pkg.other:f"})\n',
    PROFILE_LOADER + '_LEGACY_RUNTIME_VALIDATORS["x"] = "pkg.other:f"\n',
    PROFILE_LOADER + '_LEGACY_RUNTIME_VALIDATORS = {"x": "pkg.other:f"}\n',
    PROFILE_LOADER.replace('_LEGACY_RUNTIME_VALIDATORS = {"old": "pkg.legacy.check"}',
                           'from .other import _LEGACY_RUNTIME_VALIDATORS'),
    PROFILE_LOADER.replace('callable_path.split(":", 1)', 'other.split(":", 1)'),
    PROFILE_LOADER.replace('":" in path', '"." not in path'),
    PROFILE_LOADER.replace('"allow_formats_from"', '"new_formats_from"'),
    PROFILE_LOADER.replace('"codec_formats_from"', '"new_codec_from"'),
    PROFILE_LOADER.replace('payload.get("codec_formats_from", ())',
                           'payload.get("codec_formats_from", ("pkg.other:F",))'),
    PROFILE_LOADER.replace('tuple(str(v) for v in payload.get("codec_formats_from", ()))',
                           'tuple("pkg.other:F" for v in payload.get("codec_formats_from", ()))'),
    PROFILE_LOADER.replace('"callable_path"', '"alt_callable"'),
    PROFILE_LOADER.replace('"format_rules"', '"extra_rules"'),
    PROFILE_LOADER.replace('path.split(":", 1)', 'path.split(u":", 1)'),
    PROFILE_LOADER.replace('    else:\n        module_name, attr = path', '    elif path:\n        module_name, attr = path'),
    PROFILE_LOADER.replace(RETURN_IMPORT, TRY_IMPORT.format('*')),
    PROFILE_LOADER.replace('def from_dict(cls, payload):', 'def from_dict(cls, payload, /):'),
    PROFILE_LOADER.replace('_LEGACY_RUNTIME_VALIDATORS = {"old": "pkg.legacy.check"}', '_LEGACY_RUNTIME_VALIDATORS: dict'),
    PROFILE_LOADER.replace('{"old": "pkg.legacy.check"}', '{"old": "pkg.legacy.check", **{}}'),
    PROFILE_LOADER.replace(SHAPE_SOURCES, '_declared_formats((), *[payload.get("formats_from", ())])'),
    'from importlib import reload\n' + PROFILE_LOADER,
    PROFILE_LOADER + 'def _declared_formats(literal, sources): return ()\n',
    PROFILE_LOADER.replace('for source in sources', 'for source in literal'),
    PROFILE_LOADER.replace('_declared_format_source(path)', '_declared_format_source(lane_id)'),
    PROFILE_LOADER.replace('callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)',
                           '_LEGACY_RUNTIME_VALIDATORS.get(validator_id) or callable_path'),
    PROFILE_LOADER.replace('in self.codec_formats_from', 'in self.other_formats'),
    PROFILE_LOADER.replace('callable_path=self.callable_path', 'callable_path=self.id'),
    PROFILE_LOADER + 'def clear(rule): rule.callable_path = None\n',
    PROFILE_LOADER + 'LANE = ExportLaneSpec(codec_formats_from=("pkg.other:F",))\n',
    PROFILE_LOADER + 'def again(path): return _load_runtime_validator(path)\n',
    PROFILE_LOADER + 'RULE = ShapeRule.from_dict({})\n',
    PROFILE_LOADER.replace('payload["export_lane"]', 'payload["other_lane"]'),
    PROFILE_LOADER.replace('payload.get("codec_formats_from", ()))', 'payload.get("codec_formats_from", ()) if v)'),
    # Validator path rebinding outside the single allowed single-target Assign (#5889).
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    path: str = "pkg.other:f"\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    path: str\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    path += "x"\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    path = other = "pkg.other:f"\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    path, _ = ("pkg.other:f", None)\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    if (path := "pkg.other:f"):\n        pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    for path in ("pkg.other:f",):\n        pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    async def _loop(xs):\n        async for path in xs:\n            pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    _ = [path for path in ("pkg.other:f",)]\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    with ctx() as path:\n        pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    async def _ctx(cm):\n        async with cm() as path:\n            pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    del path\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    type path = str\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    try:\n        pass\n    except Exception as path:\n        pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    match validator_id:\n        case path:\n            pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    match (validator_id,):\n        case [*path]:\n            pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    match {}:\n        case {**path}:\n            pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    def path():\n        return "pkg.other:f"\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    async def path():\n        return "pkg.other:f"\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    class path:\n        pass\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    import other as path\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    import path.sub\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    from .other import VALUE as path\n' + VALIDATOR_RETURN),
    PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts(validator_id, path=None, *, callable_path=None):\n'),
    PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts[path](validator_id, *, callable_path=None):\n'),
    PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    global path\n' + VALIDATOR_ASSIGN),
    PROFILE_LOADER.replace(VALIDATOR_RETURN, '    def _rebind():\n        nonlocal path\n' + VALIDATOR_RETURN),
    # Legacy validator table rebinding outside ast.Name (#5889).
    PROFILE_LOADER + 'from .other import TABLE as _LEGACY_RUNTIME_VALIDATORS\n',
    PROFILE_LOADER + 'from .other import _LEGACY_RUNTIME_VALIDATORS\n',
    PROFILE_LOADER + 'import other as _LEGACY_RUNTIME_VALIDATORS\n',
    PROFILE_LOADER + 'import _LEGACY_RUNTIME_VALIDATORS.sub\n',
    PROFILE_LOADER + 'from .other import *\n',
    PROFILE_LOADER + 'def _LEGACY_RUNTIME_VALIDATORS():\n    return {}\n',
    PROFILE_LOADER + 'async def _LEGACY_RUNTIME_VALIDATORS():\n    return {}\n',
    PROFILE_LOADER + 'class _LEGACY_RUNTIME_VALIDATORS:\n    pass\n',
    PROFILE_LOADER + 'try:\n    pass\nexcept Exception as _LEGACY_RUNTIME_VALIDATORS:\n    pass\n',
    PROFILE_LOADER + 'def _shadow(_LEGACY_RUNTIME_VALIDATORS):\n    return _LEGACY_RUNTIME_VALIDATORS.get("old")\n',
    PROFILE_LOADER + 'match 1:\n    case _LEGACY_RUNTIME_VALIDATORS:\n        pass\n',
    PROFILE_LOADER + 'match [1]:\n    case [*_LEGACY_RUNTIME_VALIDATORS]:\n        pass\n',
    PROFILE_LOADER + 'match {}:\n    case {**_LEGACY_RUNTIME_VALIDATORS}:\n        pass\n',
    PROFILE_LOADER + 'type _LEGACY_RUNTIME_VALIDATORS = dict\n',
    PROFILE_LOADER + 'def _typed[_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n',
    PROFILE_LOADER + 'def _typed[*_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n',
    PROFILE_LOADER + 'def _typed[**_LEGACY_RUNTIME_VALIDATORS]():\n    pass\n',
    PROFILE_LOADER + 'def _mut():\n    global _LEGACY_RUNTIME_VALIDATORS\n',
    # Non-direct validator path assign, callable_path rebinding/missing param, and .get.__self__ bypass (#5889).
    'path = "pkg.other:f"\n' + PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    def _g():\n    ' + VALIDATOR_ASSIGN),
    'path = "pkg.other:f"\n' + PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    class _C:\n    ' + VALIDATOR_ASSIGN),
    'path = "pkg.other:f"\n' + PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    if False:\n    ' + VALIDATOR_ASSIGN),
    PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    callable_path = "pkg.other:f"\n' + VALIDATOR_ASSIGN),
    PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    callable_path: str = "pkg.other:f"\n' + VALIDATOR_ASSIGN),
    PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    if (callable_path := "pkg.other:f"):\n        pass\n' + VALIDATOR_ASSIGN),
    'callable_path = "pkg.other:f"\n' + PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts(validator_id, **kw):\n'),
    PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts(validator_id, callable_path=None, /, **kw):\n'),
    PROFILE_LOADER.replace(VALIDATOR_DEF, 'def _runtime_shape_validator_accepts(validator_id, **callable_path):\n'),
    PROFILE_LOADER.replace(VALIDATOR_ASSIGN, '    def _h(callable_path="pkg.other:f"):\n        return callable_path\n' + VALIDATOR_ASSIGN),
    PROFILE_LOADER + '_LEGACY_RUNTIME_VALIDATORS.get.__self__["old"] = "pkg.other:f"\n',
    PROFILE_LOADER + '_getter = _LEGACY_RUNTIME_VALIDATORS.get\n',
    PROFILE_LOADER + 'getattr(_LEGACY_RUNTIME_VALIDATORS.get, "__self__")["old"] = "pkg.other:f"\n',
]
MALFORMED_PROFILE_SPECS = [
    '["pkg.display"]', '{"detail":"pkg.display",',
    *(json.dumps({'detail': 'pkg.display', **field}) for field in (
        {'export_lane': []}, {'export_lane': {'codec_formats_from': 'pkg.codec:F'}},
        {'format_rules': {}}, {'shape_rules': ['bad']}, {'serving_lanes': [{'formats_from': [4]}]},
        {'runtime_shape_validators': [{'callable': {}}]})),
]


@pytest.mark.parametrize('source', PROVED_PROFILE_LOADERS)
def test_profile_imports_declared_formats_and_validators(tmp_path, source):
    deps = profile_deps(tmp_path, PROFILE_SPEC, f'{PROFILE_MODULES} {PROFILE_DECOYS}', source)
    assert deps == {f'pkg/{name}.py' for name in PROFILE_MODULES.split()}


@pytest.mark.parametrize('source', UNPROVEN_PROFILE_LOADERS)
def test_unproven_profile_loaders_scan_all_fields(tmp_path, source):
    assert 'pkg/exporter.py' in profile_deps(tmp_path, '{"export_lane":{"exporter":"pkg.exporter"}}', 'exporter', source)


@pytest.mark.parametrize('spec', MALFORMED_PROFILE_SPECS)
def test_malformed_profile_specs_scan_all_fields(tmp_path, spec):
    assert 'pkg/display.py' in profile_deps(tmp_path, spec, 'display')


@pytest.mark.parametrize('extra_path,read_expr', [
    ('prismaquant/extra.json', 'Path(__file__).with_name("extra.json").read_text()'),
    ('prismaquant/serving_profile_specs/sub/nested.json',
     '(Path(__file__).parent / "serving_profile_specs" / "sub" / "nested.json").read_text()'),
    ('prismaquant/serving_profile_specs/note.yaml',
     '(Path(__file__).parent / "serving_profile_specs" / "note.yaml").read_text()'),
])
def test_non_spec_and_nested_profile_data_scan_all_fields(tmp_path, extra_path, read_expr):
    source = PROFILE_LOADER + f'EXTRA = {read_expr}\n'
    deps = profile_deps(tmp_path, '{}', 'other', source, extra_files={extra_path: '{"note": "pkg.other"}'})
    assert 'pkg/other.py' in deps


def test_serving_profile_build_dependencies():
    split_modules = ('prismaquant/allocator_candidates.py',
                     'prismaquant/export_native_compressed.py',
                     'prismaquant/serving_profiles.py')
    libraries = {}
    for node in ast.parse((ROOT / 'BUILD.bazel').read_text()).body:
        if isinstance(node, ast.Expr) and build_files.leaf(node.value.func) == 'pq_py_library':
            fields = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords}
            libraries[fields['name']] = fields
    assert 'prismaquant/allocator_candidates_cycle' not in libraries
    for src in split_modules:
        target = src.removesuffix('.py')
        assert libraries[target]['srcs'] == [src]
    deps = set(libraries['prismaquant/serving_profiles']['deps'])
    assert {':prismaquant/native_render_codec', ':prismaquant/gguf_formats', ':prismaquant/runtime_shape_validators'} <= deps
    assert deps.isdisjoint({':prismaquant/export_native_compressed', ':prismaquant/export_gguf_direct'})


def test_a_test_that_loads_a_module_by_path_depends_on_its_library(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_audit.py': ('import importlib.util\nfrom pathlib import Path\n'
                                'FIXTURE = Path.cwd() / "tests" / "test_fixture.py"\n'
                                'spec = importlib.util.spec_from_file_location("fixture", FIXTURE)\n'),
        'tests/test_fixture.py': 'from test_helper import X\n', 'tests/test_helper.py': 'X = 1\n'})
    assert 'tests/test_fixture.py' in found.of('tests/test_audit.py')[0]
    assert 'tests/test_helper.py' in build_files.Graph(found).test_files('tests/test_audit.py')


def test_a_directory_a_test_names_brings_its_files_and_a_top_level_one_does_not(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_copy.py': ('import shutil\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n'
                               'SOURCE = ROOT / "tests" / "fixture-data" / "figure"\n'
                               'TOP = ROOT / "docs"\n'),
        'tests/fixture-data/figure/a.json': '{}', 'tests/fixture-data/figure/b.json': '{}',
        'tests/fixture-data/figure2/a.json': '{}', 'docs/x.md': ''})
    data = found.of('tests/test_copy.py')[1]
    assert {'tests/fixture-data/figure/a.json', 'tests/fixture-data/figure/b.json'} <= data
    assert 'docs/x.md' not in data
    assert 'tests/fixture-data/figure2/a.json' in data


def test_a_single_directory_literal_brings_only_its_descendants(tmp_path):
    (tmp_path / 'tests/fixture-data/empty').mkdir(parents=True)
    found = evidence(tmp_path, {
        'tests/test_copy.py': ('import shutil\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n'
                               'SOURCE = ROOT / "tests/fixture-data/figure"\n'
                               'TOP = ROOT / "docs"\n'),
        'tests/fixture-data/figure/a.json': '{}', 'tests/fixture-data/figure/nested/b.json': '{}',
        'tests/fixture-data/figure2/a.json': '{}', 'docs/x.md': ''})
    data = found.of('tests/test_copy.py')[1]
    assert data == {'tests/test_copy.py', 'tests/fixture-data/figure/a.json', 'tests/fixture-data/figure/nested/b.json'}
    assert found.directory_files({'tests/fixture-data/empty', 'tests/fixture-data/figure/a.json'}) == set()


def test_globs_match_bracket_and_question_mark_directory_segments(tmp_path):
    b = 'glob-fixture/b/input.json'
    c = 'glob-fixture/c/nested/input.json'
    z = 'glob-fixture/z/input.json'
    found = evidence(tmp_path, dict.fromkeys([b, c, z, 'glob-fixture/long/input.json'], '{}'))
    assert found.referenced({'glob-fixture/[bc]/**'}) == (set(), {b, c})
    assert found.referenced({'glob-fixture/?/**'}) == (set(), {b, c, z})


def test_a_py_path_inside_a_longer_string_is_a_reference(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_snippet.py': ("import subprocess, sys\n"
                                  "CODE = \"import runpy; runpy.run_path(ROOT + '/experiments/manifests.py')\"\n"
                                  "subprocess.run([sys.executable, '-c', CODE])\n"),
        'experiments/manifests.py': 'from prismaquant import core\n', 'prismaquant/core.py': ''})
    assert 'experiments/manifests.py' in found.of('tests/test_snippet.py')[0]


def test_a_py_path_named_in_a_docstring_is_text_not_an_input(tmp_path):
    found = evidence(tmp_path, {
        'tests/conftest.py': '"""Fixtures. ``tests/test_other.py`` pins this."""\n',
        'tests/test_other.py': 'import json\n'})
    modules, data = found.of('tests/conftest.py')
    assert 'tests/test_other.py' not in modules | data


def test_entry_points_a_test_runs_from_its_own_data_table_are_its_inputs(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_entrypoints.py': ('import json, subprocess, sys\nfrom pathlib import Path\n'
                                      'ROWS = json.loads((Path(__file__).parent / "fixtures" / "rows.json").read_text())\n'
                                      'def test_help():\n'
                                      '    for row in ROWS:\n'
                                      '        subprocess.run([sys.executable, *row["probe"]])\n'),
        'tests/fixtures/rows.json': '[{"file": "tools/capture.py", "probe": ["-m", "tools.capture", "--help"]}]',
        'tools/__init__.py': '', 'tools/capture.py': 'from prismaquant import replay\n', 'prismaquant/replay.py': ''})
    assert 'tools/capture.py' in found.test_modules('tests/test_entrypoints.py')
    assert 'prismaquant/replay.py' in build_files.Graph(found).test_files('tests/test_entrypoints.py')


def test_an_entrypoint_string_with_an_attribute_names_its_module(tmp_path):
    found = evidence(tmp_path, {
        'prismaquant/lane_spec.py': ('import json\nfrom importlib import import_module\nfrom pathlib import Path\n'
                                     '_SPEC_DIR = Path(__file__).resolve().parent / "lane_specs"\n'
                                     'def consumer(name):\n'
                                     '    spec = json.loads((_SPEC_DIR / f"{name}.json").read_text())\n'
                                     '    return import_module(spec["entrypoint"].split(":")[0])\n'),
        'prismaquant/lane_specs/ct.json': '{"entrypoint": "prismaquant.validate_kl:main"}',
        'prismaquant/validate_kl.py': ''})
    assert 'prismaquant/validate_kl.py' in found.of('prismaquant/lane_spec.py')[0]


def test_modules_a_test_inputs_entry_names_become_the_tests_dependencies(tmp_path):
    sources = dict(SMALL, **{
        'tools/bazel/test_inputs.bzl': ('TEST_INPUTS = {\n    "//tests:test_held": struct(\n'
                                        '        modules = ["prismaquant/child.py"],\n'
                                        '        reason = "it runs prismaquant.child from a computed name.",\n    ),\n}\n')})
    generated = build_files.generate(tmp_path, write(tmp_path, sources))['tests']
    held = generated[generated.index('name = "test_held"'):].split('\n)\n', 1)[0]
    assert '"//:prismaquant/child"' in held
    sources['tools/bazel/test_inputs.bzl'] = sources['tools/bazel/test_inputs.bzl'].replace('child.py', 'gone.py')
    with pytest.raises(build_files.GenerationError, match='prismaquant/gone.py'):
        build_files.generate(tmp_path, write(tmp_path, sources))


def test_a_package_that_redirects_its_path_serves_that_directorys_modules(tmp_path):
    found = evidence(tmp_path, {
        'tools/g3job/g3_policy/__init__.py': ('from pathlib import Path\n'
                                              '__path__ = [str(Path(__file__).resolve().parents[3] / "prismaquant")]\n'),
        'tests/g3job/test_a.py': 'from g3_policy.staged_lease import ReadsetUnbound\nfrom g3_policy import exl3\n',
        'prismaquant/staged_lease.py': '', 'prismaquant/exl3.py': ''})
    assert {'prismaquant/staged_lease.py', 'prismaquant/exl3.py'} <= found.of('tests/g3job/test_a.py')[0]


def test_exact_names_still_count_beside_a_whole_repository_read(tmp_path):
    found = evidence(tmp_path, {
        'tests/test_golden.py': ('import importlib.util\nfrom pathlib import Path\n'
                                 'REPOSITORY = Path(__file__).resolve().parents[1]\n'
                                 'def _load(name, path):\n'
                                 '    return importlib.util.spec_from_file_location(name, REPOSITORY / path)\n'
                                 'WIKITEXT = _load("wikitext", "tools/wikitext_inputs.py")\n'),
        'tools/wikitext_inputs.py': 'import torch\n'})
    modules, data = found.of('tests/test_golden.py')
    assert 'tools/wikitext_inputs.py' in modules
