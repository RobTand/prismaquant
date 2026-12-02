"""PrismaQuant's temporary Python-import bridge to the shared graph-impact core.

The preferred source is graph_impact_bazel: bazel-diff deps.json, or the single
streamed query needed when that file omits source edges. This bridge uses the
same Evidence/Graph, roots, own data and launches as detangle_repo.adapt.
Only this adapter knows package/test roots, conftest rules, the gate population
and git. Test IDs are gate file paths; sources are prismaquant/ and tools/.
The pre-existing import-fanout figures remain in this one baseline with their
original evidence, so migrating to the fuller generator cannot erase a gain.
"""
from __future__ import annotations

import argparse
import io
import json
import locale
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != ROOT]
sys.path.append(str(ROOT))

from prismaquant.digests import bytes_sha256hex, file_sha256hex, length_framed_bytes_sha256
from tools import duplication_inventory
from tools.bazel import build_files as build
from tools.ci import graph_impact as core
from tools.ci import graph_impact_imports as legacy_fanout

BASELINE = Path('tests/fixtures/graph_impact_baseline.json')
ALLOWLIST = Path('tests/fixtures/graph_impact_allowlist.json')
SOURCE_ROOTS = ('prismaquant/', 'tools/')
ANALYZER = 'tools/bazel/build_files.py'
RATCHET = (ANALYZER, 'tools/ci/graph_impact.py', 'tools/ci/graph_impact_pq.py')
SNAPSHOT_SCHEMA = 'prismaquant.graph_impact_snapshot.v1'
LEGACY_TOLERANCES = {'median_selected_pct': 1.0, 'p90_selected_pct': 1.0,
                     'modules_over_half': 2, 'conftest_source_modules': 0}


def files_in(root):
    """Use tracked/unignored files, or the materialized tree without .git."""
    result = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=root, capture_output=True, text=True)
    if result.returncode == 0 and Path(result.stdout.strip()).resolve() == Path(root).resolve():
        return build.repository_files(root)
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob('*')
                  if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts
                  and not p.relative_to(root).as_posix().startswith(build.SKIPPED)
                  and p.name != 'BUILD.bazel')


def load_snapshot(root, *, files=None, population=None, source_roots=SOURCE_ROOTS, legacy=True, graph=None):
    root = Path(root)
    if graph is None:
        graph = build.Graph(build.Evidence(root, files_in(root) if files is None else files))
    evidence = graph.evidence
    if population is None:
        plan, _ = build.hosted_plan(root, evidence.files)
        population = [row['path'] for row in plan['selected']]
    sources = {path for path in evidence.modules if path.startswith(source_roots)}
    source_order = sorted(sources)
    bit = {path: 1 << index for index, path in enumerate(source_order)}
    launches = {path: set(evidence.runs(path)) for path in evidence.modules}
    combined = {path: graph.edges[path] | launches[path] for path in evidence.modules}
    # Source-only bitsets preserve data leaves, and avoid materializing every
    # test's whole-repository data set. This is the planner's roots/data/launch
    # interface projected onto source files, with no separate evidence rules.
    masks = {path: bit.get(path, 0) | sum(bit.get(target, 0) for target in graph.data[path])
             for path in evidence.modules}
    legacy_fanout.propagate_masks(masks, combined)
    tests = {}
    for test in population:
        mask = 0
        for start_node in [test, *graph.conftests_for(test), *evidence.test_modules(test)]:
            mask |= masks[start_node]
        for leaf in evidence.test_data(test, graph.edges[test]):
            mask |= bit.get(leaf, 0)
        reached = set()
        while mask:
            lowest = mask & -mask
            reached.add(source_order[lowest.bit_length() - 1])
            mask ^= lowest
        tests[test] = reached
    edges = {(source, target) for source, targets in graph.edges.items() for target in targets}
    path_edges = {(source, target) for source, targets in combined.items() for target in targets}
    for test in population:
        path_edges.update((test, start_node) for start_node in [*graph.conftests_for(test), *evidence.test_modules(test)])
    loc = {path: len((root / path).read_text(errors='replace').splitlines()) for path in sources}
    live = core.measure(tests, edges, loc, test_packages={test: str(Path(test).parent) for test in tests})
    live['duplication'] = duplication_inventory.scan(root, cache=evidence.cache)
    live['path_edges'] = [list(edge) for edge in sorted(path_edges)]
    live['contents'] = {test: file_sha256hex(root / test) for test in population}
    live['edge_groups'] = {
        'test_to_test_imports': sorted(f'{a} -> {b}' for a, b in edges
                                     if build.is_test_side(a) and build.is_test(b)),
        'conftest_source_imports': sorted(f'{a} -> {b}' for a, b in edges if build.is_conftest(a) and b in sources)}
    if legacy:
        old = legacy_fanout.measure_fanout(root, population=population, cache=evidence.cache)
        live.update({key: old[key] for key in LEGACY_TOLERANCES})
        # Both evidence sources describe this revision, never a stored list.
        for key in live['edge_groups']:
            live['edge_groups'][key] = sorted(set(live['edge_groups'][key]) | set(old[key]))
    return live


def numeric_baseline(value):
    """The recorded limits. scc_max is compared live, head against base only: a recorded figure goes stale with each cut."""
    return {key: {k: v for k, v in item.items() if k != 'scc_max'} if key in ('figures', 'tolerances') else item
            for key, item in value.items() if key != 'edge_groups'}


def record(live, previous=None):
    previous = numeric_baseline(previous) if previous is not None else None
    return {**numeric_baseline(core.baseline_record(live, previous, tolerances=LEGACY_TOLERANCES)),
            'analyzer_sha256': file_sha256hex(ROOT / ANALYZER)}


def ratchet_digests(root):
    return {path: file_sha256hex(root / path) for path in RATCHET if (root / path).is_file()}


def check(before, after, baseline_path, allowlist_path, *, changed_tests=(), write_baseline=False):
    # The core tests membership once per source and test. Its wire format uses lists.
    for live in (before, after):
        if live is not None:
            live['reach'] = {test: frozenset(files) for test, files in live['reach'].items()}
    baseline = numeric_baseline(json.loads(baseline_path.read_text()))
    # A write records each minimum over the base, the head and the prior record.
    kept = record(after, record(before, baseline)) if write_baseline and before is not None else baseline
    allowlist = json.loads(allowlist_path.read_text())
    previous = numeric_baseline(before['recorded_baseline']) if before and before.get('recorded_baseline') else None
    base_allowlist = before.get('recorded_allowlist') if before else None
    mode = core.policy_mode(baseline)
    print(core.summary(before, after, baseline['reach_budget'], test_to_test=mode), flush=True)
    for reminder in core.policy_reminders(after, baseline):
        print(reminder, flush=True)
    inputs = ratchet_digests(ROOT)
    errors = [] if kept.get('analyzer_sha256') == inputs[ANALYZER] else [
        f'graph baseline analyzer_sha256 is stale; record it with the current {ANALYZER}']
    if previous is None:  # Also a renamed fixture: nothing at the base would bound the record.
        errors.append(f'no base graph or no base {BASELINE}; the baseline cannot be checked against the base')
    elif kept != previous or before.get('recorded_inputs') != inputs:
        # A change to the ratchet or its inputs records minima no looser than the measured base.
        count = len(core.test_to_test_edges(before))
        if kept.get('test_to_test_strict_by') != previous.get('test_to_test_strict_by'):
            errors.append('baseline test_to_test_strict_by may not change')
        previous = {**previous, 'test_to_test_count': min(count, previous['test_to_test_count'])}
    errors += core.baseline_errors(kept, previous)
    errors += core.allowlist_errors(allowlist, base_allowlist if base_allowlist is not None else allowlist)
    # Supply live edge history to the frozen core; a write must leave a record the head meets.
    policy = {**kept, 'edge_groups': (before if before is not None else after)['edge_groups']}
    errors += core.compare(before, after, policy, changed_tests=changed_tests, allowlist=allowlist,
                           record_gains=True, test_packages=after['test_packages'],
                           base_package_max_reach=core.package_max_reach(before) if before else {},
                           edge_diff=core.diff_edges(before, after) if before else None)
    if before is not None and after['scc_max'] > before['scc_max']:
        errors.append(f'scc_max rose from {before["scc_max"]} to {after["scc_max"]} against the base commit')
    if before is not None:
        errors += [f'new {kind} against the base commit: {entries}' for kind, entries in
                   duplication_inventory.growth(before['duplication'], after['duplication']).items()]
    if errors:
        if write_baseline:
            print('refusing to record a loss:', file=sys.stderr)
        print('\n'.join(errors), file=sys.stderr)
        return 1
    if write_baseline:
        baseline_path.write_text(json.dumps(kept, indent=2) + '\n')
    return 0


def git(root, *args):
    return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def base_revision(root, explicit=None, *, head='HEAD'):
    try:
        target = explicit or os.environ.get('GATE_BASE') or 'origin/main'
        if os.environ.get('GATE_GRAPH_BASE_MODE', 'pr') == 'batch':
            return git(root, 'rev-parse', target + '^{commit}')
        return git(root, 'merge-base', target, head)
    except subprocess.CalledProcessError as error:
        if explicit or os.environ.get('GATE_BASE'):
            probe = subprocess.run(['git', 'rev-parse', '--git-dir'], cwd=root, capture_output=True)
            if probe.returncode == 0:
                raise ValueError(f'cannot resolve requested base {target}') from error
        return None


def rename_paths(root, base, head='HEAD'):
    fields = subprocess.check_output(['git', 'diff', '-M', '--name-status', '-z', base, head], cwd=root).split(b'\0')
    pairs = []
    index = 0
    while index < len(fields) - 1:
        status, source = fields[index:index + 2]
        index += 2
        if status.startswith(b'R'):
            destination = fields[index]
            index += 1
            source, destination = os.fsdecode(source), os.fsdecode(destination)
            if Path(source).name == Path(destination).name:
                pairs.append((source, destination))
    sources, destinations = {}, {}
    for source, destination in pairs:
        sources[source] = sources.get(source, 0) + 1
        destinations[destination] = destinations.get(destination, 0) + 1
    return {source: destination for source, destination in pairs
            if sources[source] == destinations[destination] == 1}


def align_base(before, renames):
    if not renames:
        return before
    nodes = set(before['loc']) | set(before['reach']) | {node for edge in before['edges'] for node in edge}
    renames = {source: target for source, target in renames.items()
               if target not in nodes or target in renames}
    def path(value):
        return renames.get(value, value)
    result = core.measure({path(test): {path(source) for source in sources}
                           for test, sources in before['reach'].items()},
                          {(path(source), path(target)) for source, target in before['edges']},
                          {path(source): lines for source, lines in before['loc'].items()},
                          test_packages={path(test): str(Path(path(test)).parent) for test in before['reach']})
    result.update({key: before[key] for key in LEGACY_TOLERANCES if key in before})
    result['contents'] = {path(test): digest for test, digest in before['contents'].items()}
    result['path_edges'] = [[path(a), path(b)] for a, b in before.get('path_edges', before['edges'])]
    result['edge_groups'] = {group: sorted(f'{path(a)} -> {path(b)}' for a, b in
                                         (edge.split(' -> ', 1) for edge in edges))
                             for group, edges in before['edge_groups'].items()}
    result['duplication'] = before['duplication']
    for key in ('recorded_baseline', 'recorded_allowlist', 'recorded_inputs'):
        result[key] = before.get(key)
    return result


def archived_snapshot(root, tree_sha, *, legacy):
    """Materialize tracked files via git archive; never run base revision code."""
    archive = subprocess.check_output(['git', 'archive', '--format=tar', tree_sha], cwd=root)
    with tempfile.TemporaryDirectory(prefix='graph-impact-') as directory:
        tree = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            # Git paths are repository-relative. Refuse links and traversals;
            # metadata files suffice for the same Evidence builder in-process.
            files = []
            for member in tar:
                path = Path(member.name)
                if not member.isfile() or path.is_absolute() or '..' in path.parts:
                    continue
                target = tree / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
                if target.name != 'BUILD.bazel' and not member.name.startswith(build.SKIPPED):
                    files.append(member.name)
        live = load_snapshot(tree, files=sorted(files), legacy=legacy)
        live['recorded_baseline'] = json.loads((tree / BASELINE).read_text()) if (tree / BASELINE).exists() else None
        live['recorded_inputs'] = ratchet_digests(tree)
        live['recorded_allowlist'] = json.loads((tree / ALLOWLIST).read_text()) if (tree / ALLOWLIST).exists() else None
        return live


def snapshot_record(root, cache, identity, collect, validate):
    if cache.directory is None:
        return collect()
    try:
        attributes = root / git(root, 'rev-parse', '--git-path', 'info/attributes')
    except subprocess.CalledProcessError:
        return collect()
    paths = {__file__, build.__file__, duplication_inventory.__file__, legacy_fanout.__file__, core.__file__,
             build.GATE_SELECT.__file__, build.gate_paths.__file__, sys.modules['prismaquant.digests'].__file__}
    paths.update(source for name, module in sys.modules.copy().items()
                 if name.startswith('tools.ci.') and (source := getattr(module, '__file__', None)))
    analyzers = sorted((Path(path).name, file_sha256hex(path)) for path in paths)
    key = json.dumps([SNAPSHOT_SCHEMA, identity, cache.tool_hash, cache.interpreter_hash, analyzers,
                      file_sha256hex(attributes) if attributes.is_file() else None,
                      sys.platform, platform.machine(), locale.getpreferredencoding(False)]).encode()
    entry = cache.directory / ('snapshot-' + bytes_sha256hex(key))
    return cache.cached_record(entry, key, collect, validate)


def valid_snapshot(live):
    return (isinstance(live, dict) and isinstance(live.get('reach'), dict)
            and {'components', 'contents', 'duplication', 'edge_groups', 'edges', 'loc', 'dependents',
                 'test_packages', 'u_pct', 'loc_u_pct', 'scc_max', 'reach_median', 'reach_p90',
                 'reach_max', 'test_count', *LEGACY_TOLERANCES} <= live.keys())


def snapshot_at(root, revision, *, legacy=True):
    tree = git(root, 'rev-parse', revision + '^{tree}')
    cache = build.SourceCache(os.environ.get('GRAPH_IMPACT_CACHE') if legacy else None)
    return snapshot_record(root, cache, tree, lambda: archived_snapshot(root, tree, legacy=legacy),
                           lambda live: valid_snapshot(live) and
                           {'recorded_baseline', 'recorded_allowlist', 'recorded_inputs'} <= live.keys())


def checkout_snapshot(root, *, generated=True):
    files = files_in(root)
    cache = build.SourceCache(os.environ.get('GRAPH_IMPACT_CACHE'))

    def collect():
        graph = build.Graph(build.Evidence(root, files, cache=cache))
        return load_snapshot(root, graph=graph), build.generated_outputs(root, graph) if generated else {}

    if cache.directory is None:
        return collect()
    # Git's tree omits untracked Python in the legacy scans and checkout filters
    # can change tracked bytes. Hash the exact inventories and bytes each reader sees.
    extra = set(legacy_fanout.python_files(root))
    for name in (build.PIP_MODULES, 'tools/bazel/test_inputs.bzl', 'tools/ci/gate_durations.json'):
        if (root / name).is_file():
            extra.add(name)
    def frames():
        yield os.fsencode('\0'.join(files))
        for name in sorted(set(files) | extra):
            yield os.fsencode(name)
            yield (root / name).read_bytes()
    tree = length_framed_bytes_sha256(frames(), prefix=b'working-checkout')
    outputs = {str(Path(package) / 'BUILD.bazel') for package in ('', *build.PACKAGES)} | {build.CYCLE_FILE}
    if not generated:
        outputs.clear()
    return snapshot_record(root, cache, ['checkout', tree, generated], collect,
                           lambda item: isinstance(item, tuple) and len(item) == 2 and valid_snapshot(item[0])
                           and isinstance(item[1], dict) and item[1].keys() == outputs
                           and all(isinstance(value, str) for value in item[1].values()))


def main(argv=None, *, check_generated=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--base')
    parser.add_argument('--head', help='an optional historical head revision, otherwise the working tree')
    parser.add_argument('--write-baseline', action='store_true')
    parser.add_argument('--snapshots', type=Path, help='with --write, keep one graph here; alone, check both')
    parser.add_argument('--write', choices=['base', 'head'])
    parser.add_argument('--cache-tool-hash', action='store_true', help='print the hash of the tool source')
    args = parser.parse_args(argv)
    if args.cache_tool_hash:
        print(build.tool_hash(ROOT))
        return 0
    started = time.perf_counter()
    head_sha = args.head or 'HEAD'
    base_sha = base_revision(args.root, args.base, head=head_sha)
    # Main CI writes the head with --base HEAD to populate the cache for PRs.
    archived_head = args.head
    if (args.write == 'head' and args.base == 'HEAD' and not args.head and check_generated is None
            and os.environ.get('GRAPH_IMPACT_CACHE') and not git(args.root, 'status', '--porcelain', '--untracked-files=all')):
        archived_head = base_sha
    snapshots = {'base': lambda: snapshot_at(args.root, base_sha) if base_sha else None,
                 'head': lambda: snapshot_at(args.root, archived_head) if archived_head else checkout_snapshot(args.root, generated=False)[0]}
    if args.write:  # Two processes build the base and head graphs at the same time.
        if check_generated is not None:
            live, outputs = checkout_snapshot(args.root)
            try:
                check_generated(root=args.root, build_check=lambda: build.write_generated(args.root, check=True, outputs=outputs))
            except RuntimeError as error:
                sys.exit(str(error))
        else:
            live = snapshots[args.write]()
        (args.snapshots / f'{args.write}.pickle').write_bytes(pickle.dumps((base_sha, live)))
        return 0
    if args.snapshots:
        (base_of_base, before), (base_of_head, after) = (
            pickle.loads((args.snapshots / f'{name}.pickle').read_bytes()) for name in ('base', 'head'))
        if {base_of_base, base_of_head} != {base_sha}:
            raise SystemExit(f'graph snapshots are for base {base_of_base}/{base_of_head}, not {base_sha}')
    else:
        before, after = snapshots['base'](), snapshots['head']()
    if before is not None:
        before = align_base(before, rename_paths(args.root, base_sha, head_sha))
    changed = {test for test, digest in after['contents'].items()
               if before is None or before['contents'].get(test) != digest}
    try:
        code = check(before, after, args.root / BASELINE, args.root / ALLOWLIST,
                     changed_tests=changed, write_baseline=args.write_baseline)
    finally:
        print(f'graph impact {time.perf_counter() - started:.3f}s; '
              f'LOC-weighted U {after["loc_u_pct"]:.1f}%; '
              f'reach median/p90/max {after["reach_median"]}/{after["reach_p90"]}/{after["reach_max"]}')
    return code


if __name__ == '__main__':
    sys.exit(main())
