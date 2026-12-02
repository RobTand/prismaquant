# Dependency graph impact

`tools/ci/graph_impact_pq.py` runs in its own required
hosted job, in parallel with the gate shards. It checks the graph
at the merge base against the PR head, without using run history. `GATE_BASE`
is the event's base commit. Ordinary PRs compare from its merge base with the
head; authenticated Mergify batch drafts compare from that actual base commit.
`GATE_GRAPH_BASE_MODE` distinguishes those cases; a full canary is still a PR.
Local runs use `git merge-base origin/main HEAD`. Before diffing, Git's `-M`
rename records align base paths for unambiguous same-basename moves, including
moves with content edits. A basename change remains a deletion and addition.

Set `GRAPH_IMPACT_CACHE` to share per-file results between Graph impact and the Bazel generator.
Each entry uses the relative file path, file bytes, and a hash of the graph tool and its repository imports.
To use the cache, enable `PYTHONSAFEPATH` before you start Python.

The check reports the expected fraction of tests selected by a uniformly
chosen source-file change, U, and a LOC-weighted U. It also reports source
fanout, the largest SCC and its members, and median/p90/maximum test reach.
A new or changed test uses the maximum base reach in its package. An edited
test can retain its own base reach; a new package uses the recorded global
budget. New edges that expand existing-source fanout among existing tests,
or deepen existing-test reach, fail. Conftest source imports remain forbidden.
The shared core supports `test_to_test: strict|reach`. Strict mode refuses every
new test-to-test edge; PQ uses it since November 16, 2026 ([the CI gate guide](ci_gate.md)).
Every SCC is checked for growth or mergers, even when an unrelated larger cycle
hides the size change. The SCC maximum can only shrink.
U and LOC-weighted U are reported trends and never fail a PR. Baseline writes
keep their minimum. The diagnostic attributes structural growth to added edges.

The global fallback budget is the ceiling of the initial p90 source reach. Existing
tests above that budget are listed with reasons in
`tests/fixtures/graph_impact_allowlist.json`. Those exceptions and their
reasons can only be removed. The graph check itself has a reasoned exception
because it inventories the whole graph. New tests do not inherit exceptions.

## Shared core

`tools/ci/graph_impact.py` is the stdlib-only core shared byte-identically by
PrismaQuant, Tessera and TrustLadder. Its inputs are opaque test
IDs mapped to sets of source files, directed edges, optional source line
counts, and the exact adapter metadata `test_packages`,
`base_package_max_reach`, and `edge_diff`. The typed diff contains `added` and
`removed`, each split into `rule_to_rule` and `rule_to_source` pairs. No Python naming convention or git operation lives in
this file. `measure` produces JSON-safe metrics; `compare` applies policy;
`check` reads caller-supplied baseline and allowlist paths and prints the
summary on both pass and failure. Adapters supply changed test IDs when a
body changes without changing reach. LOC keys declare the complete source
universe, including unreached files. Without LOC, non-test edge nodes and
reached files form the source universe, with unit weights.

The vendoring test checks `tools/ci/graph_impact.sha256`. Update the recorded
hash only when updating the shared core in all four repositories.
The duplication inventory permits this exact file's independent helper names;
its structural and primitive-digest checks still apply. Adjacent adapters use
PQ owners and remain subject to all duplication checks.

## Bazel source

The preferred entry point is `python -m tools.ci.graph_impact_bazel`. Reuse
base and head `bazel-diff generate-hashes --includeTargetType --depEdgesFile`
outputs. Pass test labels from
`tests(//...) except attr(tags, "manual", tests(//...))`.

Released bazel-diff v42 and v70.0.2 omit source-file edges from `deps.json`, even though
its hashes include `SourceFile` labels. This was verified on a real Bazel
workspace in BuildBuddy, rather than inferred from synthetic JSON. Supply
one fallback query per revision:

```sh
bazel query 'deps(tests(//...))' --output=streamed_jsonproto > query.json
```

`read_query` keeps `ruleInput` edges and source-file records and removes
manual-tagged tests from the population. Querying only source-file records
would discard the edges needed to associate sources with individual tests.
Use `--query` and `--base-query` alongside the corresponding deps/hash/test
manifests. Provide `--loc` and `--base-loc` JSON maps for measured LOC weights;
otherwise the Bazel source reports unit-weighted U.

On a failure, the adapter invokes
`bazel-diff explain -sh base.json -fh head.json -d deps.json --target LABEL --format mermaid`.
Version v70.0.2 prints its Mermaid output in the diagnostic, verified on a
real source change in a tiny BuildBuddy workspace. The adapter supplements a
temporary copy of the raw dependency export with query edges for blame,
preserving the gate's selection graph. The released v42 CLI does not
implement `explain`; the adapter reports that error explicitly.

## Python bridge and baseline maintenance

Until generated BUILD files are available, run:

```sh
python -m tools.ci.graph_impact_pq
python -m tools.ci.graph_impact_pq --write-baseline
```

`graph_impact_pq` uses the generator's `Evidence` and `Graph` APIs, with the
same roots, data leaves and launched programs as the detangle planner's
`detangle_repo.adapt`. It keeps package roots, conftest rules, test population
and git materialization outside the shared core. Its bitsets project that
existing graph onto source files; they do not invent narrower import rules.
The bridge prints the shortest path through conftests to the farthest hub.

The head's live `scc_max` must not exceed the live merge base or batch base value. The
baseline does not record `scc_max`: a recorded figure went stale with each cycle cut (#4147).
A person reads the cycle size in the check's output on each gate ("SCC max X → Y").
The baseline's `analyzer_sha256` must match `build_files.py`. A PR that changes the baseline,
`build_files.py` or a graph_impact module also records `test_to_test_count` no higher than
its base, measured by its analyzer.
Explicit baseline writes record gains and refuse structural losses. New-edge checks compare the aligned
base graph with the head graph, without stored edge lists. New source files
inherit a package when their existing-test consumers fit a peer's base consumers.
The separate allowlist holds reasoned exceptions.

Duplication gains need no fixture edit. The fixture is the absolute ceiling.
The adapter also compares live base and head inventories with the current scanner.
New pairs, same-name groups or members, and primitive digest sites fail.
`tools/duplication_inventory.py --write-baseline` can record gains but is optional.

The full check belongs in Bazel's runner-VM lane because attribution requires
a git checkout and history. Without a base, or without the baseline at the same
path in the base, it checks the absolute limits and reach budgets, and fails.
The shrink-only exceptions preserve existing broad tests in that lane.

## Remote gate execution

The cutover sends amd64 Bazel actions to `selfhosted-amd64` and arm64 actions
to BuildBuddy's hosted arm64 executors, with no fallback. Remote Bazel runners
keep their existing four-CPU cloud placement. Hosted pytest exception lanes stay
on GitHub-hosted runners.

PR gates submit up to six amd64 shards at a time. Post-merge records and
development runs submit one shard at a time. Each amd64 shard sets `--jobs` to
36 divided by its batch size, rounded down, with a maximum of 16: 6 for a
six-shard PR gate and 16 for a record shard. Each arm64
shard uses `--jobs=16`. The shard request cap remains 55 minutes and the controller's
per-shard await deadline remains 58 minutes. Mergify's `checks_timeout` and merge
conditions stay unchanged.

`tools/ci/gate_durations.json` records the sum of executor seconds across test
shards from amd64 post-merge records. The generator splits tests above 60 seconds
into up to eight shards. Run `python tools/ci/record_durations.py LOG...` to update the file times.
Fallback assigns the longest tests first to the shard with the lowest total time.
It uses the median for untimed tests and distributes build-only targets by count.
Without matching file times, fallback distributes all targets by count.

Mergify's `max_parallel_checks: 1` and per-PR workflow concurrency
bound gate overlap. There is no shared GitHub job concurrency group, because
GitHub cancels an older pending job when a newer one queues, causing Mergify
to see a failed check and dequeue it. For Bazel, lock or workflow changes, one
batch-draft fallback controller with six shards can submit six Remote
Bazel runs per repo. Extra runs queue on the self-hosted executors
rather than fail; this appears as longer shards, not errors. This exception does
not permit concurrent agent or development runs.

Both modes use deterministic target-pattern partitions, verify their union
against the queried population exactly once, and fail closed on any missing
or DISCONNECTED shard. A PR or queue shard stops at its first failed test
(`--notest_keep_going`); the first shard that does not pass ends the gate red, and the
controller cancels its admitted siblings. A record keeps going and lists every failure.
When a same-repository PR or Mergify draft closes, `cancel-closed-gate.yml` cancels its matching
active Merge gate runs. The Merge gate cleanup step cancels their BuildBuddy shards.
A shard whose Bazel run ends with any exit code other than 0, 1 (build failed) or 3 (tests
failed) before its selected tests have results, and with no test that ran and failed, has no
verdict (exit 75). It names no failed test.
No shard is retried to obtain a pass.

TL3 keeps BuildBuddy priority if a fallback batch arrives while its queue is backed up; this cutover adds no scheduler.

### Selection

For a PR or queue gate, the direct path uses the head query when the diff only adds or modifies
files and the index has no tracked symlink. The only BUILD, REPO, or WORKSPACE files that qualify
are the generated `BUILD.bazel` and `tests/BUILD.bazel`. The head query supplies these rules for
each changed file:

- the rules that list the file: its library, and the libraries and tests that read it as data,
  also through filegroups;
- the rules that import those rules directly (one step). A `py_test`'s own deps on product
  rules are programs that it starts or names, not imports, so they are not a step;
- the test-side rules above them (libraries under `tests/`, conftests, test helpers) up to each
  `py_test`;
- the tests named `test_<stem>` or `test_<stem>_*` after a modified module.

A module in an import-cycle target (one `py_library` for each strongly connected component) is a
step for every other member, so one step from the target reaches the importers of all members. For a
cycle member the plan reads `tools/ci/cycle_members.json` instead: the member's direct importers, and
their direct importers, by module. It selects the test-side rules among them and above them, and also
the rules that read the member as data and the tests named after it. `tools/bazel/build_files.py`
writes the table and `--check` holds it current. A member keeps the one step from its whole target
when the table gives a reason: a package `__init__.py`, a module that the generator lists as uncertain
(an import or a launch that it cannot follow), or a module that runs a call statement, or a call
whose name holds `register`, when it is imported (outside function bodies and the `__main__` block).
A pull request that changes an import between cycle members must regenerate the table with
`tools/bazel/generate.sh`; `build_files.py --check` names the stale file and that command. The gate summary prints the rule of each changed member and the test
count. The manifest field `shadow_v1` holds the selection with only the member's own importers.

The plan reads the diff first. For the direct path it queries `//...:all-targets union buildfiles(//...)`, which
loads the main repository only; the bazel-diff path also queries `deps(//...)`, whose external repositories
(the pip wheels) only the bazel-diff hashes need. On a cold runner that is 22 s against 146 s (#4228).

The plan takes the whole reverse closure of a file instead when no test names or imports it (one
step without filegroups reaches no test), or when it is a test-side file (`tests/`, a
`conftest.py`). The hosted lanes, and the whole-repository reader in `CLOSURE_TESTS` whose
tree comes through a product module that its `py_test` names or starts, keep the whole
closure. The direct path keeps the generated BUILD files in the change set and selects their
readers, including the test that runs `build_files.py --check`. The plan uses bazel-diff for a
deletion, a tracked symlink, or a change to any other BUILD, REPO, or WORKSPACE file. A fallback
file selects the full suite. `DIRECT = False` in `tools/ci/bazel_selection.py` selects the whole
closure for every file.

The gate does not select a test that reaches the change only through two or more imports, or
only through a program that the test starts as a subprocess. The post-merge record runs every
test and finds it. The plan writes the tests of the whole closure into the manifest field
`closure`. After each red record, the shadow check lists each failed test that a covered gate's
closure held and its selection did not.

TL3b's own check runs the direct importers and the tests that name the changed path. The gate
also runs the one-step data edges, the whole-repository readers, the closure of test-side files
and of files that no test imports, and the hosted lanes.

The generator names the data of a target that reads every top-level test file (its own modules
excepted) with one filegroup, `//tests:test_files` (`glob(["test_*.py"])`). It orders the targets of
each BUILD file by the SHA-256 of their names. A new test then adds only its own two blocks, at an
unrelated place, so two pull requests that each add a test merge without a conflict (#4092).

### Find the merge that broke a record

A user timer on dl380g10 (`record-backstop.timer`, owned by the Fleet lead) starts the full record with
`workflow_dispatch` 3 minutes after each slot: 00:17, 06:17, 12:17 and 18:17 UTC. It starts one only when main moved since
the last finished record, green or red; it runs no test on the host. GitHub's own schedule came hours late or not at
all, so the repository has none (#3874). If a slot has no record 30 minutes later, the CI-speed watch reports it; a lead
then starts one with `gh workflow run ci.yml -R RobTand/prismaquant --ref main`. One red record can cover several
merges. Bisect only the targets that failed, not the whole suite:

1. Read the failed targets and their architecture from the red record's `failed test <label> on <arch>`
   annotations.
2. List the merges that the record covers:
   `git log --first-parent --merges --format='%H %s' <last green record head>..<red record head>`.
3. Bisect over that list. At each merge head, run only the failed targets with `bbrun.py`, the
   BuildBuddy client that holds the API key, in an admitted Flux job:
   `bazel test --config=remote --config=ci --noremote_accept_cached --nocache_test_results <targets>`.
   For arm64, use `--config=remote-arm64`. N merges take about log2(N) runs.
4. The first merge where a target fails is the cause. Tell the owner of that merge.
   If the target passes when you run it at the red record head, the failure is flaky, not a merge.
   Report it to the owner of the test. Do not rerun the record to get a green result.


Upload scanning runs in-process under Python 3.14 with stdlib `compression.zstd`.
The vendored scanner remains unchanged. The upload boundary refuses every
`not scanned` diagnostic, including scanner exit zero, and refuses a missing
Python 3.14 runtime or zstd decoder. Remote requests enter through the runner's
Python 3.12, then provision managed Python 3.14.0 with uv 0.9.5 before fetching a
manifest or running a shard. Bootstrap children receive an allowlisted environment
without credentials. The parent replaces its own interpreter before scanning.
Only valid UTF-8 JSON receipts are uploaded.
Raw execution logs, BEP, archives and other diagnostics stay private on the
runner. Renaming a binary artifact to `.json` does not make it eligible.

The test population retains Python 3.12. Scanner unit tests isolate runtime
admission; CLI tests isolate interpreter bootstrap. Each trusted upload step
runs tests/bazel_scan_runtime.py explicitly with Python 3.14 to prove native
zstd decoding and JSON publication. No runtime-dependent test is skipped.
Build-only partitions invoke bazel build and publish a successful shard record
on build success. Post-merge still rejects zero test executions across an
entire architecture, while a library-only partition may execute zero tests.
