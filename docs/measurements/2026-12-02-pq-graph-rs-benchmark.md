# PrismaQuant Rust Bazel generator

The comparison uses PrismaQuant `611b937ee9794b9016f27ef3eeb5a2f7fc0fb24d`
on dl380g10. The crate pins Ruff to `ce5f7b6127a5d684e96fd0f8e387f73c41c7a1b0`.
The runs used CPython 3.14.4 and Rust 1.99.1.

## Run the comparison

Fetch the pinned Cargo dependencies with `cargo fetch --locked --manifest-path
rust/crates/pq-graph-rs/Cargo.toml`. Submit
[`verify.sh`](../../rust/crates/pq-graph-rs/verify.sh) in an x86_64 Flux job.
Pass the repository path, base SHA, empty receipt directory, and pushed head
SHA. Set `RAYON_NUM_THREADS` to the requested core count. Put `uv` on `PATH`.
The script checks out both SHAs, builds and tests the crate from the head,
compares the command outputs at both SHAs and on fixtures, and runs the head
static checks. Every parity comparison uses the same hashed release binary.
It records both Git SHAs, the timings, the output hashes, and the gate exit
status in the receipt directory.

The original ten-core benchmark cleared `GRAPH_IMPACT_CACHE`. Cold and warm
are the first and second executions of each command. Those runs used a new
process each time and left the kernel page cache intact. The review suite
shares a job-local Python source cache across scans. GNU `time` records wall
time, user and system CPU time, and peak resident memory.

Use the release binary from the repository root with `--check` to check the
generated files. Use `--graph-json PATH` to write the graph. Set
`PQ_GRAPH_RS_BIN` to the release binary's absolute path when you run
`tools/bazel/generate.sh`. This command still regenerates the requirements
before it calls the selected generator.

The scanner uses Linux `openat2` to keep file access inside the checkout and
refuse symbolic links. Unexpected file inspection errors stop the inventory.
The scanner rejects Python sources larger than 16 MiB and bounds syntax
nesting before and after parsing. It stages changed outputs and backups
before replacement. Each Rust replacement is atomic. The Rust and Python
generators take the same exclusive checkout lock while they publish. After
a partial Rust publish, the generator leaves the live files in place and
reports the retained backup paths. This preserves edits from writers that
do not take the lock.

## Results

The paired run used ten physical cores on one NUMA node. Python ran on one
thread. Rust used up to ten Rayon threads in the same CPU allocation. These
measurements preceded the directory lookup change described below.

| Command | Engine | Pass | Wall (s) | User CPU (s) | System CPU (s) | Peak RSS (KiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `--check` | Python | Cold | 84.51 | 83.19 | 0.61 | 379,636 |
| `--check` | Rust | Cold | 1.78 | 5.53 | 0.18 | 106,500 |
| `--check` | Python | Warm | 85.03 | 83.84 | 0.59 | 383,016 |
| `--check` | Rust | Warm | 1.93 | 6.15 | 0.24 | 100,348 |
| `--graph-json` | Python | Cold | 82.88 | 81.72 | 0.47 | 194,792 |
| `--graph-json` | Rust | Cold | 2.05 | 6.21 | 0.25 | 118,364 |
| `--graph-json` | Python | Warm | 78.37 | 77.51 | 0.39 | 194,460 |
| `--graph-json` | Rust | Warm | 1.68 | 5.49 | 0.21 | 119,280 |

The cold check was 47.5 times faster. Its peak RSS decreased from 371 MiB
to 104 MiB. The warm check was 44.1 times faster.

### Historical two-core timings

An earlier Rust binary ran on two cores. The first Python check took 88.72 s
and populated `GRAPH_IMPACT_CACHE`. The table gives the next Python check
and graph run with that cache.

| Command | Engine | Wall (s) | User CPU (s) | System CPU (s) | Peak RSS (KiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `--check` | Python with cache | 15.25 | 14.73 | 0.45 | 372,756 |
| `--check` | Rust | 3.97 | 5.94 | 0.18 | 81,500 |
| `--graph-json` | Python with cache | 10.75 | 10.42 | 0.23 | 174,224 |
| `--graph-json` | Rust | 3.47 | 5.14 | 0.17 | 96,956 |

Job `f61zkCNuyod` repeated the cold and warm Rust commands on two cores
with the pre-review binary. It also compared the output bytes with Python.

| Command | Pass | Wall (s) | User CPU (s) | System CPU (s) | Peak RSS (KiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `--check` | Cold | 3.61 | 5.25 | 0.21 | 80,836 |
| `--check` | Warm | 2.95 | 4.71 | 0.17 | 81,080 |
| `--graph-json` | Cold | 3.39 | 5.04 | 0.17 | 96,032 |
| `--graph-json` | Warm | 3.32 | 5.32 | 0.17 | 97,284 |

## Output parity

The graph contains 2,532 modules, 1,333 tests, and 12 import cycles.
Both engines produced the same bytes for every output below.

| Output | SHA-256 |
| --- | --- |
| `BUILD.bazel` | `34affd644d6caeb7268af74afe660c9180da248a51bbc2511be4a3be6249d779` |
| `tests/BUILD.bazel` | `5ac892602602e3722c55007cf3aa62fbba23eb04f84fc25237901216e64cc9dc` |
| `tools/ci/cycle_members.json` | `edc8f12f3624543eabb914613cd9f31b106bfd22c0ae1d01bc08e01cf32d7aca` |
| `--graph-json` | `fe04c18145196982af8e00680fa9ec552e56098d0dfa533df8d83ab82b27d577` |
| `--uncertain` | `955e95e1ccd3728c7969fec90bca2e715b371c2264e0b0a823da41362216392c` |

The scanner uses CPython 3.14.4's builtin and standard-library name lists.
In PrismaQuant's graph rules, `runpy.run_module` contributes launch evidence
and enables test-only name resolution. Rust scans the source files on each run.

Both checks exited 0 on the committed files. Both exited 1 with matching
stdout and stderr after a BUILD file changed and another went missing. A
separate inventory case added `extra/BUILD.bazel` and got matching exit
status and diagnostics.

## Profile

The Python `cProfile` run recorded 241.91 s in `source_facts` out of 271.69 s
total. Path reference analysis took 90.27 s. AST compilation took 12.67 s.
These numbers include profiler overhead.

The first four-core Rust phase profile measured 1.13 s for source scanning
and 0.83 s for repository resolution. Git inventory, test input construction,
and output rendering took 0.03 s, 0.16 s, and 0.11 s, respectively.

Rust now looks up plain `directory/**` patterns in the Git directory index.
The four-core comparison ran three passes before and after this change.
The median check moved from 2.79 s to 2.28 s. The optimized graph and
uncertainty list matched the Python bytes. In the second phase profile,
repository resolution took 0.69 s.

## Receipts

The Flux jobs below ran on dl380g10. Each receipt has its status, resource
assignment, event log, stdout, and stderr.

| Run | Flux job | Result |
| --- | --- | --- |
| Initial Python baseline | `f61h25hnzy5` | Python check and graph passed |
| `acceptance` | `f61nFTg4wnF` | Rust tests, Clippy, parity, and timings passed |
| `warm-cache` | `f61oXaBkcCX` | Warm-cache measurements and graph comparison passed |
| `staged-check` | `f61oh2DX89d` | Both checks passed with the new files in the Git index |
| `quick` | `f61nj8xsHr7` | Rust tests, Clippy, and Tessera scan passed |
| `pytest-with-deps` | `f61qzjk26c7` | 182 generator and graph-impact tests passed |
| `edge-fixture` | `f61rvFGieXh` | Graph, uncertainty, and generated-file parity passed |
| `canonical-emit` | `f61tr6v1pn3` | Regenerated files matched the committed SHA-256 values |
| `profile-python` | `f61nj8zMH8T` | CPython function profile and Netdata |
| `profile-rust` | `f61oEHDeUeB` | Rust phase profile and Netdata |
| `prefix-probe-4` | `f61uz6LPhV9` | Directory lookup benchmark and graph parity passed |
| `profile-rust-final` | `f61w6qxJMbd` | Rust phase profile after directory lookup change |
| `final-native-2` | `f61zkCNuyod` | Pre-review Rust tests, Clippy, output parity, and two-core timings passed |
| `cargo-workspaces` | `f628DCJuyxT` | Both crates resolved in separate Cargo workspaces |

Receipt directory `/mnt/shared/flux-migration/ci-speed/pq-graph-rs.I1r0Ks`.
The initial Python baseline is in the adjacent `pq-graph-baseline.d0dLgu`
directory. The acceptance run compared output after removing the cycle
manifest, which changes the available inputs. The verification script now
preserves the manifest during the BUILD emission comparison.

The same directory retains the development receipts. Jobs
`f61hsdu6eWs` and `f61mEDbTVYT` built the dependencies and inspected the
first generated outputs. Jobs `f61jnHp1bzX`, `f61keE9CXaw`, and
`f61mYX85Fio` recorded compiler or Clippy errors that the final code fixes.
Job `f61kvzBReA3` found the cycle importer label difference. Job
`f61qGNXUTBV` lacked the repository's pinned PyYAML dependency. The
retest with PyYAML passed. Jobs `f61tr6s3rDM`, `f61vtAfQZ8K`, and
`f61xsM7YL3h` were replaced with smaller Flux requests before they ran.
The supplemental ten-core timing job `f6254WWSvum` was cancelled in the queue.

The adversarial review regression run `f62Dynvknsq` reproduced nine failures.
The deep-cycle run `f62EneWWJns` reproduced a stack overflow. The corrected
scanner passed both release tests and the saved base parity comparison in
`f62GmfxnSWs`. The exact-head suite keeps its independent receipts under
`/mnt/shared/flux-migration/ci-speed/pq-graph-review.VWLSz0/exact-head`.

The next review run `f62RfStLgrb` reproduced all six reported failures.
The corrected unit tests passed in `f62S3r8dHqq`. The full re-review suite
keeps its exact-head receipt under
`/mnt/shared/flux-migration/ci-speed/pq-graph-recheck.zXMGn6/exact-head`.

The next review suite ran under
`/mnt/shared/flux-jobs/pq-5610-rereview-L26PRzWb`. The `red` job
`f62iSXe7wH9` reproduced six failures. Job `f62kmdCU95H` passed five of
those six tests. Its `exact-head/cargo-test.log` shows the missing path
reference from a debug f-string format specifier.

BuildBuddy job `f623Q6rohrf` exited 1 during interpreter setup. The default
runner Python lacked `Path.is_relative_to`.
[First BuildBuddy invocation](https://app.buildbuddy.io/invocation/1e601c0c-54c0-4584-b38c-f9127ed25102)

BuildBuddy relay `f62bZWxWzq5` passed both checks on
`efe328f395a3910cef1852e83b05d8cbcaaee469`. The generator check verified and
used the pinned Python 3.14.0. Bazel ran the generator test without its
result cache.
[Generator check](https://app.buildbuddy.io/invocation/82c3df19-fc90-453e-ad5f-c56ef2194d89)
and [Bazel test](https://app.buildbuddy.io/invocation/9b42a4b6-709e-4820-8de6-968ac9822115).

For the follow-up that corrects the format specifier, see `exact-head-green`
and `buildbuddy-green` in the review suite directory. Each records its
commit in `head.sha`. The BuildBuddy `check.exit` and `test.exit` files record
the results. The corresponding `.stdout` files give the invocation links.

The template-string and output-lock follow-up uses
`/mnt/shared/flux-jobs/pq-5610-final-aTFWZLwx` for its Flux and BuildBuddy receipts.

## Tessera reuse

The Rust scanner parsed the Tessera checkout at
`8dce970d167cd466586346980eac689a55e749bf` without syntax failures.
This used the PrismaQuant graph rules. To produce Tessera output, add these
Tessera rules at the repository and output boundaries.

- Include unignored files outside the Git index. Use the four packages
  `src/tessera`, `tools`, `tests`, and `experiments`. Drop `src/` from
  import names and use suffix aliases for the other packages.
- Apply the evidence rules in Tessera's `tools/bazel/evidence.py`. These
  include deferred imports, literal `run_module` names, caller file lists,
  `find_spec`, shell script dependencies, and C/CUDA dependencies from the
  serving runtime contract.
- Apply Tessera's graph policy and render the `bytes` and `torch` test
  lanes. Reject cycles in the full repository graph. Use lane-specific
  durations, quarantine, and node budgets, a 40-second shard threshold, and
  Tessera's `ts_py_library` and `ts_py_test` macros.
- Generate `tools/bazel/lanes.bzl` from the two lane requirements files.
  Generate the flaky-test and runtime-contract filegroups from their JSON
  inputs.
