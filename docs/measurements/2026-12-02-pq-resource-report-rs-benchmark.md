# pq-resource-report-rs: before and after

2026-12-02/03 · RobTand/prismaquant#5648 · Flux, host `sparky` (aarch64) · code SHA `941bd797475adde0fb6dac8a9468ee3a791f04c4`

This records what the Rust engine in `rust/crates/pq-resource-report-rs` changes for
`full_engine_resource_report.consume_full_engine_resource_report`, and how its output
was checked against the Python reader. Docs-only commits come after the code SHA.

## What was measured

"Before" is the Python reader (`PQ_RESOURCE_REPORT_RS` unset). "After" is the public
`consume_full_engine_resource_report` with the engine set and pinned. Both go through the
same public function, so the "after" time includes the file read, the SHA-256 check of
the report, the engine process start, the pipe copy and the verdict decode. The engine
binary is hashed and sealed once per process, then reused. Each size is its own pair of
processes, so peak RSS is that run's own. Five calls per process; the table gives the
median. `verdict_sha` is a hash of `repr(ReportVerdict)`. It was equal for both modes at
every size.

Ledgers are made by `bench/bench_resource_report.py.txt` from the closed-ledger fixture
plus N random allocations and C checkpoints that list their live storages. The
checkpoint loop is O(C x N) in both engines. The real v3 fixtures are 82 KB; the
60-allocation row is the closest size.

| allocations x checkpoints | file | Python wall (min) | Rust wall (min) | speed-up | Python CPU | Rust CPU | Python peak RSS | Rust peak RSS |
|---|---|---|---|---|---|---|---|---|
| 60 x 3 | 0.06 MB | 1.79 ms (1.64) | 3.80 ms (1.73) | **0.47x on the median (slower)**, 0.95x on the minimum | 19.5 ms | 19.6 ms | 40.2 MB | 40.2 MB |
| 2,000 x 20 | 3.6 MB | 76.7 ms (72.1) | 33.8 ms (33.4) | 2.3x | 93.3 ms | 52.9 ms | 56.0 MB | 56.0 MB |
| 20,000 x 50 | 75.1 MB | 2.26 s (2.13) | 0.671 s (0.665) | 3.4x | 2.27 s | 0.724 s | 531 MB | 634 MB |
| 100,000 x 50 | 381.8 MB | 13.06 s (12.72) | 3.56 s (3.52) | 3.7x | 13.2 s | 3.77 s | 2,574 MB | 3,182 MB |

Notes, stated plainly:

* A small report is slower with the engine. The process start costs about 0.1 ms to
  2 ms, and five calls vary. The real fixtures are in this range. Set the variable for
  large ledgers only.
* The engine uses more memory at scale. It holds the parsed document and typed copies
  of every allocation (peak RSS is about 8x the file). Python holds one parsed tree.
* CPU is `ru_utime + ru_stime` of the process and its children, divided by the call count.
* The CPU-and-power rule for GPU hot paths (principle 15) does not apply; no GPU ran.

## Host telemetry (principle 15)

Query, run inside the benchmark job on `sparky` before and after the run (job log
`/mnt/shared/flux-jobs/pq5648-fbench-kOaStR/`, files `netdata-before.json`,
`netdata-after.json`): `curl -s "http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json"`.
Netdata answered (exit 0). Rows are percent of all cores, one per second.

* `sparky` before the run: `user` 0.1 to 5.6%, `system` 0.2 to 1.1% over the last 120 s;
  `/proc/loadavg` 1.62 1.95 1.66. The box was nearly idle.
* `sparky` after the run (the last 120 s are the 100,000-allocation measurement):
  `user` 2.5 to 4.9%, `system` 0.7 to 4.1%; `/proc/loadavg` 1.93 1.86 1.65. One busy
  process on a 20-core box, as expected for a single-thread run.
* `dl380g10` (this agent's host, not the benchmark host), same query after the run:
  `user` 64 to 73%, `system` 6 to 16%. It was busy with other work, and no measurement
  ran there.

## Where the time went

Python, `cProfile`, 20,000 x 50, two calls. Of 9.76 s with profiler overhead,
`_checkpoint`/`_storage` take 5.53 s over 770,816 storage rows and `raw_decode` 2.24 s.
The recomputation is the rest.

Rust path, same input: `subprocess.communicate` waits in `poll` for 1.10 s of 1.51 s
profiled over two calls. That wait is the engine run. The Python side is the report read
and its SHA-256 (about 0.1 s) and the reply decode.

Inside the final engine, `perf record -F 999` on the 75 MB report (job log
`/mnt/shared/flux-jobs/pq5648-fbench-kOaStR/`, `perf.data`; the engine alone took
0.53 s wall, 0.38 s user, 0.14 s system, 649 MB RSS):

| share | where |
|---|---|
| 22% | JSON parser (`P::value` 14.1%, `P::string` 7.8%) |
| 31% | allocator (`_int_free` 8.0, `malloc` 6.4, `malloc_consolidate` 6.3, `_int_malloc` 5.7, `cfree` 2.4, `unlink_chunk` 1.8) |
| 7% | SipHash sets and maps in the recomputation |
| 4% | `memcmp` |

The first profile of the engine (before the duplicate-key check was changed to compare
small objects pairwise) had 28% in SipHash set inserts. That change took the engine from
0.64 s to 0.54 s on the same input with the same output bytes.

## Checks that the engine decides like Python

All on the pushed code SHA, in Flux, with `--locked`. Every job read its exit status and
its log. The engine binary is `a18a81e0c35d0f440ca73e685fc736246107fc2886217718e6c916028696c991`.

| Check | Result | Job | Log directory |
|---|---|---|---|
| `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, `Cargo.lock` unchanged | all exit 0; 5 tests passed | `f63g616hPom` | `/mnt/shared/flux-jobs/pq5648-frust-pEhA69` |
| the two test files, engine on and pinned | 70 passed | `f63g6Q14JJj` | `/mnt/shared/flux-jobs/pq5648-fparity-ZCIf6N` |
| each differential test alone (`perturbed`, `surrogate`, `exotic_bytes`) | passed (1, 1, 15) | same | same |
| the two test files, variable unset | 39 passed, 31 skipped | same | same |
| 23 existing report/runtime suites plus the bridge tests, `test_docs_staleness`, `test_architecture_doc`, `test_bazel_build_files`, engine on | 1,412 passed, 1 skipped | `f63g6Pu8MBM` | `/mnt/shared/flux-jobs/pq5648-fsuites-2Lrg7G` |
| same, engine off | 1,412 passed, 1 skipped | same | same |
| `tools/ci/static_checks.sh` (`GATE_BASE=b63c2554`, `GATE_HEAD=941bd797`) and `build_files.py --check` | exit 0 and exit 0 | `f63jXvX4CVd` | `/mnt/shared/flux-jobs/pq5648-static-vTqhzK` |
| `git merge-tree --write-tree origin/main HEAD` | clean (exit 0) | | |
| benchmark, telemetry, perf | tables above | `f63kC3gd3Ew` | `/mnt/shared/flux-jobs/pq5648-fbench-kOaStR` |

The first six rows ran at `d43455770fe0cd1fcdb528a468c6aa6c5e3f62c6`; the only later
code change is the `BUILD.bazel` regeneration for the bridge's `digests` import
(`941bd797`), which static checks and the benchmark cover.

RED for the review round: the new tests against the source at `ffa458a1`
(`/mnt/shared/flux-jobs/pq5648-red2-tFJnDa`, job `f63jXwLVoWf`, old crate built from that
SHA): 42 failed, 15 passed. The old summary test alone, on `ffa458a1`
(`/mnt/shared/flux-jobs/pq5648-red0-NylCYz`, job `f63bgrk2CFH`): fails with empty counts.

The 23 suites are `tests/test_full_engine_resource_report*.py`, `test_runtime_*`,
`test_transient_charge_boundary.py`, `test_tolerant_tessera_readers.py`,
`test_native_receipt_table*.py`, `test_measured_runtime_prices.py` and the others that
name the consumer or `runtime_provenance`. One test
(`test_all_six_readers_admit_fields_through_the_one_helper`) spies on the Python reader,
so it runs with the engine off.

### Differential count

23,061 comparisons of the public `read` or `consume` with the engine against without it.
Each demanded an equal verdict or an equal refusal text. 0 differed. Each differential
test counts its own cases and does not read the counts of another test.

* Rust decided 23,046. Python decided 15 (the engine answered `defer`, or the input
  was one the bridge keeps for Python).
* 5,404 ended in a verdict or a parsed report; 17,657 ended in a refusal.

| input | comparisons | ok | refusal | Python decided |
|---|---|---|---|---|
| `supplied` v1 (producer fixture) | 2,379 | 242 | 2,137 | 1 |
| `stepped` v1 (producer fixture) | 2,383 | 246 | 2,137 | 1 |
| `closed` v1 | 2,372 | 290 | 2,082 | 0 |
| `closed_steps` v1 (steps + off-step row) | 2,383 | 291 | 2,092 | 1 |
| `closed_row` v1 | 2,371 | 289 | 2,082 | 1 |
| `startup` v1 (worker startup + KV close two domains) | 2,369 | 202 | 2,167 | 0 |
| `v2` | 2,378 | 301 | 2,077 | 0 |
| `startup_v2` | 2,377 | 300 | 2,077 | 0 |
| `rank0`, `rank1` v3 (real producer fixtures) | 633 + 632 | 458 + 509 | 175 + 123 | 0 |
| `views` v3 (complete steps and owner views) | 2,366 | 2,040 | 326 | 0 |
| 400 random consistent-ledger perturbations (v1 and v2) | 400 | 230 | 170 | 0 |
| exotic bytes (BOM, NaN, duplicate key, lone surrogate, 90-deep nesting, big integer, ...) | 15 | 5 | 10 | 10 |
| two invalid v2 admission-domain states, in member order | 2 | 0 | 2 | 0 |
| surrogate code units in `expected_run_identity` | 1 | 1 | 0 | 1 |

The sweeps are seeded (`random.Random`) single-leaf edits at every depth, plus edits to
allocation sizes that pass the reader and reach the recomputation. The `views` fixture
is asserted to reach `_whole_off_step_peak`.

## What this does not prove

* The Bazel gate does not build the crate. The Rust path is proven in these Flux runs
  only. The gate runs the Python tests with the variables unset, so it exercises the
  bridge's stub-engine tests (which need no binary, and run a shell script from the
  sealed memfd) and the fallback.
* The reader and the recomputation are the same decisions in two languages. A bug in
  both would pass. The shared fixtures are producer-emitted for `supplied`, `stepped`,
  `rank0` and `rank1`; the rest are synthetic.
* The bridge needs Linux (`memfd_create`, `/proc/self/fd`). On another system it raises
  when the variable is set.
* No GPU, serving, quality or capacity result changes.
