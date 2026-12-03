# pq-resource-report-rs: before and after

2026-12-02/03 · RobTand/prismaquant#5648 · Flux, host `sparklina` · code SHA `d970c7a518adc8cd5874cdc3d6d8bc97b4f2eda3`

This records what the Rust engine in `rust/crates/pq-resource-report-rs` changes for
`full_engine_resource_report.consume_full_engine_resource_report`, and how its output
was checked against the Python reader. The benchmark, Netdata and perf runs are at the code SHA
above. Later commits only add checks of the engine's replies in the bridge (escaped lone
surrogates), tests and this text; they do not change the engine or the request path.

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
| 60 x 3 | 0.06 MB | 2.05 ms (1.46) | 2.27 ms (1.81) | **0.90x on the median, 0.81x on the minimum (slower)** | 20.2 ms | 20.4 ms | 38.0 MB | 38.0 MB |
| 2,000 x 20 | 3.6 MB | 87.2 ms (81.4) | 39.9 ms (38.5) | 2.2x | 105.9 ms | 58.9 ms | 53.9 MB | 53.9 MB |
| 20,000 x 50 | 75.1 MB | 2.79 s (2.63) | 0.752 s (0.729) | 3.7x | 2.79 s | 0.820 s | 529 MB | 634 MB |
| 100,000 x 50 | 381.8 MB | 14.57 s (13.56) | 3.57 s (3.56) | 4.1x | 14.9 s | 3.79 s | 2,571 MB | 3,182 MB |

Notes, stated plainly:

* A small report is slower with the engine. The process start costs about 0.2 ms to
  0.35 ms, and five calls vary. The real fixtures are in this range. Set the variable for
  large ledgers only.
* The engine uses more memory at scale. It holds the parsed document and typed copies
  of every allocation (peak RSS is about 8x the file). Python holds one parsed tree.
* CPU is `ru_utime + ru_stime` of the process and its children, divided by the call count.
* The CPU-and-power rule for GPU hot paths (principle 15) does not apply; no GPU ran.

## Host telemetry (principle 15)

The benchmark job read Netdata on its own host, `sparklina`, before and after the run,
with `curl -s --max-time 15 -o <file> "http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json"`
(exit 0 both times). The complete responses are saved in the job log directory
`/mnt/shared/flux-jobs/pq5648-fbench-wRPKC4/`. Every number below was computed from those
files. Values are percent of all cores, one row per second, 120 rows each.

| file | bytes | window (Unix time) | `user` | `system` | `iowait` | `/proc/loadavg` |
|---|---|---|---|---|---|---|
| `netdata-before.json` | 8,492 | 1796260862 to 1796260981 | 0.854 to 12.29 | 0.452 to 2.159 | 0.050 to 1.256 | 1.23 1.34 1.27 |
| `netdata-after.json` | 8,418 | 1796260995 to 1796261114 | 3.663 to 19.09 | 0.301 to 3.869 | 0.050 to 4.479 | 1.88 1.50 1.33 |

The box was not idle before the run (`user` up to 12.3%), so other work shared it. Each
window is the 120 s before its query. The "before" window ends at 1796260981 and the
"after" window runs from 1796260995 to 1796261114, so the 13 s between them are not
sampled. The "after" window covers only the last 120 s of the run, not the whole
benchmark: the run started before 1796260995, so its first part is in no sample. No
other host was measured. The benchmark ran only on `sparklina`, so there is no
second-box series.

## Where the time went

Python, `cProfile`, 20,000 x 50, two calls. Of 11.25 s with profiler overhead,
`_checkpoint`/`_storage` take 5.96 s over 770,816 storage rows and `raw_decode` 2.89 s.
The recomputation is the rest.

Rust path, same input: `subprocess.communicate` waits in `poll` for 1.28 s of 1.77 s
profiled over two calls. That wait is the engine run. The Python side is the report read
and its SHA-256 (0.10 s) and the reply decode.

Inside the final engine, `perf record -F 999` on the 75 MB report (job log
`/mnt/shared/flux-jobs/pq5648-fbench-wRPKC4/`, `perf.data`; the engine alone took
0.57 s wall, 0.38 s user, 0.18 s system, 649 MB RSS):

| share | where |
|---|---|
| 18% | JSON parser (`P::value` 10.6%, `P::string` 7.1%) |
| 29% | allocator (`malloc_consolidate` 5.9, `_int_malloc` 5.7, `_int_free` 5.6, `malloc` 5.0, `cfree` 3.8, `unlink_chunk` 2.8) |
| 16% | SipHash sets and maps in the recomputation |
| 4.5% | `memcmp` |
| 5.4% | kernel |

The first profile of the engine (before the duplicate-key check was changed to compare
small objects pairwise) had 28% in SipHash set inserts. That change took the engine from
0.64 s to 0.54 s on the same input with the same output bytes.

## Checks that the engine decides like Python

All on the pushed code SHA, in Flux, with `--locked`. Every job read its exit status and
its log. The engine binary is `a18a81e0c35d0f440ca73e685fc736246107fc2886217718e6c916028696c991`.

| Check | Result | Job | Log directory |
|---|---|---|---|
| `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, `Cargo.lock` unchanged | all exit 0; 5 tests passed | `f64AmU1xvoh` | `/mnt/shared/flux-jobs/pq5648-frust-ZWTRqg` |
| the two test files, engine on and pinned | 86 passed | `f64AmuQ8de7` | `/mnt/shared/flux-jobs/pq5648-fparity-64tmuy` |
| each differential test alone (`perturbed`, `surrogate`, `exotic_bytes`) | passed (1, 1, 15) | same | same |
| the two test files, both variables unset | 55 passed, 31 skipped | same | same |
| 23 existing report/runtime suites plus the bridge tests, `test_docs_staleness`, `test_architecture_doc`, `test_bazel_build_files`, engine on | 1,428 passed, 1 skipped | `f64AmuT6cCo` | `/mnt/shared/flux-jobs/pq5648-fsuites-YVgBpO` |
| same, engine off | 1,428 passed, 1 skipped | same | same |
| `tools/ci/static_checks.sh` (`GATE_BASE=6c0016a9`, `GATE_HEAD=7c4808ac`) and `build_files.py --check` | exit 0 and exit 0 | `f64AmunNSsH` | `/mnt/shared/flux-jobs/pq5648-static-inN2AK` |
| `git merge-tree --write-tree origin/main HEAD` | clean (exit 0) | | |
| benchmark, telemetry, perf (at `d970c7a5`) | tables above | `f63xTQxyiMd` | `/mnt/shared/flux-jobs/pq5648-fbench-wRPKC4` |

The rows above ran at code SHA `7c4808ac1ea6b82e15201fe34aeecefa8243576f`, except the
benchmark. The engine binary did not change between the benchmark SHA and `7c4808ac`.

RED, round 1 review: the new tests against the source at `ffa458a1`
(`/mnt/shared/flux-jobs/pq5648-red2-tFJnDa`, job `f63jXwLVoWf`, old crate built from that
SHA): 42 failed, 15 passed. The old summary test alone, on `ffa458a1`
(`/mnt/shared/flux-jobs/pq5648-red0-NylCYz`, job `f63bgrk2CFH`): fails with empty counts.

RED, round 2 review: the new bridge tests (pin without path, descriptor leak on a failed
write or seal, the seal race, UTF-16, UTF-32 and invalid UTF-8 replies) against the
unchanged source of `206f05f9` (test commit `c3603610`,
`/mnt/shared/flux-jobs/pq5648-red3-WcnwEW`, job `f63urjeHKhR`): 10 failed, 39 passed.

RED, round 3 review: escaped lone surrogates in replies, against the unchanged source of
`a6f8501e` (test commit `4fb633d2`, `/mnt/shared/flux-jobs/pq5648-red4-HZ4VRk`, job
`f64Ab79n1Mq`): 3 failed, 52 passed. The event-ordered seal-race test and the
`BaseException` cleanup test pass on that source, which has the fixes. Run against the
source of `206f05f9`, before the fixes, they fail (4 cleanup cases and the race test,
`/mnt/shared/flux-jobs/pq5648-red5-WhXwI1`, job `f64CGfMxzEs`), so they test the faults.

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
