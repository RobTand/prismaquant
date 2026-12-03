# pq-resource-report-rs: before and after

2026-12-02 · RobTand/prismaquant#5648 · Flux, host `sparky` (aarch64) · code SHA `25bdc7f3293be86c90f6c8bef14534c2d8d97568`

This records what the Rust engine in `rust/crates/pq-resource-report-rs` changes for
`full_engine_resource_report.consume_full_engine_resource_report`, and how its output
was checked against the Python reader. Docs-only commits come after the code SHA.

## What was measured

"Before" is the Python reader (`PQ_RESOURCE_REPORT_RS` unset). "After" is the public
`consume_full_engine_resource_report` with the engine set. Both go through the same
public function, so the "after" time includes the file read, the SHA-256 check, the
engine process start, the pipe copy and the verdict decode. Each size is its own pair of
processes, so peak RSS is that run's own. Five calls per process; the table gives the
median. `verdict_sha` is a hash of `repr(ReportVerdict)`. It was equal for both modes at
every size.

Ledgers are made by `bench/bench_resource_report.py.txt` from the closed-ledger fixture
plus N random allocations and C checkpoints that list their live storages. The
checkpoint loop is O(C x N) in both engines. A valid report of the real v3 fixtures is
82 KB; the 60-allocation row is the closest size.

| allocations x checkpoints | file | Python wall | Rust wall | speed-up | Python CPU | Rust CPU | Python peak RSS | Rust peak RSS |
|---|---|---|---|---|---|---|---|---|
| 60 x 3 | 0.06 MB | 1.67 ms | 2.03 ms | **0.82x (slower)** | 18.2 ms | 18.2 ms | 40.8 MB | 40.8 MB |
| 2,000 x 20 | 3.6 MB | 73.5 ms | 33.0 ms | 2.2x | 89.8 ms | 49.9 ms | 55.9 MB | 55.9 MB |
| 20,000 x 50 | 75.1 MB | 2.10 s | 0.613 s | 3.4x | 2.11 s | 0.661 s | 530 MB | 634 MB |
| 100,000 x 50 | 381.8 MB | 16.2 s (min 12.5 s) | 4.43 s (min 4.03 s) | 3.7x (3.1x on min) | 15.9 s | 4.72 s | 2,573 MB | 3,182 MB |

Notes, stated plainly:

* A small report is slower with the engine. The process start costs about 0.4 ms. The
  real fixtures are in this range. Set the variable for large ledgers only.
* The engine uses more memory at scale. It holds the parsed document and typed copies
  of every allocation (peak RSS is about 8x the file). Python holds one parsed tree.
* The 100,000 row of the Python run varied from 12.5 s to 16.2 s over five calls, so the
  median ratio is not stable. The minimum ratio is 3.1x.
* CPU is `ru_utime + ru_stime` of the process and its children, divided by the call count.
* Box load was read from `/proc/loadavg` only (1.55 at the start, 2.06 at the end). The
  Netdata series for `sparky` was not read.
* The CPU-and-power rule for GPU hot paths (principle 15) does not apply; no GPU ran.

## Where the time went

Python, `cProfile`, 20,000 x 50, two calls (job log below). Of 9.58 s with profiler
overhead, `_validate_report` is 6.27 s (`_checkpoint`/`_storage`: 5.58 s over 770,816
storage rows) and `strict_json_loads` is 2.16 s. The recomputation is the rest.

Rust, `perf record` on the engine alone with the same 75 MB report (before the last
engine change): 28% in SipHash set inserts (duplicate-key check on every object), 27% in the
allocator (`malloc`/`free`), 18% in the parser. The duplicate-key check now compares pairwise for
objects with 24 keys or fewer. Engine alone: 0.64 s to 0.54 s wall, same output bytes.

After the change, the Python side of the Rust path is `subprocess.communicate` (1.03 s of
1.42 s profiled, which is the engine run) and the SHA-256 check (0.09 s).

## Checks that the engine decides like Python

All on the pushed code SHA, in Flux, with `--locked`. Every job read its exit status and
its log.

| Check | Result | Job | Log directory |
|---|---|---|---|
| RED: the new tests on the test-only commit `75fbe65c` | collection error (`resource_report_rs` absent) | `f63LEzgPKhh` | `/mnt/shared/flux-jobs/pq5648-red-zaE9Gw` |
| `cargo build --release --locked`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` | clean, 5 tests passed | `f63PGFShBdZ` | `/mnt/shared/flux-jobs/pq5648-frust-2A6PcY` |
| GREEN: `tests/test_full_engine_resource_report_rs.py`, engine on | 32 passed | `f63PGFoT1aP` | `/mnt/shared/flux-jobs/pq5648-fparity-EVrYvD` |
| same file, engine off | 3 passed, 29 skipped | same | same |
| 23 existing report/runtime suites, engine on | 1,288 passed, 1 skipped | `f63PGFUBAuu` | `/mnt/shared/flux-jobs/pq5648-fsuites-KotW2F` |
| same suites, engine off | 1,288 passed, 1 skipped | same | same |
| `tools/ci/static_checks.sh` and `build_files.py --check` | exit 0 and exit 0 | `f63PGFuNxhm` | `/mnt/shared/flux-jobs/pq5648-static-EPNXez` |
| benchmark | table above | `f63QceZcQud` | `/mnt/shared/flux-jobs/pq5648-fbench-jmLIFl` |

The 23 suites are `tests/test_full_engine_resource_report*.py`, `test_runtime_*`,
`test_transient_charge_boundary.py`, `test_tolerant_tessera_readers.py`,
`test_native_receipt_table*.py`, `test_measured_runtime_prices.py` and the others that
name the consumer or `runtime_provenance`. One test
(`test_all_six_readers_admit_fields_through_the_one_helper`) spies on the Python reader,
so it runs with the engine off.

### Differential count

23,058 comparisons of the public `read` or `consume` with the engine against without it.
Each demanded an equal verdict or an equal refusal text. 0 differed.

* Rust decided 23,044. Python decided 14 (the engine answered `defer`).
* 5,403 ended in a verdict or a parsed report; 17,655 ended in a refusal.

| input | comparisons | Rust ok | Rust refusal | deferred |
|---|---|---|---|---|
| `supplied` v1 (producer fixture) | 2,379 | 242 | 2,136 | 1 |
| `stepped` v1 (producer fixture) | 2,383 | 246 | 2,136 | 1 |
| `closed` v1 | 2,372 | 290 | 2,082 | 0 |
| `closed_steps` v1 (steps + off-step row) | 2,383 | 291 | 2,091 | 1 |
| `closed_row` v1 | 2,371 | 289 | 2,081 | 1 |
| `startup` v1 (worker startup + KV close two domains) | 2,369 | 202 | 2,167 | 0 |
| `v2` | 2,378 | 301 | 2,077 | 0 |
| `startup_v2` | 2,377 | 300 | 2,077 | 0 |
| `rank0`, `rank1` v3 (real producer fixtures) | 633 + 632 | 458 + 509 | 175 + 123 | 0 |
| `views` v3 (complete steps and owner views) | 2,366 | 2,040 | 326 | 0 |
| 400 random consistent-ledger perturbations (v1 and v2) | 400 | 230 | 170 | 0 |
| exotic bytes (BOM, NaN, duplicate key, lone surrogate, 90-deep nesting, big integer, ...) | 15 | 2 | 3 | 10 |

The sweeps are seeded (`random.Random`) single-leaf edits at every depth, plus edits to
allocation sizes that pass the reader and reach the recomputation. The `views` fixture
is asserted to reach `_whole_off_step_peak`. The 10 deferred exotic inputs are the
inputs the engine is built to refuse to decide.

## What this does not prove

* The Bazel gate does not build the crate. The Rust path is proven in these Flux runs
  only. The gate runs the Python tests with the variable unset, so it exercises the
  bridge's fallback and the three tests that need no binary.
* The reader and the recomputation are the same decisions in two languages. A bug in
  both would pass. The shared fixtures are producer-emitted for `supplied`, `stepped`,
  `rank0` and `rank1`; the rest are synthetic.
* No GPU, serving, quality or capacity result changes.
