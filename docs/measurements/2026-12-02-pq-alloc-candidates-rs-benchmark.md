# pq-alloc-candidates-rs: parity and benchmark (PQ #5644)

As of: 2026-12-03. Code: `d03da0da7` (branch `prismaquant-5644-pq-alloc-candidates-rs`,
base `origin/main` `b63c2554f`). Flux job `f63nuNYYfQB` on dl380g10, 4 cores,
12 GB. Receipts: `/mnt/shared/flux-jobs/pq-5644-verify-7/`. Payload:
`rust/crates/pq-alloc-candidates-rs/flux-verify.sh`. rustc 1.99.1. Binary
SHA-256 `3777e420da26967549fa042f57d5ef209f50206c6e8ecd3fb8cf29ee075cc38f`.

## Scope

The crate replaces one loop: the unbounded fused-group fold
`allocator_candidates._legacy_fused_frontier` (member cross product, stable
sort, strict-improvement Pareto scan or full sort, `_GROUP_FOLD_MAX_PAIRS`
guard). That fold runs only for a fused group whose members carry producer
rate-axis rungs. A stock menu never reaches it. The bounded-quality path
(`compose_tuples`) and the per-format aggregation loops stay in Python.

The binary runs only with `PQ_ALLOC_CANDIDATES_RS` (absolute path) and
`PQ_ALLOC_CANDIDATES_RS_SHA256`. The bridge executes the verified bytes from a
sealed memfd. Inputs outside its domain (bytes outside `i64`, costs that are
not finite `float`s, non-ASCII formats, overflowing totals, empty menus) run
the Python fold.

## Parity

| Check | Result |
|---|---|
| `cargo test` (7 tests, including 200,000 random float bit patterns through the request parser and declined overflows) | pass |
| `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` | pass |
| RED: `tests/test_alloc_candidates_rs.py` at `645ea4f06` (new tests on the reviewed `8a378230c` code) | 28 failed, 3 passed, 1 skipped |
| GREEN: same file at `d03da0da7`, pin set | 32 passed |
| Random differential: 3000 cases, 1 to 4 members, both modes, 519 guard refusals, plus 4 `i64`/`f64` overflow cases | all `repr`-identical |
| The 49 test files that import `allocator_candidates`, plus the new test, `test_architecture_doc.py`, `test_docs_staleness.py` and `test_bazel_build_files.py`, pin unset | 1085 passed, 1 skipped |
| The same files, pin set | 1086 passed |
| Benchmark outputs: SHA-256 of `repr((frontier, sizes))`, Python against Rust | equal on all 3 workloads |
| `build_files.py --check`, `tools/ci/static_checks.sh` | pass; SCC max 85 → 85 |

Two defects were found and fixed on the way. serde_json's default float parser
was 1 ULP off on some inputs (Flux `f63BDKHuAs9`); the crate enables
`float_roundtrip`, and its test fails without it (Flux `f63Bch8YMmq`). Review
of `8a378230c` found unchecked replies, an unpinned binary, and divergence on
out-of-domain inputs; the RED row above reproduces those.

## Benchmark

Workloads come from `bench.py`. They are synthetic producer rate axes at
1/256 bpp with 0.2 % cost noise. Each engine runs in its own process.
"Fold" columns time the `_legacy_fused_frontier` call (`perf_counter`; CPU is
`getrusage` self plus children). "Process" is `/usr/bin/time` for the whole
process, including menu generation, interpreter start and the result digest.
Peak RSS: the Python process and, for Rust, the child binary.

| Workload | Members × rungs | Mode | Rows | Engine | Fold wall (s) | Fold CPU (s) | Process wall (s) | Peak RSS Python / child (MiB) |
|---|---|---|---|---|---|---|---|---|
| representative | 3 × 384 (q/k/v, 4096×4096 + 2 × 1024×4096) | Pareto | 2,299 | Python | 1.398 | 1.398 | 1.84 | 227 / – |
| | | | | Rust | 0.136 | 0.137 | 0.53 | 29 / 29 |
| large | 3 × 1024 (3 × 5120×5120) | Pareto | 3,070 | Python | 6.952 | 6.949 | 7.55 | 598 / – |
| | | | | Rust | 0.449 | 0.450 | 0.84 | 29 / 74 |
| preserve | 2 × 2048 (2 × 17408×5120) | sorted, all rows | 4,194,304 | Python | 8.853 | 8.848 | 22.19 | 1,176 / – |
| | | | | Rust | 5.198 | 5.322 | 15.10 | 1,294 / 210 |

Fold speedup: 10.3× (representative), 15.5× (large), 1.70× (preserve). The
same workloads at `b2167f1e2` (Flux `f63JNxF2zDV`) gave 8.7×, 15.1× and 1.95×;
the host load differs between runs (see Netdata below).

## Profile (cProfile around the fold call, preserve workload)

`bench.py ... preserve BINARY PROFILE` records the fold call alone. Top entries
by own time (`profile-preserve-{python,rust}.txt` in the receipts):

| Engine | Function | Own time (s) | Cumulative (s) |
|---|---|---|---|
| Python | `_legacy_fused_frontier` (cross product and tuple building) | 5.455 | 10.194 |
| Python | `sorted` (3 calls) | 3.810 | 4.738 |
| Python | sort-key `lambda` (4,198,400 calls) | 0.929 | 0.929 |
| Rust | `select.poll`: Python-side polling while it waits for the child binary's output (`selectors.select` cumulative 2.188 s) | 2.175 | 2.175 |
| Rust | `alloc_candidates_rs._decode_reply` (format-name columns and result tuples) | 1.945 | 2.899 |
| Rust | `memoryview.tolist` (4 calls) | 0.637 | 0.637 |
| Rust | `max` / `all` (pick and cost checks) | 0.317 | 0.324 |

With Rust the fold runs in the child while Python polls for its output: `select.poll` holds 2.175 s, and `selectors.select` 2.188 s cumulative. Most of
the remaining Python time builds the 4.2 million result tuples that the
`_legacy_fused_frontier` contract returns. A faster path would have to change
that contract, so it is out of scope here.

## Host telemetry (Netdata)

Query, run inside the job before and after the benchmarks:
`http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json`
(`netdata-{before,after}.{query,json}` in the receipts). dl380g10 has 80 CPUs.

| Window | Points | Mean total CPU | Max total CPU | Mean user / system / iowait |
|---|---|---|---|---|
| before (epoch 1796260173–1796260292) | 120 | 66.1 % | 83.1 % | 52.9 / 10.4 / 2.7 % |
| after (epoch 1796260221–1796260340) | 120 | 65.5 % | 83.1 % | 49.0 / 9.9 / 6.6 % |

The host carried other work at about two-thirds of its 80 CPUs during the
benchmarks, and each benchmark used one CPU. The wall-clock numbers come from a
shared, loaded host, which explains the spread between runs. This job had
only dl380g10's series; no second box took part.

## History

A JSON reply made the preserve workload slower in Rust than in Python
(18.11 s against 11.98 s, Flux `f63BkuvTPKu`). The reply is now a JSON header
line followed by native-endian columns.
