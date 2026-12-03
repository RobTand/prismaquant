# pq-alloc-candidates-rs: parity and benchmark (PQ #5644)

As of: 2026-12-03. Code: `b2167f1e2` (branch `prismaquant-5644-pq-alloc-candidates-rs`,
base `origin/main` `b63c2554f`). Flux job `f63JNxF2zDV` on dl380g10, 4 cores,
12 GB. Receipts: `/mnt/shared/flux-jobs/pq-5644-verify-4/`. Payload:
`rust/crates/pq-alloc-candidates-rs/flux-verify.sh`. rustc 1.99.1. Binary
SHA-256 `c6b990fd9e6df4b03fa234aecdddea8abf734137d3fa0d40a9c49cf2bc43c6be`.

## Scope

The crate replaces one loop: the unbounded fused-group fold
`allocator_candidates._legacy_fused_frontier` (member cross product, stable
sort, strict-improvement Pareto scan or full sort, `_GROUP_FOLD_MAX_PAIRS`
guard). That fold runs only for a fused group whose members carry Tessera
rate-axis rungs. A stock menu never reaches it. The bounded-quality path
(`compose_tuples`) and the per-format aggregation loops stay in Python.

## Parity

| Check | Result |
|---|---|
| `cargo test` (6 tests, including 200,000 random float bit patterns through the request parser) | pass |
| `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` | pass |
| RED: `tests/test_alloc_candidates_rs.py` at `49757694c` (tests only) | 1 failed, 1 skipped |
| GREEN: same file at `b2167f1e2` with the binary | 2 passed |
| Random differential: 3000 cases, 1 to 4 members, both modes, 519 guard refusals | all `repr`-identical |
| The 49 test files that import `allocator_candidates`, Python fold | 970 passed, 1 skipped |
| The same files with `PQ_ALLOC_CANDIDATES_RS` set | 971 passed |
| Benchmark outputs: SHA-256 of `repr((frontier, sizes))`, Python against Rust | equal on all 3 workloads |
| `build_files.py --check`, `tools/ci/static_checks.sh` | pass; SCC max 85 → 85 |

The differential test found one defect before this run. serde_json's default
float parser was 1 ULP off on some inputs (Flux `f63BDKHuAs9`). The crate now
enables `float_roundtrip`. The crate's own test fails without the feature
(Flux `f63Bch8YMmq`).

## Benchmark

Workloads come from `bench.py`. They are synthetic Tessera rate axes at
1/256 bpp with 0.2 % cost noise. Each engine runs in its own process.
"Fold" columns time the `_legacy_fused_frontier` call (`perf_counter`; CPU is
`getrusage` self plus children). "Process" is `/usr/bin/time` for the whole
process, including menu generation and interpreter start. Peak RSS: the
Python process and, for Rust, the child binary.

| Workload | Members × rungs | Mode | Rows | Engine | Fold wall (s) | Fold CPU (s) | Process wall (s) | Peak RSS Python / child (MiB) |
|---|---|---|---|---|---|---|---|---|
| representative | 3 × 384 (q/k/v, 4096×4096 + 2 × 1024×4096) | Pareto | 2,299 | Python | 1.739 | 1.736 | 2.17 | 225 / – |
| | | | | Rust | 0.200 | 0.200 | 0.66 | 28 / 28 |
| large | 3 × 1024 (3 × 5120×5120) | Pareto | 3,070 | Python | 6.944 | 6.878 | 7.39 | 599 / – |
| | | | | Rust | 0.460 | 0.459 | 0.83 | 28 / 73 |
| preserve | 2 × 2048 (2 × 17408×5120) | sorted, all rows | 4,194,304 | Python | 10.502 | 10.375 | 25.07 | 1,175 / – |
| | | | | Rust | 5.391 | 5.476 | 15.69 | 1,212 / 210 |

Fold speedup: 8.7× (representative), 15.1× (large), 1.95× (preserve).
In the preserve workload the Python side must still build 4.2 million result
tuples. That work, not the fold, sets its time and memory.

A JSON reply made the preserve workload slower in Rust than in Python
(18.11 s against 11.98 s, Flux `f63BkuvTPKu`). The reply is now a JSON header
line followed by native-endian columns.
