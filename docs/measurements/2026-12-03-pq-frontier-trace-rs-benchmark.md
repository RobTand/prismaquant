# Route-trace Rust engine on dl380g10

Date: 2026-12-03. Issue: PQ #5662. Source: `rust/crates/pq-frontier-trace-rs`, `prismaquant/frontier_trace_rs.py`.
Measured source: commit `629945b34556e7ff4b89a37ffe3af3274bfaf1e2` (a clean `git clone` of it) against base `b63c2554fd5cb67259b37e829bdfacceb51610f3`.
Release binary SHA-256: `7a28e88b5ac0fec6753a4821b506d11bdd41d5f8398b5af551ff817db1bab4cc`. Python 3.12.12, Rust 1.99.1.
Every number below came from a Flux job on dl380g10 (never on the host directly). The later commits on this branch change documents only.
An earlier version of this crate also carried a `bootstrap` op. It was removed: `measured_runtime_prices.bootstrap_sum`, the hot spot of
`prefill_frontier.point_dispersion`, belongs to `pq-measured-prices-rs` (#5646, PR #5671). Its numbers are not part of this document.

## Result

| Path | Result | Verdict |
|---|---|---|
| `_compare_route_traces` (parse, identity, histogram, exact modules of one rank) | 1.2× to 1.3× at 1 to 2 MB, 1.6× to 1.7× at 4 to 20 MB, 2.35× at 104 MB. Slower below 1 MB. | Engine on, from `MIN_TRACE_BYTES` = 1,500,000. The gain is modest. |
| `nondominated_flags`, `linear_grid`, other sweep helpers | Python takes 0.05 ms (n = 64), 0.99 ms (n = 1024), 27.7 ms (n = 16,384). | **Kept in Python.** An engine call costs 2.6 ms (13 KB trace, sealed copy already cached) to 6 ms before it computes anything. |
| `bootstrap_sum` under `point_dispersion` | not in this crate | Owned by `pq-measured-prices-rs` (#5646). `point_dispersion` inherits it. |

The floor comes from the measured crossover: 0.87× at 500 KB, 1.26× at 1 MB. Below it the bridge returns `None` and Python answers.
The engine stays off unless `PQ_FRONTIER_TRACE_RS` and `PQ_FRONTIER_TRACE_RS_SHA256` are set.

## Where the time went before (whole-call cProfile, Python only)

One rank's 20.4 MB trace (128 entries × 5000 module names) takes 1.242 s under cProfile:
`exact_served_modules` 0.863 s (0.612 s of its own), `parse_route_trace_document` 0.365 s (`_identity_fields` 0.256 s), `sorted` 0.267 s, `json.loads` 0.105 s.

## After (whole-call cProfile, engine set)

| Call | Python only | Engine set | Where the engine run spends it |
|---|---:|---:|---|
| trace chain, 20.4 MB | 1.242 s | 0.640 s | 0.498 s in `_exchange` (0.486 s waiting on the engine process); the rest is reading and checking the reply |

## Wall-clock and CPU (paired, same process, engine off then on)

Each cell is mean wall ms / mean CPU ms of one call, after one warm-up call (which also fills the sealed-copy cache). "Engine" includes the process start and the reply check.
CPU includes the engine child. Job `f64KkVJBjdH`. The job asked for 2 cores and `nproc` inside it printed 1, so the parent and the engine ran on one core.

| Case | Python | Engine | Python wall / engine wall |
|---|---:|---:|---:|
| trace 13.8 KB | 0.67 / 0.67 | 2.64 / 2.33 | 0.25× |
| trace 152 KB | 4.33 / 4.31 | 5.33 / 5.43 | 0.81× |
| trace 500 KB | 11.74 / 11.75 | 13.44 / 12.95 | 0.87× |
| trace 996 KB | 28.86 / 28.85 | 22.94 / 22.99 | 1.26× |
| trace 2.0 MB | 67.23 / 66.32 | 55.83 / 55.06 | 1.20× |
| trace 4.0 MB | 150.48 / 150.39 | 87.25 / 84.68 | 1.72× |
| trace 20.4 MB | 969.56 / 963.05 | 599.35 / 594.30 | 1.62× |
| trace 104.2 MB | 6840.57 / 6812.36 | 2904.81 / 2900.93 | 2.35× |
| `nondominated_flags` n = 64 / 1024 / 16,384 (Python only) | 0.05 / 0.99 / 27.65 | not built | n/a |

The host was loaded (see Netdata), so read each ratio as noise around its value: an earlier run of the same crate gave 1.31× at 2 MB, 1.8× at 20 MB and 2.27× at 104 MB.
The gain is bounded by work the engine cannot skip: the reply carries the whole served-module map (25 MB at 104 MB of input), and Python still reads and checks it.

## Peak resident memory

Measured in separate fresh processes (job `f64LFKs3VQj`). The benchmark job's child column is not used: the fork before `exec` counts the parent.

| Trace | Engine process alone | Python chain alone |
|---|---:|---:|
| 0.5 MB | 21.0 MiB, 13 ms | 21.0 MiB, 20 ms |
| 20.4 MB | 112.3 MiB, 570 ms | 114.1 MiB, 1258 ms |
| 104.2 MB | 489.2 MiB, 2519 ms | 552.8 MiB, 7452 ms |

The Python column includes the interpreter and the generated document, so the engine is not smaller by the difference. Both hold the whole parsed document.

## Host telemetry

Netdata at `http://localhost:19999` answered inside the job. Query: `/api/v1/data?chart=system.cpu&after=-N&format=json`; the number is the mean of every column except `time` and `iowait`, over N one-second samples, as a percentage of the whole machine (80 threads).

| Window | N | Mean busy % |
|---|---:|---:|
| 60 s before the benchmark started | 60 | 64.32 |
| the benchmark (69 s, which ends at the query) | 69 | 69.85 |

The machine was about 65% busy before the job started, with other agents' jobs. Netdata has no per-job series, so this job's own share is not separable. The ratios in the table are paired in one process, so a steady background load applies to both sides.

## Parity and failure behaviour

* `rust/crates/pq-frontier-trace-rs/differential.py`, job `f64LVd4ooEw` on the clean clone of `629945b34`: 6 seeds × 4000 cases under `python`, and 2 seeds × 3000 cases under `python -O`.
  Normal runs: 24,000 cases, 7,616 answered by the engine, **7,616 bit-identical** (header, grade, histogram, token counts, symbol/decoder/residency lists, module map, key order), 16,384 declined.
  The reference raised on 15,586 of the declined cases; on the other 798 it succeeded (duplicate keys, a shape with a trailing newline, an `Infinity` token and similar, outside the domain by design). Every decline reproduced the reference outcome exactly.
  The `python -O` runs: 6,000 cases, 1,914 answered, all bit-identical, 4,086 declined.
  **0 cases** where the reference raised and the engine answered. **0 in-domain cases** the engine left unanswered.
  Cases cover legacy and exact traces, one to four token counts, one to four contracts, `dense` and `moe`, non-ASCII and escaped names, and truncated, duplicate-key, re-typed and BOM-prefixed documents.
* `tests/test_frontier_trace_rs.py`: 83 tests that need no engine and one that runs the real engine. They cover unset config; bad config (every empty, padded, relative, bare, `//`, `.`/`..`, short, upper-case and malformed-pin form) raising before the size floor or the payload is judged;
  a parent symlink, a leaf symlink, a FIFO, a directory, a missing file, a non-executable file and a wrong hash; that the bytes that run equal the bytes that were hashed and that a changed file is refused;
  one sealed copy shared by eight threads; the descriptor closed when a seal is interrupted; the `ctypes` fallback; exit 2 with and without output, a crash, a signal; and 31 wrong, mistyped, duplicate-key, NaN, Infinity, lone-surrogate and invalid-UTF-8 replies.
* `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets -- -D warnings` (with `unwrap_used`, `expect_used`, `panic` and `indexing_slicing` denied) and `cargo test --locked` (3 wire tests): job `f64Kfb7FQVV` on the clean clone of `629945b34`, repeated on the final commit.

## What this does not show

* The engine is a process per call. A call costs 2.6 to 6 ms even for a small trace; the floor exists for that reason.
* No end-to-end gate run is measured here. A real gate reads a few rank traces; the gain applies to the large ones only.
