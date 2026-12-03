# Prefill bootstrap and route-trace Rust engine on dl380g10

Date: 2026-12-03. Issue: PQ #5662. Source: `rust/crates/pq-frontier-trace-rs`, `prismaquant/frontier_trace_rs.py`.
Measured source: commit `7914637b51c87bdf8ae935b33f682a70847c09b7` (a clean `git clone` of it) against base `b63c2554fd5cb67259b37e829bdfacceb51610f3`.
Release binary SHA-256: `4ea03b602bf84de5c9a7303e897b1b21ae920c168ede351cf5bccb7223399132`. Python 3.12.12, Rust 1.99.1.
Every number below came from a Flux job on dl380g10 (never on the host directly). The later commits on this branch change documents only.

## Result

| Path | Result | Verdict |
|---|---|---|
| `bootstrap` (`measured_runtime_prices.bootstrap_sum`, float samples) | 4.2× to 7.5× faster whole-call above 1M units of work (draws × samples); slower below 20k. | Engine on, from `MIN_BOOTSTRAP_WORK` = 50,000 (1.74× at the floor). |
| `trace` (parse, identity, histogram, exact modules of one rank) | 1.3× to 2.3× faster whole-call above 2 MB; slower below 1 MB. | Engine on, from `MIN_TRACE_BYTES` = 1,500,000. The gain is modest. |
| `nondominated_flags`, `linear_grid`, other sweep helpers | Python takes 0.07 ms (n = 64), 1.25 ms (n = 1024), 27.9 ms (n = 16,384). | **Kept in Python.** Any engine call costs 4.4 to 6.2 ms before it computes anything. |

The floors come from the measured crossover, not from a rule: the bootstrap crosses at 0.84× (20k) and 1.74× (50k), the trace at 1.06× (1 MB) and 1.31× (2 MB).
Below a floor the bridge returns `None` and Python answers. The engine stays off unless `PQ_FRONTIER_TRACE_RS` and `PQ_FRONTIER_TRACE_RS_SHA256` are set.

## Where the time went before (whole-call cProfile, Python only)

The prefill-frontier dispersion calls `bootstrap_sum` once per point. For 200 rows × 10 samples × 10,000 draws (20 M samples drawn) one call takes 18.3 s under cProfile:
`random.choices` 12.7 s cumulative (2.0 M calls, 8.0 s of its own time), `statistics.median` 2.9 s, `random()` 2.3 s, the generator in `bootstrap_sum` 2.0 s.
It is interpreter overhead per row per draw, and the 20 M `random()` calls are the smallest term. For the route trace, 20.4 MB (128 entries × 5000 module names) takes 0.91 s:
`exact_served_modules` 0.53 s, `parse_route_trace_document` 0.37 s (`_identity_fields` 0.25 s), `json.loads` 0.11 s.

## After (whole-call cProfile, engine set)

| Call | Python only | Engine set | Where the engine run spends it |
|---|---:|---:|---|
| `bootstrap_sum` 200×10×10,000 | 18.325 s | 0.806 s | 0.800 s inside `subprocess.run` (the engine process); 0 s anywhere else |
| trace chain, 20.4 MB | 0.911 s | 0.412 s | 0.335 s in `_exchange` (engine process), the rest is reading the reply |

## Wall-clock and CPU (paired, same process, engine off then on)

Each cell is mean wall ms / mean CPU ms of one call, after one warm-up call. "Engine" includes the pin hash, the sealed copy, the process start and the reply check.
CPU includes the engine child. Job `f63xNNXBPCT`. The job asked for 2 cores and `nproc` inside it printed 1, so the parent and the engine ran on one core.

| Case | Python | Engine | Python wall / engine wall |
|---|---:|---:|---:|
| bootstrap 5 rows × 5 × 200 draws (work 5,000) | 1.7 / 1.7 | 4.9 / 4.4 | 0.36× |
| bootstrap 10 × 10 × 200 (20,000) | 4.9 / 4.9 | 5.8 / 5.2 | 0.84× |
| bootstrap 20 × 10 × 250 (50,000) | 10.9 / 10.7 | 6.2 / 6.2 | 1.74× |
| bootstrap 20 × 10 × 1000 (200,000) | 48.5 / 48.5 | 15.5 / 14.2 | 3.13× |
| bootstrap 50 × 10 × 2000 (1 M) | 360.6 / 358.2 | 48.2 / 47.2 | 7.48× |
| bootstrap 50 × 10 × 10,000 (5 M) | 1401.2 / 1394.5 | 216.2 / 216.4 | 6.48× |
| bootstrap 200 × 10 × 10,000 (20 M) | 5163.1 / 5154.3 | 814.3 / 803.1 | 6.34× |
| bootstrap 400 × 20 × 10,000 (80 M) | 15559.7 / 15505.9 | 3720.2 / 3696.6 | 4.18× |
| trace 13.8 KB | 0.5 / 0.5 | 4.5 / 4.4 | 0.11× |
| trace 152 KB | 5.2 / 5.1 | 6.4 / 6.5 | 0.81× |
| trace 500 KB | 12.5 / 12.3 | 13.0 / 13.1 | 0.96× |
| trace 996 KB | 28.3 / 28.3 | 26.8 / 24.7 | 1.06× |
| trace 2.0 MB | 67.8 / 67.8 | 51.7 / 51.8 | 1.31× |
| trace 4.0 MB | 109.4 / 109.4 | 75.6 / 75.4 | 1.45× |
| trace 20.4 MB | 705.5 / 705.4 | 391.1 / 391.4 | 1.80× |
| trace 104.2 MB | 5852.4 / 5841.6 | 2578.4 / 2576.3 | 2.27× |
| `nondominated_flags` n = 64 / 1024 / 16,384 (Python only) | 0.073 / 1.250 / 27.884 | not built | n/a |

The host was loaded (see Netdata), so read each ratio as noise around its value. An earlier run of the same binary (job `f63pSKd5SRm`) gave 0.48× at 5,000 units, 4.6× to 6.8× on the four largest bootstrap rows and 1.7× to 2.1× on the three largest traces.
The large-bootstrap gain is not larger because the engine still spends 40 to 46 ns per drawn sample on the twister, the selection median and the compensated sum.
The trace gain is bounded by work that the engine cannot skip: the reply carries the whole served-module map (25 MB at 104 MB of input), and Python still reads and checks it.

## Peak resident memory

Measured in separate fresh processes (job `f63z6jFPdou`). The benchmark job's child column is not used: the fork before `exec` counts the 555 MB parent.

| Trace | Engine process alone | Python chain alone |
|---|---:|---:|
| 0.5 MB | 20.2 MiB, 8 ms | 21.5 MiB, 20 ms |
| 20.4 MB | 112.8 MiB, 447 ms | 113.8 MiB, 937 ms |
| 104.2 MB | 487.9 MiB, 2619 ms | 553.9 MiB, 6475 ms |

The Python column includes the interpreter and the generated document, so the engine is not smaller by the difference. Both hold the whole parsed document.

## Host telemetry

Netdata at `http://localhost:19999` answered inside the job. Query: `/api/v1/data?chart=system.cpu&after=-N&format=json`; the number is the mean of every column except `time` and `iowait`, over N one-second samples, as a percentage of the whole machine (80 threads).

| Window | N | Mean busy % |
|---|---:|---:|
| 60 s before the benchmark started | 60 | 71.63 |
| the benchmark (203 s, which ends at the query) | 203 | 68.03 |

The machine was about 70% busy before the job started, with other agents' jobs. Netdata has no per-job series, so this job's own share is not separable. The ratios in the table are paired in one process, so a steady background load applies to both sides.

## Parity and failure behaviour

* `rust/crates/pq-frontier-trace-rs/differential.py`, 6 seeds × 4000 cases (24,000 cases; job `f641e77zQBy`):
  bootstrap 11,989 cases, 10,776 answered by the engine, **10,776 bit-identical** (float hex of every percentile, key order of the result dict), 1,213 declined (non-float samples, NaN or infinity, empty rows, NaN draw totals; Python succeeds on 851 of them, the engine's domain is narrower by design, and each decline reproduced the Python result);
  trace 12,011 cases, 3,818 answered, **3,818 bit-identical** (header, grade, histogram, token counts, symbol/decoder/residency lists, module map, key order), 8,193 declined. The reference raised on 7,792 of them; on the other 401 it succeeded (duplicate keys, a shape with a trailing newline, an `Infinity` token and similar, outside the domain by design). Every decline reproduced the reference outcome exactly.
  **0 cases** where the reference raised and the engine answered. **0 in-domain cases** the engine left unanswered (every case built inside the domain, and every case where the reference succeeded after a mutation that stays in the domain).
  Seeds and cases cover 0, 1, 237, 2**31, 2**32 − 1, 2**32, 2**32 + 1, 2**63 and 2**64 − 1, `-0.0`, subnormals, 1.8e308 (overflowing sums), zero rows, one-sample rows, non-ASCII and escaped names, and truncated, duplicated-key and re-typed documents.
* `tests/test_frontier_trace_rs.py`: 57 tests that need no engine (unset config, bad config before the input is judged, symlink, FIFO, directory, missing, wrong hash, bytes that run equal bytes that were hashed, exit 2 with and without output, crash, signal, short, unordered and mistyped replies, out-of-domain input never reaching the engine, floors) and one that compares the real engine bit for bit when it is configured.
  Jobs `f63wkPv4ChV` (engine unset: 562 passed, 1 skipped, the real-engine test) and `f63wkuHVyVh` (engine set, floors off: 563 passed, 0 skipped) ran these test files:
  `test_frontier_trace_rs`, `test_prefill_frontier*` (5), `test_tessera_route_trace_gate*` (4), `test_tessera_serving_code_identity`, `test_shape_runtime_prices`, `test_allocator_measured_runtime_cli`, `test_pact_frontier_intervals`, `test_release_receipts`, `test_bazel_build_files`, `test_architecture_doc`, `test_docs_staleness` and `test_measured_runtime*`.
  With the engine set, the existing dispersion and route-trace tests ran their large-enough inputs through it.
* `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets -- -D warnings` (with `unwrap_used`, `expect_used`, `panic` and `indexing_slicing` denied) and `cargo test --locked` (5 wire tests): job `f63wexbNxKh`.

## What this does not show

* The engine is a process per call. A caller that makes many small calls pays 4.4 to 6.2 ms each; the floors exist for that reason.
* The bootstrap result is exact only for Python 3.12 (the compensated `sum`). The bridge refuses to call the engine on any older interpreter.
* No end-to-end prefill-frontier run is measured here. The 400 × 20 × 10,000 row is the largest realistic dispersion call; a frontier of N points calls it up to N times (the token-keyed cache removes repeats).
