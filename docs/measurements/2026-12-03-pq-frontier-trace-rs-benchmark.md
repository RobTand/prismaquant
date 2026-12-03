# Route-trace Rust engine on dl380g10

Date: 2026-12-03. Issue: PQ #5662. Source: `rust/crates/pq-frontier-trace-rs`, `prismaquant/frontier_trace_rs.py`.
Measured source: commit `a6a7afc5e7e5d3e75101d4dada54e6c313c54bc9` (a clean `git clone` of it) against base `b63c2554fd5cb67259b37e829bdfacceb51610f3`.
Release binary SHA-256: `392751f66997a2c633ed6a163eb2a3a247b5ea8f218f4e2917cb787983d2e178`. Python 3.12.12, Rust 1.99.1.
Every number below came from a Flux job on dl380g10 (never on the host directly). Commits after the measured one change only documents and generated Bazel inputs.
An earlier version of this crate also carried a `bootstrap` op. It was removed: `measured_runtime_prices.bootstrap_sum`, the hot spot of
`prefill_frontier.point_dispersion`, belongs to `pq-measured-prices-rs` (#5646, PR #5671). Its numbers are not part of this document.
An earlier revision of this document (commit `b7f0030`) measured a bridge that hashed the binary once per process. The bridge now reads and hashes it on every call,
so every number here includes that cost.

## Result

| Path | Result | Verdict |
|---|---|---|
| `_compare_route_traces` (parse, identity, histogram, exact modules of one rank) | about 1.0× at 1 to 2 MB, 1.4× to 2.0× at 4 to 20 MB, 2.3× at 104 MB. Slower below 1 MB. | Engine on, from `MIN_TRACE_BYTES` = 3,000,000. The gain is modest. |
| `nondominated_flags`, `linear_grid`, other sweep helpers | Python takes 0.10 ms (n = 64), 1.95 ms (n = 1024), 45.6 ms (n = 16,384). | **Kept in Python.** An engine call costs 4.9 ms (13.8 KB trace) before it computes anything. |
| `bootstrap_sum` under `point_dispersion` | not in this crate | Owned by `pq-measured-prices-rs` (#5646). `point_dispersion` inherits it. |

The floor comes from the measured crossover: 0.95× at 1 MB, 1.02× at 2 MB, 1.54× at 4 MB. Below it the bridge returns `None` and Python answers.
The engine stays off unless `PQ_FRONTIER_TRACE_RS` and `PQ_FRONTIER_TRACE_RS_SHA256` are set.
The path walk, read and SHA-256 of the 539 KB binary take 1.70 ms per call (job `f64ouqsyFYb`, 200 calls, mean). That is the cost of checking the bytes on every call.

## Where the time went before (whole-call cProfile, Python only)

One rank's 20.4 MB trace (128 entries × 5000 module names) takes 1.522 s under cProfile:
`exact_served_modules` 0.928 s (0.647 s of its own), `parse_route_trace_document` 0.579 s (`_identity_fields` 0.425 s), `sorted` 0.309 s, `json.loads` 0.141 s.

## After (whole-call cProfile, engine set)

| Call | Python only | Engine set | Where the engine run spends it |
|---|---:|---:|---|
| trace chain, 20.4 MB | 1.522 s | 0.735 s | 0.538 s in `_exchange` (0.522 s waiting on the engine process); the rest is the per-call binary check and reading the reply |

## Wall-clock and CPU (paired, same process, engine off then on)

Each cell is mean wall ms / mean CPU ms of one call, after one warm-up call. "Engine" includes the binary check (path walk, read, SHA-256), the process start and the reply check.
CPU includes the engine child. Job `f64kihAbRuy`. The job asked for 2 cores and `nproc` inside it printed 1, so the parent and the engine ran on one core.

| Case | Python | Engine | Python wall / engine wall |
|---|---:|---:|---:|
| trace 13.8 KB | 0.75 / 0.75 | 4.87 / 5.03 | 0.15× |
| trace 152 KB | 3.79 / 3.78 | 6.98 / 7.04 | 0.54× |
| trace 500 KB | 13.36 / 13.35 | 15.16 / 14.98 | 0.88× |
| trace 996 KB | 25.79 / 25.75 | 27.18 / 27.35 | 0.95× |
| trace 2.0 MB | 57.66 / 57.52 | 56.45 / 56.56 | 1.02× |
| trace 4.0 MB | 126.34 / 126.29 | 82.00 / 81.81 | 1.54× |
| trace 20.4 MB | 999.22 / 998.65 | 693.37 / 676.18 | 1.44× |
| trace 104.2 MB | 7623.84 / 7583.73 | 3308.32 / 3303.04 | 2.30× |
| `nondominated_flags` n = 64 / 1024 / 16,384 (Python only) | 0.10 / 1.95 / 45.57 | not built | n/a |

The ratios varied between runs of the same code (see the runs below, and Netdata for the host's activity); this document does not attribute the variation to a cause. Two earlier runs of the same code (jobs `f64js7u2JXh` and `f64itLqFa1D`, the latter stopped by a bug in the benchmark script after its trace rows)
gave 1.07× and 1.16× at 2 MB and 1 MB, 1.98× to 2.33× at 4 MB, 1.84× to 2.05× at 20 MB and 2.28× to 2.87× at 104 MB.
The gain is bounded by work the engine cannot skip: the reply carries the whole served-module map (25 MB at 104 MB of input), and Python still reads and checks it.

## Peak resident memory

Measured in separate fresh processes (job `f64mKJKy6ZD`). The benchmark job's child column is not used: the fork before `exec` counts the parent.

| Trace | Engine process alone | Python chain alone |
|---|---:|---:|
| 0.5 MB | 21.0 MiB, 16 ms | 20.9 MiB, 21 ms |
| 20.4 MB | 112.9 MiB, 455 ms | 114.1 MiB, 1296 ms |
| 104.2 MB | 487.9 MiB, 3437 ms | 553.6 MiB, 8831 ms |

The Python column includes the interpreter and the generated document, so the engine is not smaller by the difference. Both hold the whole parsed document.

## Host telemetry

Netdata at `http://localhost:19999` answered inside the job. Each query uses absolute epoch seconds:
`/api/v1/data?chart=system.cpu&after=A&before=B&format=json`. The benchmark saved every full reply, with its SHA-256, under the job's `netdata/` directory.
The number is the mean of every column except `time` and `iowait`, over the returned one-second samples, as a percentage of the whole machine (80 threads).

| Window | `after` | `before` | Samples | Mean busy % | Reply SHA-256 |
|---|---:|---:|---:|---:|---|
| the 60 s before the benchmark | 1796267014 | 1796267074 | 61 | 81.41 | `0a6f0ba7194699c2f45d337c5adf9e960c888881c584b5b4f31b401a1083e385` |
| the benchmark | 1796267074 | 1796267146 | 73 | 81.18 | `8f93397ff032d320479777bac1ade6c463d72bc916bc419e2f209f2f2ca8b18b` |

Replies: `/mnt/shared/flux-jobs/pq-5662-bencht-3uHjEE/netdata/netdata-before.json` and `netdata-run.json`.
Netdata read 81.41% busy before the job and 81.18% during it. Across the three runs of this code, the ratio for one trace size varied by up to 25% between runs, and no cause was measured. Netdata has no per-job series, so this job's own share of the host's activity is not separable.
The ratios in the table are paired in one process, so a steady background load applies to both sides.

## Parity and failure behaviour

* `rust/crates/pq-frontier-trace-rs/differential.py`, job `f64oy5uaAX9` on the clean clone of `a6a7afc5e`: 6 seeds × 4000 cases under `python`, and 2 seeds × 3000 cases under `python -O`.
  Normal runs: 24,000 cases, 7,730 answered by the engine, **7,730 bit-identical** (header, grade, histogram, token counts, symbol/decoder/residency lists, module map, key order), 16,270 declined.
  The reference raised on 15,382 of the declined cases; on the other 888 it succeeded (duplicate keys, a shape with a trailing newline, an `Infinity` token and similar, outside the domain by design). Every decline reproduced the reference outcome exactly.
  The `python -O` runs: 6,000 cases, 1,876 answered, all bit-identical, 4,124 declined.
  **0 cases** where the reference raised and the engine answered. **0 in-domain cases** the engine left unanswered.
  The mutations include a 4,304-digit `N` and `K` (Python raises on its default 4300-digit limit; the engine declined every one) and a `1e400` and a `1e300` field (declined and answered).
* `tests/test_frontier_trace_rs.py`: 106 tests that need no engine and 4 that run the real engine (one answers a legacy trace; three check the digit limit on `M`, `N` and `K` against Python's own `ValueError`, with the limit at 4300 and at 0).
  They cover unset config; bad config (every empty, padded, relative, bare, `//`, `.`/`..`, short, upper-case and malformed-pin form) raising before the size floor or the payload is judged;
  a parent symlink, a leaf symlink, a FIFO, a directory, a missing file, a non-executable file and a wrong hash; that the bytes that run equal the bytes that were hashed;
  a same-size byte swap that a forged stat hides, refused; one sealed copy shared by eight threads; the descriptors closed when a seal or the parent-directory close is interrupted;
  `fstat` and read errors as engine errors; the `ctypes` fallback; that the active digit limit travels on the command line; exit 2 with and without output, a crash, a signal;
  and wrong, mistyped, duplicate-key, NaN, Infinity, `1e400`, lone-surrogate, invalid-UTF-8 and wrong-header replies.
* `cargo fmt --check`, `cargo build --release --locked`, `cargo clippy --all-targets -- -D warnings` (with `unwrap_used`, `expect_used`, `panic` and `indexing_slicing` denied) and `cargo test --locked` (6 wire tests, including a non-UTF-8 argument, the digit limit on `M`, `N` and `K`, and `1e400`):
  repeated on the final commit. The review fix was shown RED first: on `b7f0030` the new Rust tests failed 4 of 6 and the new Python tests 25 of 110.

## What this does not show

* The engine is a process per call. A call costs 4.9 ms even for a small trace; the floor exists for that reason.
* No end-to-end gate run is measured here. A real gate reads a few rank traces; the gain applies to the large ones only.
