# pq-anchored-cost-rs: parity and benchmark (PQ #5647)

- **Date:** 2026-12-02
- **Base:** `origin/main` `b63c2554fd5cb67259b37e829bdfacceb51610f3`
- **Measured head:** `ce5b1f3c68f1e0e2af583782c3ec15d94ea0c2d2` (later commits change only this report, generated BUILD entries, the test location, and the leaf's digest helper; the library bytes are identical, SHA-256 `a66ab41f...`)
- **Host:** Flux job on `dl380g10`, 2 cores, x86_64, CPython 3.12.12, rustc 1.99.1, release build

## What moved

`rust/crates/pq-anchored-cost-rs` is a no-dependency `cdylib`. It holds two kernels of
`prismaquant/anchored_cost.py`:

| Kernel | Python reference | Rust |
|---|---|---|
| Centered log-shape fit | `anchored_shape.fit_centered_log_shape` + `rank_and_solve`, called by `_fit_currency` | `shape::fit` |
| Weight-MSE residual diagnostic (`dex`, RMS, max) | inline in `fit_segment_shape` | `shape::dex` |

The crate ports CPython `math.fsum` (Shewchuk partials, half-even rounding, overflow and
`-inf + inf` refusals) and calls the C library `log10`. It keeps the Python order of every operation
and uses no fused multiply-add. Receipts, hashing, plugin calls, validation, pricing, hull and
exposure report stay in Python. The Python bridge is `prismaquant/anchored_cost_rs.py`
(`ctypes`, stdlib only). Selection: `PQ_ANCHORED_COST_ENGINE` is `auto` (default; Rust only when
`PQ_ANCHORED_COST_RS_LIB` is set), `python`, or `rust` (refuses when the library is missing).
`PQ_ANCHORED_COST_RS_SHA256` must pin the library.

A Rust kernel never words an error. On any refusal it returns `None`. The caller then runs the
Python reference, which raises the native error. If the reference accepts that input, the call raises
`AnchoredCostError("anchored cost engines disagree ...")`.

**Not migrated, by measurement.** A first version also priced candidates in Rust
(`anchor * ratio`). In job `f63CChJJyd1` (1000-unit table) it was not faster: head Python 156.9 ms, head Rust
167.6 ms. Pricing is dominated by plugin, receipt and `PricedCell` work, so the array marshalling cost more than the
arithmetic it saved. It also needed a two-pass rewrite of `price_anchored_candidates`. It was removed, and
`price_anchored_candidates`, `lower_convex_hull` and `extrapolation_distance_report` are byte-identical to `origin/main`.

## Parity

Reference: the in-tree Python functions. All numbers compare IEEE bit patterns (`struct.pack("<d")`),
including signed zero. Refusal parity: Rust refuses exactly when the Python reference raises.

| Test (`tests/test_anchored_cost_rs.py`) | Cases | Bit-identical | Refused together |
|---|---|---|---|
| fit kernel vs `fit_centered_log_shape` | 100 000 | 48 670 | 51 330 |
| dex kernel vs the reference expression | 100 000 | 78 344 | 21 656 |

The inputs mix random panels, rank-deficient designs, single-rung units, duplicate observations,
feature scales from 1e-150 to 1e308, and values at 5e-324, 1e-300, 1e300, 1.8e308, 0, -0, -1, inf, nan.
Job `f63DdADhya7`. Default test size is 4 000 cases per kernel.

Whole-API pass, final head `c006e6a94630faab21fb6e49e0626044d9cc6101`, job `f63PFSzugb1`:
`tests/test_anchored_cost_rs.py`, `test_anchored_cost.py` (which holds the two engine-parameterized end-to-end tests),
`test_anchored_aura_admission.py` and `test_stock_anchored_cost.py` run once per engine.
`engine=python`: 58 passed. `engine=rust`: 58 passed, 0 skipped. The Rust pass proves the engine ran:
the tests assert the bridge call counters rise, and the benchmark records them (`fit: 302, dex: 151`
for 150 calls). The doc tests (`test_architecture_doc.py`, `test_docs_staleness.py`): 20 passed.

RED to GREEN: at test-only commit `32c8b5e4f49f58c682ce906d9acd702d5242c684` the new test file fails
(`ImportError: cannot import name 'anchored_cost_rs'`, job `f638qeE9Pn7`); at the head it passes.

Rust gate on `ce5b1f3` (job `f63DPNr5DcK`): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`
(denies `unwrap`, `expect`, `panic`, indexing), `cargo test --release`, `cargo build --release`: all pass. The FFI wraps
each entry in `catch_unwind` and refuses null pointers.
Library SHA-256 `a66ab41f98b12e9f676f788e6a3a61294c3bfb5232d36a17557d622e1eef08cb`.

Static gate (`tools/ci/static_checks.sh`, job `f63KpPRWjRZ`, base `b63c2554f`): test growth within 250
(161 net test lines), graph impact `SCC max 85 -> 85` (no new cycle; the leaf imports only `digests`),
`build_files.py --check` rc 0. `git merge-tree --write-tree origin/main HEAD` is clean.

## Benchmark

Harness: `rust/crates/pq-anchored-cost-rs/bench.py` (whole public calls, one process per run,
so peak RSS is per case), driven by `bench.sh`. Arms: base tree with Python, head tree with Python, head tree with Rust.
3 runs per arm and case. Every arm of a case returns the same `result_sha256`
(`baee881e39852f0a`, `44508c387e03deef`, `a62bd6b2c2b9c308`), so the three arms produced identical results.
The ladders are synthetic: no live multi-rung plugin is left (the CB lane is retired; the stock lane has one rung).
Job `f63DqpyU38B` (final head). Job `f63CChJJyd1` repeats it at `c113122` (identical fit code).

Median wall time per call in ms (min / median / max over the 3 runs of each run's median), then CPU ms per call
and peak RSS:

| Case | Arm | Wall ms (min / med / max) | CPU ms per call | Peak RSS MiB |
|---|---|---|---|---|
| `fit_segment_shape`, 8 units x 4 rungs, width 1 | base Python | 0.436 / 0.445 / 0.781 | 0.530 | 30.4 |
| | head Python | 0.456 / 0.468 / 0.667 | 0.546 | 30.3 |
| | **head Rust** | **0.265 / 0.272 / 0.286** | **0.299** | 30.4 |
| `fit_segment_shape`, 64 units x 16 rungs, width 2 | base Python | 13.557 / 14.566 / 17.327 | 16.808 | 30.4 |
| | head Python | 12.953 / 14.153 / 22.972 | 16.494 | 30.4 |
| | **head Rust** | **6.536 / 9.594 / 9.914** | **9.395** | 30.3 |
| `price_anchored_candidates`, 1000 units x 2 segments x 8 rungs | base Python | 167.091 / 178.374 / 264.256 | 186.159 | 46.0 |
| | head Python | 252.649 / 260.248 / 301.548 | 259.562 | 46.0 |
| | head Rust | 176.885 / 243.882 / 299.170 | 229.825 | 46.0 |

Repeat run (`f63CChJJyd1`), fit cases only: 8x4: 0.444 base, 0.465 head Python, 0.318 head Rust.
64x16: 12.371 base, 12.553 head Python, 5.636 head Rust.

Reading:

- **Fit: 1.6x faster on the small panel (0.445 to 0.272 ms), 1.5x to 2.2x on the large panel (14.6 to 9.6 ms here, 12.4 to 5.6 ms in the repeat)**, in wall and CPU. RSS is unchanged.
- **Pricing: no change by design.** The pricing code is identical on all three arms; the spread
  (167 to 260 ms) is host noise, not an effect. Do not read a pricing speedup or slowdown from that row.
- The noise is large: the same arm varies by up to 1.7x between runs. Only the fit speedup is
  consistent across both jobs. The Netdata series of the host was not read for these runs, so host
  load is not attributed.
- Head Python is not slower than base Python for the fit cases beyond noise (0.468 vs 0.445 ms, 14.2 vs 14.6 ms).

### Profile (principle 15)

`cProfile` of `fit_64x16w2`, 150 calls, job `f63EbTYv9LT`:

| | function calls | `fit_centered_log_shape` / `fit_shape` cumulative |
|---|---|---|
| Python engine | 13.3 M | 3.108 s (`anchored_shape.py:481`) |
| Rust engine | 3.5 M | 0.576 s (`anchored_cost_rs.py:66`, marshalling plus kernel) |

What is left in the Rust arm is the panel loop in `_fit_currency` (0.606 s own time),
the JSON encoding of receipt digests (`iterencode`, 0.281 s) and array marshalling. The panel loop is
unchanged Python validation; moving it needs a plugin-level contract and is outside this change.

## Reproduce

```bash
rust/crates/pq-anchored-cost-rs/flux.sh LABEL                       # fmt, clippy, test, release build
rust/crates/pq-anchored-cost-rs/flux.sh LABEL bash rust/crates/pq-anchored-cost-rs/parity.sh
rust/crates/pq-anchored-cost-rs/flux.sh LABEL bash rust/crates/pq-anchored-cost-rs/bench.sh BASE_SHA
```
