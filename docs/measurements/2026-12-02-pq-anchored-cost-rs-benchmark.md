# pq-anchored-cost-rs: parity and benchmark (PQ #5647)

- **Date:** 2026-12-02
- **Base:** `origin/main` `b63c2554fd5cb67259b37e829bdfacceb51610f3`
- **Measured code head:** `32ad8ee70db847f517101ea5f53d9089b66d503e` (later commits change only this report, its Netdata data and generated BUILD entries)
- **Host:** Flux jobs on `dl380g10`, 2 cores (4 for the test jobs), x86_64, CPython 3.12.12, rustc 1.99.1, release build, job-local `CARGO_TARGET_DIR`
- **Library:** SHA-256 `f51829fc298e69cc0d8d81ea6eccec0ed125e343c5872ef35fde623bcb24ba22`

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
(`ctypes`). Selection: `PQ_ANCHORED_COST_ENGINE` is `auto` (default; Rust only when
`PQ_ANCHORED_COST_RS_LIB` is set), `python`, or `rust` (refuses when the library is missing).

**Loader.** `PQ_ANCHORED_COST_RS_LIB` must be an explicit path (a bare file name is refused) to a regular file:
the loader opens it with `O_NOFOLLOW | O_NONBLOCK`, so a link is refused and a FIFO is refused without blocking. It
hashes the bytes it read once, requires the `PQ_ANCHORED_COST_RS_SHA256` pin to match, then writes exactly those bytes to a
private `0o700` copy named by the digest in a fresh `mkdtemp` directory (under `TMPDIR`, removed at exit) and `dlopen`s that
path. A file swapped after the check, a library already loaded under the same name, and `LD_LIBRARY_PATH` lookup
cannot stand in for the pinned bytes.

**Exact inputs only.** The kernel reads raw buffers. Only a `CandidateSpec` itself (not a subclass), `str` labels that
are not blank and plain `float` values reach it. A subclass, `bool`, `int`, `None` or blank label runs the Python
reference, which judges it. Review reproduced four divergences before this rule (a `float` subclass with its own
`__float__`, a `bool` feature, `10**400` and `None`, a blank key); each is now a regression test.

**FFI.** Before any slice exists, `ffi.rs` checks that each pointer is non-null (when `len > 0`), aligned,
and that its byte size fits `isize`, and that no output overlaps another output or an input. A failed check returns
a refusal. Python also refuses buffers of unequal length before it builds a pointer.

A Rust kernel never words an error. On any refusal it returns `None`. The caller then runs the
Python reference, which raises the native error. If the reference accepts that input, the call raises
`AnchoredCostError("anchored cost engines disagree ...")`.

**Not migrated.** A first version also priced candidates in Rust (`anchor * ratio`). In job `f63CChJJyd1`
(1000-unit table, one run, under host load) it measured 167.6 ms against 156.9 ms for head Python (+7%). No profile
of the price path was taken, so this report claims no cause. It also needed a two-pass rewrite of
`price_anchored_candidates`. It was removed: `price_anchored_candidates`, `lower_convex_hull` and
`extrapolation_distance_report` are byte-identical to `origin/main`.

## Parity

Reference: the in-tree Python functions. All numbers compare IEEE bit patterns (`struct.pack("<d")`),
including signed zero. Refusal parity: Rust refuses exactly when the Python reference raises.

| Test (`tests/test_anchored_cost_rs.py`) | Cases | Bit-identical | Refused together |
|---|---|---|---|
| fit kernel vs `fit_centered_log_shape` | 100 000 | 48 670 | 51 330 |
| dex kernel vs the reference expression | 100 000 | 78 344 | 21 656 |

The inputs mix random panels, rank-deficient designs, single-rung units, duplicate observations,
feature scales from 1e-150 to 1e308, and values at 5e-324, 1e-300, 1e300, 1.8e308, 0, -0, -1, inf, nan.
Job `f63gJM1pafh`. Default test size is 4 000 cases per kernel.

Whole-API pass at the code head, job `f63fMtAtpuu`: `test_anchored_cost_rs.py`, `test_anchored_cost.py`
(which holds the engine-parameterized end-to-end and exact-input tests), `test_anchored_aura_admission.py`,
`test_stock_anchored_cost.py`, `test_architecture_doc.py`, `test_docs_staleness.py` and
`test_bazel_build_files.py` run once per engine. `engine=python`: 152 passed. `engine=rust`: 152 passed, 0 skipped.
The tests assert the bridge call counters rise (or, for the exact-input cases, do not), and the benchmark records them
(`fit: 302, dex: 151` for 150 calls).

RED to GREEN: at commit `1d545debaa01e3457cf73fe3b98b814e5550e8cf` (new tests, old code `99dd105`) 9 of 10 new tests
fail (loader: bare name, link, copy; unequal buffers; the five exact-input cases) and the FIFO test hangs (killed by `timeout`
after 20 s; job `f63dcHyVCNK`; a first run with the FIFO case inside pytest hung until it was cancelled). On the head all pass.

Rust gate (job `f63edxSSqT5`): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (denies `unwrap`,
`expect`, `panic`, indexing), `cargo test --release` (9 tests, including misaligned, null, oversized and overlapping
FFI calls), `cargo build --release --locked`: all pass.

## Benchmark

Harness: `rust/crates/pq-anchored-cost-rs/bench.py` (whole public calls, one process per run, so peak RSS is per case).
Run it from a checkout root with `PYTHONPATH=.` once per arm: base tree with Python, head tree with Python, head tree with
Rust (`PQ_ANCHORED_COST_ENGINE=python|rust`). 3 runs per arm and case. Every arm of a case returns the same
`result_sha256` (`baee881e39852f0a`, `44508c387e03deef`, `a62bd6b2c2b9c308`). The ladders are synthetic: no live
multi-rung plugin is left (the CB lane is retired; the stock lane has one rung). Job `f63fb3f2yDZ`.

Wall ms per call (min / median / max over the 3 runs of each run's median), CPU ms per call, peak RSS:

| Case | Arm | Wall ms | CPU ms per call | Peak RSS MiB |
|---|---|---|---|---|
| `fit_segment_shape`, 8 units x 4 rungs, width 1 | base Python | 0.432 / 0.441 / 0.459 | 0.442 | 30.4 |
| | head Python | 0.464 / 0.466 / 0.486 | 0.513 | 30.4 |
| | **head Rust** | **0.295 / 0.297 / 0.301** | **0.303** | 31.1 |
| `fit_segment_shape`, 64 units x 16 rungs, width 2 | base Python | 11.791 / 11.872 / 13.380 | 13.784 | 30.4 |
| | head Python | 11.926 / 13.414 / 14.692 | 14.671 | 30.4 |
| | **head Rust** | **5.259 / 5.657 / 6.661** | **6.352** | 31.1 |
| `price_anchored_candidates`, 1000 units x 2 segments x 8 rungs | base Python | 140.310 / 161.544 / 261.159 | 170.708 | 46.1 |
| | head Python | 143.235 / 153.527 / 253.046 | 152.967 | 46.1 |
| | head Rust (timed call is the same Python code) | 136.447 / 151.653 / 165.176 | 157.036 | 46.0 |

Earlier jobs of the same harness (`f63DqpyU38B`, `f63CChJJyd1`, code before the loader and FFI change, fit code
identical) gave fit 8x4: 0.445 / 0.468 / 0.272 ms (base / head Python / Rust median) and fit 64x16:
14.566 / 14.153 / 9.594 ms in one job and 12.371 / 12.553 / 5.636 ms in the other.

Reading:

- **Fit: 1.5x faster on the small panel (0.441 to 0.297 ms) and 2.1x on the large panel (11.9 to 5.7 ms)**, in wall and CPU. Across the
  three jobs the large-panel gain is 1.5x to 2.2x. RSS rises by 0.7 MiB (the loaded library).
- **The timed pricing call is the same Python code on all three arms.** `bench.py` builds the fits in setup, before it
  times `price_anchored_candidates` (`bench.py` lines 89 to 102). The head-Rust arm's 4 fit and 2 dex kernel calls
  (`engine_calls`) all happen there, not in the timed call. Its spread (140 to 261 ms across runs of one arm) is
  therefore noise, and no pricing speedup or slowdown is claimed.
- Head Python is not slower than base Python for the fit cases beyond noise.

### Host telemetry (Netdata, principle 13)

The job queried the worker's Netdata at the start and at the end of the run
(`netdata-*` raw JSON stored beside this report):

- before: `http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json` ->
  [`2026-12-02-pq-anchored-cost-rs-netdata-before.json`](2026-12-02-pq-anchored-cost-rs-netdata-before.json) (120 one-second samples)
- during: `http://localhost:19999/api/v1/data?chart=system.cpu&after=-79&format=json` ->
  [`2026-12-02-pq-anchored-cost-rs-netdata-during.json`](2026-12-02-pq-anchored-cost-rs-netdata-during.json) (79 samples, the benchmark span)

| Window | Busy CPU, mean (min to max) | user / system mean | iowait mean | steal max |
|---|---|---|---|---|
| 120 s before | 73.4 % (55.3 to 89.5) | 58.9 / 13.7 % | 0.71 % | 0 |
| 79 s during | 71.3 % (45.5 to 84.2) | 57.3 / 13.2 % | 0.74 % | 0 |

Ambient host load, stated as measured: aggregate host-wide CPU about 70 % busy before and during the benchmark, with no steal
and under 1 % iowait. The samples are host-wide one-second readings, not tied to individual runs, so they are not used to explain
any single run's variance. The fit gain is larger than the run-to-run spread in this job (`f63fb3f2yDZ`: large-panel medians
5.259 to 6.661 ms for Rust against 11.926 to 14.692 ms for head Python). It is not larger in every job: in `f63DqpyU38B` the
head-Python large-panel medians spread over 10.019 ms (12.953 to 22.972 ms) while the head-Python-to-Rust median gap was 4.559 ms
(14.153 to 9.594 ms), so a single run there cannot show the gain; the 2x figure rests on the medians of repeated runs.

### Profile (principle 15)

`cProfile` of `fit_64x16w2`, 150 calls, job `f63EbTYv9LT` (code before the loader and FFI change; the fit path is the same):

| | function calls | `fit_centered_log_shape` / `fit_shape` cumulative |
|---|---|---|
| Python engine | 13.3 M | 3.108 s (`anchored_shape.py:481`) |
| Rust engine | 3.5 M | 0.576 s (`anchored_cost_rs.py:66`, marshalling plus kernel) |

What is left in the Rust arm is the panel loop in `_fit_currency` (0.606 s own time), the JSON encoding of receipt digests
(`iterencode`, 0.281 s) and array marshalling. The panel loop is unchanged Python validation.
