# Tessera allocator Rust engine on dl380g10

Date: 2026-12-02. Issue: PQ #5642. Source: `rust/crates/pq-tessera-allocator-rs`, `prismaquant/tessera_allocator.py`.
Measured source: commit `748d24a60b3459a8d2edeeda4dd598e7001eeeb0` against base `b63c2554fd5cb67259b37e829bdfacceb51610f3`.
Release binary SHA-256: `46218f1e57d157ca16a9d52084dd9de59f16a39c944c5e0a53de4522a888b017`.

## Result

The engine makes whole calls faster on large menus. On a small menu it is not faster.
Most of a Python call is not the engine's work, and this limits the gain on every size.

| Menu | Whole-call result |
|---|---|
| 24 candidates (representative) | No gain. Process start and JSON transfer cost about as much as the work moved. Ratios scatter between 0.6× and 1.4×. |
| 200 candidates | 2.0× to 3.2× faster than base in both observations. |
| 1500 candidates | 2.1× to 7.5× faster than base. Observation 1 gives 4.3× to 7.5×. Observation 2 gives 2.1× to 2.8×. |

The host was loaded. `/proc/loadavg` read about 71 to 75 on 80 cores before every job.
Each Flux job admitted 2 cores, but other work shared the machine. The same Python code measured up to 2× apart between jobs.
Use the ratios as a range, not as a point value. We took no Netdata series, so host load is known only from `loadavg`.

## What dominates a call

The base profile (job `f635i5GtvgF`, 1500 candidates, one `adaptive_trellis_rate_surface` call, cProfile) reads:
`identity_sha256` was called 5379 times and took 1.67 s of 1.80 s. Each call is a full `as_dict` and a canonical JSON hash.
`_deep_thaw` took 0.93 s of that. `_marginal_segment`, which holds the exact arithmetic the engine replaces, took 0.19 s.
The 200-candidate profile has the same shape (0.197 s of 0.250 s in `identity_sha256`).
The engine cannot replace this hash. The digest site is pinned by `tests/test_digest_profiles_1301.py`.
Caching `identity_sha256` on the frozen candidate would cut those hash calls and is the larger lever.
We did not change it, because the issue asks for the solver core and the Python code is the differential oracle.

One Python change rides with this work: the duplicate-address check in `_validate_unit_measurements`
stored an unused identity hash (commit `596a751bf`). The branch's Python-only column includes it.

## Wall-clock and CPU

Each cell is the median wall-clock ms / mean CPU ms of one call. CPU time includes the child process.
Columns: base Python, branch Python (engine unset), branch Rust (engine set), and base Python wall over Rust wall.
The first four columns are observation 1 (jobs `f63GuVqc2e3` base, `f63HNfUejou` branch).
The last four are observation 2 (jobs `f63JvaEAYcX` base, `f63KKixG5xK` branch).
Repetitions: 20 at 24 candidates, 5 at 200, 3 at 1500. One warm-up call precedes them.
Workload: one tensor shape (512, 512), `TESSERA_E4M3_K1`, rates sampled from the legal q256 range, noisy exponential losses.
`max_new_points` is 4, 64 and 500. The adaptive call with alpha uses the median loss divided by 1e5.

| Menu | Call | Base py | Branch py | Rust | Speedup | Base py | Branch py | Rust | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| representative (24) | frontier | 7.7 / 8.1 | 6.6 / 6.8 | 10.5 / 9.0 | 0.74× | 15.8 / 15.0 | 10.9 / 10.5 | 12.0 / 9.0 | 1.32× |
| representative (24) | hull | 14.4 / 14.8 | 10.0 / 10.4 | 17.8 / 16.8 | 0.81× | 20.7 / 18.1 | 16.1 / 15.8 | 14.5 / 15.0 | 1.42× |
| representative (24) | adaptive | 17.7 / 17.8 | 15.3 / 17.2 | 28.8 / 23.5 | 0.61× | 18.8 / 20.7 | 24.6 / 23.9 | 29.4 / 25.6 | 0.64× |
| representative (24) | adaptive_alpha | 27.9 / 28.8 | 17.7 / 18.5 | 20.8 / 22.3 | 1.34× | 19.3 / 20.6 | 25.7 / 24.5 | 23.7 / 23.8 | 0.81× |
| wide (200) | frontier | 58.4 / 59.8 | 42.5 / 42.5 | 18.8 / 19.3 | 3.11× | 108.6 / 108.6 | 40.6 / 43.5 | 40.1 / 38.8 | 2.71× |
| wide (200) | hull | 87.5 / 88.6 | 54.6 / 54.5 | 43.9 / 44.2 | 1.99× | 134.4 / 133.5 | 53.4 / 53.6 | 66.9 / 63.2 | 2.01× |
| wide (200) | adaptive | 175.8 / 182.1 | 73.5 / 73.2 | 54.2 / 55.1 | 3.24× | 190.2 / 191.1 | 113.7 / 99.4 | 62.6 / 66.0 | 3.04× |
| wide (200) | adaptive_alpha | 201.5 / 200.9 | 71.4 / 71.2 | 92.5 / 82.0 | 2.18× | 206.3 / 206.4 | 92.6 / 100.0 | 99.5 / 78.4 | 2.07× |
| stress (1500) | frontier | 434.0 / 470.2 | 237.5 / 275.2 | 101.9 / 97.0 | 4.26× | 350.3 / 348.7 | 341.2 / 332.4 | 142.8 / 126.5 | 2.45× |
| stress (1500) | hull | 614.1 / 593.8 | 449.5 / 456.4 | 112.9 / 118.4 | 5.44× | 458.4 / 461.5 | 387.4 / 385.4 | 215.4 / 209.1 | 2.13× |
| stress (1500) | adaptive | 650.2 / 630.5 | 548.0 / 546.1 | 136.3 / 144.3 | 4.77× | 626.1 / 644.9 | 414.2 / 416.1 | 282.4 / 239.4 | 2.22× |
| stress (1500) | adaptive_alpha | 1095.2 / 1096.3 | 552.3 / 552.3 | 145.8 / 153.5 | 7.51× | 695.2 / 701.6 | 386.4 / 392.5 | 250.0 / 226.1 | 2.78× |

## Memory

Peak resident set of the Python process: 228 to 232 MiB at 24 and 200 candidates, 243 to 246 MiB at 1500.
It is the same with the engine on or off, within 2 MiB.
The engine process is separate. Its own `VmHWM`, read by the opt-in `PQ_TESSERA_ALLOCATOR_RS_PROFILE=1` line, was
3.1 to 4.6 MiB at every size (4.6 MiB for the 452 KB frontier request at 1500 candidates).
`RUSAGE_CHILDREN.ru_maxrss` is not used: a `vfork` child reports the parent's size before `exec`.

Engine time inside the process, 1500 candidates: `frontier` 3.5 ms, `hull` 1.1 ms, `refine` 0.27 ms.
The rest of the 136 to 282 ms call is Python: JSON encoding, three process launches, `identity_sha256` for the
frontier and hull, and the validators that still run on the engine's output.

## Parity

`rust/crates/pq-tessera-allocator-rs/differential.py` compares the reference and the engine outcome for outcome.
An outcome is the canonical `as_dict()` bytes or the exception type and text.
Job `f63Ev2oJHps` ran four seeds of 6000 cases at commit `748d24a60`. Each case runs the frontier, the hull and the adaptive proposal.
That is 72,000 outcomes with no mismatch. The engine answered in 3,536 to 3,665 of 6,000 cases per op and per seed. Python raised before the engine call in the rest.
Generated inputs include `-0.0`, subnormals, losses near the binary64 maximum, equal bytes, equal losses, duplicate addresses,
null standard error with z of 0 and above 0, denied records, one-candidate menus, alpha of None, 0, 1e-300 and 1.8e308,
`minimum_q256_gap` of 2 to 50, and `max_new_points` of 0 to 1000.
The reference refused and the engine replied in 5,553 outcomes. Every one was a Python-only check:
"exact-byte hull must increase strictly in q" (4,311) or "derived marginal uncertainty radius is not finite" (1,242).
No refusal the engine owns (exact marginal, byte step, binary64 domain) was answered by the engine.

Other gates, job `f63Ev2kLKGB` at the same commit: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
16 Rust tests, and 262 Python tests, including the new bridge tests, the existing `tessera_allocator` tests and
`tests/test_io_site_freeze.py`. The bridge tests failed before the bridge commit (job `f63EhjA813d`, 10 errors).

## Limits

The engine is opt-in. Python still validates, hashes and builds every object.
The engine decides frontier and hull membership. Python proves the frontier and checks hull slopes, but it does not
re-derive hull membership of an omitted point. The differential suite qualifies that part.
`choice_at_lambda` stays in Python.
