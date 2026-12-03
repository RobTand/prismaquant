# Tessera allocator Rust engine on dl380g10

Date: 2026-12-02 (review pass 2026-12-03). Issue: PQ #5642. Source: `rust/crates/pq-tessera-allocator-rs`, `prismaquant/tessera_allocator.py`.
Measured source: commit `1b27428dffe8c3d54349fded9f929062b424606f` against base `b63c2554fd5cb67259b37e829bdfacceb51610f3`.
Release binary SHA-256: `13477c1ef88632728deab949df268502b9092901be842d496b987b5e30faa323`.
Earlier numbers for commit `748d24a60` are withdrawn. That code dropped an identity hash that the reference computes, so it was not comparable.

## Result

The engine helps on a large menu and is neutral or worse on a small one. The speedup is bounded by work the engine cannot do.

| Menu | Whole-call result, base Python wall over Rust wall |
|---|---|
| 24 candidates (representative) | 0.45× to 1.86×. No reliable gain. Three process launches cost about as much as the work moved. |
| 200 candidates | 0.77× to 1.76×. No reliable gain. |
| 1500 candidates | 1.2× to 1.8×. |

The range comes from two observations of each job pair. Every call (four calls, two observations) is inside it.
The host was loaded, so read each range as noise around a modest effect. Same-code Python differed by up to 1.8× between jobs (24-candidate frontier).

## Host telemetry

Netdata at `http://127.0.0.1:19999` answered on dl380g10. The query is
`/api/v1/data?chart=CHART&after=START&before=END&points=END-START+1&group=average&format=json`, one sample per second.
The averages use only the rows with START <= time <= END, over each job's own epoch window. `system.ram` is in MiB.
Percentages are of the whole machine (80 cores). Each Flux job admitted 2 cores.
Output: `/home/rob/tmp/pq5642/netdata-exact.log`.

| Job | Window (epoch s), samples | `system.cpu` user / system % | `system.load` load1 | RAM used GiB |
|---|---|---|---:|---:|
| base, observation 1 (`f63XgSHtZPm`) | 1796257722 to 1796257754, 33 | 47.7 / 13.2 | 55.0 | 112.9 |
| branch, observation 1 (`f63Xw7qQ3XM`) | 1796257765 to 1796257820, 56 | 47.8 / 12.0 | 56.8 | 113.7 |
| base, observation 2 (`f63YsV78Vqy`) | 1796257879 to 1796257906, 28 | 39.6 / 10.8 | 51.3 | 110.6 |
| branch, observation 2 (`f63Z5w2emvw`) | 1796257915 to 1796257968, 54 | 42.6 / 11.5 | 43.3 | 112.5 |

The base and branch jobs of one observation ran back to back on a machine at 40% to 48% user CPU.
Netdata gave no per-job series, so one job's own share of the load is not separable.

## What dominates a call

Both profiles are one `adaptive_trellis_rate_surface` call with alpha on 1500 candidates, under cProfile.

| Profile | Total | `identity_sha256` calls | Time in `identity_sha256` |
|---|---:|---:|---:|
| Base (job `f635i5GtvgF`, base source) | 1.798 s | 5379 | 1.668 s |
| Branch, engine unset (job `f63Xw7qQ3XM`) | 1.384 s | 5379 | 1.273 s |
| Branch, engine set (job `f63Xw7qQ3XM`) | 0.977 s | 3879 | 0.853 s |

The 200-candidate profile with the engine set: 0.225 s in total, 680 calls, 0.159 s in `identity_sha256`.
The branch row with the engine unset has the same call count as base. Its lower total is run-to-run variation, not a code change.
Each `identity_sha256` is a full `as_dict` plus a canonical hash. It is 87% of the engine run at 1500 candidates and 71% at 200.
The engine replaces `_marginal_segment`, the sort, the hull stack and the heap. In the base profile those took about 0.19 s of 1.80 s.
The engine cannot replace the hash: `tests/test_digest_profiles_1301.py` pins that digest site, and a candidate's identity covers its whole footprint and serving gate.
Caching `identity_sha256` on the frozen candidate would cut the hash calls and is the larger lever. It is outside this issue, and the Python code is the differential oracle.

## Wall-clock and CPU

Each cell is median wall-clock ms / mean CPU ms of one call. CPU time includes the engine child process.
Columns: base Python, branch Python (engine unset), branch Rust (engine set), and base Python wall over Rust wall.
The first four columns are observation 1 (jobs `f63XgSHtZPm`, `f63Xw7qQ3XM`). The last four are observation 2 (jobs `f63YsV78Vqy`, `f63Z5w2emvw`).
Repetitions: 20 at 24 candidates, 5 at 200, 3 at 1500, after one warm-up call.
Workload: one tensor shape (512, 512), `TESSERA_E4M3_K1`, rates sampled from the legal q256 range, noisy exponential losses.
`max_new_points` is 4, 64 and 500. The alpha call uses the median loss divided by 1e5.

| Menu | Call | Base py | Branch py | Rust | Speedup | Base py | Branch py | Rust | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| representative (24) | frontier | 13.5 / 12.2 | 7.5 / 7.4 | 7.3 / 7.5 | 1.86× | 7.7 / 8.4 | 7.0 / 6.9 | 12.8 / 12.9 | 0.60× |
| representative (24) | hull | 13.5 / 14.2 | 10.9 / 11.1 | 18.0 / 17.1 | 0.75× | 11.0 / 10.9 | 10.0 / 10.0 | 23.0 / 21.7 | 0.48× |
| representative (24) | adaptive | 18.9 / 20.2 | 15.9 / 16.6 | 24.8 / 24.5 | 0.76× | 15.9 / 16.2 | 14.8 / 14.7 | 34.9 / 29.5 | 0.45× |
| representative (24) | adaptive_alpha | 19.2 / 20.2 | 16.8 / 16.9 | 24.9 / 25.1 | 0.77× | 15.9 / 15.8 | 15.0 / 15.2 | 20.3 / 20.6 | 0.79× |
| wide (200) | frontier | 56.5 / 58.2 | 49.5 / 50.2 | 55.0 / 52.0 | 1.03× | 62.8 / 59.9 | 50.0 / 50.9 | 35.7 / 38.5 | 1.76× |
| wide (200) | hull | 76.0 / 75.1 | 64.1 / 64.0 | 53.9 / 64.6 | 1.41× | 76.6 / 78.4 | 65.7 / 65.9 | 50.1 / 50.7 | 1.53× |
| wide (200) | adaptive | 105.3 / 112.8 | 96.0 / 105.4 | 137.6 / 118.6 | 0.77× | 111.1 / 108.3 | 96.0 / 99.9 | 102.6 / 103.7 | 1.08× |
| wide (200) | adaptive_alpha | 104.3 / 106.6 | 97.2 / 96.8 | 94.6 / 102.8 | 1.10× | 96.7 / 103.2 | 114.8 / 121.9 | 86.7 / 89.8 | 1.12× |
| stress (1500) | frontier | 414.0 / 407.6 | 348.9 / 359.1 | 225.8 / 236.1 | 1.83× | 330.4 / 331.0 | 313.6 / 320.6 | 208.3 / 216.4 | 1.59× |
| stress (1500) | hull | 398.6 / 410.3 | 430.4 / 423.8 | 243.2 / 245.8 | 1.64× | 363.7 / 363.3 | 388.3 / 402.0 | 247.3 / 254.1 | 1.47× |
| stress (1500) | adaptive | 675.0 / 799.9 | 584.8 / 593.0 | 410.0 / 426.1 | 1.65× | 508.0 / 506.5 | 571.1 / 595.2 | 423.2 / 455.5 | 1.20× |
| stress (1500) | adaptive_alpha | 676.7 / 657.3 | 674.9 / 719.0 | 453.6 / 457.8 | 1.49× | 518.8 / 517.0 | 523.4 / 562.3 | 383.6 / 399.8 | 1.35× |

## Memory

Peak resident set of the Python process: 230 to 232 MiB at 24 and 200 candidates, 244 to 246 MiB at 1500.
It is the same with the engine on or off, within 2 MiB.
The engine is a separate process. Its own `VmHWM`, from the opt-in `PQ_TESSERA_ALLOCATOR_RS_PROFILE=1` line, was 3.2 to 4.6 MiB at every size.
It was 4.6 MiB for the 452 KB frontier request at 1500 candidates. `RUSAGE_CHILDREN.ru_maxrss` is not used, because a `vfork` child reports the parent's size before `exec`.
Engine time inside the process at 1500 candidates: `frontier` 3.7 ms, `hull` 1.1 ms, `refine` 0.25 ms.
The rest of a 200 to 450 ms call is Python: JSON encoding, three process launches, the hashes and the validators that run on every engine answer.

## Parity

`rust/crates/pq-tessera-allocator-rs/differential.py` compares the reference with the engine, outcome for outcome.
An outcome is the canonical `as_dict()` bytes or the exception type and text.
Job `f63Zgd9e3F5` ran four seeds of 6000 cases at commit `1b27428df`. Each case runs the frontier, the hull and the adaptive proposal.
That is 72,000 outcomes with no mismatch. No engine failure was raised.
The bridge returned a proved engine answer for 14,513 of 24,000 cases per op. Python proved 43,539 frontier, 28,286 hull and 9,616 refine answers,
counting the nested frontier and hull calls inside the adaptive call. In the other cases Python raised before the engine call.
Generated inputs include `-0.0`, subnormals, losses near the binary64 maximum, equal bytes, equal losses, duplicate addresses,
null standard error with z of 0 and above 0, denied records, one-candidate menus, alpha of None, 0, 1e-300 and 1.8e308,
`minimum_q256_gap` of 2 to 50, and `max_new_points` of 0 to 1000.
In 5,507 outcomes the reference refused and the engine's answer was accepted. Every one was a Python-only check:
"exact-byte hull must increase strictly in q" (4,397) or "derived marginal uncertainty radius is not finite" (1,110).
The engine owns no such refusal; when it declines a request, the bridge runs the reference and counts no answer.

## Failure behavior

With `PQ_TESSERA_ALLOCATOR_RS` unset, Python runs. With it set, only an engine domain refusal or an integer outside the wire subset runs the reference.
A present but empty or unsafe path (relative, bare name, symlink, FIFO, not executable), a missing or unrunnable binary, any exit status other than 0 and a verified 2, output that is not strict JSON with the exact keys, and an unproved answer raise `TesseraEngineError`.
`tests/test_tessera_allocator_rs.py` covers each fault, each unsafe path, duplicate keys, `NaN`, extra keys, non-array fields, bad UTF-8, a lone surrogate, malformed declines, an execute-only binary, a dropped hull vertex, an empty or reordered refinement, `max_new_points` beyond 64 bits and beyond 4300 digits,
and a denied record with NaN metadata. The last test fails at `c2c764649` and passes here.
It ran in job `f63VP7x4MY3` (20 failures at `70b1efa6b`, whose source is `c2c764649`).

## Limits

The engine is opt-in. Python still validates, hashes and builds every object.
The engine decides frontier, hull and bracket order. Python proves each answer in exact arithmetic before use, so a wrong answer raises.
`choice_at_lambda` stays in Python.
