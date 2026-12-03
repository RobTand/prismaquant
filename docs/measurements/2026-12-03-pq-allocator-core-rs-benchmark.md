# pq-allocator-core-rs: parity and benchmark (PQ #5660)

Status: measurement record, 2026-12-03. Scope: the opt-in Rust DP kernel behind
`allocator_solver.solve_allocation`. The Python reference stays the default.

## What moved, and what did not

| Function | Engine | Why |
|---|---|---|
| `solve_allocation` DP sweep, argmax, backtrack | Rust (opt-in) | 4.3x to 5.4x faster whole call (table below) |
| `_charged_bins`, `round`, `sum`, int division, dict order | Python | Kept on the Python side, so no CPython rounding rule is ported |
| `_kneedle_convex_decreasing` | Python | Rust through ctypes is slower at 8 points, equal at 24, and faster only at 64 (table below) |
| `prune_dominated` | Python | Rust through ctypes is slower at 4 and 32 rows and equal at 256 (table below) |
| `collapse_to_dp_bins` | Python | Uses `_charged_bins` (`round`); never ported |
| `solve_scalar`, `refine_knee_golden` | Python | They orchestrate callbacks (`space.expand`, `solve_fn`). They have no numeric kernel; their cost is the DP, which they reach through `solve_allocation` |
| `math.fsum` | not applicable | Used only on the PACT path (`allocator.py`, `pact_options` sums), not in these kernels |

## Parity

The differential test `tests/test_allocator_core_rs.py::test_engine_parity_differential` runs in
ordinary pytest. It draws 6000 seeded cases with gains of `0.0`, `-0.0`, subnormals, `1e14`,
`1e300`, `±3e30`, `±inf`, NaN, `bool`, `int`, `10**4300`, `2**53 + 1` and `-(2**63)`, and
`n_params` up to `2**60`. It compares the returned dicts item by item, in order, with candidate
identity, and compares exception type and text. It also counts the cases Rust answered.

| Run (Flux job, head) | Cases | In domain | Answered by Rust | Mismatches |
|---|---|---|---|---|
| `pq-5660-check-8` (`b4559acd`), `PQ_ALLOCATOR_CORE_ENGINE=rust` | 6003 | 3690 | 3690 | 0 |
| `pq-5660-check-8` (`b4559acd`), no library | 6003 | 3690 | 0 | 0 |
| `pq-5660-check-5` (`5f2bc083`), `PQ_ALLOCATOR_CORE_ENGINE=rust` | 6000 | 3687 | 3687 | 0 |

The three extra cases in `pq-5660-check-8` are the inf-baseline fallback case and the 300- and
700-unit cases. To check eligibility on the production path, the same job ran the other 300
`tests/test_allocator*.py` tests (the allocator CLI tests among them) with the Rust engine and read
the counters: 158 DP calls answered, 0 declined.

"In domain" means that the reference reaches the DP and that every in-range gain is a `float`.
The other cases are declined (non-float gain), or they return or raise before the DP. In those
cases the reference runs and gives the same answer or exception. The full suite
(`tests/test_allocator*.py`, `test_architecture_doc.py`, `test_docs_staleness.py`,
`test_bazel_build_files.py`) passed with both engines: 404 passed each in `pq-5660-check-8`.

The `idx_chosen < 0` backtrack branch (fall back to candidate 0) is reached when a unit's own
baseline gain is NaN, for example a baseline loss of `inf` (`inf - inf`). A NaN gain is never
written, so bin 0 stays unreached, and a later finite gain above about `1e14` lifts a path out of
that bin. `test_an_inf_baseline_takes_the_fallback_backtrack` fixes such a case, and the
differential includes it next to two cases of 300 and 700 units at `bit_precision=1e-4`.

## Benchmark (whole calls)

Job `pq-5660-bench-4` (`f63nMnjS3xT`), dl380g10, 2 cores and 6 GiB declared, 2026-12-03 01:01:33Z
to 01:02:08Z. "Before" is `origin/main` `b63c2554`, run with the Python engine. "After" is head
`5f2bc083`, run with the library pinned at SHA-256
`1f6d9ca7b5c4c75e90122bd2a17631d51c00fa8a8ae720637ab7b68cc02dec89`. Later commits changed only Python
and docs: `pq-5660-check-8` built the same library bytes at `b4559acd`. A warm-up call comes before
each timing. Each result is the median of 5 calls (min in parentheses). The model is synthetic:
7 Linears per layer at Qwen-27B shapes, menu NVFP4 4.5 / FP8 8.25 / BF16 16 bpp, and
`bit_precision=1e-4`.

| Case | Before (ms) | After (ms) | Speed-up |
|---|---|---|---|
| `solve_allocation`, 448 units, target 4.75 (2502 bins) | 33.8 (33.0) | 7.1 (6.5) | 4.8x |
| `solve_allocation`, 448 units, target 6.0 (15002 bins) | 148.5 (137.0) | 27.4 (26.9) | 5.4x |
| `solve_allocation`, 2100 units, target 4.75 | 203.7 (192.4) | 47.6 (30.6) | 4.3x |
| `solve_with_promotion` at 12 targets 4.6 to 5.7, 448 units | 972.3 (934.3) | 437.7 (330.8) | 2.2x |

Kernel answers in the "after" runs: DP 18 of 18 and sweep 72 of 72, with 0 declines.

Process totals (`/usr/bin/time`, the whole script with imports, warm-up, timed calls and profile):

| Script | Wall | User CPU | Peak RSS |
|---|---|---|---|
| dp, before | 3.35 s | 3.08 s | 62.4 MiB |
| dp, after | 1.15 s | 1.07 s | 72.1 MiB |
| sweep, before | 8.94 s | 8.15 s | 225.2 MiB |
| sweep, after | 5.74 s | 5.37 s | 226.0 MiB |

The dp script peaks 9.7 MiB higher after the change. The cause was not measured. A likely cause is
that the Rust choice table (units x bins `i32`, 21 MB at 2100 units) is one allocation, while numpy
allocates and frees one row per unit.

### Where the time went (cProfile of one warm whole call)

- `solve_allocation`, 448 units at 4.75: before, 0.073 s, of which 0.058 s is the
  `solve_allocation` body (numpy `where` and `full` per option). After, 0.018 s: the kernel call
  (`allocator_core_rs.dp`) takes 0.011 s, and the Python option build (`_dp_options`, `_charged_bins`)
  takes 0.003 s.
- Sweep: before, 1.678 s, of which `solve_allocation` takes 1.272 s and promotion
  (`promote_serving_units`) 0.312 s. After, 0.799 s: `solve_allocation` takes 0.367 s and promotion
  0.348 s. Promotion and serving-unit naming are now 44% of the sweep.

### Kernels kept in Python (bench `pq-5660-bench-2`, head `3abe607c`)

Each value is the median time for 1000 calls.

| Case | Python | Rust through ctypes |
|---|---|---|
| kneedle, 8 points | 8.7 ms | 14.0 ms |
| kneedle, 24 points | 20.3 ms | 20.6 ms |
| kneedle, 64 points | 46.3 ms | 35.3 ms |
| `prune_dominated`, 4 rows | 2.4 ms | 10.7 ms |
| `prune_dominated`, 32 rows | 18.9 ms | 21.1 ms |
| `prune_dominated`, 256 rows | 186.9 ms | 194.1 ms |

Kneedle sees one point per feasible `--pareto-targets` entry. The default list in `allocator.py`
and `run-pipeline.sh` has 11 entries, and `_pareto_knee_summary` calls kneedle three times per run.
At that size the ctypes call costs more than the Python work. Rust wins only above about 24 points,
where it saves about 0.01 ms per call. `prune_dominated` loses or ties at every measured size.
Both kernels were removed (commit `1fb0f910`).

### Host telemetry (Netdata)

Query, from inside the job, before and after the timed runs:
`curl -s "http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json"`.

| Window (UTC) | Samples | CPU busy mean | Min | Max |
|---|---|---|---|---|
| "before" query, 00:59:34 to 01:01:33 | 120 x 1 s | 74.8% | 56.4% | 88.0% |
| "after" query, 01:00:08 to 01:02:07 | 120 x 1 s | 72.8% | 56.4% | 92.6% |
| after-only samples, 01:01:34 to 01:02:07 | 34 x 1 s | 72.4% | 59.3% | 92.6% |

The two queries are not independent: they share 86 of their 120 samples (01:00:08 to 01:01:33).
The job ran from 01:01:33 to 01:02:08, so only the 34 after-only samples cover the timed runs. The
"before" query mostly shows the host before the job started. The 1-minute load average was 76.4 at
the start of the job and 72.1 at its end, on 80 threads. The host was busy with other work. Both
engines ran in the same job, so the ratios hold. The absolute times are noisy: for example, the
after-sweep min is 330.8 ms and its median is 437.7 ms.

## Receipts

Under `/mnt/shared/flux-jobs/`: `pq-5660-check-8` and `pq-5660-check-5` (fmt, clippy, cargo test,
both pytest runs and the production counters:
`*.log`, `*.exit` and `verdict.txt`), `pq-5660-bench-4` (`bench-*.json`, `time-*.txt`,
`profile-*.txt` and `netdata-*.json`), and `pq-5660-bench-2` (the kernels kept in Python). The
job runner and the bench script are in `pq-5660/` (`flux.sh` and `bench.py`), and each job has a
copy of them. The job `pq-5660-bench-3` raced a concurrent rebuild of the shared target directory
and failed on `SHA-256 mismatch`: the pin refused bytes that differed from the hashed ones.
