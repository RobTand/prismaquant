# pq-allocator-core-rs: parity and benchmark (PQ #5660)

Status: measurement record, 2026-12-03. Scope: the opt-in Rust DP kernel behind
`allocator_solver.solve_allocation`. The Python reference stays the default.

## What moved, and what did not

| Function | Engine | Why |
|---|---|---|
| `solve_allocation` DP sweep, argmax, backtrack | Rust (opt-in) | 4.2x to 5.6x faster whole call (bench-7, table below) |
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
| `pq-5660-check-17` (`f84927ed`), `PQ_ALLOCATOR_CORE_ENGINE=rust` | 6003 | 2897 | 2897 | 0 |
| `pq-5660-check-17` (`f84927ed`), no library | 6003 | 2897 | 0 | 0 |

The 3 cases beyond the 6000 random draws are the inf-baseline fallback case and the 300- and
700-unit cases. To check eligibility on the production path, the same job ran the other 300
`tests/test_allocator*.py` tests (the allocator CLI tests among them) with the Rust engine and read
the counters: 158 DP calls answered, 0 declined.

"In domain" means that the reference reaches the DP, that every candidate loss has type `float`,
and that the Python reference raises no numpy event under `numpy.errstate(over="raise",
invalid="raise")`. The other cases are declined, or they return or raise before the DP. The bridge
declines a loss that is not exactly `float` (also `int` and `bool`), and does so before it computes
any gain, so that a numpy scalar's warning is raised once, by the reference. The kernel declines an
add that raises an event numpy reports by default, including any add with a signaling-NaN gain. In those
cases the reference runs and gives the same answer or exception. The full suite
(`tests/test_allocator*.py`, `test_architecture_doc.py`, `test_docs_staleness.py`,
`test_bazel_build_files.py`) passed with both engines: 420 passed each, 0 skipped, in
`pq-5660-check-17`.

The `idx_chosen < 0` backtrack branch (fall back to candidate 0) is reached when a unit's own
baseline gain is NaN, for example a baseline loss of `inf` (`inf - inf`). A NaN gain is never
written, so bin 0 stays unreached, and a later finite gain above about `1e14` lifts a path out of
that bin. `test_an_inf_baseline_takes_the_fallback_backtrack` fixes such a case, and the
differential includes it next to two cases of 300 and 700 units at `bit_precision=1e-4`.

## Benchmark (whole calls)

Job `pq-5660-bench-7` (`f64QWNFeMfD`), dl380g10, 2 cores and 6 GiB declared, 2026-12-03 02:20:12Z
to 02:20:37Z. "Before" is `origin/main` `6c0016a9`, run with the Python engine. "After" is head
`b7aad070`, run with the library pinned at SHA-256
`e78ceacd8ecae30b2ed6e1a467a9bbbdb914b68e563eff8eaf8cf08fed2397ab`. Later commits changed the
kernel; "Kernel changes after bench-7" below measures them. A warm-up call comes before
each timing. Each result is the median of 5 calls (min in parentheses). The model is synthetic:
7 Linears per layer at Qwen-27B shapes, menu NVFP4 4.5 / FP8 8.25 / BF16 16 bpp, and
`bit_precision=1e-4`.

| Case | Before (ms) | After (ms) | Speed-up |
|---|---|---|---|
| `solve_allocation`, 448 units, target 4.75 (2502 bins) | 31.6 (29.9) | 5.7 (5.5) | 5.6x |
| `solve_allocation`, 448 units, target 6.0 (15002 bins) | 107.3 (103.9) | 25.5 (25.0) | 4.2x |
| `solve_allocation`, 2100 units, target 4.75 | 146.9 (142.2) | 27.3 (26.1) | 5.4x |
| `solve_with_promotion` at 12 targets 4.6 to 5.7, 448 units | 765.6 (753.1) | 230.8 (224.7) | 3.3x |

Kernel answers in the "after" runs: DP 18 of 18 and sweep 72 of 72, with 0 declines.

The numpy event check (review finding 2) first cost speed. Checking each add halved the kernel's
speed (`pq-5660-bench-5`, `4a97dc34`: 15.0 ms at 448 units and 4.75). A finiteness flag in the hot
loop still cost 40% to 80% (`pq-5660-bench-6`, `793f5711`: 10.0 ms). The kernel now rules events
out in O(1) per option, with a running bound on |finite dp values| and a +inf flag, and it scans a
row only when a gain is near `f64::MAX`, is `-inf` after a `+inf`, or is a signaling NaN.

### Kernel changes after bench-7

The signaling-NaN guard (sign-off v2, finding 2) changed the inlined hot loop's code. A same-job
A/B against `af7db15a`'s library (`pq-5660-ab-1`, head `303095e2`) measured the new kernel 1.4x to
1.6x slower: 9.9 against 6.9 ms, 37.9 against 27.3 ms, and 52.5 against 32.4 ms for the three
`solve_allocation` cases. The relaxation now has its own function and the event scan is `#[cold]`
(`c889ebd4`). `pq-5660-ab-3` (`f64gFAuoEAK`) then ran both libraries in one process, under the same
Python code, alternating them call by call for 9 rounds, on a loaded host (load average 112 on 80
threads):

| Case | `af7db15a` library (ms) | `c889ebd4` library (ms) |
|---|---|---|
| 448 units, target 4.75 | 10.5 (7.0) | 11.2 (8.2) |
| 448 units, target 6.0 | 33.2 (31.4) | 35.0 (30.4) |
| 2100 units, target 4.75 | 65.5 (57.1) | 56.6 (52.9) |

Values are medians, with the min in parentheses. In median, the new library is 7% and 6% slower on
the two 448-unit cases and 14% faster on the 2100-unit case. On a host at load 112 these
differences are not resolved; the 1.4x to 1.6x of `pq-5660-ab-1` is gone. An earlier separate-process A/B
(`pq-5660-ab-2`) showed the 2100-unit case 1.6x slower, but it compared two different Python trees
run in a fixed order. `pq-5660-bench-9` (`303095e2`, load 84 to 88) measured 3.7x, 5.1x and 6.1x
for the three cases and 4.5x for the sweep; the host was busier there than in bench-7.

Process totals (`/usr/bin/time`, the whole script with imports, warm-up, timed calls and profile):

| Script | Wall | User CPU | Peak RSS |
|---|---|---|---|
| dp, before | 2.22 s | 2.06 s | 62.5 MiB |
| dp, after | 0.89 s | 0.83 s | 71.5 MiB |
| sweep, before | 7.20 s | 6.60 s | 225.4 MiB |
| sweep, after | 3.68 s | 3.43 s | 226.5 MiB |

The dp script peaks 9.0 MiB higher after the change. The cause was not measured. A likely cause is
that the Rust choice table (units x bins `i32`, 21 MB at 2100 units) is one allocation, while numpy
allocates and frees one row per unit.

### Where the time went (cProfile of one warm whole call)

- `solve_allocation`, 448 units at 4.75: before, 0.034 s, of which 0.028 s is the
  `solve_allocation` body (numpy `where` and `full` per option). After, 0.011 s: the kernel call
  (`allocator_core_rs.dp`) takes 0.007 s, and the Python option build (`_dp_options`, `_charged_bins`)
  takes 0.002 s.
- Sweep: before, 1.005 s, of which `solve_allocation` takes 0.770 s and promotion
  (`promote_serving_units`) 0.181 s. After, 0.411 s: `solve_allocation` takes 0.198 s and promotion
  0.174 s. Promotion and serving-unit naming are now 42% of the sweep.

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
| "before" query, 02:18:13 to 02:20:12 | 120 x 1 s | 49.8% | 23.9% | 80.1% |
| "after" query, 02:18:37 to 02:20:36 | 120 x 1 s | 41.8% | 23.9% | 78.5% |
| after-only samples, 02:20:13 to 02:20:36 | 24 x 1 s | 28.4% | 24.4% | 35.2% |

The two queries are not independent: they share 96 of their 120 samples (02:18:37 to 02:20:12).
The job ran from 02:20:12 to 02:20:37, so only the 24 after-only samples cover the timed runs. The
"before" query mostly shows the host before the job started. The 1-minute load average was 46.3 at
the start of the job and 39.3 at its end, on 80 threads. The two engines ran one after the other,
so load that changed between them is not controlled for. bench-7 measured 4.2x to 5.6x for the DP
and 3.3x for the sweep. Earlier runs on busier hosts measured 4.3x to 5.4x and 2.2x (bench-4, load
72 to 76) and 3.3x to 7.3x and 2.3x (bench-8, `af7db15a`, load 71 to 72).

## Receipts

Under `/mnt/shared/flux-jobs/`: `pq-5660-check-17` (fmt, clippy, cargo test, both pytest runs and
the production counters: `*.log`, `*.exit` and `verdict.txt`), `pq-5660-bench-7` (`bench-*.json`,
`time-*.txt`, `profile-*.txt` and `netdata-*.json`), `pq-5660-bench-9`, `pq-5660-ab-1` to
`pq-5660-ab-3` (`ab-*.json`) and `pq-5660-bench-2` (the kernels kept in Python). The job runner and
the bench scripts are in `pq-5660/` (`flux.sh`, `bench.py` and `ab.py`), and each job has a copy of
them. The job `pq-5660-bench-3` raced a concurrent rebuild of the shared target directory
and failed on `SHA-256 mismatch`: the pin refused bytes that differed from the hashed ones.
