# pq-measured-prices-rs: before/after measurement (PQ #5646)

Status: measured 2026-12-02/03 on dl380g10 through Flux. All timings come from synthetic
samples (`random.Random(1)`, uniform 0.5-9.0 ms). They are not GPU evidence.

## What moved, and what did not

`rust/crates/pq-measured-prices-rs` is a standalone crate (empty `[workspace]`, committed
`Cargo.lock`, `serde` + `serde_json` only). It runs the `bootstrap_sum` draw loop of
`prismaquant/measured_runtime_prices.py`: per draw, resample every row from its own samples,
take the median, add the rows, then read three order statistics. It reproduces CPython's
`random.Random(int)` stream (MT19937 `init_by_array`, `genrand_res53`, `floor(random()*n)`),
`statistics.median` and the compensated float `sum()` of CPython 3.12 and later.

The bridge is `prismaquant/measured_prices_rs.py`. It is opt-in: with
`PRISMAQUANT_MEASURED_PRICES_RS` (binary) and `PRISMAQUANT_MEASURED_PRICES_RS_SHA256` (pin) unset,
the Python reference runs alone. A set but broken kernel raises, and the binary and pin are checked on every call before the input is looked at.
The pinned bytes are the executed bytes: the file is opened once (`O_NOFOLLOW|O_NONBLOCK`, absolute path, regular file only),
hashed, copied into a sealed memfd and run from that descriptor; every reply is validated (three finite non-bool
non-decreasing numbers under an exact key set). The kernel declines what it does
not reproduce bit for bit (int or empty rows, NaN or inf, offsets or multiplicities above 2^53,
Python older than 3.12) and the Python loop answers those. No public API changed.

**Cut, with its measurement.** The issue also names table verification, lookup and cost
aggregation. A first version moved `OperatorMeasurement` acceptance to Rust. Measured at head
`751c9f1` (job `f63DaiS2fPM`, `pq-5646-bench-1`), it was slower:

| `parse_measured_runtime_table`, 20 samples/row | Python reference | Rust acceptance | change |
|---|---|---|---|
| 400 units (1,200 rows) | 0.039 s | 0.096 s | 2.4x slower |
| 4,000 units (12,000 rows) | 0.606 s | 0.779 s | 1.3x slower |

Encoding every sample for the process boundary costs more than the Python validation it
replaces, so that path was deleted (commit "Keep only the bootstrap kernel"). `build_runtime_resources`
took 3.1 ms (400 units) and 40 ms (4,000 units) and `compose_rank_totals` 0.4 ms and 2.3 ms in the same job.
The fixed cost of one kernel call is 4-15 ms (table below), so the small cases cannot win and the large
ones would pay the same per-row encoding that lost for parse. They are left in Python and not
implemented in Rust. A Rust verification core pays only when its consumers also move to Rust.

## Result: `bootstrap_sum`, 10,000 draws, seed 237

Measured twice: before review (`bench-4`, `bench-5`, head `98bc619`/`5596bcc`, binary run by path) and after the
sealed-memfd bridge (`bench-6`, `f63Z8qqNzzB`, head `4b4af22`, box 52.6% busy). The first two were taken on a 69-75% busy box.
`bench-6` is the number that describes the code now:

| rows x 20 samples | Python wall | Rust wall (memfd bridge) | speedup |
|---|---|---|---|
| 16 | 0.519 s | 0.124 s | 4.2x |
| 128 | 4.736 s | 0.972 s | 4.9x |

Fixed cost of one call: 15.2 ms (one row, one draw; was 4.1-5.5 ms before the bridge, because the kernel is now started
through one child process whose Python trampoline `execve`s the sealed descriptor). The kernel binary still peaks at 2.0 MB
(`kernel-time.txt`, 2,020 / 2,016 / 2,020 KB). The two earlier jobs follow.

Jobs `f63HAcqjBT5` (`pq-5646-bench-4`, head `98bc619`) and `f63JcfNZoQ3` (`pq-5646-bench-5`, head
`5596bcc`), release binary sha256 `3c9734da39ee7b43c920d32297f49e3d1db28098196806b99ed8b352d9ed0f69` in both.
Five repeats per row, median wall seconds of one whole call (JSON encode, hash of the binary, spawn,
decode included). The result digest is equal before and after in every run.

| rows x 20 samples | job | Python wall | Rust wall | speedup | Python CPU/call | Rust CPU/call (parent + kernel) |
|---|---|---|---|---|---|---|
| 16 | bench-4 | 0.682 s | 0.121 s | 5.6x | 0.73 s | 0.12 s |
| 16 | bench-5 | 0.581 s | 0.144 s | 4.0x | 0.60 s | 0.14 s |
| 128 | bench-4 | 5.704 s | 1.277 s | 4.5x | 5.84 s | 1.24 s |
| 128 | bench-5 | 6.281 s | 1.129 s | 5.6x | 6.43 s | 1.10 s |

Fixed cost of one call (one row, one draw, 20 repeats, `after-roundtrip`), run by path: 4.1 ms (bench-4), 5.5 ms (bench-5).

Peak RSS: the Python process is 28.5 MB before and after. The kernel binary itself peaks at about
2.0 MB (`/usr/bin/time -f %M`, `kernel-time.txt` in bench-5: 2,020 / 2,016 / 2,020 KB for three 128-row calls).
`ru_maxrss` of children is not used for the kernel: it counts the pre-exec image of the fork.

In-process profile of one 16-row call (`profile-before.txt`, `profile-after.txt` in bench-4):
before, 2.89 s total, of which `random.choices` 1.22 s (2.02 s cumulative), `Random.random` 0.40 s,
`math.floor` 0.38 s, `sorted` 0.23 s, `statistics.median` 0.13 s; 7.6 M function calls.
After, 0.44 s total, nearly all import time, 4 `poll` calls (0.18 s) waiting on the kernel, 75 K calls.
The draw loop left Python.

Load: Netdata `system.cpu` on dl380g10 over the job windows (the box is shared with the BuildBuddy executor):
bench-4 74.7% busy (user 61.7, system 12.9), bench-5 69.1% busy, bench-1 64.7% busy. Both arms ran one
after the other under that load, so absolute times are pessimistic and noisy; the ratio is the claim.
The spread inside one arm reaches 1.4x (Python 128 rows: 5.1-7.1 s), which is why two jobs are shown.

## Parity

`rust/crates/pq-measured-prices-rs/differential.py`, job `pq-5646-check-10` (head `10dbcc0`, regular mode) and `pq-5646-check-11` (head `92c33db`, regular mode and `python -O`):
3,000 random cases per run, each answered by the kernel with a `status: ok` reply (a decline fails the case; `pq-5646-decline-3` shows the suite refusing a declining kernel under normal and `python -O` runs and refusing 0 cases) and bit-equal to the Python loop (the comparison is
`json.dumps` of the whole result dict, so `-0.0` vs `0.0` and 1-ulp differences fail), plus 7
out-of-subset inputs whose answers must stay the reference's. Cases cover rows of 1-6 series of 1-9 floats
from 1e-300 to 1e150, draws from 1 to 10,000, float/int/negative offsets, multiplicities, and seeds
0, -1, 237, 2^31, 2^32-1, 2^32, 2^32+1, 2^63, 2^64-1, 2^64, -(2^64)-3, 128-bit and -200-bit values.

It found one real bug: `serde_json`'s default float parser is 1 ulp off at `1.2958287138638323e+149`.
The `float_roundtrip` feature fixes it, and a unit test pins the value (job `pq-5646-check-3` shows the failure).

Other gates on the same head: `cargo fmt --check`, `cargo clippy --all-targets -D warnings`, 4 Rust unit tests
(MT19937 against CPython streams, bootstrap against CPython values, declines, float parse), and 538 Python tests per pin mode (`pq-5646-check-11`)
(`tests/test_measured_prices_rs.py`, `test_measured_runtime_prices.py`, `test_runtime_rank_resources.py`,
`test_shape_runtime_prices.py`, `test_prefill_frontier*.py`, the native receipt and provenance tests, the two docs tests)
passing both with the kernel unset and with it set, so every `bootstrap_sum` in those tests went through Rust the second time.
RED/GREEN: the first test file fails to import on `origin/main` (`pq-5646-red-1`, exit 2). The final file has 30 tests;
on `10dbcc0` 4 fail and on the head all 30 pass (`pq-5646-red-5`).

## Limits

- The kernel path is opt-in and is not wired into `run-pipeline.sh`. Which jobs set the two variables is a separate decision.
- The Python interpreter that starts the trampoline is trusted as before. The kernel runs only from the sealed memfd
  holding the hashed bytes; a swap of the file after the check changes nothing (`test_the_verified_bytes_are_the_bytes_that_run`).
- Bit parity depends on CPython 3.12+ summation. The bridge refuses older interpreters; the gate pins 3.12.
- Per-call cost is one child creation (Python startup) followed by a descriptor `execve` into the kernel. Python takes about 3.7 us per 20-sample row-draw (4.7 s / 1.28 M at 128 rows),
  so a call below roughly 4,000 row-draws loses to the Python loop (fixed cost 15 ms).

Receipts: `/mnt/shared/flux-jobs/pq-5646-{lock-1,check-6,check-10,check-11,decline-3,red-1,red-5,bench-1,bench-4,bench-5,regen-1}`.

## Review fixes (head after `edc3249f`)

An independent review of `edc3249f` found four faults; each was reproduced before it was fixed.
RED on the old tree: `pq-5646-red-2` / `-4` (`f63FuG1iMe7` lineage; 14 of 25 new tests fail on `edc3249f`, all 25 pass on the head).
(1) pin bound to executed bytes, symlink / FIFO / bare-name refusal; (2) configuration checked before input eligibility;
(3) strict validation of `ok` and `decline` replies, `NaN`/`Infinity` refused at parse; (4) `differential.py` counts `"ok"`
replies. For (4), job `pq-5646-decline-2` runs both differentials against a kernel that declines everything: the old one
exits 0, the new one exits 1.
