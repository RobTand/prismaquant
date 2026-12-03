# pq-shipcard-rs: shipcard hashing before and after

Refs #5649. These numbers compare the Python shipcard hashing on `origin/main`
with the optional `rust/crates/pq-shipcard-rs` engine. All arms ran in one Flux
job on dl380g10 (2 × Xeon Gold 6230, no SHA-NI), with 8 cores (16 logical
CPUs, `20-27,60-67`) and 10 GiB. No other job of this work ran at the same
time; other tenants did (host columns below). `nproc` gave a budget of 16
engine threads; the engine starts at most one worker per file and no more than
its CPU affinity allows, so 8 workers ran on the 8 containers. The "8 threads"
rows are that run; the "1 thread" rows set `PQ_SHIPCARD_RS_THREADS=1`.

| Item | Value |
|---|---|
| Base (before) | `dbfba1140054b3626512728a10e3b26a055cd190` (`origin/main` when the job ran) |
| Head (after) | `42e9af4635ad37bce9c897a875572b0d4478ceeb` (the code of the pushed branch) |
| Flux job | `f65R2BRc9iX`, receipts `/mnt/shared/flux-jobs/pq-5649/bench-7/` |
| Engine binary SHA-256 | `e65dbf1b410c1258ff8c77cb09d8fa2db9817f1bf157f2a108eef6a1be751518`, the same as the check job |
| Artifact | 8 safetensors containers of 512 MiB, 64 tensors each, a 12 MiB tokenizer, a 20,000-group `quant_config.json`; 4,309,753,543 bytes |
| Page cache | warm: the payload reads every file once before the timed runs |
| Runner | `/mnt/shared/flux-jobs/pq-5649/runner.sh bench` (kept out of the repository); `rust/crates/pq-shipcard-rs/bench.py run API DIR` under `/usr/bin/time` |
| Summary | `/mnt/shared/flux-jobs/pq-5649/summarize.py bench-7` prints the table below from the receipts |

Wall and CPU (user plus system) are medians of 3 runs. Peak RSS is the
maximum over the 3 runs of `/usr/bin/time` `%M`, the largest resident set of
the Python process and the engine it waits for. Each run includes Python
start-up and the `shipcard` import. The outputs of all arms are
byte-identical in every run (`cmp`). The host columns are means of Netdata
series saved whole with `curl -o` (`bench-7/netdata/*.json`): `system.cpu`
and the two `cpu.powercap_intel_rapl_zone_package-*` charts at 1 s per
sample, `system.cpu_some_pressure` at 2 s. Each mean covers the seconds inside
that arm's three run windows (`bench/*.window`); "Samples" counts the 1 s
samples. They describe the whole host, not this job.

| API | Arm | Wall s | CPU s | Peak RSS MiB (max of 3) | Host CPU % | RAPL package power, W (sum of 2) | Samples |
|---|---|---|---|---|---|---|---|
| `accepted_model_shas` | base | 0.96 | 0.95 | 53.5 | 63.4 | 237.9 | 2 |
| | head, engine off | 0.96 | 0.94 | 53.6 | 61.9 | 236.1 | 3 |
| | head, engine, 8 threads | 0.43 | 0.43 | 33.1 | 67.3 | 238.1 | 2 |
| | head, engine, 1 thread | 0.47 | 0.46 | 33.1 | 58.1 | 229.8 | 1 |
| `build_weight_content_manifest` | base | 16.69 | 16.66 | 40.4 | 66.0 | 240.3 | 51 |
| | head, engine off | 17.01 | 17.00 | 41.1 | 66.8 | 240.1 | 51 |
| | head, engine, 8 threads | 3.24 | 21.85 | 27.2 | 72.2 | 240.0 | 10 |
| | head, engine, 1 thread | 18.12 | 18.09 | 27.3 | 65.2 | 237.2 | 55 |
| `verify_safetensors_content_once` | base | 31.75 | 31.72 | 26.7 | 63.2 | 238.7 | 97 |
| | head, engine off | 32.69 | 32.64 | 27.9 | 65.0 | 241.2 | 96 |
| | head, engine, 8 threads | 6.35 | 42.58 | 26.6 | 71.7 | 243.5 | 18 |
| | head, engine, 1 thread | 34.14 | 34.06 | 27.2 | 65.4 | 240.9 | 107 |

Throughput on the 4.31 GB artifact (`verify` hashes each byte twice, for the
container and for its tensor):

| API | Base | Engine, 8 threads |
|---|---|---|
| `build_weight_content_manifest` | 258 MB/s | 1,330 MB/s (5.2x) |
| `verify_safetensors_content_once` | 136 MB/s | 679 MB/s (5.0x) |

## Profiles

Each arm ran once more after the timed window under `cProfile`
(`bench-7/profile/<arm>.<api>.pstats` and `.txt`, top 15 by own time); the
engine arms also set `PQ_SHIPCARD_RS_PROFILE=1`, and the engine wrote its own
phase timings (`bench-7/profile/<arm>.<api>.engine`).

- **`verify`, base:** 32.18 s in all, of which 29.77 s is
  `_hashlib.HASH.update` (8,208 calls) and 2.01 s is `posix.read`. Hashing is
  the cost.
- **`verify`, engine with 8 threads:** the Python process spends 6.86 s of
  7.19 s in `select.poll`, waiting for the engine. The 8 workers were busy
  48.54 s in all over a 6.86 s parallel phase; one worker alone was busy
  36.42 s. The same bytes cost 33% more worker time on 8 workers than on one
  (`manifest`: 22.71 s against 18.79 s, +21%). The profile does not say
  whether memory bandwidth, the hyperthread siblings or the other tenants took
  that time.
- **`accepted`, base:** of 0.92 s, JSON decoding takes 0.42 s
  (`json.decoder.raw_decode`, including 0.16 s in the strict reader's
  duplicate-key hook, 120,009 calls), `iterencode` takes 0.15 s, and file
  hashing (`HASH.update`) 0.12 s. JSON work is most of the Python cost of this
  arm. The engine also reads each file once instead of three times, so these
  profiles do not isolate the JSON share of the gain.
- **`accepted`, engine:** the engine runs for 0.22 s, of which hashing is
  0.07 s; the rest is the walk and the JSON reading and writing.
- **Engine verification on each call** (`shipcard_rs.shipcard_engine`: reread the
  binary through `O_NOFOLLOW` descriptors, hash it, check the pin, seal it on
  first use) costs 7.4 ms to 10.5 ms per call, of which reading the binary is
  0.9 ms to 1.3 ms.

## What the numbers say

- **The multi-file gain is parallelism.** One engine thread is about as fast
  per byte as `hashlib`: `manifest` 18.12 s against 17.01 s and `verify`
  34.14 s against 32.69 s, both within the run-to-run spread of earlier runs
  on this shared host. With 8 threads, wall time falls 5.2x (`manifest`) and
  5.1x (`verify`) against the engine-off head, and CPU time rises 29% and 30%.
  The speedup is bounded by the container count: an artifact with one
  container hashes on one thread.
- **Host telemetry.** Package power summed over both packages was 230 W to
  244 W in every arm, and host CPU use was 58% to 72%. These series do not
  isolate this job, so this file makes no energy or work-per-joule claim.
- **Peak RSS** falls by 20 MiB for `accepted` and 13 MiB for `manifest`, and
  is unchanged for `verify` (26.6 MiB against 26.7 MiB).
- **Per-call verification:** it adds 7 ms to 10 ms per call (profile above).
  The `bench-7` timings stay in the range of the previous engine's run
  (`bench-6`, `f64q2a4rbsm`, engine `9d9d4c31…`): 3.24 s against 3.40 s
  (`manifest`), 6.35 s against 5.99 s (`verify`) and 0.43 s against 0.50 s
  (`accepted`). Two jobs on a shared host do not prove the absence of a
  regression; they show none larger than the spread between runs.
- **The head with the engine off is the reference.** Its times stay within
  the run-to-run spread of the base.

## Other runs

| Flux job | Receipts | Engine | Note |
|---|---|---|---|
| `f64q2a4rbsm` | `bench-6/` | `9d9d4c31…` | Before the per-call verification: `manifest` 14.67 s off against 3.40 s on, `verify` 30.31 s against 5.99 s. |
| `f64hMe7uqMR` | `bench-5/` | `9d9d4c31…` | Its `base` profiles imported the head checkout (`python -m` puts the working directory first), so they are not used. |
| `f63pUgZ5751` | `bench-4/` | `499fdbd9…` | Before the first review: `manifest` 14.30 s against 3.11 s, `verify` 26.96 s against 6.31 s. |
| `f63Dt4mqA9D` | `bench-1/` | `sha2` | The rejected first engine (below). |

## The rejected first engine: RustCrypto `sha2`

The first build used `sha2` 0.10, whose x86 path without SHA-NI is portable
Rust. Flux job `f63Dt4mqA9D` measured it at 2.0x to 2.2x the CPU time of
`hashlib` per byte (`manifest` 1 thread 33.29 s, `verify` 1 thread 68.22 s);
with 8 threads it spent 2.4x to 2.5x the CPU time of the base. A linear
duplicate-key search in the JSON reader also made the 20,000-key object
quadratic. The head uses `ring`'s assembly SHA-256 and a key index.

## Parity evidence

Flux job `f65BKUH9A1V` (receipts `/mnt/shared/flux-jobs/pq-5649/check-15/`) on
`42e9af4635ad37bce9c897a875572b0d4478ceeb`, with a job-local
`CARGO_TARGET_DIR`:

- `cargo fmt --check`, `cargo build --release --locked --offline`,
  `cargo clippy --all-targets -- -D warnings` (0 findings) and
  `cargo test --release --locked` (9 passed).
- A thread probe asked the engine for 256 workers on 64 files: 8 `clone`
  calls under `strace -f` with `nproc` 8.
- The 59 `tests/test_*.py` files that name `shipcard` pass with the engine off
  (1,714 passed, 13 skipped), pinned on (1,717 passed, 10 skipped) and in
  compare mode (1,717 passed, 10 skipped). Compare mode compares the JSON text
  of both results.
- The randomized differential suite
  (`tests/test_shipcard_rs.py::test_randomized_differential_parity`, seed 5649)
  made 10,000 random artifact trees, 40% of them clean trees with 300 random
  finite doubles and escape-heavy strings each. It ran 11 public calls on each
  tree with the engine off and on and compared the JSON text of each result,
  or the exception type and message: 110,000 comparisons, all equal. A
  comparison proves the engine only where the engine answered:

  | Call | Engine answered | Engine declined, reference answered | Engine declined, reference refused | Refused before the engine |
  |---|---|---|---|---|
  | `compute_model_sha` (8 flag sets) | 35,056 | 2,472 | 42,472 | 0 |
  | `accepted_model_shas` | 4,382 | 309 | 5,309 | 0 |
  | `build_weight_content_manifest` | 8,944 | 0 | 315 | 741 |
  | `verify_safetensors_content_once` | 5,523 | 0 | 4,477 | 0 |
  | All | 53,905 | 2,781 | 52,573 | 741 |

  The suite found one real defect on the way: `1654333496277095.2` is exactly
  halfway between two 17-digit decimals, and Rust's shortest formatting chose
  the odd one. The engine now breaks such ties to even, as CPython does.
- The engine-gated tests pass: the interpreter's integer digit limit and
  symlinked roots match the reference; the engine exits 2 on any argument
  (including a non-UTF-8 one) and on a digit limit wider than `usize`, exits 1
  when stdout is `/dev/full`, and declines a root with a trailing slash.
- The documentation and BUILD scanners (`test_architecture_doc`,
  `test_docs_staleness`, `test_docs_entrypoints`, `test_bazel_build_files`),
  `test_io_site_freeze` and `test_tensor_digest_owner_recipes_2638` pass
  (100 passed, 3 skipped), and so do the 46 whole-repository readers of the
  CI-speed census with the engine off (1,110 passed, 5 skipped).
- `tools/ci/static_checks.sh`, `tools/bazel/build_files.py --check` and
  `git merge-tree --write-tree` against the base all exit 0.
- Every test file that uses `io_buffers.SealedBuffer` passes on the same
  revision (Flux `f65DnSh23Yj`, `iobuf-2/`: 144 passed, 3 skipped; Flux
  `f65DigCDtf9`, `iobuf-1/`: 47 passed, 3 skipped).

## RED runs

Each RED run checked out the reviewed revision, replaced
`tests/test_shipcard_rs.py` with the new one and changed no behaviour: the
runner appends only the names the new tests call (`PIN`, then `engine` and an
argument adapter for `native_or_reference`).

- **First review, on `39d3bbf5f0dcc495bceace9515d749156247a6e9`** (Flux
  `f64G2XDqmcb`, `red-4/`): 25 failed (13 of 19 reply-contract rows, 11 of 12
  configuration rows, the digit-limit test). The FIFO test was still blocked
  after 120 s (exit 124), and the thread probe counted 64 `clone` calls with
  `nproc` 4.
- **Second review, on `1bdce65f22aa7df0a14b859da086470d078c763b`** (Flux
  `f65BSSDoUQo`, `red-6/`): 20 failed. They are the 3 new manifest
  `schema`/`algorithm` rows, all 14 configuration rows (the entry point looked
  at its input before the engine configuration), the same-stat byte swap
  (the cached binary ran), the effective-ID permission check, the interrupt
  raised inside a close, and the engine CLI test. The interrupt rows at an
  open, at `fstat` and at the duplicate passed on the old code with this
  test's injection points.

## Not measured

No `perf` profile of the engine: `perf_event_paranoid` is 4 on dl380g10, so
the engine's own phase timings stand in for it. This file does not measure
cold-cache reads, the arm64 Sparks or artifacts larger than 4.3 GB. No Bazel
(`bbrun`) run was made.
