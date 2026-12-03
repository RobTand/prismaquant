# pq-shipcard-rs: shipcard hashing before and after

Refs #5649. These numbers compare the Python shipcard hashing on `origin/main`
with the optional `rust/crates/pq-shipcard-rs` engine. All arms ran in one Flux
job on dl380g10 (2 × Xeon Gold 6230, no SHA-NI), with 8 cores (16 logical
CPUs, `0-7,40-47`) and 10 GiB. No other job of this work ran at the same time,
but the host was shared: Netdata shows it 60% to 81% busy and both CPU
packages near 240 W during the runs (table below). `nproc` gave a budget of 16
engine threads; the engine starts at most one worker per file and no more than
its CPU affinity allows, so 8 workers ran on the 8 containers. The "8 threads"
rows are that run; the "1 thread" rows set `PQ_SHIPCARD_RS_THREADS=1`.

| Item | Value |
|---|---|
| Base (before) | `6c0016a95806252508bbe702353f237af8bfffd2` (`origin/main`) |
| Head (after) | `4b08038435bdc085992f02449213f49093371cc5` (the engine code of the pushed branch) |
| Flux job | `f64q2a4rbsm`, receipts `/mnt/shared/flux-jobs/pq-5649/bench-6/` |
| Engine binary SHA-256 | `9d9d4c3168e76925d9c6665f50d464e94e9a622dd193ceb487ee30556df56c03`, the same as the check job |
| Artifact | 8 safetensors containers of 512 MiB, 64 tensors each, a 12 MiB tokenizer, a 20,000-group `quant_config.json`; 4,309,753,543 bytes |
| Page cache | warm: the payload reads every file once before the timed runs |
| Runner | `/mnt/shared/flux-jobs/pq-5649/runner.sh bench` (kept out of the repository); `rust/crates/pq-shipcard-rs/bench.py run API DIR` under `/usr/bin/time` |
| Summary | `/mnt/shared/flux-jobs/pq-5649/summarize.py bench-6` prints the table below from the receipts |

Each row is the median of 3 runs. CPU is user plus system time. Peak RSS is
`/usr/bin/time` `%M`, the largest resident set of the Python process and the
engine it waits for. Each run includes Python start-up and the `shipcard`
import. The outputs of all arms are byte-identical in every run (`cmp`). The
host columns are means of the per-second Netdata series
(`bench-6/netdata/*.json`, saved whole with `curl -o`) over the seconds inside
that arm's three run windows (`bench/*.window`); they describe the whole host,
not this job.

| API | Arm | Wall s | CPU s | Peak RSS MiB | Host CPU % | RAPL W, both packages | Samples |
|---|---|---|---|---|---|---|---|
| `accepted_model_shas` | base | 1.01 | 0.89 | 53.8 | 60.5 | 235.9 | 3 |
| | head, engine off | 1.16 | 0.89 | 53.0 | 63.2 | 241.5 | 3 |
| | head, engine, 8 threads | 0.50 | 0.38 | 33.1 | 69.9 | 242.8 | 2 |
| | head, engine, 1 thread | 0.40 | 0.39 | 33.1 | n/a | n/a | 0 |
| `build_weight_content_manifest` | base | 17.44 | 15.79 | 39.8 | 66.1 | 239.0 | 85 |
| | head, engine off | 14.67 | 14.64 | 41.6 | 67.2 | 243.0 | 64 |
| | head, engine, 8 threads | 3.40 | 22.74 | 26.5 | 80.6 | 249.1 | 10 |
| | head, engine, 1 thread | 18.57 | 18.52 | 27.1 | 75.0 | 243.2 | 58 |
| `verify_safetensors_content_once` | base | 31.00 | 30.90 | 26.7 | 69.7 | 239.6 | 89 |
| | head, engine off | 30.31 | 30.24 | 27.3 | 70.8 | 244.2 | 90 |
| | head, engine, 8 threads | 5.99 | 38.74 | 27.2 | 66.8 | 240.5 | 18 |
| | head, engine, 1 thread | 33.64 | 30.30 | 27.2 | 62.1 | 230.7 | 106 |

Throughput on the 4.31 GB artifact (`verify` hashes each byte twice, for the
container and for its tensor):

| API | Base | Engine, 8 threads |
|---|---|---|
| `build_weight_content_manifest` | 247 MB/s | 1,268 MB/s (5.1x) |
| `verify_safetensors_content_once` | 139 MB/s | 719 MB/s (5.2x) |

## Profiles

Each arm ran once more after the timed window under `cProfile`
(`bench-6/profile/<arm>.<api>.pstats` and `.txt`, top 15 by own time); the
engine arms also set `PQ_SHIPCARD_RS_PROFILE=1`, and the engine wrote its own
phase timings (`bench-6/profile/<arm>.<api>.engine`).

- **`verify`, base:** 24.96 s in all, of which 23.26 s is
  `_hashlib.HASH.update` (8,208 calls) and 1.43 s is `posix.read`. Hashing is
  the cost; reading from the warm page cache is small.
- **`verify`, engine with 8 threads:** the Python process spends 4.89 s of
  5.45 s in `select.poll`, waiting for the engine. The engine's 8 workers were
  busy 31.34 s in all over a 4.89 s parallel phase; one worker alone was busy
  24.56 s. The same bytes therefore cost 28% more worker time on 8 workers
  than on one. The same holds for `manifest` (17.3 s against 13.2 s, +31%).
  The profile cannot say whether memory bandwidth, the hyperthread siblings
  or the other tenants (60% to 81% host CPU) took that time.
- **`accepted`, base:** of 1.44 s, JSON decoding takes 0.75 s
  (`json.decoder.raw_decode`, including 0.41 s in the strict reader's
  duplicate-key hook `_pairs`, 120,009 calls), and `iterencode` takes 0.19 s.
  File hashing (`HASH.update`) takes 0.11 s. **The `accepted` gain is from
  JSON work, not from reading each file once.**
- **`accepted`, engine:** the engine runs for 0.29 s, of which hashing
  is 0.05 s; the rest is the walk and the JSON reading and writing.

## What the numbers say

- **The multi-file gain is parallelism.** One engine thread is about as fast
  per byte as `hashlib` (within the run-to-run spread on this shared host:
  `manifest` 18.57 s against 14.67 s, `verify` 33.64 s against 30.31 s). With
  8 threads, wall time falls 4.3x (`manifest`) and 5.1x (`verify`) against
  the engine-off head, and CPU time rises 55% and 28%. The speedup is bounded
  by the container count: an artifact with one container hashes on one
  thread.
- **No energy claim.** Package power stayed between 231 W and 249 W in every
  arm, because the host was busy with other work. The series cannot separate
  this job's energy, so this file makes no work-per-joule claim, in favour of
  either engine.
- **Peak RSS** falls by 21 MiB for `accepted` and 13 MiB for `manifest`, and
  does not change for `verify` (27.2 MiB against 26.7 MiB).
- **The head with the engine off is the reference.** Its times stay within
  the run-to-run spread of the base.

## Other runs

| Flux job | Receipts | Engine | Note |
|---|---|---|---|
| `f64hMe7uqMR` | `bench-5/` | `9d9d4c31…` | Same shape (`manifest` 17.66 s off against 3.80 s on, `verify` 34.76 s against 6.80 s), host 79% to 89% busy. Its `base` profiles imported the head checkout (`python -m` puts the working directory first), so they are not used. |
| `f63pUgZ5751` | `bench-4/` | `499fdbd9…` | Before the review fixes: `manifest` 14.30 s against 3.11 s, `verify` 26.96 s against 6.31 s. |
| `f63Dt4mqA9D` | `bench-1/` | `sha2` | The rejected first engine (below). |

## The rejected first engine: RustCrypto `sha2`

The first build used `sha2` 0.10, whose x86 path without SHA-NI is portable
Rust. Flux job `f63Dt4mqA9D` measured it at 2.0x to 2.2x the CPU time of
`hashlib` per byte (`manifest` 1 thread 33.29 s, `verify` 1 thread 68.22 s);
with 8 threads it spent 2.4x to 2.5x the CPU time of the base. A linear
duplicate-key search in the JSON reader also made the 20,000-key object
quadratic. The head uses `ring`'s assembly SHA-256 and a key index.

## Parity evidence

Flux job `f64UmZVCwR1` (receipts `/mnt/shared/flux-jobs/pq-5649/check-13/`) on
`4b08038435bdc085992f02449213f49093371cc5`, with a job-local
`CARGO_TARGET_DIR`:

- `cargo fmt --check`, `cargo build --release --locked --offline`,
  `cargo clippy --all-targets -- -D warnings` (0 findings) and
  `cargo test --release --locked` (9 passed).
- A thread probe asked the engine for 256 workers on 64 files: 8 `clone`
  calls under `strace -f` with `nproc` 8.
- The 59 `tests/test_*.py` files that name `shipcard` pass with the engine off
  (1,703 passed, 12 skipped), pinned on (1,705 passed, 10 skipped) and in
  compare mode (1,705 passed, 10 skipped). Compare mode compares the JSON text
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
- `test_engine_matches_interpreter_digit_limit_and_symlinked_roots` passes:
  with `sys.set_int_max_str_digits(640)` a 700-digit integer is refused the
  same way with the engine on and off, and a root reached through a symlink
  (with and without a trailing slash) gives the reference's result.
- The documentation and BUILD scanners (`test_architecture_doc`,
  `test_docs_staleness`, `test_docs_entrypoints`, `test_bazel_build_files`),
  `test_io_site_freeze` and `test_tensor_digest_owner_recipes_2638` pass
  (100 passed, 3 skipped), and so do the 46 whole-repository readers of the
  CI-speed census with the engine off (1,110 passed, 5 skipped).
- `tools/ci/static_checks.sh`, `tools/bazel/build_files.py --check` and
  `git merge-tree --write-tree` against the base all exit 0.

RED: Flux job `f64G2XDqmcb` (`red-4/`) ran the review's findings against
`39d3bbf5f0dcc495bceace9515d749156247a6e9` with the new
`tests/test_shipcard_rs.py`; the only change to that old code was the module
constant `PIN`, which the tests name. 25 tests failed: 13 of the 19
reply-contract rows (the 6 that pass describe behaviour the old bridge already
had), 11 of the 12 configuration rows, and the digit-limit test (the engine
answered where the reference refused, `Exceeds the limit (640 digits)`). The
FIFO test was still blocked after 120 s (exit 124), and the thread probe
counted 64 `clone` calls with `nproc` 4.

## Not measured

No `perf` profile of the engine: `perf_event_paranoid` is 4 on dl380g10, so
the engine's own phase timings stand in for it. This file does not measure
cold-cache reads, the arm64 Sparks or artifacts larger than 4.3 GB. No Bazel
(`bbrun`) run was made.
