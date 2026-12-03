# pq-shipcard-rs: shipcard hashing before and after

Refs #5649. These numbers compare the Python shipcard hashing on `origin/main`
with the optional `rust/crates/pq-shipcard-rs` engine. All arms ran in one Flux
job on dl380g10 (Xeon Gold 6230, no SHA-NI), with 8 cores (16 logical CPUs,
`0-3,6-9,40-43,46-49`) and 10 GiB. No other job of this work ran at the same
time. `nproc` gave a budget of 16 engine threads; the engine starts at most one
worker per file, so 8 workers ran on the 8 containers. The "8 threads" rows are
that run; the "1 thread" rows set `PQ_SHIPCARD_RS_THREADS=1`.

| Item | Value |
|---|---|
| Base (before) | `b63c2554fd5cb67259b37e829bdfacceb51610f3` (`origin/main`) |
| Head (after) | `1a95bbac3868505ac72a32f14b3af934e2e3c719` (the engine code of the pushed branch) |
| Flux job | `f63pUgZ5751`, receipts `/mnt/shared/flux-jobs/pq-5649/bench-4/` |
| Engine binary SHA-256 | `499fdbd98e65554683d87f4b109fe719e893ce9733d2442fcd9e3f2b23e8b729`, the same as the check job |
| Artifact | 8 safetensors containers of 512 MiB, 64 tensors each, a 12 MiB tokenizer, a 20,000-group `quant_config.json`; 4,309,753,543 bytes |
| Page cache | warm: the payload reads every file once before the timed runs |
| Command | `rust/crates/pq-shipcard-rs/flux.sh bench`; `bench.py run API DIR` under `/usr/bin/time` |

Each row is the median of 3 runs. CPU is user plus system time. Peak RSS is
`/usr/bin/time` `%M`, the largest resident set of the Python process and the
engine it waits for. Each run includes Python start-up and the `shipcard`
import. The outputs of all arms are byte-identical in every run (`cmp`).

| API | Arm | Wall s | CPU s | Peak RSS MiB |
|---|---|---|---|---|
| `accepted_model_shas` | base | 0.85 | 0.85 | 53.5 |
| | head, engine off | 0.90 | 0.88 | 52.9 |
| | head, engine, 8 threads | 0.35 | 0.34 | 33.1 |
| | head, engine, 1 thread | 0.35 | 0.34 | 33.1 |
| `build_weight_content_manifest` | base | 14.56 | 14.53 | 39.9 |
| | head, engine off | 14.30 | 14.28 | 40.2 |
| | head, engine, 8 threads | 3.11 | 20.69 | 24.6 |
| | head, engine, 1 thread | 15.31 | 15.30 | 24.6 |
| `verify_safetensors_content_once` | base | 26.71 | 26.69 | 26.5 |
| | head, engine off | 26.96 | 26.92 | 27.1 |
| | head, engine, 8 threads | 6.31 | 41.45 | 24.6 |
| | head, engine, 1 thread | 31.43 | 31.27 | 24.6 |

Throughput on the 4.31 GB artifact (`verify` hashes each byte twice, for the
container and for its tensor):

| API | Base | Engine, 8 threads |
|---|---|---|
| `build_weight_content_manifest` | 296 MB/s | 1,386 MB/s (4.7x) |
| `verify_safetensors_content_once` | 161 MB/s | 683 MB/s (4.2x) |

## What the numbers say

- **The multi-file gain is parallelism.** One engine thread is 7% to 17%
  slower per byte than `hashlib` (`manifest` 15.31 s against 14.30 s;
  `verify` 31.43 s against 26.96 s). With 8 threads, wall time falls 4.3x to
  4.6x against the engine-off head, and CPU time rises 45% to 54%. No profiler
  was run, so this file does not attribute the extra CPU; the 8 workers shared
  8 physical cores with their hyperthread siblings. The speedup is bounded by
  the container count: an artifact with one container hashes on one thread.
- **`accepted_model_shas`: the cause is not separated.** The base hashes
  every auxiliary file and parses `quant_config.json` once per scope, three
  times in all; the engine reads each file once and parses JSON in Rust. No arm
  isolates the two. The rejected `sha2` build (below) shows that JSON cost
  dominates this arm on this artifact. One thread and 8 threads give the same
  time.
- **Peak RSS falls** by 20 MiB for `accepted`, 15 MiB for `manifest` and
  2 MiB for `verify`. No profiler was run, so this file does not attribute it.
- **The head with the engine off is the reference.** Its times stay within
  the run-to-run spread of the base.

## Other runs

- Flux job `f63MUWJc5cT` (`bench-2/`, engine `5d8ceba7…`, before the float
  tie fix) gave the same shape: `manifest` 15.50 s off against 3.16 s on,
  `verify` 30.87 s against 6.09 s, `accepted` 1.11 s against 0.38 s. It ran
  beside a 4-core check job of this work.
- Flux job `f63ZT3duY3H` (`bench-3/`) ran beside another check job of this
  work and is noisier (`manifest` 15.65 s against 3.66 s, `verify` 30.98 s
  against 6.91 s). It is not used above.

## The rejected first engine: RustCrypto `sha2`

The first build used `sha2` 0.10, whose x86 path without SHA-NI is portable
Rust. Flux job `f63Dt4mqA9D` (receipts `/mnt/shared/flux-jobs/pq-5649/bench-1/`,
same artifact and shape) measured it at 2.0x to 2.2x the CPU of `hashlib`
per byte (`manifest` 1 thread 33.29 s, `verify` 1 thread 68.22 s). With 8
threads it was faster on the wall (6.10 s and 11.69 s) but spent 2.4x to 2.5x
the CPU of the base, a loss in work per joule. A linear duplicate-key search in
the JSON reader also made the 20,000-key object quadratic (`accepted` 1.35 s
against the base 1.03 s). The head uses `ring`'s assembly SHA-256 and a key
index.

## Parity evidence

Flux job `f63dh13Wuv7` (receipts `/mnt/shared/flux-jobs/pq-5649/check-8/`) on
`1a95bbac3868505ac72a32f14b3af934e2e3c719`:

- `cargo fmt --check`, `cargo build --release --locked --offline`,
  `cargo clippy --all-targets -- -D warnings` (0 findings) and
  `cargo test --release` (7 passed).
- The 59 `tests/test_*.py` files that name `shipcard` pass with the engine off
  (1,681 passed, 11 skipped), on (1,682 passed, 10 skipped) and in compare mode
  (1,682 passed, 10 skipped). Compare mode compares the JSON text of both
  results.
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
- The documentation scanners (`test_architecture_doc`, `test_docs_staleness`,
  `test_docs_entrypoints`), `test_io_site_freeze` and
  `test_tensor_digest_owner_recipes_2638` pass (35 passed, 3 skipped), and so
  do the 46 whole-repository readers of the CI-speed census with the engine off
  (1,110 passed, 5 skipped).
- `tools/ci/static_checks.sh`, `tools/bazel/build_files.py --check` and
  `git merge-tree --write-tree` against the base all exit 0.
- RED: Flux job `f63BugzpmoV` ran the test-only commit `31111b0c7` and failed
  with `ImportError: cannot import name 'shipcard_rs'`.

## Not measured

No in-process profiler (`torch.profiler`, py-spy, `perf`) and no Netdata series
were recorded, so this file does not say where time goes inside a run. It does
not measure cold-cache reads, the arm64 Sparks or artifacts larger than 4.3 GB.
No Bazel (`bbrun`) run was made.
