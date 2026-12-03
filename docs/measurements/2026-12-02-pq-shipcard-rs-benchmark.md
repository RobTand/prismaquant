# pq-shipcard-rs: shipcard hashing before and after

Refs #5649. These numbers compare the Python shipcard hashing on `origin/main`
with the optional `rust/crates/pq-shipcard-rs` engine. All arms ran in one Flux
job on dl380g10 (Xeon Gold 6230, no SHA-NI), with 8 cores (16 logical CPUs,
`0-7,40-47`) and 10 GiB. `nproc` gave a budget of 16 engine threads; the
engine starts at most one worker per file, so 8 workers ran on the 8
containers. The "8 threads" rows are that run; the "1 thread" rows set
`PQ_SHIPCARD_RS_THREADS=1`.

| Item | Value |
|---|---|
| Base (before) | `b63c2554fd5cb67259b37e829bdfacceb51610f3` (`origin/main`) |
| Head (after) | `a5c96f8028bbb8a5eb3f5461d0f45a8272a437d0` |
| Flux job | `f63MUWJc5cT`, receipts `/mnt/shared/flux-jobs/pq-5649/bench-2/` |
| Engine binary SHA-256 | `5d8ceba78f8d6359772a880bdaa5368e509212885a922aa22d2833d1a08d679f` |
| Artifact | 8 safetensors containers of 512 MiB, 64 tensors each, a 12 MiB tokenizer, a 20,000-group `quant_config.json`; 4,309,753,543 bytes |
| Page cache | warm: the payload reads every file once before the timed runs |
| Command | `rust/crates/pq-shipcard-rs/flux.sh bench`; `bench.py run API DIR` under `/usr/bin/time` |

Each row is the median of 3 runs. CPU is user plus system time. Peak RSS is
`/usr/bin/time` `%M`, the largest resident set of the Python process and the
engine it waits for. Each run includes Python start-up and the `shipcard`
import. The outputs of all arms are byte-identical in every run (`cmp`).

| API | Arm | Wall s | CPU s | Peak RSS MiB |
|---|---|---|---|---|
| `accepted_model_shas` | base | 0.90 | 0.89 | 52.8 |
| | head, engine off | 1.11 | 1.10 | 52.7 |
| | head, engine, 8 threads | 0.38 | 0.38 | 33.1 |
| | head, engine, 1 thread | 0.39 | 0.39 | 33.1 |
| `build_weight_content_manifest` | base | 17.08 | 16.97 | 40.4 |
| | head, engine off | 15.50 | 15.45 | 40.1 |
| | head, engine, 8 threads | 3.16 | 20.03 | 24.1 |
| | head, engine, 1 thread | 17.15 | 17.07 | 24.5 |
| `verify_safetensors_content_once` | base | 32.30 | 32.18 | 26.1 |
| | head, engine off | 30.87 | 30.76 | 26.4 |
| | head, engine, 8 threads | 6.09 | 42.53 | 24.1 |
| | head, engine, 1 thread | 34.65 | 34.49 | 24.5 |

Throughput on the 4.31 GB artifact (`verify` hashes each byte twice, for the
container and for its tensor):

| API | Base | Engine, 8 threads |
|---|---|---|
| `build_weight_content_manifest` | 252 MB/s | 1,364 MB/s (5.4x) |
| `verify_safetensors_content_once` | 133 MB/s | 708 MB/s (5.3x) |

## What the numbers say

- **The multi-file gain is parallelism.** One engine thread runs at about the
  speed of `hashlib` (`manifest` 17.15 s against 15.50 s; `verify` 34.65 s
  against 30.87 s), so the per-byte rate is 0.9x to 1.0x of OpenSSL. With 8
  threads, wall time falls 4.9x to 5.1x, and CPU time rises 30% to 38%. The
  speedup is bounded by the container count: an artifact with one container
  hashes on one thread.
- **`accepted_model_shas`: the cause is not separated.** The base hashes
  every auxiliary file and parses `quant_config.json` once per scope, three
  times in all; the engine reads each file once and parses JSON in Rust. No arm
  isolates the two. The rejected `sha2` build (below) shows that JSON cost
  dominates this arm on this artifact. One thread and 8 threads give the same
  time.
- **Peak RSS falls** by 16 to 20 MiB for `accepted` and `manifest` and by
  2 MiB for `verify`. No profiler was run, so this file does not attribute it.
- **The head with the engine off is the reference.** Its times stay within the
  run-to-run spread of the base (for example `accepted` base runs were 1.38,
  0.90 and 0.86 s).

## The rejected first engine: RustCrypto `sha2`

The first build used `sha2` 0.10, whose x86 path without SHA-NI is portable
Rust. Flux job `f63Dt4mqA9D` (receipts `/mnt/shared/flux-jobs/pq-5649/bench-1/`,
same artifact and shape) measured it at 2.0x to 2.2x the CPU of `hashlib`
per byte (`manifest` 1 thread 33.29 s, `verify` 1 thread 68.22 s). With 8
threads it was faster on the wall (6.10 s and 11.69 s) but spent 2.4x to 2.5x
the CPU of the base, a loss in work per joule. A linear duplicate-key search in
the JSON reader also made the 20,000-key object quadratic (`accepted` 1.35 s
against the base 1.03 s). The head uses `ring`'s assembly SHA-256 and a key
index; both changes are in this table.

## Parity evidence

Flux job `f63MQPe5hNo` (receipts `/mnt/shared/flux-jobs/pq-5649/check-5/`) on
the head:

- `cargo fmt --check`, `cargo build --release --locked --offline`,
  `cargo clippy --all-targets -- -D warnings` (0 findings) and
  `cargo test --release` (7 passed).
- The 59 `tests/test_*.py` files that name `shipcard` pass with the engine off
  (1,678 passed, 11 skipped), on (1,679 passed, 10 skipped) and in compare mode
  (1,679 passed, 10 skipped).
- The randomized differential suite
  (`tests/test_shipcard_rs.py::test_randomized_differential_parity`, seed 5649)
  made 2,000 random artifact trees and compared 11 public calls on each with the
  engine off and on: 22,000 comparisons of results, exception types and
  messages, all equal. The engine served 685 of the 2,000 identity requests and
  declined the others (symlinks, FIFOs, publication stages, nonfinite JSON and
  similar inputs), which the reference then answered.
- `tools/ci/static_checks.sh`, `tools/bazel/build_files.py --check` and
  `git merge-tree --write-tree` against the base all exit 0.
- RED: Flux job `f63BugzpmoV` ran the test-only commit `31111b0c7` and failed
  with `ImportError: cannot import name 'shipcard_rs'`.

## Not measured

No in-process profiler (`torch.profiler`, py-spy, `perf`) and no Netdata series
were recorded, so this file does not say where time goes inside a run. It does
not measure cold-cache reads, the arm64 Sparks or artifacts larger than 4.3 GB.
