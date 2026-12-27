# prismaquant runtime flags

Stage A local-output opt-in (PQ #928; native declaration since slice 4e, 2026-11-09):
the produced output spool is declared by the launch-bound produced declaration
(`declaration['spool'] = {root, max_bytes}`), never by environment. The retired
produced-spool environment names are refused in a container spec. The root names
local disk and the positive byte ceiling bounds one owner's pending export groups
(32 GiB is the proposed campaign setting, not additional RAM demand). The container
must expose the same root at the same writable host/container path;
`ProducedOutputSpool` refuses construction ("explicit provisioned host-local spool
root required") when the root is not an existing canonical host-local directory.
Unset means the original direct canonical writer. This option changes output
placement before commit, not scientific partitioning or read-tier authorization.


*Reconciled against code 2026-07-30 (branch `claude/docs-consolidation`);
citations and live/dead status re-verified 2026-08-02 against `main` @ v0.6.0.*
The 2026-08-02 pass retired the L2/L3 knobs the 2026-07-30 wall had left in the
live tables (§9.1) and re-resolved every `file.py:NNN` in this document that
pointed past its file's EOF — the split moved the L3 half of
`kl_measurement.py` into `archive/l3_propagated_2026-07-30/` and the citations
were never re-anchored.
*2026-11-13 (#3448): the probe Fisher rows are removed (`PRISMAQUANT_PROBE_MARGINALS`,
the deferred-Fisher, probe-context, KV-shared-Fisher, sum-square packed-Fisher and
FISHER_CAP flags, `PRODUCTION_RENDER_COST_*`). No other row re-verified on that pass.*
*2026-09-20: §1 gains `PRISMAQUANT_DEV_PROGRESS_STAMP` and the
`PRISMAQUANT_DEV_MODE` row is corrected to it — per-progress-record dev stamps
are OPT-IN (PR #826/#828), so a default dev run's durable-unit commits carry
the certified six-field record and pay no sealing ceremony. Certified mode and
the run-level `dev_uncertified` identity in `results.json` are unchanged. No
other row re-verified on that pass.*
*2026-09-20: the `PRISMAQUANT_DEV_MODE` row (§1) gains the dev-mode
merged-checkpoint seal skip (#833) — policy on an existing variable, not a new
one. No other row re-verified on that pass.*
*2026-09-23: §4 gains `PRISMAQUANT_BF16_REDUCED_PRECISION_REDUCTION`
(PQ #1028), the launch setting for the bf16 reduced-precision reduction flag.
No other row re-verified on that pass.*
*2026-09-24: the `PRISMAQUANT_DEV_MODE` row (§1) flips its default (PQ #1147):
dev mode unless the variable is exactly `0`. Every run-gate seal on the
campaign path goes through `dev_mode.seal_check`. The
`PRISMAQUANT_DEV_PROGRESS_STAMP` row follows it. No other row re-verified on
that pass.*
*2026-11-09 (slice4b): the `PRISMAQUANT_DEV_PROGRESS_STAMP` row is removed with the retired progress-stamp module; progress is a local log only. `PRISMAQUANT_JOINT_PROGRESS_INTERVAL_S` now accepts finite positive seconds. No other row re-verified on that pass.*
*2026-09-23: §4 gains `PRISMAQUANT_STAGE_A_KERNEL_PROFILE` (#899) and
`PRISMAQUANT_STAGE_B_KERNEL_PROFILE` (PQ #1029), the opt-ins for the kernel-time
profiler sessions. No other row re-verified on that pass.*
*2026-09-26: §4 gains `PRISMAQUANT_STAGE_B_PASS_PROFILE` /
`PRISMAQUANT_STAGE_B_PASS_PROFILE_SPEC` (PQ #1269), with the `render=` window
profile (PQ #1348). No other row re-verified on that pass.*
*2026-09-24: §4 gains `PRISMAQUANT_STAGE_B_KDA_KERNEL` (PQ #1199), the launch
setting that runs a KDA target layer's Stage B capture passes on the
`kda_gram_v1` Triton kernel. No other row re-verified on that pass.*
*2026-09-25: the `PRISMAQUANT_STAGE_B_KDA_KERNEL` row (§4) flips its default
(PQ #1252): unset runs `kda_gram_v1` in kernel mode on a model with KDA
attention, a band-serial consumer follows its producer's mode, and
`fallback` reproduces the old unset rows. The row also catches up with PQ
#1214's kernel mode, which runs chain rolls and band-serial producers on the
kernel. No other row re-verified on that pass.*
Method: AST + literal sweep of `os.environ` / `os.getenv` / `_env_flag` /
`_env_int` / `_env_flag_enabled` / registry `*_env=` parameters / `pq_env_*`
across `prismaquant/`, `tools/`, `scripts/`, `pipeline.py`, and the separately
versioned serving runtime at the pinned commit
(excluding `archive/`, `fp8/`, `scratch/`, `tests/`, worktrees). Every row cites
its reading `file:line`; when a flag has several readers the row cites the one
that decides behaviour and notes the others.

## 0. Calibration corpus (`DATASET`, `PRISMAQUANT_CALIBRATION_DIR`)

Calibration corpora are **built, not vendored** — the repo ships the builder,
not the bytes, because the corpora are large and the mix is a methodological
choice a user should make deliberately.

| var | default | meaning |
|---|---|---|
| `PRISMAQUANT_CALIBRATION_DIR` | `<repo>/calibration` | where corpora live |
| `DATASET` | `$PRISMAQUANT_CALIBRATION_DIR/diverse-v1.jsonl` | probe/cost/render calibration |
| `EXPERT_GATE_DATASET` | `$PRISMAQUANT_CALIBRATION_DIR/xdom-gate-v1.jsonl` | MoE-only cross-domain GPTQ-vs-RTN gate corpus; must be DISJOINT from `DATASET`; set empty for the historical same-corpus gate |
| `VALIDATED_FRONTIER_DATASET` | `$DATASET` | Held-out KL selection corpus. For an independent corpus, set `VALIDATED_FRONTIER_SKIP_CALIB=0`. This assumes corpus independence. It does not prove it. A shared local corpus uses the consumed-position bound (`pipeline.held_out_calibration_skip`). |

`DATASET` accepts three things (`calibration_data.load_calibration`): a local
`.jsonl` (rows of `{"text": ...}` or `{"messages": [...]}`), a local `.txt`
(one sample per line), or a HuggingFace dataset id.

Build the default corpus with:

```bash
python tools/build_diverse_calibration.py \
  --tokenizer <model dir or HF id> \
  --output "$PRISMAQUANT_CALIBRATION_DIR/diverse-v1.jsonl"
```

It is a 40/20/20/20 prose/code/math/multilingual mix drawn from public HF
datasets at pinned revisions, with a manifest as its first row, so it
regenerates reproducibly on any machine. `--tokenizer` is required: rows are
built to a token budget, so a corpus is only reusable across models whose
tokenizers agree.

**A local path that does not exist now fails immediately** and says so. It
previously fell through to the HuggingFace loader, which reported
`Dataset '/home/.../diverse-v1.jsonl' doesn't exist on the Hub or cannot be
accessed` — an error naming a filesystem path as a dataset id, which reads as
"you failed to download something" when in fact nothing is downloadable.
There is no `xdom-gate-v1` builder in the repo yet; on a dense model that
corpus is unused, and on MoE set `EXPERT_GATE_DATASET` to your own disjoint
corpus (or empty, accepting the weaker same-corpus gate).

All performance-critical paths can be tuned at runtime via env vars.
Most proven probe/cost/export flags default ON and exist mostly for opt-out /
debugging. CUDA graph flags are different: assignment-KL graph capture defaults
to `auto` because small one-shot calibration batches do not amortize capture
cost, so it graphs only when the same key is expected to run at least
`*_MIN_CALLS` times. Set the env var to `"1"` to force a graph path for
benchmarking, or `"0"` (also `"false"`, `"no"`, etc.) to disable it. (The L3
and coord-descent graph selectors that used to be described here retired with
their subsystem — §9.1.)

Three consumer families share the `PRISMAQUANT_*` namespace and are separated
below: the **build pipeline** (probe/cost/render/export, §1–§4), the **CB build
render plumbing** (§5 — its lane was retired 2026-09-02), and the **serving
plugin** flags (§7), which run inside vLLM
and never sees a build flag.

## 1. Probe + cost flags

| env var | default | read at | what it does |
|---|---|---|---|
| `PRISMAQUANT_DEV_MODE` | unset (**dev mode**, since PQ #1147) | the switch: `prismaquant/dev_mode.py` (`dev_mode_enabled`, the one definition; `seal_check`, the one seal helper); the seals: the projection-backend runtime qualification (`joint_projection_backend._require_runtime`), `aura_cost`'s checkpoint identity, and the selected-capture/source/paired consumers' recorded-versus-running metadata (PQ #2302) | **Rob, 2026-09-24: "All sealing should be disabled until further notice."** Dev mode is on unless the value is exactly `0`: unset, `1`, `true` and any other value are dev mode, and `0` is certified mode. At every run-gate seal, `seal_check` raises the site's original exception in certified mode, with the same type and message, and in dev mode prints one `[DEV-MODE] seal <kind> differs at <field>` line with both values and continues. A seal input a dev run would compute only to compare it is not computed; the line says `not computed`. Refusing in BOTH modes (never stamped): byte integrity (read bytes against their own stored digest, corrupt/partial data, and any file that changed during the very read consuming it — a torn snapshot); layout and data identities (stride, batch and layer counts, the roster, the chain regime, the boundary storage layout); row-to-row mathematical contracts (probe ids, seed, calibration draw/shape/dtype, token scope, noise layout, temperature, distribution, normalization, objective currency); tensor/wire/kernel semantics; and live resource guards. D32 SEALS (PQ #2302), stamped in dev mode with stored data retained, no reread, archive, recompute or proof packet, and an in-band `dev_uncertified` marker: recorded-versus-running source, producer, pin, capture-manifest/pathname, run-stat and arithmetic provenance comparisons at the selected-capture, source-identity, cost-table, join and paired-trade consumers. Existing ownership (a chain resume reopens only a `running` or `failed` boundary generation) refuses in both modes; `tests/test_no_new_seals.py` refuses any new identity check (an `if`-then-`raise` or a `_require(...)` comparing digests, identities or resource ceilings) on the campaign modules that is not on its allowlist. Dev mode reuses stored data: a mismatched AURA checkpoint lineage is reused, not archived and recomputed (unit checkpoints with no manifest have no recorded identity, so dev mode archives them to `<root>.dev-archived-<iso>` and recomputes, as before); a chain resume adopts the stored run and bind identities. Since 2026-09-19 (#771): any executing package is admitted under a source-transition receipt (the record carries the package's ACTUAL tree digest), the submitter treats declared digests as records and seals the switch into the container spec env exactly as `PRISMAQUANT_LAYER_READ_THREADS` travels (`1` in dev mode; a certified submitter seals `0`, because unset in the container is dev mode), and the merged campaign checkpoint's canonical seal is not recomputed in dev mode: the loader uses the manifest's declared `identity_sha256` after a 64-hex shape check, prints a `[DEV-MODE]` line, and keeps the raw checkpoint file's `_bound` SHA-256 check above the gate (the 302.653 s encode measured on action `282c61140ba7`, 2026-09-20, is paid only in certified mode). Every dev run writes `{"dev_uncertified": true, "dev_mode": {…}}` top-level in `results.json`; progress records carry the stamp only under the opt-in row below. A source identity that no identity or digest cache covers is hashed in both modes, because the digests key every cache; dev mode prints a `[DEV-MODE] source rehash of N bytes` line first (`cost_streaming.build_streamed_model_identity`, `build_source_checkpoint_identity`). Sealed jobs and the v1/v2 proofs are untouched. Tests: `tests/test_sealing_off_1147.py`, `tests/test_no_new_seals.py`, `tests/test_dev_mode_provenance_gates.py`, `tests/test_dev_anchor_seal_skip.py`. |
| `PRISMAQUANT_ACT_CACHE_ASYNC` | **on** | `incremental_probe.py:1738` | Activation-cache writes (per-Linear `.pt` files) submit to a small thread pool instead of blocking the main thread. Drains at end of shard so the cost step sees a fully-flushed cache. |
| `PRISMAQUANT_ACT_CACHE_WORKERS` | `4` | `incremental_probe.py:1744` | Pool size for the above. Higher = more parallel disk writes, but contends with the CPU readers in cost step. |
| `PRISMAQUANT_ACT_CACHE_FP32` | `1` | `incremental_probe.py:1770` / `:2561` | Store cached activations in fp32 rather than the model dtype. |
| `PRISMAQUANT_DIRECT_CUDA_LOAD` | **on** | `layer_streaming.py:103` | Pass `device=cuda:N` to `safetensors.safe_open` so layer tensors land on the GPU directly instead of going through a host stage. ~10-30 ms saved per layer load. Falls back transparently if safetensors complains. |
| `PRISMAQUANT_LAYER_READ_THREADS` | auto (`min(8, cpu//2)`) | `layer_streaming.py` (`layer_read_threads`, `_read_layer_to_device`) | Worker count for the intra-layer gather: one streamed layer of a large MoE checkpoint is thousands of small tensors (GLM-5.3-Flash: 1759 tensors / ~6.8 GB of FP8 source per body layer), and reading them one at a time is a single mmap page-fault stream. Measured cold on the GB10 NVMe over 6 GLM body layers: serial **2.80 GB/s**, 8-thread gather **4.76 GB/s** (1.70x), against a **5.1 GB/s** raw 12-stream `O_DIRECT` device ceiling — i.e. the gather now runs at ~93% of what the disk can give. Layers with fewer than 16 tensors keep the serial path (dense models see no change). `1` restores the byte-identical serial read. The pool is shared process-wide so `prefetch workers x gather threads` cannot multiply into disk thrash. Same tensors, same dtype cast, same contiguity, same deterministic key order — only the page-fault order changes. |
| `PRISMAQUANT_SOURCE_HASH_THREADS` | auto (`len(os.sched_getaffinity(0))`, never more than the number of uncached shards) | `streamed_model_identity.py` (`source_identity_hash_threads`, `_hash_source_shards`) | Worker count for hashing the source shards that `build_source_checkpoint_identity` has no digest-cache entry for. Each worker reads one shard in 16 MiB blocks and runs sha256 on it. `hashlib` releases the GIL on those updates, so the pool uses the cores the process is admitted to. Each shard's stat fingerprint is taken before hashing and checked again afterward, and a changed shard is still refused. When several shards fail, the error is the first one in sorted shard order. The identity dict and the digest-cache file are byte-identical to the serial loop. Measured cold (pages evicted) on the sparky GB10 NVMe, 16 x 1 GiB shards, `--cpus 20`: serial 12.51 s, 16 threads 2.16-2.29 s (5.5x), 4 threads 4.05 s. The default has no fixed I/O cap. Measured over NFS from the dl380g10 pool (sparklina, affinity 8, 8 cold GLM-5.3 shards of about 42.9 GB per point, a disjoint set for each count, a retired-system action, #1379): 1 thread 341 MB/s, 2 threads 408, 4 threads 387, 8 threads 402. dl380g10 nfsd served about 363, 425, 402 and 430 MB/s over the same windows, mostly from its SSD layer. The bound is the server read path, and two or more threads saturate it. The 2, 4 and 8 points are within run-to-run scatter (n=1 each). So on that export the affinity default is already on the plateau, and it costs nothing against the serial loop. Capping it would only regress local NVMe. Bench: `experiments/bench_source_hash_threads.py`. `1` restores the serial loop. Tests: `tests/test_source_identity_portable_device.py`. |
| `PRISMAQUANT_STAGED_READ_STREAMS` | the staged mount's own `nconnect` (16 on `/stage/staged`); no split on a non-NFS mount or one publishing no `nconnect`/`rsize` | `residency_shard_reader.py` (`_read_shape`, `_read_span`) | How many concurrent reads one staged tensor's payload is split into. The reader served a span with one sequential `preadv` loop on one descriptor, so a staged byte crossed the 100 Gbps RDMA link on one stream however warm the tier was. The span is cut on the mount's `rsize` (1 MiB) and read on at most its `nconnect` threads into disjoint slices of the tensor's own buffer; both numbers are read from `/proc/self/mounts`, so there is no constant here to pick (principle 2). A span shorter than `nconnect x rsize` stays one read. Measured on sparklina against dl380g10's SSD stage, GLM-5.3-Flash shard 1, four declared tensors -- two 1.21 GiB and two 16 MiB -- server cache warm and the client page cache dropped before every read, 8 cold samples per size per arm (key `5cf5c36b85cc`). 1.21 GiB: 1 stream **1,575 MB/s**, 2 **3,435**, 4 **3,498**, 8 **3,536**, 16 **3,456**, 32 **3,431** -- 2.2x, flat from 2 on. 16 MiB: **1,417**, **2,217**, **2,406**, **2,562**, **2,483**, **1,355**, where the last is not a ceiling but the short-span guard: 16 MiB is shorter than 32 x 1 MiB, so that arm reads on one stream. `nconnect=16` is inside the large-span plateau and at the small span's best. CPU is not the ceiling (0.30 cores at 1 stream, 2.33 of 8 at 16) and `rchar` stays 1.002x the payload, so nothing is read twice. `1` restores the byte-identical single-stream read and is the before arm of that A/B. The pool is shared process-wide, so it cannot multiply against `PRISMAQUANT_LAYER_READ_THREADS` above. One failed chunk falls the whole tensor back to the pool, after every chunk has been waited for. Tests: `tests/test_residency_shard_reader.py`; tool: `tools/staged_read_stream_ab.py`. |
| `PRISMAQUANT_CAPTURE_READ_THREADS` | `1` (serial) | `calibration_capture_cache.py` (`capture_read_threads`, `_parallel_prefetch_capture`) | Reader count for the **verified capture prefetch** -- the row-start load of a calibration campaign row's 864 `inputs/<name>.pt` capture files (~49.2 GB) over NFS-RDMA. `1` keeps the byte-identical serial loader. Above 1, N reader threads do file read + sha256 + `torch.load` (all GIL-releasing) while a **consumer-owned window** pops futures in `names` order, so the chained `ordered_load_identities_sha256` still folds in name order and not in completion order; the per-unit `resource_check` calls keep their existing order and labels, and concurrent reservations are charged to the guard as their **sum**, so a refusal still fails closed. Measured on a GB10 Spark against dl380g10 (864 files, one real row per arm, `--cpus 6`), counting only arms whose bytes provably came off physical media -- `disk.sd* + disk.nvme*`, since the pool has an L2ARC cache vdev, and noting that our logical byte rate runs a constant 1.06-1.15x the physical one because the dataset is compressed: media-cold 218 s / 225 MB/s at 1, 131 s / 377 MB/s at 4, 126 s / 391 MB/s at 8, 117 s / 421 MB/s at 16. **N=4 captures the large majority of the gain** (1.67x over serial); 8 and 16 add a further ~5% and ~12%, within the spread of the pool's own supply. Re-measured after a ZFS tuning that raised the vdev read queues and zfetch distance: serial 208 s, 8 readers 121 s -- the tuning lifted the *supply* at N=1 by 19% but the serial reader converted almost none of it, so the parallel loader and a deeper prefetch are complements, not substitutes. ARC-warm 163 s / 303 MB/s at 1, 50 s / 976 MB/s at 4, 37 s / 1321 MB/s at 8, 32 s / 1521 MB/s at 16, where the limit is the single consumer thread (80% of the wall at 16), not the server or the 100 Gb/s RoCE port (~12% used). Memory is the reason the default stays 1: the guard's peak grows +4.7 GB at 4, +14.0 GB at 8 and +19.5 GB at 16, i.e. 18% / 54% / 76% of a campaign row's 25.77 GB declared prefetch headroom, so the safe count is a property of the caller's budget. `8` is the recommended campaign setting and wants the row's `cpu` raised with it. Spelled like `PRISMAQUANT_LAYER_READ_THREADS` above, but a separate stage with a separate working set, hence a separate name. On-disk formats, identities and `capture_manifest.json` handling are unchanged. Tests: `tests/test_parallel_capture_prefetch.py`. |
| `PRISMAQUANT_PREFETCH_DELIVERY` | **on** | `streaming_model.py` (`_prefetch_delivery_enabled`) | The streamed-loader admission contract: **admission is decided before the read, delivery is guaranteed after it**. A completed speculative layer read is handed to its consumer even when `LayerCache.put(force=False)` declines to *retain* it. `schedule_prefetch` reserves only unfinished reads against `affordable_prefetch_slots()` (MemAvailable minus the pressure floor, in layers): completed futures remain claimable delivery aliases, but their tensor storage is already reflected in MemAvailable and must not be double-reserved. A scheduled resident layer is pinned and owned by a completed future until its install claims it, so a sibling read cannot evict it first (#1124). `install()` re-derives the achievable lookahead window each step for a +-1 walk so one refused enqueue no longer drops the rest of the sweep to cold reads. `0` reproduces the pre-2026-08-26 discard-on-refusal loader for a controlled A/B — production leaves it on. Tests: `tests/test_streamed_prefetch_scheduling.py`. |
| `PRISMAQUANT_COST_PREFETCH_ACT` | **on** | `measure_quant_cost.py:1518` | `measure_batched_gpu` prefetches chunk N+1's activation files on a thread pool while chunk N runs on the GPU. Hides ~30-40% of the cost step's wall on big models. |
| `PRISMAQUANT_PROBE_DOMAIN` | unset | `incremental_probe.py:970` | Calibration-domain tag stamped into probe provenance. |
| `PRISMAQUANT_KV_COTANGENT` | on | `sensitivity_probe.py:1254` | The KV-cotangent path. On cross-layer KV-sharing architectures (Gemma4 `num_kv_shared_layers>0`) every AURA reverse sweep grafts grad-enabled leaves over borrowed K/V, sums each consumer's `leaf.grad` per source, and drives the storing layer's backward with that sum alongside its own output cotangent. Without it a sharing layer's backward stops at the detached capture and the storing layer's `h_trace` is under-counted. `0` restores the pre-fix severed cotangent for an A/B and re-arms `PRISMAQUANT_ALLOW_KV_SHARED_FISHER`. Verified against an end-to-end backward in `tests/test_kv_cotangent_path.py`. |
| `PRISMAQUANT_SOLVER_TRACE` | `0` (off) | `allocator_solver.py` | Per-evaluation trace for `solve_with_promotion`: each tightened-target DP eval with achieved bits, predicted Δloss, wall time, plus DP-infeasible probes. Read once at module import — set before launching the allocator. Observability only. |
| `PRISMAQUANT_COST_UCB_Z` | `0` — **RESEARCH-ONLY** | `allocator_candidates.py:450-453` (`_cost_ucb_z`) | Risk-aware allocation: charge `z·predicted_dloss_stderr` on top of each AURA cost row (upper-confidence-bound). `0` = bit-identical legacy behavior, and it only bites on the `predicted_dloss` branch (AURA / expert-empirical), never `output_mse`/`weight_mse`. **Research-only, and no driver sets it** — `run-pipeline.sh` never exports it; the only setters in the tree are tests. Its one measured win is confined to the **thin-calibration regime**: on the 27B old-vs-new AURA A/B at thin calib, `z=2` won −8.0%. At *production* calibration the stderr collapses and the hedge buys nothing — 6/252 rows of assignment churn, served parity — so the production-calib decision is **keep at `0`**. Turn it on only when deliberately allocating off a thin/noisy cost run, and re-measure on the serving metric before shipping anything it picked. |
| `--kl-ucb-z` (CLI, not env) | `0` — **RESEARCH-ONLY** | `validate_assignments_kl.py:859` → `:1359`, stamped at `:680` | Selection-side twin of the above: reports `kl_ucb = mean + z·stderr` over `--calib-repeats` alongside `kl_mean/std/stderr`, for `select_validated_frontier --metric ucb` to select on. Same status — **no driver passes it**, `run-pipeline.sh`'s validated-surrogate arm selects on the mean. Same regime caveat: a UCB frontier point is only meaningfully different from the mean point when the repeat stderr is large, i.e. thin calib. |
| `PRISMAQUANT_FISHER_COL_WEIGHTS` | `0` | `aura_cost.py:853` | Opt-in: `aura_cost` also emits a per-Linear per-column KL-Fisher energy vector (`stats[name]['fisher_col']`, length `in_features`, sums to `h_trace`) alongside the scalar cost. Strictly additive — the rest of the cost payload is bit-identical when off. Feeds `fisher_col_weights.py`. Equivalent to `aura_cost --collect-col-energy`. |
| `PRISMAQUANT_EXPERT_COST_SAMPLE` | falls back to `PRISMAQUANT_GGUF_EXPERT_COST_SAMPLE`, then `0` | `measure_quant_cost.py:426`, fallback `measure_quant_cost.py:427` (both in `_expert_cost_sample_n`, `:421`) | Stratified expert subsample per packed-expert unit in the cost stage; `0` = full stacks. The fallback chain exists so the GGUF lane's older name keeps working. |
| `PRISMAQUANT_GGUF_EXPERT_COST_SAMPLE` | `0` | `measure_quant_cost.py:427` | GGUF-lane name for the above subsample; consulted only as the fallback. |
| `PRISMAQUANT_UNROUTED_EXPERT_PROVENANCE` | unset | `measure_quant_cost.py:1614`; set by `scripts/run_dsv4_flash_92gb.sh:288` | Path to the col-weights provenance sidecar written by `synthesize_unrouted_expert_col_weights`. When set, the cost stage emits weight-only rows (`cost_source="unrouted_expert_weight_only"`, `output_mse_measured=False`) for EXACTLY the never-routed experts the sidecar declares — the declared class narrows the `allocator.py:2427` no-silent-holes refusal without weakening it: a missing row for a ROUTED expert still refuses. Unset → no emission, gate unchanged. |
| `PRISMAQUANT_COST_MAX_ACT_ROWS` | `0` (all available rows) | `measure_quant_cost.py` (row-bucketed batched mode) | Optional cap on activation rows used per Linear in the cost stage's `output_mse` measurement. `0` uses every cached row (up to the collection cap). Introduced with the per-row-count bucketing that replaced the chunk-minimum truncation; every cost row records its `n_activation_rows`. |
| `PRISMAQUANT_COST_FAIL_FAST` | **`1` (on)** | `measure_quant_cost.py` (`_measure_spec_into_accum`) | On a measurement exception: print a `[cost] FATAL:` line with traceback, stamp the rows `cost_measurement_failed`, and abort the shard; the shard merge additionally refuses stamped rows (`SystemExit(2)`). `0` restores the old swallow-and-continue behaviour for triage only — the merged-table gate still refuses the stamped rows. |
| `PRISMAQUANT_ACTIVATION_FAIR_PRICING` | **`1` (on)** | `activation_fair_pricing.py` (`env_enabled`), calibrated once per run in `allocator.py` before `build_candidates`; pipeline knob `ACTIVATION_FAIR_PRICING` (`run-pipeline.sh`) | Ultraplan P5a. The cost precedence prices the W4A4-vs-W8A8 activation contract **only** on the measured `output_mse` branch, and the two rows above are what remove that branch from most of a production run: `PRISMAQUANT_EXPERT_COST_SAMPLE` makes `measure_quant_cost` stamp `output_mse_measured=False` on every packed-expert row, and `PRISMAQUANT_CB_LADDER_INTERP=1` fills interpolated rungs with `output_mse_measured=False` too. The allocator fits ONE per-format-family correction per run — the geometric mean of `measured_dloss / weight_only_dloss` over the rows that carry BOTH estimators — and multiplies it into the weight-only-priced rows of that family. Multiplicative, so it cannot lift an exactly-0.0 price off the DP's global minimum (the `activation_cost_unmeasured` candidate removal keeps full strength). **It CAN reorder rungs inside a family, and did (2026-08-07):** the constant is uniform only where the family's rungs all take one pricing branch, and a CB ladder mixing measured rungs with band-interpolated ones does not — on the DSv4-Flash `nvfp4_cb` menu that mispriced K13/K14/K17 ~12x high on down_proj and ~1.6x low on gate/up_proj, because the family constant (112.5) averages a per-projection `output_mse/weight_mse` ratio spanning 9.4–320. Fixed by pricing a band-interpolated row from its own banked `output_mse` — the tensor's holdout-gated ladder fit, already in output space — instead of `weight_mse x` the constant. Such a row still declares an interpolated `cost_source` / `output_mse_measured: false`, is still barred from the calibration sample (its output_mse is derived; admitting it would be circular), and is stamped with its own branch label `interpolated_output_mse` so the artifact can still say which selected prices were predictions. An interpolated row whose `output_mse` is 0.0 keeps the weight-only branch. The ladder's own stamps, `band_interpolated` and `mixed`, left with the codebook lane and now refuse (`schemas.refuse_retired_ladder_cost_source`, #1345). **Fail-closed:** if one family calibrates while another activation-quantizing family still has uncorrected weight-only rows, the run refuses (`AssertionError` naming this flag) rather than ship a half-corrected menu; if NO family has measured rows, nothing is corrected, the verdict is printed and stamped, and pricing is unchanged. `0` reproduces pre-0.5.3 pricing bit-for-bit and also suppresses the refusal — for bisecting an allocation change, not for tuning. Fit, calibration sample (bounded + sha256 of the full list), residual band and per-rung dependence are stamped into `format_applicability.json` and `selection.json`. |
| `PRISMAQUANT_FISHER_OUTPUT_MSE_ROW_WEIGHT_CLIP` | falls back to `PRISMAQUANT_FISHER_GPTQ_ROW_WEIGHT_CLIP`, then `64` | `render_score.py:57` (`resolve_fisher_row_weight_clip`); applied in `normalize_row_weights` (`:75`), which `score_render_error` calls when a caller passes row weights | Cap on the scorer's mean-1 row weights. The packed-expert render gate passes its squared routing gate weights here. The native render codec read it too until #3480 deleted the Fisher-weighted GPTQ reader. Single-sourced since #159 (no derivation; see the comment at `render_score.py:46`). |

## 2. Export flags

| env var | default | read at | what it does |
|---|---|---|---|
| `PRISMAQUANT_BATCHED_NVFP4_EXPORT` | **on** (when act-aware passes fire and an activation cache is supplied) | `NativeRenderLevers.resolve` and `export_native_compressed.materialize_tensors_streaming` | Routes NVFP4 same-shape Linears through the batched GPTQ / optional scale_sweep path (`export_batched_gptq.py`). Stacks per-layer experts into `(E, out, in)` tensors and runs Cholesky / column update batched across E. |
| `PRISMAQUANT_BLOCK_OUTPUT_MATCH` | **ARCHIVED 2026-07-30** — setting it truthy is a hard `SystemExit` | gate `export_native_compressed.py::_refuse_archived_block_output_match`; fingerprint records the constant `"archived_2026-07-30"` | Quality lever #12 (`block_output_match.py`), walled under `archive/block_output_match_2026-07-30/` by re-vet **R25** (closes D16 as *unreachable*, not unmeasured). It ran a greedy `{0.95, 1.0, 1.05}` per-Linear gain search against an FP32 reference **block** output. Three reasons: (1) **it never executed** — the production-cache pack `continue`s first, so with `PRODUCTION_CACHE=1` no dense NVFP4 Linear reached the branch (0 hits in two real production export logs); (2) had it run it would have re-derived NVFP4 group scales outside `_export_match_render_scale_rule`, discarding the render's `joint_mse` scales — the −6.6% KL defect **M19** fixed everywhere else; (3) a per-tensor gain re-search *after* JSO already solved the scale, wrapped in `except Exception → WARN` so failures were invisible. Its "~0.05–0.10 PPL" docstring was a pre-JSO expectation, never a measurement. **`0` and unset both pass** (they asked for what now always happens); any other value refuses so an old launcher fails loudly rather than exporting differently in silence. |
| `PRISMAQUANT_NVFP4_SCALE_RULE` | `static_6` | `NativeRenderLevers.resolve` and `native_render_policies.resolve_nvfp4_scale_rule` | NVFP4 local block-scale rule. `static_6` is standard NVFP4 max-to-6 scaling. `four_over_six_mse` tries max-to-6 and max-to-4 per 16-value block. `joint_mse` is the production JSO scale rule selected by the `joint_scale_opt` lever: it chooses from `PRISMAQUANT_NVFP4_JOINT_SCALE_LEVELS` under the served FP8-snapped scale objective. All preserve the compressed-tensors NVFP4 schema and vLLM kernel. |
| `PRISMAQUANT_NVFP4_JOINT_SCALE_LEVELS` | `6,4` | `NativeRenderLevers.resolve` | Candidate max-to-levels for NVFP4 joint scale optimization. Extend only for explicit JSO ablations; production defaults use the validated `{6,4}` grid. |
| `PRISMAQUANT_NVFP4_JOINT_SCALE_OPT` | `0` | `NativeRenderLevers.resolve`; `export_native_compressed._main_impl` (when the CLI flag is unset) | Direct JSO switch for callers that bypass `PRODUCTION_CACHE_LEVERS`. |
| `PRISMAQUANT_NVFP4_JOINT_SCALE_GLOBAL_GRID` / `PRISMAQUANT_NVFP4_JOINT_SCALE_GLOBAL_SPAN_LO` / `PRISMAQUANT_NVFP4_JOINT_SCALE_GLOBAL_SPAN_HI` | `5` (clamped to 1…33) / `0.75` / `1.25` | `NativeRenderLevers.resolve` | Per-tensor global-scale search grid for the JSO fused joint pre-pass: `GRID` is the number of candidate globals scored after FP8 realization of the group scales (`≤1` short-circuits to the base global), `SPAN_LO`/`SPAN_HI` are the multiplicative bracket around it. Non-finite or non-positive `SPAN_LO` falls back to `0.75`; a `SPAN_HI` below `SPAN_LO` falls back to `max(SPAN_LO, 1.25)`. |
| `PRISMAQUANT_NVFP4_SNAPPED_SCALE_SCORING` | `0` | `NativeRenderLevers.resolve` | Research lever: score NVFP4 scale candidates under the FP8-snapped effective scale with a per-tensor global fixed point. More serve-faithful in principle but changes shipped NVFP4 bytes for `joint_mse`/`four_over_six` — default OFF pending a served gold-metric A/B. Recorded in the export fingerprint. |
| `PRISMAQUANT_NVFP4_EXPORT_MATCH_RENDER_SCALE` | **on** | `NativeRenderLevers.resolve` and `export_native_compressed._export_render_options` | M19: NVFP4 export re-derives block scales from the cached production render using the SAME scale rule the render chose (`joint_mse` under JSO), instead of re-quantizing the bf16 dequant with `static_6`. Served-validated −6.6% KL / −3.3% PPL on the 4B paired A/B. Since the 2026-07-02 audit (M2) this also covers packed-expert re-pack and the fused joint-global pre-passes (the cache's complete recorded recipe; an incomplete historical record refuses). While on, a fused NVFP4 re-pack also requires the entry's own joint-global witness, bound to the shard its producer published and checked after the entry is read (2026-10-16; `docs/ARCHITECTURE.md` §6.1 M19). `0` re-derives under the exporter's own recipe (the pre-M19 behaviour) and is not witness-gated. It does not admit an older cache: the cache must still carry a complete `NativeRenderLevers` record, so a cache built before that record existed, including every cache built from main before the 2026-10 refactor, refuses at `NativeRenderLevers.from_record` even with `0`. |
| `PRISMAQUANT_NVFP4_ACT_EMULATE_SERVED_SCALES` | `0` | `perturbed_x_cache.py:111` | Perturbed-X emulation hooks: `1` quantizes stock-NVFP4 activations with the SERVE-faithful two-level semantics (static per-tensor `input_global_scale` derived from the calibrated max_abs — honoring `PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE` — plus FP8 snap of each 16-group block scale, including block-zeroing and above-calibration-amax clipping) instead of the dynamic exact-fp32-scale RTN. Closes the audit M18-residual/C1 measurement gap; default off pending a served correlation study. Applies only to a spec whose `static_activation_contract.measured_as_served` is `False` (the `NVFP4` row). |
| `PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE` | `0` | `native_render_policies.resolve_input_global_scale_policy` | C1 (2026-07-02 audit): `1` switches NVFP4 `input_global_scale` to the compressed-tensors/vLLM `generate_gparam` convention `448·6/amax`, placing serve-time FP8-stored activation block scales in (0,448] instead of the legacy (0,1] — rescues blocks ≫64× below calibration amax from FP8 subnormals, but CLIPS any serve block whose amax exceeds calibration amax. Served A/Bs (byte-identical weights, only this scalar ×448, 2 window draws each): 35B MoE frontier **−14.1% KL (win)**; 27B regen dense **+37.5% (loss)**; LFM2.5 thin-calib smoke +5.8% (loss). Strongly artifact-dependent → default stays legacy; opt in per artifact behind a served A/B. The scale is a free post-export knob (in-place patch, no re-render) — see `/home/rob/dq-runs/c1-igs-ab-20260702/patch_igs.py`. It is NOT free for a priced production cache (#227): the resolved policy is stamped into the cache's render levers (`nvfp4_input_global_scale_policy`), hence into `render_identity.json` and each `render_scores` record, because a W4A4 rung's activation-aware score is priced at that G. Changing it over an existing `--cache-dir` refuses on that identity field, and a retained cost priced at another G refuses by name in the fill and in the assignment-KL preflight; the weights are policy-independent but their scores must be re-priced under a fresh `--cache-dir`. |
| `PRISMAQUANT_GPTQ_BLOCK_SIZE` | `128`, via `PRISMAQUANT_FP8_GPTQ_BLOCK_SIZE` fallback | `NativeRenderLevers.resolve` | Column block size for the FP-Quant-style GPTQ OBS update across NVFP4, FP8_DYNAMIC/FP8_E4M3, and explicit MX research formats. Quantizer scales are fixed before the solve; each column is quantized and its error is propagated through the current GPTQ block and later blocks. |
| `PRISMAQUANT_GPTQ_DAMP` | `""` (fixed 1.0) | `NativeRenderLevers.resolve` | Overrides the fixed GPTQ damping constant. |
| `PRISMAQUANT_GPTQ_DAMP_SWEEP` | **`0`** (one reader) | `NativeRenderLevers.resolve` | Damp sweep is OFF for production render/export (fixed damp 1.0, 2026-06-12); `1` reproduces historical artifacts. **D5 is fully closed:** the second reader with the opposite default lived in `kl_sensitivity_probe`, was made a delegation to `production_weight_cache._resolve_production_render_levers` on 2026-07-30, and the file itself was walled the same day with the L3 cascade (`archive/l3_propagated_2026-07-30/`, re-vet R4). One reader, one default; the contract is pinned by `tests/test_production_weight_cache.py`. |
| `PRISMAQUANT_GPTQ_DAMP_ROLES` | unset | `NativeRenderLevers.resolve` | Per-role GPTQ damp override, e.g. `qkv=1.0,o_proj=1.0,gate_up=0.3,down=3.0`. Default-off research lever (the 2026-06-22 per-role served A/B was NULL; fixed damp 1.0 is final). Unlisted roles keep the fixed damp. |
| `PRISMAQUANT_GPTQ_STATIC_ACT_ORDER` | `0` | `NativeRenderLevers.resolve`; `export_native_compressed._main_impl` (when the CLI flag is unset) | Direct static-act-order switch for callers that bypass `PRODUCTION_CACHE_LEVERS`. |
| `PRISMAQUANT_DAMP_ANALYTICAL` / `PRISMAQUANT_DAMP_ANALYTICAL_C` | `""` (off) / `1.784e-5` | `NativeRenderLevers.resolve` | Archived closed-form damp (refuted: +100–161% KL vs the discrete sweep). `PRISMAQUANT_DAMP_ANALYTICAL` accepts `1`/`true`/`yes`/`on`/`kappa_target`; `_C` is the fitted constant in `damp = C · λ_max / mean(diag H)` (fitted on Qwen3-4B's 450 logged damp-sweep winners) and is only read when the outer flag is on. Kept for reproduction only. |
| `PRISMAQUANT_DAMP_SWEEP_LOG` | unset | `native_render_codec.gptq_obs_rounding_nvfp4_swept` | Per-Linear damp-sweep decision log. |
| `PRISMAQUANT_ACT_CLIP_QUANTILE` | `0.999` | `NativeRenderLevers.resolve` | Calibrated activation-max clip quantile. |
| `PRISMAQUANT_FP8_SCALE_SWEEP_FACTORS` | `0.25 … 2.0` (9 log-spaced) | `NativeRenderLevers.resolve` | Candidate FP8 scale multipliers for the explicit `scale_sweep` ablation. |
| `PRISMAQUANT_ALLOW_PACKED_EXPERT_RTN` | `0` | `export_native_compressed._ALLOW_PACKED_EXPERT_RTN` | Research/A-B escape hatch: allows non-BF16 packed-MoE experts to skip the production-cache GPTQ render and export RTN bytes. Never use for a production artifact. |
| `PRISMAQUANT_EXPORT_INLINE_EXPERT_GPTQ` | `0` | `export_native_compressed._INLINE_EXPERT_GPTQ` | 295B-class alternative when no dequant cache can exist: run expert GPTQ inline during export. |
| `PRISMAQUANT_ALLOW_UNSCALED_FP8` | `0` | `layer_streaming.py:417` | Streaming-load guard override: by default a float8-dtyped checkpoint tensor with no entry in the fp8 scale-inv map fails fast (loading raw FP8 codes as if they were weights is the historical ±448-range corruption). Set `1` to permit the raw cast anyway (debug only). |
| `PRISMAQUANT_EXPERT_LAZY_FILL` | **on** | `validate_assignments_kl.py:337` | M4 frontier expert selection: `validate_assignments_kl` lazily renders a Pareto point's missing packed-expert entries (e.g. FP8) into the shared frontier cache just before scoring, on the BUILD/render calib split, then re-pickles the cache so recache/export ship the same bytes real KL selected. The format-menu build eager-renders only the NVFP4 rung. `0` restores the legacy hard-fail on expert cache misses. |
| `PRISMAQUANT_STRICT_ASSIGNMENT_COVERAGE` | **conditional** — defaults ON when a production weight cache is supplied *or* `PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT` is set | `kl_measurement.py:1112`, default computed `kl_measurement.py:1104-1110` | Coverage guard for assignment-required cache entries in the **KL hook path** (not, despite the older wording here, the exporter). Missing non-BF16 renders fail early instead of falling through to RTN. |
| `PRISMAQUANT_STRICT_PRODUCTION_CACHE` | **on** | `perturbed_x_cache.py:579` (decides; also `:844` / `:1011`), `validate_assignments_kl.py:478` (helper default `True`, `memory_management.py:18`) | KL/activation-cache residency guard. Missing required production-cache weights fail fast by default; set `0` only for explicit legacy/non-production fallback runs. (No longer read in `kl_measurement.py`: the guard moved out with the 2026-07-30 L3 split.) |
| `PRISMAQUANT_DO_NO_HARM` | **on** | `NativeRenderLevers.resolve` | Enables export-time GPTQ-vs-RTN do-no-harm gates where supported. Failures and reverts are counted in export provenance. |
| `PRISMAQUANT_DO_NO_HARM_VERBOSE` | unset | `native_render_codec.quantize_2d` and `quantize_2d_nvfp4_group_batched` | Per-Linear do-no-harm decision log. |
| `PRISMAQUANT_RENDER_PROGRESSIVE_GATES` | **on** | `NativeRenderLevers.resolve`; `production_weight_cache.render_production_weight` | Production-cache render gate for local mechanisms. All formats use the same progressive order, while unsupported mechanisms are format-gated off. NVFP4 can score FourOverSix, static activation ordering, GPTQ, joint-scale optimization, and optional scale_sweep candidate packages; FP8_DYNAMIC/FP8_E4M3 can score GPTQ with damp sweep, and can additionally score explicit scale_sweep when enabled. MXFP8 remains explicit opt-in and can score static activation ordering plus GPTQ using the canonical E8M0 scale rule. Regressive candidates keep the prior accepted render. Cache metadata records decisions in `render_gates`; FourOverSix has a compact `four_over_six` summary. |
| `PRISMAQUANT_RENDER_GATE_MIN_GAIN` | `0.0` | `NativeRenderLevers.resolve`; `production_weight_cache.render_production_weight` | Minimum relative gain required by the progressive render gate (reason string `below_min_gain`, `render_score.py:122`). Keep at `0.0` for normal runs so tiny local improvements can accumulate; raise only for ablations. |
| `PRISMAQUANT_TARGET_PROFILE` | unset | `export_native_compressed._allocator_target_profile_for_audit` | Serving-profile **override** for direct exporter invocations. Since re-vet R11 the exporter's normal channel is the allocator's stamp in `layer_config.json`'s reserved `__prismaquant__` block, so the pipeline sets nothing; this env var still wins when set. |
| `PQ_EXPORT_VECTOR_CHUNK` | `auto` (cap 128) | `export_native_compressed._export_vector_chunk_len` | Upper bound on the grouped-export vectorization chunk. **Note the `PQ_` prefix** — the only non-`PRISMAQUANT_` flag in the exporter. |
| `PRISMAQUANT_FISHER_GPTQ_ROW_WEIGHT_CLIP` | `64` | `render_score.py:44` (alias fallback inside `resolve_fisher_row_weight_clip`) | Older spelling, kept as a documented alias for the canonical var above. |
| `PRISMAQUANT_MXFP8_JOINT_SCALE_SHIFTS` | `-1,0` | `NativeRenderLevers.resolve` | Candidate E8M0 exponent shifts for the MXFP8 JSO block search. Live code, but only reached when MXFP8 is rendered with `joint_scale_opt=True`; `joint_scale_opt` is registered as an `nvfp4_scale_optimizer` mechanism (`render_score.py:349-358`) and is not offered to MXFP8 under any production lever set, so in practice it never fires. |
| `PRISMAQUANT_MXFP8_SCALE_SWEEP_SHIFTS` | `0` | `NativeRenderLevers.resolve` | Explicit-ablation candidate E8M0 exponent shifts for MXFP8_E4M3 activation-weighted scale search. The default is a no-op; nonzero shifts are experimental and refine the current accepted render under the same progressive gate. |

## 3. Pipeline production-cache flags

These are `prismaquant/run-pipeline.sh` environment variables rather than
`PRISMAQUANT_*` flags. Research levers outside the current production recipe
live under `archive/`; the pipeline fails fast (`exit 2`) when archived Fisher
levers or cost modes are requested.

| env var | default | what it does |
|---|---|---|
| `PRODUCTION_CACHE` | `1` | Build and use a `ProductionWeightCache` so export packs the same rendered weights that KL/polish measured. |
| `PRODUCTION_RECACHE` | `1` | Replay calibration with production weights installed and re-fit `activation_max_abs` before export. |
| `PRODUCTION_CACHE_LEVERS` | `gptq,static_act_order,joint_scale_opt` | V1 production render levers. FP8_DYNAMIC/FP8_E4M3 uses GPTQ without static ordering or JSO because the served representation is per-row scaled FP8 dynamic. `static_act_order` applies to production microscaling GPTQ formats: NVFP4, MXFP4, and explicit MXFP8. `joint_scale_opt` applies only to NVFP4. MXFP4/MXFP8 use the canonical E8M0 scale rule when explicitly requested. `scale_sweep` remains available for explicit ablations but is not a default. Runtime activation scores use their served activation quantizers; NVFP4 is the only current score path that applies the calibrated activation-max clip. |
| `FORMATS` | `NVFP4,FP8_DYNAMIC,BF16` (`run-pipeline.sh:45`) | Allocator format menu. MXFP8 is de-menued for inference — exact-scale FP8 Pareto-dominates it. |
| `TARGET_BITS` | `4.75` | Allocator bit budget over quantizable parameters. |
| `TARGET_PROFILE` | **unset** (re-vet R11) | Serving profile. Left unset so the architecture's own `spec.default_serving_profile` wins — a shell default silently overrode every spec (`resolve_target_profile` gives explicit requests precedence), which cost 226 Hy3 FP8 Linears silently coerced to BF16 on 2026-07-11. An explicit value still wins, so every in-tree launch script is unchanged. The resolved profile is stamped into `layer_config.json` and read by the exporter. |
| `ALLOW_PINNED` | unset | Comma-separated qname substrings forwarded as `allocator --allow-pinned`, lifting `ModelProfile.is_pinned_name` so the DP places those units by budget-value instead of force-excluding them at source dtype. Empty = historical behaviour, byte-identical. The allocator enforces the preconditions (cost row + probe `n_params`) and refuses rather than pricing an unpriced unit at zero. Matters at card scale: a BF16 `lm_head` is 2.543 GB on Qwen3.8-27B, 20% of a 13.0 GB budget. A quantized pinned name also needs render/pack/serve support — `lm_head` on the native lane. |
| `TARGET_PROFILE_DEFAULT` | `vllm_packed_moe` | Fallback passed to the allocator as `--target-profile-default` for architectures whose spec declares no serving profile. Never `research` (unbounded format menu). |
| `TARGET_DISK_GB` | unset | Byte budget in decimal GB (re-vet R1, closes D12). When set: **overrides `TARGET_BITS`**, narrows the Pareto sweep to the ~3 byte-feasible rungs, and flips `SELECTION_MODE` to `validated-surrogate` + `VALIDATED_FRONTIER_PICK` to `budget` (explicit values still win). The card is the constraint; measured KL is the objective. |
| `FISHER_WEIGHTED_GPTQ` | archived | Any truthy value is rejected; archive context lives under `archive/fisher_2026-05-15/`. |
| `FISHER_OUTPUT_MSE_ALLOCATOR` | archived | Any truthy value is rejected; V1 allocation uses the non-Fisher objective plus measured frontier validation. |
| `COST_MODE` | **`aura`** (flipped 2026-07-30, re-vet R2) | The documented **spelling** over the two axes `COST_RENDER` × `COST_OBJECTIVE` (re-vet R3, §4.7 of ARCHITECTURE.md); since #3448 `aura` is the only value (`local` and `production-render-score` were removed with the probe Fisher). `aura` (default) runs the AURA downstream-KL-adjoint cost (`aura_cost.py`, served −38%/−39.5% confident-KL @4B across two calibrations, −17.9% @27B, both flagships) against a production-rendered dW cache; on packed-MoE models the route-flip-blind smooth cost is replaced for experts by measured empirical unit-KL (`expert_empirical_cost.py`, FP8 kept in the menu) merged into one hybrid payload, with MTP/visual sidecar rows backfilled from the baseline cost. `production-render-score` renders the full `FORMATS` menu through `ProductionWeightCache` and writes an allocator cost from the recorded render scores — the **explicit/legacy** spelling that reproduces every pre-flip artifact. `local` keeps the inline weight-recon measurement. The CB/GGUF lanes are **no longer restricted to `local`**: the old gate named a render property to block an objective, and is replaced by the render-faithfulness assertion (a cached-menu render on those lanes is built `--col-weights`, CB Milestone C). Non-`local` objectives there are reachable but OPT-IN and not recommended pending a served CB A/B. Every producer stamps `provenance["cost_mode"]` (`--cost-mode`, R2 precondition (i)) and reuse of `cost.pkl` is conditional on it matching: `cost.pkl` is the same path under every mode, so a mode change used to silently allocate on the previous estimator. A mismatch rebuilds loudly; an unstamped (pre-R2) table warns and is reused. `grouped-kl`, `production-render-staged`, `fisher`, `hdq` and `multi-shot` are **archived** and `exit 2`. `production-render-staged` was walled 2026-07-30 (`archive/production_render_staged_2026-07-30/`, re-vet R17): it rendered NVFP4 first and offered promotion formats only to the top-30% error tail, so on 27B its last-token-KL screen improved (0.0232 vs 0.0280) while direct WikiText PPL regressed (10.83 vs 8.33) — "Do not ship". |
| `COST_RENDER` / `COST_OBJECTIVE` | derived from `COST_MODE` | The mechanism under the spelling (re-vet R3): `COST_RENDER ∈ {inline, cached-menu}` is WHICH render produces the per-`(Linear, format)` error; `COST_OBJECTIVE ∈ {weight-recon, render-score, aura-adjoint}` is how that error becomes `predicted_dloss`. Setting the pair directly is equivalent to the alias; setting both spellings at once is `exit 2`; the two unimplemented pairs (`inline × aura-adjoint`, `cached-menu × weight-recon`) stop with the reason. |
| `AURA_ADDITIVITY_GATE` | `measure` | Stage `[3c]` reuses only a full-sequence KL result bound to the current assignment, actual AURA draw hash, result bytes, cache index and render settings. On a miss, `measure` attempts one KL evaluation on the configured AURA draw with `--measurement-purpose additivity`. This purpose requires one current base assignment and records in-sample status plus observed upstream overlaps. Selection keeps its R14 held-out check (`validate_assignments_kl.main`, `validate_assignments_kl._assert_calibration_disjoint`). `auto` reuses a match or reports the predicted sum with no measured KL. Failed measurement cannot supply an old scalar. `0` disables the report. The report never changes allocation (`pipeline.assignment_kl_measurement`, `run-pipeline.sh`, `aura_assignment_kl`). |
| `AURA_COST_NPROBES` / `AURA_COST_NSAMPLES` / `AURA_COST_SEQLEN` / `AURA_COST_CALIB_SEED` | `32` / `8` / `128` / `42` | `COST_MODE=aura` probe/calibration volume (defaults = the regen-27b recipe). Also `AURA_COST_LINEAR_CHUNKS` (8), `AURA_COST_PROBE_MICROBATCH` (8), `AURA_COST_MIN_FREE_GIB` (18). |
| `AURA_COST_DTYPE` | `auto` | `auto` chooses FP32 only when the estimated decoded parameters and `AURA_COST_MIN_FREE_GIB` fit available memory. Otherwise it chooses BF16. Native resident decoding uses BF16 arithmetic on the declared block grid, then casts to the requested dtype. Native streaming refuses FP32, including an automatic FP32 choice. Set `AURA_COST_DTYPE=bfloat16` or choose the resident route (`aura_cost._resolve_auto_dtype`, `aura_cost.main`, `streaming_model.load_resident_source_model`). |
| `AURA_COST_STREAMING` / `AURA_COST_CHECKPOINT_DIR` | `0` / unset | Stream and durably resume the AURA path. The AURA settings projection normalizes the shell switch aliases to `0` or `1`. Resident microbatch settings do not enter the streamed projection (`pipeline.stage_settings_projection`). Enabling requires one absolute checkpoint directory and passes `--streaming --checkpoint-dir … --resume` to both the smooth adjoint and its empirical routed-expert tail. The expert stage owns the deterministic `expert-empirical-cost/` child so its manifest cannot collide with the adjoint manifest. Both existing value-bearing source/cache identity gates remain fail-closed. |
| `AURA_EXPERT_NSAMPLES` / `AURA_EXPERT_SEQLEN` | `16` / `512` | `COST_MODE=aura` empirical packed-expert unit-KL stage calibration volume (the 35B arm-E recipe). |
| `VALIDATED_FRONTIER_MATERIALIZATION` | `hooks` | How the validated frontier materializes each Pareto point. `hooks` = all points in one process (fast), but the pipeline admits it only when safetensors headers prove the checkpoint is dense and below 35B parameters; MoE, ≥35B, and unclassifiable checkpoints fail closed before GPU work. `inplace` = one `validate_assignments_kl` process per point, per-point JSONs merged for selection, and is required for those large/MoE campaigns. |
| `SELECTION_MODE` | `surrogate`, or `validated-surrogate` when `TARGET_DISK_GB` is set | `surrogate` preserves the normal allocator-selected `TARGET_BITS` assignment. `validated-surrogate` writes allocator Pareto assignments, builds a format-menu production cache, measures real assignment KL for each Pareto point, selects the measured KL/bpp kneedle with `prismaquant.select_validated_frontier`, then recaches and exports the selected assignment. The flagship artifacts used `validated-surrogate`; it is not the default. |
| `VALIDATED_FRONTIER_NSAMPLES` / `_SEQLEN` | `$NSAMPLES` / `$SEQLEN` | Calibration size for measured-frontier KL selection. Keep these at the artifact validation contract for 27B decisions; lower values are smoke-only. |
| `VALIDATED_FRONTIER_SKIP_CALIB` | derived | The default extends the selection prefix beyond consumed source positions from every active probe and cost draw. The proof includes packed documents, seeded shuffles and calibration repeats. Different sequence lengths are permitted. It requires one supported local corpus domain, with identical bytes for separate paths. An unprovable bound or too few safe windows refuses. Explicit `0` uses the supplied corpus without this position proof. It retains the in-sample override on a shared corpus. For an independent held-out corpus, it assumes independence (`pipeline.held_out_calibration_skip`, `calibration_data.load_calibration`, `run-pipeline.sh`). |
| `VALIDATED_FRONTIER_PICK` | `kneedle`, or `budget` when `TARGET_DISK_GB` is set | Selection rule for `SELECTION_MODE=validated-surrogate`: `budget` (min measured KL among rows whose tensor payload plus operator-supplied non-tensor reserve fits `--target-disk-gb`, followed by the exporter's exact recursive-file hard gate; re-vet R1), `kneedle`, `best-kl`, `lowest-bpp`, `practical-knee`, `saturation`. Kneedle is axis-dependent on a log-linear RD curve — under a card, `budget` is the ship rule and kneedle is the diagnostic. |
| `select_validated_frontier --tail-veto` | **`kl_max`** (DEFAULT-ON since 2026-07-30; CLI flag, no env) | D1 tail veto (re-vet R9), ruled by Robert with `kl_max` — the worst sequence — as the **contract statistic**: a row that improves mean KL enters the frontier only when `row[kl_max] <= incumbent[kl_max] * (1 + tail_eta)`. `kl_max` is the statistic that would have caught the broken 27B that passed on the mean while 80% of its prompts were bad; `nll_p99` is still recorded on every row, so changing the contract is a flag, not a re-measurement. Choices `{none,kl_p99,kl_max,nll_p99}`; `none` restores the pre-R9 envelope byte-for-byte. Safe on by default because the failure is one-sided — a spurious veto only makes the pick MORE conservative — and never silent: refusals are printed and kept under `vetoed_rows` with a `veto_reason`. A pre-R9 validation JSON carries no tail column, so the veto goes **inert with a warning** instead of emptying the frontier. |
| `select_validated_frontier --tail-eta` | **`auto`** (derived; CLI flag, no env) | Slack on the tail veto. `auto` derives it (house rule 2) as the incumbent row's **relative stderr of the tail statistic across calibration repeats** (`std/√n ÷ mean` over the `<column>_repeats` emitted by `validate_assignments_kl` at zero extra forward cost), floored at 0 — a candidate inside the tail's own measurement noise is admitted, one outside it is a real regression. A **single** repeat has no spread: `auto` degrades to a strict `0` and prints a warning (single-seed tails are noisy; a +10% reading has flipped to −5.2% across repeats — run validation with `--calib-repeats ≥ 4`). An explicit number always wins. Derivation documented at `select_validated_frontier.tail_eta_auto`. |
| `VALIDATED_SOURCE_PREFETCH` | `require` (`run-pipeline.sh:282`) | Source-checkpoint residency gate for the validated-frontier stages (`source_prefetch.py`). `require` fails fast rather than silently becoming NVMe-bound. |
| `PRODUCTION_CACHE_LRU_GB` | `64.0` | Resident tensor budget for disk-backed production-cache use in recache and export. The 27B n=8 recache smoke needed `45.32 GiB` for the selected assignment. |
| `PRODUCTION_CACHE_PREFETCH` | `require` | Standalone recache prefetch policy. `require` fails fast when assignment-required weights cannot fit resident. |
| `EXPORT_PRODUCTION_CACHE_PREFETCH` | `require` (native lane) | Export-side assignment prefetch policy (re-vet R24, closes D8) → `export_native_compressed --production-cache-prefetch {require,warn}`. `require` fails the export when the cache cannot supply a layer's assignment instead of silently degrading to per-tensor NVMe reads; the bare-CLI default stays `warn`. The CB/GGUF lanes read no production cache. |
| `PRODUCTION_CACHE_PREFETCH_WORKERS` | `4` | Thread count for eager production-cache prefetch. |
| `EXPORT_CONTAINER` | `compressed-tensors` | Select the export container for stage 4. See §8 for the retained GGUF flags. |

## 4. CUDA / system flags

| env var | recommended | read at | what it does |
|---|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | set by `incremental_probe.py` at module load | Required on UMA hardware (DGX Spark) to keep the CUDA caching allocator from hoarding freed blocks. |
| `PRISMAQUANT_KL_CUDA_GRAPHS` | `auto` | `kl_measurement.py:1138` | Graphs assignment-KL validation only for larger calibration batches. Default threshold `16`; override with `PRISMAQUANT_KL_CUDA_GRAPHS_MIN_CALLS` (composed as `f"{name}_MIN_CALLS"`, `kl_measurement.py:107`). |
| `PRISMAQUANT_VALIDATION_CUDA_GRAPHS` | **on** | `validation_harness.py:53` | Graph capture in the validation harness. |
| `PRISMAQUANT_KL_CUDA_GRAPH_CACHE_SIZE` / `PRISMAQUANT_VALIDATION_CUDA_GRAPH_CACHE_SIZE` | `4` each | `kl_measurement.py:871`; `validation_harness.py:45` | Per-registry graph-cache capacity (registry `max_entries_env` parameter). |
| `PRISMAQUANT_CUDA_GRAPH_MAX_ENTRIES_PER_PATH` | `4` | `kl_measurement.py:465` | Global fallback capacity when a registry has no dedicated cache-size env set. |
| `PRISMAQUANT_KL_CUDA_GRAPHS_VERBOSE` | unset | `kl_measurement.py:872` | Per-capture logging for the assignment-KL registry. |
| `PRISMAQUANT_GRAPH_SHARED_POOL` / `PRISMAQUANT_GRAPH_OUTPUT_CLONE` / `PRISMAQUANT_GRAPH_AUDIT` | on / on / unset | `kl_measurement.py:341` / `:337`; `memory_management.py:242` | Graph memory-pool sharing, output cloning, and capture auditing. Note the coupling enforced at `kl_measurement.py:337-351`: with the shared pool on, `PRISMAQUANT_GRAPH_OUTPUT_CLONE=0` is unsafe and is ignored with a warning. |
| `PRISMAQUANT_FROZEN_WEIGHT_CACHE_MAX_ENTRIES` / `PRISMAQUANT_FROZEN_WEIGHT_CACHE_MIN_FREE_FRACTION` | `400` / `0.05` | `perturbed_x_cache.py:1034`; `kl_measurement.py:898` | Frozen-weight cache capacity, and the fraction of the GPU budget that must stay free before `_maybe_disable_frozen_weight_cache_for_memory` turns whole-assignment frozen-weight caching off. (`PRISMAQUANT_FROZEN_WEIGHT_CACHE_MIN_FREE_GB` was listed here with no reader anywhere in the tree — see §9.) |
| `PRISMAQUANT_ASSIGNMENT_KL_FROZEN_WEIGHT_CACHE` | **on** | `kl_measurement.py:1084` (written to `0` by `validate_assignments_kl.py:1194` under `--disable-frozen-weight-cache`) | Enable the frozen-weight cache in assignment-KL measurement. |
| `PRISMAQUANT_GPU_MEM_RESERVE_GB` / `_FRACTION`, `PRISMAQUANT_HOST_MEM_RESERVE_GB` / `_FRACTION`, `PRISMAQUANT_MAX_GPU_MEM_GB` | unset | `memory_management.py:144` / `:147` / `:156` / `:159` / `:180` | Memory-budget reserves used by the resident-fit calculations. |
| `FLA_CACHE_MODE` / `FLA_CONFIG_DIR` | `strict` / `prismaquant/fla_configs/gb10` | exported by `run-pipeline.sh`; read by fla at import (`fla/ops/utils/cache.py`) | fla loads the recorded config for each autotune key in `{FLA_CONFIG_DIR}/{kernel}.json` instead of timing the candidates, so two runs choose the same kernel config and agree bitwise (#3446). A key that is not in the files still autotunes. The set holds the choices of the 27B proof run X. The fla `layer_norm_gated` kernels use plain `triton.autotune`, which strict mode does not read; `fla_config_pin.pin_fla_configs` fills their autotuner caches from the same files in `model_runtime.initialize_model_runtime`, which every GPU stage calls before it builds a model. `fla_config_pin.fla_config_identity` records the mode, the directory, a SHA-256 over the files and every kernel key that autotuned instead of using a pin (`autotuned`, normally empty) in probe meta and AURA provenance. |
| `PRISMAQUANT_JOINT_PROGRESS_INTERVAL_S` | `60` | `joint_run_progress.py` (`interval_seconds`, read once per `compute_aura_cost_streamed`) | How often the joint AURA run emits one local progress line: layers and partitions done, entries written, entries/s, and the residency resolver's `hits`/`misses`/`range_hits`/`range_misses`/`fallback_count` since the previous line. Time-based, so the cadence does not change with model size; the default is half of Rob's two-minute silence rule. A non-numeric or non-positive value is refused rather than replaced. The line is printed locally and nothing is committed anywhere, which is byte-identical to the pre-#741 behaviour. |
| `PRISMAQUANT_FULL_SEQUENCE_KL` | `0` | `kl_measurement.py:75` (`resolve_kl_scope`) | Score all positions instead of the last-token hook screen. Legacy env override only: an explicit `kl_scope=` argument always wins. |
| `PRISMAQUANT_BF16_REDUCED_PRECISION_REDUCTION` | unset | `matmul_arithmetic.py` (`bf16_reduction_from_environment`), through `pin_matmul_arithmetic` at the joint AURA entry point | The only value is `off`: it pins `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` to False and stamps `allow_bf16_reduced_precision_reduction: false` into `joint_aura.arithmetic_identity`, the Stage A chain arithmetic stamp and the Stage A run identity, so the join refuses a quantum run under another setting. Unset keeps PyTorch's default (True) and stamps nothing, byte-identical to the behavior before the flag was pinned. `on` spells the default and is refused, like any other value. Sealed in the campaign container spec's `env`. PQ #1028: at Stage B capture batch 8 the flag on moved the per-operator statistics 25 to 50 times further from an FP32-accumulation reference and changed 129 of 16384 routings; off matched batch 1. Tests: `tests/test_matmul_arithmetic.py`. |
| `PRISMAQUANT_DETERMINISTIC` | `0` | `build_production_cache.py:505` | Deterministic algorithms + `CUBLAS_WORKSPACE_CONFIG` for the render path. |
| `PRISMAQUANT_MASK_CUDA_DURING_META_INIT` | `1` | `streaming_model.py:114` | Hide CUDA during meta-device model construction. |
| `PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT` | unset | `perturbed_x_cache.py:799` / `:1099` | Declares that weights are staged by the caller holding the staged-weight lifetime; also flips the `STRICT_ASSIGNMENT_COVERAGE` default to ON. (Its other reader, `kl_sensitivity_probe`, was walled 2026-07-30 — `archive/l3_propagated_2026-07-30/`.) |
| `PRISMAQUANT_SHARED_WEIGHT_FORMAT_CACHE` | unset | `perturbed_x_cache.py:470` / `:821` | Share one rendered-format cache across perturbed-X passes. |
| `PRISMAQUANT_PROD_ACT_SCALES` | unset | `perturbed_x_cache._maybe_clip_activations`; `NativeRenderLevers.resolve` | Use production activation scales in the emulation hooks. |
| `PRISMAQUANT_FUSED_KERNEL_NVFP4` / `_OVER_PROD_CACHE` | unset | `perturbed_x_cache.py:865` / `:875` | Route emulation through the fused NVFP4 kernel, optionally in preference to the production cache. |
| `PRISMAQUANT_NVFP4_FUSED_JIT_WARMUP` | unset | `kernels/nvfp4_fused.py:365` | Pre-JIT the fused NVFP4 kernel. |
| `PRISMAQUANT_DISABLE_RTN_COMPILE` | `""` | `format_registry._make_rtn` | Pin the RTN quantize/dequantize hot path to eager instead of `torch.compile`. |
| `PRISMAQUANT_IQ_COMPILE_SWEEP` | `1` | `gguf_iq_formats.py:181` | `torch.compile` the GGUF IQ-quant sweep kernels. |
| `PRISMAQUANT_TMPDIR` | unset | `sensitivity_probe.py:88` (then `TMPDIR`, `sensitivity_probe.py:89`) | Scratch directory for probe temporaries. **Never point either at `/tmp`** — see the operational landmines. |
| `PRISMAQUANT_SCRATCH_TIERS` | unset (job `TMPDIR`) | `pact_campaign_hessian` and `pact_campaign_probe` use `hardware_tiers.scratch_tiers` | Stage 0 Fisher and Stage 1 replay plane directories: `path`, `bytes_per_second` (fastest first; two or more tiers each declare a positive rate, and tiers of equal rate stripe a plane slot by slot), optional `max_bytes`, and `rdma: true` for an NFS-over-RDMA mount (which must then declare `max_bytes`). Placement preserves the captured values (`flux_jobs._scratch_tiers_environment`). |
| `PRISMAQUANT_VALIDATION_PROD_CACHE` / `_DIR` / `_LRU_GB` | unset / unset / `16` | `validation_harness.py:303` / `:308` / `:311` | Production cache wiring for the validation harness. |
| `PRISMAQUANT_VALIDATION_SKIP_END_KL` | `0` | `validation_harness.py:248` | Skip end-KL in the harness (smoke only). |
| `PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE` | unset | `validation_harness.py:392` | WikiText stride for the harness PPL screen. |
| `PRISMAQUANT_VALIDATION_FAKE_METRICS` | unset | `validation_harness.py:166` | Test-only metric injection. Never set in a run whose numbers will be cited. |
| `PRISMAQUANT_SMOKE_MODEL` / `_SAMPLES` / `_SEQLEN` / `_SEED` / `_DETERMINISM` | unset / `2` / `32` / `12345` / `0` | `tools/smoke_graph_memory.py:97` / `:138` / `:136` / `:211` (defaulted at `:75`) / `:25` | Graph-memory smoke harness knobs. `_MODEL` names a **local** path or cached HF repo id (the smoke never downloads; unset probes three small Qwen ids with `local_files_only=True`). Caveat: this harness also `setdefault`s the retired L2/L3 graph selectors at `:66-74`, so those lines are not evidence that any of them is still read — see §9. |

## 6. Non-`PRISMAQUANT_` shell vars read directly by Python

A coupling worth knowing: several `run-pipeline.sh` variables are read straight
out of `os.environ` by library code, so they act on library defaults even when
the corresponding CLI flag is absent.

The Rust engine variables (`PQ_*_RS*`, `PACT_SOLVE_RS*`,
`PRISMAQUANT_MEASURED_PRICES_RS*`) are not optional (#5975). Each bridge asks
`prismaquant/rust_engines.py` `locate_engine` for its engine. The crate's own
variables win. When they are unset, the engines built from this checkout
(`rust/target/engines.json`, written by `python tools/build_rust_engines.py`; an
entry counts only while the crate's sources still hash to its `source_sha256`),
then the engines of an installed platform wheel
(`prismaquant/_rust_engines/engines.json`, #5976), then
the published fleet build (`prismaquant/rust_bins_manifests.json`, when that
crate's directory is on the host) give the engine, after an `O_NOFOLLOW` SHA-256
check. A binary bridge runs a sealed copy of the bytes it verified. If the
engine is missing, set its path or build the engines.

| env var | default | read at |
|---|---|---|
| `NSAMPLES` | `32` | `autoscale.py:403`, `streaming_model.py:881` |
| `SEQLEN` | `1024` | `autoscale.py:404`, `streaming_model.py:882` |
| `LAYERS_PER_SHARD` | `1` | `autoscale.py:406`, `streaming_model.py:879-880` |
| `CACHE_HEADROOM_GB` | — | `autoscale.py:407`, `streaming_model.py:871` |
| `PREFETCH_WORKERS` | `auto` | `incremental_probe.py:2959`; `streaming_model.py:284` |
| `PREFETCH_MIN_AVAILABLE_GB` | `auto` | `incremental_probe.py:2963`, `streaming_model.py:301` |
| `PREFETCH_LOOKAHEAD` | `auto` | `incremental_probe.py:2954` |
| `ACTIVATION_ROWS_LIMIT` | `256` | `incremental_probe.py:2979` |
| `PQ_ALLOCATOR_CORE_ENGINE`, `PQ_ALLOCATOR_CORE_RS_LIB`, `PQ_ALLOCATOR_CORE_RS_SHA256` | `rust` (the only value since #6074); unset: `rust_engines.locate_engine` (#5975) | `allocator_core_rs.py`: engine mode, cdylib path and the pin of its bytes for the `solve_allocation` DP kernel |
| `PQ_IO_RS`, `PQ_IO_RS_SHA256` | unset: `rust_engines.locate_engine` (#5975) | `io_rs.py`: cdylib path and the pin of its bytes for the fused read/copy/shard SHA-256 primitives and the spill ring. Bazel builds it, and `tools/bazel/runtime.py` sets both variables for every test that imports this module. |
| `PRISMAQUANT_MEASURED_PRICES_RS`, `PRISMAQUANT_MEASURED_PRICES_RS_SHA256` | unset: `rust_engines.locate_engine` (#5975) | `measured_prices_rs.py`: binary path and the pin of its bytes for the `bootstrap_sum` kernel |
| `TMPDIR` | — | `sensitivity_probe.py:89`, `validate_assignments_kl.py:963` |
| `VLLM_URL` | `http://localhost:8000` | `validate_quantized_model.py:507` |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | set by the allocator | `allocator.py:1215-1216` |
| `CUBLAS_WORKSPACE_CONFIG` | set under `PRISMAQUANT_DETERMINISTIC` | `build_production_cache.py:519` |
| `PQ_SERVE_IMAGE` | none — **fails closed** | `tools/measure_vllm_full_kl.py`, `tools/measure_vllm_wikitext_ppl.py` |
| `PQ_JOINT_QUANTA_RS` / `PQ_JOINT_QUANTA_RS_SHA256` / `PQ_JOINT_QUANTA_RS_MODE` | unset: `rust_engines.locate_engine` (#5975); mode `auto` | `joint_quanta_rs.py`; absolute normalized path of `libpq_joint_quanta_rs.so` (`rust/crates/pq-joint-quanta-rs`), its SHA-256 (set together), and `auto` (default) or `rust` (#6074 removed `python`). **Fails closed**: in every mode a bad setting (unknown mode, one variable alone, a padded, relative, NUL-holding or unnormalized path, a malformed pin) raises before the input is looked at. Both modes verify the file on the first call that names the pair (symlink on the path, non-regular file, pin mismatch, load or ABI failure raise), load it from a sealed memfd (kept open with the handle) and cache the handle for the process. In `auto` the engine declines where Python must decide; in `rust` a decline raises. A fault or a malformed reply raises in both. Bazel builds it, and `tools/bazel/runtime.py` sets the variables for every test that imports this module. |
| `PQ_RESOURCE_REPORT_RS` / `PQ_RESOURCE_REPORT_RS_SHA256` | unset: `rust_engines.locate_engine` (#5975) | `resource_report_rs.py`; absolute path of the `pq-resource-report-rs` binary (`rust/crates/pq-resource-report-rs`) and its SHA-256. **Fails closed**: when the path is set, a blank or relative path, a symlink, a non-regular file, a missing or malformed pin, or bytes that do not hash to the pin raise before the input is looked at. The verified bytes run from a sealed memfd. A `defer` reply, crash or malformed reply raises. The pin alone (no path) also raises. Bazel builds it, and `tools/bazel/runtime.py` sets the variables for every test that imports this module. |
| `PQ_SHIPCARD_RS` | unset: `rust_engines.locate_engine` (#5975) | `prismaquant/shipcard_rs.py`: absolute path of the `pq-shipcard-rs` engine (#5649) |
| `PQ_SHIPCARD_RS_SHA256` | none — required with `PQ_SHIPCARD_RS`, **fails closed** | `prismaquant/shipcard_rs.py`: the engine's lowercase SHA-256 |
| `PQ_SHIPCARD_RS_MODE` | empty | `prismaquant/shipcard_rs.py`: any nonempty value fails closed |
| `PQ_SHIPCARD_RS_THREADS` | the CPU affinity | `prismaquant/shipcard_rs.py`: the engine's worker budget, capped at 256 and at the engine's own affinity |
| `PQ_SHIPCARD_RS_PROFILE` | unset | `prismaquant/shipcard_rs.py`: forward the engine's phase timings to stderr |

Set `PQ_SERVE_IMAGE` or pass `--serve-image` to specify the image for measurement.
The measurement tools require this input before they load a model.

## 7. PQX serving contract

The serving runtime defines its flags and defaults. See
`prismaquant/pqx_runtime.py` for the pinned vllm-pqx commit, schema, and
contract digest. PrismaQuant checks the contract and dispatch scope before
it uses the runtime to price a route or promote a proposal.

## 8. GGUF lane (`docs/lanes/gguf.md`)

| env var | default | what it does |
|---|---|---|
| `EXPORT_CONTAINER` | `compressed-tensors` | `gguf` switches stage 4 to skeleton-build + `export_gguf`; the pipeline requires `TARGET_PROFILE=gguf` and `PRODUCTION_CACHE=0`. The `COST_MODE=local` requirement was replaced by the render-faithfulness assertion (re-vet R3): what matters is that the cost render applies the imatrix exactly when the export does, which `PRISMAQUANT_GGUF_IMATRIX` already keys. |
| `PRISMAQUANT_GGUF_IMATRIX` | `1` (`measure_quant_cost.py:1211`) | Activation-weighted (imatrix) k-quant scale selection in BOTH the batched cost path and the pipeline's export call — keep the two in lockstep or the A/B has a rendering confound |
| `LLAMA_CPP_DIR` | `/home/rob/dq-runs/llama.cpp` | Source of `convert_hf_to_gguf.py` for the skeleton |
| `GGUF_SKELETON` | `WORK_DIR/artifacts/skeleton.gguf` | bf16 skeleton path (built if missing) |
| `GGUF_TOKEN_EMBEDDING_FORMAT` / `GGUF_OUTPUT_FORMAT` | keep skeleton precision | Quantize `token_embd` / `output` (llama.cpp presets use Q2_K / Q6_K) |

## 9. Retired entries, dead tokens, and non-flags

Previously listed in the live tables or here, now removed from the index. Kept
as a record so they are not re-added by a future scrape — the dated-wall
convention of `docs/ARCHITECTURE.md` §11 applied to a flag catalogue.

### 9.1 Retired 2026-08-02 — the L2/L3 graph and cache knobs

`docs/ARCHITECTURE.md` §4.4 walled both levels of the old cascade on
2026-07-30 (`archive/l3_propagated_2026-07-30/`, re-vet **R4**), moving the L3
half of `kl_measurement.py` to
`archive/l3_propagated_2026-07-30/prismaquant/kl_measurement_l3.py`. §4 kept
documenting that walled subsystem's knobs as if they were live, with
pre-split line numbers: `kl_measurement.py` is **1,246 lines** today and the
rows cited lines up to `:5516`. Every token below was re-grepped over
`prismaquant/`, `tools/`, `scripts/` and `pipeline.py` on 2026-08-02 and has
**zero readers outside `archive/`**.

Note the trap that kept these alive: `tools/smoke_graph_memory.py:63-75`
`setdefault`s most of them. That is a **writer**, not a reader — the smoke
drives the walled L2/L3 stack, so nothing consumes the values.

| token | last reader | verdict |
|---|---|---|
| `PRISMAQUANT_L3_CUDA_GRAPHS` | `kl_measurement_l3.py:3969`, `:4403` | RETIRED — walled. Still written by `tools/smoke_graph_memory.py:67`. |
| `PRISMAQUANT_COORD_LANE_CUDA_GRAPHS` | `kl_measurement_l3.py:2872`, `:3051`, `:3453`, `:3617` | RETIRED — walled. Still written by `tools/smoke_graph_memory.py:69`. |
| `PRISMAQUANT_COORD_LANE_CUDA_GRAPH_CACHE_SIZE` | `kl_measurement_l3.py:1361` | RETIRED — walled. Still written by `tools/smoke_graph_memory.py:72`. |
| `PRISMAQUANT_COORD_LANE_BATCH` | none, ever | **Set but never read** — written by `tools/smoke_graph_memory.py:68` (not `:72`, as this table previously said), consumed by nothing. |
| `PRISMAQUANT_COORD_REPLAY_CACHE` | `kl_measurement_l3.py:2857`, `:3437` | RETIRED — walled. Still written by `tools/smoke_graph_memory.py:70`. |
| `PRISMAQUANT_L3_PREQUANT_CACHE` / `_RESERVE_GB` / `_RESERVE_FRACTION` / `_PEAK_MULTIPLIER` | `kl_measurement_l3.py:2766`, `:3336`, `:3823`, `:4274`; reserves `:312`, `:316`, `:322` | RETIRED — walled. |
| `PRISMAQUANT_L3_FROZEN_PERTURBED_CACHE` | `kl_measurement_l3.py:2772`, `:3342`, `:3830`, `:4280` | RETIRED — walled. |
| `PRISMAQUANT_L3_MAX_LANES_MEM_HEADROOM_GB` / `_FRACTION` | `kl_measurement_l3.py:2614`, `:2658` | RETIRED — walled. |
| `PRISMAQUANT_L3_MIN_HOST_MEM_GB` | `kl_measurement_l3.py:355`, `:364`, `:377` | RETIRED — walled. The `GPUMemoryBudgetExceeded` host-memory floor it named is gone with the L3 pair/scout path; `PRISMAQUANT_HOST_MEM_RESERVE_GB` / `_FRACTION` (§4) are the live analogues. |
| `PRISMAQUANT_EMPTY_CACHE_EACH_REPLAY_BATCH` | `kl_measurement_l3.py:152` | RETIRED — walled. |
| `PRISMAQUANT_ALLOW_PYTORCH_FALLBACK` | `archive/orphans_2026-07-30/prismaquant/_fast_kernel_guard.py:42` | RETIRED — walled 2026-07-30 (re-vet **R19**). The guard that read it (`require_fast_kernels`) lost its only caller when `polish_from_assignment` was archived 2026-05-15. **Principle 9's kernel-performance gate is manual today** — `docs/ARCHITECTURE.md` §12 (LOW). |
| `PRISMAQUANT_FROZEN_WEIGHT_CACHE_MIN_FREE_GB` | none, ever | **DEAD** — no occurrence anywhere in the tree; it was only ever a slash-suffix in the §4 row beside two real flags. The live free-memory floor is `PRISMAQUANT_FROZEN_WEIGHT_CACHE_MIN_FREE_FRACTION`. |
| `PRISMAQUANT_DO_NO_HARM_MIN_GAIN` | none, ever | **DEAD** — no occurrence anywhere in the tree; the documented default `0.0` was fiction. The live analogue is `PRISMAQUANT_RENDER_GATE_MIN_GAIN` (a different gate). This is the token `docs/ARCHITECTURE.md` **D18** asks to delete outright; it is kept here as a ledger row instead, because a scrape that re-adds a fictional flag is the failure the row exists to prevent. |

### 9.2 Dead tokens and non-flags

| token | verdict |
|---|---|
| `PRISMAQUANT_L2_CUDA_GRAPHS` | **DEAD** — never read. Sole occurrence is the comment at `perturbed_x_cache.py:1243` ("intentionally not applied here"). |
| `PRISMAQUANT_PATCH_SENTINEL` / `PRISMAQUANT_CHANNEL_SENTINEL` / `PRISMAQUANT_FULL_SENTINEL` | **Not env vars.** Python module-attribute name constants `_PRISMAQUANT_*_SENTINEL` (`sensitivity_probe.py:853-855`), used with `setattr`/`getattr`. |
| `PRISMAQUANT_GRAPH_POOL` | **Not an env var.** Module global `_PRISMAQUANT_GRAPH_POOL` (`kl_measurement.py:111`). |

## 10. Discovering live flags

There is deliberately no hand-maintained exhaustive flag list. The previous
snapshot mixed producer, archived, and externally owned runtime selectors and
drifted as soon as the runtime moved repositories. Sections 1–9 document the
supported PrismaQuant policy knobs by subsystem. For a mechanical source audit,
search live producer code directly, for example:

```bash
rg -o 'PRISMAQUANT_[A-Z0-9_]+' prismaquant scripts tools \
  | cut -d: -f2 | sort -u
```

That inventory is diagnostic rather than a stability promise: a token may be a
compatibility check, refusal, or research switch rather than a supported knob.
Serving-runtime flags are defined and documented only by the exact pinned
commit (§7). `PQ_EXPORT_VECTOR_CHUNK` and the native-engine flags of
§6 (`PQ_*_RS*`) are the live producer flags outside the `PRISMAQUANT_`
namespace.

## 11. Disabling for debugging

To revert a single flag for A/B comparison:

```bash
PRISMAQUANT_ACT_CACHE_ASYNC=0 \
  python -m prismaquant.incremental_probe ...
```

To revert ALL perf flags (legacy v20 behavior):

```bash
for f in ACT_CACHE_ASYNC \
         DIRECT_CUDA_LOAD COST_PREFETCH_ACT BATCHED_NVFP4_EXPORT; do
    export "PRISMAQUANT_$f=0"
done
```

Two traps when doing this:

- `PRISMAQUANT_GPTQ_DAMP_SWEEP` used to have **different defaults in the
  exporter and in `kl_sensitivity_probe`**; D5 closed 2026-07-30 and the probe
  is walled (§2). There is now one reader and one default (`0`), but pinning it
  explicitly in an A/B is still the cheap habit.
- Extension residency shifts allocator addresses and moves confident-KL by up
  to ±17% between arms (historical measurement. The effect
  is a property of loading a plugin extension, not of that plugin). For a served
  plugin-lane comparison, use the same-process A/B harness and residency
  controls documented by the exact pinned runtime commit; runtime selector names and defaults are intentionally not repeated
  here.
