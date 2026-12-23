# PrismaQuant

**Mixed-precision LLM quantization (PQ) with PACT v2 rate-distortion allocation — serving `compressed-tensors` natively on unforked vLLM alongside unrotated continuous-rate trellis quantization via PQX / URTQ (wire token `utq1`).**

[Website (`prismaquant.org`)](https://prismaquant.org) · [Published Models (Hugging Face)](https://huggingface.co/rdtand) · [AURA Paper (PDF)](paper/main.pdf) · [Architecture](docs/ARCHITECTURE.md)

PrismaQuant replaces hand-tuned per-layer precision heuristics with physical measurement and exact multi-constraint optimization. **PACT v2** combines **Joint AURA / B2** production-faithful sensitivity with exact integer wire bytes, live GPU resident-memory censuses, and A/A-qualified kernel commingling receipts — solved as an exact multi-constraint frontier by `pact-solve-rs` and gated on held-out full-vocabulary vLLM KL before publication.

[Published Artifacts](#published-artifacts) · [PQX / URTQ Integration](#pqx--urtq-integration) · [How PACT v2 Works](#how-pact-v2-works) · [Containers & Hardware Tiers](#containers--hardware-tiers) · [Architectures](#architectures) · [Quick Start](#quick-start) · [Rust Engines & Layout](#rust-engines--layout) · [Build, CI & Method Discipline](#build-ci--method-discipline) · [License](#license)

---

## Published Artifacts

All headline quality numbers below are **served-artifact measurements** (exact full-vocabulary vLLM KL-vs-BF16, direct perplexity, tail metrics, or deterministic served benchmarks) — never local proxy screens.

The artifact family has **1.77M+ cumulative downloads** across **25 published models** on Hugging Face ([`rdtand`](https://huggingface.co/rdtand); live counts and interactive allocation maps at [prismaquant.org/artifacts](https://prismaquant.org/artifacts), verified 2026-12-21):

- **Qwen3.8-27B PrismaAQUA 5.5 bpp (23.6 GB):** Served KL **0.0338** mean / **0.292** p99 (truncated-teacher lower bound); WikiText-2 PPL **9.580** vs BF16 **9.361**.
- **Qwen3.6-27B PrismaAURA 5.5 bpp (23.6 GB):** ToolEvalBench **91 / 100** vs BF16 **86 / 100** (hardmode, temp 0, same seed); served KL-vs-BF16 **0.0342** (−40.9% over the prior AURA build at the same 5.5 bpp).
- **Ornith-1.0-35B-A3B PrismaAURA 4.75 bpp + MTP (24.6 GB):** Served confident KL-vs-BF16 **0.0143** (98.6% top-1 agreement, 91.3% MTP position-0 acceptance).
- **Qwen3.6-35B-A3B 4.75 bpp (22.9 GB):** Wins **8 of 9** zero-shot metrics vs uniform NVFP4 while shipping **2 GB smaller** with ~90 fewer Linears in BF16 (mean zero-shot delta −0.56 pp vs −2.21 pp).

| Model | Published Artifacts |
|---|---|
| Qwen4-35B-A3B | [PrismaQuant URTQ (7 branches: 2.22–5.67 bpp, 12–24 GB VRAM, Vision, MTP)](https://huggingface.co/rdtand/Qwen4-35B-A3B-PrismaQuant-URTQ) |
| Qwen3.8-27B | [PrismaAQUA 5.5 bpp](https://huggingface.co/rdtand/Qwen3.8-27B-PrismaAQUA-5.5bit-vllm) · [PrismaScout AQUA Vision 20GB](https://huggingface.co/rdtand/Qwen3.8-27B-PrismaScout-AQUA-Vision-20GB) |
| Qwen3.6-27B | [PrismaAURA 5.5 bpp](https://huggingface.co/rdtand/Qwen3.6-27B-PrismaAURA-5.5bit-vllm) · [5.31 bpp prior flagship](https://huggingface.co/rdtand/Qwen3.6-27B-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm) (DOI 10.57967/hf/8656) · [v1 5.5 bpp](https://huggingface.co/rdtand/Qwen3.6-27B-PrismaQuant-5.5bit-vllm) |
| Qwen3.6-35B-A3B | [4.75 bpp](https://huggingface.co/rdtand/Qwen3.6-35B-A3B-PrismaQuant-4.75bit-vllm) |
| Ornith-1.5-35B-A3B | [AQUA 25GB](https://huggingface.co/rdtand/Ornith-1.5-35B-A3B-PrismaQuant-AQUA-25GB-vllm) |
| Ornith-1.0-35B | [PrismaAURA 4.75 bpp + MTP](https://huggingface.co/rdtand/Ornith-1.0-35B-PrismaAURA-4.75bit-vllm-MTP) |
| Tencent Hy3 295B-A21B | [5.3 bpp CT + MTP, 2× Spark](https://huggingface.co/rdtand/Hy3-295B-A21B-PrismaQuant-5.3bit-2xSpark-vllm) · [2.8 bpp GGUF, single Spark](https://huggingface.co/rdtand/Hy3-295B-A21B-PrismaQuant-2.8bit-gguf-vllm) *(no KL claims: BF16 teacher does not fit on target hardware; load, smoke & bit-exact checks only)* |
| Qwen3.5-122B-A10B | [4.75 bpp](https://huggingface.co/rdtand/Qwen3.5-122B-A10B-PrismaQuant-4.75bit-vllm) |
| Mistral-Medium-3.5-128B | [4.75 bpp](https://huggingface.co/rdtand/Mistral-Medium-3.5-128B-PrismaQuant-4.75-vllm) |
| MiniMax-M2.7 | [3.20 bpp](https://huggingface.co/rdtand/MiniMax-M2.7-PrismaQuant-3.20bit-vllm) |
| Gemma4-31B-IT | [6 bpp](https://huggingface.co/rdtand/Gemma4-31B-IT-PrismaQuant-6bit-vllm) · [5.5 bpp](https://huggingface.co/rdtand/Gemma4-31B-IT-PrismaQuant-5.5bit-vllm) |
| LFM2.5-8B-A1B | [6.5 bpp](https://huggingface.co/rdtand/LFM2.5-8B-A1B-PrismaQuant-6.5bit-vllm) |

---

## PQX / URTQ Integration

**PQX** (`--quantization pqx`) is PrismaQuant's unrotated trellis wire container (`pqx-1.0`) and out-of-tree vLLM plugin (`vllm-pqx` + `pqx-ext`), paired with **URTQ** (*Unrotated Trellis Quantization*; wire token `utq1` in `pqx-1.0` for binary compatibility). The PQX lane spec ([`prismaquant/lane_specs/pqx.json`](prismaquant/lane_specs/pqx.json)), URTQ (`utq1`) encoder, PACT activation selector, and `prismaquant.pqx_compile` compiler are on `main` as a format-only lane across CUDA and ROCm GPUs (not yet wired into `run-pipeline.sh`'s automatic export arm).

`utq1` encodes weight tiles with a QTIP-family bitshift trellis across 14 rates (`1.0–7.0` bpw in `0.5`-bit steps, plus `8.0` bpw), **zero channel rotation** (diagonal input/output scaling only), and an inline basis-matched cubic reconstruction map (`z(1 + z²)`), avoiding stored lookup codebooks and runtime rotation passes. Mixed `pqx-1.0` checkpoints combine URTQ (`utq1`) trellis, native FP8 E4M3, and BF16 leaves in one safetensors release.

### Historical Pre-Rename Qwen3-4B Measurements

End-to-end `vLLM --quantization pqx` measurements on **Qwen3-4B** at equal 4-bit stream rate (`252/252` native `FULL_AND_PIECEWISE` CUDA/HIP graphs, `0 B` resident delta vs solver) compare the pre-rename URTQ wire against a matched 4-bit rotated linear `mul1` control on each device separately (plugin revisions and teacher hashes differ across the two devices; `kl_max` is the maximum of 8 per-sequence KL window means):

- **NVIDIA GB10 (`sm_121`, CUDA, B=8):** Pre-rename URTQ reaches **KL 0.0575** (`kl_max 0.0964`, PPL **20.72**) vs **0.1217** (`kl_max 0.1452`, PPL **20.25**) for `mul1` (**2.12× lower KL**, **1.51× lower `kl_max`**) and decodes at **523.1 tok/s** (**+5.1%** vs `497.8 tok/s` for `mul1`).
- **AMD RX 9070 XT (`gfx1201`, ROCm, B=1/8/32):** Pre-rename URTQ reaches **KL 0.0570** (`kl_max 0.0949`, PPL **20.70**) vs **0.1222** (`kl_max 0.1557`, PPL **20.29**) for `mul1` (**2.15× lower KL**, **1.64× lower `kl_max`**) and decodes at **137.1 / 649.7 / 2,009.0 tok/s** (`0.48 / 2.15 / 6.65 tok/J`) vs `110.3 / 645.8 / 886.4 tok/s` for `mul1` (**+24.3%** at B=1, **+0.6%** at B=8, **2.27×** at B=32).
- **Current verification & scope limits:** These receipts come from the pre-rename wire; end-to-end verification on the renamed `utq1` wire remains pending. End-to-end prefill throughput at `B=8, M=4096` currently trails the `mul1` control (`2,911` vs `7,204 tok/s` on GB10; `5,871` vs `11,075 tok/s` on RX 9070 XT) and is under optimization; the flagship Qwen4-35B-A3B URTQ family is now published at [`rdtand/Qwen4-35B-A3B-PrismaQuant-URTQ`](https://huggingface.co/rdtand/Qwen4-35B-A3B-PrismaQuant-URTQ).

### Historical PACT v2 Validation & Pipeline Receipts

The measurements below document earlier PACT v2 validation runs on the superseded Tessera lane and the decoupled Stage 1 pipeline:

- **LFM2.5-8B-A1B Hybrid Dense+MoE (predecessor Tessera `T=2` lane, GB10, `2,142` quantizable Linears):** Zero-heuristic 3-family allocation (`wave2b-wire-match`, `4.06 bpp`, `5.55 GB` resident) beats uniform `BF16 R1024` on **8/8 held-out windows** (`KL 0.1928` vs `0.2124`, `PPL 49.54` vs `49.67` BF16 teacher). The Kneedle knee (`compact-3774`, `3.77 bpp`) cuts KL **−30.4%** vs uniform `E2M1@T2` (`0.1989` vs `0.2860`) and **−43.8%** vs `T=1`. Under stock vLLM `FULL_DECODE_ONLY` CUDA graphs, frontier PACT checkpoints decode **1.22–1.73× faster** than the BF16 teacher (`65.1 / 185.5 / 300.6 tok/s` at B=1/4/8 vs `53.2 / 115.5 / 173.7 tok/s`). ([Full GB10 report](docs/measurements/2026-12-03-pact-v2-lfm25-8b-a1b-t2-gb10.md))
- **Qwen3-0.6B Full-28-Layer Crossover (predecessor Tessera lane, GB10, `196` Linears):** Under tight-RAM decode (`3.81 bpp`), PACT v2 selects W4A16+W4A8 (`0` W4A4), cutting full-vocab KL **4.46×** vs uniform W4A4 (`0.1391` vs `0.6208`, 8/8 windows) and trimming live GPU RAM **−44.8%** vs unconstrained decode. Under a prefill latency SLO with headroom, the same solver shifts to W4A8 (`2.57×` faster M512 prefill vs isolated W4A16). ([Full GB10 report](docs/measurements/2026-12-02-pact-v2-full-model-gb10-e2e.md))
- **Qwen4-35B-A3B Stage 1 B2 Scoring (decoupled NVMe-tap pipeline, GB10):** Native `qwen4_exp` profile achieves **4.33× faster** scoring, **4.96× more work/J**, and `63.5 GB` vs `87.1 GB` peak cgroup memory on the 2-sequence GB10 Stage 1 slice at `2.34e-6` max relative diff, with untied `lm_head` and MTP support. ([Stage 1 report](docs/measurements/2026-12-07-qwen4-stage1-b2-gb10.md))

---

## How PACT v2 Works

Mixed-precision quantization has two orthogonal parts: **local rounding** (given a fixed format, how to encode one weight matrix via GPTQ, scale optimization, or trellis coding) and **global allocation** (which format, bitrate, and activation contract each weight matrix or MoE stack should receive under real wire, VRAM, and latency limits). PrismaQuant solves the global problem in five fail-closed stages:

```text
Stage 1: Probe / Joint AURA (B2) ──► production-rendered ΔKL sensitivity per Linear & routed MoE stack
            │                        (streaming / NVMe-tap decoupled passes bound RAM for 35B–295B+)
Stage 2: Physical Pricing        ──► exact wire bytes + live resident VRAM census
            │                        + A/A-qualified kernel commingling latency (commingling_penalties.v1)
Stage 3: PACT v2 Exact Solver    ──► pact-solve-rs integer frontier search under wire, VRAM & SLO caps
            │                        (independently repriced & verified against canonical optima)
Stage 4: Container Export        ──► exported/ (compressed-tensors, Tessera, or PQX / URTQ via pqx_compile)
            │                        (one canonical weight cache — priced bytes == shipped bytes)
Stage 5: Served Frontier & Gate  ──► held-out full-vocab vLLM KL, PPL, tail (p99/kl_max),
                                     uniform-control dominance, route census & tamper-evident shipcard
```

- **Production-faithful sensitivity (Joint AURA / B2):** Replaces layer-local proxy costs with full-model KL-Fisher probes multiplied against the **exact production-rendered weight error** that ships — eliminating rendering confounds between costing, validation, and export. On served A/Bs, per-Linear cost fidelity delivered **−38.5% KL** whereas pairwise cross-layer interaction modeling delivered only **−1.5%**; full derivations and rejected-methods records live in [`paper/main.pdf`](paper/main.pdf).
- **Exact multi-constraint search (`pact-solve-rs`):** Instead of heuristic bans or unconstrained bit budgets, PACT v2 optimizes over exact integer wire bytes, per-rank live resident VRAM, and measured cross-family kernel commingling deltas (`12.5–68.1×` faster than the Python reference on completed full-model Qwen3-0.6B cases, `10.6–10.8×` on synthetic MoE, plus recovering a tight-RAM case where Python hit its 8M dominance-check limit, with zero replay discrepancies; [benchmark](docs/measurements/2026-12-02-pact-solve-rs-benchmark.md)).
- **Surrogates generate, real KL selects:** The solver generates Pareto proposals; the shipping checkpoint is selected on held-out **real end-to-end served KL**, checked against a byte-matched uniform control, and sealed into a digest-verified shipcard (`pq-shipcard-rs`).

---

## Containers & Hardware Tiers

### Output Containers

| Container | Status | Runtime | Formats & Role |
|---|---|---|---|
| **`compressed-tensors`** | Production (`main`) | Stock unforked vLLM (`--quantization compressed-tensors`) | Native `NVFP4` (W4A4), `FP8_DYNAMIC` / `FP8_E4M3` (W8A8), `BF16` passthrough, and lossless `FP8_SOURCE` passthrough; CUTLASS kernels on Blackwell. |
| **`PQX` / `URTQ` (`utq1`)** | On `main` (format-only lane; `prismaquant.pqx_compile`) | Unforked vLLM + out-of-tree `vllm-pqx` / `pqx-ext` plugin (`--quantization pqx`) | CUDA + ROCm unrotated continuous-rate trellis (14 rates: `1.0–7.0` bpw in `0.5`-bit steps, plus `8.0` bpw), native FP8 E4M3, and BF16 leaves in one `pqx-1.0` checkpoint, succeeding Tessera. |
| **[Tessera](https://github.com/RobTand/tessera)** | Superseded predecessor (retained in `main`) | Unforked vLLM + out-of-tree `tessera.serving` plugin | `T=1`/`T=2` activation contracts (`q256` grid), fail-closed against [`tessera_serving_runtime_pin.json`](prismaquant/tessera_runtime/tessera_serving_runtime_pin.json); retained in `main` for existing export paths and historical validation records while new trellis work moves to `PQX` / `URTQ`. |

*Deprecated and archived containers:*
- **GGUF** is deprecated with no further enhancements ([historical reference](docs/lanes/gguf.md)).
- **Gridbook** (`EXPORT_CONTAINER=nvfp4_cb`) was retired and archived 2026-09-02 ([archive](archive/gridbook_lane_2026-09-02/)).

### Platform & Memory Tiering

PACT platform tiers define format menus. Use `--platform` with a device ID to check the selected operators against attested platform capabilities; an edition alone makes no device check.

- **PACT platform tiers ([`pact_platform_tiers.py`](prismaquant/pact_platform_tiers.py)):**
  - `blackwell` (`sm_100`, `sm_120`, `sm_121` GB10): `W4A4 + W8A8 + W16A16`
  - `fp8` (`sm_89`, `sm_90`, RDNA4 `gfx1201`, CDNA3 `gfx942`, Apple M5): `W8A8 + W16A16`
  - `a16` (Ampere `sm_80`/`sm_86`, RDNA3/3.5 `gfx1100`/`gfx1151`, Apple M1–M4): `W16A16`
- **Topology-aware scratch tiering ([`hardware_tiers.py`](prismaquant/hardware_tiers.py)):** Queries device capabilities directly (`is_integrated`) rather than hardcoding host names. On unified memory (DGX Spark, Apple Silicon), Host RAM shares the physical pool and is never treated as a spill tier; on discrete GPUs, pinned Host RAM is Tier 1 before bandwidth-ordered local NVMe or RDMA-backed scratch tiers.

---

## Architectures

First-class profiles in `prismaquant/model_profiles/`:

- **Qwen4 MoE (`qwen4_exp`)** — sparse MoE decoder + PLE n-gram embeddings + untied `lm_head` & MTP draft support
- **Qwen3 / 3.5 / 3.6 / 3.8 (`qwen3`, `qwen3_5`, `qwen3_5_dense`)** — dense, routed MoE, packed-3D MoE, Gated-DeltaNet hybrids, and MTP heads
- **LFM2.5** (`lfm2_moe`) — hybrid ShortConv + routed MoE with tied vocabulary support
- **GLM-5.3-Flash** (`glm5_next`) — hybrid linear attention + sparse attention + routed MoE + MTP
- **Tencent Hy3** (`hy_v3`) — 295B/21B-active 192-expert MoE + MTP sidecar
- **DeepSeek-V4-Flash** (vendored transformer + `deepseek_v4` profile) — ~285B total (281,263,734,784 probe-measured quantizable parameters), per-expert-Linear MoE
- **Gemma4** (`gemma4`) — multi-layer-type RoPE, KV sharing, visual/text profiles
- **MiniMax M2 / M2.7 (`minimax_m2`)** — nested per-expert MoE, native-FP8 source
- **poolside Laguna (`laguna`)** — 117B/256-expert sparse MoE with DFlash drafter

Adding a new architecture requires a `model_profiles/` registration (structure spec + small profile class); fused-group and module-naming plumbing is largely auto-derived from the vLLM model class.

---

## Quick Start

Requires **Python >= 3.12**. Optional extras: `pip install -e '.[serve]'` (vLLM), `'.[task-suite]'` (`lm-eval`), `'.[test]'`.

### Serve a published checkpoint

Published `compressed-tensors` checkpoints load directly in stock vLLM (check each model card on [Hugging Face](https://huggingface.co/rdtand) or [prismaquant.org/artifacts](https://prismaquant.org/artifacts) for verified flags and memory headroom):

```bash
vllm serve rdtand/Qwen3.6-27B-PrismaAURA-5.5bit-vllm --host 0.0.0.0 --port 8000
```

For multi-tier catalog-indexed Tessera checkpoints, accept the model license on the Hub, use the image and exact Tessera install command on the model card, install this package, and select a checkpoint for your device:

```sh
pip install -e .
hf auth login
REPO=rdtand/MODEL
python -m prismaquant.pact_checkpoint_catalog --hub "$REPO" select \
  --platform sm_121 --card 128 --mode balanced --vision
```

Run the printed `serve_command` in the model card's specified environment. If `native_revision` is null or absent, repeat the selection with `--output ./checkpoint --acknowledge-engine-args` and run the local command it prints. `--budget` and `--vram-budget` specify resident weight space in decimal GB (excluding KV cache and workspace).

### Run the quantization pipeline

**1. `compressed-tensors` pipeline (vLLM-native):**

```bash
export MODEL_PATH=/path/to/model
export WORK_DIR=./dq-runs/mymodel
export FORMATS=NVFP4,FP8_DYNAMIC,BF16
export TARGET_BITS=4.75
export SELECTION_MODE=validated-surrogate

./prismaquant/run-pipeline.sh
vllm serve "$WORK_DIR/exported" --quantization compressed-tensors
```

**2. PACT v2 exact solver & replay (pure CPU, backed by `pact-solve-rs`):**

```bash
python -m prismaquant.pact_v2_cli --help
```

**3. Standalone re-allocation against existing probe/cost artifacts:**

```bash
python -m prismaquant.allocator --formats NVFP4,FP8_DYNAMIC,BF16 \
  --probe "$WORK_DIR/artifacts/probe.pkl" \
  --costs "$WORK_DIR/artifacts/cost.pkl" \
  --layer-config "$WORK_DIR/artifacts/layer_config.json" \
  --pareto-csv "$WORK_DIR/artifacts/pareto.csv" \
  --target-bits 4.75
```

---

## Rust Engines & Layout

CPU hot paths (exact search, DP allocation, cryptographic I/O, catalog & shipcard verification) are implemented as **14 Rust crates** under `rust/crates/` (Rust editions 2021/2024, built via Bazel `rules_rust`, with `#![forbid(unsafe_code)]` on `pact-solve-rs`):

- **Search & allocation:** [`pact-solve-rs`](rust/crates/pact-solve-rs), [`pq-allocator-core-rs`](rust/crates/pq-allocator-core-rs), `pq-alloc-candidates-rs`, `pq-tessera-allocator-rs`, `pq-frontier-trace-rs`
- **Pricing & cost kernels:** `pq-anchored-cost-rs`, `pq-measured-prices-rs`, `pq-rate-surface-rs`, `pq-joint-quanta-rs`
- **I/O, integrity & tooling:** [`pq-io-rs`](rust/crates/pq-io-rs) (fused `pread`/copy + SHA-256, safetensors streaming, async spill ring), [`pq-catalog-rs`](rust/crates/pq-catalog-rs), [`pq-shipcard-rs`](rust/crates/pq-shipcard-rs), `pq-resource-report-rs`, `pq-graph-rs`

---

## Build, CI & Method Discipline

- **Bazel + BuildBuddy & Mergify:** CPU unit/integration suites and Rust crates build and test hermetically via Bazel on BuildBuddy Remote Execution ([`docs/bazel.md`](docs/bazel.md)), scoped by AST graph-impact selection (`tools/ci/gate_select.py`, `tools/ci/graph_impact_pq.py`, `tools/ci/bazel_selection.py`, `pq-graph-rs`, and shared core `tools/ci/graph_impact.py`; [`docs/ci_gate.md`](docs/ci_gate.md)) and merged through a serial batch **Mergify** queue ([`docs/merge_queue.md`](docs/merge_queue.md)). GPU campaigns and served-KL gates run on admitted GPU hardware via Flux.
- **Promote on the served metric, not proxies:** Every promotion requires exact full-vocab vLLM KL-vs-BF16 and direct PPL on the served artifact at matched budget.
- **KL screens, tails & benchmarks ship:** Mean KL can hide tail regressions; candidates also clear direct PPL, `p99`/`kl_max` tail checks, and deterministic benchmarks.
- **Held-out means held-out:** Selection and evaluation corpora are strictly disjoint from probe/Hessian calibration data.
- **Zero hand-tuned bans:** When an allocation regresses, fix the cost model or physical receipt — never hardcode layer or family bans.
- **No unsupported claims:** Provenance (git commits, contract digests, calibration and assignment hashes) is baked into every shipcard; scale-limited artifacts state their verification limits explicitly.

---

## Documentation

- [prismaquant.org](https://prismaquant.org) — project overview, live Hugging Face artifact table, and interactive allocation explorer
- [`docs/README.md`](docs/README.md) — index of normative design docs, runtime flags, lane records, measurements, and archives
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — full system contract map
- [`docs/bazel.md`](docs/bazel.md) · [`docs/ci_gate.md`](docs/ci_gate.md) · [`docs/merge_queue.md`](docs/merge_queue.md) — Bazel/BuildBuddy CI and Mergify merge queue
- [`paper/main.pdf`](paper/main.pdf) (source: [`paper/main.tex`](paper/main.tex)) — *AURA: Production-Faithful KL–Fisher Allocation*

## Citation

```bibtex
@software{prismaquant2026,
  title  = {PrismaQuant: Mixed-Precision LLM Quantization Selected on Real End-to-End KL},
  author = {Tand, Robert},
  year   = {2026},
  url    = {https://github.com/RobTand/prismaquant},
}
```

Contact: robert.tand@icloud.com.

## Acknowledgements

PrismaQuant builds on a decade of quantization research, including CLADO (Deng et al. 2023), HAWQ-V1–V3 (Dong et al. 2019–2021), CoopQ, AMQ, GPTQ (Frantar et al. 2022) and its Babai-nearest-plane interpretation (Chen et al. 2026), llama.cpp/ggml, Kneedle (Satopää et al. 2011), and Cover & Thomas ch. 13. Full bibliography in [`paper/main.tex`](paper/main.tex).

## License

**The code.** Use, modify and redistribute PrismaQuant for any purpose,
commercial included. Models you make with it are yours: license them however
you like and host them anywhere. The one condition is credit. A model or
service you publish that was made with PrismaQuant must say, in its model card
or README:

> Made with PrismaQuant by Robert Tand - https://github.com/RobTand/prismaquant

The terms are the Apache License 2.0 with the Attribution Addendum in
[LICENSE](LICENSE) (`LicenseRef-PrismaQuant-Attribution-1.0`). With the
addendum, the license is not plain Apache-2.0. Commits and releases made
before the addendum remain under plain Apache-2.0.

**The published models.** The quantized models under
[huggingface.co/rdtand](https://huggingface.co/rdtand) use the
[PrismaQuant Weights License](licenses/PRISMAQUANT-WEIGHTS-LICENSE-1.0.md).
Use them for anything, but don't re-host copies: exact copies on other sites
split the download count that tells people how widely a model is used.
Download from Hugging Face, and have your applications pull from the original
repository. If you want to host a model yourself, make your own with
PrismaQuant and release it wherever you like.
