# PACT v2 Full-Model `LFM2.5-8B-A1B` Hybrid Dense+MoE End-to-End GB10 Validation (`#5592`, Wave 2B)

- **Date:** 2026-12-03
- **Issue:** `RobTand/prismaquant#5592` (`[P2]`) — *Full-model `LFM2.5-8B-A1B` MoE PACT v2 end-to-end GB10 validation*.
- **Code Slice:** PR `#5594` (merged into `main` as `93e7d4304`) added per-block `candidate_formats` menus and `fixed_owners` propagation into `PhysicalSchedule` / `bind_fixed`.
- **Scope:** Full-model (`2,142` quantizable Linears) Stages 1–5 end-to-end GB10 validation under `TESSERA_SERVE_MODE=resident` and `TESSERA_E4M3_DECODE_ONCE="0"`. This campaign exercised `#5594`'s per-block `candidate_formats` menus and `ModelTopology` `fixed_resident` accounting (`fixed_wire = 0`; `fixed_wire_manifest` -> `fixed_owners` propagation was not exercised here and is verified in `#5594`'s unit tests). Additional `TESSERA_E4M3_DECODE_ONCE ∈ {"1", "unset"}` MoE commingling sweeps requested by `#5592` were not collected on `LFM2.5-8B-A1B` in this run, and closing the `shipcard_cli fill-control` byte-matched uniform slot for `pact_native_bf16_mix` remains an explicit publication gate (`uniform_control.status = "acknowledged"`).
- **Related Report:** [2026-12-02-pact-v2-full-model-gb10-e2e.md](2026-12-02-pact-v2-full-model-gb10-e2e.md) (dense `Qwen3-0.6B`, `#5514` / Wave 2A).

---

## 1. Executive Summary (Zero Heuristics)

This campaign validates PACT v2 end-to-end on **`LFM2.5-8B-A1B-BF16`** (`Lfm2MoeForCausalLM`, **`2,142` quantizable Linears** = `30` dense Linears across `16` fused dense modules + `2,112` routed expert Linears across `22` 32-expert MoE stacks; **`7,902,068,736` quantizable parameters**; `38` physical blocks and `37` directed edges across `10` physical edge classes; `18` ShortConv layers explicitly marked `PASSTHROUGH`; embeddings, norms, routers, and `lm_head` excluded from quantizable bpp) on live GB10 (`sparky` / `sparklina`, `img-n`, unforked vLLM + pinned Tessera plugin `e89757b9`, `TESSERA_SERVE_MODE=resident`, `TESSERA_E4M3_DECODE_ONCE="0"`). All assignments emerged strictly from **per-Linear** unbiased B2 Joint AURA (`ΔKL`) scores aggregated onto **per-block** solver choices (`16` fused dense blocks + `22` routed MoE stacks, each stack assigning one format across all `96` expert leaves), exact quantizable container wire bytes, live GPU `resident_tensors` census under fixed resident mode, and A/A-qualified `commingling_penalties.v1` latency — with **zero** family, layer-index, expert-vs-dense, or device heuristics:

1. **`pact_native_bf16_mix` dominates `uniform_bf16_r1024` on quality, tail, size, and observed `M1` decode `tok/J`:**
   - Solved under `full_3family_native/M2048-bf16-r832-match` (`pid=ecddf0a33cd1`), PACT v2 placed `20` dense Linears in `TESSERA_BF16_K1_R1024`, `10` dense Linears in `TESSERA_E4M3_K1_R1088`, `21` routed MoE stacks (`2,016` Linears) in `TESSERA_BF16_K1_R1024`, and `1` routed MoE stack (`96` Linears) in `TESSERA_E4M3_K1_R896`.
   - On live stock vLLM (`f64qBcZCXHH` on `sparklina`, `5,966` native dispatches, `0` fallbacks, **`0 B` resident delta**), compared against `uniform_bf16_r1024` (`f64bu7tf9m9` on `sparky`), it achieves **`4.0590 bpp`** (`4,009,340,806 B` wire, `5.5548 GB` resident — **`-21.53 MB` wire / `-23.46 MB` resident**), **`KL = 0.19309 ± 0.01806`** vs `0.21242 ± 0.02124` (paired **`ΔKL = -0.01933 ± 0.00529`, `t = -3.65`, `7/8` gate windows won**), per-sequence R9 tail **`kl_max = 0.24867`** vs `0.29597` (`-16.0%`), held-out **PPL `50.8560`** vs `52.1679` (`-1.31`), and `M2048` **`11,736.6 tok/s (174.43 ms)`** vs `11,728.9 tok/s (174.49 ms)`. On decode work-per-joule (measured across the two Sparks: `sparklina` vs `sparky`), `pact_native_bf16_mix` gained **`+13.89%`** at `M1` (`5.69` vs `5.00 tok/J`, `58.3` vs `58.1 tok/s`), while reversing at `M4` (`9.360` vs `9.969 tok/J`) and `M8` (`10.778` vs `11.215 tok/J`).
2. **True 3-family `{BF16, E4M3, E2M1}` MoE allocation (`pact_native_e2m1_fast`):**
   - Solved under `full_3family_native/M2048-e2m1-fast` (`pid=5d692ae2bbee`), PACT v2 selected all three native Tessera families simultaneously: `4 BF16_K1_R1024 + 8 E4M3_K1_R1024 + 18 E2M1_K2_R896` dense Linears and `21 E2M1_K2_R896 + 1 E4M3_K1_R896` routed MoE stacks (`3.7775 bpp`, `5.2382 GB` resident — **`-9.57 MB` wire / `-12.13 MB` resident** smaller than `uniform_e2m1_r896`).
   - On live stock vLLM (`f64qBQ8gYKh`, `5,966/0` native dispatches, `0 B` resident delta), it cuts full-vocab KL by **`-14.75%`** (`14.7497%` unrounded) vs `uniform_e2m1_r896` (`0.35413 ± 0.02543` vs `0.41540 ± 0.02865`, paired **`ΔKL = -0.06127 ± 0.01579`, `t = -3.88`, `7/8` windows won**; `kl_max = 0.44902` vs `0.52181`) while sustaining **`16,669.4 tok/s (312.36 tok/J, 122.93 ms)`** at `M2048` (`1.25×` the BF16 teacher's `249.93 tok/J`) and **`10,580.2 tok/s (301.07 tok/J)`** at `M512`.
   - **Honest PPL caveat (`CLAUDE.md` Principle 4):** direct held-out PPL regressed on this aggressive 4-bit mix (`55.0072` vs `51.7366`, `+3.27 PPL`) despite the significant `-14.75%` full-vocab KL drop, reinforcing that mean KL alone never overrides held-out PPL / tail scrutiny.
3. **Strict `img-n` `device_qualified` track (`pact_strict_dense_tight`) & low-bitrate frontier points (`pact_native_e4m3_floor`, `uniform_e4m3_r1024`):**
   - `pact_strict_dense_tight` (`strict_imgn_qualified/M2048-strict-dense-tight`, `pid=6e857148d875`, `24 BF16_R1024 + 6 BF16_R832` dense + `22` `BF16_R1024` routed stacks, `4.0735 bpp`, `5.5709 GB`) verified `0` unmatched cells under strict `cell_launch_agreement` (`f64qBz148ib`), cutting KL `-25.6%` vs `uniform_bf16_r832` (`0.22729` vs `0.30533`, `t = -8.79`, `8/8` windows won) with `kl_max = 0.28793`.
   - `pact_native_e4m3_floor` (`3.5411 bpp`, **`4.9995 GB` resident** — the sole served checkpoint below `5 GB`, `KL = 0.30670`, `M2048 = 13,656.9 tok/s` / `238.66 tok/J`) sits on the frontier beside the neighboring structure-uniform baseline `uniform_e4m3_r1024` (`3.5548 bpp`, `5.0130 GB` resident, `KL = 0.23493`, `PPL = 49.9106`, `M2048 = 14,198.4 tok/s` / `232.02 tok/J`).
4. **Stage 2 stream-priming root cause & live vLLM `M2048` timing agreement:**
   - Diagnosed empty-stream launch bubbles in `ForwardProbe.isolated()`: across the 16 unprimed fit arms, **`3,061 / 3,200 = 95.66%`** of `pos == 0` shuffle draws in `cut_right_ms` spiked (at `M2048`, **`610 / 640 = 95.31%`** vs **`13 / 23,040 = 0.056%`** at `pos > 0`). Calibrated CUDA spin priming in pilot `f63Lo5uugWK` (`1,725,685` cycles, ~`0.80 ms`, vs unprimed baseline `f62YbVKvV1h`) dropped `> +100 µs` spikes from `238` (`51/50/55/43/39`) to `0` (`0/0/0/0/0`) and tightened the `M512 l2_experts->experts` band **`9.06×`** (`338.75 -> 37.38 µs`). The final 22-arm primed receipt (`5e52c1ab...`, `2,000,000` cycles recorded as `isolated_stream_prime_cycles` per census/trial and `census_isolated_stream_prime_cycles` / `trial_isolated_stream_prime_cycles` in `protocol.json`) cleared **`M2048` `90/90` boundaries + `7/7` checkpoints = `0` holds** (while `M1/M4/M8/M512` remain held fail-closed).
   - Across the 4 served PACT arms spanning a `53.4 ms` dynamic range and 3 quantization families, Stage 3 predicted `M2048` forward latency (which already includes a whole-forward checkpoint correction) differed from live synchronized stock vLLM `engine.step()` `M2048` medians by **`+4.64` to `+5.43 ms`** (`0.79 ms` spread across arms; neither instrument attributes that remaining offset to individual unquantized layers). Across all 6 pairs of uniform arms, absolute prediction errors spanned **`0.095–0.418 ms`**.
5. **Fail-closed Stage 5 promotion, selection & all 5 negative controls (`f64xhtXvTfu`, SHA-256 `7056767e...`):**
   - All 4 served PACT replay arms passed `prismaquant.pact_v2_promotion` (`exit 0`, `0 B` resident delta, `5,966/0` native dispatches).
   - `prismaquant.select_validated_frontier --mode best-kl --tail-veto kl_max --acknowledge-outstanding-uniform-control pact-lfm-moe-20261202-stage4-4uniform` evaluated the 4 admitted PACT replays alongside 2 single-format `uniform_controls` (`uniform_bf16_r1024`, `uniform_e2m1_r896`) and 2 `structure_uniform_baselines` (`uniform_bf16_r832`, `uniform_e4m3_r1024`, whose dense and routed rungs differ). Under `--tail-veto kl_max` (`--tail-eta auto`), all 3 frontier points (`pact_native_e4m3_floor`, `uniform_e4m3_r1024`, `pact_native_bf16_mix`) cleared with **zero tail vetoes** and `eta = 0.0` (`source: "absent"`, single-seed receipts). It selected **`pact_native_bf16_mix`** with `selected_pact_standing_preserved: true`, while stamping `uniform_control.status = "acknowledged"` (the byte-matched uniform control remains outstanding; `verify`/publish refuse until `shipcard_cli fill-control` closes it).
   - All 5 negative controls (`r1_raw_selector`, `r1_unadmitted_replay`, `resident_plus_64_bytes`, `wire_digest_tamper`, `manifest_sha256_tamper`) rejected for their exact expected reasons.

---

## 2. Environment, Pinned Runtime & Provenance

| Artifact / Field | Exact Value / SHA-256 |
|---|---|
| Hosts / GPUs | `sparky` & `sparklina` — NVIDIA GB10 (`sm_121`, 140 W TDP envelope, `AArch64`); `dl380g10` (`x86_64`) |
| Container image (`img-n`) | `localhost/prismaquant/spark-vllm-nccl230:img-n` (`id: acc684c06ec79aa303deda50a15c422084690d3252d2449e9702b40de571fe63`, `digest: sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`) |
| Pinned Tessera commit | `e89757b9e39866dd253ca76215c112226724921f` (`runtime_contract.json` SHA-256 `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`, `kernel_build_sha256: d2aad2d3dab65f25e30b6b64e1a87b7814ed6ecc83e7c274be5d233184674af9`) |
| Model / quantizable params | `LFM2.5-8B-A1B-BF16` (`model.safetensors` SHA-256 `c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217`), **`2,142` Linears (`7,902,068,736` params)**; embeddings, norms, routers, `18` ShortConv layers, and `lm_head` excluded from quantizable bpp |
| Calibration / held-out sets | `fit`: `xdom-fit-v1.jsonl` (`64×512 = 32,768` tok, `fit_ids_sha256: cd6f9da93f16fb9f5ab5f64a2fb6c520f30f0a8d4142eb07efa27b81d6950054`, `text_sha256: effc477e30b7b78c72f6204e68e26fd3730ef2cd4a3800289a09f380bf6891cc`); `gate`: `gate_ids.safetensors` (`8×512`, `f3f336dc13a3c67d2e00145edd23343469996e68131fa31fb100f19ef5e9111f`, 8 distinct consecutive eligible documents from the same corpus, disjoint from fit) |
| Stage 1B Hessians & 1D B2 | `stage1b_hessians/hessian_manifest.json` (`3cf360fa...`, `23` files); `stage1d_b2/lfm25_b2_costs_s24.json` (`9e6ccd50...`) |
| Stage 2 Commingling Receipt | `stage2/0/commingling_penalties.json` (`5e52c1ab2aeb2bc21ec6cfd4dbf61f0ef62f902427c7999d84db70a54731ed18`), script `lfm_stage2_commingling.py` (`2dfa1449...`) |
| Stage 3 Core Frontier Summary | `stage3-core/stage3_frontier_summary.json` (`14ef247b145e1c1f7d5db23f26b49ab112da8bd47f51b5d08aebf5e3496e9d87`), script `lfm_stage3_solve.py` (`f1996e08...`) |
| Stage 5 Promotion Summary | `stage5/stage5_promotion_summary.json` (`7056767eefc217c540f6c4cf71c6bc3f3fb7373ff52d50f9fb16b03ab8cd2d2d`), script `lfm_stage4_serve_promote.py` (`108c0233...`) |
| Campaign root (shared FS) | `/mnt/shared/flux-jobs/pact-lfm-moe-20261202/` |

### Flux Job Manifest (All GPU & CPU Work Admitted Through Flux / PrismaBuild)

| Stage | Flux Job ID(s) | Host(s) | Verdict | Key Artifact / SHA-256 |
|---|---|---|---|---|
| 1A: Pilot Hessians (`dense`, `layer02`), input scales, routing trace | `f5yXRDFrVEP` | `sparklina` | `complete` | `calibration_provenance.json` (`d25b022c...`), `routing_traces.safetensors` (`44896e78...`) |
| 1B–1D: Full 22-layer Hessians, 3-family wires (`2,142` units), B2 (`S=24`) & merge | `f5yf4hPXri3`, `f5zFLGd2tB9`, `f5zFLTPBfpK`, `f5zFLdqYc5M` (+ shard batch); merge `f5zPqDrzN7y` | `sparky`, `sparklina`, `dl380g10` | `complete` | `hessian_manifest.json` (`3cf360fa...`), `lfm25_b2_costs_s24.json` (`9e6ccd50...`) |
| 2A: Stream-priming 1-arm A/B (`uniform_e2m1_r896`) | `f63Lo5uugWK` (vs unprimed baseline `f62YbVKvV1h`) | `sparky` | `complete` | `> +100 µs` spikes `238 -> 0` across all 5 phases; `M512` band `338.75 -> 37.38 µs` (`9.06×`) |
| 2B: 22-arm stream-primed commingling assembly (`DECODE_ONCE="0"`) | `f64aJ94Fcc7` (`runs/lfm-2-assemble-22arm-primed-iMQw3GKv`) | `dl380g10` | `complete` | `stage2/0/commingling_penalties.json` (`5e52c1ab...`), `admitted=['M2048']` (`0` holds) |
| 3: Two-track exact Python solver & replay (`stage3-core`) | `f64jTiw9fDq` (`runs/lfm-3-solve-core-m2048-13Sfz9DV`) | `sparky` (`AArch64`) | `complete` | `stage3-core/stage3_frontier_summary.json` (`14ef247b...`), `5/5` native + `3/5` strict (`2` proved infeasible; `0 B` replay delta) |
| 4A: Export 4 PACT replay checkpoints (`--cached-units`, CPU) | `f64nQMMhWjh`, `f64nQVquQJB`, `f64nQfncavK`, `f64nQrC1Ycf` | `sparky`, `sparklina` | `complete` | `2,142/2,142` cached wire digests verified per checkpoint (`35–38s` export core) |
| 4B: Stock vLLM Teacher + 4 Uniform Baselines (`--profile`, NVML) | `f64arFrDDbm`, `f64bu7tf9m9`, `f64cpURW4VM`, `f64bu7pDBv7`, `f64coW8wKx3` | `sparky`, `sparklina` | `5/5 pass` | Teacher: `0` Tessera dispatches (no `resident_delta_bytes`); 4 quantized baselines: `5,966/0` native dispatches, `0 B` resident delta |
| 4C: Stock vLLM 4 PACT Replay Arms (`--profile`, NVML) | `f64qBcZCXHH`, `f64qBz148ib`, `f64qBQ8gYKh`, `f64qBpX2jAf` | `sparky`, `sparklina` | `4/4 pass` | `stage4/pact_*/stage4_arm_receipt.json`, `5,966/0` native dispatches, `0 B` resident delta |
| 5: `pact_v2_promotion` + `select_validated_frontier` + 5 Negative Controls | `f64xhtXvTfu` (`runs/lfm-5-promote-v2-MLmkce4w`) | `dl380g10` | `pass` | `stage5/stage5_promotion_summary.json` (`7056767e...`), `selected=pact_native_bf16_mix` (`uniform_control=acknowledged`), `5/5` controls rejected |

---

## 3. Stage 2: Drained-Stream Root Cause, Priming Fix & 22-Arm Commingling Assembly

Initial eager 20-arm collection (`0-r20`) held all 5 phases due to wide A/A equivalence bands. Per-draw timing inspection isolated the root cause to `ForwardProbe.isolated()` starting on an empty (synchronized) CUDA stream: across the 16 unprimed fit arms, **`3,061 / 3,200 = 95.66%`** of `pos == 0` shuffle draws in `cut_right_ms` folded host-launch latency into CUDA event intervals (at `M2048`, **`610 / 640 = 95.31%`** at `pos == 0` vs **`13 / 23,040 = 0.056%`** at `pos > 0`).

- **Live GB10 1-arm A/B (`f63Lo5uugWK` vs unprimed baseline `f62YbVKvV1h`, `uniform_e2m1_r896`):** Enqueuing calibrated GPU spin priming (`1,725,685` cycles, ~`0.80 ms` calibrated at `0.4636 ms / 1M cycles`) before `start = self.event()` reduced `> +100 µs` isolated spikes from **`238` (`51/50/55/43/39` across `M1/M4/M8/M512/M2048`) to `0` (`0/0/0/0/0`)** and tightened the `M512 l2_experts->experts` equivalence band **`9.06×`** (`338.75 -> 37.38 µs`). For the full 22-arm collection, `lfm_stage2_commingling.py` (`2dfa1449...`) pinned a fixed `2,000,000` cycles, stamped `isolated_stream_prime_cycles` into every census/trial (recorded in `protocol.json` as `census_isolated_stream_prime_cycles` and `trial_isolated_stream_prime_cycles`, both `2000000`), and enforced uniformity across all assembled arms.
- **22-arm assembly (`f64aJ94Fcc7`, `stage2/0/commingling_penalties.json`, SHA-256 `5e52c1ab...`):** The 20-arm primed run already cleared `90/90` `M2048` boundaries (`0` boundary holds) with a single `M2048` checkpoint hold (`{BF16, E4M3, E2M1}`). Adding two distinct 3-family blocked parity arms (`mix_all3_fit2`, `mix_all3_fit3` matching `mix_all3_alt`'s `{BF16:13, E4M3:13, E2M1:12}` composition) moved `w13->w2` `E2M1->BF16` from `equivalent_zero` to `resolved_nonzero` (the `w2->qkv` `BF16->E2M1` and `BF16->E4M3` rows remained `equivalent_zero`) and cleared the 3-family checkpoint hold, yielding:
  - **`M2048` (ADMITTED):** **`90/90` boundaries cleared** (`88` `resolved_nonzero`, `2` `equivalent_zero`, **`0` holds**) and **`7/7` checkpoints cleared** (`7` `resolved_nonzero`, **`0` holds**, including all 4 held-out alternating mixed-family checkpoints).
  - **Held phases (fail-closed `CoverageError`):** `M1` (`63` nonzero, `24` eq0, `3` boundary holds; `3` eq0, `4` checkpoint holds), `M4` (`62`/`23`/`5`; `3`/`4`), `M8` (`65`/`20`/`5`; `2`/`5`), `M512` (`76`/`9`/`5`; `1` `resolved_nonzero` on `E4M3`, `6` checkpoint holds). Held phases remain un-admitted and are refused by `pact_v2_binder` if queried.

---

## 4. Stage 3: Two-Track Exact Solve, Replay & Pred-vs-Live M2048 Comparison

`lfm_stage3_solve.py` (`f1996e08...`, Flux job `f64jTiw9fDq` on `sparky` `AArch64`, `stage3-core/stage3_frontier_summary.json`, SHA-256 `14ef247b...`) invoked the Python `solve_and_publish_v2` / `replay_pareto_v2` APIs with `max_states=1,500,000`, `max_transitions=60,000,000`, and `max_dominance_checks=60,000,000` over the 38-block / 37-edge hybrid schedule (`dense` per-block menu `{BF16_R1024, BF16_R832, E4M3_R1088, E4M3_R1024, E4M3_R832, E2M1_R896}`, `routed_moe` per-block menu `{BF16_R1024, E4M3_R896, E2M1_R896}` under `full_3family_native`, restricted to `device_qualified` cells under `strict_imgn_qualified`). All 8 feasible cases (**`5/5` `full_3family_native`**, **`3/5` `strict_imgn_qualified`** with `M2048-e2m1-fast` and `M2048-e4m3-floor` proved `infeasible` under strict cells) completed with exact byte-identical replay (`manifest_wire_delta_bytes == 0`, `census_resident_delta_bytes == [0]`):

| Served PACT Arm | Track / Case (`point_id`) | Wire Bytes (`bpp`) | Solver Resident (`B`) | Pred `M2048` (`ms`) | Live vLLM `M2048` (`ms`) | `Live − Pred` (`ms`) | Emergent Mix (`30` Dense / `22` MoE Stacks) |
|---|---|---:|---:|---:|---:|---:|---|
| `pact_native_bf16_mix` | `full_3family_native` / `M2048-bf16-r832-match` (`ecddf0a33cd1`) | `4,009,340,806` (`4.0590`) | `5,554,752,200` | `169.79` | `174.43` | `+4.64` | Dense: `20 BF16_R1024, 10 E4M3_R1088`; MoE: `21 BF16_R1024, 1 E4M3_R896` |
| `pact_strict_dense_tight` | `strict_imgn_qualified` / `M2048-strict-dense-tight` (`6e857148d875`) | `4,023,595,686` (`4.0735`) | `5,570,936,968` | `171.09` | `176.36` | `+5.27` | Dense: `24 BF16_R1024, 6 BF16_R832`; MoE: `22 BF16_R1024` |
| `pact_native_e2m1_fast` | `full_3family_native` / `M2048-e2m1-fast` (`5d692ae2bbee`) | `3,731,225,949` (`3.7775`) | `5,238,192,952` | `117.50` | `122.93` | `+5.43` | Dense: `4 BF16_R1024, 8 E4M3_R1024, 18 E2M1_R896`; MoE: `21 E2M1_R896, 1 E4M3_R896` |
| `pact_native_e4m3_floor` | `full_3family_native` / `M2048-e4m3-floor` (`3143673ae189`) | `3,497,798,491` (`3.5411`) | `4,999,470,296` | `144.90` | `149.85` | `+4.94` | Dense: `3 BF16_R832, 3 E4M3_R1024, 24 E4M3_R832`; MoE: `22 E4M3_R896` |

*(Stage 3 predicted `M2048` includes a whole-forward checkpoint correction; Stage 4 measures CUDA-synchronized wall-clock time via `time.perf_counter_ns()` around `engine.step()` after CUDA completion. Across all 4 PACT arms spanning `53.4 ms` and 3 quantization families, `Live − Pred` spans `+4.64` to `+5.43 ms` (`0.79 ms` spread) with no per-component attribution from either instrument. Across all 6 pairwise differences among the 4 uniform arms, absolute prediction errors span `0.095–0.418 ms`.)*

---

## 5. Stage 4: Live Stock vLLM Serving, Profiler & Power Telemetry, and Paired KL

All 8 quantized arms were exported via unmodified `python -m tessera.export_serving --cached-units` (`2,142/2,142` cached wire digests verified) and served in eager stock vLLM (`img-n`, `VLLM_PLUGINS=tessera`, `TESSERA_SERVE_MODE=resident`, `TESSERA_E4M3_DECODE_ONCE="0"`, `warmup_reps=4`, `timed_reps=24`, `--profile`, 30 Hz NVML, full-vocab 128k FP64 KL on `8×512` held-out gate windows). Every quantized arm logged **`5,966` native Tessera dispatches, `0` fallback dispatches, and `0 B` resident delta** vs solver/census predictions; the BF16 teacher logged `0` Tessera dispatches and has no `resident_delta_bytes` field.

*Tail basis note:* `kl_max` below follows production R9 semantics (**maximum over the 8 per-sequence window KL means**, not per-token maxima).

| Served Arm (`host`, Flux ID) | Quant. bpp | Live Resident (`Δ`) | Held-Out PPL | Full-Vocab FP64 KL (R9 seq `kl_max`) | `M1` tok/s (`tok/J` @ W) | `M512` tok/s (`tok/J` @ W) | `M2048` tok/s (`tok/J` @ W, med `ms`) | `torch.profiler` SHA / Netdata SHA (`sparky` / `sparklina` peak W) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16_teacher` (`sparky`, `f64arFrDDbm`) | `16.0000` | `16.9521 GB` (`—`) | `49.6660` | `0.00000` (`0.00000`) | `49.7` (`4.51` @ `11.0W`) | `5,378.6` (`184.5` @ `29.1W`) | `11,978.9` (`249.9` @ `47.8W`, `170.97`) | `a7dcbb69` / `97b007d6` (`48W` / `4W`) |
| **`pact_native_bf16_mix`** (`sparklina`, `f64qBcZCXHH`) | **`4.0590`** | **`5.5548 GB`** (`0 B`) | **`50.8560`** | **`0.19309 ± 0.01806`** (**`0.24867`**) | **`58.3`** (**`5.69`** @ `10.2W`) | `8,026.0` (`153.4` @ `52.2W`) | `11,736.6` (`176.2` @ `66.5W`, `174.43`) | `da682c7a` / `f9a70ef2` (`4W` / `64W`) |
| `uniform_bf16_r1024` (`sparky`, `f64bu7tf9m9`) | `4.0808` | `5.5782 GB` (`0 B`) | `52.1679` | `0.21242 ± 0.02124` (`0.29597`) | `58.1` (`5.00` @ `11.6W`) | `8,134.9` (`161.2` @ `50.3W`) | `11,728.9` (`179.1` @ `65.3W`, `174.49`) | `686f5ad3` / `d09e1033` (`64W` / `9W`) |
| `pact_strict_dense_tight` (`sparklina`, `f64qBz148ib`) | `4.0735` | `5.5709 GB` (`0 B`) | `51.5098` | `0.22729 ± 0.01751` (`0.28793`) | `58.8` (`5.13` @ `11.4W`) | `8,098.8` (`155.8` @ `51.8W`) | `11,618.2` (`172.1` @ `67.4W`, `176.36`) | `6ff69b4b` / `d39799d5` (`56W`* / `70W`) |
| `uniform_bf16_r832` (`sparklina`, `f64cpURW4VM`) | `4.0665` | `5.5641 GB` (`0 B`) | `50.0256` | `0.30533 ± 0.02212` (`0.37286`) | `57.0` (`5.20` @ `11.0W`) | `8,006.4` (`154.6` @ `51.6W`) | `11,481.3` (`171.2` @ `66.9W`, `178.30`) | `bedd80f7` / `a24c57ce` (`9W` / `69W`) |
| **`pact_native_e2m1_fast`** (`sparky`, `f64qBQ8gYKh`) | **`3.7775`** | **`5.2382 GB`** (`0 B`) | `55.0072` | **`0.35413 ± 0.02543`** (`0.44902`) | `57.2` (`5.24` @ `10.9W`) | **`10,580.2`** (**`301.1`** @ `35.0W`) | **`16,669.4`** (**`312.4`** @ `53.2W`, `122.93`) | `9b60c7ad` / `a71ad70e` (`9W`† / `31W`*) |
| `uniform_e2m1_r896` (`sparky`, `f64coW8wKx3`) | `3.7872` | `5.2503 GB` (`0 B`) | `51.7366` | `0.41540 ± 0.02865` (`0.52181`) | `59.8` (`5.16` @ `11.6W`) | `10,783.1` (`301.0` @ `35.7W`) | `16,958.8` (`316.5` @ `53.4W`, `120.76`) | `e8d3a50f` / `8bc97297` (`9W`† / `9W`) |
| `uniform_e4m3_r1024` (`sparklina`, `f64bu7pDBv7`) | `3.5548` | `5.0130 GB` (`0 B`) | `49.9106` | `0.23493 ± 0.01805` (`0.30219`) | `55.1` (`4.71` @ `11.7W`) | `7,407.2` (`153.7` @ `48.1W`) | `14,198.4` (`232.0` @ `61.0W`, `144.24`) | `6bfac2ab` / `257d4634` (`64W`* / `12W`†) |
| `pact_native_e4m3_floor` (`sparky`, `f64qBpX2jAf`) | `3.5411` | `4.9995 GB` (`0 B`) | `51.8906` | `0.30670 ± 0.02572` (`0.39551`) | `55.2` (`5.62` @ `9.8W`) | `7,225.6` (`157.5` @ `45.7W`) | `13,656.9` (`238.7` @ `57.1W`, `149.85`) | `c84b23c9` / `fcbb3ee2` (`56W` / `9W`) |

\* Peer Spark ran the concurrent companion Stage 4 arm (`sparky` and `sparklina` executed pairs in parallel on independent hosts).
† Netdata's `nvidia-smi` plugin samples on a multi-second cadence, so short `~2.9–3.5s` `M2048` burst windows on `E2M1`/`E4M3` can sit between Netdata GPU polls; the in-job 30 Hz NVML series (**`89–131` samples** per `M2048` window: `89` on `uniform_e2m1_r896` through `131` on `uniform_bf16_r832`) supplies the authoritative GPU energy integration (`tok/J`), while both-Sparks Netdata records aggregate host activity (`system.cpu`/`system.ram`/`system.io` and GPU power draw; host-level aggregates provide box-load context and cannot by themselves establish exclusive ownership of host activity).

### In-Process `torch.profiler` Kernel Breakdown (`M2048`, 1 warmup + 2 timed forwards = `66` MoE calls)
- **`bf16_teacher` (`a7dcbb69`):** `vllm::moe_forward` (`388.079 ms` self CUDA, `77%` share; `388.638 ms` total CUDA) via stock `fused_moe::run_global` (`251.86 ms`) + CUTLASS `MoeFCGemm` (`112.93 ms`), plus `aten::mm` (`74.78 ms`).
- **`pact_native_bf16_mix` (`da682c7a`):** `tessera_routed_window_classes` (`365.71 ms` self CUDA, `71%`), including `routed_fused_kernel<false>` (`220.97 + 113.86 ms`, `63` calls each across the `21` BF16 routed stacks; the `1` E4M3 routed stack runs separate E4M3 launches) + `tessera::fused_window_dense` (`56.39 ms` self CUDA, `11%`), `0` fallback kernels.
- **`pact_native_e2m1_fast` (`9b60c7ad`):** `vllm::moe_forward` drops to `213.052 ms` self CUDA (`59%`; `261.715 ms` total CUDA: `fp4::routed_fused_fp4_kernel` `128.95 + 62.24 ms`), delivering **`1.82×` lower self CUDA time** (`1.48×` lower total CUDA time) on routed MoE than the BF16 teacher at `38.0%` of the 140 W TDP envelope (`53.2 W` vs `66.5 W` for `pact_native_bf16_mix`).
- **`pact_native_e4m3_floor` (`c84b23c9`):** `tessera_routed_window_classes` (`283.59 ms` self CUDA, `64%`: `routed_fused_kernel<true>` E4M3 `167.95 + 83.60 ms`) + `tessera::fused_window_dense` (`64.29 ms`).

### Paired Cross-Window Full-Vocab KL (8 Distinct Consecutive Held-Out Gate Windows from `xdom-fit-v1.jsonl`, Disjoint from Fit, Bit-Identical Teacher)

| Comparison | Paired `ΔKL ± SE` | `t`-stat | Windows Won | `ΔPPL` | `ΔWire (B)` | `M2048 Δms` | `M2048 Δtok/J` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pact_native_bf16_mix − uniform_bf16_r1024`** | **`-0.01933 ± 0.00529`** | **`-3.65`** | **`7/8`** | **`-1.3119`** | **`-21,529,421`** | **`-0.06`** | `-2.94` |
| **`pact_native_bf16_mix − uniform_bf16_r832`** | **`-0.11224 ± 0.00867`** | **`-12.94`** | **`8/8`** | `+0.8304` | **`-7,373,425`** | **`-3.87`** | **`+5.02`** |
| **`pact_native_bf16_mix − uniform_e4m3_r1024`** | **`-0.04184 ± 0.01153`** | **`-3.63`** | **`7/8`** | `+0.9454` | `+498,025,324` | `+30.19` | `-55.85` |
| **`pact_native_e2m1_fast − uniform_e2m1_r896`** | **`-0.06127 ± 0.01579`** | **`-3.88`** | **`7/8`** | `+3.2706` | **`-9,572,081`** | `+2.17` | `-4.16` |
| `pact_strict_dense_tight − uniform_bf16_r832` | `-0.07804 ± 0.00888` | `-8.79` | `8/8` | `+1.4842` | `+6,881,455` | `-1.95` | `+0.96` |
| `pact_strict_dense_tight − uniform_bf16_r1024` | `+0.01487 ± 0.00686` | `+2.17` | `3/8` | `-0.6581` | `-7,274,541` | `+1.87` | `-7.01` |
| `pact_native_e4m3_floor − uniform_e4m3_r1024` | `+0.07178 ± 0.01714` | `+4.19` | `0/8` | `+1.9800` | `-13,516,991` | `+5.61` | `+6.64` |

*(The 8 gate windows are consecutive eligible documents from one corpus, disjoint from the 64-document fit split; disjointness prevents in-sample leakage but does not imply statistical independence across documents.)*

---

## 6. Stage 5: Fail-Closed Promotion, Frontier Selection & All 5 Negative Controls (`f64xhtXvTfu`)

`lfm_stage4_serve_promote.py --mode promote` (`f64xhtXvTfu`, `stage5/stage5_promotion_summary.json`, SHA-256 `7056767eefc217c540f6c4cf71c6bc3f3fb7373ff52d50f9fb16b03ab8cd2d2d`) re-verified all 8 quantized checkpoints' safetensors wire frames, manifests, Hessian seals, and FP64 teacher windows, ran `prismaquant.pact_v2_promotion` on all 4 PACT replay arms (`--max-resident-delta-bytes 0`), executed all 5 negative controls, and ran `prismaquant.select_validated_frontier --mode best-kl --tail-veto kl_max --acknowledge-outstanding-uniform-control pact-lfm-moe-20261202-stage4-4uniform`:

- **Promotion admissions (`4/4` `exit 0`):** `pact_native_bf16_mix` (`admitted.json` `4069bf2e...`, `served_validation.json` `9a033729...`), `pact_strict_dense_tight` (`cf7824f9...`, `b382acfe...`), `pact_native_e2m1_fast` (`2cffb975...`, `51a32226...`), and `pact_native_e4m3_floor` (`019ab77d...`, `2d498186...`) all passed strict single-read SHA-256 pin verification, `0 B` resident reconciliation, and zero-fallback native dispatch gating.
- **Baseline classification & validated frontier (`3/8` points retained; `0` tail vetoes under `kl_max` with `--tail-eta auto` resolving to `eta = 0.0`, `source: "absent"` for each frontier point):**
  - Served baselines comprised 2 single-format `uniform_controls` (`uniform_bf16_r1024`, `uniform_e2m1_r896`) and 2 `structure_uniform_baselines` (`uniform_bf16_r832`, `uniform_e4m3_r1024`).
  - Retained frontier:
    1. `pact_native_e4m3_floor` (`3.5411 bpp`, `4.9995 GB`, `KL = 0.30670`, `kl_max = 0.39551`)
    2. `uniform_e4m3_r1024` (`3.5548 bpp`, `5.0130 GB`, `KL = 0.23493`, `kl_max = 0.30219` — kneedle knee)
    3. **`pact_native_bf16_mix`** (`4.0590 bpp`, `5.5548 GB`, **`KL = 0.19309`**, **`kl_max = 0.24867`** — selected by both `best-kl` and `practical-knee`, with **`selected_pact_standing_preserved: true`**).
  - **Outstanding byte-matched uniform control:** Because `pact_native_bf16_mix` is a non-uniform Tessera assignment, `selection.json` stamps `uniform_control.status = "acknowledged"` (`acknowledged_run = "pact-lfm-moe-20261202-stage4-4uniform"`) and explicitly states that `verify` and `publish` refuse until a byte-matched uniform control built from the candidate plan passes and closes the shipcard `uniform_control` slot (`shipcard_cli fill-control`).
- **Negative controls (`5/5` rejected as required):**
  1. `r1_raw_selector` (direct call to `select_validated_frontier.measured_rows()` on unadmitted raw proposal): rejected — `"proposal-only PACT frontiers require served validation before selection"`.
  2. `r1_unadmitted_replay` (`pact_v2_promotion` on tampered `selection_status="unadmitted"`): `exit 2` — `"PACT v2 served validation: config must be a PACT v2 replay"`.
  3. `resident_plus_64_bytes` (`live_resident_bytes + 64 B` = `5,554,752,264 B`, still within the existing `5,564,056,072 B` resident cap so the test isolates the `--max-resident-delta-bytes 0` resident-delta check): `exit 2` — `"PACT v2 served validation: rank 0 resident byte delta exceeds the tolerance"`.
  4. `wire_digest_tamper` (flipped first hex nibble of `exported_wire_sha256`): `exit 2` — `"PACT v2 served validation: exported_wire_sha256 mismatch"`.
  5. `manifest_sha256_tamper` (flipped first hex nibble of checkpoint `tessera_serving_manifest.json` SHA-256): rejected — `"Size or digest differs at /mnt/shared/flux-jobs/pact-lfm-moe-20261202/stage4/checkpoints/pact_native_bf16_mix/tessera_serving_manifest.json"`.
