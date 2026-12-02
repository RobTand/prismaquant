# PACT v2 Full-28-Layer `Qwen3-0.6B` End-to-End GB10 Validation (`#5514`)

- **Date:** 2026-12-02
- **Issue:** `RobTand/prismaquant#5514` (`[P1]`) — *PACT W4A4 vs W4A8 vs W4A16 crossover, mixed-precision kernel commingling penalties, and GB10 Spark memory-bandwidth allocation*.
- **Supersedes / Extends:** [2026-12-01-pact-w4a4-w4a8-w4a16-commingling-crossover.md](2026-12-01-pact-w4a4-w4a8-w4a16-commingling-crossover.md) (which validated 4/28 layers with 41 graph / 56 eager checkpoint holds and legacy boolean `tessera_e4m3_decode_once`). This report closes the `#5514` measurement loop across **all 28 decoder layers (`196/196` Linears, `112/112` native SM121 fused modules, `0%` BF16 decoder dilution)** on live GB10 (`sparky`, `img-n`) using the merged `main` PACT v2 stack (`3e8c036`, plus the multi-layer repeated boundary-edge binder fix landed with this report; the committed `pact_v2_binder.py` matches the `repo-snapshot` binder used in Stage 3 semantically identically, simplifying the count loop to `Counter`).

---

## 1. Executive Answer to Rob's Question (Zero Heuristics)

Every format, family, and residency decision below emerged strictly from per-Linear unbiased B2 Joint AURA (`ΔKL`), exact quantizable-only `TSRFUSE1` wire bytes, live GPU `resident_tensors` census (`TESSERA_E4M3_DECODE_ONCE ∈ {"0", "1"}`), and A/A-qualified `commingling_penalties.v1` latency — with **zero** `if(expert)`, `if(spark)`, `if(layer_0)`, device-name, or family-name heuristics:

1. **Bandwidth-bound decode & tight-RAM Spark (`M1`/`M8`, `<= 1.05×` W4A16 RAM):** **`TESSERA_BF16_K1` (W4A16)** dominates (`180/196` Linears on W4A16 + `16/196` on W4A8; **0 W4A4**). At the exact wire-byte budget of `uniform_W4A4_R896` (`209.79 MB` = `3.8109 bpp`), `pact_decode_381bpp_tight_ram` cuts full-vocab FP64 KL by **`4.46×`** vs `uniform_W4A4_R896` (`0.13905 ± 0.01263` vs `0.62084 ± 0.06986`, paired `ΔKL = -0.48179 ± 0.05979`, `t = -8.06`, **8/8 held-out windows won**). Compared to `pact_decode_381bpp_unconstrained` under the same `DECODE_ONCE="1"` serving mode (`serve-4b`), the tight resident cap cuts live GPU RAM by **`44.8%`** (`243.13 MB` vs `440.34 MB`) and increases live B1 decode throughput by **`+8.5%`** (`72.6` vs `66.9 tok/s`). (Against `uniform_W4A4_R896` served under `DECODE_ONCE="0"`, `uniform_W4A4_R896` uses less RAM at `210.88 MB` and decodes faster at `81.1 tok/s`, at the `4.46×` KL penalty above.)
2. **Prefill-bound with headroom (`M512` `6.5 ms` SLO, unconstrained RAM, non-binding wire, `DECODE_ONCE="1"`):** **`TESSERA_E4M3_K1` (W4A8)** dominates (`169/196` W4A8 + `27/196` W4A16 on v2 receipt `785ca966`, `620.6 MB` RAM; `177/196` W4A8 + `19/196` W4A16 on v1 receipt `c4407710`, `638.9 MB` RAM — both hitting `6.499 ms` M512 prefill, `2.57×` faster than isolated W4A16 `16.727 ms`, by paying `~385–403 MB` extra live GPU RAM for pre-decoded FP8 weights).
3. **Mixed serving workload at `4.00 bpp` (`pact_serving_400bpp`, `3.9999 bpp`, 87 W4A16 + 109 W4A8):** Achieves the **lowest point-estimate full-vocab KL (`0.11345 ± 0.01071`)** at strictly fewer wire bytes (`-7.26 MB` / `-4.05 MB`) than `uniform_W4A16_R1024` (`4.1317 bpp`, `KL = 0.11926 ± 0.01504`) and `uniform_W4A8_R1024` (`4.0734 bpp`, `KL = 0.12325 ± 0.01848`), forming the point-estimate KL-vs-bpp frontier; note that the paired KL deltas (`-0.00581 ± 0.00565`, `t = -1.03`, 6/8 windows vs W4A16; `-0.00980 ± 0.00862`, `t = -1.14`, 6/8 windows vs W4A8) are **within sampling noise (not statistically significant)**. On prefill throughput: enabling `DECODE_ONCE="1"` on `pact_serving_400bpp` raises B4 prefill **`+41.0%`** over its own `DECODE_ONCE="0"` mode (`37,003` vs `26,245 tok/s`, trading `+219.9 MB` live RAM: `446.6` vs `226.7 MB`); under **matched `DECODE_ONCE="0"`** (`serve-4c` vs `serve-4a`, `226.7` vs `232.1–232.2 MB` RAM), `pact_serving_400bpp` runs `26,245 tok/s` B4 prefill, slower than `uniform_W4A16_R1024` (`28,918 tok/s`) and `uniform_W4A8_R1024` (`30,108 tok/s`).
4. **Zero-decoded-copy prefill (`DECODE_ONCE="0"`) & W4A4 selection:** When pre-decoded FP8 copies are disabled (`live_res ≈ 215–232 MB`), W4A8 prefill drops to W4A16 speed (`19.57 ms` vs `19.98 ms` @ M512; `30,108` vs `28,918 tok/s` B4 prefill in stock vLLM), making **`TESSERA_E2M1_K2` (W4A4)** the fastest prefill format (`13.69 ms` @ M512; **`39,992 tok/s`** B4 prefill, `+38.3%` vs W4A16, `12.81 tok/J` Netdata) — at a heavy `5.2×` uniform KL cost (`0.62084` vs `0.11926`). **No completed Stage 3 solve selected any W4A4 Linear (`0/196` W4A4 across all completed solves)**; every solve attempting simultaneous tight resident RAM + fast prefill SLO returned `status="search_limit"` (`0` proposals published).
5. **Commingling truth (CUDA graphs vs Eager):**
   - **Under CUDA graphs:** `aa-graph-do1` (`f5wPvHEsrw1`, `c4407710`) cleared **`170/172`** rows (**28/28 checkpoints** across all 4 phases and **108/108 M1/M8/M512 edges**, holding **2 M2048 edges** on `gate_up_proj->down_proj`). `aa-graph-do1-v2` (`f5wbmZuw6f1`, `785ca966`) cleared **`169/172`** rows (**144/144 boundary edges** across all 4 phases and **14/14 M1 & M512 checkpoints**, holding **3 checkpoints**: M8 `{T4,T8,T16}` with `+226.4 µs` estimate / no interval, and M2048 `{T8,T16}` / `{T4,T8,T16}`). Across every **cleared** CUDA-graph checkpoint, mixed-family offsets fell between the constituent single-family offsets at `M1` (and `M8` in v1) and were `equivalent_zero` at `M512` (and cleared `M2048` checkpoints) — showing no super-additive checkpoint tax on any cleared CUDA-graph checkpoint (while cleared cross-family boundary edges still carry sub-microsecond pairwise mixing deltas priced explicitly by the binder, and held rows remain un-admitted).
   - **Under Eager mode (`aa-eager-do0`, `f5wPvQ7gXjm`, `f97749d5`):** `152/172` rows cleared and **20 rows were held**: **14 boundary rows** (`3` M1, `2` M8, `7` M512, `2` M2048) plus **6 M1/M8 mixed-`T4` checkpoints**, where alternating `T4` (W4A4) with `T8`/`T16` across 28 layers incurred **`+271.7` to `+404.0 µs`** (`28.2–60.6σ` above zero; `11.6–38.3σ` above the `131.2–253.7 µs` matched A/A `q95` band) above blocked execution even after subtracting pairwise edges — whereas `{T8, T16}` alone passed as `equivalent_zero` (`+34.9` / `+64.0 µs`). Running `pact_v2_cli` against `f97749d5` (Flux job `f5x7A2nNgCF`) positively returned **`status="coverage_error"` (`0` proposals)**, citing the 3 M1 boundary holds and 3 M1 mixed-`T4` checkpoint holds.

---

## 2. Environment, Pinned Runtime & Provenance

| Artifact / Field | Exact Value / SHA-256 |
|---|---|
| Host / GPU | `sparky` — NVIDIA GB10 (`sm_121`, 140 W TDP envelope), `sparklina` Netdata peer control |
| Container image (`img-n`) | `localhost/prismaquant/spark-vllm-nccl230:img-n` (`id: acc684c06ec79aa303deda50a15c422084690d3252d2449e9702b40de571fe63`, `digest: sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`) |
| Pinned Tessera commit | `e89757b9e39866dd253ca76215c112226724921f` (`runtime_contract.json` SHA-256 `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`) |
| PrismaQuant base commit | `3e8c036efac9027f9a6d23e437ed5d71e8d4aa39` (+ multi-layer `pact_v2_binder.py` repeated-edge fix; committed code is semantically identical to `repo-snapshot/prismaquant/pact_v2_binder.py`) |
| Model / quantizable params | `Qwen3-0.6B` (`model.safetensors` SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`), **196/196 decoder Linears (`440,401,920` params; embeddings & `lm_head` excluded)** |
| Calibration / held-out sets | `fit_ids.safetensors` (`b8a6ec58...`, 8×512), `gate_ids.safetensors` (`89ac1dd2...`, 8×512 = 4,096 tokens, disjoint), `hessians.safetensors` (`57d40c1d...`), `input_scales.safetensors` (`3fe45b01...`) |
| Teacher logits cross-run parity | **8/8 windows bit-identical** across `serve-4a-uniform`, `serve-4b-pact-do1`, and `serve-4c-pact-do0` (window 0 SHA-256 `c213811173bae2dffcc018249820751ffd03feee20e224048e320dead051867a`) |
| Campaign root (shared FS) | `/mnt/shared/flux-jobs/pact-v2-full28-20261202/` |

### Flux Job Manifest (All GPU & CPU Work Admitted Through Flux / PrismaBuild)

| Stage | Flux Job ID | Host | Verdict | Key Artifact / SHA-256 |
|---|---|---|---|---|
| 1A: Encode `E2M1_K2_R896` (196 units) | `f5vzXFcJNeK` | `sparky` | `complete` (`430.1s`) | `209,788,040 B` (`3.8108 bpp`), NVML `38.61 W` (`5a4febda...`) |
| 1B: Encode `E4M3_K1_R1024` (196 units) | `f5w2AsxsYLP` | `sparky` | `complete` (`454.5s`) | `224,235,648 B` (`4.0733 bpp`) |
| 1C: Encode `BF16_K1_R832` (196 units) | `f5w9KhGYSPy` | `sparky` | `manifest=YES` (`323.0s`)* | `186,159,596 B` (`3.3816 bpp`), Netdata `a07f00eb...` |
| 1D: Encode `BF16_K1_R1024` (196 units) | `f5w9KnCg3nX` | `sparky` | `complete` (`293.8s`) | `227,447,724 B` (`4.1316 bpp`), Netdata `982da366...` (`38.02 W`) |
| 1E: Encode `E4M3_K1_R832` (196 units) | `f5w9KsPdXzX` | `sparky` | `complete` (`293.5s`) | `182,947,520 B` (`3.3233 bpp`) |
| 1F: Encode `E4M3_K1_R1088` (196 units) | `f5w9KxDqCFh` | `sparky` | `complete` (`293.7s`) | `237,998,208 B` (`4.3233 bpp`) |
| 1G: B2 Joint AURA (`196 × 6`, K=16) | `f5wbmUVdiuu` | `sparky` | `complete` (`power=YES`) | `full28_b2_costs.json`, Netdata `b8d3b2b8...`, NVML `031cd36e...` |
| 2A: Commingling `graph`, `DECODE_ONCE="1"` (v1) | `f5wPvHEsrw1` | `sparky` | `complete` | `receipt_sha256: c4407710...`, 170/172 cleared (28/28 ckpts, 108/108 M1/M8/M512 edges, 2 M2048 edge holds) |
| 2A-v2: Commingling `graph`, `DECODE_ONCE="1"` (v2) | `f5wbmZuw6f1` | `sparky` | `complete` (`power=YES`) | `receipt_sha256: 785ca966...`, **144/144 edges** + 14/14 M1/M512 ckpts (3 ckpt holds: M8 `{T4,T8,T16}`, M2048 `{T8,T16}` & `{T4,T8,T16}`), Netdata `a062d974...`, NVML `4c66e2e2...` |
| 2B: Commingling `eager`, `DECODE_ONCE="0"` | `f5wPvQ7gXjm` | `sparky` | `complete` | `receipt_sha256: f97749d5...`, 152/172 cleared, 20 holds (14 edges + 6 M1/M8 mixed-`T4` ckpts at `+271.7–404.0 µs`) |
| 3A: `pact_v2_cli` decode & serving-mix (v1 / v2) | `f5wnSrQM2Nj`, `f5ws6UuKEP1` | `dl380g10` | `complete` (`5/5` replay=0, R1=True) | Byte-identical assignments across both receipts on all 5 decode & serving-mix cases |
| 3B: `pact_v2_cli` fast prefill SLO `6.5 ms` (v1 / v2) | `f5woxdWnj5R`, `f5ws6P2L5Zh` | `dl380g10` | `complete` (`replay=0`, R1=True) | v1: `177 W4A8 + 19 W4A16` (`638.94 MB`); v2: `169 W4A8 + 27 W4A16` (`620.58 MB`); both `6.499 ms` |
| 4A: Stock vLLM uniform baselines (`DECODE_ONCE="0"`) | `f5wVhhi3VPu` | `sparky` | `complete` (`power=YES`) | `112/112` native SM121, Netdata `03ffb0e5...` |
| 4B: Stock vLLM PACT v2 arms (`DECODE_ONCE="1"`) | `f5woxM5Wgsh` | `sparky` | `complete` (`power=YES`) | `112/112` native SM121, **`0 B` resident match**, Netdata `2be2f7ed...` |
| 4C: Stock vLLM PACT v2 arms (`DECODE_ONCE="0"`) | `f5woxVMrgBR` | `sparky` | `complete` (`power=YES`) | `112/112` native SM121, **bit-identical KL to 4B**, Netdata `0131bc46...` |
| 5: Eager `coverage_error` + R1 refusal + KL-only frontier check | `f5x7A2nNgCF` (`stage5-promote/verify-v7/jobid`) | `dl380g10` | `complete` | Positively observed `coverage_error` (`0` proposals) on `f97749d5`; confirmed R1 refusal on raw proposal and KL-only point-estimate frontier on served rows (reproducing `f5wyyXc3C6K`) |

\* `f5w9KhGYSPy` encoded all 196 units, wrote `manifest.json` + Netdata `power.json`, and tripped the original `0.1667s` NVML gap guard by `8.6 µs` (`0.166675s`) at teardown; all 196 wires passed SHA-256 verification in `aura-1d2` and `tessera.export_serving --cached-units`.

---

## 3. Stage 2: Full-28-Layer Commingling & 3-State `tessera_e4m3_decode_once`

### Isolated 28-Layer Sums (`112` Fused Modules, `ms`)

| Phase | `T4_R896` (W4A4) | `T8_R832` (W4A8) | `T8_R1024` (W4A8) | `T8_R1088` (W4A8) | `T16_R832` (W4A16) | `T16_R1024` (W4A16) |
|---|---:|---:|---:|---:|---:|---:|
| `M1` (`cuda_graph`, `DO="1"`) | `6.558` | `3.530` | `2.906` | `3.601` | `3.223` | **`2.886`** |
| `M8` (`cuda_graph`, `DO="1"`) | `6.519` | `3.439` | `2.851` | `3.470` | `3.188` | **`2.842`** |
| `M512` (`cuda_graph`, `DO="1"`) | `11.259` | `5.276` | `5.329` | **`5.222`** | `20.209` | `16.727` |
| `M2048` (`cuda_graph`, `DO="1"`) | `36.090` | `20.538` | `20.434` | **`20.288`** | `64.910` | `53.237` |
| `M1` (`eager`, `DO="0"`) | **`6.946`** | `8.193` | `8.202` | `8.202` | `7.285` | `7.268` |
| `M512` (`eager`, `DO="0"`) | **`13.688`** | `25.080` | `19.567` | `25.229` | `23.547` | `19.982` |
| `M2048` (`eager`, `DO="0"`) | **`37.475`** | `72.803` | `53.779` | `73.838` | `68.484` | `56.536` |

### Key Commingling Measurements
- **CUDA graph (`aa-graph-do1` `c4407710` / `aa-graph-do1-v2` `785ca966`):**
  - On `c4407710` (`170/172` cleared; **2 M2048 boundary holds** on `gate_up_proj->down_proj`), all **28/28 checkpoints** cleared: `M1` offsets were `+134.3 µs` (`T8`), `+204.1 µs` (`T16`), `+291.1 µs` (`T4`), with mixed-family offsets falling between the constituent single-family offsets (`T4-T8`: `+215.0 µs`, `T4-T16`: `+253.5 µs`, `T8-T16`: `+173.1 µs`, `T4-T8-T16`: `+213.7 µs`), while all 14 `M512`/`M2048` checkpoints were `equivalent_zero`.
  - On `785ca966` (`169/172` cleared; **144/144 boundary edges** cleared across all 4 phases), all **14/14 `M1` & `M512` checkpoints** cleared (`M1`: `+133.3 µs` `T8`, `+213.4 µs` `T16`, `+298.2 µs` `T4`, with mixed-family offsets falling between the single-family offsets: `T4-T8`: `+217.8 µs`, `T4-T16`: `+255.6 µs`, `T8-T16`: `+177.4 µs`, `T4-T8-T16`: `+223.0 µs`; all 7 `M512` checkpoints `equivalent_zero`), while **3 checkpoints were held** (`M8` `{T4,T8,T16}` with `+226.4 µs` estimate / no interval; `M2048` `{T8,T16}` at `-710.7 µs` and `{T4,T8,T16}` at `-920.4 µs`). Thus no cleared CUDA-graph checkpoint showed super-additive tax (while cleared cross-family boundary edges still carry sub-microsecond pairwise mixing deltas priced explicitly by the binder, and held rows remain un-admitted).
- **Eager (`aa-eager-do0` `f97749d5`):** `152/172` rows cleared and **20 rows were held**: **14 boundary rows** (`3` M1, `2` M8, `7` M512, `2` M2048) plus **6 M1/M8 mixed-`T4` checkpoints**. Alternating vs blocked held-out validation at `M1` (`M8`) measured **`+404.0 µs` (`+400.5 µs`)** on `T4-T8`, **`+371.9 µs` (`+394.4 µs`)** on `T4-T16`, and **`+271.7 µs` (`+356.8 µs`)** on `T4-T8-T16` (`28.2–60.6σ` above zero; `11.6–38.3σ` above the `131.2–253.7 µs` matched A/A `q95` band), while `T8-T16` passed as `equivalent_zero` (`+34.9 µs` @ M1, `+64.0 µs` @ M8). Running `pact_v2_cli` against `f97749d5` (`f5x7A2nNgCF`) positively returned `status="coverage_error"`, `points=[]`.

---

## 4. Stage 3: Exact `pact_v2_cli` Solve, Replay & Multi-Layer Binder Fix

Running `python -m prismaquant.pact_v2_cli` on the 112-block / 111-edge `Qwen3-0.6B` schedule surfaced a real multi-layer binder defect (`prismaquant/pact_v2_binder.py:438`): repeated physical occurrences of a shared boundary class (`qkv_proj->o_proj`, etc.) reused the same `EdgeFactor.edge_id` and tripped `pact_exact_v2.py:349`'s `duplicate edge` guard. Disambiguating repeated occurrences as `<edge_id>@<pos>:<left>-><right>` (preserving single-occurrence IDs untouched and letting `pact_exact_v2.py:349` fail closed on any collision) enabled exact 112-block solves with `replay=0` and `r1_refused=True`. All **5 decode and serving-mix cases** produced byte-identical assignments across both independent receipts (`c4407710` in `f5wnSrQM2Nj` and `785ca966` in `f5ws6UuKEP1`); the latency-binding `6.5 ms` M512 prefill case shifted slightly between receipts as isolated M512 measurements moved (`19 W4A16 + 177 W4A8` on v1 `f5woxdWnj5R` vs `27 W4A16 + 169 W4A8` on v2 `f5ws6P2L5Zh`):

| `pact_v2_cli` Workload (`cuda_graph`, `DO="1"`) | Receipt | Wire Bytes (bpp) | Resident RAM | Predicted B2 | Latency (`ms`) | Emergent Mix (196 Linears; 0 W4A4) |
|---|---|---:|---:|---:|---:|---|
| `decode_m1_unconstrained_ram_3.81bpp` | v1 & v2 | `209,790,449` (`3.8109`) | `440,339,536 B` | `0.1209` | `3.056` / `3.094` (M1) | 86 W4A16 (`49` R1024, `37` R832) + 110 W4A8 (`35` R1088, `43` R1024, `32` R832) |
| `decode_m1_tight_ram_3.81bpp` (`<= 243.7 MB`) | v1 & v2 | `209,790,835` (`3.8109`) | **`243,125,488 B`** | `0.1269` | **`2.889` / `2.917`** (M1) | **180 W4A16** (`111` R1024, `69` R832) + 16 W4A8 (`12` R1088, `3` R1024, `1` R832) |
| `serving_mix_512x1_1x64_4.00bpp` | v1 & v2 | `220,194,339` (`3.9999`) | `446,569,264 B` | **`0.1015`** | `205.03` / `207.01` (`512×1+1×64`) | 87 W4A16 (`64` R1024, `23` R832) + 109 W4A8 (`65` R1088, `30` R1024, `14` R832) |
| `prefill_m512_unconstrained_ram_6p5ms` (`f5woxdWnj5R`) | v1 | `235,791,688` (`4.2832`) | `638,935,776 B` | `0.0904` | **`6.499`** (M512) | 19 W4A16 (`19` R1024) + **177 W4A8** (`161` R1088, `16` R1024) |
| `prefill_m512_unconstrained_ram_6p5ms` (`f5ws6P2L5Zh`) | v2 | `235,431,273` (`4.2767`) | `620,583,536 B` | **`0.0900`** | **`6.499`** (M512) | 27 W4A16 (`27` R1024) + **169 W4A8** (`154` R1088, `15` R1024) |

*(Note: Simultaneous multi-cap binding — specifically `prefill_m512_unconstrained_ram_fast_slo` on v1 (`220.2 MB` wire cap + `6.83 ms` M512 latency cap, no resident cap) as well as all tight-RAM + tight-prefill-SLO cases (`<= 243.7 MB` or `<= 232.2 MB` resident cap with `12.5–14.5 ms` M512 latency cap) — hit the **8M dominance-check budget** (`max_dominance_checks = 8,000,000`, with `max_states = 500,000` and `max_transitions = 40,000,000`) and returned `status="search_limit"` cleanly with `0` published proposals, never silently dropping constraints.)*

---

## 5. Stage 4 & 5: Live Stock vLLM Full-28-Layer Served A/B & Frontier Verification

All 6 quantized checkpoints were exported via unmodified `python -m tessera.export_serving --cached-units` (11–14s/arm, zero re-encoding, full `serving_gate` pass, 196/196 quantized roles, 0% BF16 decoder dilution) and served in stock vLLM (`img-n`, `VLLM_PLUGINS=tessera`, `TESSERA_SERVE_MODE=resident`, 112/112 native SM121 dispatches verified across `M ∈ {1, 4, 512, 2048}`, zero fallbacks):

| Served Full-28-Layer Arm (`112/112` native SM121) | `DO` | Payload bpp | Full-Vocab FP64 KL (4,096 tok) | Live GPU Resident (`Δ` vs solver) | B1 Decode | B4 Prefill | NVML 30 Hz (`tok/J` @ W) | Netdata `sparky` (`tok/J` @ W / `sparklina` W) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_teacher` (4A / 4B / 4C) | — | 16.000 | `0.00000` | — | `114.0–119.8` | `47,791–48,856` | `11.83–12.38` (`23.1–23.6 W`) | `16.13–18.16` (`16.09–17.76 W` / `10–11 W`) |
| **`pact_serving_400bpp`** (4B) | `"1"` | **`3.9999`** | **`0.11345 ± 0.01071`** | `446,569,264 B` (**`0 B`**) | `67.3 tok/s` | **`37,003 tok/s`** | `7.85` (`21.2 W`) | `9.38` (`17.73 W` / `10.00 W`) |
| **`pact_serving_400bpp`** (4C) | `"0"` | **`3.9999`** | **`0.11345 ± 0.01071`** | `226,667,312 B` (`-49.2%`) | `72.3 tok/s` | `26,245 tok/s` | `8.18` (`21.4 W`) | `10.09` (`17.31 W` / `10.00 W`) |
| `uniform_W4A16_R1024` (4A) | `"0"` | `4.1317` | `0.11926 ± 0.01504` | `232,110,032 B` | `78.0 tok/s` | `28,918 tok/s` | `8.44` (`22.6 W`) | `10.68` (`17.83 W` / `10.00 W`) |
| `uniform_W4A8_R1024` (4A) | `"0"` | `4.0734` | `0.12325 ± 0.01848` | `232,160,208 B` | `71.7 tok/s` | `30,108 tok/s` | `8.76` (`20.1 W`) | `10.48` (`16.81 W` / `10.00 W`) |
| **`pact_decode_381bpp_tight_ram`** (4B) | `"1"` | **`3.8109`** | **`0.13905 ± 0.01263`** | **`243,125,488 B`** (**`0 B`**) | `72.6 tok/s` | `27,459 tok/s` | `7.73` (`22.8 W`) | `4.96` (`35.51 W`* / `10.00 W`) |
| **`pact_decode_381bpp_tight_ram`** (4C) | `"0"` | **`3.8109`** | **`0.13905 ± 0.01263`** | **`214,715,632 B`** | **`76.2 tok/s`** | `26,636 tok/s` | `8.36` (`22.2 W`) | `9.30` (`19.95 W` / `10.00 W`) |
| **`pact_decode_381bpp_unconstrained`** (4B) | `"1"` | **`3.8109`** | **`0.13973 ± 0.01219`** | `440,339,536 B` (**`0 B`**) | `66.9 tok/s` | **`36,084 tok/s`** | `7.80` (`21.1 W`) | `9.23` (`17.88 W` / `10.00 W`) |
| **`pact_decode_381bpp_unconstrained`** (4C) | `"0"` | **`3.8109`** | **`0.13973 ± 0.01219`** | `216,280,144 B` | `74.4 tok/s` | `26,043 tok/s` | `8.36` (`21.6 W`) | `8.90` (`20.30 W` / `10.00 W`) |
| `uniform_W4A4_R896` (4A) | `"0"` | `3.8110` | `0.62084 ± 0.06986` | `210,879,648 B` | **`81.1 tok/s`** | **`39,992 tok/s`** | **`11.12`** (`18.1 W`) | **`12.81`** (`15.67 W` / `10.00 W`) |

\* Netdata 10s-resampled power for `pact_decode_381bpp_tight_ram` in 4B (`35.51 W`) included a concurrent non-GPU CPU build (`tl3b-t-prismaquant-752.2.2-72-check-2`) on `sparky`; the in-job 30 Hz GPU-only NVML reading was `22.8 W` (`7.73 tok/J`), consistent with 4C (`22.2 W`, `8.36 tok/J`).

### Paired Cross-Window Full-Vocab KL (8 Independent 512-Token Gate Windows, Bit-Identical Teacher)
- `pact_decode_381bpp_tight_ram − uniform_W4A4_R896`: **`-0.48179 ± 0.05979`** (`t = -8.06`, **8/8 windows won**) at exact same `209.79 MB` wire bytes (`3.8109` vs `3.8110 bpp`).
- `pact_decode_381bpp_unconstrained − uniform_W4A4_R896`: **`-0.48111 ± 0.05960`** (`t = -8.07`, **8/8 windows won**).
- `pact_serving_400bpp − uniform_W4A16_R1024`: **`-0.00581 ± 0.00565`** (`t = -1.03`, **6/8 windows won**, within noise) at `-7.26 MB` (`-0.132 bpp`) smaller wire.
- `pact_serving_400bpp − uniform_W4A8_R1024`: **`-0.00980 ± 0.00862`** (`t = -1.14`, **6/8 windows won**, within noise) at `-4.05 MB` (`-0.074 bpp`) smaller wire.

### In-Process `torch.profiler` Kernel Confirmation (`serve-4b-pact-do1`)
- `pact_serving_400bpp` (`trace_sha256: 6a6539bc82fd...`): `64` calls of `routed_fused_kernel<..., 4, ...>` (`19.34 ms`, BF16_R1024) + `52` calls of SM100+ CUTLASS FP8 GEMM (`8.59 ms`, `DECODE_ONCE="1"` W4A8 prefill) + `23` calls of `routed_fused_kernel<..., 3, true, ...>` (`8.57 ms`, BF16_R832).
- `pact_decode_381bpp_tight_ram` (`trace_sha256: e11d08cf955c...`): `111` calls of `routed_fused_kernel<..., 4, ...>` (`27.22 ms`, BF16_R1024) + `69` calls of `routed_fused_kernel<..., 3, true, ...>` (`27.57 ms`, BF16_R832), eliminating `197.2 MB` of `DECODE_ONCE="1"` FP8 decoded copies.

### Stage 5 (`f5x7A2nNgCF`, `stage5-promote/verify-v7/jobid`): R1 Standing Refusal & KL-Only Frontier Check
- **R1 refusal (positive test):** `select_validated_frontier.measured_rows` refused the raw `pact_v2_cli` `replayed_proposal.json` (`"proposal-only PACT frontiers require served validation before selection"`).
- **KL-only point-estimate frontier check:** After locally stripping `__prismaquant__` metadata into standalone layer-config JSONs for the post-serving candidate comparison (note: this local script checks the served KL-vs-bpp frontier rather than running a production standing-clearance workflow, and uses `metric="kl"` only without PPL or NLL-tail vetoes), `measured_frontier(..., metric="kl")` retained the three served PACT v2 checkpoints (`pact_decode_381bpp_unconstrained`, `pact_decode_381bpp_tight_ram`, `pact_serving_400bpp`) on the point-estimate KL-vs-bpp frontier ahead of all three uniform baselines (`uniform_W4A4_R896`, `uniform_W4A8_R1024`, `uniform_W4A16_R1024`), and `select_frontier_point(..., mode="best-kl", metric="kl")` selected **`pact_serving_400bpp`** (`3.9999 bpp`, `KL = 0.11345`) overall and **`pact_decode_381bpp_tight_ram`** (`3.8109 bpp`, `KL = 0.13905`) at `<= 3.815 bpp`.
