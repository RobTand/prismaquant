# PACT W4A4, W4A8 and W4A16 crossover on GB10, 2026-12-01

At 28,540,928 wire bytes, stock vLLM measured 0.03934 KL for uniform W4A16 on the Qwen3 subset.
The narrow two-family assignment measured 0.03520. A single E4M3 family with a separate rung per Linear measured 0.03009.
The 4.00 bpp E4M3 arm reached 0.02085 KL and 11.40 generated tok/J. Its exported wire used 1,474,560 more bytes than uniform W4A4.

The GLM-5.3-Flash CPU solver found the 132-unit optimum in 1.0344 s. An independent verifier matched every choice.
The earlier search exhausted eight million transitions without returning a point.

## Measurement contract

PACT uses zero `if(expert)` or `if(spark)` selection heuristics. It compares the measured sensitivity of each Linear across eligible families and rungs.
B2 Joint AURA (#5511) gives an unbiased estimate of the projected loss. It squares each sequence's projection before summing over sequences and averaging over probes.
The B1 activation-floor model, `SecondMomentRateSurface` (#5504), interpolates ΔKL estimates between measured rates.
Exact quantizable-only bytes constrain the selection. Live `resident_tensors` price each rank, including storage from `TESSERA_E4M3_DECODE_ONCE`.
A/A-qualified `commingling_penalties.v1` rows price the workload in its execution mode.

The December runs exercised these inputs separately. The Qwen screening solvers minimized projected loss under byte caps.
The Pareto arms explicitly requested W4A4 shares of quantizable parameters. They ranked fused groups by added B2 loss per parameter.
The 25% and 50% targets assigned W4A4 to 26.67% and 50.00% of the weights, respectively. The operator fixtures measured latency and storage.
The GLM solver used an additive E4M3 problem. No run joined every input in one checkpoint optimization.

Qwen3-0.6B supplied layers 0, 9, 18 and 27. Their 28 Linears contain 62,914,560 weights.
Qwen screening and checkpoint bpp use `8 × bytes / 62,914,560`. The other 168 decoder Linears, embeddings and `lm_head` stay outside that denominator.
The fit and gate sets each use eight 512-token windows from distinct documents in `xdom-fit-v1.jsonl` and `xdom-gate-v1.jsonl`, respectively.
AURA used 16 probes with base seed 7000. KL uses natural logs. SE denotes one standard error across windows.

The three served runs used the same gate IDs and eight BF16 teacher-logit hashes. The full-vocabulary scorer used FP64 forward KL at every position. [Calibration and source hashes](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/inputs.json) · [Full-vocabulary receipt](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/full_vocab.json)

## 1. Stage 1A, narrow per-Linear crossover

The GPU encoded BF16 K1 and E4M3 K1 at R832, R896 and R1024. E2M1 K2 used R640, R768 and R896.
The legacy-to-B2 probe variance ratio was 5.05× at the median and 7.52× at the mean over 252 cells.
The middle half ranged from 2.90× to 9.74×.
At R896, the smallest per-Linear B2 loss belonged to W4A16 for 14 units, W4A8 for 12 and W4A4 for two.
The R1024 comparison kept W4A4 at its R896 rung. W4A16 won 27 units and W4A8 won one.

B1 held out R896 for A16 and A8, and R768 for A4. It kept activation energy fixed and interpolated error energy and correlation.
The Stage 1 summaries use sorted index `n // 2` for the median. The last column gives the summed absolute error in projected loss units.

| Family | Holdouts | Median error, scalar → B1 (%) | Mean error, scalar → B1 (%) | Sum of absolute errors, scalar → B1 |
| --- | --- | --- | --- | --- |
| W4A16 | 28 | 18.37 → 18.37 | 22.72 → 22.72 | 0.008050 → 0.008050 |
| W4A8 | 28 | 18.98 → 18.94 | 24.14 → 24.50 | 0.011946 → 0.012061 |
| W4A4 | 28 | 11.89 → 10.79 | 14.35 → 14.31 | 0.018735 → 0.020656 |

The W4A4 median error fell by 1.09 percentage points. Its summed absolute error increased. The next table uses the realized forward KL and the encoded unit-blob bytes.

| Arm | Units A16 / A8 / A4 | Blob bytes | Blob bpp | Predicted B2 | Fit KL | Gate KL ± SE |
| --- | --- | --- | --- | --- | --- | --- |
| `uniform_W4A16_R896` | 28 / 0 / 0 | 28,560,308 | 3.6316 | 0.04044 | 0.04538 | 0.03969 ± 0.00554 |
| `uniform_W4A8_R896` | 0 / 28 / 0 | 28,101,440 | 3.5733 | 0.04318 | 0.04511 | 0.04385 ± 0.00647 |
| `uniform_W4A4_R896` | 0 / 0 / 28 | 31,491,428 | 4.0043 | 0.09884 | 0.07844 | 0.07359 ± 0.01193 |
| `uniform_W4A16_R1024` | 28 / 0 / 0 | 32,492,532 | 4.1316 | 0.02087 | 0.02275 | 0.02257 ± 0.00329 |
| `uniform_W4A8_R1024` | 0 / 28 / 0 | 32,033,664 | 4.0733 | 0.02352 | 0.02516 | 0.02439 ± 0.00405 |
| `uniform_W4A4_R768` | 0 / 0 / 28 | 25,693,456 | 3.2671 | 0.13333 | 0.10523 | 0.09939 ± 0.01249 |
| `pact_b2_opt_cap_R896` | 12 / 16 / 0 | 28,560,269 | 3.6316 | 0.02966 | 0.03296 | 0.03702 ± 0.00508 |
| `pact_legacy_opt_cap_R896` | 8 / 20 / 0 | 28,560,252 | 3.6316 | 0.03218 | 0.03268 | 0.03727 ± 0.00609 |
| `pact_b2_opt_cap_R1024` | 25 / 3 / 0 | 32,443,368 | 4.1254 | 0.02080 | 0.02268 | 0.02418 ± 0.00271 |
| `pact_legacy_opt_cap_R1024` | 8 / 20 / 0 | 32,164,769 | 4.0900 | 0.02272 | 0.02321 | 0.02522 ± 0.00494 |
| `pact_pareto_25pct_W4A4_cap_R1024` | 18 / 3 / 7 | 32,193,092 | 4.0936 | 0.02524 | 0.02768 | 0.02837 ± 0.00287 |
| `pact_pareto_50pct_W4A4_cap_R1024` | 11 / 3 / 14 | 31,942,816 | 4.0617 | 0.02992 | 0.03164 | 0.03273 ± 0.00282 |

At the R896 cap, B2 mixed 16 A8 and 12 A16 units within 39 bytes of uniform A16. At the R1024 cap, uniform A16 had lower gate KL than either narrow optimizer. [stage1_summary.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage1_summary.json) · [stage1_per_unit.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage1_per_unit.json) · [netdata_both_sparks.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/netdata_both_sparks.json)

## 2. Stage 1B, wide W[2..6]A16

The eight `TESSERA_BF16_K1` q256 values were 512, 640, 768, 896, 1024, 1152, 1280 and 1536.
These span two to six body bits per weight. The budget includes blob metadata.
The fused arm picked one rung for all members of each fused module. The `TSRFUSE1` per-member arm could assign different rungs within a module under the same byte cap.
The paired difference compares the per-member gate KL with the uniform control.

| Cap (bpp) | Cap (B) | Uniform control | Uniform KL | Fused KL / B | Per-member KL / B | Per-member ΔKL ± paired SE |
| --- | --- | --- | --- | --- | --- | --- |
| 2.63 | 20,695,932 | `W4A16_R640` | 0.17286 | 0.11446 / 20,630,410 | 0.10595 / 20,630,420 | -0.06691 ± 0.02064 |
| 3.13 | 24,628,148 | `W4A16_R768` | 0.06955 | 0.06167 / 24,628,134 | 0.05420 / 24,628,136 | -0.01535 ± 0.00502 |
| 3.63 | 28,560,308 | `W4A16_R896` | 0.03969 | 0.03477 / 28,494,788 | 0.03077 / 28,494,789 | -0.00892 ± 0.00337 |
| 4.00 | 31,491,428 | `W4A4_R896` | 0.07359 | 0.02174 / 31,443,933 | 0.02069 / 31,443,931 | -0.05290 ± 0.00986 |
| 4.13 | 32,492,532 | `W4A16_R1024` | 0.02257 | 0.01950 / 32,492,522 | 0.01807 / 32,492,507 | -0.00450 ± 0.00141 |

At 3.63 bpp, the A16 per-member arm reached 0.03077 gate KL versus 0.03702 for the narrow B2 mix. At the W4A4 blob cap, it reached 0.02069 versus 0.07359 uniform W4A4. The narrow 50% W4A4 arm reached 0.03273 at 31,942,816 bytes. [stage1b_summary.json](/mnt/shared/flux-jobs/pact-wide-a16-crossover-20261201/stage1b_summary.json) · [stage1b_per_unit.json](/mnt/shared/flux-jobs/pact-wide-a16-crossover-20261201/stage1b_per_unit.json) · [netdata_both_sparks.json](/mnt/shared/flux-jobs/pact-wide-a16-crossover-20261201/netdata_both_sparks.json)

## 3. Stage 1C, wide W[2..6]A8

`TESSERA_E4M3_K1` used the same eight q256 values and five byte caps. The table compares held-out gate KL.
The A8 and A16 per-member plans share a cap. Their realized blob sizes can differ. At all five caps, their gate KL difference was within 1.5 paired SE.

| Cap (bpp) | A8 fused KL / B | A8 per-member KL / B | A16 per-member KL | A8 − A16 paired ΔKL ± SE | A8 − A16 (B) |
| --- | --- | --- | --- | --- | --- |
| 2.63 | 0.10688 / 20,695,842 | 0.09680 / 20,695,847 | 0.10595 | -0.00915 ± 0.00627 | +65,427 |
| 3.13 | 0.06291 / 24,628,020 | 0.05583 / 24,628,020 | 0.05420 | +0.00163 ± 0.00325 | -116 |
| 3.63 | 0.03348 / 28,560,209 | 0.03053 / 28,560,213 | 0.03077 | -0.00024 ± 0.00067 | +65,424 |
| 4.00 | 0.02232 / 31,443,816 | 0.02112 / 31,443,813 | 0.02069 | +0.00043 ± 0.00036 | -118 |
| 4.13 | 0.02002 / 32,492,394 | 0.01853 / 32,492,394 | 0.01807 | +0.00046 ± 0.00047 | -113 |

B1 used each rung's two neighbors to predict the held-out rung. The table gives median relative errors across the 28 Linears. At R1280, B1 reduced the error by 4.85 percentage points. At R1024, B1 increased it.

| Holdout | Bracketing q256 | Scalar (%) | Second moment (%) | Difference (pp) |
| --- | --- | --- | --- | --- |
| R640 | 512 / 768 | 16.87 | 16.14 | -0.73 |
| R768 | 640 / 896 | 23.96 | 22.63 | -1.33 |
| R896 | 768 / 1024 | 23.74 | 23.48 | -0.26 |
| R1024 | 896 / 1152 | 22.16 | 23.40 | +1.24 |
| R1152 | 1024 / 1280 | 18.88 | 18.47 | -0.42 |
| R1280 | 1152 / 1536 | 25.71 | 20.85 | -4.85 |

The A8 per-member arm reached 0.03053 at the R896 cap versus 0.04385 for uniform W4A8. [stage1c_summary.json](/mnt/shared/flux-jobs/pact-wide-a8-crossover-20261201/stage1c_summary.json) · [stage1c_per_unit.json](/mnt/shared/flux-jobs/pact-wide-a8-crossover-20261201/stage1c_per_unit.json) · [netdata_both_sparks.json](/mnt/shared/flux-jobs/pact-wide-a8-crossover-20261201/netdata_both_sparks.json)

During screening, `torch.profiler` ranked the encode kernels by self CUDA time. The Netdata means use all non-null power points in each saved series. The screening runs recorded no 30 Hz power trace or served-token denominator.

| Stage | GPU window (s) | `_step` self CUDA | `_traceback` self CUDA | sparklina mean / peak W | Mean / 140 W | sparky mean / peak W | Valid points, active / peer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1A | 405.12 | 9.943s | 422.575ms | 34.22 / 54 | 24.4% | 5.04 / 6 | 372 / 402 |
| 1B | 480.64 | 4.753s | 139.757ms | 36.39 / 55 | 26.0% | 4.54 / 5 | 472 / 483 |
| 1C | 421.28 | 4.761s | 139.884ms | 38.53 / 57 | 27.5% | 5.11 / 6 | 414 / 424 |

The Stage 1A AURA profile also recorded 333.249 ms of self CUDA time in `void at::native::unrolled_elementwise_kernel<at::nat...`. The profiler truncated this symbol. [AURA and encode profiles](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage1_summary.json)

## 4. Mixed-family operator benchmark, eager and CUDA Graph

Each mode measured 96 cases on sparklina. Each case used one of 24 schedules at M = 1, 8, 512 or 2048.
The fixture used 24 private copies of Qwen layer 0 at TP=1. It ran RMSNorm, QKV, the Q slice into O, a gated MLP and residuals.
The timing omitted attention and the KV cache. Each step counted M input tokens. All 96 graph replays matched their eager outputs.

T4 means `TESSERA_E2M1_K2_R896`, T8 means `TESSERA_E4M3_K1_R1024` and T16 means `TESSERA_BF16_K1_R1024`.
CUDA events measure a full homogeneous chain in milliseconds per step. The power columns use the integral of job-local sampled watts during the counted steps.
Each energy cell gives input tok/J and mJ/input token. The last column ranks the three homogeneous arms at that M by measured tok/J.

| Mode | M | ms, T4 / T8 / T16 | Mean W, T4 / T8 / T16 | T4 tok/J / mJ/tok | T8 tok/J / mJ/tok | T16 tok/J / mJ/tok | Efficiency order |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eager | 1 | 6.164 / 7.745 / 6.723 | 16.13 / 18.52 / 21.45 | 9.94 / 100.61 | 6.84 / 146.25 | 6.86 / 145.79 | T4 > T16 > T8 |
| eager | 8 | 6.296 / 7.917 / 6.913 | 16.06 / 18.61 / 21.55 | 78.28 / 12.77 | 53.73 / 18.61 | 53.03 / 18.86 | T4 > T8 > T16 |
| eager | 512 | 10.499 / 5.701 / 15.226 | 44.82 / 52.30 / 56.68 | 1,071.44 / 0.93 | 1,698.84 / 0.59 | 586.76 / 1.70 | T8 > T4 > T16 |
| eager | 2048 | 35.791 / 22.902 / 52.687 | 51.94 / 55.03 / 64.93 | 1,090.96 / 0.92 | 1,594.78 / 0.63 | 592.68 / 1.69 | T8 > T4 > T16 |
| graph | 1 | 6.018 / 2.649 / 2.816 | 18.65 / 35.23 / 38.55 | 8.82 / 113.37 | 10.62 / 94.17 | 9.13 / 109.56 | T8 > T16 > T4 |
| graph | 8 | 5.812 / 2.848 / 2.958 | 19.01 / 34.98 / 38.89 | 71.74 / 13.94 | 79.51 / 12.58 | 68.93 / 14.51 | T8 > T4 > T16 |
| graph | 512 | 10.385 / 5.502 / 15.256 | 47.65 / 56.71 / 58.68 | 1,022.76 / 0.98 | 1,627.20 / 0.61 | 565.16 / 1.77 | T8 > T4 > T16 |
| graph | 2048 | 36.212 / 24.968 / 56.507 | 54.47 / 53.60 / 61.20 | 1,028.22 / 0.97 | 1,509.47 / 0.66 | 588.61 / 1.70 | T8 > T4 > T16 |

T4 had the lowest eager decode latency. Under graphs, T8 and T16 each took about half the T4 time.
At M1 the T4-to-T8 and T4-to-T16 latency ratios were 2.27× and 2.14×. At M8 they were 2.04× and 1.97×.
T8 had the highest measured prefill tok/J in both modes.

With `TESSERA_E4M3_DECODE_ONCE=1`, T8 used `native_fused_window_dense_e4m3mma` for decode.
At prefill it dispatched `tessera.serving.e4m3_prefill.prefill_apply` with `native_window_decode_once_e4m3`.
Event throughput divided by mean sampled W gives 1,641 and 1,530 tok/J for graph M512 and M2048.
Counting actual completed work over integrated joules gives 1,627.20 and 1,509.47 tok/J for those same windows.

The live inventory records 4,194,304 bytes for `decoded.weight` on layer 0 QKV (4,096 × 1,024 weights).
That copy alone adds 8 resident bpp. The separate `decoded.scale` allocation uses 16,384 bytes. Both allocations belong to rank 0.

[results.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/results.json) · [power.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/power.json) (eager) · [results.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/results.json) · [power.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/power.json) (graph) · [Live tensor inventory](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/resident_tensors.json)

<details>
<summary>All 96 cases in each execution mode</summary>

Each cell gives mean CUDA-event milliseconds per step in eager / graph order. The site controls run a single reader or a reader pair. The chain schedules run the indicated layers.

| Schedule | M1 | M8 | M512 | M2048 |
| --- | --- | --- | --- | --- |
| `all_T16` | 6.7233 / 2.8157 | 6.9131 / 2.9575 | 15.2257 / 15.2562 | 52.6867 / 56.5071 |
| `all_T4` | 6.1638 / 6.0182 | 6.2964 / 5.8121 | 10.4989 / 10.3854 | 35.7905 / 36.2121 |
| `all_T8` | 7.7445 / 2.6489 | 7.9166 / 2.8479 | 5.7006 / 5.5017 | 22.9021 / 24.9681 |
| `alt_T4_T16` | 6.5569 / 4.4019 | 6.7338 / 4.4916 | 12.8667 / 12.9031 | 44.2670 / 45.9966 |
| `alt_T4_T8` | 7.0704 / 4.2078 | 7.2614 / 4.5207 | 8.1974 / 8.0387 | 29.0853 / 30.3935 |
| `alt_T4_T8_T16` | 7.0665 / 3.8742 | 7.2736 / 3.8943 | 10.5679 / 10.4633 | 37.0911 / 39.0050 |
| `attn_T16` | 2.9482 / 1.2289 | 3.6636 / 1.2495 | 6.6793 / 6.6833 | 21.6709 / 23.2933 |
| `block_12T4_12T16` | 5.3467 / 4.1768 | 6.6639 / 4.4532 | 12.8590 / 12.8572 | 44.1715 / 45.9840 |
| `block_12T4_12T8` | 6.9983 / 4.4301 | 7.1652 / 4.4954 | 8.0199 / 8.1797 | 29.2797 / 29.9549 |
| `block_12T8_12T16` | 7.2579 / 2.7950 | 7.4288 / 2.5458 | 10.3976 / 10.4341 | 37.6582 / 39.1054 |
| `block_8T4_8T8_8T16` | 6.9493 / 3.8961 | 7.1244 / 3.6785 | 10.5446 / 10.4124 | 37.1215 / 38.5740 |
| `intralayer_attnT16_mlpT4` | 6.5493 / 4.0946 | 6.7934 / 4.3781 | 12.4718 / 12.5738 | 42.6098 / 44.1773 |
| `mixed_site_T4_T16` | 0.0848 / 0.0307 | 0.0846 / 0.0307 | 0.1545 / 0.1567 | 0.5748 / 0.6432 |
| `mixed_site_T4_T8` | 0.0953 / 0.0306 | 0.0957 / 0.0307 | 0.1024 / 0.0932 | 0.3994 / 0.3863 |
| `mlp_T4` | 2.9218 / 2.8789 | 2.9458 / 2.9996 | 5.7398 / 5.5799 | 20.6345 / 21.2343 |
| `same_family_T4_T4_once` | 0.0641 / 0.0284 | 0.0639 / 0.0286 | 0.1230 / 0.1216 | 0.4459 / 0.4490 |
| `same_family_T4_T4_twice` | 0.0762 / 0.0284 | 0.0763 / 0.0286 | 0.1317 / 0.1221 | 0.4829 / 0.4609 |
| `same_family_T8_T8_once` | 0.1009 / 0.0307 | 0.1005 / 0.0307 | 0.0620 / 0.0540 | 0.2813 / 0.3070 |
| `same_family_T8_T8_twice` | 0.1117 / 0.0307 | 0.1109 / 0.0307 | 0.0722 / 0.0607 | 0.3170 / 0.3519 |
| `site_left_T4` | 0.0240 / 0.0266 | 0.0281 / 0.0266 | 0.0642 / 0.0657 | 0.2253 / 0.2277 |
| `site_left_T8` | 0.0450 / 0.0184 | 0.0450 / 0.0185 | 0.0277 / 0.0306 | 0.1270 / 0.1432 |
| `site_right_T16` | 0.0349 / 0.0184 | 0.0348 / 0.0184 | 0.0944 / 0.0985 | 0.3537 / 0.3986 |
| `site_right_T4` | 0.0281 / 0.0266 | 0.0281 / 0.0266 | 0.0641 / 0.0663 | 0.2253 / 0.2327 |
| `site_right_T8` | 0.0451 / 0.0187 | 0.0451 / 0.0185 | 0.0277 / 0.0302 | 0.1272 / 0.1358 |

</details>

### Transition and shared-input measurements

For the transition estimate D, the control groups equal family counts into contiguous blocks.
The estimate divides the alternating-minus-blocked GPU time by the number of additional switches.
For the shared-input residual Ψ, the control adds the left-only and right-only event times.
The two readers use joined CUDA streams. Ψ includes packing, overlap and synchronization.

| M | Alternating schedule | Blocked control | Extra switches | Eager µs/switch | Graph µs/switch |
| --- | --- | --- | --- | --- | --- |
| 1 | `alt_T4_T16` | `block_12T4_12T16` | 22 | +55.01 | +10.23 |
| 8 | `alt_T4_T8_T16` | `block_8T4_8T8_8T16` | 21 | +7.10 | +10.28 |
| 512 | `alt_T4_T16` | `block_12T4_12T16` | 22 | +0.35 | +2.09 |
| 2048 | `alt_T4_T8_T16` | `block_8T4_8T8_8T16` | 21 | -1.45 | +20.53 |

Graph D reached +10.23 µs per additional T4/T16 switch at M1 and +20.53 µs for three families at M2048. The graph M1 T4/T8 contrast gave −10.10 µs/switch. These schedule differences establish neither a fixed charge nor a qualified directed edge.

| M | Eager T8/T8, one pack | Eager T4/T8 | Eager T4/T16 | Graph T8/T8, one pack | Graph T4/T8 | Graph T4/T16 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | +12.04% | +37.89% | +43.95% | -17.34% | -32.51% | -31.82% |
| 8 | +11.48% | +30.76% | +34.40% | -17.04% | -32.05% | -31.82% |
| 512 | +12.13% | +11.41% | -2.64% | -11.13% | -2.79% | -4.57% |
| 2048 | +10.69% | +13.29% | -0.73% | +10.04% | +6.28% | +2.70% |

At eager M1 the shared-input residual ranged from +12.04% with one T8 pack to +43.95% for T4/T16 in these three controls. Both mixed readers had negative residuals at graph M1.

Each in-process `torch.profiler` trace covers one step. The table gives the kernel with the most accumulated CUDA time.

| Case | Top CUDA kernel | Eager calls | Eager µs | Graph calls | Graph µs |
| --- | --- | --- | --- | --- | --- |
| `M1/all_T4` | `void (anonymous namespace)::fp4::routed_fused_fp4_kernel<2, true, false, 7, false>((anonymous namespace)::fp4::Params)` | 168 | 5,321.253 | 168 | 5,323.926 |
| `M2048/alt_T4_T8_T16` | `void (anonymous namespace)::routed_fused_kernel<false, 2, true, false, 4, false, 64, false, false>((anonymous namespace)::Params)` | 56 | 15,219.400 | 56 | 15,844.448 |

### GB10 power instruments

The first benchmark polled `nvmlDeviceGetPowerUsage` and `nvmlDeviceGetTotalEnergyConsumption` at synchronized batch boundaries.
The later served and A/A runs polled power independently at 30 Hz. The native sensor update frequency is unknown.
For graph T8 prefill, the total-energy counter under-reported energy by roughly three to four times.
The ranking above integrates sampled watts and uses the 140 W GB10 envelope for context.

| Graph T8 M | Counter-derived W | Sampled W | Sampled / 140 W | Counter J | Integrated J | Integrated / counter |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 16.81 | 56.71 | 40.5% | 33.949 | 114.533 | 3.37× |
| 2048 | 12.33 | 53.60 | 38.3% | 24.976 | 108.541 | 4.35× |

Both Netdata power charts have a native period of 10 s. Their bounding samples can cover several short schedules. The table uses non-null natural points over each full run.

| Mode | sparklina mean / peak W | sparky mean / peak W | Active mean / 140 W | Points, active / peer | Source |
| --- | --- | --- | --- | --- | --- |
| eager | 34.39 / 67 | 5.12 / 6 | 24.6% | 33 / 34 | [Native samples](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/netdata_native_power.json) |
| graph | 39.88 / 69 | 5.56 / 6 | 28.5% | 33 / 34 | [Native samples](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/netdata_native_power.json) |

Across all graph M512 counted windows, the counter averaged 16.69 W. Integrated sampled power averaged 57.90 W over the same windows.
The six complete 10 s Netdata buckets inside the M512 phase averaged 61.00 W on sparklina and 5.83 W on sparky.
This cross-check covers the full phase, including gaps between counted windows. [Window boundaries](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/windows.json)

Both measurement containers exited 0 and wrote `measurement_status=complete`. Both wrappers exited 1 during Netdata collection. The saved native power files and job-local measurements supply the power evidence. [verdict](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/verdict) · [netdata.stderr](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/netdata.stderr) (eager) · [verdict](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/verdict) · [netdata.stderr](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/netdata.stderr) (graph)

## 5. Stage 2A and 2B, served Qwen3 A/B

Stock vLLM ran the Tessera plugin in resident mode with TP=1 and eager execution.
The gate compared each arm with the stock BF16 teacher across 151,936 vocabulary entries after each of 4,096 input positions.
Each of eight 512-token windows contributes one observation. The table reports KL against BF16 and the paired change against uniform W4A16 R896.
The paired SE uses the eight candidate-minus-reference differences, including comparisons across the two jobs.

| Served arm | Full-vocabulary KL ± SE | ΔKL vs uniform W4A16 ± paired SE |
| --- | --- | --- |
| `uniform_W4A16_R896` | 0.039341067938539614 ± 0.0057305624036955065 | 0.0 ± 0.0 |
| `uniform_W4A8_R896` | 0.04433891395372404 ± 0.007064042242871702 | 0.004997846015184423 ± 0.002187462618386154 |
| `uniform_W4A4_R896` | 0.07479885513930817 ± 0.01086782030218264 | 0.03545778720076856 ± 0.005460521349777877 |
| `pact_b2_opt_cap_R896` | 0.03519777380833369 ± 0.004959963533675727 | -0.004143294130205924 ± 0.0014809025837756494 |
| `pact_pareto_50pct_W4A4_cap_R1024` | 0.034273656522327216 ± 0.003210057665815661 | -0.005067411416212401 ± 0.0028865864837502556 |

| Arm | Wire B | Wire bpp | Manifest resident B | Manifest resident bpp | Native modules BF16 / E4M3 / E2M1 |
| --- | --- | --- | --- | --- | --- |
| `uniform_W4A16_R896` | 28,540,928 | 3.629166666666667 | 29,164,416 | 3.708447265625 | 16 / 0 / 0 |
| `uniform_W4A8_R896` | 28,082,176 | 3.5708333333333333 | 28,712,832 | 3.651025390625 | 0 / 16 / 0 |
| `uniform_W4A4_R896` | 29,949,952 | 3.808333333333333 | 30,125,664 | 3.83067626953125 | 0 / 0 / 16 |
| `pact_b2_opt_cap_R896` | 28,540,928 | 3.629166666666667 | 29,168,368 | 3.7089497884114584 | 8 / 8 / 0 |
| `pact_pareto_50pct_W4A4_cap_R1024` | 31,162,368 | 3.9625 | 31,562,512 | 4.013380940755209 | 7 / 1 / 8 |

The B2 mix reduced KL by 10.53% (−2.80 paired SE) at +0 wire B and +3,952 manifest resident B. All five arms dispatched 16/16 quantized modules natively on SM121. The 50% W4A4 checkpoint co-served seven BF16, one E4M3 and eight E2M1 modules. [results.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/results.json) · [inputs.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/inputs.json) (uniform) · [results.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/results.json) · [routes.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/pact_pareto_50pct_W4A4_cap_R1024/routes.json) (mixed)

Stage 1 counted research unit blobs. The served manifest counts wire payload and resident-mode storage separately.
In particular, the E2M1 research encoder used `tcq` with span 2. The stock-serving export used `window` with span 1.
Uniform W4A4 therefore used 3.808333333333333 wire bpp in the served run. The 4.00 bpp screening cap refers to its research blobs.

The timing run used 512 prompt tokens and 64 generated tokens per request at batches 1 and 4.
Decode rates and prefill rates below are the per-arm timing receipt's means. Netdata W covers the whole measured arm.

| Arm | Decode tok/s, B1 / B4 | Prefill tok/s, B1 / B4 | Window (s) | sparklina W | sparky W |
| --- | --- | --- | --- | --- | --- |
| `uniform_W4A16_R896` | 121.39 / 486.77 | 34,076 / 43,066 | 23.09 | 42.81 | 5.00 |
| `uniform_W4A8_R896` | 110.46 / 447.08 | 38,252 / 49,333 | 22.66 | 50.94 | 5.00 |
| `uniform_W4A4_R896` | 103.46 / 421.94 | 35,074 / 46,409 | 22.78 | 6.01 | 5.00 |
| `pact_b2_opt_cap_R896` | 120.20 / 481.62 | 36,704 / 46,623 | 22.11 | 38.86 | 8.84 |
| `pact_pareto_50pct_W4A4_cap_R1024` | 117.29 / 469.51 | 35,471 / 46,310 | 22.65 | 4.14 | 9.00 |

The top served CUDA kernel in each of the five profiles was `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)`. The three-family arm recorded 48 calls and 14,199.376 µs of self CUDA time for this kernel. [profiler.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/pact_pareto_50pct_W4A4_cap_R1024/profiler.json) · [timing.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/pact_pareto_50pct_W4A4_cap_R1024/timing.json) · [Stage 2A power](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/power.json) · [Stage 2B power](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/power.json)

### Short-arm power at the end of a job

The 10 s Netdata cadence missed load in the trailing windows on sparklina. One-second resampling repeated the coarse readings.
The partial five-arm job exited 137. Its earlier W4A4 window still gives a matched-arm power cross-check.
The 30 Hz sampler in the wide served run measured the last arm across the same interval as Netdata.

| Window | Seconds | Netdata sparklina W | Netdata sparky W | Local NVML W | Source |
| --- | --- | --- | --- | --- | --- |
| Earlier W4A4 cross-check | 22.76 | 38.05 | 5.00 | Unavailable | [Power window](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-1sRnbbSQ/power.json) |
| Trailing W4A4 | 22.78 | 6.01 | 5.00 | Unavailable | [Power window](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/power.json) |
| Trailing three-family arm | 22.65 | 4.14 | 9.00 | Unavailable | [Power window](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/power.json) |
| Trailing wide A8 | 22.06 | 5.75 | 18.06 | 25.44 | [Power window](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/power.json) |

The trailing 6.01 W, 4.14 W and 5.75 W readings cannot establish energy efficiency. Stage 2A and 2B lack a continuous local power trace. The next experiment pairs 30 Hz NVML with both-Spark Netdata for each arm. [Partial attempt](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-1sRnbbSQ/verdict) · [Last-arm NVML](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/nvml_power.json)

## 6. Wide W[2..6]A8, served per-member rungs

The wide served experiment used `TSRFUSE1` with one E4M3 family. Eight fused modules had heterogeneous member rungs in each wide arm.
At both caps all 16 quantized modules used `native_fused_window_dense_e4m3mma` on SM121. The native coverage receipts count zero fallback dispatches.
This serving run disabled `TESSERA_E4M3_DECODE_ONCE`. The operator prefill benchmark enabled it.

| Arm | Full-vocabulary KL ± SE | ΔKL vs uniform W4A16 ± paired SE |
| --- | --- | --- |
| `uniform_W4A8_R896` | 0.04433891395372404 ± 0.007064042242871702 | 0.004997846015184423 ± 0.002187462618386154 |
| `wide_a8_member_cap_R896_3.63bpp` | 0.030090962085644872 ± 0.0027829763847142938 | -0.009250105852894744 ± 0.0032056859131116143 |
| `wide_a8_member_cap_W4A4_4.00bpp` | 0.020847864305475416 ± 0.0020094932640828235 | -0.0184932036330642 ± 0.003851732049087664 |

| Arm | Wire B | Wire bpp | Manifest resident B | Manifest resident bpp | Live storage B | Live bpp |
| --- | --- | --- | --- | --- | --- | --- |
| `uniform_W4A8_R896` | 28,082,176 | 3.5708333333333333 | 28,712,832 | 3.651025390625 | 29,234,032 | 3.717299397786458 |
| `wide_a8_member_cap_R896_3.63bpp` | 28,540,928 | 3.629166666666667 | 29,171,296 | 3.7093221028645833 | 29,692,496 | 3.775596110026042 |
| `wide_a8_member_cap_W4A4_4.00bpp` | 31,424,512 | 3.995833333333333 | 32,054,848 | 4.075984700520833 | 32,576,048 | 4.142258707682291 |

The 3.63 arm reduced KL by 23.51% versus uniform W4A16 and 14.51% versus the two-family B2 mix, both at +0 wire B. Against that mix, the paired ΔKL was −0.005107 ± 0.002395. Its manifest resident charge was 2,928 B higher. The 4.00 arm measured 0.02085 KL versus 0.07480 for served W4A4, a 3.59× KL ratio at 31,424,512 versus 29,949,952 wire B. [results.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/results.json) · [inputs.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/inputs.json)

The manifest and member receipts give q, k and v in that order, and gate before up. Each cell gives its q256 values.

| Layer | 3.63 QKV | 3.63 gate/up | 4.00 QKV | 4.00 gate/up |
| --- | --- | --- | --- | --- |
| 0 | `[1152, 1024, 1536]` | `[896, 1024]` | `[1280, 1024, 1536]` | `[1024, 1152]` |
| 9 | `[768, 896, 1152]` | `[896, 768]` | `[768, 1152, 1280]` | `[896, 768]` |
| 18 | `[768, 896, 1024]` | `[768, 896]` | `[1024, 1152, 1280]` | `[768, 1024]` |
| 27 | `[768, 640, 896]` | `[1024, 1152]` | `[768, 896, 1152]` | `[1024, 1280]` |

[member_rungs.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/member_rungs.json) · [tessera_serving_manifest.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/tessera_serving_manifest.json) · [routes.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/routes.json) · [native_coverage.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/native_coverage.json) (3.63) · [member_rungs.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/member_rungs.json) · [tessera_serving_manifest.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/tessera_serving_manifest.json) · [routes.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/routes.json) · [native_coverage.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/native_coverage.json) (4.00)

The table ranks the arms by generated tokens per integrated GPU joule, including prefill cost. NVML polled `nvmlDeviceGetPowerUsage` at a target of 30 Hz. The BF16 teacher provides a timing control.

| Arm / NVML receipt | Generated tokens | Samples in window | NVML W | W / 140 W | GPU J | tok/J | mJ/tok | Netdata W, active / peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [wide_a8_member_cap_W4A4_4.00bpp](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/nvml_power.json) | 6400 | 664 | 25.44 | 18.2% | 561.26 | 11.40 | 87.70 | 5.75 / 18.06 |
| [bf16_teacher](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/bf16_teacher/nvml_power.json) | 6080 | 667 | 24.67 | 17.6% | 546.57 | 11.12 | 89.90 | 39.59 / 12.99 |
| [wide_a8_member_cap_R896_3.63bpp](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/nvml_power.json) | 5760 | 701 | 24.35 | 17.4% | 567.14 | 10.16 | 98.46 | 42.85 / 16.55 |
| [uniform_W4A8_R896](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/uniform_W4A8_R896/nvml_power.json) | 4480 | 669 | 22.26 | 15.9% | 494.61 | 9.06 | 110.40 | 37.82 / 5.00 |

Both wide arms exceeded uniform A8's 9.06 tok/J. The 3.63 arm delivered 10.16 tok/J and the 4.00 arm delivered 11.40 tok/J. The complete checkpoint profile includes 168 BF16 Linears outside the measured subset. [Both-Spark power](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/power.json)

| Arm / profile | Decode tok/s, B1 / B4 | Top CUTLASS kernel (µs) | Highest-time routed fused kernel | Routed kernel (µs) |
| --- | --- | --- | --- | --- |
| [uniform_W4A8_R896](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/uniform_W4A8_R896/profiler.json) | 82.35 / 338.55 | 14,310.735 | `void (anonymous namespace)::routed_fused_kernel<true, 2, true, false, 3, true, 64, false, false>((anonymous namespace)::Params)` | 9,378.924 |
| [wide_a8_member_cap_R896_3.63bpp](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/profiler.json) | 102.05 / 418.31 | 14,305.486 | `void (anonymous namespace)::routed_fused_kernel<true, 2, true, false, 3, false, 64, false, false>((anonymous namespace)::Params)` | 2,772.931 |
| [wide_a8_member_cap_W4A4_4.00bpp](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_W4A4_4.00bpp/profiler.json) | 120.97 / 484.35 | 14,337.485 | `void (anonymous namespace)::routed_fused_kernel<true, 2, true, false, 3, false, 64, false, false>((anonymous namespace)::Params)` | 2,496.353 |

All three profiles ranked the same CUTLASS kernel first as Stage 2. These wall and CUDA times describe the sampled eager workloads.

## 7. LFM2.5-8B-A1B, dense FFNs and routed experts

The fit set contained four 64-token windows and four probes. The stock router selected four of 32 experts per token.
The experiment measured all three projections in both dense FFNs. It also measured three projections in each of two observed routed experts.
Within each sampled MoE layer, the run selected the lower-median-traffic expert among experts active on every fit sequence.
Expert 15 in layer 2 received 9, 11, 4 and 3 token rows. Expert 16 in layer 23 received 16, 6, 5 and 10.

Each entry below is a unit-local B2 projected loss with the same 256-token normalization.

| Layer and projection | Shape | A16 R1024 | A8 R896 | A8 R1024 | A4 R896 |
| --- | --- | --- | --- | --- | --- |
| `0.w1` | 7168 × 2048 | 0.000339855 | 0.001702203 | 0.001359931 | 0.009584077 |
| `0.w2` | 2048 × 7168 | 0.0009414209 | 0.002094736 | 0.0008699559 | 0.02202864 |
| `0.w3` | 7168 × 2048 | 0.0003166186 | 0.003137101 | 0.001686508 | 0.02630514 |
| `1.w1` | 7168 × 2048 | 0.0006065912 | 0.006373101 | 0.004698778 | 0.02914026 |
| `1.w2` | 2048 × 7168 | 0.001716395 | 0.001110667 | 0.002277331 | 0.0299848 |
| `1.w3` | 7168 × 2048 | 0.0008394549 | 0.003873128 | 0.003250405 | 0.03674326 |
| `2.experts.15.w1` | 1792 × 2048 | 6.830681e-07 | 7.249834e-06 | 5.448055e-06 | 3.269321e-05 |
| `2.experts.15.w2` | 2048 × 1792 | 3.779052e-06 | 1.02789e-05 | 1.574869e-05 | 0.0001396465 |
| `2.experts.15.w3` | 1792 × 2048 | 5.478117e-07 | 9.191529e-06 | 1.25595e-05 | 3.308455e-05 |
| `23.experts.16.w1` | 1792 × 2048 | 2.545483e-07 | 7.736539e-07 | 7.462722e-07 | 1.056511e-05 |
| `23.experts.16.w2` | 2048 × 1792 | 2.018763e-07 | 3.694845e-06 | 2.387081e-06 | 1.73576e-05 |
| `23.experts.16.w3` | 1792 × 2048 | 1.734643e-07 | 1.320764e-06 | 5.968182e-07 | 5.132067e-06 |

| Uniform format | Dense blob B | Dense B2 sum | Routed blob B | Routed B2 sum | Dense / routed B2 | Routed legacy sum | Legacy vs B2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `TESSERA_BF16_K1_R1024` | 44,306,976 | 0.0047603354 | 11,233,442 | 5.6398208e-06 | 844.1× | 5.2209681e-06 | -7.4% |
| `TESSERA_E4M3_K1_R896` | 38,703,554 | 0.018290936 | 9,758,832 | 3.2509524e-05 | 562.6× | 2.9001202e-05 | -10.8% |
| `TESSERA_E4M3_K1_R1024` | 44,208,642 | 0.014142909 | 11,135,110 | 3.7486419e-05 | 377.3× | 3.7937687e-05 | +1.2% |
| `TESSERA_E2M1_K2_R896` | 41,390,638 | 0.15378618 | 10,424,536 | 0.00023847906 | 644.9× | 0.00033437829 | +40.2% |

For the six dense projections, W4A4 had 32.3× the projected loss of W4A16. The equal-count dense/routed ratios were 644.9× for W4A4 and 844.1× for W4A16. The two A8 ratios were smaller. For the sampled routed W4A4 projections, legacy whole-draw squaring exceeded B2 by 40.2%. These are measured sensitivity differences across the selected units. They do not establish a whole-model served KL or an expert allocation rule. [results.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/results.json) · [fit.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/fit.json) · [routes.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/routes.json) · [geometry.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/geometry.json) · [Per-unit projections](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/units)

| Profile | Top CUDA kernel | Calls | Self CUDA (µs) |
| --- | --- | --- | --- |
| [backward](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/profiler_backward.json) | `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_64x2_nn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_64x2_nn_align8::Params)` | 331 | 27,761.374 |
| [encode_TESSERA_BF16_K1_R1024](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/profiler_encode_TESSERA_BF16_K1_R1024.json) | `_step` | 460,544 | 2,091,538.322 |
| [encode_TESSERA_E2M1_K2_R896](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/profiler_encode_TESSERA_E2M1_K2_R896.json) | `_step` | 230,272 | 2,163,527.158 |
| [encode_TESSERA_E4M3_K1_R1024](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/profiler_encode_TESSERA_E4M3_K1_R1024.json) | `_step` | 458,752 | 2,083,048.570 |
| [encode_TESSERA_E4M3_K1_R896](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/profiler_encode_TESSERA_E4M3_K1_R896.json) | `_step` | 921,088 | 3,833,601.836 |

The encoder profiles used `model.layers.2.feed_forward.experts.15.w1`. Over 400.16 s, Netdata measured 34.37 W on sparklina (24.5% of 140 W) and 5.00 W on sparky. The active GPU used 13,753.45 J, or 0.01861 distinct calibration tok/J and 53,724.42 mJ/tok. That denominator covers the teacher, routes, probes and renders. This run recorded Netdata power only. [power.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/power.json) · [runtime.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/runtime.json)

## 8. Matched A/A and isolated-block qualification

The PR 3A reader `load_commingling_penalties` loaded one `prismaquant.commingling_penalties.v1` receipt per mode.
Each receipt covers six private copies of layer 0, one rank, four M values and twelve paired trials per phase.
Each trial used two randomized replications on frozen inputs. Isolated blocks and directed edges supplied the controls.
The checkpoint fit used blocked orders. An alternating order and a separate held-out order tested the fitted residual.

The protocol compares the paired 95% interval with the phase's pooled uniform A/A q95 band.
A resolved nonzero row retains its signed estimate. An equivalent-zero row admits zero ticks. A hold has no admitted price.
Each receipt contains 192 site rows, 180 boundary rows and 28 checkpoint rows. Each also records 1,508 live GPU backing allocations with rank, byte count and owners.

| Mode | Nonzero | Zero | Hold | Equivalent alternating orders | Equivalent held-out orders | Full coverage |
| --- | --- | --- | --- | --- | --- | --- |
| graph | 175 | 184 | 41 | 0/16 | 1/16 | `coverage_error` |
| eager | 164 | 180 | 56 | 7/16 | 3/16 | `coverage_error` |

Both jobs finished with exit 0 and the reader returned `coverage_error` for the full requested domain. The 41 graph holds and 56 eager holds remain unresolved. A schema-valid receipt supplies prices only within its resolved scope. [results.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/results.json) · [commingling_penalties.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/commingling_penalties.json) · [aa_calibration.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/aa_calibration.json) · [heldout.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/heldout.json) (graph) · [results.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/results.json) · [commingling_penalties.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/commingling_penalties.json) · [aa_calibration.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/aa_calibration.json) · [heldout.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/heldout.json) (eager)

| Phase | Graph A/A q95 / q99 (µs) | Graph edges, nonzero / zero / hold | Eager A/A q95 / q99 (µs) | Eager edges, nonzero / zero / hold |
| --- | --- | --- | --- | --- |
| M1 | 2.613 / 3.531 | 40 / 0 / 5 | 28.288 / 31.456 | 0 / 34 / 11 |
| M8 | 8.693 / 15.947 | 0 / 45 / 0 | 24.181 / 25.931 | 9 / 35 / 1 |
| M512 | 29.408 / 30.080 | 0 / 45 / 0 | 15.168 / 19.712 | 32 / 1 / 12 |
| M2048 | 43.296 / 51.328 | 0 / 41 / 4 | 59.136 / 72.001 | 0 / 43 / 2 |

At graph M1, 40 admitted edges ranged from −4.589 to −2.844 µs. At graph M8 and M512, all 45 edges per phase admitted zero.
At graph M1 and M8, the singleton T4 active-family charge C(S) was +50.448 and +51.105 µs.
The T8 charges were +21.184 and +20.857 µs. The T16 charges were +34.123 and +35.666 µs.
Every graph mixed-family checkpoint row remained on hold. At graph M2048, the held-out three-family order met its band, but the alternating order missed it.

The energy comparison below uses only matching `uniform_and_order` groups, which include their timed controls.
At each M, the mode with more tok/J appears first. Comparisons across different timing groups would change the work denominator.

| Phase | Mode | Input tokens | Local W | W / 140 W | tok/J | mJ/tok | Netdata W, active / peer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | graph | 1368 | 20.79 | 14.8% | 53.97 | 18.529 | 49.64 / 15.28 |
| M1 | eager | 1368 | 19.60 | 14.0% | 34.87 | 28.677 | 55.84 / 25.61 |
| M8 | graph | 10944 | 23.15 | 16.5% | 376.78 | 2.654 | 37.25 / 18.01 |
| M8 | eager | 10944 | 17.96 | 12.8% | 254.31 | 3.932 | 33.06 / 19.48 |
| M512 | eager | 233472 | 28.11 | 20.1% | 6,913.82 | 0.145 | 12.27 / 13.88 |
| M512 | graph | 233472 | 34.24 | 24.5% | 5,789.07 | 0.173 | 24.45 / 20.82 |
| M2048 | eager | 933888 | 55.37 | 39.6% | 4,099.43 | 0.244 | 9.00 / 14.33 |
| M2048 | graph | 933888 | 57.13 | 40.8% | 4,005.56 | 0.250 | 10.13 / 23.01 |

The M1 profiles both ranked `void (anonymous namespace)::fp4::routed_fused_fp4_kernel<2, true, false, 7, false>((anonymous namespace)::fp4::Params)` first, with 14 calls per mode. The graph trace accumulated 442.596 µs and the eager trace accumulated 444.770 µs. [M1_uniform_and_order_profiler.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/M1_uniform_and_order_profiler.json) · [power.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/power.json) · [nvml_power.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/nvml_power.json) (graph) · [M1_uniform_and_order_profiler.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/M1_uniform_and_order_profiler.json) · [power.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/power.json) · [nvml_power.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/nvml_power.json) (eager)

## 9. GLM-5.3-Flash, exact v2 solver scale

Both CPU jobs used the same 132-unit GLM-5.3-Flash-BF16 input, 544 options, R960 baseline and integer caps.
The harness supplied additive latency, equivalent-zero edges and no resident or placement cap.
It requested one exact optimum under 155,654,821,737 wire bytes and 81,825,618,834 latency ticks.
The changed `pact_exact_v2.py` refines rational Lagrangian bounds with integer arithmetic and uses feasible incumbents to prune the search.

| Run | Solver status | Stop condition | Points | Transitions | Peak states | Peak RSS, KiB / MiB | Solver seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Before | `search_limit` | max_transitions at block 105 | 0 | 8,000,000 | 93,175 | 292,436 / 285.58 | 202.9197 |
| After | `complete` | Complete | 1 | 81,090 | 607 | 24,820 / 24.24 | 1.0344 |

Both jobs exited 0. The earlier harness accepted `search_limit` as a measured outcome. The limit was 8,000,000 transitions and 100,000 states in both jobs. Linux `ru_maxrss` reports KiB. The final solve took 1.0343602619832382 s, excluding the independent verifier. [stdout](/mnt/shared/flux-jobs/pact-5514-scale-ec6B2UfP/stdout) · [status.json](/mnt/shared/flux-jobs/pact-5514-scale-ec6B2UfP/status.json) (before) · [stdout](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/stdout) · [status.json](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/status.json) (after)

The independent wire-only dynamic program retained up to 29,002 wire states. Its minimum loss was 110,481,283,254,640,474,267 / 2,361,183,241,434,822,606,848. The assignment used 155,565,350,912 wire bytes and 49,121,035,549 latency ticks at 16,777,216 ticks/ms. It met the latency cap and matched all 132 unit choices. The assignment contains 12 R832, 15 R960, 47 R1024 and 58 R1088 units. [reference.json](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/reference.json) · [reference.py](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/reference.py) · [verified-source-commit.txt](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/verified-source-commit.txt)

The probe input SHA-256 is `099795071f0994e54924fdce8c43c1230ad59c5c96ff8ed30e25206b261e4e95`. The source identifies the `glm5_next` profile and the GLM-5.3-Flash-BF16 model. [Probe input](/mnt/shared/tessera-measurements/pact-e4m3-accuracy-20260928/corrected/hull-exact-probe-20260928/probe_inputs.json) · [Profile](/mnt/shared/tessera-measurements/pact-e4m3-accuracy-20260928/corrected/hull-exact-probe-20260928/format_applicability.json) · [Model provenance](/mnt/shared/tessera-measurements/glm-campaign-takeover-20260913/r13-stageb-20260923/topology-1278-20260925/joint-allocation.topology.pkl.receipt.json)

Separate 5 ms CPU profiles sampled `solve_pact_v2/_skyline` 4,443 times before and 13 times after. The `solve_pact_v2/extend` counts were 3,011 and 22. Netdata recorded CPU and I/O on dl380g10 and both Sparks during the timing windows. This solve ran on dl380g10 without a GPU. [Before profile](/mnt/shared/flux-jobs/pact-5514-profile-before-RPoLosPi/cpu-profile.json) · [After profile](/mnt/shared/flux-jobs/pact-5514-profile-after-04Z7gvWw/cpu-profile.json) · [Three-host telemetry](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/netdata.json)

## Open producer gaps (T0)

- **Wide BF16 K1.** The pinned dense SM121 resident cells on img-n attest q256 {832, 880, 960, 1024, 1088} with run tables `[3, 4]`, `[4]` and `[4, 5]`. Published coverage for wide run tables `[1]` through `[14]` remains open. Stage 1B measured the listed R512–R1536 candidates in the research encoder.
- **One serving image.** Img-g has dense resident E4M3 and E2M1 cells. Img-n has dense resident E4M3 and BF16 cells. The three-family SM121 dispatch trace on img-g records actual execution. The published contract still lacks one image that attests all three families together.
- **Mixed-rung frame.** `fused_module.fields.q256` is `per_member` and `fused_module.mixed_rung_receipt` is `false`. The eight heterogeneous modules supply benchmark evidence. The producer still needs a published mixed-rung container receipt.
- **Per-module storage.** The served manifest gives per-module resident estimates. Its per-rank totals omit dense-module storage. The benchmark measured unique live storage 521,200 B above the manifest in each wide served arm. A product census in `tessera.serving` must publish rank, backing bytes and module owners, including decoded copies and shared storage.

[Pinned runtime contract](/mnt/shared/tessera-pins/e89757b9e39866dd253ca76215c112226724921f/src/tessera/serving/runtime_contract.json) · [Exact-image cells and observed routes](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/pact_pareto_50pct_W4A4_cap_R1024/routes.json) · [Dense manifest](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/wide_a8_member_cap_R896_3.63bpp/tessera_serving_manifest.json) · [Ranked inventory and unresolved prices](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/commingling_penalties.json)

## Run receipts and identities

The first eight sections cover GPU experiments. The ninth uses CPU Flux allocations.
The table identifies the primary file by its byte-level SHA-256. Its directory also contains the source, stdout and stderr.
The file names are relative to `/mnt/shared/flux-jobs/`. Each link points to the absolute path on the fleet.
Exit is the job exit status. A measured search limit, a loader coverage error and a wrapper failure each have different meanings.

| Experiment | Flux job | Exit and measurement status | Primary file | SHA-256 |
| --- | --- | --- | --- | --- |
| 1A | `f5pJ7PY7JJb` | 0, complete | [pact-qwen3-crossover-20261201/stage1_summary.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage1_summary.json) | `8af1bd61aa4394cdfac7ee0abc9d2b8bf9b4e48b53ad0ac7fac48efa7abc635b` |
| 1B | `f5pU17AFWqD` | 0, complete | [pact-wide-a16-crossover-20261201/stage1b_summary.json](/mnt/shared/flux-jobs/pact-wide-a16-crossover-20261201/stage1b_summary.json) | `ba21086776b10097f0570e1174bf73230c3efb79fc0c11ec95da9727ea36b53d` |
| 1C | `f5pZ5bCqPeP` | 0, complete | [pact-wide-a8-crossover-20261201/stage1c_summary.json](/mnt/shared/flux-jobs/pact-wide-a8-crossover-20261201/stage1c_summary.json) | `2fa684505837393ec0d048104f5b8fbafad9287e05c617c73a72538673d2f085` |
| 4 eager | `f5pdTpRJLKy` | 1, timing complete | [pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/results.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/eager-KSzZ2Tr0/results.json) | `ca7a132296df7929cffc698a975bbbaec5915c1ad4b6ee8ab2602ab4d9590755` |
| 4 graph | `f5pdnNG9AKR` | 1, timing complete | [pact-commingling-bench-20261201/runs/graph-L0WG6sRq/results.json](/mnt/shared/flux-jobs/pact-commingling-bench-20261201/runs/graph-L0WG6sRq/results.json) | `519abcf1d8022e727890fa3abda9eae4cf294f6f4a167d6193ee630d47863ec3` |
| 2A served | `f5q1gtGbM6o` | 0, complete | [pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/results.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-Jtf3EPVP/results.json) | `dfc3760d356b126ce431cacd90b936e9543d0f337f005aa1281c9f12504aca16` |
| 2B served | `f5q1h6vTDbV` | 0, complete | [pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/results.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-FI9N8lWr/results.json) | `6322dcebd3de3557d0a83c4b2c877b30e97753df53515437ed18761bc1959308` |
| Served cross-check | `f5pvfmh2nGX` | 137, partial | [pact-qwen3-crossover-20261201/stage2/run-1sRnbbSQ/power.json](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/stage2/run-1sRnbbSQ/power.json) | `3e3beaf5932c48d08a0718f11e8d10c14587882b1b5dc621061eb8aeffb8ccbf` |
| Wide A8 served | `f5qTyzCNSq5` | 0, complete | [pact-wide-a8-served-20261201/runs/run-hVAUL9UV/results.json](/mnt/shared/flux-jobs/pact-wide-a8-served-20261201/runs/run-hVAUL9UV/results.json) | `e2301afada4b33b35cc08ca27506db590982258d6c8a6adbc4ff10cb0e8921b2` |
| LFM MoE | `f5pvfyhpxib` | 0, complete | [pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/results.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/results.json) | `795547149ff1cd0e3649dcc6ca309b818404ede2cbcc2c281f09602161db23b0` |
| A/A graph | `f5qTz87xcBy` | 0, coverage_error | [pact-commingling-aa-20261201/runs/run-rTCOPdg6/commingling_penalties.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/commingling_penalties.json) | `6cd3f50012066066970f5dc9a01331b4dd801e0e04f32403b973c3f578888694` |
| A/A eager | `f5qTzFMX6wZ` | 0, coverage_error | [pact-commingling-aa-20261201/runs/run-rUhvGhWb/commingling_penalties.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rUhvGhWb/commingling_penalties.json) | `37e59351f2a8fd79ef10e5dc87264b95f2c93eb7943bc3a2b53b35f3dfa61169` |
| GLM before | `f5q1Xd9sYUw` | 0, search_limit | [pact-5514-scale-ec6B2UfP/stdout](/mnt/shared/flux-jobs/pact-5514-scale-ec6B2UfP/stdout) | `b38bbfb70d0d474ee9737edf4f545085bef421ceae28551ec6b82241d8dcea36` |
| GLM after | `f5qQTcwaYYw` | 0, complete | [pact-5514-dual-30EOVzjG/stdout](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/stdout) | `a82161af0f368d2544beed7e94cf4a5d537dd5cb2a96c9e0826b4e2f1f26e9f8` |
| GLM reference | `f5qQTcwaYYw` | 0, match | [pact-5514-dual-30EOVzjG/reference.json](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/reference.json) | `44581b522c7a1dc8a13b62d9eb4f88c5ebab19dd18f7612f7d37583fefb3a4ac` |

Stages 1B and 1C have no local `jobid` file. Their archived Flux jobspecs identify the payload and output directory. The finish events for decimal IDs 35789219414671360 and 35800430017511424 both record status 0. [1B output](/mnt/shared/flux-jobs/pact-wide-a16-crossover-20261201/stdout) · [1C output](/mnt/shared/flux-jobs/pact-wide-a8-crossover-20261201/stdout)

The Qwen source snapshot records commit `50565f744f6f75ef15d23338e2753c6b219e7be1`. Both Spark images used Tessera `e89757b9e39866dd253ca76215c112226724921f` and contract SHA-256 `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`. Img-g used `sha256:f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5` and vLLM `0.28.1rc1.dev397+gfd4a15126.d20260904`. Img-n used `sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a` and vLLM `0.30.1rc1.dev336+gaf5b4857e.d20260929`. [repo_commit.txt](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/repo_commit.txt) · [image.txt](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/image.txt) · [runtime.json](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/runtime.json) · [image.txt](/mnt/shared/flux-jobs/pact-lfm-moe-crossover-20261201/runs/run-cXVuLBnk/image.txt)

| Shared input or implementation | SHA-256 of file |
| --- | --- |
| [fit_ids.safetensors](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/artifacts/fit_ids.safetensors) | `b8a6ec5811a62dd6c21e2d27457098c1907944ed9428de1d4806f6d5b8e2ccf5` |
| [gate_ids.safetensors](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/artifacts/gate_ids.safetensors) | `89ac1dd2587d870e9559fcaad90d9bc404631796f725ffe5843de0c954d4b260` |
| [input_scales.safetensors](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/artifacts/input_scales.safetensors) | `3fe45b0153132254e24f88cb5fffdf85edf9163388ee140394009ca42e83e79b` |
| [hessians.safetensors](/mnt/shared/flux-jobs/pact-qwen3-crossover-20261201/artifacts/hessians.safetensors) | `57d40c1d6456e14dec5ab7d7a88745ce5b9e177467709864e37cb0552db573d4` |
| [PR 3A receipt reader](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/scripts/receipt_reader.zip) | `3f4092c0f2e5931b2e43a8db2444748392c17c0d14a19b1a123ca0f068d54b8f` |
| [Solver before](/mnt/shared/flux-jobs/pact-5514-scale-ec6B2UfP/prismaquant/pact_exact_v2.py) | `847a35aa2980fb5c29d89649c4c3d2189956497ccb1ab1691bfd907ef3bd1e47` |
| [Solver after](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/prismaquant/pact_exact_v2.py) | `09449146e2b4bd11bbe4173bdde1bb4c94224842d81b8566249418f653509fd7` |

The A/A protocol identifies reader commit `bfb984eafa71d26d5408679b2466e3e038ed432a`. The final solver records source commit `2cce0ca90c1c88e7915aa38622225d39eda774db`. [protocol.json](/mnt/shared/flux-jobs/pact-commingling-aa-20261201/runs/run-rTCOPdg6/protocol.json) · [source.sha256](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/source.sha256) · [verified-source-commit.txt](/mnt/shared/flux-jobs/pact-5514-dual-30EOVzjG/verified-source-commit.txt)

## Reproduction

Use the standing Flux client on dl380g10. The following Bash commands write new run directories. They use the archived calibration data, pinned images and model paths.
Read the current fleet resource limits before submitting. The historical GPU allocation used four GPU shares on sparklina.

```bash
read -r pq_flux_prefix pq_flux_instance < /mnt/shared/flux-migration/INSTANCE
export PATH="$pq_flux_prefix/install/bin:$pq_flux_prefix/deps/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$pq_flux_prefix/install/lib:$pq_flux_prefix/deps/lib"
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
export FLUX_URI FLUX_F58_FORCE_ASCII=1
jobs=/mnt/shared/flux-jobs
qwen=$jobs/pact-qwen3-crossover-20261201
a16=$jobs/pact-wide-a16-crossover-20261201
a8=$jobs/pact-wide-a8-crossover-20261201
bench=$jobs/pact-commingling-bench-20261201
aa=$jobs/pact-commingling-aa-20261201
wide=$jobs/pact-wide-a8-served-20261201
moe=$jobs/pact-lfm-moe-crossover-20261201
```

Replay each screening payload in a fresh directory. Stages 1B and 1C mount the original upstream receipts read-only.

```bash
screen() {
    local src=$1 runner=$2 program=$3 out
    out=$(mktemp -d "$jobs/pact-screen-replay-XXXXXXXX")
    cp "$src/$program" "$out/"
    flux submit -n1 -t10m --requires=host:sparklina \
        --resources-shape='slot/[core=4;memory=32;gpu=4]' \
        --urgency=hold --setattr=user.gpu_admit=dynamic --job-name=pq-gpurun-pact-screen \
        --cwd="$out" --input=/dev/null '--env=-*' --env=PATH=/usr/bin:/bin \
        --env=HOME=/home/rob --env=XDG_RUNTIME_DIR=/run/user/1000 \
        --env=FLUX_F58_FORCE_ASCII=1 --output="$out/stdout" --error="$out/stderr" \
        /usr/bin/env FLUX_SCRATCH=/tmp PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
        /bin/bash "$src/$runner" "$out" "$qwen/repo-snapshot" > "$out/jobid"
    cat "$out/jobid"
}
screen "$qwen" run_stage1.sh stage1_crossover.py
screen "$a16" run_stage1b.sh stage1b_wide_a16.py
screen "$a8" run_stage1c.sh stage1c_wide_a8.py
```

Submit the saved operator, serving, MoE and A/A launchers. The two `--arms` lists reproduce the completed Stage 2 jobs. The partial telemetry cross-check used `bash "$qwen/run_stage2.sh" submit`.

```bash
bash "$bench/run_commingling.sh" submit eager
bash "$bench/run_commingling.sh" submit graph
bash "$qwen/run_stage2.sh" submit --arms uniform_W4A16_R896,uniform_W4A8_R896,uniform_W4A4_R896
bash "$qwen/run_stage2.sh" submit --arms pact_b2_opt_cap_R896,pact_pareto_50pct_W4A4_cap_R1024
bash "$wide/run_wide_a8_served.sh" submit
bash "$moe/run_lfm_moe.sh" submit
bash "$aa/run_commingling_aa.sh" submit graph
bash "$aa/run_commingling_aa.sh" submit eager
```

For the CPU comparison, copy each source snapshot into a fresh output directory. The original before manifest uses absolute file names. The command rebases its paths and preserves its digests.

```bash
scale() {
    local src=$1 wall=$2 shape=$3 out
    shift 3
    out=$(mktemp -d "$jobs/pact-5514-replay-XXXXXXXX")
    cp -r "$src/prismaquant" "$src/scale.py" "$src/run-scale" "$out/"
    if test -f "$src/reference.py"; then cp "$src/reference.py" "$out/"; fi
    sed "s|  $src/|  |" "$src/source.sha256" > "$out/source.sha256"
    flux submit -n1 -t "$wall" --resources-shape="$shape" "$@" \
        --cwd="$out" --input=/dev/null '--env=-*' --env=PATH=/usr/bin:/bin \
        --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 --env=OMP_NUM_THREADS=1 \
        --env=MKL_NUM_THREADS=1 --env=OPENBLAS_NUM_THREADS=1 \
        --output="$out/stdout" --error="$out/stderr" \
        /bin/bash "$out/run-scale" > "$out/jobid"
    cat "$out/jobid"
}
scale "$jobs/pact-5514-scale-ec6B2UfP" 40m 'slot/[core=1;memory=2]'
scale "$jobs/pact-5514-dual-30EOVzjG" 5m 'slot/[core=2;memory=4]' --requires=x86_64
```

Read the original Stage 1B/C identity and finish records. The jobspec query emits only the payload command.

```bash
for id in f5pU17AFWqD f5pZ5bCqPeP; do
    flux job info "$id" jobspec | jq '.tasks[0].command'
    flux job status --json "$id"
    flux job eventlog --format=json "$id" | jq 'select(.name == "finish")'
done
```

Recover the graph T8 prefill efficiencies from counted work. The second query reproduces the cross-job B2-versus-uniform paired KL and SE.

```bash
jq '.rows | with_entries(select(.key == "M512/all_T8" or .key == "M2048/all_T8"))
    | map_values(.work.work_tokens / .job_local.sampled_power.joules)' \
    "$bench/runs/graph-L0WG6sRq/power.json"

jq -s '.[0].scores.uniform_W4A16_R896.per_window as $r
    | .[1].scores.pact_b2_opt_cap_R896.per_window as $c
    | [range(0; $r|length) | $c[.] - $r[.]] as $d
    | ($d|length) as $n | ($d|add / $n) as $mean
    | {mean: $mean, se: ([$d[] | (. - $mean) * (. - $mean)]
        | add / ($n * ($n - 1)) | sqrt)}' \
    "$qwen/stage2/run-Jtf3EPVP/results.json" "$qwen/stage2/run-FI9N8lWr/results.json"
```

Run the repository documentation checks on BuildBuddy.

```bash
bazel --bazelrc=/home/rob/.config/buildbuddy/bazelrc test --config=remote --config=dev \
    //tests:test_docs_staleness //tests:test_architecture_doc //tests:test_bazel_build_files
```
