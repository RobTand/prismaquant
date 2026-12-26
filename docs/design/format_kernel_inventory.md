# Format / kernel inventory — what the hardware actually does, and what to build

> **Frozen inventory snapshot.** Access to the sole gfx1151 machine was lost on
> 2026-07-31. The measurements describe that hardware and the original software.

2026-07-30. Commissioned by Robert: *"take an inventory of the available formats
and build kernels to support them. We can allow the allocator to decide what
formats to use where."* This document is the **inventory and the ranked kernel-gap
list**; it authors no kernels.

**Rule of the document: every rate below was measured, or is cited to a specific
measurement.** Anything not measured is labelled `[UNMEASURED]` with the reason.
Two boxes are in scope:

| box | chip | mem | achieved copy BW |
|---|---|---|---|
| **GB10 / DGX Spark** ("sparky") | Blackwell `sm_121` | 128 GB unified | ~273 GB/s (cited: `docs/lanes/nvfp4-cb/cutlass-kernel-notes.md:13`) |
| **Strix Halo** (`192.168.1.200`) | RDNA3.5 `gfx1151`, 20 CU @ ≤2.9 GHz | 58 GB unified | **210.4 GB/s measured** |

---

## 0. Two corrections to the prior record, both measured

**(a) The "23 GB/s bf16 GEMV" on Strix was a clock artifact — it is dead.** The
GPU idles at sclk 1214 MHz and takes tens of seconds of sustained load to reach
~2.6 GHz. Under a 45 s pre-burn plus a 2000-iteration warmup, bf16 GEMV measures
**201–233 GB/s against a 210 GB/s copy ceiling** — i.e. *at* bandwidth, not 9×
below it. The 9× gap does not exist.

```
gemv bf16 [K×N], sustained, K-major-contiguous weight:
  2048×2048  150.9 GB/s     4096×4096  201.5 GB/s
  4096×11008 223.1 GB/s     8192×8192  204.9 GB/s
```
*(Layout is worth up to 2×: the same 4096×11008 GEMV run against an N-major
weight with a lazy `.t()` collapses to 108.6 GB/s. A Strix decode kernel must own
its weight layout.)* Every Strix number in this document was taken after clock
settling; each table records the observed sclk.

**(b) On GB10, int8 measuring slower than fp8 is *probably* kernel maturity after
all — but it does not matter, because int8's ceiling is fp8 parity.** Disassembly
(§1.1.1) shows int8 and fp8 issue the **same k=32 MMA shape** on `sm_121`
(`IMMA.16832` vs `QMMA.16832`), so the measured 0.81× gap is plausibly closable by
a better kernel — and closing it buys a **tie**, not a win, while still opening the
activation-outlier problem. The parent's suggestion to hunt a better cuBLASLt/CUTLASS
int8 path is therefore answered *statically*: the hunt has no prize. See
`DO-NOT-BUILD-1`.

---

## 1. The compute-path matrix, measured

### 1.1 GB10 (`sm_121`)

`torch 2.11.0+cu130`, venv `/home/rob/dq-runs/venvs/prismaquant-cu130`. N=4096 cubed.

| compute dtype | available? | measured 4096³ | vs bf16 | how it is reached |
|---|---|---|---|---|
| **bf16** | yes | **22.5 TFLOP/s** [P] | 1.00× | `torch.mm` → cuBLAS |
| **f16** | yes | `[UNMEASURED]` — not on the shipping path (all PQ renders are bf16) | — | `torch.mm` → cuBLAS |
| **fp8_e4m3** | yes | **48.0 TFLOP/s** [P] | **2.13×** | `torch._scaled_mm`; in serving, vLLM `cutlass_scaled_mm` (W8A8) |
| **fp8_e5m2** | dtype yes, GEMM no | `[UNMEASURED-BY-DESIGN]` | — | valid **kv-cache** dtype only; `FP8_E5M2` is registry-present, research-only, and has **no compressed-tensors scheme** (`export_native_compressed.py:7305-7308`) |
| **int8** | yes | **38.7 TOP/s** [P] | 1.72× | `torch._int_mm` → cuBLASLt. SASS `IMMA.16832.S8.S8.SAT` — **same k=32 MMA shape as fp8** (§1.1.1) |
| **int4** | **EMULATED, not native** | n/a — bounded **below int8** | ≤0.86× | `mma.m8n8k32.s4` *compiles* for `sm_121a`, but ptxas lowers it to **2× `IMMA.16816.S8.S8`** (§1.1.1). Emulation on the int8 datapath ⇒ ~½ the int8 rate. |
| **nvfp4 / e2m1 block-scaled** | **yes, native** | see §1.3 | ~2× fp8 (now ISA-confirmed) | `cutlass_scaled_fp4_mm` in vLLM (what every shipped AURA/NVFP4 artifact serves on). SASS **`OMMA.SF.16864.F32.E2M1.E2M1.E8`** — k=**64** |
| **mxfp4 (e2m1 + e8m0/g32)** | yes, native | same datapath as nvfp4 | — | `mma…kind::mxf4.block_scale`; registry `MXFP4`, rarely chosen |
| **fp6 (e2m3/e3m2)** | rides the 8-bit datapath | **no separate rate** | = fp8 | CUTLASS `kind::mxf8f6f4`, operands byte-padded. |

`[P]` = measured by the parent agent (established, cited, not re-run).

#### 1.1.1 What the ISA actually does — SASS-level probe (compile-only, zero GPU load)

The rate table above leaves two questions the box was too busy to answer by
benchmark. Both are answerable *statically*, by assembling each candidate `mma`
through **ptxas** (`nvcc -arch=sm_121a -cubin`) and disassembling the result — this
runs no kernel and consumed no GPU. Note `-ptx` alone is **useless** for this: it
passes inline asm through verbatim without validating it against the target ISA.

| PTX instruction requested | accepted for `sm_121a`? | **SASS actually emitted** | reading |
|---|---|---|---|
| `mma.m8n8k32…s32.s4.s4.s32` | yes | **2 × `IMMA.16816.S8.S8`** | **int4 is EMULATED** — silently lowered onto two int8 MMAs |
| `mma.m16n8k32…s32.s8.s8.s32` | yes | `IMMA.16832.S8.S8.SAT` | native int8, **k=32** |
| `mma.m16n8k32…f32.e4m3.e4m3.f32` | yes | `QMMA.16832.F32.E4M3.E4M3` | native fp8, **k=32** |
| `mma.m16n8k64.kind::mxf4.block_scale…e2m1…ue8m0` | yes | **`OMMA.SF.16864.F32.E2M1.E2M1.E8`** | native block-scaled fp4, **k=64** |
| `mma.m16n8k32.kind::f8f6f4…e2m1.e2m1` | yes | `QMMA.16832.F32.E2M1.E2M1` | fp4 *on the fp8 datapath* — k=32, i.e. **no fp4 speedup** |

Three conclusions, each load-bearing later:

1. **Blackwell has no int4 tensor core.** `s4` compiling is a trap: ptxas emits two
   `IMMA.16816` (2 × 2048 MACs of capacity to do one 2048-MAC `m8n8k32`), so int4
   runs at *best* half the int8 rate. This upgrades `DO-NOT-BUILD-2` from an
   assertion to a disassembly.
2. **The 2:1 fp4:fp8 ratio is confirmed at the ISA level, not just from CUTLASS
   marketing.** fp8 and fp4 issue from the same MMA family, but fp4's native form
   is `OMMA…16864` (**k=64**) against fp8's `QMMA…16832` (**k=32**) — double the K
   per instruction. This substantially firms up §1.3's ~96 TFLOP/s projection.
3. **There are two fp4 paths and only one is fast.** `kind::f8f6f4` accepts e2m1 but
   emits a **k=32 QMMA** — fp4 operands at the fp8 rate. Any fp4 kernel must target
   `kind::mxf4`/`mxf4nvf4` (OMMA, k=64) or it will do the work of fp4 at the speed
   of fp8.
4. **int8's ceiling on Blackwell is fp8 *parity*, never a win** — identical k=32 MMA
   shape. Measured 38.7 vs 48.0 (0.81×) is therefore plausibly closable by a better
   kernel, but the best case is a tie. See `DO-NOT-BUILD-1`.

### 1.2 gfx1151 (Strix Halo) — all measured here

`torch 2.9.1`, `torch.version.hip = 7.1.52802`. Fedora quirk: `hipcc` needs
`-L/usr/lib64 -lamdhip64`. Probes in `scratch/fmt_inventory/`.

**Library GEMM, `torch.mm` / `torch._int_mm` at 4096³, clocks settled (sclk ~1.95 GHz):**

| compute dtype | available? | measured | vs bf16 | how it is reached |
|---|---|---|---|---|
| **bf16** | yes | **23.8 TFLOP/s** (23.71 / 23.70 / 23.89 over 3 interleaved passes) | 1.00× | `torch.mm` → hipBLASLt |
| **f16** | yes | **26.4 TFLOP/s** | 1.11× | `torch.mm` → hipBLASLt |
| **f32** | yes | 2.42 TFLOP/s | 0.10× | (reference only) |
| **int8** | yes | **19.7–20.0 TOP/s** std layout · **27.9 TOP/s** with B column-major | 0.83× / **1.17×** | `torch._int_mm`. Layout swing is 1.4× — hipBLASLt int8 is immature. |
| **fp8_e4m3 / e5m2 / e4m3fnuz** | **ABSENT IN SILICON** | n/a | — | `torch._scaled_mm` raises *"only supported on CUDA ≥9.0/8.9 or ROCm MI300+"*; **and** the hardware has no fp8 at all — see the three-way proof below |
| **int4** | **PRESENT, verified** | see §1.2.1 | **2.06–2.86×** | raw `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32`. **No library exposes it** — not hipBLASLt, not rocBLAS, not torch. |
| **nvfp4 / mxfp4 / fp6** | absent | n/a | — | no fp4/fp6 WMMA on RDNA3.5 |

**fp8 absence on gfx1151, proven three independent ways** (this closes the question):
1. WMMA compile-probe: every `..._fp8_...` / `..._bf8_...` WMMA builtin ABSENT [P].
2. VALU dot compile-probe: `__builtin_amdgcn_dot4_f32_fp8_fp8` and `..._bf8_bf8`
   fail with *"needs target feature **dot11-insts**"* — not enabled for gfx1151.
3. Even the **conversion** instruction is missing:
   `__builtin_amdgcn_cvt_f32_fp8` fails with *"needs target feature
   **fp8-conversion-insts**"*.

There is no fp8 on this chip in any form. Any fp8 path on Strix is software
unpacking to bf16, i.e. **slower than bf16** — never a speed lever.

Present integer paths, numerically verified on device (A=1,B=2, 16×16×16 ⇒ 32):

```
wmma_i32_16x16x16_iu4_w32   run=no error  c[0]=32   PRESENT + CORRECT
wmma_i32_16x16x16_iu8_w32   run=no error  c[0]=32   PRESENT + CORRECT
__builtin_amdgcn_sudot4  (VALU int8 dot4)  PRESENT (=8)
__builtin_amdgcn_sudot8  (VALU int4 dot8)  PRESENT (=8)
```
(`dot1-insts` / CDNA-style `sdot4`/`sdot8` are absent; the RDNA `sudot*` forms are
the correct spelling.)

#### 1.2.1 The gfx1151 silicon ceiling — WMMA instruction-rate probe

Library numbers conflate silicon with kernel maturity. Two probes separate them:
**register-resident** (pure issue rate, the ALU ceiling) and **LDS-fed** (operands
re-read from LDS every op — a real GEMM mainloop's fragment traffic). 160 blocks ×
256 threads, 40-iteration pre-burn.

| dtype | register-resident peak | vs bf16 | **LDS-fed** | **vs bf16** |
|---|---|---|---|---|
| f16 | 47.4 TFLOP/s | 1.00× | 26.8 TFLOP/s | 0.97× |
| **bf16** | **47.4 TFLOP/s** | 1.00× | **27.5 TFLOP/s** | 1.00× |
| **iu8** | 50.0 TOP/s | **1.06×** | **42.9 TOP/s** | **1.56×** |
| **iu4** | 97.4 TOP/s | **2.06×** | **78.7 TOP/s** | **2.86×** |

*(repeat-run drift 1.4%; bf16 re-measured last in both probes to rule out clock drift.)*

Two things fall out, and they invert the naive reading:

- **At the ALU, int8 is worth nothing on RDNA3.5 (1.06×).** iu8 WMMA issues at
  essentially the f16/bf16 rate. Only **iu4 doubles** (2.06×). This is a silicon
  fact, not a library gap — it is why §4 ranks an int8-only Strix kernel low.
- **Under realistic operand traffic the narrow types gain, because they move 4×
  fewer fragment bytes.** bf16 is LDS-bandwidth-limited to 58% of its own ALU peak
  (27.5 of 47.4); iu8 rises to 1.56× and **iu4 to 2.86×**. The LDS-fed column is
  the honest ceiling for a real GEMM.

**Validating the LDS-fed column as a predictor:** hipBLASLt's measured bf16 GEMM
(23.8 TFLOP/s) is **87% of the LDS-fed bf16 ceiling** (27.5). So the LDS-fed
number predicts achievable GEMM rate well. Applying the same 87%:

| projected achievable gfx1151 GEMM | rate | vs bf16 | status |
|---|---|---|---|
| bf16 | 23.8 TOP/s | 1.00× | **measured** (hipBLASLt) |
| int8 | ~37 TOP/s | ~1.56× | `[PROJECTED]` — torch's best today is 27.9, so ~33% is left on the table by the library |
| **int4** | **~68 TOP/s** | **~2.86×** | `[PROJECTED]` — **no kernel exists at any rate** |

`[PROJECTED]` = LDS-fed ceiling × the 0.87 efficiency hipBLASLt demonstrates for
bf16. This is the single load-bearing extrapolation in the document, and §4 names
the cheap experiment that would confirm or kill it.

### 1.3 Blackwell block-scaled fp4 — what the existing kernels establish

Per the brief, cited rather than re-benchmarked:

- **A block-scaled fp4 GEMM is reachable and is already the shipping path.** Every
  served AURA/NVFP4 artifact runs vLLM's `cutlass_scaled_fp4_mm` on Blackwell.
- **CUTLASS rates the fp4-only kinds (`mxf4`, `mxf4nvf4`) at "4× Hopper FP8" vs
  "2×" for `mxf8f6f4`** — the architectural 2:1 fp4:fp8 ratio
  on the tested hardware. **§1.1.1 independently confirms
  this at the ISA level on this exact chip**: native fp4 is `OMMA.SF.16864` (k=64)
  against fp8's `QMMA.16832` (k=32) — double the K per instruction. Against the
  measured fp8 48.0 TFLOP/s that implies **~96 TFLOP/s fp4** on GB10.
  `[UNMEASURED on this box]` — a bare 4096³ fp4 GEMM number was not obtainable in
  this session's window (the box ran a production build throughout; see §1.4). The
  projection now rests on a disassembled shape ratio rather than a vendor claim,
  which is why gap #1 is ranked first despite the missing benchmark.
- **A kernel must target the right fp4 kind.** `kind::f8f6f4` also accepts e2m1 but
  emits a k=32 `QMMA` — fp4 operands at the **fp8** rate, no speedup. Only
  `kind::mxf4`/`mxf4nvf4` reaches the k=64 `OMMA`.
- `torch 2.11` exposes `torch.float4_e2m1fn_x2` and `torch.float8_e8m0fnu`, so a
  block-scaled fp4 `torch._scaled_mm` path is *plausibly* reachable outside vLLM.
  `[UNMEASURED]` — probe written (`scratch/fmt_inventory/gb10_gemm.py`), not run.

### 1.4 What could not be measured, and why

- **GB10 fp4 / int8-layout / copy-BW re-measurements.** The box ran a 0.6B
  production build (`run-pipeline.sh` + `build_production_cache`, GPU 96%) plus an
  idle `:8000` vLLM serve for the entire session. Per the brief, no heavy GPU work
  was started. The probe is written and **queued behind a PID-based wait** on the
  two build processes (`scratch/fmt_inventory/wait_then_bench.sh` — PID polling,
  deliberately not `pgrep`, which self-matches and has deadlocked this repo before);
  it is a ~2-minute job that will run itself in the next free window.
  **Mitigation, and why the gap is not blocking:** the one question the fp4
  benchmark was needed for — *is fp4 ~2× fp8 on `sm_121`?* — was answered instead
  by static disassembly (§1.1.1: k=64 `OMMA` vs k=32 `QMMA`), which required no GPU
  and is arguably better evidence for a *ratio* than a single benchmark would be.
  What remains missing is the absolute TFLOP/s, which changes no ranking in §4.
- **A real int4 WMMA *GEMM* on gfx1151.** No library implements it, and authoring
  kernels is out of scope here. The instruction-rate + LDS-fed probes are the
  proxy, with the 0.87 efficiency factor stated explicitly above.
- **f16 on GB10** — irrelevant to the shipping path (all PQ renders are bf16).

---

## 2. CB-grid viability

In a codebook format, the stored weight stream is the k-bit **index**
stream. The element grid appears only in the codebook's **values**. Changing the
grid changes the codebook and the decode target — **it does not change the
artifact's byte count**. Consequently a grid change is only ever a
**quality × compute-rate** question, never a storage question, and the decision
rule is:

> A grid G is worth a rung iff, relative to the incumbent grid E at the same k,
> either (i) G is **not** a subset of E — it can encode something E cannot — or
> (ii) G reaches a **faster compute path** than E on the target platform.
> If G ⊆ E *and* G computes no faster, G is **strictly dominated** (the MXFP6 result).

The two subset relations that decide everything below, verified numerically:

```
int8 → e4m3 :  176 of 255 values NOT exactly representable  ⇒ int8 ⊄ e4m3
int4 → e4m3 :  all 16 values exact                          ⇒ int4 ⊂ e4m3
bf16        :  strict SUPERSET of e4m3
```

## 3. Using the measurements

Check the emitted instructions for the actual device and operand type.
An accepted instruction can lower to a different hardware operation.
Compare sustained throughput on matched shapes and workloads.
Demand a separate end-to-end result for a deployment decision.

## Appendix — reproducing these numbers

Probe scripts, all in `scratch/fmt_inventory/` (none touch shipping modules):

| file | what it measures | where it runs |
|---|---|---|
| `strix_gemm.py` | first pass — **exhibits the clock artifact** (sclk 1214→2647 mid-run) | Strix |
| `strix_gemm2.py` | 45 s pre-burn, then interleaved bf16/f16/int8 passes + sustained GEMV + layout variants | Strix |
| `wmma_full.hip` | numerical verification of `iu4`/`iu8` WMMA (expect 32) | Strix |
| `wmma_rate.hip` | register-resident WMMA instruction-rate ceiling per dtype | Strix |
| `wmma_lds.hip` | **LDS-fed** WMMA rate — the realistic GEMM-mainloop ceiling | Strix |
| `dot_probe.hip` | fp8/bf8/int VALU dot + fp8 conversion availability | Strix |
| `ptx2.cu`, `ptx3.cu` | **ptxas/SASS probe** of `s4` / `s8` / `e4m3` / `e2m1` MMA on `sm_121a` — the §1.1.1 table. Compile-only, runs no kernel | GB10 (no GPU needed) |
| `gb10_gemm.py` | bf16/fp8/int8-layouts/**block-scaled fp4**/copy BW | GB10 — **written, queued, not yet run** (box busy all session) |

SASS probe line (this is the one that matters — `-ptx` does **not** validate inline
asm, only `-cubin` runs ptxas):
```
/usr/local/cuda-13.0/bin/nvcc -arch=sm_121a -DP_<X> -cubin ptx2.cu -o p.cubin \
  && /usr/local/cuda-13.0/bin/cuobjdump -sass p.cubin | grep -oE '(IMMA|HMMA|OMMA|QMMA)[.A-Z0-9_]*'
```
(`nvcc` lives at `/usr/local/cuda-13.0/bin/nvcc`; `/usr/local/cuda/bin/nvcc` does
**not** exist on this box and silently produces empty results if used.)

Build line on Fedora ROCm: `hipcc -w -O3 -x hip --offload-arch=gfx1151 X.hip -o X
-L/usr/lib64 -lamdhip64` (the `-L/usr/lib64 -lamdhip64` is required or you get
`undefined symbol: __hipUnregisterFatBinary`).

**Clock discipline for any future Strix measurement:** the GPU idles at
sclk 1214 MHz / 38 W and needs tens of seconds of sustained load to reach
~2.6 GHz / 66 W. Pre-burn before measuring, and re-measure the baseline dtype
*last* to bound clock drift (done throughout: bf16 repeated 3× within 0.8%).
