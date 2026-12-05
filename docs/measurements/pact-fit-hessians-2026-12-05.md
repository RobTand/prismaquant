# PACT fit Hessian capture on Qwen4-35B-A3B

The runs used one GB10 on sparky, the pinned capture image, and 64 fit
windows of 512 tokens. The route receipt was from issue #5774.
Flux reserved all four GPU shares. Each run drained sparky's efficiency-core
instance before submission and released the drain after the job's clean event.

## First two layers on NFS

The baseline at `727ca81e9d` and the candidate used the same fit IDs and source on sparky.
Each measured interval ends when the two-layer Gram capture finishes.
The baseline made a full teacher forward for each window and then refused the
zero-routed expert in layer 0. The candidate finished both layers with exact
comparisons of the route IDs and weights. The work unit is one fit token in one
captured layer. Netdata samples use one-second intervals and the joules use
trapezoidal integration.

| Run | Flux ID | Elapsed | Fit phase | Mean GPU power | Peak GPU power | Total GPU energy | Layer tokens/J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | `f6bRjpLn75h` | 541.35 s | 352.32 s | 11.18 W | 22 W | 6,026 J | 10.88 |
| Layer replay on NFS | `f6bW4fArBdy` | 362.13 s | 100.13 s | 9.92 W | 37 W | 3,583 J | 18.29 |

The baseline spent 140.30 seconds in resident loading and 47.02 seconds
authenticating the remaining source. The candidate spent 150.71 and 108.79
seconds on those phases in the NFS run. Netdata showed mean system CPU activity
of 5.48% and 4.72%, with mean I/O wait of 4.20% and 11.51%, respectively.
The in-process profiler counted 20,513 matrix multiplies and 12,180
`nonzero` calls in the sampled baseline window across 40 layers. The sampled
candidate window in layer 0 made 416 matrix multiplies.
The baseline's convolution wrapper took 0.303 seconds of host call time
across 1,920 calls. This figure measures host time and does not include
asynchronous CUDA execution.

The NFS run reached layer 7 at the ten-minute Flux limit. It wrote
57,588,186,534 bytes to the private staging directory. Several layer writes
took about 50 seconds. The GPU power stayed below the 140 W reference.
Cleanup removed the private staging directory after the Flux clean event.

The baseline receipt is under
`/mnt/shared/flux-jobs/pq5774-fast-hessian-hCgWh88q`.
The NFS candidate receipt is under
`/mnt/shared/flux-jobs/pq5774-hessian-after-PmQo8QES`.
Each receipt contains the Flux exit status, standard output and error,
in-process profiler output, and Netdata series from sparky and the NFS server.
The receipt's `payload.sh` and Python script reproduce its measurement.

## Local NVMe and batch controls

Flux run `f6batP82nAB` used local NVMe for the private staged output.
It checked the pinned routes for 35 layers and captured 51 zero-count
projection entries before its ten-minute limit. The largest CUDA reservation
observed at a layer boundary was 73,127,690,240 bytes. Netdata reported
12.25 W mean and 36 W peak through layer 34. This run used the original
single-worker source load and serial PLE reads.
The receipt is under `/mnt/shared/flux-jobs/pq5774-hessian-local-Gdvujw0E`.

Flux run `f6bfafVvSeK` checked the same route receipt with batch sizes 4,
8, 12, and 16. All four batches differed at layer 0.

| Batch size | Different route ID slots | Different weight slots |
| ---: | ---: | ---: |
| 4 | 441 | 3,715 |
| 8 | 1,084 | 9,100 |
| 12 | 1,132 | 9,181 |
| 16 | 1,636 | 13,584 |

The capture uses batch size one. The pinned image lacks the
`fla.modules.convolution` and `causal_conv1d` imports.
The batch control receipt is under
`/mnt/shared/flux-jobs/pq5774-hessian-routes-woet9epH`.

The same run used guarded two-layer prefetch and parallel PLE reads.
Resident load took 149.65 seconds and source authentication took 26.17 seconds.
Layer 1 took 13.33 seconds, compared with 125.42 seconds in the prior NVMe run.
The runs had different shared-storage load and source cache state.
The supplementary convolution profile reported 10.1 ms of device time
across 30 calls in one window. The optional grouped expert experiment failed
while it restored a Transformers selector and supplied no equivalence verdict.

The batch control verified every decoder layer with `torch.equal` at batch
size one. A variable name in the benchmark script caused a type error at
the output head.

## Full capture on local NVMe

Flux run `f6bkH33Hc47` used the corrected benchmark script and code at
`31f477290471fe6fa1ff89859a7865e555f9f6d7`. The stage finished all 40
decoder layers and the output head in 483.25 seconds through the reference
check. It wrote 31,033 entries, including 51 zero counts across 17 experts.
The output head had all 32,768 fit rows. Every route ID and weight matched
the pinned trace. Tessera refused the zero counts at the reference check,
and the command exited with status 2.

| Quantity | Full NVMe run |
| --- | ---: |
| Teacher load | 143.60 s |
| Complete source authentication | 16.18 s |
| Netdata power coverage | 475 s |
| Mean GPU power | 12.74 W |
| Peak GPU power | 28 W |
| Integrated GPU energy | 6,054 J |
| Decoder layer tokens/J | 216.51 |
| Mean system CPU activity | 9.40% |
| Mean I/O wait | 12.00% |
| Peak CUDA reservation / guard envelope | 68.1 / 102.5 GiB |
| Minimum available host memory / guard floor | 32.9 / 16.0 GiB |

The full receipt is under `/mnt/shared/flux-jobs/pq5774-hessian-full-PhH1wsOV`.
It includes the per-layer events, profiler output, guard snapshot, and
Netdata series from sparky and the NFS server. Flux released sparky's
efficiency-core drain after the clean event. The scope commit that followed
this benchmark passes the same shared I/O pool from the capture stage.

## Zero-route reference

Tessera commit `47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea` requires the
reference counts to match the complete census and all its unit names.
A Hessian reference can commit a subset of the matrices. The complete
count check still rejects a zero count with `GrammarError`.

The proposed Tessera v83 reader checks that each reference and census count
has type `int` and is at least zero before it compares the two maps. A zero
count requires `max_abs == 0.0` in the census and disk payload, and an input
tensor with shape `[0, cols]`. Disk and resident Grams must contain only
positive zero, with every bit zero. The first resident read also checks the
disk payload.

PrismaQuant permits these entries only for experts with zero routes in the
authenticated fit trace. The manifest binds their names in `unrouted_experts`.
The test applies the v83 checks to the pinned reader in memory. The
regularizer maps a valid zero Gram to `(1 + sigma_reg) * I`.

The `shared-inputs-bounded-v1` autoscaler requires positive counts for its
shared capture groups. The PACT fit reference uses the resident capture
path and does not use this autoscaler.

## x86 checks

Flux run `f6bezHKgVAF` passed 456 tests and skipped one
CUDA-only test. Its static gate refused a dependency from the generic
row reader to the I/O engine. The capture stage now supplies that dependency
when it owns the teacher. Flux run `f6bnzRxwG2B` passed the static checks
and compile checks. It passed 59 tests and skipped the same CUDA-only test.
The logs are under `/mnt/shared/flux-jobs/pq5774-hessian-final-cpu-n6yLMqsi`
and `/mnt/shared/flux-jobs/pq5774-hessian-capture-gate-nwimPmlR`.
