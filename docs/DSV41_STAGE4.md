# DSV4.1 Stage 4 serving check

This check covers the memory and execution of one exported PQX 1.1 arm. It does
not authorize publication, change the production floor or establish QuantMark quality.
It does not encode weights. Use the fleet DAG for the solve, export and validation.
The commands below are payloads for an assigned worker. Do not start another
controller. The runbook uses `deploy/pq-flux-run` and its library at
`cac7c3bd02da62f2c46c07c35abb57320995323f`. A Spark run needs separate authorization.

## Size the request before the solve

The Stage 0 `kv` fields count logical records. Both TP ranks hold the full KV groups.
At a batch limit of 2048 and with prefix caching off, each request needs seven
sliding-window groups of up to 133 blocks, one compressor state block and
`ceil(max_model_len / 64)` full-context blocks. Each rank also needs one null
block. A block takes 116928 B. The launch command uses the exact whole-block
`kv_cache_bytes` from the solve, including any explicit spare blocks.
At shorter lengths, each sliding group takes
`1 + ceil(min(max_model_len, 127 + 2 * 2048) / 32)` blocks. The extra block
allows an unaligned start. See vLLM fc6955592
`models/deepseek_v41/attention.py:657`, `config/vllm.py:695–711` and
`v1/core/single_type_kv_cache_manager.py:1117–1142`.

| One sequence | Minimum per rank | Evidence |
| --- | ---: | --- |
| 8192 | 124060608 B | TP1 V1 boundary |
| 131072 | 348562368 B | TP1 V1 boundary |
| 1048576 | 2024842176 B | TP1 planner boundary only |

See `integration/WAVE3B_1SPARK_MEMORY_RECEIPT_V2.json` in the campaign below,
lines 620–631 and 1722. The 1M test passed KV planning and hit the UMA guard.
TP2 uses the same geometry as a projection until a live run verifies all bytes.
The old 1M TP2 solve charged 1879941120 B. The launcher requested 2229041152 B.
The new verifier compares the export, engine argument, block count and unique
KV storage. It rejects both an undercharge and a launcher adjustment.

`context_tokens` is the number of prompt tokens claimed. The generation API of
vLLM fc6955592 requires one output position even for a one-token probe
(`vllm/v1/engine/input_processor.py` lines 632–664). Explicitly budget
`max_model_len` in the solve. Without that field the engine limit equals the
claim, which the generation probe refuses. To test the 131072-token engine
limit use `context_tokens=131071`, `max_model_len=131072`, `sequences=1` and
`kv_cache_bytes=348562368`. This proves a prompt of **131071** tokens.
For a 1048576-token engine use **1048575** prompt tokens. Never round the
result up. A full 1048576-token prompt needs a supported prefill-only API or a
model with more positions. The current checkpoint has 1048576 positions.

### Admission on Spark

The evidence comes from the read-only campaign
`/mnt/shared/flux-jobs/dsv41-urtq1-campaign-20261225`. Under
`live-dsv41-v11-b2-full-2l-run/stage4_qual/runs`, use
`tp1_100g_128k_v11-20261230T082825Z-hqKg9I/results` (fBNVaD588by) and
`tp2_200g_1m_v11-20261230T135135Z-7cKTxD/results` (fBR32EYfHVh).
The CPU calculation and output are in
`/mnt/shared/flux-jobs/pq-6651-budget-3ZUs6GDp/{payload.sh,stdout}`
(fBSiciwN839). For each rank, subtract available memory from the first sample
and add positive swap growth. Take the maximum over the entire trace. No
scoring interval was removed.

| Arm and rank | Minimum available | Peak use | Peak less weights and configured KV |
| --- | ---: | ---: | ---: |
| TP1 0 | 12190769152 | 111372898304 | 11015949440 |
| TP2 0 | 2425475072 | 121512919040 | 19283889472 |
| TP2 1 | 3368906752 | 119756722176 | 17527692608 |

All entries are bytes. These are historical system measurements. They include
other processes and do not prove ownership. The old proof covered 128000
prompt tokens. It cannot qualify either full context. TP2 uses a separate
projected reserve floor of 19327352832 B (the higher residual rounded up to
18 GiB). This includes the 537716544 B runtime buffers. Add them to the weight
census once and do not charge them again to the reserve. With a 108 GiB
allocation the TP2 1M cap is 94611921984 weight bytes per rank before any
additional host allowance. Do not launch the old 100 GB per-rank arm.

At 128K, TP1 now charges 10478232896 B plus the same runtime buffers.
The solve needs the allocation limit in `admission_limit_bytes`. The monitor
checks the rank requirement against this limit plus the floor. It checks
`MemAvailable` against the requirement before starting the server. At
qualification, the peak of the samples and phase readings must stay within
the requirement less the floor. This includes any increase in swap use.

Use `--gpu-memory-utilization 0.86` on TP2 and 0.90 on TP1. In the same
campaign, `tp2_200g_1m_v11-20261230T091719Z-dkZcJJ/results/server_eager_r0.log:74`
shows 106.5 GiB free and 108.45 GiB required at 0.90. The run at 13:51 UTC
used 0.86 (`server_eager_r0.log:18`). Both settings come from the profile.

The only reduced-floor request is the following TP1 solve fragment.

```json
{"target_resident_bytes":[109000000000],"target_rungs":[],"uniform_rungs":[],
 "context_tokens":131071,"max_model_len":131072,"sequences":1,"kv_cache_bytes":348562368,
 "free_floor_bytes":3221225472,"admission_limit_bytes":115964116992}
```

This request is **blocked**. The measured envelope projects a required
123585737280 B available at startup. The weight cap at 108 GiB is
104599605184 B. The historical minimum of 11.354 GiB
minus the increase from 99999997888 B to 109000000000 B misses the 3 GiB
floor by 30458432 B. Even full recovery of the old 8 MiB launcher allowance
does not close the gap. At the historical peak the new arm would exceed
108 GiB by 4408783424 B. The admission cap must stay in force. First use a
smaller arm, measure the change, then recompute the cap from the admitted
allocation and actual available memory. An experiment stays an experiment.

## One rank of one validation node

Use separate eager and graph nodes with the same export and rank placement.
The CPU verifier depends on both. Keep DAG telemetry on. Request one exclusive
slot per Spark (`slot/[core=10;memory=108;gpu=4]`, one rank per host), a
bounded walltime (for example 150 minutes), a clean environment and a unique
shared results directory. Follow the current CAPS and SHAPE for admission.
For TP2, include `--setopt=exit-timeout=none` in the Flux
submission. Keep the walltime. Otherwise the first rank to exit starts a
30-second timeout that can kill the other rank during shutdown or publication.
The backend supplies `PQ` (this source tree), `RUNNER` (the reviewed
`deploy/pq-flux-run`), `EXPORT` (a fresh verified export on local NVMe),
`RESULTS` (the shared parent of eager and graph), `SCRATCH` (private local
scratch), `MODE` (eager or graph), and `TP` (1 or 2). Use the same
`export.json` bytes on both hosts. The table modes below are those of an NVMe
export. An RDMA export also needs its admitted read-only table root and
`PQX_RDMA_ROOT` in the IB profile. Never change the modes of an existing arm.

```bash
set -euo pipefail
test "$(git hash-object "$RUNNER")" = 22d10a0e4498f7044edc652ed4af52135376f39c
test "$(git hash-object "$(dirname "$RUNNER")/lib/podman-nvidia.sh")" = 2f3f487ab4f8cc6aecd3f436d7a806bafe4f62db
campaign=/mnt/shared/flux-jobs/dsv41-urtq1-campaign-20261225
kit=$campaign/live-dsv41-v11-b2-full-2l-run/stage4_qual
plugin=$kit/runs/tp2_200g_1m_v11-20261230T135135Z-7cKTxD/tree/src
wheel=$campaign/integration/pqx-v11-wheels/m3-k4-issue41/wheels-1e1fcfb/cuda-aarch64/dist/pqx_ext-0.4.1-cp314-cp314-linux_aarch64.whl
image=192.168.1.107:5000/prismaquant/vllm-cuda:nightly-fc695559-aarch64
digest=sha256:a6b4a510100b2bfbfabce652cafa56e5c6eeeb0f1849510a253cd942db27e44d
host=$(hostname -s)
rank=0
profile=gpu-eval
ib=()
if [[ $TP == 2 ]]; then
    profile=tp2-serve-ib
    case $host in
        sparklina) ip=10.100.96.2 ;;
        sparky) ip=10.100.96.1; rank=1 ;;
        *) exit 2 ;;
    esac
    ib=(--env MASTER_ADDR=10.100.96.2 --env MASTER_PORT=23297
        --env VLLM_HOST_IP="$ip" --env NCCL_SOCKET_IFNAME=enp1s0f0np0
        --env GLOO_SOCKET_IFNAME=enp1s0f0np0 --env NCCL_IB_HCA=rocep1s0f0
        --env NCCL_IB_GID_INDEX=3 --env 'NCCL_PROTO=^LL128')
fi
echo "2b001aeec9057aff8044c3f1ae5506f87d1777861f1fdd59e35a91dbc3612779  $wheel" | sha256sum -c -
(cd "$kit" && sha256sum -c - <<'PINS'
cbc678ddb890956166e41ef767906a769e6c538c76bb154a8c3d75e79c43ef3c  sitecustomize.py
987d5a0bfce6b6874835e6f4ea3e3c9849f24cf94cbdaedc1b56deeb45f7e5ef  fc70_hook.py
1675db611b1ea8d309333ea7d3d90067e6df489610a45c98203c1fe76e43a342  spark_2x_client.py
PINS
)
mkdir -p "$SCRATCH"/{home,tmp,triton,kit,ext/vllm_pqx-0.3.1.dist-info} "$RESULTS/$MODE"
cp "$kit"/{sitecustomize,fc70_hook,spark_2x_client}.py "$SCRATCH/kit/"
python3 -I -B -m zipfile -e "$wheel" "$SCRATCH/ext"
chmod a+rx "$SCRATCH"/ext/pqx_ext/*.so
meta=$SCRATCH/ext/vllm_pqx-0.3.1.dist-info
printf 'Metadata-Version: 2.1\nName: vllm-pqx\nVersion: 0.3.1\n' > "$meta/METADATA"
printf '[vllm.general_plugins]\npqx = vllm_pqx:register\n' > "$meta/entry_points.txt"
"$RUNNER" --profile "$profile" --runtime podman --image "$image" --digest "$digest" \
    --ro-mount "$PQ:/pq" --ro-mount "$plugin:/plugin" --ro-mount "$wheel:/ext.whl" \
    --ro-mount "$EXPORT:/export" --rw-mount "$SCRATCH:/scratch" --rw-mount "$RESULTS:/results" \
    --workdir /scratch --entrypoint python3 --env HOME=/scratch/home --env TMPDIR=/scratch/tmp \
    --env TRITON_CACHE_DIR=/scratch/triton --env PYTHONPATH=/scratch/kit:/scratch/ext:/plugin:/pq \
    --env PYTHONDONTWRITEBYTECODE=1 --env VLLM_NO_USAGE_STATS=1 --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 --env TORCH_NUM_THREADS=1 --env PQX_HOST_ID="$host" \
    --env DSV41_IMAGE_DIGEST="$digest" --env DSV41_WHEEL=/ext.whl "${ib[@]}" -- \
    -m prismaquant.spark_mem_profile trace --results "/results/$MODE" --rank "$rank" \
    --export /export/export.json -- python3 -m prismaquant.spark_mem_probe "$MODE"
PYTHONPATH="$PQ" python3 -B -m prismaquant.spark_mem_profile netdata \
    --results "$RESULTS/$MODE" --rank "$rank"
```

These commands serve a `PIN_V2` export. For a `PIN_MXL1` export, set `plugin` to the `src` directory of
vllm-pqx commit `5aea786cc265ea9735048cdf7e884c33b7247593`. Set `wheel` and its `sha256sum` line to the wheel of
`pqx_runtime.MXL1_WHEEL_SHA256`. Keep both nodes. Routed MXL1 runs in the eager node and in the graph node,
and an MXL1 arm stays an `experiment`.

The runner sets PCI bus order and confines the process to its assigned CPUs.
The host reads Netdata on loopback in the same allocation after the container
exits. The backend must remove its private scratch on exit and retain logs,
exit status, allocation, eventlog and job ID even on failure. The CPU
verification node runs the following command with the matching read-only export.

```bash
python -m prismaquant.pqx_stage4_qual --export-dir "$EXPORT" --results "$RESULTS"
```

Only publish its stdout after a zero exit. Each worker blocks at startup,
NCCL initialization, weight load, KV initialization, warmup, graph capture
(graph mode only), completed prefill and first decode. The monitor records
the worker process tree and the worker records synchronized CUDA bytes.
On TP2 the monitor also records the start and return of each distinct TP and EP
PyNCCL initialization. It checks the live group owners after initialization.
Shared owners need one pair of records. A run with `VLLM_DISABLE_PYNCCL=1`
must report disabled groups. An absent PyNCCL group gives no estimate of
torch NCCL bytes. The pinned vLLM builds the EP group for MoE even
when expert-parallel execution is off (`distributed/parallel_state.py:2450`).
`device_communicators/cuda_communicator.py:117` creates the communicator.
`pynccl.py:181–194` initializes it and synchronizes a one-element all-reduce.
The monitor uses Python function events for this call. Inspect the
reported drops in available RAM and free CUDA bytes for each group beside
the allocated and reserved deltas. These scopes overlap on Spark. Do not
add them or attribute the full system change to NCCL. The baseline retains
both RoPE tables. This probe changes no vLLM code or NCCL setting.

The memory batch must finish all declared prompts in the same scheduler step.
Each prompt produces one token. If an earlier prompt finished and its KV
could have been released, the run cannot prove the requested concurrency.
The verifier checks the worker events against the HTTP intervals, completion
counts and token usage. On every graph worker the count of completed
breakable graph replays must increase during an actual decode step in the
parity workload. Warmup calls cannot satisfy this gate.

From the end of warmup through that decode step, the worker reads the allocator counters
`allocation.all.allocated` and `segment.all.allocated` before and after each `CUDAGraph.replay`. They only
grow, so they show a temporary allocation that the live bytes after the step do not show. The sum of the
differences must be 0. The verifier refuses a missing counter and a replay without a measured graph.
This gate does not cover the eager breaks between the graphs of one replay, because these allocate by design.
vLLM fc6955592 allocates the decode logits there (`model_executor/layers/sparse_attn_indexer.py:732–734`),
and vllm-pqx the Engram rows (`row_tables.py:353`).

After the warmup of the eager run, each worker probes H16 with `spark_mem_profile.routed_parity`. It takes
the first routed layer of each codec set: URTQ1, MXL1 or both. `PqxMoEMethod.apply` of vllm-pqx runs the
complete routed operation of that layer: all codecs, and the sum of all slots. The routes take the 384
experts in turn. The probe compares calls of 192 and 193 rows with calls of one row. At 192 rows all values
must be equal. At 193 rows URTQ1 changes to H16, because 193 rows of 6 slots are more than 3 slots for each
expert (pqx-ext `urtq_moe_h16`). Then the relative L2 error must be above 0 and at most 0.005. MXL1 has no
H16 mode, so an all-MXL1 layer must keep its values at 193 rows. The `warmup` row of each rank holds the
record. An export with the MXL1 token needs a probed layer with MXL1.

The kit hook writes only the storage inventory. `spark_mem_probe` sets `DSV41_SKIP_H16=1`, because the H16
check of the hook calls one URTQ1 plan. An all-MXL1 layer has no such plan. The plan of a mixed layer takes
one slot for each row and holds no MXL1 expert.

The temporary hooks detach after the first decode. Profile runs incur this
cost and a 50 ms memory sampler. The sampler checks the free floor first.
It writes to local scratch. After the child exits, the monitor publishes
complete files on the results filesystem and links the trace receipt last.
Only `probe.json` coordinates the ranks. Normal serving installs neither
the hooks nor the sampler. Inspect the
top shared mappings by device, inode and offset. Never sum RSS to infer
physical use or join storage pointers across lifetimes. Unique model and KV
storage exclude the separately reported workspace and driver allocations.
The profiler counts each distinct layer or quantization-config workspace pool once.
The weight-load record lists both WKV projections separately. Their bytes
are already in the model count.

For an A/B, hold the export, prompt, worker image, transport, topology and
batch size constant. Use the 60-second windows after hook removal. Record the
per-rank minimum free bytes, the phase profiles, both Netdata charts, exact
token parity and the log probability differences. Compare tokens per joule
using the sum across boards and the conservative bucket convention. A smaller
process count alone proves no memory saving.

## Engram WKV admission

The source weights of layers 1 and 14 are F8_E4M3 [25600, 6144]. Each has an
F8_E8M0 [800, 192] scale with 32 by 32 blocks. The stock
`models/deepseek_v41/common/engram.py:1790` passes the model quantization
config to a column-parallel linear. In vllm-pqx 185e97b,
`dsv41.py:80` replaces the embedding and keeps this projection.
`dsv41_model.py:313` supplies PqxConfig. The pinned producer and
`native_dispatch.py:245` do not admit this grid. BF16 remains the served format.

The candidate reader in vllm-pqx#33 declares `dsv41_native_mx_v1` in
`spec_ext.py:54`, the `engram.wkv` role in `spec.py:691` and the native
route and planes in `runtime_contract.py:288` (`DSV41_NATIVE_CONTRACT`).
The producer must admit this token and the pinned reader must implement
both planes. Until then, each of the two WKV layers must occupy
`314572800 / TP` bytes on each rank. With both admissions it must occupy
`157440000 / TP` bytes.
Split output rows and the corresponding scale rows at the same block
boundary. Verify the load map, scale arithmetic, native dispatch, H16,
eager and PIECEWISE parity and zero resident delta before any promotion.
The topology test checks the reader contract separately from the producer
refusal. CPU job fBSpPoiyHWX compared the reconstructed source with all
314572800 released BF16 words. Both layers had zero mismatches. See
`/mnt/shared/flux-jobs/dsv41-zero-encode-20261230/vllm_mem_surgery/evidence-Crmhyqyy/{payload.sh,stdout,evidence.json}`.
Raw source bytes would be 314880000 B for both layers versus 629145600 B
widened. The difference is 314265600 B on TP1 or 157132800 B per TP2 rank.
The CPU result establishes exact weight reconstruction. Live kernel parity
and the change in available memory still need a Spark run.
