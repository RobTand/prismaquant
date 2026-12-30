"""One CPU, 1 GiB. Synthetic reports for two distinct worker lifetimes on each host."""
import json

import pytest

from prismaquant import pqx_runtime, pqx_stage4_qual as qual
from prismaquant.digests import bytes_sha256hex, file_sha256hex
from prismaquant.spark_mem_profile import HEADER, PHASES, PYNCCL


def write(path, obj):
    path.write_text(json.dumps(obj))


def edit(path, **change):
    write(path, json.loads(path.read_bytes()) | change)


def arm(root, tp=2):
    (root / "release").mkdir()
    sums = b"f" * 64 + b"  config.json\n"
    (root / "release/SHA256SUMS").write_bytes(sums)
    release = bytes_sha256hex(sums)
    if tp == 2:
        ctx, blocks, kv, required = 1048576, 17317, 2024842176, 127794645952
    else:
        ctx, blocks, kv, required = 8192, 1061, 124060608, 115057998528
    cond = dict(context_tokens=ctx - 1, max_model_len=ctx, sequences=1, kv_cache_bytes=kv, embed_mode="nvme",
                free_floor_bytes=6 << 30, required_mem_available_bytes=[required] * tp)
    if tp == 2:
        cond["reserve_bytes"] = 19327352832
    env = dict(PQX_RELEASE_SHA256=release, PQX_EMBED_MODE="nvme", PQX_ENGRAM_MODE="nvme", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    args = ["--load-format", "pqx", "--language-model-only", "--enforce-eager", "--no-enable-prefix-caching",
            "--max-model-len", str(ctx), "--max-num-seqs", "1", "--max-num-batched-tokens", "2048",
            "--kv-cache-memory-bytes", str(kv), "--gpu-memory-utilization", "0.9"]
    if tp == 2:
        args += ["--tensor-parallel-size", "2"]
    exp = root / "export.json"
    write(exp, dict(schema="prismaquant.pqx_export.v2", runtime=pqx_runtime.PIN_V2, topology=f"tp{tp}", use="release",
                    tables={"embed.weight": "local_nvme", "layers.1.engram.embed.weight": "local_nvme"},
                    conditions=cond, delta_bytes=[0] * (tp + 1), resident_by_rank=[100000000000] * tp, serve=dict(env=env, args=args)))
    live = qual.PINS | dict(release_sha256=release, tp=tp, max_model_len=ctx, sequences=1, expert_parallel=False,
                            prefix_caching=False, max_num_batched_tokens=2048, num_blocks=blocks, kv_cache_bytes=kv,
                            free_floor_bytes=6 << 30, embed_mode="nvme", engram_mode="nvme", gpu_memory_utilization=0.9,
                            allocator="expandable_segments:True")
    routes = dict(urtq1=dict(native=1, plain=0, fallback=0))
    resident = 100537716544
    for mode in ("eager", "graph"):
        folder = root / mode
        folder.mkdir()
        eager = mode == "eager"
        for rank in range(tp):
            host, pid = ("sparky", "sparklina")[rank], 99 + rank
            identity = dict(rank=rank, host_id=host, job_id="f123" if eager else "f456")
            lifetime = f"boot{rank}:{123 if eager else 345}"
            trace = identity | dict(export_sha256=file_sha256hex(exp), release_sha256=release)
            process = dict(pid=pid, process_lifetime=lifetime, RssAnon=123, RssShmem=7, smaps_rollup={"Pss": 111})
            rows = []
            for i, phase in enumerate(PHASES):
                if eager and phase == "graph_capture":
                    continue
                model, cache = resident if i >= 2 else 0, kv if i >= 3 else 0
                cuda = dict(model_bytes=model, kv_bytes=cache, unique_bytes=model + cache, allocated=model + cache, reserved=model + cache)
                row = trace | dict(phase=phase, pid=pid, start=101 + i, end=101.5 + i, available=9 << 30, cuda=cuda, processes=[process])
                if phase == "nccl_init" and tp == 2:
                    for j, event in enumerate(PYNCCL):
                        rows.append(json.dumps(row | dict(phase=event, start=101.6+j/10, end=101.65+j/10, group=event[:2]+":0",
                                  world_size=2, nccl_version=23000, available=(9 << 30)-j*50, cuda=cuda | dict(free=[900, 530, 500, 200][j]))))
                if phase == "weight_load":
                    row.update(runtime=pqx_runtime.PIN_V2, routes=routes, activations=[["bf16", "bf16", 1]])
                    row["engram_wkv_bytes"] = {f"layers.{k}.engram.wkv": 314572800 // tp for k in (1, 14)}
                if phase == "kv_init":
                    row["live"] = live | dict(eager=eager)
                if phase == "graph_capture":
                    row["graph"] = dict(cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True, cudagraph_capture_sizes=[1, 2, 4, 8])
                if phase == "prefill":
                    row["memory_prompt_tokens"] = ctx - 1
                    if rank == 0:
                        write(folder / "memory_proof.json", trace | dict(pid=pid, end=row["end"], memory_prompt_tokens=ctx - 1))
                rows.append(json.dumps(row))
            profile, memory = folder / f"profile_rank{rank}.jsonl", folder / f"memory_rank{rank}.csv"
            profile.write_text("\n".join(rows) + "\n")
            memory.write_text(",".join(HEADER) + "\n" + "".join(
                f"{i},{125000000 if i == 100 else 8000000},1,2,{i},4,{800-i}\n" for i in range(100, 221)))
            write(folder / f"trace_rank{rank}.json", trace | dict(exit_code=0, profile_sha256=file_sha256hex(profile), memory_sha256=file_sha256hex(memory)))
            def chart(name, units, label, value):
                return dict(chart=name, labels=["time", label], units=units, update_every=10, data=[[s, value] for s in range(90, 231, 10)])
            write(folder / f"netdata_rank{rank}.json", identity | dict(memory=chart("system.ram", "MiB", "free", 8000),
                  power=chart("nvidia_smi.gpu0_power_draw", "W", "power_draw", 100 + rank * 20)))
            if eager:
                tensor = dict(pid=pid, process_lifetime=lifetime, device="cuda:0", storage_ptr=4096, storage_bytes=resident)
                write(folder / f"inspect_rank{rank}.json", dict(host_id=host, rank=rank, urtq1_routes=routes["urtq1"], routes_all=routes,
                      accounting_scope="vllm_resident_tensors_cuda_unique_v1", cross_process_pointer_join=False, unexplained_storage_bytes=0,
                      resident_bytes=resident, resident_tensors=[tensor, tensor], engram_resident_bytes=0,
                      h16=dict(total=193, matched=192, fp32_small_m_bit_equal_pct=100, h16_rel_l2_error=.004)))
            else:
                write(folder / f"graph_replays_rank{rank}.json", dict(rank=rank, pid=pid, replays=10, first_replay_ts=109, last_replay_ts=214))
        windows = dict(prefill=dict(t_start=110, t_end=160, tokens=11000), decode=dict(t_start=165, t_end=215, tokens=1100))
        write(folder / "probe.json", dict(mode=mode, export_sha256=file_sha256hex(exp), job_id=identity["job_id"],
              tokens=[7]*64, logprobs=[0. if eager else -.01]*64, windows=windows))
    return root


@pytest.mark.parametrize("tp", [1, 2])
def test_qualify_requires_shared_backing_once_and_aggregates_board_energy(tmp_path, tp):
    result = qual.qualify(arm(tmp_path, tp), tmp_path)
    assert result["status"] == "PASS"
    assert result["runs"]["eager"]["ranks"][-1]["min_mem_available_bytes"] == 8192000000
    assert result["runs"]["graph"]["ranks"][0]["peak_uma_used_bytes"] == 119808122880
    assert result["runs"]["graph"]["power"]["decode"]["tok_per_joule"] == (.22 if tp == 1 else .1)
    assert result["runs"]["graph"]["parity"] == dict(tokens=64, max_logprob_abs_diff=.01)
    if tp == 2:
        comms = result["runs"]["graph"]["ranks"][1]["pynccl"]
        assert (comms["tp"]["cuda_free_drop"], comms["ep"]["cuda_free_drop"]) == (370, 300)


@pytest.mark.parametrize("path", ["eager/memory_rank0.csv", "graph/memory_rank1.csv", "eager/memory_proof.json",
                                  "graph/memory_proof.json", "graph/netdata_rank1.json", "eager/profile_rank1.jsonl"])
def test_missing_evidence_never_qualifies(tmp_path, path):
    root = arm(tmp_path)
    (root / path).unlink()
    with pytest.raises(FileNotFoundError):
        qual.qualify(root, root)


@pytest.mark.parametrize("fault", ["empty", "header", "short", "gap", "floor", "garbage", "wrong_hash"])
def test_incomplete_memory_trace(tmp_path, fault):
    root = arm(tmp_path)
    path = root / "graph/memory_rank1.csv"
    lines = path.read_text().splitlines()
    if fault in ("empty", "header", "short"):
        lines = lines[:["empty", "header", "short"].index(fault)]
    else:
        lines[20] = dict(gap=lines[19], floor="120,10,2,3,4,5,6", garbage="?", wrong_hash="120,9000000,2,3,4,5,6")[fault]
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="memory|floor|trace"):
        qual.qualify(root, root)


@pytest.mark.parametrize("key,value", [("kv_cache_bytes", 2229041152), ("free_floor_bytes", 1 << 30), ("embed_mode", "rdma"),
                                       ("num_blocks", 17316), ("tp", True), ("max_model_len", 128000), ("wheel_sha256", "e"*64)])
def test_reject_live_drift_even_with_matching_trace_pin(tmp_path, key, value):
    root = arm(tmp_path)
    path = root / "eager/profile_rank1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in rows if row["phase"] == "kv_init")["live"][key] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    edit(root / "eager/trace_rank1.json", profile_sha256=file_sha256hex(path))
    with pytest.raises(ValueError, match="live serve contract"):
        qual.qualify(root, root)


@pytest.mark.parametrize("path,change,error", [
    ("eager/memory_proof.json", dict(memory_prompt_tokens=128000), "declared context"),
    ("graph/memory_proof.json", dict(memory_prompt_tokens=True), "integer"),
    ("eager/memory_proof.json", dict(job_id="other"), "proof identity"),
    ("graph/probe.json", dict(logprobs=[-1.] * 64), "logprob difference"),
    ("graph/probe.json", dict(tokens=[8] * 64), "graph tokens"),
    ("graph/graph_replays_rank0.json", dict(replays=0), "integer"),
    ("eager/inspect_rank0.json", dict(h16=dict(matched=1, total=1)), "H16"),
    ("graph/netdata_rank1.json", dict(host_id="sparky"), "Netdata identity"),
    ("eager/inspect_rank1.json", dict(resident_bytes=100537716543), "resident bytes"),
])
def test_refuse_invalid_evidence(tmp_path, path, change, error):
    root = arm(tmp_path)
    edit(root / path, **change)
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)
