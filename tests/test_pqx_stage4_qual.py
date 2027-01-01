"""One CPU, 1 GiB. Synthetic reports for two distinct worker lifetimes on each host."""
from collections import Counter
import json
import shutil
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from prismaquant import pqx_runtime, pqx_stage4_qual as qual
from prismaquant.digests import bytes_sha256hex, file_sha256hex
from prismaquant.spark_mem_profile import HEADER, PHASES, PYNCCL, routed_parity


def write(path, obj):
    path.write_text(json.dumps(obj))


def edit(path, **change):
    write(path, json.loads(path.read_bytes()) | change)


def h16_case(*codecs, **change):
    """One probed layer. A layer without URTQ1 keeps its bits."""
    return dict(layer="+".join(codecs), codecs=codecs, total=193, matched=192 if "urtq1" in codecs else 193, fp32_small_m_bit_equal_pct=100,
                h16_rel_l2_error=.004 if "urtq1" in codecs else 0) | change


def arm(root, tp=2, sequences=1, *, extra_routes=None, runtime=None, mxl1_token=False, wheel_sha256=None,
        quarter_rates=True, use=None, h16=None):
    (root / "release").mkdir(parents=True)
    sums = b"f" * 64 + b"  config.json\n"
    (root / "release/SHA256SUMS").write_bytes(sums)
    release = bytes_sha256hex(sums)
    if tp == 2:
        weights, utilization = 90_000_000_000, 0.86
        ctx, blocks, kv, required = 1048576, 17317, 2024842176, 117794645952
        if sequences == 2:
            blocks, kv, required = 34633, 4049567424, 119819371200
    else:
        weights, utilization = 100_000_000_000, 0.9
        ctx, blocks, kv, required = 8192, 1061, 124060608, 115057998528
    cond = dict(context_tokens=ctx - 1, max_model_len=ctx, sequences=sequences, kv_cache_bytes=kv, embed_mode="nvme", admission_limit_bytes=108 << 30,
                free_floor_bytes=6 << 30, required_mem_available_bytes=[required] * tp)
    if tp == 2:
        cond["reserve_bytes"] = 19327352832
    env = dict(PQX_RELEASE_SHA256=release, PQX_EMBED_MODE="nvme", PQX_ENGRAM_MODE="nvme", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    args = ["--load-format", "pqx", "--language-model-only", "--enforce-eager", "--no-enable-prefix-caching",
            "--max-model-len", str(ctx), "--max-num-seqs", str(sequences), "--max-num-batched-tokens", "2048",
            "--kv-cache-memory-bytes", str(kv), "--gpu-memory-utilization", str(utilization)]
    if tp == 2:
        args += ["--tensor-parallel-size", "2"]
    exp = root / "export.json"
    runtime_pin = pqx_runtime.PIN_V2 if runtime is None else runtime
    must_understand = ["urtq1", "moe_tp_fp32_partial" if tp == 2 else "moe_reference_boundaries"]
    if quarter_rates:
        must_understand.insert(1, "urtq1_quarter_rates_v1")
    if mxl1_token:
        must_understand.append("dsv41_mxl1_v1")
    arm_use = ("experiment" if mxl1_token else "release") if use is None else use
    write(exp, dict(schema="prismaquant.pqx_export.v2", runtime=runtime_pin, topology=f"tp{tp}", use=arm_use,
                    tables={"embed.weight": "local_nvme", "layers.1.engram.embed.weight": "local_nvme"},
                    must_understand=must_understand,
                    conditions=cond, delta_bytes=[0] * (tp + 1), resident_by_rank=[weights] * tp, serve=dict(env=env, args=args)))
    pins = qual.PINS | (dict(wheel_sha256=wheel_sha256) if wheel_sha256 is not None else {})
    live = pins | dict(release_sha256=release, tp=tp, max_model_len=ctx, sequences=sequences, expert_parallel=False, admission_limit_bytes=108 << 30,
                       prefix_caching=False, max_num_batched_tokens=2048, num_blocks=blocks, kv_cache_bytes=kv,
                       free_floor_bytes=6 << 30, embed_mode="nvme", engram_mode="nvme", gpu_memory_utilization=utilization,
                       allocator="expandable_segments:True")
    routes = dict(urtq1=dict(native=1, plain=0, fallback=0)) | (extra_routes or {})
    resident = weights + 537716544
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
                cuda = dict(model_bytes=model, kv_bytes=cache, unique_bytes=model + cache, allocated=model + cache, reserved=model + cache, workspace_bytes=0)
                row = trace | dict(phase=phase, pid=pid, start=101 + i, end=101.5 + i, available=22 << 30, swap_free=700 << 10, cuda=cuda, processes=[process])
                if phase == "nccl_init":
                    row["pynccl"] = dict(disabled=False, owners=dict(tp="tp", ep="ep")) if tp == 2 else None
                if phase == "nccl_init" and tp == 2:
                    for j, event in enumerate(PYNCCL):
                        rows.append(json.dumps(row | dict(phase=event, start=101.6+j/10, end=101.65+j/10, group=event[:2]+":0",
                                  world_size=2, nccl_version=23000, available=(22 << 30)-j*50, cuda=cuda | dict(free=[900, 530, 500, 200][j]))))
                if phase == "weight_load":
                    row.update(runtime=runtime_pin, routes=routes, activations=[["bf16", "bf16", 1]])
                    row["engram_wkv_bytes"] = {f"layers.{k}.engram.wkv": 314572800 // tp for k in (1, 14)}
                if phase == "kv_init":
                    row["live"] = live | dict(eager=eager)
                if phase == "warmup" and eager:
                    row["h16"] = h16 or [h16_case("urtq1"), *([h16_case("mxl1", "urtq1"), h16_case("mxl1")] if mxl1_token else [])]
                if phase == "graph_capture":
                    row["graph"] = dict(cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True, cudagraph_capture_sizes=[1, 2, 4, 8])
                if phase == "prefill":
                    row.update(memory_prompt_tokens=ctx - 1, requests=sequences)
                    if rank == 0:
                        write(folder / "memory_proof.json", trace | dict(pid=pid, end=row["end"], memory_prompt_tokens=ctx - 1, requests=sequences))
                if phase == "decode":
                    row.update(t_start=107.75, t_end=107.95)
                    if not eager:
                        row.update(replays_before=19, replays_after=20, graphs_before=57, graphs_after=60,
                                   unmeasured_replays=0,
                                   replay_allocations={"allocation.all.allocated": 0, "segment.all.allocated": 0})
                rows.append(json.dumps(row))
            profile, memory = folder / f"profile_rank{rank}.jsonl", folder / f"memory_rank{rank}.csv"
            profile.write_text("\n".join(rows) + "\n")
            memory.write_text(",".join(HEADER) + "\n" + "".join(
                f"{i},{125000000 if i == 100 else 21000000},1,2,{i},4,{800-i}\n" for i in range(100, 221)))
            write(folder / f"trace_rank{rank}.json", trace | dict(exit_code=0, profile_sha256=file_sha256hex(profile), memory_sha256=file_sha256hex(memory)))
            def chart(name, units, label, value):
                return dict(chart=name, labels=["time", label], units=units, update_every=10, data=[[s, value] for s in range(90, 231, 10)])
            write(folder / f"netdata_rank{rank}.json", identity | dict(memory=chart("system.ram", "MiB", "free", 8000),
                  power=chart("nvidia_smi.gpu0_power_draw", "W", "power_draw", 100 + rank * 20)))
            if eager:
                tensor = dict(pid=pid, process_lifetime=lifetime, device="cuda:0", storage_ptr=4096, storage_bytes=resident)
                write(folder / f"inspect_rank{rank}.json", dict(host_id=host, rank=rank, urtq1_routes=routes["urtq1"], routes_all=routes,
                      accounting_scope="vllm_resident_tensors_cuda_unique_v1", cross_process_pointer_join=False, unexplained_storage_bytes=0,
                      resident_bytes=resident, resident_tensors=[tensor, tensor], engram_resident_bytes=0))
        windows = dict(prefill=dict(t_start=110, t_end=160, requests=2, prompt_tokens=4096, completion_tokens=2, tokens=4096),
                       decode=dict(t_start=165, t_end=215, requests=4, prompt_tokens=256, completion_tokens=1024, tokens=1024))
        write(folder / "probe.json", dict(mode=mode, export_sha256=file_sha256hex(exp), job_id=identity["job_id"],
              memory=dict(t_start=106.6, t_end=107.6, requests=sequences, prompt_tokens=sequences*(ctx-1), completion_tokens=sequences),
              parity=dict(t_start=107.7, t_end=109.5, requests=4, prompt_tokens=421, completion_tokens=64),
              tokens=[7]*64, logprobs=[0. if eager else -.01]*64, windows=windows))
    return root


@pytest.mark.parametrize("tp", [1, 2])
def test_qualify_requires_shared_backing_once_and_aggregates_board_energy(tmp_path, tp):
    result = qual.qualify(arm(tmp_path, tp), tmp_path)
    assert result["status"] == "PASS"
    assert result["runs"]["eager"]["ranks"][-1]["min_mem_available_bytes"] == 21504000000
    assert result["runs"]["graph"]["ranks"][0]["peak_uma_used_bytes"] == 106496122880
    graph = result["runs"]["graph"]["ranks"][-1]
    assert (graph["replay_delta"], graph["graphs_before"], graph["graphs_after"], graph["graph_replay_delta"]) == (1, 57, 60, 3)
    assert graph["unmeasured_replays"] == 0
    assert graph["replay_allocations"] == {"allocation.all.allocated": 0, "segment.all.allocated": 0}
    assert result["runs"]["graph"]["power"]["decode"]["tok_per_joule"] == 1024 / (5000 if tp == 1 else 11000)
    assert result["runs"]["graph"]["parity"] == dict(tokens=64, max_logprob_abs_diff=.01)
    if tp == 2:
        comms = result["runs"]["graph"]["ranks"][1]["pynccl"]
        assert (comms["tp"]["cuda_free_drop"], comms["ep"]["cuda_free_drop"]) == (370, 300)


def test_plain_bf16_and_native_urtq1_qualify_on_each_rank(tmp_path):
    root = arm(tmp_path, extra_routes=dict(bf16=dict(native=0, plain=3, fallback=0)))
    report = qual.qualify(root, root)
    assert report["status"] == "PASS"
    for mode in ("eager", "graph"):
        for rank in report["runs"][mode]["ranks"]:
            assert rank["routes"]["bf16"] == dict(native=0, plain=3, fallback=0)
            assert rank["routes"]["urtq1"] == dict(native=1, plain=0, fallback=0)


@pytest.mark.parametrize("name", ["urtq1", "mxfp4", "mxfp8", "mxfp8_32x32", "mxl1", "fp8_e4m3_channel"])
def test_quantized_plain_route_fails_even_with_a_valid_bf16_peer(tmp_path, name):
    routes = {"bf16": dict(native=0, plain=3, fallback=0), name: dict(native=1, plain=1, fallback=0)}
    with pytest.raises(ValueError, match="non-native routes"):
        qual.qualify(arm(tmp_path, extra_routes=routes), tmp_path)


@pytest.mark.parametrize("native,fallback", [(1, 0), (0, 1)])
def test_bf16_accepts_only_plain_routes(tmp_path, native, fallback):
    with pytest.raises(ValueError, match="invalid BF16 routes"):
        qual.qualify(arm(tmp_path, extra_routes={"bf16": dict(native=native, plain=3, fallback=fallback)}), tmp_path)


@pytest.mark.parametrize("name", ["bf16", "mxl1"])
def test_reported_codec_must_have_a_route(tmp_path, name):
    with pytest.raises(ValueError, match="count must be an integer"):
        qual.qualify(arm(tmp_path, extra_routes={name: dict(native=0, plain=0, fallback=0)}), tmp_path)


@pytest.mark.parametrize("path", ["eager/memory_rank0.csv", "graph/memory_rank1.csv", "eager/memory_proof.json",
                                  "graph/memory_proof.json", "graph/netdata_rank1.json", "eager/profile_rank1.jsonl"])
def test_missing_evidence_never_qualifies(tmp_path, path):
    root = arm(tmp_path)
    (root / path).unlink()
    with pytest.raises(FileNotFoundError):
        qual.qualify(root, root)


@pytest.mark.parametrize("fault,error", [
    ("empty", "missing memory CSV header"), ("header", "incomplete memory trace"), ("short", "incomplete memory trace"),
    ("gap", "memory trace gap"), ("floor", "free floor breached"), ("garbage", "malformed memory sample"),
    ("wrong_hash", "trace receipt differs"), ("peak", "peak UMA exceeds rank budget"), ("startup", "insufficient startup memory"),
])
def test_incomplete_memory_trace(tmp_path, fault, error):
    root = arm(tmp_path)
    path = root / "graph/memory_rank1.csv"
    lines = path.read_text().splitlines()
    if fault in ("empty", "header", "short"):
        lines = lines[:["empty", "header", "short"].index(fault)]
    elif fault == "startup":
        lines[1] = lines[1].replace("125000000", "110000000")
    elif fault in ("gap", "garbage"):
        lines[20] = lines[19] if fault == "gap" else "?"
    else:
        lines[20] = lines[20].replace("21000000", dict(floor="10", peak="8000000", wrong_hash="22000000")[fault])
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    if fault != "wrong_hash":
        edit(root / "graph/trace_rank1.json", memory_sha256=file_sha256hex(path))
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)


@pytest.mark.parametrize("key,value", [("kv_cache_bytes", 2229041152), ("free_floor_bytes", 1 << 30), ("embed_mode", "rdma"),
                                       ("num_blocks", 17316), ("tp", True), ("max_model_len", 128000), ("wheel_sha256", "e"*64),
                                       ("gpu_memory_utilization", 0.9), ("admission_limit_bytes", 109 << 30)])
def test_reject_live_drift_even_with_matching_trace_pin(tmp_path, key, value):
    root = arm(tmp_path)
    reprofile(root / "eager", 1, lambda rows: next(row for row in rows if row["phase"] == "kv_init")["live"].update({key: value}))
    with pytest.raises(ValueError, match="live serve contract"):
        qual.qualify(root, root)


@pytest.mark.parametrize("path,change,error", [
    ("eager/memory_proof.json", dict(memory_prompt_tokens=128000), "declared context"),
    ("graph/memory_proof.json", dict(memory_prompt_tokens=True), "integer"),
    ("eager/memory_proof.json", dict(job_id="other"), "proof identity"),
    ("graph/probe.json", dict(logprobs=[-1.] * 64), "logprob difference"),
    ("graph/probe.json", dict(tokens=[8] * 64), "graph tokens"),
    ("export.json", dict(runtime=pqx_runtime.PIN_V2 | dict(commit="a"*40)), "runtime pin differs"),
    ("export.json", dict(must_understand=["urtq1", "moe_tp_fp32_partial", "urtq1_quarter_rates_v1", "dsv41_native_mx_v1"]), "unsupported PQX 1.1 must_understand"),
    ("graph/netdata_rank1.json", dict(host_id="sparky"), "Netdata identity"),
    ("eager/inspect_rank1.json", dict(resident_bytes=100537716543), "resident bytes"),
])
def test_refuse_invalid_evidence(tmp_path, path, change, error):
    root = arm(tmp_path)
    edit(root / path, **change)
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)


def reprofile(folder, rank, change):
    path = folder / f"profile_rank{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    edit(folder / f"trace_rank{rank}.json", profile_sha256=file_sha256hex(path))


@pytest.mark.parametrize("phase,change,error", [
    ("decode", dict(replays_after=19), "no graph replay during real decode"),
    ("decode", dict(replays_before=21), "no graph replay during real decode"),
    ("decode", dict(graphs_before=18), "measured graphs before must be an integer"),
    ("decode", dict(graphs_before=None), "measured graphs before must be an integer"),
    ("decode", dict(graphs_after=57), "measured graphs after must be an integer"),
    ("decode", dict(replays_before=2, replays_after=3, graphs_before=4, graphs_after=4), "measured graphs after must be an integer"),
    ("decode", dict(graphs_after=None), "measured graphs after must be an integer"),
    ("decode", dict(unmeasured_replays=1), "unmeasured graph replays differs"),
    ("decode", dict(unmeasured_replays=None), "unmeasured graph replays differs"),
    ("decode", dict(replay_allocations={"allocation.all.allocated": 1, "segment.all.allocated": 0}), "allocations in graph replays differs"),
    ("decode", dict(replay_allocations={"allocation.all.allocated": 0, "segment.all.allocated": 1}), "allocations in graph replays differs"),
    ("decode", dict(replay_allocations={"allocation.all.allocated": 0}), "allocations in graph replays differs"),
    ("decode", dict(replay_allocations={"segment.all.allocated": 0}), "allocations in graph replays differs"),
    ("decode", dict(replay_allocations=None), "allocations in graph replays differs"),
    ("decode", dict(t_start=106.5), "worker outside request interval"),
    ("weight_load", dict(runtime={"commit": "different"}), "runtime identity differs"),
    ("weight_load", dict(routes={"urtq1": dict(native=99, fallback=1, plain=0)}), "non-native routes"),
    ("weight_load", dict(routes={"urtq1": dict(native=99, fallback=0, plain=1)}), "non-native routes"),
    ("weight_load", dict(engram_wkv_bytes={"layers.1.engram.wkv": 78720000, "layers.14.engram.wkv": 157286400}), "Engram WKV census"),
    ("prefill", dict(requests=2), "concurrent requests"),
    ("prefill", dict(available=8 << 30), "phase peak UMA exceeds rank budget"),
    ("prefill", dict(available=(6 << 30) - 1), "phase crossed free floor"),
])
def test_refuse_invalid_worker_even_after_repin(tmp_path, phase, change, error):
    root = arm(tmp_path)
    reprofile(root / "graph", 1, lambda rows: next(row for row in rows if row["phase"] == phase).update(change))
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)


URTQ1, MIXED, MXL1 = ("urtq1",) * 384, ("urtq1", "mxl1") * 192, ("mxl1",) * 384


class Routed:
    """``PqxMoEMethod.apply`` on the CPU with the sizes of DSV4.1: one term for each slot, added in the order of the global IDs.
    Above three slots for each expert, URTQ1 rounds its terms to FP16. MXL1 has one mode. Each row stands alone."""
    global_num_experts, topk, hidden_size = 384, 6, 16

    def __init__(self, codecs, mxl1_batch_fault):
        self.codecs, self.fault, self.calls, self.experts = codecs, mxl1_batch_fault, [], Counter()
        self.scale = torch.randn((384, 16), generator=torch.Generator().manual_seed(3))
        self.urtq1 = torch.tensor([c == "urtq1" for c in codecs])

    def apply(self, layer, x, topk_weights, topk_ids):
        assert x.dtype == torch.bfloat16 and topk_ids.shape == topk_weights.shape == (len(x), 6) and layer.quant_method is self
        self.calls.append(len(x))
        self.experts.update(topk_ids.flatten().tolist())
        ids, order = topk_ids.sort(dim=1)
        h16, total = len(x) > 8 and ids.numel() > 3 * 384, 0
        for e, w in zip(ids.T, topk_weights.gather(1, order).T):
            y, urtq1 = x.float() * self.scale[e], self.urtq1[e, None]
            y = torch.where(urtq1 & h16, y.half().float(), y)
            total = total + w[:, None] * torch.where(~urtq1 & self.fault & (len(x) > 1), y * 1.001, y)
        return total


def routed_model(monkeypatch, kinds, fault=False):
    """A plan of one codec is not the layer, so a probe that calls the URTQ1 operation fails."""
    model = torch.nn.ModuleList()
    for codecs in kinds:
        model.append(torch.nn.Module())
        model[-1].slab, model[-1].quant_method = torch.nn.Parameter(torch.empty(0)), Routed(codecs, fault)
    ops = NS(urtq1_route_census=lambda layer: Counter(layer.quant_method.codecs),
             pqx_urtq1_moe_fwd=lambda *args: pytest.fail("the probe called one plan of the layer"))
    monkeypatch.setitem(sys.modules, "vllm_pqx", NS(ops=ops))
    monkeypatch.setitem(sys.modules, "vllm_pqx.moe", NS(PqxMoEMethod=Routed))
    return model


def qualify_h16(root, cases, mxl1):
    arm(root, tp=1, runtime=pqx_runtime.PIN_MXL1, mxl1_token=mxl1, wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256, h16=cases,
        extra_routes=dict(mxl1=dict(native=12, plain=0, fallback=0)) if mxl1 else None)
    return qual.qualify(root, root)["runs"]["eager"]["ranks"][0]["h16"]


@pytest.mark.parametrize("kinds,probed", [
    ([URTQ1], {"0": ("urtq1",)}), ([MIXED], {"0": ("mxl1", "urtq1")}), ([MXL1], {"0": ("mxl1",)}),
    ([URTQ1, URTQ1, MXL1, MIXED, MXL1], {"0": ("urtq1",), "2": ("mxl1",), "3": ("mxl1", "urtq1")}),
])
def test_h16_probe_runs_the_whole_operation_of_each_kind_of_routed_layer(tmp_path, monkeypatch, kinds, probed):
    model = routed_model(monkeypatch, kinds)
    cases = routed_parity(model)
    assert {case["layer"]: case["codecs"] for case in cases} == probed
    for name, layer in model.named_children():
        assert layer.quant_method.calls == ([1] * 193 + [192, 193] if name in probed else [])
        assert len(layer.quant_method.experts) == (384 if name in probed else 0)
    for case in cases:
        assert (case["matched"], case["fp32_small_m_bit_equal_pct"]) == (193, 100)
        assert 1e-5 < case["h16_rel_l2_error"] < 1e-3 if "urtq1" in case["codecs"] else case["h16_rel_l2_error"] == 0
    assert qualify_h16(tmp_path, cases, any("mxl1" in kind for kind in kinds)) == json.loads(json.dumps(cases))


@pytest.mark.parametrize("kind", [MIXED, MXL1])
def test_h16_probe_sees_a_fault_outside_the_urtq1_plan(tmp_path, monkeypatch, kind):
    case, = cases = routed_parity(routed_model(monkeypatch, [kind], fault=True))
    assert case["fp32_small_m_bit_equal_pct"] < 1
    with pytest.raises(ValueError, match="H16 parity of 0"):
        qualify_h16(tmp_path, cases, True)


@pytest.mark.parametrize("cases,mxl1,error", [
    ([h16_case("urtq1")], True, "does not cover the routed codecs"), ([h16_case("mxl1")], False, "does not cover the routed codecs"),
    ([h16_case("urtq1"), h16_case()], False, "does not cover the routed codecs"),
    ([h16_case("urtq1", "mxfp4_e8m0")], False, "does not cover the routed codecs"),
    ([h16_case("urtq1", h16_rel_l2_error=.00501)], False, "H16 parity of urtq1"),
    ([h16_case("urtq1", h16_rel_l2_error=0)], False, "H16 parity of urtq1"),  # The batch stayed in FP32.
    ([h16_case("urtq1", matched=191)], False, "H16 parity of urtq1"), ([h16_case("urtq1", matched=194)], False, "H16 parity of urtq1"),
    ([h16_case("urtq1", total=192)], False, "H16 parity of urtq1"),
    ([h16_case("urtq1"), h16_case("mxl1", "urtq1", fp32_small_m_bit_equal_pct=99.99)], True, r"H16 parity of mxl1\+urtq1"),
    ([h16_case("mxl1", h16_rel_l2_error=1e-7)], True, "H16 parity of mxl1"),  # MXL1 has no H16 mode.
])
def test_h16_evidence_must_cover_and_match_each_routed_codec(tmp_path, cases, mxl1, error):
    with pytest.raises(ValueError, match=error):
        qualify_h16(tmp_path, cases, mxl1)


@pytest.mark.parametrize("rank", [0, 1])
def test_each_rank_needs_its_h16_probe(tmp_path, rank):
    root = arm(tmp_path)
    reprofile(root / "eager", rank, lambda rows: next(row for row in rows if row["phase"] == "warmup").pop("h16"))
    with pytest.raises(ValueError, match="does not cover the routed codecs"):
        qual.qualify(root, root)


@pytest.mark.parametrize("change,error", [
    (dict(required_mem_available_bytes=[117794645952, 117794645951]), "rank budget differs"),
    (dict(admission_limit_bytes=111352195007), "rank exceeds admission_limit_bytes"),
    (dict(admission_limit_bytes=None), "admission_limit_bytes"),
])
def test_refuse_invalid_budget_before_reading_live_receipts(tmp_path, change, error):
    root = arm(tmp_path)
    export = root / "export.json"
    condition = json.loads(export.read_bytes())["conditions"]
    edit(export, conditions=condition | change)
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)


@pytest.mark.parametrize("phase,change,error", [
    ("decode", dict(tokens=1025), "window tokens differs"), ("decode", dict(requests=5), "observed workload differs"),
    ("decode", dict(completion_tokens=1025, tokens=1025), "observed workload differs"), ("decode", dict(t_end=221), "power window outside run"),
    ("prefill", dict(t_start=109.0), "power window overlaps parity"),
])
def test_refuse_impossible_power_window(tmp_path, phase, change, error):
    root = arm(tmp_path)
    path = root / "graph/probe.json"
    probe = json.loads(path.read_bytes())
    probe["windows"][phase].update(change)
    write(path, probe)
    with pytest.raises(ValueError, match=error):
        qual.qualify(root, root)


def test_both_ranks_and_http_must_see_the_full_memory_batch(tmp_path):
    root = arm(tmp_path, sequences=2)
    result = qual.qualify(root, root)
    assert result["runs"]["graph"]["memory"]["prompt_tokens"] == 2097150
    assert [r["requests"] for r in result["runs"]["graph"]["ranks"]] == [2, 2]
    path = root / "graph/probe.json"
    probe = json.loads(path.read_bytes())
    probe["memory"].update(requests=1, prompt_tokens=1048575, completion_tokens=1)
    write(path, probe)
    with pytest.raises(ValueError, match="observed workload"):
        qual.qualify(root, root)


@pytest.mark.parametrize("shared", [True, False])
def test_observed_communicators_require_exact_warmup_pairs(tmp_path, shared):
    root = arm(tmp_path)

    def collapse(rows):
        groups = dict(disabled=not shared, owners={"tp": "tp", "ep": "tp"} if shared else {"tp": None, "ep": None})
        next(r for r in rows if r["phase"] == "nccl_init")["pynccl"] = groups
        rows[:] = [r for r in rows if r["phase"] not in (PYNCCL[2:] if shared else PYNCCL)]

    for mode in ("eager", "graph"):
        for rank in (0, 1):
            reprofile(root / mode, rank, collapse)
    result = qual.qualify(root, root)
    rank = result["runs"]["graph"]["ranks"][1]
    assert rank["pynccl_groups"]["disabled"] is not shared
    assert list(rank["pynccl"]) == (["tp"] if shared else [])
    if shared:
        reprofile(root / "graph", 1, lambda rows: rows.pop(2))
        with pytest.raises(ValueError, match="profile phases"):
            qual.qualify(root, root)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("quarter_rates", [True, False])
@pytest.mark.parametrize("mxl1", [True, False])
def test_pin_mxl1_qualifies_eager_and_graph_runs(tmp_path, mxl1, quarter_rates, tp):
    root = arm(tmp_path, tp=tp, runtime=pqx_runtime.PIN_MXL1, mxl1_token=mxl1, quarter_rates=quarter_rates,
               wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256, extra_routes=dict(mxl1=dict(native=12, plain=0, fallback=0)) if mxl1 else None)
    report = qual.qualify(root, root)
    assert (report["status"], report["use"]) == ("PASS", "experiment" if mxl1 else "release")
    assert (report["runtime"], report["serve"]["wheel_sha256"]) == (pqx_runtime.PIN_MXL1, pqx_runtime.MXL1_WHEEL_SHA256)
    assert list(report["runs"]) == ["eager", "graph"]
    graph = report["runs"]["graph"]
    assert all(r["replay_delta"] == 1 and ("mxl1" in r["routes"]) == mxl1 for r in graph["ranks"])
    assert graph["parity"] == dict(tokens=64, max_logprob_abs_diff=.01)
    assert graph["power"]["decode"]["tok_per_joule"] == 1024 / (5000 if tp == 1 else 11000)
    assert not {"parity", "power"} & report["runs"]["eager"].keys()
    shutil.rmtree(root / "graph")
    with pytest.raises(FileNotFoundError):
        qual.qualify(root, root)


def test_mxl1_token_requires_pin_mxl1_experiment_use_bidirectional_routes_and_wheel(tmp_path):
    bad_rt = arm(tmp_path / "bad_rt", tp=1, runtime=pqx_runtime.PIN_V2, mxl1_token=True,
                 extra_routes=dict(mxl1=dict(native=4, plain=0, fallback=0)))
    with pytest.raises(ValueError, match="MXL1 must_understand requires PIN_MXL1"):
        qual.qualify(bad_rt, bad_rt)

    bad_use = arm(tmp_path / "bad_use", tp=1, runtime=pqx_runtime.PIN_MXL1, mxl1_token=True, use="release",
                  wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256, extra_routes=dict(mxl1=dict(native=4, plain=0, fallback=0)))
    with pytest.raises(ValueError, match="routed MXL1 arm use"):
        qual.qualify(bad_use, bad_use)

    no_routes = arm(tmp_path / "no_routes", tp=1, runtime=pqx_runtime.PIN_MXL1, mxl1_token=True,
                    wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256)
    with pytest.raises(ValueError, match="MXL1 route census differs"):
        qual.qualify(no_routes, no_routes)

    undeclared = arm(tmp_path / "undeclared", tp=1, runtime=pqx_runtime.PIN_MXL1, mxl1_token=False,
                     wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256, extra_routes=dict(mxl1=dict(native=4, plain=0, fallback=0)))
    with pytest.raises(ValueError, match="MXL1 route census differs"):
        qual.qualify(undeclared, undeclared)

    old_wheel = arm(tmp_path / "old_wheel", tp=1, runtime=pqx_runtime.PIN_MXL1, mxl1_token=True,
                    wheel_sha256=qual.PINS["wheel_sha256"], extra_routes=dict(mxl1=dict(native=4, plain=0, fallback=0)))
    with pytest.raises(ValueError, match="live serve contract"):
        qual.qualify(old_wheel, old_wheel)
