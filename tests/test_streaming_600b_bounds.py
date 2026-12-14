"""CPU checks for Stage 1 memory limits. One native thread and less than 512 MiB of tensor data."""
import json
from statistics import mean
from threading import Event
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
import torch

from prismaquant import kl_fisher, memory_management as memory, streaming_model as stream
from prismaquant.digests import file_sha256hex
from prismaquant.pact_campaign_fisher import OutputFisher
from prismaquant.pact_campaign_gold import score_window
from prismaquant.pact_campaign_probe import _admit_stage1_window, campaign_capture_guard, capture_routes
from prismaquant.pact_campaign_workspace import Stage1Space

GIB = 1 << 30


def guard_at(tmp_path, monkeypatch, *, available, cpu, unified=None):
    for name, value in {"memory.max": str(cpu + 2 * GIB), "memory.current": "0",
                        "memory.stat": "anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n",
                        "membership": "0::/\n"}.items():
        (tmp_path / name).write_text(value)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(memory, "_host_memory_info", lambda: (available, 512 * GIB))

    class Guard(memory.CaptureMemoryGuard):
        def __init__(self, device, **kw):
            super().__init__(device, cgroup_root=tmp_path, membership=tmp_path / "membership", **kw)

    monkeypatch.setattr(memory, "CaptureMemoryGuard", Guard)
    props = SimpleNamespace(total_memory=128 * GIB, is_integrated=unified)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 1.)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: None)
    return campaign_capture_guard("cpu" if unified is None else "cuda:0")


@pytest.mark.parametrize("unified,available,reserved,cpu,expected", [
    (True, 128 * GIB, 0, 32 * GIB, 80),
    (True, 128 * GIB - 1, 0, 32 * GIB, 73),
    (False, 128 * GIB, 32 * GIB, 32 * GIB, 80),
    (False, 128 * GIB, 32 * GIB + 1, 32 * GIB, 73),
    (False, 121 * GIB - 1, 0, 32 * GIB, "physical"),
    (False, 128 * GIB, 39 * GIB + 1, 32 * GIB, "device"),
    (True, 128 * GIB, 0, 32 * GIB - 1, "CPU"),
])
def test_split_limits_include_head_and_largest_decodes(tmp_path, monkeypatch, unified, available, reserved, cpu, expected):
    guard = guard_at(tmp_path, monkeypatch, available=available, cpu=cpu, unified=unified)
    assert guard.device_bytes == (110 if unified else 112) * GIB
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    demand = stream._ResidentSourceDemand(
        {"head": GIB, "0": 7 * GIB, "1": 3 * GIB, "2": 8 * GIB}, 32 * GIB, 64 * GIB, {},
        {"head": 4 * GIB, "0": 32 * GIB, "1": 10 * GIB, "2": 30 * GIB},
        {"head": 7 * GIB, "0": 60 * GIB, "1": 20 * GIB, "2": 64 * GIB})

    def admit():
        return demand.admit_payload(guard.check, guard.device, 3, "payload", guard.reservation_probe)

    if isinstance(expected, str):
        with pytest.raises(RuntimeError, match=f"single-layer.*capture {expected} memory refusal"):
            admit()
        assert guard.last["future_device_allocation_bytes"] == 73 * GIB
    else:
        window = admit()
        assert guard.last["future_device_allocation_bytes"] == expected * GIB
        assert tuple(window) == ((expected - 1) * GIB, 32 * GIB)
    assert guard.last["future_allocation_bytes"] == 32 * GIB


@pytest.mark.parametrize("recompute,fixed", [(2 * GIB, []), (0, [Stage1Space(renders=GIB, decode=GIB)])])
def test_stage1_work_can_remove_the_second_window(tmp_path, monkeypatch, recompute, fixed):
    guard = guard_at(tmp_path, monkeypatch, available=128 * GIB, cpu=32 * GIB, unified=True)
    window = stream._LayerWindow([8 * GIB, 7 * GIB], 32 * GIB, 64 * GIB)
    assert _admit_stage1_window(guard, window, recompute, fixed) == (72 * GIB, 32 * GIB)
    assert not window.prefetch and guard.last["future_device_allocation_bytes"] == 74 * GIB


def test_stage1_fixed_window_keeps_both_charges(tmp_path, monkeypatch):
    guard = guard_at(tmp_path, monkeypatch, available=27 * GIB, cpu=4 * GIB, unified=False)
    window = (2 * GIB, 3 * GIB)
    work = Stage1Space(renders=GIB, host=GIB, decode=4 * GIB)
    assert _admit_stage1_window(guard, window, GIB, [work]) == window
    assert guard.last["future_device_allocation_bytes"] == 7 * GIB
    assert guard.last["future_allocation_bytes"] == 4 * GIB
    with pytest.raises(RuntimeError, match="capture physical memory refusal"):
        _admit_stage1_window(guard, window, 6 * GIB + 1, [])


@pytest.mark.parametrize("layers,capacity", [(2, 169), (1, 148), (0, 147)])
def test_streamed_walk_uses_only_the_admitted_window(tmp_path, monkeypatch, capsys, layers, capacity):
    from safetensors.torch import save_file
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM
    from prismaquant.model_runtime import genuine_weight_initialization

    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(6272)
        teacher = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_hidden_layers=2)).bfloat16()
    teacher.config.architectures = ["Qwen3ForCausalLM"]
    teacher.config.to_json_file(tmp_path / "config.json")
    weights = teacher.state_dict()
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(weights, "model.safetensors")}))
    guard = guard_at(tmp_path, monkeypatch, available=512 * GIB, cpu=capacity * GIB)
    # Use DeepSeek FP8 layer charges with a 1 GiB head. Keep the actual CPU read and install.
    demand, worker = stream._resident_source_demand, stream.StreamingContext._prefetch_worker
    def sized(*args, **kwargs):
        return demand(*args, **kwargs)._replace(
            final_bytes={"head": GIB, "0": 21 * GIB, "1": 21 * GIB},
            window_device_bytes={"head": 7 * GIB, "0": 126 * GIB, "1": 126 * GIB},
            window_cpu_bytes={"head": 4 * GIB, "0": 63 * GIB, "1": 63 * GIB})
    started, resume = Event(), Event()
    def read(context, layer):
        if layer == 1:
            started.set()
            assert resume.wait(30)
        return worker(context, layer)
    monkeypatch.setattr(stream, "_resident_source_demand", sized)
    monkeypatch.setattr(stream.StreamingContext, "_prefetch_worker", read)
    walk = stream.streamed_source_model(str(tmp_path), device="cpu", dtype=torch.bfloat16,
        offload_folder=str(tmp_path / "offload"), resource_check=guard.check, resource_probe=guard.reservation_probe)
    if not layers:
        monkeypatch.setattr(stream, "_materialize", lambda *a, **kw: pytest.fail("read the head before admission"))
        with pytest.raises(RuntimeError, match="single.layer"):
            with walk:
                pytest.fail("admitted an oversized layer")
        assert guard.last["future_allocation_bytes"] == 148 * GIB
        return
    with walk as (model, install, release, attest, window, inflight):
        assert tuple(window) == ((168 if layers == 2 else 147) * GIB, 63 * GIB)
        install(0, 1)
        try:
            if layers == 2:
                assert started.wait(30)
                assert inflight() == (147 * GIB, 63 * GIB)
            else:
                assert inflight() == (0, 0)
        finally:
            resume.set()
        release(0)
        install(1)
        assert torch.equal(model.model.layers[1].mlp.up_proj.weight, weights["model.layers.1.mlp.up_proj.weight"])
        release(1)
        assert attest()["status"] == "completed"
    assert started.is_set() == (layers == 2)
    assert f"admitted_layers={layers}" in capsys.readouterr().out


def test_route_capture_omits_the_vocabulary_plane_and_restores_the_head():
    class Experts(torch.nn.Module):
        def forward(self, x, ids, weights):
            return x

    class Model(torch.nn.Module):
        def forward(self, input_ids, use_cache):
            x = input_ids.reshape(-1, 1)
            return self.lm_head(self.experts(x, x % 3, x.float() / 32))

    class Head(torch.nn.Module):
        def forward(self, x):
            pytest.fail("route capture projected the vocabulary")

    model = Model()
    model.experts = Experts()
    model.lm_head = Head()
    ids = torch.arange(27).view(9, 3)
    traces = capture_routes(model, {4: model.experts}, {"fit": ids}, batch=8)
    assert torch.equal(traces["fit.layers.4.topk_ids"], ids.unsqueeze(-1) % 3)
    assert torch.equal(traces["fit.layers.4.topk_weights"], ids.unsqueeze(-1).float() / 32)
    assert "forward" not in vars(model.lm_head)


@pytest.mark.parametrize("vocab", [129280, 248320])
def test_fisher_bounds_each_draw_and_preserves_the_cpu_rng(monkeypatch, vocab):
    logits = torch.randn((2, 34, vocab), generator=torch.Generator().manual_seed(6272), dtype=torch.bfloat16)
    expected = logits.flatten(0, 1).float().softmax(-1)
    rng = torch.Generator().manual_seed(1)
    labels = torch.multinomial(expected, 1, generator=rng)
    expected.scatter_add_(1, labels, torch.full_like(labels, -1., dtype=torch.float32))
    transfers, cpu = [], torch.Tensor.cpu
    def transfer(p, *args, **kwargs):
        transfers.append(p.nbytes)
        return cpu(p, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "cpu", transfer)
    sizes, draw = [], torch.multinomial
    def sample(p, *args, **kwargs):
        sizes.append(p.nbytes)
        return draw(p, *args, **kwargs)
    monkeypatch.setattr(torch, "multinomial", sample)
    fisher = OutputFisher()
    result = fisher.cotangent(logits)
    assert torch.equal(result, expected.view_as(logits)) and fisher.tokens == 68
    assert torch.equal(fisher.generator.get_state(), rng.get_state())
    assert transfers == sizes and sum(sizes) == expected.nbytes and max(sizes) <= 32 << 20


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gold_releases_each_chunk_and_preserves_fp64_receipts(tmp_path, monkeypatch, rank, dtype):
    tokens = list(range(18))
    rows = torch.randn(18, 129280, generator=torch.Generator().manual_seed(6272), dtype=dtype)
    source, destination = tmp_path / "gold.npy", tmp_path / "reference.npy"
    expected = rows[:-1].double().log_softmax(-1)
    np.save(destination, expected.numpy())
    live, calls = [], []
    kl = kl_fisher.forward_kl_per_token
    def measure(student, teacher):
        live.extend((ref(student), ref(teacher)))
        return kl(student, teacher)
    monkeypatch.setattr(kl_fisher, "forward_kl_per_token", measure)
    def score(batch):
        assert all(t() is None for t in live)
        logits = rows[batch.flatten()]
        calls.append(len(logits))
        live.append(ref(logits))
        return logits, {"size": len(batch)}
    def run(teacher):
        calls.clear()
        probe = SimpleNamespace(rank=rank, hidden=torch.arange(18)[:, None], score_logits=score)
        result = score_window(probe, tokens, source, teacher)
        assert calls == [16, 1, 1] and probe.hidden is None
        return result
    gold = run(None)
    if rank:
        assert not source.exists()
        return
    saved = np.load(source, allow_pickle=False)
    assert saved.nbytes * (2 if dtype == torch.float32 else 4) == expected.nbytes
    assert torch.equal(torch.from_numpy(saved).view(dtype), rows[:-1])
    assert gold["nll"] == mean((-expected[range(17), tokens[1:]]).tolist())
    rows.mul_(0.75)
    student = rows[:-1].double().log_softmax(-1)
    legacy = run(dict(path=destination, sha256=file_sha256hex(destination)))
    pin = dict(path=source, **gold["window"])
    assert pin["sha256"] == file_sha256hex(source)
    arm = run(pin)
    assert arm["kl"].hex() == legacy["kl"].hex()
    assert arm["kl"] == mean((expected.exp() * (expected - student)).sum(-1).tolist())
    assert arm["nll"] == mean((-student[range(17), tokens[1:]]).tolist())
    with source.open("r+b") as file:
        file.seek(-1, 2)
        byte = file.read(1)[0]
        file.seek(-1, 2)
        file.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError, match="teacher window digest"):
        run(pin)


@pytest.mark.parametrize("packed", [False, True])
def test_streamed_source_packs_bounded_fp8_expert_reads(tmp_path, monkeypatch, packed):
    """One CPU, 8 routed experts. Check scaled BF16 slices and the complete source witness."""
    from safetensors.torch import save_file
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    from prismaquant.tessera_calibration_cache import CaptureSourceAuthentication
    from prismaquant.dev_mode import CERTIFIED_VALUE, DEV_MODE_ENV
    from prismaquant.model_runtime import genuine_weight_initialization

    width = 32 if packed else 16
    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(6353)
        config = DeepseekV3Config(vocab_size=32, hidden_size=width, num_hidden_layers=2, intermediate_size=32,
            moe_intermediate_size=width, n_routed_experts=8, num_experts_per_tok=2, n_group=1, topk_group=1,
            first_k_dense_replace=1, num_mtp_layers=0, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=8, kv_lora_rank=8,
            qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, attn_implementation="eager", experts_implementation="eager")
        model = DeepseekV3ForCausalLM(config).eval().bfloat16()
    config.architectures = ["DeepseekV3ForCausalLM"]
    settings = config.to_dict() | dict(model_type="kimi_k2", quantization_config=dict(quant_method="fp8", weight_block_size=[16, 16]))
    if packed:
        settings["quantization_config"].update(expert_dtype="fp4", weight_block_size=[32, 32])
    (tmp_path / "config.json").write_text(json.dumps(settings))
    root = "model.layers.1.mlp.experts."
    weights = {n: w for n, w in model.state_dict().items() if not n.startswith(root)}
    for i in range(8):
        for j, role in enumerate(("gate", "up", "down")):
            name = f"{root}{i}.{role}_proj.weight"
            if packed:
                weights[name] = torch.full((32, 16), 0x22, dtype=torch.int8)
                weights[name.removesuffix(".weight") + ".scale"] = torch.full(
                    (32, 1), 127 + i + j, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            else:
                weights[name] = torch.full((16, 16), i + 1.).to(torch.float8_e4m3fn)
                weights[name + "_scale_inv"] = torch.tensor([[2. ** j]])
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")}))
    budget = (256 if packed else 64) << 10
    guard = guard_at(tmp_path, monkeypatch, available=16 * GIB + (64 << 20), cpu=budget)
    reads, read = [], stream._read_layer_to_device
    def record(prefix, shards, *args, **kw):
        values = read(prefix, shards, *args, **kw)
        experts = {name[len(root):].split(".")[0] for name in values if name.startswith(root)}
        if experts:
            reads.append(experts)
        return values
    monkeypatch.setattr(stream, "_read_layer_to_device", record)
    index = "model.safetensors.index.json"
    producer = dict(files={"model.safetensors": file_sha256hex(tmp_path / "model.safetensors")},
                    config_sha256=file_sha256hex(tmp_path / "config.json"), auxiliary_sha256={index: file_sha256hex(tmp_path / index)})
    monkeypatch.setenv(DEV_MODE_ENV, CERTIFIED_VALUE)
    with (CaptureSourceAuthentication.recording(tmp_path, producer, closed_roster=True) as owner,
          stream.streamed_source_model(str(tmp_path), device="cpu", dtype=torch.bfloat16, source_authentication=owner,
            offload_folder=str(tmp_path / "work"), resource_check=guard.check,
            resource_probe=guard.reservation_probe) as (teacher, install, release, attest, window, _)):
        assert tuple(window)[0] < budget
        install(0)
        release(0)
        install(1)
        stack = teacher.model.layers[1].mlp.experts
        assert list(map(len, reads)) == [4, 4] and set.union(*reads) == set(map(str, range(8)))
        for i in range(8):
            gate, up = stack.gate_up_proj[i].chunk(2)
            value = 2 ** i if packed else i + 1
            assert gate.eq(value).all() and up.eq(2 * value).all() and stack.down_proj[i].eq(4 * value).all()
        release(1)
        assert stack.down_proj.is_meta and attest()["status"] == "completed"
