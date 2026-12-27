"""Empirical packed-expert unit-KL cost (the AURA-MoE hybrid's expert leg).

Pins: unit KL measured per serving unit and split across members by
n_params; FP8 stays in the menu (measured, not banned); BF16 rows are
passthrough-zero; weights restored after measurement; hybrid merge refuses
double-costed names; backfill only adds missing rows.
"""
from __future__ import annotations

import hashlib
import struct
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from prismaquant import cost_stage_checkpoint as journal
from prismaquant import expert_empirical_cost as ec
from prismaquant import expert_empirical_cost as expert
from prismaquant.digests import bytes_sha256hex, canonical_json_sha256
from prismaquant.expert_empirical_cost import (
    backfill_missing_from_base,
    measure_expert_unit_costs,
    merge_cost_payloads,
)


@pytest.fixture(autouse=True)
def _restore_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        yield


class _TinyRouter(nn.Module):
    top_k = 1

    def __init__(self, num_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, 16))

    def forward(self, hidden_states):
        logits = F.linear(hidden_states, self.weight)
        scores, indices = torch.softmax(logits.float(), dim=-1).topk(1, dim=-1)
        scores = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return logits, scores.to(hidden_states.dtype), indices


class _TinyPackedExperts(nn.Module):
    act_fn = staticmethod(F.silu)

    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 32, 16))
        self.down_proj = nn.Parameter(torch.randn(num_experts, 16, 16))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert in hit.flatten():
            pos, tok = torch.where(mask[expert])
            gate, up = F.linear(hidden_states[tok], self.gate_up_proj[expert]).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            cur = cur * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, cur.to(final.dtype))
        return final


class TinyCausal(nn.Module):
    """Tiny routed model with the packed expert names used by the KL harness."""

    def __init__(self, vocab: int = 32, hidden: int = 16, *, num_experts: int = 2):
        super().__init__()
        self.inner = nn.Module()
        self.inner.embed = nn.Embedding(vocab, hidden)
        self.inner.mlp = nn.Module()
        self.inner.mlp.gate = _TinyRouter(2)
        self.inner.mlp.experts = _TinyPackedExperts(2)
        self.head = nn.Linear(hidden, vocab, bias=False)
        self.vocab = vocab
        if num_experts != 2:
            self.inner.mlp.gate = _TinyRouter(num_experts)
            self.inner.mlp.experts = _TinyPackedExperts(num_experts)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.inner.embed(input_ids).reshape(-1, self.inner.embed.embedding_dim)
        _, weights, indices = self.inner.mlp.gate(h)
        h = self.inner.mlp.experts(h, indices, weights)
        logits = self.head(h).reshape(input_ids.shape[0], -1, self.vocab)
        return types.SimpleNamespace(logits=logits)


EXPERT_NAMES = {
    "inner.mlp.experts.gate_up_proj",
    "inner.mlp.experts.down_proj",
}


def test_expert_resume_refuses_a_missing_checkpoint_directory_before_output(tmp_path):
    from prismaquant.expert_empirical_cost import main
    with pytest.raises(SystemExit) as refusal:
        main(["--model", str(tmp_path), "--output", str(tmp_path), "--resume"])
    assert refusal.value.code == "--resume requires --checkpoint-dir"
    assert list(tmp_path.iterdir()) == []


def test_measure_unit_costs_on_tiny_packed_moe():
    torch.random.default_generator.manual_seed(7)
    model = TinyCausal().eval()
    calib = torch.randint(0, 32, (2, 24))
    before = {
        n: getattr(model.inner.mlp.experts, a).detach().clone()
        for n, a in (("gate_up", "gate_up_proj"), ("down", "down_proj"))
    }

    stats, costs, unit_kls = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "FP8_DYNAMIC", "BF16"],
        expert_chunk=1, progress=False)

    assert set(stats) == EXPERT_NAMES
    assert set(costs) == EXPERT_NAMES
    (unit,) = unit_kls.values()
    assert unit["NVFP4"] > 0.0
    assert unit["FP8_E4M3"] >= 0.0
    # FP8 error should be well below NVFP4 on the same unit.
    assert unit["FP8_E4M3"] < unit["NVFP4"]
    for name in EXPERT_NAMES:
        row = costs[name]
        assert set(row) == {"NVFP4", "FP8_E4M3", "BF16"}
        assert row["BF16"]["predicted_dloss"] == 0.0
        assert row["NVFP4"]["cost_source"] == "empirical_unit_kl"
        assert stats[name]["h_trace"] == 0.0
    # Member shares re-assemble exactly one unit KL per format.
    for fmt in ("NVFP4", "FP8_E4M3"):
        total = sum(costs[n][fmt]["predicted_dloss"] for n in EXPERT_NAMES)
        assert total == pytest.approx(unit[fmt], rel=1e-6)
    # In-place quantize/restore left the model untouched.
    assert torch.equal(
        model.inner.mlp.experts.gate_up_proj.detach(), before["gate_up"])
    assert torch.equal(
        model.inner.mlp.experts.down_proj.detach(), before["down"])


class _Dsv4PerExpert(nn.Module):
    def __init__(self, hidden: int = 16, intermediate: int = 32):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class _Dsv4PerExpertMlp(nn.Module):
    def __init__(self, hidden: int = 16, num_experts: int = 2):
        super().__init__()
        self.experts = nn.ModuleList(
            [_Dsv4PerExpert(hidden) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        route_flat = routes.reshape(-1).remainder(len(self.experts))
        out = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            selected = route_flat == expert_id
            if bool(selected.any()):
                out[selected] = expert(flat[selected])
        return out.reshape_as(x)


class _Dsv4PerExpertLayer(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.mlp = _Dsv4PerExpertMlp(hidden)

    def forward(self, x: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x, routes)


class _Dsv4PerExpertCausal(nn.Module):
    """Functional DSv4-shaped tree with per-expert ``nn.Linear`` rows."""

    def __init__(self, vocab: int = 32, hidden: int = 16):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_Dsv4PerExpertLayer(hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden, input_ids)
        return types.SimpleNamespace(logits=self.lm_head(hidden))


def test_measure_unit_costs_on_dsv4_unpacked_expert_linears():
    from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile

    torch.random.default_generator.manual_seed(19)
    model = _Dsv4PerExpertCausal().eval()
    calib = torch.randint(0, 32, (2, 12))
    expert_names = {
        f"model.layers.0.mlp.experts.{expert_id}.{projection}"
        for expert_id in range(2)
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    before = {
        name: module.weight.detach().clone()
        for name, module in model.named_modules()
        if name in expert_names
    }

    stats, costs, unit_kls = measure_expert_unit_costs(
        model,
        DeepseekV4Profile(),
        calib,
        ["NVFP4", "BF16"],
        progress=False,
    )

    assert set(stats) == expert_names
    assert set(costs) == expert_names
    assert set(unit_kls) == {"model.layers.0.mlp.experts"}
    unit = unit_kls["model.layers.0.mlp.experts"]
    assert unit["NVFP4"] > 0.0
    assert sum(
        costs[name]["NVFP4"]["predicted_dloss"] for name in expert_names
    ) == pytest.approx(unit["NVFP4"], rel=1e-6)
    for name in expert_names:
        assert stats[name]["_unpacked_expert_unit"] == (
            "model.layers.0.mlp.experts"
        )
        assert "num_experts" not in stats[name]
        assert stats[name]["in_features"] == before[name].shape[1]
        assert stats[name]["out_features"] == before[name].shape[0]
    for name, module in model.named_modules():
        if name in expert_names:
            assert torch.equal(module.weight.detach(), before[name])


def test_dsv4_unpacked_expert_cost_refuses_a_retired_codebook_rung():
    # A stale menu naming a retired codebook rung (archived 2026-09-25,
    # #1304) refuses before any unit is measured.
    from prismaquant import format_registry as fr
    from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile

    torch.random.default_generator.manual_seed(23)
    model = _Dsv4PerExpertCausal().eval()
    calib = torch.randint(0, 32, (1, 8))

    with pytest.raises(fr.RetiredFormatError, match="retired_codebook_lane_2026-09-02"):
        measure_expert_unit_costs(
            model,
            DeepseekV4Profile(),
            calib,
            ["FP8_CB_K28"],
            progress=False,
            col_weights={},
        )


def test_merge_refuses_double_costed_names():
    base = {"stats": {"a": {}}, "costs": {"a": {"NVFP4": {}}}}
    with pytest.raises(RuntimeError, match="collision"):
        merge_cost_payloads(
            base, {"a": {}}, {"a": {"NVFP4": {}}}, formats=["NVFP4", "BF16"])


def test_merge_and_backfill():
    base = {
        "stats": {"lin": {"h_trace": 1.0}},
        "costs": {"lin": {"NVFP4": {"predicted_dloss": 0.5}}},
    }
    merged = merge_cost_payloads(
        base,
        {"experts.down_proj": {"h_trace": 0.0}},
        {"experts.down_proj": {"NVFP4": {"predicted_dloss": 0.1}}},
        formats=["NVFP4", "FP8_DYNAMIC", "BF16"],
    )
    assert set(merged["costs"]) == {"lin", "experts.down_proj"}
    assert merged["formats"] == ["NVFP4", "FP8_E4M3", "BF16"]

    base_cost = {
        "stats": {"mtp.fc": {"h_trace": 2.0}},
        "costs": {
            "mtp.fc": {"NVFP4": {"predicted_dloss": 9.0}},
            "lin": {"NVFP4": {"predicted_dloss": 777.0}},  # must NOT override
        },
    }
    added = backfill_missing_from_base(merged, base_cost)
    assert added == ["mtp.fc"]
    assert merged["costs"]["lin"]["NVFP4"]["predicted_dloss"] == 0.5
    assert merged["costs"]["mtp.fc"]["NVFP4"]["predicted_dloss"] == 9.0
    assert merged["stats"]["mtp.fc"]["h_trace"] == 2.0


# --------------------------------------------------------------------------
# Audit 2026-07-02 §3.5: NV formats derive one per-TENSOR global scale from
# the slice they are given, so chunk-batched expert quantization shared one
# global across the chunk and made the measured unit KL depend on the
# --expert-chunk knob. Export ships per-expert globals; the measurement must
# quantize per expert slice.
# --------------------------------------------------------------------------
def _spread_expert_model(num_experts: int = 16):
    """TinyCausal with ``num_experts`` experts and a 4x per-expert magnitude
    spread (a chunk-shared NVFP4 global visibly distorts the small ones)."""
    model = TinyCausal(num_experts=num_experts).eval()
    experts = model.inner.mlp.experts
    scales = experts.gate_up_proj.new_tensor(
        [1.0 + 3.0 * e / (num_experts - 1) for e in range(num_experts)]
    ).reshape(-1, 1, 1)
    with torch.no_grad():
        experts.gate_up_proj.mul_(scales)
        experts.down_proj.mul_(scales)
    return model


def test_nvfp4_unit_kl_is_expert_chunk_invariant():
    from prismaquant import format_registry as fr
    from prismaquant.expert_empirical_cost import (
        _baseline_logprobs,
        _unit_kl,
    )

    torch.random.default_generator.manual_seed(3)
    model = _spread_expert_model(16)
    mod = model.inner.mlp.experts
    pnames = ["gate_up_proj", "down_proj"]

    # Premise: on this tensor the chunk-shared global genuinely differs from
    # per-expert globals (otherwise the test could not discriminate).
    spec = fr.get_format("NVFP4")
    w = mod.gate_up_proj.detach().float()
    per_expert = torch.stack(
        [spec.quantize_dequantize(w[e].clone()) for e in range(16)])
    shared = spec.quantize_dequantize(w.clone())
    assert not torch.equal(per_expert, shared)

    calib = torch.randint(0, 32, (2, 24))
    baseline = _baseline_logprobs(model, calib)
    kls = {
        chunk: _unit_kl(model, calib, baseline, mod, pnames, "NVFP4",
                        expert_chunk=chunk)
        for chunk in (1, 4, 16)
    }
    # Per-expert quantization: the chunk knob cannot change the measurement.
    assert kls[4] == kls[1]
    assert kls[16] == kls[1]
    assert kls[1] > 0.0


def test_fp8_weight_qdq_is_chunk_invariant_on_packed_tensors():
    """FP8_E4M3 weight qdq reshapes to (-1, in) with an independent scale per
    output row, so chunk-batching experts is exact — the verified basis for
    keeping the batched path for non-NV formats in ``_unit_kl``."""
    from prismaquant import format_registry as fr
    from prismaquant.expert_empirical_cost import (
        _baseline_logprobs,
        _unit_kl,
    )

    torch.random.default_generator.manual_seed(4)
    spec = fr.get_format("FP8_E4M3")
    w = torch.randn(16, 8, 16)
    w *= torch.linspace(1.0, 4.0, 16).view(-1, 1, 1)
    full = spec.quantize_dequantize(w.clone())
    per = torch.stack(
        [spec.quantize_dequantize(w[e].clone()) for e in range(16)])
    assert torch.equal(full, per)

    model = _spread_expert_model(16)
    mod = model.inner.mlp.experts
    calib = torch.randint(0, 32, (2, 24))
    baseline = _baseline_logprobs(model, calib)
    kls = {
        chunk: _unit_kl(model, calib, baseline, mod,
                        ["gate_up_proj", "down_proj"], "FP8_E4M3",
                        expert_chunk=chunk)
        for chunk in (4, 16)
    }
    assert kls[4] == kls[16]


# --------------------------------------------------------------------------- #
# Expert sampling + ladder generalization (encode-speed workstream 2026-07-19)
# --------------------------------------------------------------------------- #
def _wide_moe(num_experts: int = 8, seed: int = 11) -> "TinyCausal":
    torch.random.default_generator.manual_seed(seed)
    return TinyCausal(num_experts=num_experts).eval()


def test_expert_sampling_restores_and_annotates():
    model = _wide_moe()
    calib = torch.randint(0, 32, (2, 24))
    before = {
        n: getattr(model.inner.mlp.experts, a).detach().clone()
        for n, a in (("gate_up", "gate_up_proj"), ("down", "down_proj"))
    }
    stats, costs, unit_kls = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "FP8_DYNAMIC", "BF16"],
        expert_chunk=1, progress=False, expert_sample=3)
    (unit,) = unit_kls.values()
    samp = unit["_sampling"]
    assert samp["num_experts"] == 8 and samp["sampled"] == 3
    assert samp["scale"] == pytest.approx(8.0 / 3.0, rel=1e-3)
    assert unit["NVFP4"] > 0.0
    # Restoration exact even under slice-wise clone/restore.
    assert torch.equal(
        model.inner.mlp.experts.gate_up_proj.detach(), before["gate_up"])
    assert torch.equal(
        model.inner.mlp.experts.down_proj.detach(), before["down"])
    # Member shares still re-assemble the (scaled) unit KL.
    total = sum(costs[n]["NVFP4"]["predicted_dloss"] for n in EXPERT_NAMES)
    assert total == pytest.approx(unit["NVFP4"], rel=1e-6)


def test_expert_sampling_estimates_full_unit_kl():
    """Four sampled experts stay within a broad band of the eight-expert result."""
    model = _wide_moe(seed=13)
    calib = torch.randint(0, 32, (2, 24))
    _, _, full = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "BF16"], expert_chunk=1,
        progress=False)
    _, _, samp = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "BF16"], expert_chunk=1,
        progress=False, expert_sample=4)
    (kf,) = full.values()
    (ks,) = samp.values()
    assert 0.2 * kf["NVFP4"] < ks["NVFP4"] < 5.0 * kf["NVFP4"]


def test_max_units_and_filter():
    model = _wide_moe()
    calib = torch.randint(0, 32, (2, 24))
    _, _, unit_kls = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "BF16"], expert_chunk=1,
        progress=False, unit_filter="no-such-unit")
    assert unit_kls == {}
    _, _, unit_kls = measure_expert_unit_costs(
        model, None, calib, ["NVFP4", "BF16"], expert_chunk=1,
        progress=False, max_units=1)
    assert len(unit_kls) == 1


# --- moved from test_expert_calibration_digest_owner_1301.py --------------------------
# Calibration identities retain exact acquired bytes and native refusals.
#
# These tests call the existing checkpoint and CLI consumers. Model/GPU loading
# and empirical measurement are isolated; the CLI's provenance writer is real.
# Explicit packed-byte oracles distinguish both legacy tensor extraction rules.

def _input(case):
    base = torch.arange(12, dtype=torch.int64).reshape(3, 4)
    if case == "contiguous":
        return base, struct.pack("<12q", *range(12))
    if case == "transpose":
        return base.T, struct.pack("<12q", 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11)
    if case == "slice":
        return base[:, ::2], struct.pack("<6q", 0, 2, 4, 6, 8, 10)
    if case == "int32":
        return base.to(torch.int32), struct.pack("<12i", *range(12))
    if case == "empty":
        return base[:0], b""
    raise AssertionError(case)


def _identity(monkeypatch, calib):
    from prismaquant import production_weight_cache as pwc
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

    monkeypatch.setattr(ec, "_git_commit", lambda: "test-commit")
    monkeypatch.setattr(pwc, "_production_cache_source_sha256", lambda: "a" * 64)
    source = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    model = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, **source,
             "content_sha256": canonical_json_sha256(source, where="test source")}
    return ec._expert_checkpoint_identity(
        runner=SimpleNamespace(dtype=torch.bfloat16), profile=None, calib_ids=calib,
        formats=["BF16"], col_weights={}, unit_identities=[], model_identity=model,
        expert_chunk=1, expert_sample=0, max_units=0, unit_filter=None, identity_extra=None,
    )


def _cli(monkeypatch, tmp_path, calib):
    from transformers import AutoTokenizer
    from prismaquant import build_rtn_cache, calibration_data, gpu_guard, layer_streaming

    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *args: None)
    monkeypatch.setattr(build_rtn_cache, "stage_multimodal", lambda path: (path, None))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(layer_streaming, "fill_packed_experts_from_source", lambda *a, **k: 0)
    monkeypatch.setattr(calibration_data, "load_wikitext_calibration_windowed", lambda *a, **k: calib)
    from prismaquant import cost_streaming
    runner = SimpleNamespace(model=torch.nn.Linear(1, 1), shutdown=lambda: None)
    monkeypatch.setattr(cost_streaming, "build_streamed_causal_lm", lambda *a, **k: runner)
    monkeypatch.setattr(ec, "_streaming_model_identity", lambda *a, **k: {})
    monkeypatch.setattr(ec, "_streamed_expert_unit_records", lambda *a, **k: ([], []))
    monkeypatch.setattr(ec, "_expert_checkpoint_identity", lambda **k: {})
    monkeypatch.setattr(ec, "capture_expert_boundaries", lambda *a: {})
    monkeypatch.setattr(ec, "_git_commit", lambda: "test-commit")
    out = tmp_path / "cost.pkl"
    assert ec.main(["--model", str(tmp_path), "--output", str(out),
                    "--device", "cpu", "--formats", "BF16", "--capture-boundaries",
                    "--boundary-file", str(tmp_path / "boundaries.pt")]) == 0
    return {"provenance": torch.load(tmp_path / "boundaries.pt", weights_only=False)["provenance"]}


@pytest.mark.parametrize("site", ["checkpoint", "cli"])
@pytest.mark.parametrize("case", ["contiguous", "transpose", "slice", "int32", "empty"])
def test_legacy_consumers_keep_exact_calibration_hash(monkeypatch, tmp_path, site, case):
    calib, expected_bytes = _input(case)
    expected_sha = hashlib.sha256(expected_bytes).hexdigest()
    if site == "checkpoint":
        actual = _identity(monkeypatch, calib)["calibration"]
        assert actual["shape"] == list(calib.shape)
        assert actual["dtype"] == str(calib.dtype)
        assert actual["sha256"] == expected_sha
    else:
        actual = _cli(monkeypatch, tmp_path, calib)["provenance"]
        assert actual["n_calib_samples"] == calib.shape[0]
        assert actual["calib_seqlen"] == calib.shape[1]
        assert actual["calib_sha256"] == expected_sha


@pytest.mark.parametrize("site", ["checkpoint", "cli"])
def test_each_final_raw_hash_routes_its_already_extracted_bytes(monkeypatch, tmp_path, site):
    calib, expected_bytes = _input("transpose")
    acquired = []

    def record(raw):
        acquired.append(raw)
        return bytes_sha256hex(raw)

    monkeypatch.setattr(ec, "bytes_sha256hex", record, raising=False)
    if site == "checkpoint":
        _identity(monkeypatch, calib)
    else:
        _cli(monkeypatch, tmp_path, calib)
    assert acquired == [expected_bytes]


def test_cli_keeps_numpy_grad_and_bfloat16_refusals(monkeypatch, tmp_path):
    for calib in (torch.ones(2, 3, requires_grad=True), torch.ones(2, 3, dtype=torch.bfloat16)):
        with pytest.raises((RuntimeError, TypeError)) as old:
            calib.cpu().numpy().tobytes()
        with pytest.raises(type(old.value)) as actual:
            _cli(monkeypatch, tmp_path, calib)
        assert str(actual.value) == str(old.value)
        assert not (tmp_path / "cost.pkl").exists()


def test_checkpoint_keeps_wide_scalar_view_refusal(monkeypatch):
    calib = torch.tensor(3, dtype=torch.int64)
    with pytest.raises(RuntimeError) as old:
        calib.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
    with pytest.raises(RuntimeError) as actual:
        _identity(monkeypatch, calib)
    assert str(actual.value) == str(old.value)


# --- moved from test_expert_checkpoint_driver_contract_audit.py -----------------------
# RE-06 baseline draft for real journal publication and driver resume.

def test_expert_driver_resumes_its_own_published_payload(tmp_path, monkeypatch):
    driver = "forked"
    qname = "model.layers.0.mlp.experts"
    member = qname + ".down_proj"
    state = {
        "stats": {member: {"n_params": 16, "in_features": 4, "out_features": 4}},
        "costs": {member: {"NVFP4": {"predicted_dloss": 0.25,
                                    "cost_source": "empirical_unit_kl",
                                    "output_mse_measured": False}}},
        "unit_kls": {qname: {"NVFP4": 0.25}},
        "kl_windows": {"NVFP4": [0.2, 0.3]},
    }
    identity = {"schema": "audit.expert_resume.v1", "driver": driver}
    directory, digest, _ = journal.prepare_journal(
        tmp_path / driver, stage=expert.EXPERT_CHECKPOINT_STAGE,
        resume=False, identity=identity, qnames=[qname],
    )
    expert._write_expert_unit_checkpoint(
        directory, qname=qname, identity_sha256=digest, state=state)

    profile = SimpleNamespace(new_forward_pass_state=lambda: {})
    monkeypatch.setattr(expert, "resolve_routed_expert_profile", lambda *a: profile)
    monkeypatch.setattr(expert, "_streamed_expert_unit_records", lambda *a, **k: (
        [("packed", qname, object())], [],
    ))

    def checkpoint_identity(**kwargs):
        assert kwargs["identity_extra"].get("eval_driver") == (
            "forked-units/1")
        return identity

    monkeypatch.setattr(expert, "_expert_checkpoint_identity", checkpoint_identity)

    def refuse_recompute(*args, **kwargs):
        raise AssertionError("completed journal must resume without model execution")

    runner = SimpleNamespace(
        model=nn.Module(), device=torch.device("cpu"), dtype=torch.float32,
        num_layers=1, layer_index_for_qname=lambda name: 0,
        capture_boundaries=refuse_recompute,
    )
    measure = expert.measure_expert_unit_costs_forked
    actual = measure(
        runner, profile, torch.tensor([[1, 2], [2, 3]]), ["NVFP4", "BF16"],
        boundaries={}, checkpoint_dir=directory, resume=True,
        model_identity={"fixture": "identity seam is isolated"}, progress=False,
    )
    assert actual == (state["stats"], state["costs"], state["unit_kls"])
    _, _, restored = journal.prepare_journal(
        directory, stage=expert.EXPERT_CHECKPOINT_STAGE,
        resume=True, identity=identity, qnames=[qname],
    )
    assert restored[qname] == state


@pytest.mark.parametrize("forked", [False, True])
def test_expert_checkpoint_refuses_the_other_driver_payload(forked):
    qname = "model.layers.0.mlp.experts"
    state = {"stats": {}, "costs": {}, "unit_kls": {qname: {"NVFP4": 0.25}}}
    if not forked:
        state["kl_windows"] = {"NVFP4": [0.2, 0.3]}
    with pytest.raises(RuntimeError, match="has fields"):
        expert._validate_expert_checkpoint_state(qname, state, forked=forked)


@pytest.mark.parametrize("windows", [None, [], 0])
def test_forked_checkpoint_requires_a_window_mapping(windows):
    qname = "model.layers.0.mlp.experts"
    state = {"stats": {}, "costs": {}, "unit_kls": {qname: {"NVFP4": 0.25}},
             "kl_windows": windows}
    with pytest.raises(RuntimeError, match="invalid kl_windows"):
        expert._validate_expert_checkpoint_state(qname, state, forked=True)
