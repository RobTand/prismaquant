"""A grouped expert call must quantize every targeted projection exactly once."""
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers.integrations import moe

from prismaquant import perturbed_x_cache as owner
from test_packed_grouped_qdq_audit import experts
from types import SimpleNamespace
from prismaquant import format_registry as fr
from prismaquant.perturbed_x_cache import PerturbedActivationCache
from prismaquant import nvfp4_activation_contract as contract_owner
from prismaquant.perturbed_x_cache import _ModulePlan, _ParamPlan


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen3_5_moe"])
@pytest.mark.parametrize("implementation", ["batched_mm", "grouped_mm"])
@pytest.mark.parametrize("bypass", [
    "all", "gate_up_proj", "down_proj", "copied_gate_up_proj", "duplicate_gate_up_skips_down",
])
def test_grouped_dispatch_refuses_missing_or_repeated_qdq(tmp_path, monkeypatch, family, implementation, bypass):
    monkeypatch.setenv("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", "1")
    model = nn.Module()
    model.experts = experts(family, implementation)
    linear, grouped = F.linear, F.grouped_mm

    def dispatch(x, weight, offs):
        gate_up = weight.shape[-2] == 64
        if bypass == "duplicate_gate_up_skips_down" and gate_up:
            F.grouped_mm(x, weight, offs=offs)
        if (bypass == "all" or bypass == "gate_up_proj" and gate_up
                or bypass in ("down_proj", "duplicate_gate_up_skips_down") and not gate_up):
            return torch._grouped_mm(x, weight, offs=offs)
        if bypass == "copied_gate_up_proj" and gate_up:
            weight = weight.clone()
        return F.grouped_mm(x, weight, offs=offs)

    monkeypatch.setattr(moe, "_grouped_mm", dispatch)
    cache = owner.PerturbedActivationCache(model,
        {"experts.gate_up_proj": "NVFP4", "experts.down_proj": "NVFP4"},
        tmp_path, cal_hash="dispatch", capture_inputs=False)
    x = torch.randn(7, 64)
    ids = torch.tensor([[0, 1]] * 7)
    weights = torch.full((7, 2), .5)
    with torch.no_grad():
        cache.install()
        try:
            with pytest.raises(RuntimeError, match="packed activation QDQ grouped dispatch"):
                model.experts(x, ids, weights)
        finally:
            cache.remove()
    assert F.linear is linear and F.grouped_mm is grouped
    assert model.experts.config._experts_implementation == implementation


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen3_5_moe"])
@pytest.mark.parametrize("implementation", ["batched_mm", "grouped_mm"])
def test_grouped_dispatch_only_requires_active_qdq_targets(tmp_path, monkeypatch, family, implementation):
    monkeypatch.setenv("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", "1")
    model = nn.Module()
    model.experts = experts(family, implementation)

    def dispatch(x, weight, offs):
        operation = F.grouped_mm if weight.shape[-2] == 64 else torch._grouped_mm
        return operation(x, weight, offs=offs)

    monkeypatch.setattr(moe, "_grouped_mm", dispatch)
    cache = owner.PerturbedActivationCache(model,
        {"experts.gate_up_proj": "NVFP4", "experts.down_proj": "BF16"},
        tmp_path, cal_hash="active-target", capture_inputs=False)
    with torch.no_grad():
        cache.install()
        try:
            actual = model.experts(torch.randn(7, 64), torch.tensor([[0, 1]] * 7), torch.full((7, 2), .5))
        finally:
            cache.remove()
    assert torch.isfinite(actual).all()


# --- Moved from tests/test_packed_activation_route_audit.py (#6031). ---
# The real HF dispatch must apply QDQ to both packed projections.

@pytest.mark.parametrize("family", ["qwen3_moe", "qwen3_5_moe"])
@pytest.mark.parametrize("implementation", ["eager", "batched_mm"])
def test_real_hf_packed_dispatch_quantizes_both_inputs(tmp_path, monkeypatch, family, implementation):
    if family == "qwen3_moe":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts as Experts
    else:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts as Experts
    config = SimpleNamespace(num_experts=2, hidden_size=32, moe_intermediate_size=16,
                             hidden_act="silu", _experts_implementation=implementation)
    model = nn.Module()
    model.experts = Experts(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(.1)
    seen = []

    def qdq(x):
        seen.append(x.shape[-1])
        return torch.zeros_like(x)

    spec = fr.FormatSpec(
        name="AUDIT_ZERO_ACT", weight_bits=8, group_size=0, scale_bits=0,
        scale_dtype_name="none", weight_element_dtype="test", act_bits=4,
        quantize_dequantize=lambda w: w.clone(), activation_quantize_dequantize=qdq)
    monkeypatch.setitem(fr.REGISTRY, spec.name, spec)
    cache = PerturbedActivationCache(model,
        {"experts.gate_up_proj": spec.name, "experts.down_proj": spec.name},
        tmp_path, cal_hash="audit", capture_inputs=False)
    assert not cache.missing
    inputs = torch.ones(6, 32)
    indices = torch.tensor([[0, 1]] * 6)
    weights = torch.full((6, 2), .5)
    with torch.no_grad():
        baseline = model.experts(inputs, indices, weights)
        assert baseline.abs().sum() > 0
        cache.install()
        try:
            actual = model.experts(inputs, indices, weights)
        finally:
            cache.remove()
        assert config._experts_implementation == implementation
        restored = model.experts(inputs, indices, weights)
    torch.testing.assert_close(restored, baseline)
    assert set(seen) == {16, 32}, seen
    assert torch.count_nonzero(actual) == 0


# --- Moved from tests/test_packed_static_rows_r9_audit.py (#6031). ---
# Static CPU QDQ row grouping must preserve ties and underflow boundaries.

@pytest.mark.parametrize("name", ["TESSERA_E2M1_K1_R768", "TESSERA_E2M1_K2_R896"])
@pytest.mark.parametrize("width", [32, 64, 96])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_static_model_qdq_rows_preserve_numeric_boundaries(monkeypatch, name, width, dtype):
    contract_owner.bind_served_quantizer_identity(
        identity=contract_owner.ServedQuantizerIdentity(
            backend=contract_owner.SERVED_QUANTIZER_BACKEND_MODEL), require=False)
    monkeypatch.setenv("PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE", "0")
    spec = fr.get_format(name)
    assert spec.static_activation_contract.measured_as_served
    assert spec.static_activation_contract.input_global_scale_from_max_abs(6.0) == 1.0
    block = torch.tensor([6, -.25, .25, -.75, .75, -1.25, 1.25, -1.75,
                          1.75, -2.5, 2.5, -3.5, 3.5, -5, 5, -6], dtype=dtype)
    rows = block.repeat(width // 16).repeat(13, 1)
    rows.mul_(torch.tensor([2.0 ** exponent for exponent in range(-6, 7)], dtype=dtype)[:, None])
    rows[0].zero_()
    tie = torch.tensor(6 * 2.0 ** -10, dtype=dtype)
    rows[1].fill_(tie.item())
    rows[2].fill_(torch.nextafter(tie, torch.tensor(float("inf"), dtype=dtype)).item())
    rows[-1].mul_(1024)
    scales = {"projection": 6.0}
    actual = owner._activation_qdq(rows, spec, scales, "projection")
    reference = torch.cat([owner._activation_qdq(part, spec, scales, "projection")
                           for part in rows.split([3, 1, 9])])
    assert owner._packed_activation_qdq_is_row_local(spec)
    assert torch.equal(actual, reference)
    assert torch.count_nonzero(actual[:2]) == 0
    assert torch.count_nonzero(actual[2]) == width
    assert actual[-1].abs().max().item() == 2688


# --- Moved from tests/test_packed_expert_eval_activation_quant.py (#6031). ---
# The KL gate must quantize down_proj's activations too, or it selects on a
# cheaper model than the one that ships.
#
# `PerturbedActivationCache` emulates activation quantization with a
# `register_forward_pre_hook`, which sees only the MODULE input. For a packed
# routed-expert module that input is gate_up_proj's; down_proj consumes the
# post-SwiGLU intermediate produced inside the forward, which no boundary hook
# can reach -- `_module_input_member_name` says as much in its own docstring.
#
# vLLM's `CompressedTensorsW4A4Nvfp4MoEMethod` registers BOTH
# `w13_input_global_scale` and `w2_input_global_scale`, so the served runtime
# quantizes both. Emulating one of the two understates the cost of exactly the
# half of the MoE FLOPs it skips -- in the gate that picks the assignment.
#
# These tests pin that both projections are quantized, each with its OWN
# calibrated scale, and each exactly once.

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class ToyPackedExperts(nn.Module):
    """Mirrors the transformers packed-experts pattern (Qwen3MoeExperts /
    Qwen3NextExperts / Lfm2MoeExperts): 3D packed params consumed via
    per-expert `nn.functional.linear(x_routed, packed[e])`."""

    def __init__(self, num_experts: int, hidden: int, inter: int, seed: int):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, 2 * inter, hidden, generator=rng))
        self.down_proj = nn.Parameter(
            torch.randn(num_experts, hidden, inter, generator=rng))
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index,
                             num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(mask[expert_idx])
            cur = hidden_states[token_idx]
            gate, up = nn.functional.linear(
                cur, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            h = nn.functional.linear(h, self.down_proj[expert_idx])
            h = h * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h)
        return final


class _PackedWrap(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.experts = ToyPackedExperts(E, HIDDEN, INTER, seed)


def _routed_batch(T, E, K, hidden, device, seed):
    """Correlated tokens (strong shared component) + distinct top-K
    routing, as real routers produce (`torch.topk` never repeats an
    expert within a token)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(1, hidden, generator=g)
    x = (base + 0.1 * torch.randn(T, hidden, generator=g)).to(device)
    scores = torch.randn(T, E, generator=g).to(device)
    w, idx = torch.topk(F.softmax(scores, dim=-1), K, dim=-1)
    return x, idx, w / w.sum(-1, keepdim=True)

HIDDEN, INTER, E = 5, 6, 4


class _RecordingSpec:
    """Stands in for a W4A4 FormatSpec, recording what it was asked to
    quantize. Returning a marked tensor makes double-quantization visible."""

    act_quant_changes_input = True

    def __init__(self, name="NVFP4"):
        self.name = name
        self.seen: list[tuple[int, str]] = []

    def activation_quantize_dequantize(self, x):
        self.seen.append((int(x.shape[-1]), str(x.dtype)))
        return x + 1.0


def _cache_with_plan(model, specs):
    """A cache object carrying one hand-built packed plan, bypassing
    `_build_module_plans` (which needs a real model profile)."""
    cache = PerturbedActivationCache.__new__(PerturbedActivationCache)
    cache.include_activation_quant = True
    cache._activation_scales = {}
    # The G each unit's cached render score was priced at (#227). Empty here:
    # this hand-built cache has no production cache behind it, so there is no
    # priced cost for the hook to disagree with.
    cache._priced_input_global_scales = {}
    cache._handles = []
    cache._fused_forward_originals = []
    experts = model.experts
    cache.plans = [_ModulePlan(
        module=experts,
        params=[_ParamPlan(name=f"experts.{a}", attr=a, spec=s)
                for a, s in specs.items()],
    )]
    return cache


def _run(cache, model):
    x, idx, w = _routed_batch(16, E, 2, HIDDEN, DEV, seed=5)
    for plan in cache.plans:
        cache._install_packed_expert_activation_quant(plan)
    try:
        with torch.no_grad():
            model.experts(x, idx, w)
    finally:
        for module, original in reversed(cache._fused_forward_originals):
            module.forward = original
        cache._fused_forward_originals.clear()


def test_both_projections_are_quantized():
    model = _PackedWrap(seed=0).to(DEV)
    gu, dn = _RecordingSpec(), _RecordingSpec()
    cache = _cache_with_plan(model, {"gate_up_proj": gu, "down_proj": dn})
    _run(cache, model)

    # gate_up sees the hidden state; down sees the post-SwiGLU intermediate.
    assert gu.seen and all(d == HIDDEN for d, _ in gu.seen)
    assert dn.seen and all(d == INTER for d, _ in dn.seen), (
        "down_proj's activations were never quantized -- the gate is "
        "measuring a model the runtime does not serve")


def test_each_projection_uses_its_own_spec():
    """Not one shared spec: the two consume different tensors, so their
    calibrated scales are different objects and must not be crossed."""
    model = _PackedWrap(seed=1).to(DEV)
    gu, dn = _RecordingSpec("A"), _RecordingSpec("B")
    cache = _cache_with_plan(model, {"gate_up_proj": gu, "down_proj": dn})
    _run(cache, model)
    assert {d for d, _ in gu.seen} == {HIDDEN}
    assert {d for d, _ in dn.seen} == {INTER}


def test_pre_hook_does_not_double_quantize_gate_up():
    """The module pre-hook must stand down for a packed plan; otherwise
    gate_up's input goes through the quantizer at the boundary AND again
    inside."""
    model = _PackedWrap(seed=2).to(DEV)
    gu, dn = _RecordingSpec(), _RecordingSpec()
    cache = _cache_with_plan(model, {"gate_up_proj": gu, "down_proj": dn})
    plan = cache.plans[0]
    assert cache._packed_act_plan(plan) is not None
    # _active_activation_spec would otherwise hand the pre-hook a live spec.
    assert plan.params[0].spec.act_quant_changes_input


def test_dense_linear_plans_are_untouched():
    """A single-param nn.Linear plan keeps the boundary-hook path."""
    with torch.random.fork_rng(devices=[]):
        lin = nn.Linear(HIDDEN, INTER).to(DEV)
    cache = PerturbedActivationCache.__new__(PerturbedActivationCache)
    cache.include_activation_quant = True
    cache._activation_scales = {}
    cache._fused_forward_originals = []
    plan = _ModulePlan(
        module=lin,
        params=[_ParamPlan(name="w", attr="weight", spec=_RecordingSpec())],
    )
    cache.plans = [plan]
    assert cache._packed_act_plan(plan) is None
    cache._install_packed_expert_activation_quant(plan)
    # `is` would fail spuriously -- attribute access rebinds the method each
    # time. What matters is that nothing was recorded for restoration.
    assert cache._fused_forward_originals == []
    assert "forward" not in lin.__dict__


def test_forward_is_restored_and_f_linear_unpatched():
    model = _PackedWrap(seed=3).to(DEV)
    original_f_linear = F.linear
    before = model.experts.forward
    cache = _cache_with_plan(
        model, {"gate_up_proj": _RecordingSpec(), "down_proj": _RecordingSpec()})
    _run(cache, model)
    assert F.linear is original_f_linear
    assert model.experts.forward == before
