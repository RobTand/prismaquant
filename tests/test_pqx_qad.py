"""CPU only. One worker and one child use at most 1 GiB. Uses synthetic shards only."""
import errno
import json
import math
import os
import struct
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from prismaquant import pqx_qad as qad
from prismaquant.digests import bytes_sha256hex as digest
from prismaquant.pqx_spec import MUL1_MULTIPLIER

F64, HALF = torch.float64, torch.float16
L, U = 2.0**-14, 65504.0


@pytest.fixture(scope="module", autouse=True)
def cpu_budget():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(711)
        yield


def test_import_isolation():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.modules['exllamav3'] = sys.modules['tessera'] = None
before = set(sys.modules)
import prismaquant.pqx_qad
for name in sys.modules.keys() - before:
    assert not name.startswith(('exllamav3', 'tessera')), name
"""], check=True)


def vector(*values):
    return torch.tensor(values, dtype=F64)


def spans(path):
    """Independent byte slices for small fixtures only."""
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    header.pop("__metadata__", None)
    return raw[:start], {k: raw[start + v["data_offsets"][0]:start + v["data_offsets"][1]]
                         for k, v in header.items()}


def atomic_bytes(path, raw):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


_TOY_DTYPES = {"F16": HALF, "BF16": torch.bfloat16, "F32": torch.float32, "I16": torch.int16, "I32": torch.int32}
_NORM = "model.layers.0.post_attention_layernorm.weight"
_ROUTER = "model.layers.0.mlp.gate.weight"


def write_toy_shard(path: qad.PathLike, tensors: Mapping[str, Tensor]) -> None:
    tags = {v: k for k, v in _TOY_DTYPES.items()}
    meta = {"__metadata__": {"format": "pt", "fixture": "mock"}}
    data = bytearray()
    for key, x in tensors.items():
        start = len(data)
        data.extend(bytes(x.detach().contiguous().clone().untyped_storage()))
        meta[key] = dict(dtype=tags[x.dtype], shape=list(x.shape), data_offsets=[start, len(data)])
    raw = json.dumps(meta, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 4096)
    atomic_bytes(Path(path), struct.pack("<Q", len(raw)) + raw + data)


def read_toy_shard(path: qad.PathLike) -> dict[str, Tensor]:
    header = qad.read_safetensors_header(path)
    assert header.metadata["fixture"] == "mock" and Path(path).stat().st_size < 4 << 20
    _, data = spans(Path(path))
    return {k: torch.frombuffer(bytearray(data[k]), dtype=_TOY_DTYPES[d["dtype"]]).reshape(d["shape"])
            for k, d in header.tensors.items()}


def _toy_shapes(moe: bool) -> dict[str, tuple[int, int]]:
    groups = [f"experts.{e}." for e in range(4)] if moe else [""]
    return {"model.layers.0.mlp." + group + name + "_proj": dims
            for group in groups for name, dims in (("gate", (8, 12)), ("up", (8, 12)), ("down", (12, 8)))}


def _toy_tensors(shapes: dict[str, tuple[int, int]], moe: bool) -> dict[str, Tensor]:
    tensors = {_NORM: torch.ones(8), "model.frozen.weight": torch.arange(5).bfloat16()}
    if moe:
        tensors[_ROUTER] = torch.randn(4, 8) * 0.25
    for i, (name, (m, n)) in enumerate(shapes.items()):
        ext = i % 3 == 2
        key = name + (".ext.trellis" if ext else ".trellis")
        tensors[key] = torch.randint(-32768, 32768, (8, 8, 72 if ext else 48), dtype=torch.int16)
        tensors[name + ".mul1"] = torch.tensor(MUL1_MULTIPLIER - 2**32, dtype=torch.int32)
        for suffix, width in ((".suh", m), (".svh", n)):
            scale = torch.randn(128).sign() * (0.75 + torch.rand(128) / 2)
            scale[width:] = -0.0
            tensors[name + suffix] = scale.half()
    return tensors


def _mock_linear(tensors: Mapping[str, Tensor], name: str, m: int, n: int) -> nn.Linear:
    """Use one bit per coefficient as a synthetic codebook. This does not decode real tiles."""
    key = name + (".trellis" if name + ".trellis" in tensors else ".ext.trellis")
    words = tensors[key].reshape(-1)[:1024].int()
    signs = ((words[:, None] >> torch.arange(16)) & 1).float().mul(2).sub(1)
    inner = signs.reshape(128, 128) / math.sqrt(m)
    w = qad.hf_weight(inner, tensors[name + ".suh"], tensors[name + ".svh"], m, n)
    base = nn.Linear(m, n, bias=False).requires_grad_(False)
    base.weight.copy_(w)
    return base


class _ToyBlock(nn.Module):
    def __init__(self, tensors: dict[str, Tensor], shapes: dict[str, tuple[int, int]], adapt: bool):
        super().__init__()
        self.norm = nn.RMSNorm(8, eps=1e-6)
        self.norm.weight = nn.Parameter(tensors[_NORM].clone(), requires_grad=adapt)
        self.register_buffer("router", tensors.get(_ROUTER))
        self.layers = nn.ModuleList()
        for name, (m, n) in shapes.items():
            base = _mock_linear(tensors, name, m, n)
            self.layers.append(qad.TrellisScaleAdapter(base) if adapt else base)

    def forward(self, x: Tensor) -> Tensor:
        z = self.norm(x)
        outputs = []
        for i in range(0, len(self.layers), 3):
            gate, up, down = self.layers[i:i + 3]
            outputs.append(down(F.silu(gate(z)) * up(z)))
        if self.router is None:
            return outputs[0]
        prob = F.linear(z, self.router).softmax(-1)
        return (torch.stack(outputs, dim=1) * prob.unsqueeze(-1)).sum(1)


@dataclass(frozen=True)
class ToyResult:
    before_loss: float
    adapted_loss: float
    reloaded_loss: float
    adapted: Tensor
    reloaded: Tensor
    receipt: qad.RewriteReceipt


def run_toy_qad_step(workdir: qad.PathLike, *, moe: bool = False, seed: int = 17, steps: int = 24) -> ToyResult:
    """Fit a gated block on fixed CPU activations and score the committed bytes on disjoint inputs."""
    torch.manual_seed(seed)
    shapes = _toy_shapes(moe)
    src, dst = (Path(workdir) / f"{s}.safetensors" for s in ("initial", "adapted"))
    write_toy_shard(src, _toy_tensors(shapes, moe))
    tensors = read_toy_shard(src)
    model = _ToyBlock(tensors, shapes, True)
    teacher = _ToyBlock(tensors, shapes, False)
    teacher.norm.weight.copy_(torch.linspace(0.9, 1.1, 8))
    x = torch.randn(96, 8)
    targets = teacher(x) * torch.linspace(1.18, 0.82, 8)
    fit, held = slice(64), slice(64, None)
    with torch.no_grad():
        initial = float(F.mse_loss(model(x[held]), targets[held]))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(model(x[fit]), targets[fit]).backward()
        optimizer.step()
    with torch.no_grad():
        adapted = model(x[held])
        updates, plans = {_NORM: model.norm.weight.detach()}, {}
        for name, layer in zip(shapes, model.layers, strict=True):
            u, v = name + ".suh", name + ".svh"
            updates[u], updates[v], plans[name] = layer.materialize_scales(tensors[u], tensors[v])
        receipt = qad.rewrite_trellis_scales_safetensors(
            src, dst, updates, balances=plans, logical_shapes=shapes, norm_keys=[_NORM],
        )
        reloaded = _ToyBlock(read_toy_shard(dst), shapes, False)(x[held])
        fit_loss, reload_loss = (float(F.mse_loss(y, targets[held])) for y in (adapted, reloaded))
        return ToyResult(initial, fit_loss, reload_loss, adapted, reloaded, receipt)



def test_sylvester_normalization():
    h = qad.hadamard(4)
    expected = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=F64)
    assert torch.equal(2 * h, expected)
    assert torch.equal(h @ h, torch.eye(4))
    for bad in (0, -2, 3, True):
        with pytest.raises(ValueError):
            qad.hadamard(bad)


def test_ieee_restores_state():
    matmul = torch.backends.cuda.matmul
    cpu = torch.backends.mkldnn.matmul
    cpu_old = cpu.fp32_precision
    old = matmul.fp32_precision
    try:
        matmul.fp32_precision = "tf32"
        with pytest.raises(ValueError, match="abort"):
            with qad.ieee_matmul_ctx():
                assert matmul.fp32_precision == "ieee"
                assert cpu.fp32_precision == "ieee"
                raise ValueError("abort")
        assert matmul.fp32_precision == "tf32"
        assert cpu.fp32_precision == cpu_old
    finally:
        matmul.fp32_precision = old
        cpu.fp32_precision = cpu_old


def test_ieee_restores_cpu_when_cuda_restore_fails(monkeypatch):
    class Matmul:
        fp32_precision = "tf32"

        def __setattr__(self, name, value):
            if value == "tf32":
                raise RuntimeError("restore failed")
            super().__setattr__(name, value)

    cpu = SimpleNamespace(fp32_precision="bf16")
    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=Matmul()), mkldnn=SimpleNamespace(matmul=cpu))
    from prismaquant import ieee_matmul

    monkeypatch.setattr(ieee_matmul, "torch", SimpleNamespace(backends=backends))
    with pytest.raises(RuntimeError, match="restore failed"):
        with qad.ieee_matmul_ctx():
            assert cpu.fp32_precision == "ieee"
    assert cpu.fp32_precision == "bf16"


def test_full_matrix_against_bit_parity_basis_and_diagonal_update():
    h = torch.tensor([[(-1) ** ((i & j).bit_count()) for j in range(128)]
                      for i in range(128)], dtype=F64) / math.sqrt(128)
    for m, n, a, b in ((192, 320, 256, 384), (150, 130, 256, 256)):
        inner = torch.randn(a, b, dtype=F64) / 8
        u, v = (torch.randn(size, dtype=F64).clamp(-2, 2) for size in (a, b))
        u[4], v[7] = -0.0, 0.0
        left = torch.block_diag(*([h] * (a // 128)))
        right = torch.block_diag(*([h] * (b // 128)))
        expected = torch.diag(u) @ left @ inner @ right @ torch.diag(v)
        padded = qad.exl3_weight(inner, u, v)
        torch.testing.assert_close(padded, expected, atol=1e-12, rtol=0)
        w = qad.hf_weight(inner, u, v, m, n)
        assert w.shape == (n, m)
        torch.testing.assert_close(w, expected[:m, :n].T, atol=1e-12, rtol=0)
        u2 = u * torch.linspace(0.7, 1.2, a, dtype=F64)
        v2 = v * torch.linspace(1.2, 0.8, b, dtype=F64)
        u2[4] = 0
        changed = torch.diag(qad.scale_ratio(v, v2)[:n]) @ w @ torch.diag(qad.scale_ratio(u, u2)[:m])
        full = qad.hf_weight(inner, u2, v2, m, n)
        torch.testing.assert_close(full, changed, atol=1e-12, rtol=0)
        single = qad.hf_weight(inner.float(), u2.float(), v2.float(), m, n)
        assert float((single - changed).abs().max()) < 1e-5
        uh, vh, plan = qad.balance_and_cast_scales(u2, v2)
        assert not plan.bf16_escalation
        rounded = qad.hf_weight(inner, uh, vh, m, n)
        torch.testing.assert_close(rounded, full, rtol=0.001, atol=1e-12)
        assert not (rounded[7].any() or rounded[:, 4].any())


def test_storage_rounding_and_small_blocks():
    for dtype in (HALF, torch.bfloat16):
        inner = torch.arange(32).reshape(4, 8).to(dtype)
        out = qad.exl3_weight(inner, torch.ones(4), torch.ones(8), 4)
        assert out.dtype == dtype
        assert out[0, :].tolist() == [54, -2, -4, 0, 70, -2, -4, 0]
    with pytest.raises(ValueError):
        qad.exl3_weight(torch.ones(4, 3), torch.ones(4), torch.ones(3), 4)


def test_sign_zero_and_ratio_identity():
    old = vector(-1, 2, -0.0, 0, -4)
    u, v, stats = qad.balance_and_cast_scales(old, old.flip(0))
    assert not stats.bf16_escalation
    for side, orig in ((u, old), (v, old.flip(0))):
        assert side.dtype == HALF
        assert torch.equal(side, orig)
        assert not side[side == 0].signbit().any()
        assert torch.equal(qad.scale_ratio(orig, side), torch.ones_like(old))
    for bad in (vector(1, 2, 0, 0, -4), vector(-1, 2, 1, 0, -4), vector(0, 2, 0, 0, -4)):
        with pytest.raises(ValueError):
            qad.scale_ratio(old, bad)


def test_nonfinite_scales_and_ratios():
    for bad in (math.nan, math.inf, -math.inf):
        for slot in range(4):
            args = [torch.ones(2, dtype=HALF) for _ in range(4)]
            args[slot][1] = bad
            with pytest.raises(ValueError, match="non-finite"):
                qad.materialize_scales(*args)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            qad.materialize_scales(torch.zeros(1).half(), torch.ones(1).half(), vector(bad), vector(1))
    with pytest.raises(ValueError, match="underflow"):
        qad.materialize_scales(vector(L).half(), vector(1).half(), vector(5e-324), vector(1))


def test_imbalanced_scales_preserve_product():
    u, v = vector(-1e-5, 5e-6, 0), vector(1e5, -5e4)
    a, b, p = qad.balance_and_cast_scales(u, v)
    assert not p.bf16_escalation
    assert p.alpha == pytest.approx(1e5, rel=0, abs=5e-8)
    assert a.tolist() == [-1, 0.5, 0]
    assert b.tolist() == [1, -0.5]
    torch.testing.assert_close(torch.outer(a.double(), b.double()), torch.outer(u, v), rtol=1e-12, atol=0)


def test_interval_clips_alpha_at_each_end():
    for u, v, alpha in ((vector(L / 2, 1), vector(1), 2), (vector(1), vector(L / 2, 1), 0.5)):
        a, b, p = qad.balance_and_cast_scales(u, v)
        assert p.alpha == alpha
        assert not p.bf16_escalation
        assert p.clamped_u_count + p.clamped_v_count == 0
        assert torch.equal(torch.outer(a.double(), b.double()), torch.outer(u, v))


def test_bounds_rounding_and_zero_sides():
    edge = vector(L, -U, math.nextafter(L, math.inf), math.nextafter(U, 0.0))
    a, b, p = qad.balance_and_cast_scales(edge, edge)
    assert (p.lo, p.hi, p.alpha) == (1, 1, 1)
    assert a.tolist() == [L, -U, L, U]
    assert torch.equal(a, b)
    z = vector(-0.0, 0)
    for u, v in ((edge, z), (z, edge), (z, z)):
        a, b, p = qad.balance_and_cast_scales(u, v)
        assert (p.alpha, p.bf16_escalation) == (1.0, False)
        assert torch.equal(a, u.half()) and torch.equal(b, v.half())
    for x in (math.nextafter(L, 0), math.nextafter(U, math.inf), 2**-25, 65520.0):
        for u, v in ((vector(x), z), (z, vector(-x))):
            a, b, p = qad.balance_and_cast_scales(u, v)
            assert p.bf16_escalation
            assert a.dtype == torch.bfloat16
            assert a.isfinite().all() and b.isfinite().all()
            assert torch.equal(a.sign(), u.sign()) and torch.equal(b.sign(), v.sign())


def test_extreme_interval_and_explicit_clamp_diagnostics():
    u = vector(-1e-9, 0, 1e5)
    a, b, p = qad.balance_and_cast_scales(u, -u)
    assert p.bf16_escalation
    assert p.lo > p.hi
    assert (a.dtype, b.dtype) == (torch.bfloat16, torch.bfloat16)
    a, b, p = qad.balance_and_cast_scales(u, -u, diagnostic_clamp=True)
    assert p.bf16_escalation
    assert (p.clamped_u_count, p.clamped_v_count) == (2, 2)
    assert p.max_rel_clamp_err == pytest.approx(L / 1e-9 - 1, rel=0, abs=5e-8)
    assert a.tolist() == [-L, 0, U]
    assert b.tolist() == [L, 0, -U]
    with pytest.raises(ValueError, match="repack"):
        qad.balance_and_cast_scales(vector(1e-100, 1e100), vector(1))


@pytest.mark.parametrize("value", [math.inf, math.nan, 0, 2**-20, -1])
def test_post_cast_faults_refuse_commit(monkeypatch, value):
    original = torch.Tensor.half
    old = vector(1, -2).half()

    def faulty(x):
        result = original(x)
        result[0] = value
        return result

    monkeypatch.setattr(torch.Tensor, "half", faulty)
    with pytest.raises(ValueError, match="repack"):
        qad.materialize_scales(old, old, vector(1, 1), vector(1, 1))


def test_opposing_extremes_have_serializable_bounds():
    u, v = vector(1e-305), vector(1e305)
    plan = qad.peak_balance(u, v)
    assert plan.hi == sys.float_info.max
    assert not plan.bf16_escalation
    assert math.isclose(plan.alpha, 1e305)
    json.dumps(asdict(plan), allow_nan=False)
    for x, y in ((u, v), (v, u)):
        a, b, plan = qad.balance_and_cast_scales(x, y)
        assert not plan.bf16_escalation
        assert a.item() == b.item() == 1
        json.dumps(asdict(plan), allow_nan=False)
    plan = qad.peak_balance(vector(5e-324), v)
    assert plan.bf16_escalation and plan.lo is None and plan.hi is None
    json.dumps(asdict(plan), allow_nan=False)


def test_balance_applies_to_normal_f16():
    a, b, plan = qad.balance_and_cast_scales(vector(-1).half(), vector(16).half())
    assert (plan.alpha, a.item(), b.item()) == (4, -4, 4)


def test_materialize_refuses_clamp_diagnostics(monkeypatch):
    old = vector(1).half()
    for field in ("clamped_u_count", "clamped_v_count", "max_rel_clamp_err"):
        plan = qad.PeakBalanceResult(1, 1, 1, False, **{field: 1})
        monkeypatch.setattr(qad, "balance_and_cast_scales", lambda u, v: (old, old, plan))
        with pytest.raises(ValueError, match="clamp"):
            qad.materialize_scales(old, old, vector(1), vector(1))


def test_bias_free_module_is_frozen_outside_parameter_roster():
    model = nn.Sequential(nn.Linear(5, 3, bias=False))
    adapter = qad.TrellisScaleAdapter(model, 5, 3)
    assert sum(p.numel() for p in adapter.parameters()) == 8
    x = torch.randn(4, 5)
    torch.testing.assert_close(model(x), adapter(x))
    adapter(x).sum().backward()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_adapter_linear_and_callable():
    x = torch.randn(4, 3, 5)
    for bias in (False, True):
        base = nn.Linear(5, 7, bias=bias)
        # train_input=True: this test checks both derivatives; the default Stage 4 policy trains sv only.
        for layer in (qad.TrellisScaleAdapter(base, train_input=True),
                      qad.TrellisScaleAdapter(lambda z: z @ base.weight.T, 5, 7, bias=base.bias, train_input=True)):
            params = list(layer.parameters())
            assert sum(p.numel() for p in params) == 12
            assert all(p.ndim == 1 and p.dtype == torch.float32 and p.device == base.weight.device for p in params)
            torch.testing.assert_close(layer(x), base(x))
            with torch.no_grad():
                layer.log_r_u.copy_(torch.linspace(-0.5, 0.7, 5))
                layer.log_r_v.copy_(torch.linspace(0.8, -0.5, 7))
            w = torch.diag(layer.r_v) @ base.weight @ torch.diag(layer.r_u)
            torch.testing.assert_close(layer(x), F.linear(x, w, base.bias))
            layer(x).square().mean().backward()
            assert all(p.grad.abs().sum() > 0 for p in params)
            assert all(not p.requires_grad and p.grad is None for p in base.parameters())


def test_large_opposing_log_steps():
    layer = qad.TrellisScaleAdapter(nn.Linear(2, 2))
    old = vector(-1, 1).half()
    with torch.no_grad():
        layer.log_r_u.add_(-40)
        layer.log_r_v.add_(40)
    a, b, p = layer.materialize_scales(old, old)
    assert not p.bf16_escalation
    assert torch.equal(a, old) and torch.equal(b, old)
    with torch.no_grad():
        layer.log_r_u.fill_(-1000)
    with pytest.raises(ValueError):
        layer(torch.ones(1, 2))


class TestFold:
    layer = "model.layers.3."

    def check_group(self, norm, names, excluded, **options):
        torch.manual_seed(171)
        norm = self.layer + norm + ".weight"
        expected = tuple(self.layer + key for key in names)
        keys = {norm, *expected, *(self.layer + key for key in excluded)}
        found = qad.resolve_norm_consumers(norm, keys, **options)
        assert found == expected
        gamma, s = vector(0, -1, 2, 0.75), vector(2, 0.5, 0.7, 4)
        consumers = {k: torch.randn(1 if k.endswith("shared_expert_gate.weight") else 4, 4, dtype=F64)
                     if k.endswith(".weight") else vector(1, -2, 0, -0.25) for k in found}
        new_gamma, new = qad.fold_rmsnorm_scales(gamma, s, consumers, found)
        z = F.rms_norm(torch.randn(7, 4, dtype=F64), (4,), eps=1e-6)
        assert torch.equal(new_gamma, vector(0, -0.5, 1.4, 3))
        for key in expected:
            if key.endswith(".suh"):
                core = torch.randn(4, 6, dtype=F64)
                before = z * gamma @ (consumers[key][:, None] * core)
                after = z * new_gamma @ (new[key][:, None] * core)
            else:
                before, after = F.linear(z * gamma, consumers[key]), F.linear(z * new_gamma, new[key])
                with pytest.raises(ValueError, match="router"):
                    qad.fold_rmsnorm_scales(gamma, s, consumers | {key: torch.ones(3, 4)}, found)
            torch.testing.assert_close(before, after, atol=1e-12, rtol=0)
            with pytest.raises(ValueError):
                qad.resolve_norm_consumers(norm, keys - {key}, **options)
            with pytest.raises(ValueError):
                qad.fold_rmsnorm_scales(gamma, s, {k: v for k, v in consumers.items() if k != key}, found)
            with pytest.raises(ValueError):
                qad.fold_rmsnorm_scales(gamma, s, consumers | {key: consumers[key][..., :3]}, found)

    def test_dense_physical_layouts(self):
        for layout, qkv, mlp in (("ungrouped", ["q", "k", "v"], ["gate", "up"]),
                                 ("grp4", ["qkv"], ["gate_up"]), ("qkv5", ["q", "kv"], ["gate_up"])):
            self.check_group("input_layernorm", [f"self_attn.{p}_proj.suh" for p in qkv],
                             ["self_attn.o_proj.suh", "self_attn.k_norm.weight"], layout=layout)
            self.check_group("post_attention_layernorm", [f"mlp.{p}_proj.suh" for p in mlp],
                             ["mlp.down_proj.suh"], layout=layout)

    def test_lfm_four_experts_and_router(self):
        names = [f"feed_forward.experts.{e}.{p}.suh" for e in range(4) for p in ("w1", "w3")]
        self.check_group("ffn_norm", names + ["feed_forward.gate.weight"],
                         [f"feed_forward.experts.{e}.w2.suh" for e in range(4)], expert_count=4)

    def test_mlp_shared_expert_and_both_gates(self):
        groups = [f"mlp.experts.{e}" for e in range(4)] + ["mlp.shared_expert"]
        names = [f"{g}.{p}_proj.suh" for g in groups for p in ("gate", "up")]
        self.check_group("post_attention_layernorm", names + ["mlp.gate.weight", "mlp.shared_expert_gate.weight"],
                         [f"{g}.down_proj.suh" for g in groups], expert_count=4, shared_expert=True, shared_gate=True)

    def test_ambiguous_or_unknown_consumer(self):
        norm = self.layer + "input_layernorm.weight"
        root = self.layer + "self_attn."
        for extra in ("q_proj.suh", "kv_proj.suh", "qkv_proj.weight", "mystery.suh"):
            with pytest.raises(ValueError):
                qad.resolve_norm_consumers(norm, [norm, root + "qkv_proj.suh", root + extra], layout="grp4")
        for bad in (0, -1, math.nan, math.inf):
            with pytest.raises(ValueError):
                qad.fold_rmsnorm_scales(vector(1), vector(bad), {"x.suh": vector(1)}, ["x.suh"])


class TestShard:
    @pytest.fixture(autouse=True)
    def shard(self, tmp_path, seeded):
        torch.manual_seed(92)
        self.root = tmp_path
        self.src, self.dst = self.root / "src.safetensors", self.root / "dst.safetensors"
        self.norm = "model.layers.0.input_layernorm.weight"
        self.tensors = {
            "p.suh": torch.ones(256, dtype=HALF), "p.svh": -torch.ones(256, dtype=HALF),
            "p.trellis": torch.randint(-100, 100, (16, 16, 48), dtype=torch.int16),
            "p.mul1": torch.tensor(-2082680531, dtype=torch.int32), "p.bias": torch.randn(256).half(),
            self.norm: torch.ones(150).bfloat16(), "other.weight": torch.randn(150),
        }
        self.tensors["p.suh"][0] = -0.0
        self.tensors["p.svh"][2] = 0.0
        for key, width in (("p.suh", 150), ("p.svh", 130)):
            self.tensors[key][width:width + 3] = vector(-0.0, 2**-20, -7).half()
        write_toy_shard(self.src, self.tensors)
        u, v, plan = qad.materialize_scales(self.tensors["p.suh"], self.tensors["p.svh"],
                                             torch.linspace(0.8, 1.1, 150), torch.linspace(1.2, 0.9, 130))
        self.updates = {"p.suh": u, "p.svh": v, self.norm: self.tensors[self.norm] * 2}
        self.opts = dict(balances={"p": plan}, logical_shapes={"p": (150, 130)}, norm_keys=[self.norm])

    def refuse(self, updates=None, **options):
        old = self.src.read_bytes()
        with pytest.raises(ValueError):
            qad.rewrite_trellis_scales_safetensors(self.src, self.src, self.updates if updates is None else updates,
                                                 **(self.opts | options))
        assert self.src.read_bytes() == old
        assert list(self.root.iterdir()) == [self.src]

    def test_atomic_in_place_preserves_padding_and_frozen_bytes(self):
        raw = self.src.read_bytes()
        prefix, before = spans(self.src)
        r = qad.rewrite_trellis_scales_safetensors(self.src, self.src, self.updates, **self.opts)
        head, after = spans(self.src)
        assert head == prefix
        assert r.before_sha256 == digest(raw)
        assert r.after_sha256 == digest(self.src.read_bytes())
        assert r.before_sha256 != r.after_sha256
        assert r.header_sha256 == digest(prefix[8:])
        assert set(r.updated_tensors) == set(self.updates)
        assert r.bf16_escalated_layers == ()
        assert r.per_layer_balance_stats["p"] == asdict(self.opts["balances"]["p"])
        assert after["p.suh"][:2] == b"\x00\x00"
        for key, width in (("p.suh", 150), ("p.svh", 130)):
            assert before[key][2 * width:] == after[key][2 * width:]
            assert before[key][:2 * width] != after[key][:2 * width]
        for k in before.keys() - self.updates.keys():
            assert before[k] == after[k]
            assert r.untouched_sha256[k] == digest(before[k])
        actual = read_toy_shard(self.src)
        for key, value in self.updates.items():
            assert torch.equal(actual[key], value)
            assert r.updated_tensors[key] == digest(after[key])
        json.dumps(asdict(r), allow_nan=False)

    def test_norm_dtypes_and_distinct_destination(self):
        for dtype in (HALF, torch.bfloat16, torch.float32):
            write_toy_shard(self.src, self.tensors | {self.norm: torch.ones(150, dtype=dtype)})
            src_raw = self.src.read_bytes()
            updates = {self.norm: torch.full((150,), -1.75, dtype=dtype)}
            qad.rewrite_trellis_scales_safetensors(self.src, self.dst, updates, norm_keys=[self.norm])
            assert self.src.read_bytes() == src_raw
            result = read_toy_shard(self.dst)[self.norm]
            assert result.dtype == dtype
            assert torch.equal(result, updates[self.norm])

    def test_refuse_length_dtype_nonfinite_unknown_and_frozen(self):
        for key, bad in (("p.suh", torch.ones(255).half()), ("p.suh", torch.ones(256).bfloat16()),
                         ("p.svh", torch.ones(16, 16).half()), (self.norm, torch.ones(150).half()),
                         (self.norm, torch.full((150,), math.nan).bfloat16()),
                         ("p.svh", torch.full((256,), math.inf).half()), ("typo.svh", torch.ones(256).half()),
                         ("other.weight", torch.ones(150)), ("p.trellis", self.tensors["p.trellis"]),
                         ("p.mul1", torch.tensor(0, dtype=torch.int32))):
            self.refuse(self.updates | {key: bad})
        self.refuse({k: v for k, v in self.updates.items() if k != "p.svh"})
        self.refuse(logical_shapes={"p": (128, 130)})

    def test_refuse_sign_zero_subnormal_and_padding_changes(self):
        for pos, value in ((0, 1), (0, -0.0), (1, -1), (1, 0), (1, 2**-20), (150, 0.0), (151, 1)):
            bad = self.updates["p.suh"].clone()
            bad[pos] = value
            self.refuse(self.updates | {"p.suh": bad})

    def test_refuse_repack_even_with_same_width_or_clamped_data(self):
        for clamp in (False, True):
            _, _, plan = qad.balance_and_cast_scales(vector(L / 2, U), vector(1), diagnostic_clamp=clamp)
            assert plan.bf16_escalation
            self.refuse(balances={"p": plan})
        self.refuse(balances={"p": replace(plan, bf16_escalation=False)})
        assert len(json.dumps("BF16")) - len(json.dumps("F16")) == 1
        assert torch.bfloat16.itemsize == torch.float16.itemsize

    def test_inventory_and_wrong_marker(self):
        leaf = qad.inspect_trellis_header(self.src)["p"]
        assert (leaf.in_pad, leaf.out_pad, leaf.k_bits) == (256, 256, 3)
        assert leaf.keys["bias"] == "p.bias"
        for bad in ({"p.ext.trellis": self.tensors["p.trellis"]}, {"p.suh": torch.ones(255).half()},
                    {"p.extra": torch.ones(1)}, {"p.su": torch.ones(16, dtype=torch.int16)},
                    {"p.mul1": torch.ones(1, dtype=torch.int32)}, {"p.svh": torch.ones(256).bfloat16()},
                    {"p.bias": torch.ones(128).half()}, {"p.trellis": torch.zeros(16, 16, 72, dtype=torch.int16)}):
            write_toy_shard(self.src, self.tensors | bad)
            with pytest.raises(ValueError):
                qad.inspect_trellis_header(self.src)
        write_toy_shard(self.src, self.tensors | {"p.mul1": torch.tensor(0, dtype=torch.int32)})
        self.refuse()

    def test_existing_extended_bf16_scale_is_read_only(self):
        tensors = self.tensors.copy()
        tensors["p.ext.trellis"] = tensors.pop("p.trellis")
        for key in ("p.suh", "p.svh"):
            tensors[key] = tensors[key].bfloat16()
        write_toy_shard(self.src, tensors)
        leaf = qad.inspect_trellis_header(self.src)["p"]
        assert (leaf.suh_dtype, leaf.svh_dtype) == ("BF16", "BF16")
        self.refuse()

    @pytest.mark.parametrize("index", [100, 220])
    def test_refuse_nonfinite_source_and_preserve_other_destination(self, index):
        self.tensors["p.suh"][index] = math.inf
        write_toy_shard(self.src, self.tensors)
        atomic_bytes(self.dst, b"keep")
        before = self.src.read_bytes()
        with pytest.raises(ValueError, match="non-finite"):
            qad.rewrite_trellis_scales_safetensors(self.src, self.dst, self.updates, **self.opts)
        assert self.dst.read_bytes() == b"keep"
        assert self.src.read_bytes() == before
        assert set(self.root.iterdir()) == {self.src, self.dst}

    def test_corrupt_header_and_overlap(self):
        prefix, _ = spans(self.src)
        good = self.src.read_bytes()
        for raw in (b"short", struct.pack("<Q", 0), struct.pack("<Q", 100_000_001),
                    struct.pack("<Q", 2) + b"{\xff", good + b"extra", good[:-1]):
            atomic_bytes(self.src, raw)
            self.refuse()
        for offsets in ([0, 512], [513, 1025], [-1, 511], [False, 512], [512, 1025]):
            meta = json.loads(prefix[8:])
            meta["p.svh"]["data_offsets"] = offsets
            blob = json.dumps(meta).encode()
            atomic_bytes(self.src, struct.pack("<Q", len(blob)) + blob + good[len(prefix):])
            self.refuse()
        for blob in (b'{"p.suh":{},' + prefix[9:], b" " + prefix[8:], b"{", b'{"__metadata__":{"x":NaN}}',
                     prefix[8:].replace(b'"mock"', b'3'), prefix[8:].replace(b'"I32"', b'[]')):
            atomic_bytes(self.src, struct.pack("<Q", len(blob)) + blob + good[len(prefix):])
            with pytest.raises(ValueError):
                qad.read_safetensors_header(self.src)
            self.refuse()
        atomic_bytes(self.src, struct.pack("<Q", 2) + b"{}")
        with pytest.raises(ValueError):
            qad.read_safetensors_header(self.src)

    def test_detect_staged_corruption_before_replace(self, monkeypatch):
        write = qad._qad_write
        header, old = spans(self.src)
        for target in (header, old["p.trellis"], old["other.weight"], struct.pack("<H", 0x4000) * 150):
            def damage(f, data):
                if data == target:
                    data = data[:-1] + (b"\t" if data == header else bytes([data[-1] ^ 1]))
                write(f, data)

            monkeypatch.setattr(qad, "_qad_write", damage)
            self.refuse()

    def test_refuse_invalid_plans_dimensions_and_norms(self):
        plan = self.opts["balances"]["p"]
        self.refuse(balances={"p": asdict(plan)})
        for field, values in (
            ("alpha", [True, 0, -1, math.inf, math.nan, 10**400]),
            ("lo", [None, True, -math.inf, math.nan]), ("hi", [None, math.inf, math.nan]),
            ("bf16_escalation", [0, None]), ("clamped_u_count", [False, 0.0, 1]),
            ("clamped_v_count", [False, 0.0, 1]), ("max_rel_clamp_err", [False, math.inf, 0.5]),
        ):
            for value in values:
                self.refuse(balances={"p": replace(plan, **{field: value})})
        for dims in (None, 150, (150,), [150, 130, 0], (150.0, 130), (150, True), (257, 130)):
            self.refuse(logical_shapes={"p": dims})
        self.refuse(norm_keys=[None])

    def test_ext_trellis_strict_rate_f16_accepted(self):
        tensors = self.tensors.copy()
        tensors["p.ext.trellis"] = tensors.pop("p.trellis")
        write_toy_shard(self.src, tensors)
        leaf = qad.inspect_trellis_header(self.src)["p"]
        assert leaf.k_bits == 3 and type(leaf.k_bits) is int and leaf.suh_dtype == "F16"
        qad.rewrite_trellis_scales_safetensors(self.src, self.dst, self.updates, **self.opts)
        before, after = spans(self.src), spans(self.dst)
        assert before[0] == after[0]
        assert before[1]["p.ext.trellis"] == after[1]["p.ext.trellis"]
        assert torch.equal(read_toy_shard(self.dst)["p.suh"], self.updates["p.suh"])
        for bad in ({"p.trellis": torch.zeros(16, 16, 72, dtype=torch.int16)},
                    {k: tensors[k].bfloat16() for k in ("p.suh", "p.svh")}):
            write_toy_shard(self.src, self.tensors | bad)
            with pytest.raises(ValueError):
                qad.inspect_trellis_header(self.src)

    def test_existing_view_writes_only_its_own_bytes(self):
        write_toy_shard(self.src, {self.norm: torch.zeros(150)})
        storage = torch.arange(160, dtype=torch.float32)
        for start in (0, 7):
            view = storage[start:start + 150]
            assert view.is_contiguous() and view.storage_offset() == start
            qad.rewrite_trellis_scales_safetensors(self.src, self.dst, {self.norm: view}, norm_keys=[self.norm])
            assert spans(self.dst)[1][self.norm] == struct.pack("<150f", *range(start, start + 150))

    def test_refuse_symlinks_and_nonregular_paths(self):
        original = self.src.read_bytes()
        link = self.root / "link"
        link.symlink_to(self.src)
        directory = self.root / "dir"
        directory.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(directory, target_is_directory=True)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        for src, dst in ((link, self.dst), (self.src, link), (self.src, alias / "out"), (self.src, directory),
                         (fifo, self.dst), (self.src, fifo)):
            with pytest.raises(ValueError):
                qad.rewrite_trellis_scales_safetensors(src, dst, self.updates, **self.opts)
            assert self.src.read_bytes() == original and link.is_symlink() and alias.is_symlink()
            assert set(self.root.iterdir()) == {self.src, link, directory, alias, fifo}
            assert not list(directory.iterdir()) and fifo.is_fifo()


def test_k3_header_only(tmp_path, monkeypatch):
    path = tmp_path / "multi.safetensors"
    tensors = {"embed.trellis": torch.ones(4, 16, dtype=torch.int16)}
    shapes = {"a": (128, 256, "trellis", 3), "b": (256, 128, "trellis", 6),
              "c": (128, 128, "ext.trellis", 4.5), "d": (256, 256, "ext.trellis", 3),
              "e": (128, 128, "ext.trellis", 3.0625)}
    for name, (m, n, suffix, k) in shapes.items():
        tensors[f"{name}.{suffix}"] = torch.ones(m // 16, n // 16, int(16 * k), dtype=torch.int16)
        tensors[name + ".mul1"] = torch.tensor(0, dtype=torch.int32)
        tensors[name + ".suh"] = torch.ones(m, dtype=HALF)
        tensors[name + ".svh"] = torch.ones(n, dtype=HALF)
    write_toy_shard(path, tensors)
    prefix, _ = spans(path)
    reads, stats = [], []
    pread, fstat = os.pread, os.fstat

    def capture(fd, count, offset):
        reads.append((count, offset))
        return pread(fd, count, offset)

    def stat_once(fd):
        stats.append(fd)
        return fstat(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", capture)
        patch.setattr(os, "fstat", stat_once)
        patch.setattr(os, "read", lambda *_: pytest.fail("unexpected read"))
        leaves = qad.inspect_trellis_header(path)
    assert reads == [(8, 0), (len(prefix) - 8, 8)]
    assert len(stats) == 1
    assert leaves.keys() == shapes.keys()
    for name, (m, n, suffix, k) in shapes.items():
        leaf = leaves[name]
        assert (leaf.in_pad, leaf.out_pad, leaf.k_bits) == (m, n, k)
        assert type(leaf.k_bits) is type(k)
        assert (leaf.suh_dtype, leaf.svh_dtype) == ("F16", "F16")
        assert (leaf.suh_shape, leaf.svh_shape) == ((m,), (n,))
        assert leaf.keys == {s: f"{name}.{s}" for s in (suffix, "suh", "svh", "mul1")}


def test_partial_io_and_eof():
    class Partial(BytesIO):
        def read(self, count):
            return super().read(min(count, 2))

        def write(self, data):
            return super().write(data[:2])

    f = Partial()
    qad._qad_write(f, b"12345")
    assert f.getvalue() == b"12345"
    f.seek(0)
    assert qad._qad_read_exact(f, 5, "scale") == b"12345"
    with pytest.raises(ValueError, match="short read at scale"):
        qad._qad_read_exact(f, 1, "scale")
    f.write = lambda _: 0
    with pytest.raises(ValueError, match="short write"):
        qad._qad_write(f, b"6")


def check_fit(tmp_path, moe):
    result = run_toy_qad_step(tmp_path, moe=moe)
    assert result.adapted_loss < result.before_loss
    assert result.reloaded_loss < result.before_loss
    delta = result.adapted - result.reloaded
    rel = float(delta.norm() / result.adapted.norm())
    assert rel < 0.003
    assert float(delta.abs().max()) < 0.005 * float(result.adapted.abs().max())
    receipt = result.receipt
    old_head, old = spans(tmp_path / "initial.safetensors")
    new_head, new = spans(tmp_path / "adapted.safetensors")
    assert old_head == new_head
    assert set(old) == set(new)
    assert len(receipt.per_layer_balance_stats) == (12 if moe else 3)
    frozen = {k: digest(b) for k, b in old.items() if k.endswith((".trellis", ".ext.trellis", ".mul1"))}
    assert any(k.endswith(".trellis") and not k.endswith(".ext.trellis") for k in frozen)
    assert all(any(k.endswith(s) for k in frozen) for s in (".ext.trellis", ".mul1"))
    assert receipt.frozen_trellis_sha256 == frozen
    for k in old:
        if k.endswith((".suh", ".svh", "layernorm.weight")):
            assert old[k] != new[k]
            assert digest(new[k]) == receipt.updated_tensors[k]
        else:
            assert digest(old[k]) == digest(new[k])
            assert digest(new[k]) == receipt.untouched_sha256[k]


def test_dense_qad_and_commit(tmp_path):
    check_fit(tmp_path, False)


def test_moe_qad_and_commit(tmp_path):
    check_fit(tmp_path, True)


def _release_arms(root, *, shared=False):
    arms = {}
    for name, ratio in (("selected", 1.25), ("control", .75)):
        folder = root / ("release" if shared else name)
        folder.mkdir(exist_ok=True)
        shard = folder / f"{name}.safetensors"
        shapes = {"p": (8, 12)}
        write_toy_shard(shard, _toy_tensors(shapes, False))
        arms[name] = shard, shard, {"p": torch.full((12,), ratio)}, shapes
    for folder in root.iterdir():
        (folder / "tokenizer").write_bytes(b"fixed")
        paths = sorted(folder.iterdir(), reverse=True)
        (folder / "SHA256SUMS").write_bytes("".join(
            f"{digest(p.read_bytes()).upper()}  {p.name}\r\n" for p in paths).encode())
    return arms


def _tree(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def _check_release(dst, receipt):
    assert receipt.before_sha256 != receipt.after_sha256 == digest(dst.read_bytes())
    names = sorted((p.name for p in dst.parent.glob("*.safetensors")), reverse=True)
    assert (dst.parent / "SHA256SUMS").read_text().splitlines() == [
        digest(b"fixed").upper() + "  tokenizer", *(f"{digest((dst.parent / n).read_bytes())}  {n}" for n in names)]


@pytest.mark.parametrize("dtype", [HALF, torch.bfloat16, torch.float32, torch.int32])
def test_tensor_bytes_keep_only_the_logical_values(dtype):
    x = torch.arange(-8, 8).reshape(4, 4).to(dtype)
    for view in (x[1, 2], x[1:3], x[1:, ::2].T):
        expected = b"".join(bytes(v.clone().untyped_storage()) for v in view.flatten())
        assert qad._qad_tensor_bytes(view) == expected


def test_refresh_preserves_utf8_names(tmp_path):
    src, dst = tmp_path / "sums", tmp_path / "new"
    src.write_bytes((digest(b"old") + "  modèle\n").encode())
    qad.refresh_checkpoint_sums(src, dst, {"modèle": digest(b"new")})
    assert dst.read_bytes() == (digest(b"new") + "  modèle\n").encode()
    assert qad.read_checkpoint_sums(dst) == {"modèle": digest(b"new")}


@pytest.mark.parametrize("paired", [False, True])
def test_required_source_manifest_is_independent_of_destination(tmp_path, paired):
    arms = _release_arms(tmp_path)
    source = tmp_path / "unlisted"
    source.write_bytes(arms["selected"][0].read_bytes())
    arms["selected"] = (source, *arms["selected"][1:])
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="missing SHA256SUMS at"):
        if paired:
            qad.fit_selected_and_uniform_arms(arms, require_sha256sums=True)
        else:
            qad.fit_output_scales(*arms["selected"], require_sha256sums=True)
    assert _tree(tmp_path) == before


def test_arm_directory_aliases_share_one_stage_and_manifest(tmp_path):
    arms = _release_arms(tmp_path, shared=True)
    src, dst, *args = arms["control"]
    alias = dst.parent / ".." / dst.parent.name
    arms["control"] = (src, alias / dst.name, *args)

    def check_stage(fn, tasks):
        stage, = dst.parent.glob("*.stage")
        assert all(task[1].parent.samefile(stage) for task in tasks)
        return map(fn, tasks)

    receipts = qad.fit_selected_and_uniform_arms(arms, ordered_map=check_stage)
    for name, (_, path, *_) in arms.items():
        _check_release(path, receipts[name])
    link = tmp_path / "link"
    link.symlink_to(dst.parent)
    arms["control"] = (src, link / dst.name, *args)
    with pytest.raises(OSError) as error:
        qad.fit_selected_and_uniform_arms(arms)
    assert error.value.errno == errno.ELOOP


@pytest.mark.parametrize("destination", ["selected", "control", "scratch"])
def test_fit_output_scales_checks_source_and_refreshes_only_the_destination(tmp_path, destination):
    arms = _release_arms(tmp_path)
    src, _, ratios, shapes = arms["selected"]
    before = _tree(src.parent)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    dst = scratch / "copy" if destination == "scratch" else arms[destination][1]
    receipt = qad.fit_output_scales(src, dst, ratios, shapes)
    assert dst.stat().st_mode & 0o777 == 0o644
    assert receipt.before_sha256 == digest(before[Path(src.name)])
    if src != dst:
        assert _tree(src.parent) == before
    if destination == "scratch":
        assert list(scratch.iterdir()) == [dst] and digest(dst.read_bytes()) == receipt.after_sha256
    else:
        _check_release(dst, receipt)


@pytest.mark.parametrize("shared", [False, True])
def test_both_release_arms_publish_verified_checksums_before_the_pair(tmp_path, monkeypatch, shared):
    arms = _release_arms(tmp_path, shared=shared)
    replace = os.replace
    calls = []

    def publish(source, target, **kwargs):
        if Path(target).name == "SHA256SUMS":
            calls.append(target)
        if str(target).endswith(".pair.json"):
            for name, entry in json.loads(source.read_bytes()).items():
                dst = arms[name][1]
                assert (target.parent / entry["path"]).resolve() == dst
                assert entry["sha256"] == digest(dst.read_bytes())
                assert f"{entry['sha256']}  {dst.name}" in (dst.parent / "SHA256SUMS").read_text().splitlines()
        replace(source, target, **kwargs)

    monkeypatch.setattr(os, "replace", publish)
    receipts = qad.fit_selected_and_uniform_arms(arms, require_sha256sums=True)
    assert calls == sorted({arm[1].parent / "SHA256SUMS" for arm in arms.values()})
    for name, (_, dst, *_) in arms.items():
        _check_release(dst, receipts[name])
    pair, = tmp_path.rglob("*.pair.json")
    assert json.loads(pair.read_bytes()).keys() == arms.keys()


@pytest.mark.parametrize("failure", ["single", "control", "second_sums", "pair", "interrupt"])
def test_release_rename_failure_restores_every_byte_and_removes_stages(tmp_path, monkeypatch, failure):
    arms = _release_arms(tmp_path)
    selected, control = (arm[1] for arm in arms.values())
    target = {"single": selected.parent / "SHA256SUMS", "control": control,
              "second_sums": selected.parent / "SHA256SUMS", "interrupt": control,
              "pair": selected.with_name(f".{selected.name}.pair.json")}[failure]
    before, replace = _tree(tmp_path), os.replace

    def fail(source, dst, **kwargs):
        if dst == target and (failure != "interrupt" or not str(source).endswith(".old")):
            if failure == "interrupt":
                replace(source, dst, **kwargs)
            raise OSError("rename failure")
        replace(source, dst, **kwargs)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="rename failure"):
        if failure == "single":
            qad.fit_output_scales(*arms["selected"])
        else:
            qad.fit_selected_and_uniform_arms(arms)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("mode", ["single", "scratch", "pair"])
@pytest.mark.parametrize("corrupt", ["shard", "digest"])
def test_bad_source_never_publishes(tmp_path, mode, corrupt):
    arms = _release_arms(tmp_path)
    src, _, ratios, shapes = arms["selected"]
    if corrupt == "shard":
        raw = src.read_bytes()
        src.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    else:
        (src.parent / "SHA256SUMS").write_text("0" * 64 + "  " + src.name + "\n")
    dst = tmp_path / "copy" if mode == "scratch" else arms["control"][1]
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        if mode == "pair":
            qad.fit_selected_and_uniform_arms(arms)
        else:
            qad.fit_output_scales(src, dst, ratios, shapes)
    assert _tree(tmp_path) == before


def test_release_rechecks_the_source_pin_after_the_workers_return(tmp_path):
    arms = _release_arms(tmp_path, shared=True)
    before = _tree(tmp_path)

    def wrong_pin(fn, tasks):
        results = list(map(fn, tasks))
        name, staged, receipt = results[1]
        results[1] = name, staged, replace(receipt, before_sha256="0" * 64)
        return results

    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        qad.fit_selected_and_uniform_arms(arms, ordered_map=wrong_pin)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("scratch", [False, True, "no manifests"])
def test_bad_reload_preserves_the_old_destination(tmp_path, monkeypatch, scratch):
    arms = _release_arms(tmp_path)
    src, _, ratios, shapes = arms["selected"]
    dst = tmp_path / "old" if scratch else arms["control"][1]
    if scratch == "no manifests":
        (src.parent / "SHA256SUMS").unlink()
    dst.write_bytes(b"old")
    before, rewrite = _tree(tmp_path), qad.rewrite_trellis_scales_safetensors

    def damage(*args, **kwargs):
        receipt = rewrite(*args, **kwargs)
        path = args[1]
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        return receipt

    monkeypatch.setattr(qad, "rewrite_trellis_scales_safetensors", damage)
    with pytest.raises(ValueError, match="reloaded bytes differ"):
        qad.fit_output_scales(src, dst, ratios, shapes)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("fault", ["malformed", "utf8", "symlink", "dangling", "directory", "fifo", "unlisted", "missing"])
@pytest.mark.parametrize("paired", [False, True])
def test_invalid_release_stops_before_any_fit(tmp_path, monkeypatch, fault, paired):
    arms = _release_arms(tmp_path)
    src, _, ratios, shapes = arms["selected"]
    dst = arms["control"][1]
    sums = dst.parent / "SHA256SUMS"
    saved = sums.rename(tmp_path / "valid")
    if fault == "directory":
        sums.mkdir()
    elif fault == "fifo":
        os.mkfifo(sums)
    elif fault in ("symlink", "dangling"):
        sums.symlink_to(saved if fault == "symlink" else tmp_path / "absent")
    elif fault != "missing":
        sums.write_bytes({"malformed": b"bad", "utf8": b"\xff", "unlisted": b"a" * 64 + b"  other\n"}[fault])
    monkeypatch.setattr(qad, "_rewrite_output_scales", lambda *a: pytest.fail("unexpected fit"))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        if paired:
            qad.fit_selected_and_uniform_arms(arms, require_sha256sums=fault == "missing",
                                               ordered_map=lambda *a: pytest.fail("submitted arms"))
        else:
            qad.fit_output_scales(src, dst, ratios, shapes, require_sha256sums=fault == "missing")
    assert not list(tmp_path.rglob(".*"))


def test_scratch_fits_need_no_manifest_and_refuse_non_boolean_flags(tmp_path):
    arms = _release_arms(tmp_path)
    for src, *_ in arms.values():
        (src.parent / "SHA256SUMS").unlink()
    for fit, args in ((qad.fit_output_scales, arms["selected"]), (qad.fit_selected_and_uniform_arms, (arms,))):
        with pytest.raises(ValueError, match="require_sha256sums"):
            fit(*args, require_sha256sums=0)
        fit(*args)
    assert not list(tmp_path.rglob("SHA256SUMS"))


def test_committed_pair_does_not_report_cleanup_as_a_failed_fit(tmp_path, monkeypatch):
    arms = _release_arms(tmp_path, shared=True)
    unlink, flock = Path.unlink, qad.fcntl.flock

    def cleanup(path, **kwargs):
        if path.suffix == ".old":
            raise OSError("obsolete link")
        assert path.suffix != ".pending"
        unlink(path, **kwargs)

    def lock(fd, flags):
        assert flags != qad.fcntl.LOCK_EX
        flock(fd, flags)

    monkeypatch.setattr(Path, "unlink", cleanup)
    monkeypatch.setattr(qad.fcntl, "flock", lock)
    receipts = qad.fit_selected_and_uniform_arms(arms)
    pair, = tmp_path.rglob("*.pair.json")
    for name, entry in json.loads(pair.read_bytes()).items():
        _check_release(pair.parent / entry["path"], receipts[name])
        assert entry["sha256"] == receipts[name].after_sha256
