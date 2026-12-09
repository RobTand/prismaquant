"""The grouped expert GEMM and expert block against per-expert matmuls and the eager loop.

The kernels are ``@triton.jit`` functions defined at import, so the module skips where
Triton is not installed (hosted CPU CI); the numerics tests run on CUDA.
"""
import pytest
import torch

pytest.importorskip("triton", reason="prismaquant.kernels.triton_grouped defines its kernels with Triton at import")

from prismaquant import grouped_experts  # noqa: E402
from prismaquant.kernels import triton_grouped as tg  # noqa: E402

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="the grouped kernel runs on CUDA")
TOLERANCE = {torch.float32: 1e-5, torch.bfloat16: 1e-2}


def reference(a, b, ends):
    starts = [0, *ends[:-1]]
    rows = [a[s:e].double() @ b[g].double() for g, (s, e) in enumerate(zip(starts, ends))]
    return torch.cat(rows) if rows else a.new_zeros(0, b.shape[-1]).double()


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ends", [[3, 3, 7, 10], [0, 64, 65, 200], [0, 0, 2, 2]])
def test_grouped_mm_matches_per_group_matmuls_with_any_weight_stride(dtype, ends):
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(ends[-1] + 5, 40, generator=g, device="cuda").to(dtype)
    w = torch.randn(4, 70, 40, generator=g, device="cuda").to(dtype)
    offs = torch.tensor(ends, dtype=torch.int32, device="cuda")
    got = tg.grouped_mm(a, w.transpose(-2, -1), offs=offs)
    want = reference(a, w.transpose(-2, -1), ends)
    assert not got[ends[-1]:].any(), "rows past the last end must stay zero"
    assert ((got[:ends[-1]].double() - want).norm() / want.norm().clamp_min(1e-30)) < TOLERANCE[dtype]


@CUDA
def test_grouped_mm_reads_strided_rows_and_scale():
    g = torch.Generator(device="cuda").manual_seed(2)
    a, w = torch.randn(4, 32, generator=g, device="cuda"), torch.randn(1, 32, 16, generator=g, device="cuda")
    rows = torch.tensor([1, 1, 0, 1], device="cuda")[::2]
    scale = torch.tensor([2.0, 0.0, 3.0, 0.0], device="cuda")[::2]
    got = tg.grouped_mm(a, w, offs=torch.tensor([2], dtype=torch.int32, device="cuda"), rows=rows, scale=scale)
    torch.testing.assert_close(got, (a[[1, 0]] * torch.tensor([[2.0], [3.0]], device="cuda")) @ w[0])


@CUDA
def test_grouped_mm_addresses_an_expert_past_two_to_the_31_elements():
    # An int32 stride whose product with the expert index passes 2**31: expert 2 of a 2**30-element stride.
    k, n, stride = 16, 32, 2**30
    storage = torch.zeros(2 * stride + k * n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(k, n, device="cuda").bfloat16()
    storage[2 * stride:] = w.flatten()
    a = torch.randn(3, k, device="cuda").bfloat16()
    got = tg.grouped_mm(a, storage.as_strided((3, k, n), (stride, n, 1)),
                        offs=torch.tensor([0, 0, 3], dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(got.float(), a.float() @ w.float(), rtol=1e-2, atol=1e-2)


@CUDA
def test_grouped_mm_addresses_a_k_row_past_two_to_the_31_elements():
    # A permuted stack: K rows 2**21 elements apart, so row 1024 starts past 2**31.
    k, n, stride = 1040, 16, 2**21
    storage = torch.zeros((k - 1) * stride + n, device="cuda", dtype=torch.bfloat16)
    b = storage.as_strided((1, k, n), (k * stride, stride, 1))
    w = torch.randn(k, n, device="cuda").bfloat16()
    b[0] = w
    a = torch.randn(3, k, device="cuda").bfloat16()
    got = tg.grouped_mm(a, b, offs=torch.tensor([3], dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(got.float(), a.float() @ w.float(), rtol=1e-2, atol=1e-2)


def tiny_experts(dtype):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextExperts
    from types import SimpleNamespace
    config = SimpleNamespace(num_experts=8, moe_intermediate_size=32, hidden_size=64, hidden_act="silu",
                             _experts_implementation="eager")
    with torch.random.fork_rng(devices=["cuda"]):
        torch.manual_seed(3)
        module = Qwen4ExpTextExperts(config).cuda()
        torch.nn.init.normal_(module.gate_up_proj, std=0.1)
        torch.nn.init.normal_(module.down_proj, std=0.1)
    return module.to(dtype).requires_grad_(False)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_expert_block_matches_the_eager_loop_forward_and_backward(dtype):
    module = tiny_experts(dtype)
    g = torch.Generator(device="cuda").manual_seed(5)
    ids = torch.stack([torch.randperm(7, generator=g, device="cuda")[:4] for _ in range(33)])
    ids[ids == 3] = 7  # expert 3 receives no row
    hidden = torch.randn(33, 64, generator=g, device="cuda").to(dtype).requires_grad_(True)
    weights = torch.rand(33, 4, generator=g, device="cuda").to(dtype).requires_grad_(True)
    cotangent = torch.randn(33, 64, generator=g, device="cuda").to(dtype)
    eager = module(hidden, ids, weights)
    want = torch.autograd.grad(eager, [hidden, weights], cotangent)
    grouped = grouped_experts.experts(module, hidden, ids, weights)
    got = torch.autograd.grad(grouped, [hidden, weights], cotangent)
    for x, y in ((grouped, eager), *zip(got, want)):
        assert ((x.double() - y.double()).norm() / y.double().norm()) < TOLERANCE[dtype]


@CUDA
def test_sentinel_experts_add_nothing():
    module = tiny_experts(torch.float32)
    ids = torch.tensor([[0, 8], [8, 1], [2, 3]], device="cuda")
    hidden = torch.randn(3, 64, device="cuda", requires_grad=True)
    weights = torch.rand(3, 2, device="cuda", requires_grad=True)
    kept = ids.clone()
    kept[ids == 8] = 0
    masked = weights * (ids < 8)
    out = grouped_experts.experts(module, hidden, ids, weights)
    torch.testing.assert_close(out, grouped_experts.experts(module, hidden, kept, masked.detach()), rtol=1e-6, atol=1e-6)
    d_hidden, d_weights = torch.autograd.grad(out.sum(), [hidden, weights])
    assert torch.isfinite(d_hidden).all() and not d_weights[ids == 8].any()


@CUDA
def test_graph_capture_needs_no_host_synchronization():
    module = tiny_experts(torch.bfloat16)
    ids = torch.randint(0, 8, (64, 4), device="cuda")
    hidden = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(64, 4, device="cuda", dtype=torch.bfloat16)
    expected = grouped_experts.experts(module, hidden, ids, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        grouped_experts.experts(module, hidden, ids, weights)
        with torch.cuda.graph(graph, stream=stream):
            captured = grouped_experts.experts(module, hidden, ids, weights)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected)
