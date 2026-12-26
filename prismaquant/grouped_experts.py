"""The SiLU-gated Transformers expert block as grouped GEMMs, forward and backward, with optional taps.

Rows run in (expert, slot, token) order, the eager expert loop's order, so each expert's rows
are the eager loop's rows. On CUDA the GEMM is ``prismaquant.kernels.triton_grouped.grouped_mm``,
which needs no host synchronization (``torch.nn.functional.grouped_mm`` copies its offsets to the
host on sm121). On CPU it is one matmul per group. Expert ids at or past the expert
count (expert-parallel sentinels) contribute nothing.

``experts(module, hidden, ids, weights, record=None)``: with a ``record`` dict, the forward stores
``rows`` (the token of each sorted row), ``ends`` (per-expert row ends) and each projection's input
rows, and returns two zero ``taps`` whose gradients are the gate/up and down outputs' cotangents.
"""
from functools import cache
import math


def _gemm(a, b, *, offs, rows=None, scale=None):
    """Grouped ``a[rows] * scale`` by ``b``; on CUDA the gather and the scale happen inside the GEMM's loads."""
    import os
    if a.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
        from .kernels.triton_grouped import grouped_mm as kernel
        return kernel(a, b, offs=offs, rows=rows, scale=scale)
    # The CPU reference (tests, development): one matmul per group; rows past the last end stay zero.
    if rows is not None:
        a = a[rows] if scale is None else a[rows] * scale.unsqueeze(-1)
    out = a.new_zeros(len(a), b.shape[-1])
    start = 0
    for group, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = a[start:end] @ b[group]
        start = end
    return out


def expert_rows(ids, experts):
    """(token, pair, ends, inverse) for (token, slot) pairs ordered by expert, then slot, then token."""
    import torch
    tokens, slots = ids.shape
    flat = ids.T.reshape(-1)
    order = torch.sort(flat, stable=True).indices
    ends = torch.searchsorted(flat[order], torch.arange(experts, device=flat.device, dtype=flat.dtype), right=True)
    pairs = order % tokens * slots + order // tokens
    inverse = torch.empty_like(pairs).index_copy_(0, pairs, torch.arange(len(pairs), device=pairs.device))
    return order % tokens, pairs, ends.int(), inverse


@cache
def _function():
    import torch
    from torch.nn import functional as F

    with torch.inference_mode(False), torch.enable_grad():
        boundary = torch.tensor(1.0, device="cpu", dtype=torch.float32, requires_grad=True)
        boundary.clamp(max=1.0).backward()
    clipped = torch.gt if boundary.grad.item() else torch.ge

    def branches(gate, up, limit, pre):
        if limit:
            return gate.float().clamp(max=limit), up.float().clamp(-limit, limit)
        return (gate.float(), up.float()) if pre else (gate, up)

    class Experts(torch.autograd.Function):
        @staticmethod
        def forward(up_w, down_w, hidden, ids, weights, record, limit, pre, *taps):
            tokens, pairs, ends, inverse = expert_rows(ids, up_w.shape[0])
            gate, up = _gemm(hidden, up_w.transpose(-2, -1), offs=ends, rows=tokens).chunk(2, -1)
            gate, up = branches(gate, up, limit, pre)
            mid = F.silu(gate) * up
            routed = weights.reshape(-1)[pairs].unsqueeze(-1)
            mid = (routed * mid if pre else mid).to(hidden.dtype)
            out = _gemm(mid, down_w.transpose(-2, -1), offs=ends)
            if record is not None:
                record.update(rows=tokens, ends=ends, gate_up_proj=hidden[tokens], down_proj=mid)
            weighted = out if pre else out * routed.to(out.dtype)
            result = weighted[inverse].view(*ids.shape, -1).float().sum(-2)
            return result if pre else result.to(hidden.dtype)

        @staticmethod
        def setup_context(ctx, inputs, output):
            up_w, down_w, hidden, ids, weights, _, ctx.limit, ctx.pre, *taps = inputs
            ctx.taps = len(taps)
            ctx.save_for_backward(up_w, down_w, hidden, ids, weights)

        @staticmethod
        def backward(ctx, grad):
            up_w, down_w, hidden, ids, weights = ctx.saved_tensors
            tokens, pairs, ends, inverse = expert_rows(ids, up_w.shape[0])
            gate, up = _gemm(hidden, up_w.transpose(-2, -1), offs=ends, rows=tokens).chunk(2, -1)
            gate_c, up_c = branches(gate, up, ctx.limit, ctx.pre)
            act = F.silu(gate_c)
            grad = grad.to(up_w.dtype)
            routed = weights.reshape(-1)[pairs]
            scale = None if ctx.pre else routed.to(grad.dtype)
            down = grad[tokens] if ctx.taps else None
            if ctx.taps and scale is not None:
                down = down * scale.unsqueeze(-1)
            mid = (_gemm(down, down_w, offs=ends) if ctx.taps
                   else _gemm(grad, down_w, offs=ends, rows=tokens, scale=scale))
            if ctx.pre:
                d_mid = mid.float()
                mid = d_mid * routed.unsqueeze(-1)
            dg = torch.ops.aten.silu_backward(mid * up_c, gate_c)
            du = mid * act
            if ctx.limit:
                dg = dg.masked_fill(clipped(gate.float(), ctx.limit), 0)
                du = du.masked_fill(clipped(up.float().abs(), ctx.limit), 0)
            gate_up = torch.cat([dg, du], -1).to(up_w.dtype)
            d_hidden = d_weights = None
            if ctx.needs_input_grad[2]:
                d_hidden = _gemm(gate_up, up_w, offs=ends)[inverse].view(*ids.shape, -1).float().sum(-2)
                d_hidden = d_hidden.to(hidden.dtype)
            if ctx.needs_input_grad[4]:
                if ctx.pre:
                    product = d_mid * (act * up_c)
                else:
                    out = _gemm((act * up_c).to(hidden.dtype), down_w.transpose(-2, -1), offs=ends)
                    product = out.float() * grad[tokens].float()
                d_weights = product.sum(-1)[inverse].view(ids.shape).to(weights.dtype)
            return None, None, d_hidden, None, d_weights, None, None, None, *(gate_up, down)[:ctx.taps]

    return Experts


def experts(module, hidden, ids, weights, record=None):
    import torch
    if module.gate_up_proj.requires_grad or module.down_proj.requires_grad:
        raise ValueError("grouped experts take frozen weights")
    hidden = hidden.to(module.gate_up_proj.dtype)
    taps = ()
    if record is not None:
        options = dict(device=hidden.device, dtype=hidden.dtype, requires_grad=True)
        taps = tuple(torch.zeros(ids.numel(), getattr(module, p).shape[-2], **options) for p in ("gate_up_proj", "down_proj"))
        record["taps"] = taps
    return _function().apply(module.gate_up_proj, module.down_proj, hidden, ids, weights, record,
                             getattr(module, "swiglu_limit", None), bool(getattr(module, "pre_down_routing_weight", False)), *taps)


def silu_activation(fn):
    import torch
    from transformers.activations import SiLUActivation

    return isinstance(fn, (SiLUActivation, torch.nn.SiLU))


def supports(module):
    """A frozen SiLU-gated concatenated expert stack without bias or transposed weights."""
    from transformers.integrations import moe
    limit = getattr(module, "swiglu_limit", None)
    return (getattr(module, "has_gate", None) is True and getattr(module, "has_bias", None) is False
            and getattr(module, "is_transposed", None) is False and getattr(module, "is_concatenated", None) is True
            and getattr(type(module), "_apply_gate", None) is moe._default_apply_gate
            and silu_activation(getattr(module, "act_fn", None))
            and (limit is None or type(limit) in (int, float) and 0 <= limit < math.inf)
            and type(getattr(module, "pre_down_routing_weight", False)) is bool
            and all(getattr(getattr(module, name, None), "ndim", None) == 3 for name in ("gate_up_proj", "down_proj")))


IMPLEMENTATION = "prismaquant_grouped"


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return experts(self, hidden_states, top_k_index, top_k_weights)


def use(model):
    """Run every expert stack of ``model`` through this block. A campaign property: its traces, Hessians
    and Stage 1 must share it, because the grouped and eager forwards round differently."""
    from transformers.integrations import moe
    moe.ALL_EXPERTS_FUNCTIONS[IMPLEMENTATION] = _experts_forward
    stacks = [m for m in model.modules() if getattr(m, "has_gate", None) is not None]
    if not all(map(supports, stacks)):  # a model without expert stacks has nothing to replace
        raise ValueError("the grouped expert block supports only frozen SiLU-gated concatenated stacks")
    for stack in stacks:
        stack.config._experts_implementation = IMPLEMENTATION
    return model


def active(module):
    return getattr(getattr(module, "config", None), "_experts_implementation", None) == IMPLEMENTATION
