"""Differentiable text prefill for the DeepSeek V4.1 Flash 1214 checkpoint."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
from sympy import nextprime
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutput

from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        h = x.float()
        return (self.weight * (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps))).to(x.dtype)


def _token_map(backend, expected):
    from tokenizers import Regex, normalizers as n

    sentinel = "\ue000"
    normalize = n.Sequence([
        n.NFKC(), n.NFD(), n.StripAccents(), n.Lowercase(), n.Replace(Regex(r"[ \t\r\n]+"), " "),
        n.Replace(Regex("^ $"), sentinel), n.Strip(), n.Replace(sentinel, " "),
    ])
    keys, ids = {}, []
    for i in range(backend.get_vocab_size()):
        text = backend.decode([i], skip_special_tokens=False)
        key = backend.id_to_token(i) if "\ufffd" in text else normalize.normalize_str(text) or text
        ids.append(keys.setdefault(key, len(keys)))
    if len(keys) != expected:
        raise ValueError(f"Engram compressed vocabulary has {len(keys)} entries, expected {expected}")
    return ids


class NgramHash(nn.Module):
    def __init__(self, c, tokenizer):
        super().__init__()
        from tokenizers import Tokenizer

        backend = (Tokenizer.from_file(str(Path(c.name_or_path) / "tokenizer.json")) if tokenizer is None
                   else getattr(tokenizer, "backend_tokenizer", tokenizer))
        ids = _token_map(backend, c.engram_compressed_vocab_size)
        self.pad = ids[c.engram_pad_token_id]
        self.size = c.engram_max_ngram_size
        prime = c.engram_vocab_size - 1
        primes, multipliers = [], []
        bound = max(1, np.iinfo(np.int64).max // c.engram_compressed_vocab_size // 2)
        for layer, rows in zip(c.engram_layer_ids, c.engram_num_embeddings, strict=True):
            sizes = []
            for _ in range((self.size - 1) * c.engram_n_heads):
                prime = int(nextprime(prime))
                sizes.append(prime)
            if sum(sizes) != rows:
                raise ValueError(f"Engram layer {layer} needs {sum(sizes)} rows, got {rows}")
            primes.append(sizes)
            rng = np.random.default_rng(10007 * layer)
            multipliers.append(rng.integers(0, bound, size=self.size, dtype=np.int64) * 2 + 1)
        buckets = torch.tensor(primes, device="cpu")
        self.register_buffer("primes", buckets.unflatten(1, (self.size - 1, -1)), persistent=False)
        self.register_buffer("offsets", buckets.cumsum(1) - buckets, persistent=False)
        self.register_buffer("multipliers", torch.from_numpy(np.stack(multipliers)), persistent=False)
        self.register_buffer("token_map", torch.tensor(ids, device="cpu"), persistent=False)

    def forward(self, input_ids, mask=None):
        if self.token_map.device != input_ids.device:
            self.to(input_ids.device)
        tokens = self.token_map[input_ids]
        if mask is not None:
            tokens = tokens.masked_fill(~mask, -1)
        history = F.pad(tokens, (self.size - 1, 0), value=-1).unfold(1, self.size, 1).flip(-1)
        history = history.masked_fill((history == -1).cumsum(-1) > 0, self.pad)
        products = (history.unsqueeze(2) * self.multipliers).unbind(-1)
        rolling, hashes = products[0], []
        for product, moduli in zip(products[1:], self.primes.unbind(1), strict=True):
            rolling = rolling ^ product
            hashes.append(rolling.unsqueeze(-1) % moduli)
        return torch.cat(hashes, -1) + self.offsets


class Engram(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.eps = c.rms_norm_eps
        self.index = c.engram_layer_ids.index(layer)
        self.embed = nn.Embedding(c.engram_num_embeddings[self.index], c.engram_head_dim)
        cols = (c.engram_max_ngram_size - 1) * c.engram_n_heads
        self.wkv = nn.Linear(cols * c.engram_head_dim, (c.hc_mult + 1) * c.hidden_size, bias=False)
        self.q_weight = nn.Parameter(torch.ones(c.hc_mult, c.hidden_size))
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))

    def forward(self, x, hash_ids, mask=None):
        h = x.float()
        dim = h.size(-1)
        kv = self.wkv(self.embed(hash_ids).flatten(-2))
        k = kv[..., :-dim].float().view_as(h)
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(k.square().mean(-1) + self.eps)
        dot = (h * (self.q_weight.float() * self.k_weight.float()) * k).sum(-1) * rstd * dim**-0.5
        gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
        if mask is not None:
            gate = gate.masked_fill(~mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * kv[..., -dim:].float().unsqueeze(-2)).to(x.dtype)


def _swiglu(gate, up, limit):
    gate, up = gate.float(), up.float()
    if limit:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return F.silu(gate) * up


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.weight = nn.Parameter(torch.empty(c.n_routed_experts, c.hidden_size).normal_(std=c.initializer_range))
        self.bias = nn.Parameter(torch.zeros(c.n_routed_experts, dtype=torch.float32))
        self.bias_vl = nn.Parameter(torch.zeros_like(self.bias)) if c.vision_enabled else None

    def forward(self, x, image_mask=None):
        c = self.config
        scores = F.softplus(F.linear(x.float(), self.weight.float()) / getattr(c, "gate_temp", 1.)).sqrt()
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            bias = torch.where(image_mask.reshape(-1, 1), self.bias_vl, bias)
        ids = (scores + bias).topk(c.num_experts_per_tok, dim=-1).indices
        weights = scores.gather(1, ids)
        if c.norm_topk_prob and c.num_experts_per_tok > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * c.routed_scaling_factor, ids


@use_experts_implementation
class DeepseekV41Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        e, i, h = config.n_routed_experts, config.moe_intermediate_size, config.hidden_size
        self.num_experts = e
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * i, h))
        self.down_proj = nn.Parameter(torch.empty(e, h, i))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)
        self.swiglu_limit = config.swiglu_limit
        self.pre_down_routing_weight = True
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states, dtype=torch.float32)
        for i in range(self.num_experts):
            slot, token = torch.where(top_k_index.T == i)
            if token.numel():
                gate, up = F.linear(hidden_states[token], self.gate_up_proj[i]).chunk(2, -1)
                mid = top_k_weights[token, slot, None] * _swiglu(gate, up, self.swiglu_limit)
                out = F.linear(mid.to(hidden_states.dtype), self.down_proj[i])
                result.index_add_(0, token, out.float())
        return result


class SharedExpert(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c.hidden_size, c.moe_intermediate_size, bias=False)
        self.w3 = nn.Linear(c.hidden_size, c.moe_intermediate_size, bias=False)
        self.w2 = nn.Linear(c.moe_intermediate_size, c.hidden_size, bias=False)
        self.limit = c.swiglu_limit

    def forward(self, x):
        return self.w2(_swiglu(self.w1(x), self.w3(x), self.limit).to(x.dtype))


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = Gate(c)
        self.experts = DeepseekV41Experts(c)
        self.shared_experts = SharedExpert(c)

    def forward(self, hidden, image_mask):
        x = hidden.flatten(0, 1)
        weights, ids = self.gate(x, image_mask)
        return (self.experts(x, ids, weights) + self.shared_experts(x)).to(x.dtype).view_as(hidden)


def _qdq(x, *, fp4=False, block=32):
    """1214 activation round trip. Use a straight-through gradient for the discrete cast."""
    groups = F.pad(x.detach().float(), (0, -x.size(-1) % block)).unflatten(-1, (-1, block))
    amax = groups.abs().amax(-1, keepdim=True)
    if block == 16:
        scale = (amax.clamp_min(6 * 2**-9) / 6).clamp_max(448).to(torch.float8_e4m3fn).float()
    else:
        raw = amax.clamp_min(6 * 2**-126 if fp4 else 1e-4) * (1 / (6 if fp4 else 448))
        mantissa, exponent = torch.frexp(raw)
        scale = torch.ldexp(torch.ones_like(raw), exponent - (mantissa == 0.5).int())
    values = groups / scale
    if fp4:
        # E2M1 spacing is 0.5, 1 and 2 in successive binades. Round ties to even.
        magnitude = values.abs()
        step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1., 2.))
        rounded = ((values / step).round() * step).clamp(-6, 6)
    else:
        rounded = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    y = (rounded * scale).flatten(-2)[..., :x.size(-1)].to(x.dtype)
    return y + (x - x.detach()) if x.requires_grad else y


def _frequencies(c, length, device, compressed):
    dim = c.qk_rope_head_dim
    base = c.compress_rope_theta if compressed else c.rope_theta
    steps = torch.arange(dim // 2, device=device, dtype=torch.float32)
    freq = 1 / (base ** (steps * 2 / dim))
    rope = c.rope_scaling or {}
    if compressed and rope.get("rope_type", rope.get("type")) == "yarn":
        def correction(rotations):
            cycles = rope["original_max_position_embeddings"] / (rotations * 2 * math.pi)
            return dim * math.log(cycles) / (2 * math.log(base))

        low = max(math.floor(correction(rope.get("beta_fast", 32))), 0)
        high = min(math.ceil(correction(rope.get("beta_slow", 1))), dim - 1)
        smooth = 1 - ((steps - low) / max(high - low, 1e-3)).clamp(0, 1)
        freq = freq / rope["factor"] * (1 - smooth) + freq * smooth
    angles = torch.outer(torch.arange(length, device=device), freq)
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(x, freqs):
    prefix, tail = x.split([x.size(-1) - 2 * freqs.size(-1), 2 * freqs.size(-1)], -1)
    pairs = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
    rotated = pairs * (freqs[:, None] if x.ndim == 4 else freqs)
    return torch.cat((prefix, torch.view_as_real(rotated).flatten(-2).to(x.dtype)), -1)


@dataclass(frozen=True)
class AttentionState:
    compress_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


class Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.ratio = ratio
        self.norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.wkv = nn.Linear(c.hidden_size, c.head_dim, bias=False, dtype=torch.float32 if ratio > 1 else None)
        if ratio > 1:
            self.wgate = nn.Linear(c.hidden_size, c.head_dim, bias=False, dtype=torch.float32)

    def forward(self, x):
        if self.ratio == 1:
            return self.norm(self.wkv(x))
        count = x.size(1) // self.ratio
        h = x[:, :count * self.ratio].float().unflatten(1, (count, self.ratio))
        kv = self.wkv(h) * self.wgate(h).softmax(2)
        return self.norm(kv.sum(2).to(x.dtype))


def select_candidate_blocks(scores, lengths, count, size):
    width = scores.size(-1)
    blocks = F.pad(scores, (0, -width % size), value=-torch.inf).unflatten(-1, (-1, size)).amax(-1)
    last = (lengths - 1) // size
    blocks.masked_fill_(torch.arange(blocks.size(-1), device=scores.device) == last, torch.inf)
    top = blocks.topk(min(count, blocks.size(-1)))
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(size, -1)[..., :width]


class Indexer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.config, self.layer = c, layer
        self.owns_k = layer in c.kv_source_layer_ids
        self.wq_b = nn.Linear(c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(c.hidden_size, c.index_n_heads, bias=False)
        if self.owns_k:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = RMSNorm(c.index_head_dim, c.rms_norm_eps)

    def forward(self, x, qr, latent, freqs, state):
        c, length = self.config, x.size(1)
        ratio = c.compress_ratios[self.layer]
        if self.owns_k:
            k = self.k_norm(self.wk(latent))
            state = replace(state, index_k=_qdq(_rotate(k, freqs[:k.size(1) * ratio:ratio]), fp4=True))
        q = self.wq_b(qr).unflatten(-1, (c.index_n_heads, c.index_head_dim))
        q = _qdq(_rotate(q, freqs), fp4=True)
        weights = self.weights_proj(x) * (c.index_head_dim**-0.5 * c.index_n_heads**-0.5)
        scores = torch.einsum("bshd,btd->bsht", q, state.index_k)
        scores = (scores.relu() * weights.unsqueeze(-1)).sum(2)
        lengths = (torch.arange(1, length + 1, device=x.device) // ratio).unsqueeze(-1)
        scores.masked_fill_(torch.arange(length // ratio, device=x.device) >= lengths, -torch.inf)
        if self.layer == c.candidate_source_layer_id:
            state = replace(state, candidates=select_candidate_blocks(
                scores, lengths, c.candidate_topk_blocks, c.candidate_block_size))
        elif 0 <= c.candidate_source_layer_id < self.layer:
            scores.masked_fill_(~state.candidates, -torch.inf)
        top = scores.topk(min(c.index_topk, length // ratio), sorted=False).indices.sort().values
        return replace(state, topk_idxs=torch.where(top < lengths, top + length, -1))


def _sparse_attn(q, kv, sink, ids):
    """Accumulate the reference kernel's 64-key tiles with a running softmax."""
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    peak = q.new_full(q.shape[:-1], -1e30, dtype=torch.float32)
    total = out = 0
    for block in ids.split(64, -1):
        rows = kv[batch, block.clamp_min(0)].float()
        scores = (q.float() @ rows.transpose(-1, -2)) * q.size(-1)**-0.5
        scores.masked_fill_(block.unsqueeze(-2) < 0, -torch.inf)
        new_peak = torch.maximum(peak, scores.amax(-1))
        factor = (peak - new_peak).exp()
        peak = new_peak
        terms = (scores - peak.unsqueeze(-1)).exp()
        total = total * factor + terms.sum(-1)
        out = out * factor.unsqueeze(-1) + terms.to(q.dtype).float() @ rows
    return (out / (total + (sink.float() - peak).exp()).unsqueeze(-1)).to(q.dtype)


class DeepseekV41GroupedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, n_groups: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.n_groups = int(n_groups)

    def forward(self, x):
        weight = self.weight.view(x.size(-2), -1, x.size(-1))
        return torch.einsum("bsgd,grd->bsgr", x, weight)


class Attention(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.config, self.ratio = c, c.compress_ratios[layer]
        h, d = c.hidden_size, c.head_dim
        self.attn_sink = nn.Parameter(torch.zeros(c.num_attention_heads, dtype=torch.float32))
        self.wq_a = nn.Linear(h, c.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(c.q_lora_rank, c.rms_norm_eps)
        self.wq_b = nn.Linear(c.q_lora_rank, c.num_attention_heads * d, bias=False)
        self.wkv = nn.Linear(h, d, bias=False)
        self.kv_norm = RMSNorm(d, c.rms_norm_eps)
        self.wo_a = DeepseekV41GroupedLinear(c.num_attention_heads * d // c.o_groups, c.o_groups * c.o_lora_rank, c.o_groups)
        self.wo_b = nn.Linear(c.o_groups * c.o_lora_rank, h, bias=False)
        self.compressor = Compressor(c, self.ratio) if layer in c.kv_source_layer_ids else None
        self.indexer = Indexer(c, layer) if layer in c.index_source_layer_ids else None

    def forward(self, x, state):
        c, length = self.config, x.size(1)
        freqs = _frequencies(c, length, x.device, self.ratio)
        qr = self.q_norm(self.wq_a(x))
        q = _rotate(self.wq_b(qr).unflatten(-1, (c.num_attention_heads, c.head_dim)), freqs)
        kv = _qdq(_rotate(self.kv_norm(self.wkv(x)), freqs))
        end = torch.arange(length, device=x.device).unsqueeze(1)
        ids = (end - c.sliding_window + 1).clamp_min(0) + torch.arange(min(length, c.sliding_window), device=x.device)
        ids = ids.masked_fill(ids > end, -1).expand(x.size(0), -1, -1)
        if self.ratio:
            latent = self.compressor(x) if self.compressor else None
            if self.indexer:
                state = self.indexer(x, qr, latent, freqs, state)
            if latent is not None:
                rotated = _rotate(latent, freqs[:latent.size(1) * self.ratio:self.ratio])
                state = replace(state, compress_kv=_qdq(rotated, block=16, fp4=True))
            kv = torch.cat((kv, state.compress_kv), 1)
            ids = torch.cat((ids, state.topk_idxs), -1)
        out = _rotate(_sparse_attn(q, kv, self.attn_sink, ids), freqs.conj())
        grouped = out.view(x.size(0), length, c.o_groups, -1)
        return self.wo_b(self.wo_a(_qdq(grouped)).flatten(2)), state


def _collapse(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(2).to(x.dtype)


def _expand(x, residual, post, comb):
    mixed = (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(2)
    return (post.unsqueeze(-1) * x.unsqueeze(-2) + mixed).to(x.dtype)


@dataclass(frozen=True)
class LayerState:
    streams: torch.Tensor
    pre_mix: torch.Tensor
    attention: AttentionState


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.config = c
        self.last = layer == c.num_hidden_layers - 1
        self.attn = Attention(c, layer)
        self.ffn = MoE(c)
        self.engram = Engram(c, layer) if layer in c.engram_layer_ids else None
        self.attn_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.ffn_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        rows = (2 + c.hc_mult) * c.hc_mult
        for name in ("attn", "ffn"):
            for suffix, shape in (("fn", (rows, c.hc_mult * c.hidden_size)), ("base", (rows,)), ("scale", (3,))):
                value = torch.empty(shape, dtype=torch.float32).normal_(std=c.initializer_range)
                self.register_parameter(f"hc_{name}_{suffix}", nn.Parameter(value))

    def _mixes(self, x, fn, scale, base):
        c = self.config
        h, eps = c.hc_mult, c.hc_eps
        flat = x.flatten(2).float()
        mixes = F.linear(flat, fn.float()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.rms_norm_eps)
        pre, post, comb = [(part * s + b) for part, s, b in zip(
            mixes.split((h, h, h*h), -1), scale.float().unbind(), base.float().split((h, h, h*h)), strict=True)]
        comb = comb.unflatten(-1, (h, h)).softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(c.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre.sigmoid() + eps, 2 * post.sigmoid(), comb

    def forward(self, hidden_states, hash_ids=None, image_mask=None):
        if isinstance(hidden_states, LayerState):
            x, pre, state = hidden_states.streams, hidden_states.pre_mix, hidden_states.attention
        else:
            x, state = hidden_states, AttentionState()
            pre = x.new_zeros(x.shape[:-1], dtype=torch.float32)
            pre[..., 0] = 1
        if self.engram:
            x = self.engram(x, hash_ids, None if image_mask is None else ~image_mask)
        next_pre, post, comb = self._mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        y, state = self.attn(self.attn_norm(_collapse(x, pre)), state)
        x = _expand(y, x, post, comb)
        pre, post, comb = self._mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        y = self.ffn(self.ffn_norm(_collapse(x, next_pre)), image_mask)
        x = _expand(y, x, post, comb)
        return _collapse(x, pre) if self.last else LayerState(x, pre, state)


class DeepseekV41Model(nn.Module):
    def __init__(self, config, tokenizer=None):
        super().__init__()
        c = self.config = config.get_text_config()
        c.vision_enabled = getattr(config, "vision_config", None) is not None
        if config.name_or_path:
            c.name_or_path = config.name_or_path
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.engram_hash = NgramHash(c, tokenizer) if c.engram_layer_ids else None
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, input_ids, token_types=None):
        image_mask = None if token_types is None else token_types >= 0
        hashes = None
        if self.engram_hash:
            hashes = self.engram_hash(input_ids, None if image_mask is None else ~image_mask)
        h = self.embed_tokens(input_ids).unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1)
        for layer in self.layers:
            ids = hashes[:, :, layer.engram.index] if layer.engram else None
            h = layer(h, ids, image_mask)
        return BaseModelOutput(last_hidden_state=self.norm(h))


class OutputHead(nn.Linear):
    _cached_fp32_weight = None
    _cache_active = False

    @contextmanager
    def fp32_weight_cache(self, *, reserve=None):
        # Nested pulls inherit the sweep's admission, including a refusal.
        if self._cache_active:
            yield
            return
        self._cache_active = True
        try:
            if reserve is None or reserve(4 * self.weight.numel()):
                # A float32 Parameter returns itself from float(). Keep it out of the module registry.
                self._cached_fp32_weight = self.weight.float().view_as(self.weight)
            yield
        finally:
            self._cached_fp32_weight = None
            self._cache_active = False

    def forward(self, x):
        weight = self._cached_fp32_weight
        return F.linear(x.float(), weight if weight is not None else self.weight.float())


class DeepseekV41ForCausalLM(PreTrainedModel):
    config_class = DeepseekV41Config
    base_model_prefix = "model"

    def get_correct_experts_implementation(self, requested_experts):
        if requested_experts not in (None, "eager"):
            raise ValueError("Use grouped_experts.use for pre-down expert routing")
        return "eager"

    def __init__(self, config, tokenizer=None):
        super().__init__(config)
        c = config.get_text_config()
        c._experts_implementation = "eager"
        self.model = DeepseekV41Model(config, tokenizer)
        self.lm_head = OutputHead(c.hidden_size, c.vocab_size, bias=False)
        self._keep_in_fp32_modules_strict = {
            "hc_attn_*", "hc_ffn_*", "attn_sink", "ffn.gate.bias*",
            *(f"layers.{i}.attn.compressor.w*" for i in c.kv_source_layer_ids if c.compress_ratios[i] > 1),
        }
        self.post_init()

    def forward(self, input_ids, use_cache=False, token_types=None, logits_to_keep=0):
        if use_cache:
            raise ValueError("DeepSeek V4.1 calibration requires full prefill")
        h = self.model(input_ids, token_types).last_hidden_state
        return CausalLMOutput(logits=self.lm_head(h[:, -logits_to_keep:]))


class DeepseekV41TextForCausalLM(DeepseekV41ForCausalLM):
    config_class = DeepseekV41TextConfig
