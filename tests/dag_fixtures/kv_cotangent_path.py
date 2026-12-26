"""Extracted fixtures from tests/test_kv_cotangent_path.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn


DTYPE = torch.float64  # fp64 so "equivalent" can be checked, not eyeballed


class _ToyAttention(nn.Module):
    """Mirrors `Gemma4TextAttention`: the sharing layer owns no k/v_proj and
    does an UNCONDITIONAL `shared_kv_states[kv_shared_layer_index]` lookup; the
    storing layer writes `shared_kv_states[layer_idx] = (k, v)` with no detach,
    gated by `store_full_length_kv` exactly as the real module is."""

    def __init__(self, layer_idx: int, hidden: int, *,
                 shares_from: int | None = None, stores: bool = False,
                 k_eq_v: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kv_shared_layer = shares_from is not None
        self.kv_shared_layer_index = shares_from
        self.store_full_length_kv = stores
        self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        if not self.is_kv_shared_layer:
            self.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
            # `use_alternative_attention` layers have no v_proj and reuse the
            # key tensor as the value.
            self.v_proj = (None if k_eq_v else
                           nn.Linear(hidden, hidden, bias=False, dtype=DTYPE))
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        self.scaling = 1.0 / math.sqrt(hidden)

    def forward(self, hidden_states, shared_kv_states):
        q = self.q_proj(hidden_states)
        if self.is_kv_shared_layer:
            k, v = shared_kv_states[self.kv_shared_layer_index]
            # "Device of past layer may be different from current one" — the
            # real module's `.to(device)`, which is what keeps the cotangent
            # flowing back to a host-resident capture.
            k = k.to(q.device)
            v = v.to(q.device)
        else:
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states) if self.v_proj is not None else k
        if self.store_full_length_kv:
            shared_kv_states[self.layer_idx] = (k, v)
        scores = torch.softmax(q @ k.transpose(-1, -2) * self.scaling, dim=-1)
        return self.o_proj(scores @ v)


class _ToyLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden: int, *,
                 shares_from: int | None = None, stores: bool = False,
                 k_eq_v: bool = False):
        super().__init__()
        self.self_attn = _ToyAttention(layer_idx, hidden,
                                       shares_from=shares_from, stores=stores,
                                       k_eq_v=k_eq_v)
        self.mlp = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)

    def forward(self, *, hidden_states, shared_kv_states=None, **kw):
        # Defaulted exactly like `Gemma4TextDecoderLayer.forward`, so a profile
        # that declares no shared state can still call this layer.
        h = hidden_states + self.self_attn(hidden_states, shared_kv_states)
        return h + torch.tanh(self.mlp(h))


class _ToyModel(nn.Module):
    """`layer_specs` is a list of `(shares_from, stores)` per layer."""

    def __init__(self, layer_specs, *, hidden=6, vocab=11, seed=0,
                 k_eq_v=False):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.embed_tokens = nn.Embedding(vocab, hidden, dtype=DTYPE)
            self.layers = nn.ModuleList([
                _ToyLayer(i, hidden, shares_from=s, stores=st, k_eq_v=k_eq_v)
                for i, (s, st) in enumerate(layer_specs)
            ])
            self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=DTYPE)
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, dtype=DTYPE)


SHARED_SPECS = [(None, False), (None, True), (1, False), (1, False)]
