"""Extracted fixtures from tests/test_glm_mtp_layer.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import pytest


torch = pytest.importorskip("torch")


glm5 = pytest.importorskip(
    "transformers.models.glm5_next",
    reason="glm5_next requires transformers >= 5.16",
)


VOCAB = 97


BACKBONE = 2  # the MTP layer is index 2, as GLM-5.3-Flash's is 45


SWIGLU_LIMIT = 0.3  # small enough that both clamps bind on random weights


def _text_config(**overrides):
    fields = dict(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128,
        moe_intermediate_size=32, num_hidden_layers=BACKBONE,
        num_attention_heads=4, num_key_value_heads=4, head_dim=0,
        q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=0,
        v_head_dim=16, mla_use_nope=True, n_routed_experts=6, n_shared_experts=1,
        num_experts_per_tok=2, n_group=1, topk_group=1, first_k_dense_replace=1,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "sparse"], indexer_types=["full", "full"],
        index_head_dim=16, index_n_heads=2, index_topk=16, index_kpool=2,
        index_kpool_compress=True, index_kpool_always_select_tail=True,
        norm_topk_prob=True,
        linear_attn_config={"num_heads": 4, "head_dim": 16,
                            "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
        mhc=True, hc_mult=4, hc_sinkhorn_iters=4, hc_eps=1e-6,
        num_nextn_predict_layers=1, pad_token_id=0, eos_token_id=1,
        tie_word_embeddings=False, rms_norm_eps=1e-5, swiglu_limit=SWIGLU_LIMIT,
        routed_scaling_factor=2.5, dtype=torch.float32,
    )
    fields.update(overrides)
    config = glm5.Glm5NextTextConfig(**fields)
    config._attn_implementation = "eager"
    return config


def _randomize(module, seed):
    """Every tensor random: `torch.empty` experts and zero-init indexer
    parameters would otherwise make a wrong wiring agree with a right one."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
            noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float64)
            if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                tensor.copy_(1.0 + 0.1 * noise)
            else:
                scale = 1.0 / max(tensor.shape[-1], 1) ** 0.5
                tensor.copy_(noise * scale)
