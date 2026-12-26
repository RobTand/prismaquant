"""Extracted fixtures from tests/test_layer_major_stage1.py (auto-split to avoid test-to-test imports)."""

import torch


def tiny(family):
    from prismaquant.model_runtime import genuine_weight_initialization

    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(5920)
        if family == "qwen3_moe":
            from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
            from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

            model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
                vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=12, num_hidden_layers=3,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_experts=4, num_experts_per_tok=2,
                attn_implementation="eager", experts_implementation="eager"))
        else:
            from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

            model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(
                vocab_size=64, hidden_size=16, num_hidden_layers=3, hc_count=4, hc_lowrank=4, moe_intermediate_size=12,
                shared_expert_intermediate_size=20, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=2, num_experts=4, num_experts_per_tok=2,
                layer_types=["linear_attention", "full_attention", "linear_attention"], indexer_n_heads=2,
                indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
                ple_layer_ids=[1, 3], ngram_size=2, heads_per_ngram=2, ngram_vocab_size_base=29,
                make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
                attn_implementation="eager", experts_implementation="eager"))
        fit = torch.randint(3, 64, (3, 9))
    return model.eval().to(torch.bfloat16).requires_grad_(False), fit
