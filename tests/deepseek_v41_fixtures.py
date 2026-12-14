"""Small, seeded decoder and fit draw for CPU replay checks."""
import torch
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoModelForCausalLM

from prismaquant import grouped_experts
from prismaquant.layer_streaming import _model_tensor_dtypes
from prismaquant.vendored import register_deepseek_v41
from prismaquant.vendored.transformers_deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM


def tiny_model(**changes):
    register_deepseek_v41()
    text = dict(model_type="deepseek_v41_text", vocab_size=32, hidden_size=32, num_hidden_layers=5,
                moe_intermediate_size=32, num_attention_heads=2, n_routed_experts=4, num_experts_per_tok=2,
                head_dim=32, qk_rope_head_dim=16, q_lora_rank=32, o_lora_rank=16, o_groups=2,
                sliding_window=3, compress_ratios=[0, 2, 2, 1, 1], kv_source_layer_ids=[1, 3],
                index_source_layer_ids=[1, 3, 4], candidate_source_layer_id=3, candidate_topk_blocks=1,
                candidate_block_size=2, index_topk=2, index_n_heads=2, index_head_dim=32,
                hc_mult=4, hc_sinkhorn_iters=3, engram_layer_ids=[1], engram_num_embeddings=[60],
                engram_head_dim=32, engram_n_heads=2, engram_max_ngram_size=3, engram_vocab_size=11,
                engram_compressed_vocab_size=32, num_nextn_predict_layers=3, dspark_block_size=5,
                rope_scaling=dict(rope_type="yarn", factor=16, original_max_position_embeddings=32))
    text.update(changes)
    config = AutoConfig.for_model("deepseek_v41", text_config=text, vision_config={"hidden_size": 8},
                                  quantization_config={"quant_method": "fp8", "weight_block_size": [32, 32]})
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(32)}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6379)
        model = AutoModelForCausalLM.from_config(config, tokenizer=tokenizer)
    assert type(model) is DeepseekV41ForCausalLM
    assert model.config.text_config.rope_scaling == text["rope_scaling"]
    assert model.config.text_config.dspark_block_size == 5 and model.config.vision_config["hidden_size"] == 8
    assert model.config.quantization_config["weight_block_size"] == [32, 32]
    return model.eval().requires_grad_(False)


def boundary_draw(dtype=torch.float32, grouped=True):
    """Four sequences, one CPU worker, less than 4 MiB of weights and 32 MiB of replay tensors."""
    from prismaquant.model_runtime import genuine_weight_initialization

    with genuine_weight_initialization():
        model = tiny_model(num_hidden_layers=6, compress_ratios=[0, 2, 2, 1, 1, 1],
                           index_source_layer_ids=[1, 3, 5], swiglu_limit=10.0)
    if dtype != torch.float32:
        plan = _model_tensor_dtypes(model, dtype)
        for name, p in model.named_parameters():
            p.data = p.detach().to(plan.get(name, dtype))
    if grouped:
        grouped_experts.use(model)
    fit = torch.randint(0, 32, (4, 8), generator=torch.Generator().manual_seed(6379))
    dense = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".indexer." not in n}
    stacks = {i: (layer.ffn.experts, {
        parent: {e: tuple(f"{i}.{e}.{role}" for role in roles) for e in range(4)}
        for parent, roles in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))})
              for i, layer in enumerate(model.model.layers)}
    return model, fit, dense, stacks
