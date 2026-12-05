"""Small source checkpoints for export and KL tests."""
import json

import pytest
import torch


@pytest.fixture
def lfm_source(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

    from prismaquant import gpu_guard

    src = tmp_path / "source"
    src.mkdir()
    cfg = Lfm2MoeConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_dense_layers=2, num_attention_heads=4, num_key_value_heads=2,
        layer_types=["full_attention", "conv"], tie_word_embeddings=True,
    )
    cfg.architectures = ["Lfm2MoeForCausalLM"]
    cfg.save_pretrained(src)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5827)
        model = Lfm2MoeForCausalLM(cfg)
        source = {key: torch.randn(value.shape).bfloat16()
                  for key, value in model.state_dict().items() if key != "lm_head.weight"}
        source["model.embedding_norm.weight"] = torch.randn(cfg.hidden_size)
        for projection in ("in_proj", "out_proj"):
            name = f"model.layers.1.conv.{projection}.weight"
            source[name] = torch.rand(source[name].shape)
    save_file(source, src / "model.safetensors")
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    return src, source


@pytest.fixture
def untied_gemma4_source(tmp_path, monkeypatch, request):
    from safetensors.torch import save_file
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    from prismaquant import gpu_guard

    src = tmp_path / "src"
    src.mkdir()
    cfg = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
                           hidden_size_per_layer_input=getattr(request, "param", 0),
                           vocab_size_per_layer_input=64, layer_types=["full_attention"],
                           tie_word_embeddings=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = Gemma4ForCausalLM(cfg)
    tensors = {
        ("model.language_model." + k.removeprefix("model.") if k.startswith("model.") else k):
        v.detach().to(torch.bfloat16).contiguous().clone()
        for k, v in model.state_dict().items()
    }
    if cfg.hidden_size_per_layer_input:
        tensors["model.language_model.per_layer_projection_norm.weight"] = torch.full(
            (cfg.hidden_size_per_layer_input,), 0.123456, dtype=torch.float32)
    head_weight = torch.ones_like(tensors.pop("lm_head.weight"))
    (src / "config.json").write_text(json.dumps({
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "tie_word_embeddings": False, "text_config": cfg.to_dict(),
    }))
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *_: torch.device("cpu"))

    def write(*heads):
        for name in heads:
            tensors[name + ".weight"] = head_weight * (3 if len(heads) > 1 and name != "lm_head" else 1)
        save_file(tensors, src / "model.safetensors")
        if len(heads) > 1:
            index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
            (src / "model.safetensors.index.json").write_text(json.dumps(index))
        return src, head_weight

    return write
