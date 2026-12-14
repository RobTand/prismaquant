"""CPU text prefill. Each case uses one worker and less than 4 MiB of model weights."""
from contextlib import ExitStack

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoModelForCausalLM

from prismaquant import grouped_experts
from prismaquant.layer_streaming import _build_expert_packer, _model_tensor_dtypes
from prismaquant.model_profiles import DeadVendoredOverrideError, detect_profile, profile_from_model
from prismaquant.ngram_source import table_modules, table_patterns
from prismaquant.row_embedding import RowEmbedding, bind_row_embeddings
from prismaquant.sensitivity_probe import grouped_linear_groups
from prismaquant.vendored import register_deepseek_v41, registration
from prismaquant.vendored.transformers_deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41ForCausalLM, LayerState, _qdq, select_candidate_blocks,
)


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


def test_streamed_routes_and_collapsed_head_match_native_prefill():
    from contextlib import contextmanager
    from prismaquant.layer_major import prelude_hidden, tail_logits, verify_boundary
    from prismaquant.pact_campaign_probe import capture_routes

    model, fit, _, stacks = boundary_draw()
    experts = {i: m for i, (m, _) in stacks.items()}
    verify_boundary(model, fit[0])
    ids = fit[:2]
    h = prelude_hidden(model, ids)
    assert h.shape == (2, 8, 4, 32)
    saved = []
    with model.model.layers[-1].register_forward_hook(lambda m, a, out: saved.append(out)):
        expected = model(ids).logits
    assert saved[0].shape == (2, 8, 32)
    assert torch.equal(tail_logits(model, ids, saved[0]), expected)
    native = capture_routes(model, experts, {"fit": fit}, batch=2)

    @contextmanager
    def stream(i, ahead):
        with ExitStack() as scope:
            for j, module in experts.items():
                if i != j:
                    scope.enter_context(module.register_forward_pre_hook(lambda *_: pytest.fail("unloaded layer")))
            yield

    actual = capture_routes(model, experts, {"fit": fit}, batch=2, stream=stream)
    assert len(native) == 12 and actual.keys() == native.keys()
    assert all(torch.equal(actual[k], v) for k, v in native.items())


@pytest.mark.parametrize("config,model_type", [
    ({"model_type": "deepseek_v41"}, "deepseek_v41"),
    ({"model_type": "deepseek_v41_text"}, "deepseek_v41_text"),
    ({"architectures": ["DeepseekV41ForCausalLM"]}, "deepseek_v41"),
])
def test_profile_refuses_failed_override(config, model_type, tmp_path, monkeypatch):
    monkeypatch.setattr(registration, "OVERRIDE_ERRORS", {})
    monkeypatch.setattr(registration, "_resolve_auto_causal_lm", lambda _: None)
    monkeypatch.setattr(AutoConfig, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(AutoModelForCausalLM, "register", lambda *args, **kwargs: None)
    for _ in range(2):
        with pytest.raises(DeadVendoredOverrideError, match=f"model_type={model_type!r}.*UPSTREAM"):
            detect_profile(str(tmp_path), config=config)


def test_full_prefill_and_backward_match_grouped_and_preserve_causality():
    model = tiny_model()
    profile = profile_from_model(model)
    assert grouped_linear_groups(model.model.layers[0].attn.wo_a, profile) == model.config.text_config.o_groups
    ids = torch.tensor([[3, 7, 9, 3, 2], [6, 6, 7, 3, 1]])
    embedding = model.model.embed_tokens.weight.requires_grad_()
    eager = model(ids).logits
    grad, = torch.autograd.grad(eager.square().sum(), embedding)
    assert grad.isfinite().all() and grad.abs().sum() > 0
    grouped_experts.use(model)
    assert all(grouped_experts.active(layer.ffn.experts) for layer in model.model.layers)
    actual = model(ids).logits
    torch.testing.assert_close(actual, eager)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), embedding)[0], grad)
    torch.testing.assert_close(model(ids[:, :1]).logits, eager[:, :1])


def test_staggered_streams_compression_and_two_level_selection():
    model = tiny_model()
    layers = model.model.layers
    ids = torch.tensor([[3, 7, 9, 3, 2]])
    seen = {}
    for i, layer in enumerate(layers):
        def save(_, args, out, i=i):
            seen[i] = out
        layer.register_forward_hook(save)
    def capture(_, args):
        seen["attn_in"] = args[0]
    layers[2].attn_norm.register_forward_pre_hook(capture)
    model(ids)
    assert isinstance(seen[1], LayerState) and seen[1].streams.shape == (1, 5, 4, 32)
    expected = torch.einsum("bsh,bshd->bsd", seen[1].pre_mix, seen[1].streams)
    torch.testing.assert_close(seen["attn_in"], expected)
    assert seen[4].shape == (1, 5, 32) and not hasattr(model.model, "hc_head")
    assert seen[1].attention is seen[2].attention and seen[1].attention.compress_kv.size(1) == 2
    assert layers[2].attn.compressor is layers[2].attn.indexer is None
    assert not hasattr(layers[3].attn.compressor, "wgate") and layers[3].attn.indexer.owns_k
    assert layers[4].attn.compressor is None and not layers[4].attn.indexer.owns_k
    assert seen[3].attention.index_k.shape == (1, 5, 32)
    assert seen[3].attention.candidates[0, -1].tolist() == [False, False, False, False, True]
    scores = torch.tensor([[[2., 1., 4., -1., 0.]]])
    assert select_candidate_blocks(scores, torch.tensor([[5]]), 2, 2).tolist() == [[[False, False, True, True, True]]]


def test_wo_a_receives_k32_e4m3_with_rounded_power_of_two_scales():
    model = tiny_model()
    x = torch.zeros(1, 1, 2, 32)
    x[..., 0, :3] = torch.tensor([449., 1.0625, 0.002])
    x[..., 1, :3] = torch.tensor([224., 1.1875, 0.002])
    expected = x.clone()
    expected[..., 0, :3] = torch.tensor([448., 1., 2**-8])
    expected[..., 1, :3] = torch.tensor([224., 1.25, 2**-9])
    assert torch.equal(_qdq(x), expected)
    seen = []
    model.model.layers[0].attn.wo_a.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    model(torch.tensor([[2, 3, 4]]))
    assert seen[0].abs().amax() > 0 and torch.equal(seen[0], _qdq(seen[0]))


def test_reference_engram_hashes_and_scaled_row_replacement(tmp_path, monkeypatch):
    monkeypatch.delenv("PRISMAQUANT_NGRAM_DIR", raising=False)
    model = tiny_model()
    ids = torch.tensor([[3, 7, 9, 3]])
    # 1214 NgramHashState, identity token map, primes 11, 13, 17, 19.
    assert model.model.engram_hash(ids).squeeze().tolist() == [
        [9, 11, 25, 58], [7, 11, 25, 57], [0, 18, 28, 51], [2, 21, 36, 57]]
    owner = model.model.layers[1].engram
    values = (torch.arange(60 * 32).view(60, 32) % 13 - 6).to(torch.float8_e4m3fn)
    exponents = (torch.arange(60) % 5 - 2).view(-1, 1)
    owner.embed.weight.copy_(values.float() * 2.**exponents)
    want = model(ids).logits
    path = tmp_path / "model.safetensors"
    key = "layers.1.engram.embed"
    names = {key, "model." + key}
    assert table_modules(names, table_patterns(None, model.config.to_dict(), profile_from_model(model))) == names
    save_file({key + ".weight": values, key + ".scale": (exponents + 127).byte().view(torch.float8_e8m0fnu)}, path)
    profile = profile_from_model(model)
    keys = {profile.checkpoint_to_live_name(name): name for name in (key + ".weight", key + ".scale")}
    shards = dict.fromkeys(keys, str(path))
    bind_row_embeddings(tmp_path, profile, model, shards, keys, "cpu", torch.float32, source_authentication=None)
    try:
        assert isinstance(owner.embed, RowEmbedding) and not keys and not shards
        assert torch.equal(model(ids).logits, want)
    finally:
        owner.embed.close()


def test_streaming_precision_and_text_only_router(tmp_path):
    model = tiny_model()
    plan = _model_tensor_dtypes(model, torch.bfloat16)
    prefix = "model.layers.1."
    for name in ("attn.attn_sink", "attn.compressor.wkv.weight", "attn.compressor.wgate.weight",
                 "hc_attn_fn", "hc_ffn_scale", "ffn.gate.bias", "ffn.gate.bias_vl"):
        assert plan[prefix + name] == torch.float32
    for name in ("model.layers.3.attn.compressor.wkv.weight", prefix + "ffn.gate.weight", prefix + "attn.wkv.weight"):
        assert name not in plan
    profile = profile_from_model(model)
    bias = "layers.1.ffn.gate.bias_vl"
    assert profile.checkpoint_to_live_name(bias) is None
    assert profile.checkpoint_to_live_name(bias, multimodal=True) == "model." + bias
    model.config.text_config.save_pretrained(tmp_path)
    Tokenizer(models.WordLevel({str(i): i for i in range(32)})).save(str(tmp_path / "tokenizer.json"))
    cfg = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    with torch.device("meta"):
        staged = AutoModelForCausalLM.from_config(cfg)
    assert staged.model.layers[1].ffn.gate.bias_vl is None
    assert staged.model.layers[1].ffn.experts.gate_up_proj.is_meta
    ids = torch.tensor([[3, 7, 9, 3]])
    assert torch.equal(staged.model.engram_hash(ids), model.model.engram_hash(ids))


def test_loader_packs_numbered_experts_in_gate_up_order():
    model = tiny_model()
    profile = profile_from_model(model)
    stack = "layers.1.ffn.experts"
    weights = {profile.checkpoint_to_live_name(f"{stack}.{e}.w{w}.weight"): torch.full((32, 32), 10 * e + w)
               for e in range(4) for w in (3, 2, 1)}
    _build_expert_packer(model, dict.fromkeys(weights, "shard"))(weights)
    assert weights["model." + stack + ".gate_up_proj"][:, ::32, 0].tolist() == [[1, 3], [11, 13], [21, 23], [31, 33]]
    assert weights["model." + stack + ".down_proj"][:, 0, 0].tolist() == [2, 12, 22, 32]
