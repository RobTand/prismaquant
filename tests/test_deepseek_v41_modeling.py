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
from prismaquant.vendored import registration
from prismaquant.vendored.transformers_deepseek_v41.modeling_deepseek_v41 import (
    LayerState, _qdq, select_candidate_blocks,
)
from tests.deepseek_v41_fixtures import boundary_draw, tiny_model


def test_native_skip_lifetimes_and_collapse():
    model, fit, _, _ = boundary_draw()
    outputs = []
    with ExitStack() as scope:
        for layer in model.model.layers:
            scope.enter_context(layer.register_forward_hook(lambda m, a, out: outputs.append(out)))
        model(fit[:2])
    assert all(o.streams.shape == (2, 8, 4, 32) and o.pre_mix.shape == (2, 8, 4) for o in outputs[:-1])
    assert outputs[-1].shape == (2, 8, 32)
    keys = [o.attention.compress_kv for o in outputs[:-1]]
    assert keys[0] is None and keys[1] is keys[2] and keys[3] is keys[4]
    assert keys[1].shape == (2, 4, 32) and keys[3].shape == (2, 8, 32)
    assert outputs[3].attention.candidates is outputs[4].attention.candidates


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


def test_head_sweep_owns_one_cast_and_preserves_chunk_hooks(monkeypatch):
    from weakref import ref
    from prismaquant import pact_campaign_fisher as fisher

    model, _, _, _ = boundary_draw(torch.bfloat16)
    head = model.lm_head
    monkeypatch.setattr(fisher, "HEAD_CHUNK", 3)
    inputs = torch.randn(3, 8, 32, generator=torch.Generator().manual_seed(6403)).bfloat16()
    casts, charges = [], []
    cast = head.weight.float
    def counted():
        casts.append(1)
        return cast()
    monkeypatch.setattr(head.weight, "float", counted)

    def collect(admit):
        casts.clear()
        capture, chunks = fisher.OutputFisher(), []
        def hook(module, args, out):
            chunks.append(out.detach())
            capture.tap(("head",), out)

        with head.register_forward_hook(hook), head.fp32_weight_cache(reserve=lambda size: charges.append(size) or admit):
            gradients = [capture.pull_head(x, head) for x in inputs.split(2)]
            if admit:
                held = ref(head._cached_fp32_weight)
                assert held().dtype == torch.float32 and held().nbytes == 4096
        assert head._cached_fp32_weight is None
        if admit:
            assert held() is None
        assert len(casts) == (1 if admit else 9)
        assert [x.shape[1] for x in chunks] == [3, 3, 2] * 3
        return torch.cat(chunks, 1), torch.cat(gradients), capture.sums["head"], capture.generator.get_state()

    for cached, uncached in zip(collect(True), collect(False), strict=True):
        torch.testing.assert_close(cached, uncached, atol=0, rtol=0)
    assert charges == [4096, 4096]
    casts.clear()
    fisher.OutputFisher().pull_head(inputs, head)
    assert len(casts) == 1 and head._cached_fp32_weight is None
    with pytest.raises(RuntimeError, match="abort"):
        with head.fp32_weight_cache():
            assert head._cached_fp32_weight is not None
            raise RuntimeError("abort")
    assert head._cached_fp32_weight is None and list(head.state_dict()) == ["weight"]
