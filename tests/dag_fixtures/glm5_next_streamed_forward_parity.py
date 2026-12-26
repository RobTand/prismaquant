"""Extracted fixtures from tests/test_glm5_next_streamed_forward_parity.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import pytest
from prismaquant import genuine_weight_initialization


torch = pytest.importorskip("torch")


glm5 = pytest.importorskip(
    "transformers.models.glm5_next",
    reason="glm5_next requires transformers >= 5.16",
)


def _tiny_config():
    """A two-layer glm5_next: one KDA layer, one DSA/MLA layer."""
    text = glm5.Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=0,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=0,
        v_head_dim=16,
        mla_use_nope=True,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "full"],
        index_head_dim=16,
        index_n_heads=2,
        index_topk=8,
        index_kpool=2,
        index_kpool_compress=True,
        linear_attn_config={
            "num_heads": 4,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
        mhc=True,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        num_nextn_predict_layers=0,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        dtype=torch.float32,
    )
    vision = glm5.Glm5NextVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        projection_intermediate_size=64,
        out_hidden_size=64,
        depth=1,
        num_heads=2,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    return glm5.Glm5NextConfig(
        text_config=text,
        vision_config=vision,
        dtype=torch.float32,
    )


def _build_model(config):
    """Construct the reference model with every parameter initialized.

    `genuine_weight_initialization` is load-bearing, not decoration.
    Once `prismaquant.model_runtime.initialize_model_runtime()` has run in
    the process -- PrismaQuant's loaders call it, and so does this context
    manager -- `PreTrainedModel._initialize_weights` is a no-op except inside
    checkpoint missing-state finalization or a `genuine_weight_initialization`
    block, each a context-local flag
    (`prismaquant/model_runtime.py::_polyfill_transformers`). Importing
    `prismaquant` alone installs nothing. The no-op is sound for
    PrismaQuant's own loaders -- they overwrite every parameter from a
    checkpoint straight afterwards -- and unsound here, where the
    from-config model IS the subject.  Without the restore, every tensor
    the modeling file allocates as a bare `nn.Parameter(torch.empty(...))`
    keeps whatever the allocator last left in that page: on this config the
    routed-expert `mlp.experts.gate_up_proj` / `down_proj`, measured at
    ~2e17 on one run and non-finite on another.  Those weights feed BOTH
    sides of the parity comparison, so a bad page NaNs the reference and
    the streamed pass alike and the divergence reads `nan` at every context
    octave -- which is how it reached CI (run 33284249771, py3.11 failed
    and py3.12 passed on the same commit, same torch and transformers).

    A parity assertion cannot see that: `nan != nan` on both sides looks
    exactly like a wiring defect.  So the finiteness check below fails
    closed and names the mechanism instead.
    """
    with genuine_weight_initialization():
        model = glm5.Glm5NextForConditionalGeneration(config)
    model = model.to(torch.float32).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # `_init_weights` leaves several mHC / KDA parameters at a constant;
    # a degenerate (all-zero or all-equal) tensor would make a wrong wiring
    # agree with a right one by accident.
    for name, parameter in model.named_parameters():
        if name.endswith((".fn", ".base", ".scale", ".dt_bias", ".A_log")):
            parameter.copy_(torch.randn_like(parameter) * 0.05)
    unset = [
        name
        for name, tensor in (
            list(model.named_parameters()) + list(model.named_buffers())
        )
        if tensor is not None and not torch.isfinite(tensor).all()
    ]
    assert not unset, (
        "the reference model was built with non-finite tensors, so both "
        "sides of the parity comparison are garbage and the divergence "
        "below would read `nan` rather than localize a wiring defect; "
        f"offending tensors: {unset[:8]}"
    )
    return model


def _build_tiny_model():
    torch.manual_seed(20260826)
    return _build_model(_tiny_config())


@pytest.fixture(autouse=True)
def _torch_only_causal_conv1d(monkeypatch):
    """Force the pure-torch short convolution so this runs on CPU.

    `causal_conv1d` and `fla` are installed in the build venv, and
    transformers binds their CUDA entry points at import time; on CPU they
    raise rather than falling back.  Both sides of the parity comparison
    call the same module-level names, so substituting the reference
    implementations transformers itself ships (`__wrapped__`, the
    undecorated functions) changes the kernel for both and leaves the
    identity under test -- the streamed wiring -- exactly as it is.
    """
    from transformers.models.glm5_next import modeling_glm5_next as upstream

    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_kimi_delta_attention",
        "recurrent_kimi_delta_attention",
    ):
        bound = getattr(upstream, name)
        torch_only = getattr(bound, "__wrapped__", None)
        if torch_only is None:
            pytest.skip(f"cannot recover the torch-only {name}")
        monkeypatch.setattr(upstream, name, torch_only)
