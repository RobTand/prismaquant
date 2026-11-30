"""Both activation contracts use the same activation-aware weight render.

The two formats serialize the same weights and scales. vLLM uses the
NVFP4 config's input_activations to select W4A4 (CUTLASS) or W4A16 (Marlin).
When A16 fell through to RTN, its weights differed by up to 0.0217 on a
512x1024 linear. That difference biased the allocator and confounded A/B
comparisons of the activation contracts.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from prismaquant import format_registry as fr  # noqa: E402
from prismaquant.production_weight_cache import (  # noqa: E402
    NVFP4_RENDER_EQUIVALENT, render_production_weight,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="the production render is a GPU path")

QNAME = "probe.linear"
LEVERS = {"gptq": True, "static_act_order": True, "joint_scale_opt": True,
          "gptq_damp_sweep": False, "gptq_fixed_damp": 1.0,
          "nvfp4_scale_rule": "joint_mse", "scale_sweep": False}


def _inputs():
    generator = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.02
    acts = {QNAME: torch.randn(128, 1024, device="cuda", dtype=torch.float32, generator=generator)}
    return w, acts


def _render(w, acts, fmt):
    return render_production_weight(
        w, fmt, qname=QNAME, activations=acts, levers=LEVERS)


@pytest.fixture(scope="module")
def a16_render():
    w, acts = _inputs()
    return _render(w, acts, "NVFP4A16")


def test_a16_renders_bit_identically_to_nvfp4(a16_render):
    w, acts = _inputs()
    a = _render(w, acts, "NVFP4")
    b = a16_render
    assert torch.equal(a, b), (
        "NVFP4 and NVFP4A16 are the same weight artifact; a difference here "
        "means an A16-vs-A4 comparison would measure the render, not the "
        f"activation contract (max|diff| "
        f"{(a.float() - b.float()).abs().max().item():.4g})")


def test_the_shared_render_is_the_activation_aware_one(a16_render):
    """GPTQ and JSO must change the result from plain RTN."""
    w, _ = _inputs()
    rendered = a16_render
    rtn = fr.get_format("NVFP4").quantize_dequantize(w)
    assert not torch.equal(rendered, rtn), (
        "NVFP4A16 rendered identically to plain RTN -- the activation-aware "
        "passes did not run, so the formats were equalized the wrong way")


def test_render_equivalence_set_is_explicit():
    """The set is a serialization fact and should be stated, not inferred."""
    assert NVFP4_RENDER_EQUIVALENT == {"NVFP4", "NVFP4A16"}
