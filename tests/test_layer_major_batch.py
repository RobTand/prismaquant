"""Layer-major Stage 1 with several sequences per layer call and grouped expert blocks."""
from contextlib import ExitStack

import pytest
import torch

from prismaquant import grouped_experts
from prismaquant.layer_major import LayerMajor
from prismaquant.pact_campaign_probe import capture_routes
from tests.priced_model_screen import priced_model_screen  # noqa: F401
from tests.test_layer_major_stage1 import PROBES, SEED, priced, resident_planes, run_layer_major, tiny


def grouped(family, fit_rows=5):
    model, fit = tiny(family)
    model = grouped_experts.use(model.float())
    fit = torch.cat([fit, fit.flip(1)])[:fit_rows]
    return model, fit


def sweep(model, fit, batch):
    stacks = {at: layer.mlp.experts for at, layer in enumerate(model.model.layers)}
    routes = capture_routes(model, stacks, {"fit": fit}, batch=batch)
    dense, stacks, _, traces, _ = priced(model, fit, routes)
    with ExitStack() as scope:
        return run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope), batch=batch)


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp"])
def test_batched_sweep_matches_one_sequence_per_call(family):
    model, fit = grouped(family)
    one_taps, (one_b2, one_seen) = sweep(model, fit, 1)
    for batch in (2, 5):
        taps, (b2, seen) = sweep(model, fit, batch)
        assert taps.keys() == one_taps.keys() and seen == one_seen
        for key, (x, g) in one_taps.items():
            torch.testing.assert_close(taps[key][0], x, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(taps[key][1], g, rtol=1e-4, atol=1e-6)
        assert b2.keys() == one_b2.keys()
        assert b2 == pytest.approx(one_b2, rel=1e-4, abs=1e-12)


def test_grouped_expert_taps_split_rows_per_sequence():
    model, fit = grouped("qwen4_exp", 3)
    taps, _ = sweep(model, fit, 3)
    experts = [key for key in taps if "experts" in key[1][0]]
    assert experts and {s for s, _ in experts} == {0, 1, 2}
    for (s, names), (x, g) in taps.items():
        assert g.shape[:2] == (PROBES, x.reshape(-1, x.shape[-1]).shape[0])


def test_batched_sweep_refuses_eager_expert_taps():
    model, fit = tiny("qwen4_exp")
    dense, stacks, _, traces, _ = priced(model, fit)
    with ExitStack() as scope, pytest.raises(ValueError, match="needs grouped expert taps"):
        run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope), batch=2)


def test_grouped_backend_routes_are_a_campaign_property():
    model, fit = tiny("qwen4_exp")
    stacks = {at: layer.mlp.experts for at, layer in enumerate(model.model.layers)}
    eager = capture_routes(model, stacks, {"fit": fit})
    grouped_experts.use(model)
    assert all(grouped_experts.active(stack) for stack in stacks.values())
    routes = capture_routes(model, stacks, {"fit": fit})
    assert routes.keys() == eager.keys()
    assert all(routes[k].shape == eager[k].shape for k in routes)
