import copy

import pytest
import torch

from prismaquant import aura_checkpoint_journal, aura_cost as aura, aura_provenance
from prismaquant import format_registry as fr, production_weight_cache
from prismaquant.kl_fisher import fisher_probe_scalar
from prismaquant.perturbed_x_cache import _activation_qdq
from streamed_cost_checkpoints_fixtures import _DenseLayer, _DenseTinyLM, _dense_runner, _model_identity


def _fixture(seed=85, layers=2):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        state = _DenseTinyLM(layers=layers).eval().state_dict()
        model, context, runner = _dense_runner(state)
    weights = {
        (name, fmt): module.weight.detach().clone() + 0.03125
        for name, module in model.named_modules() if name.endswith(".proj")
        for fmt in ("FP8_E4M3", "NVFP4A16")
    }
    cache = production_weight_cache.ProductionWeightCache(weights=weights, levers={}, activation_max_abs={
        name: 1.0 for name, _ in weights
    })
    return model, context, runner, cache


def _run(runner, cache, **kwargs):
    return aura.compute_aura_cost_streamed(
        runner, torch.tensor([[1, 2, 3, 4]]),
        ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"), **kwargs,
    )


def check_output_residuals(monkeypatch, **options):
    # Repeated calls to the same weight are a real autograd accumulation case.
    monkeypatch.setattr(_DenseLayer, "forward", lambda self, hidden_states, **kwargs:
                        torch.tanh(self.proj(hidden_states) + 0.5 * self.proj(-hidden_states)))
    model, _, runner, cache = _fixture()
    state = copy.deepcopy(model.state_dict())
    payload = _run(runner, cache, **options)
    oracle_model = _DenseTinyLM(state).eval()
    captures = {}
    handles = []
    for name, module in oracle_model.named_modules():
        if not name.endswith(".proj"):
            continue
        def record(mod, args, output, name=name):
            output.retain_grad()
            captures.setdefault(name, []).append((args[0].detach(), output))
        handles.append(module.register_forward_hook(record))
    try:
        for probe_index in range(3):
            captures.clear()
            oracle_model.zero_grad(set_to_none=True)
            logits = oracle_model(torch.tensor([[1, 2, 3, 4]])).logits
            fisher_probe_scalar(logits, seed=7000 + probe_index, token_scope="all", temperature=1.0, distribution="rademacher").backward()
            for name, rows in payload["costs"].items():
                weight = oracle_model.get_submodule(name).weight.detach().double()
                for fmt in ("FP8_E4M3", "NVFP4A16"):
                    rendered = cache.get(name, fmt).double()
                    total = 0.0
                    for x, out in captures[name]:
                        qx = (_activation_qdq(x, fr.get_format(fmt), cache.activation_max_abs, name)
                              if fr.get_format(fmt).act_quant_changes_input else x)
                        residual = qx.double() @ rendered.T - x.double() @ weight.T
                        total += float((out.grad.double() * residual).sum())
                    assert rows[fmt]["signed_per_probe"][probe_index] == pytest.approx(total, rel=2e-5, abs=2e-9)
    finally:
        for handle in handles:
            handle.remove()


def check_resume(tmp_path, monkeypatch, **options):
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    _, _, runner, cache = _fixture()
    expected = _run(runner, cache, **options)
    writer = aura_checkpoint_journal.UnitCheckpointWriter.publish
    def interrupt(*args, **kwargs):
        writer(*args, **kwargs)
        raise RuntimeError("fixture interruption")
    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", interrupt)
    _, _, runner, cache = _fixture()
    with pytest.raises(RuntimeError, match="fixture interruption"):
        _run(runner, cache, checkpoint_dir=tmp_path, **options)
    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", writer)
    _, _, runner, cache = _fixture()
    actual = _run(runner, cache, checkpoint_dir=tmp_path, resume=True, **options)
    assert actual["costs"] == expected["costs"]
