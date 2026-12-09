from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from prismaquant.calibration_data import CalibrationRequest, load_validation_calibration
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.validate_assignments_kl import (
    _assert_calibration_disjoint,
    _assignment_cost_summary,
    _calibration_provenance,
    _materialize_assignment_inplace,
    _production_cache_assignment_diagnostics,
    _upstream_calibration_hashes,
)
import json
from prismaquant import calibration_data


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        return self.l(x)


def test_materialize_assignment_inplace_uses_production_cache_tensor():
    model = _TinyModel()
    with torch.no_grad():
        model.l.weight.zero_()
    rendered = torch.full_like(model.l.weight, 3.0)
    cache = ProductionWeightCache(
        weights={("l.weight", "NVFP4"): rendered.clone()},
        levers={},
    )

    stats = _materialize_assignment_inplace(
        model,
        {"l.weight": "NVFP4", "other": "BF16"},
        cache,
    )

    torch.testing.assert_close(model.l.weight, rendered)
    assert stats["copied"] == 1
    assert stats["format_counts"] == {"NVFP4": 1}


def test_assignment_cost_summary_reports_local_mse_and_aliases():
    costs = {
        "a": {
            "NVFP4": {
                "weight_mse": 1.0,
                "output_mse": 2.0,
                "rel_output_mse": 0.2,
                "predicted_dloss": 3.0,
            },
        },
        "b": {
            "MXFP8_E4M3": {
                "weight_mse": 0.5,
                "output_mse": 0.25,
                "rel_output_mse": 0.025,
            },
        },
    }
    summary = _assignment_cost_summary(
        costs,
        {"a": "NVFP4", "b": "MXFP8", "c": "BF16", "missing": "NVFP4"},
        stats={"a": {}, "b": {}},
    )

    assert abs(summary["output_mse_sum"] - 2.25) < 1e-12
    assert abs(summary["weight_mse_sum"] - 1.5) < 1e-12
    assert abs(summary["rel_output_mse_sum"] - 0.225) < 1e-12
    assert summary["predicted_dloss_sum"] is None
    assert summary["recorded_predicted_dloss_sum"] == 3.0
    # "b" has no predicted_dloss, so it has no price (#3448).
    assert summary["price_missing_count"] == 2
    assert summary["price_missing_sample"] == ["b", "missing"]
    assert summary["counts"]["output_mse"] == 3
    assert summary["counts"]["predicted_dloss"] == 2
    assert summary["missing_count"] == 1
    assert summary["missing_sample"] == ["missing"]


def test_calibration_provenance_hashes_repeats():
    repeat_a = torch.tensor([[1, 2, 3]], dtype=torch.long)
    repeat_b = torch.tensor([[4, 5, 6]], dtype=torch.long)

    single = _calibration_provenance([repeat_a])
    combined = _calibration_provenance([repeat_a, repeat_b])

    assert single["calib_hash"] == single["calib_repeat_hashes"][0]
    assert len(combined["calib_repeat_hashes"]) == 2
    assert combined["calib_hash"] != single["calib_hash"]


def test_production_cache_assignment_diagnostics_counts_misses(monkeypatch):
    cache = ProductionWeightCache(
        weights={("l.weight", "NVFP4"): torch.zeros(1, 1)},
        levers={},
    )
    assignment = {
        "l.weight": "NVFP4",
        "missing.weight": "NVFP4",
        "source.weight": "BF16",
    }

    strict = _production_cache_assignment_diagnostics(cache, assignment)
    assert strict["required_entries"] == 2
    assert strict["cache_hit_count"] == 1
    assert strict["cache_miss_count"] == 1
    assert strict["rtn_fallback_count"] == 0
    assert strict["strict"] is True

    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "0")
    permissive = _production_cache_assignment_diagnostics(cache, assignment)
    assert permissive["cache_hit_count"] == 1
    assert permissive["cache_miss_count"] == 1
    assert permissive["rtn_fallback_count"] == 1
    assert permissive["strict"] is False


def test_diagnostics_counts_packed_expert_misses_m4():
    # M4: the diagnostics must ask assignment_keys to INCLUDE packed experts,
    # otherwise packed-expert cache misses are silently skipped and the
    # validated-surrogate fail-fast never fires for MoE (it would abort later
    # in materialization with a less actionable message instead).
    class _FakeCache:
        def __init__(self):
            self.include_flag = None

        def assignment_keys(self, assignment, include_packed_experts=False):
            self.include_flag = include_packed_experts
            # the lone non-BF16 entry is a packed expert: counted as missing
            # only when the diagnostics opt into packed-expert coverage.
            missing = (
                [("model.layers.0.mlp.experts.gate_up_proj", "NVFP4")]
                if include_packed_experts else []
            )
            return [], missing

    cache = _FakeCache()
    diag = _production_cache_assignment_diagnostics(
        cache, {"model.layers.0.mlp.experts.gate_up_proj": "NVFP4"})
    assert cache.include_flag is True, \
        "diagnostics must pass include_packed_experts=True (M4)"
    assert diag["cache_miss_count"] == 1
    assert diag["missing_sample"][0][0].endswith("gate_up_proj")


# --------------------------------------------------------------------------
# R14 — held-out disjointness mechanized by hash
# --------------------------------------------------------------------------

def test_upstream_calibration_hashes_reads_meta_and_provenance():
    assert _upstream_calibration_hashes(
        {"meta": {"calib_hash": "aa"}}) == {"aa"}
    assert _upstream_calibration_hashes(
        {"provenance": {"calib_hashes": ["bb", "cc"]}}) == {"bb", "cc"}
    # Pre-R14 artifacts stamp nothing -> the check stays inert rather than guess.
    assert _upstream_calibration_hashes({"meta": {"nsamples": 8}}) == set()
    assert _upstream_calibration_hashes(None) == set()


def test_assert_calibration_disjoint_passes_on_disjoint_draws():
    checked = _assert_calibration_disjoint(
        ["sel1", "sel2"], {"probe": {"cost1"}, "cost": {"cost1", "cost2"}})
    assert checked["probe"]["overlap"] == []
    assert checked["cost"]["upstream_hashes"] == 2


def test_assert_calibration_disjoint_hard_errors_on_intersection():
    with pytest.raises(ValueError, match="held-out violation"):
        _assert_calibration_disjoint(["sel1", "shared"], {"cost": {"shared"}})


def test_calib_skip_first_on_wikitext_raises_instead_of_silently_skipping():
    """R14(iii): the wikitext branch computed `skip` and never applied it."""
    args = SimpleNamespace(
        calib_repeats=1, n_calib_samples=4, calib_skip_first=32,
        dataset="", calib_split="train", calib_seed=42, calib_seqlen=128,
        calib_repeat_seed_stride=1,
    )
    with pytest.raises(ValueError, match="only implemented for --dataset"):
        load_validation_calibration(object(), CalibrationRequest.from_namespace(args)).selection_repeats

    # No skip requested -> the wikitext branch is untouched.
    args.calib_skip_first = 0
    calls = {}

    def _fake_loader(tokenizer, n, seqlen, *, split, seed):
        calls["seed"] = seed
        return torch.zeros(n, seqlen, dtype=torch.long)

    from prismaquant import calibration_data
    original = calibration_data.load_wikitext_calibration_windowed
    calibration_data.load_wikitext_calibration_windowed = _fake_loader
    try:
        repeats = load_validation_calibration(object(), CalibrationRequest.from_namespace(args)).selection_repeats
    finally:
        calibration_data.load_wikitext_calibration_windowed = original
    assert len(repeats) == 1 and repeats[0].shape == (4, 128)
    assert calls["seed"] == 42


def test_calibration_provenance_hashes_are_per_repeat():
    repeats = [torch.arange(8).reshape(2, 4), torch.arange(8, 16).reshape(2, 4)]
    prov = _calibration_provenance(repeats)
    assert len(prov["calib_repeat_hashes"]) == 2
    assert len(set(prov["calib_repeat_hashes"])) == 2
    # The combined digest is a different construction from the element hashes,
    # which is why the disjointness check intersects the ELEMENTS.
    assert prov["calib_hash"] not in prov["calib_repeat_hashes"]


def test_temporary_validation_environment_restores_after_failure(monkeypatch):
    import os
    from prismaquant.validate_assignments_kl import _temporary_env

    name = "PRISMAQUANT_TEST_TEMPORARY_ENV"
    for previous in (None, "original"):
        if previous is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, previous)
        with pytest.raises(RuntimeError, match="validation failed"):
            with _temporary_env(name, "temporary"):
                assert os.environ[name] == "temporary"
                raise RuntimeError("validation failed")
        assert os.environ.get(name) == previous


# --- moved from test_validation_price_diagnostic.py -----------------------------------------

def test_a_row_without_predicted_dloss_is_unknown_instead_of_a_zero_price():
    summary = _assignment_cost_summary(
        {'u': {'NVFP4': {'output_mse': 3.0, 'output_mse_measured': True}}},
        {'u': 'NVFP4'}, stats={'u': {}})
    assert summary['predicted_dloss_sum'] is None
    assert summary['price_missing_count'] == 1


def test_diagnostic_is_independent_of_unrecorded_operator_environment(monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_COST_UCB_Z', '99')
    summary = _assignment_cost_summary(
        {'u': {'FP8_E4M3': {'predicted_dloss': 3.0, 'predicted_dloss_stderr': 0.5,
                            'output_mse': 3.0, 'output_mse_measured': True}}},
        {'u': 'FP8_E4M3'}, stats={'u': {}})
    assert summary['predicted_dloss_sum'] == 3.0
    assert summary['predicted_dloss_basis'] == 'unadjusted_cost_row_estimate'


def test_unknown_activation_at_the_optimal_zero_price_withholds_the_estimate():
    summary = _assignment_cost_summary(
        {'u': {'NVFP4': {'predicted_dloss': 0.0, 'weight_mse': 0.0,
                        'output_mse': 0.0, 'output_mse_measured': False}}},
        {'u': 'NVFP4'}, stats={'u': {}})
    assert summary['predicted_dloss_sum'] is None
    assert summary['price_missing_count'] == 1


# --- moved from test_validated_frontier_holdout.py ------------------------------------------
# Selection excludes the checked fit prefix of the actual captured draw.

class PositionTokenizer:
    eos_token_id = 999

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([
            [int(value) for value in text.split(",")]], dtype=torch.long))


def _args(**kw):
    base = dict(
        dataset="fake.jsonl", n_calib_samples=4, calib_seqlen=8,
        calib_repeats=1, calib_seed=42, calib_skip_first=0,
        calib_split="train", calib_repeat_seed_stride=997,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_skip_first_uses_the_actual_owned_fit_and_selection_windows(tmp_path):
    corpus = tmp_path / "holdout.jsonl"
    corpus.write_text("".join(json.dumps({"text": ",".join(
        str(row * 100 + col) for col in range(8))}) + "\n" for row in range(8)))
    tokenizer = PositionTokenizer()
    request = CalibrationRequest.from_namespace(_args(
        dataset=str(corpus), calib_skip_first=4))
    draw = load_validation_calibration(tokenizer, request)
    assert torch.equal(draw.fit_ids, calibration_data.load_calibration(
        tokenizer, str(corpus), 4, 8, calib_seed=42))
    assert len(draw.selection_repeats) == 1
    assert draw.selection_repeats[0].shape == (4, 8)
    # IDs in this fixture identify unique corpus positions, including across documents.
    assert set(draw.fit_ids.flatten().tolist()).isdisjoint(
        draw.selection_repeats[0].flatten().tolist())


def test_skip_first_threads_seed_and_repeats(monkeypatch):
    calls = []

    def fake_loader(tokenizer, source, n_samples, seqlen, *, calib_seed=42):
        calls.append({"n": n_samples, "seed": calib_seed})
        return torch.arange(n_samples * seqlen).reshape(n_samples, seqlen)

    monkeypatch.setattr(calibration_data, "load_calibration", fake_loader)
    reps = load_validation_calibration(
        None, CalibrationRequest.from_namespace(_args(calib_repeats=3, calib_skip_first=2, calib_seed=7))).selection_repeats
    assert len(reps) == 3
    assert calls[0]["seed"] == 7
    assert calls == [{"n": 3 * 4 + 2, "seed": 7}, {"n": 2, "seed": 7}]


def test_skip_first_insufficient_corpus_raises(monkeypatch):
    def short(tokenizer, source, n_samples, seqlen, *, calib_seed=42):
        n = min(n_samples, 5)
        return torch.arange(n * seqlen).reshape(n, seqlen)
    monkeypatch.setattr(calibration_data, "load_calibration", short)
    with pytest.raises(RuntimeError, match="skip-first"):
        load_validation_calibration(
            None, CalibrationRequest.from_namespace(_args(calib_skip_first=4))).selection_repeats
