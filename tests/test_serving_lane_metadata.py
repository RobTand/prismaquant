"""Test lane declarations, activation pricing, and provenance for the stock allocator.

No live profile declares a serving lane. A synthetic profile exercises the parser.
The selection and applicability reports must still account for every unit.
"""
from __future__ import annotations

import json
import pickle
import sys

import pytest

import prismaquant.allocator as alloc
from prismaquant import serving_profiles as sp
from test_footprint import _write_safetensors


def test_profiles_without_a_declared_lane_return_none():
    assert sp.serving_lane_route("research", "FP8_CB_K36") is None
    assert sp.serving_lane_route("research", "NVFP4") is None


def test_a_unit_with_no_candidate_is_stamped_unrecorded_not_omitted():
    """``activation_pricing_branches`` must account for every selected unit.

    An expanded member of an aggregated super item has no ``Candidate`` of its
    own, so nothing recorded which estimator priced its activation side.  The
    honest answer is the ``unrecorded`` bucket: a census that silently dropped
    those rows would make the branch histogram sum to fewer units than the
    assignment, and "no row" would read as "no activation cost" -- the same
    absence-as-evidence error the ``no_declared_lane`` count exists to stop.

    This is the assertion that rode the deleted CB test above; it is profile
    independent, so it is pinned here against ``research``.
    """
    from prismaquant.allocator_candidates import (
        selection_serving_lane_provenance,
    )

    assignment = {
        "model.layers.0.mlp.gate_proj": "NVFP4",
        "model.layers.0.mlp.up_proj": "NVFP4",
        "model.layers.0.mlp.down_proj": "FP8_E4M3",
    }
    report = selection_serving_lane_provenance(
        assignment, candidates=None, target_profile="research")

    branches = report["activation_pricing_branches"]
    assert branches == {"unrecorded": 3}
    assert sum(branches.values()) == report["units_total"] == len(assignment)
    # `research` declares no lane, so the route census says so rather than
    # reporting a clean bill.
    assert report["route_status_counts"] == {"no_declared_lane": 3}


# ---------------------------------------------------------------------------
# 4. End to end: the shipped selection.json
# ---------------------------------------------------------------------------
#
# Same synthetic-checkpoint + stubbed-solver harness as
# tests/test_allocator_byte_budget_selection.py, so what is pinned is the code
# that ships selections rather than a helper beside it.

_NAMES = [f"model.layers.{i}.self_attn.o_proj" for i in range(4)]
_CALIBRATION_NAMES = _NAMES[:2]
_OUT = _IN = 256
_OVERHEAD_RESERVE = 512
_FLOOR_TENSORS = {
    "model.embed_tokens.weight": ("BF16", (512, 64)),
    "lm_head.weight": ("BF16", (512, 64)),
    "model.norm.weight": ("BF16", (64,)),
}


def _fixture(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    tensors = dict(_FLOOR_TENSORS)
    for n in _NAMES:
        tensors[f"{n}.weight"] = ("BF16", (_OUT, _IN))
    _write_safetensors(model_dir / "model-00001.safetensors", tensors)
    stats = {
        n: {"n_params": _OUT * _IN,
            "in_features": _IN, "out_features": _OUT}
        for n in _NAMES
    }
    probe = {"stats": stats, "meta": {"model": str(model_dir)}}
    costs = {"costs": {}}
    for i, n in enumerate(_NAMES):
        if n in _CALIBRATION_NAMES:
            # Measured dense rows with no predicted_dloss: calibration
            # evidence for both families, never a price (#3448). The bit-exact
            # BF16 rung keeps the unit priceable.
            costs["costs"][n] = {
                "NVFP4": {"weight_mse": 1e-4, "output_mse": 4e-4,
                          "output_mse_measured": True},
                "FP8_E4M3": {"weight_mse": 1e-6, "output_mse": 2e-6,
                             "output_mse_measured": True},
                "BF16": {"weight_mse": 0.0},
            }
        else:
            # Weight-only rows, i.e. the mixed-estimator shape P5a exists for.
            costs["costs"][n] = {
                "NVFP4": {"predicted_dloss": 1e-4 * (1.0 + 0.1 * i),
                          "output_mse_measured": False},
                "FP8_E4M3": {"predicted_dloss": 1e-6 * (1.0 + 0.1 * i),
                             "output_mse_measured": False},
                "BF16": {"weight_mse": 0.0},
            }
    costs.update({
        "meta": {"formats": ["NVFP4", "FP8_E4M3", "BF16"]},
        # A stale cost run's codebook-ladder verdict (the retired codebook
        # lane, archived 2026-09-25, #1304). The allocator no longer
        # republishes it; the payload must still load.
        "provenance": {
            "cb_ladder_cross_family_verdict": {
                "schema": "prismaquant.cb_ladder.cross_family_verdict.v1",
                "verdict": "fail",
                "cross_family_comparison_publishable": False,
                "detail": "synthetic asymmetric bands",
            }
        },
    })
    probe_p = tmp_path / "probe.pkl"
    cost_p = tmp_path / "cost.pkl"
    probe_p.write_bytes(pickle.dumps(probe))
    cost_p.write_bytes(pickle.dumps(costs))
    return model_dir, probe_p, cost_p, stats


def _stub_solver(fmt):
    """Assign ``fmt`` wherever it is a candidate, else the BF16 terminal."""
    def solve(stats, candidates, target_bits, format_specs, format_rank,
              bit_precision, **kw):
        assign = {n: fmt if any(c.fmt == fmt for c in candidates[n]) else "BF16"
                  for n in candidates}
        total_params = sum(stats[n]["n_params"] for n in assign)
        bits = sum(
            8.0 * next(c for c in candidates[n] if c.fmt == assign[n]).memory_bytes
            for n in assign
        )
        achieved = bits / max(total_params, 1)
        diag = kw.get("diagnostics")
        if diag is not None:
            diag.update({"feasible": True, "achieved_bits": achieved,
                         "predicted_dloss": None, "evals": 1})
        return assign, achieved
    return solve


def test_selection_json_carries_the_p5a_and_p5b_provenance(
        monkeypatch, tmp_path):
    """The P5a pricing record and the P5b serving-lane split must be
    recoverable from the shipped artifact, not from the producer commit that
    made it."""
    model_dir, probe_p, cost_p, stats = _fixture(tmp_path)
    monkeypatch.setattr(alloc, "solve_with_promotion", _stub_solver("NVFP4"))
    lc = tmp_path / "layer_config.json"
    csv = tmp_path / "pareto.csv"
    monkeypatch.setattr(sys, "argv", [
        "allocator",
        "--probe", str(probe_p),
        "--costs", str(cost_p),
        "--formats", "NVFP4,FP8_E4M3,BF16",
        # The two calibration-only units sit at BF16, so the mix lands near
        # 10.3 bpp: 10.5 keeps a reachable rung on the grid.
        "--pareto-targets", "4.6,8.2,10.5",
        "--target-disk-gb", repr(1.0),
        "--layer-config", str(lc),
        "--pareto-csv", str(csv),
        "--artifact-overhead-reserve-bytes", str(_OVERHEAD_RESERVE),
        "--allow-default-profile",
    ])
    alloc.main()
    selection = json.loads((tmp_path / "selection.json").read_text())

    pricing = selection["activation_fair_pricing"]
    assert pricing["schema"] == "prismaquant.activation_fair_pricing.v1"
    assert pricing["env_flag"] == "PRISMAQUANT_ACTIVATION_FAIR_PRICING"
    assert pricing["functional_form"].startswith("per_family_multiplicative")
    # Both act-quantizing families have measured rows here, so both calibrate
    # and no weight-only row is left uncorrected.
    assert set(pricing["families"]) == {"nv", "fp"}
    assert pricing["families"]["nv"]["penalty"] == pytest.approx(4.0)
    assert pricing["families"]["fp"]["penalty"] == pytest.approx(2.0)
    assert pricing["uncalibrated_families"] == []

    lanes = selection["serving_lane_provenance"]
    assert lanes["schema"] == sp.SERVING_LANE_SCHEMA
    assert lanes["units_total"] == len(_NAMES)
    # `research` (the default profile here) declares no CB lane, so every
    # selected unit reports laneless rather than claiming a fast path.
    assert lanes["route_status_counts"] == {"no_declared_lane": len(_NAMES)}
    # The weight-only units took the calibrated branch; the calibration-only
    # units carry no NVFP4 price and land on their bit-exact BF16 rung.
    assert lanes["activation_pricing_branches"] == {
        "weight_only_activation_calibrated": len(_NAMES) - len(_CALIBRATION_NAMES),
        "bit_exact": len(_CALIBRATION_NAMES)}


def test_the_applicability_report_carries_the_same_blocks(
        monkeypatch, tmp_path):
    """The byte-budget selection is optional; the applicability report is
    written on every run, so the P5 records must live there too."""
    _model_dir, probe_p, cost_p, _stats = _fixture(tmp_path)
    monkeypatch.setattr(alloc, "solve_with_promotion", _stub_solver("NVFP4"))
    lc = tmp_path / "layer_config.json"
    csv = tmp_path / "pareto.csv"
    monkeypatch.setattr(sys, "argv", [
        "allocator",
        "--probe", str(probe_p),
        "--costs", str(cost_p),
        "--formats", "NVFP4,FP8_E4M3,BF16",
        "--pareto-targets", "10.5",
        "--target-bits", "10.5",
        "--layer-config", str(lc),
        "--pareto-csv", str(csv),
        "--allow-default-profile",
    ])
    alloc.main()
    report = json.loads(
        (tmp_path / "format_applicability.json").read_text())
    assert report["activation_fair_pricing"]["enabled"] is True
    assert report["serving_lanes"]["target_profile"] == "research"


def test_the_serving_lanes_parser_still_parses_a_declared_lane():
    """One synthetic declaration, exercising every structured field a gate
    reads: the route status source's ``structures`` (principle 9 wants
    ``route_status`` in a field, never in prose), the activation contract,
    the fallback route, and the version-keyed fused mid-M table whose empty
    resolution is the designed fail-closed answer."""
    profile = sp.ServingProfile.from_dict({
        "id": "synthetic_lane_parser_probe",
        "description": "test-local; never written to serving_profile_specs/",
        "emulation_only": True,
        "serving_lanes": [
            {
                "id": "synthetic_native_lane",
                "formats": ["NVFP4"],
                "activation_contract": "w4a4-nvfp4-e2m1-fp8-block16",
                "fallback_route": "expand_and_gemm",
                "detail": "synthetic; asserts the parser, not a runtime",
                "fused_mid_m": {
                    "m_range": [8, 64],
                    "rungs_by_runtime_version": {"9.9.9": [28, 32]},
                },
                "route_status_source": {
                    "attestation": "synthetic.lane_eligibility",
                    "structures": ["dense", "routed_moe"],
                },
            }
        ],
    })

    assert len(profile.serving_lanes) == 1
    lane = profile.serving_lanes[0]
    assert lane.id == "synthetic_native_lane"
    assert lane.formats == ("NVFP4",)
    assert lane.activation_contract == "w4a4-nvfp4-e2m1-fp8-block16"
    assert lane.fallback_route == "expand_and_gemm"
    assert lane.fused_mid_m_range == (8, 64)
    assert lane.fused_mid_m_rungs_by_runtime_version == (("9.9.9", (28, 32)),)
    assert lane.route_status_structures == ("dense", "routed_moe")

    # and the lane resolves for a format it covers, and only for one it covers
    assert lane.covers("NVFP4")
    assert not lane.covers("FP8_DYNAMIC")
    resolved = profile.serving_lane_for("NVFP4", runtime_version="9.9.9")
    assert resolved is not None
    assert resolved.activation_contract == "w4a4-nvfp4-e2m1-fp8-block16"
    # An UNDECLARED runtime version backs nothing -- the fail-closed direction
    # the docstring on ServingLaneSpec calls out.
    other = profile.serving_lane_for("NVFP4", runtime_version="0.0.0")
    assert other is not None
    assert not other.fused_mid_m_backed


def test_no_live_serving_profile_declares_a_serving_lane():
    """Load each profile to include any declarations that it inherits."""
    names = sp.serving_profile_names()
    assert names, "serving profile vocabulary is empty"
    for name in names:
        profile = sp.load_serving_profile(name)
        assert profile.serving_lanes == (), (
            f"{name} declares serving_lanes {[lane.id for lane in profile.serving_lanes]}")
        assert sp.serving_lane_catalog(name)["lanes"] == {}, name
