from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import math

import pytest


from prismaquant.footprint import assignment_serialization_sha256
from prismaquant.layer_config import BODY_ASSIGNMENT_BPP_SCOPE as BODY_BPP, RESOLVED_ASSIGNMENT_SCHEMA
from prismaquant.select_validated_frontier import (
    DEFAULT_TAIL_ETA,
    DEFAULT_TAIL_VETO,
    _frontier_from_rows,
    _kneedle_convex_decreasing,
    _log_error_values,
    _saturation_pick,
    leave_one_out_kneedle_diagnostic,
    main,
    measured_frontier,
    measured_rows,
    practical_knee,
    select_frontier_point,
    spearman_rank_correlation,
    tail_eta_auto,
    tail_veto_inert_reason,
    worst_rank_inversion,
)


# What the retired codebook lane (archived 2026-09-25, #1304) wrote into a
# layer_config or assignment as its global serialization stamp. A stale one
# must be dropped, never carried onto a new selection.
_STALE_CB_STAMP = {"schema": "prismaquant.cb_serialized_payload.v2",
                   "formats": ["NVFP4_CB_K16"]}


def _selector_args(validation, layer_config, assignment, summary, *options, mode="best-kl"):
    return [
        "--validation-json", str(validation), "--mode", mode,
        "--output-layer-config", str(layer_config), "--output-assignment", str(assignment),
        "--output-summary", str(summary), *options,
    ]


@pytest.mark.parametrize("change", [
    "outer-absent", "outer-conflict", "missing-scope", "mixed-scope", "mixed-draw",
    "mixed-cache", "mixed-checkpoint", "mixed-render",
])
def test_selector_binds_verified_inputs_and_checks_every_scope(tmp_path, change):
    source = tmp_path / "source"
    assignment = {"model.layers.0.mlp.down_proj": "NVFP4"}
    source.write_text(json.dumps({"assignment": assignment}))
    rows = [
        {"label": label, "path": str(source), "bpp": 4.0, "bpp_scope": BODY_BPP, "kl_mean": kl,
         "assignment_sha256": assignment_serialization_sha256(assignment)}
        for label, kl in (("better", 0.01), ("worse", 0.02))
    ]
    receipt = fixture_kl_receipt({"results": rows})
    better, worse = receipt["results"]
    resolved = better["resolved_assignment_payload"]
    evidence = resolved["measurement_inputs"]
    if change == "outer-conflict":
        better["measurement_inputs"] = dict(evidence, cache_sha256="d" * 64)
    if change == "missing-scope":
        del worse["kl_scope"]
    if change == "mixed-scope":
        worse["kl_scope"] = "full_sequence"
        worse_resolved = worse["resolved_assignment_payload"]
        worse_resolved["measurement_inputs"] = dict(evidence, kl_scope="full_sequence")
        worse["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(worse_resolved)
        for select in (measured_frontier, select_frontier_point):
            with pytest.raises(ValueError, match="common checkpoint binding"):
                select([better, worse])
    if change == "mixed-draw":
        worse_resolved = worse["resolved_assignment_payload"]
        worse_resolved["measurement_inputs"] = dict(evidence, draw_digest="f" * 32)
        worse["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(worse_resolved)
        for select in (measured_frontier, select_frontier_point):
            with pytest.raises(ValueError, match="common checkpoint binding"):
                select([better, worse])
    if change in ("mixed-cache", "mixed-checkpoint", "mixed-render"):
        worse_resolved = worse["resolved_assignment_payload"]
        binding = evidence["source_binding"]
        checkpoint = dict(binding["checkpoint"], shards=[{"name": "model.safetensors", "size": 32, "sha256": "e" * 64}])
        del checkpoint["content_sha256"]
        checkpoint["content_sha256"] = _canonical_payload_sha256(checkpoint)
        unit, fmt = next(iter(assignment.items()))
        if change == "mixed-render":
            evidence = dict(evidence, render_files=[[unit, fmt, "a" * 64]])
            resolved["measurement_inputs"] = evidence
            better["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(resolved)
        changes = {
            "mixed-cache": {"cache_sha256": "d" * 64},
            "mixed-checkpoint": {"source_binding": dict(binding, checkpoint=checkpoint)},
            "mixed-render": {"render_files": [[unit, fmt, "b" * 64]]},
        }[change]
        worse_resolved["measurement_inputs"] = dict(evidence, **changes)
        worse["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(worse_resolved)
        for select in (measured_frontier, select_frontier_point):
            with pytest.raises(ValueError, match="common checkpoint binding|Conflicting disk render digests"):
                select([better, worse])
    validation, flat, envelope, summary = (tmp_path / name for name in ("validation", "flat", "envelope", "summary"))
    validation.write_text(json.dumps(receipt))
    args = _selector_args(validation, flat, envelope, summary)
    if change == "outer-absent":
        assert main(args) == 0
        expected = dict(evidence, assignment_sha256=assignment_serialization_sha256(assignment))
        for output in (flat, envelope):
            assert json.loads(output.read_text())["__prismaquant__"]["measurement_inputs"] == expected
    else:
        with pytest.raises(ValueError, match=("outside the verified assignment payload|differs from its measurement scope|"
                                              "common checkpoint binding|Conflicting disk render digests|"
                                              "calibration draw")):
            main(args)
        assert not any(path.exists() for path in (flat, envelope, summary))


def _with_verified_allocations(tmp_path, rows):
    assignment = {"model.layers.0.mlp.down_proj": "NVFP4"}
    path = tmp_path / "allocation.json"
    path.write_text(json.dumps({"assignment": assignment}))
    return [dict(bpp_scope=BODY_BPP) | row | dict(path=str(path), label=row.get("label", Path(row["path"]).stem),
                       assignment_sha256=assignment_serialization_sha256(assignment)) for row in rows]


def _sat_results(tmp_path, stderr):
    # flat tail (6.0..8.0 within noise of asymptote), decreasing before it
    rows = [(4.5, 0.10), (5.0, 0.06), (6.0, 0.030), (7.0, 0.029), (8.0, 0.028)]
    out = []
    for bpp, kl in rows:
        r = {"label": f"a{bpp}", "path": f"/x/a{bpp}.json", "bpp": bpp,
             "last_token_kl": kl, "format_counts": {}}
        if stderr is not None:
            r["kl_stderr"] = stderr
        out.append(r)
    return _with_verified_allocations(tmp_path, out)


def test_cli_help_renders_literal_percent(capsys):
    # 3.14 validates help on add_argument; older Python validates on --help.
    with pytest.raises(SystemExit) as exited:
        main(["--help"])
    assert exited.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "(2.0 ~= 95%)." in help_text
    assert "95%%" not in help_text


def test_saturation_mode_picks_bstar_with_real_stderr(tmp_path):
    sel, frontier = select_frontier_point(
        _sat_results(tmp_path, 3e-3), mode="saturation", sat_z=2.0)
    assert sel["bpp"] == 6.0   # 6/7/8 indistinguishable within the band -> B*=6
    idx, sat = _saturation_pick(frontier, 2.0)
    assert sat["no_noise_floor"] is False
    assert frontier[idx]["bpp"] == 6.0


def test_saturation_mode_zero_stderr_flags_no_noise_floor(tmp_path):
    sel, frontier = select_frontier_point(
        _sat_results(tmp_path, 0.0), mode="saturation", sat_z=2.0)
    assert sel["bpp"] == 8.0   # band collapses -> densest asymptote (most bits)
    _idx, sat = _saturation_pick(frontier, 2.0)
    assert sat["no_noise_floor"] is True


def test_saturation_mode_missing_stderr_key_is_no_noise_floor(tmp_path):
    # rows entirely lacking kl_stderr must not KeyError; treated as 0 stderr.
    sel, frontier = select_frontier_point(
        _sat_results(tmp_path, None), mode="saturation", sat_z=2.0)
    _idx, sat = _saturation_pick(frontier, 2.0)
    assert sat["no_noise_floor"] is True
    assert sel["bpp"] == 8.0


def test_saturation_single_point_frontier_does_not_crash(tmp_path):
    res = [{"label": "only", "path": "/x/only.json", "bpp": 6.0,
            "last_token_kl": 0.03, "kl_stderr": 1e-3}]
    sel, frontier = select_frontier_point(_with_verified_allocations(tmp_path, res), mode="saturation", sat_z=2.0)
    assert sel["bpp"] == 6.0 and len(frontier) == 1


def test_measured_frontier_drops_dominated_points(tmp_path):
    results = _with_verified_allocations(tmp_path, [
        {"label": "a", "path": "a.json", "bpp": 4.5, "last_token_kl": 0.20},
        {"label": "b", "path": "b.json", "bpp": 4.6, "last_token_kl": 0.30},
        {"label": "c", "path": "c.json", "bpp": 5.0, "last_token_kl": 0.10},
        {"label": "d", "path": "d.json", "bpp": 5.5, "last_token_kl": 0.09},
    ])

    frontier = measured_frontier(results)

    assert [row["label"] for row in frontier] == ["a", "c", "d"]


def test_measured_rows_keep_dominated_points_for_diagnostics(tmp_path):
    results = _with_verified_allocations(tmp_path, [
        {"label": "a", "path": "a.json", "bpp": 4.5, "last_token_kl": 0.10},
        {"label": "b", "path": "b.json", "bpp": 4.6, "last_token_kl": 0.30},
        {"label": "c", "path": "c.json", "bpp": 5.0, "last_token_kl": 0.05},
    ])

    assert [row["label"] for row in measured_rows(results)] == ["a", "b", "c"]
    assert [row["label"] for row in measured_frontier(results)] == ["a", "c"]


def test_select_frontier_best_kl(tmp_path):
    results = [
        {"label": "a", "path": "a.json", "bpp": 4.5, "last_token_kl": 0.20},
        {"label": "b", "path": "b.json", "bpp": 5.0, "last_token_kl": 0.10},
        {"label": "c", "path": "c.json", "bpp": 5.5, "last_token_kl": 0.11},
    ]

    selected, frontier = select_frontier_point(_with_verified_allocations(tmp_path, results), mode="best-kl")

    assert selected["label"] == "b"
    assert [row["label"] for row in frontier] == ["a", "b"]


def _budget_rows(tmp_path, *points):
    return _with_verified_allocations(tmp_path, [
        {"label": str(bpp), "path": f"{bpp}.json", "bpp": bpp, "kl": kl,
         "artifact_bytes": size, "artifact_byte_scope": (
             "selection_upper_bound_tensor_payload_plus_operator_non_tensor_reserve"
         )}
        for bpp, kl, size in points
    ])


def test_decode_modes_keep_fast_rows_outside_the_kl_envelope(tmp_path):
    rows = [dict(label="slow", path="slow.json", bpp=4, kl=.03, kl_max=.1, itl_p50_ms=27, decode_tok_per_j=6),
            dict(label="fast", path="fast.json", bpp=5, kl=.031, kl_max=.09, itl_p50_ms=21, decode_tok_per_j=13),
            dict(label="bad-tail", path="tail.json", bpp=6, kl=.031, kl_max=.2, itl_p50_ms=10, decode_tok_per_j=20),
            dict(label="bad-kl", path="kl.json", bpp=7, kl=.15, kl_max=.08, itl_p50_ms=10, decode_tok_per_j=25)]
    rows = _with_verified_allocations(tmp_path, [row | {"decode_workload": "B8"} for row in rows])
    assert select_frontier_point(rows, mode="best-kl")[0]["label"] == "slow"
    for mode in ("latency-constrained", "best-tok-per-j"):
        vetoed = []
        selected, frontier = select_frontier_point(rows, mode=mode, max_itl_p50_ms=23, max_kl_delta=.002,
                                                   tail_veto="kl_max", vetoed=vetoed)
        assert selected["label"] == "fast"
        assert [r["label"] for r in frontier] == ["slow"]
        assert [(r["label"], r["veto_reason"]) for r in vetoed] == [("bad-tail", "tail_regression")]
        decision = selected["decode_selection"]
        assert decision["best_kl_label"] == "slow" and decision["delta_kl"] == pytest.approx(.001)
        assert decision["eligible_count"] == 1 and decision["decode_workload"] == "B8"
    with pytest.raises(ValueError, match="no measured allocation fits"):
        select_frontier_point(rows[:2], mode="latency-constrained", max_itl_p50_ms=23, max_kl_delta=0)


@pytest.mark.parametrize(("timing", "reason"), [(None, "requires measured itl_p50_ms"), (0, "must be finite and positive"),
                                               (float("inf"), "must be finite and positive")])
def test_latency_cap_refuses_missing_or_invalid_metrics(tmp_path, timing, reason):
    rows = _with_verified_allocations(tmp_path, [dict(path="allocation.json", bpp=4, kl=.1, itl_p50_ms=timing,
                                                     decode_workload="B8")])
    with pytest.raises(ValueError, match=reason):
        select_frontier_point(rows, mode="latency-constrained", max_itl_p50_ms=23)


@pytest.mark.parametrize("mode", ["latency-constrained", "best-tok-per-j", "best-kl"])
@pytest.mark.parametrize("scope", [None, "B1"])
def test_comparison_scope_precedes_tail_veto(tmp_path, mode, scope):
    rows = _with_verified_allocations(tmp_path, [
        dict(path="slow.json", bpp=4, kl=.03, kl_max=.1, decode_workload="B8", decode_tok_per_j=7, itl_p50_ms=20),
        dict(path="fast.json", bpp=5, kl=.01, kl_max=.2, decode_workload=scope)
        | (dict(decode_tok_per_j=40, itl_p50_ms=3) if scope else {}),
    ])
    options = dict(mode=mode, tail_veto="kl_max", decode_workload="B8")
    if mode != "best-kl":
        options.update(max_itl_p50_ms=25, max_kl_delta=.03)
    vetoed = []
    with pytest.raises(ValueError, match="one common decode_workload"):
        select_frontier_point(rows, vetoed=vetoed, **options)
    assert vetoed == []
    rows[1]["decode_workload"] = "B8"
    assert select_frontier_point(rows, vetoed=vetoed, **options)[0]["label"] == "slow"
    assert [row["label"] for row in vetoed] == ["fast"]
    with pytest.raises(ValueError, match="does not match requested B1"):
        select_frontier_point(rows, **(options | {"decode_workload": "B1"}))


def test_whole_model_bpp_requires_explicit_totals(tmp_path):
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"total_unique_params": 400, "total_disk_bytes": 280}))
    measured, = measured_rows([dict(path=str(artifact), bpp=4.25, kl=.03, bpp_scope=BODY_BPP, whole_artifact_upper_bound_bytes=900)])
    assert measured["bpp"] == measured["quantizable_bpp"] == 4.25
    assert measured["whole_model_disk_bpp"] == 5.6
    assert measured["artifact_bytes"] == 900
    assert measured["whole_model_resident_bpp"] is None
    assert measured["whole_model_resident_bpp_reason"] == "missing total_resident_bytes"


@pytest.mark.parametrize(("counts", "error"), [
    ({"total_resident_bytes": 59}, "reconciled rank sum"),
    ({"total_disk_bytes": 39}, "below wire_bytes"),
    ({"total_unique_params": 79}, "below quantizable_params"),
])
def test_selector_checks_legacy_totals_against_model_accounting(tmp_path, counts, error):
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(dict(resident_by_rank=[40, 20], wire_bytes=40)))
    row = dict(path=str(artifact), bpp=4.25, kl=.03, bpp_scope=BODY_BPP, bpp_quantizable_params=80)
    totals = dict(total_resident_bytes=60, total_disk_bytes=40, total_unique_params=80)
    measured, = measured_rows([row | totals])
    assert measured["whole_model_disk_bpp"] == 4 and measured["whole_model_resident_bpp"] == 6
    with pytest.raises(ValueError, match=error):
        measured_rows([row | totals | counts])


def test_selector_rejects_resident_total_below_fixed_floor_without_ranks(tmp_path):
    row = dict(
        label="floor-only", path="floor.json", bpp=4.25, kl=0.03,
        fixed_resident_bytes=100, total_resident_bytes=1, total_unique_params=100,
    )
    with pytest.raises(ValueError, match="below the fixed floor"):
        measured_frontier(_with_verified_allocations(tmp_path, [row]))


def test_measured_frontier_verifies_identity_before_tail_veto(tmp_path):
    valid = _with_verified_allocations(
        tmp_path,
        [{"label": "valid", "path": "valid.json", "bpp": 5.0, "last_token_kl": 0.10, "kl_max": 0.50}],
    )[0]
    unverified = {
        "label": "unverified", "path": str(tmp_path / "missing.json"),
        "bpp": 4.5, "last_token_kl": 0.12, "kl_max": 0.10,
    }
    with pytest.raises(ValueError, match="requires a readable assignment"):
        measured_frontier([unverified, valid], tail_veto="kl_max")


def test_resolved_payload_ignores_replaced_source_accounting(tmp_path):
    replaced = tmp_path / "replaced.json"
    replaced.write_text(json.dumps({
        "assignment": {"other": "NVFP4"},
        "total_disk_bytes": 800,
        "total_unique_params": 80,
        "whole_artifact_upper_bound_bytes": 999,
    }))
    assignment = {"layer": "BF16"}
    digest = assignment_serialization_sha256(assignment)
    resolved_payload = {"schema": RESOLVED_ASSIGNMENT_SCHEMA, "assignment": assignment, "assignment_sha256": digest}
    row = {
        "label": "resolved",
        "path": str(replaced),
        "bpp_scope": BODY_BPP, "bpp": 4.5,
        "last_token_kl": 0.10,
        "assignment_sha256": digest,
        "resolved_assignment_payload": resolved_payload,
        "resolved_assignment_payload_sha256": _canonical_payload_sha256(resolved_payload),
    }
    measured, = measured_frontier([row])
    assert measured["whole_model_disk_bpp"] is None
    assert measured["whole_model_disk_bpp_reason"] == "missing total_unique_params, total_disk_bytes"
    assert measured["artifact_bytes"] is None

    bound_payload = {
        "schema": RESOLVED_ASSIGNMENT_SCHEMA,
        "assignment": assignment,
        "assignment_sha256": digest,
        "total_disk_bytes": 280,
        "total_unique_params": 400,
        "whole_artifact_upper_bound_bytes": 320,
    }
    bound_row = row | {
        "resolved_assignment_payload": bound_payload,
        "resolved_assignment_payload_sha256": _canonical_payload_sha256(bound_payload),
    }
    bound_measured, = measured_frontier([bound_row])
    assert bound_measured["whole_model_disk_bpp"] == 5.6
    assert bound_measured["artifact_bytes"] == 320


def test_budget_filters_bytes_before_kl_envelope(tmp_path):
    rows = _budget_rows(tmp_path, (4, 1, 101), (5, 2, 100))

    selected, frontier = select_frontier_point(rows, mode="budget", budget_bytes=100)

    assert selected["label"] == "5"
    assert [row["artifact_bytes"] for row in frontier] == [100]


def test_budget_filters_bytes_before_tail_veto(tmp_path):
    rows = _budget_rows(tmp_path, (4, 2, 101), (5, 1, 100))
    rows[0]["kl_max"], rows[1]["kl_max"] = 3, 4

    selected, frontier = select_frontier_point(
        rows, mode="budget", budget_bytes=100, tail_veto="kl_max",
    )

    assert selected["label"] == "5"
    assert [row["artifact_bytes"] for row in frontier] == [100]


def test_budget_compares_large_byte_counts_exactly(tmp_path):
    cap = 2**53
    rows = _budget_rows(tmp_path, (4, 2, cap), (5, 1, cap + 1))

    selected, frontier = select_frontier_point(rows, mode="budget", budget_bytes=cap)

    assert selected["label"] == "4"
    assert [row["artifact_bytes"] for row in frontier] == [cap]


def test_budget_zero_noise_floor_keeps_strict_kl_improvement(tmp_path):
    rows = _budget_rows(tmp_path, (4, 1, 99), (5, 1 - 5e-13, 100))

    selected, frontier = select_frontier_point(
        rows, mode="budget", budget_bytes=100, kl_noise_floor=0,
    )

    assert selected["label"] == "5"
    assert [row["label"] for row in frontier] == ["4", "5"]


@pytest.mark.parametrize("cap, size, error", [
    (True, 1, "nonnegative integer"),
    (-1, 1, "nonnegative integer"),
    (1.0, 1, "nonnegative integer"),
    ("1", 1, "nonnegative integer"),
    (1, True, "unpriced"),
    (1, -1, "unpriced"),
    (1, 1.0, "unpriced"),
    (1, "1", "unpriced"),
])
def test_budget_requires_integer_caps_and_row_bytes(tmp_path, cap, size, error):
    with pytest.raises(ValueError, match=error):
        select_frontier_point(_budget_rows(tmp_path, (4, 1, size)), mode="budget", budget_bytes=cap)


def test_measured_frontier_can_use_ucb_metric(tmp_path):
    results = _with_verified_allocations(tmp_path, [
        {
            "label": "a",
            "path": "a.json",
            "bpp": 4.5,
            "last_token_kl": 0.10,
            "kl_ucb": 0.30,
        },
        {
            "label": "b",
            "path": "b.json",
            "bpp": 5.0,
            "last_token_kl": 0.12,
            "kl_ucb": 0.20,
        },
    ])

    frontier = measured_frontier(results, metric="ucb")

    assert [row["label"] for row in frontier] == ["a", "b"]
    assert frontier[0]["kl"] == 0.30
    assert frontier[1]["kl"] == 0.20


def test_practical_knee_picks_lowest_bpp_within_tolerance():
    frontier = [
        {"label": "a", "path": "a.json", "bpp": 5.0, "kl": 0.101},
        {"label": "b", "path": "b.json", "bpp": 5.5, "kl": 0.100},
        {"label": "c", "path": "c.json", "bpp": 6.0, "kl": 0.090},
    ]

    selected = practical_knee(frontier, rel_eps=0.02)

    assert selected["label"] == "c"
    selected = practical_knee(frontier, rel_eps=0.13)
    assert selected["label"] == "a"


def test_select_frontier_reports_rank_and_leave_one_out_helpers():
    # kl_stderr >> any possible LOO shift: the stability tolerance derives
    # from the knee's measured repeat stderr, so the pick reads stable.
    # (kl_noise_floor must stay consistent with the eta used to build the
    # frontier — a floor larger than the KL deltas would collapse the
    # rebuilt leave-one-out envelopes to a single point.)
    frontier = [
        {"label": "a", "path": "a.json", "bpp": 4.5, "kl": 0.30,
         "surrogate_loss": 3.0, "kl_stderr": 10.0},
        {"label": "b", "path": "b.json", "bpp": 5.0, "kl": 0.20,
         "surrogate_loss": 2.0, "kl_stderr": 10.0},
        {"label": "c", "path": "c.json", "bpp": 5.5, "kl": 0.10,
         "surrogate_loss": 1.0, "kl_stderr": 10.0},
        {"label": "d", "path": "d.json", "bpp": 6.0, "kl": 0.09,
         "surrogate_loss": 0.5, "kl_stderr": 10.0},
    ]

    assert spearman_rank_correlation(frontier) > 0.9
    diagnostic = leave_one_out_kneedle_diagnostic(
        frontier,
        frontier[1],
        tolerance_bpp=10.0,
    )
    assert diagnostic["enabled"]
    assert diagnostic["stable"]
    assert diagnostic["stability_tolerance_source"] == "repeat_stderr"


def test_measured_frontier_extracts_surrogate_from_nested_mse(tmp_path):
    # Real validate_assignments_kl rows carry the surrogate nested as
    # mse.predicted_dloss_sum, NOT a top-level surrogate_loss. This is the data
    # path that previously left surrogate_spearman silently None on every run.
    results = _with_verified_allocations(tmp_path, [
        {"label": "a", "path": "a.json", "bpp": 4.5, "last_token_kl": 0.30,
         "mse": {"predicted_dloss_sum": 3.0}},
        {"label": "b", "path": "b.json", "bpp": 5.0, "last_token_kl": 0.20,
         "mse": {"predicted_dloss_sum": 2.0}},
        {"label": "c", "path": "c.json", "bpp": 5.5, "last_token_kl": 0.10,
         "mse": {"predicted_dloss_sum": 1.0}},
        {"label": "d", "path": "d.json", "bpp": 6.0, "last_token_kl": 0.09,
         "mse": {"predicted_dloss_sum": 0.5}},
    ])
    frontier = measured_frontier(results)
    for row in frontier:
        assert row["surrogate_loss"] is not None
    corr = spearman_rank_correlation(frontier)
    assert corr is not None
    assert corr > 0.9


def test_measured_frontier_top_level_surrogate_loss_takes_precedence(tmp_path):
    # Backward compat: an explicit top-level surrogate_loss still wins.
    results = _with_verified_allocations(tmp_path, [
        {"label": "a", "path": "a.json", "bpp": 4.5, "last_token_kl": 0.30,
         "surrogate_loss": 9.0, "mse": {"predicted_dloss_sum": 3.0}},
    ])
    frontier = measured_frontier(results)
    assert frontier[0]["surrogate_loss"] == 9.0


_ROW_ESTIMATE = "unadjusted_cost_row_estimate"


def _validation_row(label, bpp, kl, predicted, basis=_ROW_ESTIMATE, path=None):
    mse = {"predicted_dloss_sum": predicted, "output_mse_sum": 1.0}
    if basis is not None:
        mse["predicted_dloss_basis"] = basis
    return {"label": label, "path": str(path or f"{label}.json"), "bpp_scope": BODY_BPP, "bpp": bpp,
            "last_token_kl": kl, "mse": mse}


def _mixed_era_results(paths=None):
    paths = paths or {}
    return [
        _validation_row("a", 4.5, 0.30, 3.0, path=paths.get("a")),
        _validation_row("b", 5.0, 0.20, 2.0, path=paths.get("b")),
        _validation_row("c", 5.5, 0.10, 1.0, path=paths.get("c")),
        # Written before validation labelled its estimate: this number is the
        # allocator's recorded sum, a different quantity under the same key.
        _validation_row("legacy", 6.0, 0.09, 40.0, basis=None, path=paths.get("legacy")),
    ]


def test_measured_rows_carry_the_surrogate_basis():
    rows = {row["label"]: row for row in measured_rows(_mixed_era_results())}
    assert rows["a"]["surrogate_loss"] == 3.0
    assert rows["a"]["surrogate_basis"] == _ROW_ESTIMATE
    assert rows["legacy"]["surrogate_loss"] == 40.0
    assert rows["legacy"]["surrogate_basis"] is None
    explicit = measured_rows([{**_validation_row("x", 4.5, 0.3, 3.0), "surrogate_loss": 9.0}])
    assert explicit[0]["surrogate_loss"] == 9.0
    assert explicit[0]["surrogate_basis"] is None


def test_mixed_era_surrogates_are_not_pooled_but_stay_measurements(tmp_path):
    from prismaquant import select_validated_frontier as svf

    results = _with_verified_allocations(tmp_path, _mixed_era_results())
    rows = measured_rows(results)
    assert [row["label"] for row in rows] == ["a", "b", "c", "legacy"]
    assert [row["label"] for row in measured_frontier(results)] == ["a", "b", "c", "legacy"]
    assert rows[-1]["mse"]["predicted_dloss_sum"] == 40.0
    assert spearman_rank_correlation(rows) is None
    assert worst_rank_inversion(rows) is None
    assert svf.surrogate_pairing(rows) == {
        "pooled": False, "basis": None,
        "bases": [{"basis": None, "rows": 1}, {"basis": _ROW_ESTIMATE, "rows": 3}],
        "n_paired": 0, "n_without_surrogate": 0,
    }
    # One era alone still ranks.
    assert spearman_rank_correlation(rows[:3]) == pytest.approx(1.0)


def test_rows_without_a_row_estimate_are_counted_not_silently_dropped():
    from prismaquant import select_validated_frontier as svf

    rows = measured_rows([
        _validation_row("a", 4.5, 0.30, 3.0),
        _validation_row("b", 5.0, 0.20, 2.0),
        _validation_row("c", 5.5, 0.10, 1.0),
        _validation_row("unpriced", 6.0, 0.09, None),
    ])
    assert svf.surrogate_pairing(rows) == {
        "pooled": True, "basis": _ROW_ESTIMATE,
        "bases": [{"basis": _ROW_ESTIMATE, "rows": 3}],
        "n_paired": 3, "n_without_surrogate": 1,
    }
    assert spearman_rank_correlation(rows) == pytest.approx(1.0)


def test_selector_cli_reports_mixed_era_surrogates_without_pooling(tmp_path, capsys):
    paths = {}
    assignment = {"model.layers.0.self_attn.q_proj": "BF16"}
    for label in ("a", "b", "c", "legacy"):
        paths[label] = tmp_path / f"{label}.json"
        paths[label].write_text(json.dumps({"assignment": assignment}))
    results = _mixed_era_results(paths)
    for row in results:
        row["assignment_sha256"] = assignment_serialization_sha256(assignment)
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({"results": results})))
    summary_path = tmp_path / "selection.json"
    assert main(_selector_args(
        validation_path, tmp_path / "layer_config.json",
        tmp_path / "selected_assignment.json", summary_path)) == 0
    summary = json.loads(summary_path.read_text())
    assert summary["selected"]["label"] == "legacy"
    assert summary["n_frontier"] == 4
    assert summary["surrogate_spearman"] is None
    assert summary["surrogate_worst_rank_inversion"] is None
    assert summary["surrogate_pairing"]["pooled"] is False
    assert summary["surrogate_pairing"]["bases"] == [
        {"basis": None, "rows": 1}, {"basis": _ROW_ESTIMATE, "rows": 3}]
    assert "surrogate bases differ" in capsys.readouterr().out


def test_worst_rank_inversion_detects_mispredicted_pair():
    # 'a' is predicted best (lowest surrogate) but measured worst (highest KL).
    frontier = [
        {"label": "a", "path": "a.json", "bpp": 4.5, "kl": 0.30, "surrogate_loss": 1.0},
        {"label": "b", "path": "b.json", "bpp": 5.0, "kl": 0.20, "surrogate_loss": 2.0},
        {"label": "c", "path": "c.json", "bpp": 5.5, "kl": 0.10, "surrogate_loss": 3.0},
    ]
    inv = worst_rank_inversion(frontier)
    assert inv is not None
    # 'a' (lowest surrogate) is the predicted-best of the worst inverted pair.
    assert inv["predicted_best_label"] == "a"
    assert inv["predicted_worse_label"] == "c"
    assert inv["rank_gap"] > 0.0
    assert "measured KL was worse" in inv["verdict"]


def test_worst_rank_inversion_none_when_concordant():
    # Perfectly concordant surrogate/KL ordering -> no inversion.
    frontier = [
        {"label": "a", "path": "a.json", "bpp": 4.5, "kl": 0.30, "surrogate_loss": 3.0},
        {"label": "b", "path": "b.json", "bpp": 5.0, "kl": 0.20, "surrogate_loss": 2.0},
        {"label": "c", "path": "c.json", "bpp": 5.5, "kl": 0.10, "surrogate_loss": 1.0},
    ]
    assert worst_rank_inversion(frontier) is None


def test_worst_rank_inversion_none_when_too_few_pairs():
    frontier = [
        {"label": "a", "path": "a.json", "bpp": 4.5, "kl": 0.30, "surrogate_loss": 1.0},
        {"label": "b", "path": "b.json", "bpp": 5.0, "kl": 0.20, "surrogate_loss": 2.0},
    ]
    assert worst_rank_inversion(frontier) is None


def test_select_validated_frontier_cli_writes_layer_config(tmp_path):
    assignment = {
        "model.layers.0.self_attn.q_proj": "NVFP4",
        "model.layers.0.mlp.down_proj": "MXFP8_E4M3",
        "model.layers.1.mlp.down_proj": "BF16",
    }
    assignment_path = tmp_path / "candidate.json"
    assignment_path.write_text(json.dumps({
        "schema": "prismaquant.allocator.pareto_assignment.v1",
        "assignment": assignment,
    }))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "candidate",
            "path": str(assignment_path),
            "bpp_scope": BODY_BPP, "bpp": 5.0,
            "last_token_kl": 0.01,
            "assignment_sha256": assignment_serialization_sha256(assignment),
            "format_counts": {"NVFP4": 1, "MXFP8_E4M3": 1, "BF16": 1},
        }],
    })))
    layer_config = tmp_path / "layer_config.json"
    layer_config.write_text(json.dumps({
        "__prismaquant__": {
            "cb_serialized_payload": _STALE_CB_STAMP,
        },
    }))
    assignment_out = tmp_path / "selected_assignment.json"
    summary = tmp_path / "selection.json"

    completed = _run_selector(*_selector_args(validation_path, layer_config, assignment_out, summary, mode="practical-knee"))
    assert completed.returncode == 0, completed.stderr

    payload = json.loads(layer_config.read_text())
    assert payload.pop("__prismaquant__")["selected_achieved_bits_scope"] == BODY_BPP
    assert set(payload) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.down_proj",
    }
    assert payload["model.layers.0.self_attn.q_proj"]["data_type"] == "nv_fp"
    assert payload["model.layers.0.mlp.down_proj"]["data_type"] == "mx_fp"
    assert payload["model.layers.1.mlp.down_proj"]["data_type"] == "float"

    selected = json.loads(summary.read_text())["selected"]
    assert selected["label"] == "candidate"


def test_selector_uses_validator_resolved_full_assignment_not_raw_delta(tmp_path):
    body = "model.layers.0.self_attn.q_proj"
    visual = "model.visual.blocks.0.mlp.fc1"
    assignment = {
        body: "NVFP4",
        visual: "NVFP4",
    }
    raw_path = tmp_path / "raw_delta.json"
    raw_path.write_text(json.dumps({"assignment": {body: "NVFP4"}}))
    resolved = {
        "schema": RESOLVED_ASSIGNMENT_SCHEMA,
        "source_path": str(raw_path),
        "assignment": assignment,
    }
    resolved["assignment_sha256"] = assignment_serialization_sha256(
        resolved["assignment"]
    )
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "candidate",
            "path": str(raw_path),
            "bpp_scope": BODY_BPP, "bpp": 2.3,
            "last_token_kl": 0.01,
            "assignment_sha256": resolved["assignment_sha256"],
            "resolved_assignment_payload": resolved,
            "resolved_assignment_payload_sha256": (
                _canonical_payload_sha256(resolved)
            ),
        }],
    })))
    layer_config = tmp_path / "layer_config.json"
    assignment_out = tmp_path / "selected_assignment.json"

    assert main(_selector_args(validation_path, layer_config, assignment_out, tmp_path / "selection.json")) == 0

    emitted = json.loads(assignment_out.read_text())
    assert emitted["assignment"] == resolved["assignment"]
    emitted_layer = json.loads(layer_config.read_text())
    assert set(emitted_layer) >= {body, visual}


def test_frontier_refuses_unbound_ignore_and_emits_bound_policy(tmp_path):
    assignment = {"model.layers.0.self_attn.q_proj": "FP8_E4M3", "lm_head": "FP8_E4M3"}
    digest = assignment_serialization_sha256(assignment)
    pins = ["lm_head.weight"]
    validation, recipe, picked, summary = (tmp_path / name for name in ("kl", "recipe", "picked", "summary"))
    resolved = {"schema": RESOLVED_ASSIGNMENT_SCHEMA, "assignment": assignment, "assignment_sha256": digest}
    row = {
        "label": "candidate", "path": str(tmp_path / "candidate"), "bpp": 8.25, "kl_mean": 0.01,
        "bpp_scope": BODY_BPP,
        "assignment_sha256": digest, "profile_pins": pins, "resolved_assignment_payload": resolved,
        "resolved_assignment_payload_sha256": _canonical_payload_sha256(resolved),
    }
    validation.write_text(json.dumps(fixture_kl_receipt({"results": [row]})))
    args = _selector_args(validation, recipe, picked, summary)
    with pytest.raises(ValueError, match="profile_pins.*outside"):
        main(args)
    assert not any(path.exists() for path in (recipe, picked, summary))

    effective = assignment | {"lm_head": "BF16"}
    resolved.update(profile_pins=pins, effective_assignment=effective,
                    effective_assignment_sha256=assignment_serialization_sha256(effective))
    row["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(resolved)
    validation.write_text(json.dumps(fixture_kl_receipt({"results": [row]})))
    assert main(args) == 0
    assert json.loads(picked.read_text())["assignment"] == effective
    for output in (recipe, picked):
        assert json.loads(output.read_text())["__prismaquant__"]["profile_pins"] == pins


@pytest.fixture
def measured_head_row(tmp_path):
    source = tmp_path / "measured.json"
    assignment = {"body": "FP8_E4M3", "lm_head": "BF16"}
    scope = {"target": {"platform": "sm_121", "residency": "resident",
                        "execution_mode": "eager", "runtime_image": "vllm@sha256:" + "a" * 64},
             "by_unit": {}, "tp_degree": 2}
    resolved = {
        "schema": "prismaquant.validated_resolved_assignment.v1", "source_path": str(source),
        "assignment": assignment, "export_container": "pqx", "serving_scope": scope,
        "assignment_sha256": assignment_serialization_sha256(assignment),
        "quantizable_population": {"body": {"params": 256}, "head": {"params": 256, "mode": "selectable"},
                                   "selectable": {"params": 512}},
    }
    source.write_text(json.dumps({"assignment": assignment}))
    return {"label": "legacy", "path": str(source), "assignment_sha256": resolved["assignment_sha256"],
            "resolved_assignment_payload": resolved, "resolved_assignment_payload_sha256": _canonical_payload_sha256(resolved),
            "bpp": 10.0, "bpp_quantizable_params": 256, "kl": .01}


@pytest.mark.parametrize("conflict", [None, "tp", "top_tp", "reserved_tp", "container"])
def test_selector_publishes_hash_bound_serving_scope(tmp_path, measured_head_row, conflict):
    row = measured_head_row | {"export_container": "compressed-tensors", "serving_scope": {}}
    selected = row["resolved_assignment_payload"]
    scope = selected["serving_scope"]
    recipe, assignment, summary = (tmp_path / f"{name}.json" for name in ("recipe", "assignment", "summary"))
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps(fixture_kl_receipt({"results": [row]})))
    args = _selector_args(validation, recipe, assignment, summary)
    if conflict:
        destination = selected["assignment"] | {"__prismaquant__": {
            "serving_scope": scope | {"tp_degree": 1} if conflict == "tp" else scope,
            "export_container": "compressed-tensors" if conflict == "container" else "pqx",
        }}
        if conflict == "top_tp":
            destination["tp_degree"] = 1
        elif conflict == "reserved_tp":
            destination["__prismaquant__"] = {"tp_degree": 1}
        recipe.write_text(json.dumps(destination))
        original = recipe.read_bytes()
        with pytest.raises(ValueError, match="destination.*conflict"):
            main(args)
        assert recipe.read_bytes() == original
        assert not assignment.exists() and not summary.exists()
    else:
        assert main(args) == 0
        meta = json.loads(recipe.read_text())["__prismaquant__"]
        assert meta["export_container"] == "pqx"
        assert meta["serving_scope"] == scope
        assert meta["selected_achieved_bits"] == 10.0
        assert meta["selected_achieved_bits_scope"] == "body_assignment_tensor_payload"
        published = json.loads(assignment.read_text())
        assert published["export_container"] == "pqx"
        assert published["serving_scope"] == scope


@pytest.mark.parametrize("params", [None, 384])
def test_selector_refuses_unattributable_legacy_bpp(measured_head_row, params):
    with pytest.raises(ValueError, match="remeasure"):
        select_frontier_point([measured_head_row | {"bpp_quantizable_params": params}])


@pytest.mark.parametrize("mode", ["lowest-bpp", "best-kl", "kneedle", "budget", "practical-knee",
                                  "saturation", "latency-constrained", "best-tok-per-j"])
def test_selector_refuses_mixed_bpp_populations_before_ranking(measured_head_row, mode):
    head = measured_head_row | {"label": "head", "bpp": 13.0, "bpp_quantizable_params": 512, "kl": .02}
    assert select_frontier_point([head])[0]["bpp_scope"] == "body_and_head_assignment_tensor_payload"
    with pytest.raises(ValueError, match="common bpp"):
        select_frontier_point([measured_head_row, head], mode=mode, budget_bytes=100)
    with pytest.raises(ValueError, match="common bpp"):
        measured_frontier([measured_head_row, head])


def test_lowest_bpp_refuses_unknown_denominator_against_measured_control(tmp_path):
    source = tmp_path / "assignment.json"
    source.write_text('{"body":"BF16"}')
    common = {"path": str(source), "bpp_scope": BODY_BPP, "kl": .5,
              "assignment_sha256": assignment_serialization_sha256({"body": "BF16"})}
    known = common | {"label": "known", "bpp": 4.2, "quantizable_params": 512}
    unknown = common | {"label": "unknown", "bpp": 4.1}
    assert select_frontier_point([known], mode="lowest-bpp")[0]["quantizable_params"] == 512
    with pytest.raises(ValueError, match="common bpp measurement population"):
        select_frontier_point([known, unknown], mode="lowest-bpp")
    assert select_frontier_point([known, unknown | {"quantizable_params": 512}],
                                 mode="lowest-bpp")[0]["label"] == "unknown"


def test_mutable_source_cannot_supply_an_unmeasured_denominator(tmp_path):
    source = tmp_path / "recipe.json"
    rows = [
        dict(label="known", path=str(source), bpp=4.2, kl=.01, bpp_scope=BODY_BPP, bpp_quantizable_params=512),
        dict(label="unknown", path=str(source), bpp=4.1, kl=.02, bpp_scope=BODY_BPP),
    ]
    for row in rows:
        row["assignment_sha256"] = assignment_serialization_sha256({"body": "BF16"})
    for count in ({}, {"quantizable_params": 512, "bpp_quantizable_params": 512}):
        source.write_text(json.dumps({"assignment": {"body": "BF16"}, **count}))
        with pytest.raises(ValueError, match="common bpp measurement population"):
            select_frontier_point(rows, mode="lowest-bpp")
    assert select_frontier_point(rows[1:], mode="lowest-bpp")[0].get("quantizable_params") is None


@pytest.mark.parametrize("field", ["quantizable_params", "bpp_quantizable_params"])
def test_body_scope_cannot_claim_the_head_inclusive_count(measured_head_row, field):
    row = {k: v for k, v in measured_head_row.items() if k != "bpp_quantizable_params"}
    assert select_frontier_point([row | {"bpp_scope": BODY_BPP, field: 256}])[0]["quantizable_params"] == 256
    with pytest.raises(ValueError, match="differ from the quantizable population"):
        select_frontier_point([row | {"bpp_scope": BODY_BPP, field: 512}], mode="lowest-bpp")


@pytest.mark.parametrize("location", ["row", "source", "degree"])
def test_unbound_legacy_tp_cannot_set_the_kl_baseline(tmp_path, measured_head_row, location):
    body = {"old": "BF16"}
    scope = measured_head_row["resolved_assignment_payload"]["serving_scope"]
    source = tmp_path / "legacy.json"
    metrics = dict(bpp_scope=BODY_BPP, bpp_quantizable_params=256, decode_workload="B1")
    legacy = dict(path=str(source), label="unsigned-tp2", assignment_sha256=assignment_serialization_sha256(body),
                  bpp=5, kl=.001, decode_tok_per_j=1) | metrics
    valid = measured_head_row | metrics | {"decode_tok_per_j": 2}
    source.write_text(json.dumps(body))
    assert select_frontier_point([legacy], mode="best-kl")[0]["label"] == "unsigned-tp2"
    with pytest.raises(ValueError, match="authenticate.*remeasure"):
        select_frontier_point([legacy, valid], mode="best-kl")
    if location == "row":
        legacy["serving_scope"] = scope
    else:
        metadata = {"serving_scope": scope} if location == "source" else {"tp_degree": 2}
        source.write_text(json.dumps(body | {"__prismaquant__": metadata}))
    for rank in (measured_rows, measured_frontier, select_frontier_point):
        with pytest.raises(ValueError, match="authenticate.*remeasure"):
            rank([legacy, valid])
    validation, recipe, picked, summary = (tmp_path / name for name in ("kl", "recipe", "picked", "summary"))
    validation.write_text(json.dumps(fixture_kl_receipt({"results": [legacy, valid]})))
    with pytest.raises(ValueError, match="authenticate.*remeasure"):
        main(_selector_args(validation, recipe, picked, summary, "--max-kl-delta", "0.01",
                            "--decode-workload", "B1", mode="best-tok-per-j"))
    assert all(not path.exists() for path in (recipe, picked, summary))


@pytest.mark.parametrize("binding", ["main-writer", "source-moved", "path-redirect", "base-tp2",
                                    "no-tp", "wrong-tp", "tp2"])
def test_resolved_source_tp_must_be_bound_before_kl_baseline(tmp_path, measured_head_row, binding):
    source = tmp_path / "historic-layer-config.json"
    assignment = {"old": "BF16"}
    scope = measured_head_row["resolved_assignment_payload"]["serving_scope"]
    population = {"body": {"params": 256}, "head": {"mode": "fixed"}}
    digest = assignment_serialization_sha256(assignment)
    scoped_recipe = assignment | {"__prismaquant__": {
        "quantizable_population": population, "assignment_sha256": digest,
        "serving_scope": scope, "export_container": "pqx",
    }}
    source.write_text(json.dumps(scoped_recipe))
    # The main validator signed this payload without the source scope or bpp scope.
    resolved = {"schema": "prismaquant.validated_resolved_assignment.v1", "source_path": str(source),
                "assignment": assignment, "assignment_sha256": digest, "quantizable_population": population}
    if binding in ("no-tp", "wrong-tp", "tp2"):
        bound_scope = {k: v for k, v in scope.items() if k != "tp_degree"}
        if binding != "no-tp":
            bound_scope["tp_degree"] = 2 if binding == "tp2" else 1
        resolved.update(serving_scope=bound_scope, export_container="pqx")
    historic = dict(label="main-writer-unbound-tp2", path=str(source), assignment_sha256=digest,
                    resolved_assignment_payload=resolved,
                    resolved_assignment_payload_sha256=_canonical_payload_sha256(resolved),
                    quantizable_population=population, bpp=16, bpp_quantizable_params=256,
                    kl_mean=.001, decode_tok_per_j=1, decode_workload="B1")
    if binding == "source-moved":
        source.rename(tmp_path / "archived.json")
    elif binding == "path-redirect":
        redirected = tmp_path / "redirected.json"
        redirected.write_text(json.dumps(assignment))
        historic["path"] = str(redirected)
    elif binding == "base-tp2":
        (tmp_path / "base.json").write_text(json.dumps(scoped_recipe))
        source.write_text(json.dumps({"assignment": {}, "__prismaquant__": {
            "quantizable_population": population, "assignment_sha256": digest}}))
    valid = measured_head_row | dict(label="bound", decode_tok_per_j=2, decode_workload="B1")
    rows = [historic, valid]
    validation, recipe, pick, summary = (tmp_path / n for n in ("kl", "recipe", "pick", "summary"))
    validation.write_text(json.dumps(fixture_kl_receipt({"results": rows})))
    args = _selector_args(validation, recipe, pick, summary, "--max-kl-delta", ".01",
                          "--decode-workload", "B1", mode="best-tok-per-j")
    if binding == "tp2":
        assert main(args) == 0
        selected = json.loads(pick.read_bytes())["selected"]
        assert selected["label"] == "bound"
        assert selected["decode_selection"]["best_kl_label"] == historic["label"]
    else:
        for rank in (measured_rows, measured_frontier, select_frontier_point):
            with pytest.raises(ValueError, match="authenticate.*scope; remeasure"):
                rank(rows)
        with pytest.raises(ValueError, match="authenticate.*scope; remeasure"):
            main(args)
        assert all(not path.exists() for path in (recipe, pick, summary))


def test_ordinary_kl_cannot_claim_pact_bpp_scope(measured_head_row):
    from prismaquant.pact_v2_promotion import PACT_V2_PAYLOAD_BPP_SCOPE

    row = measured_head_row | {"bpp_scope": PACT_V2_PAYLOAD_BPP_SCOPE, "bpp_quantizable_params": 17}
    with pytest.raises(ValueError, match="PACT bpp scope requires a verified receipt or campaign control"):
        select_frontier_point([row])


@pytest.mark.parametrize("legacy", [False, True])
def test_frontier_refuses_unbound_serving_metadata_before_any_write(tmp_path, measured_head_row, legacy):
    row = dict(measured_head_row)
    resolved = row["resolved_assignment_payload"]
    recipe, picked, summary, validation = (tmp_path / name for name in ("recipe", "picked", "summary", "kl"))
    if legacy:
        row = {k: v for k, v in row.items() if not k.startswith("resolved_assignment")}
        row["bpp_scope"] = BODY_BPP
        Path(row["path"]).write_text(json.dumps(resolved["assignment"] | {"__prismaquant__": {
            "serving_scope": resolved["serving_scope"], "export_container": "pqx"}}))
    else:
        resolved["schema"] = RESOLVED_ASSIGNMENT_SCHEMA
        resolved.pop("serving_scope")
        resolved["export_container"] = "compressed-tensors"
        row["resolved_assignment_payload_sha256"] = _canonical_payload_sha256(resolved)
        recipe.write_text(json.dumps(resolved["assignment"] | {"__prismaquant__": {"tp_degree": 4}}))
        picked.write_text("previous assignment")
        summary.write_text("previous summary")
    validation.write_text(json.dumps(fixture_kl_receipt({"results": [row]})))
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="authenticate.*scope; remeasure" if legacy else "TP degree requires"):
        main(_selector_args(validation, recipe, picked, summary))
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_selector_rejects_spliced_resolved_assignment_payload(tmp_path):
    qname = "model.layers.0.self_attn.q_proj"
    assignment = {qname: "NVFP4"}
    raw_path = tmp_path / "candidate.json"
    raw_path.write_text(json.dumps({"assignment": assignment}))
    resolved = {
        "schema": "prismaquant.validated_resolved_assignment.v1",
        "source_path": str(raw_path),
        "assignment": assignment,
        "assignment_sha256": assignment_serialization_sha256(assignment),
    }
    validator_payload_sha256 = _canonical_payload_sha256(resolved)
    spliced_payload = json.loads(json.dumps(resolved))
    spliced_payload["assignment"][qname] = "MXFP8_E4M3"

    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "spliced",
            "path": str(raw_path),
            "bpp": 2.3,
            "last_token_kl": 0.01,
            "assignment_sha256": resolved["assignment_sha256"],
            "resolved_assignment_payload": spliced_payload,
            "resolved_assignment_payload_sha256": validator_payload_sha256,
        }],
    })))
    with pytest.raises(ValueError) as error:
        main(_selector_args(
            validation_path, tmp_path / "layer_config.json",
            tmp_path / "selected_assignment.json", tmp_path / "selection.json"))
    assert (
        "resolved measured assignment payload does not match the identity "
        "bound to its KL result"
    ) in str(error.value)


def test_selector_carries_non_cb_whole_artifact_budget_to_layer_config(tmp_path):
    assignment = {
        "model.layers.0.self_attn.q_proj": "NVFP4",
    }
    budget = {
        "schema": "prismaquant.whole_artifact_budget.v2",
        "scope": "all_regular_files_recursive",
        "budget_bytes": 10_000,
        "selection_tensor_payload_bytes": 8_000,
        "selection_non_tensor_reserve_bytes": 1_000,
        "selection_whole_artifact_upper_bound_bytes": 9_000,
        "selection_assignment_sha256": assignment_serialization_sha256(
            assignment
        ),
        "selection_contract": (
            "tensor_payload_plus_operator_supplied_non_tensor_reserve"
        ),
        "final_contract": "stat_all_regular_files_recursive_fail_closed",
    }
    assignment_path = tmp_path / "candidate.json"
    assignment_path.write_text(json.dumps({
        "whole_artifact_budget": budget,
        "assignment": assignment,
    }))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "candidate",
            "path": str(assignment_path),
            "bpp_scope": BODY_BPP, "bpp": 4.5,
            "last_token_kl": 0.01,
            "assignment_sha256": assignment_serialization_sha256(assignment),
        }],
    })))
    layer_config = tmp_path / "layer_config.json"
    assignment_out = tmp_path / "selected_assignment.json"

    assert main(_selector_args(validation_path, layer_config, assignment_out, tmp_path / "selection.json")) == 0

    emitted_layer = json.loads(layer_config.read_text())
    assert emitted_layer["__prismaquant__"]["whole_artifact_budget"] == budget
    assert "cb_serialized_payload" not in emitted_layer["__prismaquant__"]
    emitted_assignment = json.loads(assignment_out.read_text())
    assert emitted_assignment["whole_artifact_budget"] == budget


def test_selector_refuses_a_retired_codebook_rung(tmp_path):
    # A stale validated assignment naming a retired codebook rung (archived
    # 2026-09-25, #1304) refuses; the selector writes no layer config for it.
    assignment = {"model.layers.0.self_attn.q_proj": "NVFP4_CB_K16"}
    assignment_path = tmp_path / "candidate_cb.json"
    assignment_path.write_text(json.dumps({
        "assignment": assignment,
    }))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "candidate_cb",
            "path": str(assignment_path),
            "bpp_scope": BODY_BPP, "bpp": 2.3,
            "last_token_kl": 0.01,
            "assignment_sha256": assignment_serialization_sha256(assignment),
        }],
    })))

    result = _run_selector(*_selector_args(
        validation_path, tmp_path / "layer_config.json",
        tmp_path / "selected_assignment.json", tmp_path / "selection.json"))
    assert result.returncode != 0
    assert "RetiredFormatError" in result.stderr
    assert "retired_codebook_lane_2026-09-02" in result.stderr
    assert not (tmp_path / "layer_config.json").exists()


@pytest.mark.parametrize(
    "case,stamp_budget,stamp_upper,expected_error",
    [
        (
            "missing_stamp",
            None,
            None,
            "has no whole_artifact_budget stamp",
        ),
        (
            "wrong_budget",
            11_000,
            9_000,
            "budget differs from --target-disk-gb",
        ),
        (
            "wrong_upper",
            10_000,
            8_000,
            "upper bound does not reconcile",
        ),
    ],
)
def test_budget_selector_requires_reconciled_export_gate(
    tmp_path, case, stamp_budget, stamp_upper, expected_error,
):
    assignment_payload = {
        "assignment": {
            "model.layers.0.self_attn.q_proj": "NVFP4",
        },
    }
    if stamp_budget is not None:
        reserve = 1_000
        assignment_payload["whole_artifact_budget"] = {
            "schema": "prismaquant.whole_artifact_budget.v2",
            "scope": "all_regular_files_recursive",
            "budget_bytes": stamp_budget,
            "selection_tensor_payload_bytes": stamp_upper - reserve,
            "selection_non_tensor_reserve_bytes": reserve,
            "selection_whole_artifact_upper_bound_bytes": stamp_upper,
            "selection_assignment_sha256": assignment_serialization_sha256(
                assignment_payload["assignment"]
            ),
            "selection_contract": (
                "tensor_payload_plus_operator_supplied_non_tensor_reserve"
            ),
            "final_contract": (
                "stat_all_regular_files_recursive_fail_closed"
            ),
        }
    assignment_path = tmp_path / f"{case}.json"
    assignment_path.write_text(json.dumps(assignment_payload))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": case,
            "path": str(assignment_path),
            "bpp_scope": BODY_BPP, "bpp": 4.5,
            "last_token_kl": 0.01,
            "assignment_sha256": assignment_serialization_sha256(
                assignment_payload["assignment"]
            ),
            "whole_artifact_upper_bound_bytes": 9_000,
        }],
    })))

    with pytest.raises(ValueError, match=expected_error):
        main(_selector_args(
            validation_path, tmp_path / "layer_config.json",
            tmp_path / "selected_assignment.json", tmp_path / "selection.json",
            "--target-disk-gb", "0.00001", "--tail-veto", "none", mode="budget"))


def test_budget_cli_tail_veto_inert_ignores_over_cap_tail_columns(tmp_path):
    assignment = {"model.layers.0.self_attn.q_proj": "NVFP4"}
    digest = assignment_serialization_sha256(assignment)

    def _write_candidate(name: str, upper: int, stamped: bool) -> Path:
        payload: dict = {"assignment": assignment}
        if stamped:
            payload["whole_artifact_budget"] = {
                "schema": "prismaquant.whole_artifact_budget.v2",
                "scope": "all_regular_files_recursive",
                "budget_bytes": 10_000,
                "selection_tensor_payload_bytes": upper - 1_000,
                "selection_non_tensor_reserve_bytes": 1_000,
                "selection_whole_artifact_upper_bound_bytes": upper,
                "selection_assignment_sha256": digest,
                "selection_contract": (
                    "tensor_payload_plus_operator_supplied_non_tensor_reserve"
                ),
                "final_contract": "stat_all_regular_files_recursive_fail_closed",
            }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        return path

    fit_path = _write_candidate("fit", 9_000, stamped=True)
    over_path = _write_candidate("over", 12_000, stamped=False)
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [
            {
                "label": "fit",
                "path": str(fit_path),
                "bpp_scope": BODY_BPP, "bpp": 4.5,
                "last_token_kl": 0.02,
                "assignment_sha256": digest,
                "whole_artifact_upper_bound_bytes": 9_000,
            },
            {
                "label": "over",
                "path": str(over_path),
                "bpp_scope": BODY_BPP, "bpp": 5.0,
                "last_token_kl": 0.01,
                "kl_max": 0.05,
                "assignment_sha256": digest,
                "whole_artifact_upper_bound_bytes": 12_000,
            },
        ],
    })))
    summary_path = tmp_path / "selection.json"

    assert main(_selector_args(
        validation_path, tmp_path / "layer_config.json",
        tmp_path / "selected_assignment.json", summary_path,
        "--target-disk-gb", "0.00001", "--tail-veto", "kl_max", mode="budget",
    )) == 0
    summary = json.loads(summary_path.read_text())
    assert summary["selected"]["label"] == "fit"
    assert summary["tail_veto"]["inert_reason"] == "tail_column_absent_on_every_row"


def test_selector_drops_a_stale_cb_stamp_on_a_non_cb_assignment(tmp_path):
    # The stamp is inert provenance from the retired codebook lane: the
    # selection proceeds and does not carry it forward.
    assignment = {"model.layers.0.self_attn.q_proj": "NVFP4"}
    assignment_path = tmp_path / "candidate.json"
    assignment_path.write_text(json.dumps({
        "cb_serialized_payload": _STALE_CB_STAMP,
        "assignment": assignment,
    }))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [{
            "label": "candidate",
            "path": str(assignment_path),
            "bpp_scope": BODY_BPP, "bpp": 4.5,
            "last_token_kl": 0.01,
            "assignment_sha256": assignment_serialization_sha256(assignment),
        }],
    })))

    assert main(_selector_args(
        validation_path, tmp_path / "layer_config.json",
        tmp_path / "selected_assignment.json", tmp_path / "selection.json")) == 0
    emitted_layer = json.loads((tmp_path / "layer_config.json").read_text())
    assert "cb_serialized_payload" not in emitted_layer.get("__prismaquant__", {})
    emitted = json.loads((tmp_path / "selected_assignment.json").read_text())
    assert "cb_serialized_payload" not in emitted


def test_select_validated_frontier_diagnostics_include_dominated_rows(tmp_path):
    assignment_paths = {}
    assignment = {"model.layers.0.self_attn.q_proj": "BF16"}
    assignment_sha256 = assignment_serialization_sha256(assignment)
    for label in ("a", "b", "c"):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps({"assignment": assignment}))
        assignment_paths[label] = path

    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [
            {"label": "a", "path": str(assignment_paths["a"]), "bpp_scope": BODY_BPP, "bpp": 4.5,
             "assignment_sha256": assignment_sha256,
             "last_token_kl": 0.10, "mse": {"predicted_dloss_sum": 2.0}},
            # Dominated by a on both bpp and KL, but surrogate ranks it best.
            {"label": "b", "path": str(assignment_paths["b"]), "bpp_scope": BODY_BPP, "bpp": 4.6,
             "assignment_sha256": assignment_sha256,
             "last_token_kl": 0.30, "mse": {"predicted_dloss_sum": 1.0}},
            {"label": "c", "path": str(assignment_paths["c"]), "bpp_scope": BODY_BPP, "bpp": 5.0,
             "assignment_sha256": assignment_sha256,
             "last_token_kl": 0.05, "mse": {"predicted_dloss_sum": 3.0}},
        ],
    })))
    layer_config = tmp_path / "layer_config.json"
    assignment_out = tmp_path / "selected_assignment.json"
    summary_path = tmp_path / "selection.json"

    assert main(_selector_args(validation_path, layer_config, assignment_out, summary_path)) == 0

    summary = json.loads(summary_path.read_text())
    assert summary["n_results"] == 3
    assert summary["n_frontier"] == 2
    assert summary["surrogate_spearman"] is not None
    inversion = summary["surrogate_worst_rank_inversion"]
    assert inversion["predicted_best_label"] == "b"
    assert inversion["predicted_worse_label"] == "c"


def test_load_assignment_canonicalizes_autoround_dicts(tmp_path):
    # Regression: AutoRound-style dict entries used to be silently
    # stringified ("{'DATA_TYPE': 'NV_FP', ...}") instead of parsed.
    from prismaquant.select_validated_frontier import _load_assignment

    path = tmp_path / "assignment.json"
    path.write_text(json.dumps({
        "model.layers.0.mlp.experts.gate_up_proj": {
            "data_type": "nv_fp", "bits": 4, "group_size": 16, "sym": True,
        },
        "model.layers.0.self_attn.q_proj": {
            "data_type": "fp8_e4m3", "bits": 8, "group_size": 0,
        },
        "model.layers.0.self_attn.o_proj": "bf16",
        "model.layers.1.self_attn.o_proj": "FP8_SOURCE",
    }))
    assignment = _load_assignment(path)
    assert assignment == {
        "model.layers.0.mlp.experts.gate_up_proj": "NVFP4",
        "model.layers.0.self_attn.q_proj": "FP8_E4M3",
        "model.layers.0.self_attn.o_proj": "BF16",
        "model.layers.1.self_attn.o_proj": "FP8_SOURCE",
    }


def test_log_error_floors_non_positive_at_min_positive():
    # A measured KL <= 0 is "at the floor of measurement", not a million
    # times better than the best real point (audit §3.1).
    values = [0.10, 0.01, 0.0, -1e-9]
    logs = _log_error_values(values)
    assert logs[0] == math.log10(0.10)
    assert logs[1] == math.log10(0.01)
    # Non-positive values land exactly 0 decades below the smallest real point.
    assert logs[2] == math.log10(0.01)
    assert logs[3] == math.log10(0.01)


def test_kneedle_zero_kl_point_does_not_flip_knee_to_worst_point():
    # Audit §3.1 synthetic: a decreasing frontier {4.0/0.10 .. 6.0/0.010} plus
    # a near-passthrough point measuring KL 0.0. The old 1e-6 floor put that
    # point 6 fake decades below the curve, compressing the real points into a
    # flat band and flipping the knee to the lowest-bpp (worst) candidate.
    base = [
        {"label": "p40", "bpp": 4.0, "kl": 0.10},
        {"label": "p45", "bpp": 4.5, "kl": 0.055},
        {"label": "p50", "bpp": 5.0, "kl": 0.030},
        {"label": "p55", "bpp": 5.5, "kl": 0.017},
        {"label": "p60", "bpp": 6.0, "kl": 0.010},
    ]
    with_zero = base + [{"label": "p65", "bpp": 6.5, "kl": 0.0}]

    assert base[_kneedle_convex_decreasing(base)]["label"] == "p50"
    knee = with_zero[_kneedle_convex_decreasing(with_zero)]
    # The zero point reads as "at the measurement floor" (== 0.010), so the
    # curve is flat past 6.0 and the knee lands where it reaches the floor —
    # emphatically not at the curve start.
    assert knee["label"] != "p40"
    assert knee["label"] == "p60"


def _loo_rows():
    return [
        {"label": "a", "path": "a", "bpp": 4.0, "kl": 0.30},
        {"label": "b", "path": "b", "bpp": 4.5, "kl": 0.12},
        # Dominated by b; must re-enter the envelope when b is dropped.
        {"label": "b2", "path": "b2", "bpp": 4.6, "kl": 0.125},
        {"label": "c", "path": "c", "bpp": 5.0, "kl": 0.10},
        {"label": "d", "path": "d", "bpp": 5.5, "kl": 0.095},
        {"label": "e", "path": "e", "bpp": 6.0, "kl": 0.09},
    ]


def test_kneedle_degenerate_curves_fall_back_to_the_lowest_kl():
    assert _kneedle_convex_decreasing([{"bpp": 4.0, "kl": 0.2}, {"bpp": 5.0, "kl": 0.1}]) == 1
    assert _kneedle_convex_decreasing([{"bpp": 5.0, "kl": kl} for kl in (0.3, 0.1, 0.2)]) == 1
    assert _kneedle_convex_decreasing([{"bpp": bpp, "kl": 0.1} for bpp in (6.0, 4.0, 5.0)]) == 1
    assert _kneedle_convex_decreasing(
        [{"bpp": bpp, "kl": 0.1} for bpp in (6.0, 4.0, 5.0)], log_error=False) == 1


def test_leave_one_out_rebuilds_envelope_from_all_rows():
    rows = _loo_rows()
    frontier = _frontier_from_rows(rows)
    assert [r["label"] for r in frontier] == ["a", "b", "c", "d", "e"]
    selected = frontier[_kneedle_convex_decreasing(frontier)]
    assert selected["label"] == "b"

    rebuilt = leave_one_out_kneedle_diagnostic(
        frontier, selected, all_rows=rows,
    )
    frozen = leave_one_out_kneedle_diagnostic(frontier, selected)
    rebuilt_picks = {p["dropped_label"]: p["selected_label"] for p in rebuilt["picks"]}
    frozen_picks = {p["dropped_label"]: p["selected_label"] for p in frozen["picks"]}
    # Dropping the knee lets the dominated interior point b2 re-enter the
    # envelope and win the kneedle; the frozen envelope could never see it.
    assert rebuilt_picks["b"] == "b2"
    assert frozen_picks["b"] == "c"


def test_leave_one_out_stability_tolerance_from_repeat_stderr():
    rows = [
        {"label": "a", "path": "a", "bpp": 4.0, "kl": 0.400, "kl_stderr": 2e-3},
        {"label": "b", "path": "b", "bpp": 4.5, "kl": 0.200, "kl_stderr": 2e-3},
        {"label": "c", "path": "c", "bpp": 5.0, "kl": 0.1000, "kl_stderr": 2e-3},
        {"label": "d", "path": "d", "bpp": 5.2, "kl": 0.0990, "kl_stderr": 2e-3},
        {"label": "e", "path": "e", "bpp": 6.0, "kl": 0.0950, "kl_stderr": 2e-3},
        {"label": "f", "path": "f", "bpp": 6.5, "kl": 0.0930, "kl_stderr": 2e-3},
    ]
    frontier = _frontier_from_rows(rows)
    selected = frontier[_kneedle_convex_decreasing(frontier)]
    assert selected["label"] == "c"

    diag = leave_one_out_kneedle_diagnostic(
        frontier, selected, tolerance_bpp=0.6, all_rows=rows,
    )
    # LOO shift (c -> d, |dKL| = 0.001) is within the knee's measured repeat
    # stderr (0.002): indistinguishable from measurement noise -> stable.
    assert diag["stability_tolerance_source"] == "repeat_stderr"
    assert diag["kl_stability_tolerance"] == 2e-3
    assert diag["max_kl_shift"] <= 2e-3
    assert diag["stable"] is True

    # Without repeat data there is no measured noise scale: strict 0.
    strict_rows = [
        {k: v for k, v in row.items() if k != "kl_stderr"} for row in rows
    ]
    strict_frontier = _frontier_from_rows(strict_rows)
    strict_selected = strict_frontier[_kneedle_convex_decreasing(strict_frontier)]
    strict = leave_one_out_kneedle_diagnostic(
        strict_frontier, strict_selected, tolerance_bpp=0.6, all_rows=strict_rows,
    )
    assert strict["stability_tolerance_source"] == "strict"
    assert strict["kl_stability_tolerance"] == 0.0
    assert strict["stable"] is False

    # An explicit noise floor always wins over the stderr.
    floored = leave_one_out_kneedle_diagnostic(
        frontier, selected, tolerance_bpp=0.6, kl_noise_floor=0.05, all_rows=rows,
    )
    assert floored["stability_tolerance_source"] == "kl_noise_floor"
    assert floored["kl_stability_tolerance"] == 0.05


def test_load_assignment_unwraps_assignment_key(tmp_path):
    from prismaquant.select_validated_frontier import _load_assignment

    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({
        "schema": "prismaquant.validated_frontier_assignment.v1",
        "assignment": {"model.layers.0.mlp.up_proj": "nvfp4"},
    }))
    assert _load_assignment(path) == {"model.layers.0.mlp.up_proj": "NVFP4"}


from prismaquant.digests import DIRECT_UTF8_STRICT

_canonical_payload_sha256 = DIRECT_UTF8_STRICT.sha256


def fixture_kl_receipt(receipt):
    digest = DIRECT_UTF8_STRICT.sha256
    checkpoint = dict(schema="prismaquant.source_checkpoint.identity.v1", metadata=[],
                      shards=[dict(name="model.safetensors", size=32, sha256="b" * 64)])
    inputs = dict(kl_scope="last_token", draw_digest="a" * 32, cache_sha256="c" * 64, render_files=[],
                  source_binding=dict(schema="prismaquant.source_model_binding.v1",
                                      checkpoint=dict(checkpoint, content_sha256=digest(checkpoint)),
                                      effective_dtype="torch.bfloat16"))
    rows = []
    for raw in receipt["results"]:
        row = dict(raw, kl_scope="last_token")
        rows.append(row)
        resolved = row.get("resolved_assignment_payload")
        if resolved is None and row.get("assignment_sha256"):
            source = json.loads(Path(row["path"]).read_text())
            if any(key in owner for owner in (row, source, source.get("__prismaquant__", {}))
                   for key in ("serving_scope", "tp_degree")):
                continue
            resolved = dict(source, schema=RESOLVED_ASSIGNMENT_SCHEMA, assignment=source.get("assignment", source),
                            assignment_sha256=row["assignment_sha256"])
        elif not isinstance(resolved, dict) or row.get("resolved_assignment_payload_sha256") != digest(resolved):
            continue
        payload = dict(resolved, measurement_inputs=inputs)
        row.update(resolved_assignment_payload=payload, resolved_assignment_payload_sha256=digest(payload))
    return dict(receipt, calibration=dict(kl_scope="last_token", calib_hash="a" * 32), results=rows)


# --------------------------------------------------------------------------
# R9 / D1 tail veto
# --------------------------------------------------------------------------

def _tail_rows():
    """A frontier where mean KL falls monotonically but the tail does not.

    ``c`` is the D1 shape: the best mean KL on the curve, bought with a p99
    that is 3x the incumbent's. Selecting on the mean alone ships it.
    """
    return [
        {"label": "a", "path": "a", "bpp": 4.5, "kl": 0.30,
         "kl_p99": 0.90, "kl_max": 1.10, "nll_p99": 3.0},
        {"label": "b", "path": "b", "bpp": 5.0, "kl": 0.20,
         "kl_p99": 0.60, "kl_max": 0.70, "nll_p99": 2.8},
        {"label": "c", "path": "c", "bpp": 5.5, "kl": 0.10,
         "kl_p99": 1.80, "kl_max": 2.40, "nll_p99": 4.5},
        {"label": "d", "path": "d", "bpp": 6.0, "kl": 0.05,
         "kl_p99": 0.40, "kl_max": 0.50, "nll_p99": 2.5},
    ]


def test_tail_veto_none_mode_is_frontier_identity():
    """`--tail-veto none` must reproduce the pre-R9 envelope exactly."""
    rows = _tail_rows()
    baseline = _frontier_from_rows(rows)
    assert [r["label"] for r in baseline] == ["a", "b", "c", "d"]
    for explicit_off in (None, "none"):
        vetoed = []
        again = _frontier_from_rows(rows, tail_veto=explicit_off, vetoed=vetoed)
        assert again == baseline
        assert vetoed == []


def test_tail_veto_refuses_a_mean_win_that_regresses_the_tail():
    rows = _tail_rows()
    vetoed = []
    frontier = _frontier_from_rows(rows, tail_veto="kl_p99", vetoed=vetoed)
    # c wins on the mean and loses on p99 -> refused; d still enters, because
    # its tail improves on the last ADMITTED point (b), not on the vetoed c.
    assert [r["label"] for r in frontier] == ["a", "b", "d"]
    assert [r["label"] for r in vetoed] == ["c"]
    assert vetoed[0]["veto_reason"] == "tail_regression"
    assert vetoed[0]["veto_column"] == "kl_p99"
    assert vetoed[0]["veto_value"] == 1.80
    assert vetoed[0]["veto_incumbent"] == 0.60


def test_tail_veto_eta_admits_within_slack():
    rows = [
        {"label": "a", "path": "a", "bpp": 4.5, "kl": 0.30, "kl_p99": 1.00},
        {"label": "b", "path": "b", "bpp": 5.0, "kl": 0.20, "kl_p99": 1.05},
    ]
    assert [r["label"] for r in _frontier_from_rows(rows, tail_veto="kl_p99")] == ["a"]
    admitted = _frontier_from_rows(rows, tail_veto="kl_p99", tail_eta=0.10)
    assert [r["label"] for r in admitted] == ["a", "b"]


def test_tail_veto_reports_missing_column_rather_than_admitting():
    rows = [
        {"label": "a", "path": "a", "bpp": 4.5, "kl": 0.30, "nll_p99": 3.0},
        {"label": "b", "path": "b", "bpp": 5.0, "kl": 0.20},
    ]
    vetoed = []
    frontier = _frontier_from_rows(rows, tail_veto="nll_p99", vetoed=vetoed)
    assert [r["label"] for r in frontier] == ["a"]
    assert vetoed[0]["veto_reason"] == "tail_missing"


def test_measured_rows_pass_through_tail_columns():
    results = [{
        "label": "a", "path": "a.json", "bpp_scope": BODY_BPP, "bpp": 5.0, "kl_mean": 0.10,
        "kl_p95": 0.3, "kl_p99": 0.5, "kl_max": 0.9,
        "nll_mean": 2.0, "nll_p99": 3.0,
    }]
    row = measured_rows(results)[0]
    assert row["kl"] == 0.10  # kl_mean resolves as the mean metric
    assert row["kl_p95"] == 0.3
    assert row["kl_p99"] == 0.5
    assert row["kl_max"] == 0.9
    assert row["nll_mean"] == 2.0
    assert row["nll_p99"] == 3.0


def test_select_frontier_point_threads_the_veto(tmp_path):
    results = _with_verified_allocations(tmp_path, [
        {"label": r["label"], "path": f"{r['label']}.json", "bpp": r["bpp"],
         "last_token_kl": r["kl"], "kl_p99": r["kl_p99"]}
        for r in _tail_rows()
    ])
    vetoed = []
    selected, frontier = select_frontier_point(
        results, mode="best-kl", tail_veto="kl_p99", vetoed=vetoed)
    assert selected["label"] == "d"
    assert [r["label"] for r in frontier] == ["a", "b", "d"]
    assert [r["label"] for r in vetoed] == ["c"]

    # Off, the mean-only frontier keeps c and best-kl still lands on d.
    _sel_off, frontier_off = select_frontier_point(results, mode="best-kl")
    assert [r["label"] for r in frontier_off] == ["a", "b", "c", "d"]


def _write_validation(tmp_path, rows, columns=("kl_p99",)):
    results = []
    assignment = {"model.layers.0.mlp.down_proj": "NVFP4"}
    for row in rows:
        path = tmp_path / f"{row['label']}.json"
        path.write_text(json.dumps({
            "schema": "prismaquant.allocator.pareto_assignment.v1",
            "assignment": assignment,
        }))
        results.append({
            "label": row["label"], "path": str(path), "bpp_scope": BODY_BPP, "bpp": row["bpp"],
            "last_token_kl": row["kl"],
            "assignment_sha256": assignment_serialization_sha256(assignment),
            **{c: row[c] for c in columns if c in row},
        })
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({"results": results})))
    return validation_path


def _run_select(tmp_path, validation_path, extra, tag="run"):
    summary = tmp_path / f"selection-{tag}.json"
    assert main(_selector_args(
        validation_path, tmp_path / "lc.json", tmp_path / "sa.json", summary, *extra)) == 0
    return json.loads(summary.read_text())


def test_tail_veto_cli_default_is_on_with_kl_max(tmp_path):
    """Ruled 2026-07-30: the veto ships DEFAULT-ON with kl_max as the contract."""
    assert DEFAULT_TAIL_VETO == "kl_max"
    assert DEFAULT_TAIL_ETA == "auto"
    validation_path = _write_validation(
        tmp_path, _tail_rows(), columns=("kl_p99", "kl_max"))
    default = _run_select(tmp_path, validation_path, [], tag="default")
    assert default["tail_veto"]["column"] == "kl_max"
    assert default["tail_veto"]["eta"] == "auto"
    assert default["tail_veto"]["eta_mode"] == "auto"
    assert default["tail_veto"]["inert_reason"] is None
    # c wins the mean and blows the worst-sequence tail (2.40 vs 0.70): refused.
    assert [r["label"] for r in default["vetoed_rows"]] == ["c"]
    assert [r["label"] for r in default["frontier"]] == ["a", "b", "d"]
    assert default["vetoed_rows"][0]["veto_column"] == "kl_max"
    # No per-repeat tails on these rows -> the derived slack degrades to strict 0.
    assert {e["source"] for e in default["tail_veto"]["eta_resolved"]} == {"absent"}


def test_tail_veto_cli_none_mode_restores_the_pre_r9_envelope(tmp_path):
    validation_path = _write_validation(
        tmp_path, _tail_rows(), columns=("kl_p99", "kl_max"))
    off = _run_select(tmp_path, validation_path, ["--tail-veto", "none"],
                      tag="off")
    assert off["tail_veto"]["column"] is None
    assert off["vetoed_rows"] == []
    assert [r["label"] for r in off["frontier"]] == ["a", "b", "c", "d"]


def test_tail_veto_cli_goes_inert_on_a_pre_r9_validation_json(tmp_path):
    """Default-on must not turn a tail-less (pre-R9) input into an empty frontier."""
    validation_path = _write_validation(tmp_path, _tail_rows(), columns=())
    out = _run_select(tmp_path, validation_path, [], tag="inert")
    assert out["tail_veto"]["column"] == "kl_max"
    assert out["tail_veto"]["inert_reason"] == "tail_column_absent_on_every_row"
    assert out["vetoed_rows"] == []
    assert [r["label"] for r in out["frontier"]] == ["a", "b", "c", "d"]


def test_tail_veto_cli_records_vetoed_rows(tmp_path):
    validation_path = _write_validation(tmp_path, _tail_rows())
    on = _run_select(tmp_path, validation_path,
                     ["--tail-veto", "kl_p99", "--tail-eta", "0.0"], tag="p99")
    assert on["tail_veto"]["column"] == "kl_p99"
    assert on["tail_veto"]["eta"] == 0.0
    assert on["tail_veto"]["eta_mode"] == "explicit"
    assert on["tail_veto"]["n_vetoed"] == 1
    assert [r["label"] for r in on["vetoed_rows"]] == ["c"]
    assert [r["label"] for r in on["frontier"]] == ["a", "b", "d"]


def test_tail_veto_cli_explicit_eta_beats_auto(tmp_path):
    rows = [
        {"label": "a", "path": "a", "bpp": 4.5, "kl": 0.30, "kl_max": 1.00},
        {"label": "b", "path": "b", "bpp": 5.0, "kl": 0.20, "kl_max": 1.05},
    ]
    validation_path = _write_validation(tmp_path, rows, columns=("kl_max",))
    strict = _run_select(tmp_path, validation_path, [], tag="strict")
    assert [r["label"] for r in strict["frontier"]] == ["a"]
    loose = _run_select(tmp_path, validation_path, ["--tail-eta", "0.10"],
                        tag="loose")
    assert loose["tail_veto"]["eta"] == 0.10
    assert [r["label"] for r in loose["frontier"]] == ["a", "b"]


# ---- the derived slack (--tail-eta auto) --------------------------------


@pytest.mark.parametrize("value", [True, False, -0.01, "nan", "inf", "-inf", "1e999"])
def test_invalid_tail_eta_refused_before_selection(value):
    with pytest.raises(ValueError, match="tail.eta"):
        _frontier_from_rows([], tail_eta=value)
    with pytest.raises(SystemExit) as err:
        main(_selector_args("unread.json", "unused", "unused", "unused", f"--tail-eta={value}"))
    assert err.value.code == 2


def test_tail_eta_auto_is_the_between_repeat_relative_stderr():
    repeats = [1.0, 1.1, 0.9, 1.0]
    eta, source = tail_eta_auto({"kl_max_repeats": repeats}, "kl_max")
    assert source == "derived"
    mean = sum(repeats) / len(repeats)
    var = sum((v - mean) ** 2 for v in repeats) / (len(repeats) - 1)
    assert eta == math.sqrt(var) / math.sqrt(len(repeats)) / mean
    assert eta > 0.0


def test_tail_eta_auto_degrades_to_strict_zero_without_a_spread():
    assert tail_eta_auto({"kl_max_repeats": [1.0]}, "kl_max") == (0.0, "single_repeat")
    assert tail_eta_auto({}, "kl_max") == (0.0, "absent")
    assert tail_eta_auto({"kl_max_repeats": [0.0, 0.0]}, "kl_max") == (0.0, "degenerate")


def test_tail_eta_auto_admits_inside_the_measured_noise_and_refuses_outside():
    """The slack is the tail's own noise: 4% moves are noise, 100% is a regression."""
    rows = [
        {"label": "a", "path": "a", "bpp": 4.5, "kl": 0.30, "kl_max": 1.00,
         "kl_max_repeats": [1.0, 1.1, 0.9, 1.0]},
        {"label": "b", "path": "b", "bpp": 5.0, "kl": 0.20, "kl_max": 1.02},
        {"label": "c", "path": "c", "bpp": 5.5, "kl": 0.10, "kl_max": 2.00},
    ]
    vetoed = []
    frontier = _frontier_from_rows(
        rows, tail_veto="kl_max", tail_eta="auto", vetoed=vetoed)
    assert [r["label"] for r in frontier] == ["a", "b"]
    assert [r["label"] for r in vetoed] == ["c"]
    assert vetoed[0]["veto_eta_source"] == "absent"  # b carries no repeats
    # With eta hard-zero, b's 2% is refused too: the derived slack is doing work.
    strict = _frontier_from_rows(rows, tail_veto="kl_max", tail_eta=0.0)
    assert [r["label"] for r in strict] == ["a"]


def test_tail_veto_inert_reason_only_fires_when_no_row_carries_the_column():
    rows = _tail_rows()
    assert tail_veto_inert_reason(rows, "kl_max") is None
    assert tail_veto_inert_reason(rows, None) is None
    bare = [{"label": "a", "bpp": 4.5, "kl": 0.3}]
    assert tail_veto_inert_reason(bare, "kl_max") == "tail_column_absent_on_every_row"
    # Inert -> the envelope is the mean-only one, not an empty frontier.
    assert len(_frontier_from_rows(bare, tail_veto="kl_max")) == 1


# ---------------------------------------------------------------------------
# Rate-axis gate (#117): a rate selection is a candidate until a byte-matched
# uniform arm corroborates it
# ---------------------------------------------------------------------------

#: A real attested rung, so the fixture allocates over the axis, not a mock.
_PQX_RUNG = "EXL3_K3P5"
#: The 2026-09-02 receipt's own candidate bytes (1761722368 bits), so the
#: refusal names a measurement rather than an invented number.
_RECEIPT_CANDIDATE_BYTES = 1761722368 // 8


def _rate_axis_cli_fixture(tmp_path, *, formats):
    assignment = {
        "model.layers.0.self_attn.q_proj": formats[0],
        "model.layers.0.mlp.down_proj": formats[1],
    }
    assignment_path = tmp_path / "rate_axis_candidate.json"
    assignment_path.write_text(json.dumps({
        "schema": "prismaquant.allocator.pareto_assignment.v1",
        "assignment": assignment,
    }))
    validation_path = tmp_path / "validation.json"
    validation_path.write_text(json.dumps(fixture_kl_receipt({
        "results": [
            {
                "label": "alloc_4.0",
                "path": str(assignment_path),
                "bpp_scope": BODY_BPP, "bpp": 4.0,
                "last_token_kl": 0.02,
                "assignment_sha256": assignment_serialization_sha256(assignment),
                "whole_artifact_upper_bound_bytes": _RECEIPT_CANDIDATE_BYTES,
                "format_counts": {formats[0]: 1, formats[1]: 1},
            },
            {
                "label": "alloc_5.0",
                "path": str(assignment_path),
                "bpp_scope": BODY_BPP, "bpp": 5.0,
                "last_token_kl": 0.015,
                "assignment_sha256": assignment_serialization_sha256(assignment),
                "whole_artifact_upper_bound_bytes": _RECEIPT_CANDIDATE_BYTES,
                "format_counts": {formats[0]: 1, formats[1]: 1},
            },
        ],
    })))
    layer_config = tmp_path / "layer_config.json"
    layer_config.write_text(json.dumps({
        "__prismaquant__": {"target_profile": "research"},
    }))
    return (
        validation_path,
        layer_config,
        tmp_path / "selected_assignment.json",
        tmp_path / "selection.json",
    )


def _run_selector(*args):
    return subprocess.run(
        [sys.executable, "-m", "prismaquant.select_validated_frontier", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )


def test_a_pqx_pick_refuses_without_a_byte_matched_uniform_arm(tmp_path):
    """The shipping point must not certify what it cannot corroborate.

    Measured 2026-09-02: a rate allocation served 2.00x worse KL than a
    byte-matched uniform arm while every check this stage owns passed, and an
    oracle over the same menu reaches only 0.941x of uniform -- so no ranking
    this stage can do closes the gap. The validated frontier re-ranks the
    allocator's own Pareto points and cannot see uniform beating the pick, so
    the pick ships as a candidate with the refusal naming the comparison, the
    bytes, and what would pass.
    """
    from prismaquant.select_validated_frontier import (
        RATE_AXIS_UNCERTIFIED_EXIT,
    )

    validation_path, layer_config, assignment_out, summary = (
        _rate_axis_cli_fixture(
            tmp_path, formats=(_PQX_RUNG, "NVFP4"))
    )
    proc = _run_selector(*_selector_args(validation_path, layer_config, assignment_out, summary))
    assert proc.returncode == RATE_AXIS_UNCERTIFIED_EXIT, proc.stdout + proc.stderr
    refused = proc.stdout + proc.stderr
    assert "REFUSED" in refused
    assert "byte-matched uniform" in refused
    assert "alloc_5.0" in refused
    assert str(_RECEIPT_CANDIDATE_BYTES) in refused

    # The recipe the control loop needs is still written -- the control is
    # built FROM the candidate plan -- but stamped as a candidate whose
    # uniform corroboration is outstanding, not as a selection.
    stamped = json.loads(summary.read_text())["uniform_control"]
    assert stamped["status"] == "outstanding"
    assert stamped["selected_label"] == "alloc_5.0"
    assert stamped["selected_artifact_bytes"] == _RECEIPT_CANDIDATE_BYTES
    assert stamped["rate_axis_formats"] == [_PQX_RUNG]
    meta = json.loads(layer_config.read_text())["__prismaquant__"]
    assert meta["uniform_control"]["status"] == "outstanding"
    # bpp provenance is factual and stays: this IS the validated-frontier
    # pick; what is refused is certifying it shippable.
    assert meta["selected_by"] == "validated_frontier:best-kl"


def test_a_format_menu_pick_still_certifies_without_a_uniform_arm(tmp_path):
    """Scope guard: no rung axis, no uniform rung, no refusal."""
    validation_path, layer_config, assignment_out, summary = (
        _rate_axis_cli_fixture(tmp_path, formats=("NVFP4", "BF16"))
    )
    assert main(_selector_args(validation_path, layer_config, assignment_out, summary)) == 0
    assert json.loads(summary.read_text())["uniform_control"] is None


def test_an_acknowledged_rate_axis_pick_builds_the_candidate(tmp_path, capsys):
    """The refusal is a gate, not a wall: the uniform control is built FROM
    the candidate plan, so a per-run acknowledgement lets the pipeline walk on
    to export while stamping the control outstanding -- acknowledged, never
    served -- in both output files. The wall sits at publication (#121)."""
    validation_path, layer_config, assignment_out, summary = (
        _rate_axis_cli_fixture(tmp_path, formats=(_PQX_RUNG, "NVFP4"))
    )
    assert main(_selector_args(
        validation_path, layer_config, assignment_out, summary,
        "--acknowledge-outstanding-uniform-control", "run-2026-09-04-build-candidate")) == 0
    stdout, stderr = capsys.readouterr()
    assert "ACKNOWLEDGED" in stdout + stderr
    stamped = json.loads(summary.read_text())["uniform_control"]
    assert stamped["status"] == "acknowledged"
    assert stamped["acknowledged_run"] == "run-2026-09-04-build-candidate"
    assert stamped["acknowledged_via"] == "flag"
    assert stamped["selected_label"] == "alloc_5.0"
    assert stamped["selected_artifact_bytes"] == _RECEIPT_CANDIDATE_BYTES
    meta = json.loads(layer_config.read_text())["__prismaquant__"]
    assert meta["uniform_control"]["status"] == "acknowledged"
    assert (meta["uniform_control"]["acknowledged_run"]
            == "run-2026-09-04-build-candidate")


def test_the_env_spelling_acknowledges_and_the_flag_wins(tmp_path, monkeypatch):
    """`PRISMAQUANT_ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL` carries the same
    run id for drivers that cannot pass the flag; an explicit flag wins."""
    monkeypatch.setenv(
        "PRISMAQUANT_ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL", "run-env-1")
    validation_path, layer_config, assignment_out, summary = (
        _rate_axis_cli_fixture(tmp_path, formats=(_PQX_RUNG, "NVFP4"))
    )
    both = _run_selector(*_selector_args(
        validation_path, layer_config, assignment_out, summary,
        "--acknowledge-outstanding-uniform-control", "run-flag-1"))
    assert both.returncode == 0, both.stdout + both.stderr
    stamped = json.loads(summary.read_text())["uniform_control"]
    assert stamped["acknowledged_run"] == "run-flag-1"
    assert stamped["acknowledged_via"] == "flag"

    env_only = _run_selector(*_selector_args(validation_path, layer_config, assignment_out, summary))
    assert env_only.returncode == 0, env_only.stdout + env_only.stderr
    stamped = json.loads(summary.read_text())["uniform_control"]
    assert stamped["acknowledged_run"] == "run-env-1"
    assert stamped["acknowledged_via"] == "env"


def test_a_uniform_rate_axis_plan_is_its_own_control(tmp_path):
    """One format over every assigned unit IS a byte-matched uniform arm --
    refusing it and telling it to go build a uniform control would compare the
    plan against itself. It exits 0 with the status recording that there is
    nothing to corroborate."""
    validation_path, layer_config, assignment_out, summary = (
        _rate_axis_cli_fixture(
            tmp_path, formats=(_PQX_RUNG, _PQX_RUNG))
    )
    assert main(_selector_args(validation_path, layer_config, assignment_out, summary)) == 0
    stamped = json.loads(summary.read_text())["uniform_control"]
    assert stamped["status"] == "not_applicable"
    assert stamped["reason"] == "uniform_assignment"
    assert stamped["rate_axis_formats"] == [_PQX_RUNG]
    meta = json.loads(layer_config.read_text())["__prismaquant__"]
    assert meta["uniform_control"]["status"] == "not_applicable"


@pytest.mark.parametrize("metadata_key", [
    "serve_constraints",
    "measured_runtime_search", "population",
])
def test_selector_refuses_destination_claims_for_changed_assignment(tmp_path, metadata_key):
    validation_path, layer_config, assignment_out, summary = _rate_axis_cli_fixture(
        tmp_path, formats=("NVFP4", "BF16"))
    original = {
        "model.layers.0.self_attn.q_proj": "BF16",
        "model.layers.0.mlp.down_proj": "BF16",
        "__prismaquant__": {"target_profile": "research", metadata_key: {"old": "claim"}},
    }
    layer_config.write_text(json.dumps(original))
    before = layer_config.read_bytes()
    with pytest.raises(ValueError, match="assignment-coupled metadata") as error:
        main(_selector_args(validation_path, layer_config, assignment_out, summary))
    assert metadata_key in str(error.value)
    assert layer_config.read_bytes() == before
    assert not assignment_out.exists()
    assert not summary.exists()


def test_selector_preserves_destination_claims_for_exact_assignment(tmp_path):
    validation_path, layer_config, assignment_out, summary = _rate_axis_cli_fixture(
        tmp_path, formats=("NVFP4", "BF16"))
    original = {
        "model.layers.0.self_attn.q_proj": {"data_type": "nv_fp", "bits": 4},
        "model.layers.0.mlp.down_proj": {"data_type": "float", "bits": 16},
        "__prismaquant__": {"target_profile": "research", "serve_constraints": {"old": "claim"}},
    }
    layer_config.write_text(json.dumps(original))
    assert main(_selector_args(validation_path, layer_config, assignment_out, summary)) == 0
    assert json.loads(layer_config.read_text())["__prismaquant__"]["serve_constraints"] == {"old": "claim"}


def test_selector_refuses_non_list_results_without_overwriting_outputs(tmp_path):
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"results": {"not": "a list"}}))
    paths = [tmp_path / n for n in ("layer_config.json", "assignment.json", "summary.json")]
    for path in paths:
        path.write_text("old " + path.name)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match=r"^--validation-json must contain a results list$"):
        main(["--validation-json", str(validation), "--output-layer-config", str(paths[0]), "--output-assignment", str(paths[1]), "--output-summary", str(paths[2])])
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_comparison_only_row_sharing_override_path_does_not_block_eligible_winner(tmp_path):
    override = tmp_path / "override.json"
    override.write_text("{}")
    rows = []
    for label, fmt, bpp, kl, cmp_only in (
        ("reference", "BF16", 16.0, 0.001, True),
        ("candidate", "FP8_E4M3", 8.0, 0.009, False),
    ):
        assignment = {"model.layers.0.self_attn.o_proj": fmt}
        digest = assignment_serialization_sha256(assignment)
        resolved = {
            "schema": RESOLVED_ASSIGNMENT_SCHEMA,
            "source_path": str(override),
            "assignment": assignment,
            "assignment_sha256": digest,
        }
        row = {
            "label": label, "path": str(override), "bpp_scope": BODY_BPP, "bpp": bpp,
            "kl_mean": kl, "assignment_sha256": digest,
            "resolved_assignment_payload": resolved,
            "resolved_assignment_payload_sha256": _canonical_payload_sha256(resolved),
        }
        if cmp_only:
            row["comparison_only"] = True
        rows.append(row)
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps(fixture_kl_receipt({"results": rows})))
    recipe, picked, summary = (tmp_path / name for name in ("recipe.json", "assignment.json", "summary.json"))
    assert main(_selector_args(validation, recipe, picked, summary)) == 0
    published = json.loads(summary.read_text())
    assert published["selected"]["label"] == "candidate"
    assert [row["label"] for row in published["frontier"]] == ["candidate"]
    assert [row["label"] for row in published["comparison_only_rows"]] == ["reference"]
    assert json.loads(picked.read_text())["assignment"] == {"model.layers.0.self_attn.o_proj": "FP8_E4M3"}
    wave2c_out = [tmp_path / name for name in ("w_recipe.json", "w_assignment.json", "w_summary.json")]
    with pytest.raises(ValueError, match="comparison-only control cannot be selected"):
        main(_selector_args(validation, *wave2c_out), _recorded_wave2c=True)
    assert not any(path.exists() for path in wave2c_out)
