"""Identity regressions for the existing pipeline diagnostic (CPU only)."""
from __future__ import annotations

import copy
import json
import math
import pickle

import pytest
import torch

from prismaquant import format_registry, joint_aura
from prismaquant.aura_additivity_gate import additivity_gate, main, paired_assignment_report
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
import builtins
from prismaquant import aura_additivity_gate, digests

UNIT_A = "model.layers.0.mlp.down_proj"
UNIT_B = "model.layers.7.mlp.down_proj"


def _row(name, signed, *, fmt="FP8_E4M3", probe_change=None, operator_change=None):
    source = {
        "config": {"fixture": "assignment diagnostics"},
        "weight_map": {"fixture.weight": "fixture.safetensors"},
        "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}],
    }
    arithmetic = joint_aura.arithmetic_identity(torch.float32)
    probe = {
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": 237000,
        "n_probes": len(signed), "calibration_sha256": "c" * 64,
        "producer_source_sha256": "d" * 64, "distribution": "rademacher",
        "normalization": "global_kl_fisher", "temperature": 1.0, "arithmetic": arithmetic,
        "source_model": {**source, "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
                         "source": "synthetic", "resolved_commit": None,
                         "content_sha256": joint_identity_sha256(source)},
        **(probe_change or {}),
    }
    weight = {"shape": [2, 2], "dtype": "torch.float32", "logical_bytes": 16}
    operator = {
        "schema": "prismaquant.joint_aura.operator.v2", "qname": name, "format": fmt,
        "probe_identity_sha256": joint_identity_sha256(probe), "arithmetic": arithmetic,
        "source_weight": {**weight, "content_sha256": joint_identity_sha256({"source": name})},
        "rendered_weight": {**weight, "content_sha256": joint_identity_sha256({"render": name, "format": fmt})},
        "activation": joint_aura.activation_identity(format_registry.get_format(fmt), {}, name),
        **(operator_change or {}),
    }
    return make_joint_aura_entry(
        operator_identity=operator, probe_identity=probe,
        signed_components=[dict(weight=float(x), activation=0.0, mixed=0.0, total=float(x))
                           for x in signed],
    )


@pytest.fixture(scope="module")
def encoded_rows():
    return pickle.dumps((_row(UNIT_A, [1, 2, 3]), _row(UNIT_B, [3, 2, 1])))


@pytest.fixture
def rows(encoded_rows):
    return pickle.loads(encoded_rows)


def _payload(a, b):
    return {"n_probes": 3, "costs": {
        UNIT_A: {"FP8_E4M3": a}, UNIT_B: {"FP8_E4M3": b}}}


ASSIGNMENT = {UNIT_A: "FP8_E4M3", UNIT_B: "FP8_E4M3"}


@pytest.mark.parametrize("measured,stderr", [
    (0.1, -0.1), (0.1, float("nan")), (0.1, float("inf")),
    (float("nan"), 0.1), (float("inf"), 0.1),
])
def test_gate_refuses_invalid_measured_uncertainty(measured, stderr, rows):
    a, b = rows
    with pytest.raises(ValueError, match="measured"):
        additivity_gate(_payload(a, b), ASSIGNMENT, measured,
                        measured_kl_stderr=stderr)


def test_gate_retains_finite_negative_kl_estimates(rows):
    a, b = rows
    result = additivity_gate(_payload(a, b), ASSIGNMENT, -0.1,
                             measured_kl_stderr=0.25)
    assert result["measured_kl"] == -0.1


@pytest.mark.parametrize("field", ["seed_base", "calibration_sha256", "producer_source_sha256"])
def test_equal_length_joint_rows_from_different_measurements_refuse(field, rows):
    replacement = 237001 if field == "seed_base" else "f" * 64
    a = rows[0]
    b = _row(UNIT_B, [3, 2, 1], probe_change={field: replacement})
    # Both rows are complete and internally valid; only their alignment differs.
    with pytest.raises(ValueError, match="probe|alignment"):
        additivity_gate(_payload(a, b), ASSIGNMENT, measured_kl=0.1)


def test_gate_validates_render_binding_before_sampling_claim(rows):
    a, b = rows
    b["joint_operator_identity"]["rendered_weight"]["content_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="identity"):
        additivity_gate(_payload(a, b), ASSIGNMENT, measured_kl=0.1)


def test_bare_arrays_never_claim_verified_probe_alignment():
    a = {"predicted_dloss": 7 / 3, "predicted_dloss_stderr": 7 / 6,
         "x2_per_probe": [1.0, 4.0, 9.0]}
    b = copy.deepcopy(a)
    result = additivity_gate(_payload(a, b), ASSIGNMENT, measured_kl=0.1)
    assert result["stderr_method"] == "per_probe_unverified"
    assert result["probe_alignment_verified"] is False


def test_gate_verified_joint_covariance_keeps_sequence_uncertainty_separate():
    a, b = _row(UNIT_A, [2, -4, 6]), _row(UNIT_B, [-2, 4, -6])
    result = additivity_gate(_payload(a, b), ASSIGNMENT, measured_kl=20,
                             measured_kl_stderr=0.25)
    assert result["predicted_sum"] == pytest.approx(56 / 3)
    assert result["predicted_stderr"] == pytest.approx(28 / 3)
    assert result["measured_kl_stderr"] == 0.25
    assert result["stderr_method"] == "per_probe_aligned_empirical"
    assert result["probe_alignment_verified"] is True
    assert result["probe_identity_sha256"] == a["probe_identity_sha256"]
    assert result["predicted_uncertainty_scope"] == "probe_sampling_conditional_on_fixed_calibration"
    assert result["measured_uncertainty_scope"] == "caller_supplied_heldout_sequence_standard_error"
    assert result["residual_z"] == pytest.approx((20 - 56 / 3) / math.hypot(28 / 3, 0.25))


@pytest.mark.parametrize("mutation", ["format", "qname", "n_probes", "mixed_currency", "zero_shortcut"])
def test_gate_refuses_incompatible_payload_coordinates_and_legacy_rows(mutation, rows):
    a, b = rows
    payload = _payload(a, b)
    if mutation in ("format", "qname"):
        payload["costs"][UNIT_B]["FP8_E4M3"] = _row(
            UNIT_B, [3, 2, 1], operator_change={
                mutation: "NVFP4A16" if mutation == "format" else UNIT_A})
    elif mutation == "n_probes":
        payload["n_probes"] = 4
    else:
        payload["costs"][UNIT_B]["FP8_E4M3"] = {
            "predicted_dloss": 0.0 if mutation == "zero_shortcut" else 1.0}
    with pytest.raises(ValueError):
        additivity_gate(payload, ASSIGNMENT, measured_kl=0.1)


def test_report_cli_emits_explicit_paired_objective_from_validated_rows(tmp_path, capsys):
    a, b = _row(UNIT_A, [-1, 0, 1]), _row(UNIT_B, [10, 10, 10])
    payload = _payload(a, b)
    payload["costs"][UNIT_A]["FP8_E5M2"] = _row(UNIT_A, [1, 0, -1], fmt="FP8_E5M2")
    comparison = {**ASSIGNMENT, UNIT_A: "FP8_E5M2"}
    cost_path, assignment_path, comparison_path, output_path = [
        tmp_path / name for name in ("cost.pkl", "a.json", "b.json", "report.json")]
    cost_path.write_bytes(pickle.dumps(payload))
    assignment_path.write_text(json.dumps(ASSIGNMENT))
    comparison_path.write_text(json.dumps(comparison))
    assert main(["--costs", str(cost_path), "--assignment", str(assignment_path),
                 "--measured-kl", "0.1", "--measured-kl-stderr", "0.002",
                 "--comparison-assignment", str(comparison_path),
                 "--paired-objective", "joint_quadratic", "--output", str(output_path)]) == 0
    report = json.loads(output_path.read_text())
    assert json.loads(capsys.readouterr().out) == report
    assert report["objective"] == "additive"
    assert report["measured_kl_stderr"] == 0.002
    paired = report["paired_assignment"]
    assert paired["objective"] == "joint_quadratic"
    assert paired["difference_per_probe"] == [-20.0, 0.0, 20.0]
    assert paired["paired_standard_error"] == pytest.approx(20 / math.sqrt(3))
    assert "measured_kl_stderr" not in paired


def test_paired_report_requires_measured_rows_for_the_whole_roster(rows):
    a, b = rows
    payload = _payload(a, b)
    with pytest.raises(ValueError, match="missing"):
        paired_assignment_report(payload, ASSIGNMENT, {**ASSIGNMENT, UNIT_A: "BF16"})
    payload["costs"][UNIT_A]["BF16"] = {"predicted_dloss": 0.0}
    with pytest.raises(ValueError, match="complete joint"):
        paired_assignment_report(payload, ASSIGNMENT, {**ASSIGNMENT, UNIT_A: "BF16"})


def test_paired_report_refuses_a_comparison_row_under_the_wrong_format(rows):
    a, b = rows
    payload = _payload(a, b)
    payload["costs"][UNIT_A]["FP8_E5M2"] = copy.deepcopy(a)
    assignment = dict(ASSIGNMENT)
    comparison = {**assignment, UNIT_A: "FP8_E5M2"}
    snapshot = copy.deepcopy((payload, assignment, comparison))
    assert additivity_gate(payload, assignment, measured_kl=0.1)["probe_alignment_verified"] is True
    with pytest.raises(ValueError) as error:
        paired_assignment_report(payload, assignment, comparison)
    assert str(error.value) == f"paired joint AURA format identity mismatch: {UNIT_A}"
    assert (payload, assignment, comparison) == snapshot


# --- moved from test_json_profile_route_2651_aura_additivity_gate.py ---------------

def test_listed_calls_use_insertion_ascii_indent1_lax(tmp_path, monkeypatch, capsysbinary):
    costs, assignment, report = (tmp_path / name for name in ("cost.pkl", "a.json", "report.json"))
    payload = {"costs": {}}
    formats = {"layer_é": "FP8_E4M3"}
    costs.write_bytes(pickle.dumps(payload))
    assignment.write_text(json.dumps(formats))
    expected = json.dumps(aura_additivity_gate.additivity_gate(payload, formats, 1.0), indent=1).encode()
    profile_outputs, printed = [], []
    real_text = digests.JsonProfile.text

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT1_LAX:
            profile_outputs.append(text)
        return text

    def observe_print(text):
        printed.append(text)
        builtins.print(text)

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    monkeypatch.setattr(aura_additivity_gate, "print", observe_print, raising=False)
    assert aura_additivity_gate.main([
        "--costs", str(costs), "--assignment", str(assignment), "--measured-kl", "1",
        "--output", str(report),
    ]) == 0
    assert report.read_bytes() == expected
    assert capsysbinary.readouterr().out == expected + b"\n"
    assert any(printed[0] is text for text in profile_outputs), "Print the text from the shared profile."
