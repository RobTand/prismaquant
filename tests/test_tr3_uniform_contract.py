"""New measurement context strengthens the existing optional control comparison."""
import json

import pytest

from experiments import measure_glm_tr3_vllm as served
from prismaquant import shipcard_slots
from prismaquant.measurement_fidelity import tr3_kl_fidelity


@pytest.fixture(scope="module")
def producer_record():
    teacher_sha = "a" * 64
    calibration = {"schema": "prismaquant.glm_tr3_gold_calibration.v1",
                   "panel_sha256": served.PANEL_SHA256, "teacher_sha256": teacher_sha}
    tools = {"git_commit": "b" * 40, "git_dirty": False}
    serve_manifest = {
        "schema": "prismaquant.serve_manifest/1",
        "image": "img@sha256:" + "b" * 64,
        "gpu_name": "NVIDIA GB10",
        "gpu_uuid": "GPU-fixture",
        "gpu_count": 1,
        "driver_version": "580.00",
        "compute_capability": [12, 1],
        "gpu_compute_capabilities": [[12, 1]],
        "package_versions": {"vllm": "0.28.0"},
        "resident_extensions": [],
        "residency_readable": True,
        "normalized_performance_argv": ["vllm", "serve", "<arm-model>"],
        "native_extension_status": list(shipcard_slots.expected_native_extension_status([]).values()),
    }
    serve_manifest["performance_stack_fingerprint"] = (
        shipcard_slots._performance_stack_fingerprint(serve_manifest)
    )
    serve_manifest["serve_fingerprint"] = (
        shipcard_slots._serve_manifest_fingerprint(serve_manifest)
    )
    result = {
        "schema": "prismaquant.glm_tr3_full_vocabulary_kl/1", "passed": True,
        "measurement_fidelity": tr3_kl_fidelity(
            vocab_size=served.VOCAB_SIZE, n_windows=served.WINDOW_COUNT,
            seqlen=served.CONTEXT_LENGTH),
        "calibration_contract": calibration,
        "calibration_contract_sha256": served.canonical_sha256(calibration),
        "teacher_source_execution": {"fixture": True},
        "runtime_binding": {"teacher_sha256": teacher_sha,
                            "producer_identity": {"gold_source": {"tools": tools}}},
        "serve_manifest": serve_manifest,
        "summary": {"mean": 0.125, "windows": [
            {"window_id": f"final-{index:04d}", "positions": served.CONTEXT_LENGTH - 1}
            for index in range(served.WINDOW_COUNT)]},
    }
    return json.dumps(served._tr3_gold_record(
        result, model_sha="d" * 64, model="candidate", spec_decode_detected=False))


@pytest.fixture
def arms(producer_record):
    candidate = json.loads(producer_record)
    control = json.loads(producer_record)
    control["model_sha"] = "e" * 64
    control["metrics"]["kl_mean"] = 0.25
    return candidate, control


def _problems(candidate, control):
    return shipcard_slots._replay_control_arms(
        "uniform_control", {"metrics": {"gold_metric_key": "kl_mean"}, "control_arm": control},
        {"candidate": 0.125, "control": 0.25},
        card={"model_sha": "d" * 64, "slots": {"gold.kl": candidate}})


@pytest.mark.parametrize("field", ["measurement_fidelity", "calibration_contract_sha256",
                                  "teacher_evidence"])
@pytest.mark.parametrize("damage", ["missing", "different"])
def test_new_candidate_contract_requires_the_same_control_context(field, damage, arms):
    candidate, control = arms
    if damage == "missing":
        control["metrics"].pop(field)
    else:
        control["metrics"][field] = "different"
    assert any(field in problem for problem in _problems(candidate, control))


def test_equal_actual_producer_contexts_pass_the_existing_comparison(arms):
    assert _problems(*arms) == []


@pytest.mark.parametrize("damage", ["numeric_boolean", "nonfinite"])
def test_exact_context_comparison_is_typed_and_finite(damage, arms):
    candidate, control = arms
    control["metrics"]["measurement_fidelity"]["tail_bucket"] = (
        0 if damage == "numeric_boolean" else float("nan"))
    assert any("measurement_fidelity" in problem for problem in _problems(candidate, control))


def test_absence_does_not_match_a_present_null_candidate_field(arms):
    candidate, control = arms
    candidate["metrics"]["teacher_evidence"] = None
    control["metrics"].pop("teacher_evidence")
    assert any("teacher_evidence" in problem for problem in _problems(candidate, control))


def test_legacy_candidate_without_new_fields_keeps_its_original_comparison(arms):
    candidate, control = arms
    for field in ("measurement_fidelity", "calibration_contract_sha256", "teacher_evidence"):
        candidate["metrics"].pop(field)
        control["metrics"].pop(field)
    # Missing all teacher + calibration identity refuses even on legacy records.
    probs = _problems(candidate, control)
    assert any("teacher identity" in p for p in probs) and any("calibration identity" in p for p in probs)
    # Non-TR3 records carrying teacher_payload_sha256 + corpus_sha256 (+ symmetric teacher_model) pass.
    for rec in (candidate, control):
        rec["metrics"].update({"teacher_payload_sha256": "1" * 64, "corpus_sha256": "2" * 64, "teacher_model": "qwen-bf16"})
    assert _problems(candidate, control) == []
    # Asymmetric or differing teacher_payload_sha256 / teacher_model refuses.
    control["metrics"]["teacher_payload_sha256"] = "3" * 64
    assert any("teacher_payload_sha256" in p for p in _problems(candidate, control))
    control["metrics"]["teacher_payload_sha256"] = "1" * 64
    control["metrics"].pop("teacher_model")
    assert any("teacher_model" in p for p in _problems(candidate, control))


def test_digestless_teacher_evidence_and_mismatched_serving_stack_refuse(arms):
    # Finding 6: {"teacher_sha256": None} and digestless dicts must never pass teacher_evidence.
    for bad in ({"teacher_sha256": None}, {"source_execution": {"ok": True}}):
        c_bad = json.loads(json.dumps(arms[0]))
        k_bad = json.loads(json.dumps(arms[1]))
        c_bad["metrics"]["teacher_evidence"] = bad
        k_bad["metrics"]["teacher_evidence"] = bad
        probs = _problems(c_bad, k_bad)
        assert any("teacher_evidence" in p or "teacher identity" in p for p in probs), probs

    # Finding 4: different serving image / performance_stack_fingerprint or tampered manifest refuses.
    c_arm = json.loads(json.dumps(arms[0]))
    k_arm = json.loads(json.dumps(arms[1]))
    k_sm = dict(k_arm["metrics"]["serve_manifest"], image="other@sha256:" + "9" * 64)
    k_sm["performance_stack_fingerprint"] = shipcard_slots._performance_stack_fingerprint(k_sm)
    k_sm["serve_fingerprint"] = shipcard_slots._serve_manifest_fingerprint(k_sm)
    k_arm["metrics"]["serve_manifest"] = k_sm
    k_arm["serve_fingerprint"] = k_sm["serve_fingerprint"]
    probs = _problems(c_arm, k_arm)
    assert any("serving stack mismatch" in p for p in probs) and any("serving image mismatch" in p for p in probs)

    # Tampered native_extension_status inside serve_manifest refuses.
    k_bad_ext = json.loads(json.dumps(arms[1]))
    k_bad_ext["metrics"]["serve_manifest"]["native_extension_status"] = [
        {"module_name_prefix": "tessera_window_gemv", "resident": True}
    ]
    assert any("native_extension_status" in p for p in _problems(c_arm, k_bad_ext))
