import builtins
import hashlib
import json
from prismaquant import (
    digests,
    joint_stage_b_head,
    joint_cost_quantum as quantum,
    joint_cost_stage_a as stage_a,
)


def test_listed_calls_use_insertion_ascii_spaced_lax(tmp_path, monkeypatch, capsysbinary):
    profile_outputs, printed, missing = [], [], []
    real_text = digests.JsonProfile.text

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_SPACED_LAX:
            profile_outputs.append(text)
        return text

    def observe_print(text, **kwargs):
        printed.append((text, kwargs))
        builtins.print(text, **kwargs)

    def check_owner(label, text):
        if not any(text is output for output in profile_outputs):
            missing.append(label)
        profile_outputs.clear()

    def check_print(label, expected, **kwargs):
        assert capsysbinary.readouterr().out == json.dumps(expected).encode() + b"\n", label
        (text, options), = printed
        printed.clear()
        assert options == kwargs, label
        check_owner(label, text)

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    for module in (quantum, stage_a):
        monkeypatch.setattr(module, "print", observe_print, raising=False)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1")
    monkeypatch.delenv("FLUX_JOB_ID", raising=False)
    plan_args = ["--plan", str(tmp_path / "plan"), "--plan-sha256", "a" * 64]
    prepared_args = ["--prepared", str(tmp_path / "prepared"), "--prepared-sha256", "b" * 64]
    job_args = [*plan_args, *prepared_args, "--output-root", str(tmp_path)]
    sample = {"label": "café", "estimate": float("nan")}

    monkeypatch.setattr(joint_stage_b_head, "read_joint_stage_plan",
                        lambda *a, **k: {"output_root": str(tmp_path)})

    record_path = tmp_path / "quantum"
    record_bytes = b"fixture"
    quantum_result = dict(quantum_id="café", passed=True, status="complete", units_done=1,
                          units_total=1, counters={"path": str(tmp_path / "counters.json")})
    monkeypatch.setattr(quantum, "verify_quantum_identity", lambda **k: ({}, {}, record_bytes))
    monkeypatch.setattr(quantum, "require_chain_readset", lambda *a, **k: None)
    monkeypatch.setattr(quantum, "run_layer_quantum", lambda *a, **k: quantum_result)
    assert quantum.main([*job_args, "--quantum", str(record_path), "--quantum-sha256", "c" * 64,
                         "--adjoint-slice", str(tmp_path / "slice"), "--adjoint-slice-sha256", "d" * 64]) == 0
    check_print("quantum", {"schema": "prismaquant.joint_layer_quantum.completion.v1",
                           "quantum_record": {"path": str(record_path), "sha256": hashlib.sha256(record_bytes).hexdigest(),
                                              "bytes": len(record_bytes)}, **quantum_result})

    report = {"command": "cpu-input-preflight", **sample}
    monkeypatch.setattr(stage_a, "preflight_adjoint_inputs", lambda *a, **k: report)
    assert stage_a.main([*job_args, "--cpu-input-preflight"]) == 0
    check_print("preflight", report)
    capture_result = {"command": "capture", "passed": False, "plane_comparison": sample}
    monkeypatch.setattr(stage_a, "run_adjoint_capture", lambda *a, **k: {"hidden": True, **dict(reversed(capture_result.items()))})
    assert stage_a.main(job_args) == stage_a.EXIT_FAILURE
    check_print("capture", capture_result)
    assert not missing, missing


def test_status_record_uses_direct_ascii_spaced_strict(tmp_path, monkeypatch):
    calls = []
    original = digests.JsonProfile.text

    def recording_text(self, value):
        if self is digests.DIRECT_ASCII_SPACED_STRICT:
            calls.append(value)
        return original(self, value)

    monkeypatch.setattr(digests.JsonProfile, "text", recording_text)
    monkeypatch.setattr(quantum.time, "time", lambda: 123.0)
    record = {
        "quantum_id": "layer-\u00e9",
        "identity_sha256": "a" * 64,
        "output_space": {
            "root": tmp_path,
            "counters": tmp_path / "counters.json",
            "results": tmp_path / "results.json",
        },
    }
    status = quantum.publish_quantum_outputs(
        record, payload=None, result={}, counters={})

    assert (tmp_path / "status.json").read_bytes() == (
        b'{"identity_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", '
        b'"quantum_id": "layer-\\u00e9", "schema": "prismaquant.joint_layer_quantum.status.v1", '
        b'"status": "gapped", "units": [0, 0], "unix": 123.0}\n')
    assert len(calls) == 1
    assert calls[0] is status
