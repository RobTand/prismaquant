"""The ship gate binds quality results to the live server and its weights."""
import json
from types import SimpleNamespace

import pytest

from prismaquant import serve_checkpoint, shipcard, validate_quantized_model as vqm
from tools import serve_fingerprint


def test_ship_gate_binds_report_to_artifact(tmp_path, monkeypatch):
    base_url = "http://fixture.invalid:8000"
    answer = "The fixture generates a complete sentence."
    response = {"choices": [{"text": answer, "message": {"content": f"Reasoning</think>{answer}"},
                             "logprobs": {"token_logprobs": [None, -2.12, -2.12]}}]}
    monkeypatch.setattr(vqm, "_health_ok", lambda _: True)
    monkeypatch.setattr(vqm, "_get_text", lambda _: "")
    monkeypatch.setattr(vqm, "_post_json", lambda _url, _payload: response)

    first, second = tmp_path / "first", tmp_path / "second"
    for root, weights in ((first, b"AAAA"), (second, b"BBBB")):
        root.mkdir()
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(weights)
        shipcard.open_shipcard(root)

    launches = []

    class ExecCalled(Exception):
        pass

    def record_launch(executable, argv, env):
        launches.append((executable, argv, env[serve_checkpoint.CHECKPOINT_LOAD_ENV]))
        raise ExecCalled

    monkeypatch.setattr(serve_checkpoint.os, "execvpe", record_launch)
    monkeypatch.setattr(shipcard, "git_provenance", lambda: {"commit": "a" * 40})
    with pytest.raises(ExecCalled):
        serve_checkpoint.main([str(first), "--served-model-name", "any"])
    executable, argv, binding = launches.pop()
    assert executable == "vllm" and argv == ["vllm", "serve", str(first), "--served-model-name", "any"]

    def process_environment(pid):
        assert pid == 27
        return {serve_checkpoint.CHECKPOINT_LOAD_ENV: binding}

    monkeypatch.setattr(serve_fingerprint, "_read_process_environment", process_environment)
    monkeypatch.setattr(serve_fingerprint, "verify_live_listener_session", lambda *a, **kw: None)
    models = serve_fingerprint.models_endpoint_binding_from_bytes(
        json.dumps({"object": "list", "data": [{
            "id": "any", "object": "model", "owned_by": "vllm", "root": str(first),
            "parent": None, "max_model_len": 2048, "created": 1,
        }]}).encode(), request_url=f"{base_url}/v1/models", expected_served_model="any",
    )
    monkeypatch.setattr(serve_fingerprint, "query_models_endpoint_binding", lambda *a, **kw: models)
    manifest = {"schema": serve_fingerprint.MANIFEST_SCHEMA, "served_model_name": "any",
                "processes": [{"pid": 27}], "models_endpoint_binding": models}

    manifest_path = tmp_path / "serve.json"
    manifest_path.write_text(json.dumps(manifest))
    reports = []
    fill = vqm._fill_shipcard

    def retain_report(args, report):
        reports.append(report)
        return fill(args, report)

    monkeypatch.setattr(vqm, "_fill_shipcard", retain_report)
    def validate(root):
        return serve_checkpoint.main([
            "validate", "--base-url", base_url, "--model-name", "any",
            "--artifact-dir", str(root), "--shipcard", str(root / "shipcard.json"),
            "--serve-manifest", str(manifest_path),
        ])

    assert validate(first) == 0
    report, = reports
    assert report.checkpoint_identity == json.loads(binding)["checkpoint_identity"]
    card = shipcard.load_shipcard(first / "shipcard.json")
    assert shipcard.verify(card, model_dir=first, required=["ship_gate"]) == []

    args = SimpleNamespace(shipcard=str(second / "shipcard.json"), artifact_dir=str(second), model_name="any")
    assert not fill(args, report)
    assert validate(second) == 1
    assert reports == [report]
    assert shipcard.load_shipcard(args.shipcard)["slots"]["ship_gate"] is None
