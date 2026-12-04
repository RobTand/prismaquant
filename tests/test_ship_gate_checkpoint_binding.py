"""The ship gate binds quality results to the live server and its weights."""
import json
from types import SimpleNamespace

import pytest

from prismaquant import serve_checkpoint, shipcard, validate_quantized_model as vqm
from tools import serve_fingerprint


@pytest.fixture
def served_checkpoint(tmp_path, monkeypatch):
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
    def validate(root):
        return serve_checkpoint.main([
            "validate", "--base-url", base_url, "--model-name", "any",
            "--artifact-dir", str(root), "--shipcard", str(root / "shipcard.json"),
            "--serve-manifest", str(manifest_path),
        ])

    return first, second, validate, manifest_path, json.loads(binding)


def test_ship_gate_binds_report_to_artifact(served_checkpoint, monkeypatch):
    first, second, validate, _, binding = served_checkpoint
    reports = []
    fill = vqm._fill_shipcard

    def retain_report(args, report):
        reports.append(report)
        return fill(args, report)

    monkeypatch.setattr(vqm, "_fill_shipcard", retain_report)
    assert validate(first) == 0
    report, = reports
    assert report.checkpoint_identity == binding["checkpoint_identity"]
    card = shipcard.load_shipcard(first / "shipcard.json")
    assert shipcard.verify(card, model_dir=first, required=["ship_gate"]) == []

    args = SimpleNamespace(shipcard=str(second / "shipcard.json"), artifact_dir=str(second), model_name="any")
    assert not fill(args, report)
    assert validate(second) == 1
    assert reports == [report]
    assert shipcard.load_shipcard(args.shipcard)["slots"]["ship_gate"] is None


@pytest.mark.parametrize(("failure", "detail"), [
    ("not ready", "vLLM /health did not reach 200"),
    ("manifest identity", "serve manifest checkpoint identity differs"),
    ("endpoint root", "live /v1/models root differs"),
    ("missing root", "models endpoint binding"),
])
def test_failed_validation_revokes_previous_ship_gate(served_checkpoint, monkeypatch, capsys, failure, detail):
    first, second, validate, manifest_path, binding = served_checkpoint
    path = first / "shipcard.json"
    assert validate(first) == 0
    assert shipcard.verify(shipcard.load_shipcard(path), model_dir=first, required=["ship_gate"]) == []
    manifest = json.loads(manifest_path.read_bytes())
    if failure == "not ready":
        monkeypatch.setattr(vqm, "wait_for_ready", lambda *a, **kw: False)
    elif failure == "manifest identity":
        manifest["checkpoint_identity"] = {**binding["checkpoint_identity"], "model_sha": "f" * 64}
    else:
        models = serve_fingerprint.models_endpoint_binding_from_bytes(
            json.dumps({"object": "list", "data": [{
                "id": "any", "object": "model", "owned_by": "vllm", "root": str(second),
                "max_model_len": 2048, "created": 1,
            }]}).encode(), request_url="http://fixture.invalid:8000/v1/models", expected_served_model="any",
        )
        if failure == "missing root":
            del models["model"]["root"]
        manifest["models_endpoint_binding"] = models
        monkeypatch.setattr(serve_fingerprint, "query_models_endpoint_binding", lambda *a, **kw: models)
    manifest_path.write_text(json.dumps(manifest))
    assert validate(first) == 1
    captured = capsys.readouterr()
    assert detail in captured.out + captured.err
    assert shipcard.verify(shipcard.load_shipcard(path), model_dir=first, required=["ship_gate"]) == [
        "ship_gate: UNFILLED",
    ]


@pytest.mark.parametrize("name", ["config.json", "model.safetensors"])
@pytest.mark.parametrize("change", ["add", "modify", "replace", "remove"])
def test_live_binding_allows_card_updates_but_refuses_checkpoint_changes(served_checkpoint, name, change):
    first, _, validate, _, _ = served_checkpoint
    assert validate(first) == 0
    (first / shipcard.route_census_evidence_name("a" * 64)).write_text("{}")
    assert validate(first) == 0
    path = first / name
    if change == "add":
        path.with_name(f"extra-{name}").write_bytes(path.read_bytes())
    elif change == "modify":
        path.write_bytes(b'{"changed":1}' if path.suffix == ".json" else b"changed")
    elif change == "replace":
        replacement = first.parent / name
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
    else:
        path.unlink()
    assert validate(first) == 1
    assert shipcard.load_shipcard(first / "shipcard.json")["slots"]["ship_gate"] is None


@pytest.mark.parametrize("override", [
    "--hf-overrides", "--hf_overrides.architectures=fixture", "--hf-config-path=/fixture",
    "--load-format=dummy", "--load_forma=dummy",
])
def test_launcher_refuses_load_overrides(tmp_path, override):
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(tmp_path / "missing"), override])
    assert exc.value.code == 2
