"""The ship gate binds quality results to the live server and its weights."""
import json
import os
import signal
import stat
from pathlib import Path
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

    monkeypatch.setattr(shipcard, "git_provenance", lambda: {"commit": "a" * 40})
    view_context = shipcard.open_verified_load_view(first)
    view = view_context.__enter__()
    binding = json.dumps(serve_checkpoint.checkpoint_load_binding(view))

    def process_environment(pid):
        assert pid == 27
        return {serve_checkpoint.CHECKPOINT_LOAD_ENV: binding}

    monkeypatch.setattr(serve_fingerprint, "_read_process_environment", process_environment)
    monkeypatch.setattr(serve_fingerprint, "verify_live_listener_session", lambda *a, **kw: None)
    models = serve_fingerprint.models_endpoint_binding_from_bytes(
        json.dumps({"object": "list", "data": [{
            "id": "any", "object": "model", "owned_by": "vllm", "root": str(view.path),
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

    try:
        yield first, second, validate, manifest_path, json.loads(binding)
    finally:
        # The drift tests can invalidate the fixture's view before teardown.
        view_context.__exit__(GeneratorExit, GeneratorExit(), None)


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


@pytest.mark.parametrize("override", [
    "--tokenizer=local", "--revision=local", "--config-format=hf",
    "--download-dir=local", "--enable_lora", "--model-loader-extra-config.x=1",
    "--lora-modules+=fixture", "--spec-model=fixture", "-sc={}",
])
def test_launcher_refuses_additional_load_overrides(tmp_path, override):
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(tmp_path / "missing"), override])
    assert exc.value.code == 2


@pytest.mark.parametrize("name", [
    "VLLM_MODEL_REDIRECT_PATH", "VLLM_USE_MODELSCOPE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
])
def test_launcher_refuses_load_environment(tmp_path, monkeypatch, name):
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    monkeypatch.setenv(name, "fixture")
    monkeypatch.setattr(serve_checkpoint.subprocess, "Popen", lambda *a, **kw: pytest.fail("engine launch"))
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(tmp_path)])
    assert exc.value.code == 2


def test_live_binding_refuses_one_process_with_load_override(served_checkpoint, monkeypatch):
    first, _, validate, manifest_path, binding = served_checkpoint
    assert validate(first) == 0
    manifest = json.loads(manifest_path.read_bytes())
    manifest["processes"].append({"pid": 28})
    manifest_path.write_text(json.dumps(manifest))

    def environment(pid):
        values = {serve_checkpoint.CHECKPOINT_LOAD_ENV: json.dumps(binding)}
        if pid == 28:
            values["VLLM_MODEL_REDIRECT_PATH"] = "fixture"
        return values

    monkeypatch.setattr(serve_fingerprint, "_read_process_environment", environment)
    assert validate(first) == 1
    assert shipcard.load_shipcard(first / "shipcard.json")["slots"]["ship_gate"] is None


def bad_weight_manifest(root):
    path = root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME
    manifest = json.loads(path.read_bytes())
    manifest["files"]["model.safetensors"]["sha256"] = "f" * 64
    path.write_text(json.dumps(manifest))
    card = shipcard.load_shipcard(root / "shipcard.json")
    assert card["weight_stat_attestation"] == shipcard.weight_stat_attestation(root)


def test_launcher_and_validator_hash_the_weight_bytes(served_checkpoint, capsys):
    _, second, validate, _, _ = served_checkpoint
    bad_weight_manifest(second)
    with pytest.raises(ValueError, match="weight content differs"):
        with shipcard.open_verified_load_view(second):
            pytest.fail("opened a view with an incorrect weight digest")
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(second)])
    assert exc.value.code == 2
    assert "weight content differs" in capsys.readouterr().err
    assert validate(second) == 1
    assert "weight content differs" in capsys.readouterr().err


def test_symlink_root_refused_at_launch_and_validation(served_checkpoint):
    first, _, validate, _, _ = served_checkpoint
    alias = first.with_name("alias")
    alias.symlink_to(first, target_is_directory=True)
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(alias)])
    assert exc.value.code == 2
    assert validate(alias) == 1


@pytest.mark.parametrize("kind", ["relative", "symlink"])
def test_live_binding_refuses_invalid_root(served_checkpoint, monkeypatch, capsys, kind):
    first, _, validate, manifest_path, binding = served_checkpoint
    manifest = json.loads(manifest_path.read_bytes())
    expected_path = Path(binding["load_view_root"])
    models = manifest["models_endpoint_binding"]
    if kind == "relative":
        monkeypatch.chdir(expected_path.parent)
        root = expected_path.name
        expected = "absolute path"
    else:
        alias = expected_path.with_name("alias")
        alias.symlink_to(expected_path, target_is_directory=True)
        root = str(alias)
        expected = "real directory"
    models = serve_fingerprint.models_endpoint_binding_from_bytes(
        json.dumps({"object": "list", "data": [{**models["model"], "root": root, "created": 1}]}).encode(),
        request_url=models["request_url"], expected_served_model="any",
    )
    manifest["models_endpoint_binding"] = models
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(serve_fingerprint, "query_models_endpoint_binding", lambda *a, **kw: models)
    assert validate(first) == 1
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("signum", [None, signal.SIGINT, signal.SIGTERM])
def test_launcher_uses_private_view_and_cleans_up(tmp_path, monkeypatch, signum):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"fixture")
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "config.json").write_text('{"name":"fixture"}')
    (root / ".shipcard.tmp").write_text("{}")
    shipcard.open_shipcard(root)
    (root / shipcard.route_census_evidence_name("a" * 64)).write_text("{}")
    view_paths = []
    signals = []
    monkeypatch.setattr(serve_checkpoint.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setenv("VLLM_MODEL_REDIRECT_PATH", "")
    flags = [
        "--served-model-name", "fixture", "--quantization", "compressed-tensors",
        "--max-model-len", "128", "--max-num-seqs", "2", "--gpu-memory-utilization", "0.3",
        "--tensor-parallel-size", "1", "--host", "127.0.0.1", "--port", "8000", "--enforce-eager",
        "--compilation-config", "{}", "--trust-remote-code",
    ]

    class Process:
        pid = 42

        def __init__(self, argv, *, env, start_new_session):
            assert start_new_session
            self.path = Path(argv[2])
            view_paths.append(self.path)
            assert argv[:2] == ["vllm", "serve"] and argv[3:] == flags
            assert "VLLM_MODEL_REDIRECT_PATH" not in env
            binding = json.loads(env[serve_checkpoint.CHECKPOINT_LOAD_ENV])
            assert binding["load_view_root"] == str(self.path)
            info = self.path.stat()
            assert binding["load_view_dir_identity"] == {"device": info.st_dev, "inode": info.st_ino}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def wait(self):
            assert self.path != root
            assert stat.S_IMODE(self.path.stat().st_mode) == 0o700
            assert stat.S_IMODE((self.path / "tokenizer").stat().st_mode) == 0o700
            assert os.path.samefile(self.path / "model.safetensors", root / "model.safetensors")
            assert (self.path / "tokenizer" / "config.json").read_text() == '{"name":"fixture"}'
            assert {p.name for p in self.path.iterdir()} == {
                "config.json", "model.safetensors", "tokenizer", shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME,
            }
            if signum is None:
                return 0
            signal.raise_signal(signum)
            return -signum

    monkeypatch.setattr(serve_checkpoint.subprocess, "Popen", Process)
    assert serve_checkpoint.main([str(root), *flags]) == (128 + signum if signum else 0)
    assert signals == ([(Process.pid, signum)] if signum else [])
    assert len(view_paths) == 1 and not view_paths[0].exists()


def test_live_binding_refuses_in_place_view_mutation(served_checkpoint, capsys):
    first, _, validate, _, binding = served_checkpoint
    assert validate(first) == 0
    capsys.readouterr()
    (Path(binding["load_view_root"]) / "tokenizer_config.json").write_text("{}")
    assert validate(first) == 1
    assert "live load view file stats differ" in capsys.readouterr().err
