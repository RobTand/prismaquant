"""The ship gate binds quality results to the live server and its weights."""
import json
import errno
import os
import selectors
import signal
import stat
import subprocess
import sys
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from prismaquant import serve_checkpoint, shipcard, validate_quantized_model as vqm
from tools import serve_fingerprint


@pytest.fixture
def served_checkpoint(tmp_path, monkeypatch):
    base_url = "http://127.0.0.1:8000"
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
    binding = serve_checkpoint.checkpoint_load_binding(
        view, ["--served-model-name", "any", "--distributed-executor-backend", "mp"],
    )

    def process_environment(pid):
        return {serve_checkpoint.CHECKPOINT_LOAD_ENV: json.dumps(binding)}

    monkeypatch.setattr(serve_fingerprint, "_read_process_environment", process_environment)
    monkeypatch.setattr(serve_fingerprint, "verify_live_listener_session", lambda *a, **kw: None)
    row = {"port": 8000, "address": "0.0.0.0", "socket_inode": "10"}
    monkeypatch.setattr(serve_fingerprint, "_tcp_listen_rows", lambda: [row])
    monkeypatch.setattr(serve_fingerprint, "_proc_pids", lambda **_: [27])
    monkeypatch.setattr(serve_fingerprint, "_read_process_ppid", lambda pid, **_: {27: 1}.get(pid, 27))
    monkeypatch.setattr(serve_fingerprint, "_process_socket_inodes", lambda pids, **_: ({"10": {27} & set(pids)}, []))
    monkeypatch.setattr(serve_fingerprint, "_read_cmdline", lambda pid: (
        ["/venv/bin/python3", "/venv/bin/vllm", *binding["vllm_argv"][1:]] if pid == 27 else ["VLLM::EngineCore"]
    ))
    models = serve_fingerprint.models_endpoint_binding_from_bytes(
        json.dumps({"object": "list", "data": [{
            "id": "any", "object": "model", "owned_by": "vllm", "root": str(view.path),
            "parent": None, "max_model_len": 2048, "created": 1,
        }]}).encode(), request_url=f"{base_url}/v1/models", expected_served_model="any",
    )
    monkeypatch.setattr(serve_fingerprint, "query_models_endpoint_binding", lambda *a, **kw: models)
    manifest = {"schema": serve_fingerprint.MANIFEST_SCHEMA, "served_model_name": "any",
                "processes": [{"pid": 27}], "models_endpoint_binding": models,
                "listener_binding": {"launch_port": 8000, "listeners": [{**row, "pids": [27]}]}}

    manifest_path = tmp_path / "serve.json"
    manifest_path.write_text(json.dumps(manifest))
    def validate(root, *, check_view=False):
        if check_view:
            view.check_unchanged()
        return serve_checkpoint.main([
            "validate", "--base-url", base_url, "--model-name", "any",
            "--artifact-dir", str(root), "--shipcard", str(root / "shipcard.json"),
            "--serve-manifest", str(manifest_path),
        ])

    try:
        yield first, second, validate, manifest_path, binding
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


def test_live_binding_refuses_valid_stats_for_different_checkpoint(served_checkpoint, monkeypatch, capsys):
    first, second, validate, manifest_path, binding = served_checkpoint
    assert validate(first) == 0
    manifest = json.loads(manifest_path.read_bytes())
    with shipcard.open_verified_load_view(second) as other:
        other_binding = serve_checkpoint.checkpoint_load_binding(other, binding["vllm_argv"][3:])
        for key in ("load_view_root", "load_view_dir_identity", "stat_sha256", "vllm_argv"):
            binding[key] = other_binding[key]
        models = serve_fingerprint.models_endpoint_binding_from_bytes(
            json.dumps({"object": "list", "data": [{
                **manifest["models_endpoint_binding"]["model"], "root": str(other.path), "created": 1,
            }]}).encode(),
            request_url="http://127.0.0.1:8000/v1/models", expected_served_model="any",
        )
        manifest["models_endpoint_binding"] = models
        manifest_path.write_text(json.dumps(manifest))
        monkeypatch.setattr(serve_fingerprint, "query_models_endpoint_binding", lambda *a, **kw: models)
        assert validate(first) == 1
    assert "live load view content differs" in capsys.readouterr().err
    assert shipcard.load_shipcard(first / "shipcard.json")["slots"]["ship_gate"] is None


@pytest.mark.parametrize(("proxy_name", "redirect"), [
    ("HTTP_PROXY", 0), ("http_proxy", 0), ("http_proxy", 301), ("http_proxy", 302),
    ("http_proxy", 307), ("http_proxy", 308),
])
def test_fingerprint_and_quality_requests_use_direct_loopback(monkeypatch, proxy_name, redirect):
    paths = []

    class LocalServer(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            if self.path.startswith("/") and self.path != "/other" and redirect:
                self.send_response(redirect)
                self.send_header("Location", base_url + "/other")
            else:
                self.send_response(200 if self.path.startswith("/") else 502)
            self.end_headers()
            self.wfile.write(b'{"direct": true}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.do_GET()

    for name in ("HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy", "REQUEST_METHOD"):
        monkeypatch.delenv(name, raising=False)
    with HTTPServer(("127.0.0.1", 0), LocalServer) as server:
        base_url = f"http://localhost:{server.server_port}"
        monkeypatch.setenv(proxy_name, f"http://127.0.0.1:{server.server_port}")
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            fetch = serve_fingerprint._fetch_models_endpoint_bytes
            if redirect:
                with pytest.raises(ValueError, match="refused an HTTP redirect"):
                    fetch(base_url)
                assert not vqm._health_ok(base_url)
                with pytest.raises(HTTPError, match="refused an HTTP redirect"):
                    vqm._get_text(base_url + "/metrics")
                with pytest.raises(HTTPError, match="refused an HTTP redirect"):
                    vqm._post_json(base_url + "/v1/completions", {"prompt": "fixture"})
            else:
                assert fetch(base_url) == (base_url + "/v1/models", b'{"direct": true}')
                assert vqm._health_ok(base_url)
                assert vqm._get_text(base_url + "/metrics") == '{"direct": true}'
                assert vqm._post_json(base_url + "/v1/completions", {"prompt": "fixture"}) == {"direct": True}
        finally:
            server.shutdown()
            worker.join()
    assert paths == ["/v1/models", "/health", "/metrics", "/v1/completions"]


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
            }]}).encode(), request_url=manifest["models_endpoint_binding"]["request_url"], expected_served_model="any",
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
    "--lora-modules+=fixture", "--spec-model=fixture", "-sc={}", "--model-impl=fixture",
    "--override-generation-config={}", "--chat-template=fixture", "--quantization-param-path=fixture",
    "@args.txt", "--unknown", "extra-positional", "--enforce-eag", "--runner=fixture",
])
def test_launcher_refuses_additional_load_overrides(tmp_path, override, capsys):
    with pytest.raises(SystemExit) as exc:
        serve_checkpoint.main([str(tmp_path / "missing"), override])
    assert exc.value.code == 2
    assert "allowlisted flags" in capsys.readouterr().err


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
    monkeypatch.setattr(serve_fingerprint, "_proc_pids", lambda **_: [27, 28])
    assert validate(first) == 0

    def environment(pid):
        values = {serve_checkpoint.CHECKPOINT_LOAD_ENV: json.dumps(binding)}
        if pid == 28:
            values["VLLM_MODEL_REDIRECT_PATH"] = "fixture"
        return values

    monkeypatch.setattr(serve_fingerprint, "_read_process_environment", environment)
    assert validate(first) == 1
    assert shipcard.load_shipcard(first / "shipcard.json")["slots"]["ship_gate"] is None


@pytest.mark.parametrize("change", ["flag", "model", "new worker", "replaced worker", "listener owner"])
def test_live_binding_refuses_changed_launch_or_process_membership(served_checkpoint, monkeypatch, capsys, change):
    first, second, validate, manifest_path, binding = served_checkpoint
    assert validate(first) == 0
    if change in {"flag", "model"}:
        argv = binding["vllm_argv"].copy()
        if change == "flag":
            argv.append("--model-impl=fixture")
        else:
            argv[2] = str(second)
        monkeypatch.setattr(serve_fingerprint, "_read_cmdline", lambda _: argv)
        reason = "serve argv differs"
    elif change == "listener owner":
        monkeypatch.setattr(serve_fingerprint, "_proc_pids", lambda **_: [27, 29])
        monkeypatch.setattr(serve_fingerprint, "_process_socket_inodes", lambda pids, **_: ({"10": {29} & set(pids)}, []))
        reason = "live TCP listener owners differ"
    else:
        if change == "replaced worker":
            manifest = json.loads(manifest_path.read_bytes())
            manifest["processes"].append({"pid": 28})
            manifest_path.write_text(json.dumps(manifest))
        monkeypatch.setattr(serve_fingerprint, "_proc_pids", lambda **_: [27, 29])
        reason = "serving process set differs"
    assert validate(first) == 1
    assert reason in capsys.readouterr().err
    assert shipcard.load_shipcard(first / "shipcard.json")["slots"]["ship_gate"] is None


@pytest.mark.parametrize("equals", [False, True])
@pytest.mark.parametrize("backend", ["mp", "uni", "ray", "unknown"])
def test_backend_must_be_local_at_launch_and_live(served_checkpoint, monkeypatch, capsys, equals, backend):
    first, _, validate, _, binding = served_checkpoint
    flag = "--distributed-executor-backend"
    options = [f"{flag}={backend}"] if equals else [flag, backend]
    binding["vllm_argv"][-2:] = options
    launches = []
    monkeypatch.setattr(serve_checkpoint, "_serve", lambda root, args, env: launches.append(args) or 0)
    if backend in {"mp", "uni"}:
        assert serve_checkpoint.main([str(first), *options]) == 0
        assert launches == [options]
        assert validate(first) == 0
    else:
        with pytest.raises(SystemExit) as exc:
            serve_checkpoint.main([str(first), *options])
        assert exc.value.code == 2 and not launches
        assert "requires a local backend" in capsys.readouterr().err
        assert validate(first) == 1
        assert "requires a local backend" in capsys.readouterr().err


def test_live_binding_requires_explicit_backend(served_checkpoint, capsys):
    first, _, validate, _, binding = served_checkpoint
    del binding["vllm_argv"][-2:]
    assert validate(first) == 1
    assert "no explicit local executor backend" in capsys.readouterr().err


def test_live_binding_and_first_view_survive_second_view(served_checkpoint, monkeypatch):
    first, _, validate, _, binding = served_checkpoint
    shard = first / "model.safetensors"
    before = shard.stat()
    update = shipcard.IncrementalSha256.update
    overlapping_views = []

    def overlap(digest, chunk):
        update(digest, chunk)
        if chunk == b"AAAA" and not overlapping_views:
            overlapping_views.append(Path(binding["load_view_root"]))
            with shipcard.open_verified_load_view(first) as nested:
                assert (nested.path / shard.name).read_bytes() == b"AAAA"
                overlapping_views.append(nested.path)
            assert not nested.path.exists()

    monkeypatch.setattr(shipcard.IncrementalSha256, "update", overlap)
    with shipcard.open_verified_load_view(first) as other:
        assert other.path not in overlapping_views
        assert (other.path / shard.name).read_bytes() == b"AAAA"
    assert len(overlapping_views) == 2
    after = shard.stat()
    assert after.st_nlink == before.st_nlink
    assert after.st_ctime_ns == before.st_ctime_ns
    assert after.st_mtime_ns == before.st_mtime_ns
    assert validate(first, check_view=True) == 0


def test_original_mtime_does_not_hide_changed_load_bytes(served_checkpoint):
    first, _, validate, _, _ = served_checkpoint
    shard = first / "model.safetensors"
    old = shard.stat()
    shard.write_bytes(b"ZZZZ")
    os.utime(shard, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert shard.stat().st_mtime_ns == old.st_mtime_ns
    with pytest.raises(ValueError, match="load files changed"):
        validate(first, check_view=True)
    assert validate(first) == 1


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
    (root / ".shipcard.note.json").write_text("{}")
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
            assert argv[:2] == ["vllm", "serve"]
            assert argv[3:] == [*flags, "--distributed-executor-backend", "mp"]
            assert "VLLM_MODEL_REDIRECT_PATH" not in env
            binding = json.loads(env[serve_checkpoint.CHECKPOINT_LOAD_ENV])
            assert binding["load_view_root"] == str(self.path)
            assert binding["vllm_argv"] == argv
            info = self.path.stat()
            assert binding["load_view_dir_identity"] == {"device": info.st_dev, "inode": info.st_ino}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def wait(self):
            assert self.path != root
            assert stat.S_IMODE(self.path.stat().st_mode) == 0o500
            assert stat.S_IMODE((self.path / "tokenizer").stat().st_mode) == 0o500
            assert stat.S_IMODE((self.path / "model.safetensors").stat().st_mode) == 0o400
            assert not os.path.samefile(self.path / "model.safetensors", root / "model.safetensors")
            assert (self.path / "tokenizer" / "config.json").read_text() == '{"name":"fixture"}'
            assert {p.name for p in self.path.iterdir()} == {
                "config.json", "model.safetensors", "tokenizer", ".shipcard.note.json",
                shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME,
            }
            if signum is None:
                return 0
            signal.raise_signal(signum)
            return -signum

    monkeypatch.setattr(serve_checkpoint.subprocess, "Popen", Process)
    assert serve_checkpoint.main([str(root), *flags]) == (128 + signum if signum else 0)
    assert signals == ([(Process.pid, signum)] if signum else [])
    assert len(view_paths) == 1 and not view_paths[0].parent.exists()


@pytest.mark.parametrize("mode", [0o700, 0o755, 0o1777, 0o770, 0o775, 0o777])
def test_load_view_requires_protected_ancestors(tmp_path, monkeypatch, mode):
    root, outer = tmp_path / "checkpoint", tmp_path / "outer"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"fixture")
    outer.mkdir()
    parent = outer / "views"
    parent.mkdir(mode=0o700)
    outer.chmod(mode)
    monkeypatch.setenv("PQ_LOAD_VIEW_DIR", str(parent))
    if mode & 0o022 and not mode & stat.S_ISVTX:
        with pytest.raises(ValueError, match="unsafe rename.*PQ_LOAD_VIEW_DIR"):
            with shipcard.open_verified_load_view(root):
                pytest.fail("view under unsafe ancestor")
    else:
        # Exercise a sticky directory as the immediate parent of a private guard.
        monkeypatch.setenv("PQ_LOAD_VIEW_DIR", str(outer))
        with shipcard.open_verified_load_view(root) as view:
            assert view.path.parent.parent == outer
            assert stat.S_IMODE(view.path.parent.stat().st_mode) == 0o700
            assert stat.S_IMODE(view.path.stat().st_mode) == 0o500
            assert not os.path.samefile(view.path / "model.safetensors", root / "model.safetensors")
            assert shipcard.load_view_stat_sha256(view.path, view.snapshot["root_identity"]) == view.stat_sha256


def test_live_view_rechecks_ancestor_mode(served_checkpoint, capsys):
    first, _, validate, _, _ = served_checkpoint
    assert validate(first) == 0
    first.parent.chmod(0o777)
    try:
        assert validate(first) == 1
        assert "unsafe rename" in capsys.readouterr().err
    finally:
        first.parent.chmod(0o700)


def test_load_view_copies_across_devices_with_buffered_fallback(tmp_path, monkeypatch):
    root, parent = tmp_path / "checkpoint", tmp_path / "views"
    root.mkdir()
    parent.mkdir(mode=0o700)
    (root / "model.safetensors").write_bytes(b"fixture")
    monkeypatch.setenv("PQ_LOAD_VIEW_DIR", str(parent))
    open_dir = shipcard._open_artifact_directory
    copy_range = os.copy_file_range
    copies = []
    destination_opened = False

    def open_cross_device(path):
        nonlocal destination_opened
        fd, identity = open_dir(path)
        if path.name == "view" and not destination_opened:
            identity["device"] += 1
            destination_opened = True
        return fd, identity

    def copy_then_refuse(src, dst, size):
        copies.append(size)
        if len(copies) == 1:
            return copy_range(src, dst, 2)
        raise OSError(errno.EXDEV, "cross-device copy")

    with monkeypatch.context() as patch:
        patch.setattr(shipcard, "_open_artifact_directory", open_cross_device)
        patch.setattr(shipcard.fcntl, "ioctl", lambda *args: pytest.fail("cross-device reflink"))
        patch.setattr(os, "copy_file_range", copy_then_refuse)

        with shipcard.open_verified_load_view(root) as view:
            assert view.path.parent.parent == parent
            assert (view.path / "model.safetensors").read_bytes() == b"fixture"
            assert not os.path.samefile(view.path / "model.safetensors", root / "model.safetensors")
    assert copies == [7, 5]
    assert not list(parent.iterdir())


@pytest.mark.parametrize(("superblock", "nested"), [("ro", False), ("rw", False), ("ro", True)])
def test_load_view_distinguishes_read_only_superblock_from_bind_mount(tmp_path, monkeypatch, superblock, nested):
    root = tmp_path / "model mount\twith\nback\\slash"
    root.mkdir(mode=0o755)
    (root / "model.safetensors").write_bytes(b"fixture")
    mountinfo = tmp_path / "mountinfo"
    encoded = os.fsencode(tmp_path) + br"/model\040mount\011with\012back\134slash"
    mount_rows = b"50 30 8:1 /source " + encoded + b" ro - ext4 /dev/sda " + superblock.encode() + b"\n"
    if nested:
        (root / "subdir").mkdir()
        (root / "subdir/tokenizer.json").write_text('{"fixture": 1}')
        mount_rows += b"51 50 8:2 / " + encoded + b"/subdir rw - ext4 /dev/sdb rw\n"
    mountinfo.write_bytes(mount_rows)
    monkeypatch.setattr(shipcard, "MOUNTINFO_PATH", mountinfo)
    original_fstatvfs = os.fstatvfs
    root_stat = root.stat()
    def mount_flags(fd):
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) == (root_stat.st_dev, root_stat.st_ino):
            return SimpleNamespace(f_flag=os.ST_RDONLY)
        return original_fstatvfs(fd)
    monkeypatch.setattr(os, "fstatvfs", mount_flags)
    staging = tmp_path / "staging"
    staging.mkdir(mode=0o700)
    monkeypatch.delenv("PQ_LOAD_VIEW_DIR", raising=False)
    monkeypatch.setattr(shipcard, "gettempdir", lambda: str(staging))
    if superblock == "rw" or nested:
        with pytest.raises(ValueError, match="load files changed"):
            with shipcard.open_verified_load_view(root) as view:
                assert view.path.is_relative_to(staging)
                assert stat.S_IMODE(view.path.parent.stat().st_mode) == 0o700
                relative = "subdir/tokenizer.json" if nested else "model.safetensors"
                source, loaded = root / relative, view.path / relative
                expected = source.read_bytes()
                assert (source.stat().st_dev, source.stat().st_ino) != (loaded.stat().st_dev, loaded.stat().st_ino)
                source.write_bytes(b"new fixture bytes")
                assert loaded.read_bytes() == expected
        assert not list(staging.iterdir())
        return
    with shipcard.open_verified_load_view(root) as view:
        assert view.path == root
        assert shipcard.load_view_stat_sha256(root, view.snapshot["root_identity"]) == view.stat_sha256
    with pytest.raises(ValueError, match="load files changed"):
        with shipcard.open_verified_load_view(root):
            stamp = root.stat()
            entry = root / "tokenizer.json"
            entry.write_text("{}")
            entry.unlink()
            os.utime(root, ns=(stamp.st_atime_ns, stamp.st_mtime_ns - 1_000_000_000))
    tmp_path.chmod(0o777)
    try:
        with pytest.raises(ValueError, match="unsafe rename"):
            with shipcard.open_verified_load_view(root):
                pytest.fail("read-only mount under unsafe ancestor")
    finally:
        tmp_path.chmod(0o700)


def test_launcher_forwards_sigterm_to_real_child_and_removes_view(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"fixture")
    entry = tmp_path / "vllm"
    entry.write_text(f"#!{sys.executable}\nimport json, os, signal, sys\n"
                     "print(json.dumps([os.getpid(), sys.argv[2]]), flush=True)\nsignal.pause()\n")
    entry.chmod(0o700)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "PQ_LOAD_VIEW_DIR": str(tmp_path)}
    with subprocess.Popen([sys.executable, "-m", "prismaquant.serve_checkpoint", str(root)],
                          env=env, stdout=subprocess.PIPE, text=True) as launch:
        child = None
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(launch.stdout, selectors.EVENT_READ)
                assert ready.select(timeout=20), "child did not publish the view path"
            child, path = json.loads(launch.stdout.readline())
            guard = Path(path).parent
            assert guard.is_dir()
            assert (Path(path) / "model.safetensors").read_bytes() == b"fixture"
            launch.terminate()
            assert launch.wait(timeout=20) == 128 + signal.SIGTERM
            assert not guard.exists()
        finally:
            if launch.poll() is None:
                launch.terminate()
                if child is not None:
                    with suppress(ProcessLookupError):
                        os.killpg(child, signal.SIGKILL)
                try:
                    launch.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    launch.kill()


def test_live_binding_refuses_in_place_view_mutation(served_checkpoint, capsys):
    first, _, validate, _, binding = served_checkpoint
    assert validate(first) == 0
    capsys.readouterr()
    config = Path(binding["load_view_root"]) / "config.json"
    config.chmod(0o600)
    config.write_text('{"changed": true}')
    config.chmod(0o400)
    assert validate(first) == 1
    assert "live load view file stats differ" in capsys.readouterr().err
