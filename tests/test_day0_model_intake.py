"""The day-zero tool reads source metadata and never promotes its draft."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

import pytest

from test_footprint import _write_safetensors
from prismaquant import day0_model_intake as intake
from prismaquant.model_profiles.structure import ModelStructureSpec

ROOT = Path(__file__).resolve().parents[1]
REVISION = "1" * 40


def checkpoint(root, *, wrapper=False, indexed=False, unknown=False):
    root.mkdir()
    prefix = "model.language_model" if wrapper else "model"
    config = {
        "model_type": "future_model" if unknown else ("qwen3_5_moe" if wrapper else "qwen3"),
        "architectures": ["FutureForCausalLM" if unknown else (
            "Qwen3_5MoeForConditionalGeneration" if wrapper else "Qwen3ForCausalLM")],
        "num_hidden_layers": 2, "hidden_size": 4, "vocab_size": 8,
        "num_attention_heads": 2, "num_key_value_heads": 2,
        "intermediate_size": 6,
    }
    if wrapper:
        config = {"model_type": config["model_type"], "architectures": config["architectures"],
                  "text_config": config}
    (root / "config.json").write_text(json.dumps(config))
    tensors = {f"{prefix}.embed_tokens.weight": ("BF16", [8, 4]),
               "lm_head.weight": ("BF16", [8, 4])}
    for layer in range(2):
        tensors[f"{prefix}.layers.{layer}.self_attn.q_proj.weight"] = ("BF16", [4, 4])
        if wrapper:
            tensors[f"{prefix}.layers.{layer}.mlp.experts.0.gate_proj.weight"] = ("BF16", [6, 4])
    _write_safetensors(root / "model.safetensors", tensors)
    if indexed:
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in tensors}}))
    return config, tensors


def cli(*args, capsys=None):
    argv = list(map(str, args))
    if capsys is None:
        return subprocess.run([sys.executable, str(ROOT / "tools/day0_model_intake.py"), *argv],
                              cwd=ROOT, text=True, capture_output=True, timeout=60)
    return subprocess.CompletedProcess(argv, intake.main(argv), *capsys.readouterr())


def _index(root, keys, total=None):
    path = root / "model.safetensors.index.json"
    path.write_text(json.dumps({"metadata": {} if total is None else {"total_size": total}, "weight_map": keys}))
    return path


def _fp8_source(root, total):
    config, _ = checkpoint(root, unknown=True)
    config.update(torch_dtype="bfloat16", quantization_config={"quant_method": "fp8", "weight_block_size": [4, 4]})
    (root / "config.json").write_text(json.dumps(config))
    shards = [root / "model.safetensors", root / "second.safetensors"]
    owners = {}
    for i, path in enumerate(shards):
        name = f"model.layers.{i}.mlp.up_proj.weight"
        rows = {name: ("F8_E4M3", [4, 4]), name + "_scale_inv": ("F32", [1, 1])}
        if not i:
            rows.update({"model.norm.weight": ("BF16", [4]), "model.layers.0.gate.bias": ("F32", [2])})
        _write_safetensors(path, rows)
        owners.update(dict.fromkeys(rows, path.name))
    index = _index(root, owners, total)
    pins = {"index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            "shard_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards}}
    return index, shards, pins


def test_fp8_size_convention_requires_exact_index_and_shards(tmp_path, capsys):
    root, out = tmp_path / "source", tmp_path / "out"
    index, shards, pins = _fp8_source(root, 80)
    manifest = tmp_path / "pins.json"
    manifest.write_text(json.dumps(pins))
    args = ["--checkpoint", root, "--output", out]
    refused = cli(*args, capsys=capsys)
    assert refused.returncode == 1 and "total_size" in refused.stderr and not out.exists()
    run = cli(*args, "--bf16-size-manifest", manifest, capsys=capsys)
    assert run.returncode == 0, run.stderr
    source = json.loads((out / "intake.json").read_text())["source"]
    assert source["declared_total_size"] == source["logical_bytes"] == 80
    assert source["physical_payload_bytes"] == 56
    assert source["physical_file_bytes"] == sum(p.stat().st_size for p in shards)
    assert source["size_basis"] == "bf16_all_elements"
    assert source["index_sha256"] == pins["index_sha256"]
    assert source["shard_sha256"] == pins["shard_sha256"]
    assert json.loads(index.read_bytes())["metadata"]["total_size"] == 80


@pytest.mark.parametrize("change,error", [
    ("stale_index", "index_sha256"), ("missing_pin", "shard_sha256"),
    ("corrupt", "SHA-256"), ("wrong_total", "total_size"), ("truncated", "data span"),
])
def test_fp8_size_exception_cannot_hide_corruption(tmp_path, change, error):
    root = tmp_path / "source"
    index, shards, pins = _fp8_source(root, 79 if change == "wrong_total" else 80)
    last = shards[-1]
    if change == "stale_index":
        index.write_bytes(index.read_bytes() + b" ")
    elif change == "missing_pin":
        del pins["shard_sha256"][last.name]
    elif change == "corrupt":
        last.write_bytes(last.read_bytes()[:-1] + b"\x01")
    elif change == "truncated":
        last.write_bytes(last.read_bytes()[:-1])
        pins["shard_sha256"][last.name] = hashlib.sha256(last.read_bytes()).hexdigest()
    manifest = tmp_path / "pins.json"
    manifest.write_text(json.dumps(pins))
    with pytest.raises(ValueError, match=error):
        intake.inspect_checkpoint(root, bf16_size_manifest=manifest)


def test_fp8_physical_size_and_partial_index(tmp_path):
    root = tmp_path / "source"
    _, shards, _ = _fp8_source(root, 56)
    _, report = intake.inspect_checkpoint(root)
    assert report["source"]["physical_payload_bytes"] == report["source"]["declared_total_size"] == 56
    assert report["source"]["logical_bytes"] == 80
    shards[-1].unlink()
    _, report = intake.inspect_checkpoint(root, metadata_only=True)
    source = report["source"]
    assert source["headers_read"] == 1 and source["declared_total_size"] == 56
    assert source["physical_payload_bytes"] is source["physical_file_bytes"] is source["logical_bytes"] is None
    assert source["size_basis"] == "unverified"


def test_declared_nextn_and_modalities_do_not_extend_the_decoder(tmp_path):
    config = {"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
              "num_hidden_layers": 61, "num_nextn_predict_layers": 1, "hidden_size": 4, "vocab_size": 8}
    (tmp_path / "config.json").write_text(json.dumps(config))
    keys = {f"model.layers.{i}.mlp.up_proj.weight": "a.safetensors" for i in range(62)}
    keys["model.layers.61.shared_head.head.weight"] = "b.safetensors"
    _index(tmp_path, keys, 1369062772000)
    draft, report = intake.inspect_checkpoint(tmp_path, metadata_only=True)
    assert draft["shard_regexes"]["body_layer_prefix"] == "model.layers"
    assert report["layer_indices"]["body"] == {"model.layers": list(range(61))}
    assert report["layer_indices"]["draft"] == {"model.layers": [61]}
    assert report["source"]["headers_read"] == 0 and report["source"]["logical_bytes"] is None
    assert not draft["supported_lanes"] and not report["native_serving_qualified"]
    config["num_nextn_predict_layers"] = 0
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="num_hidden_layers"):
        intake.inspect_checkpoint(tmp_path, metadata_only=True)


def test_unknown_multimodal_prefixes_do_not_mask_decoder_gaps(tmp_path):
    config = {"model_type": "future_vlm", "architectures": ["FutureForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 3, "hidden_size": 4, "vocab_size": 8}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    body = "model.language_model.layers"
    keys = {f"{body}.{i}.weight": "a.safetensors" for i in range(3)}
    for prefix in ("vision_model.encoder.layers", "model.audio_tower.layers", "mtp.layers"):
        keys[f"{prefix}.2.weight"] = "b.safetensors"
    _index(tmp_path, keys)
    draft, report = intake.inspect_checkpoint(tmp_path, metadata_only=True)
    assert draft["shard_regexes"]["body_layer_prefix"] == body
    assert report["layer_indices"] == {"body": {body: [0, 1, 2]}, "draft": {"mtp.layers": [2]},
                                       "vision": {"vision_model.encoder.layers": [2]},
                                       "audio": {"model.audio_tower.layers": [2]}}
    _index(tmp_path, {**keys, "visionary.layers.0.weight": "b.safetensors"})
    with pytest.raises(ValueError, match="prefixes"):
        intake.inspect_checkpoint(tmp_path, metadata_only=True)
    keys[f"{body}.3.weight"] = keys.pop(f"{body}.2.weight")
    _index(tmp_path, keys)
    with pytest.raises(ValueError, match="num_hidden_layers"):
        intake.inspect_checkpoint(tmp_path, metadata_only=True)


@pytest.mark.parametrize("count", [1, 32])
def test_one_header_read_and_linear_shard_ownership(tmp_path, monkeypatch, count):
    root = tmp_path / "source"
    checkpoint(root, unknown=True)
    owners, opens, comparisons = {}, [], []
    for n in range(count):
        path = root / (f"{n}.safetensors" if n else "model.safetensors")
        rows = {f"model.layers.{i}.part{n}.weight": ("BF16", [4, 4]) for i in range(2)}
        owners.update(dict.fromkeys(rows, path.name))
        _write_safetensors(path, rows)
    if count > 1:
        _index(root, owners, 2048)
    original_open, loads = Path.open, json.loads

    class Owner(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            comparisons.append(self)
            return super().__eq__(other)

    def track_owners(*args, **kwargs):
        doc = loads(*args, **kwargs)
        if isinstance(doc, dict) and "weight_map" in doc:
            doc["weight_map"] = {k: Owner(v) for k, v in doc["weight_map"].items()}
        return doc

    def track_open(path, *args, **kwargs):
        if path.parent == root and path.name != "config.json":
            opens.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    monkeypatch.setattr(json, "loads", track_owners)
    _, report = intake.inspect_checkpoint(root)
    assert report["source"]["tensors"] == 2 * count
    assert report["source"]["physical_payload_bytes"] == 64 * count
    assert sorted(opens) == sorted(set(owners.values()) | ({"model.safetensors.index.json"} if count > 1 else set()))
    if count > 1:
        assert 0 < len(comparisons) <= 8 * len(owners)


@pytest.mark.parametrize("wrapper,indexed,profile", [(False, False, "qwen3"), (True, True, "qwen3_5")])
def test_real_cli_two_layouts(tmp_path, wrapper, indexed, profile, capsys):
    root = tmp_path / "source"
    _, tensors = checkpoint(root, wrapper=wrapper, indexed=indexed)
    out = tmp_path / "out"
    run = cli("--checkpoint", root, "--output", out, capsys=None if wrapper else capsys)
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads((out / "intake.json").read_text())
    draft = json.loads((out / "structure.draft.json").read_text())
    assert ModelStructureSpec.from_dict(draft).match.claims(report["model_type"], report["architectures"])
    assert draft["supported_lanes"] == []
    assert report["profile"] == profile
    assert report["profile_registered"] is True
    assert report["native_serving_qualified"] is False
    assert report["source"]["tensors"] == len(tensors)
    assert report["dimensions"] == {"layers": 2, "hidden_size": 4, "vocab_size": 8}
    assert draft["shard_regexes"]["body_layer_prefix"] == (
        "model.language_model.layers" if wrapper else "model.layers")
    assert report["bf16_tp2"]["status"] == "not_requested"
    assert not report["unsupported_module_kinds"]
    assert "vllm" not in report["runtime_checks_executed"]


def test_unknown_profile_and_unknown_tensor_are_not_supported(tmp_path, capsys):
    root = tmp_path / "source"
    checkpoint(root, unknown=True)
    out = tmp_path / "out"
    run = cli("--checkpoint", root, "--output", out, capsys=capsys)
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads((out / "intake.json").read_text())
    assert report["profile"] == "default"
    assert report["profile_registered"] is False
    assert report["native_serving_qualified"] is False
    assert any(row["kind"] == "unregistered_architecture" for row in report["unsupported_module_kinds"])
    assert not ModelStructureSpec.from_dict(json.loads((out / "structure.draft.json").read_text())).supported_lanes


def test_unclassified_module_kind_is_explicit(tmp_path, capsys):
    root = tmp_path / "source"
    _, tensors = checkpoint(root)
    tensors["model.layers.0.custom.weight"] = ("BF16", [2, 4, 4])
    _write_safetensors(root / "model.safetensors", tensors)
    run = cli("--checkpoint", root, "--output", tmp_path / "out", capsys=capsys)
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads((tmp_path / "out/intake.json").read_text())
    assert any(row["tensor"] == "model.layers.0.custom.weight" and row["kind"] == "unclassified_parameter"
               for row in report["unsupported_module_kinds"])


@pytest.mark.parametrize("change,error", [
    ("layer_count", "num_hidden_layers"), ("hidden", "hidden_size"),
    ("vocab", "vocab_size"), ("architectures", "architectures"),
    ("duplicate_config", "duplicate"), ("index_roster", "roster"),
    ("unsafe_index", "shard name"), ("missing_shard", "missing"),
])
def test_inconsistent_source_refuses_before_runtime(tmp_path, capsys, change, error):
    from prismaquant import day0_model_intake

    root = tmp_path / "source"
    config, tensors = checkpoint(root, indexed=True)
    if change in {"layer_count", "hidden", "vocab", "architectures"}:
        field, value = {"layer_count": ("num_hidden_layers", 3), "hidden": ("hidden_size", 5),
                        "vocab": ("vocab_size", 9), "architectures": ("architectures", "not-a-list")}[change]
        config[field] = value
        (root / "config.json").write_text(json.dumps(config))
    elif change == "duplicate_config":
        (root / "config.json").write_text('{"model_type":"qwen3","model_type":"bad"}')
    elif change == "index_roster":
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {**{name: "model.safetensors" for name in tensors}, "ghost": "model.safetensors"}}))
    elif change == "unsafe_index":
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "../bad"}}))
    else:
        (root / "model.safetensors").unlink()
    out = tmp_path / "out"
    with patch.object(day0_model_intake.subprocess, "run") as launch:
        run = cli("--checkpoint", root, "--output", out, "--bf16-tp2",
                  "--runtime-image", "image:explicit", "--runtime-gpus", "all", capsys=capsys)
    launch.assert_not_called()
    assert run.returncode != 0
    assert error in run.stderr + run.stdout
    assert not out.exists()
    assert "docker" not in run.stderr.lower()


def test_intake_refuses_non_object_text_config(tmp_path, capsys):
    root = tmp_path / "source"
    config, _ = checkpoint(root, wrapper=True)
    config["text_config"] = []
    (root / "config.json").write_text(json.dumps(config))
    out = tmp_path / "out"
    run = cli("--checkpoint", root, "--output", out, capsys=capsys)
    assert run.returncode == 1, run.stderr + run.stdout
    assert "config.text_config must be an object" in run.stderr
    assert not out.exists()


def test_cpu_preflight_uses_real_tp2_entry_point(tmp_path, capsys):
    root = tmp_path / "source"
    checkpoint(root)
    (root / "tokenizer-compat").mkdir()
    out = tmp_path / "out"
    run = cli("--checkpoint", root, "--output", out, "--bf16-tp2-preflight",
              "--runtime-image", "image:explicit", "--runtime-gpus", "all",
              "--tokenizer-subdir", "tokenizer-compat", capsys=capsys)
    assert run.returncode == 0, run.stderr + run.stdout
    report = json.loads((out / "intake.json").read_text())
    check = report["bf16_tp2"]
    assert check["status"] == "cpu_preflight_only"
    assert check["command"][0] == "docker"
    command = check["command"]
    assert command[command.index("--tensor-parallel-size") + 1] == "2"
    assert command[command.index("--dtype") + 1] == "bfloat16"
    assert "/source/tools/vllm_prompt_smoke.py" in command
    assert check["preflight"]["llm_kwargs"]["trust_remote_code"] is False
    assert check["preflight"]["llm_kwargs"]["tokenizer"] == "/model/tokenizer-compat"
    assert report["native_serving_qualified"] is False


@pytest.fixture
def hub(tmp_path):
    source = tmp_path / "hub_source"
    config, _ = checkpoint(source, indexed=True)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append((self.command, self.path))
            names = ["config.json", "model.safetensors.index.json", "model.safetensors"]
            if "/tree/" in self.path:
                payload = json.dumps([{"type": "file", "path": name, "size": (source / name).stat().st_size,
                                       "oid": "2" * 40} for name in names]).encode()
            elif self.path.startswith("/api/models/"):
                payload = json.dumps({"id": "test/small", "sha": REVISION,
                                      "siblings": [{"rfilename": name} for name in names]}).encode()
            else:
                file = source / self.path.rsplit("/", 1)[-1]
                if not file.is_file():
                    self.send_error(404)
                    return
                payload = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"' + "2" * 64 + '"')
            self.send_header("X-Repo-Commit", REVISION)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(payload)

        do_HEAD = do_GET

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield source, config, requests, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("bad", [False, True])
def test_real_metadata_download_stops_before_weights(tmp_path, hub, bad, capsys):
    source, config, requests, endpoint = hub
    out = tmp_path / "out"
    args = ["--model-id", "test/small", "--revision", REVISION, "--download-dir", tmp_path / "download",
            "--hub-endpoint", endpoint, "--output", out]
    if bad:
        config["num_hidden_layers"] = 3
        (source / "config.json").write_text(json.dumps(config))
        args += ["--bf16-tp2", "--runtime-image", "image:explicit", "--runtime-gpus", "all"]
    run = cli(*args, capsys=capsys if bad else None)
    assert run.returncode == (1 if bad else 0), run.stderr + run.stdout
    assert any(method == "GET" and path.endswith("config.json") for method, path in requests)
    assert not any(path.endswith("model.safetensors") for _, path in requests)
    if bad:
        assert "num_hidden_layers" in run.stderr
        assert not out.exists()
    else:
        report = json.loads((out / "intake.json").read_text())
        assert report["source"]["scope"] == "index_only"
        assert report["source"]["headers_read"] == 0
        assert report["revision"] == REVISION


def test_remote_revision_and_runtime_inputs_refuse_before_download(tmp_path, hub, capsys):
    _, _, requests, endpoint = hub
    args = ["--model-id", "test/small", "--hub-endpoint", endpoint,
            "--download-dir", tmp_path / "download", "--output", tmp_path / "out"]
    for revision, mode, reason in [("main", [], "revision"), (REVISION, ["--bf16-tp2"], "runtime-image")]:
        with pytest.raises(SystemExit) as exited:
            cli(*args, "--revision", revision, *mode, capsys=capsys)
        assert exited.value.code != 0
        assert reason in capsys.readouterr().err
        assert not requests
