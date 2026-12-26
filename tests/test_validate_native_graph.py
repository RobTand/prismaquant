"""Native smoke observations never construct original equality-measurement evidence."""
import copy
import errno
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import sys
import tempfile
import types

import pytest

from prismaquant.digests import bytes_sha256hex
from prismaquant.shipcard import (
    _require_protected_path_chain, ensure_optional_slot, load_shipcard, open_shipcard, verify,
)
from tests.graph_receipt_fixtures import graph_fixture


@pytest.fixture
def protected_tmp(tmp_path):
    try:
        _require_protected_path_chain(tmp_path)
    except ValueError:
        with tempfile.TemporaryDirectory(prefix="pq-lv-", dir="/tmp") as directory:
            root = Path(directory)
            root.chmod(0o700)
            _require_protected_path_chain(root)
            yield root
        return
    yield tmp_path


@pytest.fixture
def native_graph(protected_tmp, monkeypatch):
    tmp_path = protected_tmp
    from prismaquant import validate_native_export as native

    model = tmp_path / "native"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    (model / "model.safetensors").write_bytes(b"tiny native weights")
    open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    ensure_optional_slot(model / "shipcard.json", "native_export.graph")
    producer, _ = graph_fixture(model, tensor_parallel_size=1)
    scope = producer["metrics"]["serve_scope"]

    @dataclass
    class Compilation:
        mode: int = 3
        custom_ops: list = field(default_factory=lambda: ["all"])
        cudagraph_capture_sizes: list = field(default_factory=lambda: [1, 2])

    config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model=str(model), max_model_len=8448),
        scheduler_config=types.SimpleNamespace(max_num_seqs=4),
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, data_parallel_rank=0,
            nnodes=1, node_rank=0, placement_group=None,
        ),
        speculative_config=None, compilation_config=Compilation(),
        kernel_config=types.SimpleNamespace(ir_op_priority={"rms_norm": ["native"]}),
    )
    observed_ranks = [{"rank": 0, "tensor_parallel_size": 1,
                       "image": scope["image"], "fabric": "none",
                       "runtime_src_sha256": scope["runtime_src_sha256"],
                       "model_config_sha256": scope["model_config_sha256"]}]
    calls = []

    class Engine:
        llm_engine = types.SimpleNamespace(vllm_config=config)

        def __init__(self, **kwargs):
            calls.append(copy.deepcopy(kwargs))
            config.model_config.model = kwargs["model"]
            config.model_config.tokenizer = kwargs["model"]
            config.model_config.hf_config_path = None
            tp = kwargs["tensor_parallel_size"]
            config.parallel_config.tensor_parallel_size = tp
            config.parallel_config.world_size = config.parallel_config.local_world_size = tp
            config.parallel_config.distributed_executor_backend = kwargs["distributed_executor_backend"]
            spec = kwargs["speculative_config"]
            if spec is not None:
                draft = spec.get("model")
                method = spec.get("method", "draft_model")
                config.speculative_config = types.SimpleNamespace(
                    **{**spec, "method": "mtp" if method == "qwen3_5_mtp" else method},
                    target_model_config=config.model_config,
                    draft_model_config=types.SimpleNamespace(model=draft, tokenizer=kwargs["model"]) if draft else None,
                )
            else:
                config.speculative_config = None
            if "compilation_config" in kwargs:
                kwargs["compilation_config"]["mutated_by_engine"] = True

        def apply_model(self, observer):
            return copy.deepcopy(observed_ranks)

        def generate(self, prompts, params):
            return [types.SimpleNamespace(prompt=prompts[0],
                outputs=[types.SimpleNamespace(text="native output")])]

    module = types.ModuleType("vllm")
    module.LLM = Engine
    module.SamplingParams = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(native, "_graph_image", lambda: scope["image"], raising=False)
    monkeypatch.setattr(native, "_graph_runtime_source_sha256",
                        lambda: scope["runtime_src_sha256"], raising=False)
    args = types.SimpleNamespace(
        graph_receipt=producer["metrics"]["graph_receipt_path"],
        compilation_config='{"mode":3,"cudagraph_capture_sizes":[1,2]}',
        max_model_len=9000, max_num_seqs=8, tensor_parallel_size=1,
        gpu_memory_utilization=0.5, max_new_tokens=16, prompt="native prompt",
        shipcard=str(model / "shipcard.json"), route_sweep_out=None,
    )
    return native, args, model, config, observed_ranks, calls


@pytest.mark.parametrize(("name", "value"), [
    ("VLLM_MODEL_REDIRECT_PATH", "fixture"),
    ("VLLM_DISTRIBUTED_EXECUTOR_BACKEND", "ray"),
    ("RAY_ADDRESS", "auto"),
    ("RAY_HEAD_IP", "192.0.2.1"),
    ("RAY_PLACEMENT_GROUP_ID", "fixture"),
    ("VLLM_RAY_BUNDLE_INDICES", "0,1"),
    ("VLLM_DP_SIZE", "2"),
])
def test_native_smoke_refuses_load_environment(native_graph, monkeypatch, name, value):
    native, args, model, _, _, calls = native_graph
    monkeypatch.setenv(name, value)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert not result["passed"] and not calls
    assert name in result["detail"]


@pytest.mark.parametrize(("tp", "backend"), [(1, "uni"), (2, "mp")])
def test_native_smoke_requests_local_executor(native_graph, tp, backend):
    native, args, model, _, _, calls = native_graph
    args.tensor_parallel_size = tp
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert result["passed"], result
    assert calls[0]["distributed_executor_backend"] == backend


def test_native_smoke_refuses_external_draft(native_graph):
    native, args, model, _, _, calls = native_graph
    result = native._run_arm(args, model, {"model": str(model.parent / "other")}, enforce_eager=True)
    assert not result["passed"] and not calls
    assert "speculative model" in result["detail"]


@pytest.mark.parametrize("explicit", [False, True])
def test_native_draft_uses_the_target_view(native_graph, explicit):
    native, args, model, _, _, calls = native_graph
    spec = {"num_speculative_tokens": 1}
    if explicit:
        spec["model"] = str(model)
    result = native._run_arm(args, model, spec, enforce_eager=True)
    assert result["passed"], result
    assert calls[0]["speculative_config"]["model"] == calls[0]["model"] != str(model)
    assert spec.get("model") == (str(model) if explicit else None)


def test_native_uses_embedded_mtp(native_graph):
    native, args, model, config, _, calls = native_graph
    spec = {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}
    result = native._run_arm(args, model, spec, enforce_eager=True)
    assert result["passed"], result
    assert calls[0]["speculative_config"] == spec
    assert config.speculative_config.method == "mtp"


@pytest.mark.parametrize(("field", "value"), [
    ("distributed_executor_backend", "ray"),
    ("distributed_executor_backend", "external_launcher"),
    ("placement_group", "fixture"),
    ("nnodes", 2),
    ("data_parallel_size", 2),
    ("local_world_size", 0),
    ("method", "ngram"),
    ("method", "eagle"),
    ("method", "unknown_mtp"),
    ("num_speculative_tokens", 2),
])
def test_native_refuses_resolved_worker_or_mtp_mismatch(native_graph, monkeypatch, field, value):
    native, args, model, config, _, _ = native_graph
    engine = sys.modules["vllm"].LLM
    original = engine.__init__

    def load(self, **kwargs):
        original(self, **kwargs)
        target = config.speculative_config if field in {"method", "num_speculative_tokens"} else config.parallel_config
        setattr(target, field, value)

    monkeypatch.setattr(engine, "__init__", load)
    monkeypatch.setattr(engine, "generate", lambda *a: pytest.fail("generation used an unverified engine"))
    spec = {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}
    verdict = native._run_arm(args, model, spec, enforce_eager=True)
    assert not verdict["passed"] and field in verdict["detail"]


@pytest.mark.parametrize("field", [
    "model", "tokenizer", "absent tokenizer", "empty tokenizer", "tokenizer alias", "hf_config_path",
    "speculative_config", "draft", "method", "num_speculative_tokens", "missing",
])
def test_eager_refuses_unbound_engine_before_generation_and_route_sweep(native_graph, monkeypatch, field):
    native, args, model, config, _, _ = native_graph
    args.route_sweep_out = model.parent / "sweep.json"
    foreign = model.parent / "other"
    foreign.mkdir()
    engine = sys.modules["vllm"].LLM
    start = engine.__init__

    def load(self, **kwargs):
        start(self, **kwargs)
        if field == "missing":
            self.llm_engine = types.SimpleNamespace()
        elif field == "speculative_config":
            config.speculative_config = types.SimpleNamespace(model=str(foreign))
        elif field == "draft":
            config.speculative_config.draft_model_config.model = str(foreign)
        elif field in {"method", "num_speculative_tokens"}:
            setattr(config.speculative_config, field, "other" if field == "method" else 2)
        elif field == "absent tokenizer":
            del config.model_config.tokenizer
        elif field == "empty tokenizer":
            config.model_config.tokenizer = ""
        elif field == "tokenizer alias":
            alias = model.parent / "tokenizer-alias"
            alias.symlink_to(kwargs["model"], target_is_directory=True)
            config.model_config.tokenizer = str(alias)
        else:
            setattr(config.model_config, field, str(foreign))

    monkeypatch.setattr(engine, "__init__", load)
    monkeypatch.setattr(engine, "generate", lambda *args: pytest.fail("unbound generation"))
    monkeypatch.setattr(engine, "apply_model", lambda *args: pytest.fail("unbound route sweep"))
    spec = ({"model": str(model), "method": "draft_model", "num_speculative_tokens": 1}
            if field in {"draft", "method", "num_speculative_tokens"} else None)
    failed = native._run_arm(args, model, spec, enforce_eager=True)
    assert not failed["passed"] and "resolved vLLM" in failed["detail"]
    assert native._record_arm(args, model, spec, failed)
    assert load_shipcard(args.shipcard)["slots"]["native_export.eager"]["passed"] is False
    assert not args.route_sweep_out.exists()


@pytest.mark.parametrize(("name", "config", "reason"), [
    ("adapter_config.json", {}, "adapter_config.json"),
    ("adapter_config.extra.json", {}, "adapter_config.extra.json"),
    ("config.json", {"base_model_name_or_path": "fixture"}, "base_model_name_or_path"),
    ("config.json", {"configuration_files": ["config.4.40.json"]}, "configuration_files"),
    ("config.4.40.json", {"base_model_name_or_path": "fixture"}, "config.4.40.json"),
    ("tokenizer_config.json", {"auto_map": {"AutoTokenizer": ["remote/repo--tokenizer.Test", None]}}, "auto_map"),
    ("tokenizer_config.json", {"tokenizer_file": "../external.json"}, "tokenizer_file"),
    ("generation_config.json", {"base_model_name_or_path": "fixture"}, "base_model_name_or_path"),
    ("generation_config.json", {"vocab_file": "/external/vocab.json"}, "vocab_file"),
])
def test_native_refuses_checkpoint_config_redirects_before_engine_load(native_graph, name, config, reason):
    native, args, model, _, _, calls = native_graph
    (model / name).write_text(json.dumps(config))
    failed = native._run_arm(args, model, None, enforce_eager=True)
    assert not failed["passed"] and not calls
    assert reason in failed["detail"]


def test_native_accepts_local_config_references_and_resolved_draft(native_graph):
    native, args, model, _, _, _ = native_graph
    (model / "tokenizer.json").write_text("{}")
    (model / "tokenizer_config.json").write_text('{"tokenizer_file":"tokenizer.json"}')
    spec = {"model": str(model), "method": "draft_model", "num_speculative_tokens": 1}
    result = native._run_arm(args, model, spec, enforce_eager=True)
    assert result["passed"], result


@pytest.mark.parametrize("changed_tree", ["source", "view"])
def test_native_engine_uses_private_bytes_and_refuses_restored_changes(native_graph, monkeypatch, changed_tree):
    from prismaquant import shipcard

    native, args, model, _, _, _ = native_graph
    engine = sys.modules["vllm"].LLM
    generate = engine.generate
    load = engine.__init__
    original = (model / "model.safetensors").read_bytes()
    observed = []
    changed = set()
    signature = shipcard.stat_signature

    def changed_signature(info):
        sig = signature(info)
        # Keep the change observable on file systems with coarse timestamps.
        return (*sig[:4], -1) if sig[:2] in changed else sig

    monkeypatch.setattr(shipcard, "stat_signature", changed_signature)

    def capture_path(self, **kwargs):
        self.loaded = Path(kwargs["model"])
        load(self, **kwargs)

    def write_weight(self, prompts, params):
        source_weight = model / "model.safetensors"
        view_weight = self.loaded / source_weight.name
        assert view_weight.stat().st_ino != source_weight.stat().st_ino
        weights = source_weight if changed_tree == "source" else view_weight
        before = weights.stat()
        weights.chmod(0o600)
        with weights.open("r+b") as handle:
            handle.write(b"X" * len(original))
        observed.append(view_weight.read_bytes())
        weights.write_bytes(original)
        weights.chmod(before.st_mode & 0o777)
        os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
        changed.add((before.st_dev, before.st_ino))
        assert weights.read_bytes() == original and weights.stat().st_mtime_ns == before.st_mtime_ns
        return generate(self, prompts, params)

    monkeypatch.setattr(engine, "__init__", capture_path)
    monkeypatch.setattr(engine, "generate", write_weight)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert observed == [original if changed_tree == "source" else b"X" * len(original)]
    assert not result["passed"] and "checkpoint_identity" not in result
    assert "load files changed" in result["detail"]


def test_native_cli_refuses_external_fifo_shipcard(native_graph):
    _, _, model, _, _, _ = native_graph
    fifo = model.parent / "external.fifo"
    os.mkfifo(fifo)
    run = subprocess.run(
        [sys.executable, "-m", "prismaquant.validate_native_export", "--model", str(model),
         "--shipcard", str(fifo), "--no-flashinfer-upgrade"],
        capture_output=True, text=True, timeout=20,
    )
    assert run.returncode == 1
    assert "shipcard is not a regular file" in run.stderr


@pytest.mark.parametrize("eager", [True, False])
def test_native_engine_keeps_view_during_source_rename(native_graph, monkeypatch, eager):
    native, args, model, _, _, calls = native_graph
    engine = sys.modules["vllm"].LLM
    start = engine.__init__
    original = model.with_name("original")
    expected = (model / "model.safetensors").read_bytes()

    def load(self, **kwargs):
        path = Path(kwargs["model"])
        assert path != model
        model.rename(original)
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"replacement fixture weights")
        try:
            assert (path / "model.safetensors").read_bytes() == expected
            start(self, **kwargs)
        finally:
            (model / "model.safetensors").unlink()
            model.rmdir()
            original.rename(model)

    monkeypatch.setattr(engine, "__init__", load)
    result = native._run_arm(args, model, None, enforce_eager=eager)
    assert result["passed"], result
    view_path = Path(calls[0]["model"])
    assert not view_path.exists()


@pytest.mark.parametrize("entry", ["symlink", "fifo", "nested weight", "manifest"])
def test_native_smoke_refuses_unverified_files(native_graph, entry):
    import json
    import os
    from prismaquant import shipcard

    native, args, model, _, _, calls = native_graph
    if entry == "symlink":
        outside = model.with_name("outside")
        outside.write_text("{}")
        (model / "tokenizer.json").symlink_to(outside)
    elif entry == "fifo":
        os.mkfifo(model / "fifo")
    elif entry == "nested weight":
        (model / "subdir").mkdir()
        (model / "subdir" / "extra.safetensors").write_bytes(b"fixture")
    else:
        path = model / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME
        manifest = json.loads(path.read_bytes())
        manifest["files"]["model.safetensors"]["sha256"] = "f" * 64
        path.write_text(json.dumps(manifest))
        assert load_shipcard(args.shipcard)["weight_stat_attestation"] == shipcard.weight_stat_attestation(model)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert not result["passed"] and not calls


def test_native_record_failure_prints_fail(native_graph, monkeypatch, capsys):
    from prismaquant import shipcard

    native, args, model, _, _, calls = native_graph
    argv = ["validate", "--model", str(model), "--shipcard", args.shipcard,
            "--no-flashinfer-upgrade"]
    monkeypatch.setattr(sys, "argv", argv)
    assert native.main() == 0
    assert load_shipcard(args.shipcard)["slots"]["native_export.eager"]["passed"]
    capsys.readouterr()
    fill = shipcard.fill_slot

    def fail_write(path, slot, record):
        if record is not None:
            raise OSError("fixture write failure")
        return fill(path, slot, record)

    monkeypatch.setattr(shipcard, "fill_slot", fail_write)
    assert native.main() == 1
    assert len(calls) == 2
    assert load_shipcard(args.shipcard)["slots"]["native_export.eager"] is None
    output = capsys.readouterr().out
    assert "[validate] FAIL" in output and "[validate] PASS" not in output
    assert "fixture write failure" in output


@pytest.mark.parametrize("failure", ["copy", "final verification"])
def test_native_cli_clears_both_arms_before_load_and_waits_to_publish(native_graph, monkeypatch, capsys, failure):
    from prismaquant import shipcard

    native, args, model, _, _, calls = native_graph
    monkeypatch.setattr(sys, "argv", [
        "validate", "--model", str(model), "--shipcard", args.shipcard, "--no-flashinfer-upgrade",
        "--both-arms", "--graph-receipt", args.graph_receipt, "--compilation-config", args.compilation_config,
    ])
    slots = ("native_export.eager", "native_export.graph")
    assert native.main() == 0
    assert all(load_shipcard(args.shipcard)["slots"][slot]["passed"] for slot in slots)
    capsys.readouterr()
    original = native._run_arm

    if failure == "copy":
        def fail_copy(*args):
            raise OSError(errno.ENOSPC, "fixture staging filesystem is full")

        monkeypatch.setattr(shipcard, "_materialize_load_file", fail_copy)
        reason = "fixture staging filesystem is full"
    else:
        def finish_arm(*arm_args, **kwargs):
            verdict = original(*arm_args, **kwargs)
            assert verdict["passed"], verdict
            assert all(load_shipcard(args.shipcard)["slots"][slot] is None for slot in slots)
            if not kwargs["enforce_eager"]:
                (model / "tokenizer.json").write_text("{}")
            return verdict

        monkeypatch.setattr(native, "_run_arm", finish_arm)
        reason = "load files changed"
    assert native.main() == 1
    assert len(calls) == (2 if failure == "copy" else 4)
    assert all(load_shipcard(args.shipcard)["slots"][slot] is None for slot in slots)
    output = capsys.readouterr()
    assert reason in output.err and "[validate] PASS" not in output.out


def test_graph_native_observes_actual_engine_without_original_equality_link(native_graph):
    native, args, model, config, ranks, calls = native_graph
    result = native._run_arm(args, model, None, enforce_eager=False)
    assert result["passed"], result
    assert calls[0]["quantization"] == "compressed-tensors"
    assert calls[0]["compilation_config"] == {"mode": 3, "cudagraph_capture_sizes": [1, 2]}
    assert calls[0]["max_num_seqs"] == 8
    assert calls[0]["tensor_parallel_size"] == 1
    metrics = result["metrics"]
    assert metrics["serve_scope"]["max_model_len"] == 8448
    assert metrics["serve_scope"]["max_num_seqs"] == 4
    assert metrics["serve_scope"]["speculative_tokens"] == 0
    assert metrics["serve_scope"]["tensor_parallel_size"] == 1
    assert "mutated_by_engine" not in metrics["serve_scope"]["compilation_config"]
    assert metrics["graph_receipt_sha256"] == bytes_sha256hex(
        Path(args.graph_receipt).read_bytes())
    assert metrics["graph_smoke_observation"]["ranks"] == ranks
    assert metrics["graph_smoke_observation"]["resolved"]["compilation_config"]["custom_ops"] == ["all"]
    assert "graph_observation" not in metrics
    native._record_arm(args, model, None, result)
    problems = verify(load_shipcard(model / "shipcard.json"), model_dir=model,
                      required=["native_export.graph"])
    assert any("missing producer graph_observation linkage" in problem for problem in problems), problems


@pytest.mark.parametrize("eager", [True, False])
def test_eager_verdict_keeps_loaded_checkpoint(native_graph, eager):
    native, args, model, _, _, _ = native_graph
    slot = "native_export.eager" if eager else "native_export.graph"
    result = native._run_arm(args, model, None, enforce_eager=eager)
    assert result["passed"], result
    native._record_arm(args, model, None, result)
    original = load_shipcard(args.shipcard)["slots"][slot]
    assert original["weight_content_sha256"] == result["checkpoint_identity"]["weight_content_sha256"]
    replacement = model.parent / "replacement"
    replacement.mkdir()
    shutil.copyfile(model / "config.json", replacement / "config.json")
    old_weights = (model / "model.safetensors").read_bytes()
    (replacement / "model.safetensors").write_bytes(b"x" * len(old_weights))
    open_shipcard(replacement)
    ensure_optional_slot(replacement / "shipcard.json", "native_export.graph")
    model.rename(model.parent / "retired")
    replacement.rename(model)
    native._record_arm(args, model, None, result)
    card = load_shipcard(args.shipcard)
    assert card["slots"][slot]["weight_content_sha256"] == original["weight_content_sha256"]
    assert any("weight_content_sha256" in p for p in verify(card, model_dir=model, required=[slot]))


@pytest.mark.parametrize("failure", ["load", "snapshot", "drift"])
def test_failed_eager_smoke_revokes_previous_pass(native_graph, monkeypatch, failure):
    native, args, model, _, _, _ = native_graph
    slot = "native_export.eager"
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert result["passed"], result
    native._record_arm(args, model, None, result)
    assert verify(load_shipcard(args.shipcard), model_dir=model, required=[slot]) == []
    config = model / "extra-config.json"

    def fail_load(**kwargs):
        if failure == "drift":
            config.write_text("{}")
        raise RuntimeError("fixture load failure")

    monkeypatch.setattr(sys.modules["vllm"], "LLM", fail_load)
    if failure == "snapshot":
        weights = model / "model.safetensors"
        weights.rename(model.parent / weights.name)
    failed = native._run_arm(args, model, None, enforce_eager=True)
    assert not failed["passed"]
    native._record_arm(args, model, None, failed)
    card = load_shipcard(args.shipcard)
    if failure == "load":
        assert card["slots"][slot]["passed"] is False
        assert failed["checkpoint_identity"] == result["checkpoint_identity"]
    else:
        assert card["slots"][slot] is None
        assert "checkpoint_identity" not in failed
    config.unlink(missing_ok=True)
    assert any(p.startswith(f"{slot}:") for p in verify(card, model_dir=model, required=[slot]))


@pytest.mark.parametrize("eager", [True, False])
def test_smoke_refuses_checkpoint_drift_during_generation(native_graph, monkeypatch, eager):
    native, args, model, _, _, _ = native_graph
    engine = sys.modules["vllm"].LLM
    generate = engine.generate

    def replace_weights(self, prompts, params):
        replacement = model / "replacement"
        replacement.write_bytes(b"x" * (model / "model.safetensors").stat().st_size)
        replacement.replace(model / "model.safetensors")
        return generate(self, prompts, params)

    monkeypatch.setattr(engine, "generate", replace_weights)
    result = native._run_arm(args, model, None, enforce_eager=eager)
    assert not result["passed"]
    assert "load files changed during snapshot" in result["detail"]
    assert "checkpoint_identity" not in result


@pytest.mark.parametrize("drift", [False, True])
def test_sweep_write_checks_the_engine_load_snapshot(native_graph, monkeypatch, drift):
    import json
    from prismaquant import compressed_route_sweep

    native, args, model, _, _, _ = native_graph
    path = model.parent / "sweep.json"
    args.route_sweep_out = str(path)
    monkeypatch.setattr(native, "_install_route_sweep_hooks", lambda *a: {"forward": 1})
    collected = []

    def sweep(llm, *, load, prompt_ran):
        assert prompt_ran and load["hooks_attached"] == {"forward": 1}
        collected.append(llm)
        if drift:
            replacement = model / "replacement"
            replacement.write_bytes(b"x" * (model / "model.safetensors").stat().st_size)
            replacement.replace(model / "model.safetensors")
        return {"schema": "prismaquant.compressed_route_sweep/1"}

    monkeypatch.setattr(compressed_route_sweep, "sweep_via_apply_model", sweep)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert collected and result["passed"] is (not drift)
    if drift:
        assert not path.exists()
        assert "load files changed" in result["detail"]
    else:
        assert json.loads(path.read_bytes())["checkpoint_identity"] == result["checkpoint_identity"]


@pytest.mark.parametrize("missing", ["receipt", "compilation", "config", "resolved", "operator", "ranks", "image", "source"])
def test_graph_native_missing_observations_refuse(native_graph, monkeypatch, missing):
    native, args, model, config, ranks, calls = native_graph
    if missing == "receipt":
        args.graph_receipt = None
    elif missing == "compilation":
        args.compilation_config = None
    elif missing == "config":
        del config.scheduler_config.max_num_seqs
    elif missing == "resolved":
        config.compilation_config = None
    elif missing == "operator":
        del config.kernel_config.ir_op_priority
    elif missing == "ranks":
        ranks.clear()
    else:
        monkeypatch.setattr(native, "_graph_image" if missing == "image"
                            else "_graph_runtime_source_sha256", lambda: None)
    result = native._run_arm(args, model, None, enforce_eager=False)
    assert not result["passed"], result


def test_graph_native_rank_transport_disagreement_refuses(native_graph):
    native, args, model, _, ranks, _ = native_graph
    args.tensor_parallel_size = 2
    ranks[0].update(tensor_parallel_size=2, fabric="socket")
    ranks.append({**ranks[0], "rank": 1, "fabric": "roce"})
    result = native._run_arm(args, model, None, enforce_eager=False)
    assert not result["passed"], result
    assert "fabric" in result["detail"]


def test_graph_native_changed_config_bytes_refuse(native_graph, monkeypatch):
    native, args, model, config, ranks, calls = native_graph
    original = sys.modules["vllm"].LLM.generate

    def generate(self, *arguments):
        (model / "config.json").write_text('{"model_type":"changed"}')
        return original(self, *arguments)

    monkeypatch.setattr(sys.modules["vllm"].LLM, "generate", generate)
    result = native._run_arm(args, model, None, enforce_eager=False)
    assert not result["passed"], result


def test_eager_native_needs_no_graph_receipt_or_observations(native_graph):
    native, args, model, config, ranks, calls = native_graph
    args.graph_receipt = None
    args.compilation_config = None
    config.compilation_config = None
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert result["passed"], result
    assert "compilation_config" not in calls[0]
    assert "serve_scope" not in result["metrics"]


def test_graph_cli_requires_receipt_and_compilation_before_preflight(monkeypatch):
    from prismaquant.validate_native_export import main

    monkeypatch.setattr(sys, "argv", ["validate", "--model", "absent", "--both-arms"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.parametrize("nccl_disable", [None, "0", "1"])
def test_native_rank_observer_never_infers_tp2_transport_from_environment(monkeypatch, nccl_disable):
    from prismaquant.validate_native_export import _graph_rank_observation

    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: types.SimpleNamespace(world_size=2, rank_in_group=0)
    package = types.ModuleType("vllm")
    package.__path__ = []
    package.distributed = distributed
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    if nccl_disable is None:
        monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    else:
        monkeypatch.setenv("NCCL_IB_DISABLE", nccl_disable)
    with pytest.raises(ValueError, match="NCCL environment request is not transport evidence"):
        _graph_rank_observation(None, model_dir="unused")


def test_native_graph_refuses_out_of_range_worker_rank(native_graph, monkeypatch):
    native, _, model, _, _, _ = native_graph
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: types.SimpleNamespace(world_size=1, rank_in_group=1)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    with pytest.raises(ValueError, match="^cannot observe the worker's tensor-parallel group$"):
        native._graph_rank_observation(None, model_dir=str(model))


def test_native_resolved_compilation_preserves_boolean_numeric_distinction(native_graph):
    native, args, model, config, ranks, calls = native_graph
    args.compilation_config = '{"mode":true}'
    config.compilation_config.mode = 1
    result = native._run_arm(args, model, None, enforce_eager=False)
    assert not result["passed"], result
    assert "resolved compilation_config" in result["detail"]


def test_graph_image_observes_container_manifest_instead_of_environment(monkeypatch):
    from prismaquant import validate_native_export as native
    import json

    container = "a" * 64
    image = "registry/native@sha256:" + "b" * 64
    original = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
                        "0::/docker/" + container if str(path) == "/proc/self/cgroup"
                        else "" if str(path) == "/proc/self/mountinfo"
                        else original(path, *args, **kwargs))
    monkeypatch.setenv("SERVING_RUNTIME_IMAGE", "unobserved caller image")
    commands = []

    def inspect(command, **kwargs):
        commands.append(command)
        if command[1] == "container":
            return json.dumps([{"Id": container, "Image": "sha256:" + "c" * 64,
                                "State": {"Running": True}, "Config": {"Image": image}}])
        return json.dumps([{"Id": "sha256:" + "c" * 64, "RepoDigests": [image]}])

    monkeypatch.setattr(native.subprocess, "check_output", inspect)
    assert native._graph_image() == image
    assert commands[0][-1] == container


def test_native_export_qwen4_engine_options_and_pinned_tokenizer(native_graph, tmp_path, monkeypatch):
    native, args, model, config, _ranks, calls = native_graph
    compat_tok = tmp_path / "compat-tokenizer"; compat_tok.mkdir()
    args.max_num_batched_tokens = 2048; args.engram_config = '{"disk_offload":true}'
    args.moe_backend = "triton"; args.language_model_only = True; args.no_trust_remote_code = True; args.tokenizer = str(compat_tok)

    # Default fake Engine ignores tokenizer kwarg -> _verify_loaded_engine_binding refuses silent fallback.
    bad = native._run_arm(args, model, None, enforce_eager=True)
    assert not bad["passed"] and "tokenizer differs from the verified load view" in bad["detail"]

    # When vLLM honors the explicit tokenizer directory, all Qwen4 flags reach LLM(...) and pass binding.
    orig_engine = sys.modules["vllm"].LLM
    class TokEngine(orig_engine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs); config.model_config.tokenizer = kwargs.get("tokenizer", kwargs["model"])
    monkeypatch.setattr(sys.modules["vllm"], "LLM", TokEngine)
    ok = native._run_arm(args, model, None, enforce_eager=True)
    assert ok["passed"], ok
    got = calls[-1]
    assert got["trust_remote_code"] is False and got["engram_config"] == {"disk_offload": True}
    assert got["moe_backend"] == "triton" and got["language_model_only"] is True
    assert got["max_num_batched_tokens"] == 2048 and got["tokenizer"] == str(compat_tok.resolve())

    args.engram_config = "[1, 2]"
    bad_engram = native._run_arm(args, model, None, enforce_eager=True)
    assert not bad_engram["passed"] and "engram_config must be an explicit JSON object" in bad_engram["detail"]
    args.engram_config = None; args.tokenizer = "   "
    bad_tok = native._run_arm(args, model, None, enforce_eager=True)
    assert not bad_tok["passed"] and "non-empty local directory path" in bad_tok["detail"]


def test_native_export_records_engine_overrides_and_tokenizer_digest(native_graph, tmp_path, monkeypatch):
    """Every non-default engine/tokenizer override reaches metrics, serve_scope and the shipcard (#6007)."""
    from prismaquant.digests import provisioning_tree_sha256

    native, args, model, config, _ranks, _calls = native_graph
    compat_tok = tmp_path / "compat-tokenizer"
    (compat_tok / "tokenizer").mkdir(parents=True)
    (compat_tok / "tokenizer.json").write_bytes(b'{"version":"1.0"}')
    (compat_tok / "tokenizer" / "extra.txt").write_bytes(b"<eos>")
    args.max_num_batched_tokens = 2048; args.engram_config = '{"disk_offload":true}'
    args.moe_backend = "triton"; args.language_model_only = True; args.no_trust_remote_code = True
    args.tokenizer = str(compat_tok)
    engine = sys.modules["vllm"].LLM

    class TokEngine(engine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            config.model_config.tokenizer = kwargs.get("tokenizer", kwargs["model"])

    monkeypatch.setattr(sys.modules["vllm"], "LLM", TokEngine)
    expected = {
        "max_num_batched_tokens": 2048, "engram_config": {"disk_offload": True}, "moe_backend": "triton",
        "language_model_only": True, "trust_remote_code": False,
        # Path-string order: "tokenizer.json" sorts before "tokenizer/extra.txt" ('.' < '/').
        "tokenizer": {"path": str(compat_tok.resolve()), "tree_sha256": provisioning_tree_sha256(
            [("tokenizer.json", b'{"version":"1.0"}'), ("tokenizer/extra.txt", b"<eos>")])},
    }
    eager = native._run_arm(args, model, None, enforce_eager=True)
    assert eager["passed"], eager
    assert eager["metrics"]["engine_overrides"] == expected
    assert native._record_arm(args, model, None, eager)
    card = load_shipcard(args.shipcard)
    recorded = card["slots"]["native_export.eager"]["metrics"]
    assert recorded["engine_overrides"] == expected
    assert not [p for p in verify(card, model_dir=model, required=["native_export.eager"]) if "engine_overrides" in p]
    for damaged in (None, [], "bogus", {"tokenizer": {"path": "", "tree_sha256": "x"}}):
        recorded["engine_overrides"] = damaged
        assert any("engine_overrides" in p for p in verify(card, model_dir=model, required=["native_export.eager"]))

    graph = native._run_arm(args, model, None, enforce_eager=False)
    assert graph["passed"], graph
    assert graph["metrics"]["serve_scope"]["engine_overrides"] == graph["metrics"]["engine_overrides"] == expected

    for name in ("max_num_batched_tokens", "engram_config", "moe_backend", "tokenizer"):
        setattr(args, name, None)
    args.language_model_only = args.no_trust_remote_code = False
    plain = native._run_arm(args, model, None, enforce_eager=False)
    assert plain["passed"], plain
    assert plain["metrics"]["engine_overrides"] == plain["metrics"]["serve_scope"]["engine_overrides"] == {}


def test_native_export_refuses_a_tokenizer_changed_during_the_smoke(native_graph, tmp_path, monkeypatch):
    native, args, model, config, _ranks, _calls = native_graph
    compat_tok = tmp_path / "compat-tokenizer"
    compat_tok.mkdir()
    (compat_tok / "tokenizer.json").write_bytes(b"{}")
    args.tokenizer = str(compat_tok)
    engine = sys.modules["vllm"].LLM

    class RewritingEngine(engine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            config.model_config.tokenizer = kwargs["tokenizer"]

        def generate(self, prompts, params):
            (compat_tok / "tokenizer.json").write_bytes(b'{"changed":true}')
            return super().generate(prompts, params)

    monkeypatch.setattr(sys.modules["vllm"], "LLM", RewritingEngine)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert not result["passed"] and "compatibility tokenizer changed during the smoke" in result["detail"]


def _honor_tokenizer(monkeypatch, config, before_generate=lambda: None):
    """Make the fake engine load the supplied tokenizer, as vLLM does, and run a hook before generation."""
    engine = sys.modules["vllm"].LLM

    class TokEngine(engine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            config.model_config.tokenizer = kwargs.get("tokenizer", kwargs["model"])

        def generate(self, prompts, params):
            before_generate()
            return super().generate(prompts, params)

    monkeypatch.setattr(sys.modules["vllm"], "LLM", TokEngine)


@pytest.mark.parametrize("entry", ["file-link", "dir-link", "dangling-link"])
def test_native_export_refuses_a_linked_tokenizer_entry(native_graph, tmp_path, monkeypatch, entry):
    native, args, model, config, _ranks, _calls = native_graph
    compat_tok = tmp_path / "compat-tokenizer"
    compat_tok.mkdir()
    (compat_tok / "tokenizer.json").write_bytes(b"{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "vocab.txt").write_bytes(b"a")
    target = {"file-link": outside / "vocab.txt", "dir-link": outside, "dangling-link": tmp_path / "missing"}[entry]
    (compat_tok / "linked").symlink_to(target)
    args.tokenizer = str(compat_tok)
    _honor_tokenizer(monkeypatch, config)
    result = native._run_arm(args, model, None, enforce_eager=True)
    assert not result["passed"] and "link or special entry: linked" in result["detail"], result["detail"]


@pytest.mark.parametrize("change", ["swap", "delete-empty"])
def test_native_export_refuses_a_tokenizer_directory_replaced_during_the_smoke(native_graph, tmp_path, monkeypatch, change):
    native, args, model, config, _ranks, _calls = native_graph
    compat_tok = tmp_path / "compat-tokenizer"
    compat_tok.mkdir()
    if change == "swap":
        (compat_tok / "tokenizer.json").write_bytes(b"{}")
    args.tokenizer = str(compat_tok)

    def replace():
        compat_tok.rename(tmp_path / "moved-tokenizer")
        if change == "swap":
            compat_tok.mkdir()
            (compat_tok / "tokenizer.json").write_bytes(b"{}")

    _honor_tokenizer(monkeypatch, config, replace)
    result = native._run_arm(args, model, None, enforce_eager=True)
    reason = "is not the pinned one" if change == "swap" else "FileNotFoundError"
    assert not result["passed"] and reason in result["detail"], result["detail"]
