"""Task replay preserves dev provenance and verifies owned result bytes."""
import copy
from functools import cache
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save

from prismaquant.streamed_model_identity import build_source_checkpoint_identity
from prismaquant.quality_stage import artifact, evaluate_criteria, verify_result
import builtins
from shutil import copytree
from types import MappingProxyType
from prismaquant.task_suite import _task_tokenizer_files, measure_tasks, preflight_tasks


@cache
def _llama_config(hidden_size):
    return json.dumps({"model_type": "llama", "vocab_size": 4, "hidden_size": hidden_size,
                       "intermediate_size": 2 * hidden_size, "num_hidden_layers": 1,
                       "num_attention_heads": 1, "num_key_value_heads": 1})


WEIGHTS = save({"weight": np.arange(8, dtype=np.float32).reshape(2, 4)})


def make_task_replay_fixture(root):
    model, tokenizer = root / "model", root / "tokenizer"
    model.mkdir(parents=True)
    tokenizer.mkdir()
    (model / "config.json").write_text(_llama_config(4))
    (model / "model.safetensors").write_bytes(WEIGHTS)
    (tokenizer / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"fixture": 0}}}))
    config = {"schema": "prismaquant.task_suite/1", "backend": {"name": "hf", "pretrained": str(model),
        "tokenizer": str(tokenizer), "device": "cpu", "dtype": "float32", "batch_size": 1,
        "max_length": 128, "trust_remote_code": False}, "tasks": ["facts"],
        "sampling": {"limit": 2, "num_fewshot": 0, "random_seed": 0, "numpy_seed": 0,
                     "torch_seed": 0, "fewshot_seed": 0},
        "criteria": [{"metric": "facts/acc,none", "op": "ge", "threshold": 0.5}]}
    raw = {"results": {"facts": {"name": "facts", "alias": "Facts", "sample_len": 2, "acc,none": 1.0}},
        "config": {"limit": 2, "random_seed": 0, "numpy_seed": 0, "torch_seed": 0, "fewshot_seed": 0},
        "n-samples": {"facts": {"original": 2, "effective": 2}}, "n-shot": {"facts": 0},
        "versions": {"facts": "fixture"}, "configs": {"facts": {"task": "facts", "num_fewshot": 0}}}
    raw_path = root / "raw.lm_eval.json"
    raw_path.write_text(json.dumps(raw))
    metrics = {"facts/acc,none": 1.0}
    result = {"schema": "prismaquant.quality_stage/1", "stage": "task_suite",
        "configuration": {"schema": config["schema"], "sha256": "a" * 64, "path": str(root / "config.json")},
        "measurement": {"status": "succeeded", "metric_kind": "task_metrics", "metrics": metrics, "error": None},
        "gate": evaluate_criteria(metrics, config["criteria"]),
        "identity": {"model": str(model), "tokenizer": str(tokenizer),
            "model_artifact": build_source_checkpoint_identity(model),
            "tokenizer_files": [artifact(tokenizer / "tokenizer.json")], "tokenizer_commit": None,
            "task_versions": raw["versions"], "task_configs": raw["configs"]},
        "population": {"device": "cpu", "tasks": ["facts"], "samples": raw["n-samples"],
                       "sampling": config["sampling"], "skips": []},
        "artifacts": [artifact(raw_path)], "limitations": []}
    return config, result, raw_path


def replace_task_fixture(config, kind):
    if kind == "config":
        Path(config["backend"]["pretrained"], "config.json").write_text(_llama_config(8))
    elif kind == "weight":
        path = Path(config["backend"]["pretrained"], "model.safetensors")
        path.write_bytes(save({"weight": np.ones((2, 4), dtype=np.float32)}))
    else:
        Path(config["backend"]["tokenizer"], "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": {"replacement": 0}}}))


@pytest.fixture
def replay_case(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    return make_task_replay_fixture(tmp_path)


@pytest.mark.parametrize("kind", ["config", "weight", "tokenizer"])
def test_certified_fixture_replay_detects_same_path_replacement(replay_case, kind):
    config, result, _ = replay_case
    replace_task_fixture(config, kind)
    with pytest.raises(ValueError, match="provenance"):
        verify_result(result, config, config_sha256="a" * 64)


@pytest.mark.parametrize("kind", ["config", "weight", "tokenizer"])
def test_default_dev_replay_retains_metrics_without_checkpoint_rehash(replay_case, kind, monkeypatch, capsys):
    config, result, _ = replay_case
    replace_task_fixture(config, kind)
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE")
    from prismaquant import streamed_model_identity as source_owner_identity
    def refuse_rehash(*args, **kwargs):
        raise AssertionError("dev replay must not rehash checkpoint data")
    monkeypatch.setattr(source_owner_identity, "build_source_checkpoint_identity", refuse_rehash)
    stored = copy.deepcopy(result["measurement"])
    assert verify_result(result, config, config_sha256="a" * 64)["status"] == "passed"
    assert result["measurement"] == stored
    assert result["dev_uncertified"] is True
    assert "[DEV-MODE]" in capsys.readouterr().out


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_owned_raw_result_bytes_refuse_in_both_modes(replay_case, monkeypatch, dev, damage):
    config, result, path = replay_case
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"corrupt owned result")
    with pytest.raises((ValueError, FileNotFoundError)):
        verify_result(result, config, config_sha256="a" * 64)


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("field", ["metrics", "sampling"])
def test_task_replay_checks_raw_math_even_with_a_new_own_digest(replay_case, monkeypatch, dev, field):
    config, result, path = replay_case
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    raw = json.loads(path.read_text())
    if field == "metrics":
        raw["results"]["facts"]["acc,none"] = 0.0
    else:
        raw["config"]["torch_seed"] = 1
    path.write_text(json.dumps(raw))
    result["artifacts"] = [artifact(path)]
    with pytest.raises(ValueError, match="metrics|sampling"):
        verify_result(result, config, config_sha256="a" * 64)


@pytest.mark.parametrize("dev", [False, True])
def test_task_replay_rejects_boolean_seed(replay_case, monkeypatch, dev):
    config, result, path = replay_case
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    raw = json.loads(path.read_text())
    raw["config"]["torch_seed"] = False
    path.write_text(json.dumps(raw))
    result["artifacts"] = [artifact(path)]
    with pytest.raises(ValueError, match="sampling"):
        verify_result(result, config, config_sha256="a" * 64)


@pytest.mark.parametrize("dev", [False, True])
def test_task_replay_rejects_boolean_effective_count(replay_case, monkeypatch, dev):
    config, result, path = replay_case
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    raw = json.loads(path.read_text())
    raw["n-samples"]["facts"]["effective"] = True
    path.write_text(json.dumps(raw))
    result["artifacts"] = [artifact(path)]
    result["population"]["samples"] = raw["n-samples"]
    with pytest.raises(ValueError, match="task|population"):
        verify_result(result, config, config_sha256="a" * 64)


def test_certified_fixture_replay_ignores_unrelated_card_json(replay_case):
    config, result, _ = replay_case
    Path(config["backend"]["tokenizer"], "shipcard.json").write_text(json.dumps({"status": "updated"}))
    assert verify_result(result, config, config_sha256="a" * 64)["status"] == "passed"


def test_task_replay_refuses_an_unsupported_criterion_operator(replay_case):
    config, result, _ = replay_case
    config["criteria"][0]["op"] = "eq"
    with pytest.raises(ValueError) as exc_info:
        verify_result(result, config, config_sha256="a" * 64)
    assert str(exc_info.value) == "criterion metric or operator is invalid"


# --- moved from test_task_reader_capability.py ----------------------------------------------
# Actual CPU configs must not enter HF dense fallback for unreadable bytes.

def make_reader_configuration(root, *, scope=None):
    # Heavy readers load here so the replay helpers other tests import stay torch-free.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlavaConfig, PreTrainedTokenizerFast

    model = root / "artifact"
    model.mkdir(parents=True)
    text = LlamaConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    if scope is not None:
        text.quantization_config = {"quant_method": "tessera"}
    model_config = LlavaConfig(text_config=text) if scope == "text" else text
    model_config.save_pretrained(model)
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "<pad>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>").save_pretrained(model)
    documents = root / "documents.jsonl"
    documents.write_text(json.dumps({"prompt": "a", "choices": [" a", " b"], "answer": 0}) + "\n")
    return {"schema": "prismaquant.task_suite/1", "backend": {"name": "hf", "pretrained": str(model),
        "tokenizer": str(model), "device": "cpu", "dtype": "float32", "batch_size": 1,
        "max_length": 32, "trust_remote_code": False}, "tasks": [{"task": "reader_fixture", "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"train": str(documents)}}, "test_split": "train",
        "output_type": "multiple_choice", "doc_to_text": "prompt", "doc_to_choice": "choices", "doc_to_target": "answer",
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}]}],
        "sampling": {"limit": 1, "num_fewshot": 0, "random_seed": 0, "numpy_seed": 0,
                     "torch_seed": 0, "fewshot_seed": 0}, "criteria": []}


@pytest.fixture(scope="module")
def reader_configurations(tmp_path_factory):
    return MappingProxyType({scope: json.dumps(make_reader_configuration(
        tmp_path_factory.mktemp(scope), scope=scope)) for scope in ("root", "text")})


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("scope", ["root", "text"])
def test_declared_tessera_config_refuses_before_hf_dense_fallback(
        tmp_path, monkeypatch, dev, scope, reader_configurations):
    config = json.loads(reader_configurations[scope])
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    original_import = builtins.__import__

    def refuse_lm_eval(name, *args, **kwargs):
        if name == "lm_eval" or name.startswith("lm_eval."):
            raise AssertionError("unreadable artifact reached optional lm_eval imports")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_lm_eval)
    with pytest.raises(ValueError, match="quant_method.*tessera"):
        preflight_tasks(config)
    with pytest.raises(ValueError, match="quant_method.*tessera"):
        measure_tasks(config, tmp_path / "result.json")


@pytest.fixture(scope="module")
def historical_replay(tmp_path_factory):
    import torch
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("historical_replay")
    config = make_reader_configuration(root)
    model = root / "artifact"
    save_file({"weight": torch.arange(8, dtype=torch.float32).reshape(2, 4)}, model / "model.safetensors")
    task = "reader_fixture"
    metrics = {f"{task}/acc,none": 1.0}
    config["criteria"] = [{"metric": f"{task}/acc,none", "op": "ge", "threshold": 0.5}]
    raw = {"results": {task: {"acc,none": 1.0}}, "config": config["sampling"],
        "n-samples": {task: {"original": 1, "effective": 1}}, "n-shot": {task: 0},
        "versions": {task: "fixture"}, "configs": {task: config["tasks"][0]}}
    raw_path = root / "raw.lm_eval.json"
    raw_path.write_text(json.dumps(raw))
    result = {"schema": "prismaquant.quality_stage/1", "stage": "task_suite",
        "configuration": {"schema": config["schema"], "sha256": "a" * 64, "path": str(root / "config.json")},
        "measurement": {"status": "succeeded", "metric_kind": "task_metrics", "metrics": metrics, "error": None},
        "gate": evaluate_criteria(metrics, config["criteria"]),
        "identity": {"model": str(model), "tokenizer": str(model),
            "model_artifact": build_source_checkpoint_identity(model),
            "tokenizer_files": _task_tokenizer_files(str(model)), "tokenizer_commit": None,
            "task_versions": raw["versions"], "task_configs": raw["configs"]},
        "population": {"device": "cpu", "tasks": [task], "samples": raw["n-samples"],
                       "sampling": config["sampling"], "skips": []},
        "artifacts": [artifact(raw_path)], "limitations": []}
    return json.dumps(config), json.dumps(result)


@pytest.mark.parametrize("dev", [False, True])
def test_historical_hf_result_cannot_replay_declared_tessera(tmp_path, monkeypatch, dev, historical_replay):
    config, result = map(json.loads, historical_replay)
    model = copytree(config["backend"]["pretrained"], tmp_path / "model")
    config["backend"]["pretrained"] = result["identity"]["model"] = str(model)
    path = model / "config.json"
    model_config = json.loads(path.read_text())
    model_config["quantization_config"] = {"quant_method": "tessera"}
    path.write_text(json.dumps(model_config))
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")
    with pytest.raises(ValueError, match="quant_method.*tessera"):
        verify_result(result, config, config_sha256="a" * 64)
