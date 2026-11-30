"""Actual CPU configs must not enter HF dense fallback for unreadable bytes."""
import builtins
import json
from shutil import copytree
from types import MappingProxyType

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlavaConfig, PreTrainedTokenizerFast

from prismaquant.quality_stage import artifact, evaluate_criteria, verify_result
from prismaquant.streamed_model_identity import build_source_checkpoint_identity
from prismaquant.task_suite import _task_tokenizer_files, measure_tasks, preflight_tasks


def make_reader_configuration(root, *, scope=None):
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
