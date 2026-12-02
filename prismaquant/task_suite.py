"""Run explicit small tasks through the real lm-eval Hugging Face backend."""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path

from .quality_replay import (
    _task_model_artifact, _task_tokenizer_files, require_hf_reader, task_metrics,
    task_population, validate_config, verify_task_result,
)
from .quality_stage import artifact, cli, write_result


def _versions():
    return {name: version(name) for name in ("lm-eval", "torch", "transformers", "datasets")}


def preflight_tasks(config):
    validate_config(config)
    backend = config["backend"]
    model_config = require_hf_reader(backend)
    from transformers import AutoTokenizer
    from lm_eval.tasks import TaskManager, get_task_dict
    tokenizer = AutoTokenizer.from_pretrained(backend["tokenizer"], revision=backend.get("tokenizer_revision"),
                                             trust_remote_code=backend["trust_remote_code"])
    tasks = get_task_dict(config["tasks"], task_manager=TaskManager())
    return {"identity": {"backend": _versions(), "model_type": model_config.model_type,
                         "model_commit": getattr(model_config, "_commit_hash", None),
                         "tokenizer": backend["tokenizer"], "tokenizer_vocab_size": len(tokenizer)},
            "population": {"tasks": sorted(tasks), "sampling": config["sampling"], "device": "cpu", "skips": []},
            "limitations": ["Preflight loads task and tokenizer metadata. It does not run model inference."]}


def measure_tasks(config, output):
    validate_config(config)
    require_hf_reader(config["backend"])
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import handle_non_serializable

    backend = dict(config["backend"])
    backend.pop("name")
    tokenizer_revision = backend.pop("tokenizer_revision", None)
    if tokenizer_revision is not None:
        from transformers import AutoTokenizer
        backend["tokenizer"] = AutoTokenizer.from_pretrained(backend["tokenizer"], revision=tokenizer_revision,
                                                            trust_remote_code=backend["trust_remote_code"])
    if backend["device"].startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("task backend requested CUDA without a visible device")
    lm = HFLM(**backend)
    sample = config["sampling"]
    raw = simple_evaluate(model=lm, tasks=config["tasks"], num_fewshot=sample["num_fewshot"],
        limit=sample["limit"], random_seed=sample["random_seed"], numpy_random_seed=sample["numpy_seed"],
        torch_random_seed=sample["torch_seed"], fewshot_random_seed=sample["fewshot_seed"],
        log_samples=True, bootstrap_iters=0)
    if raw is None:
        raise ValueError("task backend returned no result")
    metrics = task_metrics(raw)
    population = task_population(raw, config)
    payload = json.loads(json.dumps(raw, default=handle_non_serializable, allow_nan=False))
    raw_path = Path(output).with_suffix(".lm_eval.json")
    write_result(raw_path, payload)
    source = _task_model_artifact(config["backend"], model_config=lm.model.config)
    tokenizer = lm.tokenizer
    identity = {"backend": _versions(), "model_artifact": source, "model": config["backend"]["pretrained"],
                "tokenizer": config["backend"]["tokenizer"], "tokenizer_vocab_size": len(tokenizer),
                "tokenizer_files": _task_tokenizer_files(config["backend"]["tokenizer"]),
                "tokenizer_commit": tokenizer.init_kwargs.get("_commit_hash"),
                "task_versions": raw.get("versions"), "task_configs": payload.get("configs")}
    return {"metrics": metrics, "identity": identity,
            "population": {**population, "cuda_available": torch.cuda.is_available(), "skips": []},
            "artifacts": [artifact(raw_path)],
            "limitations": ["A small CPU smoke proves backend execution. It does not qualify GLM quality."]}


def main(argv=None):
    return cli("task_suite", measure_tasks, preflight_tasks, argv)


if __name__ == "__main__":
    raise SystemExit(main())
