"""Run explicit tasks through lm-eval's Hugging Face or local-completions backend."""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path

from .quality_replay import (
    HF_BACKEND_NAME, OFFLINE_WITNESS_LIMITATION, SERVING_BACKEND_NAME,
    _raw_task_output_types, _task_model_artifact, _task_tokenizer_files,
    finite_number, require_hf_reader, require_serving_capabilities,
    task_metrics, task_population, validate_config, verify_serving_backend_witness,
)
from .quality_stage import artifact, cli, write_result

_SERVING_API_OPTIONAL_KWARGS = (
    "tokenized_requests",
    "num_concurrent",
    "max_retries",
    "max_gen_toks",
    "timeout",
    "add_bos_token",
    "truncate",
    "verify_certificate",
    "ca_cert_path",
    "use_fast_tokenizer",
    "eos_string",
)


def _versions():
    return {name: version(name) for name in ("lm-eval", "torch", "transformers", "datasets")}


def _resolved_task_output_types(tasks) -> dict[str, str]:
    """Derive concrete task output types from lm-eval's resolved task mapping."""
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("task backend resolved no tasks")
    resolved: dict[str, str] = {}

    def walk(mapping):
        for name, value in mapping.items():
            if isinstance(value, dict):
                walk(value)
                continue
            key = name if isinstance(name, str) and name else getattr(value, "task_name", None)
            if not isinstance(key, str) or not key:
                raise ValueError(f"resolved task lacks a valid name: {name!r}")
            attr_type = getattr(value, "OUTPUT_TYPE", None)
            cfg_type = value.get_config("output_type") if hasattr(value, "get_config") else None
            if cfg_type is None and hasattr(value, "config"):
                cfg = value.config
                cfg_type = cfg.get("output_type") if isinstance(cfg, dict) else getattr(cfg, "output_type", None)
            if attr_type is not None and cfg_type is not None and attr_type != cfg_type:
                raise ValueError(
                    f"resolved task {key!r} has conflicting output_type {attr_type!r} vs {cfg_type!r}"
                )
            output_type = attr_type if attr_type is not None else cfg_type
            if not isinstance(output_type, str) or not output_type:
                raise ValueError(f"resolved task {key!r} declares no output_type")
            resolved[key] = output_type

    walk(tasks)
    if not resolved:
        raise ValueError("task backend resolved no tasks")
    return resolved


def _guard_logprobs_capabilities(lm) -> None:
    """Refuse responses missing echoed prompt/continuation token logprobs before scoring."""
    parse = lm.parse_logprobs

    def checked_parse_logprobs(outputs, tokens=None, ctxlens=None, **kwargs):
        batch = outputs if isinstance(outputs, list) else [outputs]
        expected_ctxlens = list(ctxlens or ())
        checked = 0
        for out in batch:
            choices = out.get("choices") if isinstance(out, dict) else None
            if not isinstance(choices, list) or not choices:
                raise ValueError("serving endpoint returned no completion choices")
            ordered = sorted(choices, key=lambda row: row["index"])
            for choice in ordered:
                if checked >= len(expected_ctxlens):
                    raise ValueError("serving endpoint returned more choices than requested")
                ctxlen = expected_ctxlens[checked]
                checked += 1
                if type(ctxlen) is not int or ctxlen <= 0:
                    raise ValueError("loglikelihood context length must be positive")
                logprobs = choice.get("logprobs")
                if not isinstance(logprobs, dict):
                    raise ValueError("serving endpoint did not return token logprobs")
                token_lps = logprobs.get("token_logprobs")
                top_lps = logprobs.get("top_logprobs")
                if (not isinstance(token_lps, list) or not isinstance(top_lps, list)
                        or len(token_lps) != len(top_lps)):
                    raise ValueError("serving endpoint returned malformed token logprobs")
                cont_lps = token_lps[ctxlen:-1]
                cont_top = top_lps[ctxlen:-1]
                if not cont_lps:
                    raise ValueError(
                        "serving endpoint did not echo prompt and continuation token logprobs"
                    )
                for value, top in zip(cont_lps, cont_top, strict=True):
                    finite_number(value, "serving continuation token logprob")
                    if not isinstance(top, dict) or not top:
                        raise ValueError("serving endpoint returned missing top_logprobs")
                    for top_value in top.values():
                        finite_number(top_value, "serving top_logprobs entry")
        if checked != len(expected_ctxlens):
            raise ValueError("serving endpoint returned fewer choices than requested")
        return parse(outputs, tokens=tokens, ctxlens=ctxlens, **kwargs)

    lm.parse_logprobs = checked_parse_logprobs


def _build_local_completions_lm(config):
    from lm_eval.models.openai_completions import LocalCompletionsAPI

    backend = config["backend"]
    api_kwargs = {
        "model": backend["served_alias"],
        "base_url": backend["base_url"],
        "tokenizer": backend["tokenizer"],
        "tokenizer_backend": backend.get("tokenizer_backend", "huggingface"),
        "batch_size": backend["batch_size"],
        "max_length": backend["max_length"],
        "trust_remote_code": backend["trust_remote_code"],
        "seed": backend.get("seed", config["sampling"]["random_seed"]),
    }
    if backend.get("tokenizer_revision") is not None:
        api_kwargs["revision"] = backend["tokenizer_revision"]
    for name in _SERVING_API_OPTIONAL_KWARGS:
        if name in backend:
            api_kwargs[name] = backend[name]
    lm = LocalCompletionsAPI(**api_kwargs)
    _guard_logprobs_capabilities(lm)
    return lm


def preflight_tasks(config):
    validate_config(config)
    backend = config["backend"]
    if backend["name"] == SERVING_BACKEND_NAME:
        witness_summary = verify_serving_backend_witness(backend, prove_files=True)
        from transformers import AutoTokenizer
        from lm_eval.tasks import TaskManager, get_task_dict
        tokenizer = AutoTokenizer.from_pretrained(
            backend["tokenizer"], revision=backend.get("tokenizer_revision"),
            trust_remote_code=backend["trust_remote_code"],
        )
        tasks = get_task_dict(config["tasks"], task_manager=TaskManager())
        output_types = _resolved_task_output_types(tasks)
        required = require_serving_capabilities(backend["capabilities"], output_types)
        return {
            "identity": {
                "backend": _versions(),
                "backend_name": SERVING_BACKEND_NAME,
                "model": backend["pretrained"],
                "model_artifact": _task_model_artifact(backend),
                "base_url": backend["base_url"],
                "served_alias": backend["served_alias"],
                "capabilities": dict(backend["capabilities"]),
                "required_operations": required,
                "serving_witness": witness_summary,
                "tokenizer": backend["tokenizer"],
                "tokenizer_vocab_size": len(tokenizer),
                "tokenizer_files": _task_tokenizer_files(backend["tokenizer"]),
                "tokenizer_commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
            },
            "population": {"tasks": sorted(output_types), "sampling": config["sampling"],
                           "device": "api", "skips": []},
            "limitations": [
                "Preflight loads task and tokenizer metadata and checks declared endpoint capabilities. It does not run model inference.",
                OFFLINE_WITNESS_LIMITATION,
            ],
        }
    model_config = require_hf_reader(backend)
    from transformers import AutoTokenizer
    from lm_eval.tasks import TaskManager, get_task_dict
    tokenizer = AutoTokenizer.from_pretrained(backend["tokenizer"], revision=backend.get("tokenizer_revision"),
                                             trust_remote_code=backend["trust_remote_code"])
    tasks = get_task_dict(config["tasks"], task_manager=TaskManager())
    return {"identity": {"backend": _versions(), "backend_name": HF_BACKEND_NAME,
                         "model_type": model_config.model_type,
                         "model_commit": getattr(model_config, "_commit_hash", None),
                         "tokenizer": backend["tokenizer"], "tokenizer_vocab_size": len(tokenizer)},
            "population": {"tasks": sorted(tasks), "sampling": config["sampling"], "device": "cpu", "skips": []},
            "limitations": ["Preflight loads task and tokenizer metadata. It does not run model inference."]}


def _measure_serving_tasks(config, output):
    backend = config["backend"]
    witness_summary = verify_serving_backend_witness(backend, prove_files=True)
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager, get_task_dict
    from lm_eval.utils import handle_non_serializable

    resolved_tasks = get_task_dict(config["tasks"], task_manager=TaskManager())
    output_types = _resolved_task_output_types(resolved_tasks)
    require_serving_capabilities(backend["capabilities"], output_types)
    lm = _build_local_completions_lm(config)
    sample = config["sampling"]
    raw = simple_evaluate(
        model=lm, tasks=config["tasks"], num_fewshot=sample["num_fewshot"],
        limit=sample["limit"], random_seed=sample["random_seed"], numpy_random_seed=sample["numpy_seed"],
        torch_random_seed=sample["torch_seed"], fewshot_random_seed=sample["fewshot_seed"],
        log_samples=True, bootstrap_iters=0,
    )
    if raw is None:
        raise ValueError("task backend returned no result")
    metrics = task_metrics(raw)
    population = task_population(raw, config)
    payload = json.loads(json.dumps(raw, default=handle_non_serializable, allow_nan=False))
    required = require_serving_capabilities(backend["capabilities"], _raw_task_output_types(payload, config))
    raw_path = Path(output).with_suffix(".lm_eval.json")
    write_result(raw_path, payload)
    tokenizer = lm.tokenizer
    identity = {
        "backend": _versions(),
        "backend_name": SERVING_BACKEND_NAME,
        "model_artifact": _task_model_artifact(backend),
        "model": backend["pretrained"],
        "base_url": backend["base_url"],
        "served_alias": backend["served_alias"],
        "capabilities": dict(backend["capabilities"]),
        "required_operations": required,
        "serving_witness": witness_summary,
        "tokenizer": backend["tokenizer"],
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_files": _task_tokenizer_files(backend["tokenizer"]),
        "tokenizer_commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "task_versions": raw.get("versions"),
        "task_configs": payload.get("configs"),
    }
    return {
        "metrics": metrics,
        "identity": identity,
        "population": {**population, "skips": []},
        "artifacts": [artifact(raw_path), dict(witness_summary["publication"])],
        "limitations": [
            OFFLINE_WITNESS_LIMITATION,
            "Task measurement through the serving API does not by itself establish GPU, native Tessera, or multi-host qualification.",
        ],
    }


def measure_tasks(config, output):
    validate_config(config)
    if config["backend"]["name"] == SERVING_BACKEND_NAME:
        return _measure_serving_tasks(config, output)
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
    identity = {"backend": _versions(), "backend_name": HF_BACKEND_NAME,
                "model_artifact": source, "model": config["backend"]["pretrained"],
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
