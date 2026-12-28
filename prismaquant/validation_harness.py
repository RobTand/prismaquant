"""Automated validation harness for PrismaQuant shipped artifacts."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict
from contextlib import ExitStack, closing
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Mapping

from .digests import DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_STRICT, IncrementalSha256, blake2b_16_hex, bytes_sha256hex

from .layer_config import is_layer_config_meta_key
from .artifact_registry import (
    DEFAULT_REGISTRY_PATH,
    ArtifactRecord,
    ArtifactRegistry,
    canonical_layer_config_json,
    layer_config_sha256,
    new_record_id,
    utc_timestamp,
)


DEFAULT_CACHE_DIR = Path("/home/rob/dq-runs/prismaquant-validation-cache")
MMLU_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_VALIDATION_GRAPH_CONTEXT_ATTR = "_prismaquant_validation_graph_context"
_VALIDATION_GRAPH_CONTEXT_MISSING = object()
_VALIDATION_CUDA_GRAPH_REGISTRY = {}  # device -> registry, so a replica never evicts the graphs of another device


def _validation_cuda_graph_registry(device=None):
    from .kl_measurement import _CUDA_GRAPH_LOCK, CUDAGraphRegistry

    with _CUDA_GRAPH_LOCK:
        if (registry := _VALIDATION_CUDA_GRAPH_REGISTRY.get(str(device))) is None:
            registry = _VALIDATION_CUDA_GRAPH_REGISTRY[str(device)] = CUDAGraphRegistry(
                label="validation",
                max_entries=4,
                max_entries_env="PRISMAQUANT_VALIDATION_CUDA_GRAPH_CACHE_SIZE",
            )
    return registry


def _validation_cuda_graph_enabled() -> bool:
    from .kl_measurement import _env_flag_enabled

    return _env_flag_enabled("PRISMAQUANT_VALIDATION_CUDA_GRAPHS", default=True)


def _validation_graph_context(model):
    return getattr(model, _VALIDATION_GRAPH_CONTEXT_ATTR, ("unperturbed",))


def _validation_cuda_graph_run(label: str, model, fn, *args, **kwargs):
    device = None
    try:
        device = next(model.parameters()).device
    except Exception:
        pass
    return _validation_cuda_graph_registry(device).run(
        label,
        (id(model), _validation_graph_context(model)),
        fn,
        *args,
        enabled=_validation_cuda_graph_enabled(),
        device=device,
        keepalive=(model,),
        **kwargs,
    )


def validate_artifact(
    model_path: str,
    layer_config: dict | str | Path,
    *,
    cache_dir: Path,
    device: str = "cuda",
    dtype: str = "bf16",
    n_wikitext_tokens: int = 65536,
    n_mmlu_questions: int = 200,
    calib_seqlen: int = 512,
    calib_n_samples: int = 8,
    calib_split: str = "test",
    calib_seed: int = 42,
    progress: bool = True,
    _metric_backend: Callable[..., Mapping[str, Any]] | None = None,
    shard: tuple[int, int] | None = None,
    shards: list | None = None,
) -> dict:
    """Return PPL, MMLU accuracy, End-KL, config hashes, and runtime.

    ``shard = (index, count)`` scores one part of the fixed windows, questions and samples and returns a shard
    record. ``shards`` gives the records of all parts. Then no model runs, and the metrics come from the
    complete populations.
    """
    started = time.monotonic()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    config_payload, _config_path = _load_layer_config_input(layer_config)
    config_sha = layer_config_sha256(config_payload)

    metric_options = {
        "device": device,
        "dtype": dtype,
        "n_wikitext_tokens": int(n_wikitext_tokens),
        "n_mmlu_questions": int(n_mmlu_questions),
        "calib_seqlen": int(calib_seqlen),
        "calib_n_samples": int(calib_n_samples),
        "calib_split": str(calib_split),
        "calib_seed": int(calib_seed),
        "wikitext_max_window_tokens": _wikitext_window_limit(),
    }
    request = None
    if shard is not None and shards is not None:
        raise ValueError("a run measures one shard or joins all shards, not both")
    if shard is not None or shards is not None:
        model_sha, model_identity_scope = _sha256_model_reference(model_path)
        active = bool(_active_assignment(_layer_config_to_assignment(config_payload)))
        request = {"layer_config_sha": config_sha, "model_sha": model_sha, "skip_end_kl": _skip_end_kl(),
                   "metrics": ["ppl_wikitext"] + ["ppl_mmlu_acc"] * (int(n_mmlu_questions) > 0)
                   + ["end_kl"] * (active and not _skip_end_kl()),
                   **{key: value for key, value in metric_options.items() if key != "device"}}
    if shards is not None:
        raw_metrics = _join_metrics(request, shards)
    else:
        backend = _metric_backend or _env_metric_backend() or _compute_metrics
        part = None if shard is None else _MetricShard(shard)
        raw_metrics = dict(
            backend(
                model_path=model_path,
                layer_config=config_payload,
                cache_dir=cache_dir,
                **metric_options,
                progress=bool(progress),
                **({} if part is None else {"run": part}),
            )
        )
        if part is not None:
            from .replica_shards import replica, runtime_identity, shard_record
            return shard_record(
                {"request": request, "metrics": part.metrics, "execution": part.execution, "runtime": runtime_identity(device),
                 "parts": part.shard[1]},
                replica(device=device), [*part.units, (f"eval_seconds:{part.shard[0]}", time.monotonic() - started)])

    metrics = {
        "ppl_wikitext": _finite_metric(raw_metrics, "ppl_wikitext"),
    }
    raw_end_kl = raw_metrics.get("end_kl")
    if raw_end_kl is None:
        raise KeyError("validation backend did not return 'end_kl'")
    end_kl_value = float(raw_end_kl)
    if math.isnan(end_kl_value) and _skip_end_kl():
        metrics["end_kl"] = end_kl_value
    else:
        metrics["end_kl"] = _finite_metric(raw_metrics, "end_kl")
    # MMLU is skippable via n_mmlu_questions=0 → backend returns NaN.
    # Treat NaN as "metric intentionally omitted" so a partial survey is
    # still useful for the metrics that *were* requested.
    raw_mmlu = raw_metrics.get("ppl_mmlu_acc")
    if raw_mmlu is None:
        raise KeyError("validation backend did not return 'ppl_mmlu_acc'")
    mmlu_value = float(raw_mmlu)
    if math.isnan(mmlu_value) and int(n_mmlu_questions) <= 0:
        metrics["ppl_mmlu_acc"] = mmlu_value  # explicit-skip sentinel
    else:
        metrics["ppl_mmlu_acc"] = _finite_metric(raw_metrics, "ppl_mmlu_acc")
    if request is None:
        model_sha, model_identity_scope = _sha256_model_reference(model_path)
    metrics["layer_config_sha"] = config_sha
    metrics["eval_seconds"] = float(time.monotonic() - started)
    # eval_split retains the fixed test marker; calib_split records end-KL.
    eval_meta = {
        **metric_options,
        "model_sha": model_sha,
        "model_identity_scope": model_identity_scope,
        "eval_split": "test",
        "metric_era": "2026-06-12-test-split",
        "wikitext_split": "test",
    }
    if shards is not None:  # This process measured nothing. Report the facts of the replicas.
        from .replica_shards import shard_provenance
        binding = shards[0]["binding"]
        eval_meta.update(device=binding["runtime"]["device"], shard_runtime=binding["runtime"], shard_execution=binding["execution"],
                         shards=shard_provenance(shards))
        metrics["eval_seconds"] = raw_metrics["eval_seconds"]
    for key in ("model_sha", "eval_split", "metric_era"):
        metrics[key] = eval_meta[key]
    metrics["eval_meta"] = eval_meta
    return metrics


def _skip_end_kl() -> bool:
    return os.environ.get("PRISMAQUANT_VALIDATION_SKIP_END_KL", "0") not in ("", "0", "false", "False")


# Each metric has fixed units (windows, questions or samples), one JSON row for each unit, and one reducer.
# ``run(name, corpus, count, score)`` decides which replica scores which units. ``score(model, ids)`` returns
# the rows of ``ids`` in order. The reducer reads the rows of the complete population in unit order.
def _measure_units(run, name, corpus, count, score, model) -> float:
    rows = score(model, range(count)) if run is None else run(name, corpus, count, partial(_replica_score, score, model))
    return float("nan") if rows is None else _REDUCERS[name](rows)


def _replica_score(score, own_model, model, ids):
    import torch

    with torch.no_grad():  # A worker thread does not inherit the gradient mode of its caller.
        return score(own_model if model is None else model, ids)


def _reduce_ppl(rows) -> float:
    nll_sum = 0.0
    token_count = 0
    for loss, n_targets in rows:
        nll_sum += loss * float(n_targets)
        token_count += n_targets
    if token_count <= 0:
        raise ValueError("WikiText PPL accumulated zero target tokens")
    return float(math.exp(nll_sum / float(token_count)))


_REDUCERS = {"ppl_wikitext": _reduce_ppl, "ppl_mmlu_acc": lambda rows: float(sum(rows)) / float(len(rows)),
             "end_kl": lambda rows: float(sum(rows) / len(rows))}


def replica_run(replicas, map_fn=map):
    """Score the units of each metric on ``(record, model)`` replicas in this process."""
    from .replica_shards import map_replicas

    return lambda name, corpus, count, score: map_replicas(
        range(count), {"metric": name, "corpus": corpus}, replicas, score, map_fn=map_fn)


class _MetricShard:
    """Score part ``(index, count)`` of each metric. A small population can leave this part without units.

    ``execution`` holds the facts that the backend resolved: the actual dtype and the render identity.
    """

    def __init__(self, shard):
        from .replica_shards import checked_shard

        self.shard, self.metrics, self.units, self.execution = checked_shard(shard), {}, [], {}

    def __call__(self, name, corpus, count, score):
        from .replica_shards import shard_ids

        ids = shard_ids(range(count), self.shard[1])[self.shard[0]]
        self.metrics[name] = {"corpus": corpus, "count": count}
        self.units += [(f"{name}:{i}", row) for i, row in zip(ids, score(None, ids), strict=True)]


def _join_metrics(request, shards) -> dict:
    """Reduce the rows of all shards. An omitted metric keeps the value that the serial run gives it."""
    from .replica_shards import join_shards

    if not shards or DIRECT_ASCII_STRICT.encoded(shards[0]["binding"].get("request")) != DIRECT_ASCII_STRICT.encoded(request):
        raise ValueError("validation shards do not match this request")
    binding = shards[0]["binding"]
    counts, execution, runtime = (binding.get(key) or {} for key in ("metrics", "execution", "runtime"))
    if counts.keys() != set(request["metrics"]):
        raise ValueError(f"validation shards measured {sorted(counts)}, not the requested {sorted(request['metrics'])}")
    if not isinstance(execution.get("dtype"), str) or "production_cache" not in execution or not runtime.get("device"):
        raise ValueError("validation shards name no actual dtype, render or runtime")
    _, seq_len, window_len = counts["ppl_wikitext"]["corpus"]
    if not (type(seq_len) is type(window_len) is int and 2 <= seq_len <= max(request["n_wikitext_tokens"], 2)
            and 2 <= window_len <= request["wikitext_max_window_tokens"]):
        raise ValueError("validation shards have an invalid WikiText geometry")
    windows = _wikitext_windows(seq_len, window_len)
    expected = {"ppl_wikitext": len(windows), "ppl_mmlu_acc": request["n_mmlu_questions"], "end_kl": request["calib_n_samples"]}
    for name, row in counts.items():
        if type(row["count"]) is not int or row["count"] != expected[name]:
            raise ValueError(f"validation shards hold {row['count']!r} units of {name}, not {expected[name]}")
    if type(binding.get("parts")) is not int:
        raise ValueError("validation shards name no part count")
    sizes = {name: row["count"] for name, row in counts.items()} | {"eval_seconds": binding["parts"]}
    rows = iter(join_shards([f"{name}:{i}" for name, size in sizes.items() for i in range(size)], binding, shards))
    rows = {name: list(islice(rows, size)) for name, size in sizes.items()}
    finite = lambda value: type(value) is float and math.isfinite(value)  # noqa: E731
    if (any(len(row) != 2 or not finite(row[0]) or type(row[1]) is not int or row[1] != end - begin - 1
            for row, (begin, end) in zip(rows["ppl_wikitext"], windows, strict=True))
            or any(type(row) is not int or row not in (0, 1) for row in rows.get("ppl_mmlu_acc", ()))
            or not all(map(finite, [*rows.get("end_kl", ()), *rows["eval_seconds"]]))):
        raise ValueError("a validation shard has an invalid row")
    # Without an active assignment the end KL is zero by definition and no unit runs.
    metrics = {"ppl_mmlu_acc": float("nan"), "end_kl": float("nan") if request["skip_end_kl"] else 0.0,
               "eval_seconds": math.fsum(rows.pop("eval_seconds"))}
    return metrics | {name: _REDUCERS[name](values) for name, values in rows.items()}


def _finite_metric(metrics: Mapping[str, Any], key: str) -> float:
    if key not in metrics:
        raise KeyError(f"validation backend did not return {key!r}")
    value = float(metrics[key])
    if not math.isfinite(value):
        raise ValueError(f"validation metric {key!r} is not finite: {value!r}")
    return value


def _env_metric_backend() -> Callable[..., Mapping[str, Any]] | None:
    raw = os.environ.get("PRISMAQUANT_VALIDATION_FAKE_METRICS")
    if not raw:
        return None
    payload = json.loads(raw)

    def _backend(**_kwargs) -> Mapping[str, Any]:
        return payload

    return _backend


def _compute_metrics(
    *,
    model_path: str,
    layer_config: Mapping[str, Any],
    cache_dir: Path,
    device: str,
    dtype: str,
    n_wikitext_tokens: int,
    n_mmlu_questions: int,
    calib_seqlen: int,
    calib_n_samples: int,
    calib_split: str,
    calib_seed: int,
    wikitext_max_window_tokens: int,
    progress: bool,
    run=None,
) -> dict:
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "validate_artifact requires torch, transformers, and datasets for "
            "the real backend; use _metric_backend or "
            "PRISMAQUANT_VALIDATION_FAKE_METRICS in lightweight tests"
        ) from exc

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for validation but is not available")
    torch_device = torch.device(device)
    torch_dtype = _torch_dtype(torch, dtype, torch_device)
    assignment = _layer_config_to_assignment(layer_config)
    from .streamed_model_identity import (
        build_source_model_binding, resolve_source_checkpoint_path,
        source_model_decode_contract,
    )

    source_root = resolve_source_checkpoint_path(model_path)
    loading_path = str(source_root)
    native_source = source_model_decode_contract(source_root) is not None
    production_cache = None
    if _active_assignment(assignment) and os.environ.get(
        "PRISMAQUANT_VALIDATION_PROD_CACHE"
    ):
        expected_source_binding = build_source_model_binding(
            source_root, dtype=torch_dtype,
        )
        production_cache, cache_sha256 = _load_validation_production_cache(
            expected_source_binding=expected_source_binding,
        )
    if isinstance(run, _MetricShard):
        renders = {}
        run.execution = {"dtype": str(torch_dtype), "production_cache": None if production_cache is None else {
            "index_sha256": cache_sha256,
            "renders_sha256": DIRECT_ASCII_STRICT.sha256(
                production_cache.assignment_file_digests(_active_assignment(assignment), renders))}}
        if renders:
            production_cache.bind_render_file_reads(renders)
    tokenizer = AutoTokenizer.from_pretrained(
        loading_path,
        cache_dir=str(cache_dir / "hf"),
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if native_source:
        from .memory_management import CaptureMemoryGuard
        from .streaming_model import load_resident_source_model

        model = load_resident_source_model(
            loading_path, device=torch_device, dtype=torch_dtype,
            offload_folder=str(cache_dir / "resident-source-offload"),
            resource_check=CaptureMemoryGuard(torch_device).check,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            loading_path,
            cache_dir=str(cache_dir / "hf"),
            torch_dtype=torch_dtype,
            trust_remote_code=False,
        )
        model.to(torch_device)
    model.eval()

    cal_hash = blake2b_16_hex(canonical_layer_config_json(layer_config).encode("utf-8"))

    with torch.no_grad():
        with _perturbed_model(
            model, assignment, cache_dir, cal_hash,
            production_weight_cache=production_cache,
        ):
            ppl_wikitext = _wikitext_ppl(
                model=model,
                tokenizer=tokenizer,
                load_dataset=load_dataset,
                cache_dir=cache_dir,
                device=torch_device,
                n_tokens=n_wikitext_tokens,
                max_window_tokens=wikitext_max_window_tokens,
                progress=progress,
                run=run,
            )
            ppl_mmlu_acc = _mmlu_accuracy(
                model=model,
                tokenizer=tokenizer,
                load_dataset=load_dataset,
                cache_dir=cache_dir,
                device=torch_device,
                n_questions=n_mmlu_questions,
                progress=progress,
                run=run,
            )
        if _skip_end_kl():
            end_kl = float("nan")
        else:
            end_kl = _end_kl(
                model=model,
                tokenizer=tokenizer,
                load_dataset=load_dataset,
                assignment=assignment,
                cache_dir=cache_dir,
                device=torch_device,
                calib_seqlen=calib_seqlen,
                calib_n_samples=calib_n_samples,
                calib_split=calib_split,
                calib_seed=calib_seed,
                cal_hash=cal_hash,
                progress=progress,
                production_weight_cache=production_cache,
                run=run,
            )
    return {
        "ppl_wikitext": float(ppl_wikitext),
        "ppl_mmlu_acc": float(ppl_mmlu_acc),
        "end_kl": float(end_kl),
    }


def _torch_dtype(torch, dtype: str, device) -> Any:
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16 if device.type != "cpu" else torch.float32
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16 if device.type != "cpu" else torch.float32
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype!r}")


def _load_validation_production_cache(*, expected_source_binding: Mapping[str, Any]):
    """Resolve one configured render for all metrics in a validation run. Return it with the digest of its index."""
    prod_cache_obj = digest = None
    prod_cache_path = os.environ.get("PRISMAQUANT_VALIDATION_PROD_CACHE")
    if prod_cache_path:
        from .streamed_model_identity import read_production_cache_index

        prod_cache_obj, digest = read_production_cache_index(prod_cache_path)
        prod_cache_obj.require_source_binding(
            expected_source_binding, where="validation production cache",
        )
        override_dir = os.environ.get("PRISMAQUANT_VALIDATION_PROD_CACHE_DIR")
        if override_dir and hasattr(prod_cache_obj, "relocate"):
            prod_cache_obj.relocate(override_dir)
        lru_gb = float(os.environ.get("PRISMAQUANT_VALIDATION_PROD_CACHE_LRU_GB", "16"))
        if lru_gb > 0 and hasattr(prod_cache_obj, "enable_lru"):
            prod_cache_obj.enable_lru(int(lru_gb * 1024**3))
    return prod_cache_obj, digest


@contextlib.contextmanager
def _perturbed_model(
    model,
    assignment: Mapping[str, str],
    cache_dir: Path,
    cal_hash: str,
    *,
    production_weight_cache,
):
    active = _active_assignment(assignment)
    if not active:
        yield
        return
    from .perturbed_x_cache import PerturbedActivationCache

    hooks = PerturbedActivationCache(
        model,
        active,
        cache_dir / "validation_perturbed_hooks",
        input_rows=0,
        cal_hash=cal_hash,
        production_weight_cache=production_weight_cache,
    )
    if hooks.missing:
        preview = ", ".join(hooks.missing[:8])
        suffix = " ..." if len(hooks.missing) > 8 else ""
        raise ValueError(
            "layer_config entries did not match model parameters: "
            f"{preview}{suffix}"
        )
    previous_context = getattr(
        model,
        _VALIDATION_GRAPH_CONTEXT_ATTR,
        _VALIDATION_GRAPH_CONTEXT_MISSING,
    )
    setattr(
        model,
        _VALIDATION_GRAPH_CONTEXT_ATTR,
        ("perturbed", tuple(sorted((str(k), str(v)) for k, v in active.items()))),
    )
    try:
        hooks.install()
        try:
            yield
        finally:
            hooks.remove()
    finally:
        if previous_context is _VALIDATION_GRAPH_CONTEXT_MISSING:
            try:
                delattr(model, _VALIDATION_GRAPH_CONTEXT_ATTR)
            except AttributeError:
                pass
        else:
            setattr(model, _VALIDATION_GRAPH_CONTEXT_ATTR, previous_context)


def _active_assignment(assignment: Mapping[str, str]) -> dict[str, str]:
    passthrough = {"BF16", "FP16", "FLOAT16", "FLOAT", "FP8_SOURCE"}
    return {
        name: fmt
        for name, fmt in assignment.items()
        if str(fmt).upper() not in passthrough
    }


def _wikitext_ppl(
    *,
    model,
    tokenizer,
    load_dataset,
    cache_dir: Path,
    device,
    n_tokens: int,
    progress: bool,
    max_window_tokens: int | None = None,
    run=None,
) -> float:
    input_ids = _load_wikitext_ids(
        tokenizer,
        load_dataset,
        cache_dir=cache_dir,
        split="test",
        n_tokens=max(int(n_tokens), 2),
    )
    seq_len = int(input_ids.size(1))
    if seq_len < 2:
        raise ValueError("WikiText tokenization produced fewer than two tokens")

    # Chunked (non-overlapping-window) PPL: the token stream is split into
    # disjoint windows and each window is scored independently, so the first
    # token of every window sees no context from the previous window. This is
    # deliberately NOT strided/sliding-window evaluation. The env knob keeps
    # its historical name for compatibility but sets the window (chunk) size.
    max_window = _wikitext_window_limit() if max_window_tokens is None else max_window_tokens
    window_len = min(_model_context_length(model, tokenizer), max_window, seq_len)
    window_len = max(int(window_len), 2)
    windows = _wikitext_windows(seq_len, window_len)

    def _loss_forward(model, input_ids, target_labels):
        return model(input_ids, labels=target_labels).loss

    def score(model, ids):
        rows = []
        for i in _progress_iter(ids, progress, "wikitext-ppl"):
            begin, end = windows[i]
            window = input_ids[:, begin:end].to(device if run is None else next(model.parameters()).device)
            labels = window.clone()
            # When output cloning is disabled this scalar is read immediately and
            # never held across another validation graph replay.
            loss = _validation_cuda_graph_run(
                "wikitext-ppl-loss",
                model,
                partial(_loss_forward, model),
                window,
                labels,
            )
            # The HF causal-LM loss is the mean NLL over the window's shifted
            # targets — (L - 1) of them, the first token has no prediction.
            # Weight each window by that true target count so the remainder
            # window is not overweighted by L / (L - 1).
            rows.append((float(loss.detach().float().item()), end - begin - 1))
            del loss, labels, window
            home = device if run is None else next(model.parameters()).device
            if getattr(home, "type", None) == "cuda":
                import gc
                import torch

                gc.collect()
                with torch.cuda.device(home):
                    torch.cuda.empty_cache()
        return rows

    return _measure_units(run, "ppl_wikitext", [_ids_sha256(input_ids), seq_len, window_len], len(windows), score, model)


def _wikitext_windows(seq_len, window_len):
    """The disjoint windows. A 1-token remainder window has no prediction targets."""
    return [(begin, min(begin + window_len, seq_len)) for begin in range(0, seq_len, window_len) if seq_len - begin > 1]


def _ids_sha256(ids) -> str:
    return bytes_sha256hex(ids.detach().cpu().contiguous().numpy().tobytes())


def _wikitext_window_limit() -> int:
    raw_window = os.environ.get("PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE")
    if not raw_window:
        return 2048
    try:
        return max(2, int(raw_window))
    except ValueError as exc:
        raise ValueError("PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE must be an integer") from exc


def _load_wikitext_ids(
    tokenizer,
    load_dataset,
    *,
    cache_dir: Path,
    split: str,
    n_tokens: int | None = None,
):
    last_error: Exception | None = None
    for dataset_name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(
                dataset_name,
                "wikitext-2-raw-v1",
                split=split,
                cache_dir=str(cache_dir / "datasets"),
            )
            break
        except Exception as exc:
            last_error = exc
    else:
        assert last_error is not None
        raise last_error
    text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    ids = enc.input_ids
    if n_tokens is not None:
        ids = ids[:, : int(n_tokens)]
    return ids.contiguous()


def _mmlu_accuracy(
    *,
    model,
    tokenizer,
    load_dataset,
    cache_dir: Path,
    device,
    n_questions: int,
    progress: bool,
    run=None,
) -> float:
    if int(n_questions) <= 0:
        # Caller opted out of MMLU. Return NaN so downstream metric handling
        # treats it as missing instead of failing on a zero-question loop.
        return float("nan")
    rows = _load_mmlu_rows(load_dataset, cache_dir)
    questions = _select_diverse_mmlu(rows, int(n_questions))
    if not questions:
        raise ValueError("MMLU dataset yielded no usable multiple-choice rows")

    def score(model, ids):
        rows = []
        for i in _progress_iter(ids, progress, "mmlu-acc"):
            item = questions[i]
            prompt = _format_mmlu_prompt(item["question"], item["choices"])
            scores = [
                _choice_letter_nll(model, tokenizer, prompt, idx, device if run is None else next(model.parameters()).device)
                for idx in range(len(item["choices"]))
            ]
            # The first choice wins a tie.
            predicted = min(range(len(scores)), key=scores.__getitem__)
            rows.append(int(predicted == item["answer_index"]))
        return rows

    return _measure_units(run, "ppl_mmlu_acc", DIRECT_ASCII_INDENT2_LAX.sha256(questions), len(questions), score, model)


def _load_mmlu_rows(load_dataset, cache_dir: Path):
    errors: list[str] = []
    for dataset_name in ("cais/mmlu", "lukaemon/mmlu"):
        for split in ("test", "validation", "dev"):
            try:
                return load_dataset(
                    dataset_name,
                    "all",
                    split=split,
                    cache_dir=str(cache_dir / "datasets"),
                )
            except Exception as exc:
                errors.append(f"{dataset_name}/{split}: {exc}")
    raise RuntimeError("could not load an MMLU dataset: " + " | ".join(errors[-3:]))


def _select_diverse_mmlu(rows, n_questions: int) -> list[dict]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        item = _normalise_mmlu_row(dict(row))
        if item is None:
            continue
        groups.setdefault(item["subject"], []).append(item)
    selected: list[dict] = []
    offsets = {subject: 0 for subject in groups}
    subjects = sorted(groups)
    while len(selected) < n_questions and subjects:
        advanced = False
        for subject in list(subjects):
            idx = offsets[subject]
            group = groups[subject]
            if idx >= len(group):
                subjects.remove(subject)
                continue
            selected.append(group[idx])
            offsets[subject] = idx + 1
            advanced = True
            if len(selected) >= n_questions:
                break
        if not advanced:
            break
    return selected


def _normalise_mmlu_row(row: Mapping[str, Any]) -> dict | None:
    question = row.get("question") or row.get("input") or row.get("prompt")
    if not isinstance(question, str) or not question.strip():
        return None

    choices = row.get("choices")
    if choices is None:
        choices = [row.get(letter) for letter in ("A", "B", "C", "D")]
    if not isinstance(choices, (list, tuple)) or len(choices) < 2:
        return None
    choices = [str(choice) for choice in choices if choice is not None]
    if len(choices) < 2 or len(choices) > len(MMLU_LETTERS):
        return None

    answer = row.get("answer", row.get("target", row.get("label")))
    answer_index = _answer_to_index(answer, choices)
    if answer_index is None or answer_index >= len(choices):
        return None

    subject = (
        row.get("subject")
        or row.get("category")
        or row.get("task")
        or row.get("subfield")
        or "all"
    )
    return {
        "subject": str(subject),
        "question": question.strip(),
        "choices": choices,
        "answer_index": int(answer_index),
    }


def _answer_to_index(answer: Any, choices: list[str]) -> int | None:
    if isinstance(answer, bool) or answer is None:
        return None
    if isinstance(answer, int):
        return int(answer)
    text = str(answer).strip()
    if text.isdigit():
        return int(text)
    upper = text.upper()
    if len(upper) == 1 and upper in MMLU_LETTERS:
        return MMLU_LETTERS.index(upper)
    for idx, choice in enumerate(choices):
        if text == choice or text.lower() == choice.lower():
            return idx
    return None


def _format_mmlu_prompt(question: str, choices: list[str]) -> str:
    parts = [f"Question: {question}"]
    for idx, choice in enumerate(choices):
        parts.append(f"{MMLU_LETTERS[idx]}. {choice}")
    parts.append("Answer with the letter of the correct option.\nAnswer:")
    return "\n".join(parts)


def _choice_letter_nll(model, tokenizer, prompt: str, choice_idx: int, device) -> float:
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0]
    answer_ids = tokenizer(
        " " + MMLU_LETTERS[choice_idx],
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0]
    if int(answer_ids.numel()) == 0:
        answer_ids = tokenizer(
            MMLU_LETTERS[choice_idx],
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids[0]
    max_len = _model_context_length(model, tokenizer)
    max_prompt = max(1, max_len - int(answer_ids.numel()))
    if int(prompt_ids.numel()) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    input_ids = _cat_token_ids(prompt_ids, answer_ids).unsqueeze(0).to(device)
    labels = input_ids.clone()
    labels[:, : int(prompt_ids.numel())] = -100

    def _loss_forward(choice_input_ids, choice_labels):
        return model(choice_input_ids, labels=choice_labels).loss

    # When output cloning is disabled this scalar is consumed immediately for
    # the NLL value and is not retained across graph replays.
    loss = _validation_cuda_graph_run(
        "mmlu-choice-loss",
        model,
        _loss_forward,
        input_ids,
        labels,
    )
    return float(loss.detach().float().item()) * float(answer_ids.numel())


def _cat_token_ids(left, right):
    import torch

    return torch.cat([left, right], dim=0)


def _end_kl(
    *,
    model,
    tokenizer,
    load_dataset,
    assignment: Mapping[str, str],
    cache_dir: Path,
    device,
    calib_seqlen: int,
    calib_n_samples: int,
    calib_split: str,
    calib_seed: int,
    cal_hash: str,
    progress: bool,
    production_weight_cache=None,
    run=None,
) -> float:
    active = _active_assignment(assignment)
    if not active:
        return 0.0

    import torch
    from .kl_measurement import CUDAGraphRegistry, _env_cuda_graphs_enabled_for_call_count, measure_assignment_kl

    calib_ids = _fixed_calib_ids(
        tokenizer,
        load_dataset,
        cache_dir=cache_dir,
        n_samples=int(calib_n_samples),
        seqlen=int(calib_seqlen),
        split=str(calib_split),
        seed=int(calib_seed),
    )
    # The graph mode depends on the number of samples. A part of the samples must not change it.
    graphs = _env_cuda_graphs_enabled_for_call_count(
        "PRISMAQUANT_KL_CUDA_GRAPHS", default="auto", call_count=int(calib_ids.size(0)), min_calls=16)

    def _logits_forward(model, batch_ids):
        return model(batch_ids).logits[:, -1:, :].clone()

    def score(model, ids):
        ids = list(ids)
        if not ids:
            return []
        samples, ref_log_probs = calib_ids[ids], []
        for i in _progress_iter(range(len(ids)), progress, "end-kl-ref"):
            batch = samples[i:i + 1].to(device if run is None else next(model.parameters()).device)
            # The logits are immediately transformed into a detached log-softmax
            # tensor before the next replay can overwrite the static graph output.
            logits = _validation_cuda_graph_run(
                "end-kl-ref-logits",
                model,
                partial(_logits_forward, model),
                batch,
            )
            ref_log_probs.append(torch.log_softmax(logits.float(), dim=-1).detach())
        work_root = cache_dir / "end_kl"
        work_root.mkdir(parents=True, exist_ok=True)
        return [float(value) for value in measure_assignment_kl(
            model,
            active,
            samples,
            ref_log_probs,
            work_root=work_root,
            # The reference above is built at the last token only
            # (logits[:, -1:, :]); the KL scope MUST match it. Left
            # unspecified, the scope resolves from PRISMAQUANT_FULL_SEQUENCE_KL
            # and a [1,1,V] teacher silently broadcasts against [1,T,V]
            # student log-probs (audit M7). measure_assignment_kl also
            # hard-fails on any teacher/student shape mismatch now.
            kl_scope="last_token",
            production_weight_cache=production_weight_cache,
            use_cuda_graphs=graphs,
            return_per_sequence=True,
            graph_registry=None if run is None else CUDAGraphRegistry(label="validation-end-kl"),
        )[1]]

    return _measure_units(run, "end_kl", _ids_sha256(calib_ids), int(calib_ids.size(0)), score, model)


def _fixed_calib_ids(
    tokenizer,
    load_dataset,
    *,
    cache_dir: Path,
    n_samples: int,
    seqlen: int,
    split: str = "test",
    seed: int = 42,
):
    import torch

    ids = _load_wikitext_ids(
        tokenizer,
        load_dataset,
        cache_dir=cache_dir,
        split=split,
        n_tokens=None,
    )[0]
    if int(ids.numel()) < seqlen + 1:
        repeats = math.ceil((seqlen + 1) / max(int(ids.numel()), 1))
        ids = ids.repeat(repeats)
    max_start = max(int(ids.numel()) - int(seqlen), 0)
    rng = random.Random(int(seed))
    if max_start >= n_samples:
        starts = rng.sample(range(max_start), n_samples)
    else:
        starts = [
            min(max_start, int(i * max_start / max(n_samples, 1)))
            for i in range(n_samples)
        ]
    return torch.stack([ids[s:s + seqlen] for s in starts], dim=0).contiguous()


def _model_context_length(model, tokenizer) -> int:
    cfg = getattr(model, "config", None)
    for name in ("max_position_embeddings", "n_positions", "seq_length"):
        value = getattr(cfg, name, None)
        if isinstance(value, int) and 1 < value < 10_000_000:
            return value
    value = getattr(tokenizer, "model_max_length", None)
    if isinstance(value, int) and 1 < value < 10_000_000:
        return value
    return 2048


def _progress_iter(iterable, progress: bool, desc: str):
    if not progress:
        return iterable
    try:
        from tqdm.auto import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc)


def _load_layer_config_input(layer_config: Mapping | str | Path) -> tuple[dict, Path | None]:
    if isinstance(layer_config, Mapping):
        return dict(layer_config), None
    path = Path(layer_config)
    with open(path) as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: layer_config is not a JSON object")
    return payload, path


def _layer_config_to_assignment(layer_config: Mapping[str, Any]) -> dict[str, str]:
    assignment: dict[str, str] = {}
    for name, entry in layer_config.items():
        if is_layer_config_meta_key(name):
            continue
        fmt = _entry_format_name(entry)
        if fmt is None:
            raise ValueError(f"could not map layer_config entry for {name!r}: {entry!r}")
        assignment[str(name)] = fmt
    return assignment


def _entry_format_name(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, int) and not isinstance(entry, bool):
        return {16: "BF16", 8: "INT8_W8A16", 4: "INT4_W4A16_g128"}.get(entry)
    if not isinstance(entry, Mapping):
        return None

    try:
        from . import format_registry as fr

        for name, spec in fr.REGISTRY.items():
            cfg = spec.autoround_config()
            keys = set(entry) | set(cfg)
            if all(entry.get(key) == cfg.get(key) for key in keys):
                return name
    except Exception:
        pass

    data_type = str(entry.get("data_type", "")).lower()
    bits = _optional_int(entry.get("bits"))
    group_size = _optional_int(entry.get("group_size"))
    act_bits = _optional_int(entry.get("act_bits"))

    if data_type == "float" and bits in {16, 32}:
        return "BF16"
    if data_type == "nv_fp" and bits == 4:
        return "NVFP4" if act_bits == 4 else "NVFP4A16"
    if data_type == "mx_fp":
        if bits == 4:
            return "MXFP4"
        if bits == 8:
            elt = str(entry.get("weight_element_dtype", "fp8_e4m3")).lower()
            if elt == "fp8_e5m2":
                return "MXFP8_E5M2" if act_bits == 8 else None
            return "MXFP8_E4M3" if act_bits == 8 else "MXFP8A16"
    if data_type == "int":
        if bits == 8:
            return "INT8_W8A16"
        if bits == 4:
            return "INT4_W4A16_g128"
    if data_type in {"fp8_e4m3", "fp8_e5m2"}:
        if group_size == 128 and act_bits == 16:
            return "FP8_SOURCE"
        return "FP8_E4M3" if data_type == "fp8_e4m3" else "FP8_E5M2"
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _sha256_model_reference(model_path: str) -> tuple[str, str]:
    path = Path(model_path)
    if path.is_file():
        return _hash_chunks(_file_chunks(path)), "local_content"
    if path.is_dir():
        return _hash_chunks(chunk for child in sorted(p for p in path.rglob("*") if p.is_file()) for chunk in (
            child.relative_to(path).as_posix().encode("utf-8") + b"\0", *_file_chunks(child))), "local_content"
    return bytes_sha256hex(f"hf:{model_path}".encode("utf-8")), "remote_identifier"


_HASH_CHUNK_BYTES, _HASH_READS_AHEAD = 16 * 1024 * 1024, 8


class _HashedFile:
    """One descriptor for every read of a file, so that no digest mixes two files.

    A hub snapshot names its files by symlinks. The link resolves once here, and the open follows no link.
    """

    def __init__(self, path: Path):
        self.path = path
        self.stream = open(os.open(os.path.realpath(path, strict=True), os.O_RDONLY | os.O_NOFOLLOW), "rb", buffering=0)
        self.identity = self._signature(os.fstat(self.stream.fileno()))
        self.size = self.identity[2]

    @staticmethod
    def _signature(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def require_unchanged(self):
        if not self.identity == self._signature(os.fstat(self.stream.fileno())) == self._signature(os.stat(self.path)):
            raise ValueError(f"model file changed while hashing: {self.path}")


def _file_chunks(path: Path):
    """The ``(file, offset, size)`` reads of one open file, in order. The file itself ends them: check it, then close it."""
    file = _HashedFile(path)
    return [*((file, start, min(_HASH_CHUNK_BYTES, file.size - start)) for start in range(0, file.size, _HASH_CHUNK_BYTES)), file]


def _read_chunk(file, start: int, size: int) -> bytes:
    raw = os.pread(file.stream.fileno(), size, start)
    while len(raw) < size and (more := os.pread(file.stream.fileno(), size - len(raw), start + len(raw))):
        raw += more
    if len(raw) != size:
        raise ValueError(f"model file changed while hashing: {file.path}")
    return raw


def _hash_chunks(chunks) -> str:
    """Read at most ``_HASH_READS_AHEAD`` chunks ahead on the IO engine. One digest consumes them in order."""
    from .async_prefetcher import AsyncDoubleBufferedPrefetcher
    from .replica_shards import io_pool

    h, chunks, files = IncrementalSha256(), enumerate(chunks), set()
    with ExitStack() as scope:
        scope.callback(lambda: [file.stream.close() for file in files])  # This runs after every read has ended.
        submit = scope.enter_context(io_pool(_HASH_READS_AHEAD))
        reads = scope.enter_context(closing(AsyncDoubleBufferedPrefetcher(submit, slots=_HASH_READS_AHEAD)))
        waiting = {}  # position -> literal bytes, the end of a file, or None for a read
        def fill():
            for position, chunk in islice(chunks, _HASH_READS_AHEAD - len(waiting)):
                waiting[position] = None if isinstance(chunk, tuple) else chunk
                if not isinstance(chunk, bytes):
                    files.add(chunk[0] if isinstance(chunk, tuple) else chunk)
                if waiting[position] is None:
                    reads.ahead(position, _read_chunk, *chunk)
        fill()
        while waiting:
            position = next(iter(waiting))
            chunk = waiting.pop(position)
            if isinstance(chunk, _HashedFile):
                chunk.require_unchanged()
                chunk.stream.close()
                files.remove(chunk)
            else:
                h.update(reads.take(position) if chunk is None else chunk)
            fill()
    return h.hexdigest()


def _format_histogram_from_layer_config(layer_config: Mapping[str, Any]) -> dict:
    counts: dict[str, int] = {}
    for name, entry in layer_config.items():
        if is_layer_config_meta_key(name):
            continue
        fmt = _entry_format_name(entry) or _entry_label(entry)
        counts[fmt] = counts.get(fmt, 0) + 1
    return dict(sorted(counts.items()))


def _entry_label(entry: Any) -> str:
    if isinstance(entry, Mapping):
        data_type = entry.get("data_type", "unknown")
        bits = entry.get("bits", "?")
        return f"{data_type}:{bits}"
    return str(entry)


def _infer_target_bpp(path: Path | None) -> float:
    if path is None:
        return 0.0
    match = re.search(r"bpp[_-]([0-9]+(?:\.[0-9]+)?)", path.name)
    return float(match.group(1)) if match else 0.0


def _main_validate(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m prismaquant.validation_harness")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer-config", required=True)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--n-wikitext-tokens", type=int, default=65536)
    ap.add_argument("--n-mmlu-questions", type=int, default=200)
    ap.add_argument("--calib-seqlen", type=int, default=512)
    ap.add_argument("--calib-n-samples", type=int, default=8)
    ap.add_argument("--calib-split", default="test")
    ap.add_argument("--calib-seed", type=int, default=42)
    ap.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    ap.add_argument("--artifact-path", default=None)
    ap.add_argument("--target-bpp", type=float, default=None)
    ap.add_argument("--achieved-bpp", type=float, default=None)
    ap.add_argument("--notes", default="")
    parts = ap.add_mutually_exclusive_group()
    parts.add_argument("--shard", help="Score part INDEX/COUNT of all windows, questions and samples. Needs --shard-out.")
    parts.add_argument("--join", nargs="+", metavar="PATH[@SHA256]", help="Compute the metrics from all shard files. No model runs.")
    ap.add_argument("--shard-out", type=Path)
    args = ap.parse_args(argv)
    if (args.shard is None) != (args.shard_out is None):
        ap.error("--shard and --shard-out go together")
    from .replica_shards import load_shard, parse_shard, write_shard

    metrics = validate_artifact(
        args.model,
        args.layer_config,
        cache_dir=Path(args.cache_dir),
        device=args.device,
        dtype=args.dtype,
        n_wikitext_tokens=args.n_wikitext_tokens,
        n_mmlu_questions=args.n_mmlu_questions,
        calib_seqlen=args.calib_seqlen,
        calib_n_samples=args.calib_n_samples,
        calib_split=args.calib_split,
        calib_seed=args.calib_seed,
        progress=args.progress,
        shard=None if args.shard is None else parse_shard(args.shard),
        shards=None if args.join is None else [load_shard(path) for path in args.join],
    )
    if args.shard is not None:
        print(write_shard(args.shard_out, metrics))
        return 0
    output = dict(metrics)
    if args.register:
        layer_config, layer_config_path = _load_layer_config_input(args.layer_config)
        target_bpp = (
            float(args.target_bpp)
            if args.target_bpp is not None
            else _infer_target_bpp(layer_config_path)
        )
        achieved_bpp = (
            float(args.achieved_bpp)
            if args.achieved_bpp is not None
            else target_bpp
        )
        record = ArtifactRecord(
            record_id=new_record_id(),
            model_path=args.model,
            artifact_path=args.artifact_path,
            layer_config_sha=metrics["layer_config_sha"],
            layer_config_path=str(layer_config_path) if layer_config_path else None,
            target_bpp=target_bpp,
            achieved_bpp=achieved_bpp,
            format_histogram=_format_histogram_from_layer_config(layer_config),
            ppl_wikitext=metrics["ppl_wikitext"],
            ppl_mmlu_acc=metrics["ppl_mmlu_acc"],
            end_kl=metrics["end_kl"],
            eval_meta=metrics["eval_meta"],
            created_at=utc_timestamp(),
            notes=args.notes,
        )
        ArtifactRegistry(args.registry).add(record)
        output["record_id"] = record.record_id
        output["registry"] = args.registry
    print(DIRECT_ASCII_INDENT2_LAX.text(output))
    return 0


def _main_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m prismaquant.validation_harness compare")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--baseline-id", required=True)
    args = ap.parse_args(argv)
    result = ArtifactRegistry(args.registry).compare(args.candidate_id, args.baseline_id)
    print(DIRECT_ASCII_INDENT2_LAX.text(result))
    return 0 if result["pass"] else 1


def _main_list(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m prismaquant.validation_harness list")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    ap.add_argument("--model", required=True)
    args = ap.parse_args(argv)
    records = [record.to_dict() for record in ArtifactRegistry(args.registry).find_by_model(args.model)]
    print(DIRECT_ASCII_INDENT2_LAX.text(records))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "compare":
        return _main_compare(args[1:])
    if args and args[0] == "list":
        return _main_list(args[1:])
    return _main_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
