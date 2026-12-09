#!/usr/bin/env python3
"""Experimental stock-vLLM full-vocabulary KL on the sealed TR3 final panel.

Run a one-window native hook qualification first, then replay its exact
candidate/runtime/topology binding for the whole panel. No core patches.
``--qualify-then-score`` does both in one engine load: it writes the standard
hook qualification, passes it through the same replay check, and only then
scores the rest of the panel.

``--execution-mode compiled`` builds the same engine with ``enforce_eager`` off
and one declared ``--compilation-config`` (PQ #1634). The declared config is
recorded in the engine kwargs, checked against the configuration the
coordinator and every worker resolved, and stamped on each dump. Use
``pair-dumps`` to compare the compiled and eager dumps from the same artifact
and calibration panel. The scorer requires speculative decoding to be off.
It scores one prefill per window. Under FULL_DECODE_ONLY, prefill runs outside
the captured graphs.
"""
from __future__ import annotations

import argparse
import copy
from functools import partial
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from prismaquant_source_bootstrap import activate_prismaquant_source
activate_prismaquant_source()

import numpy as np
import torch

from experiments.glm_tr3_full_vocab import (
    CONTEXT_LENGTH, LOGITS_LAYOUTS, PANEL_SHA256, TOKENIZER_SHA256, VOCAB_SIZE, WINDOW_COUNT,
    PromptLogitsCapture, bound_json, bound_json_bytes, cached_checkpoint_identity,
    collect_tp_result, collect_tp_result2, load_panel, sha256, summarize_panel,
)
from experiments.build_glm_tr3_teacher import producer_identity
from tools.full_kl_teacher_payload import atomic_json_write, canonical_sha256, tokenizer_identity
from tools.gold_engine_options import add_gold_engine_arguments, gold_engine_kwargs
from prismaquant.measurement_fidelity import tr3_kl_fidelity
from tools.serve_fingerprint import (
    checkpoint_guard,
    checkpoint_identity,
    self_manifest,
    staged_checkpoint_view,
)
from tools.spec_decode_guard import refuse_if_spec_decode


#: How the scorer's engine executes. ``eager`` is the historical contract and its
#: engine kwargs and runtime binding are unchanged; ``compiled`` turns
#: ``enforce_eager`` off and declares one compilation config (PQ #1634).
EXECUTION_MODES = ("eager", "compiled")
QUALIFICATION_SCHEMA = "prismaquant.glm_tr3_hook_qualification/1"
BATCH_KL_SCHEMA = "prismaquant.glm_tr3_full_vocabulary_kl/1"
_IMMUTABLE_IMAGE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")

#: The compilation-config keys a compiled run states, and the only ones it may
#: state: ``LLM()`` filters a dict compilation config through ``is_init_field``
#: and drops any other key silently, so an extra key is refused, not lost.
COMPILATION_FIELDS = ("mode", "cudagraph_mode", "cudagraph_capture_sizes")


def parse_compilation_config(text):
    """The declared compilation config of a compiled run, in its one spelling.

    Every field is stated: ``mode`` and ``cudagraph_mode`` as upper-case member
    names, the capture sizes as a strictly ascending list of positive integers
    no larger than the scorer's batch. The engine must resolve to exactly these
    values. A field the runtime overrides refuses at observation rather than
    scoring another configuration: GLM-5.3 auto-enables breakable CUDA graphs,
    which force ``mode`` to NONE, so a declared VLLM_COMPILE refuses there.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"compilation config must be JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise ValueError("compilation config must be a JSON object")
    if sorted(value) != sorted(COMPILATION_FIELDS):
        raise ValueError("compilation config must state exactly " + ", ".join(COMPILATION_FIELDS)
                         + "; got " + (", ".join(sorted(value)) or "no field"))
    for key in ("mode", "cudagraph_mode"):
        name = value[key]
        if not isinstance(name, str) or not name or name != name.upper():
            raise ValueError(f"compilation config {key} must be an upper-case member name")
    if value["cudagraph_mode"] == "NONE":
        raise ValueError("a compiled run captures CUDA graphs; cudagraph_mode NONE is the eager contract")
    sizes = value["cudagraph_capture_sizes"]
    if (not isinstance(sizes, list) or not sizes
            or any(type(size) is not int or not 0 < size <= CONTEXT_LENGTH + 1 for size in sizes)
            or sizes != sorted(set(sizes))):
        raise ValueError("cudagraph_capture_sizes must be a strictly ascending list of positive "
                         f"integers no larger than the scorer's batch of {CONTEXT_LENGTH + 1} tokens")
    return {key: copy.deepcopy(value[key]) for key in COMPILATION_FIELDS}


def declared_compilation(args):
    """None for an eager run; the parsed compilation config of a compiled run."""
    mode = getattr(args, "execution_mode", "eager")
    text = getattr(args, "compilation_config", None)
    if mode not in EXECUTION_MODES:
        raise ValueError("execution mode must be one of " + ", ".join(EXECUTION_MODES))
    if mode == "eager":
        if text is not None:
            raise ValueError("--compilation-config applies only to --execution-mode compiled")
        return None
    if text is None:
        raise ValueError("--execution-mode compiled requires --compilation-config")
    return parse_compilation_config(text)


def _member_name(value):
    """An enum member's name; any other value unchanged, so it cannot pass as a name."""
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else value


def load_teacher(path, digest, panel):
    value = bound_json(path, digest)
    if (value.get("schema") != "prismaquant.glm_tr3_raw_teacher/1"
            or value.get("panel_sha256") != PANEL_SHA256
            or value.get("tokenizer_json_sha256") != TOKENIZER_SHA256
            or value.get("vocab_size") != VOCAB_SIZE
            or value.get("context_length") != CONTEXT_LENGTH
            or value.get("raw_logits_dtype") != "float32"
            or value.get("score_positions") != "causal-0-through-2046"
            or len(value.get("windows", [])) != len(panel["windows"])):
        raise ValueError("teacher does not bind the exact raw-logits final panel")
    for row, window in zip(value["windows"], panel["windows"]):
        if (row["window_id"] != window["window_id"] or row["tokens_sha256"] != window["tokens_sha256"]
                or row["shape"] != [CONTEXT_LENGTH - 1, VOCAB_SIZE] or row["dtype"] != "float32"
                or row["path"] != window["window_id"] + ".logits.npy"):
            raise ValueError("teacher window order/geometry/token binding mismatch")
    return value


def language_model_owner(model):
    """Resolve only the two published GLM5Next wrappers through their contract."""
    name = type(model).__name__
    if name == "Glm5NextForCausalLM":
        return model, "self"
    if name == "Glm5NextForConditionalGeneration":
        accessor = getattr(model, "get_language_model", None)
        owner = accessor() if callable(accessor) else None
        if (owner is not getattr(model, "language_model", None)
                or type(owner).__name__ != "Glm5NextForCausalLM"):
            raise ValueError("GLM conditional wrapper did not expose its declared language model")
        return owner, "get_language_model() == language_model"
    raise ValueError(f"unsupported native logits owner: {name}")


def attention_runtime(text_model):
    result = []
    for name, module in text_model.named_modules():
        accessor = getattr(module, "get_attn_backend", None)
        if callable(accessor):
            backend = accessor()
            if not inspect.isclass(backend):
                raise ValueError("attention backend accessor did not return its implementation class")
            cache = getattr(module, "kv_cache", None)
            result.append({"module": name, "backend": backend.__module__ + "." + backend.__qualname__,
                           "backend_source_sha256": sha256(inspect.getfile(backend)),
                           "kv_cache_dtype": str(getattr(module, "kv_cache_dtype", None)),
                           "cache_dtype": str(getattr(module, "cache_dtype", None)),
                           "allocated_kv_cache": ({"dtype": str(cache.dtype), "shape": list(cache.shape),
                                                   "device": str(cache.device)}
                                                  if isinstance(cache, torch.Tensor) else None)})
    if not result:
        raise ValueError("native GLM exposes no observable attention backends")
    return result


def install_capture(model, *, tile_rows, logits_layout="legacy_single"):
    """Public apply_model control RPC; hooks return no replacement tensor."""
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    import vllm
    import vllm.v1.worker.gpu_model_runner as gpu_runner
    text_model, owner_path = language_model_owner(model)
    processor = getattr(text_model, "logits_processor", None)
    if (not isinstance(processor, torch.nn.Module) or not hasattr(processor, "register_forward_hook")
            or getattr(processor, "scale", None) != 1. or getattr(processor, "soft_cap", None) is not None
            or getattr(processor, "vocab_size", None) != VOCAB_SIZE):
        raise ValueError("candidate lacks the unscaled full-vocabulary logits module")
    if hasattr(model, "_tr3_capture"):
        raise ValueError("candidate already has a TR3 capture hook")
    state = PromptLogitsCapture(rank=get_tensor_model_parallel_rank(),
                               world_size=get_tensor_model_parallel_world_size(),
                               rows=CONTEXT_LENGTH - 1, vocab_size=VOCAB_SIZE,
                               tile_rows=tile_rows, logits_layout=logits_layout)
    model._tr3_capture = state
    model._tr3_capture_handle = processor.register_forward_hook(state)
    return {"rank": state.rank, "world_size": state.world_size, "torch": torch.__version__,
            "vllm": vllm.__version__, "model_class": type(model).__qualname__,
            "text_model_class": type(text_model).__qualname__, "logits_owner": owner_path,
            "logits_module_class": type(processor).__qualname__,
            "attention_runtime": attention_runtime(text_model),
            "source_files": {"model": sha256(inspect.getfile(type(model))),
                             "text_model": sha256(inspect.getfile(type(text_model))),
                             "logits_module": sha256(inspect.getfile(type(processor))),
                             "gpu_model_runner": sha256(inspect.getfile(gpu_runner))}}


def load_teacher_window(path, descriptor):
    """One read of a sealed ``.npy`` window: hash the buffer, then view it.

    ``np.load(io.BytesIO(path.read_bytes()))`` holds the window twice on the
    host; on unified memory that second 1.18 GiB copy counts against the GPU.
    The array returned here is a view into the single buffer that was hashed.
    """
    size = descriptor["bytes"]
    buffer = bytearray(size)
    with open(path, "rb") as handle:
        view = memoryview(buffer)
        filled = 0
        while filled < size:
            count = handle.readinto(view[filled:])
            if not count:
                break
            filled += count
        if filled != size or handle.read(1):
            raise ValueError("teacher window bytes changed before GPU preload")
    if hashlib.sha256(buffer).hexdigest() != descriptor["sha256"]:
        raise ValueError("teacher window bytes changed before GPU preload")
    header = io.BytesIO(memoryview(buffer)[:65536])  # header bytes only; small copy
    version = np.lib.format.read_magic(header)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError("teacher array has an unsupported .npy version")
    shape, fortran_order, dtype = readers[version](header)
    offset = header.tell()
    count = int(np.prod(shape, dtype=np.int64))
    if dtype.hasobject or offset + count * dtype.itemsize != size:
        raise ValueError("teacher array geometry/dtype mismatch")
    array = np.frombuffer(buffer, dtype=dtype, count=count, offset=offset)
    return array.reshape(shape[::-1]).transpose() if fortran_order else array.reshape(shape)


def _resident_window(teacher_root, descriptor):
    a = load_teacher_window(Path(teacher_root) / descriptor["path"], descriptor)
    if a.dtype != np.float32 or list(a.shape) != descriptor["shape"]:
        raise ValueError("teacher array geometry/dtype mismatch")
    resident = torch.from_numpy(a).to("cuda")
    del a  # the host staging buffer of this window is released before the next window loads
    return resident


def arm_capture(model, *, index, window_id, descriptor, teacher_root, target_ids,
                descriptor2=None, teacher2_root=None):
    state = model._tr3_capture
    teacher = teacher2 = targets = None
    if state.rank == 0:
        teacher = _resident_window(teacher_root, descriptor)
        if descriptor2 is not None:
            # Optional second teacher: streamed one window at a time, resident on
            # the GPU only until finish() drops it. Host staging is sequential
            # with teacher 1's (freed above), so host peak stays one window.
            teacher2 = _resident_window(teacher2_root, descriptor2)
        targets = torch.tensor(target_ids, dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
    if descriptor2 is None:
        state.arm(index, window_id, teacher, targets)
    else:
        state.arm(index, window_id, teacher, targets, teacher2=teacher2)
    return {"rank": state.rank, "window_id": window_id, "teacher_resident": state.rank == 0}


def finish_capture(model, *, window_id):
    return model._tr3_capture.finish(window_id)


def remove_capture(model):
    model._tr3_capture_handle.remove()
    del model._tr3_capture_handle, model._tr3_capture
    return True


def observed_engine_configuration(llm, *, expected_kv_cache_dtype, requested_kv_cache_dtype=None,
                                  compilation=None):
    config = getattr(llm.llm_engine, "vllm_config", None)
    # Worker-local MLA construction can promote the cache without mutating the
    # coordinator's copied configuration. Keep the requested and resolved
    # states explicit; workers must independently prove the resolved state.
    actual = getattr(getattr(config, "cache_config", None), "cache_dtype", None)
    allowed = {expected_kv_cache_dtype}
    if requested_kv_cache_dtype is not None:
        allowed.add(requested_kv_cache_dtype)
    if actual not in allowed:
        raise ValueError("native coordinator cache_config is neither requested nor declared resolved dtype")
    return observed_configuration(config, expected_kv_cache_dtype=actual, compilation=compilation)


def observed_configuration(config, *, expected_kv_cache_dtype, compilation=None):
    """The resolved engine configuration, refused unless it is the isolated prompt contract.

    ``compilation`` is None for the eager contract (``enforce_eager`` on) and the
    declared compilation config for a compiled run (``enforce_eager`` off), whose
    resolved values are then recorded under ``compilation_config``.
    """
    if config is None:
        raise ValueError("cannot observe the native engine configuration")
    required = {"model_config": {"enforce_eager": compilation is None, "max_model_len": CONTEXT_LENGTH + 1,
                                 "logprobs_mode": "raw_logprobs"},
                "cache_config": {"enable_prefix_caching": False, "cache_dtype": expected_kv_cache_dtype},
                "scheduler_config": {"enable_chunked_prefill": False, "max_num_seqs": 1,
                                     "max_num_batched_tokens": CONTEXT_LENGTH + 1},
                "parallel_config": {"pipeline_parallel_size": 1, "data_parallel_size": 1}}
    observed = {}
    for group, fields in required.items():
        owner = getattr(config, group, None)
        observed[group] = {key: getattr(owner, key, None) for key in fields}
        if observed[group] != fields:
            raise ValueError(f"native engine configuration differs from isolated prompt contract: {group}")
    if getattr(config, "speculative_config", None) is not None:
        raise ValueError("native engine has speculative decoding configured")
    if getattr(getattr(config.model_config, "multimodal_config", None), "language_model_only", None) is not True:
        raise ValueError("native engine did not observe the explicit language-model-only contract")
    observed["language_model_only"] = True
    if compilation is not None:
        owner = getattr(config, "compilation_config", None)
        sizes = getattr(owner, "cudagraph_capture_sizes", None)
        resolved = {"mode": _member_name(getattr(owner, "mode", None)),
                    "cudagraph_mode": _member_name(getattr(owner, "cudagraph_mode", None)),
                    "cudagraph_capture_sizes": list(sizes) if isinstance(sizes, (list, tuple)) else sizes}
        differing = [key for key in COMPILATION_FIELDS if resolved[key] != compilation[key]]
        if differing:
            raise ValueError("native engine compilation differs from the declared compiled contract: "
                             + ", ".join(differing))
        observed["compilation_config"] = resolved
    return observed


def observed_worker_configuration(worker, *, expected_kv_cache_dtype, logits_layout="legacy_single",
                                  compilation=None):
    """Public control RPC observes worker-local promotion after model loading.

    The worker's own configuration is checked, so a CUDA-graph mode the model
    runner resolves differently from the coordinator (a backend that cannot
    capture it) refuses here.
    """
    config = observed_configuration(getattr(worker, "vllm_config", None),
                                    expected_kv_cache_dtype=expected_kv_cache_dtype,
                                    compilation=compilation)
    runner = getattr(worker, "model_runner", None)
    worker_dtype = getattr(getattr(worker, "cache_config", None), "cache_dtype", None)
    runner_dtype = getattr(getattr(runner, "cache_config", None), "cache_dtype", None)
    storage_dtype = getattr(runner, "kv_cache_dtype", None)
    if (worker_dtype != expected_kv_cache_dtype or runner_dtype != expected_kv_cache_dtype
            or not isinstance(storage_dtype, torch.dtype)):
        raise ValueError("native worker/runner KV cache differs from the declared observed dtype")
    state = getattr(getattr(runner, "model", None), "_tr3_capture", None)
    if state is None:
        raise ValueError("native worker configuration has no installed capture owner")
    layout_source = None
    if logits_layout == "vllm_v2_chunk1024":
        prompt_worker = getattr(runner, "prompt_logprobs_worker", None)
        if (type(runner).__module__ != "vllm.v1.worker.gpu.model_runner"
                or type(runner).__name__ != "GPUModelRunner"
                or type(prompt_worker).__module__ != "vllm.v1.worker.gpu.sample.prompt_logprob"
                or type(prompt_worker).__name__ != "PromptLogprobsWorker"):
            raise ValueError("declared V2 prompt layout requires the native V2 prompt worker")
        layout_source = {"runner_class": type(runner).__module__ + "." + type(runner).__name__,
                         "runner_source_sha256": sha256(inspect.getfile(type(runner))),
                         "prompt_worker_class": type(prompt_worker).__module__ + "." + type(prompt_worker).__name__,
                         "prompt_worker_source_sha256": sha256(inspect.getfile(type(prompt_worker)))}
    return {"rank": state.rank, "configuration": config,
            "worker_cache_dtype": worker_dtype, "runner_cache_dtype": runner_dtype,
            # Assigned before model construction in the pinned GPU runner;
            # unlike each attention module's allocated cache, this may predate
            # sparse MLA's worker-local dtype promotion.
            "runner_initial_kv_dtype": str(storage_dtype),
            "logits_layout": logits_layout, "prompt_layout_source": layout_source}


def route_diagnostics(model, *, require_exl3):
    # Observe only an already loaded module. Importing a plugin for measurement
    # would itself change the serving process's extension residency.
    module = sys.modules.get("vllm.model_executor.layers.quantization.exl3")
    function = getattr(module, "exl3_fat_diag", None)
    if require_exl3 and not callable(function):
        raise ValueError("EXL3 worker has no loaded exl3_fat_diag observer")
    return {"rank": model._tr3_capture.rank,
            "exl3": function() if callable(function) else None,
            "exl3_source_sha256": sha256(inspect.getfile(module)) if module is not None else None}


def verify_exl3_route_delta(before, after, *, world_size):
    if (len(before) != world_size or len(after) != world_size
            or sorted(r["rank"] for r in before) != list(range(world_size))
            or sorted(r["rank"] for r in after) != list(range(world_size))):
        raise ValueError("EXL3 route receipt requires every TP rank")
    prior = {r["rank"]: r for r in before}
    for row in after:
        old = prior[row["rank"]]
        diag, initial = row["exl3"], old["exl3"]
        if (not isinstance(diag, dict) or not isinstance(initial, dict)
                or row["exl3_source_sha256"] != old["exl3_source_sha256"]
                or diag.get("tp_rank") != row["rank"] or diag.get("tp_size") != world_size
                or diag.get("prefill_layer_calls", 0) <= initial.get("prefill_layer_calls", 0)):
            raise ValueError("EXL3 route receipt has no attributable scored-prefill counter delta")


def verify_prompt_alignment(output, tokens, reports):
    if list(output.prompt_token_ids) != tokens or len(output.prompt_logprobs or []) != len(tokens):
        raise ValueError("vLLM returned different prompt token order/length")
    owner = next(row for row in reports if row["rank"] == 0)
    hook_values = owner.get("target_logprobs")
    if hook_values is None or len(hook_values) != len(tokens) - 1:
        raise ValueError("missing native prompt alignment evidence")
    emitted = []
    for index in range(1, len(tokens)):
        entry = output.prompt_logprobs[index]
        if entry is None or tokens[index] not in entry:
            raise ValueError("vLLM omitted a target prompt logprob")
        emitted.append(float(entry[tokens[index]].logprob))
    actual, expected = np.asarray(hook_values), np.asarray(emitted)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("nonfinite native prompt alignment evidence")
    error = float(np.max(np.abs(actual - expected)))
    if error > 1e-4:
        raise ValueError(f"hook causal row alignment disagrees with vLLM prompt scores: {error}")
    return {"positions": len(emitted), "max_abs_target_logprob_error": error,
            "tolerance": 1e-4, "passed": True}


def write_runtime_observation(output, runtime_binding):
    """Retain initialized state even when later native scoring fails closed."""
    output = Path(output)
    digest = canonical_sha256(runtime_binding)
    path = output.with_name(f"{output.stem}.runtime-{digest}.json")
    atomic_json_write({"schema": "prismaquant.glm_tr3_runtime_observation/1",
                       "stage": "initialized_before_scoring", "scored_windows": 0,
                       "runtime_binding_sha256": digest, "runtime_binding": runtime_binding}, path)
    return path


def qualification_runtime_differences(qualified, observed, *, limit=8):
    """Compare replay semantics without treating free-memory capacity as layout.

    These native backends declare ``get_kv_cache_shape(num_blocks, ...)``
    with num_blocks as dimension zero. Keep their raw allocations in both
    receipts; only this comparison ignores that positive block count. Every
    other field, including backend source, dtype and remaining dimensions,
    still compares exactly. Unknown backend layouts receive no exception.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("difference limit must be a positive integer")
    capacity_axis_backends = {
        "vllm.v1.attention.backends.mla.indexer.DeepseekV32IndexerBackend": 3,
        "vllm.v1.attention.backends.mla.indexer.KpoolTailBackend": 4,
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse.FlashInferMLASparseSM120Backend": 3,
    }

    def semantics(binding):
        if not isinstance(binding, dict):
            raise ValueError("runtime binding must be an object")
        value = copy.deepcopy(binding)
        for worker_index, worker in enumerate(value["worker_runtime"]):
            for attention_index, attention in enumerate(worker["attention_runtime"]):
                rank = capacity_axis_backends.get(attention["backend"])
                cache = attention["allocated_kv_cache"]
                if rank is None or cache is None:
                    continue
                shape = cache["shape"]
                if (not isinstance(shape, list) or len(shape) != rank
                        or any(type(size) is not int or size <= 0 for size in shape)):
                    path = (f'$["worker_runtime"][{worker_index}]'
                            f'["attention_runtime"][{attention_index}]'
                            '["allocated_kv_cache"]["shape"]')
                    raise ValueError(f"{path}: native allocated KV shape must have positive dimensions")
                shape[0] = None
        return value

    normalized = []
    for side, binding in (("qualified", qualified), ("observed", observed)):
        try:
            normalized.append(semantics(binding))
        except (KeyError, TypeError, ValueError) as error:
            return [f"{side} runtime binding invalid: {error}"]
    differences = []

    def compare(left, right, path):
        if len(differences) >= limit:
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                child = f"{path}[{json.dumps(key)}]"
                if key not in left or key not in right:
                    differences.append(child)
                else:
                    compare(left[key], right[key], child)
                if len(differences) >= limit:
                    break
        elif isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                differences.append(f"{path}.length")
            for index, (first, second) in enumerate(zip(left, right)):
                if len(differences) >= limit:
                    break
                compare(first, second, f"{path}[{index}]")
        elif left != right:
            differences.append(path)

    compare(*normalized, "$")
    return differences


def qualification_runtime_matches(qualified, observed):
    return not qualification_runtime_differences(qualified, observed)


def require_native_qualification(qualification, runtime_binding):
    """Fail closed with bounded differing paths, without dumping bound values."""
    if qualification.get("schema") != QUALIFICATION_SCHEMA:
        raise ValueError("native qualification has invalid schema")
    if qualification.get("passed") is not True:
        raise ValueError("native qualification passed must be true")
    differences = qualification_runtime_differences(
        qualification.get("runtime_binding"), runtime_binding)
    if differences:
        raise ValueError("native qualification differs from this candidate/runtime/teacher/topology; "
                         "first differing paths (up to 8): " + "; ".join(differences))


def _paired_runtime(binding, execution_mode):
    """Check each mode's configuration before comparing the shared fields."""
    binding = copy.deepcopy(binding)
    mode = binding.pop("execution_mode", "eager")
    if mode not in EXECUTION_MODES or execution_mode != mode:
        raise ValueError("dump execution mode disagrees with its runtime binding")
    eager = mode == "eager"
    engine = binding["engine_kwargs"]
    if engine.pop("enforce_eager") is not eager or ("compilation_config" in engine) == eager:
        raise ValueError("requested engine configuration disagrees with the execution mode")
    declared = engine.pop("compilation_config", None)
    if not eager:
        declared = parse_compilation_config(json.dumps(declared))
    engine.pop("model")  # The checkpoint identity covers bytes at either path.

    tp = engine["tensor_parallel_size"]
    workers = binding["observed_worker_configuration"]
    runtime = binding["worker_runtime"]
    if (type(tp) is not int or tp < 1 or len(workers) != tp or len(runtime) != tp
            or any(type(row["rank"]) is not int or row["rank"] != rank
                   for rows in (workers, runtime) for rank, row in enumerate(rows))
            or any(type(row["world_size"]) is not int or row["world_size"] != tp for row in runtime)):
        raise ValueError("dump lacks complete TP rank evidence")
    if any(type(engine[key]) is not int for key in (
            "max_model_len", "max_num_batched_tokens", "max_num_seqs", "max_logprobs", "nnodes",
            "node_rank", "master_port", "kv_cache_memory_bytes") if key in engine):
        raise ValueError("requested engine geometry must use integers")
    for worker in runtime:
        for attention in worker["attention_runtime"]:
            cache = attention["allocated_kv_cache"]
            if cache is None:
                continue
            shape = cache["shape"]
            if not isinstance(shape, list) or any(type(size) is not int for size in shape):
                raise ValueError("allocated KV geometry must use a list of integer dimensions")
    observed = [binding["observed_engine_configuration"], *(row["configuration"] for row in workers)]
    for configuration in observed:
        if any(type(configuration[group][key]) is not int for group, keys in (
                ("model_config", ("max_model_len",)),
                ("scheduler_config", ("max_num_seqs", "max_num_batched_tokens")),
                ("parallel_config", ("pipeline_parallel_size", "data_parallel_size")),
        ) for key in keys):
            raise ValueError("observed engine or worker geometry must use integers")
        if (configuration["model_config"].pop("enforce_eager") is not eager
                or ("compilation_config" in configuration) == eager
                or canonical_sha256(configuration.pop("compilation_config", None)) != canonical_sha256(declared)):
            raise ValueError("observed engine or worker compilation differs from the declared execution mode")
    return mode, binding


def _require_kl_vectors(vectors, *, count, rows):
    if (not isinstance(vectors, list) or len(vectors) != count
            or any(not isinstance(vector, list) or len(vector) != rows
                   or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
                   for vector in vectors)):
        raise ValueError("invalid per-position KL vector")


def _paired_dump(dump):
    if not isinstance(dump, dict) or dump.get("passed") is not True:
        raise ValueError("expected a passing TR3 scorer dump")
    try:
        schema = dump["schema"]
        if schema not in (QUALIFICATION_SCHEMA, BATCH_KL_SCHEMA):
            raise ValueError("expected a TR3 qualification or batch KL dump")
        count = 1 if schema == QUALIFICATION_SCHEMA else WINDOW_COUNT
        binding = dump["runtime_binding"]
        mode, shared = _paired_runtime(binding, dump.get("execution_mode", binding.get("execution_mode", "eager")))
        image = binding["serve_image"]
        manifest = dump["serve_manifest"]
        if not _IMMUTABLE_IMAGE.fullmatch(image) or manifest["image"] != image:
            raise ValueError("dump must bind one immutable serve image")
        producer = binding.get("producer_identity")
        if not isinstance(producer, dict) or not producer:
            raise ValueError("dump lacks a producer identity")
        identity = binding["candidate_identity"]
        identity_fields = {key: identity[key] for key in ("schema", "shards", "metadata")}
        configs = [row["sha256"] for row in identity["metadata"] if row["name"] == "config.json"]
        if (identity["schema"] != "prismaquant.source_checkpoint.identity.v1" or not identity["shards"]
                or identity["content_sha256"] != canonical_sha256(identity_fields)
                or len(configs) != 1 or not re.fullmatch(r"[0-9a-f]{64}", configs[0])):
            raise ValueError("dump lacks a content-bound checkpoint and config digest")
        cal = dump["calibration_contract"]
        fidelity = tr3_kl_fidelity(vocab_size=VOCAB_SIZE, n_windows=count, seqlen=CONTEXT_LENGTH)
        fidelity_sha = canonical_sha256(fidelity)
        if (cal["schema"] != "prismaquant.glm_tr3_gold_calibration.v1"
                or cal["panel_sha256"] != PANEL_SHA256 or binding["panel_sha256"] != PANEL_SHA256
                or cal["tokenizer_sha256"] != TOKENIZER_SHA256
                or cal["teacher_sha256"] != binding["teacher_sha256"]
                or not re.fullmatch(r"[0-9a-f]{64}", cal["teacher_sha256"])
                or canonical_sha256(cal["measurement_fidelity"]) != fidelity_sha
                or canonical_sha256(dump["measurement_fidelity"]) != fidelity_sha
                or dump["calibration_contract_sha256"] != canonical_sha256(cal)
                or not dump["teacher_source_execution"]):
            raise ValueError("invalid TR3 calibration or measurement fidelity")
        rows = CONTEXT_LENGTH - 1
        windows, vectors, calls = cal["windows"], dump["per_position_kl"], dump["rank_calls"]
        if (len(windows) != count or len(vectors) != count or len(calls) != count
                or len(dump["prompt_alignment"]) != count):
            raise ValueError("dump lacks the complete TR3 window population")
        _require_kl_vectors(vectors, count=count, rows=rows)
        tp, layout = binding["engine_kwargs"]["tensor_parallel_size"], binding["logits_layout"]
        for index, (window, vector, reports) in enumerate(zip(windows, vectors, calls)):
            window_id = f"final-{index:04d}"
            positions = window["prediction_positions"]
            if (window["window_id"] != window_id or type(positions) is not int or positions != rows
                    or any(not isinstance(window[key], str) for key in ("domain", "document_id"))):
                raise ValueError("dump differs from the TR3 window order or population")
            collect_tp_result([{**report, "values": vector if report["rank"] == 0 else None}
                               for report in reports], window_id=window_id, world_size=tp,
                              rows=rows, vocab_size=VOCAB_SIZE, logits_layout=layout)
        second_sources = {}
        if "teacher2_sha256" in binding:
            teacher2 = binding["teacher2_sha256"]
            second = dump["second_teacher_full_vocabulary_kl"]
            if list(second) != [teacher2] or not second[teacher2]["teacher_source_execution"]:
                raise ValueError("invalid second teacher provenance")
            _require_kl_vectors(second[teacher2]["per_position_kl"], count=count, rows=rows)
            second_sources = second[teacher2]["teacher_source_execution"]
        elif "second_teacher_full_vocabulary_kl" in dump:
            raise ValueError("second teacher has no runtime binding")
        if canonical_sha256(manifest.get("runtime_binding")) != canonical_sha256(binding):
            raise ValueError("manifest runtime binding differs from its scorer dump")
    except (AttributeError, KeyError, OverflowError, TypeError) as exc:
        raise ValueError("incomplete or malformed TR3 scorer dump") from exc
    return mode, shared, configs[0], second_sources


def check_paired_execution_dumps(first, second):
    """Check comparable prefill KL dumps and bind their identities in a receipt."""
    pairs = {}
    for dump in (first, second):
        mode, binding, config_sha, teacher2_source = _paired_dump(dump)
        pairs[mode] = dump, binding, config_sha, teacher2_source
    if len(pairs) != 2:
        raise ValueError("paired dumps must be one compiled and one eager dump")
    compiled, compiled_binding, config_sha, compiled_source2 = pairs["compiled"]
    eager, eager_binding, _, eager_source2 = pairs["eager"]
    for key in ("schema", "calibration_contract_sha256", "teacher_source_execution"):
        if compiled[key] != eager[key]:
            raise ValueError(f"paired dumps differ in {key}")
    if compiled_source2 != eager_source2:
        raise ValueError("paired dumps differ in second teacher source execution")
    differences = qualification_runtime_differences(compiled_binding, eager_binding)
    if differences:
        raise ValueError("paired runtime bindings differ at " + ", ".join(differences))
    return {"schema": "prismaquant.glm_tr3_paired_execution/1", "passed": True,
            "execution_modes": ["compiled", "eager"], "dump_schema": compiled["schema"],
            "calibration_contract_sha256": compiled["calibration_contract_sha256"],
            "measurement_fidelity": compiled["measurement_fidelity"], "artifact_config_sha256": config_sha,
            "serve_image": compiled_binding["serve_image"],
            "compiled_sha256": canonical_sha256(compiled), "eager_sha256": canonical_sha256(eager)}


def scorer_engine_kwargs(args, *, model, topology):
    """Build the recorded native-engine request before model construction."""
    compilation = declared_compilation(args)
    kwargs = {"model": str(model), "trust_remote_code": True, "dtype": "bfloat16",
              "language_model_only": True, "kv_cache_dtype": args.kv_cache_dtype,
              "enforce_eager": compilation is None, "enable_prefix_caching": False, "enable_chunked_prefill": False,
              "max_model_len": CONTEXT_LENGTH + 1, "max_num_batched_tokens": CONTEXT_LENGTH + 1,
              "max_num_seqs": 1, "max_logprobs": 1, "disable_log_stats": True,
              "logprobs_mode": "raw_logprobs",
              "gpu_memory_utilization": args.gpu_memory_utilization, **topology}
    if args.attention_backend is not None:
        kwargs["attention_backend"] = args.attention_backend
    if args.kernel_config is not None:
        kwargs["kernel_config"] = json.loads(args.kernel_config)
    if args.quantization:
        kwargs["quantization"] = args.quantization
    if compilation is not None:
        kwargs["compilation_config"] = compilation
    return kwargs


def _tr3_gold_record(
    result,
    *,
    model_sha,
    model,
    spec_decode_detected,
    weight_content_sha256=None,
    tessera_serving_manifest_sha256=None,
):
    """Called only by the completed measurement, never by a saved-result importer."""
    from prismaquant.shipcard_slots import make_record

    fidelity = tr3_kl_fidelity(vocab_size=VOCAB_SIZE, n_windows=WINDOW_COUNT,
                              seqlen=CONTEXT_LENGTH)
    if (result.get("schema") != BATCH_KL_SCHEMA
            or result.get("passed") is not True
            or result.get("measurement_fidelity") != fidelity):
        raise ValueError("gold record requires a new complete full-panel measurement")
    if spec_decode_detected is not False:
        raise ValueError("gold record requires actually observed no-spec execution")
    windows = result["summary"]["windows"]
    if (len(windows) != WINDOW_COUNT or any(
            row["window_id"] != f"final-{index:04d}"
            or row["positions"] != CONTEXT_LENGTH - 1
            for index, row in enumerate(windows))):
        raise ValueError("gold record requires every ordered panel prediction position")
    binding = result["runtime_binding"]
    producer = binding["producer_identity"]["gold_source"]["tools"]
    manifest = result["serve_manifest"]
    if producer["git_dirty"] is not False:
        raise ValueError("gold producer must be an independently frozen clean source")
    ckpt_metrics = {}
    if weight_content_sha256 is None and tessera_serving_manifest_sha256 is None:
        if isinstance(model, (str, os.PathLike)) and Path(model).is_dir():
            observed = checkpoint_identity(model)
            weight_content_sha256 = observed.get("weight_content_sha256")
            tessera_serving_manifest_sha256 = observed.get("tessera_serving_manifest_sha256")
    if isinstance(weight_content_sha256, str) and len(weight_content_sha256) == 64:
        ckpt_metrics["weight_content_sha256"] = weight_content_sha256
    if isinstance(tessera_serving_manifest_sha256, str) and len(tessera_serving_manifest_sha256) == 64:
        ckpt_metrics["tessera_serving_manifest_sha256"] = tessera_serving_manifest_sha256
    return make_record(
        slot="gold.kl", tool="experiments/measure_glm_tr3_vllm.py", passed=True,
        model_sha=model_sha, spec_decode_detected=spec_decode_detected,
        serve_fingerprint=manifest["serve_fingerprint"], git_commit=producer["git_commit"],
        metrics={"kl_mean": result["summary"]["mean"],
                 "n_samples": WINDOW_COUNT, "n_positions": fidelity["n_positions"],
                 "seqlen": CONTEXT_LENGTH, "score_positions": "all",
                 "vocab_size": VOCAB_SIZE, "measurement_fidelity": fidelity,
                 "calibration_contract": result["calibration_contract"],
                 "calibration_contract_sha256": result["calibration_contract_sha256"],
                 "teacher_evidence": {"teacher_sha256": binding["teacher_sha256"],
                                      "source_execution": result["teacher_source_execution"]},
                 "serve_manifest": manifest,
                 **ckpt_metrics},
        detail="Measured sealed TR3 final panel; no-spec full-vocabulary FP64 KL",
        extra={"measured_model": str(model), "runtime_binding": binding,
               "measurement_schema": "prismaquant.glm_tr3_gold_record.v1"})


def measure(args):
    gold_output = getattr(args, "gold_record_out", None)
    if gold_output is not None and args.qualify_hook:
        raise ValueError("--gold-record-out requires the full panel, not --qualify-hook")
    if gold_output is not None and Path(gold_output).resolve() == Path(args.output).resolve():
        raise ValueError("gold record and full measurement need distinct output paths")
    if gold_output is not None:
        if Path(gold_output).exists():
            raise ValueError("gold record output already exists; retain the original evidence")
        qualification_output = getattr(args, "qualify_then_score", None)
        if qualification_output is not None and Path(gold_output).resolve() == Path(qualification_output).resolve():
            raise ValueError("gold record and qualification need distinct output paths")
    panel, inputs = load_panel(args.panel, arrays_root=args.arrays_root)
    teacher = load_teacher(args.teacher, args.teacher_sha256, panel)
    t2_path = getattr(args, "teacher2", None)  # absent on legacy single-teacher callers
    t2_sha = getattr(args, "teacher2_sha256", None)
    teacher2 = load_teacher(t2_path, t2_sha, panel) if t2_path is not None else None
    model = Path(args.model).resolve(strict=True)
    if sha256(model / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("candidate tokenizer.json differs from sealed reference vocabulary")
    token_identity = tokenizer_identity(model)
    if token_identity != teacher["tokenizer_identity"]:
        raise ValueError("candidate tokenizer files differ from teacher")
    if teacher2 is not None and token_identity != teacher2["tokenizer_identity"]:
        raise ValueError("candidate tokenizer files differ from teacher2")
    candidate_identity = cached_checkpoint_identity(model, args.candidate_digest_cache)
    producer = producer_identity()
    topology = gold_engine_kwargs(args)
    compilation = declared_compilation(args)
    kwargs = scorer_engine_kwargs(args, model=model, topology=topology)
    in_process = getattr(args, "qualify_then_score", None) is not None
    if in_process and (args.qualify_hook or args.qualification is not None
                       or args.qualification_sha256 is not None):
        raise ValueError("--qualify-then-score qualifies in this process; it takes no other qualification mode")
    if in_process and Path(args.qualify_then_score).resolve() == Path(args.output).resolve():
        raise ValueError("in-process qualification and full result need distinct paths")
    if (not args.qualify_hook and not in_process
            and (args.qualification is None or args.qualification_sha256 is None)):
        raise ValueError("whole panel requires the matching native one-window hook qualification")
    qualification = (bound_json(args.qualification, args.qualification_sha256)
                     if not args.qualify_hook and not in_process else None)
    qualification_record = None
    from vllm import LLM, SamplingParams
    with staged_checkpoint_view(model) as (staged_model, staged_ckpt_id, verify_staged_ckpt):
        gold_model_sha = None
        if gold_output is not None:
            from prismaquant.shipcard import compute_model_sha
            gold_model_sha = compute_model_sha(model)
            if staged_ckpt_id.get("model_sha") and staged_ckpt_id["model_sha"] != gold_model_sha:
                raise ValueError("shipcard artifact identity changed before engine load")
        llm = LLM(**{**kwargs, "model": staged_model})
        installed = False
        try:
            spec_decode_detected = refuse_if_spec_decode(llm=llm, context="TR3 full-vocabulary")
            if spec_decode_detected is not False:
                raise ValueError("speculative decoding must be observed disabled")
            observed_configuration = observed_engine_configuration(
                llm, expected_kv_cache_dtype=args.expected_kv_cache_dtype,
                requested_kv_cache_dtype=args.kv_cache_dtype, compilation=compilation)
            worker_runtime = llm.apply_model(partial(install_capture, tile_rows=args.tile_rows,
                                                    logits_layout=args.logits_layout))
            installed = True
            worker_runtime.sort(key=lambda row: row["rank"])
            if ([row["rank"] for row in worker_runtime] != list(range(topology["tensor_parallel_size"]))
                    or any(row["world_size"] != topology["tensor_parallel_size"] for row in worker_runtime)):
                raise ValueError("native hook installation lacks complete TP rank evidence")
            worker_kwargs = {"expected_kv_cache_dtype": args.expected_kv_cache_dtype,
                             "logits_layout": args.logits_layout}
            if compilation is not None:
                # Sent only when compiled, so an eager run's RPC is the one it always was.
                worker_kwargs["compilation"] = compilation
            worker_configuration = llm.collective_rpc(observed_worker_configuration, kwargs=worker_kwargs)
            worker_configuration.sort(key=lambda row: row["rank"])
            if [row["rank"] for row in worker_configuration] != list(range(topology["tensor_parallel_size"])):
                raise ValueError("native configuration observation lacks every TP worker")
            runtime_binding = {"worker_runtime": worker_runtime, "engine_kwargs": kwargs,
                               "observed_engine_configuration": observed_configuration,
                               "observed_worker_configuration": worker_configuration,
                               "serve_image": args.serve_image, "producer_identity": producer,
                               "candidate_identity": candidate_identity,
                               "teacher_sha256": args.teacher_sha256, "panel_sha256": PANEL_SHA256,
                               "logits_layout": args.logits_layout}
            if gold_output is not None:
                runtime_binding["shipcard_model_sha"] = gold_model_sha
            diagnostics_before = llm.apply_model(partial(route_diagnostics, require_exl3=args.require_exl3_diag))
            runtime_binding["require_exl3_diag"] = args.require_exl3_diag
            if teacher2 is not None:
                # Added only with a second teacher, so single-teacher bindings (and the
                # qualification records compared against them) are unchanged.
                runtime_binding["teacher2_sha256"] = t2_sha
            if compilation is not None:
                # Added only when compiled, for the same reason: an eager binding (and
                # every eager qualification) is unchanged, and an absent key reads as
                # eager. A qualification from the other mode differs here and refuses.
                runtime_binding["execution_mode"] = "compiled"
            observation = write_runtime_observation(args.output, runtime_binding)
            print(f"[tr3-full-kl] initialized runtime observation {observation}", flush=True)
            if qualification is not None:
                require_native_qualification(qualification, runtime_binding)
            vectors, vectors2, alignment, rank_calls = [], [], [], []
            count = 1 if args.qualify_hook else len(inputs)

            def recheck_identities():
                if cached_checkpoint_identity(model, args.candidate_digest_cache) != candidate_identity:
                    raise ValueError("candidate checkpoint changed while scoring")
                if (tokenizer_identity(model) != token_identity or producer_identity() != producer
                        or bound_json(args.teacher, args.teacher_sha256) != teacher):
                    raise ValueError("teacher/tokenizer/producer changed while scoring")
                if teacher2 is not None and bound_json(t2_path, t2_sha) != teacher2:
                    raise ValueError("teacher2 changed while scoring")
                try:
                    verify_staged_ckpt()
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(
                        f"shipcard artifact identity changed while scoring: {exc}"
                    ) from exc
                if gold_output is not None and compute_model_sha(model) != gold_model_sha:
                    raise ValueError("shipcard artifact identity changed while scoring")
                if refuse_if_spec_decode(llm=llm, context="TR3 full-vocabulary") is not False:
                    raise ValueError("speculative decoding changed while scoring")
                load_panel(args.panel, arrays_root=args.arrays_root)
                after = llm.apply_model(partial(route_diagnostics, require_exl3=args.require_exl3_diag))
                if args.require_exl3_diag:
                    verify_exl3_route_delta(diagnostics_before, after,
                                           world_size=topology["tensor_parallel_size"])
                if observed_engine_configuration(
                        llm, expected_kv_cache_dtype=args.expected_kv_cache_dtype,
                        requested_kv_cache_dtype=args.kv_cache_dtype,
                        compilation=compilation) != observed_configuration:
                    raise ValueError("native engine configuration changed during scoring")
                return after

            def build_result(schema, scored, diagnostics_after):
                manifest_kwargs = {"image": args.serve_image,
                                   "extra": {"measurement_tool": "experimental_glm_tr3_full_vocabulary",
                                             "runtime_binding": runtime_binding}}
                if gold_output is not None:
                    manifest_kwargs["require_engine_descendant"] = True
                manifest = self_manifest(**manifest_kwargs)
                fidelity = tr3_kl_fidelity(vocab_size=VOCAB_SIZE, n_windows=scored,
                                          seqlen=CONTEXT_LENGTH)
                calibration = {"schema": "prismaquant.glm_tr3_gold_calibration.v1",
                               "panel_sha256": PANEL_SHA256,
                               "teacher_sha256": args.teacher_sha256,
                               "dataset_revision": panel["dataset_revision"],
                               "reference_model": panel["reference_model"],
                               "reference_revision": panel["reference_revision"],
                               "tokenizer_sha256": panel["tokenizer_sha256"],
                               "windows": [{key: window[key] for key in
                                            ("window_id", "document_id", "domain", "tokens_sha256",
                                             "attention_mask_sha256", "prediction_positions")}
                                           for window in panel["windows"][:scored]],
                               "measurement_fidelity": fidelity}
                result = {"schema": schema, "execution_mode": runtime_binding.get("execution_mode", "eager"),
                        "passed": True, "runtime_binding": runtime_binding, "serve_manifest": manifest,
                        "measurement_fidelity": fidelity, "calibration_contract": calibration,
                        "calibration_contract_sha256": canonical_sha256(calibration),
                        "estimator": "KL(reference||candidate), raw logits normalized and summed in FP64 over full vocabulary",
                        "per_position_kl": vectors[:scored], "prompt_alignment": alignment[:scored],
                        "rank_calls": rank_calls[:scored],
                        "route_diagnostics": {"before": diagnostics_before, "after": diagnostics_after},
                        "teacher_source_execution": teacher["source_execution"],
                        "summary": summarize_panel({"windows": panel["windows"][:scored]}, vectors[:scored])}
                if teacher2 is not None:
                    # Same schema as the first teacher's block, keyed by the teacher2 sha.
                    result["second_teacher_full_vocabulary_kl"] = {t2_sha: {
                        "estimator": result["estimator"],
                        "per_position_kl": vectors2[:scored],
                        "teacher_source_execution": teacher2["source_execution"],
                        "summary": summarize_panel({"windows": panel["windows"][:scored]},
                                                   vectors2[:scored])}}
                return result

            for index in range(count):
                window, row = panel["windows"][index], teacher["windows"][index]
                tokens = inputs[index][0].tolist()
                second = ({} if teacher2 is None else
                          {"descriptor2": teacher2["windows"][index],
                           "teacher2_root": str(Path(t2_path).resolve().parent)})
                armed = llm.apply_model(partial(arm_capture, index=index, window_id=window["window_id"],
                                               descriptor=row, teacher_root=str(Path(args.teacher).resolve().parent),
                                               target_ids=tokens[1:], **second))
                if sum(r["teacher_resident"] for r in armed) != 1:
                    raise ValueError("resident teacher must have exactly one TP owner")
                outputs = llm.generate([{"prompt_token_ids": tokens}],
                                       SamplingParams(max_tokens=1, temperature=1., top_p=1., seed=42,
                                                      prompt_logprobs=1, detokenize=False, ignore_eos=True),
                                       use_tqdm=False)
                reports = llm.apply_model(partial(finish_capture, window_id=window["window_id"]))
                if len(outputs) != 1:
                    raise ValueError("native hook requires one outstanding request")
                vectors.append(collect_tp_result(reports, window_id=window["window_id"],
                                                world_size=topology["tensor_parallel_size"],
                                                rows=CONTEXT_LENGTH - 1, vocab_size=VOCAB_SIZE,
                                                logits_layout=args.logits_layout))
                if teacher2 is not None:
                    vectors2.append(collect_tp_result2(reports, rows=CONTEXT_LENGTH - 1))
                alignment.append(verify_prompt_alignment(outputs[0], tokens, reports))
                rank_calls.append([{k: r[k] for k in ("rank", "world_size", "window_id", "calls", "logits_layout")} for r in reports])
                print(f"[tr3-full-kl] measured {window['window_id']}", flush=True)
                if in_process and index == 0:
                    # The same record --qualify-hook writes, gated by the same
                    # replay check a separate full-panel process would apply.
                    # Window 0 is not re-armed: the capture hook's strict window
                    # order refuses it, and this vector is the one qualified.
                    record = build_result(QUALIFICATION_SCHEMA, 1, recheck_identities())
                    atomic_json_write(record, args.qualify_then_score)
                    digest = hashlib.sha256(Path(args.qualify_then_score).read_bytes()).hexdigest()
                    require_native_qualification(bound_json(args.qualify_then_score, digest), runtime_binding)
                    qualification_record = {"mode": "in_process", "path": str(args.qualify_then_score),
                                            "sha256": digest, "window_reused": True}
                    print(f"[tr3-full-kl] qualified in process {digest}", flush=True)
            diagnostics_after = recheck_identities()
            result = build_result(QUALIFICATION_SCHEMA if args.qualify_hook else BATCH_KL_SCHEMA,
                                  count, diagnostics_after)
            if qualification_record is not None:
                result["qualification"] = qualification_record
            atomic_json_write(result, args.output)
            if gold_output is not None:
                atomic_json_write(_tr3_gold_record(
                    result, model_sha=gold_model_sha, model=model,
                    spec_decode_detected=spec_decode_detected,
                    weight_content_sha256=staged_ckpt_id.get("weight_content_sha256"),
                    tessera_serving_manifest_sha256=staged_ckpt_id.get("tessera_serving_manifest_sha256"),
                ), gold_output)
            return result
        finally:
            if installed:
                llm.apply_model(remove_capture)


def _open_pair_input(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def _pair_dumps(argv):
    parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} pair-dumps")
    parser.add_argument("compiled", type=Path)
    parser.add_argument("eager", type=Path)
    parser.add_argument("--compiled-sha256", required=True)
    parser.add_argument("--eager-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in (args.compiled.resolve(), args.eager.resolve()):
            raise ValueError("pairing receipt and input dumps need distinct paths")
        with (open(args.compiled, "rb", opener=_open_pair_input) as first,
              open(args.eager, "rb", opener=_open_pair_input) as second):
            left, right = os.fstat(first.fileno()), os.fstat(second.fileno())
            if not all(stat.S_ISREG(info.st_mode) for info in (left, right)):
                raise ValueError("each input dump must be a regular file")
            if os.path.samestat(left, right):
                raise ValueError("compiled and eager inputs refer to the same file")
            compiled = bound_json_bytes(first.read(), args.compiled_sha256, path=args.compiled)
            eager = bound_json_bytes(second.read(), args.eager_sha256, path=args.eager)
        receipt = check_paired_execution_dumps(compiled, eager)
        if receipt["compiled_sha256"] != canonical_sha256(compiled):
            raise ValueError("compiled and eager input paths are reversed")
        atomic_json_write({**receipt, "compiled_file_sha256": args.compiled_sha256,
                           "eager_file_sha256": args.eager_sha256}, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def main():
    if sys.argv[1:2] == ["pair-dumps"]:
        return _pair_dumps(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "candidate-digest-cache", "panel", "teacher", "teacher-sha256", "serve-image", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--teacher2", help="optional second raw teacher.json; scored in the same pass")
    p.add_argument("--teacher2-sha256", help="required with --teacher2")
    p.add_argument("--arrays-root")
    p.add_argument("--quantization")
    p.add_argument("--kv-cache-dtype", choices=("auto", "bfloat16", "fp8_ds_mla"), required=True)
    p.add_argument("--expected-kv-cache-dtype", choices=("auto", "bfloat16", "fp8_ds_mla"), required=True,
                   help="observed native cache dtype; an automatic promotion must be declared explicitly")
    p.add_argument("--attention-backend", choices=("CUSTOM",), default=None,
                   help="explicit stock-vLLM attention backend; CUSTOM selects a registered plugin backend")
    p.add_argument("--kernel-config", default=None,
                   help="JSON object forwarded to vLLM (GLM53 NoPE requires enable_flashinfer_autotune=false)")
    p.add_argument("--execution-mode", choices=EXECUTION_MODES, default="eager",
                   help="eager: enforce_eager, the historical contract. compiled: enforce_eager off with "
                        "the declared --compilation-config. Speculative decoding is refused in both")
    p.add_argument("--compilation-config", default=None,
                   help="compiled only: a JSON object stating exactly mode, cudagraph_mode and "
                        "cudagraph_capture_sizes, for example "
                        '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4]}. '
                        "The resolved engine must match it; GLM-5.3 auto-enables breakable CUDA graphs, "
                        "which force mode NONE, so a declared VLLM_COMPILE refuses")
    p.add_argument("--require-exl3-diag", action="store_true")
    p.add_argument("--gpu-memory-utilization", type=float, default=.9)
    p.add_argument("--tile-rows", type=int, default=32)
    p.add_argument("--logits-layout", choices=LOGITS_LAYOUTS, default="legacy_single",
                   help="explicit native logits-call layout; scheduler chunked prefill stays disabled")
    p.add_argument("--qualify-hook", action="store_true")
    p.add_argument("--gold-record-out", default=None,
                   help="publish an identity-bound gold.kl slot record after a full measured panel")
    p.add_argument("--qualification")
    p.add_argument("--qualification-sha256")
    p.add_argument("--qualify-then-score", metavar="QUALIFICATION_OUTPUT",
                   help="write the one-window hook qualification here, check it in this process, "
                        "then score the whole panel in the same engine")
    add_gold_engine_arguments(p)
    args = p.parse_args()
    if args.gold_record_out is not None and args.qualify_hook:
        p.error("--gold-record-out requires the full panel, not --qualify-hook")
    if (args.teacher2 is None) != (args.teacher2_sha256 is None):
        p.error("--teacher2 and --teacher2-sha256 go together")
    if args.teacher2_sha256 is not None and args.teacher2_sha256 == args.teacher_sha256:
        p.error("teacher2 must differ from teacher")
    if args.tile_rows <= 0 or args.tile_rows > 64:
        p.error("tile rows must be 1..64")
    if args.kernel_config is not None:
        try:
            kernel_config = json.loads(args.kernel_config)
        except json.JSONDecodeError as exc:
            p.error(f"kernel config must be JSON: {exc.msg}")
        if not isinstance(kernel_config, dict):
            p.error("kernel config must be a JSON object")
    if not _IMMUTABLE_IMAGE.fullmatch(args.serve_image):
        p.error("serve image must be immutable digest-qualified")
    try:
        declared_compilation(args)
    except ValueError as exc:
        p.error(str(exc))
    measure(args)


if __name__ == "__main__":
    main()
