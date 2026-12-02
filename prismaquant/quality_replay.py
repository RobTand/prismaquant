"""Replay G3 and task receipts against their recorded inputs."""
import io
import json
import math
from pathlib import Path

from .digests import bytes_sha256hex


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def read_binding(binding, label):
    from .stage_inputs import read_bound
    if not isinstance(binding, dict) or not {"path", "sha256"} <= binding.keys():
        raise ValueError(f"{label} requires path and sha256")
    return read_bound(binding, label)


def _g3_json(binding, label):
    return json.loads(read_binding(binding, label))


def _g3_positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _g3_protocol(config):
    protocol = _g3_json(config["protocol"], "G3 protocol")
    if protocol.get("schema") != "prismaquant.g3_protocol/2":
        raise ValueError("unsupported G3 protocol schema")
    for name in ("context_length", "window_count", "vocab_size", "tensor_parallel_size", "tile_rows"):
        _g3_positive(protocol[name], name)
    length, count, vocab = (protocol[name] for name in ("context_length", "window_count", "vocab_size"))
    if length < 2 or vocab < 2:
        raise ValueError("G3 needs causal positions and more than one vocabulary column")
    return protocol


def _g3_panel_inputs(config, protocol):
    length, count, vocab = (protocol[name] for name in ("context_length", "window_count", "vocab_size"))
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_str(read_binding(config["tokenizer"], "G3 tokenizer").decode("utf-8"))
    prefixes = protocol["prefix_tokens"]
    if not isinstance(prefixes, list) or not all(isinstance(x, str) for x in prefixes):
        raise ValueError("prefix_tokens must be an explicit token list")
    actual = [tokenizer.token_to_id(name) for name in prefixes]
    if actual != protocol["prefix_ids"] or any(type(value) is not int for value in actual):
        raise ValueError("actual tokenizer prefix IDs differ from the protocol")
    panel = _g3_json(config["panel"], "G3 panel")
    for name, expected in (("context_length", length), ("window_count", count), ("vocab_size", vocab)):
        if name in panel and panel[name] != expected:
            raise ValueError(f"panel {name} differs from protocol")
    windows = panel["windows"]
    names = [row["window_id"] for row in windows]
    if len(names) != count or len(set(names)) != count:
        raise ValueError("G3 window population is incomplete or duplicate")
    inputs = []
    for row in windows:
        raw = read_binding({"path": row["tokens_path"], "sha256": row["tokens_sha256"]}, "G3 tokens")
        tokens = np.load(io.BytesIO(raw), allow_pickle=False)
        if tokens.dtype != np.dtype("int32") or tokens.shape != (length,) or np.any(tokens < 0) or np.any(tokens >= vocab):
            raise ValueError("panel token geometry, dtype or vocabulary differs")
        inputs.append(torch.tensor([actual + tokens.tolist()], dtype=torch.int64))
    if "causal_mask_array" in panel:
        raw = read_binding({"path": panel["causal_mask_array"], "sha256": panel["causal_mask_sha256"]}, "G3 causal mask")
        mask = np.load(io.BytesIO(raw), allow_pickle=False)
        if mask.dtype != np.uint8 or mask.shape != (length,) or not np.all(mask == 1):
            raise ValueError("G3 requires unpadded causal inputs")
    return inputs, names, actual


def _g3_teacher(config, names, actual):
    teacher = _g3_json(config["teacher"], "G3 emitted teacher")
    for name in ("panel", "tokenizer"):
        if teacher.get(name, {}).get("sha256") != config[name]["sha256"]:
            raise ValueError(f"teacher {name} pairing differs from the current inputs")
    if teacher["windows"] != names or teacher["prefix"]["ids"] != actual:
        raise ValueError("teacher/panel prefix and window pairing differs")
    if [row["window_id"] for row in teacher["arrays"]] != names:
        raise ValueError("teacher array order differs from paired windows")
    return teacher


def g3_inputs(config):
    protocol = _g3_protocol(config)
    inputs, names, actual = _g3_panel_inputs(config, protocol)
    teacher = _g3_teacher(config, names, actual)
    return protocol, teacher, inputs, names


def _g3_fidelity(protocol):
    from tools.gold_measurement_fidelity import tr3_kl_fidelity
    fidelity = tr3_kl_fidelity(vocab_size=protocol["vocab_size"], n_windows=protocol["window_count"],
                             seqlen=protocol["context_length"])
    fidelity.update(instrument="prismaquant.g3_v2", execution="offline_decoded_forward",
        prefix_ids=protocol["prefix_ids"], scored_slice=[len(protocol["prefix_ids"]),
        protocol["context_length"]+len(protocol["prefix_ids"])-1])
    return fidelity


def verify_g3_result(result, config):
    """Replay owned arrays and mathematical inputs without model inference."""
    import numpy as np
    import torch
    from .g3_numerics import g3_summary
    from .stage_inputs import read_bound
    protocol, teacher, inputs, names = g3_inputs(config)
    artifacts = result["artifacts"]
    if len(artifacts) != 2:
        raise ValueError("G3 result requires owned KL and agreement arrays")
    arrays = [np.load(io.BytesIO(read_bound(binding, "G3 owned result array")), allow_pickle=False)
              for binding in artifacts]
    shape = (protocol["window_count"], protocol["context_length"] - 1)
    if any(not isinstance(array, np.ndarray) or array.shape != shape for array in arrays):
        raise ValueError("G3 owned array population or geometry differs")
    values, agreements = arrays
    if values.dtype != np.float64 or agreements.dtype != np.bool_:
        raise ValueError("G3 owned array dtype differs")
    population = result["population"]
    device = torch.device(population["device"])
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("G3 recorded numerical device is unavailable")
    metrics, _, _, means, top1_means = g3_summary(torch.from_numpy(values).to(device),
                                                 torch.from_numpy(agreements).to(device))
    if result["measurement"]["metrics"] != metrics:
        raise ValueError("G3 metrics differ from the owned arrays")
    expected = {"window_ids": names, "windows": len(values), "positions": int(values.size),
                "measurement_fidelity": _g3_fidelity(protocol)}
    if any(type(population.get(name)) is not type(value) or population.get(name) != value
           for name, value in expected.items()):
        raise ValueError("G3 recorded population differs from owned data")
    windows = population.get("per_window")
    if not isinstance(windows, list) or len(windows) != len(values):
        raise ValueError("G3 recorded per-window population differs")
    for index, (row, mean, top1) in enumerate(zip(windows, means, top1_means, strict=True)):
        if row.get("window_id") != names[index] or row.get("mean_kl") != mean or row.get("top1_agreement") != top1:
            raise ValueError("G3 window summaries differ from owned data")
        tokens = bytes_sha256hex(memoryview(inputs[index][0].numpy()).cast("B"))
        if row.get("input_tokens_sha256") != tokens:
            raise ValueError("G3 window token population differs from the measurement")
        current = teacher["arrays"][index]
        if row.get("teacher_file_sha256") != current["file_sha256"]:
            raise ValueError("G3 paired teacher array differs from the measurement")
        if current.get("array_sha256") and row.get("teacher_array_sha256") != current["array_sha256"]:
            raise ValueError("G3 paired teacher numeric data differs")


def validate_config(config):
    backend, sampling, tasks = config.get("backend"), config.get("sampling"), config.get("tasks")
    required = {"name", "pretrained", "tokenizer", "device", "dtype", "batch_size", "max_length", "trust_remote_code"}
    if not isinstance(backend, dict) or not required <= backend.keys() or backend["name"] != "hf":
        raise ValueError("task backend requires explicit hf model, tokenizer, device, dtype and batch settings")
    for name in ("pretrained", "tokenizer", "device", "dtype"):
        if not isinstance(backend[name], str) or not backend[name]:
            raise ValueError(f"task backend requires {name}")
    if backend["device"] not in ("cpu", "cuda") and not backend["device"].startswith("cuda:"):
        raise ValueError("task device must be CPU or CUDA")
    for name in ("batch_size", "max_length"):
        if type(backend[name]) is not int or backend[name] <= 0:
            raise ValueError(f"task backend {name} must be a positive integer")
    if type(backend["trust_remote_code"]) is not bool:
        raise ValueError("trust_remote_code must be explicit Boolean")
    fields = {"limit", "num_fewshot", "random_seed", "numpy_seed", "torch_seed", "fewshot_seed"}
    if not isinstance(sampling, dict) or set(sampling) != fields:
        raise ValueError("task sampling requires limit, few-shot count and all four seeds")
    limit = sampling["limit"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("task limit must be a positive sample count or explicit null for all samples")
    for name in fields - {"limit"}:
        if type(sampling[name]) is not int or sampling[name] < 0:
            raise ValueError(f"task sampling {name} must be a nonnegative integer")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(task, (str, dict)) for task in tasks):
        raise ValueError("tasks must be an explicit nonempty list of lm-eval names or task configurations")
    names = [task if isinstance(task, str) else task.get("task") for task in tasks]
    if not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
        raise ValueError("task names must be nonempty and unique")
    return config


def task_metrics(raw):
    results = raw.get("results")
    if not isinstance(results, dict) or not results:
        raise ValueError("task backend returned no task population")
    metrics = {}
    for task, values in results.items():
        task_count = 0
        for name, value in values.items():
            if name in ("name", "alias", "sample_len", "sample_count") or "_stderr" in name:
                continue
            metrics[f"{task}/{name}"] = finite_number(value, f"{task}/{name}")
            task_count += 1
        if not task_count:
            raise ValueError(f"task backend returned no measured metric for {task}")
    return metrics


def _task_model_artifact(backend, *, model_config=None):
    from .streamed_model_identity import build_source_checkpoint_identity
    path = Path(backend["pretrained"])
    if path.is_dir():
        return build_source_checkpoint_identity(path)
    if model_config is None:
        from prismaquant.model_runtime import initialize_model_runtime
        initialize_model_runtime()
        from transformers import AutoConfig
        model_config = AutoConfig.from_pretrained(backend["pretrained"], revision=backend.get("revision"),
                                                  trust_remote_code=backend["trust_remote_code"])
    return {"repository": str(path), "resolved_commit": getattr(model_config, "_commit_hash", None)}


def _task_tokenizer_files(tokenizer):
    from tools.full_kl_teacher_payload import tokenizer_identity
    root = Path(tokenizer)
    if not root.is_dir():
        return []
    files = tokenizer_identity(root)["files"]
    return [{"path": str((root / name).resolve()), "sha256": row["sha256"]}
            for name, row in sorted(files.items())]


def task_population(raw, config):
    """Replay actual task counts and the configured mathematical sample policy."""
    expected = {task if isinstance(task, str) else task["task"] for task in config["tasks"]}
    if not expected <= set(raw["results"]):
        raise ValueError("task backend omitted a requested task")
    samples = raw.get("n-samples")
    if not isinstance(samples, dict) or any(not isinstance(samples.get(name), dict)
            or type(samples[name].get("effective")) is not int or samples[name]["effective"] <= 0 for name in expected):
        raise ValueError("task backend did not measure every requested task")
    sampling = config["sampling"]
    for name in ("limit", "random_seed", "numpy_seed", "torch_seed", "fewshot_seed"):
        value = raw.get("config", {}).get(name)
        if type(value) is not type(sampling[name]) or value != sampling[name]:
            raise ValueError("task raw sampling differs: " + name)
    if any(type(raw.get("n-shot", {}).get(name)) is not int
            or raw["n-shot"][name] != sampling["num_fewshot"] for name in expected):
        raise ValueError("task raw sampling differs: num_fewshot")
    return {"device": config["backend"]["device"], "tasks": sorted(expected),
            "samples": samples, "sampling": sampling}


def verify_task_result(result, config):
    """Verify owned raw bytes. Stamp recorded provenance in default dev mode."""
    from .dev_mode import NOT_COMPUTED, dev_mode_enabled, dev_stamp, seal_check
    from .schemas import strict_json_loads
    from .stage_inputs import read_bound
    validate_config(config)
    require_hf_reader(config["backend"])
    artifacts = result["artifacts"]
    if len(artifacts) != 1:
        raise ValueError("task result requires its raw lm-eval artifact")
    raw = strict_json_loads(read_bound(artifacts[0], "task raw result"),
        duplicate=lambda key: ValueError("duplicate task raw result key: " + key),
        constant=lambda value: ValueError("nonfinite task raw result value: " + value))
    if task_metrics(raw) != result["measurement"]["metrics"]:
        raise ValueError("task raw metrics differ from the stored measurement")
    for name, value in task_population(raw, config).items():
        if result["population"].get(name) != value:
            raise ValueError("task mathematical population differs: " + name)
    identity = result["identity"]
    if identity.get("task_configs") != raw.get("configs") or identity.get("task_versions") != raw.get("versions"):
        raise ValueError("task definitions or versions differ from the owned raw result")
    backend = config["backend"]
    model = {"path": identity.get("model"), "artifact": identity.get("model_artifact")}
    tokenizer = {"path": identity.get("tokenizer"), "files": identity.get("tokenizer_files"),
                 "commit": identity.get("tokenizer_commit")}
    dev = dev_mode_enabled()
    if dev:
        current_model = current_tokenizer = NOT_COMPUTED
    else:
        current_model = {"path": backend["pretrained"], "artifact": _task_model_artifact(backend)}
        commit = None
        if not Path(backend["tokenizer"]).is_dir():
            from transformers import AutoTokenizer
            current = AutoTokenizer.from_pretrained(backend["tokenizer"],
                revision=backend.get("tokenizer_revision"), trust_remote_code=backend["trust_remote_code"])
            commit = current.init_kwargs.get("_commit_hash")
        current_tokenizer = {"path": backend["tokenizer"], "files": _task_tokenizer_files(backend["tokenizer"]),
                             "commit": commit}
    seal_check("task model provenance", model, current_model, where="task replay",
               refusal=lambda: ValueError("task model provenance differs"))
    seal_check("task tokenizer provenance", tokenizer, current_tokenizer, where="task replay",
               refusal=lambda: ValueError("task tokenizer provenance differs"))
    if dev:
        result.update(dev_stamp(timestamped=False))
        limit = "Stored dev metrics do not measure replacement model or tokenizer bytes."
        if limit not in result["limitations"]:
            result["limitations"].append(limit)


def require_hf_reader(backend):
    """Refuse declared bytes that the authoritative HF reader would skip."""
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoConfig
    from transformers.quantizers.auto import AutoHfQuantizer
    model_config = AutoConfig.from_pretrained(backend["pretrained"], revision=backend.get("revision"),
                                             trust_remote_code=backend["trust_remote_code"])
    quantization = getattr(model_config, "quantization_config", None) or getattr(
        model_config.get_text_config(decoder=True), "quantization_config", None)
    if quantization is not None and not AutoHfQuantizer.supports_quant_method(quantization):
        raise ValueError("HF task backend cannot read declared quant_method "
                         + repr(quantization.get("quant_method"))
                         + "; use a backend that reads this artifact")
    return model_config
