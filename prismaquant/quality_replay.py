"""Replay G3 and task receipts against their recorded inputs."""
import io
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from .digests import bytes_sha256hex
from .measurement_fidelity import tr3_kl_fidelity
from .tokenizer_identity import build_tokenizer_identity

HF_BACKEND_NAME = "hf"
SERVING_BACKEND_NAME = "local-completions"
SERVING_CAPABILITY_KEYS = (
    "prompt_echo",
    "token_logprobs",
    "loglikelihood_rolling",
    "generate_until",
)
TASK_OUTPUT_TYPE_TO_OPERATION = {
    "loglikelihood": "loglikelihood",
    "multiple_choice": "loglikelihood",
    "loglikelihood_rolling": "loglikelihood_rolling",
    "generate_until": "generate_until",
}
OPERATION_REQUIRED_CAPABILITIES = {
    "loglikelihood": ("prompt_echo", "token_logprobs"),
    "loglikelihood_rolling": ("prompt_echo", "token_logprobs", "loglikelihood_rolling"),
    "generate_until": ("generate_until",),
}
OFFLINE_WITNESS_LIMITATION = (
    "Offline witness verification binds the recorded runtime launch and "
    "artifact/tokenizer bytes only; it does not prove a currently loaded listener."
)
_SERVING_REQUIRED_FIELDS = frozenset({
    "name",
    "pretrained",
    "base_url",
    "served_alias",
    "tokenizer",
    "batch_size",
    "max_length",
    "trust_remote_code",
    "capabilities",
    "witness",
})
_SERVING_OPTIONAL_FIELDS = frozenset({
    "tokenizer_backend",
    "tokenizer_revision",
    "tokenized_requests",
    "num_concurrent",
    "max_retries",
    "max_gen_toks",
    "timeout",
    "seed",
    "add_bos_token",
    "truncate",
    "verify_certificate",
    "ca_cert_path",
    "use_fast_tokenizer",
    "eos_string",
})
_HEX_LOWER = frozenset("0123456789abcdef")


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


def _paired_logits(config, binding, label, names, actual):
    receipt = _g3_json(binding, f"G3 {label}")
    for name in ("panel", "tokenizer"):
        if receipt.get(name, {}).get("sha256") != config[name]["sha256"]:
            raise ValueError(f"{label} {name} pairing differs from the current inputs")
    ids = receipt.get("prefix", {}).get("ids")
    if receipt.get("windows") != names or ids != actual or any(type(i) is not int for i in ids):
        raise ValueError(f"{label}/panel prefix and window pairing differs")
    if [row["window_id"] for row in receipt["arrays"]] != names:
        raise ValueError(f"{label} array order differs from paired windows")
    return receipt


def g3_inputs(config):
    protocol = _g3_protocol(config)
    inputs, names, actual = _g3_panel_inputs(config, protocol)
    teacher = _paired_logits(config, config["teacher"], "teacher", names, actual)
    candidate = config["candidate"]
    retained = None
    if candidate["backend"] == "retained_logits":
        retained = _paired_logits(config, candidate["receipt"], "candidate", names, actual)
        scored = retained.get("scored_slice")
        if scored != _g3_fidelity(protocol)["scored_slice"] or any(type(i) is not int for i in scored):
            raise ValueError("G3 candidate scored token range differs")
        for row, tokens in zip(retained["arrays"], inputs, strict=True):
            if row.get("input_tokens_sha256") != bytes_sha256hex(memoryview(tokens[0].numpy()).cast("B")):
                raise ValueError("G3 candidate input tokens differ from the paired window")
    return protocol, teacher, inputs, names, retained


def _g3_fidelity(protocol):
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
    recorded = result["identity"]["candidate_inputs"]
    protocol, teacher, inputs, names, _ = g3_inputs(dict(config, candidate=recorded))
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


def _parse_direct_http_url(url, *, require_path: bool, label: str):
    if not isinstance(url, str) or not url:
        raise ValueError(f"{label} must be a non-empty HTTP URL")
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{label} has an invalid port") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or not port
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError(f"{label} must be a direct HTTP(S) address with explicit host and port")
    if require_path:
        if not parsed.path.startswith("/") or len(parsed.path) <= 1:
            raise ValueError(f"{label} must include an explicit completions path")
    elif parsed.path not in ("", "/"):
        raise ValueError(f"{label} must name the direct listener origin without a path")
    return (parsed.scheme, parsed.hostname, port)


def _validate_bound_file_ref(value, label: str) -> None:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} requires explicit path and sha256")
    if not isinstance(value["path"], str) or not value["path"]:
        raise ValueError(f"{label} path must be non-empty")
    digest = value["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= _HEX_LOWER:
        raise ValueError(f"{label} sha256 must be 64 lowercase hex characters")


def _validate_serving_backend(backend):
    if not _SERVING_REQUIRED_FIELDS <= backend.keys():
        raise ValueError(
            "serving task backend requires explicit pretrained, base_url, served_alias, "
            "tokenizer, batch_size, max_length, trust_remote_code, capabilities and witness"
        )
    unknown = sorted(set(backend) - (_SERVING_REQUIRED_FIELDS | _SERVING_OPTIONAL_FIELDS))
    if unknown:
        raise ValueError("serving task backend has unknown fields: " + ", ".join(unknown))
    for name in ("pretrained", "base_url", "served_alias", "tokenizer"):
        if not isinstance(backend[name], str) or not backend[name]:
            raise ValueError(f"task backend requires {name}")
    _parse_direct_http_url(backend["base_url"], require_path=True, label="serving backend base_url")
    for name in ("batch_size", "max_length"):
        if type(backend[name]) is not int or backend[name] <= 0:
            raise ValueError(f"task backend {name} must be a positive integer")
    if type(backend["trust_remote_code"]) is not bool:
        raise ValueError("trust_remote_code must be explicit Boolean")
    capabilities = backend["capabilities"]
    if (not isinstance(capabilities, dict) or set(capabilities) != set(SERVING_CAPABILITY_KEYS)
            or any(type(capabilities[key]) is not bool for key in SERVING_CAPABILITY_KEYS)):
        raise ValueError(
            "serving task backend capabilities require explicit Booleans for "
            + ", ".join(SERVING_CAPABILITY_KEYS)
        )
    witness = backend["witness"]
    if not isinstance(witness, dict) or set(witness) != {"publication", "expected"}:
        raise ValueError(
            "serving task backend witness requires explicit publication and expected bindings"
        )
    _validate_bound_file_ref(witness["publication"], "serving witness publication")
    _validate_bound_file_ref(witness["expected"], "serving witness expected facts")
    if "tokenizer_backend" in backend and backend["tokenizer_backend"] != "huggingface":
        raise ValueError("serving task backend tokenizer_backend must be 'huggingface'")
    for name in ("tokenizer_revision", "ca_cert_path", "eos_string"):
        if name in backend and backend[name] is not None and (
            not isinstance(backend[name], str) or not backend[name]
        ):
            raise ValueError(f"task backend {name} must be a non-empty string or null")
    for name in ("tokenized_requests", "add_bos_token", "truncate", "verify_certificate",
                 "use_fast_tokenizer"):
        if name in backend and type(backend[name]) is not bool:
            raise ValueError(f"task backend {name} must be explicit Boolean")
    for name in ("num_concurrent", "max_retries", "max_gen_toks", "timeout"):
        if name in backend and (type(backend[name]) is not int or backend[name] <= 0):
            raise ValueError(f"task backend {name} must be a positive integer")
    if "seed" in backend and (type(backend["seed"]) is not int or backend["seed"] < 0):
        raise ValueError("task backend seed must be a nonnegative integer")


def validate_config(config):
    backend, sampling, tasks = config.get("backend"), config.get("sampling"), config.get("tasks")
    if not isinstance(backend, dict) or not isinstance(backend.get("name"), str):
        raise ValueError("task backend requires explicit hf or local-completions configuration")
    backend_name = backend["name"]
    if backend_name == HF_BACKEND_NAME:
        required = {"name", "pretrained", "tokenizer", "device", "dtype", "batch_size", "max_length", "trust_remote_code"}
        if not required <= backend.keys():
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
    elif backend_name == SERVING_BACKEND_NAME:
        _validate_serving_backend(backend)
    else:
        raise ValueError(f"unsupported task backend: {backend_name!r}")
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


def require_serving_capabilities(capabilities: dict, task_output_types: dict[str, str]) -> dict[str, object]:
    """Derive required operations from task output types and refuse unsupported ones."""
    if not isinstance(task_output_types, dict) or not task_output_types:
        raise ValueError("serving task backend resolved no tasks")
    required_ops = set()
    required_caps = set()
    by_task = {}
    for task_name, output_type in sorted(task_output_types.items()):
        operation = TASK_OUTPUT_TYPE_TO_OPERATION.get(output_type)
        if operation is None:
            raise ValueError(
                f"serving task backend does not support output_type {output_type!r} for task {task_name!r}"
            )
        required_ops.add(operation)
        by_task[task_name] = operation
        for cap in OPERATION_REQUIRED_CAPABILITIES[operation]:
            required_caps.add(cap)
            if capabilities.get(cap) is not True:
                raise ValueError(
                    f"serving endpoint lacks required capability {cap!r} "
                    f"for task {task_name!r} operation {operation!r}"
                )
    return {
        "operations": sorted(required_ops),
        "capabilities": sorted(required_caps),
        "by_task": by_task,
    }


def _raw_task_output_types(raw, config) -> dict[str, str]:
    configs = raw.get("configs")
    if not isinstance(configs, dict) or not configs:
        raise ValueError("serving task raw result lacks task configs")
    expected = {task if isinstance(task, str) else task["task"] for task in config["tasks"]}
    groups = raw.get("groups")
    group_names = set(groups) if isinstance(groups, dict) else set()
    resolved = {}
    for name, task_cfg in configs.items():
        if not isinstance(task_cfg, dict):
            raise ValueError(f"serving task raw config for {name!r} is invalid")
        output_type = task_cfg.get("output_type")
        if not isinstance(output_type, str) or not output_type:
            raise ValueError(f"serving task raw config for {name!r} declares no output_type")
        resolved[name] = output_type
    missing = [name for name in sorted(expected) if name not in resolved and name not in group_names]
    if missing:
        raise ValueError("serving task raw configs omitted requested tasks: " + ", ".join(missing))
    return resolved


def verify_serving_backend_witness(
    backend: dict, *, prove_files: bool = True, publication: dict[str, str] | None = None,
    require_runtime=None,
) -> dict[str, object]:
    """Authenticate configured serving witness binding via served_task_witness_core."""
    from .served_task_witness_core import load_served_task_witness_expected, verify_witness_publication

    witness_cfg = backend["witness"]
    expected_ref = witness_cfg["expected"]
    expected = load_served_task_witness_expected(expected_ref)
    base_origin = _parse_direct_http_url(
        backend["base_url"], require_path=True, label="serving backend base_url",
    )
    witness_origin = _parse_direct_http_url(
        expected.get("endpoint"), require_path=False, label="serving witness expected endpoint",
    )
    if base_origin != witness_origin:
        raise ValueError("serving backend base_url differs from witness expected endpoint")
    if backend["served_alias"] != expected.get("served_alias"):
        raise ValueError("serving backend served_alias differs from witness expected served_alias")
    served_dir = Path(backend["pretrained"])
    tokenizer_dir = Path(backend["tokenizer"])
    if prove_files:
        if not served_dir.is_dir():
            raise ValueError("serving task backend pretrained must name an existing artifact directory")
        if not tokenizer_dir.is_dir():
            raise ValueError("serving task backend tokenizer must name an existing tokenizer directory")
    summary = verify_witness_publication(
        publication if publication is not None else witness_cfg["publication"],
        expected=expected,
        served_dir=served_dir if prove_files else None,
        tokenizer_dir=tokenizer_dir if prove_files else None,
        prove_files=prove_files,
        require_runtime=require_runtime,
    )
    summary["expected"] = {
        "path": str((Path.cwd() / expected_ref["path"]).resolve()),
        "sha256": expected_ref["sha256"],
    }
    return summary


def _verify_serving_identity_matches_witness(identity: dict, witness_summary: dict) -> None:
    model_artifact = identity.get("model_artifact")
    shards = model_artifact.get("shards") if isinstance(model_artifact, dict) else None
    if not isinstance(shards, list):
        raise ValueError("serving task model artifact lacks shard identity")
    shard_facts = {}
    for row in shards:
        if (not isinstance(row, dict) or not {"name", "sha256", "size"} <= row.keys()
                or not isinstance(row["name"], str) or type(row["size"]) is not int):
            raise ValueError("serving task model artifact shard descriptor is invalid")
        if row["name"] in shard_facts:
            raise ValueError("serving task model artifact repeats a shard name")
        shard_facts[row["name"]] = {"sha256": row["sha256"], "bytes": row["size"]}
    if shard_facts != witness_summary["artifact_files"]:
        raise ValueError("serving task model artifact shards differ from runtime witness")
    tok_path = identity.get("tokenizer")
    tok_files = identity.get("tokenizer_files")
    if not isinstance(tok_path, str) or not tok_path or not isinstance(tok_files, list):
        raise ValueError("serving task tokenizer identity is incomplete")
    tok_root = Path(tok_path).resolve()
    recorded_tok = {}
    for row in tok_files:
        if (not isinstance(row, dict) or set(row) != {"path", "sha256"}
                or not isinstance(row["path"], str) or not isinstance(row["sha256"], str)):
            raise ValueError("serving task tokenizer file descriptor is invalid")
        entry = Path(row["path"]).resolve()
        if entry.parent == tok_root:
            recorded_tok[entry.name] = row["sha256"]
    if any(recorded_tok.get(name) != fact["sha256"]
           for name, fact in witness_summary["tokenizer_files"].items()):
        raise ValueError("serving task tokenizer files differ from runtime witness")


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
    if backend.get("name") == SERVING_BACKEND_NAME:
        raise ValueError("serving task backend pretrained must name an existing artifact directory")
    if model_config is None:
        from prismaquant.model_runtime import initialize_model_runtime
        initialize_model_runtime()
        from transformers import AutoConfig
        model_config = AutoConfig.from_pretrained(backend["pretrained"], revision=backend.get("revision"),
                                                  trust_remote_code=backend["trust_remote_code"])
    return {"repository": str(path), "resolved_commit": getattr(model_config, "_commit_hash", None)}


def _task_tokenizer_files(tokenizer):
    root = Path(tokenizer)
    if not root.is_dir():
        return []
    files = build_tokenizer_identity(root)["files"]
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
    device = "api" if config["backend"]["name"] == SERVING_BACKEND_NAME else config["backend"]["device"]
    return {"device": device, "tasks": sorted(expected),
            "samples": samples, "sampling": sampling}


def verify_task_result(result, config):
    """Verify owned raw bytes. Stamp recorded provenance in default dev mode."""
    from .dev_mode import NOT_COMPUTED, dev_mode_enabled, dev_stamp, seal_check
    from .schemas import strict_json_loads
    from .stage_inputs import read_bound
    validate_config(config)
    backend = config["backend"]
    is_serving = backend["name"] == SERVING_BACKEND_NAME
    if not is_serving:
        require_hf_reader(backend)
    artifacts = result["artifacts"]
    expected_artifacts = 2 if is_serving else 1
    if len(artifacts) != expected_artifacts:
        raise ValueError(
            "serving task result requires its raw lm-eval and witness artifacts"
            if is_serving else "task result requires its raw lm-eval artifact"
        )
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
    dev = dev_mode_enabled()
    if is_serving:
        if identity.get("backend_name") != SERVING_BACKEND_NAME:
            raise ValueError("serving task result must declare local-completions backend identity")
        if (identity.get("base_url") != backend["base_url"]
                or identity.get("served_alias") != backend["served_alias"]):
            raise ValueError("serving task endpoint or alias differs from configuration")
        raw_output_types = _raw_task_output_types(raw, config)
        required = require_serving_capabilities(backend["capabilities"], raw_output_types)
        if identity.get("capabilities") != backend["capabilities"]:
            raise ValueError("serving task declared capabilities differ from configuration")
        if identity.get("required_operations") != required:
            raise ValueError("serving task required operations differ from owned raw task definitions")
        witness_artifact = artifacts[1]
        _validate_bound_file_ref(witness_artifact, "serving task witness artifact")
        configured_pub = backend["witness"]["publication"]
        if witness_artifact["sha256"] != configured_pub["sha256"]:
            raise ValueError("serving task witness artifact digest differs from configuration")
        witness_summary = verify_serving_backend_witness(
            backend, prove_files=not dev, publication=witness_artifact,
        )
        if witness_artifact["path"] != configured_pub["path"]:
            from .served_task_witness_core import read_witness_evidence_file
            read_witness_evidence_file(configured_pub["path"])
            if str((Path.cwd() / configured_pub["path"]).resolve()) != witness_summary["publication"]["path"]:
                raise ValueError("serving task witness artifact path differs from configuration")
        if identity.get("serving_witness") != witness_summary:
            raise ValueError("serving task recorded witness metadata differs from verified witness")
        _verify_serving_identity_matches_witness(identity, witness_summary)
        if OFFLINE_WITNESS_LIMITATION not in result["limitations"]:
            result["limitations"].append(OFFLINE_WITNESS_LIMITATION)
    elif "backend_name" in identity and identity["backend_name"] != HF_BACKEND_NAME:
        raise ValueError("HF task replay cannot accept a non-HF result")
    model = {"path": identity.get("model"), "artifact": identity.get("model_artifact")}
    tokenizer = {"path": identity.get("tokenizer"), "files": identity.get("tokenizer_files"),
                 "commit": identity.get("tokenizer_commit")}
    if dev:
        current_model = current_tokenizer = NOT_COMPUTED
    else:
        current_model = {"path": backend["pretrained"], "artifact": _task_model_artifact(backend)}
        commit = None
        if not is_serving and not Path(backend["tokenizer"]).is_dir():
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
