#!/usr/bin/env python3
"""validate_native_export.py — load a compressed-tensors checkpoint via
vLLM and do a single forward + greedy decode. Binary check: either
vLLM accepts the format and produces tokens, or it doesn't.

Usage (from inside a vllm-node container):
    python -m prismaquant.validate_native_export \\
        --model dq-runs-new/qwen36-fresh/exported \\
        --prompt "The capital of France is" \\
        --max-new-tokens 16

The script can optionally upgrade the container's flashinfer to a
serving-profile-pinned version before loading; this is needed for some vLLM builds
that ship with a flashinfer that can't dispatch the NVFP4 MoE backend
on Blackwell. Pass `--no-flashinfer-upgrade` to skip.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import subprocess
import sys
from pathlib import Path


_DEFAULT_FLASHINFER_PACKAGES = ("flashinfer-python", "flashinfer-cubin")

#: The quantization this gate loads with (``LLM(..., quantization=...)`` in
#: `_run_arm`). A module constant so the lane check below reads the same value
#: the load uses, rather than a second spelling of it that can drift.
NATIVE_QUANTIZATION = "compressed-tensors"


def _artifact_quant_method(model_dir: str | Path) -> str | None:
    """The artifact's declared ``quantization_config.quant_method``, if any.

    Reads the top-level ``config.json`` entry and the multimodal nesting
    under ``text_config`` -- the same two places the streaming loader reads
    (``layer_streaming``) -- so a Tessera ``text_config`` cannot walk past.
    """
    try:
        cfg = json.loads(Path(model_dir, "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    candidates = [cfg.get("quantization_config")]
    nested = cfg.get("text_config")
    if isinstance(nested, dict):
        candidates.append(nested.get("quantization_config"))
    for qc in candidates:
        if isinstance(qc, dict) and qc.get("quant_method"):
            return str(qc["quant_method"])
    return None


def require_native_lane_artifact(model_dir: str | Path) -> str | None:
    """Refuse an artifact this gate cannot load, naming the lane that can.

    This is the NATIVE lane's load gate, not a lane-generic one -- exactly as
    the GGUF lane has its own ``llama-completion`` smoke instead
    (RobTand/prismaquant#119). Loading a foreign-lane artifact with
    ``quantization="compressed-tensors"`` dies inside vLLM on bytes it was
    never going to dispatch; refusing up front says which gate to run
    instead. Returns the declared method on pass (``None`` when the artifact
    declares none, preserving the dense-smoke behavior).
    """
    found = _artifact_quant_method(model_dir)
    if found is not None and found != NATIVE_QUANTIZATION:
        raise SystemExit(
            f"[validate] REFUSE: {model_dir} declares "
            f"quantization_config.quant_method={found!r}, but this gate loads "
            f"with quantization={NATIVE_QUANTIZATION!r}: it is the "
            f"compressed-tensors lane's load smoke, not a lane-generic one. "
            f"A {found!r} artifact is served by its own lane and its own "
            f"gates (see `python -m prismaquant.lane_spec --help`); running "
            f"it here would fail inside vLLM on bytes this quantization "
            f"was never going to dispatch.")
    return found


def maybe_upgrade_flashinfer(
    version: str,
    *,
    package_names: tuple[str, ...] = _DEFAULT_FLASHINFER_PACKAGES,
    env: dict[str, str] | None = None,
) -> None:
    """Raise flashinfer-python and flashinfer-cubin to at least `version` and
    set FLASHINFER_DISABLE_VERSION_CHECK=1 to bypass the AOT-cache pin
    that lags behind PyPI. No-op if the installed version is already >= target.

    The profile version is a FLOOR, never an exact pin, and this comparison is
    the whole reason why. It was `== version`, which made a newer install look
    wrong and pip-installed the older one over it. Measured 2026-08-14 on the
    Qwen3.8-27B native-export gate: `gridbook:0.8.6-clean-dde15e0` ships
    flashinfer 0.6.18, the `vllm_packed_moe` profile pins 0.6.8.post1, so the
    gate DOWNGRADED a working container and the engine died with
    `ImportError: cannot import name 'set_autotune_process_group' from
    'flashinfer.autotuner'` — vLLM 0.26 needs the newer API. The pin's original
    purpose was the opposite problem (images too old to dispatch the NVFP4 MoE
    backend on Blackwell), and a floor satisfies that intent without being able
    to break a container that was already fine.
    """
    for key, value in (env or {"FLASHINFER_DISABLE_VERSION_CHECK": "1"}).items():
        os.environ.setdefault(key, value)

    def _parts(v: str) -> tuple[int, ...]:
        # "0.6.8.post1" -> (0, 6, 8); trailing .postN/.devN are ignored, so a
        # post-release never reads as older than its own base version.
        out = []
        for chunk in str(v).split("."):
            digits = "".join(c for c in chunk if c.isdigit())
            if not digits or not chunk[:1].isdigit():
                break
            out.append(int(digits))
        return tuple(out)

    try:
        import flashinfer
        installed = getattr(flashinfer, "__version__", "0.0")
        if installed == version or _parts(installed) >= _parts(version):
            print(f"[validate] flashinfer {installed} already satisfies the "
                  f"{version} floor — not touching it", flush=True)
            return
    except ImportError:
        pass
    package_specs = [f"{name}=={version}" for name in package_names]
    print(f"[validate] upgrading {', '.join(package_names)} to {version}",
          flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--upgrade", "-q",
        *package_specs,
    ])


def _flashinfer_runtime_package(target_profile: str):
    from .serving_profiles import load_serving_profile

    profile = load_serving_profile(target_profile)
    spec = profile.runtime_package("flashinfer")
    if spec is None:
        return (
            "0.6.8.post1",
            _DEFAULT_FLASHINFER_PACKAGES,
            {"FLASHINFER_DISABLE_VERSION_CHECK": "1"},
        )
    return (
        spec.version or "0.6.8.post1",
        spec.pip_packages or _DEFAULT_FLASHINFER_PACKAGES,
        spec.env_dict() or {"FLASHINFER_DISABLE_VERSION_CHECK": "1"},
    )


def _resolve_validation_target_profile(
    model_dir: str | Path,
    requested: str | None,
) -> str:
    """Resolve the serving profile for an exported checkpoint smoke.

    A profile this build cannot name falls back to the `default=` target below.
    `DeadVendoredOverrideError` does not (#201): it says the architecture is
    known and its modelling path is dead, and a validator that answers by
    fallback on a checkpoint it was just told it cannot reason about is
    validating the wrong thing.
    """
    from .model_profiles.registry import DeadVendoredOverrideError, detect_profile
    from .serving_profiles import resolve_target_profile

    try:
        profile = detect_profile(str(model_dir))
    except DeadVendoredOverrideError:
        raise
    except Exception:
        profile = None
    return resolve_target_profile(
        profile,
        requested,
        default="vllm_packed_moe",
    )


def summarize_quantization_config(cfg_path: Path) -> None:
    cfg = json.loads(cfg_path.read_bytes())
    qc = cfg.get("quantization_config", {})
    print(f"[validate] quant_method: {qc.get('quant_method', '<missing>')}")
    print(f"[validate] format:       {qc.get('format', '<missing>')}")
    for gn, g in qc.get("config_groups", {}).items():
        w = g.get("weights", {})
        print(f"[validate]   {gn}: bits={w.get('num_bits')} "
              f"strategy={w.get('strategy')} group={w.get('group_size')} "
              f"format={g.get('format')} n_targets={len(g.get('targets', []))}")
    print(f"[validate]   ignore: {len(qc.get('ignore', []))} entries")


# vLLM 0.26 normalizes MTPModelTypes to "mtp" in SpeculativeConfig.
_MTP_METHOD_ALIASES = frozenset("""
    deepseek_mtp mimo_mtp mimo_v2_mtp glm4_moe_mtp glm4_moe_lite_mtp glm_ocr_mtp ernie_mtp
    nemotron_h_mtp exaone_moe_mtp exaone4_5_mtp qwen3_next_mtp qwen3_5_mtp longcat_flash_mtp
    minimax_m3_mtp bailing_hybrid_mtp mtp pangu_ultra_moe_mtp step3p5_mtp hy_v3_mtp gemma4_mtp inkling_mtp
""".split())
_NATIVE_SPECULATIVE_METHODS = _MTP_METHOD_ALIASES | frozenset("""
    ngram [ngram] ngram_gpu medusa mlp_speculator draft_model suffix custom_class
    eagle eagle3 extract_hidden_states dflash dspark
""".split())
_NATIVE_DISTRIBUTED_ENV = (
    "RAY_ADDRESS", "RAY_HEAD_IP", "RAY_PLACEMENT_GROUP", "RAY_PLACEMENT_GROUP_ID",
    "VLLM_RAY_BUNDLE_INDICES", "VLLM_RAY_DP_PLACEMENT_NODE_IPS",
    "VLLM_DP_SIZE", "VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL", "VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT",
)


def _canonical_native_speculative_method(method):
    return "mtp" if isinstance(method, str) and method in _MTP_METHOD_ALIASES else method


def _speculative_config_uses_embedded_mtp(spec: dict) -> bool:
    return _canonical_native_speculative_method(spec.get("method")) == "mtp"


def _install_route_sweep_hooks(llm, sweep_path: Path | None):
    """Attach the per-module forward counters before the generate runs."""
    if sweep_path is None:
        return None
    from .compressed_route_sweep import install_route_sweep_hooks

    apply_model = getattr(llm, "apply_model", None)
    if apply_model is None:
        print("[validate] route sweep: this vLLM build has no "
              "LLM.apply_model; the sweep will record that and the gate "
              "reads it as NOT VERIFIED", flush=True)
        return None
    counts = apply_model(install_route_sweep_hooks)
    print(f"[validate] route sweep: dispatch counters on {counts} module(s) "
          f"per rank", flush=True)
    return counts


def _write_route_sweep(llm, sweep_path: Path | None, hooks, *, model_dir: Path,
                       spec, enforce_eager: bool, args, prompt_ran: bool,
                       checkpoint_identity, check_load_unchanged):
    """Write this arm's served-route sweep beside the smoke's verdict.

    The sweep is taken from THE SAME loaded engine that just generated, so the
    routes recorded are the routes that ran -- principle 8's execution
    identity, not a second load that might resolve differently.
    """
    if sweep_path is None:
        return None
    from .compressed_route_sweep import sweep_via_apply_model, write_sweep

    load = {
        "model_dir": str(model_dir),
        "quantization": NATIVE_QUANTIZATION,
        "enforce_eager": bool(enforce_eager),
        "speculative_config": spec is not None,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "hooks_attached": hooks,
    }
    record = sweep_via_apply_model(llm, load=load, prompt_ran=prompt_ran)
    check_load_unchanged()
    record["checkpoint_identity"] = checkpoint_identity
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    write_sweep(str(sweep_path), record)
    print(f"[validate] route sweep written: {sweep_path}", flush=True)
    print("[validate]   close route.sweep with: python -m "
          "prismaquant.shipcard_cli fill-route-sweep <shipcard.json> "
          f"--sweep {sweep_path}", flush=True)
    return sweep_path


def _route_sweep_path(args, arm: str) -> Path | None:
    """Where this arm writes its served-route sweep, if asked for one.

    Only the EAGER arm writes one.  The sweep's dispatch counts come from
    forward hooks, and a CUDA-graph replay does not run them, so a graph-arm
    sweep would report zeros that mean "not observed" while looking exactly
    like "priced but never ran".  Refusing to write it is how that stays
    unambiguous (`compressed_route_sweep_gate` reads a non-eager load as NOT
    VERIFIED for the same reason).
    """
    if not getattr(args, "route_sweep_out", None) or arm != "eager":
        return None
    return Path(args.route_sweep_out)


def _graph_image() -> str:
    """Observe the container image, stamping unavailable identity evidence per D32."""
    import re
    from .dev_mode import NOT_COMPUTED, seal_check

    try:
        observed = (Path("/proc/self/cgroup").read_text()
                    + Path("/proc/self/mountinfo").read_text())
        containers = set(re.findall(r"/docker(?:/containers/|/|-)([0-9a-f]{64})(?:/|\.scope|$)",
                                    observed, re.MULTILINE))
        if len(containers) != 1:
            raise ValueError("cannot identify this process's Docker container")
        container_id = containers.pop()
        container = json.loads(subprocess.check_output(
            ["docker", "container", "inspect", container_id], text=True))[0]
        seal_check("container_id", container_id, container["Id"],
                   where="native_export.graph")
        if not container["State"]["Running"]:
            raise ValueError("observed container is not running")
        image = json.loads(subprocess.check_output(
            ["docker", "image", "inspect", container["Image"]], text=True))[0]
        seal_check("image_id", container["Image"], image["Id"],
                   where="native_export.graph")
        digests = {ref for ref in image.get("RepoDigests", [])
                   if re.fullmatch(r".+@sha256:[0-9a-f]{64}", ref)}
        reference = container["Config"]["Image"]
        if reference in digests:
            return reference
        if len(digests) == 1:
            return digests.pop()
        raise ValueError("container image has no unique observed manifest digest")
    except (OSError, ValueError, KeyError, IndexError, TypeError,
            subprocess.CalledProcessError) as exc:
        seal_check("image", "observed container manifest digest", NOT_COMPUTED,
                   where=f"native_export.graph: {exc}")
        return NOT_COMPUTED


def _graph_tessera_source_sha256() -> str:
    """Hash installed Python sources using Tessera #702's sha256sum recipe."""
    from .lane_spec import single_lane_hook

    hook = single_lane_hook("graph_tessera_source_sha256")
    if hook is None:
        from .dev_mode import NOT_COMPUTED, seal_check

        seal_check(
            "tessera_src_sha256",
            "installed Tessera Python source digest",
            NOT_COMPUTED,
            where="native_export.graph: no lane provides graph_tessera_source_sha256",
        )
        return NOT_COMPUTED
    return hook()


def _graph_config_json(value):
    """Keep observed config values, including enum values, as strict JSON data."""
    from dataclasses import asdict, is_dataclass
    from enum import Enum
    from collections.abc import Mapping
    from .digests import canonical_json

    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Enum):
        return _graph_config_json(value.value)
    if isinstance(value, Mapping):
        return {key: _graph_config_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_graph_config_json(item) for item in value]
    return canonical_json(value, where="native_export.graph: observed config")


def _graph_rank_observation(model, *, model_dir: str) -> dict:
    """Read the worker's image and TP group; never infer NCCL transport."""
    from vllm.distributed import get_tp_group
    from .digests import file_sha256hex

    group = get_tp_group()
    size, rank = group.world_size, group.rank_in_group
    if type(size) is not int or size < 1 or type(rank) is not int or not 0 <= rank < size:
        raise ValueError("cannot observe the worker's tensor-parallel group")
    if size != 1:
        raise ValueError("observed fabric is unavailable above one rank; an NCCL environment request is not transport evidence")
    return {"rank": rank, "tensor_parallel_size": size,
            "image": _graph_image(), "fabric": "none",
            "tessera_src_sha256": _graph_tessera_source_sha256(),
            "model_config_sha256": file_sha256hex(Path(model_dir) / "config.json")}


def _graph_serve_scope(llm, config, model_dir: Path, supplied: dict, *, image: str,
                       source_sha256: str, config_sha256: str) -> tuple[dict, dict, list]:
    """Observe the actual loaded engine, separately from its supplied config."""
    import re
    from collections.abc import Mapping
    from functools import partial
    from .digests import canonical_json_bytes
    if not isinstance(image, str) or re.fullmatch(r".+@sha256:[0-9a-f]{64}", image) is None:
        raise ValueError("the graph smoke has no observed content-addressed image")
    if not isinstance(source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None:
        raise ValueError("the graph smoke has no observed Tessera source digest")
    scope = {"image": image, "model_config_sha256": config_sha256,
             "tessera_src_sha256": source_sha256, "compilation_config": supplied}
    for name, parent, attribute in (
        ("max_model_len", "model_config", "max_model_len"),
        ("max_num_seqs", "scheduler_config", "max_num_seqs"),
        ("tensor_parallel_size", "parallel_config", "tensor_parallel_size"),
        ("speculative_tokens", "speculative_config", "num_speculative_tokens"),
    ):
        owner = getattr(config, parent, None)
        value = (0 if name == "speculative_tokens" and config is not None
                 and hasattr(config, parent) and owner is None
                 else getattr(owner, attribute, None))
        if type(value) is not int or value < (0 if name == "speculative_tokens" else 1):
            raise ValueError(f"cannot derive {name} from the observed engine config")
        scope[name] = value
    compilation = _graph_config_json(getattr(config, "compilation_config", None))
    priority = _graph_config_json(getattr(getattr(config, "kernel_config", None), "ir_op_priority", None))
    if not isinstance(compilation, Mapping) or not isinstance(compilation.get("custom_ops"), list) or not all(isinstance(item, str) for item in compilation["custom_ops"]):
        raise ValueError("missing observed resolved compilation/custom_ops settings")
    if not isinstance(priority, (Mapping, list, str)):
        raise ValueError("missing observed ir_op_priority settings")
    if any(name not in compilation or canonical_json_bytes(compilation[name], where="observed compilation") != canonical_json_bytes(value, where="supplied compilation")
           for name, value in supplied.items()):
        raise ValueError("observed resolved compilation_config differs from the supplied input")
    resolved = {"compilation_config": compilation, "ir_op_priority": priority}
    apply_model = getattr(llm, "apply_model", None)
    if not callable(apply_model):
        raise ValueError("cannot observe graph smoke ranks through LLM.apply_model")
    ranks = apply_model(partial(_graph_rank_observation, model_dir=str(model_dir)))
    size = scope["tensor_parallel_size"]
    if not isinstance(ranks, list) or len(ranks) != size:
        raise ValueError("missing every-rank graph smoke observation")
    seen = set()
    for row in ranks:
        if not isinstance(row, Mapping) or type(row.get("rank")) is not int or not 0 <= row["rank"] < size or row["rank"] in seen or row.get("tensor_parallel_size") != size:
            raise ValueError("malformed graph smoke rank observation")
        seen.add(row["rank"])
        for name in ("image", "model_config_sha256", "tessera_src_sha256"):
            if row.get(name) != scope[name]:
                raise ValueError(f"rank {row['rank']} observed {name} disagrees with the engine")
        fabric = row.get("fabric")
        allowed = ("none",) if size == 1 else ("socket", "roce")
        if not isinstance(fabric, str) or fabric not in allowed:
            raise ValueError(f"rank {row['rank']} has no observed fabric")
    scope["fabric"] = ranks[0]["fabric"]
    if any(row["fabric"] != scope["fabric"] for row in ranks):
        raise ValueError("rank fabric observations disagree")
    return scope, resolved, ranks


def _run_arm(args, model_dir: Path, spec: dict | None, *,
             enforce_eager: bool, view=None) -> dict:
    """One load+generate smoke. Returns a shipcard-shaped verdict block."""
    arm = "eager" if enforce_eager else "graph"
    print(f"[validate] starting vLLM ({arm} arm) ...", flush=True)
    sweep_path = _route_sweep_path(args, arm)
    if sweep_path is not None:
        # vLLM V1 runs EngineCore in a subprocess; `LLM.apply_model` reaches
        # the workers either way, but keeping it in-process is what the
        # archived Gridbook probe learned to do and it keeps the sweep's
        # objects the same objects the generate ran on.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from .checkpoint_identity import (
        FORBIDDEN_LOAD_ENV_VARS, check_load_environment, checkpoint_identity_from_snapshot,
    )
    from .shipcard import open_verified_load_view

    try:
        check_load_environment(os.environ)
        backend = "uni" if getattr(args, "tensor_parallel_size", 1) == 1 else "mp"
        for name in _NATIVE_DISTRIBUTED_ENV:
            if os.environ.get(name):
                raise ValueError(f"native smoke refuses a distributed executor override: {name}")
        if os.environ.get("VLLM_DISTRIBUTED_EXECUTOR_BACKEND", backend) not in ("", backend):
            raise ValueError("native smoke refuses a distributed executor override: VLLM_DISTRIBUTED_EXECUTOR_BACKEND")
        for name in FORBIDDEN_LOAD_ENV_VARS:
            os.environ.pop(name, None)
        context = (nullcontext(view) if view is not None else
                   open_verified_load_view(model_dir, require_weight_manifest=not enforce_eager))
        with context as view:
            require_native_lane_artifact(view.path)
            engine_spec = _bind_speculative_model(spec, model_dir, view.path)
            identity = checkpoint_identity_from_snapshot(view.snapshot)
            try:
                verdict = _observe_arm(args, model_dir, view, engine_spec, identity,
                                       backend=backend, enforce_eager=enforce_eager, arm=arm, sweep_path=sweep_path)
            except Exception as exc:
                view.check_unchanged()
                verdict = _failed_arm(arm, enforce_eager, exc)
                verdict["checkpoint_identity"] = identity
        return verdict
    except Exception as exc:
        return _failed_arm(arm, enforce_eager, exc)


def _failed_arm(arm, enforce_eager, exc):
    print(f"[validate] {arm} arm FAILED: {exc!r}", flush=True)
    return {
        "passed": False,
        "detail": f"{arm}: {type(exc).__name__}: {exc}",
        "metrics": {"arm": arm, "enforce_eager": enforce_eager},
    }


def _bind_speculative_model(spec, model_dir, view_path):
    if spec is None:
        return None
    overrides = {"target_model_config", "draft_model_config", "draft_load_config",
                 "subfolder", "revision", "code_revision", "custom_method", "speculator_options"}
    if not isinstance(spec, dict):
        raise ValueError("speculative config must be a JSON object")
    normalized = {key.replace("-", "_"): value for key, value in spec.items()}
    if len(normalized) != len(spec) or overrides.intersection(normalized):
        raise ValueError("speculative config contains an unsupported load override")
    spec = normalized
    draft = spec.get("model")
    if draft is not None:
        if not isinstance(draft, str) or Path(draft).absolute() != model_dir.absolute():
            raise ValueError("speculative model must use the verified target checkpoint")
        spec["model"] = str(view_path)
    elif "model" not in spec and not _speculative_config_uses_embedded_mtp(spec):
        spec["model"] = str(view_path)
    return spec


def _verify_loaded_engine_binding(llm, view, spec, backend, tensor_parallel_size, *,
                                  tokenizer_path=None, tokenizer_identity=None):
    engine = getattr(llm, "llm_engine", None)
    config = getattr(engine, "vllm_config", None)
    if config is None or not hasattr(config, "speculative_config"):
        raise ValueError("missing resolved vLLM engine configuration")
    parallel = getattr(config, "parallel_config", None)
    topology = {
        "distributed_executor_backend": backend, "placement_group": None,
        "nnodes": 1, "node_rank": 0, "data_parallel_size": 1, "data_parallel_rank": 0,
        "pipeline_parallel_size": 1, "tensor_parallel_size": tensor_parallel_size,
        "world_size": tensor_parallel_size, "local_world_size": tensor_parallel_size,
    }
    for name, expected in topology.items():
        if getattr(parallel, name, None) != expected:
            raise ValueError(f"resolved vLLM {name} differs from the local worker topology")

    def check_path(value, label, expected_path=view.path):
        if not isinstance(value, str) or Path(value) != expected_path:
            raise ValueError(f"resolved vLLM {label} differs from the verified load view")

    expected_tok = view.path if tokenizer_path is None else tokenizer_path
    expected_tok_id = view.snapshot["root_identity"] if tokenizer_identity is None else tokenizer_identity

    def check_model(model, label):
        check_path(getattr(model, "model", None), label)
        tokenizer = getattr(model, "tokenizer", None)
        check_path(tokenizer, f"{label} tokenizer", expected_path=expected_tok)
        try:
            info = Path(tokenizer).stat()
        except OSError as exc:
            raise ValueError(f"resolved vLLM {label} tokenizer differs from the verified load view") from exc
        if expected_tok_id != {"device": info.st_dev, "inode": info.st_ino}:
            raise ValueError(f"resolved vLLM {label} tokenizer differs from the verified load view")
        for name in ("hf_config_path", "model_weights"):
            value = getattr(model, name, None)
            if value is not None and (name != "model_weights" or value != ""):
                check_path(value, f"{label} {name}")

    check_model(getattr(config, "model_config", None), "model")
    if hasattr(engine, "model_config"):
        check_model(engine.model_config, "engine model")
    resolved = config.speculative_config
    if (resolved is None) != (spec is None):
        raise ValueError("resolved vLLM speculative configuration differs from the request")
    if resolved is not None:
        method = getattr(resolved, "method", None)
        if (not isinstance(method, str) or method not in _NATIVE_SPECULATIVE_METHODS
                or ("method" in spec and _canonical_native_speculative_method(method)
                    != _canonical_native_speculative_method(spec["method"]))):
            raise ValueError("resolved vLLM speculative method differs from the request")
        if "num_speculative_tokens" in spec:
            requested = spec["num_speculative_tokens"]
            if type(requested) is not int or getattr(resolved, "num_speculative_tokens", None) != requested:
                raise ValueError("resolved vLLM speculative num_speculative_tokens differs from the request")
        target = getattr(resolved, "target_model_config", None)
        if target is not None:
            check_model(target, "speculative target model")
        model = getattr(resolved, "model", None)
        draft = getattr(resolved, "draft_model_config", None)
        if model is not None:
            check_path(model, "speculative model")
        if draft is not None:
            check_model(draft, "speculative draft model")
        if model is None and draft is None and not (
            _speculative_config_uses_embedded_mtp(spec)
            and _canonical_native_speculative_method(method) == "mtp"
        ):
            raise ValueError("missing resolved vLLM speculative model or embedded MTP")
    view.check_unchanged()
    return config


def _tokenizer_tree_sha256(root: Path, identity: dict) -> str:
    """File-tree SHA-256 of the pinned compatibility tokenizer directory.

    The root must still be the identity-pinned directory. Any link or special
    entry refuses; each file is streamed through a no-follow descriptor. The
    records are ``relative POSIX path NUL content-hex LF`` in path-string order
    (``digests.provisioning_tree_sha256``'s format).
    """
    import stat
    from .digests import chunks_sha256hex, file_digest_sha256hex

    info = os.lstat(root)
    if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != (identity["device"], identity["inode"]):
        raise ValueError("the compatibility tokenizer directory is not the pinned one")

    def refuse(error):
        raise error

    records = []
    for directory, dirs, files in os.walk(root, onerror=refuse, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(directory, name)
            mode = os.lstat(path).st_mode
            if not (stat.S_ISDIR(mode) if name in dirs else stat.S_ISREG(mode)):
                raise ValueError(f"compatibility tokenizer holds a link or special entry: {path.relative_to(root)}")
        for name in files:
            path = Path(directory, name)
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise ValueError(f"compatibility tokenizer holds a link or special entry: {path.relative_to(root)}")
                records.append((path.relative_to(root).as_posix(), file_digest_sha256hex(handle)))
    return chunks_sha256hex(chunk for name, digest in sorted(records)
                            for chunk in (name.encode("utf-8"), b"\0", digest.encode("ascii"), b"\n"))


def _optional_llm_kwargs(args):
    """The vLLM overrides, the pinned tokenizer, and the record of every non-default one."""
    from .digests import canonical_json

    extra = {}
    batched = getattr(args, "max_num_batched_tokens", None)
    if batched is not None:
        if type(batched) is not int or batched < 1:
            raise ValueError("--max-num-batched-tokens must be a positive integer")
        extra["max_num_batched_tokens"] = batched
    engram = getattr(args, "engram_config", None)
    if engram is not None:
        parsed = canonical_json(json.loads(engram) if isinstance(engram, str) else engram,
                                where="native_export: supplied engram_config")
        if not isinstance(parsed, dict):
            raise ValueError("engram_config must be an explicit JSON object")
        extra["engram_config"] = parsed
    moe_backend = getattr(args, "moe_backend", None)
    if moe_backend is not None:
        if not isinstance(moe_backend, str) or not moe_backend.strip():
            raise ValueError("--moe-backend must be a non-empty string")
        extra["moe_backend"] = moe_backend
    if getattr(args, "language_model_only", False):
        extra["language_model_only"] = True
    tok_path = tok_identity = None
    raw_tok = getattr(args, "tokenizer", None)
    if raw_tok is not None:
        if not isinstance(raw_tok, str) or not raw_tok.strip():
            raise ValueError("--tokenizer must be a non-empty local directory path")
        tok_path = Path(raw_tok).resolve(strict=True)
        if not tok_path.is_dir():
            raise ValueError("--tokenizer must be an existing directory")
        st = tok_path.stat()
        tok_identity = {"device": st.st_dev, "inode": st.st_ino}
        extra["tokenizer"] = str(tok_path)
    overrides = {name: value for name, value in extra.items() if name != "tokenizer"}
    if getattr(args, "no_trust_remote_code", False):
        overrides["trust_remote_code"] = False
    if tok_path is not None:
        overrides["tokenizer"] = {"path": str(tok_path), "tree_sha256": _tokenizer_tree_sha256(tok_path, tok_identity)}
    return extra, tok_path, tok_identity, overrides


def _observe_arm(args, model_dir, view, spec, checkpoint_identity, *, backend, enforce_eager, arm, sweep_path):
    import copy

    from .digests import bytes_sha256hex, canonical_json

    llm = None
    model_sha = checkpoint_identity["model_sha"]
    try:
        graph_metrics = {}
        compilation = None
        if not enforce_eager:
            path = getattr(args, "graph_receipt", None)
            if not path:
                raise ValueError("graph_receipt_path is required (--graph-receipt)")
            path = Path(path).resolve(strict=True)
            with path.open("rb") as handle:
                raw = handle.read(128 * 1024 * 1024 + 1)
            if len(raw) > 128 * 1024 * 1024:
                raise ValueError("graph receipt exceeds 128 MiB")
            graph_metrics = {"graph_receipt_path": str(path),
                             "graph_receipt_sha256": bytes_sha256hex(raw)}
            compilation = canonical_json(json.loads(args.compilation_config),
                                         where="native_export.graph: supplied compilation_config")
            if not isinstance(compilation, dict):
                raise ValueError("compilation_config must be an explicit JSON object")
            image = _graph_image()
            source_sha256 = _graph_tessera_source_sha256()
            from .shipcard import load_shipcard

            config_sha256 = bytes_sha256hex(view.snapshot["config_bytes"])
            card_path = getattr(args, "shipcard", None) or model_dir / "shipcard.json"
            if load_shipcard(card_path).get("model_sha") != model_sha:
                raise ValueError("artifact identity differs from its shipcard before the graph smoke")
        from vllm import LLM, SamplingParams

        tensor_parallel_size = getattr(args, "tensor_parallel_size", 1)
        extra_llm, tokenizer_path, tokenizer_identity, overrides = _optional_llm_kwargs(args)
        llm = LLM(
            model=str(view.path),
            quantization=NATIVE_QUANTIZATION,
            trust_remote_code=not bool(getattr(args, "no_trust_remote_code", False)),
            enforce_eager=enforce_eager,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=getattr(args, "max_num_seqs", 1),
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend=backend,
            speculative_config=copy.deepcopy(spec),
            **({"compilation_config": copy.deepcopy(compilation)} if not enforce_eager else {}),
            **copy.deepcopy(extra_llm),
        )
        config = _verify_loaded_engine_binding(
            llm, view, spec, backend, tensor_parallel_size,
            tokenizer_path=tokenizer_path, tokenizer_identity=tokenizer_identity,
        )
        if not enforce_eager:
            scope, resolved, ranks = _graph_serve_scope(
                llm, config, view.path, compilation, image=image,
                source_sha256=source_sha256, config_sha256=config_sha256)
            graph_metrics["serve_scope"] = {**scope, "engine_overrides": overrides}
            graph_metrics["graph_smoke_observation"] = {"resolved": resolved, "ranks": ranks,
                                                       "model_sha_before": model_sha}
        hooks = _install_route_sweep_hooks(llm, sweep_path)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
        out = llm.generate([args.prompt], sp)
        print(f"[validate] generated ({arm}):", flush=True)
        texts = []
        for o in out:
            text = o.outputs[0].text
            texts.append(text)
            print(f"  prompt: {o.prompt!r}", flush=True)
            print(f"  output: {text!r}", flush=True)
        produced = sum(len(t) for t in texts)
        view.check_unchanged()
        if (tokenizer_path is not None and
                _tokenizer_tree_sha256(tokenizer_path, tokenizer_identity) != overrides["tokenizer"]["tree_sha256"]):
            raise ValueError("the compatibility tokenizer changed during the smoke")
        if not enforce_eager:
            graph_metrics["graph_smoke_observation"].update(
                model_sha_after=model_sha,
                generation={"prompt": args.prompt, "outputs": texts})
        sweep_written = _write_route_sweep(
            llm, sweep_path, hooks,
            model_dir=model_dir, spec=spec, enforce_eager=enforce_eager,
            args=args, prompt_ran=produced > 0,
            checkpoint_identity=checkpoint_identity,
            check_load_unchanged=view.check_unchanged)
        metrics = {"arm": arm, "generated_chars": produced,
                   "enforce_eager": enforce_eager,
                   "max_new_tokens": args.max_new_tokens, "engine_overrides": overrides}
        metrics.update(graph_metrics)
        if sweep_written is not None:
            metrics["route_sweep"] = str(sweep_written)
        return {
            "passed": produced > 0,
            "detail": (f"{arm}: generated {produced} chars"
                       if produced else f"{arm}: generated NOTHING"),
            "metrics": metrics,
            "checkpoint_identity": checkpoint_identity,
        }
    finally:
        # --both-arms holds two engines in one process otherwise; on a
        # unified-memory box the second load then profiles against a pool the
        # first one still owns.
        if llm is not None:
            try:
                del llm
                import gc

                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _slot_record(spec: dict | None, verdict: dict) -> dict:
    from .checkpoint_identity import parse_checkpoint_identity
    from .shipcard import git_provenance
    from .shipcard_slots import make_record

    arm = verdict["metrics"]["arm"]
    identity = parse_checkpoint_identity(verdict.get("checkpoint_identity"))
    return make_record(
        slot=f"native_export.{arm}",
        tool="validate_native_export.py",
        passed=bool(verdict["passed"]),
        model_sha=identity["model_sha"],
        metrics=verdict["metrics"],
        detail=verdict["detail"],
        spec_decode_detected=(verdict["metrics"]["serve_scope"]["speculative_tokens"] > 0
                              if arm == "graph" and "serve_scope" in verdict["metrics"]
                              else spec is not None),
        git_commit=git_provenance().get("commit"),
        extra=identity,
    )


#: The arguments that both arms of one smoke must share.
_ARM_REQUEST = ("prompt", "max_new_tokens", "gpu_memory_utilization", "max_model_len", "max_num_seqs",
                "max_num_batched_tokens", "tensor_parallel_size", "engram_config", "moe_backend", "language_model_only",
                "no_trust_remote_code", "tokenizer", "target_profile", "speculative_config", "flashinfer_version",
                "no_flashinfer_upgrade")
_ARMS = ("eager", "graph")
_SERVING_PACKAGES = ("vllm", "torch", "transformers", "compressed-tensors", "tessera-quant", *_DEFAULT_FLASHINFER_PACKAGES)


def write_arm_verdict(path, args, spec, verdict) -> dict:
    """Publish the verdict of one arm for ``join_arm_verdicts``. Fill no shipcard slot.

    This process owns one complete engine: ``_verify_loaded_engine_binding`` checked its world size. The record
    has the complete slot record with this process's commit and time, and the installed serving packages.
    """
    from importlib.metadata import PackageNotFoundError, version

    from .checkpoint_identity import parse_checkpoint_identity
    from .quality_stage import replica, runtime_identity, shard_record, write_shard

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    import torch
    slot = _slot_record(spec, verdict)
    runtime = runtime_identity("cuda" if torch.cuda.is_available() else "cpu", commit=slot["git_commit"])
    binding = {"request": {name: getattr(args, name, None) for name in _ARM_REQUEST}, "spec": spec,
               "runtime": runtime, "packages": {name: installed(name) for name in _SERVING_PACKAGES},
               "checkpoint_identity": parse_checkpoint_identity(verdict.get("checkpoint_identity"))}
    return write_shard(path, shard_record(binding, replica(), [(verdict["metrics"]["arm"], {**verdict, "slot_record": slot})]))


def _checked_arm_verdicts(records, given) -> dict:
    """Return the slot records of one eager and one graph process, or refuse.

    Each record must show the arm that it names. A relabelled eager smoke has no graph receipt and ran eagerly.
    The separate shipcard verifier still requires the original equality-producer linkage of the graph receipt.
    """
    from .checkpoint_identity import parse_checkpoint_identity
    from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex
    from .quality_stage import join_shards
    from .shipcard_slots import _engine_override_problems

    if any(len(record["units"]) != 1 for record in records) or len({record["replica"]["id"] for record in records}) != len(_ARMS):
        raise ValueError("the eager and graph verdicts must come from two processes with one verdict each")
    binding = records[0]["binding"]
    verdicts = dict(zip(_ARMS, join_shards(_ARMS, binding, records), strict=True))
    request, identity = binding["request"], parse_checkpoint_identity(binding["checkpoint_identity"])
    if differs := sorted(name for name, value in given.items() if codec.encoded(value) != codec.encoded(request.get(name))):
        raise ValueError(f"the join options {differs} differ from the request of the arms")
    if request.keys() != set(_ARM_REQUEST) or not {"runtime", "packages"} <= binding.keys():
        raise ValueError("the arm verdicts name no complete request and runtime")
    for arm, verdict in verdicts.items():
        metrics, slot, passed = verdict["metrics"], verdict["slot_record"], verdict["passed"]
        chars = metrics.get("generated_chars")
        if type(passed) is not bool or metrics["arm"] != arm or metrics.get("enforce_eager") is not (arm == "eager"):
            raise ValueError(f"the {arm} verdict ran another arm or has no Boolean result")
        if (slot["slot"] != f"native_export.{arm}" or slot["passed"] is not passed or slot["detail"] != verdict["detail"]
                or codec.encoded(slot["metrics"]) != codec.encoded(metrics) or slot["git_commit"] != binding["runtime"]["git_commit"]
                or not isinstance(slot.get("filled_at"), str) or any(
                    owner.get(name) != value for owner in (slot, verdict["checkpoint_identity"]) for name, value in identity.items())):
            raise ValueError(f"the {arm} slot record differs from its verdict")
        if not passed:
            if type(chars) is int and chars > 0:
                raise ValueError(f"the failed {arm} verdict claims generated text")
            continue
        if type(chars) is not int or chars < 1 or metrics.get("max_new_tokens") != request["max_new_tokens"]:
            raise ValueError(f"the passed {arm} verdict generated no text for this request")
        overrides = metrics.get("engine_overrides")
        if problems := _engine_override_problems(arm, overrides):
            raise ValueError(problems[0])
        if (request["tokenizer"] is not None) != ("tokenizer" in overrides):
            raise ValueError(f"the {arm} verdict does not name the requested tokenizer tree")
        if arm == "graph":
            path, digest = metrics.get("graph_receipt_path"), metrics.get("graph_receipt_sha256")
            if not isinstance(path, str) or not is_sha256hex(digest) or bytes_sha256hex(Path(path).read_bytes()) != digest:
                raise ValueError("the graph receipt differs from the bytes that the graph arm read")
            scope, generation = metrics["serve_scope"], metrics["graph_smoke_observation"]["generation"]
            if (scope["tensor_parallel_size"] != request["tensor_parallel_size"] or generation["prompt"] != request["prompt"]
                    or sum(map(len, generation["outputs"])) != chars):
                raise ValueError("the graph observation differs from the request of the arms")
    if all(verdict["passed"] for verdict in verdicts.values()) and len({
            codec.sha256(verdict["metrics"]["engine_overrides"]) for verdict in verdicts.values()}) != 1:
        raise ValueError("the arms ran with different engine overrides or tokenizer trees")
    return {f"native_export.{arm}": verdict["slot_record"] for arm, verdict in verdicts.items()}


def _update_own_card(model_dir: Path, shipcard, snapshot, slots) -> None:
    """Replace both native slots in one write, if ``shipcard`` belongs to the artifact in ``model_dir``.

    ``snapshot`` is the open checkpoint snapshot. ``slots(identity)`` gives the records. The snapshot is checked
    again under the card lock, so neither the artifact nor the card can change between the check and the write.
    """
    from .checkpoint_identity import checkpoint_identity_from_snapshot
    from .shipcard import _check_slot_target, _now, _slot_artifact_dir, load_shipcard, update_shipcard

    target = Path(shipcard)
    root = _slot_artifact_dir(target, load_shipcard(target))
    if Path(model_dir).resolve(strict=True) != root:
        raise ValueError(f"the shipcard belongs to the artifact in {root}, not to {model_dir}")
    identity = checkpoint_identity_from_snapshot(snapshot)

    def fill(card):
        _check_slot_target(target, root, card)
        if card.get("model_sha") != identity["model_sha"]:
            raise ValueError("the shipcard describes other artifact bytes")
        new = slots(identity)
        if problems := snapshot["check_unchanged"]():
            raise ValueError(problems[0])
        if new.items() <= card["slots"].items():
            return False
        card["slots"].update(new)
        card["updated"] = _now()

    update_shipcard(target, fill, artifact_dir=root)


def join_arm_verdicts(paths, model_dir: Path, shipcard, given=()) -> list[dict]:
    """Write both ``native_export`` slots in one shipcard update, after both verdicts arrive.

    The arms ran in separate process groups. Both must name one request, runtime and checkpoint identity, and the
    artifact on disk must still have that identity. Each slot keeps the commit and the time of its own arm.
    ``paths`` can pin each file as ``PATH@SHA256``. ``given`` has the request options of the join command.

    A refused pair clears both slots of this artifact's card together. A card or a verdict of another artifact
    changes nothing.
    """
    from .quality_stage import load_shard
    from .shipcard import open_checkpoint_snapshot

    refusal, records = None, []

    def slots(identity):
        nonlocal refusal
        try:
            records.extend(load_shard(path) for path in paths)
            foreign = any(record["binding"]["checkpoint_identity"] != identity for record in records)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            foreign, refusal = False, exc
        if foreign:
            raise ValueError("an arm verdict belongs to other artifact bytes")
        try:
            if refusal is None:
                return _checked_arm_verdicts(records, dict(given))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            refusal = exc
        return {f"native_export.{arm}": None for arm in _ARMS}

    with open_checkpoint_snapshot(model_dir, require_weight_manifest=True, verify_weight_content=True) as snapshot:
        _update_own_card(model_dir, shipcard, snapshot, slots)
    if refusal is not None:
        raise ValueError(f"the arm verdicts are not usable: {refusal}") from refusal
    return [verdict for arm in _ARMS for record in records for name, verdict in record["units"] if name == arm]


def _record_arm(args, model_dir: Path, spec: dict | None, verdict: dict) -> bool:
    """Close the matching `native_export.*` shipcard slot."""
    if not args.shipcard:
        return True
    from .shipcard import fill_slot

    slot = f"native_export.{verdict['metrics']['arm']}"
    try:
        fill_slot(args.shipcard, slot, _slot_record(spec, verdict))
    except (OSError, ValueError, KeyError) as exc:
        verdict["detail"] += f". Shipcard write failed for {slot}: {exc}"
        try:
            fill_slot(args.shipcard, slot, None)
        except (OSError, ValueError, KeyError) as clear_exc:
            verdict["detail"] += f". Shipcard clear failed: {clear_exc}"
        return False
    print(f"[shipcard] filled {slot} in {args.shipcard}", flush=True)
    return True


def main():
    from .serving_profiles import serving_profile_names

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="Compressed-tensors checkpoint directory.")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="Optional vLLM max_num_batched_tokens override.")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--engram-config", default=None,
                    help="Optional JSON object supplied to vLLM engram_config (e.g. '{\"disk_offload\":true}').")
    ap.add_argument("--moe-backend", default=None,
                    help="Optional vLLM moe_backend setting (e.g. triton).")
    ap.add_argument("--language-model-only", action="store_true",
                    help="Pass language_model_only=True to vLLM.")
    ap.add_argument("--no-trust-remote-code", action="store_true",
                    help="Pass trust_remote_code=False to vLLM instead of True.")
    ap.add_argument("--tokenizer", default=None,
                    help="Optional explicit local compatibility tokenizer directory.")
    ap.add_argument("--compilation-config", default=None,
                    help="Exact JSON object supplied to the graph arm's vLLM engine.")
    ap.add_argument("--graph-receipt", default=None,
                    help="Existing equality receipt to retain with graph smoke observations. "
                         "A later smoke does not create original equality-producer linkage.")
    ap.add_argument("--target-profile", default=None,
                    choices=serving_profile_names(),
                    help="Serving profile whose runtime package pins should "
                         "be used for validation preflight. Defaults to the "
                         "exported model profile's configured serving "
                         "profile, then vllm_packed_moe.")
    ap.add_argument("--flashinfer-version", default=None,
                    help="Override the serving profile's flashinfer package "
                         "version before loading vLLM.")
    ap.add_argument("--no-flashinfer-upgrade", action="store_true",
                    help="Skip the flashinfer pre-flight upgrade.")
    ap.add_argument("--speculative-config", default=None,
                    help="JSON string for vLLM SpeculativeConfig. Use this "
                         "to exercise MTP heads, e.g. "
                         "'{\"method\": \"qwen3_5_mtp\", \"num_speculative_tokens\": 3, "
                         "\"model\": \"<same model dir>\"}'.")
    ap.add_argument("--no-enforce-eager", action="store_true",
                    help="Allow vLLM compile/CUDA-graph execution instead of "
                         "forcing eager mode. Use after the eager smoke passes.")
    ap.add_argument("--both-arms", action="store_true",
                    help="Run the eager arm AND the graph arm in one "
                         "invocation and fill both shipcard slots. The "
                         "two-arm rule used to live only in this help text; "
                         "this is it in code.")
    ap.add_argument("--route-sweep-out", default=None,
                    help="Write the EAGER arm's served-route sweep here "
                         "(prismaquant.compressed_route_sweep/1). Principle "
                         "14's serve-side leg on this lane: the resolved "
                         "quantization method, scheme and kernel per module, "
                         "read off the live engine through vLLM's own "
                         "LLM.apply_model, plus a forward-hook dispatch "
                         "count. Close the card's route.sweep slot from it "
                         "with `python -m prismaquant.shipcard_cli "
                         "fill-route-sweep`.")
    ap.add_argument("--shipcard", default=None,
                    help="Path to the artifact's shipcard.json; the arm's "
                         "verdict is appended to native_export.<arm> "
                         "(see python -m prismaquant.shipcard_cli).")
    split = ap.add_mutually_exclusive_group()
    split.add_argument("--verdict-out", type=Path,
                       help="Run one arm in this process group, write its verdict here and print its pin. With --shipcard, "
                            "first clear both native slots, because only the join fills them again. "
                            "The other arm can run at the same time on another device.")
    split.add_argument("--join-verdicts", nargs=2, metavar=("EAGER[@SHA256]", "GRAPH[@SHA256]"),
                       help="Load no engine. Check both verdict files, then fill both slots of --shipcard in one write. "
                            "A pin authenticates a file against the output of its arm. A given request option must agree with the arms.")
    args = ap.parse_args()
    if args.join_verdicts:
        # A second parse over marked values shows which options the command line gives.
        unset = object()
        marked = ap.parse_args(namespace=argparse.Namespace(**{name: unset for name in vars(args)}))
        given = {name: value for name, value in vars(marked).items()
                 if value is not unset and name not in ("model", "shipcard", "join_verdicts")}
        if not args.shipcard or not given.keys() <= set(_ARM_REQUEST):
            ap.error("--join-verdicts needs --shipcard, and takes only the request options of the arms")
        try:
            verdicts = join_arm_verdicts(args.join_verdicts, Path(args.model), args.shipcard, given)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[validate] REFUSED: {exc}", file=sys.stderr)
            return 1
        for verdict in verdicts:
            print(f"[validate] {'PASS' if verdict['passed'] else 'FAIL'} {verdict['detail']}", flush=True)
        return 0 if all(verdict["passed"] for verdict in verdicts) else 1
    if args.verdict_out and args.both_arms:
        ap.error("--verdict-out runs one arm")
    if args.max_num_seqs < 1 or args.tensor_parallel_size < 1:
        ap.error("--max-num-seqs and --tensor-parallel-size must be positive")
    if args.both_arms or args.no_enforce_eager:
        if not args.graph_receipt or args.compilation_config is None:
            ap.error("the graph arm requires --graph-receipt and --compilation-config")
        try:
            from .digests import canonical_json

            compilation = canonical_json(json.loads(args.compilation_config),
                                         where="--compilation-config")
            if not isinstance(compilation, dict):
                raise ValueError("expected a JSON object")
        except (TypeError, ValueError) as exc:
            ap.error(f"invalid --compilation-config: {exc}")

    arms = [True, False] if args.both_arms else [not args.no_enforce_eager]
    from .shipcard import fill_slot, open_verified_load_view

    model_dir = Path(args.model)
    try:
        if args.shipcard and not args.verdict_out:
            for enforce_eager in arms:
                fill_slot(args.shipcard, "native_export.eager" if enforce_eager else "native_export.graph", None)
        with open_verified_load_view(model_dir, require_weight_manifest=not all(arms)) as view:
            if args.shipcard and args.verdict_out:
                _update_own_card(model_dir, args.shipcard, view.snapshot, lambda identity: {f"native_export.{arm}": None for arm in _ARMS})
            spec, verdicts = _validate_view(args, model_dir, arms, view)
        if args.verdict_out:
            print(f"[validate] verdict {write_arm_verdict(args.verdict_out, args, spec, verdicts[0])}", flush=True)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[validate] REFUSED: {exc}", file=sys.stderr)
        return 1

    for verdict in verdicts:
        if not args.verdict_out and not _record_arm(args, model_dir, spec, verdict):
            verdict["passed"] = False
        print(f"[validate] {'PASS' if verdict['passed'] else 'FAIL'} {verdict['detail']}", flush=True)
    return 0 if all(verdict["passed"] for verdict in verdicts) else 1


def _validate_view(args, model_dir, arms, view):
    require_native_lane_artifact(view.path)
    target_profile = _resolve_validation_target_profile(view.path, args.target_profile)
    print(f"[validate] target profile: {target_profile}", flush=True)

    if not args.no_flashinfer_upgrade:
        version, package_names, env = _flashinfer_runtime_package(target_profile)
        if args.flashinfer_version:
            version = args.flashinfer_version
        maybe_upgrade_flashinfer(version, package_names=package_names, env=env)

    summarize_quantization_config(view.path / "config.json")

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    spec = None
    if args.speculative_config:
        spec = json.loads(args.speculative_config)
        print(f"[validate] speculative config: {spec}", flush=True)

    return spec, [_run_arm(args, model_dir, spec, enforce_eager=enforce_eager, view=view)
                  for enforce_eager in arms]


if __name__ == "__main__":
    sys.exit(main())
