"""Start stock vLLM with the identity of the checkpoint it loads."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from .checkpoint_identity import (
    FORBIDDEN_LOAD_ENV_VARS, check_load_environment, checkpoint_identity_from_snapshot,
)
from .shipcard import load_view_stat_sha256, open_checkpoint_snapshot, open_verified_load_view

CHECKPOINT_LOAD_ENV = "PQ_CHECKPOINT_LOAD"
_EXECUTOR_BACKEND = "--distributed-executor-backend"
_SERVE_VALUE_FLAGS = frozenset("""
    --served-model-name --host --port --max-model-len --max-num-seqs --max-num-batched-tokens
    --gpu-memory-utilization --swap-space --cpu-offload-gb --tensor-parallel-size -tp
    --pipeline-parallel-size -pp --data-parallel-size -dp --dtype --kv-cache-dtype
    --quantization -q --compilation-config --uvicorn-log-level --seed --distributed-executor-backend
    --attention-backend --block-size --api-key --max-logprobs --limit-mm-per-prompt
""".split())
ALLOWED_SERVE_FLAGS = _SERVE_VALUE_FLAGS | frozenset("""
    --enforce-eager --trust-remote-code --enable-expert-parallel --disable-log-requests
    --disable-log-stats --enable-prefix-caching --no-enable-prefix-caching
    --enable-chunked-prefill --no-enable-chunked-prefill --language-model-only
""".split())


def _check_serve_flags(args):
    tokens = iter(args)
    seen = set()
    for token in tokens:
        flag, equals, value = token.partition("=")
        if flag not in ALLOWED_SERVE_FLAGS or flag in seen:
            raise ValueError("serve options must use unique allowlisted flags and one value per flag")
        seen.add(flag)
        if flag in _SERVE_VALUE_FLAGS:
            value = value if equals else next(tokens, "")
            if (not value or value.startswith("@") or (not equals and value.startswith("-")
                                                       and re.fullmatch(r"-\d+(?:\.\d+)?", value) is None)):
                raise ValueError(f"invalid value for serve option {flag}")
            if flag == _EXECUTOR_BACKEND and value not in {"mp", "uni"}:
                raise ValueError(f"{flag} requires a local backend (mp or uni)")
        elif equals:
            raise ValueError(f"serve option {flag} takes no value")
    return seen


def checkpoint_load_binding(view, vllm_args):
    snapshot = view.snapshot
    view.check_unchanged()
    return {
        "checkpoint_identity": checkpoint_identity_from_snapshot(snapshot),
        "stat_sha256": view.stat_sha256,
        "load_view_root": str(view.path),
        "load_view_dir_identity": snapshot["root_identity"],
        "source_stat_sha256": view.source_stat_sha256,
        "load_content_sha256": snapshot["load_content_sha256"],
        "vllm_argv": ["vllm", "serve", str(view.path), *vllm_args],
    }


def verify_live_checkpoint_load(manifest, *, base_url, model_name, model_dir, checkpoint_snapshot):
    """Read the pre-load binding from the processes that serve this endpoint."""
    from tools.serve_fingerprint import (
        MANIFEST_SCHEMA, _read_cmdline, descendant_process_pids, listener_binding, live_listener_process_tree,
        models_endpoint_binding_identity, query_models_endpoint_binding, server_environment_snapshot,
        verify_live_listener_session, vllm_serve_argv,
    )

    if not isinstance(manifest, Mapping) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("invalid serve manifest")
    if manifest.get("served_model_name") != model_name:
        raise ValueError("serve manifest names a different served model")
    session_error = verify_live_listener_session(manifest, base_url=base_url, require_complete_listener_set=True)
    if session_error is not None:
        raise ValueError(session_error)
    listeners, owners, pids = live_listener_process_tree(manifest["listener_binding"])
    if pids != sorted(row["pid"] for row in manifest["processes"]):
        raise ValueError("live vLLM serving process set differs from the serve manifest")
    env = server_environment_snapshot(pids, names=(CHECKPOINT_LOAD_ENV, *FORBIDDEN_LOAD_ENV_VARS))
    for process in env["processes"]:
        check_load_environment(process["values"])
    raw = (env["values"] or {}).get(CHECKPOINT_LOAD_ENV)
    if not env["consistent"] or raw is None:
        raise ValueError("serve has no engine-load checkpoint binding; use python -m prismaquant.serve_checkpoint")
    binding = json.loads(raw)
    if not isinstance(binding, dict) or not isinstance(binding.get("load_view_root"), str):
        raise ValueError("serve has no verified load view")
    identity = checkpoint_identity_from_snapshot(checkpoint_snapshot)
    if (binding.get("checkpoint_identity") != identity
            or binding.get("load_content_sha256") != checkpoint_snapshot["load_content_sha256"]
            or binding.get("source_stat_sha256") != checkpoint_snapshot["load_stat_sha256"]()):
        raise ValueError("live engine-load checkpoint identity or file stats differ from the artifact")
    view_root = Path(binding["load_view_root"])
    argv = binding.get("vllm_argv")
    if (not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv)
            or argv[:3] != ["vllm", "serve", str(view_root)]):
        raise ValueError("engine-load binding has no verified vLLM serve argv")
    if _EXECUTOR_BACKEND not in _check_serve_flags(argv[3:]):
        raise ValueError("engine-load binding has no explicit local executor backend")
    commands = {pid: command for pid in pids if (command := vllm_serve_argv(_read_cmdline(pid))) is not None}
    if list(commands.values()) != [argv]:
        raise ValueError("live vLLM serve argv differs from the engine-load binding")
    api_pid = next(iter(commands))
    listener_binding(argv, listeners, base_url=base_url)
    if not owners <= {api_pid, *descendant_process_pids(api_pid)}:
        raise ValueError("live vLLM serve command differs from the listener process tree")
    view_identity = binding.get("load_view_dir_identity")
    view_stats = load_view_stat_sha256(view_root, view_identity)
    if view_stats != binding.get("stat_sha256"):
        raise ValueError("live load view file stats differ from the engine-load binding")
    with open_checkpoint_snapshot(view_root, verify_weight_content=True) as live_view:
        if (checkpoint_identity_from_snapshot(live_view) != identity
                or live_view["load_content_sha256"] != checkpoint_snapshot["load_content_sha256"]):
            raise ValueError("live load view content differs from the artifact")
        live_view["load_stat_sha256"]()
        if load_view_stat_sha256(view_root, view_identity) != view_stats:
            raise ValueError("live load view file stats differ from the engine-load binding")
    if "checkpoint_identity" in manifest and manifest["checkpoint_identity"] != identity:
        raise ValueError("serve manifest checkpoint identity differs from the live engine-load binding")
    live = query_models_endpoint_binding(base_url, expected_served_model=model_name)
    live_identity = models_endpoint_binding_identity(live)
    live_root = Path(live_identity["model"]["root"])
    if live_root != view_root:
        try:
            if load_view_stat_sha256(live_root, view_identity) != view_stats:
                raise ValueError("file stats differ")
        except (OSError, ValueError) as exc:
            raise ValueError(f"live /v1/models root differs from the verified load view: {exc}") from exc
    if live_identity != models_endpoint_binding_identity(manifest.get("models_endpoint_binding")):
        raise ValueError("live /v1/models binding differs from the serve manifest")
    return identity


def _serve(model, vllm_args, env):
    process = pending = None
    starting = False

    def forward(signum, _frame):
        nonlocal pending
        if process is not None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
        elif starting:
            pending = signum
        else:
            raise SystemExit(128 + signum)

    handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with open_verified_load_view(model) as view:
            binding = checkpoint_load_binding(view, vllm_args)
            env[CHECKPOINT_LOAD_ENV] = json.dumps(binding)
            starting = True
            process = subprocess.Popen(binding["vllm_argv"], env=env, start_new_session=True)
            starting = False
            with process:
                if pending is not None:
                    forward(pending, None)
                code = process.wait()
        return 128 - code if code < 0 else code
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "validate":
        from .validate_quantized_model import main as validate

        return validate(argv[1:], verify_checkpoint=verify_live_checkpoint_load)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("vllm_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    env = dict(os.environ)
    try:
        if _EXECUTOR_BACKEND not in _check_serve_flags(args.vllm_args):
            args.vllm_args.extend([_EXECUTOR_BACKEND, "mp"])
        check_load_environment(env)
        for name in FORBIDDEN_LOAD_ENV_VARS:
            env.pop(name, None)
        return _serve(args.model, args.vllm_args, env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
