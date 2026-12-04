"""Start stock vLLM with the identity of the checkpoint it loads."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from .checkpoint_identity import checkpoint_identity_from_snapshot
from .shipcard import load_view_stat_sha256, open_verified_load_view

CHECKPOINT_LOAD_ENV = "PQ_CHECKPOINT_LOAD"
FORBIDDEN_LOAD_ENV_VARS = (
    "VLLM_MODEL_REDIRECT_PATH", "VLLM_USE_MODELSCOPE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_LORA_RESOLVER_CACHE_DIR", "VLLM_LORA_RESOLVER_HF_REPO_LIST", "VLLM_TEST_FORCE_LOAD_FORMAT",
)
FORBIDDEN_LOAD_FLAGS = (
    "--model", "--config", "--config-format", "--hf-config-path", "--hf-overrides",
    "--load-format", "--revision", "--code-revision", "--tokenizer", "--tokenizer-revision",
    "--tokenizer-mode", "--download-dir", "--model-loader-extra-config", "--lora-modules",
    "--enable-lora", "--qlora-adapter-name-or-path", "--override-neuron-config",
    "--model-weights", "--generation-config", "--weight-transfer-config",
    "--speculative-config", "--spec-model", "--spec-method", "--spec-tokens", "-sc",
)


def check_load_environment(environment):
    for name in FORBIDDEN_LOAD_ENV_VARS:
        if environment.get(name):
            raise ValueError(f"checkpoint load override is forbidden: {name}")


def checkpoint_load_binding(view):
    snapshot = view.snapshot
    return {
        "checkpoint_identity": checkpoint_identity_from_snapshot(snapshot),
        "stat_sha256": snapshot["load_stat_sha256"](),
        "load_view_root": str(view.path),
        "load_view_dir_identity": snapshot["root_identity"],
        "source_stat_sha256": view.source_stat_sha256,
        "load_content_sha256": snapshot["load_content_sha256"],
    }


def verify_live_checkpoint_load(manifest, *, base_url, model_name, model_dir, checkpoint_snapshot):
    """Read the pre-load binding from the processes that serve this endpoint."""
    from tools.serve_fingerprint import (
        MANIFEST_SCHEMA, models_endpoint_binding_identity, query_models_endpoint_binding,
        server_environment_snapshot, verify_live_listener_session,
    )

    if not isinstance(manifest, Mapping) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("invalid serve manifest")
    if manifest.get("served_model_name") != model_name:
        raise ValueError("serve manifest names a different served model")
    session_error = verify_live_listener_session(manifest, base_url=base_url)
    if session_error is not None:
        raise ValueError(session_error)
    pids = [row["pid"] for row in manifest["processes"]]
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
    view_identity = binding.get("load_view_dir_identity")
    view_stats = load_view_stat_sha256(view_root, view_identity)
    if view_stats != binding.get("stat_sha256"):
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
            env[CHECKPOINT_LOAD_ENV] = json.dumps(checkpoint_load_binding(view))
            starting = True
            process = subprocess.Popen(
                ["vllm", "serve", str(view.path), *vllm_args], env=env, start_new_session=True,
            )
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
    for arg in args.vllm_args:
        flag = arg.partition("=")[0]
        option = flag.partition(".")[0].removesuffix("+").replace("_", "-")
        if option in FORBIDDEN_LOAD_FLAGS or (
            option.startswith("--") and len(option) > 2
            and any(override.startswith(option) for override in FORBIDDEN_LOAD_FLAGS)
        ):
            parser.error(f"checkpoint load override is forbidden: {flag}")
    env = dict(os.environ)
    try:
        check_load_environment(env)
        for name in FORBIDDEN_LOAD_ENV_VARS:
            env.pop(name, None)
        return _serve(args.model, args.vllm_args, env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
