"""Start stock vLLM with the identity of the checkpoint it loads."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from .checkpoint_identity import (
    CHECKPOINT_LOAD_ENV, FORBIDDEN_LOAD_ENV_VARS, LOCAL_EXECUTOR_FLAG,
    check_load_environment, check_serve_flags, checkpoint_identity_from_snapshot,
)
from .shipcard import open_verified_load_view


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
        from tools.serve_fingerprint import verify_live_checkpoint_load

        from .validate_quantized_model import main as validate

        return validate(argv[1:], verify_checkpoint=verify_live_checkpoint_load)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("vllm_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    env = dict(os.environ)
    try:
        if LOCAL_EXECUTOR_FLAG not in check_serve_flags(args.vllm_args):
            args.vllm_args.extend([LOCAL_EXECUTOR_FLAG, "mp"])
        check_load_environment(env)
        for name in FORBIDDEN_LOAD_ENV_VARS:
            env.pop(name, None)
        return _serve(args.model, args.vllm_args, env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
