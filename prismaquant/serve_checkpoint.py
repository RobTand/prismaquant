"""Start stock vLLM with the identity of the checkpoint it loads."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from .checkpoint_identity import checkpoint_identity_from_snapshot
from .shipcard import load_shipcard, open_checkpoint_snapshot

CHECKPOINT_LOAD_ENV = "PQ_CHECKPOINT_LOAD"


def checkpoint_load_binding(snapshot):
    return {
        "checkpoint_identity": checkpoint_identity_from_snapshot(snapshot),
        "stat_sha256": snapshot["load_stat_sha256"](),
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
    env = server_environment_snapshot(pids, names=(CHECKPOINT_LOAD_ENV,))
    raw = (env["values"] or {}).get(CHECKPOINT_LOAD_ENV)
    if not env["consistent"] or raw is None:
        raise ValueError("serve has no engine-load checkpoint binding; use python -m prismaquant.serve_checkpoint")
    binding = json.loads(raw)
    if binding != checkpoint_load_binding(checkpoint_snapshot):
        raise ValueError("live engine-load checkpoint identity or file stats differ from the artifact")
    identity = binding["checkpoint_identity"]
    if "checkpoint_identity" in manifest and manifest["checkpoint_identity"] != identity:
        raise ValueError("serve manifest checkpoint identity differs from the live engine-load binding")
    live = query_models_endpoint_binding(base_url, expected_served_model=model_name)
    live_identity = models_endpoint_binding_identity(live)
    if Path(live_identity["model"]["root"]).resolve() != Path(model_dir).resolve():
        raise ValueError("live /v1/models root differs from the checkpoint directory")
    if live_identity != models_endpoint_binding_identity(manifest.get("models_endpoint_binding")):
        raise ValueError("live /v1/models binding differs from the serve manifest")
    return identity


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "validate":
        from .validate_quantized_model import main as validate

        return validate(argv[1:], verify_checkpoint=verify_live_checkpoint_load)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("vllm_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    load_overrides = {"--model", "--config", "--hf-config-path", "--hf-overrides", "--load-format"}
    for arg in args.vllm_args:
        flag = arg.partition("=")[0]
        option = flag.partition(".")[0].replace("_", "-")
        if option.startswith("--") and len(option) > 2 and any(
            override.startswith(option) for override in load_overrides
        ):
            parser.error(f"checkpoint load override is forbidden: {flag}")
    model = args.model.resolve(strict=True)
    card_path = model / "shipcard.json"
    card = load_shipcard(card_path) if card_path.is_file() else None
    with open_checkpoint_snapshot(model, card=card) as snapshot:
        binding = checkpoint_load_binding(snapshot)
    os.execvpe("vllm", ["vllm", "serve", str(model), *args.vllm_args],
               {**os.environ, CHECKPOINT_LOAD_ENV: json.dumps(binding)})


if __name__ == "__main__":
    raise SystemExit(main())
