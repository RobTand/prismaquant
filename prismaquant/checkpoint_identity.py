"""Checkpoint identity and environment checks shared by engine loads."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import PurePosixPath

from .digests import is_sha256hex


CHECKPOINT_IDENTITY_FIELDS = (
    "model_sha", "weight_content_sha256", "tessera_serving_manifest_sha256",
)
FORBIDDEN_LOAD_ENV_VARS = (
    "VLLM_MODEL_REDIRECT_PATH", "VLLM_USE_MODELSCOPE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_LORA_RESOLVER_CACHE_DIR", "VLLM_LORA_RESOLVER_HF_REPO_LIST", "VLLM_TEST_FORCE_LOAD_FORMAT",
)


def check_load_environment(environment):
    for name in FORBIDDEN_LOAD_ENV_VARS:
        if environment.get(name):
            raise ValueError(f"checkpoint load override is forbidden: {name}")


def check_checkpoint_load_config(snapshot):
    files = snapshot["load_signatures"]
    for rel in files:
        name = PurePosixPath(rel)
        if name.match("config.*.json") or name.match("adapter_config*.json"):
            raise ValueError(f"checkpoint load override is forbidden: {rel}")

    def external_class(value):
        if isinstance(value, (list, dict)):
            return any(external_class(item) for item in (value.values() if isinstance(value, dict) else value))
        return isinstance(value, str) and "--" in value

    def check(value):
        if isinstance(value, list):
            for item in value:
                check(item)
        if isinstance(value, dict):
            for key, item in value.items():
                if (key == "configuration_files"
                        or key in {"base_model_name_or_path", "hf_config_path", "model_weights",
                            "speculative_config", "speculators_config"} and item is not None
                        or key == "auto_map" and external_class(item)):
                    raise ValueError(f"checkpoint load override is forbidden: {key}")
                if key in {"tokenizer_file", "vocab_file"} and item is not None:
                    if (not isinstance(item, str) or not item
                            or PurePosixPath(item).is_absolute() or ".." in PurePosixPath(item).parts
                            or PurePosixPath(item).as_posix() not in files):
                        raise ValueError(f"checkpoint load override is forbidden: {key}")
                check(item)

    if snapshot["config_bytes"] is not None:
        check(json.loads(snapshot["config_bytes"]))
    for name in ("tokenizer_config.json", "generation_config.json",
                 "processor_config.json", "preprocessor_config.json"):
        if name in files:
            check(json.loads(snapshot["read_artifact_file"](name, max_bytes=16 * 1024 * 1024)))


def parse_checkpoint_identity(identity: object) -> dict[str, str]:
    """Require the model and weight digests, with a manifest digest when present."""
    if not isinstance(identity, Mapping):
        raise ValueError("missing checkpoint_identity")
    for name in CHECKPOINT_IDENTITY_FIELDS:
        if (name != "tessera_serving_manifest_sha256" or name in identity) and not is_sha256hex(identity.get(name)):
            raise ValueError(f"checkpoint_identity.{name} must be a lowercase SHA-256")
    if set(identity).difference(CHECKPOINT_IDENTITY_FIELDS):
        raise ValueError("unexpected checkpoint_identity fields")
    return dict(identity)


def snapshot_content_digests(snapshot: Mapping) -> dict[str, str]:
    manifest = snapshot.get("manifest_summary")
    fields = {
        "weight_content_sha256": snapshot.get("weight_content_sha256"),
        "tessera_serving_manifest_sha256": snapshot.get("manifest_sha256") or (
            manifest.get("manifest_sha256") if isinstance(manifest, Mapping) else None
        ),
    }
    return {name: value for name, value in fields.items() if value is not None}


def checkpoint_identity_from_snapshot(snapshot: Mapping) -> dict[str, str]:
    return parse_checkpoint_identity({"model_sha": snapshot.get("model_sha"), **snapshot_content_digests(snapshot)})
