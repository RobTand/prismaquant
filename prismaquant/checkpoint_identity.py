"""Checkpoint identity and environment checks shared by engine loads."""
from __future__ import annotations

import json
import re
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .contract_checks import checkpoint_index_json
from .digests import file_sha256hex, is_sha256hex
from .file_identity import file_stat_signature


CHECKPOINT_IDENTITY_FIELDS = (
    "model_sha", "weight_content_sha256", "serving_manifest_sha256",
)
FORBIDDEN_LOAD_ENV_VARS = (
    "VLLM_MODEL_REDIRECT_PATH", "VLLM_USE_MODELSCOPE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_LORA_RESOLVER_CACHE_DIR", "VLLM_LORA_RESOLVER_HF_REPO_LIST", "VLLM_TEST_FORCE_LOAD_FORMAT",
)


CHECKPOINT_LOAD_ENV = "PQ_CHECKPOINT_LOAD"
#: A serve manifest's ``checkpoint_identity_source`` when its identity was read from the
#: live engine-load binding (``serve_fingerprint write --source-checkpoint``), not hashed from disk.
ENGINE_LOAD_BINDING = "engine_load_binding"
LOCAL_EXECUTOR_FLAG = "--distributed-executor-backend"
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


def check_serve_flags(args):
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
            if flag == LOCAL_EXECUTOR_FLAG and value not in {"mp", "uni"}:
                raise ValueError(f"{flag} requires a local backend (mp or uni)")
        elif equals:
            raise ValueError(f"serve option {flag} takes no value")
    return seen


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
        if (name != "serving_manifest_sha256" or name in identity) and not is_sha256hex(identity.get(name)):
            raise ValueError(f"checkpoint_identity.{name} must be a lowercase SHA-256")
    if set(identity).difference(CHECKPOINT_IDENTITY_FIELDS):
        raise ValueError("unexpected checkpoint_identity fields")
    return dict(identity)


def snapshot_content_digests(snapshot: Mapping) -> dict[str, str]:
    manifest = snapshot.get("manifest_summary")
    fields = {
        "weight_content_sha256": snapshot.get("weight_content_sha256"),
        "serving_manifest_sha256": snapshot.get("manifest_sha256") or (
            manifest.get("manifest_sha256") if isinstance(manifest, Mapping) else None
        ),
    }
    return {name: value for name, value in fields.items() if value is not None}


def checkpoint_identity_from_snapshot(snapshot: Mapping) -> dict[str, str]:
    return parse_checkpoint_identity({"model_sha": snapshot.get("model_sha"), **snapshot_content_digests(snapshot)})


class SourceSnapshot:
    """Keep source file identities stable from hashing through consumption."""

    def __init__(self, source: Path, fingerprint):
        self._source = Path(source)
        self._fingerprint = fingerprint
        self._directory = self._directory_identity()
        self._files = {}

    def _directory_identity(self):
        device, inode, _, mtime, ctime = file_stat_signature(self._source.stat())
        return device, inode, mtime, ctime

    def watch(self, path: Path) -> None:
        if path not in self._files:
            self._files[path] = self._fingerprint(path)

    def require_unchanged(self) -> None:
        path = self._source
        try:
            if self._directory_identity() != self._directory:
                raise ValueError(f"source changed during export: {path}")
            for path, expected in self._files.items():
                if self._fingerprint(path) != expected:
                    raise ValueError(f"source changed during export: {path}")
        except OSError as exc:
            raise ValueError(f"source changed during export: {path}") from exc


def _ci_stat(path):
    return file_stat_signature(path.stat())


def source_inventory(source: Path, *, snapshot: SourceSnapshot | None = None) -> dict:
    """Check the index against every named shard, or read all unindexed shards."""
    from .streamed_identity_cache import indexed_checkpoint_tensors
    from .streamed_model_identity import checkpoint_shard_headers

    source = Path(source)
    view = snapshot or SourceSnapshot(source, _ci_stat)
    index = source / "model.safetensors.index.json"
    declared = {}
    unindexed = []
    if index.exists():
        view.watch(index)
        # Check repeated JSON keys before the grouping reader projects the index.
        declared = checkpoint_index_json(index.read_bytes())["weight_map"]
        names = set()
        for name in declared.values():
            if not isinstance(name, str):
                raise ValueError(f"shard must be a local filename: {name!r}")
            names.add(name)
        for name in sorted(names):
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError(f"shard must be a local filename: {name!r}")
            view.watch(source / name)
        if not declared:
            raise ValueError("source has no safetensors tensors")
        groups = indexed_checkpoint_tensors(source)
        if declared != {key: path.name for path, names in groups.items() for key in names}:
            raise ValueError("source index changed during inventory")
    else:
        unindexed = sorted(path.name for path in source.glob("*.safetensors"))
        for name in unindexed:
            view.watch(source / name)
    headers = checkpoint_shard_headers(source, declared, unindexed=unindexed)
    tensors = {}
    for name in sorted(headers):
        for tensor in sorted(headers[name].keys() - {"__metadata__"}):
            if tensor in tensors:
                raise ValueError(f"source tensor appears twice: {tensor}")
            tensors[tensor] = name
    if not tensors:
        raise ValueError("source has no safetensors tensors")
    view.require_unchanged()
    return tensors


def source_identity(source: Path, *, workers=None, digest_cache=None,
                    snapshot: SourceSnapshot | None = None, verify_digests: bool = True) -> dict:
    """Bind all metadata by content. Only shard payloads can use cached proofs."""
    from .streamed_model_identity import _hash_source_shards

    source = Path(source)
    view = snapshot or SourceSnapshot(source, _ci_stat)
    tensors = source_inventory(source, snapshot=view)
    config = source / "config.json"
    view.watch(config)
    auxiliary = sorted(path for path in source.iterdir()
                       if path.name.endswith((".json", ".txt", ".jinja", ".model")))
    for path in auxiliary:
        view.watch(path)
    metadata = {path.name: file_sha256hex(path) for path in auxiliary}
    paths = [source / name for name in sorted(set(tensors.values()))]
    result = {"config_sha256": metadata[config.name], "auxiliary_sha256": metadata}
    if verify_digests:
        hash_file = digest_cache.sha256 if digest_cache is not None else file_sha256hex

        def hash_shard(path, before):
            digest = hash_file(path)
            if _ci_stat(path) != before:
                raise ValueError(f"source shard changed while hashing: {path}")
            return digest

        hashes = _hash_source_shards([(path, _ci_stat(path)) for path in paths],
                                     workers=workers, hash_one=hash_shard)
        result["files"] = dict(zip((p.name for p in paths), hashes, strict=True))
    else:
        sizes = {}
        for path in paths:
            status = path.stat()
            if not stat.S_ISREG(status.st_mode):
                raise ValueError(f"{path}: not a regular file")
            sizes[path.name] = status.st_size
        result.update(files=sizes, file_digest="st_size")
    view.require_unchanged()
    return dict(result, tensors=tensors)
