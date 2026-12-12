"""Typed pipeline, artifact, resource, and gate contracts.

Three duties here are code, not prose: the settings identity and reuse
contract (``STAGE_SETTINGS_KEYS`` plus ``--check-stage-settings``, re-vet R5),
the frontier materialization guard (``check_frontier_materialization``), and
the shared metric comparison type (``MetricGateSpec``) that
``artifact_registry`` builds its comparisons on.  The stage and artifact
declarations describe the shell's execution order; ``run-pipeline.sh``
executes them, and this module is not an executor (re-vet R23: no python port).
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import math
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from prismaquant.digests import (
    DIRECT_ASCII_INDENT1_LAX, DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_LAX, DIRECT_UTF8_STRICT,
    bytes_sha256hex, file_digest_sha256hex, file_sha256hex)
from prismaquant.layer_config import (
    kl_measurement_scope, require_common_kl_input_binding, row_matches_kl_scope,
    verified_resolved_assignment_payload,
)
from prismaquant.source_read_plan import read_safetensors_header
from prismaquant.output_head import parse_allow_pinned


APPROVED_RESOURCE_OWNERS: dict[str, frozenset[str]] = {
    "rendered_weights": frozenset({"ProductionWeightCache"}),
    "perturbed_activations": frozenset({"PerturbedActivationCache"}),
    # layer_streaming.LayerCache is the real streaming-weight owner
    # (`class LayerCache` in layer_streaming.py; the cite carried a line
    # number that had already drifted). The former placeholder names
    # (StreamingActivationCache / StreamingModelPrefetch) were never
    # implemented anywhere in the tree and were deleted with re-vet R5/D10.
    "streaming_model_weights": frozenset({"LayerCache"}),
}


# ``validate_assignments_kl --assignment-materialization=hooks`` keeps the
# source model and every Pareto assignment's rendered weights in one process.
# That is fast on small dense checkpoints, but it is not a safe production
# plan once the checkpoint reaches the 35B class (and routed-MoE models hit the
# same limit earlier because their packed expert state is especially wide).
# Keep the threshold decimal, matching public model-size names.
FRONTIER_HOOKS_MAX_PARAMETERS = 35_000_000_000


def _model_config_for_frontier_policy(model_path: str | Path) -> Mapping[str, Any]:
    path = Path(model_path) / "config.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read model config {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"model config {path} is not a JSON object")
    return payload


def _config_declares_moe(value: object) -> bool:
    """Conservatively identify routed-expert model configuration.

    Model families do not share one expert-count spelling.  A positive or
    otherwise non-empty configuration field containing ``expert`` is enough
    to require the memory-fit path; false positives only choose the safer
    materializer, while a false negative can OOM-kill a production host.
    Architecture/model-type names containing ``moe`` are an independent
    signal for configs whose expert details live in a nested text config.
    """

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).lower()
            if key in {"architectures", "model_type"}:
                names = item if isinstance(item, list) else [item]
                if any("moe" in str(name).lower() for name in names):
                    return True
            if "expert" in key:
                if isinstance(item, bool):
                    if item:
                        return True
                elif isinstance(item, (int, float)):
                    if item > 0:
                        return True
                elif isinstance(item, str):
                    if item.strip() and item.strip().lower() not in {
                        "none",
                        "null",
                        "false",
                        "0",
                    }:
                        return True
                elif item:
                    return True
            if _config_declares_moe(item):
                return True
        return False
    if isinstance(value, list):
        return any(_config_declares_moe(item) for item in value)
    return False


def _safe_model_member(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"unsafe safetensors shard path {relative!r}")
    base = root.resolve(strict=True)
    path = (base / relative).resolve(strict=True)
    if path != base and base not in path.parents:
        raise ValueError(f"safetensors shard escapes model root: {relative!r}")
    if not path.is_file():
        raise ValueError(f"safetensors shard is not a file: {path}")
    return path


def _safetensors_shards(model_path: str | Path) -> tuple[Path, ...]:
    root = Path(model_path)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot read safetensors index {index_path}: {exc}"
            ) from exc
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise ValueError(f"safetensors index has no weight_map: {index_path}")
        names = sorted({str(name) for name in weight_map.values()})
        return tuple(_safe_model_member(root, name) for name in names)

    shards = tuple(sorted(root.glob("*.safetensors")))
    if not shards:
        raise ValueError(f"model has no safetensors shards: {root}")
    return tuple(_safe_model_member(root, shard.name) for shard in shards)


def _safetensors_parameter_count(model_path: str | Path) -> int:
    """Count checkpoint parameters from headers without opening tensor data."""

    total = 0
    for shard in _safetensors_shards(model_path):
        try:
            header, _base, _size = read_safetensors_header(str(shard))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"cannot inspect safetensors shard {shard}: {exc}") from exc
        if not isinstance(header, Mapping):
            raise ValueError(f"safetensors header is not an object: {shard}")
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(metadata, Mapping):
                raise ValueError(f"malformed tensor metadata for {name!r} in {shard}")
            shape = metadata.get("shape")
            if (
                not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
            ):
                raise ValueError(f"malformed tensor shape for {name!r} in {shard}")
            total += math.prod(shape)
    if total <= 0:
        raise ValueError("safetensors headers contain no positive-size parameters")
    return total


def frontier_materialization_policy(model_path: str | Path) -> dict[str, Any]:
    """Return the fail-closed hooks/inplace policy for one source checkpoint."""

    config = _model_config_for_frontier_policy(model_path)
    is_moe = _config_declares_moe(config)
    parameters = _safetensors_parameter_count(model_path)
    reasons: list[str] = []
    if is_moe:
        reasons.append("model config declares routed experts")
    if parameters >= FRONTIER_HOOKS_MAX_PARAMETERS:
        reasons.append(
            f"checkpoint has {parameters:,} parameters "
            f"(threshold {FRONTIER_HOOKS_MAX_PARAMETERS:,})"
        )
    return {
        "model_path": str(Path(model_path).resolve(strict=False)),
        "parameters": parameters,
        "is_moe": is_moe,
        "requires_inplace": bool(reasons),
        "reasons": reasons,
    }


def check_frontier_materialization(model_path: str | Path, mode: str) -> tuple[int, str]:
    """Validate one requested frontier materializer without touching weights."""

    normalized = str(mode).strip().lower()
    if normalized not in {"hooks", "inplace"}:
        return 2, "VALIDATED_FRONTIER_MATERIALIZATION must be hooks or inplace"
    if normalized == "inplace":
        return 0, "validated-frontier materialization=inplace (memory-fit path)"
    try:
        policy = frontier_materialization_policy(model_path)
    except (OSError, ValueError) as exc:
        return 2, (
            "cannot prove that hooks materialization is safe; use "
            f"VALIDATED_FRONTIER_MATERIALIZATION=inplace: {exc}"
        )
    if policy["requires_inplace"]:
        return 2, (
            "hooks materialization is refused for this production model; use "
            "VALIDATED_FRONTIER_MATERIALIZATION=inplace: "
            + "; ".join(str(reason) for reason in policy["reasons"])
        )
    return 0, (
        "validated-frontier materialization=hooks admitted for proven dense "
        f"checkpoint below 35B ({int(policy['parameters']):,} parameters)"
    )


# ---------------------------------------------------------------------------
# Settings-hash authority (re-vet R5 / debt D6).
#
# `run-pipeline.sh`'s `require_stage_settings` used to hand-pass `k=v` pairs at
# each call site, which meant every new stage arrived with its own opinion of
# what keys its artifact depends on — and ten stages arrived with none at all.
# The key SET now lives here, in one reviewable table, and the shell only
# supplies values.
#
# Declaring a key means "a change to this setting makes the stored artifact a
# DIFFERENT artifact". Over-keying is the named risk: hashing a setting an
# artifact does not depend on forces a spurious rebuild, and some of these
# artifacts are 90 GB. The rule used below: key an artifact on the inputs that
# change its BYTES, and key expensive artifacts conservatively.
#
# Each entry is (manifest_key, settings_source). They differ where a stage
# historically recorded a short manifest key (`NS`) for a specific setting
# (`AURA_COST_NSAMPLES`); keeping the historical manifest key
# means artifacts built before R5 stay valid instead of forcing a rebuild.
# ---------------------------------------------------------------------------

STAGE_SETTINGS_SCHEMA = "prismaquant.stage_settings/1"
STAGE_MANIFEST_SCHEMA = "prismaquant.stage_settings_manifest/2"

#: Reserved key inside a stage's entry in `<artifact>.settings.json`. Its
#: presence says the stage's artifact identity is UNKNOWN: the artifact predates
#: the stage's settings guard (or a manifest never recorded the stage), so no
#: projection was ever verified against its bytes. The value is the admission
#: record, never a settings projection -- today's settings appear only under
#: ``observed_current_request`` and are explicitly not what produced the
#: artifact. The key is deliberately not shaped like a manifest key (no real
#: key begins with ``_``), so a reader that does not know about it compares it,
#: finds a diff, and refuses rather than stamping today's settings over it.
UNVERIFIED_SETTINGS_KEY = "_unverified_settings"

# Render-affecting environment, shared by every artifact that stores rendered
# weights. Mirrors RENDER_ENV_SETTINGS in run-pipeline.sh.
_RENDER_SETTINGS: tuple[str, ...] = (
    "ACTIVATION_ROWS_LIMIT", "PRODUCTION_CACHE_MAX_ACT_ROWS",
    "PRISMAQUANT_RENDER_GATE_MIN_GAIN", "RENDER_LEVERS_SHA256",
    "PRISMAQUANT_NVFP4_SCALE_RULE",
    "PRISMAQUANT_GPTQ_DAMP_SWEEP",
    "PRISMAQUANT_GPTQ_DAMP",
    "PRISMAQUANT_ACT_CLIP_QUANTILE",
    "PRODUCTION_CACHE_LEVERS",
    "PRODUCTION_CACHE_DISABLE_LEVERS",
    # Every render reads act/ through --activation-cache-dir: random act/ must not key-match keyed act/.
    "ACT_ROW_SELECTION",
)

# These CB_* / PRISMAQUANT_CB_* names are the retired codebook lane's producer
# choices (archived 2026-09-25, #1304). No live code reads them any more, but
# they stay in the stage settings hashes on purpose: removing a key changes the
# hash of every persisted WORK_DIR artifact and would force a full rebuild of
# caches whose bytes are unchanged. With the lane gone they only ever hash
# their shell defaults.
_CB_SERIALIZATION_SETTINGS: tuple[str, ...] = (
    "CB_SCALE_CODING",
    "CB_CODEBOOK_SOURCE",
    "CB_CODEBOOK_SOURCE_SCOPE",
    "CB_CODEBOOK_BUNDLE",
    "CB_ROUTED_MOE_BOOK_SELECTION_SHA256",
    "CB_SCALE_SWEEP",
    "CB_SCALE_SWEEP_SCOPE",
    # The strict FP8-only lane selects the existing no-activation payload
    # schema.  Reusing a cache produced under the historical NVFP4 activation
    # contract would make its stamped bytes disagree with export.
    "CB_ACTIVATION_SCOPE",
    # Probe marginals cover the full calibration corpus; activation-cache
    # rows are intentionally capped.  They are different render inputs even
    # when MODEL_PATH/DATASET/NSAMPLES/SEQLEN are identical.
    "CB_IMATRIX_SOURCE",
    "PRISMAQUANT_CB_LDLQ",
    "PRISMAQUANT_CB_MINCHAIN",
    "PRISMAQUANT_CB_MINCHAIN_ANCHORS",
    "PRISMAQUANT_CB_MINCHAIN_HOLDBACKS",
    "PRISMAQUANT_CB_MINCHAIN_AUDIT_SEED",
    "PRISMAQUANT_CB_MINCHAIN_BACKSTOP",
    "PRISMAQUANT_CB_MINCHAIN_AUDIT_MEDIAN",
    "PRISMAQUANT_CB_MINCHAIN_AUDIT_P95",
    "PRISMAQUANT_CB_ENCODE_TIER",
)

# Scoped Tessera exports carry explicit runtime input in the plan identity.
# These fields are absent from legacy unscoped manifests, preserving reuse of
# existing plans. The endpoint, not this projection, refuses incomplete input.
_TESSERA_SCOPE_SETTINGS: tuple[str, ...] = (
    "TESSERA_PLATFORM", "TESSERA_RUNTIME_IMAGE", "TESSERA_EXECUTION_MODE",
    "TESSERA_RESIDENCY", "TESSERA_TARGET_PROFILE",
)


def _key_pairs(*specs: str) -> tuple[tuple[str, str], ...]:
    """``"NS<-AURA_COST_NSAMPLES"`` -> ``("NS", "AURA_COST_NSAMPLES")``."""
    out: list[tuple[str, str]] = []
    for spec in specs:
        if "<-" in spec:
            manifest_key, source = spec.split("<-", 1)
            out.append((manifest_key.strip(), source.strip()))
        else:
            out.append((spec.strip(), spec.strip()))
    return tuple(out)


_AURA_COST_SETTINGS = _key_pairs(
        "MODEL_PATH", "DATASET", "FORMATS<-COST_FORMATS", "COST_MODE",
        "NPROBES<-AURA_COST_NPROBES",
        "NS<-AURA_COST_NSAMPLES",
        "SL<-AURA_COST_SEQLEN",
        "SEED<-AURA_COST_CALIB_SEED",
        "DTYPE<-AURA_COST_DTYPE",
        "AURA_COST_PROBE_MICROBATCH",
        "AURA_COST_STREAMING",
        "AURA_COST_CHECKPOINT_DIR",
        "OUTPUT_HEAD_FORMATS",
        *_RENDER_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    )


_CACHE_STAGES = {"production-cache-raw", "frontier-cache", "frontier-recache", "production-cache-recached"}
_CACHE_SETTINGS = (*_RENDER_SETTINGS, "EXPERT_GATE_DATASET", "EXPERT_GATE_DIGEST")
_RECACHE_SETTINGS = ("RAW_INDEX_SHA256", "ASSIGNMENT_DIGEST", "PRODUCTION_RECACHE_MICROBATCH")


STAGE_SETTINGS_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    # --- probe / cost ------------------------------------------------------
    # The Fisher trace is a function of (model, calibration corpus, window
    # count/length). NOT of FORMATS: the probe is format-blind.
    # ACT_ROW_SELECTION names the rule that picks the act/ rows the probe
    # writes and base-cost reads, so a WORK_DIR with random act/ refuses.
    "probe": _key_pairs(
        "ACTIVATION_ROWS_LIMIT",
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN", "ACT_ROW_SELECTION", "OUTPUT_HEAD_FORMATS",
    ),
    # Per-(Linear, format) baseline error. Adds FORMATS.
    "base-cost": _key_pairs(
        "ACTIVATION_ROWS_LIMIT",
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN", "ACT_ROW_SELECTION",
        "FORMATS<-COST_FORMATS", "OUTPUT_HEAD_FORMATS",
        *_CB_SERIALIZATION_SETTINGS,
    ),
    "aura-cost": _AURA_COST_SETTINGS,
    "aura-hybrid-cost": _AURA_COST_SETTINGS + _key_pairs(
        "EXPERT_NS<-AURA_EXPERT_NSAMPLES",
        "EXPERT_SL<-AURA_EXPERT_SEQLEN",
        "AURA_RAW_DIGEST",
    ),
    # --- CB lane -----------------------------------------------------------
    # The imatrix harvest reads the probe's activation cache; key it on what
    # produced that cache. Minutes to rebuild, so keying is generous.
    "cb-col-weights": _key_pairs(
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN", "ACTIVATION_ROWS_LIMIT",
        "CB_IMATRIX_SOURCE", "ACT_ROW_SELECTION",
    ),
    # --- production caches -------------------------------------------------
    "frontier-cache": _key_pairs(
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN",
        "FORMATS<-CACHE_FORMATS",
        "OUTPUT_HEAD_FORMATS", "ALLOW_PINNED",
        *_CACHE_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    ),
    "frontier-recache": _key_pairs(
        *_RECACHE_SETTINGS,
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN",
        "OUTPUT_HEAD_FORMATS", "ALLOW_PINNED",
        *_CACHE_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    ),
    "production-cache-recached": _key_pairs(
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN", "FORMATS", "TARGET_BITS",
        *_RECACHE_SETTINGS,
        "OUTPUT_HEAD_FORMATS", "ALLOW_PINNED",
        *_CACHE_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    ),
    "production-cache-raw": _key_pairs(
        "MODEL_PATH", "DATASET", "NSAMPLES", "SEQLEN",
        "FORMATS<-CACHE_FORMATS", "ASSIGNMENT_DIGEST",
        "RENDER_SCOPE<-PRODUCTION_CACHE_RENDER_SCOPE",
        "OUTPUT_HEAD_FORMATS", "ALLOW_PINNED",
        *_CACHE_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    ),
    # --- validated frontier ------------------------------------------------
    # Pareto labels can survive a changed allocation. Bind the request bytes.
    "frontier-kl-point": _key_pairs(
        "MODEL_PATH", "FORMATS", "FRONTIER_REQUEST_DIGEST", "ALLOW_PINNED",
        "DATASET<-VALIDATED_FRONTIER_DATASET",
        "NS<-VALIDATED_FRONTIER_NSAMPLES",
        "SL<-VALIDATED_FRONTIER_SEQLEN",
        "REPEATS<-VALIDATED_FRONTIER_CALIB_REPEATS",
        "SKIP_CALIB<-VALIDATED_FRONTIER_CALIB_SKIP_FIRST",
        "KL_SCOPE<-VALIDATED_FRONTIER_KL_SCOPE",
        *_CACHE_SETTINGS,
        *_CB_SERIALIZATION_SETTINGS,
    ),
    "assignment-kl": _key_pairs(
        "MODEL_PATH", "FORMATS", "ASSIGNMENT_DIGEST", "DRAW_DIGEST", "MEASUREMENT_DIGEST", "MEASUREMENT_CACHE_DIGEST",
        "OUTPUT_HEAD_FORMATS", "ALLOW_PINNED", "IGNORE", *_CACHE_SETTINGS, *_CB_SERIALIZATION_SETTINGS,
    ),
    # --- GGUF lane ---------------------------------------------------------
    # llama.cpp's converter reads only the checkpoint.
    "gguf-skeleton": _key_pairs("MODEL_PATH"),
    # --- Tessera lane ------------------------------------------------------
    # The plan is a projection of the allocation onto the exporter's per-tensor
    # vocabulary, so its identity includes the exact allocation content,
    # checkpoint, coverage decision and explicitly supplied serving scope.
    # The allocator can rewrite layer_config.json on every invocation; its
    # path is not an identity. What is NOT recoverable from that file is the coverage mode, and
    # it is the one setting that changes the artifact without changing the
    # allocation: `broadcast-by-role` extrapolates a single-layer allocation to
    # every depth, `as-allocated` does not. A skip-if-exists plan built under
    # the other mode is a different artifact.
    "tessera-plan": _key_pairs("MODEL_PATH", "COVER<-TESSERA_PLAN_COVER", "ASSIGNMENT_DIGEST",
                               "PLAN_ASSIGNMENT_DIGEST",
                               *_TESSERA_SCOPE_SETTINGS),
}


def held_out_calibration_skip(
    *, source: str, validation_source: str, validation_seqlen: int,
    draws: Iterable[tuple[int, int, int]], requested_skip: int | None,
    enforce: bool, tokenizer: Any = None, validation_samples: int = 32,
) -> int:
    """Extend the original selection prefix beyond every consumed source position."""
    draws = tuple(draws)
    if not draws or any(min(count, length) <= 0 for count, length, _seed in draws):
        raise ValueError("calibration draw sizes must be positive")
    if requested_skip is not None and requested_skip < 0:
        raise ValueError("held-out skip must be nonnegative")
    if not enforce or requested_skip == 0:
        return max(count for count, _length, _seed in draws) if requested_skip is None else requested_skip
    from prismaquant.calibration_data import load_calibration

    if not Path(source).is_file() or not Path(validation_source).is_file():
        raise ValueError("held-out source positions require a local calibration corpus")
    if (Path(source).resolve() != Path(validation_source).resolve()
            and file_sha256hex(source) != file_sha256hex(validation_source)):
        raise ValueError(
            "held-out corpora have no shared source-position domain. Use one local corpus, "
            "or set VALIDATED_FRONTIER_SKIP_CALIB=0 for an independent held-out corpus."
        )
    if tokenizer is None or validation_samples <= 0 or validation_seqlen <= 0:
        raise ValueError("held-out positions need a tokenizer and a positive selection draw")
    boundary = -1
    for count, length, seed in draws:
        documents = []
        load_calibration(tokenizer, source, count, length, calib_seed=seed,
                         source_documents=documents)
        boundary = max(boundary, max(document for row in documents for document in row))
    skip = requested_skip or 0
    while True:
        documents = []
        count = skip + validation_samples
        ids = load_calibration(tokenizer, validation_source, count, validation_seqlen,
                               calib_seed=42, source_documents=documents)
        if ids.shape[0] != count or len(documents) != count:
            raise ValueError(f"held-out corpus cannot supply {count} windows with source positions")
        consumed_prefix = max((index + 1 for index, row in enumerate(documents)
                               if min(row) <= boundary), default=0)
        if consumed_prefix <= skip:
            return skip
        skip = consumed_prefix


def _calibration_tokenizer(model: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=Path(model).exists())


def calibration_draw_digest(
    model: str, source: str, samples: int, seqlen: int, seed: int, *,
    repeats: int = 1, skip_first: int = 0,
) -> str:
    from prismaquant.calibration_data import (
        CalibrationRequest, load_validation_calibration, validation_calibration_provenance,
    )
    from prismaquant.perturbed_x_cache import calibration_data_hash

    tokenizer = _calibration_tokenizer(model)
    request = CalibrationRequest(source, samples, seqlen, repeats, seed, skip_first, "train", 997)
    with redirect_stdout(sys.stderr):
        draw = load_validation_calibration(tokenizer, request)
    return validation_calibration_provenance(
        [calibration_data_hash(ids) for ids in draw.selection_repeats])["calib_hash"]


def merge_frontier_measurements(parts):
    """Merge point receipts with one calibration draw and measurement scope."""
    merged = None
    for path in parts:
        receipt = json.loads(Path(path).read_bytes())
        scope = kl_measurement_scope(receipt)
        if (not receipt["results"] or not scope["kl_scope"]
                or not all(row_matches_kl_scope(row, scope) for row in receipt["results"])):
            raise ValueError(f"{path}: frontier row differs from its measurement scope")
        if merged is None:
            merged = receipt
        elif any(receipt.get(key) != merged.get(key)
                 for key in ("model", "calibration", "assignment_materialization", "kl_cuda_graphs")) \
                or scope != kl_measurement_scope(merged):
            raise ValueError(f"{path}: incompatible frontier measurement headers")
        else:
            merged["results"].extend(receipt["results"])
    if merged is None:
        raise ValueError("No frontier point receipts to merge")
    draw = merged.get("calibration", {}).get("calib_hash")
    require_common_kl_input_binding(
        (verified_resolved_assignment_payload(row).get("measurement_inputs") for row in merged["results"]),
        expected_draw=draw if isinstance(draw, str) else "",
        expected_scope=kl_measurement_scope(merged),
    )
    return merged


def _matches_kl_render_inputs(evidence, assignment, cache, cache_digest, source, observed):
    return (evidence.get("cache_sha256") == cache_digest
            and evidence.get("source_binding") == source
            and evidence.get("render_files") == cache.assignment_file_digests(assignment, observed))


def stale_frontier_measurements(parts, model, cache_path, cache_dir, draw_digest, kl_scope):
    """Find receipts whose rows cannot participate in the current frontier."""
    for _ in range(2):
        stale, stable = _scan_frontier_measurements(parts, model, cache_path, cache_dir, draw_digest, kl_scope)
        if stable:
            return stale
    return list(parts)


def _scan_frontier_measurements(parts, model, cache_path, cache_dir, draw_digest, kl_scope):
    from .footprint import assignment_serialization_sha256
    from .layer_config import verified_resolved_assignment_payload
    from .model_profiles import profile_from_config
    from .output_head import checkpoint_config
    from .streamed_model_identity import (
        build_source_model_binding, checkpoint_read_fence, read_production_cache_index,
        require_checkpoint_read_fence, require_render_files_unchanged, validate_source_model_binding,
    )

    stale = [path for path in parts if not Path(path).is_file()]
    existing = [path for path in parts if path not in stale]
    if not existing:
        return stale, True
    source_fence = checkpoint_read_fence(model)
    from .streamed_identity_cache import stat_fingerprint

    participants = {path: stat_fingerprint(path, path.stat())
                    for path in map(Path, [cache_path, *existing])}
    cache, cache_digest = read_production_cache_index(cache_path)
    source = validate_source_model_binding(cache.metadata.get("source_binding"))
    digest_cache = Path(cache_dir) / "source_identity_cache.json"
    if build_source_model_binding(
        model, dtype=source["effective_dtype"],
        digest_cache_path=digest_cache if digest_cache.is_file() else None,
    ) != source:
        raise ValueError("Frontier cache belongs to a different checkpoint")
    cache.bind_recipe_names(profile_from_config(checkpoint_config(model)))
    cache.relocate(cache_dir)
    observed = {}
    for path in existing:
        try:
            receipt = json.loads(Path(path).read_bytes())
            scope = kl_measurement_scope(receipt)
            if (scope["kl_scope"] != kl_scope or Path(receipt["model"]).resolve() != Path(model).resolve()
                    or receipt["calibration"]["calib_hash"] != draw_digest or not receipt["results"]):
                raise ValueError("Measurement header changed")
            for row in receipt["results"]:
                resolved = verified_resolved_assignment_payload(row)
                evidence = resolved["measurement_inputs"]
                effective = resolved.get("effective_assignment", resolved["assignment"])
                if (not row_matches_kl_scope(row, scope, evidence)
                        or evidence["draw_digest"] != draw_digest
                        or resolved["effective_assignment_sha256"] != assignment_serialization_sha256(effective)
                        or not _matches_kl_render_inputs(evidence, effective, cache, cache_digest, source, observed)):
                    raise ValueError("Measurement row inputs changed")
        except (AttributeError, OSError, KeyError, TypeError, ValueError, RuntimeError):
            stale.append(path)
    try:
        require_render_files_unchanged(observed)
        require_checkpoint_read_fence(source_fence)
        stable = all(stat_fingerprint(path, path.stat()) == before
                     for path, before in participants.items())
    except (OSError, ValueError):
        stable = False
    return stale, stable


def assignment_kl_measurement(
    record_path: str | Path, assignment_path: str | Path, document: Mapping[str, Any],
    *, draw_digest: str | None, cache_path: str | Path,
    cache_dir_override: str | Path | None = None, record: bool = False,
) -> tuple[float, float] | None:
    """Read a measurement bound to the current assignment, draw, and render cache."""
    path = Path(record_path)
    if not path.is_file():
        return None
    record_bytes = path.read_bytes()
    payload = json.loads(record_bytes)
    if not isinstance(payload, Mapping):
        return None
    calibration = payload.get("calibration", {})
    if not isinstance(calibration, Mapping):
        return None
    measured_draw = calibration.get("calib_hash")
    if calibration.get("kl_scope") != "full_sequence" or not measured_draw:
        return None
    if measured_draw != draw_digest:
        return None

    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.layer_config import (
        canonicalize_assignment, layer_config_entries, layer_config_metadata,
        verified_resolved_assignment_payload,
    )
    from prismaquant.model_profiles import profile_from_config
    from prismaquant.output_head import assignment_profile_pins, checkpoint_config
    from prismaquant.recipe_names import recipe_owner_name
    from prismaquant.streamed_model_identity import (
        build_source_model_binding, read_production_cache_index, validate_source_model_binding,
    )

    assignment_bytes = Path(assignment_path).read_bytes()
    assignment_payload = json.loads(assignment_bytes)
    entries = layer_config_entries(assignment_payload, where=str(assignment_path))
    results = payload.get("results", [])
    if not isinstance(results, list):
        return None
    projection, missing = _stage_request_projection("assignment-kl", document, overrides={
        "ASSIGNMENT_DIGEST": bytes_sha256hex(assignment_bytes),
        "DRAW_DIGEST": draw_digest,
        "MEASUREMENT_DIGEST": bytes_sha256hex(record_bytes),
        "MEASUREMENT_CACHE_DIGEST": "",
    })
    if missing:
        raise ValueError(f"assignment KL binding lacks settings: {missing}")
    measured_model = payload.get("model")
    model = Path(projection["MODEL_PATH"]).resolve()
    if not isinstance(measured_model, str) or Path(measured_model).resolve() != model:
        return None
    profile = profile_from_config(checkpoint_config(model))
    assignment_digest = assignment_serialization_sha256(canonicalize_assignment(entries, profile))
    explicit_ignore = parse_allow_pinned(projection["IGNORE"]) if "IGNORE" in projection else None
    pins = {recipe_owner_name(name, profile) for name in assignment_profile_pins(
        explicit_ignore, profile, layer_config_metadata(assignment_payload), allow_pinned=projection["ALLOW_PINNED"],
    )}
    manifest = Path(str(path) + ".settings.json")
    previous = _load_stage_manifest(manifest).get("stages", {}).get("assignment-kl") if manifest.is_file() else None
    try:
        scope = kl_measurement_scope(payload)
    except ValueError:
        return None
    if not all(row_matches_kl_scope(row, scope) for row in results):
        return None
    for row in results:
        try:
            resolved = verified_resolved_assignment_payload(row)
        except ValueError:
            continue
        evidence = resolved.get("measurement_inputs")
        if (not isinstance(evidence, Mapping) or evidence.get("draw_digest") != draw_digest
                or not row_matches_kl_scope(row, scope, evidence)):
            continue
        cache_sha256 = evidence.get("cache_sha256")
        if not isinstance(cache_sha256, str) or len(cache_sha256) != 64:
            continue
        projection["MEASUREMENT_CACHE_DIGEST"] = cache_sha256
        if previous != projection and (
            not record or previous and previous.get("MEASUREMENT_DIGEST") == projection["MEASUREMENT_DIGEST"]
        ):
            continue
        try:
            request = canonicalize_assignment(resolved["assignment"], profile)
            effective = canonicalize_assignment(resolved.get("effective_assignment", request), profile)
            request_digest = assignment_serialization_sha256(request)
            effective_digest = assignment_serialization_sha256(effective)
            if (request_digest != resolved.get("assignment_sha256")
                    or request_digest != row.get("assignment_sha256")
                    or effective_digest != resolved.get("effective_assignment_sha256")
                    or assignment_digest not in (request_digest, effective_digest)
                    or request.keys() != effective.keys()
                    or any(effective[name] not in ("BF16", fmt) for name, fmt in request.items())
                    or "profile_pins" not in resolved
                    or {recipe_owner_name(name, profile) for name in assignment_profile_pins(
                        None, profile, resolved)} != pins):
                continue
            cache, cache_digest = read_production_cache_index(
                cache_path, file_digest_sha256hex, expected_sha256=cache_sha256)
            source = validate_source_model_binding(evidence.get("source_binding"))
            cache.require_source_binding(source, where="assignment KL binding")
            cache.bind_recipe_names(profile)
            if cache_dir_override is not None:
                cache.relocate(cache_dir_override)
            if not _matches_kl_render_inputs(evidence, effective, cache, cache_digest, source, {}):
                continue
            if build_source_model_binding(model, dtype=source["effective_dtype"]) != source:
                continue
        except (AttributeError, OSError, KeyError, TypeError, ValueError, RuntimeError):
            continue
        kl, stderr = row.get("kl_mean"), row.get("kl_stderr", 0.0)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in (kl, stderr)):
            continue
        if record and previous != projection:
            _record_stage_settings(manifest, "assignment-kl", projection)
        return float(kl), float(stderr)
    return None


def frontier_request_digest(base: str | Path, candidate: str | Path, corpus: str | Path,
                            draw_digest: str = "") -> str:
    """Bind recipe bytes, including policy, and the actual calibration draw."""
    return DIRECT_UTF8_STRICT.sha256([
        file_sha256hex(base), file_sha256hex(candidate), draw_digest,
        file_sha256hex(corpus) if Path(corpus).is_file() else str(corpus),
    ])


def parse_settings(pairs: Iterable[str]) -> dict[str, str]:
    """Parse ``K=V`` strings into a settings mapping (later wins)."""
    out: dict[str, str] = {}
    for raw in pairs:
        if not raw:
            continue
        if "=" not in raw:
            raise ValueError(f"setting {raw!r} is not K=V")
        key, value = raw.split("=", 1)
        out[key.strip()] = value
    return out


def stage_settings_projection(
    stage: str,
    settings: Mapping[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Project ``settings`` onto ``stage``'s declared key set.

    Returns ``(manifest_key -> value, unresolved_source_names)``.
    """
    try:
        keys = STAGE_SETTINGS_KEYS[stage]
    except KeyError:
        raise KeyError(
            f"unknown settings-hash stage {stage!r}; declare it in "
            "pipeline.STAGE_SETTINGS_KEYS (known: "
            f"{sorted(STAGE_SETTINGS_KEYS)})"
        ) from None
    if stage in {"aura-cost", "aura-hybrid-cost"}:
        streaming = settings.get("AURA_COST_STREAMING")
        if streaming in {"1", "true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON"}:
            settings = dict(settings, AURA_COST_STREAMING="1")
        elif streaming in {"0", "false", "False", "FALSE", "no", "No", "NO", "off", "Off", "OFF"}:
            settings = dict(settings, AURA_COST_STREAMING="0")
    projection: dict[str, str] = {}
    unresolved: list[str] = []
    for manifest_key, source in keys:
        if (stage in {"aura-cost", "aura-hybrid-cost"}
                and source == "AURA_COST_PROBE_MICROBATCH"
                and settings.get("AURA_COST_STREAMING") == "1"):
            continue
        if (stage == "tessera-plan"
                and (source in _TESSERA_SCOPE_SETTINGS or source == "PLAN_ASSIGNMENT_DIGEST")
                and not settings.get(source)):
            continue
        if source in {"ALLOW_PINNED", "IGNORE"} and source in settings:
            projection[manifest_key] = ",".join(sorted(set(parse_allow_pinned(settings[source]))))
        elif source == "IGNORE":
            continue
        elif source in settings:
            projection[manifest_key] = str(settings[source])
        else:
            unresolved.append(source)
    return projection, unresolved


def stage_settings_document(settings: Mapping[str, str]) -> dict[str, Any]:
    """Emit the per-artifact key sets, already projected onto ``settings``."""
    artifacts: dict[str, dict[str, str]] = {}
    unresolved: dict[str, list[str]] = {}
    for stage in STAGE_SETTINGS_KEYS:
        projection, missing = stage_settings_projection(stage, settings)
        artifacts[stage] = projection
        if missing:
            unresolved[stage] = missing
    return {
        "schema": STAGE_SETTINGS_SCHEMA,
        "artifacts": artifacts,
        "unresolved": unresolved,
    }


def _stage_request_projection(stage, document, *, overrides):
    """Decode a current request and resolve it through the shared key owner."""
    keys = STAGE_SETTINGS_KEYS.get(stage)
    if keys is None:
        raise ValueError(f"unknown settings-hash stage {stage!r}")
    if not isinstance(document, Mapping) or document.get("schema") != STAGE_SETTINGS_SCHEMA:
        raise ValueError(f"current settings request must use schema {STAGE_SETTINGS_SCHEMA}")
    artifacts, pending = document.get("artifacts"), document.get("unresolved")
    if not isinstance(artifacts, Mapping) or not isinstance(pending, Mapping):
        raise ValueError("current settings request needs artifacts and unresolved mappings")
    projection = artifacts.get(stage)
    if not isinstance(projection, Mapping):
        raise ValueError(f"current settings request has no {stage!r} projection mapping")
    source_for_key = dict(keys)
    if any(key not in source_for_key or not isinstance(value, str)
           for key, value in projection.items()):
        raise ValueError(f"current {stage!r} projection has unknown keys or non-string values")
    unresolved = pending.get(stage, [])
    if (not isinstance(unresolved, list)
            or any(not isinstance(name, str) or name not in source_for_key.values()
                   for name in unresolved)):
        raise ValueError(f"current {stage!r} unresolved settings must name declared sources")
    declared = dict(projection)
    if overrides:
        extra, _ = stage_settings_projection(stage, overrides)
        declared.update(extra)
    supplied = {source: declared[key] for key, source in keys if key in declared}
    declared, missing = stage_settings_projection(stage, supplied)
    unresolved = [name for name in unresolved if name not in (overrides or {})]
    return declared, [*unresolved, *missing]


def _load_stage_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: settings manifest is not a JSON object")
    if payload.get("schema") == STAGE_MANIFEST_SCHEMA:
        return payload
    # Pre-R5 manifests are a flat {manifest_key: value} dict written by one
    # anonymous stage. Keep them under "legacy" so upgrading the file never
    # drops the guard that was already there.
    return {
        "schema": STAGE_MANIFEST_SCHEMA,
        "stages": {},
        "legacy": {str(k): str(v) for k, v in payload.items()},
    }


def _unverified_reuse_record(entry: object) -> Mapping[str, Any] | None:
    """Return the admission record when ``entry`` is an unverified stage record."""
    if (
        isinstance(entry, Mapping)
        and set(entry) == {UNVERIFIED_SETTINGS_KEY}
        and isinstance(entry[UNVERIFIED_SETTINGS_KEY], Mapping)
    ):
        return entry[UNVERIFIED_SETTINGS_KEY]
    return None


def _record_unverified_reuse(
    artifact_path: Path,
    manifest_path: Path,
    stage: str,
    requested: Mapping[str, str],
    reason: str,
) -> str | None:
    """Record that ``stage`` reuses an artifact whose identity stays unknown.

    The requested projection is filed under ``observed_current_request`` -- it
    is this run's request, not the artifact's settings and not production
    proof. The stage's settings record is never written here, so an artifact
    that was reused unverified can never become indistinguishable from one
    whose projection was actually compared. A verified record already stored
    for the stage is left untouched. Returns an error string when the
    admission could not be persisted.

    ``tessera-plan`` never reaches this function by construction:
    ``check_stage_settings`` refuses an unrecorded plan outright, because a
    translated plan needs an allocation-content binding and an admission is
    not one.
    """
    try:
        if manifest_path.exists():
            payload = _load_stage_manifest(manifest_path)
        else:
            payload = {"schema": STAGE_MANIFEST_SCHEMA, "stages": {}}
        stages = dict(payload.get("stages") or {})
        existing = stages.get(stage)
        if existing is not None:
            # Either the admission is already on file (keep its first
            # observation) or a verified projection owns the stage. Never
            # overwrite either with a fresh request.
            return None
        stages[stage] = {
            UNVERIFIED_SETTINGS_KEY: {
                "settings_identity": "unknown",
                "attests_this_artifact": False,
                "artifact": str(artifact_path),
                "reason": reason,
                "observed_current_request": dict(requested),
                "first_observed_unix": int(time.time()),
            }
        }
        payload["stages"] = stages
        payload["schema"] = STAGE_MANIFEST_SCHEMA
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(DIRECT_ASCII_INDENT1_LAX.text(payload) + "\n")
    except OSError as exc:
        return f"{manifest_path}: {exc}"
    return None


def _cache_binding(path, declared, assignment_path, cache_dir, expected):
    from .layer_config import load_assignment
    from .model_profiles import profile_from_config
    from .output_head import checkpoint_config
    from .streamed_model_identity import read_production_cache_index

    if not assignment_path or not cache_dir:
        raise ValueError("cache settings require the assignment path and cache directory")
    cache, digest = read_production_cache_index(path, expected_sha256=expected)
    meta = cache.metadata or {}
    if (DIRECT_UTF8_STRICT.sha256(cache.levers) != declared["RENDER_LEVERS_SHA256"]
            or meta.get("max_act_rows") != int(declared["PRODUCTION_CACHE_MAX_ACT_ROWS"])):
        raise ValueError("production cache render options differ from the request")
    if "expert_gate" in meta:
        gate = meta["expert_gate"] or {}
        if gate.get("calib_hash", "") != declared["EXPERT_GATE_DIGEST"]:
            raise ValueError("production cache expert gate draw differs")
    # Lazy frontier fills extend this index. Each point binds the current bytes.
    if "ASSIGNMENT_DIGEST" not in declared:
        return {}
    if file_sha256hex(assignment_path) != declared["ASSIGNMENT_DIGEST"]:
        raise ValueError("cache assignment changed")
    assignment = load_assignment(assignment_path)
    cache.bind_recipe_names(profile_from_config(checkpoint_config(declared["MODEL_PATH"])))
    cache.relocate(cache_dir)
    _, missing = cache.assignment_keys(assignment, include_packed_experts=True)
    if missing:
        raise ValueError(f"cache has no render for {missing[0]}")
    renders = cache.assignment_file_digests(assignment, {})
    if "RAW_INDEX_SHA256" in declared:
        recache = meta.get("activation_recache", {})
        if (recache.get("raw_index_sha256") != declared["RAW_INDEX_SHA256"]
                or recache.get("render_levers_sha256") != declared["RENDER_LEVERS_SHA256"]
                or recache.get("microbatch_size") != int(declared["PRODUCTION_RECACHE_MICROBATCH"])
                or recache.get("assignment_sha256") != DIRECT_ASCII_LAX.sha256(assignment)
                or recache.get("render_files") != renders):
            raise ValueError("recache differs from the raw index, assignment or selected renders")
    return {"INDEX_SHA256": digest, "RENDER_FILES_SHA256": DIRECT_UTF8_STRICT.sha256(renders)}


def check_stage_settings(
    artifact: str | Path,
    stage: str,
    document: Mapping[str, Any],
    *,
    overrides: Mapping[str, str] | None = None,
    publish: bool = False, assignment_path=None, cache_dir=None, expected_index=None,
) -> tuple[int, list[str]]:
    """Guard one skip-if-exists artifact. Returns ``(exit_code, messages)``.

    * Production caches require publication after the index write.
    * Other absent artifacts record their projection and return 0.
    * artifact present with a matching recorded projection -> exit 0.
    * artifact present, projection differs -> exit 2, naming every diff.
    * artifact present, this stage has no recorded projection -> WARN and reuse
      with the artifact's identity left explicitly UNKNOWN. Legacy artifacts
      stay reusable (Rob, 2026-09-16: "I don't mind if old data gets reused"),
      but the manifest records the admission -- never today's settings as if
      they had produced the artifact -- and every later check reaches the same
      conclusion instead of upgrading the unknown to verified. Retiring the
      artifact is the operator's call: delete it (and its .settings.json).
      Tessera plans are the exception: an old plan cannot be bound to a new
      allocation by recording today's hash after translation already happened.
    """
    try:
        declared, unresolved = _stage_request_projection(stage, document, overrides=overrides)
    except ValueError as exc:
        return 2, [f"[pipeline] ERROR: {stage}: {exc}"]
    if unresolved:
        return 2, [
            f"[pipeline] ERROR: {stage}: settings-hash key(s) "
            f"{sorted(set(unresolved))} were declared in "
            "pipeline.STAGE_SETTINGS_KEYS but no value was supplied by "
            "run-pipeline.sh; the guard refuses to hash a partial key set.",
        ]

    artifact_path = Path(artifact)
    manifest_path = Path(f"{artifact_path}.settings.json")
    messages: list[str] = []

    if stage in _CACHE_STAGES:
        if not artifact_path.is_file():
            return (2, [f"{stage}: missing cache index"]) if publish else (0, [])
        try:
            declared.update(_cache_binding(artifact_path, declared, assignment_path, cache_dir, expected_index))
        except (OSError, ValueError, RuntimeError) as exc:
            return 2, [f"{stage}: {exc}"]
        if publish:
            _record_stage_settings(manifest_path, stage, declared)
            return 0, []

    if artifact_path.exists():
        stored = _load_stage_manifest(manifest_path) if manifest_path.exists() else None
        prev = (stored.get("stages") or {}).get(stage) if stored is not None else None
        if prev is None and stored is not None:
            legacy = stored.get("legacy")
            if isinstance(legacy, Mapping) and set(legacy) == set(declared):
                prev = dict(legacy)
        if (stage in _CACHE_STAGES or stage == "frontier-kl-point") and (
            prev is None or _unverified_reuse_record(prev) is not None
        ):
            return 2, [
                f"[pipeline] ERROR: {stage}: {artifact_path} has no recorded "
                "measurement input binding; rebuild this point before reuse."
            ]
        if stage == "tessera-plan":
            # Tessera's gate is an allocation-content BINDING, never an
            # admission. A plan has already been translated, so nothing
            # recorded after the fact can bind the old plan to a new
            # allocation. That refuses both an unrecorded stage and one that
            # carries an unverified-reuse marker -- the marker says the
            # artifact's identity is unknown, which is not a binding either.
            if prev is None:
                return 2, [
                    f"[pipeline] ERROR: {stage}: {artifact_path} has no recorded "
                    "allocation content binding"
                    + ("" if stored is None else " for this stage")
                    + "; refusing silent reuse. Rebuild the plan from the current "
                    "allocation.",
                ]
            if _unverified_reuse_record(prev) is not None:
                return 2, [
                    f"[pipeline] ERROR: {stage}: {artifact_path} carries only an "
                    "unverified-reuse admission, not an allocation content "
                    "binding; refusing silent reuse. Rebuild the plan from the "
                    "current allocation.",
                ]
        if prev is not None:
            admitted = _unverified_reuse_record(prev)
            if admitted is not None:
                messages.append(
                    f"[pipeline] WARNING: {stage}: {artifact_path} is still "
                    "UNVERIFIED (recorded unix "
                    f"{admitted.get('first_observed_unix')}): its artifact "
                    "predates this stage's settings guard and nothing has "
                    "compared it to the current settings; reuse continues with "
                    "its identity unknown"
                )
                if dict(admitted.get("observed_current_request") or {}) != declared:
                    messages.append(
                        f"[pipeline] WARNING: {stage}: the current settings "
                        "request differs from the one recorded when this "
                        "unverified reuse began; the artifact's identity is "
                        "unknown under either request and this is not a "
                        "verification"
                    )
                return 0, messages
        if prev is None:
            reason = (
                "has no settings manifest (predates the settings-hash guard)"
                if stored is None
                else "predates this stage's settings guard"
            )
            messages.append(
                f"[pipeline] WARNING: {stage}: {artifact_path} {reason}; "
                "reusing it UNVERIFIED -- recording that its settings identity "
                "is unknown instead of stamping today's settings onto it"
            )
            failure = _record_unverified_reuse(
                artifact_path, manifest_path, stage, declared, reason
            )
            if failure:
                messages.append(
                    f"[pipeline] WARNING: {stage}: could not record the "
                    f"unverified admission ({failure}); the reuse is unverified "
                    "and the next check reaches the same conclusion"
                )
            return 0, messages
        diffs = {
            key: (prev.get(key), declared.get(key))
            for key in sorted(set(prev) | set(declared))
            if prev.get(key) != declared.get(key)
        }
        if diffs:
            messages.append(
                f"[pipeline] ERROR: {stage}: {artifact_path} was built under "
                "DIFFERENT settings; refusing silent reuse:"
            )
            for key, (was, now) in diffs.items():
                messages.append(f"    {key}: artifact={was!r}  current={now!r}")
            messages.append(
                f"    -> delete {artifact_path} (and its .settings.json) to "
                "rebuild, or restore the original settings"
            )
            return 2, messages
        return 0, messages

    _record_stage_settings(manifest_path, stage, declared)
    return 0, messages


def _record_stage_settings(
    manifest_path: Path,
    stage: str,
    projection: Mapping[str, str],
) -> None:
    if manifest_path.exists():
        payload = _load_stage_manifest(manifest_path)
    else:
        payload = {"schema": STAGE_MANIFEST_SCHEMA, "stages": {}}
    stages = dict(payload.get("stages") or {})
    stages[stage] = dict(projection)
    payload["stages"] = stages
    payload["schema"] = STAGE_MANIFEST_SCHEMA
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=manifest_path.parent) as tmp:
        out = Path(tmp) / manifest_path.name
        out.write_text(DIRECT_ASCII_INDENT1_LAX.text(payload) + "\n")
        out.replace(manifest_path)


@dataclass(frozen=True)
class ArtifactSpec:
    """One typed artifact that can enter or leave a pipeline stage."""

    name: str
    kind: str
    version: str = "v1"
    description: str = ""
    resident: bool = False
    provided: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if not self.kind:
            raise ValueError(f"{self.name}: artifact kind must be non-empty")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactSpec":
        return cls(
            name=str(payload["name"]),
            kind=str(payload["kind"]),
            version=str(payload.get("version", "v1")),
            description=str(payload.get("description", "")),
            resident=bool(payload.get("resident", False)),
            provided=bool(payload.get("provided", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "resident": self.resident,
            "provided": self.provided,
        }


@dataclass(frozen=True)
class ResourceContract:
    """Cache/prefetch ownership required by a stage.

    ``resource`` is the data class being managed, for example
    ``rendered_weights``.  ``owner`` is the implementation that owns residency.
    Validation rejects unapproved owners for resources covered by PrismaQuant's
    one-cache rule.
    """

    resource: str
    owner: str
    residency: str = "none"
    required: bool = True
    gpu_bound: bool = True
    fail_fast: bool = True

    def __post_init__(self) -> None:
        if not self.resource:
            raise ValueError("resource contract requires a resource name")
        if not self.owner:
            raise ValueError(f"{self.resource}: resource owner must be non-empty")
        if self.residency not in {"none", "optional", "required"}:
            raise ValueError(
                f"{self.resource}: invalid residency {self.residency!r}"
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ResourceContract":
        return cls(
            resource=str(payload["resource"]),
            owner=str(payload["owner"]),
            residency=str(payload.get("residency", "none")),
            required=bool(payload.get("required", True)),
            gpu_bound=bool(payload.get("gpu_bound", True)),
            fail_fast=bool(payload.get("fail_fast", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource": self.resource,
            "owner": self.owner,
            "residency": self.residency,
            "required": self.required,
            "gpu_bound": self.gpu_bound,
            "fail_fast": self.fail_fast,
        }


@dataclass(frozen=True)
class MetricDecision:
    key: str
    accepted: bool
    baseline: float | None
    candidate: float | None
    delta: float | None
    relative_gain: float | None
    reason: str


@dataclass(frozen=True)
class GateEvaluation:
    gate_name: str
    passed: bool
    decisions: tuple[MetricDecision, ...]

    def accepted_keys(self) -> tuple[str, ...]:
        return tuple(decision.key for decision in self.decisions if decision.accepted)

    def rejected_keys(self) -> tuple[str, ...]:
        return tuple(
            decision.key for decision in self.decisions if not decision.accepted
        )


@dataclass(frozen=True)
class MetricGateSpec:
    """A configurable metric gate for global or per-item decisions.

    Examples:
      - global KL gate: candidate ``end_kl`` must be lower than baseline.
      - local render gate: per-Linear ``output_mse`` must improve; accepted
        keys are the Linears that should receive the candidate transform.
    """

    name: str
    metric: str
    direction: str = "lower_is_better"
    mode: str = "all"
    min_absolute_delta: float = 0.0
    min_relative_gain: float = 0.0
    require_improvement: bool = True
    max_absolute_regression: float = 0.0
    max_relative_regression: float = 0.0
    missing: str = "fail"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("gate name must be non-empty")
        if not self.metric:
            raise ValueError(f"{self.name}: metric must be non-empty")
        if self.direction not in {"lower_is_better", "higher_is_better"}:
            raise ValueError(f"{self.name}: invalid direction {self.direction!r}")
        if self.mode not in {"all", "any", "per_item"}:
            raise ValueError(f"{self.name}: invalid mode {self.mode!r}")
        if self.missing not in {"fail", "skip", "pass"}:
            raise ValueError(f"{self.name}: invalid missing policy {self.missing!r}")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MetricGateSpec":
        return cls(
            name=str(payload["name"]),
            metric=str(payload["metric"]),
            direction=str(payload.get("direction", "lower_is_better")),
            mode=str(payload.get("mode", "all")),
            min_absolute_delta=float(payload.get("min_absolute_delta", 0.0)),
            min_relative_gain=float(payload.get("min_relative_gain", 0.0)),
            require_improvement=bool(payload.get("require_improvement", True)),
            max_absolute_regression=float(
                payload.get("max_absolute_regression", 0.0)
            ),
            max_relative_regression=float(
                payload.get("max_relative_regression", 0.0)
            ),
            missing=str(payload.get("missing", "fail")),
            description=str(payload.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric,
            "direction": self.direction,
            "mode": self.mode,
            "min_absolute_delta": self.min_absolute_delta,
            "min_relative_gain": self.min_relative_gain,
            "require_improvement": self.require_improvement,
            "max_absolute_regression": self.max_absolute_regression,
            "max_relative_regression": self.max_relative_regression,
            "missing": self.missing,
            "description": self.description,
        }

    def evaluate(
        self,
        *,
        baseline: Mapping[str, Any] | float | int,
        candidate: Mapping[str, Any] | float | int,
        keys: Iterable[str] | None = None,
    ) -> GateEvaluation:
        baseline_values = _metric_values(baseline, self.metric)
        candidate_values = _metric_values(candidate, self.metric)
        if keys is None:
            eval_keys = tuple(
                sorted(set(baseline_values) | set(candidate_values))
            )
        else:
            eval_keys = tuple(str(key) for key in keys)
        decisions = tuple(
            self._decision_for(
                key,
                baseline_values.get(key),
                candidate_values.get(key),
            )
            for key in eval_keys
        )
        if self.mode == "all":
            passed = bool(decisions) and all(d.accepted for d in decisions)
        elif self.mode == "any":
            passed = any(d.accepted for d in decisions)
        else:
            passed = True
        return GateEvaluation(
            gate_name=self.name,
            passed=bool(passed),
            decisions=decisions,
        )

    def _decision_for(
        self,
        key: str,
        baseline: float | None,
        candidate: float | None,
    ) -> MetricDecision:
        if baseline is None or candidate is None:
            accepted = self.missing == "pass"
            reason = "missing"
            return MetricDecision(
                key=key,
                accepted=accepted,
                baseline=baseline,
                candidate=candidate,
                delta=None,
                relative_gain=None,
                reason=reason,
            )
        if not math.isfinite(float(baseline)) or not math.isfinite(float(candidate)):
            return MetricDecision(
                key=key,
                accepted=False,
                baseline=float(baseline),
                candidate=float(candidate),
                delta=None,
                relative_gain=None,
                reason="non_finite",
            )
        if self.direction == "lower_is_better":
            delta = float(baseline) - float(candidate)
        else:
            delta = float(candidate) - float(baseline)
        denom = max(abs(float(baseline)), 1e-30)
        relative_gain = delta / denom
        accepted = (
            delta > 0.0
            and delta >= float(self.min_absolute_delta)
            and relative_gain >= float(self.min_relative_gain)
        )
        if not accepted and not self.require_improvement:
            regression = max(-delta, 0.0)
            relative_regression = regression / denom
            abs_budget = (
                float(self.max_absolute_regression)
                if self.max_absolute_regression > 0.0
                else float("inf")
            )
            accepted = (
                regression <= abs_budget
                and relative_regression <= float(self.max_relative_regression)
            )
        if accepted:
            reason = "improved" if delta > 0.0 else "within_regression_budget"
        elif delta <= 0.0:
            reason = "regressed_or_tied"
        elif delta < float(self.min_absolute_delta):
            reason = "below_min_absolute_delta"
        else:
            reason = "below_min_relative_gain"
        return MetricDecision(
            key=key,
            accepted=bool(accepted),
            baseline=float(baseline),
            candidate=float(candidate),
            delta=float(delta),
            relative_gain=float(relative_gain),
            reason=reason,
        )


@dataclass(frozen=True)
class PipelineStageSpec:
    """One pluggable stage in a PrismaQuant pipeline."""

    name: str
    component: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    gates: tuple[str, ...] = ()
    resources: tuple[ResourceContract, ...] = ()
    tags: tuple[str, ...] = ()
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("stage name must be non-empty")
        if not self.component:
            raise ValueError(f"{self.name}: component must be non-empty")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PipelineStageSpec":
        return cls(
            name=str(payload["name"]),
            component=str(payload["component"]),
            inputs=tuple(str(v) for v in payload.get("inputs", ())),
            outputs=tuple(str(v) for v in payload.get("outputs", ())),
            gates=tuple(str(v) for v in payload.get("gates", ())),
            resources=tuple(
                ResourceContract.from_dict(entry)
                for entry in payload.get("resources", ())
            ),
            tags=tuple(str(v) for v in payload.get("tags", ())),
            description=str(payload.get("description", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "component": self.component,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "gates": list(self.gates),
            "resources": [resource.to_dict() for resource in self.resources],
            "tags": list(self.tags),
            "description": self.description,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PipelineValidation:
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class PipelineSpec:
    """A declarative PrismaQuant pipeline plan."""

    id: str
    stages: tuple[PipelineStageSpec, ...]
    artifacts: tuple[ArtifactSpec, ...] = ()
    gates: tuple[MetricGateSpec, ...] = ()
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PipelineSpec":
        return cls(
            id=str(payload["id"]),
            stages=tuple(
                PipelineStageSpec.from_dict(entry)
                for entry in payload.get("stages", ())
            ),
            artifacts=tuple(
                ArtifactSpec.from_dict(entry)
                for entry in payload.get("artifacts", ())
            ),
            gates=tuple(
                MetricGateSpec.from_dict(entry)
                for entry in payload.get("gates", ())
            ),
            description=str(payload.get("description", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "metadata": dict(self.metadata),
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "gates": [gate.to_dict() for gate in self.gates],
            "stages": [stage.to_dict() for stage in self.stages],
        }

    def artifact_map(self) -> dict[str, ArtifactSpec]:
        return {artifact.name: artifact for artifact in self.artifacts}

    def gate_map(self) -> dict[str, MetricGateSpec]:
        return {gate.name: gate for gate in self.gates}

    def validate(self) -> PipelineValidation:
        errors: list[str] = []
        warnings: list[str] = []
        artifact_names = [artifact.name for artifact in self.artifacts]
        errors.extend(_duplicates("artifact", artifact_names))
        gate_names = [gate.name for gate in self.gates]
        errors.extend(_duplicates("gate", gate_names))
        stage_names = [stage.name for stage in self.stages]
        errors.extend(_duplicates("stage", stage_names))

        declared = set(artifact_names)
        available = {
            artifact.name
            for artifact in self.artifacts
            if artifact.provided
        }
        produced: set[str] = set()
        known_gates = set(gate_names)
        for stage in self.stages:
            for gate in stage.gates:
                if gate not in known_gates:
                    errors.append(f"{stage.name}: unknown gate {gate!r}")
            for input_name in stage.inputs:
                if input_name not in available:
                    errors.append(
                        f"{stage.name}: input {input_name!r} is not available"
                    )
                if input_name not in declared and input_name not in produced:
                    warnings.append(
                        f"{stage.name}: input {input_name!r} is not declared"
                    )
            for output_name in stage.outputs:
                if output_name in produced:
                    errors.append(
                        f"{stage.name}: output {output_name!r} is produced twice"
                    )
                produced.add(output_name)
                available.add(output_name)
            for resource in stage.resources:
                allowed = APPROVED_RESOURCE_OWNERS.get(resource.resource)
                if allowed is not None and resource.owner not in allowed:
                    errors.append(
                        f"{stage.name}: {resource.resource} must use one of "
                        f"{sorted(allowed)}, got {resource.owner!r}"
                    )
                if (
                    resource.required
                    and resource.residency == "required"
                    and not resource.fail_fast
                ):
                    errors.append(
                        f"{stage.name}: required resident {resource.resource} "
                        "must fail fast on miss"
                    )
                if resource.required and not resource.gpu_bound:
                    warnings.append(
                        f"{stage.name}: required resource {resource.resource} "
                        "is not marked GPU-bound"
                    )
        return PipelineValidation(
            errors=tuple(errors),
            warnings=tuple(warnings),
        )


def load_pipeline_spec(path: str | Path) -> PipelineSpec:
    with open(path) as f:
        payload = json.load(f)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: pipeline spec must be a JSON object")
    return PipelineSpec.from_dict(payload)


def write_pipeline_spec(spec: PipelineSpec, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as f:
        f.write(DIRECT_ASCII_INDENT2_LAX.text(spec.to_dict()) + "\n")


def parse_render_mechanisms(
    enabled: str | Iterable[str] | None,
    *,
    disabled: str | Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Normalize comma-separated render mechanism config.

    Production paths historically spell render levers as env vars such as
    ``PRODUCTION_CACHE_LEVERS=gptq,static_act_order,joint_scale_opt``.  The
    pipeline contract stores the resolved mechanism list so the run artifact
    records the same plugins the cache fill will execute.
    """

    requested = _split_csv(enabled)
    blocked = set(_split_csv(disabled))
    if "none" in requested:
        requested = ()
    return tuple(name for name in requested if name != "none" and name not in blocked)


def production_pipeline_spec_from_config(
    *,
    render_mechanisms: str | Iterable[str] | None = None,
    disabled_render_mechanisms: str | Iterable[str] | None = None,
    model_path: str | None = None,
    work_dir: str | None = None,
    formats: str | None = None,
    target_bits: float | None = None,
    target_profile: str | None = None,
    selection_mode: str | None = None,
    production_cache: str | bool | None = None,
    production_recache: str | bool | None = None,
) -> PipelineSpec:
    """Build the production contract for one configured run."""

    mechanisms = parse_render_mechanisms(
        render_mechanisms,
        disabled=disabled_render_mechanisms,
    )
    spec = default_production_pipeline_spec(render_mechanisms=mechanisms)
    omitted_stages: list[str] = []
    if str(selection_mode or "").strip().lower() == "surrogate":
        omitted_stages.append("validate.kl")
    # run-pipeline.sh records the vLLM smoke command for manual execution; it
    # does not execute that stage as part of the default production run.
    omitted_stages.append("validate.vllm_smoke")
    omitted = set(omitted_stages)
    stages = tuple(stage for stage in spec.stages if stage.name not in omitted)
    ordered_mechanisms = tuple(
        str(stage.metadata["mechanism"])
        for stage in stages
        if stage.name.startswith("render.") and "mechanism" in stage.metadata
    )
    metadata = {
        "render_mechanisms": list(ordered_mechanisms),
        "model_path": model_path,
        "work_dir": work_dir,
        "formats": formats,
        "target_bits": target_bits,
        "target_profile": target_profile,
        "selection_mode": selection_mode,
        "production_cache": production_cache,
        "production_recache": production_recache,
        "omitted_unexecuted_stages": list(omitted_stages),
    }
    return PipelineSpec(
        id=spec.id,
        artifacts=spec.artifacts,
        gates=spec.gates,
        stages=stages,
        description=spec.description,
        metadata={k: v for k, v in metadata.items() if v is not None},
    )


def render_mechanism_stage_specs(enabled: Iterable[str]) -> tuple[PipelineStageSpec, ...]:
    """Expose registered render mechanisms as pipeline stages."""

    requested = tuple(enabled)
    if not requested:
        return ()

    from .render_score import resolve_render_mechanism_order

    plan = resolve_render_mechanism_order(requested)
    if plan.errors:
        raise ValueError("; ".join(plan.errors))
    stages: list[PipelineStageSpec] = []
    current_input = "render.baseline_weight"
    for spec in plan.ordered:
        output = f"render.after.{spec.name}"
        stages.append(PipelineStageSpec(
            name=f"render.{spec.name}",
            component=f"render_score:{spec.name}",
            inputs=(
                current_input,
                "render.reference_weight",
                "render.activation_rows",
            ),
            outputs=(output,),
            gates=(f"gate.render.{spec.gate_metric}",),
            resources=(ResourceContract(
                resource="rendered_weights",
                owner="ProductionWeightCache",
                residency="required",
            ),),
            tags=("render", spec.operation, spec.scope),
            metadata={
                "mechanism": spec.name,
                "operation": spec.operation,
                "scope": spec.scope,
                "phase": spec.phase,
                "gate_metric": spec.gate_metric,
            },
            description=spec.description,
        ))
        current_input = output
    return tuple(stages)


def default_production_pipeline_spec(
    *,
    render_mechanisms: Iterable[str] = (
        "four_over_six",
        "static_act_order",
        "joint_scale_opt",
        "gptq",
    ),
) -> PipelineSpec:
    """Return a declarative view of the current production pipeline."""

    artifacts = (
        ArtifactSpec(
            "source_model",
            "hf_checkpoint",
            description="Source HF checkpoint",
            provided=True,
        ),
        ArtifactSpec("model_graph", "model_structure_graph"),
        ArtifactSpec("calibration_batch", "calibration_rows", provided=True),
        ArtifactSpec("probe_stats", "probe_payload"),
        ArtifactSpec("quant_costs", "cost_payload"),
        ArtifactSpec("layer_assignment", "layer_config"),
        ArtifactSpec("production_weight_cache", "production_weight_cache"),
        ArtifactSpec(
            "resident_production_weight_cache",
            "production_weight_cache",
            resident=True,
        ),
        ArtifactSpec("kl_metrics", "validation_metrics"),
        # R5 discovery-walker export gate: the structured verdict the walk
        # gate refuses on (prismaquant.model_walk.WALK_GATE_SCHEMA).
        ArtifactSpec(
            "walk_coverage_report",
            "walk_coverage_report",
            description=(
                "Discovery-walker coverage ledger + fail-closed export-gate "
                "verdict over the source model"
            ),
        ),
        ArtifactSpec("compressed_artifact", "hf_checkpoint"),
        ArtifactSpec("vllm_smoke", "validation_metrics"),
        ArtifactSpec("render.baseline_weight", "tensor", provided=True),
        ArtifactSpec("render.reference_weight", "tensor", provided=True),
        ArtifactSpec("render.activation_rows", "tensor", provided=True),
    )
    gates = (
        MetricGateSpec(
            name="gate.render.output_mse",
            metric="output_mse",
            mode="per_item",
            direction="lower_is_better",
        ),
        MetricGateSpec(
            name="gate.render.fisher_output_mse",
            metric="fisher_output_mse",
            mode="per_item",
            direction="lower_is_better",
        ),
        MetricGateSpec(
            name="gate.validation.end_kl",
            metric="end_kl",
            mode="all",
            direction="lower_is_better",
        ),
    )
    stages = [
        PipelineStageSpec(
            name="model.structure_graph",
            component="model_profiles.structure:build_model_graph",
            inputs=("source_model",),
            outputs=("model_graph",),
            tags=("model_structure",),
        ),
        PipelineStageSpec(
            name="probe.sensitivity",
            component="incremental_probe",
            inputs=("source_model", "model_graph", "calibration_batch"),
            outputs=("probe_stats",),
            resources=(ResourceContract(
                resource="streaming_model_weights",
                owner="LayerCache",
                residency="required",
            ),),
            tags=("probe", "gpu_bound"),
        ),
        PipelineStageSpec(
            name="measure.quant_cost",
            component="incremental_measure_quant_cost",
            inputs=("source_model", "model_graph", "probe_stats"),
            outputs=("quant_costs",),
            resources=(ResourceContract(
                resource="streaming_model_weights",
                owner="LayerCache",
                residency="required",
            ),),
            tags=("cost", "gpu_bound"),
        ),
        PipelineStageSpec(
            name="allocate.assignment",
            component="allocator",
            inputs=("model_graph", "probe_stats", "quant_costs"),
            outputs=("layer_assignment",),
            tags=("allocator", "cpu_solver"),
        ),
        PipelineStageSpec(
            name="cache.fill_production_weights",
            component="production_weight_cache:fill_production_weight_cache",
            inputs=(
                "source_model",
                "model_graph",
                "calibration_batch",
                "layer_assignment",
            ),
            outputs=("production_weight_cache",),
            resources=(ResourceContract(
                resource="rendered_weights",
                owner="ProductionWeightCache",
                residency="optional",
            ),),
            tags=("cache", "render", "gpu_bound"),
        ),
        *render_mechanism_stage_specs(render_mechanisms),
        PipelineStageSpec(
            name="cache.prefetch_assignment",
            component="ProductionWeightCache.prefetch_assignment",
            inputs=("production_weight_cache", "layer_assignment"),
            outputs=("resident_production_weight_cache",),
            resources=(ResourceContract(
                resource="rendered_weights",
                owner="ProductionWeightCache",
                residency="required",
            ),),
            tags=("cache", "prefetch", "gpu_bound"),
        ),
        PipelineStageSpec(
            name="validate.kl",
            component="validate_assignments_kl",
            inputs=(
                "source_model",
                "calibration_batch",
                "layer_assignment",
                "resident_production_weight_cache",
            ),
            outputs=("kl_metrics",),
            gates=("gate.validation.end_kl",),
            resources=(
                ResourceContract(
                    resource="rendered_weights",
                    owner="ProductionWeightCache",
                    residency="required",
                ),
                ResourceContract(
                    resource="perturbed_activations",
                    owner="PerturbedActivationCache",
                    residency="optional",
                ),
            ),
            tags=("validation", "gpu_bound"),
        ),
        PipelineStageSpec(
            name="export.walk_coverage_gate",
            component="model_walk:walk_export_gate",
            inputs=("source_model",),
            outputs=("walk_coverage_report",),
            tags=("walk", "gate", "fail_closed", "meta_intake_cpu"),
            metadata={
                "schema": "prismaquant.model_walk_gate.v1",
                "policy": (
                    "refuse on an unclaimed matmul-fed node, an unresolved "
                    "floating multiplicand, or any unknown walk failure kind"
                ),
                # TP stance: identity and dispositions live on the whole
                # logical tensor; byte fields are totals with a reserved
                # additive shard_policy annotation.
                "decision_unit": "whole_logical_tensor",
                "byte_accounting": "total_logical_tensor_bytes",
                "override_env": "PRISMAQUANT_WALK_GATE_OVERRIDE",
                "override_scope": "trace_incompleteness_only_never_claims",
                # Deliberately NOT a MetricGateSpec: the refusal is
                # structural (a named node), not a metric comparison, and
                # runtime enforcement lives in the stage code
                # (run-pipeline.sh -> python3 -m prismaquant.model_walk).
                "gate_kind": "structural_refusal",
            },
            description=(
                "R5 discovery-walker export gate (§8.8): walks the source "
                "model — module tree plus one FakeTensorMode forward — "
                "against the profile's claim rules, immediately before every "
                "export lane. An unclaimed matmul-fed parameter refuses the "
                "export with the node named and the op cited. Meta-device "
                "intake: no GPU, no weight I/O, no cache residency."
            ),
        ),
        PipelineStageSpec(
            name="export.native_compressed",
            component="export_native_compressed",
            inputs=(
                "source_model",
                "layer_assignment",
                "resident_production_weight_cache",
            ),
            outputs=("compressed_artifact",),
            resources=(ResourceContract(
                resource="rendered_weights",
                owner="ProductionWeightCache",
                residency="required",
            ),),
            tags=("export", "gpu_bound"),
        ),
        PipelineStageSpec(
            name="validate.vllm_smoke",
            component="validation_harness:vllm_smoke",
            inputs=("compressed_artifact",),
            outputs=("vllm_smoke",),
            tags=("vllm", "validation", "gpu_bound"),
        ),
    ]
    return PipelineSpec(
        id="prismaquant.production.v1",
        artifacts=artifacts,
        gates=gates,
        stages=tuple(stages),
        description="Current production flow expressed as typed contracts.",
    )


def _metric_values(
    payload: Mapping[str, Any] | float | int,
    metric: str,
) -> dict[str, float]:
    if isinstance(payload, (float, int)):
        return {"__global__": float(payload)}
    out: dict[str, float] = {}
    for key, value in payload.items():
        if isinstance(value, Mapping):
            if metric not in value:
                continue
            raw = value[metric]
        elif key == metric:
            raw = value
            key = "__global__"
        else:
            raw = value
        try:
            out[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return out


def _duplicates(label: str, values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    dupes: set[str] = set()
    for value in values:
        if value in seen:
            dupes.add(value)
        seen.add(value)
    return [f"duplicate {label}: {value}" for value in sorted(dupes)]


def _split_csv(values: str | Iterable[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        raw_values: Iterable[str] = values.split(",")
    else:
        raw_values = values
    out: list[str] = []
    for raw in raw_values:
        for value in str(raw).split(","):
            name = value.strip()
            if name and name not in out:
                out.append(name)
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Write or validate PrismaQuant pipeline contracts."
    )
    ap.add_argument(
        "--write-default-production",
        metavar="PATH",
        help="Write the configured production PipelineSpec JSON to PATH.",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="Validate the generated or loaded PipelineSpec and fail on errors.",
    )
    ap.add_argument(
        "--input",
        metavar="PATH",
        help="Validate an existing PipelineSpec JSON instead of generating one.",
    )
    ap.add_argument("--render-mechanisms", default="")
    ap.add_argument("--disable-render-mechanisms", default="")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--formats", default=None)
    ap.add_argument("--target-bits", type=float, default=None)
    ap.add_argument("--target-profile", default=None)
    ap.add_argument("--selection-mode", default=None)
    ap.add_argument("--production-cache", default=None)
    ap.add_argument("--production-recache", default=None)
    ap.add_argument(
        "--check-frontier-materialization",
        metavar="MODEL_PATH",
        help=(
            "Fail closed when hooks materialization is requested for a MoE, "
            "a checkpoint with at least 35B parameters, or a model whose "
            "header-only classification cannot be proven."
        ),
    )
    ap.add_argument(
        "--frontier-materialization",
        metavar="MODE",
        help="Requested validated-frontier materializer: hooks or inplace.",
    )
    ap.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="K=V",
        help="A pipeline setting value. Consumed by --write-stage-settings "
             "(projected onto each artifact's declared key set) and by "
             "--check-stage-settings (late-computed overrides).",
    )
    ap.add_argument(
        "--write-stage-settings",
        metavar="PATH",
        help="Write the per-artifact settings-hash key sets, already "
             "projected onto --setting values, to PATH (re-vet R5).",
    )
    ap.add_argument(
        "--check-stage-settings",
        action="store_true",
        help="Guard one skip-if-exists artifact against its recorded "
             "settings. Requires --stage-settings/--artifact/--stage.",
    )
    ap.add_argument("--publish-stage-settings", action="store_true")
    ap.add_argument("--expected-index-sha256")
    ap.add_argument("--calibration-hash", nargs=5, metavar=("MODEL", "DATASET", "N", "SL", "SEED"))
    ap.add_argument("--assignment-kl")
    ap.add_argument("--assignment-path")
    ap.add_argument("--measurement-cache")
    ap.add_argument("--measurement-cache-dir")
    ap.add_argument("--assignment-kl-mode", choices=("bind", "reuse"), default="reuse")
    ap.add_argument("--draw-digest")
    ap.add_argument("--calibration-repeats", type=int, default=1)
    ap.add_argument("--calibration-skip-first", type=int, default=0)
    ap.add_argument("--held-out-calibration-skip", action="store_true")
    ap.add_argument("--calibration-draw", nargs=3, type=int, action="append", default=[])
    ap.add_argument("--stage-settings", metavar="PATH", default=None,
                    help="Path written by --write-stage-settings.")
    ap.add_argument("--artifact", metavar="PATH", default=None)
    ap.add_argument("--stage", metavar="ID", default=None)
    args = ap.parse_args(argv)

    if args.calibration_hash:
        model, source, samples, seqlen, seed = args.calibration_hash
        print(calibration_draw_digest(
            model, source, int(samples), int(seqlen), int(seed),
            repeats=args.calibration_repeats, skip_first=args.calibration_skip_first))
        return 0

    if args.assignment_kl:
        bind = args.assignment_kl_mode == "bind"
        try:
            document = json.loads(Path(args.stage_settings).read_text())
            measured = assignment_kl_measurement(
                args.assignment_kl, args.assignment_path, document,
                draw_digest=args.draw_digest, cache_path=args.measurement_cache,
                cache_dir_override=args.measurement_cache_dir, record=bind)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"[pipeline] KL measurement has no matching binding: {exc}", file=sys.stderr)
            return int(bind)
        if measured is not None:
            print(*measured)
        elif bind:
            print("[pipeline] No KL row matches the assignment, draw, source and cache. Remeasure KL.",
                  file=sys.stderr)
            return 1
        return 0

    if args.held_out_calibration_skip:
        settings = parse_settings(args.setting)
        try:
            with redirect_stdout(sys.stderr):
                skip = held_out_calibration_skip(
                    source=settings["DATASET"],
                    validation_source=settings["VALIDATED_FRONTIER_DATASET"],
                    validation_seqlen=int(settings["VALIDATED_FRONTIER_SEQLEN"]),
                    draws=args.calibration_draw,
                    requested_skip=(int(settings["VALIDATED_FRONTIER_SKIP_CALIB"])
                                    if settings.get("VALIDATED_FRONTIER_SKIP_CALIB") else None),
                    enforce=settings["SELECTION_MODE"] == "validated-surrogate",
                    tokenizer=(_calibration_tokenizer(settings["MODEL_PATH"])
                               if (settings["SELECTION_MODE"] == "validated-surrogate"
                                   and settings.get("VALIDATED_FRONTIER_SKIP_CALIB") != "0") else None),
                    validation_samples=(int(settings["VALIDATED_FRONTIER_NSAMPLES"])
                                        * int(settings["VALIDATED_FRONTIER_CALIB_REPEATS"])),
                )
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            print(f"[pipeline] ERROR: {exc}", file=sys.stderr)
            return 2
        print(skip)
        return 0

    if args.check_frontier_materialization:
        if args.frontier_materialization is None:
            print(
                "[pipeline] ERROR: --check-frontier-materialization needs "
                "--frontier-materialization"
            )
            return 2
        code, message = check_frontier_materialization(
            args.check_frontier_materialization,
            args.frontier_materialization,
        )
        prefix = "[pipeline]" if code == 0 else "[pipeline] ERROR:"
        print(f"{prefix} {message}")
        return code

    if args.check_stage_settings:
        if not (args.stage_settings and args.artifact and args.stage):
            print("[pipeline] ERROR: --check-stage-settings needs "
                  "--stage-settings, --artifact and --stage")
            return 2
        document = json.loads(Path(args.stage_settings).read_text())
        code, messages = check_stage_settings(
            args.artifact,
            args.stage,
            document,
            overrides=parse_settings(args.setting), publish=args.publish_stage_settings,
            assignment_path=args.assignment_path, cache_dir=args.measurement_cache_dir,
            expected_index=args.expected_index_sha256,
        )
        for message in messages:
            print(message, flush=True)
        return code

    if args.write_stage_settings:
        document = stage_settings_document(parse_settings(args.setting))
        out = Path(args.write_stage_settings)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(DIRECT_ASCII_INDENT1_LAX.text(document) + "\n")
        print(f"[pipeline-spec] wrote {out}")
        return 0

    if args.input:
        spec = load_pipeline_spec(args.input)
    else:
        spec = production_pipeline_spec_from_config(
            render_mechanisms=args.render_mechanisms,
            disabled_render_mechanisms=args.disable_render_mechanisms,
            model_path=args.model_path,
            work_dir=args.work_dir,
            formats=args.formats,
            target_bits=args.target_bits,
            target_profile=args.target_profile,
            selection_mode=args.selection_mode,
            production_cache=args.production_cache,
            production_recache=args.production_recache,
        )

    validation = spec.validate()
    if args.validate and validation.errors:
        for error in validation.errors:
            print(f"[pipeline-spec] ERROR: {error}")
        return 2
    for warning in validation.warnings:
        print(f"[pipeline-spec] WARN: {warning}")

    if args.write_default_production:
        write_pipeline_spec(spec, args.write_default_production)
        print(f"[pipeline-spec] wrote {args.write_default_production}")
    elif not args.input:
        print(DIRECT_ASCII_INDENT2_LAX.text(spec.to_dict()))
    elif validation.ok:
        print(f"[pipeline-spec] valid: {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
