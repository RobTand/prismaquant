"""Measure real KL for one or more assignment JSON files.

Scope is ``--kl-scope``. The CLI default is ``last_token`` (a triage SCREEN,
CLAUDE.md §5) for ad-hoc/probe-gate parity, but the pipeline passes
``full_sequence`` — the gold-metric scope — for frontier selection
(M26; ``run-pipeline.sh:269,1208``, default ``VALIDATED_FRONTIER_KL_SCOPE=
full_sequence``). The canonical summary mean key is ``kl_mean`` (it is a mean
under whichever scope ran); ``last_token_kl`` is still emitted as a deprecated
alias for one cycle. Each row also carries the per-sequence tail —
``kl_p95``/``kl_p99``/``kl_max`` plus ``nll_mean``/``nll_p99`` — under the same
key names the gold lane uses, at zero extra forward cost (R9).
"""
from __future__ import annotations

import argparse
import gc
import atexit
import json
import math
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path

import torch

from prismaquant import format_registry as fr
from prismaquant import read_traffic, calibration_data
from prismaquant.build_rtn_cache import (
    cache_reference_log_probs,
    kl_divergence,
    stage_multimodal,
    staged_causal_lm_key_mapping,
)
from prismaquant.calibration_data import (
    _dtype_from_name,
    load_wikitext_calibration_windowed,
)
from prismaquant.gpu_guard import require_cuda_hot_path
from prismaquant.layer_config import (
    BODY_ASSIGNMENT_BPP_SCOPE,
    HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE,
    RECIPE_SERVING_FIELDS,
    RESOLVED_ASSIGNMENT_SCHEMA,
    assignment_standing,
    assignment_standing_fields,
    canonicalize_format,
    is_layer_config_meta_key,
    layer_config_metadata,
)
from prismaquant.serving_scope_metadata import recipe_serving_metadata
from prismaquant.model_profiles import detect_profile_with_warning
from prismaquant.model_profiles.structure import (
    recipe_keeps_source,
    resolve_effective_assignment,
)
from .recipe_names import recipe_owner_entries, recipe_owner_name
from .output_head import assignment_profile_pins, output_head_aliases
from .model_runtime import load_bound_causal_lm
from .source_load_contract import require_complete_pretrained_load
from prismaquant.footprint import (
    assignment_serialization_sha256,
    whole_artifact_budget_from_assignment_payload,
)
from prismaquant.kl_measurement import (
    assignment_bit_total,
    assignment_hash,
    measure_assignment_kl,
    sequence_token_nll,
    summarize_per_sequence_kl,
)
from prismaquant.perturbed_x_cache import (
    PerturbedActivationCache,
    build_quantizable_map,
    calibration_data_hash,
)
# The tail statistics the selector may veto on; kept in ONE place so the
# emitting side and the reading side cannot drift (R9/D1).
from prismaquant.select_validated_frontier import (
    TAIL_VETO_COLUMNS as _TAIL_REPEAT_COLUMNS,
    _load_json,
)
from prismaquant.schemas import strict_json_loads, validate_cost_payload
from prismaquant.source_prefetch import (
    _available_memory_bytes,
    prefetch_safetensors_checkpoint,
)
from .async_prefetcher import AsyncDoubleBufferedPrefetcher
from .digests import DIRECT_UTF8_STRICT, bytes_sha256hex, file_digest_sha256hex, file_sha256hex, is_sha256hex
from .replica_shards import (
    io_pool, join_shards, load_shard, parse_shard, publish_new, replica, runtime_identity, shard_provenance, shard_record, take_shard, write_shard,
)


def _load_probe_stats(path: str | Path, *, calib_hashes_out: set | None = None) -> dict:
    with Path(path).open("rb") as fh:
        payload = pickle.load(fh)
    if calib_hashes_out is not None:
        calib_hashes_out.update(_upstream_calibration_hashes(payload))
    if isinstance(payload, Mapping) and isinstance(payload.get("stats"), Mapping):
        return dict(payload["stats"])
    if isinstance(payload, Mapping):
        return dict(payload)
    raise ValueError(f"probe file {path} does not contain a stats mapping")


def _load_costs(path: str | Path, *, calib_hashes_out: set | None = None) -> dict:
    with Path(path).open("rb") as fh:
        payload = pickle.load(fh)
    validate_cost_payload(payload, str(path))
    if calib_hashes_out is not None:
        calib_hashes_out.update(_upstream_calibration_hashes(payload))
    return dict(payload["costs"])


def load_assignment_json(path: str | Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    return _assignment_from_json(_load_json(path), path,
                                 {name: canonicalize_format(fmt) for name, fmt in (base or {}).items()})


def _assignment_entries(payload, path) -> dict[str, str]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"unsupported assignment JSON shape: {path}")
    raw = payload.get("assignment")
    if not isinstance(raw, Mapping):
        raw = payload
    metadata = RECIPE_SERVING_FIELDS | assignment_standing_fields(payload).keys() if raw is payload else ()
    return {str(k): canonicalize_format(v) for k, v in raw.items()
            if not is_layer_config_meta_key(k) and k not in metadata}


def _assignment_from_json(payload, path, base=None, *, profile=None, spellings=None) -> dict[str, str]:
    return _canonical_assignment(_assignment_entries(payload, path), path, base, profile, spellings)


def _canonical_assignment(entries, path, base, profile, spellings):
    owners = recipe_owner_entries(entries, profile, where=str(path))
    if spellings is not None:
        spellings.update((recipe_owner_name(name, profile), name) for name in entries)
    return recipe_owner_entries(base or {}, profile, where="base assignment") | owners


def _resolved_quantizable_population(payload, assignment, *, where):
    metadata = dict(payload) | layer_config_metadata(payload)
    population = metadata.get("quantizable_population")
    if population is not None and metadata.get("assignment_sha256") != (
        assignment_serialization_sha256(assignment)
    ):
        raise ValueError(f"{where}: quantizable population does not match the resolved assignment")
    return population


def _resolved_assignment_row(label, path: str, base_assignment, base_standing, *,
                             base_metadata=None, base_policy=None, profile=None, spellings=None):
    """Bind the measured assignment and its source claims to the same file read."""
    payload = _load_json(path)
    where = f"assignment {label!r} ({path})"
    metadata = recipe_serving_metadata(payload, base=base_metadata, where=where)
    entries = _assignment_entries(payload, path)
    budget = whole_artifact_budget_from_assignment_payload(payload, where=where, assignment=entries)
    assignment = _canonical_assignment(entries, path, base_assignment, profile, spellings)
    population = _resolved_quantizable_population(payload, assignment, where=where)
    digest = assignment_serialization_sha256(assignment)
    resolved = {"schema": RESOLVED_ASSIGNMENT_SCHEMA, "source_path": path,
                "assignment": dict(sorted(assignment.items())), "assignment_sha256": digest}
    row = {
        "label": label, "path": path, "assignment_hash": assignment_hash(assignment), "assignment_sha256": digest,
        "format_counts": dict(Counter(assignment.values())), "assignment_entries": len(assignment),
        "changed_vs_base": sum(base_assignment.get(name) != fmt for name, fmt in assignment.items()),
    }
    if budget is not None:
        if set(assignment) != {recipe_owner_name(name, profile) for name in entries}:
            raise ValueError(f"{where}: the base assignment adds owners to the priced assignment")
        resolved["whole_artifact_budget"] = dict(budget, selection_assignment_sha256=digest)
        row["whole_artifact_upper_bound_bytes"] = int(budget["selection_whole_artifact_upper_bound_bytes"])
        row["artifact_byte_scope"] = "selection_upper_bound_tensor_payload_plus_operator_non_tensor_reserve"
    if population is not None:
        row["quantizable_population"] = resolved["quantizable_population"] = population
    row.update(metadata)
    policy = base_policy or {}
    candidate_policy = layer_config_metadata(payload)
    if "profile_pins" in policy and "profile_pins" in candidate_policy:
        def pins(meta):
            return {recipe_owner_name(name, profile) for name in assignment_profile_pins(None, profile, meta)}
        if pins(policy) != pins(candidate_policy):
            raise ValueError(f"{where}: candidate profile pins differ from the base assignment")
    row.update({key: value for key, value in (policy | candidate_policy).items()
                if key in {"lm_head_mode", "lm_head_format", "profile_pins"}})
    resolved.update(metadata)
    standing = [*base_standing, *assignment_standing(payload)]
    if standing:
        resolved["source_standing"] = standing
    row["resolved_assignment_payload"] = resolved
    row["resolved_assignment_payload_sha256"] = DIRECT_UTF8_STRICT.sha256(resolved)
    return assignment, row


def _parse_labeled_path(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
        return label, Path(path)
    path = Path(value)
    return path.stem, path


def _validation_assignments(base_path, candidates, *, profile=None, spellings_by_row=None):
    payload = _load_json(base_path)
    metadata = recipe_serving_metadata(payload, where=f"base assignment ({base_path})")
    spellings = {}
    base = _assignment_from_json(payload, base_path, profile=profile, spellings=spellings)
    standing = list(assignment_standing(payload))
    rows = []
    for label, path in map(_parse_labeled_path, candidates):
        row_spellings = spellings.copy()
        rows.append(_resolved_assignment_row(label, str(path), base, standing, base_metadata=metadata,
                                             base_policy=layer_config_metadata(payload),
                                             profile=profile, spellings=row_spellings))
        if spellings_by_row is not None:
            spellings_by_row[label, str(path)] = row_spellings
    return base, rows


def _measured_assignment_row(row, kl_summary, bpp_details, *, read_gb_per_token, kl_scope, mode, replay_runs):
    """Add the measured rates, KL and replay details to the resolved input row."""
    count = bpp_details["quantizable_params"]
    if count > 0 and "quantizable_population" not in row:
        head = bpp_details.get("head_params", 0)
        population = {"body": {"params": count - head}, "head": (
            {"params": head, "mode": "selectable"} if head else {"mode": "fixed"})}
        resolved = row["resolved_assignment_payload"] | {"quantizable_population": population}
        row = {**row, "quantizable_population": population, "resolved_assignment_payload": resolved,
               "resolved_assignment_payload_sha256": DIRECT_UTF8_STRICT.sha256(resolved)}
    return {
        **row, **kl_summary,
        "bpp": float(bpp_details["bpp"]),
        "bpp_scope": bpp_details["scope"],
        "bpp_quantizable_entries": int(bpp_details["quantizable_entries"]),
        "bpp_excluded_entries": int(bpp_details["excluded_entries"]),
        "bpp_quantizable_params": int(count),
        "read_gb_per_token": read_gb_per_token, "kl_scope": kl_scope,
        "assignment_materialization": mode, "replay": {"mode": mode, "repeats": replay_runs},
    }


def _profile_excludes_bpp_name(name: str, fmt: str, profile, *, structural_passthrough=(), pins=None) -> bool:
    del fmt
    keeps_source = recipe_keeps_source(name, profile, structural_passthrough=structural_passthrough, pins=pins)
    if keeps_source or pins is not None:
        return keeps_source
    if profile is None:
        return False
    embedding_name = getattr(profile, "embedding_name", None)
    if callable(embedding_name) and name.removesuffix(".weight") == embedding_name():
        return True
    passthrough_prefixes = getattr(profile, "source_passthrough_prefixes", None)
    if callable(passthrough_prefixes):
        for raw_prefix in passthrough_prefixes():
            prefix = str(raw_prefix)
            if not prefix:
                continue
            if name == prefix.rstrip(".") or name.startswith(prefix):
                return True
    return False


def _structural_bpp_exclusions(model_path: str, profile, assignment_names=None, *, sidecar_shapes=None) -> set[str]:
    from .model_profiles.base import load_complete_mtp_state_dict
    from .streamed_model_identity import indexed_source_geometry
    from .streaming_skeleton import (
        assignment_structure, build_streaming_skeleton, load_streaming_auto_config, require_source_shapes,
    )

    def check_sidecar_sources(skeleton, slots, prefixes):
        geometry = indexed_source_geometry(model_path, prefixes)
        if slots is None:
            prefix, = prefixes
            raw = {name.removeprefix(prefix): tensor for name, tensor in geometry.items()}
            load_complete_mtp_state_dict(profile, skeleton, raw, where="MTP KL source", assign=True)
        else:
            expected = {profile.export_tensor_name(profile.live_to_recipe_name(name)): shape
                        for name, shape in slots.items()}
            require_source_shapes(expected, geometry, where="Visual Linear")

    config = load_streaming_auto_config(model_path, model_path, trust_remote_code=profile.trust_remote_code)
    model = build_streaming_skeleton(config, multimodal=profile.requires_multimodal_skeleton(),
                                     log_prefix="[validate-kl]")
    return assignment_structure(model_path, model, profile, assignment_names,
                                sidecar_shapes=sidecar_shapes,
                                check_sidecar_sources=check_sidecar_sources if _strict_production_cache_enabled() else None)


def _assignment_bpp_details(
    stats: Mapping,
    assignment: Mapping[str, str],
    specs_by_name: Mapping[str, fr.FormatSpec],
    *,
    profile=None,
    head_formats: frozenset[str] | None = None,
    structural_passthrough: frozenset[str] | set[str] = frozenset(),
    pins=None,
    spellings=None,
    where: str = "assignment bpp",
) -> dict[str, float | int | str]:
    from .output_head import is_lm_head_name

    def excluded(name, fmt):
        if head_formats is not None and is_lm_head_name(name, profile):
            if fmt != "BF16" and fmt not in head_formats:
                raise ValueError(f"{where}: {name} has no output head route for {fmt}")
            return not head_formats
        return _profile_excludes_bpp_name(name, fmt, profile, structural_passthrough=structural_passthrough, pins=pins)

    names = [name for name, fmt in assignment.items() if not excluded(name, fmt)]
    missing = [(spellings or {}).get(name, name) for name in names if name not in stats]
    if missing:
        raise ValueError(
            f"{where}: missing probe stats for {len(missing)} mutable assigned "
            f"tensor(s), sample={missing[:8]}. Rebuild the probe stats to cover "
            "the full mutable assignment before reporting bpp.")
    total_params = sum(int(stats[name].get("n_params", 0) or 0) for name in names)
    head_params = sum(int(stats[name].get("n_params", 0) or 0) for name in names
                      if is_lm_head_name(name, profile))
    scope = HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE if head_params else BODY_ASSIGNMENT_BPP_SCOPE
    if total_params <= 0:
        return {
            "bpp": 0.0,
            "scope": BODY_ASSIGNMENT_BPP_SCOPE,
            "quantizable_entries": 0,
            "excluded_entries": sum(1 for name in assignment if name in stats),
            "quantizable_params": 0,
        }
    filtered_assignment = {name: assignment[name] for name in names}
    return {
        "scope": scope,
        "bpp": assignment_bit_total(
            stats,
            filtered_assignment,
            specs_by_name,
            where=where,
        ) / float(total_params),
        "quantizable_entries": len(names),
        "excluded_entries": sum(
            1 for name, fmt in assignment.items()
            if name in stats and name not in filtered_assignment
        ),
        "quantizable_params": total_params,
        **({"head_params": head_params} if head_params else {}),
    }


def _lookup_cost_entry(costs: Mapping, name: str, fmt: str) -> Mapping | None:
    per_name = costs.get(name)
    if not isinstance(per_name, Mapping):
        return None
    candidates = [str(fmt)]
    try:
        candidates.extend(fr.aliases_for(str(fmt)))
    except Exception:
        candidates.append(fr.canonical_format_name(str(fmt)))
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).strip().upper()
        if not key or key in seen:
            continue
        seen.add(key)
        entry = per_name.get(key)
        if isinstance(entry, Mapping) and "error" not in entry:
            return entry
    return None


def _assignment_cost_summary(
    costs: Mapping,
    assignment: Mapping[str, str],
    *, stats: Mapping,
) -> dict[str, object]:
    """Summarize local cost-table MSE for an assignment.

    These are local render/probe metrics, not end-to-end KL.  BF16 entries are
    counted as zero-error because they preserve the original Linear weights.
    The row-price estimate uses the shared estimator with unit gains, no family
    transfer, no UCB hedge and ordinary output MSE. It is not a replay of the
    allocator's recorded clipping, calibration or grouped objective.
    """
    from .per_row_pricing import price_row
    from .priced_cell import CostPricingPolicy, cost_entry_prices_unmeasured_activation_at_zero

    policy = CostPricingPolicy(ucb_z=0.0)
    prices: list[float] = []
    price_missing: list[str] = []
    sums = {
        "weight_mse": 0.0,
        "output_mse": 0.0,
        "rel_output_mse": 0.0,
        "predicted_dloss": 0.0,
    }
    counts = {
        "weight_mse": 0,
        "output_mse": 0,
        "rel_output_mse": 0,
        "predicted_dloss": 0,
    }
    missing: list[str] = []
    unmeasured_output = 0
    format_counts: Counter[str] = Counter()
    for name, raw_fmt in assignment.items():
        fmt = fr.canonical_format_name(str(raw_fmt).strip().upper())
        format_counts[fmt] += 1
        if fmt == "BF16":
            prices.append(0.0)
            for key in ("weight_mse", "output_mse", "rel_output_mse"):
                counts[key] += 1
            continue
        entry = _lookup_cost_entry(costs, str(name), fmt)
        try:
            price = price_row(str(name), fmt, stats[str(name)], costs.get(str(name), {}),
                activation_pricing=None, pricing_policy=policy)
            if entry is not None and cost_entry_prices_unmeasured_activation_at_zero(
                    stats[str(name)], entry, max(price, 0.0), fmt):
                price_missing.append(str(name))
            else:
                prices.append(price)
        except (KeyError, ValueError):
            price_missing.append(str(name))
        if entry is None:
            missing.append(str(name))
            continue
        if entry.get("output_mse_measured") is False:
            unmeasured_output += 1
        for key in sums:
            value = entry.get(key)
            if value is None:
                continue
            try:
                value_f = float(value)
            except Exception:
                continue
            sums[key] += value_f
            counts[key] += 1
    means = {
        key: (sums[key] / counts[key] if counts[key] else None)
        for key in sums
    }
    recorded_predicted_count = counts["predicted_dloss"]
    counts["predicted_dloss"] = len(prices)
    estimated_price = sum(prices) if not price_missing else None
    return {
        "objective": "local_cost_table_mse",
        "weight_mse_sum": float(sums["weight_mse"]),
        "weight_mse_mean": means["weight_mse"],
        "output_mse_sum": float(sums["output_mse"]),
        "output_mse_mean": means["output_mse"],
        "rel_output_mse_sum": float(sums["rel_output_mse"]),
        "rel_output_mse_mean": means["rel_output_mse"],
        "predicted_dloss_sum": estimated_price,
        "predicted_dloss_mean": (estimated_price / len(prices)
                                 if estimated_price is not None and prices else None),
        "predicted_dloss_basis": "unadjusted_cost_row_estimate",
        "recorded_predicted_dloss_sum": (float(sums["predicted_dloss"])
                                         if recorded_predicted_count else None),
        "recorded_predicted_dloss_count": recorded_predicted_count,
        "price_missing_count": len(price_missing),
        "price_missing_sample": price_missing[:8],
        "counts": dict(counts),
        "formats": dict(format_counts),
        "missing_count": int(len(missing)),
        "missing_sample": missing[:8],
        "output_mse_unmeasured_count": int(unmeasured_output),
    }


def _device_arg(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


@contextmanager
def _temporary_env(name: str, value: str):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


_EXTERNAL_WEIGHTS, _external_weights_thread = threading.Lock(), None


@contextmanager
def _external_weight_management(*, inside_run=False):
    """Own the one-way weight install of this process. A second in-place replica needs its own process.

    A run holds this from before its first install to the end of its last repeat. ``inside_run`` lets the
    measurement of one repeat run on the thread that already holds it.
    """
    global _external_weights_thread
    if inside_run and _external_weights_thread == threading.get_ident():
        yield
        return
    if not _EXTERNAL_WEIGHTS.acquire(blocking=False):
        raise RuntimeError("in-place KL replicas must run in separate processes")
    _external_weights_thread = threading.get_ident()
    try:
        yield
    finally:
        _external_weights_thread = None
        _EXTERNAL_WEIGHTS.release()


class _InstalledWeightHooks(PerturbedActivationCache):
    """Activation hooks over weights that the in-place path already installed.

    The instance skips the weight operation. A process-wide switch would also skip it in a concurrent hooks job.
    """

    def _apply_weight_quant(self, plan) -> None:
        plan.active_originals.clear()

    def _restore_plan(self, plan) -> None:
        pass


def _read_teacher_record(path: Path) -> bytes:
    """Read one regular file. Follow no symlink at its name."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"teacher record is not a regular file: {path}")
        return stream.read()


def _git_provenance() -> dict[str, object]:
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip()
    except Exception:
        commit = None
    try:
        dirty = bool(subprocess.run(
            ["git", "status", "--short"],
            cwd=repo,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip())
    except Exception:
        dirty = None
    return {"commit": commit, "dirty": dirty}


def _calibration_provenance(calib_repeats: Sequence[torch.Tensor]) -> dict[str, object]:
    return calibration_data.validation_calibration_provenance(
        [calibration_data_hash(ids) for ids in calib_repeats])


def _upstream_calibration_hashes(payload: object) -> set[str]:
    """Calibration identities stamped by an upstream probe/cost artifact (R14).

    Producers stamp ``calib_hash`` (single draw) and/or ``calib_hashes`` (the
    per-shard set) under ``meta`` or ``provenance``. Pre-R14 artifacts stamp
    neither and yield the empty set, which makes the disjointness check inert
    on them rather than a guess.
    """
    found: set[str] = set()
    if not isinstance(payload, Mapping):
        return found
    for section in ("meta", "provenance"):
        block = payload.get(section)
        if not isinstance(block, Mapping):
            continue
        single = block.get("calib_hash")
        if isinstance(single, str) and single:
            found.add(single)
        many = block.get("calib_hashes")
        if isinstance(many, Sequence) and not isinstance(many, (str, bytes)):
            found.update(str(item) for item in many if item)
    return found


def _assert_calibration_disjoint(
    calib_repeat_hashes: Sequence[str],
    upstream: Mapping[str, set[str]],
    *, purpose: str = "selection",
) -> dict[str, object]:
    """Refuse selection overlap; report overlap for labelled additivity measurements.

    R14: held-out disjointness was a *convention* enforced only by the driver
    passing ``--calib-skip-first``; a hash intersection makes it an explicit.
    This is a hard error, not a warning — the in-sample-"validation" class of
    bug has already regressed here once, and it is invisible in the output.
    """
    selection = set(str(h) for h in calib_repeat_hashes)
    checked: dict[str, object] = {}
    for source, hashes in upstream.items():
        overlap = sorted(selection & set(hashes))
        checked[source] = {
            "upstream_hashes": len(hashes),
            "overlap": overlap,
        }
        if overlap and purpose != "additivity":
            raise ValueError(
                f"held-out violation: the selection calibration shares "
                f"{len(overlap)} calibration draw(s) with the {source} "
                f"artifact this run is selecting against "
                f"(calib_hash={overlap[0]}). Selection KL would be measured "
                "in-sample and the frontier pick would be meaningless. Pass "
                "--calib-skip-first (with --dataset) so the selection windows "
                "are disjoint from the cost/probe windows, or point --costs / "
                "--probe at artifacts built on a different draw."
            )
    return checked


def _strict_production_cache_enabled() -> bool:
    return os.environ.get(
        "PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1"
    ) not in ("", "0", "false", "False")


def _expert_gate_options(cache, tokenizer, dataset):
    gate = (cache.metadata or {}).get("expert_gate")
    if not gate:
        if dataset:
            raise ValueError("Lazy expert fill needs the gate draw from the production cache")
        return {}
    if dataset is not None and dataset != gate["dataset"]:
        raise ValueError("Lazy expert gate dataset differs from the production cache")
    ids = calibration_data.load_calibration(tokenizer, gate["dataset"], gate["samples"],
                                            gate["seqlen"], calib_seed=gate["seed"])
    if calibration_data_hash(ids) != gate["calib_hash"]:
        raise ValueError("Lazy expert gate tokens differ from the production cache")
    return dict(gate_calib_ids=ids, gate_token_budget=gate["token_budget"])


def _expert_lazy_fill_enabled() -> bool:
    """M4: lazily render a frontier point's packed experts (e.g. FP8) into the
    shared cache just before scoring it. The format-menu build renders NVFP4
    experts eagerly; non-eager expert formats are gap-filled per-assignment so
    the validated frontier can SELECT expert format by real KL without an eager
    all-experts FP8 render. Off => the strict gate hard-fails on expert misses
    (legacy behavior)."""
    return os.environ.get(
        "PRISMAQUANT_EXPERT_LAZY_FILL", "1"
    ) not in ("", "0", "false", "False")


def _production_cache_assignment_diagnostics(
    production_cache,
    assignment: Mapping[str, str],
) -> dict[str, object] | None:
    if production_cache is None:
        return None
    if hasattr(production_cache, "assignment_keys"):
        # M4: count packed-MoE expert misses too. The default
        # include_packed_experts=False (a residency-caller convenience) silently
        # skips uncached packed-expert qnames, which made the packed-expert
        # fail-fast below a no-op — the generic materialization raise caught it
        # later with a less actionable message. Counting them here lets the
        # informative M4 hint fire before any ref-logprob caching.
        keys, missing = production_cache.assignment_keys(
            assignment, include_packed_experts=True)
    else:
        keys = []
        missing = []
        for name, fmt in assignment.items():
            fmt_canon = fr.canonical_format_name(str(fmt))
            if fmt_canon == "BF16":
                continue
            tensor = production_cache.get(str(name), fmt_canon)
            if tensor is None:
                missing.append((str(name), fmt_canon))
            else:
                keys.append((str(name), fmt_canon))
    strict = _strict_production_cache_enabled()
    diagnostics: dict[str, object] = {
        "required_entries": int(len(keys) + len(missing)),
        "cache_hit_count": int(len(keys)),
        "cache_miss_count": int(len(missing)),
        "rtn_fallback_count": int(len(missing) if not strict else 0),
        "strict": bool(strict),
    }
    if missing:
        diagnostics["missing_sample"] = [
            [str(name), str(fmt)] for name, fmt in missing[:8]
        ]
    return diagnostics


def _materialize_assignment_inplace(
    model,
    assignment: Mapping[str, str],
    production_cache,
    *,
    profile=None,
    progress: bool = False,
    log_prefix: str = "[validate-kl/inplace]",
) -> dict[str, object]:
    """Destructively copy one rendered assignment into the live model.

    This is intentionally one-way: reference logits must be cached before
    calling it, and callers should reload the model for another assignment.
    It avoids whole-assignment hook clone/restore overhead and keeps rendered
    weights flowing through ``ProductionWeightCache`` one tensor at a time.
    """
    quant_map = build_quantizable_map(model, profile=profile)
    copied = 0
    copied_bytes = 0
    format_counts: Counter[str] = Counter()
    missing_model: list[str] = []
    missing_cache: list[tuple[str, str]] = []
    shape_mismatch: list[dict[str, object]] = []
    seen_targets: set[tuple[int, str]] = set()
    start = time.time()
    total_non_bf16 = sum(
        1
        for fmt in assignment.values()
        if fr.canonical_format_name(str(fmt)) != "BF16"
    )
    if progress:
        print(
            f"{log_prefix} materializing {total_non_bf16} rendered weights "
            "into the live model",
            flush=True,
        )
    for name, fmt in assignment.items():
        fmt_canon = fr.canonical_format_name(str(fmt))
        if fmt_canon == "BF16":
            continue
        target = quant_map.get(str(name))
        if target is None:
            missing_model.append(str(name))
            continue
        module, attr = target
        target_key = (id(module), attr)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        param = getattr(module, attr)
        if not isinstance(param, torch.nn.Parameter) or param.is_meta:
            missing_model.append(str(name))
            continue
        rendered = production_cache.get(str(name), fmt_canon)
        if rendered is None:
            missing_cache.append((str(name), fmt_canon))
            continue
        if tuple(rendered.shape) != tuple(param.shape):
            shape_mismatch.append(
                {
                    "name": str(name),
                    "format": fmt_canon,
                    "rendered_shape": list(rendered.shape),
                    "param_shape": list(param.shape),
                }
            )
            continue
        with torch.no_grad():
            rendered_device = rendered.to(
                device=param.device,
                dtype=param.dtype,
                non_blocking=True,
            )
            param.data.copy_(rendered_device)
        copied += 1
        copied_bytes += int(param.numel() * param.element_size())
        format_counts[fmt_canon] += 1
        if progress and (copied == total_non_bf16 or copied % 64 == 0):
            print(
                f"{log_prefix} materialized {copied}/{total_non_bf16} "
                f"weights ({copied_bytes / 1024**3:.2f} GiB copied)",
                flush=True,
            )
        del rendered
        if "rendered_device" in locals():
            del rendered_device
    if missing_model or missing_cache or shape_mismatch:
        raise RuntimeError(
            "in-place assignment materialization failed: "
            f"missing_model={len(missing_model)} sample={missing_model[:8]} "
            f"missing_cache={len(missing_cache)} sample={missing_cache[:8]} "
            f"shape_mismatch={len(shape_mismatch)} sample={shape_mismatch[:3]}"
        )
    elapsed = time.time() - start
    if progress:
        gib_s = (copied_bytes / 1024**3 / elapsed) if elapsed > 0 else 0.0
        print(
            f"{log_prefix} materialized {copied} weights, "
            f"{copied_bytes / 1024**3:.2f} GiB in {elapsed:.1f}s "
            f"({gib_s:.2f} GiB/s)",
            flush=True,
        )
    return {
        "copied": int(copied),
        "copied_bytes": int(copied_bytes),
        "elapsed_seconds": float(elapsed),
        "format_counts": dict(format_counts),
    }


def _activation_quant_assignment(
    assignment: Mapping[str, str],
) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, fmt in assignment.items():
        spec = fr.get_format(fmt)
        if spec.act_quant_changes_input:
            out[str(name)] = spec.name
    return out




def _persist_lazy_expert_renders(
    production_cache,
    cache_path: str,
    *,
    pristine_cache_dir: object = "__unset__",
) -> str:
    """M4: make lazily-rendered packed-expert entries durable.

    The gap-fill registers new ``(qname, fmt)`` keys only on the in-memory
    cache object; downstream consumers (production_recache, export) resolve
    keys via the PICKLED weights dict, so without a re-pickle the shards on
    disk are invisible and a selected FP8-expert frontier point would be
    unshippable — export must reuse the exact bytes real KL selected
    (principle #8). Atomic same-dir replace; never a tempdir on another
    filesystem.

    Validator-session state must NOT leak into the shared build artifact:
    ``pristine_cache_dir`` (captured before ``relocate()``) is restored for
    the dump so ``--production-cache-dir-override`` is not baked in, and any
    ``enable_lru`` bookkeeping is stripped and restored after.
    """
    if hasattr(production_cache, "compact_for_pickle"):
        production_cache.compact_for_pickle()
    saved: dict[str, object] = {}
    lru_defaults = {
        "_lru_max_bytes": 0,
        "_lru_order": None,
        "_lru_paths": None,
        "_lru_bytes": 0,
    }
    for attr, default in lru_defaults.items():
        if hasattr(production_cache, attr):
            saved[attr] = getattr(production_cache, attr)
            setattr(production_cache, attr, default)
    if pristine_cache_dir != "__unset__":
        saved["cache_dir"] = production_cache.cache_dir
        production_cache.cache_dir = pristine_cache_dir
    try:
        path = Path(cache_path)
        tmp = path.with_name(f"{path.name}.m4fill.{os.getpid()}.tmp")
        with tmp.open("w+b") as fh:
            pickle.dump(production_cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.seek(0)
            digest = file_digest_sha256hex(fh)
        tmp.replace(path)
        return digest
    finally:
        for attr, value in saved.items():
            setattr(production_cache, attr, value)


def _kl_repeat_summary(
    values: Sequence[float],
    *,
    ucb_z: float,
    kl_per_sample: Sequence[float] | None = None,
    nll_per_sample: Sequence[float] | None = None,
    kl_per_sample_repeats: Sequence[Sequence[float]] | None = None,
    nll_per_sample_repeats: Sequence[Sequence[float]] | None = None,
) -> dict[str, object]:
    """Summarize per-repeat KL, plus (R9) the tail over per-sequence values.

    ``kl_per_sample`` / ``nll_per_sample`` are concatenated across repeats by
    the caller; when supplied, the gold lane's tail keys
    (``kl_p95``/``kl_p99``/``kl_max``, ``nll_mean``/``nll_p99``) are emitted
    alongside the mean at zero extra forward cost.

    ``kl_per_sample_repeats`` / ``nll_per_sample_repeats`` are the SAME values
    kept per repeat instead of pooled. They cost nothing extra and are what
    makes the D1 tail veto's slack derivable rather than a taste constant: the
    selector's ``--tail-eta auto`` reads ``<column>_repeats`` and takes the
    between-repeat relative stderr of the tail statistic
    (``select_validated_frontier.tail_eta_auto``). One repeat emits a
    one-element list — enough for the selector to say "single seed" out loud
    rather than infer a slack from a spread it does not have.

    ``kl_mean`` is the canonical mean key (R28); ``last_token_kl`` is kept as an
    alias for one cycle because it names a scope that has not been the shipping
    one since M26 (the pipeline runs ``--kl-scope full_sequence``).
    """
    vals = [float(value) for value in values]
    if not vals:
        raise ValueError("KL repeat summary received no values")
    mean = sum(vals) / len(vals)
    if len(vals) <= 1:
        std = 0.0
        stderr = 0.0
    else:
        var = sum((value - mean) ** 2 for value in vals) / (len(vals) - 1)
        std = math.sqrt(max(var, 0.0))
        stderr = std / math.sqrt(len(vals))
    summary: dict[str, object] = {
        "kl_mean": float(mean),
        # Deprecated alias, one cycle. Readers should move to kl_mean.
        "last_token_kl": float(mean),
        "kl_repeats": vals,
        "kl_repeat_count": len(vals),
        "kl_std": float(std),
        "kl_stderr": float(stderr),
        "kl_ucb": float(mean + float(ucb_z) * stderr),
        "kl_ucb_z": float(ucb_z),
    }
    if kl_per_sample is None and kl_per_sample_repeats:
        kl_per_sample = [v for chunk in kl_per_sample_repeats for v in chunk]
    if nll_per_sample is None and nll_per_sample_repeats:
        nll_per_sample = [v for chunk in nll_per_sample_repeats for v in chunk]
    if kl_per_sample:
        tail = summarize_per_sequence_kl(
            kl_per_sample, nll_values=nll_per_sample)
        # The repeat mean stays authoritative for kl_mean: it is the mean of
        # per-repeat means, which equals the pooled per-sequence mean only when
        # every repeat drew the same number of sequences.
        tail.pop("kl_mean", None)
        summary.update(tail)
    if kl_per_sample_repeats:
        nll_chunks = list(nll_per_sample_repeats or [])
        per_repeat = [
            summarize_per_sequence_kl(
                chunk,
                nll_values=(nll_chunks[i] if i < len(nll_chunks) else None),
            )
            for i, chunk in enumerate(kl_per_sample_repeats)
            if chunk
        ]
        for column in _TAIL_REPEAT_COLUMNS:
            column_vals = [
                float(stat[column]) for stat in per_repeat
                if stat.get(column) is not None
            ]
            # All-or-nothing: a partial list would silently understate the
            # spread the slack is derived from.
            if per_repeat and len(column_vals) == len(per_repeat):
                summary[f"{column}_repeats"] = column_vals
    return summary


class _SpilledRefLogProbs:
    """One repeat's reference log-probs, held on NVMe instead of in the pool.

    Reference log-probs must be computed for EVERY repeat before the first
    measurement, because the in-place install destroys the BF16 model that
    produces them. They are fp32 over the full vocabulary, so on Qwen3.8-27B
    (16 x 512 tokens, vocab 248320) one repeat is 8.14 GiB and ``--calib-repeats
    4`` pins 32.6 GiB for the entire measurement -- on top of the model and the
    render set, inside one shared 121.6 GB pool. That is what made repeats>=4
    unrunnable at 27B, and repeats>=4 is exactly what CLAUDE.md requires before
    a KL difference may be quoted.

    Moving them "to CPU" is not a fix here: GPU and host share one physical
    pool on this box, so host-resident and device-resident cost the same bytes.
    Disk is the only place that is genuinely elsewhere.

    The IO engine saves and hashes at most two sequences behind the forward, and
    reads one sequence ahead of the consumer. A read decodes the same bytes that it
    hashed, and is refused if they differ from the digest of the save. The constructor joins every save, so the references are
    complete before the in-place install. The consumer already does ``.to(device)``
    on what it gets back, so a CPU tensor from disk drops straight in.
    """

    @torch.no_grad()
    def __init__(self, model, calib_ids, device, *, kl_scope: str, out_dir: Path):
        import torch.nn.functional as F

        def save(lp, path):
            torch.save(lp, path)
            return path, file_sha256hex(path)

        out_dir.mkdir(parents=True, exist_ok=True)
        files, count, size, shape = [], calib_ids.size(0), 0, None
        with io_pool(2) as submit, closing(AsyncDoubleBufferedPrefetcher(submit, slots=2)) as writes:
            for i in range(count):
                batch = calib_ids[i:i + 1].to(device)
                logits = model(batch).logits
                if kl_scope == "last_token":
                    logits = logits[:, -1:, :]
                # fp32 deliberately: kl_divergence upcasts to fp32 anyway, and the
                # teacher is the reference the whole metric is defined against.
                lp = F.log_softmax(logits.float(), dim=-1).to("cpu")
                size += lp.numel() * lp.element_size()
                if shape not in (None, list(lp.shape)):
                    raise ValueError("the teacher changed its logit shape")
                shape = list(lp.shape)
                if i >= writes.slots:
                    files.append(writes.take(i - writes.slots))
                writes.ahead(i, save, lp, out_dir / f"ref_{i:04d}.pt")
                del logits, lp
            files.extend(writes.take(i) for i in range(len(files), count))
        self._hold(files, size, shape)

    def _hold(self, files, size, shape, record_sha256=None):
        self._files, self._bytes, self._shape, self.record_sha256 = files, size, shape, record_sha256
        self._pool = io_pool(1)
        self._reads = AsyncDoubleBufferedPrefetcher(self._pool.__enter__(), slots=1)

    @classmethod
    def shared(cls, root: Path, binding: Mapping, model, calib_ids, device, *, kl_scope: str,
               expected_sha256: str | None = None, verify: bool = False):
        """Open the one record set of this draw, or produce and publish it.

        A directory rename publishes the complete set. A replica that finishes second drops its own set
        and reads the published one, so all jobs of a draw use the same teacher bytes. ``binding`` names the
        code, runtime, dtype and source that made the set, so another one never reads it. ``expected_sha256``
        pins ``refs.json``. ``verify`` reads every record now, before an install that cannot be undone.
        """
        root.mkdir(parents=True, exist_ok=True)
        target = root / DIRECT_UTF8_STRICT.sha256(binding)
        if expected_sha256 is not None and not target.exists():
            raise ValueError(f"the pinned teacher record set does not exist: {target}")
        if not target.exists():
            stage = Path(tempfile.mkdtemp(prefix=".refs-", dir=root))
            try:
                made = cls(model, calib_ids, device, kl_scope=kl_scope, out_dir=stage)
                (stage / "refs.json").write_bytes(DIRECT_UTF8_STRICT.encoded({
                    "binding": binding, "bytes": made.nbytes, "shape": made._shape,
                    "files": [[path.name, digest] for path, digest in made._files]}))
                try:
                    os.rename(stage, target)
                except OSError:
                    if not target.exists():
                        raise
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        if target.is_symlink():
            raise ValueError(f"teacher record set is a symlink: {target}")
        raw = _read_teacher_record(target / "refs.json")
        if expected_sha256 not in (None, bytes_sha256hex(raw)):
            raise ValueError(f"teacher record set differs from its external pin: {target}")
        record = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate teacher record key: {key}"),
                                   constant=lambda value: ValueError(f"nonfinite teacher record value: {value}"))
        count = calib_ids.size(0)
        if (record.keys() != {"binding", "bytes", "shape", "files"} or len(record["files"]) != count
                or DIRECT_UTF8_STRICT.encoded(record["binding"]) != DIRECT_UTF8_STRICT.encoded(binding)):
            raise ValueError(f"teacher records belong to a different draw: {target}")
        shape, positions = record["shape"], calib_ids.size(1) if kl_scope == "full_sequence" else 1
        if (any(type(n) is not int for n in (*shape, record["bytes"])) or len(shape) != 3 or shape[:2] != [1, positions]
                or shape[2] < 1 or record["bytes"] != 4 * count * positions * shape[2]
                or [name for name, _ in record["files"]] != [f"ref_{i:04d}.pt" for i in range(count)]
                or not all(is_sha256hex(digest) for _, digest in record["files"])):
            raise ValueError(f"teacher record set needs one canonical file for each sequence: {target}")
        refs = cls.__new__(cls)
        refs._hold([(target / name, digest) for name, digest in record["files"]], record["bytes"], shape, bytes_sha256hex(raw))
        if verify:
            try:
                for i in range(count):
                    refs[i]
            except BaseException:
                refs.close()
                raise
        return refs

    def _load(self, i: int) -> torch.Tensor:
        path, digest = self._files[i]
        raw = _read_teacher_record(path)
        if bytes_sha256hex(raw) != digest:
            raise ValueError(f"spilled teacher record differs from its digest: {path}")
        value = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or list(value.shape) != self._shape:
            raise ValueError(f"teacher record has another shape or dtype: {path}")
        return value

    def close(self) -> None:
        """Join the reads that run ahead. No read is possible after this."""
        self._reads.close()
        self._pool.__exit__(None, None, None)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, i: int) -> torch.Tensor:
        for key in [key for key in self._reads.pending if key != i]:
            self._reads.discard(key)
        value = self._reads.take(i) if i in self._reads else self._load(i)
        if i + 1 < len(self):
            self._reads.ahead(i + 1, self._load, i + 1)
        return value

    @property
    def nbytes(self) -> int:
        return self._bytes


@torch.no_grad()
@_external_weight_management(inside_run=True)
def _measure_inplace_assignment_kl(
    model,
    assignment: Mapping[str, str],
    calib_ids: torch.Tensor,
    ref_log_probs,
    *,
    work_root: Path,
    profile,
    production_cache,
    kl_scope: str,
    use_cuda_graphs: bool | None,
    materialize: bool = True,
) -> tuple[float, list[float], dict[str, object]]:
    """Measure assignment KL in place; return ``(mean, per_sequence, stats)``.

    R9: the per-sequence values were already being accumulated and thrown away
    at the return. They are now returned, and ``stats['nll_per_sample']`` carries
    the free rung-2 token NLL computed from the same student logits (``None``
    under the last-token scope, which has no next-token label in the window).

    ``materialize=False`` skips the weight install because the live model is
    already holding this exact assignment. Only pass it when that is true: the
    install is one-way (see ``_materialize_assignment_inplace``) and nothing
    reverts it, so across repeats of the SAME assignment every pass after the
    first re-copies identical bytes into the parameters that already hold them.
    That is a numeric no-op that costs a full re-read of the render set and
    re-fills the cache LRU each time -- at 27B, 45.35 GiB and ~34s per repeat,
    and it is what pushed a repeats=4 arm into the 121.6 GB pool's ceiling
    (the second pass logged "cache files require 45.35 GiB, budget is 11.02
    GiB"). Repeats vary the calibration DRAW, never the weights.
    """
    device = next(model.parameters()).device
    cal_hash = calibration_data_hash(calib_ids)
    calib_ids = calib_ids.to(device)
    full_sequence = kl_scope == "full_sequence"
    if materialize:
        materialize_stats = _materialize_assignment_inplace(
            model,
            assignment,
            production_cache,
            profile=profile,
            progress=True,
        )
        # The install is one-way and _InstalledWeightHooks below never reads a
        # weight from the cache. So every resident tensor in the cache is
        # now unreadable for the rest of this measurement -- up to the whole
        # LRU cap of dead bytes in a pool the model already half fills. Keys
        # stay resolvable; a later get() reloads from disk.
        released = production_cache.release_resident_tensors()
        avail = _available_memory_bytes()
        materialize_stats = {
            **materialize_stats,
            "cache_tensors_released": int(released),
            # MemAvailable, not RSS: on this unified-memory box CUDA device
            # memory is invisible to RSS, so RSS reads "fine" right up to the
            # OOM kill.
            "mem_available_gib": (
                round(avail / 2**30, 2) if avail is not None else None),
        }
        print(
            f"[validate-kl/inplace] released {released} resident cache tensors "
            f"after install; MemAvailable "
            f"{'?' if avail is None else f'{avail / 2**30:.1f}'} GiB",
            flush=True,
        )
    else:
        materialize_stats = {
            "skipped": True,
            "reason": "already resident; inplace install is one-way and the "
                      "assignment is constant across repeats",
        }
    hook_assignment = _activation_quant_assignment(assignment)
    hooks = _InstalledWeightHooks(
        model,
        hook_assignment,
        Path(tempfile.mkdtemp(prefix="prismaquant_inplace_kl_", dir=str(work_root))),
        input_rows=0,
        cal_hash=cal_hash,
        profile=profile,
        production_weight_cache=production_cache,
        include_activation_quant=True,
        capture_inputs=False,
    )
    missing = [
        name for name in hooks.missing
        if fr.canonical_format_name(hook_assignment.get(name, "BF16")) != "BF16"
    ]
    if missing:
        raise RuntimeError(
            "assignment contains non-BF16 qnames that do not resolve on "
            f"the live model; missing={len(missing)} sample={missing[:8]}"
        )
    if hooks.skipped:
        raise RuntimeError(
            "assignment has conflicting activation-quant formats within at "
            f"least one module; sample={hooks.skipped[:3]}"
        )
    if use_cuda_graphs is None:
        # The in-place path is already one stable model graph, but CUDA graph
        # capture on 27B can exceed the GPU budget. Keep auto conservative.
        use_cuda_graphs = False
    values: list[float] = []
    nll_values: list[float] = []
    graph_key = (
        id(model),
        "inplace",
        assignment_hash(assignment),
        kl_scope,
        cal_hash,
    )
    registry = None
    if use_cuda_graphs:
        from prismaquant.kl_measurement import _KL_CUDA_GRAPH_REGISTRY

        registry = _KL_CUDA_GRAPH_REGISTRY

    hooks.install()
    try:
        for i in range(calib_ids.size(0)):
            batch = calib_ids[i:i + 1]

            def _forward(batch_ids):
                logits = model(batch_ids).logits
                if not full_sequence:
                    logits = logits[:, -1:, :]
                return logits.clone()

            if registry is not None:
                logits = registry.run(
                    "assignment-kl-inplace-forward",
                    graph_key,
                    _forward,
                    batch,
                    enabled=True,
                    device=device,
                    keepalive=(hooks,),
                )
            else:
                logits = _forward(batch)
            teacher = ref_log_probs[i]
            if not full_sequence:
                teacher = teacher[:, -1:, :]
            teacher = teacher.to(device, non_blocking=True)
            values.append(float(kl_divergence(logits, teacher).item()))
            if full_sequence:
                nll = sequence_token_nll(logits, batch)
                if nll is not None:
                    nll_values.append(nll)
    finally:
        hooks.remove()
    stats = {
        "materialized": materialize_stats,
        "activation_hooks": {
            "plans": len(hooks.plans),
            "capture_inputs": False,
            "external_weight_management": True,
        },
        "cuda_graphs": bool(use_cuda_graphs),
        "n_sequences": len(values),
        "nll_per_sample": nll_values or None,
    }
    return sum(values) / max(len(values), 1), list(values), stats


def _assignment_result(part, runs, *, kl_scope, mode, purpose, ucb_z):
    """Build one result row from the runs of all repeats, in repeat order."""
    kl, nll = ([run[key] for run in runs] for key in ("kl_per_sample", "nll_per_sample"))
    # Both the pooled and the per-repeat series: --tail-eta auto derives its slack from the between-seed spread.
    summary = _kl_repeat_summary(
        [run["kl"] for run in runs], ucb_z=ucb_z,
        kl_per_sample=[v for chunk in kl for v in chunk], nll_per_sample=[v for chunk in nll for v in chunk],
        kl_per_sample_repeats=kl, nll_per_sample_repeats=nll)
    result = _measured_assignment_row(
        part["row"], summary, part["bpp"], kl_scope=kl_scope, mode=mode,
        replay_runs=[{"repeat": repeat, **run["replay"]} for repeat, run in enumerate(runs)],
        read_gb_per_token=part["read_gb_per_token"])
    result["measurement_purpose"] = purpose
    result.update(part["extra"])
    if runs[0]["prefetch"] is not None:
        result["production_cache_prefetch"] = runs[0]["prefetch"]
    return result


def join_kl_shards(records) -> dict:
    """Build the validation document from the shards of all (assignment, repeat) jobs.

    Each job holds the complete sequence series of one repeat. Every percentile and maximum is computed here
    from the complete series. A shard never supplies one.
    """
    if not records:
        raise ValueError("no KL shards")
    binding = records[0]["binding"]
    if not isinstance(binding.get("measurement"), Mapping):
        raise ValueError("the KL shards name no source, dtype or runtime")
    out, parts = dict(binding["document"]), binding["parts"]
    sequences = binding["sequences"]
    repeats = len(sequences)
    runs = join_shards(range(len(parts) * repeats), binding, records)
    # A full sequence of two or more tokens always has a next-token label. The last token never has one.
    labelled = out["calibration"]["kl_scope"] == "full_sequence" and out["calibration"].get("calib_seqlen") != 1
    out["measurement"], out["teacher_record_sha256"] = dict(binding["measurement"], shards=shard_provenance(records)), []
    for repeat in range(repeats):
        teachers = {run["teacher_record_sha256"] for run in runs[repeat::repeats]}
        if len(teachers) != 1 or not all(map(is_sha256hex, teachers)):
            raise ValueError(f"the jobs of repeat {repeat} read different teacher records, or name none")
        out["teacher_record_sha256"] += teachers
        for run in runs[repeat::repeats]:
            kl = run["kl_per_sample"]
            if (len(kl) != sequences[repeat] or len(run["nll_per_sample"]) != sequences[repeat] * labelled
                    or any(type(v) is not float or not math.isfinite(v) for v in (*kl, *run["nll_per_sample"]))):
                raise ValueError(f"a KL shard has an incomplete sequence population for repeat {repeat}")
            if run["kl"] != sum(kl) / len(kl):
                raise ValueError(f"a KL shard mean differs from its sequence rows for repeat {repeat}")
    out["source_prefetch"], = (record["replica"]["source_prefetch"] for record in records if any(key == 0 for key, _ in record["units"]))
    out["results"] = [_assignment_result(
        part, runs[a * repeats:(a + 1) * repeats], kl_scope=out["calibration"]["kl_scope"],
        mode=out["assignment_materialization"], purpose=out["calibration"]["measurement_purpose"],
        ucb_z=binding["kl_ucb_z"]) for a, part in enumerate(parts)]
    return out


def _join_assignments_main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m prismaquant.validate_assignments_kl join")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("shards", nargs="+", metavar="PATH[@SHA256]")
    args = parser.parse_args(argv)
    publish_new(args.output, (json.dumps(join_kl_shards([load_shard(path) for path in args.shards]), indent=2) + "\n").encode())
    print(f"[validate-kl] joined {len(args.shards)} shards into {args.output}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["join"]:
        return _join_assignments_main(argv[1:])
    with ExitStack() as resources:
        return _run_kl_validation(argv, resources)


def _run_kl_validation(argv, resources) -> int:
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    parser = argparse.ArgumentParser(description="Validate assignment JSONs with real KL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument(
        "--costs",
        default=None,
        help="Optional measure_quant_cost pickle. When supplied, each result "
        "includes assignment-level local MSE / predicted-Δloss summaries "
        "from the supplied table. Predicted loss is an unadjusted row estimate, "
        "not a replay of the allocator's objective.",
    )
    parser.add_argument("--base-assignment", required=True)
    parser.add_argument(
        "--assignment",
        action="append",
        required=True,
        help="Assignment path or label=path. Solve-result JSONs are overlaid on base.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--formats", default="NVFP4,FP8_DYNAMIC,BF16")
    parser.add_argument("--n-calib-samples", type=int, default=2)
    parser.add_argument("--calib-seqlen", type=int, default=128)
    parser.add_argument("--calib-split", default="train")
    parser.add_argument("--calib-seed", type=int, default=42)
    parser.add_argument("--expert-gate-dataset")
    parser.add_argument(
        "--measurement-purpose", choices=("selection", "additivity"), default="selection",
        help="Selection requires a held-out draw. Additivity measures the current "
             "base assignment on its cost draw and records it as in-sample.",
    )
    parser.add_argument(
        "--calib-skip-first", type=int, default=0,
        help="Withhold K fit windows after checking the requested fit prefix "
        "against the captured dataset draw. Use matching source, seed and "
        "sequence length for upstream fitting; mismatched provenance cannot "
        "establish a held-out split.")
    parser.add_argument(
        "--calib-repeats",
        type=int,
        default=1,
        help=(
            "Number of independent calibration chunks to measure per assignment. "
            "For --dataset, a single larger load is split into repeat chunks; "
            "for WikiText, seeds advance by --calib-repeat-seed-stride."
        ),
    )
    parser.add_argument("--calib-repeat-seed-stride", type=int, default=997)
    parser.add_argument(
        "--kl-ucb-z",
        type=float,
        default=1.0,
        help="Upper-confidence multiplier applied to KL stderr when repeats > 1.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional calibration source accepted by sensitivity_probe "
        "(HF dataset id, .jsonl, or .txt). When omitted, preserves the "
        "historical wikitext-2 windowed loader.",
    )
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--kl-scope",
        choices=("last_token", "full_sequence"),
        default="last_token",
        help="Token scope for KL. last_token is a triage SCREEN (CLAUDE.md "
        "§5); full_sequence is the gold-metric scope and is what run-pipeline "
        "passes for final frontier selection (M26). The full-sequence "
        "reference is streamed (hooks path), so 27B residency is not a blocker. "
        "This CLI default stays last_token for ad-hoc/probe-gate parity.",
    )
    parser.add_argument(
        "--kl-cuda-graphs",
        choices=("auto", "off", "on"),
        default="auto",
        help=(
            "CUDA graph mode for assignment KL replay. Use 'off' for large "
            "resident production-cache validations where graph capture would "
            "exceed the GPU memory budget."
        ),
    )
    parser.add_argument(
        "--assignment-materialization",
        choices=("auto", "hooks", "inplace"),
        default="auto",
        help=(
            "How to replay production-rendered assignments. 'auto' uses the "
            "in-place path for a single production-cache assignment and the "
            "legacy hook path otherwise."
        ),
    )
    parser.add_argument("--work-dir", default=None)
    parser.add_argument(
        "--shard", type=parse_shard,
        help="Measure part INDEX/COUNT of the (assignment, repeat) jobs in this process and write a shard to "
             "--output. Give every shard the same arguments, then run the 'join' command. Needs --teacher-records.")
    parser.add_argument(
        "--teacher-records", type=Path,
        help="Durable directory for the pinned teacher log-probs of each draw. The replicas share it.")
    parser.add_argument(
        "--teacher-record-pin", action="append", default=[], metavar="REPEAT=SHA256",
        help="Require the refs.json of one repeat to have this digest. The run then never makes that record set. Repeatable.")
    parser.add_argument(
        "--source-prefetch",
        choices=("off", "auto", "require"),
        default="require",
        help=(
            "Prefetch local BF16 source safetensors before loading the teacher "
            "model. Default 'require' fails instead of allowing first-forward "
            "NVMe page faults on production KL validation."
        ),
    )
    parser.add_argument(
        "--source-prefetch-max-gb",
        type=float,
        default=0.0,
        help=(
            "Resident byte budget for source safetensors prefetch. 0 derives "
            "the budget from available memory minus --source-prefetch-headroom-gb."
        ),
    )
    parser.add_argument(
        "--source-prefetch-headroom-gb",
        type=float,
        default=16.0,
    )
    parser.add_argument("--source-prefetch-workers", type=int, default=2)
    parser.add_argument("--disable-frozen-weight-cache", action="store_true")
    parser.add_argument(
        "--production-weight-cache",
        default=None,
        help="Optional pickled ProductionWeightCache. When supplied, KL is "
        "measured on the same production-rendered W_tilde path used by export.",
    )
    parser.add_argument(
        "--production-cache-dir-override",
        default=None,
        help="Relocate disk-backed production cache entries to this directory.",
    )
    parser.add_argument(
        "--production-cache-lru-gb",
        type=float,
        default=4.0,
        help="Resident tensor budget for disk-backed production cache use.",
    )
    parser.add_argument(
        "--production-cache-prefetch",
        choices=("auto", "off", "require"),
        default="require",
        help="Preload assignment-required rendered weights before KL replay. "
             "'require' fails instead of allowing an NVMe-bound validation.",
    )
    parser.add_argument(
        "--production-cache-prefetch-workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--production-cache-file-prefetch-max-gb",
        type=float,
        default=0.0,
        help=(
            "Resident byte budget for production cache file-page prefetch in "
            "the in-place replay path. 0 derives the budget from available "
            "memory minus --production-cache-file-prefetch-headroom-gb."
        ),
    )
    parser.add_argument(
        "--production-cache-file-prefetch-headroom-gb",
        type=float,
        default=24.0,
    )
    parser.add_argument("--allow-pinned", help="Comma-separated profile pins to lift, as in ALLOW_PINNED.")
    parser.add_argument("--ignore", nargs="*", help="Use this exact passthrough list, as in native export.")
    args = parser.parse_args(argv)
    if args.shard and args.teacher_records is None:
        parser.error("--shard needs --teacher-records: all replicas must read the same teacher bytes")
    teacher_pins = {repeat: digest for repeat, _, digest in (item.partition("=") for item in args.teacher_record_pin)}
    if any(not repeat.isdecimal() or not is_sha256hex(digest) for repeat, digest in teacher_pins.items()):
        parser.error("--teacher-record-pin needs REPEAT=SHA256")
    if teacher_pins and args.teacher_records is None:
        parser.error("--teacher-record-pin needs --teacher-records")

    if args.disable_frozen_weight_cache:
        # NB: module-level `os` (do NOT `import os` here — a local import would
        # shadow it as a function-local for all of main(), leaving the
        # module-level references below unbound when this flag is off).
        os.environ["PRISMAQUANT_ASSIGNMENT_KL_FROZEN_WEIGHT_CACHE"] = "0"

    # R14: collect the calibration identities the upstream artifacts were built
    # on, so the held-out split can be *verified* disjoint rather than assumed.
    probe_calib_hashes: set[str] = set()
    cost_calib_hashes: set[str] = set()
    stats = _load_probe_stats(args.probe, calib_hashes_out=probe_calib_hashes)
    costs = (
        _load_costs(args.costs, calib_hashes_out=cost_calib_hashes)
        if args.costs else None
    )
    specs = [fr.get_format(part.strip()) for part in args.formats.split(",") if part.strip()]
    specs_by_name = {spec.name: spec for spec in specs}
    specs_by_name.update({fr.canonical_format_name(spec.name): spec for spec in specs})

    # Load the render cache before tokenizer/model construction.
    dtype = _dtype_from_name(args.dtype)
    production_cache = None
    pristine_cache_dir: object = "__unset__"
    from .bound_checkpoint import open_bound_checkpoint
    from prismaquant.streamed_model_identity import (
        authorized_staged_weight_map, build_source_model_binding, checkpoint_read_fence,
        read_production_cache_index,
        require_checkpoint_read_fence, require_render_files_unchanged,
        resolve_source_checkpoint_path,
    )

    args.model = str(resolve_source_checkpoint_path(
        args.model, local_files_only=args.local_files_only,
    ))
    expected_source_binding = build_source_model_binding(
        args.model, dtype=dtype, local_files_only=args.local_files_only,
    )
    source = resources.enter_context(open_bound_checkpoint(args.model, expected_source_binding["checkpoint"]))
    source_fence = checkpoint_read_fence(args.model, weight_map=source.weight_map)
    profile = detect_profile_with_warning(args.model, entrypoint="validate-kl")
    spellings_by_row = {}
    base_assignment, assignments = _validation_assignments(
        args.base_assignment, args.assignment, profile=profile, spellings_by_row=spellings_by_row,
    )
    if args.measurement_purpose == "additivity" and (
        len(assignments) != 1 or assignments[0][0] != base_assignment
    ):
        parser.error("additivity requires one current base assignment")
    stats = recipe_owner_entries(stats, profile, where="probe stats")
    if costs is not None:
        costs = recipe_owner_entries(costs, profile, where="cost table")
    assignment_names = {name for assignment, _ in assignments for name in assignment}
    head_formats_by_row = {}
    for assignment, row in assignments:
        head_formats_by_row[row["label"], row["path"]] = fr.output_head_formats(
            args.model, profile, tessera_scope=row.get("tessera_serving_scope"), assignment=assignment,
            **({"export_container": row["export_container"]} if "export_container" in row else {}),
        )
    sidecar_shapes = {}
    structural_passthrough = _structural_bpp_exclusions(
        args.model, profile, assignment_names, sidecar_shapes=sidecar_shapes,
    ) if profile else set()
    structural_passthrough -= output_head_aliases(profile)
    bpp_by_row = {}
    effective_assignments = []
    for assignment, row in assignments:
        row_key = row["label"], row["path"]
        pins = assignment_profile_pins(args.ignore, profile, row, allow_pinned=args.allow_pinned)
        row["profile_pins"] = sorted(pins)
        effective, immutable = resolve_effective_assignment(
            assignment, profile, structural_passthrough=structural_passthrough, pins=pins,
        )
        resolved = row["resolved_assignment_payload"]
        resolved["profile_pins"] = row["profile_pins"]
        if effective != assignment:
            resolved["effective_assignment"] = effective
        resolved["effective_assignment_sha256"] = assignment_serialization_sha256(effective)
        row["resolved_assignment_payload_sha256"] = DIRECT_UTF8_STRICT.sha256(resolved)
        bpp_by_row[row_key] = _assignment_bpp_details(
            stats, effective, specs_by_name, profile=profile, head_formats=head_formats_by_row[row_key],
            structural_passthrough=immutable,
            pins=pins,
            spellings=spellings_by_row[row_key],
            where=f"assignment {row['label']!r} ({row['path']})",
        )
        effective_assignments.append((effective, row))
    assignments = effective_assignments
    native_source = "source_decode" in expected_source_binding
    if args.production_weight_cache:
        production_cache, cache_sha256 = read_production_cache_index(
            args.production_weight_cache, file_digest_sha256hex)
        production_cache.require_source_binding(
            expected_source_binding, where="assignment validation cache attachment",
        )
        production_cache.bind_recipe_names(profile)
        if args.production_cache_dir_override:
            # Remember the as-pickled cache_dir: if the M4 lazy gap-fill
            # re-pickles this cache, the session's dir override must not be
            # baked into the shared build artifact.
            pristine_cache_dir = getattr(production_cache, "cache_dir", None)
            production_cache.relocate(args.production_cache_dir_override)
        if (
            args.production_cache_lru_gb
            and float(args.production_cache_lru_gb) > 0
            and hasattr(production_cache, "enable_lru")
        ):
            production_cache.enable_lru(
                int(float(args.production_cache_lru_gb) * 1024**3)
            )

    device_str = _device_arg(args.device)
    device = require_cuda_hot_path("validate_assignments_kl", device_str)
    device_str = str(device)
    if args.device_map not in (None, "cuda"):
        raise RuntimeError(
            "validate_assignments_kl requires a CUDA-resident model. CPU/offload "
            f"device_map={args.device_map!r} is not allowed."
        )
    staged, cleanup = stage_multimodal(args.model)
    if args.work_dir:
        work_root = Path(args.work_dir)
    else:
        # Never default to /tmp: it is cleared under OOM on this host
        # (2026-04-23 wiped artifacts mid-run) and this stage keeps live
        # cache/manifest state for multi-hour frontier measurements.
        # mkdtemp honors TMPDIR when set; otherwise fall back to a dir
        # next to the first assignment artifact.
        fallback = os.environ.get("TMPDIR") or str(
            Path(args.assignment[0].split("=", 1)[-1]).resolve().parent
        )
        work_root = Path(tempfile.mkdtemp(
            prefix="prismaquant_validate_kl_", dir=fallback))
    if str(work_root.resolve()).startswith("/tmp"):
        raise RuntimeError(
            f"validate_assignments_kl work root {work_root} is under /tmp, "
            "which is cleared on OOM on this host. Pass --work-dir or set "
            "TMPDIR to a durable path."
        )
    work_root.mkdir(parents=True, exist_ok=True)
    remove_work_root = args.work_dir is None
    open_refs = ExitStack()
    try:
        from transformers import AutoTokenizer
        from .streaming_skeleton import load_streaming_auto_config

        weight_map = source.weight_map
        if staged != args.model:
            weight_map = authorized_staged_weight_map(staged, weight_map)
            source_fence.update(checkpoint_read_fence(staged, weight_map=weight_map))
        require_checkpoint_read_fence(source_fence)
        tokenizer_kwargs = {
            "trust_remote_code": True,
            "local_files_only": bool(args.local_files_only or Path(staged).exists()),
        }
        load_kwargs = {
            "torch_dtype": dtype,
            "local_files_only": bool(args.local_files_only or Path(staged).exists()),
            "key_mapping": staged_causal_lm_key_mapping(args.model, staged),
            "output_loading_info": True,
        }
        if args.device_map:
            load_kwargs["device_map"] = args.device_map
        elif device.type == "cuda":
            load_kwargs["device_map"] = device_str
        config_root = str(source.resolved_root) if staged == args.model else staged
        config = (None if native_source else
                  load_streaming_auto_config(args.model, config_root, **tokenizer_kwargs))
        tokenizer = AutoTokenizer.from_pretrained(staged, config=config, **tokenizer_kwargs)
        calibration_draw = calibration_data.load_validation_calibration(
            tokenizer, calibration_data.CalibrationRequest.from_namespace(args))
        calib_repeats = calibration_draw.selection_repeats
        calib_provenance = _calibration_provenance(calib_repeats)
        calib_provenance["measurement_purpose"] = args.measurement_purpose
        calib_provenance["in_sample"] = args.measurement_purpose == "additivity"
        calib_provenance["held_out_check"] = _assert_calibration_disjoint(
            calib_provenance["calib_repeat_hashes"],
            {"probe": probe_calib_hashes, "cost": cost_calib_hashes},
            purpose=args.measurement_purpose,
        )
        if native_source:
            from prismaquant.memory_management import CaptureMemoryGuard
            from prismaquant.streaming_model import load_resident_source_model

            model = load_resident_source_model(
                args.model, device=device, dtype=dtype,
                offload_folder=str(work_root / "resident-source-offload"),
                resource_check=CaptureMemoryGuard(device).check,
                source_authentication=source,
            )
            source_prefetch_stats = {
                "skipped": True,
                "reason": "native FP8 uses the resident source owner's bounded prefetch",
            }
        else:
            load_kwargs["state_dict"] = source.state_dict(weight_map)
            source_prefetch_stats = prefetch_safetensors_checkpoint(
                staged,
                source_authentication=source,
                shard_names=set(weight_map.values()),
                mode=args.source_prefetch,
                max_resident_bytes=(
                    int(float(args.source_prefetch_max_gb) * 1024**3)
                    if float(args.source_prefetch_max_gb) > 0
                    else None
                ),
                headroom_gb=float(args.source_prefetch_headroom_gb),
                workers=int(args.source_prefetch_workers),
                progress=True,
                log_prefix="[validate-kl/source]",
            )
            try:
                model, loading = load_bound_causal_lm(config, config_root, **load_kwargs)
            except ValueError as exc:
                if (
                    "requires `accelerate`" not in str(exc)
                    and "requires accelerate" not in str(exc)
                ):
                    raise
                load_kwargs.pop("device_map", None)
                model, loading = load_bound_causal_lm(config, config_root, **load_kwargs)
                if device.type == "cuda":
                    model.to(device)
            require_complete_pretrained_load(loading, where="KL teacher")
            if not args.device_map and device.type != "cuda":
                model.to(device)
        from .layer_streaming import restore_replay_source_dtypes
        from .output_head import output_head_shares_storage

        restore_replay_source_dtypes(model, args.model, profile, compute_dtype=dtype, authorized_keys=weight_map)
        source.require_unchanged()
        require_checkpoint_read_fence(source_fence)
        if output_head_shares_storage(model):
            for assignment, row in assignments:
                bpp_by_row[row["label"], row["path"]] = _assignment_bpp_details(
                    stats, assignment, specs_by_name, profile=profile, head_formats=frozenset(),
                    structural_passthrough=structural_passthrough,
                    pins=row["profile_pins"],
                    spellings=spellings_by_row[row["label"], row["path"]],
                    where=f"assignment {row['label']!r} ({row['path']})",
                )
        model.eval()
        model_device = next(model.parameters()).device
        repeat_count = len(calib_repeats)
        jobs = take_shard(range(len(assignments) * repeat_count), args.shard)
        materialization_mode = args.assignment_materialization
        if materialization_mode == "auto":
            if production_cache is not None and len(assignments) == 1:
                materialization_mode = "inplace"
            else:
                materialization_mode = "hooks"
        if materialization_mode == "inplace":
            if production_cache is None:
                raise RuntimeError(
                    "--assignment-materialization=inplace requires "
                    "--production-weight-cache"
                )
            if len(assignments) != 1:
                raise RuntimeError(
                    "--assignment-materialization=inplace is destructive and "
                    "supports exactly one assignment per model load; run "
                    "multiple assignments as separate validator invocations."
                )
            if float(args.production_cache_lru_gb) <= 0:
                raise RuntimeError(
                    "in-place production-cache validation requires a bounded "
                    "--production-cache-lru-gb budget"
                )
            # Hold it before the teacher forward, and through the hook removal of the last repeat.
            resources.enter_context(_external_weight_management())

        # Every repeat's references must exist before the first measurement --
        # the in-place install is one-way and destroys the model that produces
        # them. Holding them all in the pool is what broke repeats>=4 at 27B
        # (see _SpilledRefLogProbs), so spill to disk as soon as there is more
        # than one. repeats==1 keeps the historical in-memory path byte for
        # byte, so no existing single-repeat artifact changes.
        measurement = {
            "source_binding": expected_source_binding, "dtype": str(dtype),
            "parameter_dtypes": sorted({str(param.dtype) for param in model.parameters()}),
            "use_frozen_weight_cache": not args.disable_frozen_weight_cache,
            "runtime": runtime_identity(model_device, commit=_git_provenance()["commit"]),
        } if args.teacher_records is not None else None
        if args.teacher_records is not None:
            if extra_pins := teacher_pins.keys() - {str(idx) for idx in range(repeat_count)}:
                raise ValueError(f"--teacher-record-pin names unknown repeats {sorted(extra_pins)}")
            ref_log_prob_repeats = [None if idx not in {job % repeat_count for job in jobs} else _SpilledRefLogProbs.shared(
                args.teacher_records, {"calib_hash": calib_provenance["calib_repeat_hashes"][idx], "kl_scope": args.kl_scope,
                                       **measurement},
                model, calib_ids, model_device, kl_scope=args.kl_scope, expected_sha256=teacher_pins.get(str(idx)),
                verify=materialization_mode == "inplace") for idx, calib_ids in enumerate(calib_repeats)]
        elif len(calib_repeats) > 1:
            _ref_dir = Path(tempfile.mkdtemp(
                prefix="prismaquant_refs_", dir=str(work_root)))
            # These are pure scratch and they are LARGE -- 8.14 GiB per repeat
            # at 27B, so a 3-arm A/B would strand ~98 GiB. Keeping >=10% of the
            # disk free is a standing rule here, and a leak this size eats the
            # margin in one campaign. atexit covers normal interpreter exit.
            # Signal termination can strand files, so the directory is
            # prefixed for easy sweeping.
            atexit.register(shutil.rmtree, str(_ref_dir), True)
            ref_log_prob_repeats = [
                _SpilledRefLogProbs(
                    model,
                    calib_ids,
                    model_device,
                    kl_scope=args.kl_scope,
                    out_dir=_ref_dir / f"repeat_{idx:02d}",
                )
                for idx, calib_ids in enumerate(calib_repeats)
            ]
            _spilled_gib = sum(r.nbytes for r in ref_log_prob_repeats) / 2**30
            _avail = _available_memory_bytes()
            print(
                f"[validate-kl] spilled {len(ref_log_prob_repeats)} repeats of "
                f"reference log-probs ({_spilled_gib:.1f} GiB) to disk; "
                f"MemAvailable "
                f"{'?' if _avail is None else f'{_avail / 2**30:.1f}'} GiB",
                flush=True,
            )
        else:
            ref_log_prob_repeats = [
                cache_reference_log_probs(
                    model,
                    calib_ids,
                    model_device,
                    kl_scope=args.kl_scope,
                )
                for calib_ids in calib_repeats
            ]

        for refs in ref_log_prob_repeats:
            if isinstance(refs, _SpilledRefLogProbs):
                open_refs.callback(refs.close)

        # M4: lazily render each frontier point's packed experts into the
        # shared cache BEFORE the strict gate. The format-menu build renders
        # NVFP4 experts eagerly; this gap-fills the rare Pareto point proposing
        # FP8 (or other non-eager) expert formats, rendering ONLY that point's
        # packed experts (resume-skip no-ops already-cached NVFP4). Keeps FP8
        # measurable so real-KL rejects it (route-flip floor) without the eager
        # ~64 GB / ~1 hr all-experts FP8 render. Disable: PRISMAQUANT_EXPERT_LAZY_FILL=0.
        if (
            production_cache is not None
            and _expert_lazy_fill_enabled()
            and hasattr(production_cache, "assignment_keys")
        ):
            from prismaquant.production_weight_cache import (
                fill_packed_expert_cache_entries,
                is_uncached_packed_expert_qname,
            )
            gate_options = None
            _expert_render_ids = calibration_draw.fit_ids
            if _expert_render_ids is None:
                _expert_render_ids = calib_repeats[0]
                print(
                    "[validate-kl/M4] WARNING: lazy expert render uses the "
                    "SELECTION calib (no --calib-skip-first render split); the "
                    "FP8 expert rung is IN-SAMPLE — a reject-FP8 outcome is "
                    "conservative-only; do not promote an FP8-favorable "
                    "frontier point off this measurement.",
                    flush=True,
                )
            _lazy_filled_total = 0
            for _assignment, row in assignments:
                _label = row["label"]
                _keys, _missing = production_cache.assignment_keys(
                    _assignment, include_packed_experts=True)
                _expert_miss = {
                    str(n) for n, _f in _missing
                    if is_uncached_packed_expert_qname(str(n))
                }
                _expert_ra = {
                    n: f for n, f in _assignment.items()
                    if str(n) in _expert_miss
                    and fr.canonical_format_name(str(f)) != "BF16"
                }
                if not _expert_ra:
                    continue
                if args.shard:
                    raise RuntimeError(
                        f"assignment '{_label}' needs {len(_expert_ra)} lazy packed-expert renders. The gap-fill rewrites "
                        "the shared cache index, so fill the cache before you start the shards.")
                print(
                    f"[validate-kl/M4] '{_label}': lazy-rendering "
                    f"{len(_expert_ra)} packed-expert tensor(s) at "
                    f"{sorted(set(_expert_ra.values()))} (gap-fill)",
                    flush=True,
                )
                # Each call re-captures activations for this point's modules
                # (not shared across points); fine since FP8-expert points are
                # rare near the knee.
                if gate_options is None:
                    gate_options = _expert_gate_options(production_cache, tokenizer, args.expert_gate_dataset)
                _cov = fill_packed_expert_cache_entries(
                    production_cache, model, _expert_render_ids,
                    render_assignment=_expert_ra,
                    levers=production_cache.levers, profile=profile,
                    cache_dir=getattr(production_cache, "cache_dir", None),
                    render_mode="batched", **gate_options,
                )
                _lazy_filled_total += len(_cov)
                if len(_cov) < len(_expert_ra):
                    print(
                        f"[validate-kl/M4] WARNING: '{_label}': gap-fill "
                        f"rendered only {len(_cov)}/{len(_expert_ra)} "
                        "requested packed-expert tensors (unpacked-expert "
                        "model or live/recipe name mismatch) — the strict "
                        "gate below will fail on the remainder.",
                        flush=True,
                    )
            if _lazy_filled_total:
                # Persist BEFORE measurement: shards without pickled keys are
                # invisible to recache/export (they resolve via the pickled
                # weights dict), which would make a selected FP8-expert point
                # unshippable. Failing here aborts pre-KL, not mid-KL.
                cache_sha256 = _persist_lazy_expert_renders(
                    production_cache, args.production_weight_cache,
                    pristine_cache_dir=pristine_cache_dir)
                print(
                    f"[validate-kl/M4] persisted {_lazy_filled_total} "
                    f"lazy-rendered packed-expert entr"
                    f"{'y' if _lazy_filled_total == 1 else 'ies'} to "
                    f"{args.production_weight_cache}",
                    flush=True,
                )

        cache_files = {}
        if production_cache is not None:
            for assignment, row in assignments:
                row["measurement_inputs"] = {
                    "draw_digest": calib_provenance["calib_hash"],
                    "kl_scope": args.kl_scope,
                    "measurement_purpose": args.measurement_purpose,
                    "source_binding": expected_source_binding,
                    "cache_sha256": cache_sha256,
                    "render_files": production_cache.assignment_file_digests(assignment, cache_files),
                }
                resolved = row["resolved_assignment_payload"]
                resolved["measurement_inputs"] = row["measurement_inputs"]
                row["resolved_assignment_payload_sha256"] = DIRECT_UTF8_STRICT.sha256(resolved)
            production_cache.bind_render_file_reads(cache_files)
            for assignment, _ in assignments:
                production_cache.require_assignment_shapes(assignment, sidecar_shapes)
        if production_cache is not None and _strict_production_cache_enabled():
            # Fail-fast BEFORE any measurement: with the strict default
            # (M6), a cache missing required renders would otherwise abort
            # mid-KL after minutes-to-hours. After the M4 lazy expert gap-fill
            # above, any REMAINING miss is a non-expert (or lazy-fill-disabled)
            # packed-expert gap — the hint distinguishes them.
            for _assignment, row in assignments:
                _diag = _production_cache_assignment_diagnostics(
                    production_cache, _assignment)
                if _diag and _diag.get("cache_miss_count"):
                    _sample = _diag.get("missing_sample") or []
                    from prismaquant.production_weight_cache import (
                        is_uncached_packed_expert_qname,
                    )
                    _expert = [m for m in _sample
                               if is_uncached_packed_expert_qname(str(m[0]))]
                    _hint = (
                        (
                            " Missing entries include packed-MoE experts: "
                            "the lazy gap-fill RAN but could not render them "
                            "(unpacked-expert model, or the profile's expert "
                            "live/recipe naming does not round-trip through "
                            "cache resolve_key). Use SELECTION_MODE=surrogate "
                            "(--render-scope assignment) for this model, or "
                            "fix the profile naming. "
                            if _expert_lazy_fill_enabled() else
                            " Missing entries include packed-MoE experts: "
                            "lazy expert gap-fill is OFF "
                            "(PRISMAQUANT_EXPERT_LAZY_FILL=0), so non-eager "
                            "expert formats (e.g. FP8) were not rendered. "
                            "Re-enable it (default 1) to gap-fill each "
                            "Pareto point's experts just-in-time, or use "
                            "SELECTION_MODE=surrogate "
                            "(--render-scope assignment). "
                        )
                        + "PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 falls "
                        "back to RTN for research runs only."
                        if _expert else
                        " Rebuild the cache to cover the assignment, or set "
                        "PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 (research "
                        "only — RTN fallback)."
                    )
                    raise RuntimeError(
                        f"[validate-kl] assignment '{row['label']}' requires "
                        f"{_diag['cache_miss_count']} production-cache "
                        f"renders the cache lacks (sample={_sample[:4]})."
                        + _hint
                    )

        results, parts, measured = [], [], {}
        for number, (assignment, row) in enumerate(assignments):
            label, path = row["label"], row["path"]
            replay_assignment = {name: fmt for name, fmt in assignment.items() if name not in sidecar_shapes}
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            prefetch_stats = None
            cache_diagnostics = _production_cache_assignment_diagnostics(
                production_cache,
                assignment,
            )
            extra = {} if costs is None else {"mse": _assignment_cost_summary(costs, assignment, stats=stats)}
            if cache_diagnostics is not None:
                extra["production_cache_diagnostics"] = cache_diagnostics
            parts.append({
                "row": row, "bpp": bpp_by_row[row["label"], row["path"]], "extra": extra,
                "read_gb_per_token": read_traffic.assignment_read_traffic_claim(
                    assignment, stats, model_path=args.model, profile=profile, context=f"assignment {label!r} ({path})")})
            own = [job % repeat_count for job in jobs if job // repeat_count == number]
            if not own:
                continue
            if (
                production_cache is not None
                and args.production_cache_prefetch != "off"
            ):
                if materialization_mode == "inplace":
                    prefetch_stats = production_cache.prefetch_assignment_file_pages(
                        replay_assignment,
                        mode=args.production_cache_prefetch,
                        max_resident_bytes=(
                            int(float(args.production_cache_file_prefetch_max_gb) * 1024**3)
                            if float(args.production_cache_file_prefetch_max_gb) > 0
                            else None
                        ),
                        headroom_gb=float(
                            args.production_cache_file_prefetch_headroom_gb
                        ),
                        max_workers=args.production_cache_prefetch_workers,
                        progress=True,
                        log_prefix="[validate-kl/prod-cache-files]",
                    )
                else:
                    preload_budget = (
                        getattr(production_cache, "_lru_max_bytes", 0) or None
                    )
                    prefetch_stats = production_cache.prefetch_assignment(
                        replay_assignment,
                        max_resident_bytes=preload_budget,
                        max_workers=args.production_cache_prefetch_workers,
                        require=args.production_cache_prefetch == "require",
                        progress=True,
                        log_prefix="[validate-kl]",
                    )
            for repeat_idx in own:
                calib_ids, ref_log_probs = calib_repeats[repeat_idx], ref_log_prob_repeats[repeat_idx]
                if materialization_mode == "inplace":
                    kl_value, kl_seq, replay_stats = _measure_inplace_assignment_kl(
                        model,
                        replay_assignment,
                        calib_ids,
                        ref_log_probs,
                        work_root=work_root,
                        profile=profile,
                        production_cache=production_cache,
                        kl_scope=args.kl_scope,
                        use_cuda_graphs=(
                            None if args.kl_cuda_graphs == "auto"
                            else args.kl_cuda_graphs == "on"
                        ),
                        # Install the weights once. The install is one-way and
                        # the model is not reloaded between repeats, so it is
                        # still holding this assignment; repeats change only
                        # the calibration draw. A shard installs on its own
                        # first repeat, which is not always repeat 0.
                        materialize=(repeat_idx == own[0]),
                    )
                else:
                    kl_value, kl_seq, replay_stats = measure_assignment_kl(
                        model,
                        replay_assignment,
                        calib_ids,
                        ref_log_probs,
                        work_root=work_root,
                        profile=profile,
                        use_frozen_weight_cache=not args.disable_frozen_weight_cache,
                        production_weight_cache=production_cache,
                        use_cuda_graphs=(
                            None if args.kl_cuda_graphs == "auto"
                            else args.kl_cuda_graphs == "on"
                        ),
                        kl_scope=args.kl_scope,
                        stream_ref_log_probs=args.kl_scope == "full_sequence",
                        return_per_sequence=True,
                    )
                replay_stats = dict(replay_stats)
                nll = replay_stats.pop("nll_per_sample", None) or []
                measured[number * repeat_count + repeat_idx] = {
                    "kl": float(kl_value), "kl_per_sample": [float(v) for v in kl_seq],
                    "nll_per_sample": [float(v) for v in nll], "replay": replay_stats,
                    "prefetch": prefetch_stats if repeat_idx == own[0] else None}
            if args.shard:
                continue
            result = _assignment_result(
                parts[-1], [measured[number * repeat_count + repeat] for repeat in own], kl_scope=args.kl_scope,
                mode=materialization_mode, purpose=args.measurement_purpose, ucb_z=float(args.kl_ucb_z))
            kl = float(result["kl_mean"])
            results.append(result)
            mse_msg = ""
            if costs is not None:
                mse = result["mse"]
                price_text = (f"{mse['predicted_dloss_sum']:.6g}"
                              if mse["predicted_dloss_sum"] is not None else "unavailable")
                mse_msg = (
                    f" output_mse={mse['output_mse_sum']:.6g}"
                    f" unadjusted_row_dloss={price_text}"
                    f" mse_missing={mse['missing_count']}"
                )
            print(
                f"[validate-kl] {label}: KL={kl:.8g} "
                f"bpp={result['bpp']:.6f}{mse_msg} "
                f"changed={result['changed_vs_base']} counts={result['format_counts']}",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        require_render_files_unchanged(cache_files)
        source.require_unchanged()
        require_checkpoint_read_fence(source_fence)
        git = _git_provenance()
        out = {
            "model": args.model,
            "probe": args.probe,
            "costs": args.costs,
            "base_assignment": args.base_assignment,
            "base_assignment_hash": assignment_hash(base_assignment),
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "formats": [spec.name for spec in specs],
            "calibration": {
                "n_calib_samples": int(args.n_calib_samples),
                "calib_seqlen": int(args.calib_seqlen),
                "calib_split": args.calib_split,
                "calib_seed": int(args.calib_seed),
                "calib_repeats": int(args.calib_repeats),
                "calib_repeat_seed_stride": int(args.calib_repeat_seed_stride),
                "dataset": args.dataset,
                "kl_scope": args.kl_scope,
                **calib_provenance,
            },
            "kl_cuda_graphs": args.kl_cuda_graphs,
            "assignment_materialization": materialization_mode,
            "production_cache": {
                "path": args.production_weight_cache,
                "sha256": cache_sha256,
                "cache_dir_override": args.production_cache_dir_override,
                "lru_gb": float(args.production_cache_lru_gb),
                "prefetch": args.production_cache_prefetch,
                "prefetch_workers": int(args.production_cache_prefetch_workers),
                "file_prefetch_max_gb": float(
                    args.production_cache_file_prefetch_max_gb
                ),
                "file_prefetch_headroom_gb": float(
                    args.production_cache_file_prefetch_headroom_gb
                ),
            } if args.production_weight_cache else None,
            "source_prefetch": source_prefetch_stats,
            "results": results,
        }
        if args.shard:
            owner = replica(source_prefetch=out.pop("source_prefetch"))
            del out["results"]
            binding = {"document": out, "parts": parts, "kl_ucb_z": float(args.kl_ucb_z),
                       "sequences": [int(ids.size(0)) for ids in calib_repeats], "measurement": measurement}
            for job in jobs:
                measured[job]["teacher_record_sha256"] = ref_log_prob_repeats[job % repeat_count].record_sha256
            print(write_shard(args.output, shard_record(binding, owner, [(job, measured[job]) for job in jobs])), flush=True)
            return 0
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[validate-kl] wrote {output}", flush=True)
    finally:
        open_refs.close()  # Join the reads that run ahead before their files go.
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        if remove_work_root:
            shutil.rmtree(work_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
