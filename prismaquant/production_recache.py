"""Production-faithful activation re-cache helpers.

The initial production cache is rendered from BF16-upstream activations.
At runtime, upstream Linears are quantized, so downstream activation ranges can
shift.  This module replays calibration with production weights installed and
re-fits the per-Linear ``activation_max_abs`` values consumed by export and
perturbed-X measurement.
"""
from __future__ import annotations

import json
import math
import pickle
import tempfile
import time
import argparse
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from threading import Condition

import torch
import torch.nn as nn

from prismaquant import format_registry as fr
from prismaquant.cost_stage_checkpoint import atomic_write_bytes
from prismaquant.decision_units import fused_group_key
from prismaquant.layer_config import load_assignment as _load_assignment
from prismaquant.memory_management import model_device as _model_device
from prismaquant.perturbed_x_cache import (
    PerturbedActivationCache,
    calibration_data_hash,
    iter_calibration_forwards,
)
from prismaquant.sensitivity_probe import _prismaquant_temp_parent
from prismaquant.digests import (
    DIRECT_ASCII_LAX, DIRECT_ASCII_STRICT, DIRECT_UTF8_STRICT, INSERTION_ASCII_INDENT2_LAX)


def _unify_fused_max_abs(
    max_abs: Mapping[str, float],
    *,
    profile=None,
) -> dict[str, float]:
    groups: dict[str, list[str]] = {}
    for qname, value in max_abs.items():
        if value <= 0:
            continue
        group = fused_group_key(profile, qname) if profile else qname
        groups.setdefault(group, []).append(qname)

    unified: dict[str, float] = {}
    for members in groups.values():
        shared = max(float(max_abs[m]) for m in members)
        for member in members:
            unified[member] = shared
    return unified


def production_cache_keys_for_assignment(
    production_weight_cache,
    assignment: Mapping[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return concrete non-BF16 cache keys and missing assignment entries."""
    if hasattr(production_weight_cache, "assignment_keys"):
        return production_weight_cache.assignment_keys(assignment)

    keys: list[tuple[str, str]] = []
    missing: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for qname, fmt in assignment.items():
        fmt_canon = fr.canonical_format_name(str(fmt))
        if fmt_canon == "BF16":
            continue
        key = (
            production_weight_cache.resolve_key(qname, fmt_canon)
            if hasattr(production_weight_cache, "resolve_key")
            else None
        )
        if key is None:
            missing.append((str(qname), fmt_canon))
            continue
        if key not in seen:
            keys.append(key)
            seen.add(key)
    return keys, missing


def preload_production_cache_for_assignment(
    production_weight_cache,
    assignment: Mapping[str, str],
    *,
    max_resident_bytes: int | None = None,
    max_workers: int = 4,
    require: bool = False,
    progress: bool = True,
) -> dict[str, object]:
    """Preload the concrete rendered weights needed by ``assignment``.

    This is an explicit guardrail against disk-bound recache replay.  If the
    selected assignment cannot fit inside the resident cache budget, ``require``
    turns that into a hard failure instead of silently streaming from NVMe.
    """
    if hasattr(production_weight_cache, "prefetch_assignment"):
        return production_weight_cache.prefetch_assignment(
            assignment,
            max_resident_bytes=max_resident_bytes,
            max_workers=max_workers,
            require=require,
            progress=progress,
            log_prefix="[prod-recache]",
        )

    keys, missing = production_cache_keys_for_assignment(
        production_weight_cache,
        assignment,
    )
    nbytes = (
        production_weight_cache.estimate_nbytes(keys)
        if hasattr(production_weight_cache, "estimate_nbytes")
        else 0
    )
    budget = (
        int(max_resident_bytes)
        if max_resident_bytes is not None and int(max_resident_bytes) > 0
        else None
    )
    stats: dict[str, object] = {
        "keys": len(keys),
        "missing": len(missing),
        "bytes": int(nbytes),
        "budget_bytes": int(budget or 0),
        "loaded": 0,
        "skipped": False,
    }
    if missing:
        stats["missing_sample"] = missing[:8]
        msg = (
            f"production cache missing {len(missing)} assignment entries; "
            f"sample={missing[:8]}"
        )
        if require:
            raise RuntimeError(msg)
        if progress:
            print(f"[prod-recache] WARNING: {msg}", flush=True)
    if budget is not None and nbytes > budget:
        stats["skipped"] = True
        msg = (
            "production cache preload would exceed resident budget: "
            f"{nbytes / 1024**3:.2f} GiB needed, "
            f"{budget / 1024**3:.2f} GiB budget"
        )
        if require:
            raise RuntimeError(msg)
        if progress:
            print(f"[prod-recache] WARNING: {msg}; skipping preload", flush=True)
        return stats

    if progress:
        print(
            "[prod-recache] preloading production cache: "
            f"{len(keys)} entries, {nbytes / 1024**3:.2f} GiB",
            flush=True,
        )
    loaded = production_weight_cache.prefetch(keys, max_workers=max_workers)
    stats["loaded"] = int(loaded)
    if progress:
        print(
            f"[prod-recache] preloaded {loaded}/{len(keys)} production "
            "cache entries",
            flush=True,
        )
    return stats


def _require_maxima(max_abs) -> Mapping[str, float]:
    """Refuse a value that no replay can measure. Dropping it would keep the unit's stale scale.

    Zero is a unit whose inputs were all zero, which keeps its render-time scale by design.
    """
    for qname, value in max_abs.items():
        if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value < math.inf:
            raise ValueError(f"activation max_abs of {qname} is {value!r}, not a finite nonnegative number")
    return max_abs


def reduce_activation_max_abs(parts, *, profile=None) -> dict[str, float]:
    """The elementwise maxima of disjoint calibration parts, aliases unified last.

    A maximum is exact under any split and order. The unification runs again
    here: two siblings can be observed in different parts.
    """
    reduced: dict[str, float] = {}
    for part in parts:
        for qname, value in _require_maxima(part).items():
            reduced[qname] = max(reduced.get(qname, 0.0), float(value))
    return _unify_fused_max_abs(reduced, profile=profile)


def _microbatch_slices(calibration_data, microbatch_size, workers) -> list:
    """The calibration in at most ``workers`` contiguous parts of whole microbatches."""
    if workers < 2 or isinstance(calibration_data, Mapping) or not len(calibration_data):
        return [calibration_data]  # a mapping is one forward; an empty draw is none, at any width
    from prismaquant.stage_a_chain_split import even_ranges
    size = max(1, int(microbatch_size)) if isinstance(calibration_data, torch.Tensor) else 1
    rows = len(calibration_data)
    return [calibration_data[start:stop] for start, stop in
            even_ranges(rows, size, max(1, min(workers, -(-rows // size))))]


@torch.no_grad()
def measure_production_activation_max_abs(
    model: nn.Module,
    calibration_data,
    assignment: Mapping[str, str],
    production_weight_cache,
    *,
    profile=None,
    include_activation_quant: bool = True,
    microbatch_size: int = 1,
    preload_production_cache: bool = False,
    preload_max_bytes: int | None = None,
    preload_max_workers: int = 4,
    require_preload: bool = False,
    progress: bool = True,
    temp_parent: str | Path | None = None,
    replicas=(),
    map_fn=map,
) -> dict[str, float]:
    """Measure activation max-abs under quantized upstream weights.

    ``replicas`` are further ``(model, production_weight_cache)`` pairs, each
    on its own device: a cache's LRU has no lock, so no two share one. The
    microbatches split between the pairs, ``map_fn`` (an executor's ``map``)
    runs them together, and the maxima are reduced once each part is in, once.

    ``assignment`` must be the concrete production assignment that will be
    exported.  Candidate caches with multiple possible formats per Linear are
    intentionally not accepted here because the upstream graph would be
    ambiguous.
    """
    if production_weight_cache is None:
        raise ValueError("production_weight_cache is required for recache")
    if not assignment:
        return {}

    started = time.monotonic()
    cal_hash = calibration_data_hash(calibration_data)
    pairs = [(model, production_weight_cache), *replicas]
    if len({id(part) for pair in pairs for part in pair}) != 2 * len(pairs):
        raise ValueError("each recache replica needs its own model and its own cache")
    tmp_parent = Path(temp_parent) if temp_parent is not None else _prismaquant_temp_parent()
    tmp_parent.mkdir(parents=True, exist_ok=True)

    class FiniteCapture(PerturbedActivationCache):
        """The maxima alone. A ``max`` drops a NaN, which would then pass for a unit that was never observed."""

        def _capture(self, plan, x):
            peak = float(x.detach().abs().max())
            if not math.isfinite(peak):
                raise ValueError(f"the recache replay gave {plan.cache_names} an input whose max |x| is {peak}")
            for name in plan.cache_names:
                if peak > self.max_abs.get(name, 0.0):
                    self.max_abs[name] = peak

    @torch.no_grad()  # the grad mode is per thread
    def replay(model, cache, part):
        if preload_production_cache:
            preload_production_cache_for_assignment(
                cache,
                assignment,
                max_resident_bytes=preload_max_bytes,
                max_workers=preload_max_workers,
                require=require_preload,
                progress=progress,
            )
        with tempfile.TemporaryDirectory(
            prefix="prismaquant_recache_",
            dir=str(tmp_parent),
        ) as tmp:
            builder = FiniteCapture(
                model,
                assignment,
                tmp,
                input_rows=0,
                cal_hash=cal_hash,
                profile=profile,
                production_weight_cache=cache,
                include_activation_quant=include_activation_quant,
            )
            try:
                builder.install()
                for args, kwargs in iter_calibration_forwards(
                    part,
                    _model_device(model),
                    microbatch_size=microbatch_size,
                ):
                    call_kwargs = dict(kwargs)
                    call_kwargs.setdefault("use_cache", False)
                    try:
                        model(*args, **call_kwargs)
                    except TypeError:
                        model(*args, **kwargs)
            finally:
                builder.remove()
            return dict(builder.max_abs)

    # An executor's map can raise while a peer still owns hooks on its model.
    changed, active, closed = Condition(), 0, False

    def run(item):
        nonlocal active
        with changed:
            if closed:
                return
            active += 1
        try:
            return item[0], replay(*item[1], item[2])
        finally:
            with changed:
                active -= 1
                changed.notify_all()

    parts = _microbatch_slices(calibration_data, microbatch_size, len(pairs))
    try:
        results = list(map_fn(run, list(zip(range(len(parts)), pairs, parts))))
    finally:
        with changed:
            closed = True
            changed.wait_for(lambda: not active)
    if sorted(index for index, _ in results) != list(range(len(parts))):
        raise ValueError(f"the recache map returned parts {sorted(index for index, _ in results)} "
                         f"of {len(parts)}, not each of them once")
    unified = reduce_activation_max_abs((maxima for _, maxima in results), profile=profile)
    if progress:
        print(
            "[prod-recache] measured activation max_abs for "
            f"{len(unified)} Linears in {time.monotonic() - started:.1f}s",
            flush=True,
        )
    return unified


def _is_positive_finite(value: object) -> bool:
    """True for a usable activation range: export derives a scale from it."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0.0


def apply_activation_max_abs_to_cache(
    production_weight_cache,
    activation_max_abs: Mapping[str, float],
    *,
    metadata: Mapping[str, object] | None = None,
    profile=None,
) -> None:
    """Update a ProductionWeightCache with re-fitted activation ranges.

    PACKED-expert scales (3-D tensors: several projection params on ONE
    module plan) are PRESERVED from the cache, never replaced: the recache
    replay's ``_capture`` records max|module INPUT| under every param name of
    a module plan, so a packed experts module would record the hidden-state
    max for BOTH ``gate_up_proj`` and ``down_proj`` — but ``down_proj``'s
    real input is the routed post-SwiGLU intermediate, a different tensor
    entirely. The render-time per-projection scales calibrated by
    ``fill_packed_expert_cache_entries`` (routed rows, correct tensor per
    projection) are the ones the frontier's real KL validated; silently
    swapping them at recache would ship a served ``down_proj`` W4A4 input
    scale selection never measured (principle #8: export must ship the
    bytes/scales selection rode on). Per-expert-INDEXED names
    (``...experts.5.down_proj`` — plain nn.Linear modules, DSv4/MiniMax
    layouts) are NOT preserved: each is its own module plan, so the replay
    capture is the correct per-projection tensor and the re-fit is the whole
    point of this stage.

    Calibrated keys the replay does not measure (no finite positive value)
    are also PRESERVED. A value that is not finite and positive is never kept:
    export derives ``input_global_scale`` from each kept value. The replay
    runs the base causal-LM ``forward()``, which never executes the MTP head,
    so every ``mtp.*`` Linear is unobserved; deleting its scale makes export
    ship ``UNCALIBRATED_INPUT_GLOBAL_SCALE`` (#6079). Preservation compares
    recipe owners under ``profile`` (default: the cache's bound profile), so a
    previous alias of a measured owner is dropped (#6117).
    """
    from prismaquant.production_weight_cache import (
        is_packed_expert_param_qname,
        recipe_owner_name,
    )

    previous = dict(getattr(production_weight_cache, "activation_max_abs", {}) or {})
    measured = {
        str(k): float(v)
        for k, v in activation_max_abs.items()
        if _is_positive_finite(v) and not is_packed_expert_param_qname(str(k))
    }
    if profile is None:
        profile = getattr(production_weight_cache, "_recipe_cache_profile", None)
    measured_owners = {recipe_owner_name(k, profile) for k in measured}
    values = dict(measured)
    preserved_expert_scales = preserved_unobserved_scales = 0
    for key, prev in previous.items():
        key = str(key)
        if not _is_positive_finite(prev):
            continue
        if is_packed_expert_param_qname(key):
            values[key] = float(prev)
            preserved_expert_scales += 1
        elif recipe_owner_name(key, profile) not in measured_owners:
            values[key] = float(prev)
            preserved_unobserved_scales += 1
    production_weight_cache.activation_max_abs = values or None
    production_weight_cache.activation_scales = production_weight_cache.activation_max_abs
    meta = dict(getattr(production_weight_cache, "metadata", {}) or {})
    recache_meta = dict(metadata or {})
    recache_meta.setdefault("status", "applied")
    recache_meta.setdefault("n_activation_max_abs", len(values))
    if preserved_expert_scales:
        recache_meta.setdefault(
            "n_packed_expert_scales_preserved", preserved_expert_scales)
    if preserved_unobserved_scales:
        recache_meta.setdefault(
            "n_unobserved_scales_preserved", preserved_unobserved_scales)
    # Delta over the RE-FITTED subset only: preserved keys are identical by
    # construction and would dilute the summary to ~1.0 ratios.
    refit_prev = {
        str(k): float(v)
        for k, v in previous.items()
        if str(k) in measured and _is_positive_finite(v)
    }
    delta = activation_max_abs_delta_summary(refit_prev, measured)
    if delta:
        recache_meta.setdefault("activation_max_abs_delta", delta)
    meta["activation_recache"] = recache_meta
    production_weight_cache.metadata = meta


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def activation_max_abs_delta_summary(
    before: Mapping[str, float] | None,
    after: Mapping[str, float] | None,
) -> dict[str, float | int]:
    """Summarize how much re-cache moved activation ranges."""
    before = before or {}
    after = after or {}
    ratios: list[float] = []
    for qname, old in before.items():
        new = after.get(qname)
        if _is_positive_finite(old) and _is_positive_finite(new):
            ratios.append(float(new) / float(old))
    if not ratios:
        return {}

    changed_1pct = sum(abs(r - 1.0) > 0.01 for r in ratios)
    changed_5pct = sum(abs(r - 1.0) > 0.05 for r in ratios)
    return {
        "n_common": len(ratios),
        "n_before": len(before),
        "n_after": len(after),
        "ratio_min": min(ratios),
        "ratio_p05": _percentile(ratios, 0.05),
        "ratio_p50": _percentile(ratios, 0.50),
        "ratio_p95": _percentile(ratios, 0.95),
        "ratio_max": max(ratios),
        "changed_gt_1pct": changed_1pct,
        "changed_gt_5pct": changed_5pct,
    }


def assignment_digest(assignment: Mapping[str, str]) -> str:
    """Stable digest for the concrete assignment used during re-cache."""
    return DIRECT_ASCII_LAX.sha256(
        {str(k): str(v) for k, v in sorted(assignment.items())})


@torch.no_grad()
def recache_production_weight_cache(
    model: nn.Module,
    calibration_data,
    assignment: Mapping[str, str],
    production_weight_cache,
    *,
    profile=None,
    include_activation_quant: bool = True,
    microbatch_size: int = 1,
    preload_production_cache: bool = False,
    preload_max_bytes: int | None = None,
    preload_max_workers: int = 4,
    require_preload: bool = False,
    progress: bool = True,
    write_sidecar: bool = True,
    temp_parent: str | Path | None = None,
    max_abs: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Measure and apply production-faithful activation max-abs values.

    ``max_abs`` are maxima that range rows measured (:func:`join_max_abs_parts`); nothing is replayed then.
    """
    max_abs = dict(_require_maxima(max_abs)) if max_abs is not None else measure_production_activation_max_abs(
        model,
        calibration_data,
        assignment,
        production_weight_cache,
        profile=profile,
        include_activation_quant=include_activation_quant,
        microbatch_size=microbatch_size,
        preload_production_cache=preload_production_cache,
        preload_max_bytes=preload_max_bytes,
        preload_max_workers=preload_max_workers,
        require_preload=require_preload,
        progress=progress,
        temp_parent=temp_parent,
    )
    apply_activation_max_abs_to_cache(
        production_weight_cache,
        max_abs,
        profile=profile,
        metadata={
            "include_activation_quant": bool(include_activation_quant),
            "microbatch_size": int(microbatch_size),
            "assignment_sha256": assignment_digest(assignment),
            "assignment_entries": int(len(assignment)),
        },
    )
    cache_dir = getattr(production_weight_cache, "cache_dir", None)
    if write_sidecar and cache_dir:
        sidecar = Path(cache_dir) / "activation_max_abs.json"
        # Write the APPLIED scales (post packed-expert preservation), not the
        # raw replay captures — the raw dict carries the wrong-tensor
        # module-input max under packed down_proj names, and a later
        # shard-resume rebuild merges this sidecar back into the cache
        # wholesale ("sidecar wins"). Persisting the rejected values would
        # re-open the exact resurrection path the apply step closes.
        applied = dict(
            getattr(production_weight_cache, "activation_max_abs", {}) or {})
        atomic_write_bytes(
            sidecar,
            INSERTION_ASCII_INDENT2_LAX.text(applied).encode("utf-8"),
        )
        delta = (
            getattr(production_weight_cache, "metadata", {}) or {}
        ).get("activation_recache", {}).get("activation_max_abs_delta")
        if delta:
            delta_sidecar = Path(cache_dir) / "activation_max_abs_delta.json"
            delta_sidecar.write_text(INSERTION_ASCII_INDENT2_LAX.text(delta))
            if progress:
                print(
                    "[prod-recache] activation max_abs after/before "
                    f"ratio p50={delta['ratio_p50']:.4g} "
                    f"p95={delta['ratio_p95']:.4g} "
                    f"max={delta['ratio_max']:.4g}; "
                    f"moved>5%={delta['changed_gt_5pct']}/{delta['n_common']}",
                    flush=True,
                )
    return max_abs


#: v2 seals its own content: the recache's identity, the sample range, the maxima and the runtime.
MAX_ABS_PART_SCHEMA = "prismaquant.production_recache.max_abs_part.v2"


def recache_runtime(device) -> dict:
    """What ran a part's forward. The parts of one recache run on one runtime."""
    import transformers

    device = torch.device(device)
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)}


def write_max_abs_part(path, *, identity, samples, max_abs, runtime) -> None:
    """Publish one range row's maxima, bound to its range and its recache by a digest of the whole part."""
    body = {"schema": MAX_ABS_PART_SCHEMA, "identity": identity, "runtime": runtime,
            "samples": list(samples), "max_abs": dict(_require_maxima(max_abs))}
    atomic_write_bytes(Path(path), INSERTION_ASCII_INDENT2_LAX.text(
        {**body, "part_sha256": DIRECT_ASCII_STRICT.sha256(body)}).encode())


def _read_max_abs_part(path) -> dict:
    """One part from one read of its file, which must reproduce its own digest."""
    document = json.loads(Path(path).read_bytes())
    if (not isinstance(document, dict) or document.get("schema") != MAX_ABS_PART_SCHEMA
            or document.keys() != {"schema", "identity", "runtime", "samples", "max_abs", "part_sha256"}):
        raise ValueError(f"{path} is not a {MAX_ABS_PART_SCHEMA} document")
    _require_maxima(document["max_abs"])
    if DIRECT_ASCII_STRICT.sha256(
            {key: value for key, value in document.items() if key != "part_sha256"}) != document["part_sha256"]:
        raise ValueError(f"{path} does not seal its own content")
    return document


def join_max_abs_parts(paths, *, identity, profile=None) -> dict[str, float]:
    """Reduce the range rows' maxima; each part names this recache and the ranges tile its calibration."""
    from prismaquant.dev_mode import seal_check
    from prismaquant.stage_a_chain_split import check_ranges, require_whole_plane

    paths = tuple(paths)
    documents = [_read_max_abs_part(path) for path in paths]
    for path, document in zip(paths, documents):
        if document["identity"] != identity:
            raise ValueError(f"{path} is a part of another recache")
        seal_check("recache part runtime", documents[0]["runtime"], document["runtime"], where=str(path),
                   refusal=lambda: ValueError(f"{path} ran on another runtime than {paths[0]}"))
    ranges = [document["samples"] for document in documents]
    check_ranges(ranges, n_batches=identity["samples"], group_size=identity["microbatch_size"], where="the recache's")
    require_whole_plane(ranges, n_batches=identity["samples"])
    return reduce_activation_max_abs((document["max_abs"] for document in documents), profile=profile)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-fit ProductionWeightCache activation scales under "
        "quantized upstream weights."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer-config", required=True)
    parser.add_argument("--production-weight-cache", required=True)
    parser.add_argument("--raw-index-sha256")
    parser.add_argument("--render-levers-sha256")
    parser.add_argument("--max-act-rows", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir-override", default=None)
    parser.add_argument("--production-cache-lru-gb", type=float, default=64.0)
    parser.add_argument(
        "--dataset",
        default="/home/rob/dq-runs/calibration/diverse-v1.jsonl",
    )
    parser.add_argument("--n-calib-samples", type=int, default=8)
    parser.add_argument("--calib-seqlen", type=int, default=2048)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--work-root", default=None)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument(
        "--production-cache-prefetch",
        choices=("auto", "off", "require"),
        default="require",
        help="Preload assignment-required rendered weights before replay. "
             "'auto' preloads only when they fit the LRU/resident budget; "
             "'require' fails instead of allowing an NVMe-bound replay.",
    )
    parser.add_argument("--production-cache-prefetch-workers", type=int, default=4)
    parser.add_argument(
        "--no-activation-quant",
        action="store_true",
        help="Measure ranges with production weights installed but without "
        "activation quantization in the replay hooks.",
    )
    parser.add_argument(
        "--no-write-sidecar",
        action="store_true",
        help="Do not update activation_max_abs sidecars in the production "
             "cache directory. Use when reusing a shared source cache for "
             "an ablation or smoke run.",
    )
    parts = parser.add_mutually_exclusive_group()
    parts.add_argument("--sample-range", metavar="A:B",
                       help="Replay only calibration samples [a, b), whole microbatches, and write "
                            "their maxima to --output as a part. The cache does not change.")
    parts.add_argument("--max-abs-parts", nargs="+",
                       help="Apply the maxima of range rows that tile the calibration; no replay and no GPU.")
    args = parser.parse_args(argv)
    if args.microbatch_size < 1:
        parser.error("--microbatch-size needs at least 1")
    if args.sample_range is not None:
        from prismaquant.stage_a_chain_split import ChainSplitRefused, parse_ranges
        try:
            args.sample_range, = parse_ranges(args.sample_range)
        except (ChainSplitRefused, ValueError):
            parser.error("--sample-range is one A:B")

    from transformers import AutoTokenizer

    from prismaquant.calibration_data import _dtype_from_name
    from prismaquant.model_profiles import detect_profile_with_warning
    from prismaquant.perturbed_x_cache import load_text_model_under_work_root
    from prismaquant.calibration_data import load_calibration

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    from prismaquant.streamed_model_identity import read_production_cache_index, require_render_files_unchanged

    cache, raw_digest = read_production_cache_index(
        args.production_weight_cache, expected_sha256=args.raw_index_sha256)
    render_digest = DIRECT_UTF8_STRICT.sha256(cache.levers)
    if ((args.render_levers_sha256 is not None and args.render_levers_sha256 != render_digest)
            or (args.max_act_rows is not None and args.max_act_rows != (cache.metadata or {}).get("max_act_rows"))):
        raise ValueError("raw production cache differs from the requested render")

    work_root = Path(args.work_root) if args.work_root else output.parent / "recache_work"
    work_root.mkdir(parents=True, exist_ok=True)
    dtype = _dtype_from_name(args.dtype)
    from prismaquant.streamed_model_identity import (
        build_source_model_binding, resolve_source_checkpoint_path,
    )

    args.model = str(resolve_source_checkpoint_path(args.model))
    cache.require_source_binding(
        build_source_model_binding(
            args.model, dtype=dtype,
            digest_cache_path=work_root / "source_identity_cache.json",
        ),
        where="production_recache attachment",
    )
    if args.cache_dir_override:
        cache.relocate(args.cache_dir_override)
    if args.production_cache_lru_gb > 0 and hasattr(cache, "enable_lru"):
        cache.enable_lru(int(float(args.production_cache_lru_gb) * 1024**3))
    model = None
    if not args.max_abs_parts:
        from prismaquant.gpu_guard import require_cuda_hot_path

        require_cuda_hot_path("production_recache", args.device)
        if args.device_map not in (None, "cuda"):
            raise RuntimeError(
                "production_recache requires a CUDA-resident model. CPU/offload "
                f"device_map={args.device_map!r} is not allowed."
            )
        model = load_text_model_under_work_root(
            args.model,
            device=args.device,
            dtype=dtype,
            work_root=work_root,
            device_map=args.device_map,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=Path(args.model).exists(),
    )
    calib_ids = load_calibration(
        tokenizer,
        args.dataset,
        args.n_calib_samples,
        args.calib_seqlen,
    )
    assignment = _load_assignment(args.layer_config)
    profile = detect_profile_with_warning(
        args.model,
        entrypoint="production-recache",
    )
    cache.bind_recipe_names(profile)
    _, missing = cache.assignment_keys(assignment, include_packed_experts=True)
    if missing:
        raise ValueError(f"raw production cache has no render for {missing[0]}")
    observed = {}
    renders = cache.assignment_file_digests(assignment, observed)
    cache.bind_render_file_reads(observed)
    # Per-expert-on-disk MoE loaded via a text-only modeling class leaves the
    # packed experts zero-initialized (from_pretrained can't pack them); restore
    # from source so the activation max-abs recapture (incl. the down_proj input
    # scale) reflects the real routed-expert output. No-op if already loaded.
    from .layer_streaming import fill_packed_experts_from_source
    if model is not None:
        fill_packed_experts_from_source(model, args.model, profile, progress=True)
    identity = {
        "raw_index_sha256": raw_digest,
        "render_levers_sha256": render_digest, "render_files": renders,
        "assignment_sha256": assignment_digest(assignment),
        "calibration": calibration_data_hash(calib_ids), "samples": len(calib_ids),
        "microbatch_size": args.microbatch_size, "dtype": args.dtype,
        "include_activation_quant": not args.no_activation_quant,
    }
    identity = json.loads(DIRECT_ASCII_LAX.text(identity))
    replay = dict(
        profile=profile,
        include_activation_quant=not args.no_activation_quant,
        microbatch_size=args.microbatch_size,
        preload_production_cache=args.production_cache_prefetch != "off",
        preload_max_bytes=(
            getattr(cache, "_lru_max_bytes", 0) or None
        ),
        preload_max_workers=args.production_cache_prefetch_workers,
        require_preload=args.production_cache_prefetch == "require",
        progress=True,
        temp_parent=work_root,
    )
    if args.sample_range:
        from prismaquant.stage_a_chain_split import check_ranges
        check_ranges([args.sample_range], n_batches=len(calib_ids),
                     group_size=args.microbatch_size, where="the recache part's")
        start, stop = args.sample_range
        part = measure_production_activation_max_abs(model, calib_ids[start:stop], assignment, cache, **replay)
        require_render_files_unchanged(observed)
        write_max_abs_part(output, identity=identity, samples=args.sample_range, max_abs=part,
                           runtime=recache_runtime(args.device))
        print(f"[prod-recache] wrote part {start}:{stop} of {len(calib_ids)} samples to {output}", flush=True)
        return 0
    max_abs = recache_production_weight_cache(
        model,
        calib_ids,
        assignment,
        cache,
        **replay,
        write_sidecar=not args.no_write_sidecar,
        max_abs=(join_max_abs_parts(args.max_abs_parts, identity=identity, profile=profile)
                 if args.max_abs_parts else None),
    )
    compacted = (
        cache.compact_for_pickle()
        if hasattr(cache, "compact_for_pickle")
        else 0
    )
    if compacted:
        print(
            f"[prod-recache] compacted {compacted} resident cache tensors "
            "back to path references before writing",
            flush=True,
        )
    require_render_files_unchanged(observed)
    cache.metadata["activation_recache"].update(
        raw_index_sha256=raw_digest, render_levers_sha256=render_digest, render_files=renders)
    atomic_write_bytes(output, pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL))
    print(
        f"[prod-recache] wrote {output} with {len(max_abs)} activation scales",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
