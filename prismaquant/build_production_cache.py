"""Build a production-faithful δw cache for a model checkpoint.

Renders W_tilde[name, fmt] using the export pipeline's activation-aware
passes (GPTQ damp-sweep + scale_sweep on NVFP4; GPTQ damp-sweep on
FP8_DYNAMIC/FP8_E4M3; explicit MX formats only when requested; passthrough
on BF16) and saves a pickle that
PerturbedActivationCache can load via ``production_weight_cache=...``.

By default this standalone CLI renders the explicit ``--formats`` menu for
all quantizable Linears. Pipeline callers should pass ``--render-scope
assignment --render-layer-config layer_config.json`` to render only the
concrete non-BF16 entries the export assignment will consume.

This CLI is GPU-or-bust and refuses CPU execution.

Usage:

    python -m prismaquant.build_production_cache \\
        --model /path/to/model \\
        --output /work/production_cache.pkl \\
        --formats NVFP4 \\
        --n-calib-samples 8 \\
        --calib-seqlen 256

The output pickle is a ``ProductionWeightCache`` keyed by
``(qname, fmt_canonical)``. Payloads are either resident tensors or references
into the configured streaming cache directory.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn

from prismaquant.build_rtn_cache import (
    iter_quantizable_tensors,
    stage_multimodal,
    staged_causal_lm_key_mapping,
)
from prismaquant.calibration_data import (
    _dtype_from_name,
    load_wikitext_calibration_windowed,
)
from prismaquant.gpu_guard import require_cuda_hot_path
from prismaquant.model_profiles import detect_profile_with_warning
from prismaquant.mtp_production_cache import (
    fill_profile_mtp_production_cache,
)
from prismaquant.perturbed_x_cache import calibration_data_hash
from prismaquant.layer_config import canonicalize_assignment, layer_config_entries
from prismaquant.tessera_serving_scope import recipe_serving_metadata
from prismaquant.production_weight_cache import (
    canonical_cache_candidate, _resolve_production_render_levers,
    fill_production_weight_cache, _load_col_weights,
)
from prismaquant.calibration_data import load_calibration
from prismaquant.streamed_model_identity import (
    build_source_model_binding,
    resolve_source_checkpoint_path,
)


def render_levers(enable, disable):
    return _resolve_production_render_levers({
        name.strip(): enabled for group, enabled in ((enable, True), (disable, False))
        for name in group.split(",") if name.strip()
    })


def _model_has_packed_experts(model: nn.Module, profile) -> bool:
    from prismaquant.probe_inventory import (
        is_packed_experts_module as _is_packed_experts_module,
    )
    return any(
        _is_packed_experts_module(m, profile)
        for _, m in model.named_modules()
    )


def render_format_menu_packed_experts(
    cache,
    model: nn.Module,
    calib_ids,
    formats,
    *,
    profile,
    cache_dir=None,
    module_token_budget: int = 32768,
    render_mode: str = "batched",
    include_qnames: Sequence[str] | None = None,
    gate_calib_ids=None,
    gate_token_budget=None,
) -> dict:
    """Eagerly render packed-MoE experts for a format-menu frontier cache.

    Format-menu builds have no single assignment, but the validated frontier
    must be able to SELECT each expert's format by real KL, so render packed
    experts into the shared cache at the cheap rung real-KL actually picks
    under the route-flip floor — NVFP4 (batched, fast); BF16 is passthrough
    (no render). FP8 experts are rendered LAZILY per-Pareto-point in
    validate_assignments_kl (M4): FP8 is Pareto-dominated on routed experts,
    so eager-rendering all packed tensors at FP8 (~64 GB / ~1 hr, no batched
    path) is wasted — keep FP8 on the menu and render only the rare point
    that proposes it.

    Returns the merged coverage dict (also merged into
    ``cache.metadata['packed_expert_coverage']``).
    """
    from prismaquant.production_weight_cache import (
        fill_packed_expert_cache_entries,
    )
    from prismaquant import format_registry as _fr

    eager_fmts = [
        f for f in formats
        if _fr.canonical_format_name(str(f)) == "NVFP4"
    ]
    merged: dict = {}
    if not eager_fmts:
        print(
            "[build-prod-cache] WARNING: packed-MoE experts present but "
            "no NVFP4 in the format menu; experts not pre-rendered — "
            "frontier real-KL expert selection unavailable.",
            flush=True,
        )
        return merged
    for ef in eager_fmts:
        cov = fill_packed_expert_cache_entries(
            cache, model, calib_ids,
            force_format=ef,
            gate_calib_ids=gate_calib_ids,
            gate_token_budget=gate_token_budget,
            include_qnames=include_qnames,
            levers=cache.levers,
            profile=profile,
            cache_dir=cache_dir,
            module_token_budget=module_token_budget,
            render_mode=render_mode,
        )
        if cov:
            merged.update(cov)
    if merged:
        if cache.metadata is None:
            cache.metadata = {}
        cache.metadata.setdefault(
            "packed_expert_coverage", {}).update(merged)
    return merged


def _cache_recipe_intake(path, render_scope):
    payload = json.loads(Path(path).read_bytes()) if path else {}
    meta = recipe_serving_metadata(payload, where=str(path))
    entries = (canonicalize_assignment(layer_config_entries(payload, where=str(path)))
               if path and render_scope == "assignment" else None)
    return entries, meta


def _cache_head_formats(model_path, profile, meta, assignment, *, formats=()):
    from prismaquant import format_registry as fr

    return fr.output_head_formats(
        model_path, profile, tessera_scope=meta.get("tessera_serving_scope"),
        assignment=assignment, requested_formats=formats,
        **({"export_container": meta["export_container"]} if "export_container" in meta else {}),
    )


def validate_render_assignment_cache_coverage(cache, render_assignment) -> None:
    """Fail if a production render assignment has any uncached non-BF16 entry.

    ``ProductionWeightCache.assignment_keys`` intentionally exempts packed
    expert names for downstream prefetch callers that may run without a packed
    render cache. Build-side validation is stricter: after
    ``fill_packed_expert_cache_entries`` runs, every concrete non-BF16
    assignment entry must be present or the export would fall back/raise later.
    """
    from prismaquant import format_registry as fr

    missing: list[tuple[str, str]] = []
    for qname, fmt in (render_assignment or {}).items():
        fmt_canon = fr.canonical_format_name(str(fmt))
        if fmt_canon == "BF16":
            continue
        if cache.resolve_key(str(qname), fmt_canon) is None:
            missing.append((str(qname), fmt_canon))
    failed = list((cache.failed or {}).keys())
    if missing or failed:
        samples = missing[:5] + failed[:5]
        raise RuntimeError(
            f"ProductionWeightCache assignment coverage failure: "
            f"{len(missing)} misses, {len(failed)} failed "
            f"renders; sample={samples}"
        )


def _filter_assignment_to_include_qnames(
    render_assignment,
    include_qnames: Sequence[str] | None,
) -> dict[str, str]:
    """Project assignment coverage onto the exact rendered stripe."""
    if include_qnames is None:
        return dict(render_assignment or {})
    allowed = {str(qname) for qname in include_qnames}
    return {
        str(qname): fmt
        for qname, fmt in (render_assignment or {}).items()
        if str(qname) in allowed
    }


def _load_cache_calibration(tokenizer, args) -> torch.Tensor:
    if args.dataset:
        return load_calibration(
            tokenizer,
            args.dataset,
            args.n_calib_samples,
            args.calib_seqlen,
            calib_seed=args.calib_seed,
        )
    return load_wikitext_calibration_windowed(
        tokenizer,
        args.n_calib_samples,
        args.calib_seqlen,
        split=args.calib_split,
        seed=args.calib_seed,
    )


def _read_include_qnames(path) -> list[str] | None:
    if not path:
        return None
    return [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def _run_streaming(args, formats, levers, dtype) -> int:
    """Streaming per-layer render path for models too large to load whole.

    No whole-model from_pretrained and no calibration forward: dense + packed
    activations come from the probe's --activation-cache-dir, and each decoder
    layer is materialized on demand through the streaming model.
    """
    from prismaquant.streaming_production_cache import (
        _layer_index_of,
        fill_production_weight_cache_streaming,
    )
    layer_config = args.render_layer_config
    if args.render_scope != "assignment":
        # The transient, score-only streamed format menu served only the
        # retired codebook lane (archived 2026-09-25, #1304).
        print(
            "[build-prod-cache] FAIL: --streaming supports only "
            "--render-scope assignment",
            flush=True,
        )
        return 2
    if not layer_config:
        print(
            "[build-prod-cache] FAIL: --streaming requires "
            "--render-layer-config for --render-scope assignment",
            flush=True,
        )
        return 2
    if not args.cache_dir:
        print(
            "[build-prod-cache] FAIL: --streaming requires --cache-dir "
            "(the streamed cache is disk-backed; peak memory is one layer)",
            flush=True,
        )
        return 2
    if not args.activation_cache_dir:
        print(
            "[build-prod-cache] FAIL: --streaming requires "
            "--activation-cache-dir (the probe's per-Linear activation cache)",
            flush=True,
        )
        return 2

    render_assignment, serving_metadata = _cache_recipe_intake(layer_config, args.render_scope)
    device = require_cuda_hot_path("build_production_cache")
    print(f"[build-prod-cache] streaming device={device}", flush=True)

    non_bf16 = sum(
        1 for fmt in render_assignment.values()
        if str(fmt).strip().upper() != "BF16"
    )
    print(
        f"[build-prod-cache] streaming assignment render scope: "
        f"{non_bf16} non-BF16 entries from {layer_config}",
        flush=True,
    )
    render_formats = list(formats) + list(render_assignment.values())
    col_weights = _load_col_weights(args.col_weights, render_formats)

    # Streaming consumes a probe activation cache instead of replaying the
    # calibration forward, but its pair stamps still bind the exact token
    # corpus. Tokenization is cheap and ensures selected-assignment rerender
    # cannot silently use a different calibration contract.
    from transformers import AutoTokenizer

    local_only = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=local_only,
    )
    calib_ids = _load_cache_calibration(tokenizer, args)
    calib_hash = calibration_data_hash(calib_ids)

    include_qnames = _read_include_qnames(args.include_qnames_file)
    if include_qnames is not None and not include_qnames:
        print(
            "[build-prod-cache] FAIL: --include-qnames-file contains no "
            "qnames",
            flush=True,
        )
        return 2

    profile = detect_profile_with_warning(args.model, entrypoint="build-prod-cache/mtp")
    if args.layer_range is not None:
        if profile is None:
            print("[build-prod-cache] FAIL: --layer-range needs a model profile: it names the body layers",
                  flush=True)
            return 2
        start, stop = args.layer_range
        prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
        include_qnames = [
            name for name in (include_qnames if include_qnames is not None else render_assignment)
            if ((index := _layer_index_of(name, prefix)) is None and start == 0)
            or (index is not None and start <= index < stop)
        ]

    skip_tokens = (
        list(args.skip_qnames) if args.skip_qnames is not None else None
    )
    t0 = time.monotonic()
    cache = fill_production_weight_cache_streaming(
        args.model,
        render_assignment=render_assignment,
        activation_cache_dir=args.activation_cache_dir,
        formats=formats,
        levers=levers,
        cache_dir=args.cache_dir,
        device=device,
        dtype=dtype,
        skip_tokens=skip_tokens,
        head_formats=_cache_head_formats(args.model, profile, serving_metadata, render_assignment),
        expert_render_mode=args.expert_render_mode,
        expert_module_token_budget=args.expert_token_budget,
        col_weights=col_weights,
        render_scope=args.render_scope,
        calibration_hash=calib_hash,
        max_act_rows=args.max_act_rows,
        include_qnames=include_qnames,
        layer_range=args.layer_range,
    )
    fill_profile_mtp_production_cache(
        cache,
        args.model,
        profile=profile,
        activation_cache_dir=args.activation_cache_dir,
        formats=formats,
        render_assignment=render_assignment,
        cache_dir=args.cache_dir,
        device=device,
        dtype=dtype,
        max_act_rows=args.max_act_rows,
        include_qnames=include_qnames,
        col_weights=col_weights,
    )
    return _publish_cache(cache, args, time.monotonic() - t0, render_assignment, include_qnames)


def layer_interval_rows(argv, *, num_layers, workers, rendered=None) -> list[dict]:
    """The streaming build ``argv`` as rows over contiguous layer intervals that tile the model.

    Each row reads the same activation cache and writes a private bundle beside
    the build's ``--output``. Only the row that starts at layer 0 owns the root
    and auxiliary entries. ``union_production_cache`` then verifies the bundles
    and publishes the one complete index; it refuses a missing or repeated entry.

    ``rendered`` names the layers with an entry to render, layer 0 standing for
    the root and auxiliary entries too; ``None`` is every layer. The union
    accepts no empty bundle, so an interval without one joins its neighbor. It
    also needs two bundles, so a lone interval is the build itself: it keeps
    ``--output`` and has no manifest to union.
    """
    from prismaquant.stage_a_chain_split import even_ranges

    owned = argparse.ArgumentParser(add_help=False)  # abbreviations too, as the caller's parser took them
    for flag in ("--output", "--cache-dir", "--layer-range", "--layer-intervals"):
        owned.add_argument(flag)
    paths, shared = owned.parse_known_args(argv)

    def empty(start, stop):
        return rendered is not None and not any(start <= layer < stop for layer in rendered)

    intervals = []
    for start, stop in even_ranges(num_layers, 1, min(workers, num_layers)):
        if intervals and (empty(start, stop) or empty(*intervals[-1])):
            intervals[-1][1] = stop
        else:
            intervals.append([start, stop])
    root = Path(paths.output + ".intervals")
    if len(intervals) == 1:
        return [{"shard_id": "whole", "layers": intervals[0], "manifest": None,
                 "argv": [*shared, "--output", paths.output, "--cache-dir", paths.cache_dir or str(root / "cache")]}]
    rows = []
    for start, stop in intervals:
        bundle = root / f"layers-{start:03d}-{stop:03d}"
        rows.append({"shard_id": bundle.name, "layers": [start, stop], "manifest": str(bundle / "manifest.json"),
                     "argv": [*shared, "--layer-range", f"{start}:{stop}", "--output", str(bundle / "cache.pkl"),
                              "--cache-dir", str(bundle / "cache")]})
    return rows


def _layer_interval_plan(args, argv) -> list[dict]:
    """:func:`layer_interval_rows` for the parsed build, over the layers its recipe renders."""
    from prismaquant.streaming_production_cache import _layer_index_of, _nonbf16_assignment

    source = resolve_source_checkpoint_path(args.model)
    config = json.loads((Path(source) / "config.json").read_bytes())
    profile = detect_profile_with_warning(str(source), entrypoint="build-prod-cache/intervals")
    if profile is None:
        raise ValueError("--layer-intervals needs a model profile: it names the body layers")
    prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
    assignment, _meta = _cache_recipe_intake(args.render_layer_config, args.render_scope)
    selected = _filter_assignment_to_include_qnames(assignment, _read_include_qnames(args.include_qnames_file))
    return layer_interval_rows(
        argv, workers=args.layer_intervals, num_layers=config.get("text_config", config)["num_hidden_layers"],
        rendered={_layer_index_of(name, prefix) or 0 for name in _nonbf16_assignment(selected)})


def _publish_cache(cache, args, elapsed, assignment, include_qnames, *, qnames=None, formats=None):
    cache.metadata["max_act_rows"] = args.max_act_rows
    try:
        if assignment is not None:
            selected = _filter_assignment_to_include_qnames(assignment, include_qnames)
            validate_render_assignment_cache_coverage(cache, selected)
        else:
            cache.validate_coverage(qnames, formats)
    except RuntimeError as error:
        if not args.allow_incomplete:
            print(f"[build-prod-cache] FAIL: {error}", flush=True)
            return 2
        print(f"[build-prod-cache] WARNING: --allow-incomplete: {error}", flush=True)
    else:
        print("[build-prod-cache] coverage check passed", flush=True)

    compacted = cache.compact_for_pickle()
    if compacted:
        print(f"[build-prod-cache] compacted {compacted} resident cache tensors", flush=True)
    output = Path(args.output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        index = Path(tmp) / output.name
        with index.open("wb") as fh:
            pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
        index.replace(output)
    print(f"[build-prod-cache] wrote {len(cache)} entries to {output} ({elapsed:.1f}s)", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    p = argparse.ArgumentParser(description="Build production δw cache")
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--formats",
        default="NVFP4",
        help="Comma-separated formats to render. FP8_DYNAMIC is accepted "
        "as an alias for FP8_E4M3 and uses GPTQ damp-sweep. MXFP8/E5M2 "
        "are explicit opt-in research/legacy formats.",
    )
    p.add_argument(
        "--render-scope",
        choices=("format-menu", "assignment"),
        default="format-menu",
        help="format-menu renders every requested format for every eligible "
        "Linear. assignment renders only the concrete non-BF16 entries from "
        "--render-layer-config. The pipeline defaults to assignment to avoid "
        "wasting compute on unused cache entries.",
    )
    p.add_argument(
        "--render-layer-config",
        default=None,
        help="Concrete layer_config.json assignment used when "
        "--render-scope=assignment. Non-BF16 entries are rendered exactly; "
        "BF16 entries are ignored because they do not need cache weights.",
    )
    p.add_argument("--n-calib-samples", type=int, default=8)
    p.add_argument("--calib-seqlen", type=int, default=256)
    p.add_argument("--calib-split", default="train")
    p.add_argument("--calib-seed", type=int, default=42)
    p.add_argument(
        "--dataset",
        default=None,
        help="Optional calibration source accepted by sensitivity_probe "
        "(HF dataset id, .jsonl, or .txt). When omitted, preserves the "
        "historical wikitext-2 windowed loader.",
    )
    p.add_argument(
        "--expert-gate-dataset",
        default=None,
        help="Optional corpus DISJOINT from --dataset for the packed-expert "
        "GPTQ-vs-RTN do-no-harm gate. When set, each expert's gate is judged "
        "on this corpus's routed rows (and GPTQ fits on all fit-corpus rows) "
        "instead of a same-corpus held-out slice — a same-domain holdout "
        "cannot catch calibration-domain overfit (the 2026-06-09 35B served "
        "inversion). Same source formats as --dataset.",
    )
    p.add_argument(
        "--expert-gate-samples", type=int, default=None,
        help="Sample count for --expert-gate-dataset (default: --n-calib-samples).",
    )
    p.add_argument(
        "--expert-gate-seqlen", type=int, default=None,
        help="Sequence length for --expert-gate-dataset (default: --calib-seqlen).",
    )
    p.add_argument(
        "--expert-token-budget", type=int, default=32768,
        help="Per-module reservoir budget (tokens) for packed-expert GPTQ "
        "fit activations. CPU-resident, but on unified-memory hosts it still "
        "consumes the shared pool: budget × hidden × 4B × n_modules.",
    )
    p.add_argument(
        "--expert-gate-token-budget", type=int, default=None,
        help="Per-module reservoir budget for the cross-domain gate corpus "
        "(default: --expert-token-budget). The gate only judges (needs "
        "~eval_rows_per_expert routed rows/expert), so this can be much "
        "smaller than the fit budget.",
    )
    p.add_argument(
        "--expert-render-mode", default="batched",
        choices=["batched", "per_expert"],
        help="Packed-expert render path. 'batched' vectorizes GPTQ across "
        "experts (fixed damp, no JSO/act-order; ~13 min/35B). 'per_expert' "
        "runs every expert through render_production_weight — the IDENTICAL "
        "GPTQ+damp_sweep+act_order+JSO stack dense Linears get (production "
        "homogeneity; ~16h/35B).",
    )
    p.add_argument(
        "--render-packed-experts", action="store_true",
        help="Format-menu builds only: eagerly render packed-MoE experts at "
        "the NVFP4 rung so the validated frontier can SELECT expert formats "
        "by real KL (M4). Pass this for the FRONTIER cache build; leave it "
        "off for render-score cost caches, whose expert renders would have "
        "no consumer (~60 GB and hours wasted on a 35B). Assignment-scope "
        "builds render experts from the assignment regardless of this flag.",
    )
    p.add_argument("--dtype", default="bf16")
    p.add_argument(
        "--max-act-rows",
        type=int,
        default=512,
        help="Max activation rows kept per Linear for GPTQ covariance. "
        "GPTQ is O(in_features^2); rows just need to span the input "
        "subspace well.",
    )
    p.add_argument(
        "--enable",
        default="gptq,static_act_order,joint_scale_opt",
        help="Comma-separated levers to enable. Currently honored: "
        "{none, gptq, static_act_order, joint_scale_opt}. "
        "Use none for RTN-only rendering with no local production levers. "
        "Default `gptq,static_act_order,joint_scale_opt` ships GPTQ "
        "(with the always-on per-Linear damp sweep), static activation "
        "ordering where the format supports it, plus JSO. FP8_DYNAMIC "
        "uses GPTQ damp-sweep; static activation ordering and JSO are "
        "ignored for FP8 because its served representation is per-row "
        "scaled FP8 dynamic. "
        "scale_sweep regresses end-to-end KL on Qwen3-4B and was dropped "
        "from defaults 2026-05-15. "
        "Joint NVFP4 sibling globals + calibrated input_global_scale are "
        "computed unconditionally when NVFP4 is in the format menu. "
        "static_act_order applies to production microscaling GPTQ formats "
        "(NVFP4, MXFP4, MXFP8); joint_scale_opt applies only to NVFP4. "
        "MXFP4/MXFP8 use the canonical E8M0 scale rule inside GPTQ when "
        "explicitly requested. "
        "NVFP4 block scaling follows PRISMAQUANT_NVFP4_SCALE_RULE.",
    )
    p.add_argument(
        "--disable",
        default="",
        help="Comma-separated levers to FORCE off (overrides defaults). "
        "Use this to run RTN-only ablations, e.g. --disable gptq,scale_sweep.",
    )
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write the cache even if validate_coverage finds missing "
        "(qname, fmt) entries.  Default: fail loudly.  Downstream "
        "consumers running with PRISMAQUANT_STRICT_PRODUCTION_CACHE=1 "
        "will refuse to use an incomplete cache anyway.",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Directory to stream per-Linear weight tensors to (one .pt "
        "per (qname, fmt)).  When set, fill peak memory is bounded by "
        "the largest single render rather than the full cache size.  "
        "The pickle becomes a small manifest; PerturbedActivationCache "
        "lazy-loads each weight on first access at hook time.  Required "
        "for arbitrarily-large models (e.g. 27B+ on a 121 GB UMA box).",
    )
    p.add_argument(
        "--skip-qnames",
        nargs="*",
        default=None,
        help="Substrings on qname components that should be EXCLUDED from "
        "the cache fill. Default: the active model profile's pinned_names. "
        "Pass --skip-qnames with no values to "
        "disable this skip.",
    )
    p.add_argument(
        "--include-qnames-file",
        default=None,
        help="Optional newline-delimited qname allowlist. After normal "
        "profile/pinned skips, only qnames in this file are rendered. Used "
        "by staged production-render cost to render FP8_DYNAMIC only for "
        "the high-error NVFP4 tail.",
    )
    p.add_argument("--layer-range", type=lambda value: tuple(map(int, value.split(":"))),
                   help="Render streamed layers [a, b). The first range also owns auxiliary entries.")
    p.add_argument("--layer-intervals", type=int, metavar="N",
                   help="Render nothing: print at most N rows of this streaming build, one per disjoint layer "
                        "interval, each with its own --output and --cache-dir. Union them with "
                        "union_production_cache. A single row is the whole build and needs no union.")
    p.add_argument(
        "--streaming",
        action="store_true",
        help="Render one decoder layer at a time on top of the streaming "
        "model (no whole-model from_pretrained) so 100B+ / 295B checkpoints "
        "fit on a 121 GB box. Supports --render-scope assignment only and "
        "retains only the selected weights. Requires --cache-dir, "
        "--activation-cache-dir and --render-layer-config.",
    )
    p.add_argument(
        "--activation-cache-dir",
        default=None,
        help="Probe activation cache directory. Streaming body renders consume "
        "its per-Linear and per-experts-module rows in place of a fresh "
        "calibration forward. Resident format-menu builds also use its MTP "
        "rows to append profile-synthesized mtp.* Linears; an explicit "
        "non-BF16 mtp.* assignment requires it.",
    )
    p.add_argument(
        "--col-weights",
        default=None,
        help="Per-input-column imatrix pickle ({qname: tensor}, e.g. "
        "artifacts/cb_col_weights.pkl) applied to the weighted-render "
        "families ONLY (GGUF k-quants) — re-vet R3. Their exporters always render weighted, so without this "
        "a cached-menu render of those formats is unfaithful to the shipped "
        "bytes (the rendering confound the lane gates were written to avoid). "
        "NVFP4/FP8/MX/BF16 renders are bit-identical with or without it.",
    )
    args = p.parse_args(argv)
    if args.layer_range is not None and (
        not args.streaming or len(args.layer_range) != 2
        or not 0 <= args.layer_range[0] < args.layer_range[1]
    ):
        p.error("--layer-range requires --streaming and 0 <= a < b, written as a:b")
    if args.layer_intervals is not None:
        if (args.layer_intervals < 1 or args.layer_range is not None or not args.streaming
                or args.render_scope != "assignment" or not args.activation_cache_dir
                or not args.render_layer_config):
            p.error("--layer-intervals splits one whole --streaming --render-scope assignment build with a "
                    "--render-layer-config and an --activation-cache-dir into at most N >= 1 rows")
        try:
            rows = _layer_interval_plan(args, sys.argv[1:] if argv is None else list(argv))
        except (OSError, KeyError, ValueError) as error:
            p.error(f"--layer-intervals cannot plan this build: {error!r}")
        for row in rows:
            print(json.dumps(row), flush=True)
        return 0

    layer_config = args.render_layer_config
    if not args.streaming:
        render_assignment, serving_metadata = _cache_recipe_intake(layer_config, args.render_scope)

    # Opt-in deterministic CUDA path. The default lever ablations on small
    # models show ~2-4% per-Linear weight variance across re-runs of the
    # same configuration, driven by non-deterministic CUDA reduction order
    # inside the GPTQ Cholesky + U-update. Enable
    # PRISMAQUANT_DETERMINISTIC=1 to force bit-reproducible builds at a
    # ~5-15% throughput cost. Required for any A/B comparison where the
    # expected gain is comparable to or smaller than the noise floor.
    if os.environ.get("PRISMAQUANT_DETERMINISTIC", "0").lower() in {"1", "true", "yes"}:
        import torch as _torch_det
        # cuBLAS workspace fix is the main lever for deterministic matmul
        # reductions; torch.use_deterministic_algorithms(True) additionally
        # forces some kernels into slow paths that produce numerically
        # different results — those differences then cascade into NaN KL
        # downstream even though per-Linear MSE looks healthy. Keep only
        # the cuBLAS workspace + seeded RNGs for now.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        _torch_det.manual_seed(int(args.calib_seed))
        if _torch_det.cuda.is_available():
            _torch_det.cuda.manual_seed_all(int(args.calib_seed))
        print(
            f"[build-prod-cache] deterministic mode ON "
            f"(CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']}, "
            f"seed={args.calib_seed}, use_deterministic_algorithms=False)",
            flush=True,
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    formats = [canonical_cache_candidate(f) for f in args.formats.split(",") if f.strip()]
    levers = render_levers(args.enable, args.disable)
    dtype = _dtype_from_name(args.dtype)
    args.model = str(resolve_source_checkpoint_path(args.model))

    if args.streaming:
        return _run_streaming(args, formats, levers, dtype)

    source_digest_cache = None
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
        source_digest_cache = Path(args.cache_dir) / "source_identity_cache.json"
    source_binding = build_source_model_binding(
        args.model, dtype=dtype, digest_cache_path=source_digest_cache,
    )
    staged, cleanup = stage_multimodal(args.model)
    device = require_cuda_hot_path("build_production_cache")
    print(f"[build-prod-cache] device={device}", flush=True)
    try:
        local_only = Path(staged).exists()
        tokenizer = AutoTokenizer.from_pretrained(
            staged, trust_remote_code=True, local_files_only=local_only,
        )
        calib_ids = _load_cache_calibration(tokenizer, args)
        load_kwargs = {
            "torch_dtype": dtype,
            "key_mapping": staged_causal_lm_key_mapping(args.model, staged),
            "trust_remote_code": True,
            "local_files_only": local_only,
            "output_loading_info": True,
        }
        if device.type == "cuda":
            load_kwargs["device_map"] = "cuda"
        native_source = "source_decode" in source_binding
        if native_source:
            from .memory_management import CaptureMemoryGuard
            from .streaming_model import load_resident_source_model

            model = load_resident_source_model(
                args.model, device=device, dtype=dtype,
                offload_folder=str((Path(args.cache_dir) if args.cache_dir
                                    else output_path.parent) / "resident-source-offload"),
                resource_check=CaptureMemoryGuard(device).check,
            )
        else:
            try:
                model, loading = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
            except ValueError as exc:
                if "requires `accelerate`" not in str(exc) and "requires accelerate" not in str(exc):
                    raise
                load_kwargs.pop("device_map", None)
                model, loading = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
                model.to(device)
            if device.type != "cuda":
                model.to(device)
        profile = detect_profile_with_warning(
            args.model,
            entrypoint="build-prod-cache",
        )
        # Per-expert-on-disk MoE loaded through a text-only modeling class
        # (e.g. qwen3_5_moe_text) whose WeightsMapper doesn't pack experts:
        # from_pretrained leaves the packed params zero. Restore them from the
        # source so activation-scale calibration (esp. the down_proj input
        # scale, derived from the expert weights) sees the real experts.
        # No-op when experts already loaded correctly.
        from .layer_streaming import fill_packed_experts_from_source
        if not native_source:
            from .source_load_contract import require_complete_pretrained_load

            missing = set(loading["missing_keys"])
            fill_packed_experts_from_source(model, args.model, profile, progress=True, missing=missing)
            require_complete_pretrained_load(dict(loading, missing_keys=missing), where="Production cache")
        model.eval()
        from .streaming_production_cache import _skip_dense_qname

        qnames: list[str] = []
        skipped: list[str] = []
        for full_name, mod, attr in iter_quantizable_tensors(model, profile):
            if attr != "weight" or not isinstance(mod, nn.Linear):
                continue
            qname = full_name[:-7] if full_name.endswith(".weight") else full_name
            if _skip_dense_qname(qname, profile, args.skip_qnames):
                skipped.append(qname)
                continue
            qnames.append(qname)
        print(
            f"[build-prod-cache] {len(qnames)} quantizable Linears, "
            f"formats={formats}, levers={sorted(levers)}",
            flush=True,
        )
        if skipped:
            print(
                f"[build-prod-cache] skipped {len(skipped)} qnames matching "
                f"{args.skip_qnames if args.skip_qnames is not None else profile.pinned_names()}: "
                f"{skipped if len(skipped) <= 5 else skipped[:5] + ['...']}",
                flush=True,
            )
        include_qnames = None
        render_only: list[str] | None = None
        if args.include_qnames_file:
            include_path = Path(args.include_qnames_file)
            allowed = {
                line.strip()
                for line in include_path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            }
            # #130: this narrows the RENDER, never the enumeration handed to
            # fill_production_weight_cache. That enumeration is the activation
            # collector's hook set, and one shared priority generator feeds
            # every hooked Linear's reservoir, so shortening it changes the
            # rows -- and the GPTQ Hessian, and the bytes. A stripe rendered
            # off a narrowed enumeration is a different artifact wearing the
            # unstriped build's name.
            render_only = [q for q in qnames if q in allowed]
            include_qnames = sorted(allowed)
            print(
                f"[build-prod-cache] include-qnames-file={include_path} "
                f"renders {len(render_only)}/{len(qnames)} qnames "
                f"(all {len(qnames)} stay hooked for row identity)",
                flush=True,
            )

        if args.render_scope == "assignment":
            if not layer_config:
                print(
                    "[build-prod-cache] FAIL: --render-scope=assignment "
                    "requires --render-layer-config",
                    flush=True,
                )
                return 2
            non_bf16 = sum(
                1 for fmt in render_assignment.values()
                if str(fmt).strip().upper() != "BF16"
            )
            print(
                f"[build-prod-cache] assignment render scope: "
                f"{non_bf16} non-BF16 entries from {layer_config}",
                flush=True,
            )
        render_formats = list(formats) + list(
            (render_assignment or {}).values()
        )
        col_weights = _load_col_weights(args.col_weights, render_formats)
        t0 = time.monotonic()
        cache = fill_production_weight_cache(
            model, calib_ids, qnames,
            formats=formats,
            render_assignment=render_assignment,
            render_qnames=render_only,
            levers=levers,
            max_act_rows=args.max_act_rows,
            cache_dir=args.cache_dir,
            recache_profile=profile,
            col_weights=col_weights,
            source_binding=source_binding,
            head_formats=_cache_head_formats(args.model, profile, serving_metadata, render_assignment, formats=formats),
        )
        # R14: stamp the calibration identity onto the cache so every artifact
        # derived from it can be checked
        # for disjointness against the selection split, instead of that
        # guarantee resting on the driver passing the right flag.
        if cache.metadata is None:
            cache.metadata = {}
        cache.metadata["calib_hash"] = calibration_data_hash(calib_ids)
        # Transformers suppresses the Qwen MTP sidecar, so it is absent from
        # the resident CausalLM graph above. Synthesize the profile module and
        # append its exact production renders from the probe's existing MTP
        # activation rows. Concrete non-BF16 MTP assignments fail closed when
        # any module/source/row/cache pair is missing; body-only legacy menu
        # builds remain unchanged when no activation cache was supplied.
        fill_profile_mtp_production_cache(
            cache,
            args.model,
            profile=profile,
            activation_cache_dir=args.activation_cache_dir,
            formats=formats,
            render_assignment=render_assignment,
            cache_dir=args.cache_dir,
            device=device,
            dtype=dtype,
            max_act_rows=args.max_act_rows,
            include_qnames=include_qnames,
            col_weights=col_weights,
        )
        packed = _model_has_packed_experts(model, profile)
        if packed and (render_assignment is not None or args.render_packed_experts):
            from prismaquant.production_weight_cache import fill_packed_expert_cache_entries

            gate = None
            cache.metadata["expert_gate"] = None
            if args.expert_gate_dataset:
                samples = args.expert_gate_samples or args.n_calib_samples
                length = args.expert_gate_seqlen or args.calib_seqlen
                gate = load_calibration(tokenizer, args.expert_gate_dataset, samples, length,
                                        calib_seed=args.calib_seed)
                cache.metadata["expert_gate"] = dict(
                    dataset=args.expert_gate_dataset, samples=samples, seqlen=length,
                    seed=args.calib_seed, calib_hash=calibration_data_hash(gate),
                    token_budget=args.expert_gate_token_budget or args.expert_token_budget)
            options = dict(profile=profile, cache_dir=args.cache_dir, include_qnames=include_qnames,
                           module_token_budget=args.expert_token_budget, render_mode=args.expert_render_mode,
                           gate_calib_ids=gate, gate_token_budget=args.expert_gate_token_budget)
            if render_assignment is None:
                render_format_menu_packed_experts(cache, model, calib_ids, formats, **options)
            else:
                cache.metadata["packed_expert_coverage"] = fill_packed_expert_cache_entries(
                    cache, model, calib_ids, render_assignment=render_assignment,
                    levers=cache.levers, col_weights=col_weights, **options)
        elif packed:
            print("[build-prod-cache] packed experts omitted from the score cache", flush=True)

        # Only the requested render set needs coverage, even if we hooked more names.
        return _publish_cache(cache, args, time.monotonic() - t0, render_assignment, include_qnames,
                              qnames=render_only if render_only is not None else qnames, formats=formats)
    finally:
        if cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
