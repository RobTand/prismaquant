"""Streaming per-layer production weight-cache fill for very large models.

Renders GPTQ/JSO production weights for a checkpoint too large to load whole
(e.g. Tencent Hy3, 295B, 192 experts/layer). Mirrors the shard-by-shard
architecture of ``incremental_measure_quant_cost``: one ``StreamingContext``
with the head (embed + rotary + lm_head) resident and every decoder layer
offloaded to disk / on meta. Each layer is installed on demand, its assigned
non-BF16 dense Linears and packed experts are rendered from the probe's
activation cache, then the layer is unloaded. Only one decoder layer is
resident at a time, so peak memory is head + one layer + working set.

The rendered ``ProductionWeightCache`` is byte-identical in SEMANTICS to the
resident ``fill_production_weight_cache`` path: same ``(qname, fmt)`` keys, the
same ``activation_max_abs`` / ``packed_expert_coverage`` / ``levers`` metadata,
and the same coverage contract — export / recache consume it unchanged.

Unlike the resident path there is no whole-model forward pass here: dense
activation rows come from the probe's per-Linear activation cache (keyed by the
canonical Linear name) and each packed-experts module's input snapshot comes
from the same cache (keyed by the experts-module name). Routing is recomputed
offline from that snapshot + the resident gate weight, exactly as the resident
packed render does.
"""
from __future__ import annotations
from .native_render_levers import NativeRenderLevers

import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

# Must be set before the cuda allocator initializes — matches the streaming
# cost path so the caching allocator doesn't hoard freed blocks on the GB10
# unified-memory pool.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn

from prismaquant.build_rtn_cache import iter_quantizable_tensors
from prismaquant.measure_quant_cost import (
    ActivationIndex,
    resolve_cost_target_name,
)
from prismaquant.production_weight_cache import (
    ProductionWeightCache,
    _canonical_json_sha256,
    _canonical_rendered_weight_tensor,
    _formats_need_static_activation_max,
    _render_base_format,
    _render_score_record,
    _render_score_record_key,
    _qualify_stored_candidate_render_score,
    _resolve_production_render_levers,
    _resolve_render_mechanism_plan,
    _store_rendered_weight_entry,
    _production_cache_git_commit,
    _production_cache_source_sha256,
    canonical_cache_candidate,
    claim_streamed_cache_directory,
    fill_packed_expert_cache_entries,
    render_production_weight,
)
from prismaquant.render_cache_paths import require_injective_cache_filenames
from prismaquant.streaming_model import _build_streaming_context


def _layer_index_of(qname: str, layers_prefix: str) -> int | None:
    """Return the decoder-layer index a qname lives under, or None (head)."""
    if not qname.startswith(layers_prefix):
        return None
    rest = qname[len(layers_prefix):]
    head = rest.split(".", 1)[0]
    return int(head) if head.isdigit() else None


def _nonbf16_assignment(render_assignment: Mapping[str, str]) -> dict[str, str]:
    """Canonicalize and drop BF16 entries (dense keys are live qnames)."""
    out: dict[str, str] = {}
    for qname, fmt in render_assignment.items():
        fmt_canon = canonical_cache_candidate(fmt)
        if fmt_canon == "BF16":
            continue
        out[str(qname)] = fmt_canon
    return out


def _skip_dense_qname(qname: str, profile, skip_tokens: Sequence[str] | None) -> bool:
    if profile is None:
        return any(token in qname.split(".") or qname.endswith("." + token) or qname == token
                   for token in skip_tokens or ())
    from .model_profiles.structure import recipe_keeps_source

    if recipe_keeps_source(qname, profile, pins=skip_tokens):
        return True
    parts = set(qname.split(".")) | set(profile.live_to_recipe_name(qname).split("."))
    return not parts.isdisjoint(skip_tokens or ())


def _eligible_dense_qname_modules(
    model: nn.Module,
    profile,
    skip_tokens: Sequence[str] | None,
    include_qnames: set[str] | None = None,
) -> dict[str, nn.Module]:
    """Map live qname -> module for every eligible dense Linear (resident
    selection semantics: same ``iter_quantizable_tensors`` + pinned-skip
    filter that ``build_production_cache`` applies)."""
    out: dict[str, nn.Module] = {}
    for full_name, mod, attr in iter_quantizable_tensors(model, profile):
        if attr != "weight" or not isinstance(mod, nn.Linear):
            continue
        qname = full_name[:-7] if full_name.endswith(".weight") else full_name
        if _skip_dense_qname(qname, profile, skip_tokens):
            continue
        if include_qnames is not None and qname not in include_qnames:
            continue
        out[qname] = mod
    return out


def _render_dense_layer(
    model: nn.Module,
    layer_dense_modules: Mapping[str, nn.Module],
    *,
    render_formats_by_qname: Mapping[str, Sequence[str]],
    act_index: ActivationIndex,
    cache: ProductionWeightCache,
    levers: Mapping[str, object],
    cache_dir_path: Path | None,
    profile,
    device: torch.device,
    render_score_records: dict[str, dict[str, object]],
    col_weights: Mapping[str, torch.Tensor] | None,
    retain_rendered: bool,
    consume_render: Callable[..., Mapping[str, object]] | None,
    max_act_rows: int,
    joint_scale_modules: Mapping[str, nn.Module] | None = None,
    declared_cold_qnames: frozenset[str] = frozenset(),
    progress: bool,
) -> int:
    """Render this layer's dense menu from the activation cache.

    Reproduces ``fill_production_weight_cache``'s per-Linear render exactly:
    joint fused-sibling NVFP4 globals (siblings are resident in the same layer),
    fused-group-unified calibrated max_abs, then
    ``render_production_weight`` per (qname, fmt) stored via the shared
    ``_store_rendered_weight_entry``, each stored fused NVFP4 entry witnessing
    its joint global, and the shard it was published as, on ``cache``.
    """
    from prismaquant.name_projection import fused_sibling_group_key
    from prismaquant.decision_units import fused_group_key
    from prismaquant.native_render_codec import compute_nvfp4_joint_global
    from prismaquant.production_weight_cache import (
        _render_levers_input_global_scale_policy,
    )

    # The recorded recipe and the A-side scale policy this stream was resolved
    # under, from the same levers the resident fill stamps (#227): the streamed
    # and resident renders must price identically, so neither may re-read the
    # environment per layer.
    render_options = NativeRenderLevers.from_record(levers)
    stream_score_policy = _render_levers_input_global_scale_policy(levers)
    if not retain_rendered and consume_render is None:
        raise ValueError(
            "a transient streamed render requires a consume_render callback"
        )
    layer_formats: dict[str, tuple[str, ...]] = {}
    for qname in layer_dense_modules:
        fmts = tuple(render_formats_by_qname.get(qname, ()))
        if fmts:
            layer_formats[qname] = fmts
    qname_to_module = {
        q: layer_dense_modules[q] for q in layer_formats
    }
    if not qname_to_module:
        return 0

    render_base_fmts = {
        _render_base_format(f)
        for fmts in layer_formats.values()
        for f in fmts
    }
    needs_nvfp4 = "NVFP4" in render_base_fmts
    needs_static_activation_max = _formats_need_static_activation_max(
        fmt for choices in layer_formats.values() for fmt in choices)
    joint_scope = (
        dict(joint_scale_modules)
        if joint_scale_modules is not None
        else qname_to_module
    )

    # Joint fused-sibling NVFP4 global (max across q/k/v or gate/up). Restricted
    # to this layer's non-BF16 dense qnames; siblings are co-resident. The
    # synthetic all-NVFP4 assignment and the recorded recipe match the resident
    # derivation and the export pre-pass, which re-derives the shipped codes
    # under this same global.
    joint_globals: dict[str, torch.Tensor] = {}
    if needs_nvfp4:
        joint_globals = compute_nvfp4_joint_global(
            model,
            {q: "NVFP4" for q in joint_scope},
            profile=profile,
            group_key=fused_sibling_group_key,
            levers=render_options,
        )

    # Per-Linear calibrated max_abs, unified (max) across fused sibling groups
    # — the resolved static activation contract owns this requirement, even
    # when no native NVFP4 weight is requested (#262). A transient request may
    # render one sibling at a time; calibrate the complete planned layer scope
    # so its scale identity does not depend on request order or batching.
    if needs_static_activation_max:
        per_qname_max_abs: dict[str, float] = {}
        for qname in joint_scope:
            canonical = resolve_cost_target_name(qname, act_index, profile)
            if canonical not in act_index:
                continue
            X, _ = act_index.load_with_row_indices(canonical)
            mx = float(X.abs().max().item())
            if mx > 0:
                per_qname_max_abs[qname] = mx
        groups: dict[str, list[str]] = defaultdict(list)
        for qname in per_qname_max_abs:
            gk = (
                fused_group_key(profile, qname)
                if profile is not None else qname
            )
            groups[gk].append(qname)
        for members in groups.values():
            shared = max(per_qname_max_abs[m] for m in members)
            for m in members:
                cache.activation_max_abs[m] = shared

    rendered = 0
    for qname, mod in qname_to_module.items():
        pending_formats = layer_formats[qname]
        weight = mod.weight.data
        canonical = resolve_cost_target_name(qname, act_index, profile)
        cold_declared = qname in declared_cold_qnames
        if canonical not in act_index and not cold_declared:
            raise RuntimeError(
                "[stream-prod-cache] no cached activations for dense Linear "
                f"{qname} (canonical={canonical}); the probe activation cache "
                "must cover every non-BF16 assignment entry — streaming render "
                "cannot fabricate the GPTQ Hessian."
            )
        if cold_declared:
            if canonical in act_index:
                raise RuntimeError(
                    f"{qname}: declared never-routed expert unexpectedly has "
                    "cached activations; refusing the cold-render exception"
                )
            X_cpu = torch.empty(
                (0, int(weight.shape[1])), dtype=torch.float32,
            )
        else:
            X_cpu, _ = act_index.load_with_row_indices(canonical)
            if max_act_rows > 0:
                X_cpu = X_cpu[:max_act_rows]
        # Activation-residency landmine: act-cache tensors are CPU-resident;
        # move to the compute device + fp32 explicitly or GPTQ silently runs
        # on CPU (and diverges from the resident render dtype).
        X = X_cpu.to(device=device, dtype=torch.float32)
        # A provenance-authorized never-routed expert has no activation rows
        # by definition.  Keep the mapping empty so the render sees no
        # activations at all; an empty matrix would look like a successfully
        # loaded (but degenerate) calibration input to downstream code.
        activations = {} if cold_declared else {qname: X}
        joint = joint_globals.get(qname)
        max_abs = cache.activation_max_abs.get(qname)
        # Export input_global_scale: MUST match the resident render loop and
        # the exporter (the igs convention is a ±14-37% served-KL knob).
        export_scale = None
        if max_abs is not None and max_abs > 0:
            from prismaquant.native_render_codec import (
                nvfp4_input_global_scale_from_max_abs,
            )
            export_scale = nvfp4_input_global_scale_from_max_abs(
                float(max_abs), policy=stream_score_policy, levers=render_options)
        by_render = defaultdict(list)
        for fmt in pending_formats:
            by_render[_render_base_format(fmt)].append(fmt)
        for render_fmt, candidates in by_render.items():
            gate_trace: list[dict[str, object]] = []
            w_dq = render_production_weight(
                weight, render_fmt,
                qname=qname,
                activations=activations,
                levers=levers,
                joint_global_real=joint,
                input_global_scale=export_scale,
                col_weights=(
                    None if col_weights is None else col_weights.get(qname)
                ),
                gate_trace=gate_trace,
            )
            w_dq = _canonical_rendered_weight_tensor(
                w_dq, weight_dtype=weight.dtype, device=device)
            for fmt in candidates:
                score_key = _render_score_record_key(qname, fmt)
                render_score = _render_score_record(
                    qname=qname,
                    fmt=fmt,
                    render_format=render_fmt,
                    reference_weight=weight,
                    rendered_weight=w_dq,
                    activations=X,
                    activation_max_abs=max_abs,
                    input_global_scale_policy=stream_score_policy,
                    levers=render_options,
                )
                render_score = _qualify_stored_candidate_render_score(
                    render_score, scored_dtype=w_dq.dtype)
                render_score_records[score_key] = render_score
                if not retain_rendered:
                    canonical_render = _canonical_rendered_weight_tensor(
                        w_dq,
                        weight_dtype=weight.dtype,
                    )
                    result = consume_render(
                        qname=qname,
                        fmt=fmt,
                        reference_weight=weight,
                        rendered_weight=canonical_render,
                        render_score=render_score,
                    )
                    del canonical_render
                    if not isinstance(result, Mapping):
                        raise TypeError(
                            "streamed render consumer must return a Mapping for "
                            f"{qname}@{fmt}, got {type(result).__name__}"
                        )
            if retain_rendered:
                shard = _store_rendered_weight_entry(
                    weights=cache.weights,
                    cache_dir_path=cache_dir_path,
                    qname=qname,
                    fmt=render_fmt,
                    tensor=w_dq,
                    weight_dtype=weight.dtype,
                )
                if joint is not None and render_fmt == "NVFP4":
                    cache.witness_nvfp4_joint_global(qname, render_fmt, joint, shard)
            rendered += len(candidates)
            del w_dq
        del X
        activations.clear()
    if progress and rendered:
        print(f"[stream-prod-cache] rendered {rendered} dense Linears",
              flush=True)
    return rendered


PRODUCTION_ANCHOR_RENDERER_IDENTITY_SCHEMA = (
    "prismaquant.streaming_production_anchor_renderer.identity.v1"
)


def validate_completed_production_anchor_identity(value, *, where):
    """Parse the renderer's complete sparse source contract without a model."""
    from .cost_stage_checkpoint import canonical_json
    from .digests import is_sha256hex
    from .streamed_model_identity import validate_streamed_model_identity

    if (not isinstance(value, Mapping)
            or value.get("schema") != PRODUCTION_ANCHOR_RENDERER_IDENTITY_SCHEMA
            or value.get("source_weight_binding") != "complete_streamed_model_content_identity"):
        raise ValueError(f"{where}: missing production-anchor source identity")
    validate_streamed_model_identity(value.get("source_model"), where=where)
    plan = value.get("formats_by_qname")
    if (not isinstance(plan, Mapping) or not plan
            or any(not isinstance(name, str) or not name
                   or not isinstance(formats, list) or not formats
                   or any(not isinstance(fmt, str) or not fmt for fmt in formats)
                   or len(set(formats)) != len(formats)
                   for name, formats in plan.items())
            or type(value.get("requested_entries")) is not int
            or value["requested_entries"] != sum(len(formats) for formats in plan.values())):
        raise ValueError(f"{where}: invalid production-anchor plan")
    if any(canonical_cache_candidate(fmt) != fmt or fmt in _ANCHOR_PASSTHROUGH_FORMATS
           for formats in plan.values() for fmt in formats):
        raise ValueError(f"{where}: invalid production-anchor format")
    source = value.get("source_weights")
    records = source.get("records") if isinstance(source, Mapping) else None
    if (not isinstance(source, Mapping) or source.get("complete") is not True
            or source.get("scope") != "sparse_anchor_plan"
            or not isinstance(records, Mapping) or set(records) != set(plan)):
        raise ValueError(f"{where}: incomplete production-anchor source roster")
    for name, row in records.items():
        if (not isinstance(row, Mapping) or set(row) != {"shape", "sha256"}
                or not isinstance(row["shape"], list) or len(row["shape"]) != 2
                or any(type(dim) is not int or dim <= 0 for dim in row["shape"])
                or not is_sha256hex(row["sha256"])):
            raise ValueError(f"{where}: invalid production-anchor source weight {name}")
    if source.get("identity_sha256") != _canonical_json_sha256(
            records, where="production anchor source-weight identity"):
        raise ValueError(f"{where}: production-anchor source digest differs")
    return canonical_json(value, where=where)


_ANCHOR_PASSTHROUGH_FORMATS = frozenset({
    "BF16",
    "FP8_SOURCE",
    "FP8_BLOCK_UE8M0_SOURCE",
    "MXFP4_SOURCE",
})
_COLD_EXPERT_RULE = "unrouted_expert_neutral_prior:layer_routed_mean"


class StreamedProductionAnchorRenderer:
    """Render an exact sparse anchor plan while one decoder layer is live.

    The object deliberately owns no model residency mechanism.  Its caller
    installs a layer through the existing streaming context, then calls
    :meth:`render_layer` with that layer's live ``nn.Linear`` modules.  Each
    production render can either be returned in memory or passed directly to
    a transient consumer and removed from the temporary
    ``ProductionWeightCache`` immediately; no rendered-weight shard or full
    menu is published. The transient path bounds live rendered weights to one
    pair while a caller retains its smaller derived state.

    ``formats_by_qname`` is the complete anchor plan, not a candidate menu.
    Multiple formats for one qname are supported because a unit can have one
    measured level in each legal ``(family, basis)`` segment.  Passthrough
    terminals are rejected here: they are exact source/BF16 allocator cells,
    never synthesized weights.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        act_index: ActivationIndex,
        formats_by_qname: Mapping[str, Sequence[str]],
        levers: Mapping[str, object],
        profile,
        device: torch.device | str,
        col_weights: Mapping[str, torch.Tensor] | None,
        calibration_hash: str,
        arm_identity: Mapping[str, object],
        model_identity: Mapping[str, object],
        cold_expert_provenance: Mapping[str, object] | None = None,
        max_act_rows: int = 512,
        producer_git_commit: str | None = None,
        producer_source_sha256: str | None = None,
        transient_consumer_identity: Mapping[str, object] | None = None,
    ) -> None:
        from prismaquant.cost_stage_checkpoint import canonical_json
        from prismaquant.streamed_model_identity import validate_streamed_model_identity
        from prismaquant.routed_experts import (
            profile_declared_routed_expert_targets,
            resolve_routed_expert_profile,
        )

        if not isinstance(arm_identity, Mapping) or not arm_identity:
            raise ValueError(
                "production anchor renderer requires an exact nonempty "
                "arm_identity"
            )
        if not isinstance(calibration_hash, str) or not calibration_hash:
            raise ValueError(
                "production anchor renderer requires an exact calibration_hash"
            )
        exact_model_identity = validate_streamed_model_identity(
            model_identity, where="production anchor renderer"
        )
        if int(max_act_rows) < 1:
            raise ValueError("production anchor max_act_rows must be positive")

        canonical_plan: dict[str, tuple[str, ...]] = {}
        for raw_qname, raw_formats in sorted(formats_by_qname.items()):
            qname = str(raw_qname)
            if isinstance(raw_formats, (str, bytes)):
                raise TypeError(
                    f"production anchor plan {qname!r} formats must be a "
                    "sequence, not a string"
                )
            formats: list[str] = []
            for raw_fmt in raw_formats:
                fmt = canonical_cache_candidate(str(raw_fmt))
                if fmt in _ANCHOR_PASSTHROUGH_FORMATS:
                    raise ValueError(
                        f"production anchor plan attempts to synthesize "
                        f"passthrough terminal {qname}@{fmt}"
                    )
                if fmt in formats:
                    raise ValueError(
                        f"production anchor plan duplicates {qname}@{fmt}"
                    )
                formats.append(fmt)
            if not formats:
                raise ValueError(
                    f"production anchor plan has no measured anchor for {qname}"
                )
            canonical_plan[qname] = tuple(formats)
        if not canonical_plan:
            raise ValueError("production anchor plan is empty")

        modules = dict(model.named_modules())
        invalid_modules = sorted(
            qname for qname in canonical_plan
            if not isinstance(modules.get(qname), nn.Linear)
        )
        if invalid_modules:
            raise ValueError(
                "production anchor plan contains qnames that are not live "
                f"nn.Linear modules; sample={invalid_modules[:8]}"
            )

        profile = resolve_routed_expert_profile(model, profile)
        raw_cold = dict(cold_expert_provenance or {})
        if raw_cold and raw_cold.get("rule") != _COLD_EXPERT_RULE:
            raise ValueError(
                "production anchor cold-expert provenance has unsupported "
                f"rule {raw_cold.get('rule')!r}"
            )
        raw_names = raw_cold.get("names", ()) if raw_cold else ()
        if isinstance(raw_names, (str, bytes)):
            raise ValueError(
                "production anchor cold-expert provenance names is malformed"
            )
        cold_qnames = frozenset(str(name) for name in raw_names)
        unexpected_cold = sorted(cold_qnames - set(canonical_plan))
        if unexpected_cold:
            raise ValueError(
                "production anchor cold-expert declaration contains unplanned "
                f"qnames; sample={unexpected_cold[:8]}"
            )
        routed_targets = set(
            profile_declared_routed_expert_targets(model, profile)
        )
        not_routed = sorted(cold_qnames - routed_targets)
        if not_routed:
            raise ValueError(
                "production anchor cold exception is limited to profile-"
                f"declared routed experts; sample={not_routed[:8]}"
            )

        # Probe-side key, not the live module name: DSv4-Flash keys its probe
        # and activation cache under the RAW per-expert names, so resolving
        # through canonical_linear_name alone reports every routed expert as
        # missing.  resolve_cost_target_name is the one rule both conventions
        # go through, and it stays fail-closed when neither spelling is cached.
        missing_activations = {
            qname
            for qname in canonical_plan
            if resolve_cost_target_name(qname, act_index, profile)
            not in act_index
        }
        if missing_activations != set(cold_qnames):
            undeclared = sorted(missing_activations - set(cold_qnames))
            falsely_declared = sorted(set(cold_qnames) - missing_activations)
            raise RuntimeError(
                "production anchor activation coverage differs from the exact "
                "cold-expert declaration; "
                f"undeclared_missing={undeclared[:8]} "
                f"declared_but_present={falsely_declared[:8]}"
            )

        self.model = model
        self.act_index = act_index
        self.formats_by_qname = canonical_plan
        self.profile = profile
        self.device = torch.device(device)
        self.col_weights = col_weights
        self.calibration_hash = calibration_hash
        self.max_act_rows = int(max_act_rows)
        self.cold_qnames = cold_qnames
        self.levers = _resolve_production_render_levers(levers)
        self.levers.setdefault("weighted_vq", True)
        self.mechanism_plan = _resolve_render_mechanism_plan(self.levers)
        self.cache = ProductionWeightCache(
            weights={},
            levers=dict(self.levers),
            activation_max_abs={},
            failed={},
            cache_dir=None,
            metadata={},
        )
        self.producer_git_commit = (
            str(producer_git_commit)
            if producer_git_commit is not None
            else _production_cache_git_commit()
        )
        self.producer_source_sha256 = (
            str(producer_source_sha256)
            if producer_source_sha256 is not None
            else _production_cache_source_sha256()
        )
        self.transient_consumer_identity = (
            canonical_json(
                transient_consumer_identity,
                where="production anchor transient consumer identity",
            )
            if transient_consumer_identity is not None
            else None
        )
        identity = {
            "schema": PRODUCTION_ANCHOR_RENDERER_IDENTITY_SCHEMA,
            "formats_by_qname": {
                qname: list(formats)
                for qname, formats in self.formats_by_qname.items()
            },
            "requested_entries": sum(
                len(formats) for formats in self.formats_by_qname.values()
            ),
            "calibration_hash": self.calibration_hash,
            "max_act_rows": self.max_act_rows,
            "arm_identity": dict(arm_identity),
            # This complete checkpoint-shard/value-map identity is the source
            # binding authority on partial resume: the immutable
            # streamed-model content identity binds every unit, including one
            # an already-written checkpoint lets a resume skip.
            "source_model": exact_model_identity,
            "source_weight_binding": (
                "complete_streamed_model_content_identity"
            ),
            "cold_expert_provenance": raw_cold,
            # Always None since the retired codebook lane was archived
            # (2026-09-25, #1304). The key stays so the identity digest of an
            # existing checkpoint still matches on resume.
            "cb_render_identity": None,
            "producer_git_commit": self.producer_git_commit,
            "producer_source_sha256": self.producer_source_sha256,
            "retention": "one_render_or_explicit_layer_mapping",
            "transient_consumer_identity": (
                dict(self.transient_consumer_identity)
                if self.transient_consumer_identity is not None
                else None
            ),
        }
        self.identity = canonical_json(
            identity, where="production anchor renderer identity"
        )
        self.render_count = 0
        self.max_live_rendered = 0
        # Lazily bound source identities; see source_weight_identity_for.
        self._stock_source_identities: dict[str, dict[str, object]] = {}

    def render_layer(
        self,
        *,
        layer: int,
        modules: Mapping[str, nn.Linear],
        formats_by_qname: Mapping[str, Sequence[str]],
    ) -> dict[tuple[str, str], torch.Tensor]:
        """Render only the requested missing anchors for one installed layer."""
        del layer  # residency/layer ordering is owned by the caller
        requested: dict[str, tuple[str, ...]] = {}
        for qname, raw_formats in formats_by_qname.items():
            name = str(qname)
            if name not in self.formats_by_qname:
                raise RuntimeError(
                    f"unplanned production anchor render requested for {name}"
                )
            formats = tuple(canonical_cache_candidate(fmt) for fmt in raw_formats)
            if not formats or not set(formats).issubset(
                self.formats_by_qname[name]
            ):
                raise RuntimeError(
                    f"production anchor render request for {name} differs "
                    "from its identity-bound plan"
                )
            requested[name] = formats
        if not requested:
            return {}
        missing_modules = sorted(set(requested) - set(modules))
        if missing_modules:
            raise RuntimeError(
                "production anchor render was not given live modules for "
                f"{missing_modules[:8]}"
            )
        if self.cache.weights:
            raise RuntimeError(
                "production anchor renderer retained weights across layers"
            )

        layer_scope = {
            qname: module
            for qname, module in modules.items()
            if qname in self.formats_by_qname
        }
        render_scores: dict[str, dict[str, object]] = {}
        _render_dense_layer(
            self.model,
            layer_scope,
            render_formats_by_qname=requested,
            act_index=self.act_index,
            cache=self.cache,
            levers=self.levers,
            cache_dir_path=None,
            profile=self.profile,
            device=self.device,
            render_score_records=render_scores,
            col_weights=self.col_weights,
            retain_rendered=True,
            consume_render=None,
            max_act_rows=self.max_act_rows,
            joint_scale_modules=layer_scope,
            declared_cold_qnames=self.cold_qnames,
            progress=False,
        )
        candidates = {(qname, fmt): self.cache.resolve_key(qname, fmt)
                      for qname, formats in requested.items() for fmt in formats}
        observed = set(self.cache.weights)
        if None in candidates.values() or observed != set(candidates.values()):
            raise RuntimeError("production anchor renderer did not materialize its exact layer plan")
        self.max_live_rendered = max(self.max_live_rendered, len(observed))
        rendered = {pair: self.cache.weights[key] for pair, key in sorted(candidates.items())}
        self.cache.weights.clear()
        self.render_count += len(rendered)
        return rendered

    def render_layer_transient(
        self,
        *,
        layer: int,
        modules: Mapping[str, nn.Linear],
        formats_by_qname: Mapping[str, Sequence[str]],
        consume_render: Callable[..., Mapping[str, object]],
        consumer_identity: Mapping[str, object],
    ) -> tuple[tuple[str, str], ...]:
        """Render and consume one pair at a time for an installed layer.

        This is the memory-bounded counterpart to :meth:`render_layer`.
        Rendering still goes through ``_render_dense_layer`` and the shared
        ``ProductionWeightCache`` identity machinery; only retention changes.
        The callback must finish deriving all value-bearing state before it
        returns because the rendered tensor is released immediately.
        """
        del layer  # residency/layer ordering is owned by the caller
        if not callable(consume_render):
            raise TypeError(
                "transient production anchor consumer is not callable"
            )
        if not isinstance(consumer_identity, Mapping) or not consumer_identity:
            raise ValueError(
                "transient production anchor consumer identity is empty"
            )
        if self.transient_consumer_identity is None:
            raise RuntimeError(
                "production anchor renderer has no identity-bound transient "
                "consumer contract"
            )
        from prismaquant.cost_stage_checkpoint import canonical_json

        supplied_consumer_identity = canonical_json(
            consumer_identity,
            where="production anchor transient consumer identity",
        )
        if supplied_consumer_identity != self.transient_consumer_identity:
            raise RuntimeError(
                "production anchor transient consumer identity differs from "
                "the renderer's identity-bound contract"
            )
        requested: dict[str, tuple[str, ...]] = {}
        for qname, raw_formats in formats_by_qname.items():
            name = str(qname)
            if name not in self.formats_by_qname:
                raise RuntimeError(
                    f"unplanned production anchor render requested for {name}"
                )
            formats = tuple(canonical_cache_candidate(fmt) for fmt in raw_formats)
            if not formats or not set(formats).issubset(
                self.formats_by_qname[name]
            ):
                raise RuntimeError(
                    f"production anchor render request for {name} differs "
                    "from its identity-bound plan"
                )
            requested[name] = formats
        if not requested:
            return ()
        missing_modules = sorted(set(requested) - set(modules))
        if missing_modules:
            raise RuntimeError(
                "production anchor render was not given live modules for "
                f"{missing_modules[:8]}"
            )
        if self.cache.weights:
            raise RuntimeError(
                "production anchor renderer retained weights across layers"
            )

        layer_scope = {
            qname: module
            for qname, module in modules.items()
            if qname in self.formats_by_qname
        }
        expected = {
            (qname, fmt)
            for qname, formats in requested.items()
            for fmt in formats
        }
        observed: list[tuple[str, str]] = []
        observed_set: set[tuple[str, str]] = set()

        def _consume_once(**kwargs) -> Mapping[str, object]:
            key = (
                str(kwargs.get("qname")),
                canonical_cache_candidate(str(kwargs.get("fmt"))),
            )
            if key not in expected:
                raise RuntimeError(
                    "production anchor renderer emitted an unexpected "
                    f"transient pair {key}"
                )
            if key in observed_set:
                raise RuntimeError(
                    "production anchor renderer emitted a duplicate "
                    f"transient pair {key}"
                )
            result = consume_render(**kwargs)
            if not isinstance(result, Mapping):
                raise TypeError(
                    "transient production anchor consumer must return a "
                    f"Mapping for {key}, got {type(result).__name__}"
                )
            observed.append(key)
            observed_set.add(key)
            return result

        render_scores: dict[str, dict[str, object]] = {}
        _render_dense_layer(
            self.model,
            layer_scope,
            render_formats_by_qname=requested,
            act_index=self.act_index,
            cache=self.cache,
            levers=self.levers,
            cache_dir_path=None,
            profile=self.profile,
            device=self.device,
            render_score_records=render_scores,
            col_weights=self.col_weights,
            retain_rendered=False,
            consume_render=_consume_once,
            max_act_rows=self.max_act_rows,
            joint_scale_modules=layer_scope,
            declared_cold_qnames=self.cold_qnames,
            progress=False,
        )
        if observed_set != expected:
            raise RuntimeError(
                "production anchor renderer did not consume its exact layer "
                f"plan: missing={sorted(expected - observed_set)[:8]} "
                f"unexpected={sorted(observed_set - expected)[:8]}"
            )
        if self.cache.weights:
            raise RuntimeError(
                "transient production anchor renderer retained a weight"
            )
        self.max_live_rendered = max(self.max_live_rendered, 1)
        self.render_count += len(observed)
        return tuple(observed)

    def source_weight_identity_for(
        self, qname: str,
    ) -> dict[str, object]:
        """Return the unit's source-weight value identity.

        The identity is bound lazily from the live source weight. The render
        is transient and the live module weight is never mutated, so the
        tensor hashed is exactly the source.
        """
        name = str(qname)
        if name not in self.formats_by_qname:
            raise RuntimeError(
                f"production anchor renderer was asked for the source "
                f"identity of unplanned unit {name}"
            )
        cached = self._stock_source_identities.get(name)
        if cached is not None:
            return dict(cached)
        from prismaquant.production_weight_cache import (
            _source_weight_value_identity,
        )

        weight = self.model.get_submodule(name).weight
        shape, digest = _source_weight_value_identity(weight.data)
        bound = {
            "shape": [int(dim) for dim in shape],
            "sha256": str(digest).lower(),
        }
        self._stock_source_identities[name] = bound
        return dict(bound)

    def bind_completed_source_weight_identities(
        self,
        records: Mapping[str, Mapping[str, object]],
    ) -> dict[str, object]:
        """Finalize sparse renderer provenance from rendered + resumed units.

        The AURA journal restores records for units skipped on resume.  This
        method combines them with freshly bound rows and publishes a
        source-complete *sparse anchor* identity; it never claims that
        unrendered cells were materialized.
        """
        if set(records) != set(self.formats_by_qname):
            raise RuntimeError(
                "production anchor completed source identity scope differs "
                f"from the anchor plan: missing="
                f"{sorted(set(self.formats_by_qname) - set(records))[:8]} "
                f"unexpected={sorted(set(records) - set(self.formats_by_qname))[:8]}"
            )
        normalized: dict[str, dict[str, object]] = {}
        for name in sorted(records):
            row = records[name]
            shape = [int(dim) for dim in row["shape"]]
            digest = str(row["sha256"]).lower()
            module = self.model.get_submodule(name)
            if shape != [int(dim) for dim in module.weight.shape]:
                raise RuntimeError(
                    f"production anchor source shape differs for {name}"
                )
            if len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise RuntimeError(
                    f"production anchor source SHA-256 is invalid for {name}"
                )
            normalized[name] = {"shape": shape, "sha256": digest}

        completed = dict(self.identity)
        completed["source_weights"] = {
            "complete": True,
            "scope": "sparse_anchor_plan",
            "records": normalized,
            "identity_sha256": _canonical_json_sha256(
                normalized,
                where="production anchor source-weight identity",
            ),
        }
        self.identity = validate_completed_production_anchor_identity(
            completed,
            where="completed production anchor renderer identity",
        )
        return self.identity


def _render_packed_layer(
    model: nn.Module,
    layer_experts_qnames: Sequence[str],
    *,
    act_index: ActivationIndex,
    cache: ProductionWeightCache,
    render_assignment: Mapping[str, str],
    levers: Mapping[str, object],
    cache_dir_path: Path | None,
    profile,
    module_token_budget: int,
    max_rows_per_expert: int,
    render_mode: str,
    col_weights: Mapping[str, torch.Tensor] | None,
    progress: bool,
    include_qnames: Sequence[str] | None = None,
) -> dict:
    """Render this layer's packed experts via the shared packed-expert path,
    feeding each experts-module's input snapshot from the probe act cache."""
    module_acts: dict[str, torch.Tensor] = {}
    for experts_qname in layer_experts_qnames:
        if experts_qname not in act_index:
            continue
        module_acts[experts_qname] = act_index.load(experts_qname)
    if not module_acts:
        return {}
    return fill_packed_expert_cache_entries(
        cache, model, None,
        render_assignment=render_assignment,
        include_qnames=include_qnames,
        levers=levers,
        profile=profile,
        module_token_budget=module_token_budget,
        max_rows_per_expert=max_rows_per_expert,
        cache_dir=cache_dir_path,
        render_mode=render_mode,
        module_acts_override=module_acts,
        col_weights=col_weights,
        progress=progress,
    )


def _experts_qnames_by_layer(
    model: nn.Module, profile, layers_prefix: str, num_layers: int,
) -> dict[int | None, list[str]]:
    """Group packed-experts module names by decoder-layer index (structure
    only — safe while layers are on meta)."""
    from prismaquant.probe_inventory import (
        is_packed_experts_module as _is_packed_experts_module,
    )

    out: dict[int | None, list[str]] = defaultdict(list)
    for name, mod in model.named_modules():
        if not _is_packed_experts_module(mod, profile):
            continue
        out[_layer_index_of(name, layers_prefix)].append(name)
    return out


def run_streaming_render(
    model: nn.Module,
    *,
    layers_prefix: str,
    num_layers: int,
    render_assignment: Mapping[str, str] | None,
    act_index: ActivationIndex,
    formats: Sequence[str],
    levers: Mapping[str, object],
    cache_dir_path: Path | None,
    profile,
    skip_tokens: Sequence[str] | None,
    device: torch.device,
    expert_render_mode: str = "batched",
    expert_module_token_budget: int = 32768,
    max_rows_per_expert: int = 2048,
    col_weights: Mapping[str, torch.Tensor] | None = None,
    render_scope: str = "assignment",
    calibration_hash: str | None = None,
    max_act_rows: int = 512,
    include_qnames: Sequence[str] | None = None,
    layer_range: tuple[int, int] | None = None,
    install=None,
    unload=None,
    set_priority=None,
    progress: bool = True,
    head_formats: frozenset[str] | None = None,
) -> ProductionWeightCache:
    """Layer-by-layer render loop over a (streaming or resident) model.

    ``install``/``unload``/``set_priority`` are the ``StreamingContext`` hooks
    for a real streamed checkpoint. When ``None`` (an already-resident model,
    used by the tests) the loop just renders each layer in place — the render
    math is identical, only weight residency differs. Every render is
    materialized into the returned cache. (A transient, score-only
    format-menu render existed only for the retired codebook lane, archived
    2026-09-25, #1304.)
    """
    if render_scope not in {"assignment", "format-menu"}:
        raise ValueError(f"unsupported streaming render_scope={render_scope!r}")
    if render_scope == "assignment" and render_assignment is None:
        raise ValueError("assignment streaming render requires render_assignment")
    if max_act_rows < 1:
        raise ValueError("max_act_rows must be positive")

    start, stop = layer_range if layer_range is not None else (0, num_layers)
    if not 0 <= start < stop <= num_layers:
        raise ValueError(f"invalid layer range {start}:{stop} for {num_layers} layers")

    levers = _resolve_production_render_levers(levers)
    mechanism_plan = _resolve_render_mechanism_plan(levers)
    render_assignment = dict(render_assignment or {})
    assignment_nonbf16 = _nonbf16_assignment(render_assignment)
    requested_formats = tuple(
        dict.fromkeys(canonical_cache_candidate(f) for f in formats if str(f).strip())
    )
    cache = ProductionWeightCache(
        weights={},
        levers=dict(levers),
        activation_max_abs={},
        failed={},
        cache_dir=str(cache_dir_path) if cache_dir_path is not None else None,
        metadata={},
    )

    include_qname_set = (
        {str(name) for name in include_qnames}
        if include_qnames is not None else None
    )
    dense_modules = _eligible_dense_qname_modules(
        model,
        profile,
        skip_tokens,
        include_qname_set,
    )
    dense_modules = {
        name: mod for name, mod in dense_modules.items()
        if ((index := _layer_index_of(name, layers_prefix)) is None and start == 0)
        or (index is not None and start <= index < stop)
    }
    if render_scope == "assignment":
        render_formats_by_qname = {
            qname: (fmt,)
            for qname, fmt in assignment_nonbf16.items()
            if qname in dense_modules
        }
    else:
        menu = tuple(fmt for fmt in requested_formats if fmt != "BF16")
        render_formats_by_qname = {
            qname: menu for qname in dense_modules if menu
        }
    from .output_head import filter_output_head_render_menu

    render_formats_by_qname = filter_output_head_render_menu(
        render_formats_by_qname, model, profile, head_formats, strict=render_scope == "assignment")
    # #2219: the streaming fill writes dense shards under mangled leaves and
    # bypasses the resident fill's render-identity build (where the dense
    # path's own refusal lives), so refuse a colliding dense coordinate set
    # here, before the first layer's shards are resumed or written. The packed
    # streaming leg refuses per layer inside ``fill_packed_expert_cache_entries``.
    require_injective_cache_filenames(
        {(qname, _render_base_format(fmt))
         for qname, fmts in render_formats_by_qname.items() for fmt in fmts},
        where="streaming production cache",
    )
    if cache_dir_path is not None:
        # #146: this fill never resumes and overwrites every shard in its
        # scope, so it renders only into a directory no rendering claimed.
        claim_streamed_cache_directory(
            cache_dir_path,
            render_scope=render_scope,
            requested_formats=requested_formats,
            levers=levers,
            calib_hash=calibration_hash,
            render_formats_by_qname=render_formats_by_qname,
            max_act_rows=max_act_rows,
        )
    per_layer_dense: dict[int | None, dict[str, nn.Module]] = defaultdict(dict)
    for qname, mod in dense_modules.items():
        per_layer_dense[_layer_index_of(qname, layers_prefix)][qname] = mod
    per_layer_experts = _experts_qnames_by_layer(
        model, profile, layers_prefix, num_layers,
    )

    render_score_records: dict[str, dict[str, object]] = {}
    coverage: dict[str, dict[str, object]] = {}

    def _process_layer(L: int | None) -> None:
        dense = per_layer_dense.get(L, {})
        experts = per_layer_experts.get(L, [])
        if not dense and not experts:
            return
        did_install = False
        if L is not None and install is not None:
            if set_priority is not None:
                set_priority({L})
            install(L)
            did_install = True
        try:
            _render_dense_layer(
                model, dense,
                render_formats_by_qname=render_formats_by_qname,
                act_index=act_index,
                cache=cache,
                levers=levers,
                cache_dir_path=cache_dir_path,
                profile=profile,
                device=device,
                render_score_records=render_score_records,
                col_weights=col_weights,
                retain_rendered=True,
                consume_render=None,
                max_act_rows=max_act_rows,
                progress=progress,
            )
            if experts and render_scope == "assignment":
                cov = _render_packed_layer(
                    model, experts,
                    act_index=act_index,
                    cache=cache,
                    render_assignment=render_assignment,
                    levers=levers,
                    cache_dir_path=cache_dir_path,
                    profile=profile,
                    module_token_budget=expert_module_token_budget,
                    max_rows_per_expert=max_rows_per_expert,
                    render_mode=expert_render_mode,
                    col_weights=col_weights,
                    progress=progress,
                    include_qnames=include_qnames,
                )
                coverage.update(cov)
        finally:
            if did_install:
                unload(L)
                if set_priority is not None:
                    set_priority(set())
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    for L in range(start, stop):
        _process_layer(L)
    # Root-level Linears are resident throughout. Render them last.
    if start == 0:
        _process_layer(None)

    # The packed-expert append writes its own render-score records, coverage
    # and counters onto the cache as each layer is rendered
    # (``_finalize_packed_expert_cache_metadata``). This finalizer must MERGE
    # with them: ``render_formats_by_qname`` is dense-only (it is built from
    # ``dense_modules``), so a plain overwrite would drop every packed record
    # and under-count ``requested_entries`` by the packed key count — the
    # exact union then refuses the shard it just built.
    if coverage or "packed_expert_coverage" in cache.metadata:
        merged_coverage = dict(cache.metadata.get("packed_expert_coverage") or {})
        merged_coverage.update(coverage)
        cache.metadata["packed_expert_coverage"] = merged_coverage
    existing_scores = cache.metadata.get("render_scores")
    packed_score_records = (
        dict(existing_scores.get("records") or {})
        if isinstance(existing_scores, Mapping) else {}
    )
    merged_score_records = {**packed_score_records, **render_score_records}
    # Keep the dense plan sum as the dense-hole detector it is; add only the
    # packed records the packed path actually produced.
    requested_entries = sum(
        len(fmts) for fmts in render_formats_by_qname.values()
    ) + len(packed_score_records)
    cache.metadata.update({
        "render_scope": render_scope,
        "render_retention": "materialized",
        "requested_formats": list(requested_formats),
        "requested_entries": int(requested_entries),
        "streaming": True,
        "calib_hash": calibration_hash,
        # The source-class format plan was archived with the codebook lane
        # (#1345); the key stays, always null, so cache metadata bytes do not
        # move.
        "format_plan_identity_sha256": None,
        "render_mechanism_order": [
            {
                "name": spec.name,
                "operation": spec.operation,
                "scope": spec.scope,
                "gate_metric": spec.gate_metric,
            }
            for spec in mechanism_plan.ordered
        ],
        "render_scores": {
            "schema": "prismaquant.production_render_scores.v1",
            "entries": int(len(merged_score_records)),
            "records": dict(sorted(merged_score_records.items())),
        },
    })
    if cache.failed:
        cache.metadata["render_failures"] = {
            f"{q}|{fmt}": str(err)
            for (q, fmt), err in sorted(cache.failed.items())
        }
    return cache


def _priority_setter(ctx):
    """Set the resident-layer priority AND re-arm the memory-pressure floor
    before each install — mirrors the streaming cost path so a UMA-pressured
    box pre-evicts instead of OOMing on the layer read."""
    def _set(layers: set) -> None:
        ctx.layer_cache.set_priority_layers(layers)
        ctx.configure_runtime_pressure_floor()
    return _set


def fill_production_weight_cache_streaming(
    model_path: str,
    *,
    render_assignment: Mapping[str, str] | None,
    activation_cache_dir: str | Path,
    formats: Sequence[str],
    levers: Mapping[str, object] | None,
    cache_dir: str | Path,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    skip_tokens: Sequence[str] | None = None,
    head_formats: frozenset[str] | None = None,
    expert_render_mode: str = "batched",
    expert_module_token_budget: int = 32768,
    max_rows_per_expert: int = 2048,
    col_weights: Mapping[str, torch.Tensor] | None = None,
    render_scope: str = "assignment",
    calibration_hash: str | None = None,
    max_act_rows: int = 512,
    include_qnames: Sequence[str] | None = None,
    layer_range: tuple[int, int] | None = None,
    offload_folder: str | Path | None = None,
    progress: bool = True,
) -> ProductionWeightCache:
    """Build a production δw cache one decoder layer at a time.

    No whole-model ``from_pretrained``: a ``StreamingContext`` keeps only the
    head resident and streams each decoder layer's weights on demand. Requires
    ``cache_dir`` (disk streaming — the pickle is a manifest) and a probe
    activation cache produced with the same calibration.
    """
    device = torch.device(device)
    cache_dir_path = Path(cache_dir)
    cache_dir_path.mkdir(parents=True, exist_ok=True)
    from .streamed_model_identity import (
        build_source_model_binding, resolve_source_checkpoint_path,
    )

    model_path = str(resolve_source_checkpoint_path(model_path))
    source_binding = build_source_model_binding(
        model_path, dtype=dtype,
        digest_cache_path=cache_dir_path / "source_identity_cache.json",
    )
    if offload_folder is None:
        offload_folder = cache_dir_path / "streaming_offload"

    ctx = _build_streaming_context(
        model_path,
        device=device,
        dtype=dtype,
        offload_folder=str(offload_folder), layers_per_shard=1,
        log_prefix="[stream-prod-cache]",
    )
    try:
        ctx.require_source_layer_coverage()
        ctx.begin_source_initialization_audit()
        model = ctx.model
        from prismaquant.model_profiles import (
            DeadVendoredOverrideError,
            profile_from_model,
        )
        try:
            profile = profile_from_model(model)
        except DeadVendoredOverrideError:
            # The streaming twin of the render fixed in 0a0853f3, and the same
            # two consequences: the rendered bytes come from UPSTREAM
            # modelling code, and `profile = None` removes the default pins,
            # so the components `pinned_names()` protects get rendered
            # too (#202).
            raise
        except Exception:
            profile = None
        act_index = ActivationIndex(Path(activation_cache_dir), [])
        cache = run_streaming_render(
            model,
            layers_prefix=ctx.layers_prefix,
            num_layers=ctx.num_layers,
            render_assignment=render_assignment,
            act_index=act_index,
            formats=formats,
            levers=levers,
            cache_dir_path=cache_dir_path,
            profile=profile,
            skip_tokens=skip_tokens,
            head_formats=head_formats,
            device=device,
            expert_render_mode=expert_render_mode,
            expert_module_token_budget=expert_module_token_budget,
            max_rows_per_expert=max_rows_per_expert,
            col_weights=col_weights,
            render_scope=render_scope,
            calibration_hash=calibration_hash,
            max_act_rows=max_act_rows,
            include_qnames=include_qnames,
            layer_range=layer_range,
            install=ctx.install,
            unload=ctx.unload,
            set_priority=_priority_setter(ctx),
            progress=progress,
        )
    finally:
        ctx.shutdown()
    cache.metadata["source_binding"] = source_binding
    return cache
