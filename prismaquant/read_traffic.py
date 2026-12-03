"""Estimate the bytes an assignment streams per generated token at batch one.

The ledger reconciles stored weights with ``footprint.assignment_artifact_bytes``.
It then multiplies each class by its probability in ``READ_CLASS_TABLE``.
Dense and fixed weights stream on each token. Routed experts stream at topk/E.
For equal-size experts this holds for any routing distribution. For different
sizes the estimate assumes uniform routing and records that assumption.

The exported checkpoint reader in ``checkpoint_read_traffic`` uses the same
classification. It counts a tied embedding once as the output projection.
An integer lookup table needs a vocabulary-sized leading axis and no quantized
weight declaration. The ledger lists MTP, non-text weights and resident
codebooks separately. KV cache, activations and container metadata are outside
the measurement.

On 2026-08-21 the dense path used 8.3% of the shipped DSv4-Flash checkpoint
and 76.8% of its measured 8.0576 GB per-token weight traffic.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

from . import footprint as fp, format_registry as fr, name_projection
from .allocator_solver import _shape_from_stats
from .checkpoint_read_traffic import (
    CODEBOOK_TENSOR_PREFIX, INTEGER_SAFETENSORS_DTYPES, READ_CLASS_TABLE, READ_SCOPE, SCHEMA,
    STREAMED_CLASSES, CheckpointReadTraffic, EmbeddingDisposition, ReadTrafficError, RoutingFactor,
    _IntegerTensorTally, _apply_probabilities, _claim_from_report, _header_meta, _new_class_totals,
    quantization_targets, read_model_config, resolve_routing_factor, resolve_vocab_size,
)
from .name_projection import NameProjection, strip_weight_leaf


def _detect_traffic_profile(model_path, *, entrypoint):
    from .model_profiles import detect_profile_with_warning
    return detect_profile_with_warning(model_path, entrypoint=entrypoint)


_checkpoint = CheckpointReadTraffic(fp, name_projection, _detect_traffic_profile)
classify_read_class = _checkpoint.classify_read_class
exported_checkpoint_read_traffic = _checkpoint.exported_checkpoint_read_traffic
is_indexed_lookup = _checkpoint.is_indexed_lookup
read_traffic_claim = _checkpoint.read_traffic_claim
resolve_embedding_disposition = _checkpoint.resolve_embedding_disposition
scaled_module_stems = _checkpoint.scaled_module_stems


def _source_passthrough_formats() -> frozenset[str]:
    from prismaquant.source_format_contracts import SOURCE_PASSTHROUGH_FORMATS
    return frozenset(SOURCE_PASSTHROUGH_FORMATS)


def assignment_read_traffic(
    assignment: Mapping[str, str],
    stats: Mapping[str, dict],
    *,
    model_path: str | os.PathLike,
    profile=None,
    source_manifest: Mapping[str, int] | None = None,
    source_total_bytes: int | None = None,
    config: Mapping[str, Any] | None = None,
    context: str = "assignment_read_traffic",
) -> dict:
    """Expected per-token decode read bytes for ``assignment``, both lanes.

    ``assignment`` is the allocator's *expanded*, post-promotion per-Linear
    recipe (fused-sibling and packed-MoE coupling already reflected) and
    ``stats`` the probe's per-Linear stats, exactly as
    :func:`footprint.assignment_artifact_bytes` takes them -- and that
    function is this one's byte authority.  Stored bytes for an assigned unit
    come from :func:`footprint.format_tensor_payload_breakdown` (the shared
    per-unit primitive that already prices NVFP4 group scales and FP8 row
    scales); stored bytes for every
    tensor the allocator never decided come from the checkpoint's own
    safetensors spans via :func:`footprint.source_tensor_span_bytes`.

    The two halves are then **reconciled against the whole-assignment
    footprint before any read probability is applied**, and a mismatch of a
    single byte raises.  That is what makes this a re-use of the footprint
    accounting rather than a second copy of it: the ledger cannot drift
    without failing.

    Returns a dict with ``read_bytes_per_token`` / ``read_gb_per_token``, the
    four-key ``breakdown`` (dense / routed / held_fixed / resident_codebooks),
    the itemized ``excluded`` bytes, the ``routing`` factor and its
    provenance, per-class totals, and the ``reconciliation`` block.
    ``resident_codebooks`` is always zero on the selection side: no producer
    format ships a codebook sidecar since the codebook lane was retired
    (archived 2026-09-25, #1304). The exported-artifact reader below still
    counts one, so a shipped codebook artifact reads correctly.
    """
    model_path = str(model_path)
    if profile is None:
        profile = _detect_traffic_profile(
            model_path, entrypoint="read-traffic")
    if config is None:
        config = read_model_config(model_path)
    measured_total, by_dtype = fp.source_checkpoint_bytes(model_path)
    regime = fp.source_regime(by_dtype)
    if source_total_bytes is None:
        source_total_bytes = measured_total
    if source_manifest is None:
        source_manifest = fp.source_tensor_bytes_manifest(
            model_path,
            profile.checkpoint_to_live_name,
            profile.packed_expert_parent_for_projection,
        )

    # --- byte authority -----------------------------------------------------
    totals = fp.assignment_artifact_bytes(
        assignment, stats,
        source_total_bytes=int(source_total_bytes),
        source_manifest=source_manifest,
        regime=regime,
        context=context,
    )

    merged = dict(assignment)
    unpriced = tuple(totals["missing_stats_names"])

    # Mirrors footprint's own passthrough resolution exactly: the same names,
    # resolved by the same helper, so a passthrough unit is charged the
    # measured source span rather than a closed form that might disagree.
    passthrough_names = [
        qname for qname, raw in merged.items()
        if fr.canonical_format_name(raw) in _source_passthrough_formats()
    ]
    passthrough_spans = (
        fp.resolve_reencoded_source_bytes(
            source_manifest, passthrough_names, context=context)
        if passthrough_names else {}
    )

    # One shared name-projection for every checkpoint→live question below.
    # Built from the same profile the byte authorities take, so the ledger
    # cannot describe a different model than the footprint does.
    projection = NameProjection(profile)

    # The embedding's read probability is a whole-checkpoint fact (is there a
    # separate output projection?), so it is resolved once, over every name in
    # the artifact, before any tensor is classified.
    span_bytes = fp.source_tensor_span_bytes(model_path)
    live_names: list[str] = list(merged)

    for key in span_bytes:
        live_names.append(key)        # the checkpoint spelling (`head`)
        live_names.append(_checkpoint._live_tensor_name(projection, key))  # and the live one (`lm_head`)
    embedding = resolve_embedding_disposition(
        live_names, profile=profile, config=config, context=context)
    vocab_size = resolve_vocab_size(config)
    header_meta = _header_meta(model_path)
    scaled_stems = scaled_module_stems(header_meta)
    quant_targets = quantization_targets(model_path)
    integer_tally = _IntegerTensorTally(vocab_size)

    class_totals = _new_class_totals()
    observed_expert_counts: dict[str, int] = {}
    priced_names: list[str] = []
    saw_routed = False

    def _charge(nbytes: int, klass: str) -> None:
        entry = class_totals[klass]
        entry["stored_bytes"] += int(nbytes)
        entry["n_tensors"] += 1

    # --- half one: the units the allocator decided ---------------------------
    for qname, raw_format in merged.items():
        entry = stats.get(qname)
        if entry is None and qname.endswith(".weight"):
            entry = stats.get(strip_weight_leaf(qname))
        if not isinstance(entry, dict):
            continue  # unpriced: its source bytes stay in the floor half
        # `priced` in footprint's own loop: these are the names whose SOURCE
        # spans it removes from the floor, so they are the names whose spans
        # this ledger must treat as already covered.
        priced_names.append(qname)
        shape = _shape_from_stats(entry)
        name = fr.canonical_format_name(raw_format)
        if qname in passthrough_spans:
            nbytes = int(passthrough_spans[qname])
        else:
            nbytes = int(fp.format_tensor_payload_breakdown(
                name, shape, qname=qname,
            )["tensor_payload_bytes"])
        if name == "NVFP4":
            nbytes += int(fp.nvfp4_global_sidecar_bytes(
                qname, shape,
                weight_only=bool(
                    entry.get(fp.NVFP4_WEIGHT_ONLY_STATS_KEY, False)),
            ))
        klass = classify_read_class(
            qname, profile=profile, in_assignment=True,
            embedding_streamed=embedding.streamed, context=context)
        if klass == "routed_experts":
            saw_routed = True
            if len(shape) == 3:
                observed_expert_counts[qname] = int(shape[0])
        _charge(nbytes, klass)

    # --- half two: every tensor the allocator never decided ------------------
    covered_spans: set[str] = set()
    span_map = getattr(source_manifest, "spans", {}) or {}
    for qname in priced_names:
        key = qname if qname in source_manifest else strip_weight_leaf(qname)
        covered_spans.update(span_map.get(key, ()))

    for ckpt_key, nbytes in sorted(span_bytes.items()):
        if fp.source_span_identity(ckpt_key) in covered_spans:
            continue
        dtype, shape = header_meta.get(ckpt_key, (None, None))
        klass = classify_read_class(
            _checkpoint._live_tensor_name(projection, ckpt_key), profile=profile, checkpoint_key=ckpt_key,
            in_assignment=False, embedding_streamed=embedding.streamed,
            dtype=dtype, shape=shape, vocab_size=vocab_size,
            scaled_stems=scaled_stems, quant_targets=quant_targets,
            context=context, projection=projection)
        saw_routed |= klass == "routed_experts"
        integer_tally.note(dtype, shape, nbytes, klass)
        _charge(int(nbytes), klass)

    # --- reconcile before weighting -----------------------------------------
    ledger_total = sum(
        int(entry["stored_bytes"]) for entry in class_totals.values())
    expected = int(totals["artifact_payload_bytes"])
    if ledger_total != expected:
        raise ReadTrafficError(
            f"[read_traffic] {context}: the per-tensor read ledger totals "
            f"{ledger_total} bytes but footprint.assignment_artifact_bytes "
            f"prices the same assignment at {expected} bytes (delta "
            f"{ledger_total - expected}). One of the two is wrong about this "
            "artifact and neither number may be published. The ledger must "
            "partition exactly the bytes the export ships, or the read-bytes "
            "figure is a different artifact's."
        )

    routing = None
    if saw_routed:
        routing = resolve_routing_factor(
            config,
            observed_expert_counts=observed_expert_counts,
            context=context,
        )
    _apply_probabilities(class_totals, routing)
    return _checkpoint._finalize(
        class_totals, routing,
        reconciliation={
            "ledger_stored_bytes": ledger_total,
            "footprint_artifact_payload_bytes": expected,
            "agrees": True,
            "source_total_bytes": int(source_total_bytes),
            "n_priced_units": len(priced_names),
        },
        embedding=embedding,
        integer_tally=integer_tally,
        unpriced_assignment_names=unpriced,
        measured_from="allocator assignment + source checkpoint spans",
    )


def assignment_read_traffic_claim(
    assignment: Mapping[str, str],
    stats: Mapping[str, dict],
    *,
    model_path: str | os.PathLike,
    **kwargs: Any,
) -> dict[str, Any]:
    """:func:`assignment_read_traffic` in the stamped, advisory shape.

    The recipe-side twin of :func:`read_traffic_claim`, for the stages that
    report a bpp *before* an export exists.  Advisory for the same reason: a
    selection run must not die because a bandwidth diagnostic could not be
    computed.
    """
    try:
        report = assignment_read_traffic(
            assignment, stats, model_path=model_path, **kwargs)
    except Exception as exc:
        return {
            "value": None,
            "source": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    return _claim_from_report(report)


__all__ = [
    "SCHEMA",
    "READ_SCOPE",
    "READ_CLASS_TABLE",
    "STREAMED_CLASSES",
    "ReadTrafficError",
    "RoutingFactor",
    "assignment_read_traffic",
    "assignment_read_traffic_claim",
    "exported_checkpoint_read_traffic",
    "read_traffic_claim",
    "resolve_routing_factor",
    "classify_read_class",
    "read_model_config",
]
