"""Expected per-token decode READ bytes for a quantization assignment.

Why this exists
---------------
The allocator minimizes KL under a **disk-byte** budget.  Decode throughput
is not governed by disk bytes: it is governed by the bytes the serving
runtime must actually stream *per generated token*.  On a sparse MoE those
two objectives diverge violently, because a dense weight is read on every
token while a routed expert stack is read only when the router selects it.

Measured 2026-08-21 on the shipped DSv4-Flash 87 GB artifact: the dense path
is **8.3% of the checkpoint but 76.8% of decode read traffic**, and the whole
artifact costs **8.0576 GB read per token** at batch 1.  A byte budget cannot
see that, so it systematically overspends decode bandwidth on the dense path.
This module is the *measurement* half of closing that gap (principle 1: it is
a measurement gap, not an optimizer gap).  It deliberately changes no
allocation; pricing read bytes inside the DP is a separate decision.

The definition
--------------
::

    read_bytes_per_token = Σ_tensor stored_bytes(tensor) × read_probability(tensor)

with exactly one read probability per tensor class (see
:data:`READ_CLASS_TABLE`, which is the single authority for that mapping):

===========================  =====================  ==========================
class                        read probability       what lands here
===========================  =====================  ==========================
``routed_experts``           ``topk / E``           routed MoE expert stacks
``dense``                    ``1.0``                allocator-assigned units
                                                    that are always active
``held_fixed``               ``1.0``                always-active tensors the
                                                    allocator never decided —
                                                    norms, biases, routers,
                                                    a pinned ``lm_head``.
                                                    (DSv4's grouped ``wo_a``
                                                    used to be named here as
                                                    "probe-skipped"; since the
                                                    grouped Fisher accumulator
                                                    landed it is priced and
                                                    moves to ``dense`` exactly
                                                    when an assignment covers
                                                    it — same p=1.0 either
                                                    way.)
``excluded_embedding``       ``0.0`` (excluded)     the input embedding table
                                                    of an UNTIED model: one row
                                                    is gathered per token, not
                                                    the table.  A *tied* table
                                                    is the output projection
                                                    and lands in ``held_fixed``
                                                    — see below
``excluded_indexed_lookup``  ``0.0`` (excluded)     integer tables addressed by
                                                    token id (DSv4's
                                                    ``ffn.gate.tid2eid``): one
                                                    row per token, like the
                                                    embedding
``excluded_mtp``             ``0.0`` (excluded)     MTP / draft sidecar — read
                                                    only when spec-decode is
                                                    on; see the honest-default
                                                    note below
``excluded_non_text_graph``  ``0.0`` (excluded)     tensors the model profile
                                                    itself declines to map
                                                    into the live text graph
                                                    (vision / audio towers)
``resident_codebooks``       n/a — reported as      CB codebook tables: tiny,
                             ``resident_bytes``     cache-resident, and not
                                                    per-token stream traffic
===========================  =====================  ==========================

``topk / E`` is exact as an *expectation* under the per-layer-uniform serving
invariant PrismaQuant already enforces (experts are uniform per layer, mixed
across layers): every expert in a layer's stack stores the same bytes, so
routing skew redistributes which experts are read without changing the
expected bytes read.  Where a lane breaks that invariant — a CB split-stack
whose sub-stacks carry different bytes per expert — the number becomes an
expectation under *uniform* routing and says so in ``routing.exactness``.

The embedding is excluded because it is *gathered*, not streamed — but that
is only true while it is nothing else.  Under ``tie_word_embeddings`` the same
table **is** the output projection, and the logits matmul streams all of it on
every token.  Which case an artifact is in is decided by observation, not by
name: the logits projection is streamed exactly once per token, so the
embedding is excluded when the checkpoint carries a separate ``lm_head``
tensor and is ``held_fixed`` when it does not; ``resolve_embedding_disposition``
is where that is decided.  The config's ``tie_word_embeddings`` is the
cross-check, and a
config that declares *untied* on a checkpoint with no output projection raises
rather than picking one of the two stories.  Excluding a tied table would drop
one of the largest always-active tensors in the model (Qwen3-0.6B ties; so
does LFM2.5).

Indexed lookup tables take **three** facts, not one
---------------------------------------------------
An integer tensor is not automatically an index table, and each weaker rule was
falsified on a real artifact before this one was settled:

* *dtype only* — the packed weight payload of both quantized lanes is an
  integer dtype and is streamed in full (``U8`` is 81.65 GB of ``cb_qweight``
  on the shipped DSv4 CB body and 15.7 GB of NVFP4 ``weight_packed`` on
  Ornith-1.5-35B).  Classifying by dtype alone excludes 94% of that artifact.
* *dtype + vocabulary-keyed leading axis* — a **quantized ``lm_head``** is
  both, and it is streamed in full.  On the `embed-smoke` CB-head export that
  rule dropped 857,736 B of real logits traffic: an **under**-count, the
  dangerous direction.

So ``excluded_indexed_lookup`` requires all three: *integer dtype* (it cannot
be a float matmul operand on its own) **AND** ``shape[0] == vocab_size`` (a
decode step addresses one row by token id) **AND** *the module is not declared
a quantized weight* — neither by a float scale sidecar (nothing turns those
integers into numbers) nor by the artifact's own
``config_groups[*].targets``.  Both halves of the third fact are needed: a CB
payload keeps its scales in the codebook sidecar, so ``lm_head.cb_qweight`` has
no scale tensor in the shard set at all, and only the declared ``targets:
["lm_head"]`` covers it.  Everything is read from the safetensors headers and
the artifact's own config; the scale suffixes come from
``footprint._SIDECAR_SUFFIXES``, the constant the byte partition already folds
on.  DSv4's ``ffn.gate.tid2eid`` — I64 ``[129280, 6]``, token id to its six
expert ids, no scale on ``ffn.gate`` and no target naming it — is the case that
survives all three.

The residual direction is deliberate: anything the three facts cannot establish
stays in ``held_fixed`` at ``p=1``, which **over**-counts read traffic.  For a
bandwidth figure that is the safe direction, and it is the opposite of the
failure this module exists to prevent.

Honest defaults for the genuinely ambiguous classes
---------------------------------------------------
The MTP sidecar is read every token when the artifact is served with
spec-decode and never when it is not, and nothing in the recipe says which.
It is **excluded but itemized** (``excluded.mtp_bytes``) so a caller serving
with spec-decode can add it back exactly.  The same applies to vision/audio
towers, which a text decode never touches.  Nothing is silently dropped: the
ledger reconciles against ``footprint.assignment_artifact_bytes`` to the byte
before any probability is applied, and refuses if it does not.

Scope
-----
Weights only, batch 1, greedy decode.  KV-cache traffic, activations, and
safetensors container metadata are outside it — so a figure from here is a
**lower bound** on real decode traffic, which is the honest direction for a
bandwidth ceiling.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

from . import footprint as fp, format_registry as fr
from .allocator_solver import _shape_from_stats
from .checkpoint_read_traffic import (
    CODEBOOK_TENSOR_PREFIX, INTEGER_SAFETENSORS_DTYPES, READ_CLASS_TABLE, READ_SCOPE, SCHEMA,
    STREAMED_CLASSES, EmbeddingDisposition, ReadTrafficError, RoutingFactor, _IntegerTensorTally,
    _apply_probabilities, _claim_from_report, _finalize, _header_meta, _live_tensor_name,
    _new_class_totals, classify_read_class, exported_checkpoint_read_traffic, is_indexed_lookup,
    quantization_targets, read_model_config, read_traffic_claim, resolve_embedding_disposition,
    resolve_routing_factor, resolve_vocab_size, scaled_module_stems,
)
from .name_projection import NameProjection, strip_weight_leaf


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
        from prismaquant.model_profiles import detect_profile_with_warning
        profile = detect_profile_with_warning(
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
        live_names.append(_live_tensor_name(projection, key))  # and the live one (`lm_head`)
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
            _live_tensor_name(projection, ckpt_key), profile=profile, checkpoint_key=ckpt_key,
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
    return _finalize(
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
