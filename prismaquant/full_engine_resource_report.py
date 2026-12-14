"""Pure artifact consumer for ``tessera.full_engine_resource_report.v1/v2/v3``.

This module reads one producer-emitted JSON report and nothing else. It does
not import, vendor, launch or link the serving runtime, and it adds no
dependency on it (AGENTS.md principle 5); the only such name in this file is
the schema string the artifact declares about itself. The artifact travels,
the code does not.

``derived`` is a claim, never an input. Every quantity reported here is
recomputed from ``partition`` and ``observations``, and a producer number that
disagrees with that recomputation is a refusal. A producer that certifies its
own partition is the failure this consumer exists to catch, so no branch here
reads a number out of ``derived`` and uses it (AGENTS.md principle 14: a claim
about another runtime is attested, never asserted).

``runtime_provenance.admit_fixed_resources`` calls this module and admits only
when it returns no refusal. This module still admits nothing itself: it reports
what it recomputed and every reason the report is not usable, and the gate
decides. Nothing here reads a number out of ``derived`` and uses it.

The producer prices a row that is live during no declared engine step
separately, as ``non_step_transient_peak_bytes``, because the seven composition
terms price one engine step and those bytes are live during none of them. The
obligation a placement has to satisfy is therefore
``max(scalar_budget_bytes, non_step_transient_peak_bytes)``, and this consumer
recomputes both sides of that maximum.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import resource_report_rs
from .runtime_price_primitives import (
    ArtifactReader, RuntimePriceError, _equal, _integer, _strict_json,
)

REPORT_SCHEMA = "tessera.full_engine_resource_report.v1"
#: The producer's second envelope (the runtime's PR 556): the same seven members, plus
#: an observer-allocation class in the partition and three producer-derived
#: blocks. This consumer recomputes ``admission``; ``fixed_resources`` and
#: ``timing_terms`` are carried without supplying recomputed terms. The four observations v1 owed
#: as null may be carried; this consumer recomputes no term and closes no
#: domain from them, and says so by name where a domain is closed on one.
REPORT_SCHEMA_V2 = "tessera.full_engine_resource_report.v2"
REPORT_SCHEMA_V3 = "tessera.full_engine_resource_report.v3"
REPORT_SCHEMAS = (REPORT_SCHEMA, REPORT_SCHEMA_V2, REPORT_SCHEMA_V3)
RANK_WORLD_SCHEMA = "tessera.full_engine_rank_world.v1"
IDENTITY_SCHEMA = "tessera.full_engine_resource_identity.v1"
PARTITION_SCHEMA = "tessera.full_engine_resource_partition.v1"

#: The seven envelope members, spelled as the consumer design spells them.
ENVELOPE_MEMBERS = ("identity", "reference", "workload", "execution",
                    "observations", "partition", "derived")

DOMAINS = ("worker_startup", "history_join", "external_closure",
           "provenance_admission", "cache_capacity", "timing_partition")
DOMAIN_STATES = ("closed", "open", "refused")

#: Domains whose closing condition this consumer can itself check against the
#: raw observations this schema emits. Every other domain stays open here
#: whatever the report says: a state the consumer cannot verify is
#: ``qualified: true`` spelled differently. The first two close on the raw
#: ledger alone; the last two close on the shape of the startup and KV
#: observations, which is what makes the fixed resident, activation and KV
#: terms recomputable rather than permanently owed.
CHECKABLE_DOMAINS = ("worker_startup", "history_join", "external_closure",
                     "cache_capacity")

#: The observations this schema version names and sets to null, so a consumer
#: can tell "this capture did not observe it" from "the producer dropped it".
#: They are what the four domains with no consumer-checkable closing condition
#: would close on, which is why the scalar composition cannot complete at v1
#: even on a flawless capture: only `fixed_scratch` and `candidate_scratch` are
#: reachable from a capture that supplies none of them. A non-null value here
#: is refused rather than read -- this consumer recomputes nothing from an
#: observation whose shape v1 does not define, and a domain that closed on one
#: would be certifying itself.
#:
#: ``worker_startup_records`` and ``kv_observations`` left this list when their
#: shapes were defined below: they are now *checked* observations that close
#: ``worker_startup`` and ``cache_capacity``, which is what makes
#: ``fixed_resident``, ``fixed_activation`` and ``fixed_kv`` recomputable from a
#: capture that actually observed them, instead of terms no schema version
#: could express.
OWED_OBSERVATIONS = ("observer_qualification", "owner_views",
                     "runtime_provenance_relation", "timing_captures")

#: One rank's resident-after-load observation: the engine-side sample the
#: producer's own contract names for ``fixed_resident``. ``rank`` is the
#: process that measured it (not the world it was configured for),
#: ``memory_allocated_bytes`` is ``torch.cuda.memory_allocated()`` sampled after
#: ``process_weights_after_loading`` and after ``lock_workspace()``,
#: ``receipt_resident_bytes`` is the receipt's own ``resources.resident_bytes``
#: and ``workspace_resident_bytes`` the ``resident_bytes`` of the producer's own
#: ``tessera.native_moe_workspace.v1`` record
#: (``bench_native_moe_operator.observe_workspace``), which is the sum of that
#: record's distinct slot storages. ``worker_startup`` closes when the workspace
#: is locked and the ledger's fixed-owned resident rows sum to the receipt's
#: figure, which is what ties the engine-side sample to the allocation ledger
#: this consumer recomputes from. ``scope`` names the sample in the producer's
#: own words, exactly as the KV record does, so the record says what it observed
#: rather than leaving a reader to infer it.
WORKER_STARTUP_RECORD_FIELDS = ("memory_allocated_bytes", "rank",
                                "receipt_resident_bytes", "scope", "workspace_locked",
                                "workspace_resident_bytes")

#: One rank's KV-pool accounting, and the engine's rather than this operator's.
#: This is the record the runtime's own read-only KV observer already returns
#: (``experiments/full_engine_kv.py:inspect_worker_kv``), and it is taken as it
#: is emitted rather than projected into a smaller spelling of the same pool:
#: ``num_blocks``, one ``group_page_size_bytes`` per cache group -- a hybrid or
#: multi-group config has more than one and its groups do not share a page
#: geometry, so no single block size is the pool -- and the sensor's own
#: ``storage`` block, whose ``storages`` are the physical backings deduplicated
#: by ``(device_type, device_id, address)`` with their ``owners`` views and
#: whose ``unique_physical_storage_bytes`` this consumer re-adds. The
#: scheduler's ``resolved_limits`` carry ``max_num_batched_tokens`` and
#: ``max_num_seqs``. Every other coordinate the observer emits (``tensors``,
#: ``received``, ``runner_resolved``, ``kernel_block_sizes``,
#: ``capacity_policy``, ``group_details``, ``capacity_assertions``,
#: ``received_argument_scope``) travels as evidence.
#:
#: ``runtime_admission`` is the producer's own closure attestation, and the
#: reason it is required rather than assumed: the intrusive snapshot pass sets
#: it ``False`` and says in ``scope`` that the pass is timing- and
#: admission-ineligible, so a consumer that closed this domain on that pass
#: would be pricing bytes the harness warns are not admissible. It never closes
#: the domain by itself -- the recomputed storage arithmetic and the ledger
#: equality below do that -- but a record that does not carry the attestation is
#: refused rather than read.
#:
#: Unlike the other observations this one is an *open* mapping: it carries the
#: runtime's own resolved descriptors, whose field set the runtime owns. The
#: consumer requires the coordinates it recomputes from and keeps the rest as
#: evidence.
KV_OBSERVATION_REQUIRED_FIELDS = ("group_page_size_bytes", "num_blocks",
                                  "resolved_limits", "runtime_admission", "scope", "storage")
KV_RESOLVED_LIMIT_FIELDS = ("max_num_batched_tokens", "max_num_seqs")
KV_STORAGE_SET_FIELDS = ("storages", "unique_physical_storage_bytes")
KV_STORAGE_FIELDS = ("address", "bytes", "device_id", "device_type", "owners")

TERMS = ("fixed_resident", "candidate_resident", "fixed_activation",
         "candidate_activation", "fixed_scratch", "candidate_scratch", "fixed_kv")

#: The candidate terms are per-unit mappings, not scalars. The declared
#: invariance is "one complete assignment, one row per unit", and it is the
#: per-unit breakdown that makes `sum(candidate_resident)` and
#: `max(candidate_activation)` in the composition mean anything: the reduction
#: belongs to the composition, not to the term. Comparing mapping to mapping
#: is also strictly stronger than comparing the reductions, which agree by
#: coincidence whenever two units trade the same bytes.
PER_UNIT_TERMS = ("candidate_resident", "candidate_activation", "candidate_scratch")

TERM_DEPENDENCIES = {
    "fixed_resident": ("worker_startup", "history_join", "external_closure"),
    "candidate_resident": ("worker_startup", "history_join", "external_closure"),
    "fixed_activation": ("worker_startup", "history_join"),
    "candidate_activation": ("worker_startup", "history_join"),
    "fixed_scratch": ("history_join", "external_closure"),
    "candidate_scratch": ("history_join", "external_closure"),
    "fixed_kv": ("cache_capacity",),
}

#: Every term is recomputed from the observations; what gates each one is its
#: domain dependency, not this consumer's reach.
RECOMPUTABLE_TERMS = TERMS

#: The three owner classes the producer accepts. `kv` is one of them: a KV
#: backing is an observed allocation like any other and `fixed_kv` is the sum
#: of the resident ones, so dropping it here would unclassify a real row and
#: null every term on any capture that has one. What `fixed_kv` waits on is its
#: domain, `cache_capacity`, which closes on a KV observation this capture must
#: carry rather than on any producer flag.
OWNER_CLASSES = ("fixed", "candidate", "kv")
#: Neither label supplies a classification or an invariance, so a row carrying
#: one is unclassified and named, never bucketed.
UNSUPPORTED_OWNER_LABELS = ("shared", "unknown")
LIFETIME_SCOPES = ("outside_units", "inside_unit", "escapes_unit")
#: ``non_step`` is the class no composition term charges. A row proven live
#: during no declared engine step is not a term the composition forgot; it is
#: priced beside the composition, because an engine still has to fit its
#: startup peak on a box where no step ever reaches it.
LIFETIME_CLASSES = ("resident", "activation", "scratch", "non_step")

#: The domains an off-step price depends on. A peak over rows the history join
#: may have missed, or whose external bytes were never closed, is a floor
#: wearing a total's name.
NON_STEP_PEAK_DOMAINS = ("history_join", "external_closure")

#: The states a capture may declare about its own step coverage. Only
#: ``complete`` licenses the off-step classification: under ``partial`` an
#: allocation live during no *declared* step may still be live during an
#: undeclared one, so "off-step" stops being a proof and becomes a guess, and
#: ``unobserved`` declares no step at all.
STEP_COVERAGE_STATES = ("complete", "partial", "unobserved")
ADMITTED_STEP_COVERAGE = "complete"

#: The placement obligation, spelled exactly as the producer freezes it. This
#: is a contract string a gate reads, not prose, so it is compared verbatim.
PLACEMENT_OBLIGATION = "max(scalar_budget_bytes, non_step_transient_peak_bytes)"

#: How the partition came by its domain states. The producer derives them from
#: the ledger, and it also accepts a caller handing them in so its own
#: arithmetic stays testable. A handed-in table closes every domain because a
#: caller said so, which is the `qualified: true` failure this whole design
#: exists to prevent, so this consumer admits only the derived spelling. The
#: producer records the fact; declining to read it is this consumer's job.
DOMAINS_SOURCES = ("derived", "supplied")
ADMITTED_DOMAINS_SOURCE = "derived"

SUPPORTED_SCOPE = {
    "allocation_scope": "gpu_allocations_only",
    "topology": "tp1_single_device_resident_eager",
    "invariance": "one complete assignment, one row per unit",
}
SUPPORTED_EXECUTION = {"graph_mode": "eager", "residency": "resident", "topology": "tp1"}
SUPPORTED_ARGUMENT_DOMAIN_STATUS = ("unavailable", "observed")

#: The boundary the partition was classified against (design §2.2). Optional
#: on the wire; compared verbatim by the admission gate.
REFERENCE_BOUNDARY_FIELD = "transient_charge_boundary"
#: The reserved-extent witness (design §3.7): both allocator readings at one
#: instant. Optional on the wire; a boundary that requires it refuses by name.
RESERVATION_SLACK_FIELD = "reservation_slack"
RESERVATION_SLACK_FIELDS = ("allocated_bytes", "reserved_bytes", "sampled_at", "scope")
_OBSERVATION_FIELDS = ("artifacts", "capture_sha256", "checkpoints", "cuda_argument_domains",
                       "external_native_peak_bytes", "issues", "kv_observations",
                       "observer_qualification", "owner_views", "runtime_provenance_relation",
                       "timing_captures", "torch_allocations",
                       "step_coverage", "step_intervals",
                       "torch_observed_live_peak_bytes", "torch_observed_live_peak_scope",
                       "unattributed_external_records", "worker_startup_records")
OPTIONAL_OBSERVATION_FIELDS = (RESERVATION_SLACK_FIELD, "allocator_config")
OBSERVATION_KEY_REGISTRY = frozenset(_OBSERVATION_FIELDS + OPTIONAL_OBSERVATION_FIELDS)

#: Partition schemas admitted by NAME (PQ #731).  One member today; a second
#: producer partition schema is a new entry here plus its own reader, never a
#: silent widening of the equality below.
PARTITION_SCHEMAS = (PARTITION_SCHEMA,)

#: The v2 derived blocks admitted by NAME (PQ #731).  ``admission`` is
#: recomputed and compared in Rust;
#: ``fixed_resources`` and ``timing_terms`` are carried and read by nothing
#: here.  ``timing_terms`` is null while the timing partition is unobserved,
#: which is a producer state rather than a malformed block.
RESERVATION_DERIVED_FIELDS = ("reserved_peak_bytes", "reservation_slack_peak_bytes",
                              "reservation_witness")
DERIVED_BLOCK_NAMES_V2 = ("admission", "fixed_resources", "timing_terms") + RESERVATION_DERIVED_FIELDS

_WHERE = "full-engine resource report"


def read_full_engine_resource_report(reference: Mapping, *, root: Path) -> Mapping:
    """Rehash and structurally validate one report, before any arithmetic.

    ``reference`` is the existing ``{path, sha256}`` artifact form, so a
    tampered file is caught by its digest and a tampering test must restate
    the outer hash to reach the semantic checks below.
    """
    path, raw = ArtifactReader(Path(root)).bytes(reference, _WHERE)
    outcome = resource_report_rs.decide("read", raw)
    if outcome["outcome"] == "refusal":
        raise RuntimePriceError(outcome["message"])
    return _strict_json(raw, path, _WHERE)


def _simultaneous_peak(allocations: Sequence[Mapping]) -> int:
    """The maximum simultaneous sum over the declared interval.

    A sum of per-allocation maxima is not a peak, and neither is a difference
    of two independent peaks. Frees settle before allocations at the same
    index, so a byte freed at ``k`` is not charged against one allocated at
    ``k``. For allocations that are never freed this equals their sum.
    """
    events: list[tuple[int, int, int]] = []
    for allocation in allocations:
        events.append((allocation["allocate_index"], 1, allocation["bytes"]))
        if allocation["free_completed_index"] is not None:
            events.append((allocation["free_completed_index"], 0, -allocation["bytes"]))
    live = peak = 0
    for _, _, delta in sorted(events, key=lambda event: (event[0], event[1])):
        live += delta
        peak = max(peak, live)
    return peak


@dataclass(frozen=True)
class ReportVerdict:
    """What the consumer recomputed, and why nothing is admissible.

    ``disagreements`` are places the producer's ``derived`` claim differs from
    this consumer's own recomputation. ``blocking`` are the reasons no term is
    expressible even where the two agree. Both refuse. An empty ``refusals``
    means the report recomputes and every expressible term is present; it is
    still not an admission, which no code path in this module performs.
    """
    schema: str
    fixture_provenance: Any
    recomputed_terms: Mapping[str, Any]
    recomputed_scalar_budget_bytes: Any
    recomputed_non_step_transient_peak_bytes: Any
    recomputed_placement_obligation_bytes: Any
    open_domains: tuple
    unclassified_allocations: tuple
    disagreements: tuple = ()
    blocking: tuple = ()

    @property
    def refusals(self) -> tuple:
        return tuple(self.disagreements) + tuple(self.blocking)

    @property
    def expressible_terms(self) -> tuple:
        return tuple(name for name in TERMS if self.recomputed_terms[name] is not None)

    def describe(self) -> str:
        if not self.refusals:
            return "the report recomputes and every expressible term is present"
        return "; ".join(self.refusals)


def consume_full_engine_resource_report(reference: Mapping, *, root: Path,
                                        expected_run_identity: Mapping | None = None
                                        ) -> ReportVerdict:
    """Read one report, recompute it, and name every reason it is not usable.

    Structural faults raise :class:`RuntimePriceError` from the reader.
    Semantic faults are collected so a caller sees every one of them at once.
    """
    _, raw = ArtifactReader(Path(root)).bytes(reference, _WHERE)
    outcome = resource_report_rs.decide("consume", raw, expected_run_identity)
    if outcome["outcome"] == "refusal":
        raise RuntimePriceError(outcome["message"])
    return _engine_verdict(outcome)


def _engine_verdict(outcome: Mapping) -> ReportVerdict:
    """The engine's verdict, held to the shapes ``ReportVerdict`` has for the same report."""
    terms = outcome["terms"]
    if (outcome["schema"] not in REPORT_SCHEMAS or set(terms) != set(TERMS)
            or any((type(terms[name]) is dict) != (name in PER_UNIT_TERMS) and terms[name] is not None
                   for name in TERMS)):
        raise RuntimeError(f"{resource_report_rs.ENV}: consume reply is not a verdict this consumer can produce")
    return ReportVerdict(
        schema=outcome["schema"], fixture_provenance=outcome["fixture_provenance"],
        recomputed_terms=terms, recomputed_scalar_budget_bytes=outcome["budget"],
        recomputed_non_step_transient_peak_bytes=outcome["non_step"],
        recomputed_placement_obligation_bytes=outcome["obligation"],
        open_domains=tuple(outcome["open_domains"]),
        unclassified_allocations=tuple(outcome["unclassified"]),
        disagreements=tuple(outcome["disagreements"]), blocking=tuple(outcome["blocking"]))


def consume_full_engine_rank_reports(references: Sequence[Mapping], *, root: Path,
                                     device_ceilings: Sequence[int]) -> tuple[ReportVerdict, ...]:
    """Check each TP2 capture against its own ceiling; never pool rank capacity.

    Passing the ceiling check proves only that the captured Torch witness did
    not already exceed that rank's limit. Unobserved allocations and every
    fixed-resource/placement refusal remain owed, even below both ceilings.
    """
    if len(references) != 2 or len(device_ceilings) != 2:
        raise RuntimePriceError("rank reports require two reports and two own device ceilings")
    reports = [read_full_engine_resource_report(ref, root=root) for ref in references]
    first_world = reports[0]["observations"].get("rank_world")
    verdicts = []
    for rank, (ref, report, ceiling) in enumerate(zip(references, reports, device_ceilings)):
        if report["schema"] != REPORT_SCHEMA_V3:
            raise RuntimePriceError("rank reports require the v3 TP2 protocol")
        _equal(report["identity"]["run"]["rank"], rank, f"rank {rank} report rank")
        _equal(report["observations"]["rank_world"], first_world, f"rank {rank} world roster")
        ceiling = _integer(ceiling, f"rank {rank} own device ceiling")
        verdict = consume_full_engine_resource_report(ref, root=root)
        # Derive the witness from the raw allocation lifetimes, not the claimed
        # derived peak; a corrupted claim cannot make the ceiling comparison pass.
        peak = _simultaneous_peak(report["observations"]["torch_allocations"])
        if peak > ceiling:
            verdict = replace(verdict, blocking=verdict.blocking + (
                f"rank {rank} captured Torch peak {peak} exceeds its own device ceiling {ceiling}",))
        verdicts.append(verdict)
    return tuple(verdicts)
