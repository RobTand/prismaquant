"""Contracts for the pure artifact consumer, never runtime or GPU measurements.

Every fixture here is synthetic and says so. A positive fixture proves the
parser and the recomputation contract only; it establishes no measurement and
admits nothing. Each tampering test restates the outer artifact hash, so what
catches the defect is the semantic consumer rather than the checksum reader.
"""
import copy
import hashlib
import json
from pathlib import Path
import re

import pytest

from prismaquant.measured_runtime_prices import RuntimePriceError
from prismaquant import full_engine_resource_report as consumer
from prismaquant.full_engine_resource_report import (
    DOMAINS, ENVELOPE_MEMBERS, PLACEMENT_OBLIGATION, REPORT_SCHEMA, REPORT_SCHEMA_V2, TERMS,
    _placement_obligation, consume_full_engine_resource_report,
    read_full_engine_resource_report, recompute_derived_admission,
)

from tests.full_engine_report_fixtures import (
    SUPPLIED, written, supplied, stepped, CLOSED_UNITS, CLOSED_FIXED_SCRATCH, CLOSED_CANDIDATE_SCRATCH,
    CLOSED_LIVE_PEAK, CLOSED_STEPS, NON_STEP_ROWS, UNOWNED_NON_STEP_ROWS, closed_report, _simultaneous_peak_of)

MODULE = Path(consumer.__file__)


def consume(tmp_path, report, **kwargs):
    return consume_full_engine_resource_report(written(tmp_path, report), root=tmp_path, **kwargs)


def mutated(mutate):
    report = supplied()
    mutate(report)
    return report


# --------------------------------------------------------------------------
# The supplied artifact. Its correct verdict is a refusal that names why.
# --------------------------------------------------------------------------

def test_the_supplied_synthetic_report_refuses_and_names_its_open_domains_and_unclassified_allocation(tmp_path):
    verdict = consume(tmp_path, supplied())
    assert verdict.open_domains == ("worker_startup", "external_closure",
                                    "provenance_admission", "cache_capacity", "timing_partition")
    assert verdict.unclassified_allocations == ("0:4608:1",)
    assert verdict.expressible_terms == ()
    assert verdict.recomputed_scalar_budget_bytes is None
    for name in verdict.open_domains:
        assert any(name in reason for reason in verdict.blocking)
    assert any("0:4608:1" in reason and "unclassified" in reason for reason in verdict.blocking)
    assert "synthetic" in verdict.fixture_provenance


def test_the_consumer_recomputes_the_supplied_report_without_disagreeing_with_it(tmp_path):
    """Every number the producer declares reproduces from the raw observations."""
    assert consume(tmp_path, supplied()).disagreements == ()


def test_the_consumer_reads_the_artifact_and_never_the_serving_runtime():
    """The artifact travels; the code does not (AGENTS.md principle 5)."""
    source = MODULE.read_text(encoding="utf-8")
    assert re.search(r"^\s*(import|from)\s+\S*tessera", source, flags=re.MULTILINE) is None
    assert "subprocess" not in source and "importlib" not in source
    mentions = re.findall(r"tessera\S*", source)
    assert mentions, "the schema the artifact declares about itself should be named"
    for mention in mentions:
        # Every mention is part of a schema identifier, never a module path.
        assert re.match(r"tessera\.(full_engine_resource_report\.v[123]"
                        r"|full_engine_resource_(identity|partition)\.v1"
                        r"|full_engine_(ownership_observation|dense_startup_check|rank_world)\.v1"
                        r"|native_moe_workspace\.v1)",
                        mention), mention


def test_the_admission_gate_is_the_only_reader_of_this_recomputed_partition(tmp_path):
    """`admit_fixed_resources` reads it, and nothing else in the package may.

    The gate is the design's last prerequisite row ("integrate allocator
    admission"); its own contracts live in
    `tests/test_runtime_fixed_resource_admission.py`. An inline resource claim
    still refuses before any recomputation runs, because a claim is not
    evidence whatever it says.
    """
    from types import SimpleNamespace
    from prismaquant.runtime_provenance import admit_fixed_resources
    reference = written(tmp_path, {"full_model_resources": {"resident_bytes": 0}}, "fixed.json")
    table = SimpleNamespace(source_path=str(tmp_path / "table.json"),
                            fixed_resources_receipt_path=reference["path"],
                            fixed_resources_receipt_sha256=reference["sha256"])
    with pytest.raises(RuntimePriceError, match="must reference one recomputable"):
        admit_fixed_resources(table, {})
    root = MODULE.parent
    importers = [path.name for path in sorted(root.glob("*.py"))
                 if "full_engine_resource_report" in path.read_text(encoding="utf-8")
                 and path != MODULE]
    assert importers == ["runtime_provenance.py"]


# --------------------------------------------------------------------------
# The keystone: `derived` is a claim, never an input.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("term", TERMS)
def test_a_changed_derived_term_refuses_because_the_recomputation_disagrees(tmp_path, term):
    """The keystone, over every term. A candidate term is a per-unit table, so
    the claim is written in that shape and reaches the recomputation rather
    than stopping at the reader; a scalar in its place refuses too, which
    `test_a_per_unit_term_that_arrives_as_a_scalar_refuses` pins separately."""
    charged = ({"unit": 4096} if term in consumer.PER_UNIT_TERMS else 4096)

    def mutate(report):
        report["derived"]["terms"][term] = charged
        report["derived"]["scope"]["unavailable_terms"].remove(term)
    verdict = consume(tmp_path, mutated(mutate))
    # Every term of this report recomputes to null, so the claim disagrees on
    # its whole value; the per-unit form of the message is exercised where the
    # terms are genuinely expressible, in the closed fixture below.
    assert any(f"derived term {term} " in reason and "4096" in reason
               for reason in verdict.disagreements)
    assert any("unavailable terms" in reason for reason in verdict.disagreements)


def test_a_changed_derived_scalar_budget_refuses_because_the_recomputation_disagrees(tmp_path):
    verdict = consume(tmp_path, mutated(lambda r: r["derived"].update(scalar_budget_bytes=20 * 1024**3)))
    assert any("scalar budget is 21474836480" in reason and "recomputes None" in reason
               for reason in verdict.disagreements)


def test_a_zero_derived_total_is_not_an_unknown_one(tmp_path):
    """`None` and `0` are different claims and the comparison is type-strict."""
    verdict = consume(tmp_path, mutated(lambda r: r["derived"]["terms"].update(fixed_scratch=0)))
    assert any("derived term fixed_scratch is 0" in reason for reason in verdict.disagreements)


def test_a_changed_observed_live_peak_refuses_as_not_the_simultaneous_maximum(tmp_path):
    """512 + 512 + 1024 is a sum of per-allocation maxima, not a peak."""
    verdict = consume(tmp_path, mutated(
        lambda r: r["observations"].update(torch_observed_live_peak_bytes=2048)))
    assert any("maximum simultaneous sum" in reason for reason in verdict.disagreements)


# --------------------------------------------------------------------------
# Envelope and reader refusals, before any arithmetic.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("schema", [None, "", "tessera.full_engine_resource_capture.v1",
                                    "tessera.full_engine_raw_resource_ledger.v1",
                                    "tessera.full_engine_resource_report.v4"])
def test_a_foreign_schema_refuses(tmp_path, schema):
    report = supplied()
    if schema is None:
        del report["schema"]
    else:
        report["schema"] = schema
    with pytest.raises(RuntimePriceError, match="unsupported schema"):
        consume(tmp_path, report)


@pytest.mark.parametrize("member", ENVELOPE_MEMBERS)
def test_a_missing_envelope_member_refuses(tmp_path, member):
    with pytest.raises(RuntimePriceError, match="missing envelope member " + member):
        consume(tmp_path, mutated(lambda r: r.pop(member)))


def test_an_unnamed_envelope_field_is_accepted_and_read_by_nothing(tmp_path):
    """An additive envelope member moves no recomputed value (#1548); one the
    producer marks must-understand, and this consumer does not know, refuses."""
    assert consume(tmp_path, mutated(lambda r: r.update(admission="qualified"))) == consume(
        tmp_path, supplied())
    with pytest.raises(RuntimePriceError, match="must-understand"):
        consume(tmp_path, mutated(lambda r: r.update(admission="qualified",
                                                      must_understand=["admission"])))


def test_a_boolean_where_an_integer_is_declared_refuses(tmp_path):
    """`True` is an instance of `int` in Python. It is not one here."""
    with pytest.raises(RuntimePriceError, match="expected integer"):
        consume(tmp_path, mutated(
            lambda r: r["observations"]["torch_allocations"][0].update(bytes=True)))


@pytest.mark.parametrize("literal", [b"NaN", b"Infinity", b"-Infinity"])
def test_a_nonfinite_numeric_field_refuses(tmp_path, literal):
    """`json.loads` accepts these by default; the artifact reader does not."""
    raw = SUPPLIED.read_bytes().replace(b'"torch_observed_live_peak_bytes": 1536',
                                        b'"torch_observed_live_peak_bytes": ' + literal)
    assert literal in raw
    with pytest.raises(RuntimePriceError, match="invalid JSON artifact"):
        consume_full_engine_resource_report(written(tmp_path, raw), root=tmp_path)


def test_a_duplicate_json_key_refuses(tmp_path):
    raw = SUPPLIED.read_bytes().replace(b'"schema": "tessera.full_engine_resource_report.v1"',
                                        b'"schema": "tessera.full_engine_resource_report.v1",'
                                        b' "schema": "tessera.full_engine_resource_report.v1"', 1)
    with pytest.raises(RuntimePriceError, match="duplicate JSON key"):
        consume_full_engine_resource_report(written(tmp_path, raw), root=tmp_path)


def test_a_negative_size_refuses(tmp_path):
    with pytest.raises(RuntimePriceError, match="expected integer >= 0"):
        consume(tmp_path, mutated(
            lambda r: r["observations"]["torch_allocations"][0].update(bytes=-512)))


def test_an_unknown_enum_value_refuses(tmp_path):
    with pytest.raises(RuntimePriceError, match="unknown value"):
        consume(tmp_path, mutated(
            lambda r: r["observations"]["torch_allocations"][0].update(lifetime_scope="maybe")))


def test_a_tampered_report_that_keeps_its_old_hash_refuses_at_the_digest(tmp_path):
    report = mutated(lambda r: r["derived"].update(scalar_budget_bytes=1))
    reference = written(tmp_path, report)
    reference["sha256"] = hashlib.sha256(SUPPLIED.read_bytes()).hexdigest()
    with pytest.raises(RuntimePriceError, match="artifact SHA-256"):
        consume_full_engine_resource_report(reference, root=tmp_path)


# --------------------------------------------------------------------------
# The named refusals of the merged design.
# --------------------------------------------------------------------------

def test_a_reused_pointer_generation_refuses(tmp_path):
    def mutate(report):
        rows = report["observations"]["torch_allocations"]
        rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(RuntimePriceError, match="pointer generation is reused"):
        consume(tmp_path, mutated(mutate))


def test_an_allocation_identity_that_hides_its_generation_refuses(tmp_path):
    with pytest.raises(RuntimePriceError, match="does not name its device, address and generation"):
        consume(tmp_path, mutated(
            lambda r: r["observations"]["torch_allocations"][2].update(allocation_id="0:4608")))


@pytest.mark.parametrize("mutation", ["completed_without_requested", "freed_before_allocated",
                                      "settled_out_of_order", "live_at_a_later_checkpoint"])
def test_a_live_free_mismatch_refuses(tmp_path, mutation):
    report = supplied()
    row = report["observations"]["torch_allocations"][2]
    if mutation == "completed_without_requested":
        row["free_requested_index"] = None
        with pytest.raises(RuntimePriceError, match="requested free"):
            consume(tmp_path, report)
    elif mutation == "freed_before_allocated":
        row.update(free_requested_index=2, free_completed_index=3)
        with pytest.raises(RuntimePriceError, match="must follow the allocation"):
            consume(tmp_path, report)
    elif mutation == "settled_out_of_order":
        row.update(free_requested_index=10, free_completed_index=9)
        with pytest.raises(RuntimePriceError, match="settle in order"):
            consume(tmp_path, report)
    else:
        # Freed at 7, yet the `unit_end` checkpoint at index 8 still owns it.
        row.update(free_requested_index=7, free_completed_index=7)
        verdict = consume(tmp_path, report)
        assert any("does not list the owned storages live at its index" in reason
                   for reason in verdict.disagreements)


@pytest.mark.parametrize("mutation", ["omitted_extent", "omitted_owner", "omitted_unit"])
def test_an_omitted_unit_owner_or_extent_refuses(tmp_path, mutation):
    report = supplied()
    if mutation == "omitted_extent":
        report["partition"]["membership"] = [report["partition"]["membership"][0]]
        expected = "not the ones this consumer classifies"
    elif mutation == "omitted_owner":
        report["observations"]["torch_allocations"][0]["observed_owners"] = ["embedding.weight"]
        expected = "another owner count"
    else:
        report["partition"]["units"] = []
        expected = "the partition's units are not the units this consumer recomputes"
    assert any(expected in reason for reason in consume(tmp_path, report).disagreements)


def test_a_duplicate_alias_refuses(tmp_path):
    def mutate(report):
        rows = report["observations"]["torch_allocations"]
        rows[2]["observed_owners"] = ["lm_head.weight"]
    assert any("duplicate alias claimed by two backings" in reason
               for reason in consume(tmp_path, mutated(mutate)).disagreements)


def test_a_repeated_alias_inside_one_storage_refuses(tmp_path):
    with pytest.raises(RuntimePriceError, match="duplicate entry"):
        consume(tmp_path, mutated(
            lambda r: r["observations"]["checkpoints"][0]["storages"][0].update(
                owners=["embedding.weight", "embedding.weight"])))


def test_a_candidate_and_fixed_overlap_refuses(tmp_path):
    def mutate(report):
        report["observations"]["torch_allocations"][0]["observed_categories"] = ["candidate", "fixed"]
    verdict = consume(tmp_path, mutated(mutate))
    assert any("claimed by two owner classes (candidate, fixed)" in reason
               for reason in verdict.disagreements)
    # It also stops being classified at all, which nulls every term.
    assert "0:4096:1" in verdict.unclassified_allocations


def test_a_missing_parent_segment_refuses(tmp_path):
    """A Torch suballocation and its CUDA segment are two views of one backing."""
    def mutate(report):
        report["observations"]["torch_allocations"][0]["allocator_block_bytes_observed"] = [256]
    assert any("no observed parent segment large enough" in reason
               for reason in consume(tmp_path, mutated(mutate)).disagreements)


@pytest.mark.parametrize("mutation", ["unknown_status", "handled_while_unavailable", "domain_issue"])
def test_an_unknown_allocation_api_refuses(tmp_path, mutation):
    report = supplied()
    domains = report["observations"]["cuda_argument_domains"]
    if mutation == "unknown_status":
        domains["status"] = "partially_observed"
        with pytest.raises(RuntimePriceError, match="unknown value"):
            consume(tmp_path, report)
        return
    if mutation == "handled_while_unavailable":
        domains["handled_api_keys"] = ["cudaMallocAsync"]
        expected = "declares itself unavailable"
    else:
        domains["issues"] = ["unhandled allocation API"]
        expected = "unresolved issues"
    assert any(expected in reason for reason in consume(tmp_path, report).disagreements)


@pytest.mark.parametrize("key", ["model_sha256", "runtime_manifest_sha256", "workload_sha256",
                                 "configuration_sha256", "assignment_sha256"])
def test_a_stale_source_workload_or_runtime_refuses(tmp_path, key):
    verdict = consume(tmp_path, supplied(), expected_run_identity={key: "b" * 64})
    assert any(f"stale {key}" in reason for reason in verdict.disagreements)


def test_a_calibration_identity_is_not_expressible_so_its_absence_blocks(tmp_path):
    """`identity.run` carries no `calibration_sha256`, so stale calibration can
    only be refused through the workload member, which carries none either."""
    assert "calibration_sha256" not in supplied()["identity"]["run"]
    verdict = consume(tmp_path, supplied(), expected_run_identity={"calibration_sha256": "b" * 64})
    assert any("declares no calibration_sha256" in reason for reason in verdict.disagreements)
    assert any("no calibration identity" in reason for reason in verdict.blocking)


def test_a_partition_of_another_run_refuses(tmp_path):
    def mutate(report):
        report["partition"]["identity"]["model_sha256"] = "b" * 64
    assert any("differs from the report identity" in reason
               for reason in consume(tmp_path, mutated(mutate)).disagreements)


def test_a_partition_of_another_capture_refuses(tmp_path):
    def mutate(report):
        report["partition"]["capture_sha256"] = "b" * 64
    assert any("names a different capture" in reason
               for reason in consume(tmp_path, mutated(mutate)).disagreements)


@pytest.mark.parametrize("domain", [name for name in DOMAINS if name != "history_join"])
def test_a_domain_that_closes_where_the_consumer_cannot_refuses(tmp_path, domain):
    """Altered cache capacity, a missing timing tail and overlapping streams
    reach this consumer only as a domain state, because the report carries no
    timing or stream observation to recompute. The startup and cache domains
    have closing conditions now, and this fixture supplies neither
    observation, so a document that closes them anyway is still a claim the
    consumer cannot reproduce."""
    def mutate(report):
        report["partition"]["domains"][domain] = {
            "state": "closed", "reason": None, "evidence": ["checkpoints"]}
    verdict = consume(tmp_path, mutated(mutate))
    assert any(f"calls domain {domain} closed where this consumer recomputes it as not closed"
               in reason for reason in verdict.disagreements)


def test_the_two_checkable_domains_close_only_on_their_own_observed_condition(tmp_path):
    """`history_join` reads the unattributed external records and
    `external_closure` reads the external native peak. The startup and cache
    domains close on their own observation shapes (see the fixed-terms fixture
    below), and this capture supplies neither, so both stay open here."""
    assert consume(tmp_path, supplied()).disagreements == ()

    def unattributed(report):
        report["observations"]["unattributed_external_records"] = [{"record": 1}]
    assert any("calls domain history_join closed where this consumer recomputes it as not closed"
               in reason for reason in consume(tmp_path, mutated(unattributed)).disagreements)

    def external(report):
        report["observations"]["external_native_peak_bytes"] = 4096
    assert any("calls domain external_closure open where this consumer recomputes it as closed"
               in reason for reason in consume(tmp_path, mutated(external)).disagreements)


def test_the_owed_observations_are_named_and_null_rather_than_absent(tmp_path):
    """A capture that did not observe something says so by name.

    The four domains with no consumer-checkable closing condition would close
    on these; v1 carries each as an explicit null, so "not observed" is
    distinguishable from "the producer dropped it", and dropping one is a
    refusal rather than a silent gap.
    """
    report = supplied()
    assert set(consumer.OWED_OBSERVATIONS) <= set(report["observations"])
    assert all(report["observations"][name] is None for name in consumer.OWED_OBSERVATIONS)

    for name in consumer.OWED_OBSERVATIONS:
        def mutate(report, name=name):
            del report["observations"][name]
        with pytest.raises(RuntimePriceError, match="missing field"):
            consume(tmp_path, mutated(mutate))


@pytest.mark.parametrize("name", list(consumer.OWED_OBSERVATIONS))
def test_an_owed_observation_that_carries_a_value_refuses(tmp_path, name):
    """v1 defines no shape for these, so a value here is something no consumer
    can recompute a term or close a domain from. Reading one would be trusting
    the producer's own word, which is the failure this consumer exists to
    prevent."""
    def mutate(report):
        report["observations"][name] = [{"claimed": 4096}]
    with pytest.raises(RuntimePriceError, match="defines no shape for it"):
        consume(tmp_path, mutated(mutate))


def test_a_domain_that_closes_on_evidence_the_envelope_does_not_carry_refuses(tmp_path):
    """Evidence names an observation, and the consumer goes and looks."""
    def mutate(report):
        report["partition"]["domains"]["history_join"]["evidence"] = ["kv_measurements"]
    with pytest.raises(RuntimePriceError, match="names no observation this report carries"):
        consume(tmp_path, mutated(mutate))


def test_the_partition_owns_the_domains_and_derived_cannot_restate_them(tmp_path):
    """Two copies of one claim are two things that can drift apart. `derived`
    carries the numbers; `partition` carries the domain states the numbers
    depend on. A `derived` that restates them -- even contradicting them -- is
    an unnamed field this consumer never reads (#1548), so the verdict is the
    partition's."""
    report = supplied()
    assert "domains" in report["partition"]
    assert "domains" not in report["derived"]

    def mutate(report):
        restated = copy.deepcopy(report["partition"]["domains"])
        for record in restated.values():
            record.update(state="closed", evidence=["capture_sha256"], reason=None)
        report["derived"]["domains"] = restated
    assert consume(tmp_path, mutated(mutate)) == consume(tmp_path, supplied())


def test_a_domain_that_closes_without_evidence_refuses(tmp_path):
    def mutate(report):
        report["partition"]["domains"]["cache_capacity"] = {"state": "closed", "reason": None,
                                                            "evidence": []}
    with pytest.raises(RuntimePriceError, match="evidence must be present exactly when"):
        consume(tmp_path, mutated(mutate))


def test_a_foreign_rank_or_device_refuses(tmp_path):
    def mutate(report):
        rows = report["observations"]["torch_allocations"]
        rows[0]["allocation_id"] = "1:4096:1"
        for checkpoint in report["observations"]["checkpoints"]:
            for storage in checkpoint["storages"]:
                if storage["allocation_id"] == "0:4096:1":
                    storage["allocation_id"] = "1:4096:1"
        for row in report["partition"]["membership"]:
            if row["allocation_id"] == "0:4096:1":
                row["allocation_id"] = "1:4096:1"
    assert any("is on a foreign device" in reason
               for reason in consume(tmp_path, mutated(mutate)).disagreements)


@pytest.mark.parametrize("member,key,value", [
    ("execution", "topology", "tp2"),
    ("execution", "graph_mode", "graph"),
    ("execution", "residency", "streamed"),
])
def test_an_unsupported_boundary_refuses(tmp_path, member, key, value):
    with pytest.raises(RuntimePriceError, match="unsupported " + key):
        consume(tmp_path, mutated(lambda r: r[member].update({key: value})))


@pytest.mark.parametrize("key,value", [
    ("topology", "tp2_rank_sum"),
    ("allocation_scope", "host_and_device"),
    ("invariance", "every assignment the allocator may pick"),
])
def test_an_unsupported_derived_scope_refuses(tmp_path, key, value):
    with pytest.raises(RuntimePriceError, match="unsupported " + key):
        consume(tmp_path, mutated(lambda r: r["derived"]["scope"].update({key: value})))


@pytest.mark.parametrize("label", ["shared", "unknown"])
def test_assignment_dependent_shared_state_stays_unclassified_and_nulls_every_term(tmp_path, label):
    def mutate(report):
        report["observations"]["torch_allocations"][0]["observed_categories"] = [label]
    verdict = consume(tmp_path, mutated(mutate))
    assert "0:4096:1" in verdict.unclassified_allocations
    assert verdict.recomputed_terms == {name: None for name in TERMS}
    assert any("neither classification nor invariance" in reason for reason in verdict.blocking)


def test_a_transient_freed_outside_every_unit_interval_stays_unclassified(tmp_path):
    """No declared step boundary, so once-per-step and never-again are both fills."""
    def mutate(report):
        report["observations"]["torch_allocations"][0].update(
            free_requested_index=11, free_completed_index=12)
        report["observations"]["checkpoints"] = []
        report["partition"]["membership"] = [
            row for row in report["partition"]["membership"] if row["allocation_id"] != "0:4096:1"]
    verdict = consume(tmp_path, mutated(mutate))
    assert "0:4096:1" in verdict.unclassified_allocations
    assert any("no complete declared step boundary covers this capture" in reason
               for reason in verdict.blocking)


def test_the_fixture_charges_the_hand_computed_peaks(tmp_path):
    """The constants above are the expected numbers; the fixture's sweep has to
    reproduce them before any test reads a term out of the consumer."""
    terms = closed_report()["derived"]["terms"]
    assert terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH == 5000
    assert terms["candidate_scratch"] == CLOSED_CANDIDATE_SCRATCH


def test_the_fixture_observes_the_live_peak_it_was_written_against(tmp_path):
    """The hand-computed peak, so an appended row is visible as a change here
    rather than only inside the consumer that reads it."""
    report = closed_report()
    assert report["observations"]["torch_observed_live_peak_bytes"] == CLOSED_LIVE_PEAK == 14044
    assert consume(tmp_path, report).disagreements == ()


def test_a_peak_is_a_sweep_and_not_a_sum_of_per_allocation_maxima(tmp_path):
    verdict = consume(tmp_path, closed_report())
    assert verdict.disagreements == ()
    assert verdict.recomputed_terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH == 5000
    assert verdict.recomputed_terms["fixed_scratch"] < 1000 + 2000 + 3000


def test_frees_settle_before_allocations_at_the_same_index(tmp_path):
    """unit.b frees 1200 at index 34 and allocates 1300 at index 34."""
    verdict = consume(tmp_path, closed_report())
    assert verdict.recomputed_terms["candidate_scratch"]["unit.b"] == 1300
    assert verdict.recomputed_terms["candidate_scratch"]["unit.b"] < 1200 + 1300


def test_a_candidate_term_is_one_charge_per_unit_and_not_a_reduction(tmp_path):
    """The term is the per-unit breakdown the declared invariance promises,
    "one complete assignment, one row per unit". Reducing it is the
    composition's job: `sum` for residency, `max` for the transients. A term
    that arrived already reduced could not be audited per unit, and two units
    trading the same bytes would look identical to two units that did not."""
    verdict = consume(tmp_path, closed_report())
    charges = verdict.recomputed_terms["candidate_scratch"]
    assert charges == CLOSED_CANDIDATE_SCRATCH == {"unit.a": 1500, "unit.b": 1300}
    assert set(charges) == set(CLOSED_UNITS)
    assert charges != max(charges.values())
    assert charges != sum(charges.values())


def test_a_per_unit_charge_that_differs_refuses_even_when_its_max_and_sum_agree(tmp_path):
    """The test that proves the comparison is per unit.

    unit.a and unit.b swap charges. `max` is 1500 either way and `sum` is 2800
    either way, so every reduction of this term agrees with the producer while
    both units are wrong. Only a unit-by-unit comparison sees it, and the
    refusal names the unit."""
    report = closed_report()
    swapped = {"unit.a": CLOSED_CANDIDATE_SCRATCH["unit.b"],
               "unit.b": CLOSED_CANDIDATE_SCRATCH["unit.a"]}
    assert max(swapped.values()) == max(CLOSED_CANDIDATE_SCRATCH.values())
    assert sum(swapped.values()) == sum(CLOSED_CANDIDATE_SCRATCH.values())
    report["derived"]["terms"]["candidate_scratch"] = swapped
    verdict = consume(tmp_path, report)
    assert any("candidate_scratch charges unit 'unit.a' 1300 where this consumer recomputes 1500"
               in reason for reason in verdict.disagreements)
    assert any("candidate_scratch charges unit 'unit.b' 1500 where this consumer recomputes 1300"
               in reason for reason in verdict.disagreements)


def test_a_per_unit_term_that_drops_a_unit_refuses(tmp_path):
    """Every unit gets a charge, including one whose charge is zero; a term
    that omits a unit is a term nothing can audit against the roster."""
    report = closed_report()
    report["derived"]["terms"]["candidate_scratch"] = {"unit.a": CLOSED_CANDIDATE_SCRATCH["unit.a"]}
    verdict = consume(tmp_path, report)
    assert any("candidate_scratch charges no unit 'unit.b'" in reason
               for reason in verdict.disagreements)


def test_a_per_unit_term_that_arrives_as_a_scalar_refuses(tmp_path):
    """A `max` where a mapping belongs is the defect this shape prevents."""
    report = closed_report()
    report["derived"]["terms"]["candidate_scratch"] = max(CLOSED_CANDIDATE_SCRATCH.values())
    with pytest.raises(RuntimePriceError, match="expected a per-unit charge table"):
        consume(tmp_path, report)


def test_a_fully_recomputing_report_still_expresses_no_scalar_budget(tmp_path):
    """Four of the six domains have no closing condition this schema emits, so
    at v1 the resident, activation and KV terms can never become numbers and
    the composition can never complete."""
    verdict = consume(tmp_path, closed_report())
    assert verdict.disagreements == ()
    assert verdict.expressible_terms == ("fixed_scratch", "candidate_scratch")
    assert verdict.recomputed_scalar_budget_bytes is None
    assert any("no scalar device budget is expressible" in reason for reason in verdict.blocking)


@pytest.mark.parametrize("wrong", [6000, CLOSED_FIXED_SCRATCH + 1, 0])
def test_a_changed_derived_total_on_an_agreeing_report_refuses(tmp_path, wrong):
    """The keystone on a report whose terms are genuinely expressible, so it
    cannot pass on all-null terms."""
    report = closed_report()
    assert report["derived"]["terms"]["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    report["derived"]["terms"]["fixed_scratch"] = wrong
    verdict = consume(tmp_path, report)
    assert any(f"derived term fixed_scratch is {wrong}" in reason
               for reason in verdict.disagreements)


def test_a_kv_charge_refuses_while_its_own_domain_is_not_closed(tmp_path):
    """`kv` is a real owner class and the fixture carries a KV backing, so
    `fixed_kv` is recomputable arithmetic: the sum of the resident KV rows.
    What it waits on is `cache_capacity`, which no report closes at this
    schema version, so any number here is a charge the gate may not read."""
    report = closed_report()
    report["derived"]["terms"]["fixed_kv"] = 2048
    report["derived"]["scope"]["unavailable_terms"].remove("fixed_kv")
    verdict = consume(tmp_path, report)
    assert "cache_capacity" in verdict.open_domains
    assert any("derived term fixed_kv is 2048 where this consumer recomputes None" in reason
               for reason in verdict.disagreements)


def test_a_kv_backing_is_classified_rather_than_left_unclassified(tmp_path):
    """Dropping `kv` from the owner classes would unclassify a real row and
    null every term on any capture that has one."""
    verdict = consume(tmp_path, closed_report())
    assert verdict.unclassified_allocations == ()
    assert verdict.disagreements == ()


# --------------------------------------------------------------------------
# The three fields tessera#450 added after this consumer froze its field sets:
# `partition.domains_source`, `partition.uncharged_allocations` and
# `partition.scope.uncharged_allocation_count`.
# --------------------------------------------------------------------------

#: `0:5000:1` is a candidate scratch row charged to `unit.a`. Stripped of its
#: unit it stays classified and every candidate term, being keyed by unit,
#: reaches nothing that holds it.
UNCHARGED_ID = "0:5000:1"
UNCHARGED_ROW = {"allocation_id": UNCHARGED_ID, "bytes": 700, "owner_class": "candidate",
                 "lifetime_class": "scratch", "unit": None,
                 "reason": "a candidate allocation carrying no unit is charged by no per-unit term"}


def uncharged_report():
    """A closed report with exactly one classified row no term charges."""
    report = closed_report()
    for allocation in report["observations"]["torch_allocations"]:
        if allocation["allocation_id"] == UNCHARGED_ID:
            allocation["scope_stack"] = []
            allocation["unit_invocation"] = None
    for row in report["partition"]["membership"]:
        if row["allocation_id"] == UNCHARGED_ID:
            row["unit"] = None
    # Every term is null on both sides: an uncharged row is bytes the engine
    # holds that the seven-term composition never adds, so a composition over
    # them is short by exactly the amount nobody may notice.
    for member in (report["partition"], report["derived"]):
        member["terms"] = {name: None for name in TERMS}
        member["scope"]["unavailable_terms"] = sorted(TERMS)
        member["scope"]["expressible"] = False
        member["scope"]["uncharged_allocation_count"] = 1
        # An off-step price needs the same join a scratch term needs, and an
        # uncharged row could itself be off-step, so the price goes null while
        # the count stays readable.
        member["non_step_transient_peak_bytes"] = None
    report["partition"]["uncharged_allocations"] = [dict(UNCHARGED_ROW)]
    return report


def test_a_partition_whose_domains_were_supplied_refuses_by_name(tmp_path):
    """Supplied domains close because a caller passed them, not on evidence,
    and a report assembled over them would emit every term on that word."""
    def mutate(report):
        report["partition"]["domains_source"] = "supplied"
    with pytest.raises(RuntimePriceError, match="domains_source is 'supplied'"):
        consume(tmp_path, mutated(mutate))


def test_an_unknown_domains_source_refuses_rather_than_being_read_as_derived(tmp_path):
    def mutate(report):
        report["partition"]["domains_source"] = "measured"
    with pytest.raises(RuntimePriceError, match="domains source: unknown value 'measured'"):
        consume(tmp_path, mutated(mutate))


def test_the_supplied_report_carries_the_three_added_fields_and_still_recomputes(tmp_path):
    """The fields tessera#450 added are declared here, so the frozen envelope
    reads instead of refusing every report the producer now builds."""
    report = supplied()
    assert report["partition"]["domains_source"] == "derived"
    assert report["partition"]["uncharged_allocations"] == []
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        assert scope["uncharged_allocation_count"] == 0
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()


def test_an_uncharged_allocation_the_producer_omits_refuses_because_the_consumer_derives_it(tmp_path):
    """The producer's list is a claim. Undercounting is the one error
    direction that must never be silent: it hands a gate a budget smaller than
    the engine needs, and on unified memory that is an OOM."""
    report = uncharged_report()
    report["partition"]["uncharged_allocations"] = []
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        scope["uncharged_allocation_count"] = 0
    verdict = consume(tmp_path, report)
    assert any("uncharged allocations are not the ones this consumer finds no term charges" in reason
               for reason in verdict.disagreements), verdict.disagreements


def test_an_uncharged_count_that_disagrees_with_its_own_list_refuses(tmp_path):
    report = uncharged_report()
    report["partition"]["scope"]["uncharged_allocation_count"] = 0
    report["derived"]["scope"]["uncharged_allocation_count"] = 4
    verdict = consume(tmp_path, report)
    for member in ("partition", "derived"):
        assert any(f"the {member} scope claims another uncharged allocation count" in reason
                   for reason in verdict.disagreements), verdict.disagreements


def test_an_uncharged_allocation_placed_in_another_cell_refuses(tmp_path):
    """Set membership alone would pass a row whose owner or unit was restated."""
    report = uncharged_report()
    report["partition"]["uncharged_allocations"][0]["unit"] = "unit.a"
    verdict = consume(tmp_path, report)
    assert any(f"uncharged allocation {UNCHARGED_ID} is placed in another cell" in reason
               for reason in verdict.disagreements), verdict.disagreements


def test_an_uncharged_allocation_nulls_every_term_and_blocks_the_budget(tmp_path):
    """`fixed_scratch` and `candidate_scratch` are otherwise expressible on
    this fixture, so a term surviving here would be a composition that omits
    an allocation and says nothing."""
    assert consume(tmp_path, closed_report()).expressible_terms == ("fixed_scratch",
                                                                    "candidate_scratch")
    verdict = consume(tmp_path, uncharged_report())
    assert verdict.disagreements == ()
    assert verdict.expressible_terms == ()
    assert verdict.recomputed_scalar_budget_bytes is None
    assert any(f"allocation {UNCHARGED_ID} is classified (candidate, scratch) but no term "
               "charges it" in reason for reason in verdict.blocking), verdict.blocking


def test_an_uncharged_row_naming_no_classified_allocation_refuses(tmp_path):
    """Uncharged rows restate membership rows; one that names nothing is a
    fourth partition of an allocation this report never classified."""
    def mutate(report):
        report["partition"]["uncharged_allocations"] = [dict(UNCHARGED_ROW, allocation_id="0:1:9")]
    with pytest.raises(RuntimePriceError, match="uncharged allocation '0:1:9' is not a classified"):
        consume(tmp_path, mutated(mutate))


def test_the_reader_returns_the_report_it_validated(tmp_path):
    report = closed_report()
    assert read_full_engine_resource_report(written(tmp_path, report), root=tmp_path) == report


# --------------------------------------------------------------------------
# Step-scoped ownership (tessera#451). A declared engine step is what licenses
# the off-step class: without one, an allocation freed outside every unit
# interval is unclassified, and with a partial one it stays unclassified,
# because a row live during no *declared* step may be live during an
# undeclared one.
# --------------------------------------------------------------------------

def test_the_stepped_synthetic_report_round_trips_with_complete_coverage(tmp_path):
    """The producer's own output for a capture that declared its engine step."""
    report = stepped()
    assert report["observations"]["step_coverage"]["state"] == "complete"
    assert report["observations"]["step_intervals"] == [
        {"step_id": "step:0", "begin_index": 3, "end_index": 8}]
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        assert scope["step_coverage"] == "complete"
    assert report["derived"]["placement_obligation"] == PLACEMENT_OBLIGATION
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert "synthetic" in verdict.fixture_provenance


def test_the_supplied_report_declares_no_step_and_says_so(tmp_path):
    report = supplied()
    assert report["observations"]["step_intervals"] is None
    assert report["observations"]["step_coverage"]["state"] == "unobserved"
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert any("step coverage is 'unobserved'" in reason for reason in verdict.blocking)


def test_an_allocation_contained_in_one_declared_step_is_step_scratch(tmp_path):
    """Outside every unit interval, inside one step: charged once per step."""
    row = ("0:13000:1", 9, 23, 400, "outside_units", "fixed", "scratch", None)
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=[row]))
    assert verdict.disagreements == ()
    assert verdict.recomputed_non_step_transient_peak_bytes == 0
    assert verdict.recomputed_terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH + 400


def test_an_allocation_live_across_a_step_boundary_is_carried_not_scratch(tmp_path):
    """Overlapping a step without being contained in one is an activation:
    the bytes survive the boundary, exactly as a row outliving its unit does."""
    row = ("0:13000:1", 20, 30, 400, "outside_units", "fixed", "activation", None)
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=[row]))
    # No disagreement means the consumer put the row in the `activation` cell
    # the fixture declares for it. The term itself stays null: every activation
    # term depends on `worker_startup`, which closes only on a startup
    # observation this capture does not carry.
    assert verdict.disagreements == ()
    assert verdict.recomputed_terms["fixed_activation"] is None
    assert verdict.recomputed_terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    assert verdict.recomputed_non_step_transient_peak_bytes == 0


def test_an_allocation_live_during_no_declared_step_is_priced_but_never_charged(tmp_path):
    """It is named, counted and priced beside the composition, not inside it.
    The seven terms price one engine step and it is live during none of them."""
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    assert [row["allocation_id"] for row in report["partition"]["non_step_allocations"]] == \
        ["0:12000:1"]
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert verdict.recomputed_non_step_transient_peak_bytes == 7000
    assert verdict.recomputed_terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    assert verdict.recomputed_terms["candidate_scratch"] == CLOSED_CANDIDATE_SCRATCH
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        assert scope["non_step_allocation_count"] == 1


def test_an_off_step_allocation_no_census_saw_is_classified_without_an_owner(tmp_path):
    """An owner class is required exactly where a term reads one.

    Tessera #478. A startup transient allocated and freed between two
    checkpoints is in no census, so it carries no owner category. Its lifetime
    is decided without one, and no composition term charges an off-step row --
    so requiring a class refused the whole report for a field nothing reads.
    On the a5 capture that is 19,828 of 21,104 unclassified rows, 79.5 GB of
    80.2 GB.
    """
    report = closed_report(steps=CLOSED_STEPS, rows=UNOWNED_NON_STEP_ROWS)
    assert [row["allocation_id"] for row in report["partition"]["non_step_allocations"]] == \
        ["0:12500:1"]
    assert report["partition"]["non_step_allocations"][0]["owner_class"] is None
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert verdict.unclassified_allocations == ()
    assert verdict.recomputed_non_step_transient_peak_bytes == 7000
    assert verdict.recomputed_terms["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    assert verdict.recomputed_terms["candidate_scratch"] == CLOSED_CANDIDATE_SCRATCH


def test_an_owner_is_still_required_wherever_a_term_charges_the_row(tmp_path):
    """The other half of the same rule. A row live while a declared step runs
    is one some term charges, so it needs the class that says which."""
    row = ("0:12600:1", 9, 23, 400, "outside_units", None, "unclassified", None)
    report = closed_report(steps=CLOSED_STEPS, rows=[row])
    verdict = consume(tmp_path, report)
    assert verdict.unclassified_allocations == ("0:12600:1",)
    assert verdict.recomputed_terms == {name: None for name in TERMS}
    assert any("no single supported owner category" in reason for reason in verdict.blocking)


def test_a_shared_owner_still_supplies_neither_classification_nor_invariance(tmp_path):
    """`shared` is the producer saying it did not resolve the invariance. An
    off-step row needs none; a row a term charges is refused exactly as before."""
    row = ("0:12700:1", 9, 23, 400, "outside_units", "shared", "unclassified", None)
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=[row]))
    assert verdict.unclassified_allocations == ("0:12700:1",)
    assert any("shared or unknown ownership" in reason for reason in verdict.blocking)


def test_partial_step_coverage_refuses_the_same_row_the_complete_one_classifies(tmp_path):
    """Partial and unobserved behave identically, which is how this consumer
    behaved before any step could be declared at all."""
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    report["observations"]["step_coverage"].update(
        executed=3, state="partial",
        reason="a step interval was declared for only some of the engine steps this "
               "capture executed")
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        scope["step_coverage"] = "partial"
    verdict = consume(tmp_path, report)
    assert verdict.unclassified_allocations == ("0:12000:1",)
    assert verdict.recomputed_terms == {name: None for name in TERMS}
    assert verdict.recomputed_non_step_transient_peak_bytes is None
    assert any("step coverage is 'partial'" in reason for reason in verdict.blocking)
    assert any("no complete declared step boundary covers this capture" in reason
               for reason in verdict.blocking)


def test_a_declared_interval_spanning_two_steps_refuses(tmp_path):
    """Two steps that overlap contradict each other about which step an
    allocation was live during, so neither bounds it."""
    def mutate(report):
        report["observations"]["step_intervals"] = [
            {"step_id": "step:0", "begin_index": 8, "end_index": 40},
            {"step_id": "step:1", "begin_index": 28, "end_index": 42}]
    with pytest.raises(RuntimePriceError, match="spans the extent of step 'step:1'"):
        consume(tmp_path, mutate_stepped(mutate))


def test_a_unit_invocation_spanning_two_steps_refuses(tmp_path):
    """The other reading of the same contradiction. A unit runs inside one
    engine step, so the producer refuses a unit interval that overlaps a step
    without being contained in it. The report carries no unit intervals, so the
    contradiction is read off an allocation that ran inside one: it is live over
    [20, 30), which overlaps both declared steps and is contained in neither."""
    row = ("0:15000:1", 20, 30, 400, "inside_unit", "fixed", "scratch", "unit.a")
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=[row]))
    assert verdict.disagreements == (
        "allocation 0:15000:1 ran inside a unit invocation that spans a declared "
        "step boundary, which no capture may declare",)


def test_a_unit_invocation_inside_one_step_is_not_a_crossing(tmp_path):
    """The same row moved inside `step:0` is the control: the check bites on
    the crossing rather than on every allocation that names a unit."""
    row = ("0:15000:1", 20, 23, 400, "inside_unit", "fixed", "scratch", "unit.a")
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=[row]))
    assert verdict.disagreements == ()


def test_a_declared_interval_that_is_reversed_or_empty_refuses(tmp_path):
    def mutate(report):
        report["observations"]["step_intervals"][0]["end_index"] = 8
    with pytest.raises(RuntimePriceError, match="step 'step:0' is reversed or unclosed"):
        consume(tmp_path, mutate_stepped(mutate))


def test_a_duplicate_step_identity_refuses(tmp_path):
    def mutate(report):
        report["observations"]["step_intervals"][1]["step_id"] = "step:0"
    with pytest.raises(RuntimePriceError, match="duplicate step 'step:0'"):
        consume(tmp_path, mutate_stepped(mutate))


def test_a_coverage_state_its_own_counts_do_not_support_refuses(tmp_path):
    """`complete` is a claim like any other. A capture that ran three steps and
    declared two has not covered them, whatever the state field says."""
    def mutate(report):
        report["observations"]["step_coverage"]["executed"] = 3
    with pytest.raises(RuntimePriceError, match="claims 'complete' where its own declared"):
        consume(tmp_path, mutate_stepped(mutate))


def test_a_declared_step_count_that_disagrees_with_the_intervals_carried_refuses(tmp_path):
    def mutate(report):
        report["observations"]["step_coverage"]["declared"] = 5
    with pytest.raises(RuntimePriceError, match="declares 5 steps where the report carries 2"):
        consume(tmp_path, mutate_stepped(mutate))


def test_step_intervals_without_a_coverage_claim_over_them_refuse(tmp_path):
    def mutate(report):
        report["observations"]["step_coverage"] = {
            "declared": None, "executed": None, "state": "unobserved",
            "reason": "this capture declared no engine step intervals"}
    with pytest.raises(RuntimePriceError, match="carried exactly when the coverage state"):
        consume(tmp_path, mutate_stepped(mutate))


def test_an_unobserved_coverage_claim_that_counts_steps_refuses(tmp_path):
    def mutate(report):
        report["observations"]["step_coverage"]["declared"] = 2
    with pytest.raises(RuntimePriceError, match="counts declared or executed steps"):
        consume(tmp_path, mutated(mutate))


def test_an_off_step_peak_that_disagrees_with_the_recomputation_refuses_by_name(tmp_path):
    """`derived` is a claim. A producer that prices its own off-step bytes
    lower than the sweep over them hands a placement the smaller number."""
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    report["derived"]["non_step_transient_peak_bytes"] = 1
    report["partition"]["non_step_transient_peak_bytes"] = 7000
    verdict = consume(tmp_path, report)
    assert any("derived non_step_transient_peak_bytes is 1 where this consumer recomputes 7000"
               in reason for reason in verdict.disagreements), verdict.disagreements


def test_an_off_step_allocation_the_producer_omits_refuses(tmp_path):
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    report["partition"]["non_step_allocations"] = []
    report["partition"]["non_step_transient_peak_bytes"] = 0
    report["derived"]["non_step_transient_peak_bytes"] = 0
    for scope in (report["partition"]["scope"], report["derived"]["scope"]):
        scope["non_step_allocation_count"] = 0
    verdict = consume(tmp_path, report)
    assert any("off-step allocations are not the ones this consumer finds" in reason
               for reason in verdict.disagreements), verdict.disagreements


def test_an_off_step_count_that_disagrees_with_its_own_list_refuses(tmp_path):
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    report["partition"]["scope"]["non_step_allocation_count"] = 0
    report["derived"]["scope"]["non_step_allocation_count"] = 4
    verdict = consume(tmp_path, report)
    for member in ("partition", "derived"):
        assert any(f"the {member} scope claims another off-step allocation count" in reason
                   for reason in verdict.disagreements), verdict.disagreements


def test_a_scope_restating_the_coverage_state_refuses(tmp_path):
    def mutate(report):
        report["partition"]["scope"]["step_coverage"] = "partial"
    verdict = consume(tmp_path, mutate_stepped(mutate))
    assert any("scope claims step coverage 'partial' where the observations declare 'complete'"
               in reason for reason in verdict.disagreements), verdict.disagreements


def test_the_placement_obligation_is_a_frozen_contract_spelling(tmp_path):
    """A gate reads this string, so it is compared verbatim rather than as prose."""
    def mutate(report):
        report["derived"]["placement_obligation"] = "scalar_budget_bytes"
    verdict = consume(tmp_path, mutated(mutate))
    assert any("derived placement_obligation is 'scalar_budget_bytes'" in reason
               for reason in verdict.disagreements), verdict.disagreements


@pytest.mark.parametrize("budget,peak,expected", [
    (10, 4, 10), (4, 10, 10), (10, 10, 10), (0, 0, 0),
    (None, 4, None), (10, None, None), (None, None, None)])
def test_the_placement_obligation_moves_with_each_side(budget, peak, expected):
    """Both sides are obligations on the same box, and neither is defaulted to
    zero: an absent side is an absence of evidence, and a maximum taken against
    it would read as the other side having been checked."""
    assert _placement_obligation(budget, peak) == expected


def test_the_placement_obligation_is_null_while_either_side_is(tmp_path):
    """`fixed_resident` depends on `worker_startup`, which closes only on a
    startup observation this capture does not carry, so the budget side is null
    here. The obligation is therefore null and refuses by name."""
    verdict = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS))
    assert verdict.recomputed_non_step_transient_peak_bytes == 7000
    assert verdict.recomputed_scalar_budget_bytes is None
    assert verdict.recomputed_placement_obligation_bytes is None
    assert any("no placement obligation is recomputable" in reason
               for reason in verdict.blocking)


def test_an_allocation_is_charged_to_the_outermost_unit_its_lifetime_was_decided_against(tmp_path):
    """Unit intervals nest, and the producer reads `unit_invocation` from the
    outermost one and decides `lifetime_scope` against that same interval.
    Charging the innermost would split a row's lifetime basis from its charge
    and put simultaneously live rows into two buckets a maximum chooses between."""
    report = closed_report()
    for allocation in report["observations"]["torch_allocations"]:
        if allocation["allocation_id"] == "0:5000:1":
            allocation["scope_stack"] = ["unit.a", "unit.a.attention"]
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert verdict.recomputed_terms["candidate_scratch"] == CLOSED_CANDIDATE_SCRATCH


def mutate_stepped(mutate):
    """A two-step complete-coverage report with one off-step row, mutated."""
    report = closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS)
    mutate(report)
    return report


def test_both_committed_fixtures_declare_themselves_synthetic(tmp_path):
    """Neither file may ever read as evidence of a real capture."""
    for report in (supplied(), stepped()):
        assert "synthetic" in report["identity"]["fixture_provenance"]
        verdict = consume(tmp_path, report)
        assert any("is not a measurement" in reason for reason in verdict.blocking)


def test_the_off_step_price_moves_with_the_bytes_it_prices(tmp_path):
    """The off-step side of the placement obligation is a sweep over observed
    rows, so more off-step bytes raise it. Together with the pure maximum
    above, this is what makes the obligation move from either side."""
    bigger = [("0:12000:1", 2, 6, 9000, "outside_units", "fixed", "non_step", None)]
    small = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS))
    large = consume(tmp_path, closed_report(steps=CLOSED_STEPS, rows=bigger))
    assert small.recomputed_non_step_transient_peak_bytes == 7000
    assert large.recomputed_non_step_transient_peak_bytes == 9000
    assert _placement_obligation(6000, small.recomputed_non_step_transient_peak_bytes) == 7000
    assert _placement_obligation(6000, large.recomputed_non_step_transient_peak_bytes) == 9000
    # And the budget side moves it too, with the off-step side held fixed.
    assert _placement_obligation(12000, small.recomputed_non_step_transient_peak_bytes) == 12000


# --------------------------------------------------------------------------
# The startup and cache observations: what makes the four fixed terms
# recomputable, and the rank scope a per-rank capture carries.
# --------------------------------------------------------------------------

STARTUP_ID = "0:1000:2"
ACTIVATION_ID = "0:1300:1"
KV_ID = "0:1100:1"
STARTUP_BYTES = 1024
WORKSPACE_SLOTS_BYTES = 512
FIXED_ACTIVATION_BYTES = 512
KV_BYTES = 2048
#: The fixture's own fixed-resident charge: the row `closed_report` already
#: carries (4096, never freed) plus the startup row this fixture adds at the
#: ledger's first index.
FIXED_RESIDENT_BYTES = 4096 + STARTUP_BYTES
FIXED_TERM_BUDGET = 16680
#: The producer's own scope sentences, restated so the fixture carries the
#: producer's wording rather than a paraphrase. `full_engine_kv`'s read-only RPC
#: emits the storage sentence; the startup record names the sample the native
#: operator's own resource pass takes after `lock_workspace()`.
KV_STORAGE_SCOPE = "actual shared CUDA backing storage, deduplicated by device/address/size"
KV_SCOPE = ("actual stock resolved KV descriptors and policy; physical storage is "
            "independently deduplicated")
STARTUP_SCOPE = ("torch.cuda.memory_allocated() after process_weights_after_loading and "
                 "lock_workspace(), beside the receipt's resident figure")


def kv_record(**overrides):
    """One rank's KV observation in the shape ``inspect_worker_kv`` emits.

    The coordinates are the read-only RPC's own -- ``num_blocks``, one page size
    per cache group, the deduplicated ``storage`` block and the scheduler's
    ``resolved_limits`` -- and the record is an open mapping, so the rest of the
    RPC's descriptors travel beside them exactly as the runtime publishes them.
    """
    storages = [{"device_type": "cuda", "device_id": 0, "address": 4096,
                 "bytes": KV_BYTES, "owners": ["kv_cache.0"]}]
    record = {
        "num_blocks": 2,
        "tensors": [{"size": KV_BYTES, "layers": 1, "layer_stride": KV_BYTES,
                     "block_stride": KV_BYTES // 2, "offset": 0}],
        "group_page_size_bytes": [KV_BYTES // 2],
        "storage": {"views": [{"owner": "kv_cache.0", "device_type": "cuda", "device_id": 0,
                               "address": 4096, "bytes": KV_BYTES, "storage_offset_bytes": 0,
                               "view_extent_bytes": KV_BYTES, "shape": [KV_BYTES // 2, 1],
                               "stride": [1, 1], "dtype": "torch.uint8"}],
                    "storages": storages,
                    "unique_physical_storage_bytes": sum(row["bytes"] for row in storages),
                    "scope": KV_STORAGE_SCOPE},
        "resolved_limits": {"max_model_len": 4096, "max_num_seqs": 1,
                            "max_num_batched_tokens": 1, "tensor_parallel_size": 1},
        "runtime_admission": True,
        "scope": KV_SCOPE,
    }
    record.update(overrides)
    return record


def startup_record(*, rank=0, receipt_resident_bytes=None, workspace_resident_bytes=None,
                   locked=True, **overrides):
    """One rank's resident-after-load observation, hand-computed by this fixture."""
    receipt = 4096 + STARTUP_BYTES if receipt_resident_bytes is None else receipt_resident_bytes
    slots = WORKSPACE_SLOTS_BYTES if workspace_resident_bytes is None else workspace_resident_bytes
    record = {"rank": rank,
              "memory_allocated_bytes": receipt + slots,
              "receipt_resident_bytes": receipt,
              "workspace_resident_bytes": slots,
              "workspace_locked": locked,
              "scope": STARTUP_SCOPE}
    record.update(overrides)
    return record


def _move_kv_ledger(report, delta):
    """Re-state the fixture's KV-owned ledger rows, and its sweep with them.

    The KV observation's own extent is left alone: the point is a record whose
    numbers are internally consistent but are not the bytes this consumer
    charges, which is exactly the equality the domain closes on.
    """
    observations = report["observations"]
    for row in observations["torch_allocations"]:
        if row["allocation_id"] == KV_ID:
            row["bytes"] += delta
            row["allocator_block_bytes_observed"] = [row["bytes"]]
    for entry in report["partition"]["membership"]:
        if entry["allocation_id"] == KV_ID:
            entry["bytes"] += delta
    observations["torch_observed_live_peak_bytes"] = _simultaneous_peak_of(
        observations["torch_allocations"])
    return report


def fixed_terms_report(*, rank=None, world_size=None, runtime_manifest_sha256="a" * 64,
                       model_sha256="a" * 64, workload_sha256="a" * 64, startup=True, kv=True,
                       kv_geometry=True, startup_bytes=STARTUP_BYTES):
    """A capture whose four fixed terms are recomputable, hand-computed here.

    `closed_report` plus the two observations the startup and cache domains
    close on: a fixed-owned allocation at the ledger's first index named by a
    startup record, and the KV backing the fixture already carries named by a
    KV observation whose own geometry multiplies out. Every number below is
    this fixture's own arithmetic rather than the consumer's, so a
    disagreement is the consumer's finding and not a restatement of its answer.

    ``rank``/``world_size`` add the optional rank scope a per-rank capture
    carries. ``startup=False``/``kv=False`` leave an observation out, which is
    the state the axis refuses in; ``kv_geometry=False`` names the backing with
    a geometry that does not multiply out to the allocation's own extent.
    """
    rows = [(STARTUP_ID, 0, None, startup_bytes, "outside_units", "fixed", "resident", None),
            (ACTIVATION_ID, 12, 40, FIXED_ACTIVATION_BYTES, "escapes_unit", "fixed",
             "activation", None)]
    report = closed_report(steps=CLOSED_STEPS, rows=rows)
    observations = report["observations"]
    # The engine-side sample the producer's own contract names: allocated bytes
    # after load and lock, the receipt's resident figure and its workspace slot
    # storage. The receipt figure is this fixture's ledger sum, so the two sides
    # cross-check instead of restating each other.
    observations["worker_startup_records"] = (
        [startup_record(rank=0 if rank is None else rank,
                        receipt_resident_bytes=4096 + startup_bytes)] if startup else None)
    record = kv_record()
    if not kv_geometry:
        record["storage"]["unique_physical_storage_bytes"] = KV_BYTES + 2
    observations["kv_observations"] = [record] if kv else None
    domains = report["partition"]["domains"]
    for name, evidence, present in (("worker_startup", "worker_startup_records", startup),
                                    ("cache_capacity", "kv_observations", kv)):
        domains[name] = ({"state": "closed", "evidence": [evidence], "reason": None} if present
                         else {"state": "open", "evidence": [],
                               "reason": f"this capture observes no {evidence}"})
    if startup and kv:
        terms = {"fixed_resident": 4096 + startup_bytes,
                 "candidate_resident": {"unit.a": 0, "unit.b": 1600},
                 "fixed_activation": FIXED_ACTIVATION_BYTES,
                 "candidate_activation": {"unit.a": 500, "unit.b": 900},
                 "fixed_scratch": CLOSED_FIXED_SCRATCH,
                 "candidate_scratch": dict(CLOSED_CANDIDATE_SCRATCH),
                 "fixed_kv": KV_BYTES}
        for block in (report["partition"], report["derived"]):
            block["terms"] = copy.deepcopy(terms)
        for scope in (report["partition"]["scope"], report["derived"]["scope"]):
            scope["unavailable_terms"] = []
            scope["expressible"] = True
        report["derived"]["scalar_budget_bytes"] = (
            FIXED_TERM_BUDGET + startup_bytes - STARTUP_BYTES)
    if rank is not None:
        report["identity"]["run"].update(rank=rank, world_size=world_size)
    report["identity"]["run"]["model_sha256"] = model_sha256
    report["identity"]["run"]["runtime_manifest_sha256"] = runtime_manifest_sha256
    report["identity"]["run"]["workload_sha256"] = workload_sha256
    report["partition"]["identity"] = copy.deepcopy(report["identity"]["run"])
    return report


def test_the_startup_and_cache_observations_make_the_four_fixed_terms_recomputable(tmp_path):
    """The mechanism the per-rank fixed charge waits on, on a synthetic capture.

    Every one of the seven terms becomes a number and the composition
    completes, because the two observations this fixture supplies are the
    closing conditions the schema now defines. This is a parser and
    recomputation contract; it establishes no measurement.
    """
    verdict = consume(tmp_path, fixed_terms_report())
    assert verdict.disagreements == ()
    assert verdict.open_domains == ("provenance_admission", "timing_partition")
    assert verdict.expressible_terms == TERMS
    assert verdict.recomputed_terms["fixed_resident"] == FIXED_RESIDENT_BYTES
    assert verdict.recomputed_terms["fixed_activation"] == FIXED_ACTIVATION_BYTES
    assert verdict.recomputed_terms["fixed_kv"] == KV_BYTES
    assert verdict.recomputed_scalar_budget_bytes == FIXED_TERM_BUDGET
    assert "no scalar device budget is expressible" not in " ".join(verdict.blocking)


@pytest.mark.parametrize("mutate,domain", [
    (lambda report: report["observations"]["worker_startup_records"][0].update(
        memory_allocated_bytes=4096 + STARTUP_BYTES), "worker_startup"),
    (lambda report: report["observations"]["worker_startup_records"][0].update(
        workspace_locked=False), "worker_startup"),
    (lambda report: report["observations"]["worker_startup_records"][0].update(
        receipt_resident_bytes=1), "worker_startup"),
    (lambda report: report["observations"]["worker_startup_records"].append(
        dict(report["observations"]["worker_startup_records"][0])), "worker_startup"),
    (lambda report: report["observations"]["kv_observations"][0]["storage"].update(
        unique_physical_storage_bytes=KV_BYTES + 2), "cache_capacity"),
    (lambda report: report["observations"]["kv_observations"][0].update(
        runtime_admission=False), "cache_capacity"),
    # A pool of blocks with no physical backing at all, and the reverse.
    (lambda report: report["observations"]["kv_observations"][0]["storage"].update(
        storages=[]), "cache_capacity"),
    (lambda report: report["observations"]["kv_observations"][0].update(num_blocks=0),
     "cache_capacity"),
    # The record's own extent and the ledger's KV-owned resident rows must be
    # one number: the record is not evidence if the bytes it names are not the
    # bytes this consumer charges.
    (lambda report: _move_kv_ledger(report, 2), "cache_capacity"),
    # Two backings that overlap on one device: a pool may not hold one byte
    # twice, which is what makes the deduplicated extent an extent.
    (lambda report: report["observations"]["kv_observations"][0]["storage"].update(
        storages=[dict(report["observations"]["kv_observations"][0]["storage"]["storages"][0]),
                  dict(report["observations"]["kv_observations"][0]["storage"]["storages"][0],
                       address=4096 + KV_BYTES // 2, bytes=KV_BYTES // 2,
                       owners=["kv_cache.1"])]), "cache_capacity"),
    # A hybrid/multi-group config whose page geometry is missing or zero: the
    # groups do not share one page size, so there is no block size to assume.
    (lambda report: report["observations"]["kv_observations"][0].update(
        group_page_size_bytes=[]), "cache_capacity"),
    (lambda report: report["observations"]["kv_observations"][0]["resolved_limits"].update(
        max_num_seqs=0), "cache_capacity"),
    (lambda report: report["observations"]["kv_observations"].append(
        dict(report["observations"]["kv_observations"][0])), "cache_capacity"),
])
def test_a_startup_or_cache_record_that_does_not_recompute_does_not_close(tmp_path, mutate, domain):
    """A record whose own numbers disagree with the ledger is not evidence that
    the charge was observed, and the domain stays open with the terms it
    gates."""
    report = fixed_terms_report()
    mutate(report)
    verdict = consume(tmp_path, report)
    assert domain in verdict.open_domains
    assert any(domain in reason for reason in verdict.disagreements), (
        "the fixture still declares the domain closed, so the consumer must name the "
        "disagreement rather than silently reopen it")


def test_a_zero_charge_closes_on_the_same_equality(tmp_path):
    """A genuinely zero charge is a state, not a refusal.

    The record and the ledger must agree; nothing is thresholded, so a locked
    workspace with no slots and an engine with no paged KV cache both close
    their domain at zero -- as long as the ledger says the same thing.
    """
    report = fixed_terms_report()
    observations = report["observations"]
    record = observations["worker_startup_records"][0]
    record["workspace_resident_bytes"] = 0
    record["memory_allocated_bytes"] = record["receipt_resident_bytes"]
    # The real record shape at zero blocks: the resolved page geometry stays,
    # the observer's backing list is empty, and the deduplicated extent the
    # operator charges is zero. A pool of no blocks is a state, not a refusal.
    zero_blocks = kv_record(num_blocks=0)
    zero_blocks["storage"]["views"] = []
    zero_blocks["storage"]["storages"] = []
    zero_blocks["storage"]["unique_physical_storage_bytes"] = 0
    observations["kv_observations"] = [zero_blocks]
    for row in observations["torch_allocations"]:
        if row["allocation_id"] == KV_ID:
            row["bytes"] = 0
            row["allocator_block_bytes_observed"] = [0]
    for entry in report["partition"]["membership"]:
        if entry["allocation_id"] == KV_ID:
            entry["bytes"] = 0
    # The fixture's own sweep, so the observation moves with the rows it prices
    # instead of contradicting them.
    observations["torch_observed_live_peak_bytes"] = _simultaneous_peak_of(
        observations["torch_allocations"])
    for block in (report["partition"], report["derived"]):
        block["terms"]["fixed_kv"] = 0
    report["derived"]["scalar_budget_bytes"] = FIXED_TERM_BUDGET - KV_BYTES
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert verdict.open_domains == ("provenance_admission", "timing_partition")
    assert verdict.recomputed_terms["fixed_kv"] == 0
    assert verdict.recomputed_scalar_budget_bytes == FIXED_TERM_BUDGET - KV_BYTES


def test_a_capture_without_the_observations_keeps_the_terms_null(tmp_path):
    """Absence of evidence is not a zero charge: dropping either observation
    leaves its domain open and nulls every term that depends on it."""
    for keyword, domain, term in (("startup", "worker_startup", "fixed_resident"),
                                  ("kv", "cache_capacity", "fixed_kv")):
        verdict = consume(tmp_path, fixed_terms_report(**{keyword: False}))
        assert domain in verdict.open_domains
        assert verdict.recomputed_terms[term] is None


@pytest.mark.parametrize("observation,value,diagnostic", [
    ("worker_startup_records", [{"rank": 0, "memory_allocated_bytes": 1024}],
     "missing field"),
    ("worker_startup_records", [{"rank": 0, "memory_allocated_bytes": True,
                                 "receipt_resident_bytes": 1024, "workspace_resident_bytes": 512,
                                 "workspace_locked": True, "scope": STARTUP_SCOPE}],
     "expected integer"),
    ("worker_startup_records", [{"rank": 0, "memory_allocated_bytes": 1536,
                                 "receipt_resident_bytes": 1024, "workspace_resident_bytes": 512,
                                 "workspace_locked": 1, "scope": STARTUP_SCOPE}],
     "expected a boolean"),
    # The KV observation carries the runtime's own resolved descriptors and the
    # consumer requires only the coordinates it recomputes from, so a record
    # missing them refuses by name.
    ("kv_observations", [{"num_blocks": 2, "group_page_size_bytes": [1024],
                          "max_num_batched_tokens": 1}],
     "missing field"),
    ("kv_observations", [kv_record(num_blocks="two")],
     "expected integer"),
    ("kv_observations", [kv_record(num_blocks=-1)],
     "expected integer >= 0"),
])
def test_a_malformed_startup_or_cache_record_refuses_structurally(tmp_path, observation, value,
                                                                  diagnostic):
    """These two shapes are closed field sets like every other observation."""
    report = fixed_terms_report()
    report["observations"][observation] = value
    with pytest.raises(RuntimePriceError, match=diagnostic):
        consume(tmp_path, report)


def test_a_rank_scoped_capture_names_its_rank_and_world(tmp_path):
    """A per-rank capture is one rank's own observation of its own world.

    The scope is what lets a per-rank fixed charge bind each rank's terms to
    that rank's own report instead of to a redistribution of a world total.
    """
    reference = written(tmp_path, fixed_terms_report(rank=1, world_size=2,
                                                     runtime_manifest_sha256="b" * 64),
                        "rank1.json")
    verdict = consume_full_engine_resource_report(
        reference, root=tmp_path,
        expected_run_identity={"rank": 1, "world_size": 2,
                               "runtime_manifest_sha256": "b" * 64})
    assert verdict.disagreements == ()
    stale = consume_full_engine_resource_report(reference, root=tmp_path,
                                                expected_run_identity={"rank": 0})
    assert any("stale rank" in reason for reason in stale.disagreements)


@pytest.mark.parametrize("scope,diagnostic", [
    ({"rank": 1}, "missing field"),
    ({"rank": 2, "world_size": 2}, "is not inside a world"),
    ({"rank": 0, "world_size": 0}, "is not inside a world"),
])
def test_a_rank_scope_is_all_or_nothing_and_inside_its_world(tmp_path, scope, diagnostic):
    report = fixed_terms_report()
    report["identity"]["run"].update(scope)
    with pytest.raises(RuntimePriceError, match=diagnostic):
        consume(tmp_path, report)


# --------------------------------------------------------------------------
# PQ #731: the consumer recomputes derived.admission from the v2 report's
# observations; the producer verdict is a witness, never the value.
# --------------------------------------------------------------------------

def _v2ified(report):
    """The synthetic v1 capture re-enveloped as a v2 report.

    Apart from the envelope the bytes are the producer-emitted synthetic
    capture, so this exercises the v2 reader shapes without inventing a
    measurement.  The fixture provenance still marks it synthetic.
    """
    report = copy.deepcopy(report)
    report["schema"] = REPORT_SCHEMA_V2
    report["partition"]["observer_allocations"] = []
    report["partition"]["scope"]["observer_allocation_count"] = 0
    report["derived"]["scope"]["observer_allocation_count"] = 0
    return report


def _producer_admission(report):
    """An admission block in the producer's shape matching this recomputation.

    The closed/open split of the not-closed domains, the verdict string and
    the prose are the producer's own to choose -- the consumer never compares
    them -- so they take fixed plausible values while the compared
    coordinates (per-domain closed-ness, the two counts, the expressible bit)
    come from :func:`recompute_derived_admission`.
    """
    projection = recompute_derived_admission(report["observations"], report["identity"])
    return {
        "closed": sorted(name for name, shut in projection["domains_closed"].items() if shut),
        "open": sorted(name for name, shut in projection["domains_closed"].items() if not shut),
        "refused": [],
        "domains": {name: ("closed" if shut else "open")
                    for name, shut in projection["domains_closed"].items()},
        "expressible": projection["expressible"],
        "unclassified_allocation_count": projection["unclassified_allocation_count"],
        "uncharged_allocation_count": projection["uncharged_allocation_count"],
        "verdict": "open",
        "reason": "synthetic test block in the producer's shape",
        "scope": "derived from partition.domains and partition.scope",
    }


def _v2_with_admission(report):
    report = _v2ified(report)
    report["derived"]["admission"] = _producer_admission(report)
    report["derived"]["fixed_resources"] = {"state": "inexpressible"}
    report["derived"]["timing_terms"] = None
    return report


def test_recompute_derived_admission_is_a_checkable_projection_of_the_observations():
    report = supplied()
    projection = recompute_derived_admission(report["observations"], report["identity"])
    assert projection["domains_closed"] == {
        "worker_startup": False, "history_join": True, "external_closure": False,
        "provenance_admission": False, "cache_capacity": False, "timing_partition": False}
    assert projection["unclassified_allocation_count"] == 1
    assert projection["uncharged_allocation_count"] == 0
    assert projection["expressible"] is False


def test_a_v2_report_with_a_matching_admission_agrees(tmp_path):
    """The comparison accepts a producer verdict that matches the recompute."""
    assert consume(tmp_path, _v2_with_admission(supplied())).disagreements == ()


def test_a_v2_report_with_null_timing_terms_reads(tmp_path):
    """`timing_terms` is null while the timing partition is unobserved (#731).

    This is the structural refusal the real two-capture v2 reports hit:
    "report derived timing_terms: expected an object".
    """
    report = _v2_with_admission(supplied())
    assert report["derived"]["timing_terms"] is None
    read_full_engine_resource_report(written(tmp_path, report), root=tmp_path)


@pytest.mark.parametrize("domain", ["history_join", "worker_startup", "cache_capacity"])
def test_a_contradicted_checkable_domain_is_a_disagreement(tmp_path, domain):
    report = _v2_with_admission(supplied())
    claimed = report["derived"]["admission"]["domains"][domain]
    report["derived"]["admission"]["domains"][domain] = (
        "open" if claimed == "closed" else "closed")
    verdict = consume(tmp_path, report)
    assert any(f"derived admission calls domain {domain}" in reason
               for reason in verdict.disagreements)


def test_contradicted_admission_counts_are_disagreements(tmp_path):
    report = _v2_with_admission(supplied())
    report["derived"]["admission"]["unclassified_allocation_count"] += 1
    verdict = consume(tmp_path, report)
    assert any("unclassified_allocation_count" in reason
               for reason in verdict.disagreements)


def test_a_contradicted_expressible_bit_is_a_disagreement(tmp_path):
    report = _v2_with_admission(supplied())
    report["derived"]["admission"]["expressible"] = True
    verdict = consume(tmp_path, report)
    assert any("expressible" in reason for reason in verdict.disagreements)


def test_admission_prose_and_verdict_are_carried_never_compared(tmp_path):
    """Verdict, lists and prose restate the domains under an unasserted rule."""
    report = _v2_with_admission(supplied())
    report["derived"]["admission"]["verdict"] = "admitted"
    report["derived"]["admission"]["reason"] = "a different sentence"
    report["derived"]["admission"]["closed"] = []
    report["derived"]["admission"]["refused"] = list(DOMAINS)
    assert consume(tmp_path, report).disagreements == ()


def test_a_producer_closed_noncheckable_domain_is_a_gap_never_a_pass(tmp_path):
    report = _v2_with_admission(supplied())
    report["derived"]["admission"]["domains"]["provenance_admission"] = "closed"
    verdict = consume(tmp_path, report)
    assert not any("derived admission calls domain provenance_admission" in reason
                   for reason in verdict.disagreements)
    assert any("provenance_admission" in reason and "recomputes nothing from" in reason
               for reason in verdict.blocking)


def test_admission_counts_ride_the_owner_views_gap(tmp_path):
    """While the owner_views classification gap stands, count differences are
    that same gap, not a second contradiction."""
    disagreements, gaps = consumer._admission_disagreements(
        {"domains": {name: "open" for name in DOMAINS},
         "expressible": False,
         "unclassified_allocation_count": 0,
         "uncharged_allocation_count": 0},
        {"domains_closed": {name: False for name in DOMAINS},
         "expressible": False,
         "unclassified_allocation_count": 3,
         "uncharged_allocation_count": 1},
        schema=REPORT_SCHEMA_V2, owner_views_gap=True)
    assert disagreements == []
    assert len(gaps) == 2 and all("owner_views" in reason for reason in gaps)


def test_an_unknown_observation_key_is_read_by_nothing(tmp_path):
    """#927: a producer observation this consumer never heard of refused the
    whole report. It is now accepted and closes nothing (#1548); marked
    must-understand, it refuses by name."""
    def mutate(report):
        report["observations"]["next_capture_probe"] = {"claimed": 1}
    assert consume(tmp_path, mutated(mutate)) == consume(tmp_path, supplied())

    def mark(report):
        mutate(report)
        report["observations"]["must_understand"] = ["next_capture_probe"]
    with pytest.raises(RuntimePriceError, match="must-understand"):
        consume(tmp_path, mutated(mark))


def test_a_registered_optional_observation_reads(tmp_path):
    def mutate(report):
        report["observations"]["reservation_slack"] = None
    assert consume(tmp_path, mutated(mutate)).disagreements == ()


def test_current_producer_reservation_observations_read_without_admitting(tmp_path):
    report = _v2_with_admission(supplied())
    report["observations"]["allocator_config"] = "unset"
    report["derived"].update(reserved_peak_bytes=None,
                              reservation_slack_peak_bytes=None,
                              reservation_witness=None)
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert verdict.blocking


def _dense_reservation_report():
    report = _v2_with_admission(supplied())
    report["observations"].update(allocator_config="unset", owner_views={
        "schema": "tessera.full_engine_ownership_observation.v1",
        "dense_startup_check": {"schema": "tessera.full_engine_dense_startup_check.v1",
                                "rank": 0, "memory_allocated_bytes": 100,
                                "memory_reserved_bytes": 160}})
    report["derived"].update(reserved_peak_bytes=160, reservation_slack_peak_bytes=60,
        reservation_witness={"rank": 0, "memory_allocated_bytes": 100,
                             "scope": "startup sample only"})
    return report


def test_dense_startup_reservation_is_recomputed_without_closing_domains(tmp_path):
    report = _dense_reservation_report()
    verdict = consume(tmp_path, report)
    assert verdict.disagreements == ()
    assert "worker_startup" in verdict.open_domains


@pytest.mark.parametrize("key,value", [("reserved_peak_bytes", 161),
                                      ("reservation_slack_peak_bytes", 61),
                                      ("reserved_peak_bytes", True)])
def test_startup_reservation_derived_tampering_refuses(tmp_path, key, value):
    report = _dense_reservation_report()
    report["derived"][key] = value
    with pytest.raises(RuntimePriceError):
        consume(tmp_path, report)


@pytest.mark.parametrize("value", [None, "", False, 1, {}])
def test_startup_reservation_requires_bound_allocator_config(tmp_path, value):
    report = _dense_reservation_report()
    report["observations"]["allocator_config"] = value
    with pytest.raises(RuntimePriceError):
        consume(tmp_path, report)


def test_startup_reservation_rejects_partial_fields_and_foreign_rank(tmp_path):
    report = _dense_reservation_report()
    del report["derived"]["reservation_witness"]
    with pytest.raises(RuntimePriceError, match="all three"):
        consume(tmp_path, report)
    report = _dense_reservation_report()
    report["derived"]["reservation_witness"]["rank"] = 1
    with pytest.raises(RuntimePriceError, match="rank disagrees"):
        consume(tmp_path, report)


def test_an_unknown_partition_schema_refuses_by_name(tmp_path):
    def mutate(report):
        report["partition"]["schema"] = "tessera.full_engine_resource_partition.v2"
    with pytest.raises(RuntimePriceError, match="unsupported partition schema"):
        consume(tmp_path, mutated(mutate))


def test_an_unregistered_derived_block_is_read_by_nothing(tmp_path):
    """Nothing here reads a number out of `derived`, so an unknown block
    moves no verdict (#1548); marked must-understand, it refuses by name."""
    report = _v2_with_admission(supplied())
    report["derived"]["next_verdict"] = {}
    assert consume(tmp_path, report) == consume(tmp_path, _v2_with_admission(supplied()))
    report["derived"]["must_understand"] = ["next_verdict"]
    with pytest.raises(RuntimePriceError, match="must-understand"):
        consume(tmp_path, report)


def test_a_malformed_admission_block_refuses_structurally(tmp_path):
    report = _v2_with_admission(supplied())
    del report["derived"]["admission"]["domains"]["history_join"]
    with pytest.raises(RuntimePriceError, match="expected exactly fields"):
        consume(tmp_path, report)


def test_report_refuses_a_repeated_partition_allocation(tmp_path):
    report = closed_report()
    membership = report["partition"]["membership"]
    membership.append(membership[0].copy())
    with pytest.raises(RuntimePriceError) as exc:
        consume(tmp_path, report)
    assert str(exc.value) == "report partition: an allocation is partitioned more than once"
