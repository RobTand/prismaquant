"""Contracts for the fixed-resource admission gate, `admit_fixed_resources`.

Every fixture here is synthetic and says so. A positive fixture proves the
recomputation and agreement contract only; it establishes no measurement, and
this gate admits nothing at the producer's current schema version -- what it
refuses is derived rather than unconditional, which is the whole change.

Each test below is a discrimination, not an assertion that a refusal exists:
it names a refusal the agreeing baseline does not carry and shows it appears
only when its property is broken. A check that cannot fail is not a check, so
the refusals this schema version can never lift -- the absent timing
partition, the fixed member roster the partition does not name -- are asserted as *disclosures* in
one test that says so, never dressed up as checks.
"""
import copy
from functools import cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant.measured_runtime_prices import (
    RuntimePriceError, RuntimeResources, parse_runtime_context,
)
from prismaquant.runtime_provenance import admit_fixed_resources

PREFIX = "no qualified recomputable full-engine resource partition: "
CAPTURE_SHA = "c" * 64
SOURCE_SHA = "c" * 64
CALIBRATION_SHA = "d" * 64
CONFIGURATION_SHA = "a" * 64
RUNTIME_MANIFEST_SHA = "e" * 64
GPU_IDENTITY = "synthetic-gpu"

#: What `load_runtime_relation` returns, reduced to the three members this gate
#: reads. No run is handed another run's digest: the full-engine manifest below
#: is the full-engine run's own.
RELATION = {"runs": {"engine": {"sha256": RUNTIME_MANIFEST_SHA},
                     "dense": {"sha256": "f" * 64}},
            "full_engine_run_id": "engine",
            "configuration_sha256": CONFIGURATION_SHA}

ROW_RESIDENT_BYTES = 1600
CLOSED_UNITS = ("unit.a", "unit.b")
CLOSED_FIXED_SCRATCH = 5000
CLOSED_CANDIDATE_SCRATCH = {"unit.a": 1500, "unit.b": 1300}
REPORT = Path(__file__).with_name("fixtures") / "full_engine_resource_report.synthetic.json"


def context_payload(**overrides):
    serving = {"platform": "sm_121", "structure": "dense", "residency": "resident",
               "runtime_image": "example.invalid/runtime@sha256:" + "a" * 64,
               "execution_mode": "eager"}
    serving.update(overrides.pop("serving_context", {}))
    payload = {
        "schema": "prismaquant.measured_runtime_context.v2",
        "runtime_identity_kind": "prismaquant.runtime_provenance_relation.v1",
        "serving_context": serving, "gpu_identity": GPU_IDENTITY,
        "runtime_sha256": "b" * 64, "source_sha256": SOURCE_SHA,
        "calibration_sha256": CALIBRATION_SHA, "prompt_tokens": 512, "batch_size": 1,
        "tensor_parallel": 1, "graph_mode": "eager",
        "operator_routes": {"layer": {"FP8": "synthetic"}},
    }
    payload.update(overrides)
    return payload


@cache
def agreeing_report_bytes():
    """Fill the synthetic report envelope with the admission arithmetic fixture."""
    report = json.loads(REPORT.read_bytes())
    identity = report["identity"]["run"]
    identity.update(model_sha256=SOURCE_SHA, configuration_sha256=CONFIGURATION_SHA,
                    runtime_manifest_sha256=RUNTIME_MANIFEST_SHA, device_uuid=GPU_IDENTITY)
    report["identity"].update(capture_sha256=CAPTURE_SHA,
                              fixture_provenance="synthetic CPU-only arithmetic fixture")
    report["reference"].update(canonical_census={"units": list(CLOSED_UNITS)},
                               runtime_binding={"member_formats": {}},
                               selected_rows=[{"unit": unit, "format": "NVFP4"}
                                              for unit in CLOSED_UNITS])
    report["workload"].update(calibration={"sha256": CALIBRATION_SHA},
                              prompt_ids=[0, 1], sampling={"greedy": True})
    allocations, membership = [], []
    # Address, interval, bytes, scope, owner, lifetime and unit.
    rows = [(1000, 1, None, 4096, "outside_units", "fixed", "resident", None),
            (1100, 2, None, 2048, "outside_units", "kv", "resident", None),
            (2000, 10, 14, 1000, "inside_unit", "fixed", "scratch", "unit.a"),
            (3000, 12, 20, 2000, "inside_unit", "fixed", "scratch", "unit.a"),
            (4000, 14, 18, 3000, "inside_unit", "fixed", "scratch", "unit.a"),
            (5000, 11, 13, 700, "inside_unit", "candidate", "scratch", "unit.a"),
            (6000, 12, 16, 800, "inside_unit", "candidate", "scratch", "unit.a"),
            (7000, 30, 34, 1200, "inside_unit", "candidate", "scratch", "unit.b"),
            (8000, 34, 38, 1300, "inside_unit", "candidate", "scratch", "unit.b"),
            (9000, 12, 40, 500, "escapes_unit", "candidate", "activation", "unit.a"),
            (9100, 31, 36, 900, "escapes_unit", "candidate", "activation", "unit.b"),
            (9200, 15, None, 1600, "inside_unit", "candidate", "resident", "unit.b")]
    for index, (address, begin, end, size, scope, owner, lifetime, unit) in enumerate(rows):
        extent = dict(allocation_id=f"0:{address}:1", allocate_index=begin,
                      free_completed_index=end, bytes=size)
        allocations.append(dict(extent, address=address, allocator_block_bytes_observed=[size],
                                free_requested_index=None if end is None else end - 1,
                                generation=1, lifetime_scope=scope, observed_categories=[owner],
                                observed_owners=[f"owner.{index}"], scope_stack=[] if unit is None else [unit],
                                unit_invocation=None if unit is None else f"{unit}:0"))
        membership.append(dict(extent, lifetime_class=lifetime, owner_class=owner, unit=unit))
    observations = report["observations"]
    observations.update(capture_sha256=CAPTURE_SHA, checkpoints=[], external_native_peak_bytes=2048,
                        torch_allocations=allocations, torch_observed_live_peak_bytes=14044)
    observations["cuda_argument_domains"].update(
        handled_api_keys=["cudaMalloc"], scope="observed pinned-host lifetimes", status="observed")
    partition = report["partition"]
    partition.update(capture_sha256=CAPTURE_SHA, identity=dict(identity), membership=membership,
                     unclassified_allocations=[], units=list(CLOSED_UNITS))
    for name, domain in partition["domains"].items():
        evidence = {"history_join": ["unattributed_external_records"],
                    "external_closure": ["external_native_peak_bytes"]}.get(name, [])
        domain.update(state="closed" if evidence else "open", evidence=evidence,
                      reason=None if evidence else "no implemented check")
    # The fixed peak is 2000 + 3000 after the free at index 14. The whole
    # live peak is 14044 at index 15. Frees at the same index settle first.
    for claim in (partition, report["derived"]):
        claim["terms"].update(fixed_scratch=CLOSED_FIXED_SCRATCH,
                              candidate_scratch=CLOSED_CANDIDATE_SCRATCH)
        claim["scope"].update(unclassified_allocation_count=0,
                              unavailable_terms=sorted(k for k, v in claim["terms"].items() if v is None))
        claim["non_step_transient_peak_bytes"] = 0
    return json.dumps(report, sort_keys=True, allow_nan=False).encode()


def agreeing_report():
    return json.loads(agreeing_report_bytes())


def written(tmp_path, report, name):
    raw = report if isinstance(report, bytes) else json.dumps(report, sort_keys=True, allow_nan=False).encode()
    path = tmp_path / name
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def receipt_table(tmp_path, claim, **coordinates):
    receipt = written(tmp_path, {"full_model_resources": claim}, "fixed.json")
    return SimpleNamespace(source_path=str(tmp_path / "table.json"),
                           fixed_resources_receipt_path=receipt["path"],
                           fixed_resources_receipt_sha256=receipt["sha256"], **coordinates)


def agreeing_resources(**overrides):
    """A fixed charge whose one recomputable field agrees with the report."""
    fields = {"prefill_ms": 12.5, "decode_ms": 0.75, "serialized_bytes": 4096,
              "resident_bytes": 8192, "peak_scratch_bytes": CLOSED_FIXED_SCRATCH,
              "activation_bytes": 1024, "kv_bytes": 2048}
    fields.update(overrides)
    return RuntimeResources(**fields)


def build_table(tmp_path, report, *, context=None, rows=None, fixed_resources=None,
                fixed_assignment=None):
    reference = written(tmp_path, report, "report.json")
    if rows is None:
        rows = [(unit, "NVFP4") for unit in CLOSED_UNITS]
    if fixed_assignment is None:
        fixed_assignment = {"model.embed_tokens": "BF16"}
    return receipt_table(
        tmp_path, reference,
        context=parse_runtime_context(context or context_payload()),
        rows=tuple(SimpleNamespace(unit=unit, fmt=fmt,
                                   resources=RuntimeResources(
                                       prefill_ms=1.0, decode_ms=0.5, serialized_bytes=2048,
                                       resident_bytes=ROW_RESIDENT_BYTES, peak_scratch_bytes=1500,
                                       activation_bytes=500, kv_bytes=0))
                   for unit, fmt in rows),
        fixed_resources=fixed_resources or agreeing_resources(),
        fixed_assignment=fixed_assignment)


def refusals(tmp_path, report=None, *, relation=None, **table_kwargs):
    """Run the gate and return every refusal it named, in order."""
    table = build_table(tmp_path, agreeing_report_bytes() if report is None else report,
                        **table_kwargs)
    with pytest.raises(RuntimePriceError) as caught:
        admit_fixed_resources(table, RELATION if relation is None else relation)
    message = str(caught.value)
    assert message.startswith(PREFIX), message
    return message.removeprefix(PREFIX).split("; ")


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    return tuple(refusals(tmp_path_factory.mktemp("fixed_resource_baseline")))


@pytest.fixture
def added(tmp_path, baseline):
    """Return the refusals a report mutation adds."""
    def compare(mutate):
        report = agreeing_report()
        mutate(report)
        return [reason for reason in refusals(tmp_path, report) if reason not in baseline]
    return compare


# --------------------------------------------------------------------------
# The gate reads the recomputation, never the producer's `derived` block.
# --------------------------------------------------------------------------

def test_the_table_is_checked_against_the_recomputation_and_not_against_derived(tmp_path):
    """The keystone. A producer that restates the table's own wrong number in
    `derived` still refuses, because the comparison is against what this
    consumer recomputes from `observations` and `partition`. A gate that read
    `derived` would admit this exact pair."""
    wrong = CLOSED_FIXED_SCRATCH + 1000
    report = agreeing_report()
    assert report["derived"]["terms"]["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    report["derived"]["terms"]["fixed_scratch"] = wrong
    reasons = refusals(tmp_path, report,
                       fixed_resources=agreeing_resources(peak_scratch_bytes=wrong))
    assert (f"this table declares fixed peak_scratch_bytes {wrong} where the recomputed "
            f"fixed_scratch is {CLOSED_FIXED_SCRATCH}") in reasons
    assert any(f"derived term fixed_scratch is {wrong}" in reason for reason in reasons)


def test_the_one_recomputable_term_agrees_on_the_baseline(baseline):
    """Without it the disagreement test above could pass on a gate that
    refuses every table, agreeing or not."""
    assert not [reason for reason in baseline if "peak_scratch_bytes" in reason]
    assert not [reason for reason in baseline if "recomputed fixed_scratch" in reason]


@pytest.mark.parametrize("declared", [0, CLOSED_FIXED_SCRATCH - 1, CLOSED_FIXED_SCRATCH + 1,
                                      sum(CLOSED_CANDIDATE_SCRATCH.values())])
def test_a_declared_fixed_scratch_that_differs_refuses(tmp_path, declared):
    """Including the two numbers a wrong composition would most plausibly
    produce: zero, and the candidate charge summed instead of maximised."""
    reasons = refusals(tmp_path, fixed_resources=agreeing_resources(peak_scratch_bytes=declared))
    assert (f"this table declares fixed peak_scratch_bytes {declared} where the recomputed "
            f"fixed_scratch is {CLOSED_FIXED_SCRATCH}") in reasons


@pytest.mark.parametrize("term,field", [("fixed_resident", "resident_bytes"),
                                        ("fixed_activation", "activation_bytes"),
                                        ("fixed_kv", "kv_bytes")])
def test_an_unrecomputable_term_blocks_rather_than_disagreeing(baseline, term, field):
    """Absence of evidence is not a disagreement. A null term compared as a
    number would read `None != 8192` as a producer error and hide that the
    schema version simply cannot express it."""
    value = getattr(agreeing_resources(), field)
    assert f"no {term} is recomputable, so this table's fixed {field} ({value}) has no evidence" in baseline
    assert not [reason for reason in baseline if f"recomputed {term} is" in reason]


# --------------------------------------------------------------------------
# Stale identity: the report was measured on other bytes.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["model_sha256", "configuration_sha256",
                                 "runtime_manifest_sha256"])
def test_a_stale_source_configuration_or_runtime_refuses(added, key):
    def mutate(report):
        report["identity"]["run"][key] = "9" * 64
        report["partition"]["identity"][key] = "9" * 64
    assert added(mutate) == [f"stale {key}: the report was measured on other bytes"]


def test_a_foreign_device_refuses(added):
    def mutate(report):
        report["identity"]["run"]["device_uuid"] = "another-gpu"
        report["partition"]["identity"]["device_uuid"] = "another-gpu"
    assert added(mutate) == ["stale device_uuid: the report was measured on other bytes"]


def test_a_stale_calibration_refuses(added):
    def mutate(report):
        report["workload"]["calibration"] = {"sha256": "9" * 64}
    assert added(mutate) == ["the workload names another calibration than this table's"]


def test_a_workload_without_a_calibration_identity_refuses(added):
    def mutate(report):
        report["workload"]["calibration"] = None
    assert (f"the workload names no calibration, so this table's calibration "
            f"{CALIBRATION_SHA} is bound to nothing") in added(mutate)


def test_a_relation_that_names_another_full_engine_run_refuses(tmp_path):
    """The digest comes from the relation's own full-engine run, so pointing
    the relation at the native run refuses rather than admitting its manifest."""
    relation = copy.deepcopy(RELATION)
    relation["full_engine_run_id"] = "dense"
    assert ("stale runtime_manifest_sha256: the report was measured on other bytes"
            in refusals(tmp_path, relation=relation))


def test_admission_requires_the_loaded_relation(tmp_path):
    table = build_table(tmp_path, agreeing_report_bytes())
    with pytest.raises(RuntimePriceError, match="requires the loaded runtime relation"):
        admit_fixed_resources(table, {})


# --------------------------------------------------------------------------
# Unsupported boundary: the scalar budget is TP1, one device, resident, eager,
# one request, and nothing else is projected.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("overrides,expected", [
    ({"graph_mode": "cudagraph"},
     "the table's graph_mode is 'cudagraph', and a recomputed partition covers only 'eager'"),
    ({"serving_context": {"residency": "streamed"}},
     "the table's residency is 'streamed', and a recomputed partition covers only 'resident'"),
    ({"tensor_parallel": 2},
     "the table's topology is 'tp2', and a recomputed partition covers only 'tp1'"),
    ({"batch_size": 4},
     "the table's batch size is 4, and a recomputed partition covers only one request"),
])
def test_an_unsupported_boundary_refuses(tmp_path, baseline, overrides, expected):
    assert expected not in baseline
    assert expected in refusals(tmp_path, context=context_payload(**overrides))


# --------------------------------------------------------------------------
# Assignment-dependent shared state, and the roster the reference partitions.
# --------------------------------------------------------------------------

def test_a_second_priced_format_for_one_unit_is_the_boundary_question(tmp_path):
    """One measured assignment prices an alternative only under a named
    transient charge boundary, whose route-class scope decides it
    (`test_transient_charge_boundary`). Without one, the multi-format menu is
    refused through the same one sentence as everything else the boundary
    owns, never through a sentence of its own."""
    rows = [("unit.a", "NVFP4"), ("unit.a", "FP8_DYNAMIC"), ("unit.b", "NVFP4")]
    reasons = refusals(tmp_path, rows=rows)
    assert not any("prices more than one format" in reason for reason in reasons)
    assert ("the table declares no transient charge boundary, so no candidate activation or "
            "scratch term may be compared to a priced row") in reasons


def test_a_census_that_omits_a_priced_unit_refuses(added):
    def mutate(report):
        report["reference"]["canonical_census"]["units"] = ["unit.a"]
    assert ("the canonical census names units ['unit.a'] where this table prices "
            "['unit.a', 'unit.b']") in added(mutate)


def test_a_selected_row_omitted_for_a_census_unit_refuses(added):
    def mutate(report):
        report["reference"]["selected_rows"] = [{"unit": "unit.a", "format": "NVFP4"}]
    assert ("the selected rows cover units ['unit.a'] where the census names "
            "['unit.a', 'unit.b']") in added(mutate)


def test_two_selected_rows_for_one_unit_refuse(added):
    def mutate(report):
        report["reference"]["selected_rows"].append({"unit": "unit.a", "format": "FP8_DYNAMIC"})
    assert ("unit 'unit.a' carries more than one selected row, so the report measures no "
            "single complete assignment") in added(mutate)


def test_a_selected_row_that_names_no_format_refuses(added):
    """What the producer emits today, which is why no selected row binds to a
    priced table row yet."""
    def mutate(report):
        report["reference"]["selected_rows"] = [{"unit": unit} for unit in CLOSED_UNITS]
    assert added(mutate) == [
        f"the selected row for unit {unit!r} names no format, so it binds to no priced table row"
        for unit in CLOSED_UNITS]


def test_a_selected_row_this_table_does_not_price_refuses(added):
    def mutate(report):
        report["reference"]["selected_rows"][0]["format"] = "MXFP4"
    assert added(mutate) == [
        "selected row ('unit.a', 'MXFP4') is not a row this table prices"]


@pytest.mark.parametrize("row", [{"unit": "unit.a", "format": "NVFP4", "bytes": 1},
                                 {"format": "NVFP4"}, "unit.a"])
def test_a_selected_row_that_is_not_a_closed_reference_refuses(added, row):
    def mutate(report):
        report["reference"]["selected_rows"][0] = row
    assert "selected row 0 is not a unit-and-format reference" in added(mutate)


def test_a_reference_without_a_canonical_census_refuses(added):
    def mutate(report):
        report["reference"]["canonical_census"] = None
    assert ("the reference carries no canonical census naming its units, so it partitions no "
            "model roster") in added(mutate)


# --------------------------------------------------------------------------
# A synthetic capture admits nothing.
# --------------------------------------------------------------------------

def test_a_synthetic_capture_refuses_on_this_gate_s_own_authority(tmp_path, baseline):
    """`fixture_provenance` travels from capture to ledger to `identity`, so a
    synthetic artifact can never read as a measurement. Clearing it removes
    this refusal and no other, which is what makes it a check rather than a
    restatement of the fixture's own comment."""
    report = agreeing_report()
    provenance = report["identity"]["fixture_provenance"]
    expected = (f"the report declares fixture provenance {provenance!r}, and a synthetic "
                "capture admits no measured table")
    assert expected in baseline
    report["identity"]["fixture_provenance"] = None
    assert expected not in refusals(tmp_path, report)


def test_the_receipt_must_reference_a_report_rather_than_claim_a_result(tmp_path):
    """Inline numbers, status flags and proof digests are not recomputable, so
    they refuse before the relation is read at all."""
    for claim in ({}, {"resident_bytes": 0}, {"status": "qualified_complete"},
                  {"path": "report.json"}, {"path": "report.json", "sha256": "a" * 64,
                                            "admitted": True}, "report.json", 0):
        with pytest.raises(RuntimePriceError, match="must reference one recomputable"):
            admit_fixed_resources(receipt_table(tmp_path, claim), RELATION)


def test_a_receipt_with_no_resources_keeps_the_incomplete_refusal(tmp_path):
    with pytest.raises(RuntimePriceError, match="producer admission is incomplete"):
        admit_fixed_resources(receipt_table(tmp_path, None), RELATION)


def test_a_tampered_report_that_keeps_the_receipt_s_hash_refuses(tmp_path):
    table = build_table(tmp_path, agreeing_report_bytes(), rows=(), fixed_assignment={})
    (tmp_path / "report.json").write_bytes(b'{"schema": "tessera.full_engine_resource_report.v1"}')
    with pytest.raises(RuntimePriceError, match="artifact SHA-256"):
        admit_fixed_resources(table, RELATION)


# --------------------------------------------------------------------------
# What this schema version cannot express. These are disclosures, not checks:
# no input lifts them, which is exactly why nothing here pretends otherwise.
# --------------------------------------------------------------------------

def test_the_gate_names_what_the_producer_still_owes(baseline):
    owed = ["the capture observes no timing_captures, so the fixed prefill and decode charge "
            "has no evidence",
            "the capture observes no owner_views, so the fixed member roster and each "
            "candidate's retained weights has no evidence",
            # The startup and cache domains close on observation shapes this
            # schema defines; this capture carries neither, so the gate names
            # the open domain rather than an observation nothing can read.
            "domain worker_startup is not closed, so every term depending on it stays null",
            "domain cache_capacity is not closed, so every term depending on it stays null",
            "the table declares no transient charge boundary, so no candidate activation or "
            "scratch term may be compared to a priced row",
            "the partition names no fixed member, so this table's fixed_assignment binds to no "
            "observed allocation"]
    for reason in owed:
        assert reason in baseline


def test_the_gate_names_the_placement_obligation_it_cannot_recompute(baseline):
    """A placement has to satisfy `max(scalar_budget_bytes,
    non_step_transient_peak_bytes)`. `fixed_resident` depends on
    `worker_startup`, which closes only on a startup observation this capture
    does not carry, so the budget side is null here and the obligation is null
    with it. The gate says so rather than admitting against the half it does
    have."""
    assert ("no placement obligation is recomputable, so this table's fixed resources are "
            "admitted against no device extent") in baseline


def test_an_unpriceable_off_step_peak_adds_its_own_refusal(baseline, added):
    """The off-step side needs the same join a scratch term needs. When it goes
    null the gate names that side, not only the obligation built over it, so a
    reader can tell which half is missing."""
    assert not [reason for reason in baseline if "off-step transient peak" in reason]

    def mutate(report):
        # `external_closure` stops closing, which is what an off-step price
        # depends on: a peak over rows whose external bytes were never closed
        # is a floor wearing a total's name.
        report["observations"]["external_native_peak_bytes"] = None
        report["partition"]["domains"]["external_closure"] = {
            "state": "open", "evidence": [], "reason": "no disjoint observed charge"}
    assert ("no off-step transient peak is recomputable, so this report prices nothing the "
            "engine holds while no engine step is running") in added(mutate)


def test_the_absent_timing_partition_leaves_the_prefill_charge_unevidenced(baseline):
    """The prefill axis the measured table exists to serve. `evaluate_measured_
    assignment` sums `fixed_resources.prefill_ms` into the operator-sum budget
    `--slo-prefill-p95-ttft-ms` gates, and this schema version emits no timing
    observation at all, so a perfect capture still admits no prefill charge."""
    resources = agreeing_resources()
    for field in ("prefill_ms", "decode_ms"):
        assert (f"the report carries no timing partition, so this table's fixed {field} "
                f"({getattr(resources, field)}) has no evidence") in baseline


def test_no_candidate_row_resident_charge_is_expressible(baseline):
    assert ("no candidate_resident is recomputable, so no priced row's resident bytes has "
            "evidence") in baseline
    assert not [reason for reason in baseline if "resident bytes 1600" in reason]


def test_the_gate_returns_no_admission_token(baseline):
    """The loader sets `fixed_resources_admitted` only because this raised nothing;
    there is no success value for a caller to read, mistake for a proof, or
    carry past the gate."""
    import ast
    import prismaquant.runtime_provenance as module
    assert baseline
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    gate = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "admit_fixed_resources")
    assert [node for node in ast.walk(gate) if isinstance(node, ast.Return)] == []
