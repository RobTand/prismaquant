"""Test two layers and two ranks with small CPU fixtures."""
import hashlib
import json

import pytest


from prismaquant import pact_v2_promotion as promotion
from prismaquant import select_validated_frontier as selector
from prismaquant import validate_assignments_kl as validator
from prismaquant.footprint import assignment_serialization_sha256
from prismaquant.layer_config import BODY_ASSIGNMENT_BPP_SCOPE
from prismaquant.serving_scope import ServingTarget

META = "__prismaquant__"
BLOCK = "pact_v2_served_validation"
INPUTS = "pact_v2_served_validation_inputs"
SCHEMA = "prismaquant.pact_v2_served_validation.v1"
PIN = "served_validation_receipt_sha256"
REFUSAL = "proposal-only PACT frontiers require served validation before selection"
METRICS = dict(bpp=4.25, kl=.031, kl_stderr=.002, ppl=7.5, kl_p95=.08, kl_p99=.12, kl_max=.16)
TARGET = dict(platform="sm_121", runtime_image="vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14",
              execution_mode="eager", residency="resident")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def served(pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    return proposal, _pqx(receipt), frontier, schedule


def _write_inputs(tmp_path, proposal, receipt, frontier, schedule=None):
    proposal_path = tmp_path / "proposal.json"
    receipt_path = tmp_path / "receipt.json"
    raw_proposal = (json.dumps(proposal, indent=2) + "\n").encode()
    proposal_path.write_bytes(raw_proposal)
    receipt = {"proposal_config_sha256": _sha(raw_proposal)} | receipt
    raw_receipt = (json.dumps(receipt) + "\n").encode()
    receipt_path.write_bytes(raw_receipt)
    out = dict(proposal_config=proposal_path, proposal_config_sha256=_sha(raw_proposal),
               served_validation_receipt=receipt_path, served_validation_receipt_sha256=_sha(raw_receipt),
               frontier=frontier, frontier_sha256=_sha(frontier.read_bytes()), expected_teacher_sha256="5" * 64,
               expected_exported_wire_sha256="3" * 64,
               output=tmp_path / "validated.json")
    if schedule is not None:
        out.update(schedule=schedule, schedule_sha256=_sha(schedule.read_bytes()))
    return out


def _frontier_row(args, *, path=None, label="served"):
    return promotion.build_validated_frontier_row(
        path or args["output"], label=label, expected_receipt_sha256=args[PIN],
    )


@pytest.mark.parametrize("fields, refusal", [
    ({}, None),
    (dict(solver_backend="python", solver_binary_sha256=None, replay_backend=None,
          independent_python_verified=False), None),
    (dict(independent_python_verified=False), "independent Python"),
    (dict(independent_python_verified=1), "independent Python"),
    (dict(replay_backend=None), None),
    (dict(replay_backend="python"), "independent Python"),
    (dict(replay_backend="bogus"), "independent Python"),
    (dict(replay_backend=None, independent_python_verified=False), "independent Python"),
    (dict(solver_binary_sha256="forged"), "solver_binary_sha256"),
    (dict(solver_backend="python"), "invalid Python solver provenance"),
    (dict(solver_backend="other"), "invalid Python solver provenance"),
    (None, "incomplete frontier solver provenance"),
])
def test_promotion_checks_solver_provenance(tmp_path, served, fields, refusal):
    proposal, receipt, frontier, schedule = served
    doc = json.loads(frontier.read_bytes()) | dict(solver_backend="rust", solver_binary_sha256="a"*64,
                                                  replay_backend="rust", independent_python_verified=True)
    if fields is None:
        del doc["solver_binary_sha256"]
    else:
        doc.update(fields)
    frontier.write_bytes(_canonical(doc))
    pin = _sha(frontier.read_bytes())
    proposal[META]["prefill_frontier_replay"]["frontier_sha256"] = pin
    args = _write_inputs(tmp_path, proposal, receipt | {"frontier_sha256": pin}, frontier, schedule)
    if refusal is None:
        promotion.admit_served_pact_v2_proposal(**args)
        assert json.loads(args["output"].read_bytes())[META]["selection_status"] == "validated"
    else:
        with pytest.raises(ValueError, match=refusal):
            promotion.admit_served_pact_v2_proposal(**args)


def _selection_args(tmp_path, *rows):
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"results": rows}))
    return ["--validation-json", str(validation), "--mode", "saturation", "--output-layer-config",
            str(tmp_path / "chosen.json"), "--output-assignment", str(tmp_path / "assignment.json"),
            "--output-summary", str(tmp_path / "summary.json")]


@pytest.mark.parametrize(("observations", "error"), [
    ({"itl_p50_ms": 21}, "decode_workload"),
    ({"decode_tok_per_j": 13}, "decode_workload"),
    ({"decode_workload": "B08", "itl_p50_ms": 21}, "decode_workload"),
    ({"total_resident_bytes": 199}, "reconciled rank sum"),
    ({"total_disk_bytes": 148, "wire_bytes": 149}, "below wire_bytes"),
    ({"total_unique_params": 399, "quantizable_params": 400}, "below quantizable_params"),
    ({"total_unique_params": 401, "quantizable_params": 300, "unquantizable_unique_params": 100},
     "plus unquantizable_unique_params"),
    ({"total_resident_bytes": 220, "whole_model_resident_by_rank": [130, 80]}, "whole-model rank sum"),
    ({"total_resident_bytes": 220, "whole_model_resident_by_rank": [110, 110]}, "reconciled rank census"),
    ({"total_resident_bytes": 220, "fixed_resident_bytes": 19}, "plus the fixed floor"),
])
def test_promotion_refuses_unscoped_metrics_and_contradictory_totals(tmp_path, served, observations, error):
    proposal, receipt, frontier, schedule = served
    args = _write_inputs(tmp_path, proposal, receipt | observations, frontier, schedule)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("supplied,error", [
    ({"hessian": {"supplied": 0}}, "hessian.supplied must be a boolean"),
    ({"hessian": {"supplied": True}}, "hessian requires a bound fit capture"),
    ({"hessian": {"supplied": False, "unknown": 1}}, "hessian contains unknown fields"),
    ({"serving_scope": {"target": TARGET, "by_unit": {}, "tp_degree": 2}},
     "serving_scope omits a selected unit"),
    ({"serving_scope": {"target": TARGET, "by_unit": {}, "tp_degree": 4}},
     "serving_scope TP degree differs from the served rank count"),
])
def test_receipt_pin_does_not_replace_export_schema_checks(tmp_path, served, supplied, error):
    served[1]["export_metadata_sha256"] = _sha(_canonical(supplied))
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args, **supplied)
    assert not args["output"].exists()


@pytest.mark.parametrize("fields,admitted", [
    ({}, False), (dict(tp_degree=1), False), (dict(tp_degree=2), True),
    # An expert parallel scope names ep_degree and world_size = tp_degree x ep_degree; the receipt has two ranks.
    (dict(ep_degree=2, world_size=2), True), (dict(tp_degree=2, ep_degree=1, world_size=2), True),
    (dict(ep_degree=2), False), (dict(world_size=2), False), (dict(ep_degree=True, world_size=1), False),
    (dict(ep_degree=2, world_size=3), False), (dict(tp_degree=2, ep_degree=2, world_size=4), False),
])
def test_export_scope_rank_count_matches_served_world(tmp_path, served, fields, admitted):
    proposal, receipt, frontier, schedule = served
    scope = {"target": TARGET, "by_unit": {
        name: ServingTarget(**TARGET).context("dense").as_dict() for name in PQX
    }} | fields
    receipt["export_metadata_sha256"] = _sha(_canonical({"serving_scope": scope}))
    args = _write_inputs(tmp_path, proposal, receipt, frontier, schedule)
    if admitted:
        output = promotion.admit_served_pact_v2_proposal(**args, serving_scope=scope)
        assert json.loads(output.read_bytes())[META]["serving_scope"] == scope
    else:
        with pytest.raises(ValueError, match="TP degree differs from the served rank count|ep_degree"):
            promotion.admit_served_pact_v2_proposal(**args, serving_scope=scope)
        assert not args["output"].exists()


def test_export_metadata_must_be_pinned_and_explicit(tmp_path, served):
    supplied = {"hessian": {"supplied": False}}
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match="export_metadata_sha256 mismatch"):
        promotion.admit_served_pact_v2_proposal(**args, **supplied)
    served[1]["export_metadata_sha256"] = _sha(_canonical(supplied))
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match="export_metadata_sha256 mismatch"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()
    output = promotion.admit_served_pact_v2_proposal(**args, **supplied)
    assert json.loads(output.read_bytes())[META]["hessian"] == {"supplied": False}


@pytest.mark.parametrize("change,error", [
    ({"extra": 1}, "extra"), ({"schema": "unknown"}, "schema"), ({"verdict": "fail"}, "verdict"),
    ({"point_id": "6" * 64}, "point_id mismatch"), ({"scope_digest": "6" * 64}, "scope_digest mismatch"),
    ({"frontier_sha256": "6" * 64}, "frontier_sha256 mismatch"),
    ({"assignment_sha256": "6" * 64}, "pqx arm digests"),
    ({"proposal_config_sha256": "6" * 64}, "proposal_config_sha256 mismatch"),
    ({"exported_wire_sha256": "G" * 64}, "exported_wire_sha256"), ({"serve_mode": "auto"}, "serve_mode"),
    ({"eval_window_count": 1}, "eval_window_count"), ({"eval_window_count": True}, "eval_window_count"),
    ({"fallback_dispatches": 1}, "fallback_dispatches"), ({"fallback_dispatches": False}, "fallback_dispatches"),
    ({"native_dispatches": 0}, "native_dispatches"), ({"ppl": "7.5"}, "ppl"),
    ({"payload_bpp": 0}, "payload_bpp"), ({"full_vocab_kl_stderr": -.01}, "full_vocab_kl_stderr"),
    ({"kl_tail": {"kl_p95": .08, "kl_p99": .12}}, "kl_max"),
    ({"kl_tail": {"kl_p95": .08, "kl_p99": .12, "kl_max": float("nan")}}, "invalid JSON number"),
    ({"kl_tail": {"kl_p95": .13, "kl_p99": .12, "kl_max": .16}}, "kl_tail requires"),
    ({"kl_tail": {"kl_p95": .08, "kl_p99": .12, "kl_max": .11}}, "kl_tail requires"),
    ({"live_resident_bytes": [120, 80, 0]}, "different rank count"),
    ({"live_resident_bytes": [True, 80]}, "live_resident_bytes"),
    ({"live_resident_bytes": [120, 91]}, "exact per-rank resident equality"),
    ({"live_resident_bytes": [120, 81]}, "exact per-rank resident equality"),
    ({"teacher_reference_mode": "resident"}, "teacher_reference_mode"), ({"teacher_reference_mode": None}, "teacher_reference_mode"),
])
def test_invalid_receipt_leaves_no_output(tmp_path, served, change, error):
    proposal, receipt, frontier, schedule = served
    args = _write_inputs(tmp_path, proposal, receipt | change, frontier, schedule)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def test_matching_pqx_arm_digest_must_still_match_the_proposal(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    changed = _pqx(receipt | {"assignment_sha256": "6" * 64})
    args = _write_inputs(tmp_path, proposal, changed, frontier, schedule)
    with pytest.raises(ValueError, match="proposal assignment_sha256 mismatch"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("mode", ["resident_vllm", "streamed_native"])
def test_receipt_names_the_teacher_reference_mode(tmp_path, served, mode):
    """``served_arm`` writes the streamed mode. test_pact_campaign checks the values against pact_campaign_gold."""
    proposal, receipt, frontier, schedule = served
    args = _write_inputs(tmp_path, proposal, receipt | {"teacher_reference_mode": mode}, frontier, schedule)
    promotion.admit_served_pact_v2_proposal(**args)
    assert args["output"].exists()


@pytest.mark.parametrize("key", ["ppl", "kl_tail"])
def test_missing_quality_evidence_refuses(tmp_path, served, key):
    served[1].pop(key)
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match=f"missing=.*{key}"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("substitution,error", [(b'"ppl":1e400', "ppl must be finite"),
                                                   (b'"ppl":7.5,"ppl":7.5', "duplicate JSON key 'ppl'")])
def test_strict_json_refuses_overflow_and_duplicate_keys(tmp_path, served, substitution, error):
    args = _write_inputs(tmp_path, *served)
    path = args["served_validation_receipt"]
    changed = path.read_bytes().replace(b'"ppl": 7.5', substitution)
    path.write_bytes(changed)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**(args | {"served_validation_receipt_sha256": _sha(changed)}))
    assert not args["output"].exists()


def test_pins_and_frontier_solver_totals(tmp_path, served):
    proposal, receipt, frontier, schedule = served
    args = _write_inputs(tmp_path, *served)
    for field, error in (
        ("proposal_config_sha256", "proposal config SHA-256 mismatch"),
        ("served_validation_receipt_sha256", "receipt SHA-256 mismatch"),
        ("frontier_sha256", "frontier SHA-256 mismatch"),
        ("expected_teacher_sha256", "teacher_logits_sha256 mismatch"),
        ("expected_exported_wire_sha256", "exported_wire_sha256 mismatch"),
    ):
        with pytest.raises(ValueError, match=error):
            promotion.admit_served_pact_v2_proposal(**(args | {field: "6" * 64}))
    for edited, field in ((dict(solver_resident_by_rank=[120, 82], live_resident_bytes=[120, 82]), "solver_resident_by_rank"),
                          (dict(resident_cap_bytes=None), "resident_cap_bytes")):
        args = _write_inputs(tmp_path, proposal, _pqx(receipt | edited), frontier, schedule)
        with pytest.raises(ValueError, match=f"frontier {field} mismatch"):
            promotion.admit_served_pact_v2_proposal(**args)
        assert not args["output"].exists()


def test_cli_requires_independent_pins(tmp_path, served, capsys):
    args = _write_inputs(tmp_path, *served)
    for field in ("frontier", "frontier_sha256", "expected_teacher_sha256",
                  "expected_exported_wire_sha256"):
        argv = [v for k, val in args.items() if k != field for v in ("--" + k.replace("_", "-"), str(val))]
        with pytest.raises(SystemExit) as error:
            promotion.main(argv)
        flag = "--" + field.replace("_", "-")
        assert error.value.code == 2 and f"the following arguments are required: {flag}" in capsys.readouterr().err
        assert not args["output"].exists()


@pytest.mark.parametrize("change", ["assignment", "rehashed_assignment", BLOCK, INPUTS, "proposal_provenance",
                                    "placement", "serving_scope", "hessian", "serve_constraints",
                                    "uniform_control", "all", "absent"])
def test_selector_refuses_tampered_or_stripped_standing(tmp_path, served, change):
    args = _write_inputs(tmp_path, *served)
    output = promotion.admit_served_pact_v2_proposal(**args)
    row = _frontier_row(args)
    admitted = json.loads(output.read_bytes())
    meta = admitted[META]
    if change in ("assignment", "rehashed_assignment"):
        admitted[next(iter(PQX))] = "BF16"
        if change == "rehashed_assignment":
            meta[BLOCK]["assignment_sha256"] = _sha(_canonical({k: v for k, v in admitted.items() if k != META}))
    elif change == "placement":
        meta["certifies_placement"] = True
    elif change in ("serving_scope", "hessian", "serve_constraints", "uniform_control"):
        meta[change] = {"unverified": True}
    elif change == "all":
        del admitted[META]
    elif change == "absent":
        output.unlink()
    else:
        del meta[change]
    if change != "absent":
        output.write_bytes(_canonical(admitted))
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError) as error:
            select([row])
        assert str(error.value) == REFUSAL


def test_selector_binds_metrics_to_the_row_pins(tmp_path, served):
    proposal, receipt, frontier, schedule = served
    original = _write_inputs(tmp_path, *served)
    output = promotion.admit_served_pact_v2_proposal(**original)
    with pytest.raises(TypeError, match="expected_receipt_sha256"):
        promotion.build_validated_frontier_row(output, label="served")
    row = _frontier_row(original)
    for changed, error in (({k: v for k, v in row.items() if k != PIN}, "requires a receipt and assignment"),
                           (row | {"assignment_sha256": "6" * 64}, "assignment_sha256 mismatch"),
                           (row | {"source_standing": [{"research_only": True}]}, REFUSAL)):
        with pytest.raises(ValueError, match=error):
            selector.measured_rows([changed])
    receipt["pqx"]["selected"]["kl"] = .017
    args = _write_inputs(tmp_path, proposal, receipt | {"full_vocab_kl_mean": .017}, frontier, schedule)
    replacement = promotion.admit_served_pact_v2_proposal(**(args | {"output": tmp_path / "replacement.json"}))
    replacement.replace(output)
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError, match=f"{PIN} mismatch"):
            select([row])
    with pytest.raises(ValueError, match="admitted receipt SHA-256 mismatch"):
        _frontier_row(original)
    new_row = _frontier_row(args)
    assert new_row[PIN] != row[PIN] and new_row["kl"] == .017
    assert selector.measured_rows([new_row])[0]["kl"] == .017


def test_kl_validator_preserves_served_source_standing(tmp_path, served):
    args = _write_inputs(tmp_path, *served)
    path = promotion.admit_served_pact_v2_proposal(**args)
    assignment, row = validator._resolved_assignment_row("validated", str(path), {}, ())
    assert assignment == PQX
    stamp, = row["resolved_assignment_payload"]["source_standing"]
    assert stamp[PIN] == args["served_validation_receipt_sha256"]
    assert stamp["assignment_sha256"] == served[1]["assignment_sha256"]
    picked, _ = selector.select_frontier_point([row | {"kl": .21, "bpp": 8}])
    assert picked[PIN] == stamp[PIN] and picked["kl"] == METRICS["kl"]
    _, mixed = validator._resolved_assignment_row("mixed", str(path), {"model.other": "BF16"}, ())
    with pytest.raises(ValueError, match="differs from the served PACT v2 assignment"):
        selector.measured_rows([mixed | {"kl": .21, "bpp": 8}])
    path.unlink()
    with pytest.raises(ValueError, match=REFUSAL):
        selector.measured_rows([row | {"kl": .21, "bpp": 8}])


@pytest.mark.parametrize("replay", [None, {}, {"schema": "prismaquant.prefill_frontier.replay.v1"}])
def test_bare_replay_standing_cannot_be_stripped(tmp_path, replay):
    path = tmp_path / "bare_replay.json"
    path.write_bytes(_canonical(PQX | {META: {"prefill_frontier_replay": replay}}))
    with pytest.raises(ValueError, match=REFUSAL):
        selector.measured_rows([{"path": str(path), **METRICS}])
    _, row = validator._resolved_assignment_row("bare replay", str(path), {}, ())
    path.unlink()
    with pytest.raises(ValueError, match=REFUSAL):
        selector.select_frontier_point([row | METRICS])
    del row["resolved_assignment_payload"]["source_standing"]
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError, match="payload does not match the identity"):
            select([row | METRICS])
    stripped = {k: v for k, v in row.items() if k != "resolved_assignment_payload"} | METRICS
    path.write_bytes(_canonical(PQX))
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError, match="resolved measured assignment payload must be an object"):
            select([stripped])


def test_unreadable_legacy_row_cannot_set_the_kl_budget(tmp_path):
    path = tmp_path / "verified.json"
    assignment = {"model.legacy": "BF16"}
    path.write_bytes(_canonical(assignment))
    valid = dict(path=str(path), assignment_sha256=assignment_serialization_sha256(assignment),
                 bpp=8, bpp_scope=BODY_ASSIGNMENT_BPP_SCOPE, kl=.1,
                 decode_workload="B8", decode_tok_per_j=20, kl_max=.2)
    low = dict(path=str(tmp_path / "unreadable.json"), bpp=4, kl=.001, decode_workload="B8",
               decode_tok_per_j=5, kl_max=.1)
    options = dict(mode="best-tok-per-j", max_kl_delta=.01, tail_veto="kl_max")
    assert selector.select_frontier_point([valid], **options)[0]["label"] == "verified"
    vetoed = []
    with pytest.raises(ValueError, match="requires a readable assignment"):
        selector.select_frontier_point([low, valid], vetoed=vetoed, **options)
    assert vetoed == []
    with pytest.raises(ValueError, match="requires a readable assignment"):
        selector.main(_selection_args(tmp_path, low, valid) + ["--mode", "best-tok-per-j", "--max-kl-delta", ".01"])
    assert not (tmp_path / "chosen.json").exists() and not (tmp_path / "assignment.json").exists()


def test_raw_proposal_and_overwrite_refuse(tmp_path, served):
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError) as error:
        selector.measured_rows([{"path": str(args["proposal_config"]), **METRICS}])
    assert str(error.value) == REFUSAL
    output = args["output"]
    output.symlink_to(tmp_path / "absent.json")
    with pytest.raises(ValueError, match="cannot overwrite"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert output.is_symlink() and not output.resolve().exists()
    output.unlink()
    assert promotion.admit_served_pact_v2_proposal(**args) == output
    data = output.read_bytes()
    with pytest.raises(ValueError, match="cannot overwrite"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert output.read_bytes() == data


# R1 P0-02: PQX standing binds lane, runtime, draws, route census and a fitted matched-byte uniform control.
PQX = {
    "model.layers.0.mlp.down_proj": "URTQ1_KA3_MAAAA",
    "model.layers.1.mlp.down_proj": "URTQ1_KA4_M0000",
}
PQX_UNIT_SHAPES = {layer: [128, 128, False] for layer in PQX}
PQX_ALLOWED_FORMATS = ["URTQ1_KA3_M0000", "URTQ1_KA3_MAAAA", "URTQ1_KA4_M0000"]
PQX_CONTROL_ASSIGNMENT = {layer: "URTQ1_KA3_MAAAA" for layer in PQX}
PQX_UPPER_ASSIGNMENT = {layer: "URTQ1_KA4_M0000" for layer in PQX}
PQX_SELECTED_BYTES = 16392  # 7684 (3.5b) + 8708 (4.0b) on [128, 128, False]
PQX_CONTROL_BYTES = 15368   # 2 * 7684 (3.5b)
PQX_UPPER_BYTES = 17416     # 2 * 8708 (4.0b)


def _pqx_block_for(
    receipt,
    *,
    unit_shapes=None,
    allowed_formats=None,
    selected_bytes=PQX_SELECTED_BYTES,
    control_format="URTQ1_KA3_MAAAA",
    control_bytes=PQX_CONTROL_BYTES,
    next_rung_format="URTQ1_KA4_M0000",
    next_rung_bytes=PQX_UPPER_BYTES,
    include_upper=True,
    fixed_payload_bytes=None,
    route_census=None,
    runtime=None,
    **changes,
):
    from prismaquant.pqx_runtime import ALLOCATOR_CENSUS_SCOPE, APPROVED_WHEELS, PIN

    RUNTIME = runtime or PIN
    live = list(receipt["live_resident_bytes"])
    shapes = {k: list(v) for k, v in (unit_shapes or PQX_UNIT_SHAPES).items()}
    menu = list(allowed_formats or PQX_ALLOWED_FORMATS)
    control_assignment = {layer: control_format for layer in shapes}
    selected_arm = dict(fitted=True, reloaded=True, payload_bytes=selected_bytes, artifact_sha256="3" * 64,
                        assignment_sha256=receipt["assignment_sha256"], nll=2.0, ppl=receipt["ppl"],
                        kl=receipt["full_vocab_kl_mean"], kl_max=receipt["kl_tail"]["kl_max"])
    control_arm = dict(fitted=True, reloaded=True, payload_bytes=control_bytes, artifact_sha256="9" * 64,
                       assignment_sha256=_sha(_canonical(control_assignment)), uniform_format=control_format,
                       assignment=control_assignment, next_rung_format=next_rung_format,
                       next_rung_payload_bytes=next_rung_bytes, nll=2.01, ppl=7.6, kl=.032, kl_max=.17)
    block = dict(lane="pqx", byte_population=promotion.PQX_PAYLOAD_BPP_SCOPE,
                 runtime=dict((k, RUNTIME[k]) for k in ("package", "commit", "contract_sha256")) | {
                     "wheel_sha256": APPROVED_WHEELS[RUNTIME["commit"]]["cuda-aarch64"]},
                 fit_draw_sha256="7" * 64, eval_draw_sha256="8" * 64, draws_disjoint=True,
                 gate_scope="bind_time_static_route_census",
                 route_census=route_census or {"urtq1": dict(native=3, fallback=0, plain=1)},
                 allocator_census=dict(scope=ALLOCATOR_CENSUS_SCOPE, allocated_by_rank=live,
                                       reserved_by_rank=[n + 1024 for n in live], max_reserved_delta_bytes=2 * 1024 * 1024),
                 unit_shapes=shapes, allowed_formats=menu, selected=selected_arm, control=control_arm)
    if fixed_payload_bytes is not None:
        block["fixed_payload_bytes"] = fixed_payload_bytes
    if include_upper and next_rung_format is not None:
        upper_assignment = {layer: next_rung_format for layer in shapes}
        block["upper_control"] = dict(
            fitted=True, reloaded=True, payload_bytes=next_rung_bytes, artifact_sha256="a" * 64,
            assignment_sha256=_sha(_canonical(upper_assignment)), uniform_format=next_rung_format,
            assignment=upper_assignment, nll=1.95, ppl=7.3, kl=.025, kl_max=.14,
        )
    for path, value in changes.items():
        *parents, leaf = path.split(".")
        node = block
        for parent in parents:
            node = node[parent]
        node[leaf] = value
    return receipt | dict(schema=promotion.PQX_SERVED_VALIDATION_SCHEMA, runtime_contract_sha256=RUNTIME["contract_sha256"],
                      pqx=block)


def _pqx(receipt, **changes):
    return _pqx_block_for(receipt, **changes)


def _build_pqx_schedule(
    unit_shapes,
    allowed_formats,
    *,
    fixed_wire=0,
    fixed_resident=(0, 0),
    compat_profile="extended",
    must_understand=(),
    runtime=None,
    allow_half_bits=True,
    escapes=None,
):
    from prismaquant.pqx_schedule import (
        PQX_BYTE_SCOPE,
        PQX_COMPAT_STRICT,
        pqx_cohorts,
        pqx_schedule_info,
        validate_pqx_assignment,
    )

    units = {}
    for layer, dims in unit_shapes.items():
        unit = dict(
            structure="dense",
            in_features=dims[0],
            out_features=dims[1],
            has_bias=dims[2],
            allow_half_bits=allow_half_bits,
        )
        if dims[2] and len(dims) == 4:
            unit["bias_dtype"] = dims[3]
        if "dsv41_mxl1_v1" in must_understand:
            unit.update(structure="routed_moe", mxl1=dict(span=1, exceptions=0, sha256="b" * 64))
        units[layer] = unit
    degree = len(fixed_resident)
    fixed = dict(fixed_wire=fixed_wire, fixed_resident=list(fixed_resident))
    blocks = []
    groups, roles = pqx_cohorts(units, True, compat_profile=compat_profile, must_understand=must_understand)
    for members in groups:
        menu = []
        for fmt in allowed_formats:
            if any(fmt in (escapes or {}).get(layer, ()) for layer in members):
                continue
            wire_b, res_b = validate_pqx_assignment(
                dict.fromkeys(members, fmt), units, roles, True, degree,
                compat_profile=compat_profile, must_understand=list(must_understand), runtime=runtime,
            )
            menu.append(dict(
                assignment=dict.fromkeys(members, fmt), loss=1.0, wire_bytes=wire_b, resident_bytes=list(res_b),
                scratch_peak=[0] * degree, activation_peak=[0] * degree, phase_ms={"capacity": 0}, operators=[],
            ))
        blocks.append(menu)
    doc = dict(
        lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, gated=True, blocks=blocks,
        fixed=fixed, fixed_wire=fixed_wire, fixed_resident=list(fixed_resident),
    )
    if compat_profile != PQX_COMPAT_STRICT or must_understand:
        doc.update(compat_profile=compat_profile, must_understand=list(must_understand))
    if runtime is not None:
        doc["runtime"] = runtime
    if escapes:
        doc["row_collapse_escapes"] = escapes
    info = pqx_schedule_info(doc, verify_options=True)
    return doc, info


def _custom_pqx_fixture(
    tmp_path,
    assignment,
    unit_shapes,
    *,
    allowed_formats=None,
    fixed_payload_bytes=0,
    compat_profile="extended",
    must_understand=(),
    runtime=None,
    allow_half_bits=True,
    escapes=None,
):
    from prismaquant.pqx_schedule import pqx_assignment_payload_bytes

    menu = list(allowed_formats or PQX_ALLOWED_FORMATS)
    schedule_doc, info = _build_pqx_schedule(
        unit_shapes, menu, fixed_wire=fixed_payload_bytes, fixed_resident=(0, 0),
        compat_profile=compat_profile, must_understand=must_understand, runtime=runtime,
        allow_half_bits=allow_half_bits, escapes=escapes,
    )
    schedule_path = tmp_path / "schedule.json"
    schedule_path.write_bytes(_canonical(schedule_doc))
    schedule_sha = _sha(schedule_path.read_bytes())
    wire_bytes = pqx_assignment_payload_bytes(assignment, info)
    point = dict(assignment=assignment, assignment_sha256=_sha(_canonical(assignment)),
                 wire_bytes=wire_bytes, resident_by_rank=[120, 80], placement_by_rank=[138, 94])
    point["point_id"] = _sha(_canonical(point))
    frontier = tmp_path / "frontier.json"
    frontier.write_bytes(_canonical(dict(
        schema="prismaquant.pact_frontier.v2", status="complete", scope_digest=info.scope_digest,
        schedule_sha256=schedule_sha, byte_scope=promotion.PQX_PAYLOAD_BPP_SCOPE,
        caps={"resident": [128, 90], "placement": [144, 100]}, points=[point],
    )))
    stamp = dict(frontier_sha256=_sha(frontier.read_bytes()), point_id=point["point_id"],
                 assignment_sha256=point["assignment_sha256"], scope_digest=info.scope_digest)
    proposal = assignment | {META: dict(
        selection_status="proposal", research_only=True, certifies_placement=False, certifies_p95=False,
        prefill_frontier_replay=stamp | dict(schema="prismaquant.prefill_frontier.replay.v1", selection_status="proposal",
                                           time_claim="operator_sum_proposal", schedule_sha256=schedule_sha),
    )}
    receipt = stamp | dict(
        schema=SCHEMA, exported_wire_sha256="3" * 64, runtime_contract_sha256="4" * 64,
        serve_mode="resident", teacher_logits_sha256="5" * 64, eval_window_count=8, payload_bpp=3.75,
        full_vocab_kl_mean=.031, full_vocab_kl_stderr=.002, ppl=7.5,
        kl_tail=dict(kl_p95=.08, kl_p99=.12, kl_max=.16), live_resident_bytes=[120, 80],
        solver_resident_by_rank=[120, 80], resident_cap_bytes=[128, 90], native_dispatches=14,
        fallback_dispatches=0, verdict="pass",
    )
    return proposal, receipt, frontier, schedule_path, info, wire_bytes


@pytest.fixture
def pqx_served(tmp_path):
    proposal, receipt, frontier, schedule, _, _ = _custom_pqx_fixture(tmp_path, PQX, PQX_UNIT_SHAPES)
    return proposal, receipt, frontier, schedule


def test_pqx_standing_admits_a_non_regressing_point_and_binds_its_scope(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    args = _write_inputs(tmp_path, proposal, _pqx(receipt), frontier, schedule=schedule)
    promotion.admit_served_pact_v2_proposal(**args)
    row = _frontier_row(args)
    assert row["bpp_scope"] == promotion.PQX_PAYLOAD_BPP_SCOPE and (row["ppl"], row["kl"]) == (7.5, .031)


READERS = {"PIN": (), "PIN_V2": ("urtq1_quarter_rates_v1",), "PIN_MXL1": ("per_expert_mixed_k", "dsv41_mxl1_v1")}


def _reader_case(tmp_path, needed, served, **changes):
    """The schedule tokens need one pinned reader, and another one can have served the receipt."""
    from prismaquant import pqx_runtime

    assignment, shapes, menu, block = PQX, PQX_UNIT_SHAPES, PQX_ALLOWED_FORMATS, {}
    if needed == "PIN_MXL1":  # A URTQ1 expert and an MXL1 expert. A 64 x 64 matrix takes 1284 B at 2 bpw, and 1372 B at 2.5 bpw.
        assignment = {f"layers.0.ffn.experts.{e}.w{p}": fmt for e, fmt in enumerate(("URTQ1_KA2_M0000", "MXL1_K4_10")) for p in (1, 3, 2)}
        shapes, menu = {n: [64, 64, False] for n in assignment}, ["URTQ1_KA2_M0000", "MXL1_K4_10"]
        block = dict(unit_shapes=shapes, allowed_formats=menu, selected_bytes=3 * (1284 + 1372), control_format=menu[0], control_bytes=6 * 1284,
                     next_rung_format=menu[1], next_rung_bytes=6 * 1372,
                     route_census={codec: dict(native=3, fallback=0, plain=0) for codec in ("urtq1", "mxl1")})
    proposal, receipt, frontier, schedule, _, _ = _custom_pqx_fixture(tmp_path, assignment, shapes, allowed_formats=menu, must_understand=READERS[needed])
    return _write_inputs(tmp_path, proposal, _pqx_block_for(receipt, runtime=getattr(pqx_runtime, served), **block, **changes), frontier, schedule)


@pytest.mark.parametrize("served", READERS)
@pytest.mark.parametrize("needed", READERS)
def test_promotion_admits_only_the_reader_of_the_schedule_tokens(tmp_path, needed, served):
    args = _reader_case(tmp_path, needed, served)
    if served == needed:
        promotion.admit_served_pact_v2_proposal(**args)
        assert _frontier_row(args)["kl"] == .031
    else:
        with pytest.raises(ValueError, match="not the pinned reader of the schedule must_understand"):
            promotion.admit_served_pact_v2_proposal(**args)
        assert not args["output"].exists()


# From the SHA256SUMS of the builds: cuda-aarch64, then cuda-x86_64 and rocm-x86_64 where that target has an approved wheel.
WHEELS = {
    "PIN": ("b6b7961eee6b83277290a3dc2da80ea03628b1654d781ea27d7f75f024f328b3",
            "543ce867d550d5cc02cce26897837a8b9b09efc05c61fb54cb8b31201c240e17",
            "fa2c6a6679513c0db3db8115c6725667fd154e851b958dda02ba70c508ec1087"),
    "PIN_V2": ("2b001aeec9057aff8044c3f1ae5506f87d1777861f1fdd59e35a91dbc3612779",),
    "PIN_MXL1": ("bccee4a5c50013b7014a2b8db00f8a23cf983ddcff0752c21a007487eb7b8c23",
                 "c10a0cdc31734289103435e1d64d5bda93b8c1cd38e559135211f4c10d5ae636",
                 "97d57ba7a4f209fe14192463cce5bb42e6d168c5943eafb9863d5116ea786cc9"),
}


@pytest.mark.parametrize("reader,wheel", [(reader, wheel) for reader, wheels in WHEELS.items() for wheel in wheels])
def test_promotion_admits_only_an_approved_wheel_of_the_reader(tmp_path, reader, wheel):
    from prismaquant import pqx_runtime

    commits = {name: getattr(pqx_runtime, name)["commit"] for name in WHEELS}
    assert {name: tuple(pqx_runtime.APPROVED_WHEELS[commit].values()) for name, commit in commits.items()} == WHEELS
    promotion.admit_served_pact_v2_proposal(**_reader_case(tmp_path, reader, reader, **{"runtime.wheel_sha256": wheel}))
    for i, bad in enumerate(["6" * 64, wheel.upper(), *(w for name, wheels in WHEELS.items() if name != reader for w in wheels)]):
        (tmp_path / str(i)).mkdir()
        args = _reader_case(tmp_path / str(i), reader, reader, **{"runtime.wheel_sha256": bad})
        with pytest.raises(ValueError, match=f"no approved wheel digest for the reader {commits[reader]}: {bad}"):
            promotion.admit_served_pact_v2_proposal(**args)
        assert not args["output"].exists()


@pytest.mark.parametrize("platform,targets", [
    ("sm_121", [0]), ("sm_121a", [0]), ("sm_120", [0, 1]),
    ("sm_86", [1]), ("sm_89", [1]), ("sm_90", [1]),
    ("gfx1201", [2]), ("gfx1151", [2]), ("gfx942", []), ("sm_75", []),
])
def test_the_wheel_serves_the_platform_of_the_export_scope(tmp_path, pqx_served, platform, targets):
    proposal, receipt, frontier, schedule = pqx_served
    target = ServingTarget(**TARGET | dict(platform=platform))
    scope = dict(target=target.as_dict(), by_unit={name: target.context("dense").as_dict() for name in PQX}, tp_degree=2)
    receipt["export_metadata_sha256"] = _sha(_canonical({"serving_scope": scope}))
    for i, wheel in enumerate(WHEELS["PIN"]):
        (tmp_path / str(i)).mkdir()
        args = _write_inputs(tmp_path / str(i), proposal, _pqx(receipt, **{"runtime.wheel_sha256": wheel}), frontier, schedule)
        if i in targets:
            assert promotion.admit_served_pact_v2_proposal(**args, serving_scope=scope).exists()
        else:
            with pytest.raises(ValueError, match="the wheel is for another serving_scope platform"):
                promotion.admit_served_pact_v2_proposal(**args, serving_scope=scope)


@pytest.mark.parametrize("change,error", [
    ({"runtime.commit": "24cce3698ff4a2128d663bde0910fd152e5f9390"}, "differs from the pins"),
    ({"runtime.contract_sha256": "7bae4c67a6b8c90acc6b129126f4dad70ac337b71c9913b058af6fbf3db639f5"}, "differs from the pins"),
    ({"runtime.wheel_sha256": None}, "wheel digest"), ({"route_census.mxl1.native": 0}, "no native MXL1 route"),
    ({"route_census.mxl1.fallback": 1}, "mxl1 has a fallback route"),
])
def test_an_mxl1_receipt_needs_its_whole_pin_and_native_routes(tmp_path, change, error):
    args = _reader_case(tmp_path, "PIN_MXL1", "PIN_MXL1", **change)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def test_proposal_requires_a_pqx_receipt_and_schedule(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    with pytest.raises(ValueError, match="requires the PQX schema and pqx block"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, proposal, receipt, frontier, schedule))
    with pytest.raises(ValueError, match="requires a pinned schedule"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, proposal, _pqx(receipt), frontier))


def test_pqx_admission_binds_the_frontier_byte_scope_and_payload(tmp_path, pqx_served):
    """R2 #2/#3: the pinned frontier's byte scope and point payload must be the receipt's."""
    proposal, receipt, frontier, schedule = pqx_served
    doc = json.loads(frontier.read_bytes())
    for name, edit, error in (("scope", dict(byte_scope="tensor_payload"), "byte_scope differs"),
                              ("bytes", None, "payload bytes differ from the pinned frontier point"),
                              ("schedule", dict(schedule_sha256="f" * 64), "frontier schedule_sha256 differs")):
        bad = dict(doc, **(edit or {}))
        if edit is None:  # The same point with a different payload count, re-identified so that its pins agree.
            point = {k: v for k, v in doc["points"][0].items() if k != "point_id"} | dict(wire_bytes=148)
            point["point_id"] = _sha(_canonical(point))
            bad["points"] = [point]
        path = tmp_path / f"frontier-{name}.json"
        path.write_bytes(_canonical(bad))
        stamped = dict(receipt, frontier_sha256=_sha(path.read_bytes()), point_id=bad["points"][0]["point_id"])
        proposal_meta = dict(proposal[META], prefill_frontier_replay=dict(
            proposal[META]["prefill_frontier_replay"], frontier_sha256=stamped["frontier_sha256"],
            point_id=stamped["point_id"]))
        (tmp_path / name).mkdir()
        args = _write_inputs(tmp_path / name, proposal | {META: proposal_meta}, _pqx(stamped), path, schedule=schedule)
        with pytest.raises(ValueError, match=error):
            promotion.admit_served_pact_v2_proposal(**args)


@pytest.mark.parametrize("change,error", [
    ({"ppl": 7.6}, "published metrics"), ({"full_vocab_kl_mean": .033}, "published metrics"),
    ({"kl_tail": dict(kl_p95=.08, kl_p99=.12, kl_max=.18)}, "published metrics"),
    ({"wire_bytes": 150}, "published metrics or payload"), ({"runtime_contract_sha256": "4" * 64}, "runtime digest"),
])
def test_pqx_receipt_publishes_only_the_selected_arm(tmp_path, pqx_served, change, error):
    """R2 #3: a top-level copy that differs from the gated arm (a published regression) is refused."""
    proposal, receipt, frontier, schedule = pqx_served
    args = _write_inputs(tmp_path, proposal, _pqx(receipt) | change, frontier, schedule=schedule)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("change,error", [
    ({"control.fitted": False}, "not fitted and reloaded"),
    ({"selected.reloaded": False}, "not fitted and reloaded"),
    ({"control.payload_bytes": PQX_SELECTED_BYTES + 1}, "does not match derived uniform payload bytes"),
    ({"control.nll": 1.99}, "regresses"), ({"control.ppl": 7.4}, "regresses"),
    ({"control.kl": .030}, "regresses"), ({"control.kl_max": .15}, "regresses"),
    ({"selected.ppl": 7.4}, "published metrics"),
    ({"draws_disjoint": False}, "not disjoint"), ({"eval_draw_sha256": "7" * 64}, "not disjoint"),
    ({"runtime.commit": "0" * 40}, "differs from the pin"), ({"runtime.wheel_sha256": None}, "wheel digest"),
    ({"route_census": {"urtq1": dict(native=3, fallback=1, plain=0)}}, "fallback route"),
    ({"gate_scope": "eager_counters"}, "route census"), ({"byte_population": "tensor_payload"}, "population"),
    ({"allocator_census.scope": "separate_process"}, "allocator_census scope"),
    ({"allocator_census.allocated_by_rank": [120]}, "different rank count"),
    ({"allocator_census.allocated_by_rank": [119, 80]}, "below live resident_bytes"),
    ({"allocator_census.reserved_by_rank": [120, 79]}, "invalid reserved/allocated"),
    ({"allocator_census.reserved_by_rank": [120 + 2 * 1024 * 1024 + 1, 80]}, "reserved delta"),
    ({"control.assignment_sha256": None}, "assignment_sha256"),
])
def test_pqx_standing_refuses_every_missing_or_losing_proof(tmp_path, pqx_served, change, error):
    proposal, receipt, frontier, schedule = pqx_served
    args = _write_inputs(tmp_path, proposal, _pqx(receipt, **change), frontier, schedule=schedule)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def test_pqx_promotion_enforces_allocator_census_presence_and_caller_ceiling(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    # Missing allocator_census must fail closed at promotion.
    missing = _pqx(receipt)
    missing["pqx"] = {k: v for k, v in missing["pqx"].items() if k != "allocator_census"}
    (tmp_path / "missing").mkdir()
    with pytest.raises(ValueError, match="pqx"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / "missing", proposal, missing, frontier, schedule=schedule))

    # Caller max_reserved_delta_bytes ceiling enforces tighter bound than receipt ceiling and survives replay.
    (tmp_path / "tight_fail").mkdir()
    with pytest.raises(ValueError, match="exceeds ceiling"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "tight_fail", proposal, _pqx(receipt), frontier, schedule=schedule),
            max_reserved_delta_bytes=1024,
        )
    (tmp_path / "tight_pass").mkdir()
    tight_rec = _pqx(receipt, **{"allocator_census.max_reserved_delta_bytes": 4096})
    args = _write_inputs(tmp_path / "tight_pass", proposal, tight_rec, frontier, schedule=schedule)
    out = promotion.admit_served_pact_v2_proposal(**args, max_reserved_delta_bytes=4096)
    replayed = promotion.validated_pact_v2_receipt(json.loads(out.read_bytes()))
    assert replayed is not None and replayed.pqx["allocator_census"]["max_reserved_delta_bytes"] == 4096
    # Replay catches tampering with pinned max_reserved_delta_bytes ceiling.
    tampered = json.loads(out.read_bytes())
    tampered[META][promotion._INPUTS_KEY]["max_reserved_delta_bytes"] = 512
    with pytest.raises(ValueError, match="exceeds ceiling"):
        promotion.validated_pact_v2_receipt(tampered)


def test_pqx_standing_requires_exact_residency_and_native_urtq1_routes(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    with pytest.raises(ValueError, match="no resident byte tolerance"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path, proposal, _pqx(receipt), frontier, schedule=schedule), max_resident_delta_bytes=1)
    shifted = _pqx(dict(receipt, live_resident_bytes=[119, 80]))
    with pytest.raises(ValueError, match="exact per-rank resident equality"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path, proposal, shifted, frontier, schedule=schedule))
    with pytest.raises(ValueError, match="pqx block"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path, proposal, dict(receipt, pqx={}), frontier, schedule=schedule))


def test_an_urtq1_assignment_needs_a_native_urtq1_route(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    args = _write_inputs(
        tmp_path, proposal, _pqx(receipt, route_census={"rtq1": dict(native=2, fallback=0, plain=0)}),
        frontier, schedule=schedule,
    )
    with pytest.raises(ValueError, match="no native URTQ1 route"):
        promotion.admit_served_pact_v2_proposal(**args)


def test_pqx_control_rejects_one_byte_undersized_and_non_uniform_controls(tmp_path, pqx_served):
    from prismaquant.pqx_schedule import pqx_assignment_payload_bytes, pqx_schedule_info

    proposal, receipt, frontier, schedule = pqx_served
    info = pqx_schedule_info(json.loads(schedule.read_bytes()), verify_options=True)

    # 1. 1-byte control fails closed because control bytes are derived from the pinned schedule.
    (tmp_path / "one_byte").mkdir()
    one_byte = _pqx(receipt, **{"control.payload_bytes": 1})
    with pytest.raises(ValueError, match="does not match derived uniform payload bytes"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "one_byte", proposal, one_byte, frontier, schedule=schedule))

    # 2. Forged next_rung_payload_bytes cannot hide an undersized control.
    (tmp_path / "forged_next").mkdir()
    forged_next = _pqx(receipt, **{"control.next_rung_payload_bytes": PQX_UPPER_BYTES + 1})
    with pytest.raises(ValueError, match="does not match derived next-rung payload bytes"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "forged_next", proposal, forged_next, frontier, schedule=schedule))

    # 3. Skipping an intermediate URTQ1 rung (3.0 -> 4.0 skipping 3.5 when 3.5 is in the schedule) fails closed.
    (tmp_path / "skip_rung").mkdir()
    r3_assignment = {layer: "URTQ1_KA3_M0000" for layer in PQX}
    r3_bytes = pqx_assignment_payload_bytes(r3_assignment, info)
    skip = _pqx(receipt, **{
        "control.uniform_format": "URTQ1_KA3_M0000",
        "control.assignment": r3_assignment,
        "control.assignment_sha256": _sha(_canonical(r3_assignment)),
        "control.payload_bytes": r3_bytes,
        "control.next_rung_format": "URTQ1_KA4_M0000",
        "control.next_rung_payload_bytes": PQX_UPPER_BYTES,
    })
    with pytest.raises(ValueError, match="immediate next eligible uniform rung"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "skip_rung", proposal, skip, frontier, schedule=schedule))

    # 4. Lower rung (3.0) with true immediate next rung (3.5) fails closed because selected reaches/exceeds 3.5 bytes.
    (tmp_path / "undersized_lower_rung").mkdir()
    undersized = _pqx(receipt, **{
        "control.uniform_format": "URTQ1_KA3_M0000",
        "control.assignment": r3_assignment,
        "control.assignment_sha256": _sha(_canonical(r3_assignment)),
        "control.payload_bytes": r3_bytes,
        "control.next_rung_format": "URTQ1_KA3_MAAAA",
        "control.next_rung_payload_bytes": PQX_CONTROL_BYTES,
    })
    with pytest.raises(ValueError, match="undersized"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "undersized_lower_rung", proposal, undersized, frontier, schedule=schedule))

    # 5. Non-uniform control assignment (even with a consistent assignment_sha256) is rejected.
    (tmp_path / "non_uniform").mkdir()
    mixed_control = {
        "model.layers.0.mlp.down_proj": "URTQ1_KA3_MAAAA",
        "model.layers.1.mlp.down_proj": "URTQ1_KA3_M0000",
    }
    non_uniform = _pqx(receipt, **{
        "control.assignment": mixed_control,
        "control.assignment_sha256": _sha(_canonical(mixed_control)),
    })
    with pytest.raises(ValueError, match="not uniform"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "non_uniform", proposal, non_uniform, frontier, schedule=schedule))

    # 6. Subset/mismatched control roster (e.g. single layer) fails closed against unit_shapes & proposal roster.
    (tmp_path / "subset_roster").mkdir()
    subset = {"model.layers.0.mlp.down_proj": "URTQ1_KA3_MAAAA"}
    subset_receipt = _pqx(receipt, **{
        "control.assignment": subset,
        "control.assignment_sha256": _sha(_canonical(subset)),
    })
    with pytest.raises(ValueError, match="roster differs"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "subset_roster", proposal, subset_receipt, frontier, schedule=schedule))

    # 7. Mismatched control assignment_sha256 fails closed.
    (tmp_path / "bad_digest").mkdir()
    bad_digest = _pqx(receipt, **{"control.assignment_sha256": "b" * 64})
    with pytest.raises(ValueError, match="does not match pqx.control.assignment"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "bad_digest", proposal, bad_digest, frontier, schedule=schedule))

    # 8. Slack > 0.1% without served upper_control fails closed.
    (tmp_path / "missing_upper").mkdir()
    no_upper = _pqx_block_for(receipt, include_upper=False)
    with pytest.raises(ValueError, match="slack exceeds 0.1%"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "missing_upper", proposal, no_upper, frontier, schedule=schedule))


def test_pqx_control_authenticates_against_pinned_schedule(tmp_path):
    """R3 P1 #1: receipt cannot omit offered formats (e.g. K3.5), alter fixed bytes, or alter unit shapes."""
    from prismaquant.pqx_schedule import pqx_assignment_payload_bytes

    # Schedule offers K3, K3.5, K4; selected is K3 + K4 (15,368 B == uniform K3.5).
    base_dir = tmp_path / "k3_k4_with_k35_menu"
    base_dir.mkdir()
    k3_k4 = {
        "model.layers.0.mlp.down_proj": "URTQ1_KA3_M0000",
        "model.layers.1.mlp.down_proj": "URTQ1_KA4_M0000",
    }
    prop, rcpt, frnt, sched, info, sel_bytes = _custom_pqx_fixture(
        base_dir, k3_k4, PQX_UNIT_SHAPES, allowed_formats=PQX_ALLOWED_FORMATS,
    )
    k3_bytes = pqx_assignment_payload_bytes({k: "URTQ1_KA3_M0000" for k in PQX}, info)
    assert sel_bytes == PQX_CONTROL_BYTES == 15368

    # 1. Missing pinned schedule fails closed.
    (tmp_path / "no_sched").mkdir()
    valid_rcpt = _pqx_block_for(
        rcpt, selected_bytes=sel_bytes, control_format="URTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
    )
    with pytest.raises(ValueError, match="requires a pinned schedule"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / "no_sched", prop, valid_rcpt, frnt))

    # 2. Tampered receipt omitting URTQ1_KA3_MAAAA (K3.5) to sneak in undersized K3 control fails closed!
    (tmp_path / "omit_k35").mkdir()
    tampered_omit_k35 = _pqx_block_for(
        rcpt, allowed_formats=["URTQ1_KA3_M0000", "URTQ1_KA4_M0000"], selected_bytes=sel_bytes,
        control_format="URTQ1_KA3_M0000", control_bytes=k3_bytes,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=True,
    )
    with pytest.raises(ValueError, match="pqx.allowed_formats differs from the pinned schedule menu"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "omit_k35", prop, tampered_omit_k35, frnt, schedule=sched))

    # 3. Swapping an alternate schedule that omits K3.5 fails closed on proposal/frontier schedule_sha256 pin.
    (tmp_path / "swapped_sched").mkdir()
    stripped_doc, _ = _build_pqx_schedule(PQX_UNIT_SHAPES, ["URTQ1_KA3_M0000", "URTQ1_KA4_M0000"], allow_half_bits=False)
    stripped_sched = tmp_path / "swapped_sched" / "stripped_schedule.json"
    stripped_sched.write_bytes(_canonical(stripped_doc))
    with pytest.raises(ValueError, match="proposal schedule_sha256 differs"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "swapped_sched", prop, tampered_omit_k35, frnt, schedule=stripped_sched))

    # 4. Tampered fixed_payload_bytes vs pinned schedule fixed_wire fails closed.
    fixed_dir = tmp_path / "fixed_bytes"
    fixed_dir.mkdir()
    f_prop, f_rcpt, f_frnt, f_sched, f_info, f_sel = _custom_pqx_fixture(
        fixed_dir, PQX, PQX_UNIT_SHAPES, fixed_payload_bytes=4096,
    )
    f_ctrl = pqx_assignment_payload_bytes({k: "URTQ1_KA3_MAAAA" for k in PQX}, f_info)
    f_next = pqx_assignment_payload_bytes({k: "URTQ1_KA4_M0000" for k in PQX}, f_info)
    bad_fixed = _pqx_block_for(
        f_rcpt, selected_bytes=f_sel, control_format="URTQ1_KA3_MAAAA", control_bytes=f_ctrl,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=f_next, fixed_payload_bytes=0, include_upper=True,
    )
    with pytest.raises(ValueError, match="pqx.fixed_payload_bytes .* differs from the pinned schedule"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(fixed_dir, f_prop, bad_fixed, f_frnt, schedule=f_sched))

    # 5. Tampered unit_shapes vs pinned schedule fails closed.
    (tmp_path / "bad_shapes").mkdir()
    tampered_shapes = {
        "model.layers.0.mlp.down_proj": [64, 128, False],
        "model.layers.1.mlp.down_proj": [128, 128, False],
    }
    bad_shapes = _pqx_block_for(
        rcpt, unit_shapes=tampered_shapes, selected_bytes=sel_bytes,
        control_format="URTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
    )
    with pytest.raises(ValueError, match="pqx.unit_shapes\\[.*\\] differs from the pinned schedule"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "bad_shapes", prop, bad_shapes, frnt, schedule=sched))

    # 6. Bare [K, N, True] without explicit bias_dtype fails closed.
    (tmp_path / "bare_bias").mkdir()
    bare_bias = _pqx_block_for(
        rcpt, unit_shapes={"model.layers.0.mlp.down_proj": [128, 128, True],
                           "model.layers.1.mlp.down_proj": [128, 128, False]},
        selected_bytes=sel_bytes, control_format="URTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
    )
    with pytest.raises(ValueError, match="with has_bias=True requires bias_dtype"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "bare_bias", prop, bare_bias, frnt, schedule=sched))

    # 7. CLI --schedule / --schedule-sha256 admits valid PQX receipt and replay rejects tampered schedule_json.
    cli_dir = tmp_path / "cli_ok"
    cli_dir.mkdir()
    cli_args = _write_inputs(cli_dir, prop, valid_rcpt, frnt, schedule=sched)
    assert promotion.main([
        "--proposal-config", str(cli_args["proposal_config"]),
        "--proposal-config-sha256", cli_args["proposal_config_sha256"],
        "--served-validation-receipt", str(cli_args["served_validation_receipt"]),
        "--served-validation-receipt-sha256", cli_args["served_validation_receipt_sha256"],
        "--frontier", str(cli_args["frontier"]),
        "--frontier-sha256", cli_args["frontier_sha256"],
        "--schedule", str(cli_args["schedule"]),
        "--schedule-sha256", cli_args["schedule_sha256"],
        "--expected-teacher-sha256", cli_args["expected_teacher_sha256"],
        "--expected-exported-wire-sha256", cli_args["expected_exported_wire_sha256"],
        "--output", str(cli_args["output"]),
    ]) == 0
    admitted = json.loads(cli_args["output"].read_bytes())
    assert promotion.validated_pact_v2_receipt(admitted) is not None
    admitted[META][INPUTS]["schedule_json"] = stripped_sched.read_text()
    with pytest.raises(ValueError, match="proposal schedule_sha256 differs"):
        promotion.validated_pact_v2_receipt(admitted)


def test_pqx_control_derives_exact_bytes_across_menus_and_slack_regimes(tmp_path):
    from prismaquant.pqx_schedule import PQX_COMPAT_STRICT, pqx_assignment_payload_bytes

    # A. Uniform 4-bit selected arm paired with a 3.5-bit control fails closed on derived bytes.
    uniform4_dir = tmp_path / "uniform4"
    uniform4_dir.mkdir()
    uniform4 = {layer: "URTQ1_KA4_M0000" for layer in PQX}
    prop, rcpt, frnt, sched, _, u4_bytes = _custom_pqx_fixture(uniform4_dir, uniform4, PQX_UNIT_SHAPES)
    bad_u4 = _pqx_block_for(rcpt, selected_bytes=u4_bytes, include_upper=False)
    with pytest.raises(ValueError, match="undersized"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(uniform4_dir, prop, bad_u4, frnt, schedule=sched))

    # B. EXL3 K2 -> K3 skipping K2.5 when EXL3_K2P5 is in the pinned schedule fails closed.
    exl3_dir = tmp_path / "exl3_skip"
    exl3_dir.mkdir()
    exl3_sel = {
        "model.layers.0.mlp.down_proj": "EXL3_K2",
        "model.layers.1.mlp.down_proj": "EXL3_K3",
    }
    exl3_menu = ["EXL3_K2", "EXL3_K2P5", "EXL3_K3"]
    prop, rcpt, frnt, sched, info, exl3_bytes = _custom_pqx_fixture(
        exl3_dir, exl3_sel, PQX_UNIT_SHAPES, allowed_formats=exl3_menu,
        compat_profile=PQX_COMPAT_STRICT, must_understand=(),
    )
    exl3_k2_bytes = pqx_assignment_payload_bytes({k: "EXL3_K2" for k in PQX}, info)
    exl3_k3_bytes = pqx_assignment_payload_bytes({k: "EXL3_K3" for k in PQX}, info)
    skip_exl3 = _pqx_block_for(
        rcpt, allowed_formats=exl3_menu, selected_bytes=exl3_bytes,
        control_format="EXL3_K2", control_bytes=exl3_k2_bytes,
        next_rung_format="EXL3_K3", next_rung_bytes=exl3_k3_bytes,
        route_census={"exl3": dict(native=2, fallback=0, plain=0)},
    )
    with pytest.raises(ValueError, match="immediate next eligible uniform rung in \\['EXL3_K2P5'\\]"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(exl3_dir, prop, skip_exl3, frnt, schedule=sched))

    # C. URTQ1 integer-only schedule (half-bits disabled on units & menu) admits K3 -> K4 with upper_control.
    int_dir = tmp_path / "int_only"
    int_dir.mkdir()
    int_sel = {
        "model.layers.0.mlp.down_proj": "URTQ1_KA3_M0000",
        "model.layers.1.mlp.down_proj": "URTQ1_KA4_M0000",
    }
    int_menu = ["URTQ1_KA3_M0000", "URTQ1_KA4_M0000"]
    prop, rcpt, frnt, sched, info, int_bytes = _custom_pqx_fixture(
        int_dir, int_sel, PQX_UNIT_SHAPES, allowed_formats=int_menu, allow_half_bits=False,
    )
    k3_bytes = pqx_assignment_payload_bytes({k: "URTQ1_KA3_M0000" for k in PQX}, info)
    int_rcpt = _pqx_block_for(
        rcpt, allowed_formats=int_menu, selected_bytes=int_bytes,
        control_format="URTQ1_KA3_M0000", control_bytes=k3_bytes,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=True,
    )
    promotion.admit_served_pact_v2_proposal(**_write_inputs(int_dir, prop, int_rcpt, frnt, schedule=sched))
    assert (int_dir / "validated.json").exists()

    # D. Slack <= 0.1% admits without upper_control and records within_0p1pct=True.
    tight_dir = tmp_path / "tight_slack"
    tight_dir.mkdir()
    tight_shapes = {
        "model.layers.0.mlp.down_proj": [2048, 2048, False],
        "model.layers.1.mlp.down_proj": [16, 16, False],
    }
    prop, rcpt, frnt, sched, info, tight_bytes = _custom_pqx_fixture(tight_dir, PQX, tight_shapes)
    tight_ctrl = pqx_assignment_payload_bytes({k: "URTQ1_KA3_MAAAA" for k in tight_shapes}, info)
    tight_next = pqx_assignment_payload_bytes({k: "URTQ1_KA4_M0000" for k in tight_shapes}, info)
    assert (tight_bytes - tight_ctrl) * 1000 <= tight_bytes
    tight_rcpt = _pqx_block_for(
        rcpt, unit_shapes=tight_shapes, selected_bytes=tight_bytes,
        control_format="URTQ1_KA3_MAAAA", control_bytes=tight_ctrl,
        next_rung_format="URTQ1_KA4_M0000", next_rung_bytes=tight_next, include_upper=False,
    )
    out = promotion.admit_served_pact_v2_proposal(**_write_inputs(tight_dir, prop, tight_rcpt, frnt, schedule=sched))
    parsed = promotion.validated_pact_v2_receipt(json.loads(out.read_bytes()))
    assert parsed is not None and parsed.pqx["control_slack"]["within_0p1pct"] is True
    assert parsed.pqx["control_slack"]["upper_neighbor_served"] is False
    assert parsed.pqx["control_slack"]["slack_bytes"] == tight_bytes - tight_ctrl


def test_pqx_control_excludes_a_rate_that_collapses_on_any_unit(tmp_path):
    """A rate with one flagged cell is no uniform rung: the clean lower rate is the control, and a collapsed arm is refused."""
    from prismaquant.pqx_schedule import pqx_assignment_payload_bytes, pqx_schedule_info

    first, second = PQX
    k3, k35, k4 = PQX_ALLOWED_FORMATS
    escapes = {first: {k35: dict(rel_frob=.6, max_row_rel_frob=3., reasons=["rel_frob"])}}
    prop, rcpt, frnt, sched, info, selected = _custom_pqx_fixture(tmp_path, {first: k3, second: k4}, PQX_UNIT_SHAPES, escapes=escapes)
    assert info.offered_formats == {k3, k35, k4} and info.escaped_formats == {k35}
    price = {fmt: pqx_assignment_payload_bytes(dict.fromkeys(PQX, fmt), info) for fmt in (k3, k35, k4)}
    assert price[k3] < price[k35] == selected < price[k4]  # Without the exclusion only the collapsed arm would be admitted.

    def admit(name, control, upper):
        (tmp_path / name).mkdir()
        receipt = _pqx_block_for(rcpt, selected_bytes=selected, control_format=control, control_bytes=price[control],
                                 next_rung_format=upper, next_rung_bytes=price[upper])
        return promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / name, prop, receipt, frnt, schedule=sched))

    out = promotion.validated_pact_v2_receipt(json.loads(admit("clean", k3, k4).read_bytes()))
    assert out.pqx["control"]["uniform_format"] == k3 and out.pqx["control_slack"]["upper_neighbor_served"] is True
    with pytest.raises(ValueError, match="pqx.control at 'URTQ1_KA3_MAAAA' contains a cell in row_collapse_escapes"):
        admit("collapsed_control", k35, k4)
    with pytest.raises(ValueError, match="pqx.upper_control at 'URTQ1_KA3_MAAAA' contains a cell in row_collapse_escapes"):
        admit("collapsed_upper", k3, k35)
    offered = json.loads(sched.read_bytes()) | {"row_collapse_escapes": {second: escapes[first]}}
    with pytest.raises(ValueError, match="the unit still offers"):
        pqx_schedule_info(offered)


def test_frontier_selection_never_defaults_a_pact_scope():
    with pytest.raises(ValueError, match="receipt-bound payload bpp scope"):
        selector._measured_bpp_accounting({"quantizable_params": 10}, pact=True)
    assert selector._measured_bpp_accounting({"bpp_scope": promotion.PQX_PAYLOAD_BPP_SCOPE}, pact=True)[0] == (
        promotion.PQX_PAYLOAD_BPP_SCOPE)
