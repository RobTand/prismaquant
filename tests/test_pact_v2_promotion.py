"""Test two layers and two ranks with small CPU fixtures."""
import hashlib
import json
import subprocess
import sys

import pytest

from prismaquant import pact_v2_promotion as promotion
from prismaquant import select_validated_frontier as selector
from prismaquant import tessera_export_lane as exporter
from prismaquant import validate_assignments_kl as validator
from prismaquant.layer_config import prefill_frontier_replay_claim

META = "__prismaquant__"
BLOCK = "pact_v2_served_validation"
INPUTS = "pact_v2_served_validation_inputs"
SCHEMA = "prismaquant.pact_v2_served_validation.v1"
PIN = "served_validation_receipt_sha256"
REFUSAL = "proposal-only PACT frontiers require served validation before selection"
ASSIGNMENT = {f"model.layers.{i}.mlp.down_proj": "TESSERA_E4M3_K1_R1024" for i in (0, 1)}
METRICS = dict(bpp=4.25, kl=.031, kl_stderr=.002, ppl=7.5, kl_p95=.08, kl_p99=.12, kl_max=.16)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def served(tmp_path):
    point = dict(assignment=ASSIGNMENT, assignment_sha256=_sha(_canonical(ASSIGNMENT)),
                 wire_bytes=149, resident_by_rank=[120, 80], placement_by_rank=[138, 94])
    point["point_id"] = _sha(_canonical(point))
    frontier = tmp_path / "frontier.json"
    frontier.write_bytes(_canonical(dict(schema="prismaquant.pact_frontier.v2", status="complete", scope_digest="1" * 64,
                                         caps={"resident": [128, 90], "placement": [144, 100]}, points=[point])))
    stamp = dict(frontier_sha256=_sha(frontier.read_bytes()), point_id=point["point_id"],
                 assignment_sha256=point["assignment_sha256"], scope_digest="1" * 64)
    proposal = ASSIGNMENT | {META: dict(
        selection_status="proposal", research_only=True, certifies_placement=False, certifies_p95=False,
        prefill_frontier_replay=stamp | dict(schema="prismaquant.prefill_frontier.replay.v1", selection_status="proposal",
                                           time_claim="operator_sum_proposal", schedule_sha256="2" * 64),
    )}
    receipt = stamp | dict(
        schema=SCHEMA, exported_wire_sha256="3" * 64, runtime_contract_sha256="4" * 64,
        serve_mode="resident", tessera_e4m3_decode_once="unset", teacher_logits_sha256="5" * 64,
        eval_window_count=8, payload_bpp=4.25, full_vocab_kl_mean=.031, full_vocab_kl_stderr=.002, ppl=7.5,
        kl_tail=dict(kl_p95=.08, kl_p99=.12, kl_max=.16), live_resident_bytes=[120, 80],
        solver_resident_by_rank=[120, 80], resident_cap_bytes=[128, 90], native_dispatches=14,
        fallback_dispatches=0, verdict="pass",
    )
    return proposal, receipt, frontier


def _write_inputs(tmp_path, proposal, receipt, frontier):
    proposal_path = tmp_path / "proposal.json"
    receipt_path = tmp_path / "receipt.json"
    raw_proposal = (json.dumps(proposal, indent=2) + "\n").encode()
    proposal_path.write_bytes(raw_proposal)
    receipt = {"proposal_config_sha256": _sha(raw_proposal)} | receipt
    raw_receipt = (json.dumps(receipt) + "\n").encode()
    receipt_path.write_bytes(raw_receipt)
    return dict(proposal_config=proposal_path, proposal_config_sha256=_sha(raw_proposal),
                served_validation_receipt=receipt_path, served_validation_receipt_sha256=_sha(raw_receipt),
                frontier=frontier, frontier_sha256=_sha(frontier.read_bytes()), expected_teacher_sha256="5" * 64,
                expected_runtime_contract_sha256="4" * 64, expected_exported_wire_sha256="3" * 64,
                output=tmp_path / "validated.json")


@pytest.mark.parametrize("replayed", [True, False])
def test_served_metrics_reach_saturation_and_r9(tmp_path, served, replayed):
    proposal, receipt, frontier = served
    original_meta = proposal[META]
    if not replayed:
        stamp = original_meta.pop("prefill_frontier_replay")
        stamp.pop("frontier_sha256")
        original_meta.update(stamp | {"schema": "prismaquant.pact_v2_assignment.v1",
                                     "proposal_provenance": {"campaign": "two-rank control"}})
    args = _write_inputs(tmp_path, proposal, receipt, frontier)
    output = promotion.admit_served_pact_v2_proposal(**args)
    admitted = json.loads(output.read_bytes())
    meta = admitted.pop(META)
    assert admitted == ASSIGNMENT
    assert (meta["selection_status"], meta["research_only"], meta["certifies_placement"], meta["certifies_p95"]) == (
        "validated", False, False, False)
    assert meta["proposal_provenance"] == original_meta
    assert set(meta) == {BLOCK, INPUTS, "selection_status", "research_only", "certifies_placement", "certifies_p95",
                         "proposal_provenance"}
    assert meta[BLOCK] == {key: receipt[key] for key in (
        "schema", "frontier_sha256", "point_id", "assignment_sha256", "scope_digest", "exported_wire_sha256",
        "runtime_contract_sha256", "teacher_logits_sha256", "payload_bpp", "full_vocab_kl_mean",
        "full_vocab_kl_stderr", "ppl", "kl_tail", "live_resident_bytes", "native_dispatches", "fallback_dispatches",
    )} | {"receipt_sha256": args["served_validation_receipt_sha256"]}
    row = promotion.build_validated_frontier_row(output, label="served")
    assert row == dict(label="served", path=str(output), assignment_sha256=receipt["assignment_sha256"],
                       **{PIN: _sha(args["served_validation_receipt"].read_bytes())}, **METRICS)
    measured, = selector.measured_rows([row | {"last_token_kl": 0, "bpp": 1, "kl_max": .01}])
    assert {k: measured[k] for k in METRICS} == METRICS
    rows = [row, dict(label="tail-loss", path=str(tmp_path / "tail.json"), bpp=5, kl=.028, kl_max=.60),
            dict(label="control", path=str(tmp_path / "control.json"), bpp=6.5, kl=.030, kl_stderr=.002, kl_max=.14)]
    expected = ["served", "control"]
    assert [r["label"] for r in selector.measured_frontier(rows, tail_veto="kl_max")] == expected
    selected, frontier = selector.select_frontier_point(rows, mode="saturation", tail_veto="kl_max")
    assert selected["label"] == "served"
    assert [r["label"] for r in frontier] == expected


def _selection_args(tmp_path, *rows):
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"results": rows}))
    return ["--validation-json", str(validation), "--mode", "saturation", "--output-layer-config",
            str(tmp_path / "chosen.json"), "--output-assignment", str(tmp_path / "assignment.json"),
            "--output-summary", str(tmp_path / "summary.json")]


def test_both_clis_keep_receipt_and_export_standing(tmp_path, served):
    args = _write_inputs(tmp_path, *served)
    argv = [value for k, v in args.items() for value in ("--" + k.replace("_", "-"), str(v))]
    subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_promotion", *argv], check=True)
    row = promotion.build_validated_frontier_row(args["output"], label="uniform")
    config, assignment, summary = (tmp_path / name for name in ("chosen.json", "assignment.json", "summary.json"))
    selection = _selection_args(tmp_path, row)
    original = _canonical(ASSIGNMENT | {META: {"serve_constraints": {"owner": "destination"}}})
    config.write_bytes(original)
    with pytest.raises(ValueError, match="preserve destination metadata"):
        selector.main(selection)
    assert config.read_bytes() == original and not assignment.exists()
    config.unlink()
    assert selector.main(selection) == 0
    assert json.loads(assignment.read_bytes())["assignment"] == ASSIGNMENT
    report = json.loads(summary.read_bytes())
    assert report["tail_veto"]["inert_reason"] is None
    assert report["uniform_control"]["status"] == "not_applicable"
    assert promotion.build_validated_frontier_row(config, label="uniform") == row | {"path": str(config)}
    meta = json.loads(config.read_bytes())[META]
    assert meta["proposal_provenance"]["prefill_frontier_replay"] == served[0][META]["prefill_frontier_replay"]
    assert prefill_frontier_replay_claim(meta) == {}
    (tmp_path / "config.json").write_text('{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}')
    with pytest.raises(exporter.TesseraExportLaneError, match="explicit Tessera serving target"):
        exporter.preflight(tmp_path, assignment_path=config)


@pytest.mark.parametrize("change,error", [
    ({"extra": 1}, "extra"), ({"schema": "unknown"}, "schema"), ({"verdict": "fail"}, "verdict"),
    ({"point_id": "6" * 64}, "point_id mismatch"), ({"scope_digest": "6" * 64}, "scope_digest mismatch"),
    ({"frontier_sha256": "6" * 64}, "frontier_sha256 mismatch"),
    ({"assignment_sha256": "6" * 64}, "assignment_sha256 mismatch"),
    ({"proposal_config_sha256": "6" * 64}, "proposal_config_sha256 mismatch"),
    ({"exported_wire_sha256": "G" * 64}, "exported_wire_sha256"), ({"serve_mode": "auto"}, "serve_mode"),
    ({"tessera_e4m3_decode_once": True}, "tessera_e4m3_decode_once"),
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
    ({"live_resident_bytes": [120, 91]}, "rank 1 exceeds resident_cap_bytes"),
    ({"live_resident_bytes": [120, 81]}, "rank 1 resident byte delta"),
])
def test_invalid_receipt_leaves_no_output(tmp_path, served, change, error):
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | change, frontier)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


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
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, *served)
    for field, error in (
        ("proposal_config_sha256", "proposal config SHA-256 mismatch"),
        ("served_validation_receipt_sha256", "receipt SHA-256 mismatch"),
        ("frontier_sha256", "frontier SHA-256 mismatch"),
        ("expected_teacher_sha256", "teacher_logits_sha256 mismatch"),
        ("expected_runtime_contract_sha256", "runtime_contract_sha256 mismatch"),
        ("expected_exported_wire_sha256", "exported_wire_sha256 mismatch"),
    ):
        with pytest.raises(ValueError, match=error):
            promotion.admit_served_pact_v2_proposal(**(args | {field: "6" * 64}))
    for edited, field in ((dict(solver_resident_by_rank=[120, 82], live_resident_bytes=[120, 82]), "solver_resident_by_rank"),
                          (dict(resident_cap_bytes=None), "resident_cap_bytes")):
        args = _write_inputs(tmp_path, proposal, receipt | edited, frontier)
        with pytest.raises(ValueError, match=f"frontier {field} mismatch"):
            promotion.admit_served_pact_v2_proposal(**args)
        assert not args["output"].exists()


@pytest.mark.parametrize("field,error", [
    ("scope_digest", "frontier schema, status, or scope differs"),
    ("point_id", "frontier must contain exactly one matching point_id"),
    ("assignment_sha256", "frontier point identity differs"),
])
def test_frontier_checks_claims_shared_by_proposal_and_receipt(tmp_path, served, field, error):
    proposal, receipt, _ = served
    digest = "6" * 64
    if field == "assignment_sha256":
        proposal[next(iter(ASSIGNMENT))] = "BF16"
        digest = _sha(_canonical({k: v for k, v in proposal.items() if k != META}))
    proposal[META]["prefill_frontier_replay"][field] = receipt[field] = digest
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def test_cli_requires_independent_pins(tmp_path, served, capsys):
    args = _write_inputs(tmp_path, *served)
    for field in ("frontier", "frontier_sha256", "expected_teacher_sha256", "expected_runtime_contract_sha256",
                  "expected_exported_wire_sha256"):
        argv = [v for k, val in args.items() if k != field for v in ("--" + k.replace("_", "-"), str(val))]
        with pytest.raises(SystemExit) as error:
            promotion.main(argv)
        flag = "--" + field.replace("_", "-")
        assert error.value.code == 2 and f"the following arguments are required: {flag}" in capsys.readouterr().err
        assert not args["output"].exists()


def test_tolerance_never_clears_an_exceeded_or_absent_cap(tmp_path, served):
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | dict(live_resident_bytes=[120, 91]), frontier)
    with pytest.raises(ValueError, match="exceeds resident_cap_bytes"):
        promotion.admit_served_pact_v2_proposal(**args, max_resident_delta_bytes=20)
    assert not args["output"].exists()
    args = _write_inputs(tmp_path, proposal, receipt | dict(live_resident_bytes=[120, 90]), frontier)
    output = promotion.admit_served_pact_v2_proposal(**args, max_resident_delta_bytes=10)
    assert json.loads(output.read_bytes())[META][BLOCK]["live_resident_bytes"] == [120, 90]
    output.unlink()
    doc = json.loads(frontier.read_bytes())
    doc["caps"]["resident"] = None
    frontier.write_bytes(_canonical(doc))
    proposal[META]["prefill_frontier_replay"]["frontier_sha256"] = _sha(frontier.read_bytes())
    receipt = receipt | dict(frontier_sha256=_sha(frontier.read_bytes()), resident_cap_bytes=None)
    args = _write_inputs(tmp_path, proposal, receipt | dict(live_resident_bytes=[120, 81]), frontier)
    with pytest.raises(ValueError, match="requires a resident cap"):
        promotion.admit_served_pact_v2_proposal(**args, max_resident_delta_bytes=20)
    assert not output.exists()
    assert promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, proposal, receipt, frontier)) == output


@pytest.mark.parametrize("change", ["assignment", "rehashed_assignment", BLOCK, INPUTS, "proposal_provenance",
                                    "placement", "tessera_serving_scope", "serve_constraints", "all", "absent"])
def test_selector_refuses_tampered_or_stripped_standing(tmp_path, served, change):
    output = promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, *served))
    row = promotion.build_validated_frontier_row(output, label="served")
    admitted = json.loads(output.read_bytes())
    meta = admitted[META]
    if change in ("assignment", "rehashed_assignment"):
        admitted[next(iter(ASSIGNMENT))] = "BF16"
        if change == "rehashed_assignment":
            meta[BLOCK]["assignment_sha256"] = _sha(_canonical({k: v for k, v in admitted.items() if k != META}))
    elif change == "placement":
        meta["certifies_placement"] = True
    elif change in ("tessera_serving_scope", "serve_constraints"):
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
    proposal, receipt, frontier = served
    output = promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, *served))
    row = promotion.build_validated_frontier_row(output, label="served")
    for changed, error in (({k: v for k, v in row.items() if k != PIN}, "requires a receipt and assignment"),
                           (row | {"assignment_sha256": "6" * 64}, "assignment_sha256 mismatch"),
                           (row | {"source_standing": [{"research_only": True}]}, REFUSAL)):
        with pytest.raises(ValueError, match=error):
            selector.measured_rows([changed])
    args = _write_inputs(tmp_path, proposal, receipt | {"full_vocab_kl_mean": .017}, frontier)
    replacement = promotion.admit_served_pact_v2_proposal(**(args | {"output": tmp_path / "replacement.json"}))
    replacement.replace(output)
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError, match=f"{PIN} mismatch"):
            select([row])
    new_row = promotion.build_validated_frontier_row(output, label="served")
    assert new_row[PIN] != row[PIN] and new_row["kl"] == .017
    assert selector.measured_rows([new_row])[0]["kl"] == .017


def test_kl_validator_preserves_served_source_standing(tmp_path, served):
    args = _write_inputs(tmp_path, *served)
    path = promotion.admit_served_pact_v2_proposal(**args)
    assignment, row = validator._resolved_assignment_row("validated", str(path), {}, ())
    assert assignment == ASSIGNMENT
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


def test_legacy_resolved_assignment_survives_source_replacement(tmp_path, served):
    args = _write_inputs(tmp_path, *served)
    path = args["output"]
    legacy = {"model.legacy": "BF16"}
    path.write_bytes(_canonical(legacy))
    _, row = validator._resolved_assignment_row("legacy", str(path), {}, ())
    path.unlink()
    promotion.admit_served_pact_v2_proposal(**args)
    row |= {"kl": .21, "bpp": 8}
    picked, _ = selector.select_frontier_point([row])
    assert picked["kl"] == .21 and picked["resolved_assignment_payload"]["assignment"] == legacy
    with pytest.raises(ValueError, match="payload does not match the identity"):
        selector.measured_rows([row | {"resolved_assignment_payload_sha256": "6" * 64}])
    assert selector.main(_selection_args(tmp_path, row)) == 0
    assert json.loads((tmp_path / "assignment.json").read_bytes())["assignment"] == legacy


@pytest.mark.parametrize("replay", [None, {}, {"schema": "prismaquant.prefill_frontier.replay.v1"}])
def test_bare_replay_standing_cannot_be_stripped(tmp_path, replay):
    path = tmp_path / "bare_replay.json"
    path.write_bytes(_canonical(ASSIGNMENT | {META: {"prefill_frontier_replay": replay}}))
    with pytest.raises(ValueError, match=REFUSAL):
        selector.measured_rows([{"path": str(path), **METRICS}])
    _, row = validator._resolved_assignment_row("bare replay", str(path), {}, ())
    path.unlink()
    with pytest.raises(ValueError, match=REFUSAL):
        selector.select_frontier_point([row | METRICS])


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
