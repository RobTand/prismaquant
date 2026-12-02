"""Test two layers and two ranks with small JSON files. No model or device is needed."""
import hashlib
import json
import subprocess
import sys

import pytest

from prismaquant import pact_v2_promotion as promotion
from prismaquant import select_validated_frontier as selector

META = "__prismaquant__"
BLOCK = "pact_v2_served_validation"
INPUTS = "pact_v2_served_validation_inputs"
SCHEMA = "prismaquant.pact_v2_served_validation.v1"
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
                 wire_bytes=149, resident_by_rank=[120, 80])
    point["point_id"] = _sha(_canonical(point))
    frontier = tmp_path / "frontier.json"
    frontier.write_bytes(_canonical(dict(schema="prismaquant.pact_frontier.v2", status="complete", scope_digest="1" * 64,
                                         caps={"resident": [128, 90]}, points=[point])))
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


def _write_inputs(tmp_path, proposal, receipt):
    proposal_path = tmp_path / "proposal.json"
    receipt_path = tmp_path / "receipt.json"
    raw_proposal = (json.dumps(proposal, indent=2) + "\n").encode()
    proposal_path.write_bytes(raw_proposal)
    receipt = {"proposal_config_sha256": _sha(raw_proposal)} | receipt
    raw_receipt = (json.dumps(receipt) + "\n").encode()
    receipt_path.write_bytes(raw_receipt)
    return dict(proposal_config=proposal_path, proposal_config_sha256=_sha(raw_proposal),
                served_validation_receipt=receipt_path, served_validation_receipt_sha256=_sha(raw_receipt),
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
    args = _write_inputs(tmp_path, proposal, receipt)
    output = promotion.admit_served_pact_v2_proposal(**args, frontier=frontier, expected_teacher_sha256="5" * 64,
                                                     expected_runtime_contract_sha256="4" * 64)
    admitted = json.loads(output.read_bytes())
    meta = admitted.pop(META)
    assert admitted == ASSIGNMENT
    assert (meta["selection_status"], meta["research_only"], meta["certifies_placement"], meta["certifies_p95"]) == (
        "validated", False, True, False)
    assert meta["proposal_provenance"] == original_meta.get("proposal_provenance", original_meta)
    assert meta[BLOCK] == {key: receipt[key] for key in (
        "schema", "frontier_sha256", "point_id", "assignment_sha256", "scope_digest", "exported_wire_sha256",
        "runtime_contract_sha256", "teacher_logits_sha256", "payload_bpp", "full_vocab_kl_mean",
        "full_vocab_kl_stderr", "ppl", "kl_tail", "live_resident_bytes", "native_dispatches", "fallback_dispatches",
    )} | {"receipt_sha256": args["served_validation_receipt_sha256"]}
    row = promotion.build_validated_frontier_row(output, label="served")
    assert row == dict(label="served", path=str(output), **METRICS)
    measured, = selector.measured_rows([row | {"last_token_kl": 0, "bpp": 1, "kl_max": .01}])
    assert {k: measured[k] for k in METRICS} == METRICS
    rows = [row, dict(label="tail-loss", path=str(tmp_path / "tail.json"), bpp=5, kl=.028, kl_max=.60),
            dict(label="control", path=str(tmp_path / "control.json"), bpp=6.5, kl=.030, kl_stderr=.002, kl_max=.14)]
    expected = ["served", "control"]
    assert [r["label"] for r in selector.measured_frontier(rows, tail_veto="kl_max")] == expected
    selected, frontier = selector.select_frontier_point(rows, mode="saturation", tail_veto="kl_max")
    assert selected["label"] == "served"
    assert [r["label"] for r in frontier] == expected


def test_both_clis_keep_receipt_and_assignment(tmp_path, served):
    proposal, receipt, _ = served
    args = _write_inputs(tmp_path, proposal, receipt)
    argv = [value for k, v in args.items() for value in ("--" + k.replace("_", "-"), str(v))]
    subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_promotion", *argv], check=True)
    row = promotion.build_validated_frontier_row(args["output"], label="uniform")
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"results": [row]}))
    config, assignment, summary = (tmp_path / name for name in ("chosen.json", "assignment.json", "summary.json"))
    assert selector.main(["--validation-json", str(validation), "--mode", "saturation", "--output-layer-config",
                          str(config), "--output-assignment", str(assignment), "--output-summary", str(summary)]) == 0
    assert json.loads(assignment.read_bytes())["assignment"] == ASSIGNMENT
    assert json.loads(summary.read_bytes())["tail_veto"]["inert_reason"] is None
    assert promotion.build_validated_frontier_row(config, label="uniform") == row | {"path": str(config)}
    assert json.loads(config.read_bytes())[META]["uniform_control"]["status"] == "not_applicable"
    config.write_bytes(_canonical(ASSIGNMENT))
    with pytest.raises(ValueError, match="requires admitted PACT v2 standing"):
        promotion.build_validated_frontier_row(config, label="uniform")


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
    ({"live_resident_bytes": [120, 80, 0]}, "different rank count"),
    ({"live_resident_bytes": [True, 80]}, "live_resident_bytes"),
    ({"live_resident_bytes": [120, 91]}, "rank 1 exceeds resident_cap_bytes"),
    ({"live_resident_bytes": [120, 81]}, "rank 1 resident byte delta"),
])
def test_invalid_receipt_leaves_no_output(tmp_path, served, change, error):
    proposal, receipt, _ = served
    args = _write_inputs(tmp_path, proposal, receipt | change)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("key", ["ppl", "kl_tail"])
def test_missing_quality_evidence_refuses(tmp_path, served, key):
    proposal, receipt, _ = served
    receipt.pop(key)
    args = _write_inputs(tmp_path, proposal, receipt)
    with pytest.raises(ValueError, match=f"missing=.*{key}"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("substitution,error", [(b'"ppl":1e400', "ppl must be finite"),
                                                   (b'"ppl":7.5,"ppl":7.5', "duplicate JSON key 'ppl'")])
def test_strict_json_refuses_overflow_and_duplicate_keys(tmp_path, served, substitution, error):
    proposal, receipt, _ = served
    args = _write_inputs(tmp_path, proposal, receipt)
    path = args["served_validation_receipt"]
    changed = path.read_bytes().replace(b'"ppl": 7.5', substitution)
    path.write_bytes(changed)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**(args | {"served_validation_receipt_sha256": _sha(changed)}))
    assert not args["output"].exists()


def test_pins_and_frontier_solver_totals(tmp_path, served):
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | dict(solver_resident_by_rank=[120, 82], live_resident_bytes=[120, 82]))
    for field, error in (
        ("proposal_config_sha256", "proposal config SHA-256 mismatch"),
        ("served_validation_receipt_sha256", "receipt SHA-256 mismatch"),
        ("expected_teacher_sha256", "teacher_logits_sha256 mismatch"),
        ("expected_runtime_contract_sha256", "runtime_contract_sha256 mismatch"),
    ):
        with pytest.raises(ValueError, match=error):
            promotion.admit_served_pact_v2_proposal(**(args | {field: "6" * 64}))
    with pytest.raises(ValueError, match="frontier solver_resident_by_rank mismatch"):
        promotion.admit_served_pact_v2_proposal(**args, frontier=frontier)
    assert not args["output"].exists()


def test_tolerance_never_clears_an_exceeded_or_absent_cap(tmp_path, served):
    proposal, receipt, _ = served
    for resident, cap, error in (([120, 91], [128, 90], "exceeds resident_cap_bytes"),
                                 ([120, 81], None, "requires a resident cap")):
        args = _write_inputs(tmp_path, proposal, receipt | dict(live_resident_bytes=resident, resident_cap_bytes=cap))
        with pytest.raises(ValueError, match=error):
            promotion.admit_served_pact_v2_proposal(**args, max_resident_delta_bytes=20)
        assert not args["output"].exists()
    args = _write_inputs(tmp_path, proposal, receipt | dict(live_resident_bytes=[120, 90]))
    output = promotion.admit_served_pact_v2_proposal(**args, max_resident_delta_bytes=10)
    assert json.loads(output.read_bytes())[META][BLOCK]["live_resident_bytes"] == [120, 90]


@pytest.mark.parametrize("change", ["assignment", "rehashed_assignment", BLOCK, INPUTS, "proposal_provenance",
                                    "standing", "source_standing"])
def test_selector_refuses_tampered_or_stripped_standing(tmp_path, served, change):
    proposal, receipt, _ = served
    output = promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path, proposal, receipt))
    row = promotion.build_validated_frontier_row(output, label="served")
    admitted = json.loads(output.read_bytes())
    meta = admitted[META]
    if change in ("assignment", "rehashed_assignment"):
        admitted[next(iter(ASSIGNMENT))] = "BF16"
        if change == "rehashed_assignment":
            meta[BLOCK]["assignment_sha256"] = _sha(_canonical({k: v for k, v in admitted.items() if k != META}))
    elif change == "standing":
        meta["certifies_placement"] = False
    elif change == "source_standing":
        meta["source_standing"] = [{"research_only": True}]
    else:
        del meta[change]
    output.write_bytes(_canonical(admitted))
    with pytest.raises(ValueError) as error:
        selector.select_frontier_point([row])
    assert str(error.value) == REFUSAL
    if change != "source_standing":
        with pytest.raises(ValueError):
            promotion.build_validated_frontier_row(output, label="served")


def test_raw_proposal_and_overwrite_refuse(tmp_path, served):
    proposal, receipt, _ = served
    args = _write_inputs(tmp_path, proposal, receipt | {"resident_cap_bytes": None})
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
