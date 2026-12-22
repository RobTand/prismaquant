"""Test two layers and two ranks with small CPU fixtures."""
import hashlib
import json
import struct
import subprocess
import sys

import pytest

from frontier_receipt_fixtures import fixture_kl_receipt

from prismaquant import pact_v2_promotion as promotion
from prismaquant import select_validated_frontier as selector
from prismaquant import tessera_export_lane as exporter
from prismaquant import validate_assignments_kl as validator
from prismaquant.footprint import assignment_serialization_sha256
from prismaquant.layer_config import BODY_ASSIGNMENT_BPP_SCOPE, prefill_frontier_replay_claim
from prismaquant.tessera_serving_scope import ServingTarget

META = "__prismaquant__"
BLOCK = "pact_v2_served_validation"
INPUTS = "pact_v2_served_validation_inputs"
SCHEMA = "prismaquant.pact_v2_served_validation.v1"
PIN = "served_validation_receipt_sha256"
REFUSAL = "proposal-only PACT frontiers require served validation before selection"
ASSIGNMENT = {f"model.layers.{i}.mlp.down_proj": "TESSERA_E4M3_K1_R1024" for i in (0, 1)}
METRICS = dict(bpp=4.25, kl=.031, kl_stderr=.002, ppl=7.5, kl_p95=.08, kl_p99=.12, kl_max=.16)
TARGET = dict(platform="sm_121", runtime_image="vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14",
              execution_mode="eager", residency="resident")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def served(tmp_path, request):
    assignment = dict(ASSIGNMENT)
    if isinstance(getattr(request, "param", None), dict):
        assignment.update(request.param)
    elif getattr(request, "param", False):
        assignment[next(iter(assignment))] = "BF16"
    point = dict(assignment=assignment, assignment_sha256=_sha(_canonical(assignment)),
                 wire_bytes=149, resident_by_rank=[120, 80], placement_by_rank=[138, 94])
    point["point_id"] = _sha(_canonical(point))
    frontier = tmp_path / "frontier.json"
    frontier.write_bytes(_canonical(dict(schema="prismaquant.pact_frontier.v2", status="complete", scope_digest="1" * 64,
                                         byte_scope=promotion.PACT_V2_PAYLOAD_BPP_SCOPE,
                                         caps={"resident": [128, 90], "placement": [144, 100]}, points=[point])))
    stamp = dict(frontier_sha256=_sha(frontier.read_bytes()), point_id=point["point_id"],
                 assignment_sha256=point["assignment_sha256"], scope_digest="1" * 64)
    proposal = assignment | {META: dict(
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


def _write_inputs(tmp_path, proposal, receipt, frontier, *, schedule=None):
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
               expected_runtime_contract_sha256=receipt["runtime_contract_sha256"], expected_exported_wire_sha256="3" * 64,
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
    proposal, receipt, frontier = served
    doc = json.loads(frontier.read_bytes()) | dict(solver_backend="rust", solver_binary_sha256="a"*64,
                                                  replay_backend="rust", independent_python_verified=True)
    if fields is None:
        del doc["solver_binary_sha256"]
    else:
        doc.update(fields)
    frontier.write_bytes(_canonical(doc))
    pin = _sha(frontier.read_bytes())
    proposal[META]["prefill_frontier_replay"]["frontier_sha256"] = pin
    args = _write_inputs(tmp_path, proposal, receipt | {"frontier_sha256": pin}, frontier)
    if refusal is None:
        promotion.admit_served_pact_v2_proposal(**args)
        assert json.loads(args["output"].read_bytes())[META]["selection_status"] == "validated"
    else:
        with pytest.raises(ValueError, match=refusal):
            promotion.admit_served_pact_v2_proposal(**args)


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
    row = _frontier_row(args)
    assert row == dict(label="served", path=str(output), assignment_sha256=receipt["assignment_sha256"],
                       **{PIN: _sha(args["served_validation_receipt"].read_bytes())}, **METRICS,
                       bpp_scope=promotion.PACT_V2_PAYLOAD_BPP_SCOPE)  # bound by the v1 receipt schema
    measured, = selector.measured_rows([row | {"last_token_kl": 0, "bpp": 1, "kl_max": .01}])
    assert {k: measured[k] for k in METRICS} == METRICS
    rows = [row]
    for label, bpp, kl, kl_max in (("tail-loss", 5, .028, .60), ("control", 6.5, .030, .14)):
        comparison = tmp_path / label
        comparison.mkdir()
        metrics = dict(payload_bpp=bpp, full_vocab_kl_mean=kl, kl_tail=receipt["kl_tail"] | {"kl_max": kl_max})
        inputs = _write_inputs(comparison, proposal, receipt | metrics, frontier)
        promotion.admit_served_pact_v2_proposal(**inputs)
        rows.append(_frontier_row(inputs, label=label))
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


def test_decode_and_whole_model_reporting_use_the_pinned_served_receipt(tmp_path, served):
    proposal, receipt, frontier = served
    observations = dict(decode_workload="B8", itl_p50_ms=21.0, itl_p95_ms=25.0, decode_tok_s=381.0, decode_tok_per_j=13.25,
                        total_unique_params=400, quantizable_params=290, unquantizable_unique_params=110,
                        wire_bytes=149, total_disk_bytes=280, total_resident_bytes=330,
                        whole_model_resident_by_rank=[200, 130], fixed_resident_bytes=130)
    args = _write_inputs(tmp_path, proposal, receipt | observations, frontier)
    promotion.admit_served_pact_v2_proposal(**args)
    row = _frontier_row(args)
    forged = row | dict(decode_workload="B1", itl_p50_ms=1.0, decode_tok_per_j=1000.0, total_unique_params=1)
    cli = _selection_args(tmp_path, forged) + ["--mode", "best-tok-per-j", "--max-kl-delta", "0", "--decode-workload", "B8"]
    assert selector.main(cli) == 0
    for name in ("assignment.json", "summary.json"):
        selected = json.loads((tmp_path / name).read_bytes())["selected"]
        assert observations.items() <= selected.items()
        assert selected["quantizable_bpp"] == selected["bpp"] == 4.25
        assert selected["whole_model_disk_bpp"] == 5.6
        assert selected["whole_model_resident_bpp"] == 6.6
        assert selected["decode_selection"]["decode_workload"] == "B8"

    with pytest.raises(ValueError, match=REFUSAL):
        selector.select_frontier_point([row | {"path": str(args["proposal_config"])}],
                                       mode="best-tok-per-j", max_kl_delta=0)
    payload = json.loads(args["output"].read_bytes())
    payload[META][BLOCK]["decode_tok_per_j"] = 1000
    args["output"].write_bytes(_canonical(payload))
    with pytest.raises(ValueError, match=REFUSAL) as failure:
        selector.select_frontier_point([row], mode="best-tok-per-j", max_kl_delta=0)
    assert "admitted metadata differs" in str(failure.value.__cause__)


@pytest.mark.parametrize(("observations", "error"), [
    ({"itl_p50_ms": 21}, "decode_workload"),
    ({"decode_tok_per_j": 13}, "decode_workload"),
    ({"decode_workload": "B08", "itl_p50_ms": 21}, "decode_workload"),
    ({"total_resident_bytes": 199}, "reconciled rank sum"),
    ({"total_disk_bytes": 148}, "below wire_bytes"),
    ({"total_unique_params": 399, "quantizable_params": 400}, "below quantizable_params"),
    ({"total_unique_params": 401, "quantizable_params": 300, "unquantizable_unique_params": 100},
     "plus unquantizable_unique_params"),
    ({"total_resident_bytes": 220, "whole_model_resident_by_rank": [130, 80]}, "whole-model rank sum"),
    ({"total_resident_bytes": 220, "whole_model_resident_by_rank": [110, 110]}, "reconciled rank census"),
    ({"total_resident_bytes": 220, "fixed_resident_bytes": 19}, "plus the fixed floor"),
])
def test_promotion_refuses_unscoped_metrics_and_contradictory_totals(tmp_path, served, observations, error):
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | observations, frontier)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def _preflight_fixture(tmp_path, monkeypatch, names):
    for gate in ("require_producer_tools", "require_producer_repo_is_pinned"):
        monkeypatch.setattr(exporter, gate, tuple)
    (tmp_path / "config.json").write_text('{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}')
    size = 64 * 64 * 2
    header = _canonical({name + ".weight": dict(dtype="BF16", shape=[64, 64], data_offsets=[i * size, (i + 1) * size])
                         for i, name in enumerate(names)})
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(len(names) * size))
    return _sha(exporter.packaged_contract_path().read_bytes())


@pytest.mark.parametrize("served", [False, True], ids=["uniform", "mixed"], indirect=True)
def test_both_clis_keep_receipt_and_export_standing(tmp_path, served, monkeypatch):
    assigned = {name: fmt for name, fmt in served[0].items() if name != META}
    selected = {name for name, fmt in assigned.items() if fmt != "BF16"}
    runtime_sha256 = _preflight_fixture(tmp_path, monkeypatch, assigned)
    supplied = dict(tessera_hessian={"supplied": False}, tessera_serving_scope={
        "target": TARGET, "tp_degree": 2,
        "by_unit": {name: TARGET | {"structure": "dense"} for name in selected},
    })
    served[1].update(runtime_contract_sha256=runtime_sha256, export_metadata_sha256=_sha(_canonical(supplied)))
    args = _write_inputs(tmp_path, *served) | {"expected_runtime_contract_sha256": runtime_sha256}
    for key, block in supplied.items():
        args[key] = tmp_path / f"{key}.json"
        args[key].write_bytes(_canonical(block))
    argv = [value for k, v in args.items() for value in ("--" + k.replace("_", "-"), str(v))]
    subprocess.run([sys.executable, "-m", "prismaquant.pact_v2_promotion", *argv], check=True)
    row = _frontier_row(args)
    config, assignment, summary = (tmp_path / name for name in ("chosen.json", "assignment.json", "summary.json"))
    selection = _selection_args(tmp_path, row) + ["--acknowledge-outstanding-uniform-control", "served-validation-run-1"]
    original = _canonical(assigned | {META: {"serve_constraints": {"owner": "destination"}}})
    config.write_bytes(original)
    with pytest.raises(ValueError, match="preserve destination metadata"):
        selector.main(selection)
    assert config.read_bytes() == original and not assignment.exists()
    config.unlink()
    assert selector.main(selection) == 0
    assert json.loads(assignment.read_bytes())["assignment"] == assigned
    report = json.loads(summary.read_bytes())
    assert report["tail_veto"]["inert_reason"] is None
    control = report["uniform_control"]
    if len(selected) < len(assigned):
        assert (control["status"], control["acknowledged_run"], control["acknowledged_via"]) == (
            "acknowledged", "served-validation-run-1", "flag")
    else:
        assert control["status"] == "not_applicable"
    assert _frontier_row(args, path=config) == row | {"path": str(config)}
    meta = json.loads(config.read_bytes())[META]
    assert meta["uniform_control"] == control
    assert {key: meta[key] for key in supplied} == supplied
    assert meta["proposal_provenance"]["prefill_frontier_replay"] == served[0][META]["prefill_frontier_replay"]
    assert prefill_frontier_replay_claim(meta) == {}
    preflight = exporter.preflight(tmp_path, assignment_path=config, target=ServingTarget(**TARGET))
    assert preflight["priced_inputs"]["hessian_required"] is False
    assert preflight["serving_target"] == TARGET
    assert set(preflight["selected_serving_scope"]["by_unit"]) == selected
    for route in preflight["selected_serving_scope"]["by_unit"].values():
        assert {item["cell_id"] for item in route["regime_routes"]} == {
            "tessera_e4m3_k1_dense_sm121_decode", "tessera_e4m3_k1_dense_sm121_batch"}
    from prismaquant.digests import canonical_json_sha256
    scope = supplied["tessera_serving_scope"]
    assert preflight["build"]["tessera_serving_scope_sha256"] == canonical_json_sha256(scope, where="scope")
    assert preflight["build"]["tessera_serving_target"] == scope["target"]
    meta["tessera_hessian"]["fit_tokens"] = 2048
    config.write_bytes(_canonical(assigned | {META: meta}))
    with pytest.raises(ValueError, match="export_metadata_sha256 mismatch"):
        _frontier_row(args, path=config)


@pytest.mark.parametrize("supplied,error", [
    ({"tessera_hessian": {"supplied": 0}}, "tessera_hessian.supplied must be a boolean"),
    ({"tessera_hessian": {"supplied": True}}, "tessera_hessian requires a bound fit capture"),
    ({"tessera_hessian": {"supplied": False, "unknown": 1}}, "tessera_hessian contains unknown fields"),
    ({"tessera_serving_scope": {"target": TARGET, "by_unit": {}, "tp_degree": 2}},
     "tessera_serving_scope omits a selected unit"),
    ({"tessera_serving_scope": {"target": TARGET, "by_unit": {}, "tp_degree": 4}},
     "tessera_serving_scope TP degree differs from the served rank count"),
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
    proposal, receipt, frontier = served
    scope = {"target": TARGET, "by_unit": {
        name: ServingTarget(**TARGET).context("dense").as_dict() for name in ASSIGNMENT
    }} | fields
    receipt["export_metadata_sha256"] = _sha(_canonical({"tessera_serving_scope": scope}))
    args = _write_inputs(tmp_path, proposal, receipt, frontier)
    if admitted:
        output = promotion.admit_served_pact_v2_proposal(**args, tessera_serving_scope=scope)
        assert json.loads(output.read_bytes())[META]["tessera_serving_scope"] == scope
    else:
        with pytest.raises(ValueError, match="TP degree differs from the served rank count|ep_degree"):
            promotion.admit_served_pact_v2_proposal(**args, tessera_serving_scope=scope)
        assert not args["output"].exists()


def test_export_metadata_must_be_pinned_and_explicit(tmp_path, served):
    supplied = {"tessera_hessian": {"supplied": False}}
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match="export_metadata_sha256 mismatch"):
        promotion.admit_served_pact_v2_proposal(**args, **supplied)
    served[1]["export_metadata_sha256"] = _sha(_canonical(supplied))
    args = _write_inputs(tmp_path, *served)
    with pytest.raises(ValueError, match="export_metadata_sha256 mismatch"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()
    output = promotion.admit_served_pact_v2_proposal(**args, **supplied)
    assert json.loads(output.read_bytes())[META]["tessera_hessian"] == {"supplied": False}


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
    ({"teacher_reference_mode": "resident"}, "teacher_reference_mode"), ({"teacher_reference_mode": None}, "teacher_reference_mode"),
])
def test_invalid_receipt_leaves_no_output(tmp_path, served, change, error):
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | change, frontier)
    with pytest.raises(ValueError, match=error):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("mode", ["resident_vllm", "streamed_native"])
def test_receipt_names_the_teacher_reference_mode(tmp_path, served, mode):
    """``served_arm`` writes the streamed mode. test_pact_campaign checks the values against pact_campaign_gold."""
    proposal, receipt, frontier = served
    args = _write_inputs(tmp_path, proposal, receipt | {"teacher_reference_mode": mode}, frontier)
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
                                    "placement", "tessera_serving_scope", "tessera_hessian", "serve_constraints",
                                    "uniform_control", "all", "absent"])
def test_selector_refuses_tampered_or_stripped_standing(tmp_path, served, change):
    args = _write_inputs(tmp_path, *served)
    output = promotion.admit_served_pact_v2_proposal(**args)
    row = _frontier_row(args)
    admitted = json.loads(output.read_bytes())
    meta = admitted[META]
    if change in ("assignment", "rehashed_assignment"):
        admitted[next(iter(ASSIGNMENT))] = "BF16"
        if change == "rehashed_assignment":
            meta[BLOCK]["assignment_sha256"] = _sha(_canonical({k: v for k, v in admitted.items() if k != META}))
    elif change == "placement":
        meta["certifies_placement"] = True
    elif change in ("tessera_serving_scope", "tessera_hessian", "serve_constraints", "uniform_control"):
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
    args = _write_inputs(tmp_path, proposal, receipt | {"full_vocab_kl_mean": .017}, frontier)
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
    row |= {"kl": .21, "bpp": 8, "bpp_scope": BODY_ASSIGNMENT_BPP_SCOPE}
    picked, _ = selector.select_frontier_point([row])
    assert picked["kl"] == .21 and picked["resolved_assignment_payload"]["assignment"] == legacy
    with pytest.raises(ValueError, match="payload does not match the identity"):
        selector.measured_rows([row | {"resolved_assignment_payload_sha256": "6" * 64}])
    argv = _selection_args(tmp_path, row)
    (tmp_path / "validation.json").write_text(json.dumps(fixture_kl_receipt({"results": [row]})))
    assert selector.main(argv) == 0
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
    del row["resolved_assignment_payload"]["source_standing"]
    for select in (selector.measured_rows, selector.select_frontier_point):
        with pytest.raises(ValueError, match="payload does not match the identity"):
            select([row | METRICS])
    stripped = {k: v for k, v in row.items() if k != "resolved_assignment_payload"} | METRICS
    path.write_bytes(_canonical(ASSIGNMENT))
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


def test_two_term_activation_contract_survives_promotion_selection_and_revalidation(tmp_path):
    """T=2 @activation_contract suffixes must stay lowercase across promotion and selection."""
    from prismaquant.footprint import assignment_serialization_sha256

    t2_nvfp4 = "TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2"
    t2_fp8 = "TESSERA_E4M3_K1_R1088@e4m3_per_row_unfloored_t2"
    assignment = {
        "model.layers.0.mlp.down_proj": t2_nvfp4,
        "model.layers.1.mlp.down_proj": t2_fp8,
        "model.layers.2.mlp.down_proj": "BF16",
    }
    expected_sha = _sha(_canonical(assignment))
    assert assignment_serialization_sha256(assignment) == expected_sha
    assert assignment_serialization_sha256({
        "model.layers.0.mlp.down_proj": "  tessera_e2m1_k2_r896@e2m1_group16_ue4m3_dynamic_t2  ",
        "model.layers.1.mlp.down_proj": "tessera_e4m3_k1_r1088@e4m3_per_row_unfloored_t2",
        "model.layers.2.mlp.down_proj": " bf16 ",
    }) == expected_sha
    # Non-lane strings containing '@' keep legacy upper-cased serialization.
    assert assignment_serialization_sha256({"a": "external@profile"}) == _sha(b'{"a":"EXTERNAL@PROFILE"}')

    point = dict(
        assignment=assignment,
        assignment_sha256=expected_sha,
        wire_bytes=211,
        resident_by_rank=[160, 120],
        placement_by_rank=[180, 136],
    )
    point["point_id"] = _sha(_canonical(point))
    frontier = tmp_path / "frontier_t2.json"
    frontier.write_bytes(_canonical(dict(
        schema="prismaquant.pact_frontier.v2",
        status="complete",
        scope_digest="1" * 64,
        caps={"resident": [200, 160], "placement": [220, 180]},
        points=[point],
    )))
    stamp = dict(
        frontier_sha256=_sha(frontier.read_bytes()),
        point_id=point["point_id"],
        assignment_sha256=expected_sha,
        scope_digest="1" * 64,
    )
    proposal = assignment | {META: dict(
        selection_status="proposal",
        research_only=True,
        certifies_placement=False,
        certifies_p95=False,
        prefill_frontier_replay=stamp | dict(
            schema="prismaquant.prefill_frontier.replay.v1",
            selection_status="proposal",
            time_claim="operator_sum_proposal",
            schedule_sha256="2" * 64,
        ),
    )}
    receipt = stamp | dict(
        schema=SCHEMA,
        exported_wire_sha256="3" * 64,
        runtime_contract_sha256="4" * 64,
        serve_mode="resident",
        tessera_e4m3_decode_once="0",
        teacher_logits_sha256="5" * 64,
        eval_window_count=8,
        payload_bpp=3.85,
        full_vocab_kl_mean=0.18,
        full_vocab_kl_stderr=0.01,
        ppl=50.5,
        kl_tail=dict(kl_p95=0.22, kl_p99=0.25, kl_max=0.29),
        live_resident_bytes=[160, 120],
        solver_resident_by_rank=[160, 120],
        resident_cap_bytes=[200, 160],
        native_dispatches=14,
        fallback_dispatches=0,
        verdict="pass",
    )
    args = _write_inputs(tmp_path, proposal, receipt, frontier)
    promotion.admit_served_pact_v2_proposal(**args)
    row = _frontier_row(args, label="pact-t2-mix")

    config = tmp_path / "chosen.json"
    assignment_out = tmp_path / "assignment.json"
    summary_out = tmp_path / "summary.json"
    selection_args = _selection_args(tmp_path, row) + [
        "--acknowledge-outstanding-uniform-control", "wave2c-t2-run-1",
    ]
    assert selector.main(selection_args) == 0

    selected_assignment = json.loads(assignment_out.read_bytes())["assignment"]
    assert selected_assignment == assignment
    report = json.loads(summary_out.read_bytes())
    assert report["uniform_control"]["rate_axis_formats"] == sorted([t2_nvfp4, t2_fp8])
    assert report["uniform_control"]["status"] == "acknowledged"
    # Selected layer config must re-validate cleanly through validated_pact_v2_receipt.
    chosen_payload = json.loads(config.read_bytes())
    assert promotion.validated_pact_v2_receipt(chosen_payload) is not None
    assert _frontier_row(args, path=config, label="pact-t2-mix") == row | {"path": str(config)}

    # Non-served _layer_config_from_assignment must also synthesize T=2 configs cleanly.
    lc = selector._layer_config_from_assignment(assignment)
    assert lc["model.layers.0.mlp.down_proj"]["activation_contract"] == "e2m1_group16_ue4m3_dynamic_t2"
    assert lc["model.layers.1.mlp.down_proj"]["activation_contract"] == "e4m3_per_row_unfloored_t2"


@pytest.mark.parametrize("served", [{"model.language_model.embed_tokens": "BF16_HOST"}], indirect=True)
def test_host_lookup_is_promoted_and_selected_for_the_input_embedding_only(tmp_path, served):
    from prismaquant.layer_config import canonicalize_format

    HOST_BF16_FORMAT = "BF16_HOST"  # activation_operators.HOST_BF16_FORMAT; test_pact_campaign pins the leaves
    assert canonicalize_format("bf16_host") == canonicalize_format(HOST_BF16_FORMAT) == HOST_BF16_FORMAT
    proposal, receipt, frontier = served
    assignment = {k: v for k, v in proposal.items() if k != META}
    args = _write_inputs(tmp_path, proposal, receipt, frontier)
    promotion.admit_served_pact_v2_proposal(**args)
    assert selector.main(_selection_args(tmp_path, _frontier_row(args)) + [
        "--acknowledge-outstanding-uniform-control", "host-lookup-run"]) == 0
    assert json.loads((tmp_path / "assignment.json").read_bytes())["assignment"] == assignment
    assert promotion.validated_pact_v2_receipt(json.loads((tmp_path / "chosen.json").read_bytes())) is not None
    decoder = {"model.layers.0.engram.embed": HOST_BF16_FORMAT}  # never a decoder module, even one named embed
    bad = proposal | decoder
    (tmp_path / "bad").mkdir()
    with pytest.raises(ValueError, match="not an input embedding"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / "bad", bad, receipt, frontier))


# R1 P0-02: PQX standing binds lane, runtime, draws, route census and a fitted matched-byte uniform control.
PQX = {
    "model.layers.0.mlp.down_proj": "UTQ1_KA3_MAAAA",
    "model.layers.1.mlp.down_proj": "UTQ1_KA4_M0000",
}
PQX_UNIT_SHAPES = {layer: [128, 128, False] for layer in PQX}
PQX_ALLOWED_FORMATS = ["UTQ1_KA3_M0000", "UTQ1_KA3_MAAAA", "UTQ1_KA4_M0000"]
PQX_CONTROL_ASSIGNMENT = {layer: "UTQ1_KA3_MAAAA" for layer in PQX}
PQX_UPPER_ASSIGNMENT = {layer: "UTQ1_KA4_M0000" for layer in PQX}
PQX_SELECTED_BYTES = 16392  # 7684 (3.5b) + 8708 (4.0b) on [128, 128, False]
PQX_CONTROL_BYTES = 15368   # 2 * 7684 (3.5b)
PQX_UPPER_BYTES = 17416     # 2 * 8708 (4.0b)


def _pqx_block_for(
    receipt,
    *,
    unit_shapes=None,
    allowed_formats=None,
    selected_bytes=PQX_SELECTED_BYTES,
    control_format="UTQ1_KA3_MAAAA",
    control_bytes=PQX_CONTROL_BYTES,
    next_rung_format="UTQ1_KA4_M0000",
    next_rung_bytes=PQX_UPPER_BYTES,
    include_upper=True,
    fixed_payload_bytes=None,
    route_census=None,
    **changes,
):
    from prismaquant.pqx_runtime import ALLOCATOR_CENSUS_SCOPE, PIN as RUNTIME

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
                 runtime=dict((k, RUNTIME[k]) for k in ("package", "commit", "contract_sha256")) | {"wheel_sha256": "6" * 64},
                 fit_draw_sha256="7" * 64, eval_draw_sha256="8" * 64, draws_disjoint=True,
                 gate_scope="bind_time_static_route_census",
                 route_census=route_census or {"utq1": dict(native=3, fallback=0, plain=1)},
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
    out = {k: v for k, v in receipt.items() if k != "tessera_e4m3_decode_once"}
    return out | dict(schema=promotion.PQX_SERVED_VALIDATION_SCHEMA, runtime_contract_sha256=RUNTIME["contract_sha256"],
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
    from prismaquant.pact_v2_binder import (
        EXL3_BYTE_SCOPE,
        EXL3_COMPAT_STRICT,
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
        units[layer] = unit
    degree = len(fixed_resident)
    fixed = dict(fixed_wire=fixed_wire, fixed_resident=list(fixed_resident))
    blocks = []
    for layer in unit_shapes:
        menu = []
        for fmt in allowed_formats:
            if fmt in (escapes or {}).get(layer, ()):
                continue
            wire_b, res_b = validate_pqx_assignment(
                {layer: fmt}, units, {}, True, degree,
                compat_profile=compat_profile, must_understand=list(must_understand), runtime=runtime,
            )
            menu.append(dict(
                assignment={layer: fmt}, loss=1.0, wire_bytes=wire_b, resident_bytes=list(res_b),
                scratch_peak=[0] * degree, activation_peak=[0] * degree, phase_ms={"capacity": 0}, operators=[],
            ))
        blocks.append(menu)
    doc = dict(
        lane="exl3", byte_scope=EXL3_BYTE_SCOPE, units=units, gated=True, blocks=blocks,
        fixed=fixed, fixed_wire=fixed_wire, fixed_resident=list(fixed_resident),
    )
    if compat_profile != EXL3_COMPAT_STRICT or must_understand:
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
    from prismaquant.pact_v2_binder import pqx_assignment_payload_bytes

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


def test_an_utq1_assignment_never_takes_the_tessera_receipt_schema(tmp_path, pqx_served):
    """R2 #2: the UTQ1 proposal with its original (Tessera) receipt, pins and stamps consistent, is refused."""
    proposal, receipt, frontier, _ = pqx_served
    tessera_receipt = receipt | {"tessera_e4m3_decode_once": "unset"}
    args = _write_inputs(tmp_path, proposal, tessera_receipt, frontier)
    with pytest.raises(ValueError, match="needs the PQX receipt schema"):
        promotion.admit_served_pact_v2_proposal(**args)
    assert not args["output"].exists()


def test_a_tessera_assignment_never_takes_the_pqx_receipt_schema(tmp_path, served):
    proposal, receipt, frontier = served
    tessera = _write_inputs(tmp_path, proposal, receipt, frontier)
    promotion.admit_served_pact_v2_proposal(**tessera)
    assert _frontier_row(tessera)["bpp_scope"] == promotion.PACT_V2_PAYLOAD_BPP_SCOPE
    (tmp_path / "p").mkdir()
    with pytest.raises(ValueError, match="only a PQX assignment may use it"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / "p", proposal, _pqx(receipt), frontier))
    (tmp_path / "extra_sched").mkdir()
    dummy_sched = tmp_path / "extra_sched" / "schedule.json"
    dummy_sched.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Tessera admission does not accept a PQX schedule"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "extra_sched", proposal, receipt, frontier, schedule=dummy_sched))


def test_pqx_admission_binds_the_frontier_byte_scope_and_payload(tmp_path, pqx_served):
    """R2 #2/#3: the pinned frontier's byte scope and point payload must be the receipt's."""
    proposal, receipt, frontier, schedule = pqx_served
    doc = json.loads(frontier.read_bytes())
    for name, edit, error in (("scope", dict(byte_scope=promotion.PACT_V2_PAYLOAD_BPP_SCOPE), "byte_scope differs"),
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
    ({"route_census": {"utq1": dict(native=3, fallback=1, plain=0)}}, "fallback route"),
    ({"gate_scope": "eager_counters"}, "route census"), ({"byte_population": promotion.PACT_V2_PAYLOAD_BPP_SCOPE}, "population"),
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


def test_pqx_standing_requires_exact_residency_and_native_utq1_routes(tmp_path, pqx_served):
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


def test_an_utq1_assignment_needs_a_native_utq1_route(tmp_path, pqx_served):
    proposal, receipt, frontier, schedule = pqx_served
    args = _write_inputs(
        tmp_path, proposal, _pqx(receipt, route_census={"rtq1": dict(native=2, fallback=0, plain=0)}),
        frontier, schedule=schedule,
    )
    with pytest.raises(ValueError, match="no native UTQ1 route"):
        promotion.admit_served_pact_v2_proposal(**args)


def test_pqx_control_rejects_one_byte_undersized_and_non_uniform_controls(tmp_path, pqx_served):
    from prismaquant.pact_v2_binder import pqx_assignment_payload_bytes, pqx_schedule_info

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

    # 3. Skipping an intermediate UTQ1 rung (3.0 -> 4.0 skipping 3.5 when 3.5 is in the schedule) fails closed.
    (tmp_path / "skip_rung").mkdir()
    r3_assignment = {layer: "UTQ1_KA3_M0000" for layer in PQX}
    r3_bytes = pqx_assignment_payload_bytes(r3_assignment, info)
    skip = _pqx(receipt, **{
        "control.uniform_format": "UTQ1_KA3_M0000",
        "control.assignment": r3_assignment,
        "control.assignment_sha256": _sha(_canonical(r3_assignment)),
        "control.payload_bytes": r3_bytes,
        "control.next_rung_format": "UTQ1_KA4_M0000",
        "control.next_rung_payload_bytes": PQX_UPPER_BYTES,
    })
    with pytest.raises(ValueError, match="immediate next eligible uniform rung"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "skip_rung", proposal, skip, frontier, schedule=schedule))

    # 4. Lower rung (3.0) with true immediate next rung (3.5) fails closed because selected reaches/exceeds 3.5 bytes.
    (tmp_path / "undersized_lower_rung").mkdir()
    undersized = _pqx(receipt, **{
        "control.uniform_format": "UTQ1_KA3_M0000",
        "control.assignment": r3_assignment,
        "control.assignment_sha256": _sha(_canonical(r3_assignment)),
        "control.payload_bytes": r3_bytes,
        "control.next_rung_format": "UTQ1_KA3_MAAAA",
        "control.next_rung_payload_bytes": PQX_CONTROL_BYTES,
    })
    with pytest.raises(ValueError, match="undersized"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "undersized_lower_rung", proposal, undersized, frontier, schedule=schedule))

    # 5. Non-uniform control assignment (even with a consistent assignment_sha256) is rejected.
    (tmp_path / "non_uniform").mkdir()
    mixed_control = {
        "model.layers.0.mlp.down_proj": "UTQ1_KA3_MAAAA",
        "model.layers.1.mlp.down_proj": "UTQ1_KA3_M0000",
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
    subset = {"model.layers.0.mlp.down_proj": "UTQ1_KA3_MAAAA"}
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
    from prismaquant.pact_v2_binder import pqx_assignment_payload_bytes

    # Schedule offers K3, K3.5, K4; selected is K3 + K4 (15,368 B == uniform K3.5).
    base_dir = tmp_path / "k3_k4_with_k35_menu"
    base_dir.mkdir()
    k3_k4 = {
        "model.layers.0.mlp.down_proj": "UTQ1_KA3_M0000",
        "model.layers.1.mlp.down_proj": "UTQ1_KA4_M0000",
    }
    prop, rcpt, frnt, sched, info, sel_bytes = _custom_pqx_fixture(
        base_dir, k3_k4, PQX_UNIT_SHAPES, allowed_formats=PQX_ALLOWED_FORMATS,
    )
    k3_bytes = pqx_assignment_payload_bytes({k: "UTQ1_KA3_M0000" for k in PQX}, info)
    assert sel_bytes == PQX_CONTROL_BYTES == 15368

    # 1. Missing pinned schedule fails closed.
    (tmp_path / "no_sched").mkdir()
    valid_rcpt = _pqx_block_for(
        rcpt, selected_bytes=sel_bytes, control_format="UTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
    )
    with pytest.raises(ValueError, match="requires a pinned schedule"):
        promotion.admit_served_pact_v2_proposal(**_write_inputs(tmp_path / "no_sched", prop, valid_rcpt, frnt))

    # 2. Tampered receipt omitting UTQ1_KA3_MAAAA (K3.5) to sneak in undersized K3 control fails closed!
    (tmp_path / "omit_k35").mkdir()
    tampered_omit_k35 = _pqx_block_for(
        rcpt, allowed_formats=["UTQ1_KA3_M0000", "UTQ1_KA4_M0000"], selected_bytes=sel_bytes,
        control_format="UTQ1_KA3_M0000", control_bytes=k3_bytes,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=True,
    )
    with pytest.raises(ValueError, match="pqx.allowed_formats differs from the pinned schedule menu"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "omit_k35", prop, tampered_omit_k35, frnt, schedule=sched))

    # 3. Swapping an alternate schedule that omits K3.5 fails closed on proposal/frontier schedule_sha256 pin.
    (tmp_path / "swapped_sched").mkdir()
    stripped_doc, _ = _build_pqx_schedule(PQX_UNIT_SHAPES, ["UTQ1_KA3_M0000", "UTQ1_KA4_M0000"], allow_half_bits=False)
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
    f_ctrl = pqx_assignment_payload_bytes({k: "UTQ1_KA3_MAAAA" for k in PQX}, f_info)
    f_next = pqx_assignment_payload_bytes({k: "UTQ1_KA4_M0000" for k in PQX}, f_info)
    bad_fixed = _pqx_block_for(
        f_rcpt, selected_bytes=f_sel, control_format="UTQ1_KA3_MAAAA", control_bytes=f_ctrl,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=f_next, fixed_payload_bytes=0, include_upper=True,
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
        control_format="UTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
    )
    with pytest.raises(ValueError, match="pqx.unit_shapes\\[.*\\] differs from the pinned schedule"):
        promotion.admit_served_pact_v2_proposal(
            **_write_inputs(tmp_path / "bad_shapes", prop, bad_shapes, frnt, schedule=sched))

    # 6. Bare [K, N, True] without explicit bias_dtype fails closed.
    (tmp_path / "bare_bias").mkdir()
    bare_bias = _pqx_block_for(
        rcpt, unit_shapes={"model.layers.0.mlp.down_proj": [128, 128, True],
                           "model.layers.1.mlp.down_proj": [128, 128, False]},
        selected_bytes=sel_bytes, control_format="UTQ1_KA3_MAAAA", control_bytes=PQX_CONTROL_BYTES,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=False,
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
        "--expected-runtime-contract-sha256", cli_args["expected_runtime_contract_sha256"],
        "--expected-exported-wire-sha256", cli_args["expected_exported_wire_sha256"],
        "--output", str(cli_args["output"]),
    ]) == 0
    admitted = json.loads(cli_args["output"].read_bytes())
    assert promotion.validated_pact_v2_receipt(admitted) is not None
    admitted[META][INPUTS]["schedule_json"] = stripped_sched.read_text()
    with pytest.raises(ValueError, match="proposal schedule_sha256 differs"):
        promotion.validated_pact_v2_receipt(admitted)


def test_pqx_control_derives_exact_bytes_across_menus_and_slack_regimes(tmp_path):
    from prismaquant.pact_v2_binder import EXL3_COMPAT_STRICT, pqx_assignment_payload_bytes

    # A. Uniform 4-bit selected arm paired with a 3.5-bit control fails closed on derived bytes.
    uniform4_dir = tmp_path / "uniform4"
    uniform4_dir.mkdir()
    uniform4 = {layer: "UTQ1_KA4_M0000" for layer in PQX}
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
        compat_profile=EXL3_COMPAT_STRICT, must_understand=(),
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

    # C. UTQ1 integer-only schedule (half-bits disabled on units & menu) admits K3 -> K4 with upper_control.
    int_dir = tmp_path / "int_only"
    int_dir.mkdir()
    int_sel = {
        "model.layers.0.mlp.down_proj": "UTQ1_KA3_M0000",
        "model.layers.1.mlp.down_proj": "UTQ1_KA4_M0000",
    }
    int_menu = ["UTQ1_KA3_M0000", "UTQ1_KA4_M0000"]
    prop, rcpt, frnt, sched, info, int_bytes = _custom_pqx_fixture(
        int_dir, int_sel, PQX_UNIT_SHAPES, allowed_formats=int_menu, allow_half_bits=False,
    )
    k3_bytes = pqx_assignment_payload_bytes({k: "UTQ1_KA3_M0000" for k in PQX}, info)
    int_rcpt = _pqx_block_for(
        rcpt, allowed_formats=int_menu, selected_bytes=int_bytes,
        control_format="UTQ1_KA3_M0000", control_bytes=k3_bytes,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=PQX_UPPER_BYTES, include_upper=True,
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
    tight_ctrl = pqx_assignment_payload_bytes({k: "UTQ1_KA3_MAAAA" for k in tight_shapes}, info)
    tight_next = pqx_assignment_payload_bytes({k: "UTQ1_KA4_M0000" for k in tight_shapes}, info)
    assert (tight_bytes - tight_ctrl) * 1000 <= tight_bytes
    tight_rcpt = _pqx_block_for(
        rcpt, unit_shapes=tight_shapes, selected_bytes=tight_bytes,
        control_format="UTQ1_KA3_MAAAA", control_bytes=tight_ctrl,
        next_rung_format="UTQ1_KA4_M0000", next_rung_bytes=tight_next, include_upper=False,
    )
    out = promotion.admit_served_pact_v2_proposal(**_write_inputs(tight_dir, prop, tight_rcpt, frnt, schedule=sched))
    parsed = promotion.validated_pact_v2_receipt(json.loads(out.read_bytes()))
    assert parsed is not None and parsed.pqx["control_slack"]["within_0p1pct"] is True
    assert parsed.pqx["control_slack"]["upper_neighbor_served"] is False
    assert parsed.pqx["control_slack"]["slack_bytes"] == tight_bytes - tight_ctrl


def test_pqx_control_excludes_a_rate_that_collapses_on_any_unit(tmp_path):
    """A rate with one flagged cell is no uniform rung: the clean lower rate is the control, and a collapsed arm is refused."""
    from prismaquant.pact_exact_v2 import CoverageError
    from prismaquant.pact_v2_binder import pqx_assignment_payload_bytes, pqx_schedule_info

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
    with pytest.raises(ValueError, match="pqx.control at 'UTQ1_KA3_MAAAA' contains a cell in row_collapse_escapes"):
        admit("collapsed_control", k35, k4)
    with pytest.raises(ValueError, match="pqx.upper_control at 'UTQ1_KA3_MAAAA' contains a cell in row_collapse_escapes"):
        admit("collapsed_upper", k3, k35)
    offered = json.loads(sched.read_bytes()) | {"row_collapse_escapes": {second: escapes[first]}}
    with pytest.raises(CoverageError, match="the unit still offers"):
        pqx_schedule_info(offered)


def test_frontier_selection_never_defaults_a_pact_scope():
    with pytest.raises(ValueError, match="receipt-bound payload bpp scope"):
        selector._measured_bpp_accounting({"quantizable_params": 10}, pact=True)
    assert selector._measured_bpp_accounting({"bpp_scope": promotion.PQX_PAYLOAD_BPP_SCOPE}, pact=True)[0] == (
        promotion.PQX_PAYLOAD_BPP_SCOPE)
