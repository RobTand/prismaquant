"""Graph release evidence must exceed a successful generation smoke."""
import json
from pathlib import Path

import pytest

from prismaquant.shipcard import SHIPCARD_FILENAME, open_shipcard, verify, weight_stat_attestation
from prismaquant.shipcard_slots import make_record
from tests.graph_receipt_fixtures import graph_fixture


@pytest.fixture(scope="module")
def artifact_bytes(tmp_path_factory):
    model = tmp_path_factory.mktemp("graph-template") / "artifact"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    (model / "model.safetensors").write_bytes(b"owned tiny weights")
    card = open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    return json.dumps(card), tuple((p.name, p.read_bytes()) for p in model.iterdir()
                                   if p.name != SHIPCARD_FILENAME)


@pytest.fixture
def artifact(tmp_path, artifact_bytes):
    raw_card, files = artifact_bytes
    model = tmp_path / "artifact"
    model.mkdir()
    for name, raw in files:
        (model / name).write_bytes(raw)
    return model, dict(json.loads(raw_card), model_dir=str(model),
                       weight_stat_attestation=weight_stat_attestation(model))


def test_graph_smoke_without_equality_receipt_is_refused(artifact):
    model, card = artifact
    slot = "native_export.graph"
    card["slots"][slot] = make_record(
        slot=slot, tool="validate_native_export.py", passed=True,
        model_sha=card["model_sha"], git_commit="a" * 40,
        metrics={"arm": "graph", "enforce_eager": False,
                 "generated_chars": 128, "max_new_tokens": 16},
    )
    problems = verify(card, model_dir=model, required=[slot])
    assert any(p.startswith(slot + ":") and "receipt" in p for p in problems), problems


@pytest.fixture
def graph_card(artifact):
    model, card = artifact
    record, receipt = graph_fixture(model, model_sha=card["model_sha"])
    card["slots"]["native_export.graph"] = record
    return model, card, record, receipt


@pytest.fixture
def boundary_verifier(monkeypatch):
    """Isolate record/byte binding from the separately tested numerical owner."""
    from prismaquant import tessera_lane

    calls = []
    monkeypatch.setattr(tessera_lane, "graph_equality_verify",
                        lambda receipt, scope: calls.append((receipt, scope)))
    return calls


def test_producer_record_reaches_lane_verifier(graph_card, boundary_verifier):
    model, card, record, receipt = graph_card
    assert verify(card, model_dir=model, required=["native_export.graph"]) == []
    assert boundary_verifier == [(receipt, {
        **record["metrics"]["serve_scope"], "arm": "fixture-graph"})]


def test_recorded_engine_overrides_reach_lane_verifier(graph_card, boundary_verifier):
    model, card, record, receipt = graph_card
    overrides = {"moe_backend": "triton", "trust_remote_code": False,
                 "tokenizer": {"path": "/compat-tokenizer", "tree_sha256": "a" * 64}}
    record["metrics"]["engine_overrides"] = record["metrics"]["serve_scope"]["engine_overrides"] = overrides
    assert verify(card, model_dir=model, required=["native_export.graph"]) == []
    assert boundary_verifier[0][1]["engine_overrides"] == overrides


@pytest.mark.parametrize("damage", [
    "changed_bytes", "malformed", "duplicate_keys", "missing_file",
    "observation", "model_before", "model_after", "receipt_link",
    "resolved", "compilation", "rank_missing", "rank_duplicate",
    "rank_transport", "rank_image", "generation", "action", "arm",
    "commit", "tool", "speculation", "config_bytes", "engine_overrides",
    "engine_overrides_null", "engine_overrides_list",
])
def test_producer_binding_refuses_before_numerical_rule(graph_card, boundary_verifier, damage):
    model, card, record, receipt = graph_card
    metrics = record["metrics"]
    observed = metrics["graph_observation"]
    path = Path(metrics["graph_receipt_path"])
    if damage == "changed_bytes":
        path.write_bytes(path.read_bytes() + b" ")
    elif damage in {"malformed", "duplicate_keys"}:
        from prismaquant.digests import bytes_sha256hex

        raw = b"{" if damage == "malformed" else b'{"arms":[],"arms":[]}'
        path.write_bytes(raw)
        metrics["graph_receipt_sha256"] = bytes_sha256hex(raw)
        observed["graph_receipt_sha256"] = metrics["graph_receipt_sha256"]
    elif damage == "missing_file":
        path.unlink()
    elif damage == "observation":
        del metrics["graph_observation"]
    elif damage in {"model_before", "model_after"}:
        observed["model_sha_" + damage.split("_")[1]] = "f" * 64
    elif damage == "receipt_link":
        observed["graph_receipt_sha256"] = "f" * 64
    elif damage == "resolved":
        del observed["resolved"]["compilation_config"]
    elif damage == "compilation":
        observed["compilation_config"] = {"mode": "FULL_AND_PIECEWISE"}
    elif damage == "rank_missing":
        observed["ranks"].pop()
    elif damage == "rank_duplicate":
        observed["ranks"][1]["rank"] = 0
    elif damage in {"rank_transport", "rank_image"}:
        observed["ranks"][1]["fabric" if damage == "rank_transport" else "image"] = "another"
    elif damage == "generation":
        observed["generation"]["outputs"] = ["short"]
    elif damage in {"action", "arm"}:
        observed["equality_" + damage] = "another"
    elif damage in {"commit", "tool"}:
        record["git_commit" if damage == "commit" else "tool"] = None
    elif damage == "speculation":
        record["spec_decode_detected"] = None
    elif damage == "config_bytes":
        (model / "config.json").write_text('{"model_type":"changed"}')
    elif damage == "engine_overrides":
        metrics["serve_scope"]["engine_overrides"] = {"moe_backend": "triton"}
    elif damage == "engine_overrides_null":
        metrics["engine_overrides"] = None
    elif damage == "engine_overrides_list":
        metrics["engine_overrides"] = metrics["serve_scope"]["engine_overrides"] = []
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any(problem.startswith("native_export.graph:") for problem in problems), problems
    assert boundary_verifier == []


def test_same_config_other_weights_cannot_rebind_producer_record(tmp_path, graph_card, boundary_verifier):
    model, card, record, _ = graph_card
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_bytes((model / "config.json").read_bytes())
    (other / "model.safetensors").write_bytes(b"other tiny weights")
    other_card = open_shipcard(other, build={"achieved_bpp": {"value": 4.75}})
    record["model_sha"] = other_card["model_sha"]
    other_card["slots"]["native_export.graph"] = record
    problems = verify(other_card, model_dir=other, required=["native_export.graph"])
    assert any("model_sha_before" in problem for problem in problems), problems
    assert boundary_verifier == []


def test_partial_graph_record_ingests_without_qualifying_missing_slots(tmp_path, graph_card, boundary_verifier):
    from prismaquant.release_receipts import ingest_receipts
    from prismaquant.shipcard import load_shipcard, write_shipcard

    model, card, record, _ = graph_card
    card["slots"]["native_export.graph"] = None
    path = model / "shipcard.json"
    write_shipcard(path, card)
    records = tmp_path / "records"
    records.mkdir()
    (records / "native_export.graph.json").write_text(json.dumps(record))
    report = ingest_receipts(path, records_dir=records, apply=True)
    assert report["preflight_problems"] == []
    assert report["applied_slots"] == ["native_export.graph"]
    assert load_shipcard(path)["slots"]["native_export.graph"] == record
    assert report["status"] == "refused"
    assert "native_export.eager: UNFILLED" in report["problems"]


def test_missing_compatible_verifier_refuses(graph_card, monkeypatch):
    from prismaquant import tessera_lane
    import sys
    import types

    model, card, record, receipt = graph_card
    package = types.ModuleType("tessera")
    package.graph_receipt = types.SimpleNamespace(SCHEMA=receipt["schema"], verify=lambda *args: None)
    monkeypatch.setitem(sys.modules, "tessera", package)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("missing shared population_refusal" in problem for problem in problems), problems


def test_missing_lane_hook_refuses(graph_card, monkeypatch):
    from prismaquant import lane_spec

    model, card, _, _ = graph_card
    original = lane_spec.single_lane_hook
    monkeypatch.setattr(lane_spec, "single_lane_hook", lambda name:
                        None if name == "graph_equality_verify" else original(name))
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("no lane provides graph equality verification" in problem for problem in problems)


@pytest.mark.parametrize("field,value", [
    ("fabric", []), ("image", {}), ("speculative_tokens", True),
    ("compilation_config", []), ("model_config_sha256", None),
])
def test_malformed_scope_returns_refusal(graph_card, boundary_verifier, field, value):
    model, card, record, _ = graph_card
    record["metrics"]["serve_scope"][field] = value
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any(field in problem for problem in problems), problems
    assert boundary_verifier == []


@pytest.mark.parametrize("damage", ["nonfinite_compilation", "nonfinite_operators", "null_operators", "duplicate_operators", "unresolved_input"])
def test_malformed_observed_settings_return_refusal(graph_card, boundary_verifier, damage):
    model, card, record, _ = graph_card
    observed = record["metrics"]["graph_observation"]
    if damage == "nonfinite_compilation":
        observed["compilation_config"]["mode"] = float("nan")
    elif damage == "nonfinite_operators":
        observed["resolved"]["ir_op_priority"] = {"operation": float("nan")}
    elif damage == "null_operators":
        observed["resolved"]["compilation_config"]["custom_ops"] = None
    elif damage == "duplicate_operators":
        observed["resolved"]["custom_ops"] = ["different"]
    else:
        observed["resolved"]["compilation_config"] = {"mode": "NONE"}
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("compilation" in problem or "operator" in problem for problem in problems), problems
    assert boundary_verifier == []


@pytest.mark.parametrize("part", ["compilation_config", "resolved", "operators"])
def test_observed_compilation_preserves_json_types(graph_card, boundary_verifier, part):
    from tests.graph_receipt_fixtures import replace_receipt

    model, card, record, receipt = graph_card
    observed = record["metrics"]["graph_observation"]
    record["metrics"]["serve_scope"]["compilation_config"]["mode"] = 1
    observed["compilation_config"]["mode"] = 1
    observed["resolved"]["compilation_config"]["mode"] = 1
    observed["resolved"]["ir_op_priority"] = {"operation": 1}
    receipt["arms"][0]["resolved"]["ir_op_priority"] = {"operation": 1}
    replace_receipt(record, receipt)
    if part == "operators":
        observed["resolved"]["ir_op_priority"]["operation"] = True
    else:
        target = observed["compilation_config"] if part == "compilation_config" else observed["resolved"]["compilation_config"]
        target["mode"] = True
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("compilation" in problem or "operator" in problem for problem in problems), problems
    assert boundary_verifier == []


def test_compilation_operators_cannot_contradict_equality_arm(graph_card, boundary_verifier):
    model, card, record, _ = graph_card
    record["metrics"]["graph_observation"]["resolved"]["compilation_config"]["custom_ops"] = ["different"]
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    assert any("operator" in problem for problem in problems), problems
    assert boundary_verifier == []


@pytest.mark.parametrize("native,mismatch", [(True, False), (True, True), (False, False)])
def test_equality_linkage_accepts_native_and_recorded_producers(graph_card, boundary_verifier, native, mismatch):
    from tests.graph_receipt_fixtures import replace_receipt
    model, card, record, receipt = graph_card
    if native:
        arm = receipt["arms"][0]
        arm.pop("pb_action")
        arm["job_id"] = "12345"
        record["metrics"]["graph_observation"]["equality_action"] = "54321" if mismatch else "12345"
        replace_receipt(record, receipt)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    if mismatch:
        assert any("equality arm/action linkage" in problem for problem in problems)
        assert boundary_verifier == []
    else:
        assert problems == []
        assert len(boundary_verifier) == 1


@pytest.mark.parametrize("mismatch", [False, True])
def test_equality_linkage_both_producer_fields_uses_job_id(graph_card, boundary_verifier, mismatch):
    from tests.graph_receipt_fixtures import replace_receipt
    model, card, record, receipt = graph_card
    arm = receipt["arms"][0]
    recorded_id = arm.pop("pb_action")
    arm["pb_action"] = recorded_id if mismatch else "different-recorded-id"
    arm["job_id"] = "different-native-id" if mismatch else recorded_id
    replace_receipt(record, receipt)
    problems = verify(card, model_dir=model, required=["native_export.graph"])
    if mismatch:
        assert any("equality arm/action linkage" in problem for problem in problems)
        assert boundary_verifier == []
    else:
        assert problems == []
        assert len(boundary_verifier) == 1


def test_window_ingest_refuses_nonstring_route_source_phase(tmp_path, graph_card, boundary_verifier):
    from prismaquant.release_receipts import ingest_receipts
    from prismaquant.shipcard import write_shipcard

    model, card, record, _ = graph_card
    card["slots"]["native_export.graph"] = None
    path = model / "shipcard.json"
    write_shipcard(path, card)
    records = tmp_path / "records"
    records.mkdir()
    (records / "native_export.graph.json").write_text(json.dumps(record))
    window = tmp_path / "window.json"
    window.write_text(json.dumps({
        "schema": "prismaquant.pact_u4.arm/1",
        "artifact": str(model),
        "route_trace_full_config": {"source_phase": 2},
    }))
    before = path.read_bytes()
    report = ingest_receipts(path, window=window, records_dir=records, apply=True)

    assert report["status"] == "refused"
    assert report["input_problems"] == [
        "route.trace: full-config trace source_phase must be a string",
    ]
    assert "native_export.graph" in report["prepared_slots"]
    assert report["preflight_problems"] == []
    assert report["applied_slots"] == []
    assert path.read_bytes() == before
