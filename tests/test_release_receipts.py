"""Offline receipt ingestion must preserve the existing shipcard refusals."""
from __future__ import annotations

import json
import pytest

pytestmark = pytest.mark.usefixtures("synthetic_graph_lane")

import prismaquant.release_receipts as ingest
from prismaquant import shipcard
from test_shipcard import _artifact, _digests, _native_record
from graph_lane_fixtures import synthetic_graph_lane



def _inputs(tmp_path):
    model = _artifact(tmp_path)
    shipcard.open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    records = tmp_path / "records"
    records.mkdir()
    window = tmp_path / "window.json"
    window.write_text(json.dumps({"schema": "prismaquant.pact_u4.arm/1",
                                 "artifact": str(model), "phases": {}, "kl": {}}))
    return model, model / shipcard.SHIPCARD_FILENAME, records, window


def _save_record(card, records):
    record = _native_record(
        "native_export.eager", shipcard.load_shipcard(card)["model_sha"],
        {"arm": "eager", "enforce_eager": True, "generated_chars": 128, "max_new_tokens": 16},
    )
    record.update(_digests(card.parent))
    (records / "native_export.eager.json").write_text(json.dumps(record))
    return record


@pytest.mark.parametrize("damage", [None, "spec_unknown", "fingerprint", "nonfinite", "missing_count"])
def test_full_producer_receipt_set_uses_unchanged_verifier(tmp_path, damage):
    from test_publish_artifact import _close_all_slots
    from tests.graph_receipt_fixtures import graph_fixture

    model, card, records, _ = _inputs(tmp_path)
    _close_all_slots(model)
    complete = shipcard.load_shipcard(card)
    complete["slots"]["native_export.graph"], _ = graph_fixture(model, model_sha=complete["model_sha"])
    assert shipcard.verify(complete, model_dir=model) == []
    for slot, record in complete["slots"].items():
        if record is not None and slot != "gold.kl":
            (records / f"{slot}.json").write_text(json.dumps(record))
    gold = complete["slots"]["gold.kl"]
    if damage == "spec_unknown":
        gold["spec_decode_detected"] = None
    elif damage == "fingerprint":
        gold["serve_fingerprint"] = "bad"
    elif damage == "nonfinite":
        gold["metrics"]["kl_mean"] = float("nan")
    elif damage == "missing_count":
        gold["metrics"].pop("n_positions", None)
        gold["metrics"].pop("n_samples", None)
    (records / "gold.kl.json").write_text(json.dumps(gold))
    complete["slots"] = dict.fromkeys(complete["slots"])
    shipcard.write_shipcard(card, complete)
    before = card.read_bytes()
    if damage is None:
        assert ingest.main([str(card), "--records-dir", str(records)]) == 0
        assert card.read_bytes() == before
        assert ingest.main([str(card), "--records-dir", str(records), "--apply"]) == 0
        assert shipcard.verify(shipcard.load_shipcard(card), model_dir=model) == []
    else:
        assert ingest.main([str(card), "--records-dir", str(records), "--apply"]) != 0
        assert card.read_bytes() == before


def test_dry_default_then_partial_apply_preserves_record_and_refusal(tmp_path):
    model, card, records, window = _inputs(tmp_path)
    record = _save_record(card, records)
    before = card.read_bytes()
    report = ingest.ingest_receipts(card, window=window, records_dir=records)
    assert card.read_bytes() == before
    assert report["prepared_slots"] == ["native_export.eager"]
    assert report["applied_slots"] == []
    assert report["problems"]  # Missing measurements never turn into a pass.
    report = ingest.ingest_receipts(card, window=window, records_dir=records, apply=True)
    assert report["applied_slots"] == ["native_export.eager"]
    assert shipcard.load_shipcard(card)["slots"]["native_export.eager"] == record
    assert report["problems"] == shipcard.verify(shipcard.load_shipcard(card), model_dir=model)


@pytest.mark.parametrize("field,value", [
    ("model_sha", "f" * 64), ("model_sha", None), ("slot", "native_export.graph"),
    ("passed", False), ("metrics", {"arm": "graph", "enforce_eager": False}),
])
def test_mutated_producer_record_refuses_without_writes(tmp_path, field, value):
    _, card, records, window = _inputs(tmp_path)
    record = _save_record(card, records)
    record[field] = value
    (records / "native_export.eager.json").write_text(json.dumps(record))
    before = card.read_bytes()
    report = ingest.ingest_receipts(card, window=window, records_dir=records, apply=True)
    assert report["input_problems"] or report["preflight_problems"]
    assert report["applied_slots"] == []
    assert card.read_bytes() == before


def test_changed_artifact_is_not_rebound(tmp_path):
    model, card, records, window = _inputs(tmp_path)
    _save_record(card, records)
    (model / "config.json").write_text('{"model_type":"changed"}')
    before = card.read_bytes()
    report = ingest.ingest_receipts(card, window=window, records_dir=records, apply=True)
    assert report["preflight_problems"]
    assert card.read_bytes() == before


@pytest.mark.parametrize("mutation", ["wrong_artifact", "wrong_schema", "duplicate", "nonfinite", "unknown_slot"])
def test_malformed_inputs_fail_closed(tmp_path, mutation):
    _, card, records, window = _inputs(tmp_path)
    if mutation == "wrong_artifact":
        window.write_text(json.dumps({"schema": "prismaquant.pact_u4.arm/1", "artifact": str(tmp_path)}))
    elif mutation == "wrong_schema":
        window.write_text('{"schema":"unknown"}')
    elif mutation == "duplicate":
        (records / "gold.kl.json").write_text('{"slot":"gold.kl","slot":"gold.ppl"}')
    elif mutation == "nonfinite":
        (records / "gold.kl.json").write_text('{"slot":"gold.kl","metric":NaN}')
    else:
        (records / "invented.json").write_text('{}')
    before = card.read_bytes()
    assert ingest.main([str(card), "--window", str(window), "--records-dir", str(records), "--apply"]) == 2
    assert card.read_bytes() == before


def test_current_tr3_is_reported_not_forged_into_gold(tmp_path):
    _, card, records, window = _inputs(tmp_path)
    result = tmp_path / "kl.json"
    result.write_text(json.dumps({"schema": "prismaquant.glm_tr3_full_vocabulary_kl/1",
                                  "passed": True, "serve_manifest": {"fingerprint": "a" * 64}}))
    payload = json.loads(window.read_text())
    payload["kl"] = {"full": {"result": str(result)}}
    window.write_text(json.dumps(payload))
    report = ingest.ingest_receipts(card, window=window, records_dir=records, apply=True)
    assert report["unsupported_outputs"]
    assert shipcard.load_shipcard(card)["slots"]["gold.kl"] is None
    assert not (card.parent / "serve_manifest.json").exists()


def test_body_only_route_success_is_never_promoted(tmp_path):
    _, card, records, window = _inputs(tmp_path)
    payload = json.loads(window.read_text())
    payload["phases"] = {"tr3": {"route_trace": {"verdict": {
        "body_scope": {"verdict": {"status": "AGREE"}}, "gate": {"status": "DISAGREE"}}}}}
    window.write_text(json.dumps(payload))
    report = ingest.ingest_receipts(card, window=window, records_dir=records)
    assert "route.trace" not in report["prepared_slots"]


def test_release_ingest_refuses_file_records_path_without_writes(tmp_path):
    _, card, _, window = _inputs(tmp_path)
    before = {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=r"^records_dir must be a directory$"):
        ingest.ingest_receipts(card, records_dir=window, apply=True)
    assert {str(p.relative_to(tmp_path)): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
