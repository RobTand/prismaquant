from __future__ import annotations

import json
import pathlib

import pytest

if not (pathlib.Path(__file__).resolve().parents[1] / "tools").is_dir():
    pytest.skip("requires a repo checkout (tools/ scripts)",
                allow_module_level=True)

from prismaquant.lane_declarations import LaneGate, LaneSpec, all_lane_specs, lane_spec_for_container
from prismaquant.lane_spec import lane_gate_report
from prismaquant.lane_shipcard import open_lane_shipcard
from prismaquant.model_profiles.structure import EXPORT_LANES
from prismaquant.shipcard import REQUIRED_SLOTS, lane_gate_slots, load_shipcard

ROOT = pathlib.Path(__file__).resolve().parents[1]
DRIVER = (ROOT / "prismaquant" / "run-pipeline.sh").read_text(encoding="utf-8")
LANE_IDS = list(EXPORT_LANES)


def _artifact(tmp_path, name="exported"):
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return model_dir


def test_a_gate_cannot_be_both_recorded_and_unrecorded():
    with pytest.raises(ValueError, match="not unrecorded"):
        LaneGate.from_dict({
            "id": "gold.kl",
            "runner": "tools/measure_vllm_full_kl.py",
            "shipcard_slot": "gold.kl",
            "unrecorded_reason": "no it isn't",
        })


def test_an_unrecorded_gate_is_reported_as_unrecorded_not_as_unfilled():
    """The report must not let 'nobody ran it' read as 'nobody can record it'."""
    gate = LaneGate.from_dict({
        "id": "diagnostic",
        "runner": "echo hello",
        "shipcard_slot": None,
        "unrecorded_reason": "operator diagnostic; nothing to record",
    })
    spec = LaneSpec.from_dict({
        "schema": "prismaquant.lane_spec.v1",
        "id": "x", "export_container": "x", "runtime": "x",
        "wired_architectures": ["*"],
        "endpoint": {"kind": "none"},
        "kl_evaluator": {"kind": "validate_assignments_kl", "entrypoint": "x:y"},
        "gates": [{
            "id": gate.id, "runner": gate.runner, "shipcard_slot": None,
            "unrecorded_reason": gate.unrecorded_reason}],
    })
    row = lane_gate_report(spec)[0]
    assert row["recorded"] is False
    assert row["filled"] is False
    assert row["unrecorded_reason"] == "operator diagnostic; nothing to record"


@pytest.mark.parametrize("lane", LANE_IDS)
def test_no_live_lane_declares_an_unexplained_gate(lane):
    for gate in lane_spec_for_container(lane).gates:
        assert gate.recorded or gate.unrecorded_reason


# ---------------------------------------------------------------------------
# 2 -- the roster fields the specs now own
# ---------------------------------------------------------------------------
def test_a_lane_must_declare_its_architecture_roster():
    payload = {
        "schema": "prismaquant.lane_spec.v1",
        "id": "x", "export_container": "x", "runtime": "x",
        "endpoint": {"kind": "none"},
        "kl_evaluator": {"kind": "validate_assignments_kl", "entrypoint": "x:y"},
    }
    with pytest.raises(ValueError, match="wired_architectures"):
        LaneSpec.from_dict(payload)
    with pytest.raises(ValueError, match="is empty"):
        LaneSpec.from_dict({**payload, "wired_architectures": []})


@pytest.mark.parametrize("lane", LANE_IDS)
def test_only_the_format_only_lane_has_no_export_roster(lane):
    assert bool(lane_spec_for_container(lane).wired_architectures) == (lane != "pqx")


def test_a_record_cannot_be_opened_for_a_lane_outside_the_vocabulary(tmp_path):
    model_dir = _artifact(tmp_path)
    with pytest.raises(ValueError, match="unknown export lane"):
        open_lane_shipcard(model_dir, "nvfp4_cb")


@pytest.mark.parametrize("lane", LANE_IDS)
def test_every_lane_can_open_a_record(tmp_path, lane):
    """A lane in the vocabulary whose card cannot be opened cannot ship."""
    model_dir = _artifact(tmp_path, name=f"exported-{lane}")
    card = load_shipcard(open_lane_shipcard(model_dir, lane))
    assert card["lane"] == lane
    assert set(REQUIRED_SLOTS).issubset(set(card["slots"]))


def test_the_gate_set_of_every_lane_is_reachable_from_its_spec_alone():
    """No branch-per-lane anywhere: a fourth lane declares and is covered."""
    for spec in all_lane_specs():
        declared = set(spec.shipcard_slots())
        assert declared == set(lane_gate_slots(spec.export_container)), (
            f"{spec.id}: declared slots {sorted(declared)} are not all known "
            "to the shipcard")


def test_a_card_names_the_export_container_not_the_spec_filename():
    """One spelling on the card, and it is the one the operator sets.

    `lane_specs/compressed_tensors.json` is named with an underscore and its
    `export_container` is hyphenated; a card that stamped the FILE name would
    make `EXPORT_CONTAINER=compressed-tensors` and a card's `lane` two
    different strings for one lane. Found by the per-lane property in this
    file, which is the point of quantifying over the vocabulary rather than
    asserting the one lane under test.
    """
    for spec in all_lane_specs():
        assert lane_gate_slots(spec.export_container) == lane_gate_slots(
            spec.id), f"{spec.id}: the two spellings resolve differently"


# ---------------------------------------------------------------------------
# 5 -- #162: the slot vocabulary is derived, and every derived slot replays
# ---------------------------------------------------------------------------
def test_every_derived_lane_slot_names_a_verifier_verify_replays():
    """A slot admitted by derivation alone gets the generic checks and no replay.

    That is the "written into the receipt and replayed by nothing" shape
    (#156 / #157), reached by widening the vocabulary rather than by a
    half-written verifier. So the vocabulary derivation and the verifier
    registry are one invariant: every lane-declared slot outside the base set
    must name the verifier `verify` replays for it. Quantified over
    `all_lane_specs()`, so a fourth lane's novel slot is covered without a
    test edit.
    """
    import prismaquant.shipcard as shipcard_mod

    base = set(REQUIRED_SLOTS) | set(shipcard_mod.OPTIONAL_SLOTS)
    derived = sorted({
        slot
        for spec in all_lane_specs()
        for slot in spec.shipcard_slots()
        if slot not in base
    })
    assert derived, (
        "no lane declares a slot beyond the base set; the property is vacuous")
    verifiers = shipcard_mod.lane_slot_verifiers()
    missing = [slot for slot in derived if slot not in verifiers]
    assert not missing, (
        f"lane-declared slot(s) {missing} name no verifier: a record with "
        "passed=True would close them on the generic checks alone. Register "
        "the verifier with the lane's plugin (shipcard_slot_verifiers), or in "
        "shipcard_slots.CORE_LANE_SLOTS for a data-only lane")
    for slot in derived:
        assert callable(verifiers[slot]), f"{slot}: verifier is not callable"
