"""Issue #136: nothing reads Tessera's route `decoder`.

Tessera's runtime contract publishes, per native extension, what a serve
does when the `.so` cannot build: resident mode keeps serving on a NAMED
substitute decoder and stamps it on every route record (the field exists so
"a receipt must never claim the native decoder for a serve that took the"
fallback).  Nothing in PrismaQuant read it: a Tessera shipcard could price
`TESSERA_NVFP4` W4A4 while a serve produced every number on
`torch_materialize_stock` with nothing refusing.

The gate refuses a receipt whose served routes ran on a substitute decoder,
whose records lack a decoder, or whose served route set disagrees with the
priced one -- and the shipcard requires the receipt on every rate-axis
(Tessera) artifact, replayed from the carried records at publication.

Substitute names are DERIVED from the pinned contract's answer
(``tessera_runtime_contract.TESSERA_DEV_PIN_ANSWER``), never typed: a test
that hardcodes today's decoder would pass with a stale transcription, which
is the defect, not the check.  The stand-in native decoder below is
synthetic on purpose -- this repository does not publish the native
decoder's name, so the gate's rule is "refuse the derived substitute set
and anything decoder-less", and the receipt stamps what it observed.
"""
from __future__ import annotations

import json

import pytest

from prismaquant.shipcard_slots import make_record

NATIVE = "native_test_decoder"


def _no_runtime_installed(monkeypatch):
    """The world a flat legacy receipt is still attestable in.

    `verify` on an unscoped card asks the installed runtime for its current
    lane table and refuses the flat rows when that table carries the scoped
    schema (`SCOPED_LANE_SCHEMAS`): current cells attest an
    image/mode/residency the rows never recorded. The actual v11 pinned
    table remains scoped just as earlier supported scoped versions do.
    The historical comparison is exercised here as it runs on a
    box with no `tessera` at all -- the `ModuleNotFoundError` leg -- rather
    than on whichever table happens to be installed.
    """
    import prismaquant.tessera_route_receipt as receipt

    def _absent():
        raise ModuleNotFoundError("No module named 'tessera'", name="tessera")

    monkeypatch.setattr(receipt, "_current_scoped_contract", _absent)


def _substitutes():
    from prismaquant import tessera_runtime_contract as trc

    answer = trc.TESSERA_DEV_PIN_ANSWER
    decoders = set()
    for row in answer["native_extensions"]:
        for behaviour in row["when_unavailable"].values():
            if behaviour["decoder"] is not None:
                decoders.add(behaviour["decoder"])
    assert decoders, "the pinned answer must name a substitute decoder"
    return sorted(decoders)


def _native_records(*routes):
    return [{"route": route, "decoder": NATIVE, "count": 128}
            for route in routes]


# --- the gate ----------------------------------------------------------------

def test_a_serve_on_the_substitute_decoder_is_refused():
    from prismaquant.tessera_route_receipt import check_route_receipt

    substitutes = _substitutes()
    verdict = check_route_receipt(
        priced_routes=["TESSERA_NVFP4"],
        route_records=[{"route": "TESSERA_NVFP4",
                        "decoder": substitutes[0], "count": 128}],
        substitute_decoders=substitutes,
    )
    assert verdict["passed"] is False
    assert substitutes[0] in verdict["detail"]
    assert verdict["substitute_hits"]


def test_a_record_without_a_decoder_is_refused_not_read_as_native():
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError,
        check_route_receipt,
    )

    substitutes = _substitutes()
    for records in ([{"route": "TESSERA_NVFP4", "count": 128}],
                    [{"route": "TESSERA_NVFP4", "decoder": "",
                      "count": 128}]):
        with pytest.raises(TesseraRouteReceiptError, match="no decoder"):
            check_route_receipt(
                priced_routes=["TESSERA_NVFP4"],
                route_records=records,
                substitute_decoders=substitutes,
            )


def test_an_empty_census_is_refused():
    from prismaquant.tessera_route_receipt import check_route_receipt

    verdict = check_route_receipt(
        priced_routes=["TESSERA_NVFP4"],
        route_records=[],
        substitute_decoders=_substitutes(),
    )
    assert verdict["passed"] is False


def test_priced_vs_served_disagreement_is_refused_both_ways():
    from prismaquant.tessera_route_receipt import check_route_receipt

    substitutes = _substitutes()
    unserved = check_route_receipt(
        priced_routes=["TESSERA_NVFP4", "TESSERA_BF16_K1"],
        route_records=_native_records("TESSERA_NVFP4"),
        substitute_decoders=substitutes,
    )
    assert unserved["passed"] is False
    assert unserved["unserved_priced"] == ["TESSERA_BF16_K1"]

    unpriced = check_route_receipt(
        priced_routes=["TESSERA_NVFP4"],
        route_records=_native_records("TESSERA_NVFP4", "TESSERA_BF16_K1"),
        substitute_decoders=substitutes,
    )
    assert unpriced["passed"] is False
    assert unpriced["unpriced_served"] == ["TESSERA_BF16_K1"]


def test_a_native_serve_covering_the_priced_routes_passes_and_stamps_them():
    from prismaquant.tessera_route_receipt import check_route_receipt

    verdict = check_route_receipt(
        priced_routes=["TESSERA_NVFP4"],
        route_records=_native_records("TESSERA_NVFP4"),
        substitute_decoders=_substitutes(),
    )
    assert verdict["passed"] is True
    assert verdict["served_routes"] == ["TESSERA_NVFP4"]
    assert verdict["served_decoders"] == [NATIVE]


def test_a_gate_that_knows_no_substitute_is_not_a_gate():
    """With an empty substitute set every serve passes, so the constructor
    refuses rather than returning a verdict that detects nothing."""
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError,
        check_route_receipt,
    )

    with pytest.raises(TesseraRouteReceiptError, match="substitute"):
        check_route_receipt(
            priced_routes=["TESSERA_NVFP4"],
            route_records=_native_records("TESSERA_NVFP4"),
            substitute_decoders=[],
        )


def test_route_receipt_refuses_invalid_observation_counts_without_changes():
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError,
        check_route_receipt,
    )

    for count in (True, -1, 1.5, "1"):
        records = [{"route": "TESSERA_NVFP4", "decoder": NATIVE, "count": count}]
        before = json.dumps(records)
        with pytest.raises(TesseraRouteReceiptError) as error:
            check_route_receipt(
                priced_routes=["TESSERA_NVFP4"],
                route_records=records,
                substitute_decoders=["substitute_test_decoder"],
            )
        assert str(error.value) == (
            f"route records[0] carries count {count!r}, not a non-negative integer"
        )
        assert json.dumps(records) == before


def test_malformed_records_are_refused_with_the_index():
    from prismaquant.tessera_route_receipt import parse_route_records

    with pytest.raises(ValueError, match="\\[1\\]"):
        parse_route_records([{"route": "TESSERA_NVFP4", "decoder": NATIVE},
                             {"route": "TESSERA_NVFP4"}])


# --- the shipcard slot ---------------------------------------------------------

def _tessera_card(tmp_path):
    from prismaquant.shipcard import build_shipcard, write_shipcard

    model_dir = tmp_path / "exported"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(
        {"model_type": "qwen3",
         "quantization_config": {"quant_method": "tessera"}}))
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    # A Tessera-lane card, as `lane_shipcard open --lane tessera` opens it:
    # the lane union -- not a rate-axis special case -- is what opens and
    # requires the route.census slot.
    card = build_shipcard(model_dir, lane="tessera")
    write_shipcard(model_dir / "shipcard.json", card)
    return model_dir


def _passing_census_record(model_dir):
    from prismaquant.shipcard import compute_model_sha
    from prismaquant.tessera_shipcard import make_route_census_record

    return make_route_census_record(
        make_record=make_record,
        tool="test",
        model_sha=compute_model_sha(model_dir),
        priced_routes=["TESSERA_NVFP4"],
        route_records=_native_records("TESSERA_NVFP4"),
        substitute_decoders=_substitutes(),
    )


def test_a_census_record_requires_one_registered_slot_owner(tmp_path, monkeypatch):
    from prismaquant import lane_spec

    _no_runtime_installed(monkeypatch)
    model_dir = _tessera_card(tmp_path)
    assert _passing_census_record(model_dir)["passed"] is True
    lane_hooks = lane_spec.lane_hooks

    def duplicate_hooks(name):
        hooks = lane_hooks(name)
        if name == "shipcard_slot_verifiers":
            return (*hooks, ("second", lambda: {"route.census": lambda *a, **kw: []}))
        return hooks

    monkeypatch.setattr(lane_spec, "lane_hooks", duplicate_hooks)
    with pytest.raises(KeyError, match="route.census.*two replays"):
        _passing_census_record(model_dir)


def test_a_tessera_artifact_owes_a_route_census_receipt(tmp_path):
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard import (
        load_shipcard,
        required_slots,
        verify,
    )

    model_dir = _tessera_card(tmp_path)
    card = load_shipcard(model_dir / "shipcard.json")
    assert ROUTE_CENSUS_SLOT in required_slots(card, model_dir=model_dir)
    assert f"{ROUTE_CENSUS_SLOT}: UNFILLED" in verify(
        card, model_dir=model_dir)


def test_a_non_tessera_artifact_owes_no_route_census(tmp_path):
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard import (
        build_shipcard,
        load_shipcard,
        required_slots,
        write_shipcard,
    )

    model_dir = tmp_path / "exported"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    card = build_shipcard(model_dir)
    write_shipcard(model_dir / "shipcard.json", card)
    assert ROUTE_CENSUS_SLOT not in required_slots(
        load_shipcard(model_dir / "shipcard.json"), model_dir=model_dir)


def test_a_tessera_artifact_owes_a_census_without_a_lane_hint(tmp_path):
    """Erasing a card's lane hint cannot erase the artifact's obligations."""
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard import (
        build_shipcard,
        load_shipcard,
        required_slots,
        verify,
        write_shipcard,
    )

    model_dir = tmp_path / "exported"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(
        {"model_type": "qwen3",
         "quantization_config": {"quant_method": "tessera"}}))
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    card = build_shipcard(model_dir)
    card.pop('lane')
    write_shipcard(model_dir / "shipcard.json", card)
    loaded = load_shipcard(model_dir / "shipcard.json")
    assert "lane" not in loaded
    assert ROUTE_CENSUS_SLOT in required_slots(loaded, model_dir=model_dir)
    assert f"{ROUTE_CENSUS_SLOT}: UNFILLED" in verify(loaded, model_dir=model_dir)


def test_a_passed_flag_on_substitute_records_does_not_verify(tmp_path, monkeypatch):
    """The replay reads the carried records, not the carried boolean: a
    `passed=true` stamped over a substitute-decoder serve still refuses."""
    from prismaquant.shipcard import (
        compute_model_sha,
        fill_slot,
        load_shipcard,
        verify,
    )
    from prismaquant.tessera_shipcard import (
        ROUTE_CENSUS_SLOT,
        make_route_census_record,
    )

    _no_runtime_installed(monkeypatch)
    model_dir = _tessera_card(tmp_path)
    substitutes = _substitutes()
    record = make_route_census_record(
        make_record=make_record,
        tool="test",
        model_sha=compute_model_sha(model_dir),
        priced_routes=["TESSERA_NVFP4"],
        route_records=[{"route": "TESSERA_NVFP4",
                        "decoder": substitutes[0], "count": 128}],
        substitute_decoders=substitutes,
    )
    record["passed"] = True
    path = model_dir / "shipcard.json"
    fill_slot(path, ROUTE_CENSUS_SLOT, record)
    problems = verify(load_shipcard(path), model_dir=model_dir)
    assert any(p.startswith(f"{ROUTE_CENSUS_SLOT}:") and "substitute" in p
               for p in problems), problems


def test_a_native_census_receipt_closes_the_slot(tmp_path, monkeypatch):
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard import (
        fill_slot,
        load_shipcard,
        verify,
    )

    _no_runtime_installed(monkeypatch)
    model_dir = _tessera_card(tmp_path)
    path = model_dir / "shipcard.json"
    fill_slot(path, ROUTE_CENSUS_SLOT, _passing_census_record(model_dir))
    problems = verify(load_shipcard(path), model_dir=model_dir)
    assert not [p for p in problems
                if p.startswith(f"{ROUTE_CENSUS_SLOT}:")], problems


def test_the_current_scoped_table_refuses_a_flat_legacy_receipt_by_name(tmp_path, monkeypatch):
    """The same passing flat receipt, verified where the pinned runtime is
    installed: the current cells cannot attest rows that never recorded an
    image, mode or residency, and the refusal names the schema that refused
    rather than a version typed into the message.  This gate was dead while
    the pin packaged a v4 table; it is live at the pin this branch carries.
    """
    from prismaquant import tessera_route_receipt as receipt
    from prismaquant.lane_eligibility import SCOPED_LANE_SCHEMAS
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard import (
        fill_slot,
        load_shipcard,
        verify,
    )

    table, _formats = receipt._current_scoped_contract()
    assert table.schema in SCOPED_LANE_SCHEMAS, (
        "the packaged contract no longer carries the scoped schema; this "
        "test needs the pinned table, not a stand-in")
    model_dir = _tessera_card(tmp_path)
    path = model_dir / "shipcard.json"
    # Filled where a flat receipt can still be filled (no runtime installed;
    # fill applies the same rule, #214), then carried to a box that has one.
    with monkeypatch.context() as standing_down:
        _no_runtime_installed(standing_down)
        fill_slot(path, ROUTE_CENSUS_SLOT, _passing_census_record(model_dir))
    problems = [p for p in verify(load_shipcard(path), model_dir=model_dir)
                if p.startswith(f"{ROUTE_CENSUS_SLOT}:")]
    assert problems == [
        f"{ROUTE_CENSUS_SLOT}: current {table.schema} cells "
        "cannot attest an unbound legacy flat census; a serve on this runtime "
        "is received as route_census/2 with its binding"], problems
    assert "v5" not in problems[0]


def test_fill_applies_the_same_flat_census_rule_as_verify(tmp_path, monkeypatch):
    """RobTand/prismaquant#214: one rule, one home.

    Filling `route.census` from a flat legacy row array on a box whose pinned
    runtime publishes the scoped table must refuse at fill time, by name, with
    the text `verify` prints for the same rows -- a producer that says
    `passed=True` and a verifier that then refuses on the same box are two
    homes for one decision.  Where no `tessera` is installed the flat rows
    stay fillable, as before.
    """
    from prismaquant import tessera_route_receipt as receipt
    from prismaquant.lane_eligibility import SCOPED_LANE_SCHEMAS
    from prismaquant.shipcard import compute_model_sha
    from prismaquant.tessera_shipcard import (
        ROUTE_CENSUS_SLOT,
        make_route_census_record,
    )
    from prismaquant.shipcard_cli import main as shipcard_cli

    table, _formats = receipt._current_scoped_contract()
    assert table.schema in SCOPED_LANE_SCHEMAS
    model_dir = _tessera_card(tmp_path)
    expected = (f"current {table.schema} cells cannot attest "
                "an unbound legacy flat census; a serve on this runtime is "
                "received as route_census/2 with its binding")

    with pytest.raises(receipt.TesseraRouteReceiptError) as refused:
        make_route_census_record(
            make_record=make_record,
            tool="test", model_sha=compute_model_sha(model_dir),
            priced_routes=["TESSERA_NVFP4"],
            route_records=_native_records("TESSERA_NVFP4"),
            substitute_decoders=_substitutes())
    assert str(refused.value) == expected

    census = tmp_path / "census.json"
    census.write_text(json.dumps(_native_records("TESSERA_NVFP4")))
    assert shipcard_cli([
        "fill-route-census", str(model_dir / "shipcard.json"),
        "--census", str(census), "--priced-route", "TESSERA_NVFP4",
        "--substitute-decoder", _substitutes()[0], "--model-dir", str(model_dir),
    ]) == 2
    from prismaquant.shipcard import load_shipcard
    assert load_shipcard(model_dir / "shipcard.json")["slots"][ROUTE_CENSUS_SLOT] is None

    # The one world the flat rows are still fillable in: no runtime installed.
    _no_runtime_installed(monkeypatch)
    record = make_route_census_record(
        make_record=make_record,
        tool="test", model_sha=compute_model_sha(model_dir),
        priced_routes=["TESSERA_NVFP4"],
        route_records=_native_records("TESSERA_NVFP4"),
        substitute_decoders=_substitutes())
    assert record["passed"] is True


def test_fill_route_census_cli_closes_the_slot_from_files(tmp_path, monkeypatch):
    from prismaquant.shipcard import load_shipcard, verify
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard_cli import main as shipcard_cli

    _no_runtime_installed(monkeypatch)
    model_dir = _tessera_card(tmp_path)
    census = tmp_path / "census.json"
    census.write_text(json.dumps(_native_records("TESSERA_NVFP4")))
    assert shipcard_cli([
        "fill-route-census", str(model_dir / "shipcard.json"),
        "--census", str(census),
        "--priced-route", "TESSERA_NVFP4",
        "--substitute-decoder", _substitutes()[0],
        "--model-dir", str(model_dir),
    ]) == 0
    card = load_shipcard(model_dir / "shipcard.json")
    assert card["slots"][ROUTE_CENSUS_SLOT]["passed"] is True
    problems = verify(card, model_dir=model_dir)
    assert not [p for p in problems
                if p.startswith(f"{ROUTE_CENSUS_SLOT}:")], problems


def test_fill_route_census_cli_refuses_a_decoder_less_census(tmp_path):
    from prismaquant.shipcard import load_shipcard
    from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT
    from prismaquant.shipcard_cli import main as shipcard_cli

    model_dir = _tessera_card(tmp_path)
    census = tmp_path / "census.json"
    census.write_text(json.dumps([{"route": "TESSERA_NVFP4", "count": 3}]))
    assert shipcard_cli([
        "fill-route-census", str(model_dir / "shipcard.json"),
        "--census", str(census),
        "--priced-route", "TESSERA_NVFP4",
        "--substitute-decoder", _substitutes()[0],
        "--model-dir", str(model_dir),
    ]) == 2
    assert load_shipcard(
        model_dir / "shipcard.json")["slots"][ROUTE_CENSUS_SLOT] is None


@pytest.mark.parametrize("raw", [b"[]", b"null", b'"text"', None], ids=repr)
def test_scoped_contract_checks_the_pin_before_the_parse(tmp_path, monkeypatch, raw):
    """#6118: unpinned or unreadable bytes are a structured pin refusal."""
    from prismaquant import tessera_route_receipt as receipt
    from prismaquant import tessera_runtime_contract as trc

    contract = tmp_path / "runtime_contract.json"
    if raw is not None:
        contract.write_bytes(raw)
    monkeypatch.setattr(trc, "contract_path", lambda: contract)
    with pytest.raises(ValueError) as refused:
        receipt._current_scoped_contract()
    assert type(refused.value).__name__ == "TesseraServingRuntimePinError"
