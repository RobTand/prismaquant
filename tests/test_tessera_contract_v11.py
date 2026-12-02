"""V11 rule coverage uses the reviewed pin and retains independent refusals."""
import hashlib
import json
from pathlib import Path

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_runtime_contract as runtime
from prismaquant import tessera_serving_runtime_pin as pin


def _parse(payload):
    return runtime._parse(payload, commit="fixture", sha="fixture", path="fixture")


def test_active_answer_matches_the_installed_contract():
    payload = json.loads(runtime.contract_path().read_bytes())
    assert runtime._answer_drift(runtime.TESSERA_DEV_PIN_ANSWER,
                                runtime.contract_answer(_parse(payload))) == []


@pytest.fixture(scope="module")
def payload_bytes():
    payload = json.loads((Path(__file__).parent / "fixtures/shape_runtime_contract_v60.json").read_bytes())
    for family in payload["formats"]:
        family.pop("allowable_rungs", None)
    payload["lane_eligibility"]["schema"] = "tessera.lane-eligibility.v11"
    row = next(e for e in payload["formats"] if e["family"] == "TESSERA_E4M3_K1")
    row["allowable_rungs"] = {
        "rule": "window_rate_set", "code_arity": 1,
        "range_q256": [256, 2048], "step_q256": 1,
        "run_tables": sorted([[r] for r in range(1, 9)] + [[r, r+1] for r in range(1, 8)]),
        "excluded_run_tables": [], "excluded_q256": [],
        "wire": {k: v for k, v in row["attested_wire"][0].items() if k != "q256"},
        "evidence": ["docs/measurements/fixture.json"],
    }
    for cell in payload["lane_eligibility"]["cells"]:
        if cell["family"] == row["family"]:
            cell["run_tables"] = sorted({tuple([q//256] if q%256 == 0 else [q//256, q//256+1])
                                          for q in cell["rungs_q256"]})
            cell["run_tables"] = [list(t) for t in cell["run_tables"]]
        else:
            cell["run_tables"] = []
    return json.dumps(payload).encode()


@pytest.fixture
def payload(payload_bytes):
    return json.loads(payload_bytes)


def _row(payload, family="TESSERA_E4M3_K1"):
    return next(e for e in payload["formats"] if e["family"] == family)


@pytest.fixture
def window_k2_payload(payload):
    row = _row(payload, "TESSERA_E2M1_K2")
    wire = {"body": "window", "span": 1, "plane": "lut16", "window_bits": 14,
            "seed": 0, "sigma": None, "channel_sigma": None}
    row.update(reader_rate_range_q256=[128, 1024], reader_rate_step_q256=1,
               attested_wire=[{"q256": 896, **wire}])
    row["allowable_rungs"] = {
        "rule": "window_rate_set", "code_arity": 2,
        "range_q256": [128, 1024], "step_q256": 1,
        "run_tables": sorted([[r] for r in range(1, 9)] + [[r, r+1] for r in range(1, 8)]),
        "excluded_run_tables": [], "excluded_q256": [], "wire": wire,
        "evidence": ["docs/measurements/fixture.json"],
    }
    for cell in payload["lane_eligibility"]["cells"]:
        if cell["family"] == row["family"]:
            cell["run_tables"] = [[7]]
            symbol, decoder = {
                "dense": ("dense_forward_quantized", "native_fused_window_dense_e2m1"),
                "routed_moe": ("FusedRoutedE2M1MoE.__call__", "native_routed_fused_window_e2m1"),
            }[cell["structure"]]
            cell["executes"] = [{"symbol": f"tessera.routed_fused_e2m1.{symbol}", "decoder": decoder}]
    return payload


def test_v11_arity_two_window_keeps_census_and_serving_scope(window_k2_payload):
    parsed = _parse(window_k2_payload)
    family = "TESSERA_E2M1_K2"
    cells = [cell for cell in parsed.cells if cell.family == family]
    assert len(cells) == 4
    assert parsed.native_cells(family, 896) == ()
    for cell in cells:
        assert cell.run_tables == ((7,),)
        assert cell.covered_rungs_q256 == (896,)
        assert cell.evidence.grade == "route_only"
        eager = lane.ServingContext(cell.platform, cell.structure, cell.residency_modes[0],
                                    cell.runtime_image, "eager")
        assert cell in parsed.native_cells(family, 896, serving_context=eager)
        compiled = lane.ServingContext(cell.platform, cell.structure, cell.residency_modes[0],
                                       cell.runtime_image, "compiled")
        assert parsed.native_cells(family, 896, serving_context=compiled) == ()


@pytest.mark.parametrize("wire_change,match", [
    ({"body": "tcq", "span": 2, "window_bits": 0}, "census stamp"),
    ({"seed": 237}, "census stamp"),
    ({"seed": False}, "wire stamp"),
    ({"sigma": True}, "wire stamp"),
    ({"channel_sigma": False}, "wire stamp"),
    ({"plane": "channel"}, "wire stamp"),
    ({"span": 2}, "wire stamp"),
    ({"span": True}, "wire stamp"),
    ({"body": "tcq"}, "wire stamp"),
    ({"window_bits": 0}, "wire stamp"),
    ({"window_bits": True}, "wire stamp"),
])
def test_v11_arity_two_window_refuses_invalid_or_mismatched_wire(wire_change, match, window_k2_payload):
    _row(window_k2_payload, "TESSERA_E2M1_K2")["allowable_rungs"]["wire"].update(wire_change)
    with pytest.raises(runtime.TesseraContractError, match=match):
        _parse(window_k2_payload)


@pytest.mark.parametrize("census_change", [
    {"span": True},
    {"seed": False},
    {"sigma": True},
    {"channel_sigma": False},
])
def test_v11_arity_two_window_refuses_boolean_census_stamp(census_change, window_k2_payload):
    _row(window_k2_payload, "TESSERA_E2M1_K2")["attested_wire"][0].update(census_change)
    with pytest.raises(runtime.TesseraContractError, match="census stamp"):
        _parse(window_k2_payload)


def test_v11_preserves_census_and_derives_only_censused_tables(payload):
    parsed = _parse(payload)
    for raw, cell in zip(payload["lane_eligibility"]["cells"], parsed.cells):
        census = set(raw["rungs_q256"])
        assert set(cell.rungs_q256) == census
        if cell.family != "TESSERA_E4M3_K1":
            assert not cell.covered_rungs_q256
            continue
        tables = {tuple(t) for t in raw["run_tables"]}
        for q in range(255, 2050):
            table = (q//256,) if q%256 == 0 else (q//256, q//256+1)
            assert cell.covers_rate(q) == (q in census or 256 <= q <= 2048 and table in tables)


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r.update(rule="unknown_rule"), "unknown allowable"),
    (lambda r: r.update(code_arity=2), "code_arity"),
    (lambda r: r.update(range_q256=[255, 2048]), "reader grid"),
    (lambda r: r.update(step_q256=0), "step_q256"),
    (lambda r: r.update(run_tables=[[1, 3]]), "invalid run table"),
    (lambda r: r.update(run_tables=[[2], [1]]), "ascending"),
    (lambda r: r.update(excluded_run_tables=[[1]]), "both allowed"),
    (lambda r: r.update(excluded_q256=[255]), "outside the rule"),
    (lambda r: r.update(evidence=["../receipt.json"]), "repository path"),
    (lambda r: r["wire"].update(plane="lut16"), "wire stamp"),
    (lambda r: r["wire"].update(seed=237), "census stamp"),
])
def test_v11_refuses_malformed_or_ununderstood_rule(mutation, match, payload):
    mutation(_row(payload)["allowable_rungs"])
    with pytest.raises(runtime.TesseraContractError, match=match):
        _parse(payload)


def test_v11_cell_cannot_claim_an_uncensused_run_table(payload):
    cell = next(c for c in payload["lane_eligibility"]["cells"]
                if c["family"] == "TESSERA_E4M3_K1")
    cell["run_tables"] = []
    with pytest.raises(runtime.TesseraContractError, match="allowable census"):
        _parse(payload)


@pytest.mark.parametrize("rungs", [None, [], [True], [[896]], [896, 896]])
def test_v11_malformed_census_is_a_named_refusal(rungs, payload):
    payload["lane_eligibility"]["cells"][0]["rungs_q256"] = rungs
    with pytest.raises(runtime.TesseraContractError, match="rungs_q256"):
        _parse(payload)


def test_v11_does_not_remove_the_plugin_requirement(payload):
    del payload["lane_eligibility"]["cells"][0]["requires_plugin"]
    with pytest.raises(runtime.TesseraContractError, match="requires_plugin"):
        _parse(payload)


def test_v11_exclusions_change_coverage_and_reviewed_answer(payload):
    before = _parse(payload)
    _row(payload)["allowable_rungs"]["excluded_q256"] = [897]
    after = _parse(payload)
    assert any(c.covers_rate(897) for c in before.cells if c.family == "TESSERA_E4M3_K1")
    assert not any(c.covers_rate(897) for c in after.cells if c.family == "TESSERA_E4M3_K1")
    assert runtime._answer_drift(runtime.contract_answer(before), runtime.contract_answer(after))
    assert runtime._answer_drift(runtime.TESSERA_DEV_PIN_ANSWER, runtime.contract_answer(before))


def test_v11_coverage_keeps_exact_context_and_compiled_refusal(payload):
    parsed = _parse(payload)
    assert parsed.native_cells("TESSERA_E4M3_K1", 897) == ()
    cell = next(c for c in parsed.cells if c.family == "TESSERA_E4M3_K1" and c.covers_rate(897))
    compiled = lane.ServingContext(cell.platform, cell.structure, cell.residency_modes[0],
                                   cell.runtime_image, "compiled")
    assert parsed.native_cells(cell.family, 897, serving_context=compiled) == ()


def test_v11_still_refuses_a_foreign_installed_contract(payload):
    candidate = _parse(payload)
    tracked = pin.load_tessera_serving_runtime_pin()
    assert tracked.commit == runtime.TESSERA_DEV_PIN_COMMIT
    with pytest.raises(pin.TesseraServingRuntimePinError):
        pin.require_exact_tessera_runtime_pin(tracked, installed_contract_sha256="0"*64)
    assert candidate.lane_schema == "tessera.lane-eligibility.v11"


def test_installed_package_scope_matches_the_reviewed_answer():
    raw = runtime.contract_path().read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pin.TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256
    parsed = _parse(json.loads(raw))
    assert {c.id for c in parsed.cells} == {
        row[0] for row in runtime.TESSERA_DEV_PIN_ANSWER["cells"]}
    assert all("compiled" not in c.execution_modes for c in parsed.cells)
    assert all(c.requires_plugin == pin.TESSERA_SERVING_PLUGIN_NAME for c in parsed.cells)
    assert runtime._answer_drift(runtime.TESSERA_DEV_PIN_ANSWER, runtime.contract_answer(parsed)) == []
