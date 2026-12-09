"""Check the pinned fused lanes and the v44 and v45 routed predicates."""
from prismaquant import tessera_wire_plan
import dataclasses
import json
from types import SimpleNamespace

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_runtime_contract as contract

FIELD = "column_rates_routed_moe"
E4M3 = "TESSERA_E4M3_K1"
E4M3_RATE = 1024
GATED_CARRIER = "tessera_e4m3_k1_routed_moe_sm121_decode_resident"
FUSED_LANES = ("tessera_routed_fused_e4m3", "tessera_routed_fused_value",
               "tessera_routed_fused_mma_e4m3", "tessera_routed_fused_e2m1")
COMPACT_E4M3 = ("tessera.native_window_moe.NativeWindowMoE.__call__",
                "native_window_moe_compact")
FUSED_E4M3 = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__",
              "native_routed_window_classes")
FUSED_E4M3_V44 = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__",
                  "native_routed_fused_window")
FUSED_LANE = FUSED_LANES[0]
ROUTED_RATES = [1, 2, 3, 4, 5, 6, 7, 8]
ALL_RATES = [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.fixture(scope="module")
def contract_bytes():
    return contract.contract_path().read_bytes()


@pytest.fixture
def payload(contract_bytes):
    return json.loads(contract_bytes)


def _row(payload, name):
    return {row["module_name_prefix"]: row for row in payload["native_extensions"]}[name]


def _table(payload):
    return lane._parse_table(payload["lane_eligibility"], payload["formats"],
                             "", "", "x", native_extensions=payload["native_extensions"])


def _v44(payload):
    """Give the fused lanes v44's predicate with base rate 4 and no routed set."""
    for name in FUSED_LANES:
        requires = _row(payload, name)["lane"]["requires"]
        requires.pop(FIELD)
        requires["column_rates"] = [4]
    _row(payload, FUSED_LANE)["lane"]["decoder"] = FUSED_E4M3_V44[1]
    block = payload["lane_eligibility"]
    block["cells"] = [cell for cell in block["cells"] if cell["platform"] == "sm_121"
                      and not cell["runtime"].get("exact_image_only")]
    payload["native_extensions"] = [
        row for row in payload["native_extensions"]
        if row["module_name_prefix"] != FUSED_LANES[2]
        and not row["module_name_prefix"].startswith("tessera_rdna_")]
    for cell in block["cells"]:
        cell["executes"] = [launch for launch in cell["executes"]
                            if launch["decoder"] != "native_routed_fused_window_e4m3mma"]
    return payload


def _plan_at_rate(monkeypatch, rate):
    """The real planned facts (structure plumbing included) with the rate set
    the render would plan pinned to ``{rate}``."""
    real = tessera_wire_plan.planned_wire_facts

    def planned(family, rung, **kw):
        facts = dict(real(family, rung, **kw))
        facts["rates"] = (rate,)
        return facts

    monkeypatch.setattr(tessera_wire_plan, "planned_wire_facts", planned)


def _fused_only_cell_and_lanes(payload):
    cells = {cell["id"]: cell for cell in payload["lane_eligibility"]["cells"]}
    cells[GATED_CARRIER]["executes"] = [{"symbol": FUSED_E4M3[0], "decoder": FUSED_E4M3[1]}]
    table = _table(payload)
    return next(cell for cell in table.cells if cell.id == GATED_CARRIER), table.lanes


def test_the_pinned_fused_lanes_publish_the_field(payload):
    assert FIELD in lane.LANE_REQUIREMENT_FIELDS
    assert FIELD in lane.LANE_REQUIREMENT_LISTS
    table = _table(payload)
    for name in FUSED_LANES:
        claim = next(c for c in table.lanes if c.extension == name)
        assert claim.requires[FIELD] == tuple(ROUTED_RATES)
        expected = _row(payload, name)["lane"]["requires"]["column_rates"]
        assert claim.requires["column_rates"] == tuple(expected)


@pytest.mark.parametrize("routed,base,needle", [
    ([1, 2, 9], ALL_RATES, "column_rates"),          # not a subset
    (ROUTED_RATES, None, "column_rates"),            # no column_rates to narrow
    ([6, 5, 4], ALL_RATES, "ascending"),             # the list grammar still holds
])
def test_the_field_is_held_to_a_subset_of_column_rates(payload, routed, base, needle):
    requires = _row(payload, FUSED_LANE)["lane"]["requires"]
    requires[FIELD] = list(routed)
    if base is None:
        del requires["column_rates"]
    with pytest.raises(lane.LaneEligibilityError, match=needle) as info:
        _table(payload)
    assert FIELD in str(info.value) or needle == "ascending"


def _v45_routed_limit(payload):
    _row(payload, FUSED_LANE)["lane"]["requires"][FIELD] = [1, 2, 3, 4, 5, 6]
    return payload


@pytest.mark.parametrize("rate", [7, 8])
def test_current_v56_routed_rate_widening_is_explicit(payload, monkeypatch, rate):
    _plan_at_rate(monkeypatch, rate)
    cell, lanes = _fused_only_cell_and_lanes(payload)
    assert lane.cell_lane_admits(cell, E4M3_RATE, lanes) == (True, "")


def test_a_routed_unit_at_rate_7_is_refused_with_the_field_named(payload, monkeypatch):
    _plan_at_rate(monkeypatch, 7)
    cell, lanes = _fused_only_cell_and_lanes(_v45_routed_limit(payload))
    assert cell.structure == "routed_moe"
    admits, why = lane.cell_lane_admits(cell, E4M3_RATE, lanes)
    assert not admits
    assert FIELD in why and "[7]" in why and "no compact serving fallback" in why, why


def test_the_same_rung_as_a_dense_unit_passes(payload, monkeypatch):
    _plan_at_rate(monkeypatch, 7)
    cell, lanes = _fused_only_cell_and_lanes(_v45_routed_limit(payload))
    dense = dataclasses.replace(cell, structure="dense")
    assert lane.cell_lane_admits(dense, E4M3_RATE, lanes) == (True, "")
    # ... and a routed unit inside the routed set passes too: the refusal is
    # the rate, not the lane.
    _plan_at_rate(monkeypatch, 6)
    assert lane.cell_lane_admits(cell, E4M3_RATE, lanes) == (True, "")


def test_a_unit_with_no_structure_fact_is_refused_by_name(payload, monkeypatch):
    _plan_at_rate(monkeypatch, 4)
    cell, lanes = _fused_only_cell_and_lanes(payload)
    bare = SimpleNamespace(id=cell.id, family=cell.family, executes=cell.executes)
    admits, why = lane.cell_lane_admits(bare, E4M3_RATE, lanes)
    assert not admits
    assert FIELD in why and "structure" in why, why


def test_planned_wire_facts_states_structure_only_when_told():
    assert "structure" not in tessera_wire_plan.planned_wire_facts(E4M3, E4M3_RATE)
    for structure in ("dense", "routed_moe"):
        assert tessera_wire_plan.planned_wire_facts(
            E4M3, E4M3_RATE, structure=structure)["structure"] == structure
    with pytest.raises(ValueError, match="structure"):
        tessera_wire_plan.planned_wire_facts(E4M3, E4M3_RATE, structure="sparse")


def test_a_v44_shaped_table_still_reads_and_decides_as_v44_did(payload):
    """The real decision core on the pinned table with its fused lanes rewound
    to v44's predicate: no lane carries the field, the cells parse, and the
    routed E4M3 cell makes the fused launch at q1024 only.  The structure fact
    the gate states is read by no requirement of a v44-shaped lane."""
    table = _table(_v44(payload))
    for claim in table.lanes:
        assert FIELD not in (claim.requires or {})
    cell = next(cell for cell in table.cells if cell.id == GATED_CARRIER)
    for rung, want in ((1024, {COMPACT_E4M3, FUSED_E4M3_V44}), (896, {COMPACT_E4M3})):
        admits, why, launches = lane.cell_rung_launches(cell, rung, table.lanes)
        assert admits, why
        assert set(launches) == want, (rung, launches)
