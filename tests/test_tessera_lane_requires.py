"""Check the published requirements for each Tessera decoder lane.

The loader can refuse weights that violate ``native_extensions[].lane.requires``.
PrismaQuant derives wire facts from its encoder recipe and decoration settings
and calls Tessera's decision function. The menu, development contract and
per-unit export use the same gate.

The pinned table supplies the fused routed cells and their admitted plans.
Synthetic cells exercise refusal when a decoder has no compact fallback.
"""
from prismaquant import tessera_wire_plan
import copy
import dataclasses
from functools import cache
import hashlib
import json
from types import SimpleNamespace

from tests.tessera_metadata_fixture import install_metadata
import pytest
import torch
from lane_table_fixtures import set_cell_census

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_render as render
from prismaquant import tessera_runtime_contract as contract


WINDOW_LANE = "tessera_window_gemv"
E4M3 = "TESSERA_E4M3_K1"
E4M3_NAME = "TESSERA_E4M3_K1_R1024"
E4M3_RATE = 1024
BF16 = "TESSERA_BF16_K1"
BF16_NAME = "TESSERA_BF16_K1_R1792"
BF16_RATE = 1792
#: From the v31 withdrawals to contract v41 no pinned cell launched through
#: an extension; since v42 the four window routed cells launch through the
#: fused routed lane beside the compact adapter.  The lane-ONLY shape the
#: tests below need is SYNTHESISED two ways: a carrier whose plan passes (the
#: routed E4M3 decode cell claiming the window lane at rate 4) and a claimer
#: whose plan refuses (the dense E2M1 decode cell claiming it at rate 7).
GATED_CARRIER = "tessera_e4m3_k1_routed_moe_sm121_decode_resident"
CLAIMING = "tessera_e2m1_k2_dense_sm121_decode_resident"
CLAIMING_BATCH = "tessera_e2m1_k2_dense_sm121_batch_resident"
CLAIMING_FAMILY = "TESSERA_E2M1_K2"
CLAIMING_NAME = "TESSERA_E2M1_K2_R896"
CLAIMING_RATE = 896
WINDOW_LAUNCH = {"symbol": "tessera_window_gemv::gemv", "decoder": "window_gemv"}
#: The current routed extension lanes, including E4M3 MMA and Order 6C regdirect T=2.
FUSED_LANES = ("tessera_routed_fused_e4m3", "tessera_routed_fused_value",
               "tessera_routed_fused_mma_e4m3", "tessera_routed_fused_e2m1")
REGDIRECT_LANE = "tessera_regdirect_routed"
TWO_TERM_FP8_QUANT_LANE = "tessera_two_term_fp8_quant"
RDNA_LANES = ("tessera_rdna_regdirect_a4_", "tessera_rdna_regdirect_bf16_",
              "tessera_rdna_regdirect_e4m3_")
#: Exact routed cells whose declared launches invoke a ``FUSED_LANES``
#: extension decoder (IMG-G routed E4M3, routed E2M1, and IMG-N routed BF16/E4M3
#: under contract v85's ``native_routed_window_classes*`` lane decoders).
FUSED_ROUTED_CELLS = frozenset({
    "tessera_e4m3_k1_routed_moe_sm121_decode_resident",
    "tessera_e4m3_k1_routed_moe_sm121_batch_resident",
    "tessera_e2m1_k2_routed_moe_sm121_decode_resident",
    "tessera_e2m1_k2_routed_moe_sm121_batch_resident",
    "tessera_bf16_k1_routed_moe_sm121_decode_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
    "tessera_bf16_k1_routed_moe_sm121_batch_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
    "tessera_e4m3_k1_routed_moe_sm121_decode_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
    "tessera_e4m3_k1_routed_moe_sm121_batch_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
})
COMPACT_E4M3 = ("tessera.native_window_moe.NativeWindowMoE.__call__",
                "native_window_moe_compact")
FUSED_E4M3 = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__",
              "native_routed_fused_window")
FUSED_MMA_E4M3 = (FUSED_E4M3[0], "native_routed_fused_window_e4m3mma")
CLASSES_E4M3 = (FUSED_E4M3[0], "native_routed_window_classes_e4m3mma")
#: Contract v34's dense window-GEMM launch, verbatim: a qualified symbol
#: that is NOT an extension launch -- no native_extensions row declares
#: `tessera`, and no lane serves `native_window_gemm`.
IN_PLUGIN_LAUNCH = {"symbol": "tessera::window_gemm_dense",
                    "decoder": "native_window_gemm"}


def _claiming_lane(payload):
    """A copy of the pinned payload whose dense E2M1 decode cell claims the
    window-GEMV lane: rung 896 plans rate 7, which the predicate refuses, so
    the cell is a claim the lane will not honour."""
    moved = copy.deepcopy(payload)
    _cell(moved, CLAIMING)["executes"] = [WINDOW_LAUNCH]
    return moved


def _gated_carrier(payload):
    """A copy whose routed E4M3 decode cell claims the window lane at a rung
    whose plan (rate 4) PASSES the predicate -- the shape the streamed E4M3
    cells were on the pre-v31 table.

    The rung is set to q1024 because the window-GEMV lane's published
    ``column_rates`` are [1, 2, 4] and q896 plans rate 3.5, which that lane
    refuses. That refusal applies ONLY to a cell that launches through
    ``window_gemv`` and nothing else. The shipped routed E4M3 cells launch
    through ``native_window_moe_compact`` and, since contract v42, the fused
    routed lane, which since v45 reads every rung they list, q896 included;
    see ``test_the_shipped_routed_e4m3_cells_make_both_launches_at_every_rung``,
    and ``test_a_refusing_lane_leaves_the_lane_free_launch_beside_it`` for a
    window-lane graft that still refuses q896."""
    moved = copy.deepcopy(payload)
    cell = _cell(moved, GATED_CARRIER)
    cell["executes"] = [WINDOW_LAUNCH]
    set_cell_census(moved, cell, [1024])
    return moved


def _raw() -> tuple[dict, str]:
    raw = contract.contract_path().read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


@pytest.fixture(scope="module")
def contract_bytes():
    return contract.contract_path().read_bytes()


@pytest.fixture
def payload(contract_bytes):
    return json.loads(contract_bytes)


def _table(payload):
    return lane._parse_table(payload["lane_eligibility"], payload["formats"],
                             "", "", "x", native_extensions=payload["native_extensions"])


@pytest.fixture
def table(payload):
    return _table(payload)


def _formats(payload):
    return {row["family"]: row for row in payload["formats"]}


def _row(payload, prefix):
    for row in payload["native_extensions"]:
        if row["module_name_prefix"] == prefix:
            return row
    raise AssertionError(f"the installed contract publishes no extension {prefix!r}")


def _cell(payload, cell_id):
    for cell in payload["lane_eligibility"]["cells"]:
        if cell["id"] == cell_id:
            return cell
    raise AssertionError(f"the installed contract publishes no cell {cell_id!r}")


def _parsed_cell(table, cell_id):
    for cell in table.cells:
        if cell.id == cell_id:
            return cell
    raise AssertionError(cell_id)


def _context(payload, cell_id, residency):
    cell = _cell(payload, cell_id)
    return lane.ServingContext(
        platform=cell["platform"], structure=cell["structure"], residency=residency,
        runtime_image=cell["runtime"]["image"],
        execution_mode=cell["runtime"]["execution_modes"][0])


def _canonical(requires):
    return {k: tuple(v) if isinstance(v, list) else v for k, v in requires.items()}


# ---------------------------------------------------------------------------
# The grammar
# ---------------------------------------------------------------------------
def test_the_installed_predicate_is_read_closed_at_tesseras_vocabulary(table, payload):
    claims = {claim.extension: claim for claim in table.lanes}
    assert set(claims) == {
        WINDOW_LANE, *FUSED_LANES, REGDIRECT_LANE, TWO_TERM_FP8_QUANT_LANE,
        *RDNA_LANES, "tessera_rdna_quant_", "tessera_mcw1_gather_",
    }
    for lane_name in (*FUSED_LANES, REGDIRECT_LANE, *RDNA_LANES):
        assert claims[lane_name].decoder == _row(payload, lane_name)["lane"]["decoder"]
        assert claims[lane_name].requires == _canonical(_row(payload, lane_name)["lane"]["requires"])
    # Contract v76's two_term_fp8_quant helper carries no ``requires`` predicate
    # of its own -- a live witness of the no-predicate branch on the pinned table.
    assert claims[TWO_TERM_FP8_QUANT_LANE].decoder == _row(payload, TWO_TERM_FP8_QUANT_LANE)["lane"]["decoder"]
    assert claims[TWO_TERM_FP8_QUANT_LANE].requires is None
    window = claims[WINDOW_LANE]
    assert window.decoder == _row(payload, WINDOW_LANE)["lane"]["decoder"]
    assert window.requires == _canonical(_row(payload, WINDOW_LANE)["lane"]["requires"])
    # Also verify moving a predicate-bearing lane to the no-``requires`` shape.
    bare = copy.deepcopy(payload)
    _row(bare, WINDOW_LANE)["lane"] = {"decoder": "window_gemv"}
    bare_claims = {claim.extension: claim for claim in _table(bare).lanes}
    assert bare_claims[WINDOW_LANE].requires is None
    # The vocabulary this reader closes is what the pinned lanes publish: the
    # window lane's names plus the fused routed lanes' structure-scoped
    # ``column_rates_routed_moe`` (Tessera v45, learned in PQ #1618, pinned in
    # PQ #1702).  A requirement a lane grows beyond that is refused by name
    # below, never skipped.
    published = set(window.requires)
    for lane_name in (*FUSED_LANES, REGDIRECT_LANE, *RDNA_LANES):
        published |= set(claims[lane_name].requires)
    assert "column_rates_routed_moe" in published
    assert set(lane.LANE_REQUIREMENT_FIELDS) == published
    assert table.provenance()["lanes"] == [
        claim.answer() | {"extension": claim.extension} for claim in table.lanes]


def test_a_table_is_not_readable_without_the_extension_table(payload):
    block, formats = payload["lane_eligibility"], payload["formats"]
    with pytest.raises(TypeError):
        lane._parse_table(block, formats, "", "", "x")
    # The synthetic lane-only carrier isolates a launch with no fallback.
    gated = _gated_carrier(payload)
    with pytest.raises(lane.LaneEligibilityError, match="native_extensions"):
        lane._parse_table(gated["lane_eligibility"], gated["formats"],
                          "", "", "x", native_extensions=None)


def test_a_table_whose_cells_launch_only_through_torch_needs_no_extension_table(payload):
    """The refusal above is about launches the reader cannot DECIDE. A table
    whose cells never launch through an extension -- every ``executes`` symbol
    a torch/vLLM path -- has no lane to decide and reads ``()`` lanes, as a
    v3 table does; the minimal contracts this repository's export-scope and
    route-receipt tests build are exactly that shape. Only a cell that names
    ``extension::symbol`` makes the missing table a refusal, and the refusal
    names the launch."""
    moved = copy.deepcopy(payload)
    for cell in moved["lane_eligibility"]["cells"]:
        cell["executes"] = [{"symbol": "torch.mm", "decoder": "torch_window"}]
    block, formats = moved["lane_eligibility"], moved["formats"]
    table = lane._parse_table(block, formats, "", "", "x", native_extensions=None)
    assert table.present and table.lanes == ()
    # The claiming copy isolates the exact extension launch in the refusal.
    gated = _claiming_lane(payload)
    with pytest.raises(lane.LaneEligibilityError, match="tessera_window_gemv::gemv"):
        lane._parse_table(gated["lane_eligibility"], gated["formats"],
                          "", "", "x", native_extensions=None)


def test_an_in_plugin_qualified_launch_is_not_an_extension_launch(payload):
    """A ``::``-qualified symbol is not by itself a launch through an extension.

    Tessera's contract v34 mints four dense cells on
    ``tessera::window_gemm_dense`` under decoder ``native_window_gemm`` and
    says, in the same changelog entry, that the launch "carries lane null
    because it is a launch, not an extension lane"; its ``native_extensions``
    still publishes the one ``tessera_window_gemv`` row and nothing else.
    (Tessera ``e42c0593d257c374315a4ace22db1907921337b0``,
    ``src/tessera/serving/runtime_contract.json``, sha256
    ``d37c9448a751feb3e65db1807a7dff1fbacc767a2ce419dfee70f458dbf03472``.)
    The reader used to read every prefix as an extension name and refuse the
    whole contract. Such a launch stands where ``torch._scaled_mm`` stands:
    the route's own path, no wire predicate to read.
    """
    moved = copy.deepcopy(payload)
    _cell(moved, CLAIMING)["executes"] = [IN_PLUGIN_LAUNCH]
    table = _table(moved)
    cell = _parsed_cell(table, CLAIMING)
    assert cell.executes == ((IN_PLUGIN_LAUNCH["symbol"],
                              IN_PLUGIN_LAUNCH["decoder"]),)
    assert lane.lane_claim_for_cell(cell, table.lanes) is None
    admits, why = lane.cell_lane_admits(cell, CLAIMING_RATE, table.lanes)
    assert admits and why == ""


def test_a_qualified_launch_under_a_lanes_decoder_must_name_its_extension(payload):
    """The guard the prefix rule really carried, on the field the gate keys on.

    A cell that takes a decoder some lane SERVES while naming an extension no
    row declares would be read by that lane at serve time and escape its
    predicate here. That is still refused, and the refusal names the cell, the
    launch, the decoder and the extension whose lane serves it."""
    moved = copy.deepcopy(payload)
    _cell(moved, CLAIMING)["executes"] = [
        {"symbol": "tessera::window_gemm_dense", "decoder": "window_gemv"}]
    with pytest.raises(lane.LaneEligibilityError) as refused:
        _table(moved)
    message = str(refused.value)
    for name in (CLAIMING, "tessera::window_gemm_dense", "window_gemv",
                 WINDOW_LANE, "tessera"):
        assert name in message, (name, message)


def test_a_launch_through_an_extension_under_another_decoder_is_refused(payload):
    """The unchanged leg: a symbol whose prefix IS a declared extension must
    carry that extension's decoder, or the cell would slip past the lane."""
    moved = copy.deepcopy(payload)
    _cell(moved, CLAIMING)["executes"] = [
        {"symbol": "tessera_window_gemv::gemv", "decoder": "native_window_gemm"}]
    with pytest.raises(lane.LaneEligibilityError) as refused:
        _table(moved)
    message = str(refused.value)
    for name in (CLAIMING, "tessera_window_gemv::gemv", "native_window_gemm",
                 "window_gemv"):
        assert name in message, (name, message)


def _mutate(payload, **changes):
    moved = copy.deepcopy(payload)
    block = _row(moved, WINDOW_LANE)["lane"]
    for key, value in changes.items():
        if key == "lane":
            _row(moved, WINDOW_LANE)["lane"] = value
        elif key.startswith("requires."):
            block["requires"][key.split(".", 1)[1]] = value
        elif key == "requires":
            block["requires"] = value
        else:
            block[key] = value
    return moved


@pytest.mark.parametrize("changes, names", [
    ({"requires.span": [2]}, ("span", "cannot decide")),
    ({"requires": {}}, ("requires", "empty")),
    ({"requires": [1, 2, 4]}, ("requires", "object")),
    ({"requires.column_rates": [4, 2, 1]}, ("column_rates", "ascending")),
    ({"requires.column_rates": [1, 1, 2]}, ("column_rates", "ascending")),
    ({"requires.window_bits": [0]}, ("window_bits", "positive")),
    ({"requires.grid_arities": []}, ("grid_arities", "non-empty")),
    ({"requires.release_overrides": "false"}, ("release_overrides", "JSON boolean")),
    ({"requires.rotation": ["two_sided"]}, ("rotation", "two_sided")),
    ({"requires.rotation": []}, ("rotation", "non-empty")),
    ({"requires.body": "trellis"}, ("body", "trellis")),
    ({"requires.plane": "lut"}, ("plane", "lut")),
    # An added field beside decoder/requires is read by nothing (#1548); the
    # producer forces a refusal by marking it must-understand.
    ({"kernel": "gemv", "must_understand": ["kernel"]}, ("must-understand", "kernel")),
    ({"lane": {"requires": {"column_rates": [4]}}}, ("missing field", "decoder")),
    ({"lane": "window_gemv"}, ("lane", "object")),
])
def test_a_predicate_this_reader_does_not_understand_is_refused_by_name(
        payload, changes, names):
    moved = _mutate(payload, **changes)
    with pytest.raises(lane.LaneEligibilityError) as refused:
        _table(moved)
    for name in names:
        assert name in str(refused.value), (name, str(refused.value))
    assert WINDOW_LANE in str(refused.value)


def test_the_development_contract_reads_the_same_grammar(payload):
    moved = _mutate(payload, **{"requires.span": [2]})
    with pytest.raises(contract.TesseraContractError, match="span"):
        contract._parse(moved, commit="fixture", sha="fixture", path="fixture")


# ---------------------------------------------------------------------------
# The facts: what this producer plans is what its encoder writes
# ---------------------------------------------------------------------------
PLANNED_CASES = pytest.mark.parametrize("name, family, rate", [
    (E4M3_NAME, E4M3, E4M3_RATE),
    (BF16_NAME, BF16, BF16_RATE),
])


@pytest.fixture(scope="module")
def encode_plan():
    @cache
    def encode(name):
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(4, 512, dtype=torch.bfloat16, generator=generator)
        unit, forests = render._encode_planned_unit(weight, name)
        return weight, unit, forests
    return encode


@PLANNED_CASES
def test_planned_wire_facts_are_the_facts_the_encoded_bytes_carry(name, family, rate, encode_plan):
    """Principle 8: the gate decides on the plan, the export writes the bytes,
    and the two must be one object.  Read the facts off a unit encoded by the
    render path itself, in Tessera's OWN byte-side vocabulary."""
    from tessera.decode import reconstruct_unit

    weight, unit, forests = copy.deepcopy(encode_plan(name))
    spec, _rung = render.parse_tessera_format_name(name)
    planned = tessera_wire_plan.planned_wire_facts(family, rate)
    assert set(unit.rates) == set(planned["rates"])
    assert unit.window_bits == planned["window_bits"]
    assert unit.body.name == planned["body"]
    assert unit.scale_plane.name == planned["plane"]
    assert unit.release_index.numel() == planned["release_overrides"]
    assert (unit.diagonals is not None) == planned["diagonals"]
    assert planned["start_state"] is False
    assert unit.rotation.name == planned["rotation"]
    assert tessera_wire_plan._grid_for(spec).arity == planned["grid_arity"]
    assert None not in planned.values()
    # And the render IS that unit's reconstruction, not a second encode.
    rendered = render.render_tessera_weight(weight, name)
    assert torch.equal(
        rendered, reconstruct_unit(unit, forests, render._tessera_export.DEFAULT_CODE)
        .to(dtype=weight.dtype))


@PLANNED_CASES
def test_planned_wire_facts_equal_the_producers_byte_derived_facts(name, family, rate, encode_plan):
    """Principle 14: the producer's own byte-side reader, where its serving
    package is installed beside the tests, derives exactly the planned facts
    from a unit the render path encoded."""
    scheme = pytest.importorskip("tessera.serving.scheme")
    unit = copy.deepcopy(encode_plan(name)[1])
    spec, _rung = render.parse_tessera_format_name(name)
    on_bytes = scheme.wire_facts_of_parsed(
        SimpleNamespace(unit=unit, grid=tessera_wire_plan._grid_for(spec)))
    planned = tessera_wire_plan.planned_wire_facts(family, rate)
    assert set(planned) == set(on_bytes)
    assert set(on_bytes["rates"]) == set(planned["rates"])
    for key in set(planned) - {"rates"}:
        assert planned[key] == on_bytes[key], key


def test_the_planned_facts_speak_the_decision_cores_whole_vocabulary(payload):
    """Every published requirement is decided on a fact this producer
    supplies: an 'was not read' refusal would mean the plan is silent on a
    condition the loader enforces."""
    from tessera.metadata import decide_lane_requirements

    requires = _row(payload, WINDOW_LANE)["lane"]["requires"]
    assert decide_lane_requirements(
        WINDOW_LANE, requires, tessera_wire_plan.planned_wire_facts(E4M3, E4M3_RATE)) == []
    refusals = decide_lane_requirements(
        WINDOW_LANE, requires, tessera_wire_plan.planned_wire_facts(BF16, BF16_RATE))
    assert refusals and all("was not read" not in line for line in refusals)
    assert all(line.startswith("column_rates") for line in refusals), refusals


def test_the_planned_decoration_is_the_render_decoration():
    """The constants the facts are read from are the constants the encoder
    is called with -- one home, by name."""
    planned = tessera_wire_plan.planned_wire_facts(E4M3, E4M3_RATE)
    assert planned["rotation"] == tessera_wire_plan.TESSERA_PLANNED_ROTATION.name
    assert planned["diagonals"] is tessera_wire_plan.TESSERA_PLANNED_DIAGONALS
    assert planned["release_overrides"] == tessera_wire_plan.TESSERA_PLANNED_RELEASE_OVERRIDES
    assert planned["start_state"] is False


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
def _assert_current_plan(cell, rung, table):
    admits, why = lane.cell_lane_admits(cell, rung, table.lanes)
    assert admits and why == "", (cell.id, why)


def test_the_pinned_lane_gated_cells_check_the_producer_plan(table):
    gated = [cell for cell in table.cells if lane.lane_claim_for_cell(cell, table.lanes)]
    assert {cell.id for cell in gated if cell.platform == "sm_121"
            and not cell.runtime_exact_image_only} == FUSED_ROUTED_CELLS
    assert len([cell for cell in gated if cell.platform == "gfx1201"]) == 16
    assert {(cell.family, cell.structure, cell.activation_contract, cell.regime)
            for cell in gated if cell.runtime_exact_image_only} == {
        (family, "routed_moe", operator, regime)
        for family, operator in (
            ("TESSERA_BF16_K1", "bf16_unquantized"),
            (E4M3, "e4m3_per_row_unfloored_t2"),
            (E4M3, "fp8_per_token_dynamic"),
            (CLAIMING_FAMILY, "e2m1_group16_ue4m3_static"),
        )
        for regime in ("batch", "decode")
    }
    for cell in table.cells:
        for rung in cell.rungs_q256:
            _assert_current_plan(cell, rung, table)


def test_lane_gated_cells_on_a_synthetic_table_check_the_producer_plan(payload):
    table = _table(_gated_carrier(payload))
    gated = {cell.id for cell in table.cells if cell.platform == "sm_121" and not cell.runtime_exact_image_only
             and lane.lane_claim_for_cell(cell, table.lanes) is not None}
    assert gated == {GATED_CARRIER} | FUSED_ROUTED_CELLS
    for cell_id in gated:
        cell = _parsed_cell(table, cell_id)
        for rung in cell.rungs_q256:
            _assert_current_plan(cell, rung, table)


def test_routed_e4m3_launches_keep_their_per_rung_scope(payload):
    """The class launch covers R768 only; the old launches keep their scope."""
    table = _table(payload)
    for cell_id in (GATED_CARRIER, GATED_CARRIER.replace("_decode_", "_batch_")):
        cell = _parsed_cell(table, cell_id)
        assert {768, 896, 1024} <= set(cell.rungs_q256)
        assert set(cell.executes) == {COMPACT_E4M3, FUSED_E4M3, FUSED_MMA_E4M3, CLASSES_E4M3}
        for rung in cell.rungs_q256:
            admits, why, launches = lane.cell_rung_launches(cell, rung, table.lanes)
            assert admits and why == "", (cell_id, rung, why)
            expected = ({CLASSES_E4M3} if rung == 768 else
                        {COMPACT_E4M3, FUSED_E4M3, FUSED_MMA_E4M3})
            assert set(launches) == expected, (cell_id, rung, launches)
    assert {claim.decoder for claim in table.lanes if claim.requires is not None} == {
        "window_gemv", "native_routed_window_classes", "native_routed_window_classes_bf16",
        "native_routed_window_classes_e4m3mma", "native_routed_fused_window_e2m1",
        "native_routed_regdirect_e4m3_t2", "native_rdna_regdirect_routed_bf16",
        "native_rdna_regdirect_routed_e4m3", "native_rdna_regdirect_routed_e2m1"}


def _lane_beside_compact(payload, rung):
    """The carrier launching through the window lane AND the compact adapter.

    The v42 shape on a synthesised lane: a lane-bearing launch beside a
    lane-free one in one cell, at one rung."""
    moved = _gated_carrier(payload)
    cell = _cell(moved, GATED_CARRIER)
    cell["executes"] = [WINDOW_LAUNCH, {"symbol": COMPACT_E4M3[0],
                                        "decoder": COMPACT_E4M3[1]}]
    set_cell_census(moved, cell, [rung])
    return moved


@pytest.mark.parametrize("rung", [896, 1024])
def test_a_refusing_lane_leaves_the_lane_free_launch_beside_it(payload, rung):
    """Where the lane refuses the plan, its launch is not made; the rest is.

    Regression for PQ #1274: the gate used to refuse the whole cell whenever
    the lane it launches through refused, which is right only while the
    lane launch is the cell's only launch (such a cell is still refused
    where its lane refuses; see
    ``test_a_cell_claiming_the_lane_for_a_rung_it_refuses_is_refused_by_name``).
    With a lane-free launch beside it, q896 admits on that launch and the
    route records it alone; q1024 admits on both.
    """
    table = _table(_lane_beside_compact(payload, rung))
    cell = _parsed_cell(table, GATED_CARRIER)
    window = (WINDOW_LAUNCH["symbol"], WINDOW_LAUNCH["decoder"])
    admits, why, launches = lane.cell_rung_launches(cell, rung, table.lanes)
    assert admits and why == "", why
    want = {window, COMPACT_E4M3} if rung == 1024 else {COMPACT_E4M3}
    assert set(launches) == want
    assert lane.cell_lane_admits(cell, rung, table.lanes) == (True, "")
    facts = lane.UnitStructuralFacts(
        qname="fixture.experts", format_name=f"{E4M3}_R{rung}",
        payload_family=E4M3, k=None, n_sub=None, rate_q256=rung,
        structure="routed_moe", role_split=False,
        in_features=4096, out_features=4096)
    route = lane.resolve_unit_route(
        facts, table, platform=cell.platform, residency="resident",
        runtime_image=cell.runtime_image, execution_mode="eager")
    decode = {r.regime: r for r in route.regimes}["decode"]
    assert decode.cell_id == GATED_CARRIER, route.as_dict()
    assert set(decode.executes) == want, route.as_dict()


def _claiming_bf16(payload):
    """The claiming shape on the surviving dense E2M1 pair: rung 896 plans
    rate 7 exactly as the withdrawn BF16 rung 1792 did, so the claim refuses
    for the same reason.  Kept under its historical name."""
    moved = copy.deepcopy(payload)
    _cell(moved, CLAIMING)["executes"] = [WINDOW_LAUNCH]
    return moved


def test_a_cell_claiming_the_lane_for_a_rung_it_refuses_is_refused_by_name(payload):
    moved = _claiming_bf16(payload)
    table = _table(moved)
    cell = _parsed_cell(table, CLAIMING)
    admits, why = lane.cell_lane_admits(cell, CLAIMING_RATE, table.lanes)
    assert not admits
    for name in (CLAIMING, WINDOW_LANE, "window_gemv", "column_rates", "[7]"):
        assert name in why, (name, why)
    # Sibling cell on the same family is untouched: refusal is per launch.
    batch = _parsed_cell(table, CLAIMING_BATCH)
    assert lane.cell_lane_admits(batch, CLAIMING_RATE, table.lanes) == (True, "")


def test_all_three_admission_legs_read_the_one_gate(payload, monkeypatch):
    moved = _claiming_bf16(payload)
    table, formats = _table(moved), _formats(moved)
    context = _context(moved, CLAIMING, "resident")

    # 1. The menu.
    install_metadata(monkeypatch, moved)

    assert render.tessera_attesting_cells(CLAIMING_NAME, serving_context=context) == ()
    verdict = render.tessera_lane_admission(CLAIMING_NAME, serving_context=context)
    admitted, reason = verdict.admitted, verdict.reason
    assert verdict.kind == "lane_requirements"
    assert not admitted
    assert "column_rates" in reason and CLAIMING in reason and WINDOW_LANE in reason
    assert not (render.tessera_lane_admission(CLAIMING_NAME, serving_context=context)).admitted

    # 2. The per-unit export gate names the cell AND the reason.
    facts = lane.UnitStructuralFacts(
        qname="fixture.weight", format_name=CLAIMING_NAME,
        payload_family=CLAIMING_FAMILY,
        k=None, n_sub=None, rate_q256=CLAIMING_RATE, structure="dense",
        role_split=False, in_features=1024, out_features=1024)
    route = lane.resolve_unit_route(
        facts, table, platform=context.platform, residency="resident",
        runtime_image=context.runtime_image, execution_mode=context.execution_mode)
    assert route.route_status == lane.ROUTE_STATUS_UNATTESTED
    decode = {r.regime: r for r in route.regimes}["decode"]
    assert decode.cell_id == CLAIMING
    assert "column_rates" in decode.detail

    # 3. The development contract.
    parsed = contract._parse(moved, commit="fixture", sha="fixture", path="fixture")
    assert parsed.native_cells(CLAIMING_FAMILY, CLAIMING_RATE,
                               serving_context=context) == ()


def test_the_untouched_table_admits_the_same_rung_at_every_leg(payload, monkeypatch):
    """The control for the test above: the refusal is the launch claim, not
    the family or the rung."""
    table, formats = _table(payload), _formats(payload)
    context = _context(payload, CLAIMING, "resident")
    install_metadata(monkeypatch, payload)

    verdict = render.tessera_lane_admission(CLAIMING_NAME, serving_context=context)
    assert verdict.admitted is True
    assert verdict.reason == ""
    parsed = contract._parse(payload, commit="fixture", sha="fixture", path="fixture")
    assert parsed.native_cells(CLAIMING_FAMILY, CLAIMING_RATE, serving_context=context)


def test_menu_walk_keeps_lane_decisions_per_rung(payload, monkeypatch):
    menu = render.tessera_menu
    cell = _cell(payload, GATED_CARRIER)
    cell["executes"] = [WINDOW_LAUNCH]
    _row(payload, WINDOW_LANE)["lane"]["requires"]["column_rates"] = [4]
    install_metadata(monkeypatch, payload)
    context = _context(payload, GATED_CARRIER, "resident")
    routes = [menu.route_admission(f"{E4M3}_R{r}", serving_context=context)
              for r in cell["rungs_q256"]]
    # R896 needs rates 3 and 4, R1024 needs only 4, and R1088 needs 4 and 5.
    assert {896, 1024, 1088} <= set(cell["rungs_q256"])
    admitted = [r for r in routes if r.admits()]
    assert [r.format_name for r in admitted] == [E4M3_NAME]
    assert all("column_rates" in r.detail for r in routes if not r.admits())
    offered = menu.expand_tessera_menu(
        (2048, 4096), families=(menu.get_tessera_family(E4M3),), serving_context=context)
    assert [r.admission for r in offered] == admitted


def test_portable_kernel_build_matches_across_images(payload, table):
    other = dataclasses.replace(_context(payload, CLAIMING, "resident"),
                                runtime_image="example/other@sha256:" + "a" * 64)
    assert lane.native_rung_cells(table, CLAIMING_FAMILY, CLAIMING_RATE, serving_context=other) == ()
    build = _parsed_cell(table, CLAIMING).runtime_kernel_build
    cells = lane.native_rung_cells(table, CLAIMING_FAMILY, CLAIMING_RATE,
                                   serving_context=dataclasses.replace(other, kernel_build=build))
    assert {cell.id for cell in cells} == {CLAIMING, CLAIMING_BATCH}


def test_menu_walk_cannot_transfer_a_pin_to_another_snapshot(payload, monkeypatch):
    snapshot = install_metadata(monkeypatch, payload)
    walk = lane.NativeRungWalk(snapshot)
    context = _context(payload, CLAIMING, "resident")
    admit = render.tessera_menu.snapshot_rung_admission
    assert admit(CLAIMING_NAME, snapshot, serving_context=context, _walk=walk).admitted
    assert walk.pin_ok
    # The cells are identical, but the extra newline changes the pinned digest.
    other = dataclasses.replace(snapshot, raw=snapshot.raw + b"\n")
    assert admit(CLAIMING_NAME, other, serving_context=context, _walk=walk).kind == "pin"


def test_a_decorated_plan_is_refused_at_every_requirement_it_breaks(payload, monkeypatch):
    """The predicate is the whole predicate: the loader reads all nine, so
    the gate cannot decide fewer."""
    decorated = dict(tessera_wire_plan.planned_wire_facts(E4M3, E4M3_RATE))
    decorated.update(rates=(5,), window_bits=12, release_overrides=3, diagonals=True,
                     rotation="R_IN_ONLY", start_state=True, grid_arity=2)
    monkeypatch.setattr(tessera_wire_plan, "planned_wire_facts", lambda family, rung, **kw: decorated)
    table = _table(_gated_carrier(payload))
    cell = _parsed_cell(table, GATED_CARRIER)
    admits, why = lane.cell_lane_admits(cell, E4M3_RATE, table.lanes)
    assert not admits
    for name in ("column_rates", "window_bits", "release_overrides", "diagonals",
                 "rotation", "start_state", "grid_arities"):
        assert name in why, (name, why)


def test_a_requirement_the_decision_core_cannot_decide_refuses_rather_than_skips(
        payload, table):
    claim = dataclasses.replace(
        [c for c in table.lanes if c.extension == WINDOW_LANE][0],
        requires={"span": (2,)})
    cell = _parsed_cell(_table(_gated_carrier(payload)), GATED_CARRIER)
    with pytest.raises(lane.LaneEligibilityError, match="span"):
        lane.cell_lane_admits(cell, E4M3_RATE, (claim,))


def test_a_family_this_producer_cannot_plan_is_refused_not_passed(payload, table):
    cell = dataclasses.replace(
        _parsed_cell(_table(_gated_carrier(payload)), GATED_CARRIER),
        family="TESSERA_E5M2_K1")
    admits, why = lane.cell_lane_admits(cell, E4M3_RATE, table.lanes)
    assert not admits
    assert "TESSERA_E5M2_K1" in why and "plan" in why


def test_a_lane_gated_cell_without_a_rung_is_refused(payload, table):
    cell = _parsed_cell(_table(_gated_carrier(payload)), GATED_CARRIER)
    admits, why = lane.cell_lane_admits(cell, None, table.lanes)
    assert not admits and "rung" in why


# ---------------------------------------------------------------------------
# The reviewed answer
# ---------------------------------------------------------------------------
def test_the_lane_predicate_is_part_of_the_reviewed_answer(payload):
    """A widened predicate must re-stale the pin: it changes what this
    producer may select."""
    before = contract.contract_answer(
        contract._parse(payload, commit="fixture", sha="fixture", path="fixture"))
    rows = {row["module_name_prefix"]: row for row in before["native_extensions"]}
    assert rows[WINDOW_LANE]["lane"] == {
        "decoder": "window_gemv",
        "requires": _row(payload, WINDOW_LANE)["lane"]["requires"]}
    assert set(rows) == {row["module_name_prefix"] for row in payload["native_extensions"]}
    moved = _mutate(payload, **{"requires.column_rates": [1, 2, 4, 8]})
    after = contract.contract_answer(
        contract._parse(moved, commit="fixture", sha="fixture", path="fixture"))
    assert before != after
    drift = contract._answer_drift(before, after)
    assert any(f"native_extensions[{WINDOW_LANE}].lane" in line for line in drift), drift
