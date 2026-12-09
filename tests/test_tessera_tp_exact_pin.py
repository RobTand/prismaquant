"""The serving pin supplies TP facts independently of the optional dev pin."""
import json
from dataclasses import replace
from functools import cache

import pytest

from prismaquant import tessera_menu as menu
from prismaquant import tessera_runtime_contract as runtime
from prismaquant.lane_eligibility import ServingContext
from prismaquant.tessera_serving_runtime_pin import require_pinned_tessera_runtime


@pytest.fixture(scope="module", autouse=True)
def _cache_pure_tessera_layout_scalars():
    from tessera import layout

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layout, "completion_capacity", cache(layout.completion_capacity))
        yield


@pytest.fixture
def pinned_payload(monkeypatch):
    monkeypatch.delenv(runtime.TESSERA_DEV_PIN_ENV, raising=False)
    require_pinned_tessera_runtime()
    return json.loads(runtime.contract_path().read_bytes())


@pytest.mark.parametrize("family", [
    "TESSERA_E2M1_K2", "TESSERA_E4M3_K1", "TESSERA_BF16_K1",
])
def test_exact_serving_pin_attests_only_the_published_tp_ceiling(pinned_payload, family):
    unit = next(row for row in pinned_payload["tensor_parallel"]["units"]
                if row["unit"] == family)
    ceiling = unit["max_world_size"]
    assert ceiling == {"TESSERA_E2M1_K2": 1, "TESSERA_BF16_K1": 1,
                       "TESSERA_E4M3_K1": 2}[family]

    assert menu.tessera_tp_world_attested(family, ceiling) == (True, "")
    attested, reason = menu.tessera_tp_world_attested(family, ceiling + 1)
    assert not attested
    assert f"world size {ceiling}" in reason


def test_tp2_menu_keeps_only_the_same_scoped_native_rungs(pinned_payload):
    context = _dense_e2m1_context(pinned_payload)

    whole = menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, serving_context=context)
    sharded = menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=2,
        parallel_kind=menu.PARALLEL_COLUMN, serving_context=context)

    assert whole
    assert [row.format_name for row in sharded] == [
        row.format_name for row in whole if row.family == "TESSERA_E4M3_K1"]
    assert all(row.admission.attested for row in sharded)
    assert menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=2,
        parallel_kind=menu.PARALLEL_COLUMN) == []


@pytest.mark.parametrize("dev_pin", [False, True])
@pytest.mark.parametrize("platform,exact,two_term,ceiling", [
    ("gfx1201", False, True, 1),
    ("sm_121", True, True, 1),
    ("sm_121", True, False, None),
    ("sm_121", False, False, 2),
])
def test_fp8_dense_r1024_admission_uses_the_matched_cells(
        pinned_payload, monkeypatch, dev_pin, platform, exact, two_term, ceiling):
    if dev_pin:
        monkeypatch.setenv(runtime.TESSERA_DEV_PIN_ENV, runtime.TESSERA_DEV_PIN_COMMIT)
    operator = "e4m3_per_row_unfloored_t2" if two_term else "fp8_per_token_dynamic"
    cell = next(c for c in pinned_payload["lane_eligibility"]["cells"]
                if c["structure"] == "dense" and c["platform"] == platform and c["activation_contract"] == operator
                and bool(c["runtime"].get("exact_image_only")) == exact)
    context = ServingContext(platform, "dense", "resident", cell["runtime"]["image"], "eager")
    name = "TESSERA_E4M3_K1_R1024" + ("@" + operator if two_term else "")
    for degree in (1, 2):
        admission = menu.route_admission(name, serving_context=context, tp_degree=degree)
        assert admission.max_world_size == ceiling
        assert admission.admits(menu.MENU_ATTESTED) is (ceiling is not None and degree <= ceiling)


def test_world_receipt_requires_same_platform_graph_and_exact_image(pinned_payload):
    from prismaquant.lane_eligibility import cell_max_world_size

    tp = pinned_payload["tensor_parallel"]
    receipt = next(r for r in tp["world_size_receipts"] if r["id"] == "glm53_a4_stub_tp2_sm121")
    cell = next(c for c in pinned_payload["lane_eligibility"]["cells"] if c["id"] == "tessera_e4m3_k1_dense_sm121_decode")
    exact = cell["runtime"] | {"exact_image_only": True, "image": receipt["serves"][0]["image"]}
    assert cell_max_world_size(cell | {"runtime": exact}, tp) == 2
    assert cell_max_world_size(cell | {"platform": "gfx1201", "runtime": exact}, tp) == 1
    assert cell_max_world_size(cell | {"runtime": exact | {"graph_mode": "full_replay"}}, tp) == 1
    assert cell_max_world_size(cell | {"runtime": exact | {"image": cell["runtime"]["image"]}}, tp) == 1


def test_tp_fallback_refuses_answer_equivalent_unpinned_bytes(
        pinned_payload, monkeypatch, tmp_path):
    changed = {**pinned_payload,
               "contract_version": pinned_payload["contract_version"] + 1}
    path = tmp_path / "runtime_contract.json"
    path.write_text(json.dumps(changed))
    monkeypatch.setattr(runtime, "contract_path", lambda: path)

    attested, reason = menu.tessera_tp_world_attested("TESSERA_E4M3_K1", 2)

    assert not attested
    assert "pinned" in reason


def test_tp_fallback_remains_closed_world_for_an_unpublished_family(pinned_payload):
    attested, reason = menu.tessera_tp_world_attested("TESSERA_LM8_K1", 2)
    assert not attested
    assert "does not list" in reason


# ---------------------------------------------------------------------------
# The loader-axis leg reads the same exact-pinned bytes as the world leg
# ---------------------------------------------------------------------------

E2M1 = "TESSERA_E2M1_K2"
SHAPE = (2048, 1024)


def _refusing_row_axis(payload):
    """The pinned document with one published ``refused`` axis, nothing else moved."""
    from copy import deepcopy

    changed = deepcopy(payload)
    unit = next(row for row in changed["tensor_parallel"]["units"]
                if row["unit"] == E2M1)
    unit["loader_axes"]["row"]["status"] = runtime.TP_LOADER_AXIS_REFUSED
    return changed


def _dense_e2m1_context(payload):
    cell = next(row for row in payload["lane_eligibility"]["cells"]
                if row["family"] == E2M1 and row["structure"] == "dense")
    return ServingContext(
        platform=cell["platform"], structure=cell["structure"],
        residency="resident", runtime_image=cell["runtime"]["image"],
        execution_mode="eager")


@pytest.fixture
def refused_row_axis(pinned_payload, monkeypatch):
    from tests.tessera_metadata_fixture import install_metadata

    install_metadata(monkeypatch, _refusing_row_axis(pinned_payload))
    return _dense_e2m1_context(pinned_payload)


@pytest.fixture(scope="module")
def whole_menus():
    return {}


@pytest.fixture
def whole(refused_row_axis, whole_menus):
    key = runtime.installed_runtime_snapshot(), refused_row_axis
    if key not in whole_menus:
        whole_menus[key] = tuple(menu.expand_tessera_menu(
            SHAPE, mode=menu.MENU_ATTESTED, serving_context=refused_row_axis))
    return whole_menus[key]


def test_exact_pin_publishes_the_refused_axis_to_direct_callers(refused_row_axis):
    axes = menu.tessera_loader_axes()
    assert axes is not None and axes[E2M1]["row"] == runtime.TP_LOADER_AXIS_REFUSED

    loads, reason = menu.tessera_tp_axis_legal(
        E2M1, tp_degree=2, parallel_kind=menu.PARALLEL_COLUMN)
    assert not loads
    assert reason == f"tp_axis_refused:{E2M1}:{E2M1}:row"


@pytest.mark.parametrize("require_attested_world", [False, True])
def test_exact_pin_refused_axis_refuses_a_tp2_column_cut(
        whole, require_attested_world):
    rung = next(row.body_rate_q256 for row in whole if row.family == E2M1)

    legal, reason = menu.tessera_tp_legal(
        E2M1, rung, SHAPE, tp_degree=2, parallel_kind=menu.PARALLEL_COLUMN,
        require_attested_world=require_attested_world)
    assert not legal
    if require_attested_world:
        assert f"no world_size_receipt covers {E2M1} at world size 2" in reason
    else:
        assert reason == f"tp_axis_refused:{E2M1}:{E2M1}:row"


def test_exact_pin_tp2_menu_drops_only_the_refused_cut(refused_row_axis, whole):
    column = menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=2,
        parallel_kind=menu.PARALLEL_COLUMN, serving_context=refused_row_axis)
    row = menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=2,
        parallel_kind=menu.PARALLEL_ROW, serving_context=refused_row_axis)

    assert E2M1 in {r.family for r in whole}
    assert [r.format_name for r in column] == [
        r.format_name for r in whole if r.family != E2M1]
    assert [r.format_name for r in row] == [
        r.format_name for r in whole if r.family != E2M1]


@pytest.mark.parametrize("tp_degree,parallel_kind", [
    (1, menu.PARALLEL_COLUMN), (2, menu.PARALLEL_NONE),
])
def test_exact_pin_refused_axis_is_not_asked_without_a_cut(
        refused_row_axis, whole, tp_degree, parallel_kind):
    controlled = menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=tp_degree,
        parallel_kind=parallel_kind, serving_context=refused_row_axis)
    assert [r.format_name for r in controlled] == [
        r.format_name for r in whole if tp_degree == 1 or r.family != E2M1]


def test_menu_expansion_reads_tp_facts_from_its_one_capture(
        refused_row_axis, monkeypatch):
    captured = runtime.installed_runtime_snapshot
    reads = []

    def counted():
        reads.append(1)
        return captured()

    monkeypatch.setattr(runtime, "installed_runtime_snapshot", counted)
    menu.expand_tessera_menu(
        SHAPE, mode=menu.MENU_ATTESTED, tp_degree=2,
        parallel_kind=menu.PARALLEL_COLUMN, serving_context=refused_row_axis)
    assert len(reads) == 1


def test_unpinned_bytes_publish_no_loader_fact(pinned_payload, monkeypatch):
    from tests.tessera_metadata_fixture import install_metadata

    install_metadata(monkeypatch, _refusing_row_axis(pinned_payload), pinned=False)
    assert menu.tessera_loader_axes() is None
    assert menu.tessera_tp_axis_legal(
        E2M1, tp_degree=2, parallel_kind=menu.PARALLEL_COLUMN) == (True, "")
    attested, reason = menu.tessera_tp_world_attested(E2M1, 2)
    assert not attested and reason.startswith("tp_unattested:")


def test_native_verdict_does_not_rewalk_immutable_rate_tuples(pinned_payload, monkeypatch):
    import copy

    family = "TESSERA_BF16_K1"
    cell = next(row for row in pinned_payload["lane_eligibility"]["cells"]
                if row["family"] == family and row["structure"] == "dense")
    context = ServingContext(
        platform=cell["platform"], structure=cell["structure"],
        residency="resident", runtime_image=cell["runtime"]["image"],
        execution_mode="eager")
    captured = runtime.installed_runtime_snapshot()
    witness = captured.native_rung_verdict(f"{family}_R1024", serving_context=context)
    assert witness.admitted and witness.rate_q256 == 1024
    assert all(cell.family == family and cell.run_tables for cell in witness.cells)
    tables = {id(value) for cell in witness.cells for value in (
        cell.rungs, cell.rungs_q256, cell.covered_rungs_q256, cell.run_tables,
        cell.launch_rungs_q256, cell.launch_covered_rungs_q256,
    ) if value}
    assert tables
    walked = []
    copy_tuple = copy._deepcopy_dispatch[tuple]

    def counted(value, memo, deepcopy=copy.deepcopy):
        if id(value) in tables:
            walked.append(len(value))
        return copy_tuple(value, memo, deepcopy)

    monkeypatch.setitem(copy._deepcopy_dispatch, tuple, counted)
    observed = captured.native_rung_verdict(f"{family}_R1024", serving_context=context)
    assert observed == witness
    assert walked == []


def test_native_verdict_keeps_mutable_predicates_owned(pinned_payload, monkeypatch):
    from tests.tessera_metadata_fixture import install_metadata

    for cell in pinned_payload["lane_eligibility"]["cells"]:
        if cell["family"] == E2M1 and cell["structure"] == "dense":
            cell["predicates"].append({
                "fact": "in_features", "op": "in", "value": [1024],
            })
    captured = install_metadata(monkeypatch, pinned_payload)
    context = _dense_e2m1_context(pinned_payload)
    observed = captured.native_rung_verdict(f"{E2M1}_R896", serving_context=context)
    assert observed.admitted and observed.rate_q256 == 896
    observed.cells[0].predicates[-1][2].append(2048)

    fresh = captured.native_rung_verdict(f"{E2M1}_R896", serving_context=context)
    assert fresh.admitted
    assert all(cell.predicates[-1][2] == [1024] for cell in fresh.cells)


def test_attested_menu_prefilter_matches_exhaustive_route_admission(pinned_payload):
    """Cell-derived candidate rungs in ``MENU_ATTESTED`` match exhaustive rung evaluation."""
    context = _dense_e2m1_context(pinned_payload)
    snapshot = runtime.installed_runtime_snapshot()
    specs = menu.menu_families()
    for step in (1, 16, 128):
        observed = menu.expand_tessera_menu(
            SHAPE, mode=menu.MENU_ATTESTED, families=specs,
            step_q256=step, serving_context=context)
        expected_names = []
        for spec in specs:
            lo, hi = spec.mathematical_q256_bounds
            for rung in range(lo, hi + 1, step):
                name = spec.format_name(rung)
                admission = menu._route_admission(name, snapshot, serving_context=context)
                if not admission.admits(menu.MENU_ATTESTED):
                    continue
                legal, _ = menu.tessera_tp_legal(
                    spec, rung, SHAPE, tp_degree=1, parallel_kind=menu.PARALLEL_NONE,
                    require_attested_world=True, structure=context.structure)
                if not legal:
                    continue
                if admission.act_bits is not None and rung > int(admission.act_bits) * 256:
                    continue
                expected_names.append(name)
        assert {r.format_name for r in observed} == set(expected_names)
    # Activation mismatch still raises on the prefiltered path.
    conflicting = replace(context, activation_contract="dynamic_fp8_e4m3_per_tensor")
    with pytest.raises(menu.TesseraMenuError, match="conflicts with the serving context"):
        menu.expand_tessera_menu(
            SHAPE, mode=menu.MENU_ATTESTED,
            families=[menu.get_tessera_family(E2M1)],
            serving_context=conflicting)
