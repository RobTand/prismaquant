"""Released-pin rendering admission cannot borrow another v5 runtime's cells."""
from dataclasses import replace
from types import SimpleNamespace

from tests.tessera_metadata_fixture import install_metadata
import pytest

from prismaquant.lane_eligibility import native_rung_verdict
from prismaquant import lane_eligibility as lane
from prismaquant import tessera_render as render


NAME = "TESSERA_E4M3_K1_R1024"
FAMILY = "TESSERA_E4M3_K1"
IMAGE = "example/dense@sha256:" + "a" * 64
MOE_IMAGE = "example/moe@sha256:" + "b" * 64


def _context(**changed):
    values = dict(platform="sm_121", structure="dense", residency="resident",
                  runtime_image=IMAGE, execution_mode="eager")
    values.update(changed)
    return lane.ServingContext(**values)


@pytest.fixture
def released_table(monkeypatch):
    rows = []
    for structure, image, modes in (("dense", IMAGE, ["eager", "compiled"]),
                                    ("routed_moe", MOE_IMAGE, ["eager"])):
        for regime in ("decode", "batch"):
            rows.append({
                "id": f"{structure}_{regime}", "platform": "sm_121",
                "family": FAMILY, "structure": structure, "regime": regime,
                "rungs_q256": [1024], "activation_contract": "fp8_per_token_dynamic",
                "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
                "requires_plugin": "tessera", "predicates": [],
                "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
                "executes": [{"symbol": "torch.bmm", "decoder": "torch_window"}],
                "runtime": {"image": image, "execution_modes": modes},
            })
    return install_metadata(monkeypatch, {
        "lane_eligibility": {"schema": "tessera.lane-eligibility.v5",
                             "platforms": {"sm_121": {}}, "regimes": ["decode", "batch"],
                             "structures": ["dense", "routed_moe"], "cells": rows},
        "formats": [{"family": FAMILY, "kind": "tessera_wire",
                     "name_pattern": FAMILY + "_R{k}",
                     "reader_rate_range_q256": [1024, 1024], "candidate_rungs_q256": [1024],
                     "residency_modes": ["resident", "streamed"]}],
        "native_extensions": [],
    })


def test_unbound_v5_released_pin_does_not_admit_any_runtime(released_table):
    assert render.tessera_attesting_cells(NAME) == ()
    verdict = render.tessera_lane_admission(NAME)
    attested, reason = verdict.admitted, verdict.reason
    assert not attested
    assert "serving context" in reason
    assert not (render.tessera_lane_admission(NAME)).admitted


@pytest.mark.parametrize("overrides", [
    {}, {"execution_mode": "compiled"},
    {"structure": "routed_moe", "runtime_image": MOE_IMAGE},
])
def test_explicit_v5_context_selects_its_complete_regime_population(released_table, overrides):
    context = _context(**overrides)
    cells = render.tessera_attesting_cells(NAME, serving_context=context)
    assert {cell.regime for cell in cells} == {"decode", "batch"}
    assert all(lane.cell_matches_serving_context(cell, context) for cell in cells)
    verdict = render.tessera_lane_admission(NAME, serving_context=context)
    assert verdict.admitted is True
    assert verdict.reason == ""
    assert (render.tessera_lane_admission(NAME, serving_context=context)).admitted


@pytest.mark.parametrize("overrides", [
    {"platform": "sm_120"}, {"residency": "streamed"},
    {"runtime_image": MOE_IMAGE}, {"structure": "routed_moe"},
    {"structure": "routed_moe", "runtime_image": MOE_IMAGE, "execution_mode": "compiled"},
])
def test_v5_released_pin_cannot_borrow_any_mismatched_scope(released_table, overrides):
    context = _context(**overrides)
    assert render.tessera_attesting_cells(NAME, serving_context=context) == ()
    assert not (render.tessera_lane_admission(NAME, serving_context=context)).admitted


def test_v5_cannot_cover_regimes_by_combining_different_images(released_table):
    table, formats = released_table.eligibility, released_table.published_formats
    cells = tuple(replace(cell, runtime_image=MOE_IMAGE)
                  if cell.structure == "dense" and cell.regime == "batch" else cell
                  for cell in table.cells)
    table = replace(table, cells=cells)
    assert render.tessera_attesting_cells(
        NAME, table=table, formats=formats, serving_context=_context()) == ()
    assert not (native_rung_verdict(NAME, table, formats, serving_context=_context())).admitted


def test_spec_synthesis_threads_explicit_context_through_the_menu(monkeypatch):
    from prismaquant import tessera_menu as menu
    expected = _context()
    seen = []
    def admission(name, *, serving_context=None):
        assert name == NAME
        seen.append(serving_context)
        return SimpleNamespace(admits=lambda _mode: serving_context == expected)
    monkeypatch.setattr(menu, "route_admission", admission)
    assert render._producer_eligible(NAME, serving_context=expected)
    spec = render.synthesize_tessera_spec(NAME, serving_context=expected)
    assert spec.producer_eligible
    assert not render.synthesize_tessera_spec(NAME, structure=expected.structure).producer_eligible
    with pytest.raises(ValueError, match="conflicts with serving context"):
        render.synthesize_tessera_spec(NAME, serving_context=expected, structure="routed_moe")
    assert seen == [expected, expected]
    assert not render._producer_eligible(NAME)


def test_legacy_v4_renderer_keeps_its_prior_context_free_lookup(released_table):
    table, formats = released_table.eligibility, released_table.published_formats
    legacy = replace(table, schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V4)
    assert (native_rung_verdict(NAME, legacy, formats)).admitted


def test_research_mode_keeps_writable_unattested_rungs(monkeypatch):
    from prismaquant import tessera_menu as menu
    monkeypatch.setattr(menu, "route_admission", lambda _name: SimpleNamespace(
        requires_serving_context=True, admits=lambda _mode: True))
    monkeypatch.setattr(menu, "menu_mode", lambda: menu.MENU_RESEARCH)
    assert render._producer_eligible(NAME)


def test_tessera_hessian_support_refuses_a_non_tessera_format():
    with pytest.raises(ValueError) as exc_info:
        render.rung_accepts_hessian("BF16")
    assert str(exc_info.value) == "'BF16' is not a Tessera format name"


def test_diagnostics_use_selected_activation_and_reject_conflicting_context(released_table, monkeypatch):
    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.serving_profiles import ServingLaneSpec
    from prismaquant import serving_profiles

    table, formats = released_table.eligibility, released_table.published_formats
    context = _context()
    name = candidate_format(NAME, FP8_T2)
    spec = ServingLaneSpec("test", route_status_structures=("dense",))
    monkeypatch.setattr(serving_profiles, "_cached_pinned_lane_tables", lambda: (table, formats, None))
    assert spec.route_status_for(name, platform="sm_121")[0] == "unattested"
    assert render.tessera_attesting_cells(name, table=table, formats=formats, serving_context=context) == ()
    matched = replace(table, cells=tuple(replace(cell, activation_contract=FP8_T2) for cell in table.cells))
    monkeypatch.setattr(serving_profiles, "_cached_pinned_lane_tables", lambda: (matched, formats, None))
    assert spec.route_status_for(name, platform="sm_121")[0] == "backed_with_serve_flag"
    assert {cell.regime for cell in render.tessera_attesting_cells(
        name, table=matched, formats=formats, serving_context=context)} == {"decode", "batch"}
    conflicting = replace(context, activation_contract="fp8_per_token_dynamic")
    with pytest.raises(ValueError, match="conflicts with the serving context"):
        render.tessera_attesting_cells(name, table=matched, formats=formats, serving_context=conflicting)
    verdict = native_rung_verdict(name, matched, formats, serving_context=conflicting)
    assert verdict.kind == "activation_mismatch"


def test_bare_candidate_refuses_explicit_two_term_context(released_table):
    from prismaquant.activation_operators import FP8_T2

    table, formats = released_table.eligibility, released_table.published_formats
    context = _context(activation_contract=FP8_T2)
    table = replace(table, cells=tuple(replace(c, activation_contract=FP8_T2) for c in table.cells))
    assert native_rung_verdict(NAME, table, formats, serving_context=context).kind == "activation_mismatch"
    with pytest.raises(ValueError, match="conflicts with the serving context"):
        render.tessera_attesting_cells(NAME, table=table, formats=formats, serving_context=context)
