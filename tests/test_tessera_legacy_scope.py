"""A legacy family claim cannot attest a newly supplied runtime context.

Convert the installed table to the v4 schema and keep only the default image's cells.
Project those cells onto the dense structure so the legacy E4M3 rung remains
available after a re-pin withdraws dense cells (Tessera #538, PQ #699).
The projection keeps the published rungs, flags and launches for each scope.
"""
import json

from tests.tessera_metadata_fixture import install_metadata
import pytest
from lane_table_fixtures import (
    down_convert_lane_table, lane_cells_on_one_image, project_lane_cells_onto_structures)

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_render as render
from prismaquant import tessera_runtime_contract as contract


NAME = "TESSERA_E4M3_K1_R1024"
FAMILY = "TESSERA_E4M3_K1"


@pytest.fixture(scope="module")
def legacy_bytes():
    payload = down_convert_lane_table(
        project_lane_cells_onto_structures(
            lane_cells_on_one_image(
                json.loads(contract.contract_path().read_text(encoding="utf-8"))),
            ("dense",)),
        "tessera.lane-eligibility.v4")
    assert payload["lane_eligibility"]["schema"] == "tessera.lane-eligibility.v4"
    return json.dumps(payload).encode()


@pytest.fixture
def legacy(legacy_bytes):
    return json.loads(legacy_bytes)


@pytest.fixture
def context(legacy):
    return lane.ServingContext(
        platform="sm_121", structure="dense", residency="resident",
        runtime_image=legacy["versions"]["default_serve_image"],
        execution_mode="eager")


@pytest.fixture
def parsed(legacy):
    return contract._parse(legacy, commit="fixture", sha="fixture", path="fixture")


@pytest.fixture
def table(legacy):
    return lane._parse_table(legacy["lane_eligibility"], legacy["formats"],
                             "fixture", "fixture", "fixture",
                             native_extensions=legacy["native_extensions"])


def _facts():
    return lane.UnitStructuralFacts(
        qname="fixture.weight", format_name=NAME, payload_family=FAMILY,
        k=None, n_sub=None, rate_q256=1024, structure="dense", role_split=False,
        in_features=1024, out_features=1024)


def test_legacy_development_lookup_keeps_its_context_free_behavior(parsed):
    assert parsed.native_cells(FAMILY, 1024)


def test_legacy_development_cannot_attest_even_a_global_image_context(parsed, context):
    assert parsed.native_cells(FAMILY, 1024, serving_context=context) == ()


def test_legacy_released_lookup_keeps_its_context_free_behavior(legacy, monkeypatch):
    install_metadata(monkeypatch, legacy)
    assert (render.tessera_lane_admission(NAME)).admitted


def test_legacy_renderer_cannot_attach_unreviewed_scope_to_backed_route(legacy, context, monkeypatch):
    install_metadata(monkeypatch, legacy)
    assert render.tessera_attesting_cells(NAME, serving_context=context) == ()
    verdict = render.tessera_lane_admission(NAME, serving_context=context)
    admitted, reason = verdict.admitted, verdict.reason
    assert not admitted
    assert "runtime scope" in reason
    assert not (render.tessera_lane_admission(NAME, serving_context=context)).admitted


@pytest.mark.parametrize("axes", ["image", "execution", "both"])
def test_legacy_generic_resolver_refuses_new_runtime_axes(table, context, axes):
    extra = {}
    if axes in {"image", "both"}:
        extra["runtime_image"] = context.runtime_image
    if axes in {"execution", "both"}:
        extra["execution_mode"] = context.execution_mode
    result = lane.resolve_unit_route(_facts(), table, platform=context.platform,
                                    residency=context.residency, **extra)
    assert result.route_status == lane.ROUTE_STATUS_UNATTESTED
    assert "runtime scope" in result.unattested_reason


def test_legacy_generic_residency_only_lookup_keeps_v4_behavior(table, context):
    result = lane.resolve_unit_route(_facts(), table, platform=context.platform,
                                    residency=context.residency)
    assert result.route_status == lane.ROUTE_STATUS_BACKED_WITH_SERVE_FLAG
