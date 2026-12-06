"""The AMD research profiles read per-platform menus and matched cells from the pin."""
from __future__ import annotations

import json
from importlib.resources import as_file
from pathlib import Path
from types import MappingProxyType

import pytest

from prismaquant import serving_profiles as sp
from prismaquant import tessera_render as tr
from prismaquant.lane_eligibility import ROUTE_STATUS_UNATTESTED
from prismaquant.tessera_runtime_contract import platform_backs

AMD_PROFILES = {
    "tessera_strix_halo_gfx1151": "gfx1151",
    "tessera_research_gfx1201": "gfx1201",
}
SPEC_DIR = Path(sp.__file__).resolve().parent / "serving_profile_specs"


@pytest.fixture(scope="module")
def packaged():
    def freeze(value):
        if isinstance(value, dict):
            return MappingProxyType({key: freeze(item) for key, item in value.items()})
        if isinstance(value, list):
            return tuple(map(freeze, value))
        return value

    with as_file(tr.tessera_serving_contract_path()) as path:
        return freeze(json.loads(path.read_text(encoding="utf-8")))


def _families(packaged) -> tuple[str, ...]:
    return tuple(str(row["family"]) for row in packaged["formats"])


def _backed_by_contract(packaged, platform: str) -> set[str]:
    entry = packaged["lane_eligibility"]["platforms"][platform]["executes"]
    return {family for family, contract in entry.items() if contract is not None}


def _cells_on(packaged, platform: str):
    return [c for c in packaged["lane_eligibility"]["cells"]
            if c["platform"] == platform]


def _rung_name(packaged, family: str) -> str:
    row = next(r for r in packaged["formats"] if r["family"] == family)
    return str(row["name_pattern"]).replace(
        "{k}", str(int(row["attested_rungs_q256"][0])))


def _version(packaged) -> str:
    return str(packaged["versions"]["tessera"])


@pytest.fixture
def pinned_table():
    """Only a cache reset: since #537 the resolver reads the pin itself.

    Until then ``route_status_for`` called ``load_eligibility_table()`` with no
    ``contract_path``, which has had no default table since the Gridbook lane
    retired, so asking it about a real platform meant substituting the contract
    first and the ``no_cell`` assertions below were evidence only with that
    fixture in place. The resolver now resolves the tracked serving pin and the
    packaged ``runtime_contract.json`` on its own, so all that is left to do is
    drop a memo another module in this process may have filled.
    """
    sp._reset_eligibility_table_cache()
    yield
    sp._reset_eligibility_table_cache()


def _tessera_lane(packaged) -> "sp.ServingLaneSpec":
    return sp.ServingLaneSpec(
        id="tessera",
        formats=_families(packaged),
        activation_contract="W16A16",
        fallback_route="none",
        route_status_structures=("dense", "routed_moe"),
    )


# ---------------------------------------------------------------------------
# The profiles exist and declare what they are
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("profile_id,platform", sorted(AMD_PROFILES.items()))
def test_the_profile_is_emulation_only_and_targets_an_exact_device(
        profile_id, platform):
    profile = sp.load_serving_profile(profile_id)
    assert profile.target_platform == platform
    assert profile.emulation_only is True
    assert profile.export_lane is None, (
        "an emulation-only profile declares no export lane; declaring one "
        "would make this a serving claim")
    assert profile.tensor_parallel.world_size == 1
    assert profile_id in sp.serving_profile_names()


@pytest.mark.parametrize("profile_id", sorted(AMD_PROFILES))
def test_the_profile_declares_no_format_ban(profile_id, packaged):
    """The menu is derived. A ban here would be the band-aid principle 1 vetoes."""
    payload = json.loads(
        (SPEC_DIR / f"{profile_id}.json").read_text(encoding="utf-8"))
    assert not payload.get("format_rules"), payload.get("format_rules")
    assert not payload.get("formats")
    for family in _families(packaged):
        assert family not in json.dumps(payload.get("format_rules", []))


# ---------------------------------------------------------------------------
# The menu equals what the contract backs for the target
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("profile_id,platform", sorted(AMD_PROFILES.items()))
def test_the_menu_equals_the_families_the_contract_backs_there(
        profile_id, platform, packaged):
    profile = sp.load_serving_profile(profile_id)
    derived = {
        family for family in _families(packaged)
        if platform_backs(family, profile.target_platform)
    }
    assert derived == _backed_by_contract(packaged, platform)
    expected = {"TESSERA_BF16_K1"} if platform == "gfx1151" else set(_families(packaged))
    assert derived == expected


@pytest.mark.parametrize("profile_id,platform", sorted(AMD_PROFILES.items()))
def test_the_capability_gate_is_what_removes_the_quantized_families(
        profile_id, platform, packaged):
    """Through the seam the allocator actually consults, not a restatement.

    ``_capability_gate`` is what the candidate builder calls with the
    profile's ``target_platform``; since PrismaQuant #528 it reads the
    contract. So the families that leave this profile's menu leave it because
    the runtime says it has no native route for them there, and the refusal
    says so in words a reader can act on.
    """
    from prismaquant.tessera_allocator import _capability_gate
    from prismaquant.tessera_formats import get_tessera_family

    profile = sp.load_serving_profile(profile_id)
    backed = _backed_by_contract(packaged, platform)
    for family in _families(packaged):
        legal, detail = _capability_gate(
            get_tessera_family(family), profile.target_platform)
        assert legal is (family in backed), (family, detail)
        if not legal:
            assert "executes: null" in detail, detail


def test_bf16_passthrough_stays_on_the_menu():
    """Principle 11's scalar rung is untouched by any of this."""
    for profile_id in AMD_PROFILES:
        profile = sp.load_serving_profile(profile_id)
        assert profile.check_format(None, "BF16").legal


# ---------------------------------------------------------------------------
# Export fails closed: backing is not a receipt
# ---------------------------------------------------------------------------
def test_every_family_resolves_unattested_no_cell_on_gfx1151(pinned_table, packaged):
    """The platform with no receipt: backing prices, it does not ship."""
    assert not _cells_on(packaged, "gfx1151"), "gfx1151 has cells; this test moved"
    lane = _tessera_lane(packaged)
    for family in _families(packaged):
        status, flags, source = lane.route_status_for(
            _rung_name(packaged, family), platform="gfx1151")
        assert status == ROUTE_STATUS_UNATTESTED, (family, status, source)
        assert source == f"serving_runtime_contract:{_version(packaged)}:no_cell", (
            family, source)
        assert flags == ()


@pytest.mark.parametrize("name", ["TESSERA_BF16_K1_R1024", "TESSERA_E4M3_K1_R1024", "TESSERA_E2M1_K2_R896"])
def test_gfx1201_resolves_the_measured_rungs(pinned_table, packaged, name):
    status, flags, _ = _tessera_lane(packaged).route_status_for(name, platform="gfx1201")
    assert status == "backed_with_serve_flag"
    assert flags == ("TESSERA_SERVE_MODE=resident",)


def test_an_unlisted_bf16_rung_on_gfx1201_is_still_unattested(pinned_table, packaged):
    status, flags, source = _tessera_lane(packaged).route_status_for("TESSERA_BF16_K1_R1792", platform="gfx1201")
    assert status == ROUTE_STATUS_UNATTESTED and flags == ()
    assert source == f"serving_runtime_contract:{_version(packaged)}:rung_not_listed"


def test_the_same_lane_still_attests_the_sm121_cells(pinned_table, packaged):
    """The control: `no_cell` above is about the platform, not a dead lane.

    Asked of the family that still ships sm_121 cells (the dense E2M1 pair;
    the BF16 roster is withdrawn), so the attested answer is reachable
    through the very resolver that just refused.
    """
    lane = _tessera_lane(packaged)
    status, _flags, source = lane.route_status_for(
        _rung_name(packaged, "TESSERA_E2M1_K2"), platform="sm_121")
    assert status != ROUTE_STATUS_UNATTESTED, (status, source)
    assert "no_cell" not in source, source


def test_the_resolver_reads_the_pin_with_nothing_supplied(pinned_table, packaged):
    """#537, from this file's side: no fixture supplies the table any more.

    This used to assert the opposite -- that with no contract in hand the
    resolver answered ``...:absent`` for EVERY platform, sm_121 included -- and
    that was the reason the two tests above needed a fixture at all. It is now
    the defect: an ``unattested`` meaning "nobody handed me a table" is not a
    fact about a runtime, and principle 9's structured ``route_status`` must
    not carry one. ``tests/test_route_status_reads_the_pinned_contract.py``
    owns the full census; this keeps the AMD file honest about its own control.
    """
    status, _flags, source = _tessera_lane(packaged).route_status_for(
        _rung_name(packaged, "TESSERA_E2M1_K2"), platform="sm_121")
    assert status != ROUTE_STATUS_UNATTESTED, (status, source)
    assert "absent" not in source, source


def test_the_live_seam_finds_no_attesting_cell_on_gfx1151(packaged):
    """The same fact through the path production actually runs.

    ``tessera_render.tessera_attesting_cells`` is the match predicate behind
    ``tessera_menu.route_admission`` -- the one seam that reads a serving
    contract on Tessera's behalf -- and it resolves the pinned table itself.
    The contract gives ``gfx1151`` no ``serve_image``, so no serving context
    can honestly be built for it; this test LENDS it the release's default
    image and still gets nothing, which is the stronger statement: the absence
    is the absence of a cell, not of an image.
    """
    from prismaquant.lane_eligibility import ServingContext

    image = str(packaged["versions"]["default_serve_image"])
    assert packaged["lane_eligibility"]["platforms"]["gfx1151"][
        "serve_image"] is None
    for family in _families(packaged):
        for structure in ("dense", "routed_moe"):
            context = ServingContext(
                platform="gfx1151", structure=structure, residency="resident",
                runtime_image=image, execution_mode="eager")
            assert tr.tessera_attesting_cells(
                _rung_name(packaged, family), serving_context=context) == (), (
                    family, structure)


def test_gfx1201_attests_the_rocm_image_and_refuses_the_default_image(packaged):
    from dataclasses import replace
    from prismaquant.lane_eligibility import ServingContext

    rocm = packaged["lane_eligibility"]["platforms"]["gfx1201"]["serve_image"]
    assert rocm.endswith("@sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000")
    for structure in ("dense", "routed_moe"):
        context = ServingContext(platform="gfx1201", structure=structure, residency="resident",
                                 runtime_image=rocm, execution_mode="eager")
        name = "TESSERA_BF16_K1_R1024"
        assert {cell.regime for cell in tr.tessera_attesting_cells(name, serving_context=context)} == {"decode", "batch"}
        foreign = replace(context, runtime_image=packaged["versions"]["default_serve_image"])
        assert tr.tessera_attesting_cells(name, serving_context=foreign) == ()


def test_the_live_seam_still_attests_a_sm121_rung(packaged):
    """The control for the live seam, so `()` above is about the platform.

    The dense E2M1 pair ships on ``sm_121`` under its cell's GLM image, not
    the release's default image. Both the rung and scope come from that cell;
    backing alone cannot substitute a different runtime image.
    """
    from prismaquant.lane_eligibility import ServingContext

    dense = next(c for c in _cells_on(packaged, "sm_121")
                 if c["family"] == "TESSERA_E2M1_K2"
                 and c["structure"] == "dense" and c["regime"] == "decode")
    rung = int(dense["rungs_q256"][0])
    name = str(next(r for r in packaged["formats"]
                    if r["family"] == "TESSERA_E2M1_K2")["name_pattern"]
               ).replace("{k}", str(rung))
    context = ServingContext(
        platform="sm_121", structure="dense", residency="resident",
        runtime_image=dense["runtime"]["image"],
        execution_mode="eager")
    assert tr.tessera_attesting_cells(name, serving_context=context) != ()


def test_the_contract_declares_gfx1151_and_ships_no_cell_for_it(packaged):
    """Stated once, because the gfx1151 halves above depend on it."""
    lane_block = packaged["lane_eligibility"]
    assert "gfx1151" in lane_block["platforms"]
    assert not _cells_on(packaged, "gfx1151")
    assert lane_block["platforms"]["gfx1151"]["serve_image"] is None


def test_gfx1201_publishes_kl_for_prefill_and_route_evidence_for_decode(packaged):
    cells = _cells_on(packaged, "gfx1201")
    assert len(cells) == 16
    for regime, grade in (("batch", "kl_full_vocab"), ("decode", "route_only")):
        rows = [c for c in cells if c["regime"] == regime]
        assert len(rows) == 8
        assert {c["evidence"]["grade"] for c in rows} == {grade}
