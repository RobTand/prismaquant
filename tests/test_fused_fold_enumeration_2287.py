"""Re-take fused-group enumeration at the v69 image scopes, PQ #3720.

IMG-N dense BF16 and E4M3 each cover 511 rates. IMG-G routed E4M3
covers 512 rates, including upstream R768. Routed E2M1 covers R896.
Both groups fit below the unchanged complete-combination guard.
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache, partial

import pytest

from prismaquant import allocator_candidates as ac
from prismaquant import tessera_lane as lane
from prismaquant import tessera_legal_domain as domain
from prismaquant import tessera_menu as tm
from prismaquant import tessera_runtime_contract as trc
from prismaquant.allocator_solver import Candidate
from prismaquant.lane_eligibility import ServingContext

#: Largest real fused-group member shape: dense MLP gate/up
#: (``glm_linear_shapes``: rows = intermediate_size 12288, columns =
#: hidden_size 4096).
DENSE_GATE_UP_SHAPE = (12288, 4096)
#: Routed expert gate/up member shape (moe_intermediate_size 2048).
ROUTED_GATE_UP_SHAPE = (2048, 4096)

#: The 8M refusal is the adoption gate. This file pins it; any move
#: re-qualifies every count below.
GUARD_PAIRS = 8_000_000


@pytest.fixture(scope="module")
def installed_runtime():
    return trc.installed_runtime_snapshot()


@pytest.fixture(scope="module")
def licence(installed_runtime):
    return trc.read_tessera_contract(
        installed_runtime.path, installed_runtime.sha256, "installed").fused_module


@pytest.fixture(scope="module")
def expand_menu(installed_runtime):
    from tessera import manifest
    from prismaquant import tessera_footprint

    cells = json.loads(installed_runtime.raw)["lane_eligibility"]["cells"]
    schedule = lru_cache(maxsize=1024)(manifest.bresenham_rate_schedule)
    validate = partial(manifest.validate_rate_schedule, memo={})

    def expand(shape, family, structure):
        cell = next(c for c in cells if c["family"] == family and c["structure"] == structure)
        context = ServingContext(
            platform=cell["platform"], structure=structure, residency="resident",
            runtime_image=cell["runtime"]["image"],
            execution_mode=cell["runtime"]["execution_modes"][0])
        # Pricing and manifest validation use the same column schedules.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tessera_footprint, "bresenham_rate_schedule", schedule)
            patch.setattr(manifest, "bresenham_rate_schedule", schedule)
            patch.setattr(manifest, "validate_rate_schedule", validate)
            return tm.expand_tessera_menu(shape, mode=tm.MENU_ATTESTED, serving_context=context)

    return expand


def _candidates(names: list[str], rungs) -> dict[str, list[Candidate]]:
    """Member menus from real byte sizes. Costs stay 0.0: pair counts in
    complete-combination mode do not read costs (sorted, never pruned)."""
    return {
        m: [Candidate(fmt=r.format_name, bits_per_param=r.bits_per_param,
                       memory_bytes=r.memory_bytes, predicted_dloss=0.0)
            for r in rungs]
        for m in names
    }


def test_combination_guard_stays_at_8m():
    assert ac._GROUP_FOLD_MAX_PAIRS == GUARD_PAIRS


def test_glm_fused_members_come_from_the_runtime(licence):
    mapping = lane.glm_fused_sibling_leaf_mapping()
    assert {k: list(v) for k, v in mapping.items()} == {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvbfg_a": ["q_proj", "k_proj", "v_proj",
                             "b_proj", "f_a_proj", "g_a_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }
    assert licence.licence_for("q256") == "per_member"
    assert sorted(licence.shared_fields()) == [
        "body", "columns", "family", "grid", "plane", "structure"]
    assert sorted(licence.per_member_fields()) == ["q256", "rows"]


def test_dense_gate_up_fits_in_complete_combination_mode(expand_menu, licence):
    assert DENSE_GATE_UP_SHAPE in domain.GLM53_LINEAR_SHAPES
    dense_menu = expand_menu(DENSE_GATE_UP_SHAPE, "TESSERA_BF16_K1", "dense")
    by_family = Counter(rung.family for rung in dense_menu)
    assert by_family == {"TESSERA_BF16_K1": 511, "TESSERA_E4M3_K1": 511}
    members = ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]
    options = ac.tessera_group_composites(
        members, _candidates(members, dense_menu), 2 * 12288 * 4096,
        licence=licence, preserve_runtime_frontier=True)
    assert len(options) == 522242 < GUARD_PAIRS


def test_routed_gate_up_fits_in_complete_combination_mode(expand_menu, licence):
    """The v69 predicate admits E2M1 R896 beside 512 E4M3 rates on IMG-G."""
    assert ROUTED_GATE_UP_SHAPE in domain.GLM53_LINEAR_SHAPES
    routed_menu = expand_menu(ROUTED_GATE_UP_SHAPE, "TESSERA_E4M3_K1", "routed_moe")
    by_family = Counter(rung.family for rung in routed_menu)
    assert by_family == {"TESSERA_E4M3_K1": 512, "TESSERA_E2M1_K2": 1}
    members = ["model.layers.3.mlp.experts.0.gate_proj",
               "model.layers.3.mlp.experts.0.up_proj"]
    cands = _candidates(members, routed_menu)
    report: dict = {}
    options = ac.tessera_group_composites(
        members, cands, 2 * 2048 * 4096,
        licence=licence, report=report,
        preserve_runtime_frontier=True)
    assert len(options) == 262145
    e4m3 = report["TESSERA_E4M3_K1[grid=E4M3,body=WINDOW,plane=channel]"]
    assert e4m3["member_menu"] == [512, 512]
    assert e4m3["fold_frontier"] == [512, 262144]
    assert e4m3["options"] == 262144
    e2m1 = report["TESSERA_E2M1_K2[grid=E2M1x2,body=TCQ,plane=lut16]"]
    assert e2m1["member_menu"] == [1, 1]
    assert e2m1["fold_frontier"] == [1, 1]
    assert e2m1["options"] == 1
    assert max(step for cell in report.values()
               if isinstance(cell, dict) and "fold_frontier" in cell
               for step in cell["fold_frontier"]) == 262144 < GUARD_PAIRS


def test_six_member_kda_group_carries_no_tessera_menu(licence):
    """The largest member-count group (6 KDA projections) is pinned, so
    its stock-only menu never reaches the fold and the cap is moot."""
    from prismaquant import format_registry as fr

    assert fr.promotion_class_for("NVFP4") == "NVFP4"
    members = [f"model.layers.0.self_attn.{leaf}" for leaf in
               ("q_proj", "k_proj", "v_proj",
                "b_proj", "f_a_proj", "g_a_proj")]
    cands = {m: [Candidate(fmt="NVFP4", bits_per_param=4.0,
                            memory_bytes=4096 * 4096 // 2,
                            predicted_dloss=1.0)]
             for m in members}
    report: dict = {}
    assert ac.tessera_group_composites(
        members, cands, 6 * 4096 * 4096,
        licence=licence, report=report) == []
    assert report == {}
