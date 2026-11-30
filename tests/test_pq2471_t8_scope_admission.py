"""PQ #2471 scope probe: the #2459 authorization names live admission cells.

This module checks no prose. It reads the live v2 pin and the packaged
contract through the production admission path. It asserts the eight
cells the #2459 authorization names admit at their stated scope, and
that excluded scopes refuse. The dated prose record in
``docs/results/`` carries the serve evidence; static review reads it.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_render as tr

IMAGE_5BE13705 = (
    "localhost/prismaquant/spark-vllm-nccl230@sha256:"
    "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a"
)

AUTHORIZED = (
    ("TESSERA_BF16_K1", "dense", "batch", (832, 880, 960, 1024, 1088), 1),
    ("TESSERA_BF16_K1", "dense", "decode", (832, 880, 960, 1024, 1088), 1),
    ("TESSERA_BF16_K1", "routed_moe", "batch", (1024,), 1),
    ("TESSERA_BF16_K1", "routed_moe", "decode", (1024,), 1),
    ("TESSERA_E4M3_K1", "dense", "batch", (832, 960, 1024, 1088), 2),
    ("TESSERA_E4M3_K1", "dense", "decode", (832, 960, 1024, 1088), 2),
    ("TESSERA_E4M3_K1", "routed_moe", "batch", (896, 928, 1024, 1088), 2),
    ("TESSERA_E4M3_K1", "routed_moe", "decode", (896, 928, 1024, 1088), 2),
)


@pytest.fixture(scope="module")
def eligibility_cells():
    return lane.load_eligibility_table(contract_path=tr.tessera_serving_contract_path()).cells


@pytest.mark.parametrize("family,structure,regime,rungs,tp", AUTHORIZED)
def test_the_authorized_scope_admits_at_each_stated_rung(
        family, structure, regime, rungs, tp, record_property, eligibility_cells):
    cells = [c for c in eligibility_cells
             if c.family == family and c.structure == structure
             and c.regime == regime and c.runtime_image == IMAGE_5BE13705]
    assert len(cells) == 1, (family, structure, regime)
    cell = deepcopy(cells[0])
    record_property("cell_id", cell.id)
    record_property("evidence_grade", cell.evidence.grade)
    assert tuple(cell.rungs_q256) == rungs
    assert cell.qualification == "device_qualified"
    assert cell.requires_plugin == "tessera"
    assert lane.cell_evidence_admits(cell)[0]
    context = lane.ServingContext(
        platform="sm_121", structure=structure, residency="resident",
        runtime_image=IMAGE_5BE13705, execution_mode="eager")
    assert lane.cell_matches_serving_context(cell, context)
    for rung in rungs:
        assert cell.covers_rate(rung), (cell.id, rung)
    assert not cell.covers_rate(1), cell.id


def test_authorization_stays_within_the_current_tp_ceiling():
    from prismaquant.tessera_menu import tessera_tp_world_attested

    contract = json.loads(tr.tessera_serving_contract_path().read_text())
    assert contract["tensor_parallel"]["semantics"] == "closed_world"
    worlds = {u["unit"]: u["max_world_size"] for u in contract["tensor_parallel"]["units"]}
    for family, _, _, _, tp in AUTHORIZED:
        assert worlds[family] == tp
        assert tessera_tp_world_attested(family, tp) == (True, "")
    for family in ("TESSERA_BF16_K1", "TESSERA_E2M1_K2"):
        assert worlds[family] == 1
        admitted, reason = tessera_tp_world_attested(family, 2)
        assert not admitted
        assert family in reason and "no world_size_receipt" in reason


def test_excluded_scopes_refuse(eligibility_cells):
    vanilla = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    assert not any(c.runtime_image == IMAGE_5BE13705
                   and c.family == "TESSERA_E2M1_K2" for c in eligibility_cells)
    e2m1 = [c for c in eligibility_cells if c.family == "TESSERA_E2M1_K2"]
    assert e2m1
    assert all(c.runtime_image != IMAGE_5BE13705 for c in e2m1)
    streamed = lane.ServingContext(
        platform="sm_121", structure="dense", residency="streamed",
        runtime_image=IMAGE_5BE13705, execution_mode="eager")
    cell = deepcopy(next(c for c in eligibility_cells if c.runtime_image == IMAGE_5BE13705))
    assert not lane.cell_matches_serving_context(cell, streamed)
    compiled = lane.ServingContext(
        platform="sm_121", structure="dense", residency="resident",
        runtime_image=IMAGE_5BE13705, execution_mode="compiled")
    assert not lane.cell_matches_serving_context(cell, compiled)
    vanilla_cells = [c for c in eligibility_cells if c.runtime_image == vanilla]
    assert vanilla_cells
    assert all(c.runtime_image != IMAGE_5BE13705 for c in vanilla_cells)


@pytest.mark.parametrize(
    "profile_name,shape",
    [
        ("tr3_batch", (2048, 12288, 4096)),
        ("tr3_batch", (2049, 2048, 4096)),
        ("speed_batch", (512, 12288, 4096)),
        ("speed_batch", (1024, 2048, 4096)),
        ("speed_batch", (1026, 4096, 1024)),
        ("speed_batch", (1537, 4096, 6144)),
        ("speed_batch", (2048, 12288, 4096)),
        ("speed_decode", (1, 12288, 4096)),
        ("speed_decode", (2, 2048, 4096)),
        ("speed_decode", (4, 4096, 1024)),
    ],
)
def test_fixture_profiles_permit_recorded_regime_shapes(profile_name, shape):
    """The qualification scope must include its prefill and decode inputs."""
    path = (Path(__file__).resolve().parents[1] / "docs" / "results"
            / "pq2471_fixture_profiles_2026-10-09.json")
    profile = json.loads(path.read_text())["profiles"][profile_name]
    m, n, k = shape
    assert m in profile["token_rows"], (profile_name, shape)
    assert [n, k] in profile["dense_nk"], (profile_name, shape)
    if (n, k) == (2048, 4096):
        assert [n, k] in profile["routed_moe_nk"], (profile_name, shape)
