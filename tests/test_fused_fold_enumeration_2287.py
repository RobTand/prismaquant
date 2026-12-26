"""Complete combination counts for synthetic dense and routed menus."""
import pytest

from prismaquant import allocator_candidates as ac
from prismaquant.allocator_solver import Candidate
from prismaquant.glm_fused_ownership import glm_fused_sibling_leaf_mapping
from tests.pact_shared_fixtures import FusedModuleLicence, synthetic_rate_lane

GUARD_PAIRS = 8_000_000


def test_combination_guard_stays_at_8m():
    assert ac._GROUP_FOLD_MAX_PAIRS == GUARD_PAIRS


def test_glm_fused_member_mapping():
    mapping = glm_fused_sibling_leaf_mapping()
    assert {k: list(v) for k, v in mapping.items()} == {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvbfg_a": ["q_proj", "k_proj", "v_proj",
                             "b_proj", "f_a_proj", "g_a_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }


@pytest.mark.parametrize("structure,counts,expected", [
    ("mlp", {"PQ_BF16": 511, "PQ_FP8": 511}, 522242),
    ("mlp.experts.0", {"PQ_FP8": 512, "PQ_FP4": 1}, 262145),
])
def test_complete_fold_stays_within_guard(synthetic_rate_lane, structure, counts, expected):
    members = [f"model.layers.0.{structure}.{role}_proj" for role in ("gate", "up")]
    candidates = [Candidate(f"{family}_R{q}", 0., q, 0.)
                  for family, count in counts.items() for q in range(896, 896 + count)]
    report = {}
    options = ac.rate_group_composites(
        members, dict.fromkeys(members, candidates), 2 * 2048 * 4096,
        licence=FusedModuleLicence(), report=report, preserve_runtime_frontier=True)
    assert len(options) == expected < GUARD_PAIRS
    for family, count in counts.items():
        cell, = [v for k, v in report.items() if k.startswith(family + "[")]
        assert cell["member_menu"] == [count, count]
        assert cell["fold_frontier"] == [count, count * count]
        assert cell["options"] == count * count


def test_stock_kda_group_bypasses_the_fold(synthetic_rate_lane):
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
    assert ac.rate_group_composites(
        members, cands, 6 * 4096 * 4096,
        licence=FusedModuleLicence(), report=report) == []
    assert report == {}
