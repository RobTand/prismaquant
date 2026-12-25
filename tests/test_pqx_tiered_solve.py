"""PACT tiers of a PQX campaign: strict candidate cells, rank budgets, the B2 pool reader and the solve stage. CPU only, under 1 GiB."""
import copy
from fractions import Fraction
import itertools
import json
import random

import numpy as np
import pytest

from prismaquant import pact_campaign, pact_campaign_plan as planner
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_routed_tiered_dp import TieredDPConfig, solve_owner_tiers, solve_tiered_frontier, solve_tiered_per_expert_dp, tier_table
from prismaquant.pqx_b2_pool import CONTRACT, SCHEMA, pool_cost_document, pool_leaves
from prismaquant.pqx_schedule import pqx_cohorts, pqx_schedule_info, validate_pqx_assignment
from prismaquant.urtq_names import format_urtq_name
from prismaquant.urtq_spec import parse_urtq_format_name, urtq_linear_bytes
from tests.test_pqx_campaign_plan import served

RUNGS = (256, 384, 512, 640, 768, 896)
CONFIG = TieredDPConfig(RUNGS, min_rung_q256=256, prior_beta=0)
ROLES = ("gate", "up"), ("down",)


def _losses(seed, experts, rungs=RUNGS):
    rng = random.Random(seed)
    weight = [10 ** rng.uniform(-2, 2) for _ in range(experts)]
    return np.array([[w * 4.0 ** (-q / 256) * rng.uniform(0.9, 1.1) for q in rungs] for w in weight])


def _brute(losses, available, total):
    best = min((sum(losses[e, k] for e, k in enumerate(pick)), pick) for pick in itertools.product(range(losses.shape[1]), repeat=len(losses))
               if sum(RUNGS[k] for k in pick) == total and all(available[e, k] for e, k in enumerate(pick)))
    return best[0], tuple(RUNGS[k] for k in best[1])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_low_rung_tiers_equal_brute_force_with_escaped_cells(seed):
    losses, rng = _losses(seed, 5), random.Random(seed)
    available = np.array([[k > 1 or rng.random() > 0.5 for k in range(6)] for _ in range(5)])
    targets = [512, 640, 768]
    for (rungs, loss), target in zip(solve_owner_tiers(losses, available, [(0,)] * 5, targets, CONFIG), targets):
        want, _ = _brute(losses, available, 5 * target)
        assert loss == pytest.approx(want, rel=1e-12) and sum(rungs) == 5 * target
        assert all(available[e, RUNGS.index(q)] for e, q in enumerate(rungs))


def test_the_default_floor_stays_and_the_low_floor_is_explicit():
    with pytest.raises(ValueError, match="below the min_rung_q256 floor R512"):
        TieredDPConfig(RUNGS)
    assert TieredDPConfig(RUNGS, min_rung_q256=256).tier_rungs == RUNGS and TieredDPConfig().tier_rungs == (512, 640, 768)


def test_the_cheapest_loss_of_an_escaped_cell_is_never_taken():
    """The escaped cell has loss zero in the matrix. Without the mask the DP would take it for each expert."""
    losses = np.array([[0.0, 5, 4, 3, 2, 1]] * 4)
    available = np.ones((4, 6), dtype=bool)
    assert solve_tiered_per_expert_dp([1] * 4, losses, 256, CONFIG).expert_rungs == (256,) * 4
    available[2, 0] = False
    with pytest.raises(ValueError, match="not reachable"):
        solve_tiered_per_expert_dp([1] * 4, losses, 256, CONFIG, available)
    result = solve_tiered_per_expert_dp([1] * 4, losses, 384, CONFIG, available)
    assert result.expert_rungs[2] != 256 and sum(result.expert_rungs) == 4 * 384
    with pytest.raises(ValueError, match="explicit target_rungs"):
        solve_tiered_frontier([1] * 4, losses, None, CONFIG, available)
    with pytest.raises(ValueError, match="reference cells of the cold half"):
        solve_tiered_per_expert_dp([4, 3, 1, 2], losses, 320, TieredDPConfig(RUNGS, min_rung_q256=256, max_cold_p95_mult=9), available)


def test_the_campaign_targets_are_exact_and_owners_share_nothing():
    """The two-Spark and one-Spark means over 2 x 128 experts. Each owner gets the target, whatever its losses are."""
    losses = np.concatenate([_losses(1, 128), 1000 * _losses(2, 128)])
    owners, targets = [(0,)] * 128 + [(1,)] * 128, [346, 358, 371, 384, 640, 672, 704, 730]
    solved = solve_owner_tiers(losses, np.ones((256, 6), dtype=bool), owners, targets, CONFIG)
    for (rungs, _), target in zip(solved, targets):
        assert sum(rungs[:128]) == sum(rungs[128:]) == 128 * target
    assert [round(t / 256, 2) for t in (346, 371, 640, 730)] == [1.35, 1.45, 2.5, 2.85]
    pooled = solve_owner_tiers(losses, np.ones((256, 6), dtype=bool), [(0, 1)] * 256, [640], CONFIG)[0]
    assert pooled[1] < solved[4][1] and sum(pooled[0][:128]) < sum(pooled[0][128:])
    assert all(a[1] > b[1] for a, b in zip(solved, solved[1:]))


def _cells(losses):
    return [(e, roles, q, losses[e, k] / 2) for e in range(len(losses)) for roles in ROLES for k, q in enumerate(RUNGS)]


def test_tier_table_refuses_missing_duplicate_and_nonfinite_cells():
    cells = _cells(_losses(3, 3))
    table, available = tier_table(cells, 3, RUNGS)
    assert np.allclose(table, _losses(3, 3)) and available.all()
    escaped = [(e, r, q, None if (e, r, q) == (1, ("down",), 256) else loss) for e, r, q, loss in cells]
    table, available = tier_table(escaped, 3, RUNGS)
    assert not available[1, 0] and available.sum() == 17 and table[1, 0] == 0
    for bad, pattern in ((cells[1:], "missing tier cell"), (cells + cells[:1], "duplicate tier cell"), (cells + [(0, ("up",), 256, 1.0)], "duplicate tier cell"),
                         ([], "missing tier cell"), (cells[:-1] + [(*cells[-1][:3], float("nan"))], "nonfinite"),
                         (cells[:-1] + [(*cells[-1][:3], float("inf"))], "nonfinite"), (cells[:-1] + [(*cells[-1][:3], -1.0)], "negative"),
                         (cells + [(0, ("up",), 1024, 1.0)], "unknown tier cell"), (cells + [(3, ("up",), 256, 1.0)], "unknown tier cell"),
                         ([(e, r, q, None if e == 2 else loss) for e, r, q, loss in cells], r"experts \[2\] have no admitted tier rung")):
        with pytest.raises(ValueError, match=pattern):
            tier_table(bad, 3, RUNGS)


# ---- the pool of the encoder, its B2 receipts and the solve stage ----
MENU = [format_urtq_name(q / 256 if q % 256 else q // 256) for q in RUNGS]
HEAD = format_urtq_name(6)
TEXT = dict(moe_intermediate_size=64, n_routed_experts=4)


def campaign(root, topology="tp1", escaped=(), rows=((0, 4), (4, 6))):
    """A plan of the small DSV4.1 model, its pool markers and two B2 receipts with 30 and 10 active targets."""
    def widen(r):  # The fixture has two experts and an unaligned wkv. The campaign needs URTQ1 on each leaf.
        for layer in ("layers.0", "layers.1"):
            r[f"{layer}.attn.wkv.weight"], r[f"{layer}.attn.wkv.scale"] = ("F8_E4M3", (32, 128)), ("F8_E8M0", (1, 4))
            for e, leaf, part in itertools.product((2, 3), ("w1", "w2", "w3"), ("weight", "scale")):
                r[f"{layer}.ffn.experts.{e}.{leaf}.{part}"] = r[f"{layer}.ffn.experts.0.{leaf}.{part}"]
    spec = served(root, topology, text=dict(edit=widen, n_routed_experts=4), unified_memory=True, compat_profile="extended", must_understand=["per_expert_mixed_k"],
                  candidate_formats=dict(dense=MENU[-3:], routed_moe=MENU, lm_head=[HEAD]))
    planner.build_campaign_plan(spec, root, root / "plan")
    raw = (root / "plan/plan_inputs.json").read_bytes()
    plan, topo = json.loads(raw), json.loads((root / "plan/topology.json").read_bytes())
    menus = {m: [f for _, f in b["candidate_formats"]] for b in topo["blocks"] for m in b["members"]}
    leaf_of, rng = {u: leaf for leaf, u in pool_leaves(plan).items()}, random.Random(5)
    weight = {u: 10 ** rng.uniform(-1, 1) for u in sorted(plan["units"])}
    docs = [dict(schema=SCHEMA, contract=CONTRACT, roster_sha256=plan["roster_sha256"], guard_version="g2", config_sha256=plan["config_sha256"],
                 index_sha256=plan["index_sha256"], draw_sha256="d" * 64, mask_sha256="e" * 64, draw_role="b2_fit", seed=7, probes=2, seq_len=8,
                 probe_distribution="rademacher", temperature=1.0, rows=list(span), active_targets=active, renders={}, contributing={}, b2={})
            for span, active in zip(rows, (30, 10))]
    for i, (unit, menu) in enumerate(sorted(menus.items())):
        n, k = plan["units"][unit]["out_features"], plan["units"][unit]["in_features"]
        name, digest, marker = f"layer/{i}.safetensors", f"{i:064x}", []
        for fmt in menu:
            bad = (unit, fmt) in escaped
            layout = urtq_linear_bytes(k, n, parse_urtq_format_name(fmt))
            marker.append(dict(leaf=leaf_of[unit], format=fmt, shape=[n, k], wire_bytes=layout.disk_bytes, admitted=not bad, guard_version="g2",
                               rejected=["campaign_max_row_rel_frob"] if bad else [], guard=dict(rel_frob=0.4, max_row_rel_frob=2.5 if bad else 0.5, reasons=[])))
        path = root / "pool" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(9))
        path.with_suffix(".json").write_text(json.dumps(dict(rows=marker, files={name: dict(bytes=8, tensors_sha256=digest)}, guard=dict(version="g2"),
                                                             digests={d: plan[d] for d in ("config_sha256", "index_sha256")})))
        for j, doc in enumerate(docs):
            doc["renders"][name], doc["contributing"][leaf_of[unit]] = digest, 3
            doc["b2"][leaf_of[unit]] = {f: weight[unit] * 4.0 ** -parse_urtq_format_name(f) * (1 + j) for f in menu if (unit, f) not in escaped}
    return plan, raw, docs


def test_pool_names_and_row_weighting(tmp_path):
    plan, raw, docs = campaign(tmp_path)
    names = pool_leaves(plan)
    assert names["head"] == "lm_head" and names["layers.0.attn.wo_a.g1"] == "layers.0.attn.wo_a.g1" and len(names) == len(plan["units"])
    doc = pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs)
    unit = "layers.0.ffn.experts.1.w2"
    # 30 targets with loss b and 10 targets with loss 2 b: the mean over 40 targets is 1.25 b.
    assert doc["per_unit"][unit][MENU[0]]["b2"] == pytest.approx(1.25 * docs[0]["b2"][unit][MENU[0]], rel=1e-15)
    assert (doc["completion_tokens"], doc["total_seqs"], doc["sequences_with_gradient"][unit]) == (40, 6, 6)
    assert pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs[::-1]) == doc


def _edit(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


UNIT = "layers.0.ffn.experts.1.w2"
RECEIPT_FAULTS = {
    "other_render": (lambda d: d[0]["renders"].update({k: "f" * 64 for k in d[0]["renders"]}), "scored other bytes"),
    "no_render": (lambda d: d[0]["renders"].clear(), "scored other bytes"),
    "missing_cell": (lambda d: d[1]["b2"][UNIT].pop(MENU[2]), "no B2 on every receipt row span"),
    "missing_leaf": (lambda d: [d[1][k].pop(UNIT) for k in ("b2", "contributing")], "no B2 on every receipt row span"),
    "extra_cell": (lambda d: d[0]["b2"][UNIT].update({HEAD: 1.0}), "does not admit"),
    "nan": (lambda d: d[0]["b2"][UNIT].update({MENU[0]: float("nan")}), "invalid B2"),
    "duplicate_rows": (lambda d: d.append(copy.deepcopy(d[0])), "duplicate rows"),
    "overlap": (lambda d: d[1].update(rows=[3, 6]), "overlapping receipt rows"),
    "other_plan": (lambda d: [x.update(roster_sha256="0" * 64) for x in d], "receipt identity"),
    "encode_draw": (lambda d: [x.update(draw_role="encode") for x in d], "receipt identity"),
    "other_contract": (lambda d: [x.update(contract="bf16") for x in d], "receipt identity"),
    **{k: (lambda d, k=k, v=v: d[1].update({k: v}), "different decisions") for k, v in dict(
        seed=8, probes=3, draw_sha256="1" * 64, mask_sha256="1" * 64, guard_version="g1", extra=1).items()},
    "active_targets": (lambda d: d[1].update(active_targets=0), "active targets"),
    "dead_dense": (lambda d: [x["contributing"].update({"head": 0}) for x in d], "dense unit without a contribution"),
}


@pytest.mark.parametrize("fault", RECEIPT_FAULTS)
def test_receipts_that_do_not_bind_the_pool_are_refused(tmp_path, fault):
    plan, raw, docs = campaign(tmp_path)
    change, pattern = RECEIPT_FAULTS[fault]
    change(docs)
    with pytest.raises(ValueError, match=pattern):
        pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs)


@pytest.mark.parametrize("change,pattern", [
    (lambda m: m["rows"].append(m["rows"][0]), "duplicate cell"),
    (lambda m: m["rows"][0].update(leaf="layers.9.attn.wq_a"), "unknown or duplicate cell"),
    (lambda m: m["rows"][0].update(shape=[1, 1]), "shape or wire bytes"),
    (lambda m: m["rows"][0].update(wire_bytes=1), "shape or wire bytes"),
    (lambda m: m["rows"][0].update(admitted=False), "contradictory guard verdict"),
    (lambda m: m["rows"][0]["guard"].update(reasons=["row"]), "contradictory guard verdict"),
    (lambda m: m["guard"].update(version="g1"), "another row-collapse guard"),
    (lambda m: m["digests"].update(config_sha256="0" * 64), "another checkpoint"),
    (lambda m: m["files"].update(other=dict(bytes=1, tensors_sha256="0" * 64)), "one file"),
    (lambda m: next(iter(m["files"].values())).update(bytes=10), "not that of its file"),
])
def test_markers_that_contradict_the_plan_are_refused(tmp_path, change, pattern):
    plan, raw, docs = campaign(tmp_path)
    _edit(tmp_path / "pool/layer/0.json", change)
    with pytest.raises(ValueError, match=pattern):
        pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs)


def test_a_missing_marker_or_a_repeated_pool_cell_is_refused(tmp_path):
    plan, raw, docs = campaign(tmp_path)
    marker = tmp_path / "pool/layer/0.json"
    text = json.loads(marker.read_text())
    copy_name = "layer/copy.safetensors"
    (tmp_path / "pool" / copy_name).write_bytes(bytes(9))
    (tmp_path / "pool/layer/copy.json").write_text(json.dumps(text | dict(files={copy_name: next(iter(text["files"].values()))})))
    with pytest.raises(ValueError, match="duplicate cell"):
        pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs)
    (tmp_path / "pool/layer/copy.json").unlink()
    marker.unlink()
    with pytest.raises(ValueError, match="does not admit"):
        pool_cost_document(plan, bytes_sha256hex(raw), tmp_path / "pool", docs)


def solve(root, docs, **change):
    """Run the two stages of the handover: the spec file names each input by its digest."""
    pins = lambda name: dict(path=name, sha256=bytes_sha256hex((root / name).read_bytes()))
    receipts = [dict(path=f"b2_{i}.json", sha256=write(root, f"b2_{i}.json", codec.encoded(doc))["sha256"]) for i, doc in enumerate(docs)]
    spec = dict(lane="pqx", plan_inputs=pins("plan/plan_inputs.json"), topology=pins("plan/topology.json"), b2_pool=dict(root="pool", receipts=receipts),
                tier_rungs=list(RUNGS), min_rung_q256=256, target_rungs=[384, 640], uniform_rungs=[384, 640], device_bytes=10**7, reserve_bytes=1000,
                context_tokens=8, sequences=1) | change
    (root / "solve.json").write_text(json.dumps(spec))
    pact_campaign.main(["solve", str(root / "solve.json"), str(root / "solved")])
    return json.loads((root / "solved/tiered_frontier.json").read_bytes())


@pytest.mark.parametrize("topology", ["tp1", "tp2", "ep2", "pp2"])
def test_solve_stage_publishes_tiers_and_controls_for_each_topology(tmp_path, topology):
    plan, _, docs = campaign(tmp_path, topology)
    out = solve(tmp_path, docs)
    arms, routed = out["arms"], [u for u in plan["units"] if ".experts." in u]
    assert set(arms) == {"tier-384", "tier-640", "uniform-384", "uniform-640"} and {a["status"] for a in arms.values()} == {"complete"}
    loss = {}
    for name, arm in arms.items():
        (point,), rung = arm["points"].values(), int(name.partition("-")[2])
        assignment = json.loads((tmp_path / "solved" / point["assignment"]["path"]).read_bytes())
        assert assignment.keys() == plan["units"].keys() and assignment["lm_head"] == HEAD
        bits = {u: parse_urtq_format_name(assignment[u]) for u in routed}
        for rank in {plan["units"][u].get("rank") for u in routed}:
            mine = [b for u, b in bits.items() if plan["units"][u].get("rank") == rank]
            assert sum(mine) / len(mine) == rung / 256
        assert all(bits[u] == bits[u[:-1] + "1"] for u in routed)  # One rung for w1, w2 and w3.
        # The caps are loose, so each dense unit takes its best rate.
        assert {f for u, f in assignment.items() if u not in routed and u != "lm_head"} == {MENU[-1]}
        assert all(a <= b for a, b in zip(arm["resident_by_rank"], out["resident_caps"])) and arm["routed_mean_bpw"] == str(Fraction(rung, 256))
        loss[name] = Fraction(arm["loss"]) / Fraction(arm["loss_scale"])
        if name.startswith("uniform"):
            assert set(bits.values()) == {rung / 256} and arm["tier_counts"] == {str(rung): 8}
    assert loss["tier-384"] < loss["uniform-384"] and loss["tier-640"] < loss["uniform-640"] < loss["tier-384"]
    assert arms["tier-640"]["wire_bytes"] == arms["uniform-640"]["wire_bytes"]


def test_expert_parallel_owners_are_equal_ranges_in_rank_order(tmp_path):
    _, _, docs = campaign(tmp_path, "ep2")
    solve(tmp_path, docs)
    schedule = json.loads((tmp_path / "solved/schedule.json").read_bytes())
    assert pqx_schedule_info(schedule, verify_options=True).degree == 2
    # Four experts: ranks 0, 0, 1, 1 only. Expert 0 with one projection on another rank is refused also.
    stack = "layers.1.ffn.experts"
    for owners in ((1, 1, 0, 0), (0, 1, 0, 1), (0, 0, 0, 1), (0, 1, 1, 1)):
        moved = {u: dict(n, rank=owners[int(u.split(".")[4])]) if u.startswith(stack + ".") else n for u, n in schedule["units"].items()}
        with pytest.raises(ValueError, match="split PQX stage cohort"):
            pqx_schedule_info(dict(schedule, units=moved))
    apart = dict(schedule["units"], **{f"{stack}.0.w2": dict(schedule["units"][f"{stack}.0.w2"], rank=1)})
    with pytest.raises(ValueError, match="split PQX stage cohort"):
        pqx_schedule_info(dict(schedule, units=apart))
    with pytest.raises(ValueError, match="split PQX stage cohort"):
        validate_pqx_assignment({u: MENU[3] for u in apart if u.startswith(stack + ".0.")}, apart, pqx_cohorts(
            apart, True, compat_profile="extended", must_understand=["per_expert_mixed_k"])[1], True, 2, compat_profile="extended")


def test_solve_stage_avoids_escapes_and_records_refused_and_infeasible_arms(tmp_path):
    escaped = {("layers.1.ffn.experts.2.w2", MENU[1]), ("layers.1.ffn.experts.2.w1", MENU[0]), ("layers.0.attn.wo_a.g1", MENU[-1])}
    plan, _, docs = campaign(tmp_path, escaped=escaped)
    fixed = plan["fixed_resident"][0]
    whole = solve(tmp_path, docs)
    assert whole["arms"]["uniform-384"] == dict(status="refused_escaped_cells", experts=[["layers.1.ffn.experts", 2]])
    assert whole["escaped_expert_rungs"] == {"256": 1, "384": 1, "512": 0, "640": 0, "768": 0, "896": 0}
    (point,), = (whole["arms"]["tier-384"]["points"].values(),)
    chosen = json.loads((tmp_path / "solved" / point["assignment"]["path"]).read_bytes())
    assert not escaped & set(chosen.items()) and chosen["layers.0.attn.wo_a.g1"] == MENU[-2]
    with pytest.raises(ValueError, match="duplicate field"):  # A repeated format never replaces the first one.
        read_pin(tmp_path, write(tmp_path, "twice.json", b'{"b2": {"u": {"f": 1, "f": 2}}}'))
    # A cap between the two means keeps the low arm and records the high arms.
    low, high = (whole["arms"][k]["resident_by_rank"][0] for k in ("tier-384", "tier-640"))
    assert fixed < low < high
    (tmp_path / "solved").rename(tmp_path / "first")
    kv = 8 * plan["kv"]["bytes_per_context_token"][0] + plan["kv"]["window_bytes_per_sequence"][0]
    for i in range(2):
        (tmp_path / f"b2_{i}.json").unlink()
    tight = solve(tmp_path, docs, device_bytes=low + kv + 1000, target_rungs=[384, 896])
    assert tight["resident_caps"] == [low] and tight["arms"]["tier-384"]["resident_by_rank"] == [low]
    assert tight["arms"]["tier-896"]["status"] == "infeasible" and "points" not in tight["arms"]["tier-896"]
