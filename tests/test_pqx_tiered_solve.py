"""PACT tiers of a PQX campaign: strict candidate cells, rank budgets, the B2 pool reader and the solve stage. CPU only, under 1 GiB."""
import copy
from fractions import Fraction
import itertools
import json
import random

import numpy as np
import pytest

from prismaquant import pact_campaign, pqx_b2_pool, pqx_runtime
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.model_profiles import detect_profile
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_routed_tiered_dp import TieredDPConfig, solve_owner_tiers, tier_table
from prismaquant.pqx_b2_pool import pool_leaves, pool_prices, read_pool
from prismaquant.pqx_schedule import pqx_cohorts, pqx_schedule_info, validate_pqx_assignment
from prismaquant.pqx_spec import unit_allows_half_bits
from prismaquant.pqx_tiered_solve import arm_use, check_rungs, deployment, rank_budget
from prismaquant.urtq_spec import parse_urtq_format_name
from tests.pqx_dsv41_fixtures import FLOOR, FOUR, HEAD, IDLE, KV, MENU, RESERVE, RUNGS, assignment_of, campaign, recommit, solve, solve_spec

CONFIG = TieredDPConfig(RUNGS, min_rung_q256=256)
ROLES, ALL = (("gate", "up"), ("down",)), ("gate", "up", "down")


@pytest.fixture(scope="module", autouse=True)
def _host_tiered_solve_runner():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        yield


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
    owners = [(0,)] * 4
    assert solve_owner_tiers(losses, available, owners, (256,), CONFIG)[0][0] == (256,) * 4
    available[2, 0] = False
    with pytest.raises(ValueError, match="not reachable"):
        solve_owner_tiers(losses, available, owners, (256,), CONFIG)
    ((picks, _),) = solve_owner_tiers(losses, available, owners, (384,), CONFIG)
    assert picks[2] != 256 and sum(picks) == 4 * 384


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
    table, available = tier_table(cells, 3, RUNGS, ALL)
    assert (table == np.vectorize(Fraction)(_losses(3, 3) / 2) * 2).all() and available.all()
    escaped = [(e, r, q, None if (e, r, q) == (1, ("down",), 256) else loss) for e, r, q, loss in cells]
    table, available = tier_table(escaped, 3, RUNGS, ALL)
    assert not available[1, 0] and available.sum() == 17 and table[1, 0] == 0
    for bad, pattern in ((cells[1:], "missing tier cell"), (cells + cells[:1], "duplicate tier cell"), (cells + [(0, ("up",), 256, 1.0)], "duplicate tier cell"),
                         ([], "missing tier cell"), (cells[:-1] + [(*cells[-1][:3], float("nan"))], "nonfinite"),
                         (cells[:-1] + [(*cells[-1][:3], float("inf"))], "nonfinite"), (cells[:-1] + [(*cells[-1][:3], -1.0)], "negative"),
                         ([c for c in cells if c[1] != ("down",)], r"missing tier cell \(0, 'down', 256\)"), (cells + [(0, ("side",), 256, 1.0)], "unknown tier cell"),
                         (cells + [(0, ("up",), 1024, 1.0)], "unknown tier cell"), (cells + [(3, ("up",), 256, 1.0)], "unknown tier cell"),
                         ([(e, r, q, None if e == 2 else loss) for e, r, q, loss in cells], r"experts \[2\] have no admitted tier rung")):
        with pytest.raises(ValueError, match=pattern):
            tier_table(bad, 3, RUNGS, ALL)


def test_the_tier_objective_is_exact():
    """Eight experts, one step from 256 to 384. Expert 0 costs 1 at both rungs, expert 7 saves 2^-60. A float64 sum loses that gain and
    keeps the first of two equal sums."""
    tiny = Fraction(1, 2 ** 61)
    losses = np.full((8, 2), 3 * tiny, dtype=object)
    losses[0], losses[7, 0] = Fraction(3), 6 * tiny
    config = TieredDPConfig((256, 384), min_rung_q256=256)
    ((rungs, loss),) = solve_owner_tiers(losses, np.ones((8, 2), dtype=bool), [(0,)] * 8, [272], config)
    assert rungs == (256,) * 7 + (384,) and loss == 3 + 21 * tiny
    ((rungs, _),) = solve_owner_tiers(np.array([[1e16, 1e16], [1.0, 0.0]]), np.ones((2, 2), dtype=bool), [(0,)] * 2, [320], config)
    assert rungs == (256, 384)


@pytest.mark.parametrize("seed", range(6))
def test_wide_exact_losses_equal_rational_enumeration(seed):
    """Losses of very different size, so the sums need several integer limbs."""
    rng = random.Random(seed)
    losses = np.array([[Fraction(rng.getrandbits(53), 2 ** rng.choice((0, 40, 90, 200))) for _ in RUNGS] for _ in range(5)], dtype=object)
    available = np.array([[k > 2 or rng.random() > 0.4 for k in range(6)] for _ in range(5)])
    for (rungs, loss), target in zip(solve_owner_tiers(losses, available, [(0,)] * 5, [512, 640], CONFIG), (512, 640)):
        best = min(sum(losses[e, k] for e, k in enumerate(pick)) for pick in itertools.product(range(6), repeat=5)
                   if sum(RUNGS[k] for k in pick) == 5 * target and all(available[e, k] for e, k in enumerate(pick)))
        assert loss == best == sum(losses[e, RUNGS.index(q)] for e, q in enumerate(rungs)) and sum(rungs) == 5 * target


# ---- the published pool of the encoder, the decision record, the B2 receipts and the solve stage ----
def costs(root, docs, **change):
    spec = solve_spec(root, docs)
    raw = (root / "plan/plan_inputs.json").read_bytes()
    return pool_prices(root, spec["b2_pool"] | change, json.loads(raw), bytes_sha256hex(raw), 1)


UNIT = "layers.0.ffn.experts.1.w2"


def test_a_published_pool_with_equal_local_names_prices_every_cell(tmp_path):
    plan, docs = campaign(tmp_path)
    pool = tmp_path / "pool"
    assert (pool / "L0_experts_0/layer_0/ffn_experts_w2.safetensors").exists() and (pool / "L0_experts_2/layer_0/ffn_experts_w2.safetensors").exists()
    names = pool_leaves(plan)
    assert names["head"] == "lm_head" and names["layers.0.attn.wo_a.g1"] == "layers.0.attn.wo_a.g1" and len(names) == len(plan["units"])
    doc = costs(tmp_path, docs)
    assert doc["per_unit"][UNIT][MENU[0]]["render"]["file"] == "L0_experts_0/layer_0/ffn_experts_w2.safetensors"
    # 30 targets with loss b and 10 targets with loss 2 b: the mean over 40 targets is 1.25 b.
    assert doc["per_unit"][UNIT][MENU[0]]["b2"] == pytest.approx(1.25 * docs[0]["b2"][UNIT][MENU[0]], rel=1e-15)
    assert (doc["completion_tokens"], doc["total_seqs"], doc["sequences_with_gradient"][UNIT]) == (40, 6, 6)
    assert costs(tmp_path, docs[::-1]) == doc


def _edit(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def _evidence(field, value):
    def change(d):
        d[1]["evidence"] = copy.deepcopy(d[1]["evidence"])
        *path, last = field.split(".")
        node = d[1]["evidence"]
        for part in path:
            node = node[part]
        node[last] = value
    return change


RECEIPT_FAULTS = {
    "other_render": (lambda d: d[0]["renders"].update({k: "f" * 64 for k in d[0]["renders"]}), "scored other bytes"),
    "no_render": (lambda d: d[0]["renders"].clear(), "scored other bytes"),
    "extra_render": (lambda d: d[0]["renders"].update(other="f" * 64), "scored other bytes"),
    "missing_cell": (lambda d: d[1]["b2"][UNIT].pop(MENU[2]), "does not score each admitted cell"),
    "missing_leaf": (lambda d: [d[1][k].pop(UNIT) for k in ("b2", "contributing")], "do not cover each row"),
    "extra_cell": (lambda d: d[0]["b2"][UNIT].update({HEAD: 1.0}), "does not admit"),
    "nan": (lambda d: d[0]["b2"][UNIT].update({MENU[0]: float("nan")}), "invalid B2"),
    "bool": (lambda d: d[0]["b2"][UNIT].update({MENU[0]: True}), "invalid B2"),
    "duplicate_rows": (lambda d: d.append(copy.deepcopy(d[0])), "duplicate rows"),
    "dropped_shard": (lambda d: d.pop(), "do not cover each row"),
    "missing_prefix": (lambda d: d.pop(0), "do not cover each row"),
    "gap": (lambda d: d[1].update(rows=[5, 6], active_targets=5), "do not cover each row"),
    "overlap": (lambda d: d[1].update(rows=[3, 6], active_targets=17), "do not cover each row"),
    "past_the_end": (lambda d: d[1].update(rows=[4, 7]), "not rows of the draw"),
    "empty_span": (lambda d: d[1].update(rows=[4, 4]), "not rows of the draw"),
    "active_targets": (lambda d: d[1].update(active_targets=1_000_000), "10 active targets"),
    "loss_without_contribution": (lambda d: d[0]["contributing"].update({UNIT: 0}), "a loss without a contribution"),
    "contribution_count": (lambda d: d[0]["contributing"].update({UNIT: 129}), "invalid contribution count"),
    "dead_dense": (lambda d: [(x["contributing"].update(head=0), x["b2"].update(head={HEAD: 0.0})) for x in d], "dense unit without a contribution"),
    "bool_temperature": (_evidence("b2.temperature", True), "B2 method"),
    "old_schema": (lambda d: d[1].update(schema="prismaquant.pqx_b2_pool.v1"), "another decision, schema"),
    "extra_field": (lambda d: d[1].update(extra=1), "another decision, schema"),
    **{f"evidence.{k}": (_evidence(k, v), "another decision, schema") for k, v in {
        "config_sha256": "1" * 64, "index_sha256": "1" * 64, "source_tensors_sha256": "1" * 64, "roster_sha256": "1" * 64, "pool_manifest_sha256": "1" * 64,
        "identity_sha256": "1" * 64, "bound.generation_id": "stale", "bound.capture_manifest_sha256": "1" * 64, "bound.plan_sha256": "1" * 64, "guard.version": "g1",
        "guard.max_row_rel_frob": 9.0, "b2.contract": "bf16", "b2.writer_sha256": "1" * 64, "b2.draw_sha256": "1" * 64, "b2.mask_sha256": "1" * 64,
        "b2.draw_role": "encode", "b2.seed": 8, "b2.probes": 3, "b2.seq_len": 2000, "b2.probe_distribution": "gaussian", "b2.temperature": 3.0}.items()},
}


def test_receipts_that_do_not_bind_the_decision_are_refused(tmp_path):
    _, good = campaign(tmp_path)
    for name, (change, pattern) in RECEIPT_FAULTS.items():
        docs = copy.deepcopy(good)
        change(docs)
        spec = solve_spec(tmp_path, [])["b2_pool"]
        for i, doc in enumerate(docs):  # NaN is not JSON of the campaign codec, so each file is written as an outsider can.
            (tmp_path / f"b2_{i}.json").write_text(json.dumps(doc))
            spec["receipts"].append(dict(path=f"b2_{i}.json", sha256=bytes_sha256hex((tmp_path / f"b2_{i}.json").read_bytes())))
        raw = (tmp_path / "plan/plan_inputs.json").read_bytes()
        with pytest.raises(ValueError, match="invalid number NaN" if name == "nan" else pattern):
            pool_prices(tmp_path, spec, json.loads(raw), bytes_sha256hex(raw), 1)
            pytest.fail(name)


def test_a_cell_without_a_contribution_in_one_shard_has_a_zero_loss_there(tmp_path):
    _, docs = campaign(tmp_path)
    docs[0]["contributing"][UNIT], docs[0]["b2"][UNIT] = 0, dict.fromkeys(MENU, 0.0)
    doc = costs(tmp_path, docs)
    assert doc["sequences_with_gradient"][UNIT] == 3 and doc["per_unit"][UNIT][MENU[1]]["b2"] == pytest.approx(docs[1]["b2"][UNIT][MENU[1]] / 4)


MARKER = "L0_experts_0/layer_0/ffn_experts_w2.json"


def _row(m):
    return next(r for r in m["rows"] if (r["leaf"], r["format"]) == (UNIT, MENU[0]))


@pytest.mark.parametrize("key", ["rel_frob", "max_row_rel_frob"])
@pytest.mark.parametrize("value", [-.01, True, float("nan"), float("inf"), -float("inf")])
def test_pool_rejects_invalid_guard_measurements(tmp_path, key, value):
    campaign(tmp_path)
    path = tmp_path / "pool" / MARKER
    marker = json.loads(path.read_bytes())
    row = _row(marker)
    row["guard"][key] = value
    header, _ = pqx_b2_pool.pool_file_header(path.with_suffix(".safetensors"))
    with pytest.raises(ValueError, match="guard error"):
        pqx_b2_pool._check_b2_row(row, header, marker["guard"], "expert")


MARKER_FAULTS = [
    (lambda m: _row(m).pop("unit_price"), "routed experts require unit prices"),
    (lambda m: _row(m).update(unit_price=False), "routed experts require unit prices"),
    (lambda m: _row(m).update(unit_price=1), "routed experts require unit prices"),
    (lambda m: m["rows"].append(m["rows"][0]), "duplicate cell"),
    (lambda m: m["rows"][0].update(leaf="layers.9.attn.wq_a"), "lacks a tensor of the cell"),
    (lambda m: m["rows"].pop(), "a tensor without a cell"),
    (lambda m: _row(m).update(shape=[1, 1]), "logical shape"),
    (lambda m: _row(m).update(wire_bytes=1), "rate or wire bytes"),
    (lambda m: _row(m).update(rate=3.5), "rate or wire bytes"),
    (lambda m: _row(m).update(scale_dtype="bf16"), "scale header"),
    (lambda m: _row(m).update(admitted=True, rejected=[]), "contradictory guard verdict"),  # The auditor's cleared rejection.
    (lambda m: _row(m)["guard"].update(max_row_rel_frob=0.5), "contradictory guard verdict"),
    (lambda m: _row(m)["guard"].update(reasons=["row"]), "contradictory guard verdict"),
    (lambda m: _row(m)["guard"].update(max_row_rel_frob=None), "contradictory guard verdict"),
    (lambda m: m["rows"][-1].update(proxy_error=None), "contradictory guard verdict"),
    (lambda m: m["rows"][-1].update(proxy_error=-1.0), "contradictory guard verdict"),
    (lambda m: _row(m).update(guard=dict(reasons=[])), "guard record"),
    (lambda m: _row(m).update(guard_version="stale"), "guard record"),
    (lambda m: m["guard"].update(version="stale"), "another job or row-collapse guard"),
    (lambda m: m["guard"].update(max_row_rel_frob=9.0), "another job or row-collapse guard"),
    (lambda m: m["bind"].update(generation_id="stale"), "another job or row-collapse guard"),
    (lambda m: m["bind"].update(claim="other"), "another job or row-collapse guard"),
    (lambda m: m["digests"].update(config_sha256="0" * 64), "another checkpoint"),
    (lambda m: m["files"].update(other=dict(bytes=1, tensors_sha256="0" * 64)), "not that of its file"),
    (lambda m: next(iter(m["files"].values())).update(tensors_sha256="0" * 64), "not that of its file"),
]


def test_a_changed_marker_is_refused_by_its_digest_and_by_its_content(tmp_path):
    _, docs = campaign(tmp_path, escaped={(UNIT, MENU[0])})
    marker, pristine = tmp_path / "pool" / MARKER, {p: p.read_bytes() for p in (tmp_path / "pool").rglob("*.json")}
    for change, pattern in MARKER_FAULTS:
        _edit(marker, change)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            costs(tmp_path, docs)
        recommit(tmp_path, docs)  # The pool owner publishes the same fault with valid digests.
        with pytest.raises(ValueError, match=pattern):
            costs(tmp_path, docs)
            pytest.fail(pattern)
        for path, data in pristine.items():
            path.write_bytes(data)
        recommit(tmp_path, docs)
    assert costs(tmp_path, docs)["per_unit"][UNIT][MENU[0]]["guard"]["reasons"] == ["campaign_max_row_rel_frob"]


def test_a_pool_of_another_roster_is_refused(tmp_path):
    plan, _ = campaign(tmp_path)
    evidence = json.loads((tmp_path / "decision.json").read_bytes())["evidence"]
    assert len(read_pool(tmp_path / "pool", plan, evidence, 1)) == 2 * (4 + 8 + 3) * 3 + 2 * 12 * 6 + 1
    less = plan | dict(expert_units={u: r for u, r in plan["expert_units"].items() if u != UNIT})
    with pytest.raises(ValueError, match=f"unknown or duplicate cell {UNIT}"):
        read_pool(tmp_path / "pool", less, evidence, 1)
    wide = plan | dict(units=plan["units"] | {UNIT: dict(plan["units"][UNIT], in_features=128)})
    with pytest.raises(ValueError, match="the shape differs from the plan"):
        read_pool(tmp_path / "pool", wide, evidence, 1)


def test_workers_change_no_output_byte_and_no_refusal(tmp_path):
    _, docs = campaign(tmp_path)
    trees = []
    for workers in (1, 3):
        solve(tmp_path, docs, workers=workers)
        trees.append({p.relative_to(tmp_path / "solved"): p.read_bytes() for p in (tmp_path / "solved").rglob("*") if p.is_file()})
        (tmp_path / "solved").rename(tmp_path / f"solved_{workers}")
    assert trees[0] == trees[1] and len(trees[0]) > 12
    for part in ("L1_dense", "L0_experts_2"):  # Two faults: the first one in name order is reported.
        _edit(tmp_path / "pool" / part / "COMPLETE.json", lambda d: d.update(schema="other"))
    pool = solve_spec(tmp_path, docs)["b2_pool"]
    raw, seen = (tmp_path / "plan/plan_inputs.json").read_bytes(), []
    for workers in (1, 3):
        with pytest.raises(ValueError) as error:
            pool_prices(tmp_path, pool, json.loads(raw), bytes_sha256hex(raw), workers)
        seen.append(str(error.value))
    assert seen[0] == seen[1] and "L0_experts_2" in seen[0]


def test_missing_and_extra_units_and_files_are_refused(tmp_path):
    _, docs = campaign(tmp_path)
    pool, data = tmp_path / "pool", (tmp_path / "pool" / MARKER).with_suffix(".safetensors")
    for path, pattern in ((pool / "L9_dense/x", "extra pool units"), (pool / "notes.json", "extra pool units"), (pool / "head/notes.json", "head: missing or extra files"),
                          (pool / "head/extra.safetensors", "head: missing or extra files")):
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
        with pytest.raises(ValueError, match=pattern):
            costs(tmp_path, docs)
        path.unlink()
        if path.parent.name == "L9_dense":
            path.parent.rmdir()
    held = data.read_bytes()
    data.unlink()
    with pytest.raises(ValueError, match="L0_experts_0: missing or extra files"):
        costs(tmp_path, docs)
    for cut in (held[:-2], held + b"x"):
        data.write_bytes(cut)
        with pytest.raises(ValueError, match="ffn_experts_w2.safetensors: "):
            costs(tmp_path, docs)
    data.unlink()
    (tmp_path / "elsewhere").write_bytes(held)
    data.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="L0_experts_0: a symbolic link"):
        costs(tmp_path, docs)
    data.unlink()
    data.write_bytes(held)
    (pool / "head").rename(tmp_path / "head")
    with pytest.raises(ValueError, match="extra pool units"):
        costs(tmp_path, docs)
    (tmp_path / "head").rename(pool / "head")
    costs(tmp_path, docs)


@pytest.mark.parametrize("change,pattern", [
    (lambda e: e["b2"].update(temperature=True), "B2 method"), (lambda e: e["b2"].update(temperature=2.), "B2 method"),
    (lambda e: e["b2"].update(probe_distribution="gaussian"), "B2 method"),
    (lambda e: e["b2"].update(temperature=-8), "B2 method"), (lambda e: e["b2"].update(seq_len=0), "B2 method"), (lambda e: e["b2"].update(probes=0), "B2 method"),
    (lambda e: e["b2"].update(draw_role="encode"), "B2 method"), (lambda e: e["b2"].update(contract="bf16"), "B2 method"), (lambda e: e["b2"].pop("seed"), "evidence fields"),
    (lambda e: e.update(extra=1), "evidence fields"), (lambda e: e["bound"].pop("generation_id"), "evidence fields"), (lambda e: e["guard"]["base"].update(rel_frob=9), "guard policy"),
    (lambda e: e["guard"].update(max_row_rel_frob=None), "guard policy"), (lambda e: e.update(identity_sha256="x"), "decision digests"),
    (lambda e: e.update(roster_sha256="1" * 64), "another checkpoint or roster"), (lambda e: e.update(config_sha256="1" * 64), "another checkpoint or roster"),
    (lambda e: e["b2"].update(mask_sha256="1" * 64), "completion mask"), (lambda e: e["b2"].update(seq_len=15), "completion mask"),
    (lambda e: e["bound"].update(generation_id="stale"), "another generation or identity"), (lambda e: e.update(identity_sha256="1" * 64), "another generation or identity"),
    (lambda e: e["bound"].update(plan_sha256="1" * 64), "pool manifest is of another decision"),
])
def test_a_decision_that_contradicts_the_campaign_is_refused(tmp_path, change, pattern):
    _, docs = campaign(tmp_path)
    _edit(tmp_path / "decision.json", lambda d: change(d["evidence"]))
    with pytest.raises(ValueError, match=pattern):
        costs(tmp_path, [doc | dict(evidence=json.loads((tmp_path / "decision.json").read_bytes())["evidence"]) for doc in docs])


def test_a_solve_needs_the_pinned_decision_draw_and_capture(tmp_path, capsys):
    _, docs = campaign(tmp_path)
    pool = solve_spec(tmp_path, docs)["b2_pool"]
    for field in ("decision", "draw", "capture_manifest", "source_tensors", "source_sha256", "receipts"):
        with pytest.raises(ValueError, match="b2_pool needs a decision"):
            costs(tmp_path, docs, **{field: []}) if field == "receipts" else pool_prices(tmp_path, {k: v for k, v in pool.items() if k != field}, None, None)
    for ref in (dict(path="absent", sha256=None), dict(pool["decision"], byte_count=1)):
        with pytest.raises(ValueError, match="decision needs a SHA-256 pin"):
            costs(tmp_path, docs, decision=ref)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):  # A changed record under the old pin.
        costs(tmp_path, docs, decision=dict(path="decision.json", sha256="0" * 64))
    doc = write(tmp_path, "raw_costs.json", codec.encoded(costs(tmp_path, docs)))
    with pytest.raises(SystemExit):  # A cost document without the chain of proof is not an input.
        solve(tmp_path, docs, sensitivity=[doc])
    assert "unsupported PQX solve fields ['sensitivity']" in capsys.readouterr().err


def _repin(root, change, *, approve):
    """Change the plan as its owner can, and pin the new file. ``approve`` also puts it in the decision."""
    _edit(root / "plan/plan_inputs.json", change)
    if approve:
        sha = bytes_sha256hex((root / "plan/plan_inputs.json").read_bytes())
        _edit(root / "decision.json", lambda d: d["plans"].update({k: sha for k in d["plans"]}))


def _one_rank(plan):
    for name, unit in plan["units"].items():
        if name.startswith("layers.1.ffn.experts."):
            unit["rank"] = 0


@pytest.mark.parametrize("change,pattern", [
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g0": p["source_rows"]["layers.0.attn.wo_a.g1"]}), "differ from the roster digest"),
    (lambda p: p["units"]["layers.0.attn.wq_a"].update(in_features=256), "differ from the roster digest"),
    (lambda p: p.update(q_half_bits=False), "a unit allows half rates"),
    (_one_rank, "not placed as ep2 places them"),
    (lambda p: p["kv"].update(bytes_per_context_token=[0, 0]), None),
])
def test_a_repinned_plan_is_refused(tmp_path, capsys, change, pattern):
    _, docs = campaign(tmp_path, "ep2")
    _repin(tmp_path, change, approve=False)
    with pytest.raises(SystemExit):
        solve(tmp_path, docs)
    err = capsys.readouterr().err
    assert "does not approve this plan" in err or pattern == "differ from the roster digest" in err
    if pattern:  # An approval cannot make a contradictory plan valid.
        _repin(tmp_path, lambda p: None, approve=True)
        with pytest.raises(SystemExit):
            solve(tmp_path, docs)
        assert pattern in capsys.readouterr().err


def test_a_global_half_rate_prohibition_is_decisive():
    for unit, packed, native in ((dict(allow_half_bits=False, native_half_bits=True), False, True), (dict(q_half_bits=False, native_half_bits=True), False, False),
                                 (dict(allow_half_bits=False), False, False), ({}, True, True)):
        assert [unit_allows_half_bits(unit, "x", native=n) for n in (False, True)] == [packed, native]
    unit = dict(in_features=128, out_features=128, structure="dense", q_half_bits=False, native_half_bits=True)
    with pytest.raises(ValueError, match="fractional URTQ1 rate disabled"):
        validate_pqx_assignment({"x": MENU[1]}, {"x": unit}, {}, True, 1, compat_profile="extended")


@pytest.mark.parametrize("topology", ["tp1", "tp2", "ep2", "pp2"])
def test_solve_stage_publishes_tiers_and_controls_for_each_topology(tmp_path, topology):
    plan, docs = campaign(tmp_path, topology)
    out = solve(tmp_path, docs)
    arms, routed, one = out["arms"], [u for u in plan["units"] if ".experts." in u], topology == "tp1"
    assert set(arms) == ({"tier-336", "tier-368", "uniform-384"} if one else {"tier-384", "tier-640", "uniform-384", "uniform-640"})
    assert {a["status"] for a in arms.values()} == {"complete"}
    loss = {}
    for name, arm in arms.items():
        rung, assignment = int(name.partition("-")[2]), assignment_of(tmp_path, arm)
        assert assignment.keys() == plan["units"].keys() and assignment["lm_head"] == HEAD
        bits = {u: parse_urtq_format_name(assignment[u]) for u in routed}
        for rank in {plan["units"][u].get("rank") for u in routed}:
            mine = [b for u, b in bits.items() if plan["units"][u].get("rank") == rank]
            assert sum(mine) / len(mine) == rung / 256
        assert all(bits[u] == bits[u[:-1] + "1"] for u in routed)  # One rung for w1, w2 and w3.
        # The caps are loose, so PACT gives each dense unit its lowest-loss rate on every topology.
        dense = {(u, f) for u, f in assignment.items() if u not in routed and u != "lm_head"}
        assert all(f == FOUR for _, f in dense) and arm["dense_mix"] == "pact"
        assert all(a <= b for a, b in zip(arm["resident_by_rank"], out["resident_caps"])) and arm["routed_mean_bpw"] == str(Fraction(rung, 256))
        assert Fraction(arm["bpp"]) == Fraction(8 * (arm["wire_bytes"] - out_fixed_wire(tmp_path)), plan["quantizable_params"])
        assert arm["use"] == ("release" if name.startswith("tier") else "control")
        loss[name] = Fraction(arm["loss"]) / Fraction(arm["loss_scale"])
        if name.startswith("uniform"):
            assert set(bits.values()) == {rung / 256} and arm["tier_counts"] == {str(rung): 8}
    if one:
        assert loss["tier-336"] > loss["tier-368"]
    else:
        assert loss["tier-384"] < loss["uniform-384"] and loss["tier-640"] < loss["uniform-640"] < loss["tier-384"]
        assert arms["tier-640"]["wire_bytes"] == arms["uniform-640"]["wire_bytes"]


def out_fixed_wire(root):
    return json.loads((root / "solved/schedule.json").read_bytes())["fixed_wire"]


def test_expert_parallel_owners_are_equal_ranges_in_rank_order(tmp_path):
    _, docs = campaign(tmp_path, "ep2")
    solve(tmp_path, docs)
    schedule = json.loads((tmp_path / "solved/schedule.json").read_bytes())
    assert pqx_schedule_info(schedule, verify_options=True).degree == 2 and schedule["release_topology"] == "ep2"
    # Four experts: ranks 0, 0, 1, 1 only. Expert 0 with one projection on another rank is refused also.
    stack = "layers.1.ffn.experts"
    move = lambda owners: {u: dict(n, rank=owners[int(u.split(".")[4])]) if u.startswith(stack + ".") else n for u, n in schedule["units"].items()}
    for owners in ((1, 1, 0, 0), (0, 1, 0, 1), (0, 0, 0, 1), (0, 1, 1, 1), (0, 0, 0, 0), (1, 1, 1, 1)):
        with pytest.raises(ValueError, match="split PQX stage cohort|not placed as ep2"):
            pqx_schedule_info(dict(schedule, units=move(owners)))
    bare = {k: v for k, v in schedule.items() if k != "release_topology"}  # A plain stage plan can give a whole stack to one rank.
    pqx_schedule_info(dict(bare, units=move((0, 0, 0, 0))))
    for other in ("tp1", "tp2", "pp2"):
        with pytest.raises(ValueError, match=f"not placed as {other}"):
            pqx_schedule_info(dict(schedule, release_topology=other))
    apart = dict(schedule["units"], **{f"{stack}.0.w2": dict(schedule["units"][f"{stack}.0.w2"], rank=1)})
    for bad, pattern in ((schedule, "not placed as ep2"), (bare, "split PQX stage cohort")):
        with pytest.raises(ValueError, match=pattern):
            pqx_schedule_info(dict(bad, units=apart))
    with pytest.raises(ValueError, match="split PQX stage cohort"):
        validate_pqx_assignment({u: MENU[3] for u in apart if u.startswith(stack + ".0.")}, apart, pqx_cohorts(
            apart, True, compat_profile="extended", must_understand=["per_expert_mixed_k"])[1], True, 2, compat_profile="extended")


def test_solve_stage_avoids_escapes_and_records_refused_and_infeasible_arms(tmp_path):
    escaped = {("layers.1.ffn.experts.2.w2", MENU[1]), ("layers.1.ffn.experts.2.w1", MENU[0]), ("layers.0.attn.wo_a.g1", FOUR)}
    plan, docs = campaign(tmp_path, escaped=escaped)
    whole = solve(tmp_path, docs)
    assert whole["arms"]["uniform-384"] == dict(status="refused_escaped_cells", experts=[["layers.1.ffn.experts", 2]])
    assert whole["escaped_expert_rungs"] == {"256": 1, "384": 1, "512": 0, "640": 0, "768": 0, "896": 0}
    chosen = assignment_of(tmp_path, whole["arms"]["tier-368"])
    assert not escaped & set(chosen.items()) and chosen["layers.0.attn.wo_a.g1"] == MENU[-1]
    with pytest.raises(ValueError, match="duplicate field"):  # A repeated format never replaces the first one.
        read_pin(tmp_path, write(tmp_path, "twice.json", b'{"b2": {"u": {"f": 1, "f": 2}}}'))
    # An admission limit between the two means keeps the low arm and records the high arm.
    low, high = (whole["arms"][k]["resident_by_rank"][0] for k in ("tier-336", "tier-368"))
    assert plan["fixed_resident"][0] < low < high
    (tmp_path / "solved").rename(tmp_path / "first")
    tight = solve(tmp_path, docs, admission_limit_bytes=low + whole["bytes_outside_weights"][0] - FLOOR)
    assert tight["resident_caps"] == [low] and tight["arms"]["tier-336"]["resident_by_rank"] == [low]
    assert tight["arms"]["tier-336"]["required_mem_available_bytes"] == [low + whole["bytes_outside_weights"][0]]


def test_the_repaired_control_lifts_only_the_escaped_experts(tmp_path):
    e2, e0 = "layers.1.ffn.experts.2", "layers.0.ffn.experts.0"
    escaped = {(f"{e2}.w2", MENU[1]), (f"{e2}.w1", MENU[1]), (f"{e2}.w3", MENU[2]), (f"{e0}.w2", MENU[1]), *((f"{e0}.w3", f) for f in MENU[4:])}
    plan, docs = campaign(tmp_path, "tp2", escaped=escaped)
    arms = solve(tmp_path, docs, uniform_rungs=[384, 512, 640, 768], uniform_repair_next_rung=True)["arms"]
    # The strict arms stay refused. A repair changes expert 2 (its next admitted rung is 640, not 512) and expert 0 (512), and no other expert.
    assert arms["uniform-384"] == dict(status="refused_escaped_cells", experts=[["layers.0.ffn.experts", 0], ["layers.1.ffn.experts", 2]])
    fixed = arms["uniform-384-repaired"]
    assert (fixed["status"], fixed["use"], fixed["repaired_expert_count"]) == ("complete", "control", 2)
    assert fixed["repaired_experts"] == [dict(expert=["layers.0.ffn.experts", 0], rung=512), dict(expert=["layers.1.ffn.experts", 2], rung=640)]
    assert sorted(fixed["repaired_cells"]) == sorted([[f"{e0}.w2", MENU[1]], [f"{e2}.w1", MENU[1]], [f"{e2}.w2", MENU[1]]])
    chosen = assignment_of(tmp_path, fixed)
    want = {u: MENU[2] if u.startswith(e0 + ".") else MENU[3] if u.startswith(e2 + ".") else MENU[1] for u in chosen if ".experts." in u}
    assert {u: chosen[u] for u in want} == want and not escaped & set(chosen.items())
    assert fixed["routed_mean_bpw"] == str(Fraction(6 * 384 + 512 + 640, 8 * 256)) and Fraction(fixed["bpp"]) > 0
    # Without an escape the two arms are equal. Without an admitted higher rung the repaired arm is refused too.
    same = ("wire_bytes", "resident_by_rank", "loss", "bpp", "tier_counts")
    assert arms["uniform-640-repaired"]["repaired_expert_count"] == 0 and all(arms["uniform-640"][k] == arms["uniform-640-repaired"][k] for k in same)
    assert arms["uniform-768"]["status"] == "refused_escaped_cells"
    assert arms["uniform-768-repaired"] == dict(status="refused_no_higher_rung", experts=[["layers.0.ffn.experts", 0]])


def test_an_arm_above_the_cap_is_infeasible(tmp_path):
    _, docs = campaign(tmp_path, "tp2")
    kv = 124_060_608
    low = solve(tmp_path, docs)["arms"]["tier-384"]["resident_by_rank"][0]
    (tmp_path / "solved").rename(tmp_path / "first")
    tight = solve(tmp_path, docs, kv_cache_bytes=kv, mem_available_bytes=FLOOR + low + kv + (18 << 30), target_rungs=[384, 896])
    assert tight["resident_caps"] == [low] * 2 and tight["arms"]["tier-384"]["resident_by_rank"] == [low] * 2
    assert tight["arms"]["tier-896"]["status"] == "infeasible" and "points" not in tight["arms"]["tier-896"]


# ---- the memory of one Spark and the rates of a release ----
@pytest.fixture(scope="module")
def memory(tmp_path_factory):
    return detect_profile(str(tmp_path_factory.mktemp("model")), config=dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"])).release().memory


PLANS = {t: dict(release_topology=t, kv=dict(bytes_per_context_token=[1790] * n, window_bytes_per_sequence=[2990080] * n)) for t, n in (("tp1", 1), ("tp2", 2))}


@pytest.mark.parametrize("context,cap,top", [(8192, 107_394_538_816, 371), (131072, 104_645_574_592, 371), (1048576, 101_427_000_213, 346)])
def test_the_one_spark_budget_takes_each_measured_term_once(memory, context, cap, top):
    """Include the V1 null block and the measured Stage 4 residual at 128K."""
    kv = {8192: 124_060_608, 131072: 348_562_368, 1048576: 2_024_842_176}[context]  # Exact vLLM V1 minimum: 116,928 * (933 + ceil(tokens / 64)), including 1 null block (#6612).
    budget = dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, context_tokens=context, sequences=1, kv_cache_bytes=kv)
    (got,), (outside,), row = rank_budget(budget, PLANS["tp1"], memory)
    assert (got, row["max_routed_q256"]) == (cap, top) and got + outside + FLOOR == IDLE
    # Planned weights of the mixes 1.35 and 1.45 (R1 audit, P1-7). The buffers of vLLM are in the budget, not in the plan.
    q346, q371 = 97_160_527_808, 103_972_995_008
    assert (q346 <= got, q371 <= got) == (True, context < 1048576)
    assert rank_budget(budget | dict(admission_limit_bytes=108 << 30), PLANS["tp1"], memory)[0][0] == (108 << 30) - outside
    assert rank_budget(budget | dict(context_tokens=context - 1), PLANS["tp1"], memory) == ((got,), [outside], row)


def test_dsv41_one_spark_kv_bytes_includes_vllm_v1_null_block(memory):
    """Regression for #6612: each DeepSeek-V4.1 TP1 context kv_bytes covers full-attention blocks plus vLLM V1's 1 mandatory null block."""
    # DeepSeek-V4.1 hybrid KV layout on vLLM V1 (block_size=64, 116,928 B/block):
    # 932 fixed blocks (7 * 133 sliding-window + 1 compressor-state) + ceil(tokens / 64) context blocks + 1 mandatory vLLM V1 null block = 933 + ceil(tokens / 64).
    block_bytes = 116_928
    base_blocks_incl_null = 933
    tp1 = memory["envelopes"]["tp1"]
    assert tp1["receipt_sha256"] == "c076ca56bdb15e47e829d2299f317b960a560ea91660a8a3ba056f0615c4a325"
    rows = {r["tokens"]: r for r in tp1["contexts"]}
    for tokens in (8192, 131072, 1048576):
        need_blocks = base_blocks_incl_null + ((tokens + 63) // 64)
        assert rows[tokens]["kv_bytes"] == block_bytes * need_blocks, (tokens, rows[tokens]["kv_bytes"])
        with pytest.raises(ValueError, match="does not hold 1 sequences"):
            rank_budget(dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, context_tokens=tokens, sequences=1, kv_cache_bytes=rows[tokens]["kv_bytes"] - 1), PLANS["tp1"], memory)


@pytest.mark.parametrize("topology,change,pattern", [
    ("tp1", dict(context_tokens=0), "positive integers"), ("tp1", dict(sequences=0), "positive integers"), ("tp1", dict(mem_available_bytes=0), "positive integers"),
    ("tp1", dict(sequences=2), "outside the measured envelope"), ("tp1", dict(context_tokens=1048577), "outside the measured envelope"),
    ("tp1", dict(reserve_bytes=1), "a measured envelope sets the reserve"), ("tp2", dict(), "any other topology must state it"),
    ("tp2", dict(reserve_bytes=0), "positive integers"), ("tp2", dict(reserve_bytes=1, context_tokens=0), "positive integers"),
    ("tp2", dict(reserve_bytes=IDLE), "no weight bytes remain"), ("tp1", dict(mem_available_bytes=FLOOR + 1), "no weight bytes remain"),
])
def test_an_unconfigured_budget_is_refused(memory, topology, change, pattern):
    with pytest.raises(ValueError, match=pattern):
        rank_budget(dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, context_tokens=8192, sequences=1, kv_cache_bytes=KV) | change, PLANS[topology], memory)


def test_the_envelope_limits_the_routed_rates(memory, tmp_path, capsys):
    rows = {r["tokens"]: r for r in memory["envelopes"]["tp1"]["contexts"]}
    for context, good, bad in ((8192, (346, 371, 384), (372, 397)), (131072, (346, 371), (384, 397)), (1048576, (346,), (358, 371, 384))):
        check_rungs(good, rows[context], "tp1")
        for q in bad:
            with pytest.raises(ValueError, match=rf"\[{q}\] are outside the envelope at {context} tokens"):
                check_rungs((q,), rows[context], "tp1")
    check_rungs((397,), None, "tp2")
    _, docs = campaign(tmp_path)
    out = solve(tmp_path, docs, target_rungs=[368, 384])
    assert [out["arms"][k]["use"] for k in ("tier-368", "tier-384", "uniform-384")] == ["release", "control", "control"]
    for change in (dict(target_rungs=[400]), dict(context_tokens=131072, kv_cache_bytes=2 * KV), dict(context_tokens=0), dict(reserve_bytes=5)):
        with pytest.raises(SystemExit):
            solve(tmp_path, docs, **change)
    assert capsys.readouterr().err.count("envelope") == 3


def test_pact_controls_dense_on_one_spark_and_rejects_legacy_flag(tmp_path, capsys):
    """PACT controls dense allocation on one Spark without any locked dense_bits envelope or experimental flag."""
    _, docs = campaign(tmp_path)
    out = solve(tmp_path, docs)
    assert "dense_bits" not in out["envelope"] and out["envelope"]["contexts"][0]["tokens"] == 8192
    assert {a["dense_mix"] for a in out["arms"].values()} == {"pact"}
    assert out["arms"]["tier-368"]["use"] == "release"
    chosen = assignment_of(tmp_path, out["arms"]["tier-368"])
    shared_rates = {parse_urtq_format_name(f) for u, f in chosen.items() if ".shared_experts." in u}
    assert shared_rates == {4.0}
    with pytest.raises(SystemExit):
        solve(tmp_path, docs, experimental_dense_mix=True)
    assert "unsupported PQX solve fields ['experimental_dense_mix']" in capsys.readouterr().err


def _brute_joint_optimum(schedule, cap_by_rank):
    """Independent brute-force exact optimum over all (dense, routed-expert) combinations under cap_by_rank."""
    from prismaquant.pqx_schedule import pqx_schedule_info, urtq1_moe_plan_tables
    info = pqx_schedule_info(schedule)
    tables = urtq1_moe_plan_tables(info.units, info.roles, info.gated, info.degree, info.runtime, must_understand=info.must_understand)
    fixed = [info.fixed_resident[r] + sum(v[1][r] for t in tables.values() for v in t.values()) for r in range(info.degree)]
    expert_menus = {}
    dense_blocks = []
    for menu in schedule["blocks"]:
        first = next(iter(menu[0]["assignment"]))
        if first in info.roles:
            expert_menus.setdefault(info.roles[first][:2], []).append(menu)
        else:
            dense_blocks.append(menu)
    # Build per-expert common-rung options (same format across gate/up/down).
    routed_blocks = []
    for exp_key in sorted(expert_menus):
        parts = expert_menus[exp_key]
        fmts = sorted({next(iter(o["assignment"].values())) for o in parts[0]})
        opts = []
        for fmt in fmts:
            matched = [next((o for o in m if set(o["assignment"].values()) == {fmt}), None) for m in parts]
            if all(o is not None for o in matched):
                opts.append((sum(Fraction(o["loss"]) for o in matched),
                             tuple(sum(o["resident_bytes"][r] for o in matched) for r in range(info.degree))))
        routed_blocks.append(opts)
    # Optimize routed experts per owner first (exact DP over brute-force combinations is fast on 8 experts), then combine with dense.
    dense_opts = [[(Fraction(o["loss"]), tuple(o["resident_bytes"])) for o in m] for m in dense_blocks]
    # Use exact subset DP by resident-byte vector over dense_opts, then combine with routed_blocks (exact enumeration over all states).
    dp = {tuple(fixed): Fraction(0)}
    for block in dense_opts + routed_blocks:
        nxt = {}
        for res, loss in dp.items():
            for opt_loss, opt_res in block:
                tot = tuple(a + b for a, b in zip(res, opt_res))
                if all(t <= c for t, c in zip(tot, cap_by_rank)):
                    cand = loss + opt_loss
                    if tot not in nxt or cand < nxt[tot]:
                        nxt[tot] = cand
        dp = nxt
    return min(dp.values()) if dp else None


@pytest.mark.parametrize("topology", ["tp1", "tp2", "ep2", "pp2"])
def test_joint_pact_target_resident_bytes_matches_exact_optimum(tmp_path, topology):
    """Joint PACT (`target_resident_bytes`) allocates dense and routed experts together to exact Fraction optimality across all topologies."""
    root = tmp_path / topology
    plan, docs = campaign(root, topology)
    # Amplify a dense shared_expert unit's sensitivity gap so trading routed bits for dense bits is strictly optimal under a tight cap.
    target_dense = "layers.0.ffn.shared_experts.w2"
    for doc in docs:
        for fmt in MENU[-2:]:
            doc["b2"][target_dense][fmt] = 50.0
        doc["b2"][target_dense][FOUR] = 0.001
    # First solve a baseline to discover exact resident byte range on this topology.
    base = solve(root, docs)
    low_res = max(base["arms"]["tier-336" if topology == "tp1" else "tier-384"]["resident_by_rank"])
    high_res = max(base["arms"]["tier-368" if topology == "tp1" else "tier-640"]["resident_by_rank"])
    mid_cap = (low_res + high_res) // 2
    (root / "solved").rename(root / "base")

    # Solve with target_resident_bytes only (no target_rungs required) at both an integer cap and full cap, plus infeasible tiny cap.
    tiny_cap = plan["fixed_resident"][0]
    joint = solve(root, docs, target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap", mid_cap, tiny_cap])
    assert set(joint["arms"]) == {"pact-cap", f"pact-{mid_cap}", f"pact-{tiny_cap}"}
    assert joint["arms"][f"pact-{tiny_cap}"]["status"] == "infeasible"

    from prismaquant.pqx_tiered_solve import verify_arm
    schedule = json.loads((root / "solved/schedule.json").read_bytes())
    for name, cap_vec in (("pact-cap", tuple(joint["resident_caps"])), (f"pact-{mid_cap}", (mid_cap,) * len(joint["resident_caps"]))):
        arm = joint["arms"][name]
        assert arm["status"] == "complete" and arm["use"] == "release" and arm["dense_mix"] == "pact"
        assert all(a <= c for a, c in zip(arm["resident_by_rank"], cap_vec))
        got_loss = Fraction(arm["loss"]) / Fraction(arm["loss_scale"])
        want_loss = _brute_joint_optimum(schedule, cap_vec)
        assert got_loss == want_loss
        # verify_arm must accept unmodified arm and refuse changes to loss or schedule pin.
        verified_row, verified_assignment = verify_arm(joint, root / "solved", plan, name)
        assert verified_row == arm and verified_assignment[target_dense] == FOUR
        tampered = copy.deepcopy(joint)
        tampered["arms"][name]["loss"] = arm["loss"] + 1
        with pytest.raises(ValueError, match="summary row differs"):
            verify_arm(tampered, root / "solved", plan, name)
        tampered_sched = copy.deepcopy(joint)
        tampered_sched["arms"][name]["schedule"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="another schedule than the planned one"):
            verify_arm(tampered_sched, root / "solved", plan, name)
    # At mid_cap, joint PACT must strictly beat any fixed tier arm that fits mid_cap.
    joint_mid_loss = Fraction(joint["arms"][f"pact-{mid_cap}"]["loss"]) / Fraction(joint["arms"][f"pact-{mid_cap}"]["loss_scale"])
    low_arm_name = "tier-336" if topology == "tp1" else "tier-384"
    low_arm_loss = Fraction(base["arms"][low_arm_name]["loss"]) / Fraction(base["arms"][low_arm_name]["loss_scale"])
    assert joint_mid_loss < low_arm_loss


def test_routing_prior_beta_is_validated_forwarded_and_verified(tmp_path, capsys):
    """Specifying routing_prior_beta forwards to assemble_pqx_prices, shrinks all routed stacks, and is verified against pinned sensitivity."""
    plan, docs = campaign(tmp_path)
    # Give expert 0 of layer 0 zero exposure, and give active experts distinct sensitivities across spans so EB k is finite.
    for j, doc in enumerate(docs):
        for role in ("w1", "w2", "w3"):
            u0 = f"layers.0.ffn.experts.0.{role}"
            doc["contributing"][u0] = 0
            doc["b2"][u0] = dict.fromkeys(MENU, 0.0)
            for e in (1, 2, 3):
                ue = f"layers.0.ffn.experts.{e}.{role}"
                scale = (1.0 + 0.5 * e) * (1.0 + 0.25 * j)
                doc["b2"][ue] = {fmt: scale / (2 ** idx) for idx, fmt in enumerate(MENU)}
    base = solve(tmp_path, docs)
    base_sched = json.loads((tmp_path / "solved/schedule.json").read_bytes())
    assert base_sched["routing_prior"]["schema"] == "prismaquant.pqx_routing_prior.v2"
    assert base_sched["routing_prior"]["source"] == "buhlmann_straub_rate_shape"
    assert base_sched["routing_prior"]["evidence_kind"] == "contributing_row_probe"
    assert set(base_sched["routing_prior"]["stacks"]) == {"layers.0.ffn.experts", "layers.1.ffn.experts"}
    assert base_sched["routing_prior"]["stacks"]["layers.0.ffn.experts"]["zero_exposure_experts"] == 1
    assert base_sched["routing_prior"]["stacks"]["layers.0.ffn.experts"]["monotonicity_inversions"] == 0
    assert len(base_sched["routing_prior"]["stacks"]["layers.0.ffn.experts"]["cells"]) == 3 * len(MENU)
    assert base_sched["routing_prior"]["stacks"]["layers.1.ffn.experts"]["zero_exposure_experts"] == 0

    tight_cap = base["arms"]["tier-336"]["resident_by_rank"][0]
    from prismaquant.pqx_tiered_solve import verify_arm
    # Adding routing_prior_beta to a summary priced without it must fail verify_arm.
    added_beta = copy.deepcopy(base)
    added_beta["inputs"]["routing_prior_beta"] = 0.15
    with pytest.raises(ValueError, match="summary inputs\\['routing_prior_beta'\\] differs from priced inputs"):
        verify_arm(added_beta, tmp_path / "solved", plan, "tier-336")
    (tmp_path / "solved").rename(tmp_path / "base")

    out_lo = solve(tmp_path, docs, target_rungs=[], uniform_rungs=[], target_resident_bytes=[tight_cap], routing_prior_beta=0.01)
    loss_lo = Fraction(out_lo["arms"][f"pact-{tight_cap}"]["loss"]) / Fraction(out_lo["arms"][f"pact-{tight_cap}"]["loss_scale"])
    rung_lo = parse_urtq_format_name(assignment_of(tmp_path, out_lo["arms"][f"pact-{tight_cap}"])["layers.0.ffn.experts.0.w2"])
    (tmp_path / "solved").rename(tmp_path / "beta_lo")
    out_hi = solve(tmp_path, docs, target_rungs=[], uniform_rungs=[], target_resident_bytes=[tight_cap], routing_prior_beta=0.90)
    loss_hi = Fraction(out_hi["arms"][f"pact-{tight_cap}"]["loss"]) / Fraction(out_hi["arms"][f"pact-{tight_cap}"]["loss_scale"])
    rung_hi = parse_urtq_format_name(assignment_of(tmp_path, out_hi["arms"][f"pact-{tight_cap}"])["layers.0.ffn.experts.0.w2"])
    assert out_hi["inputs"]["routing_prior_beta"] == 0.90 and loss_hi != loss_lo and rung_hi > rung_lo
    verify_arm(out_hi, tmp_path / "solved", plan, f"pact-{tight_cap}")
    # Changing or removing routing_prior_beta or topology pin must fail verify_arm.
    for mutate in (lambda d: d["inputs"].update(routing_prior_beta=0.10), lambda d: d["inputs"].pop("routing_prior_beta")):
        changed = copy.deepcopy(out_hi)
        mutate(changed)
        with pytest.raises(ValueError, match="summary inputs\\['routing_prior_beta'\\] differs from priced inputs"):
            verify_arm(changed, tmp_path / "solved", plan, f"pact-{tight_cap}")
    missing_summary_topo = copy.deepcopy(out_hi)
    missing_summary_topo["inputs"].pop("topology")
    with pytest.raises(ValueError, match="summary topology differs from priced topology"):
        verify_arm(missing_summary_topo, tmp_path / "solved", plan, f"pact-{tight_cap}")
    # Re-pinning prices.json without topology, or re-pinning schedule.json with altered routing_prior or routed loss, must fail verify_arm.
    prices_path = tmp_path / "solved/prices.json"
    sched_path = tmp_path / "solved/schedule.json"
    orig_prices, orig_sched = prices_path.read_bytes(), sched_path.read_bytes()
    try:
        prices_no_topo = json.loads(orig_prices)
        prices_no_topo["inputs"].pop("topology")
        raw_no_topo = codec.encoded(prices_no_topo)
        prices_path.write_bytes(raw_no_topo)
        changed_prices = copy.deepcopy(out_hi)
        changed_prices["prices"]["sha256"] = bytes_sha256hex(raw_no_topo)
        with pytest.raises(ValueError, match="summary topology differs from priced topology"):
            verify_arm(changed_prices, tmp_path / "solved", plan, f"pact-{tight_cap}")

        # Alter routing_prior.k in schedule.json and re-pin both schedule.json and prices.json.
        altered_sched = json.loads(orig_sched)
        altered_sched["routing_prior"]["stacks"]["layers.0.ffn.experts"]["k"] = 999.0
        altered_sched["routing_prior"]["stacks"]["layers.0.ffn.experts"]["mode"] = "eb"
        raw_altered_sched = codec.encoded(altered_sched)
        sched_path.write_bytes(raw_altered_sched)
        repinned_prices = json.loads(orig_prices)
        repinned_prices["schedule"]["sha256"] = bytes_sha256hex(raw_altered_sched)
        raw_repinned_prices = codec.encoded(repinned_prices)
        prices_path.write_bytes(raw_repinned_prices)
        changed_prior = copy.deepcopy(out_hi)
        changed_prior["prices"]["sha256"] = bytes_sha256hex(raw_repinned_prices)
        with pytest.raises(ValueError, match="schedule routing_prior differs from recomputed pinned sensitivity moments"):
            verify_arm(changed_prior, tmp_path / "solved", plan, f"pact-{tight_cap}")

        # Keep routing_prior intact, alter one routed block loss, and re-pin schedule.json + prices.json.
        altered_loss = json.loads(orig_sched)
        for blk in altered_loss["blocks"]:
            if ".experts." in next(iter(blk[0]["assignment"])):
                blk[0]["loss"] = "999999"
                break
        raw_altered_loss = codec.encoded(altered_loss)
        sched_path.write_bytes(raw_altered_loss)
        repinned_prices["schedule"]["sha256"] = bytes_sha256hex(raw_altered_loss)
        raw_repinned_prices = codec.encoded(repinned_prices)
        prices_path.write_bytes(raw_repinned_prices)
        changed_loss = copy.deepcopy(out_hi)
        changed_loss["prices"]["sha256"] = bytes_sha256hex(raw_repinned_prices)
        with pytest.raises(ValueError, match="schedule routed block menus or losses differ from recomputed pinned sensitivity"):
            verify_arm(changed_loss, tmp_path / "solved", plan, f"pact-{tight_cap}")
    finally:
        prices_path.write_bytes(orig_prices)
        sched_path.write_bytes(orig_sched)
    # Inflating routed resident_bytes in schedule.json (even affinely) must be refused by verify_options=True.
    from prismaquant.pqx_tiered_solve import planned_arms, release_memory
    inflated_sched = json.loads(orig_sched)
    rungs_map = {fmt: idx for idx, fmt in enumerate(MENU)}
    for blk in inflated_sched["blocks"]:
        first = next(iter(blk[0]["assignment"]))
        if ".experts." in first:
            for opt in blk:
                fmt = next(iter(opt["assignment"].values()))
                if fmt in rungs_map:
                    opt["resident_bytes"] = [b + 256 * rungs_map[fmt] for b in opt["resident_bytes"]]
    with pytest.raises(ValueError, match="PQX wire or resident bytes differ"):
        planned_arms(out_hi["inputs"], plan, release_memory(plan), inflated_sched)
    # Schedule missing routing_prior must fail closed in planned_arms.
    no_prior_sched = json.loads(orig_sched)
    no_prior_sched.pop("routing_prior")
    with pytest.raises(ValueError, match="schedule routing_prior is missing"):
        planned_arms(out_hi["inputs"], plan, release_memory(plan), no_prior_sched)
    # Legacy zero_visit_prior_beta must be refused cleanly.
    with pytest.raises(SystemExit):
        solve(tmp_path, docs, zero_visit_prior_beta=0.15)
    assert "unsupported PQX solve fields ['zero_visit_prior_beta']" in capsys.readouterr().err
    for bad in (0, 0.0, 1, 1.0, -0.1, True, "0.5"):
        with pytest.raises(SystemExit):
            solve(tmp_path, docs, routing_prior_beta=bad)
        assert "routing_prior_beta must lie in (0, 1)" in capsys.readouterr().err


def test_joint_pact_fails_closed_on_incomplete_search(tmp_path, monkeypatch):
    """Incomplete or limit-reached joint PACT subproblems raise fail-closed instead of falling back to min_picks."""
    from prismaquant import pqx_tiered_solve as ts
    from prismaquant.pact_exact_v2 import Limits, SolveResult

    plan, docs = campaign(tmp_path, "tp1")
    out = solve(tmp_path, docs, target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap"])
    schedule = json.loads((tmp_path / "solved/schedule.json").read_bytes())
    memory = ts.release_memory(plan)

    # 1) Tight Rust Limits(max_transitions=1) must raise ValueError cleanly.
    real_solve = ts.solve_pact_v2
    monkeypatch.setattr(ts, "solve_pact_v2", lambda problem, **kw: real_solve(problem, **(kw | dict(limits=Limits(max_transitions=1)))))
    with pytest.raises(ValueError, match="joint PACT subproblem did not complete cleanly"):
        ts.planned_arms(out["inputs"], plan, memory, schedule)

    # 2) Non-complete search_limit with empty points must NOT fall back to min_picks.
    empty_limit = SolveResult("search_limit", False, (), 10, 5, 0, 0, "transition_limit", 0, 0)
    monkeypatch.setattr(ts, "solve_pact_v2", lambda problem, **kw: empty_limit)
    with pytest.raises(ValueError, match="joint PACT subproblem did not complete cleanly"):
        ts.planned_arms(out["inputs"], plan, memory, schedule)

    # 3) Non-complete search_limit with a partial incumbent point must NOT be accepted.
    monkeypatch.setattr(ts, "solve_pact_v2", lambda problem, **kw: real_solve(problem, **kw))
    captured = []
    def _capture(problem, **kw):
        res = real_solve(problem, **kw)
        captured.append(res)
        return SolveResult("search_limit", False, res.points, res.transitions, res.peak_states, 0, 0, "transition_limit", 0, 0)
    monkeypatch.setattr(ts, "solve_pact_v2", _capture)
    with pytest.raises(ValueError, match="joint PACT subproblem did not complete cleanly"):
        ts.planned_arms(out["inputs"], plan, memory, schedule)
    assert captured and captured[0].points


def test_joint_pact_covers_escaped_cells_and_multirank_fallback_paths(tmp_path):
    """Joint PACT matches exact brute-force optimum with escaped cells and on both multi-rank non-symmetric projection branches."""
    from prismaquant.pact_routed_tiered_dp import TieredDPConfig, tier_table
    from prismaquant.pqx_schedule import pqx_schedule_info
    from prismaquant.pqx_tiered_solve import _plan_joint_arms, pin_routed_rungs, routed_menus, verify_arm

    # 1) Escaped routed cells on tp1 with tight mid cap.
    esc_root = tmp_path / "escaped"
    plan, docs = campaign(esc_root, "tp1", escaped={(UNIT, MENU[0]), ("layers.1.ffn.experts.0.w2", MENU[1])})
    base = solve(esc_root, docs, target_rungs=[368], uniform_rungs=[])
    mid_cap = base["arms"]["tier-368"]["resident_by_rank"][0]
    (esc_root / "solved").rename(esc_root / "base")
    joint = solve(esc_root, docs, target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap", mid_cap])
    schedule = json.loads((esc_root / "solved/schedule.json").read_bytes())
    for name, cap_vec in (("pact-cap", tuple(joint["resident_caps"])), (f"pact-{mid_cap}", (mid_cap,))):
        arm = joint["arms"][name]
        assert arm["status"] == "complete"
        assert Fraction(arm["loss"]) / Fraction(arm["loss_scale"]) == _brute_joint_optimum(schedule, cap_vec)
        verify_arm(joint, esc_root / "solved", plan, name)

    # 2) Single-owner multi-rank non-symmetric dense (len(owner_list) == 1, asymmetric dense across 2 ranks)
    #    AND general multi-owner multi-rank fallback (2 disjoint owners + dense block with asymmetric positive bytes on both ranks).
    from prismaquant.pqx_schedule import urtq1_moe_plan_tables
    for label, topo in (("single_owner_asym", "tp2"), ("general_multi_owner_asym", "ep2")):
        root = tmp_path / label
        _, tdocs = campaign(root, topo)
        out_topo = solve(root, tdocs, target_rungs=[384], uniform_rungs=[])
        sched = json.loads((root / "solved/schedule.json").read_bytes())
        # Make one dense block asymmetric with positive bytes on both ranks so neither symmetric_dense nor single_rank_dense holds.
        for block in sched["blocks"]:
            first = next(iter(block[0]["assignment"]))
            if ".experts." not in first:
                n_opt = len(block)
                for k, opt in enumerate(block):
                    b0 = opt["resident_bytes"][0]
                    opt["resident_bytes"] = [b0 + 1024 * k, b0 + 1024 * (n_opt - 1 - k)]
                break
        info = pqx_schedule_info(sched)
        tables = urtq1_moe_plan_tables(info.units, info.roles, info.gated, info.degree, info.runtime, must_understand=info.must_understand)
        fixed = [info.fixed_resident[r] + sum(v[1][r] for t in tables.values() for v in t.values()) for r in range(2)]
        rungs = tuple(out_topo["inputs"]["tier_rungs"])
        config = TieredDPConfig(rungs, min_rung_q256=rungs[0])
        experts, owners, menus, cells = routed_menus(sched, info, config.tier_rungs)
        losses, available = tier_table(cells, len(experts), config.tier_rungs, ("gate", "up", "down"))
        # Pick an asymmetric tight cap between min and max resident totals (including MoE plan tables).
        min_res = [fixed[r] + sum(min(o["resident_bytes"][r] for o in m) for m in sched["blocks"]) for r in range(2)]
        max_res = [fixed[r] + sum(max(o["resident_bytes"][r] for o in m) for m in sched["blocks"]) for r in range(2)]
        cap_vec = ((min_res[0] + max_res[0]) // 2 + 2048, (min_res[1] + max_res[1]) // 2)
        picks = _plan_joint_arms([("pact-test", cap_vec)], sched, info, experts, owners, menus, losses, available, config)["pact-test"]
        pinned = pin_routed_rungs(sched, experts, menus, picks)
        # Exact DP over pinned["blocks"] (each routed stack is already collapsed to its 1-option pinned block).
        dp = {tuple(fixed): Fraction(0)}
        for block in pinned["blocks"]:
            nxt = {}
            for res, loss in dp.items():
                for opt in block:
                    tot = tuple(a + b for a, b in zip(res, opt["resident_bytes"]))
                    if all(t <= c for t, c in zip(tot, cap_vec)):
                        cand = loss + Fraction(opt["loss"])
                        if tot not in nxt or cand < nxt[tot]:
                            nxt[tot] = cand
            dp = nxt
        got_loss = min(dp.values()) if dp else None
        want_loss = _brute_joint_optimum(sched, cap_vec)
        assert got_loss is not None and got_loss == want_loss


def test_owner_tier_tables_curve_matches_brute_enumeration():
    """Seeded randomized verification of OwnerTierTables.curve (with u_floor collapse, ties, and escapes) vs brute force."""
    import itertools
    import random
    import numpy as np
    from prismaquant.pact_routed_tiered_dp import TieredDPConfig, _tier_slots, build_owner_tier_tables

    rng = random.Random(20261228)
    rungs = (256, 384, 512, 768)
    _, costs = _tier_slots(rungs)
    config = TieredDPConfig(rungs, min_rung_q256=256)
    E = 5
    owners = [(0,)] * E
    for _ in range(15):
        losses = np.empty((E, len(rungs)), dtype=object)
        available = np.ones((E, len(rungs)), dtype=bool)
        for e in range(E):
            # Generate weakly decreasing losses with occasional exact ties and random escapes (leaving >= 1 admitted rung).
            vals = sorted([Fraction(rng.randint(0, 12), rng.choice((1, 2, 3, 4))) for _ in range(len(rungs))], reverse=True)
            for k in range(len(rungs)):
                losses[e, k] = vals[k]
            if rng.random() < 0.6:
                available[e, rng.randrange(len(rungs))] = False
            if not available[e].any():
                available[e, 0] = True
        max_u = sum(max(costs[k] for k in range(len(rungs)) if available[e, k]) for e in range(E))
        min_u = sum(min(costs[k] for k in range(len(rungs)) if available[e, k]) for e in range(E))
        tables = build_owner_tier_tables(losses, available, owners, {(0,): max_u}, config)
        # Exact brute-force best loss per reachable slot total.
        best_by_u = {}
        for combo in itertools.product(range(len(rungs)), repeat=E):
            if not all(available[e, k] for e, k in enumerate(combo)):
                continue
            u = sum(costs[k] for k in combo)
            loss = sum((losses[e, k] for e, k in enumerate(combo)), Fraction(0))
            if u not in best_by_u or loss < best_by_u[u]:
                best_by_u[u] = loss
        for u_hi in (min_u, (min_u + max_u) // 2, max_u):
            for u_floor in (-1, min_u, (min_u + u_hi) // 2, u_hi):
                got = tables.curve((0,), u_hi, u_floor)
                # Independent declarative pairwise-dominance oracle over effective slot cost max(u, u_floor).
                admissible = [(u, lf) for u, lf in best_by_u.items() if u <= u_hi]
                expected = tuple(sorted(
                    (u, lf) for u, lf in admissible
                    if not any(
                        (max(u2, u_floor) <= max(u, u_floor) and lf2 <= lf
                         and (max(u2, u_floor) < max(u, u_floor) or lf2 < lf or u2 < u))
                        for u2, lf2 in admissible if u2 != u
                    )
                ))
                assert got == expected
                for u, lf in got:
                    picks, bt_loss = tables.backtrack({(0,): u})
                    assert bt_loss == lf and sum(costs[rungs.index(q)] for q in picks) == u

    # Explicit multi-limb carry (> 2**62) and exact equal-loss tie-breaking cases.
    tiny = Fraction(1, 1 << 70)
    big = Fraction(1 << 70, 1) - 4 * tiny
    limb_losses = np.array([
        [big + 3 * tiny, big + 2 * tiny, big + tiny, big],
        [big + 3 * tiny, big + 2 * tiny, big + tiny, big],
        [big + 3 * tiny, big + 2 * tiny, big + tiny, big],
    ], dtype=object)
    limb_tables = build_owner_tier_tables(limb_losses, np.ones((3, 4), dtype=bool), [(0,)] * 3, {(0,): 12}, config)
    got_limb = limb_tables.curve((0,), 12, 0)
    # Every step reduces loss by tiny regardless of which expert moves; lowest-tier tie-breaking keeps exact steps.
    assert got_limb[0] == (0, 3 * big + 9 * tiny) and got_limb[-1] == (12, 3 * big)
    picks_mid, loss_mid = limb_tables.backtrack({(0,): 2})
    assert loss_mid == 3 * big + 7 * tiny and picks_mid == (512, 256, 256)


def test_the_configured_kv_cache_is_charged_once_and_reaches_the_engine(memory, tmp_path, capsys):
    """The two full runs allocated more KV than one request needs. Charge all allocated bytes."""
    budget = dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, sequences=1)
    for context, kv, cap in ((8192, 268_349_760, 107_250_249_664), (131072, 536_816_448, 104_457_320_512)):
        ((got,), (outside,), row) = rank_budget(budget | dict(context_tokens=context, kv_cache_bytes=kv), PLANS["tp1"], memory)
        assert got == cap and outside == kv + row["reserve_bytes"] + 537_716_544  # The buffers once, and no workspace beside the reserve.
        with pytest.raises(ValueError, match="does not hold 1 sequences"):
            rank_budget(budget | dict(context_tokens=context, kv_cache_bytes=row["kv_bytes"] - 1), PLANS["tp1"], memory)
        with pytest.raises(ValueError, match="positive integers"):
            rank_budget(budget | dict(context_tokens=context), PLANS["tp1"], memory)
    # The archived 128K launcher added 8 MiB. Reconcile that peak without charging the new arm for it.
    assert 99_999_997_888 + 356_950_976 + outside - kv == 111_372_898_304
    (_, (outside,), _) = rank_budget(budget | dict(context_tokens=8192, kv_cache_bytes=268_349_760), PLANS["tp1"], memory)
    assert 104_510_711_552 - 537_716_544 + outside == 112_732_831_744
    two = rank_budget(budget | dict(context_tokens=8192, kv_cache_bytes=KV, reserve_bytes=7), PLANS["tp2"], memory)
    assert two[1] == [KV + 7] * 2
    need = 124_060_608
    with pytest.raises(ValueError, match=f"need {need} B"):
        rank_budget(budget | dict(context_tokens=8192, kv_cache_bytes=need - 1, reserve_bytes=7), PLANS["tp2"], memory)
    flags = {t: deployment(budget | dict(context_tokens=8192, kv_cache_bytes=KV), t, memory) for t in ("tp1", "tp2", "ep2", "pp2")}
    assert flags["tp2"]["args"][10:12] == ["--gpu-memory-utilization", "0.86"]
    assert flags["tp1"] == dict(env=dict(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), args=[
        "--enforce-eager", "--no-enable-prefix-caching", "--max-model-len", "8192", "--max-num-seqs", "1", "--max-num-batched-tokens", "2048", "--kv-cache-memory-bytes", str(KV), "--gpu-memory-utilization", "0.9"])
    assert {t: f["args"][12:] for t, f in flags.items()} == dict(tp1=[], tp2=["--tensor-parallel-size", "2"], ep2=["--tensor-parallel-size", "2", "--enable-expert-parallel"], pp2=["--pipeline-parallel-size", "2"])
    _, docs = campaign(tmp_path)
    out = solve(tmp_path, docs)
    assert out["deployment"] == flags["tp1"] and out["bytes_outside_weights"] == [FLOOR + KV + 7_953_770_432 + 537_716_544]


def test_a_repair_above_the_control_rate_stays_a_proposal(tmp_path):
    """One escape at 1.5 lifts the repaired mean above 1.5, the highest control of one Spark at 8K. The row keeps what the repair would do."""
    _, docs = campaign(tmp_path, escaped={(UNIT, MENU[1])})
    arms = solve(tmp_path, docs, uniform_repair_next_rung=True)["arms"]
    assert arms["uniform-384"]["status"] == "refused_escaped_cells"
    row = arms["uniform-384-repaired"]
    assert (row["status"], row["routed_mean_bpw"], row["highest_control_bpw"], row["repaired_expert_count"]) == ("refused_control_rate", "25/16", "3/2", 1)
    assert row["repaired_experts"] == [dict(expert=["layers.0.ffn.experts", 1], rung=512)] and "points" not in row and "schedule" not in row
    _, docs = campaign(tmp_path / "clean")
    fine = solve(tmp_path / "clean", docs, uniform_repair_next_rung=True)["arms"]["uniform-384-repaired"]
    assert (fine["status"], fine["use"], fine["routed_mean_bpw"], fine["memory_basis"]) == ("complete", "control", "3/2", "PROJECTED")


def test_the_use_of_an_arm_follows_from_its_kind_and_the_policy(memory):
    row = memory["envelopes"]["tp1"]["contexts"][0]
    use = lambda name, mean, row=row, experimental=False, runtime=dict(commit="x"): arm_use(name, mean, row, experimental=experimental, runtime=runtime)
    assert [use("tier-371", 371), use("tier-384", 384), use("uniform-371", 371), use("tier-640", 640, None), use("uniform-640-repaired", 640, None),
            use("pact-cap", 384), use("pact-1000", 384)] == ["release", "control", "control", "release", "control", "release", "release"]
    assert {use(n, 256, experimental=True) for n in ("tier-256", "uniform-256", "pact-cap")} == {"experiment"}
    assert {use(n, 256, r, runtime=None) for n in ("tier-256", "uniform-256", "pact-cap") for r in (row, None)} == {"estimate"}


def test_a_solve_without_the_runtime_is_an_estimate(tmp_path):
    _, docs = campaign(tmp_path, "tp2")
    spec = solve_spec(tmp_path, docs)
    del spec["runtime"]
    (tmp_path / "solve.json").write_text(json.dumps(spec))
    pact_campaign.main(["solve", str(tmp_path / "solve.json"), str(tmp_path / "solved")])
    out = json.loads((tmp_path / "solved/tiered_frontier.json").read_bytes())
    assert out["runtime"] is None and {a["use"] for a in out["arms"].values()} == {"estimate"}
    (tmp_path / "solved").rename(tmp_path / "estimate")
    priced = solve(tmp_path, docs)
    assert priced["runtime"] == pqx_runtime.identity() and set(priced["runtime"]) == {"package", "commit", "schema", "contract_sha256", "source_sha256"}


def test_an_extra_receipt_with_an_empty_menu_cannot_add_visits(tmp_path):
    """Astra R2, P1-A: a third receipt over all rows names a projection without a visit, gives no score and 192 contributions. It would remove the prior of that projection."""
    _, docs = campaign(tmp_path)
    unit = "layers.1.ffn.experts.2.w2"
    for doc in docs:
        doc["contributing"][unit], doc["b2"][unit] = 0, dict.fromkeys(MENU, 0.0)
    assert costs(tmp_path, docs)["sequences_with_gradient"][unit] == 0
    extra = dict(docs[0], rows=[0, 6], active_targets=40, renders={}, contributing={unit: 192}, b2={unit: {}})
    with pytest.raises(ValueError, match=f"{unit}: the receipt does not score each admitted cell"):
        costs(tmp_path, [*docs, extra])
    # A full menu over rows that other receipts have is an overlap, and is refused before a visit counts.
    full = extra | dict(b2={unit: dict.fromkeys(MENU, 1.0)}, renders={k: v for k, v in docs[0]["renders"].items() if k == "L1_experts_2/layer_1/ffn_experts_w2.safetensors"})
    with pytest.raises(ValueError, match=f"{unit}: the receipts do not cover each row"):
        costs(tmp_path, [*docs, full])


def test_a_linked_unit_and_a_missing_claim_are_refused(tmp_path):
    _, docs = campaign(tmp_path)
    pool = tmp_path / "pool"
    good = costs(tmp_path, docs)
    (pool / "L0_dense").rename(tmp_path / "outside")
    (pool / "L0_dense").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="L0_dense: a symbolic link"):
        costs(tmp_path, docs)
    (pool / "L0_dense").unlink()
    (tmp_path / "outside").rename(pool / "L0_dense")
    (pool / "L0_dense/layer_0").rename(tmp_path / "outside")
    (pool / "L0_dense/layer_0").symlink_to(tmp_path / "outside", target_is_directory=True)  # A folder inside the unit.
    with pytest.raises(ValueError, match="L0_dense: a symbolic link"):
        costs(tmp_path, docs)
    (pool / "L0_dense/layer_0").unlink()
    (tmp_path / "outside").rename(pool / "L0_dense/layer_0")
    assert costs(tmp_path, docs) == good
    pristine = {p: p.read_bytes() for p in pool.rglob("*.json")}
    for claim in (None, "", "  ", 7, ["c"]):
        for path in (pool / "head").rglob("*.json"):
            _edit(path, lambda d: d["bind"].update(claim=claim))
        recommit(tmp_path, docs)
        with pytest.raises(ValueError, match="head: another decision, or no claim"):
            costs(tmp_path, docs)
        for path, data in pristine.items():
            path.write_bytes(data)
    recommit(tmp_path, docs)


def test_the_source_map_agrees_with_the_approved_tensor_record(tmp_path):
    """The decision approves a record with the digests of the encoded shards. The map of a release has these, and valid digests for all other files."""
    _, docs = campaign(tmp_path)
    good, record = (json.loads((tmp_path / f"source_{n}.json").read_bytes()) for n in ("sha256", "tensors"))
    shard = next(iter(record["shards"]))
    for sums in (good | {shard: "0" * 64}, good | {shard: None}, {k: v for k, v in good.items() if k != shard}, good | {"tokenizer.json": None}, good | {"tokenizer.json": "A" * 64}, [], "x"):
        (tmp_path / "source_sha256.json").write_text(json.dumps(sums))
        with pytest.raises(ValueError, match="source_sha256 differs from the approved source shards"):
            costs(tmp_path, docs)
    (tmp_path / "source_sha256.json").write_text(json.dumps(good))
    costs(tmp_path, docs)
    (tmp_path / "source_tensors.json").write_text(json.dumps(record | dict(shards={})))
    with pytest.raises(ValueError, match="the source tensor record is not that of the decision"):
        costs(tmp_path, docs)
    # The launcher of the B2 jobs takes a decision with exactly three keys, so the map has no place in it.
    (tmp_path / "source_tensors.json").write_text(json.dumps(record))
    _edit(tmp_path / "decision.json", lambda d: d.update(source_sha256="0" * 64))
    with pytest.raises(ValueError, match="decision record fields"):
        costs(tmp_path, docs)


@pytest.mark.parametrize("topology", ["tp2", "ep2", "pp2"])
@pytest.mark.parametrize("reserve", [1, RESERVE - 1])
def test_two_spark_release_refuses_insufficient_reserve(tmp_path, capsys, topology, reserve):
    _, docs = campaign(tmp_path, topology)
    with pytest.raises(SystemExit):
        solve(tmp_path, docs, reserve_bytes=reserve)
    assert f"reserve_bytes must be at least {18 << 30 if topology == 'tp2' else RESERVE} per rank" in capsys.readouterr().err
    assert not (tmp_path / "solved").exists()


@pytest.mark.parametrize("tokens,sequences,need", [
    (64, 1, 2_806_272), (1024, 1, 29_115_072),
    (8192, 1, 124_060_608), (8193, 1, 124_177_536), (131072, 1, 348_562_368),
    (1048576, 1, 2_024_842_176), (8192, 2, 248_004_288),
])
def test_tp2_v1_pages_per_rank(memory, tokens, sequences, need):
    spec = dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, sequences=sequences, context_tokens=tokens, reserve_bytes=18 << 30, runtime="vllm-pqx")
    caps, outside, row = rank_budget(spec | dict(kv_cache_bytes=need), PLANS["tp2"], memory)
    assert row is None and outside == [need + (18 << 30)] * 2
    assert caps == (IDLE - FLOOR - outside[0],) * 2
    for kv in (need - 1, need + 1):
        with pytest.raises(ValueError, match="does not hold|whole V1 blocks"):
            rank_budget(spec | dict(kv_cache_bytes=kv), PLANS["tp2"], memory)


def test_tp2_refuses_old_logical_cache_and_tp1_reserve(memory):
    spec = dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, sequences=1, context_tokens=1048576, runtime="vllm-pqx", reserve_bytes=18 << 30)
    with pytest.raises(ValueError, match="need 2024842176 B"):
        rank_budget(spec | dict(kv_cache_bytes=1_879_941_120), PLANS["tp2"], memory)
    with pytest.raises(ValueError, match="19327352832 per rank"):
        rank_budget(spec | dict(kv_cache_bytes=2_024_842_176, reserve_bytes=12_558_244_011), PLANS["tp2"], memory)


def test_tp1_lower_floor_is_only_for_the_109gb_experiment(tmp_path, memory):
    plan, docs = campaign(tmp_path)
    spec = dict(mem_available_bytes=124_000_000_000, admission_limit_bytes=121_000_000_000,
                context_tokens=131071, max_model_len=131072, sequences=1, kv_cache_bytes=348_562_368,
                target_resident_bytes=[109_000_000_000], free_floor_bytes=3 << 30, uniform_rungs=[], target_rungs=[])
    summary = solve(tmp_path, docs, **spec)
    arm = summary["arms"]["pact-109000000000"]
    assert (summary["free_floor_bytes"], arm["use"], arm["memory_basis"]) == (3 << 30, "experiment", "PROJECTED")
    assert summary["bytes_outside_weights"] == [14_585_737_280]
    assert summary["envelope"]["contexts"][0]["tokens"] == 131072
    assert rank_budget(spec | dict(admission_limit_bytes=108 << 30), plan, memory)[0] == (104_599_605_184,)
    for override in (dict(free_floor_bytes=1 << 30), dict(target_rungs=[336]), dict(context_tokens=8192),
                     dict(context_tokens=131072), dict(max_model_len=131073), dict(target_resident_bytes=["cap"])):
        with pytest.raises(ValueError, match="109 GB experiment"):
            rank_budget(spec | override, plan, memory)
    with pytest.raises(ValueError, match="109 GB experiment"):
        rank_budget(spec, PLANS["tp2"], memory)


def test_engine_generation_slot_is_budgeted_before_export(memory):
    spec = dict(mem_available_bytes=IDLE, admission_limit_bytes=IDLE, context_tokens=8192, max_model_len=8193, sequences=1, kv_cache_bytes=124_060_608)
    with pytest.raises(ValueError, match="need 124177536 B"):
        rank_budget(spec, PLANS["tp1"], memory)
    with pytest.raises(ValueError, match="shorter"):
        rank_budget(spec | dict(max_model_len=8191), PLANS["tp1"], memory)
    spec["kv_cache_bytes"] = 124_177_536
    assert rank_budget(spec, PLANS["tp1"], memory)[2]["tokens"] == 131072
    args = deployment(spec, "tp1", memory)["args"]
    assert args[args.index("--max-model-len") + 1] == "8193"
    del spec["admission_limit_bytes"]
    with pytest.raises(ValueError, match="admission_limit_bytes"):
        rank_budget(spec, PLANS["tp1"], memory)


@pytest.mark.parametrize("mu", [True, -0.1, None, "0", 10**400, float("inf"), float("-inf"), float("nan")])
def test_invalid_flip_weight_fails_before_pricing(mu):
    from prismaquant.pqx_tiered_solve import check_inputs

    with pytest.raises(ValueError, match="flip_mu"):
        check_inputs(dict(flip_mu=mu), {}, {})


@pytest.mark.parametrize("mu", [0, .97])
def test_flip_arm_pins_the_weight_and_replays_as_an_experiment(tmp_path, mu):
    from prismaquant.pqx_tiered_solve import verify_arm

    plan, docs = campaign(tmp_path, escaped=[(UNIT, MENU[2])])
    summary = solve(tmp_path, docs, flip_mu=mu, target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap"])
    root = tmp_path / "solved"
    row, assignment = verify_arm(summary, root, plan, "pact-cap")
    assert row["use"] == "experiment" and assignment[UNIT] == MENU[-1]
    prior = read_pin(root, row["schedule"])["routing_prior"]
    assert prior["objective"]["schema"] == "prismaquant.pqx_pooled_objective.v2" and prior["objective"]["mu"] == mu
    for change in ({"flip_mu": 3}, {}):
        inputs = {k: v for k, v in summary["inputs"].items() if k != "flip_mu"}
        with pytest.raises(ValueError, match="flip_mu"):
            verify_arm(dict(summary, inputs=inputs | change), root, plan, "pact-cap")
