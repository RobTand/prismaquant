"""Exercise manifest pick registration and arm planning with synthetic rows."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "g3job"))
import g3_offline_decoded_kl as evaluator


def _v3_rows(layer_idx=5, experts=2):
    rows = []

    def fmts(q, kind):
        f = {}
        if kind == "routed":
            f["EXL3"] = {"rendered_sha256": "x3" + q, "rendered_shape": [128, 256], "contract": "exl3_weight_only",
                         "wire": {"root": "exl3", "ranges": [["a", 0, 1]], "member_bytes": 1, "wire_sha256": "z"}}
        return f
    for e in range(experts):
        for role in ("gate_proj", "up_proj", "down_proj"):
            q = f"model.language_model.layers.{layer_idx}.mlp.experts.{e}.{role}"
            rows.append({"qname": q, "kind": "routed", "role": role, "expert": e, "layer": layer_idx,
                         "formats": fmts(q, "routed")})
    for role in ("gate_proj", "up_proj", "down_proj"):
        q = f"model.language_model.layers.{layer_idx}.mlp.shared_experts.{role}"
        rows.append({"qname": q, "kind": "shared", "role": role, "expert": None, "layer": layer_idx,
                     "formats": fmts(q, "shared")})
    return rows


def _pick_manifest(rows, picks):
    for r in rows:
        r["pick"] = {n: f(r) for n, f in picks.items()}
    return {"schema": "surrogate-diag.g3.unit_manifest.v3", "picks": sorted(picks), "rows": rows}


@patch.dict(evaluator.ARMS)
def test_register_picks_materialises_each_rows_identity_and_contract():
    rows = _v3_rows()
    m = _pick_manifest(rows, {
        "zx": lambda r: "EXL3" if r["kind"] == "routed" else "SOURCE",
        "zs": lambda r: "SOURCE"})
    assert evaluator.register_picks(m) == ["zs", "zx"]
    assert evaluator.ARMS["zx_w"] == ("pick_zx", False) and evaluator.ARMS["zs_wa"] == ("pick_zs", True)
    r0, sh_gate = rows[0], rows[-3]
    assert r0["pick_zx_format"] == "EXL3" and r0["pick_zx_rendered_sha256"] == "x3" + r0["qname"]
    assert r0["pick_zx_rendered_shape"] == [128, 256] and r0["pick_zx_wire"]["root"] == "exl3"
    assert sh_gate["pick_zx_contract"] == "source_bf16" and "pick_zx_rendered_sha256" not in sh_gate
    assert evaluator.arm_wants("zx_w", rows) == ["x3" + r["qname"] for r in rows[:-3]] + [None] * 3
    assert evaluator.arm_wants("zs_wa", rows) == [None] * len(rows)
    with pytest.raises(SystemExit, match="no activation model"):
        evaluator.hook_skip("zx_wa", rows)
    with pytest.raises(SystemExit, match="collides"):
        evaluator.register_picks(m)


@patch.dict(evaluator.ARMS)
def test_hook_skip_takes_the_routed_stack_as_one_unit():
    rows = _v3_rows()
    evaluator.register_picks(_pick_manifest(rows, {
        "mix": lambda r: "EXL3" if r["expert"] == 0 else "SOURCE"}))
    with pytest.raises(SystemExit, match="mixes activation contracts"):
        evaluator.hook_skip("mix_wa", rows)


@patch.dict(evaluator.ARMS)
def test_pick_plan_orders_decodes_and_keeps_source_rows():
    rows = _v3_rows()
    evaluator.register_picks(_pick_manifest(rows, {
        "first": lambda r: "EXL3" if r["expert"] == 0 else "SOURCE",
        "both": lambda r: "EXL3" if r["kind"] == "routed" else "SOURCE",
        "again": lambda r: "EXL3" if r["kind"] == "routed" else "SOURCE"}))
    plan, totals = evaluator.plan_arms(["null", "first_w", "both_w", "again_w"], {5: rows})
    assert [s["decode"] for s in plan[5]] == [[], [0, 1, 2], [3, 4, 5], []]
    assert totals["first_w"] == {"decoded": 3, "carried": 0, "source_kept": 6}
    assert totals["both_w"] == {"decoded": 3, "carried": 3, "source_kept": 3}
    assert totals["again_w"] == {"decoded": 0, "carried": 6, "source_kept": 3}
    for order, reason in [(["both_w", "first_w"], "overwrote"),
                          (["first_w", "null"], "must come first"),
                          (["first_w", "first_w"], "distinct")]:
        with pytest.raises(SystemExit, match=reason):
            evaluator.plan_arms(order, {5: rows})


@patch.dict(evaluator.ARMS)
def test_visit_layer_arms_passes_a_picks_per_layer_skip(tmp_path):
    rows = _v3_rows()
    evaluator.register_picks(_pick_manifest(rows, {"p": lambda r: "SOURCE"}))
    arms = ["p_w", "p_wa"]
    skip = {"routed", ("shared", "gate_proj"), ("shared", "up_proj"), ("shared", "down_proj")}
    calls = []

    class Inst:
        def install(self, layer_, k, views):
            return {"arm": arms[k], "decoded": 0, "install_s": 0.0}

    def wa_hooks(mod, skip=None):
        calls.append(skip)
        return lambda: None

    recs = evaluator.visit_layer_arms(5, object(), arms, Inst(), [], [None], lambda t: None, profile_layer=-1,
                              out=tmp_path, wa_hooks=wa_hooks, sync=lambda: None, rows=rows)
    assert calls == [skip]
    assert recs[1]["hook_skip"] == sorted(map(str, skip))
