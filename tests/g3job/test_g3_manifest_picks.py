"""Exercise manifest pick registration and arm planning with synthetic rows."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "g3job"))
import g3_offline_decoded_kl as evaluator


def _v3_rows(layer_idx=5, experts=2):
    """Synthetic v3 rows: routed E4M3/T16/EXL3 formats, shared E4M3/T16 formats."""
    rows = []
    def fmts(q, kind):
        f = {"TESSERA_E4M3_K1_R1024": {"rendered_sha256": "e8" + q, "rendered_shape": [16, 16], "contract": "fp8_per_token_dynamic",
                                       "wire": {"root": "a8", "shard": "s", "offset": 0, "length": 1, "member_bytes": 1}},
             "TESSERA_BF16_K1_R1024": {"rendered_sha256": "b16" + q, "rendered_shape": [16, 16], "contract": "bf16_unquantized",
                                       "wire": {"root": "wirecache", "shard": "w", "offset": 0, "length": 1, "member_bytes": 1}}}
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
        "zs": lambda r: "TESSERA_E4M3_K1_R1024" if r["kind"] == "routed" or r["role"] == "down_proj" else "SOURCE"})
    assert evaluator.register_picks(m) == ["zs", "zx"]
    assert evaluator.ARMS["zx_w"] == ("pick_zx", False) and evaluator.ARMS["zs_wa"] == ("pick_zs", True)
    r0, sh_gate, sh_down = rows[0], rows[-3], rows[-1]
    assert r0["pick_zx_format"] == "EXL3" and r0["pick_zx_rendered_sha256"] == "x3" + r0["qname"]
    assert r0["pick_zx_rendered_shape"] == [128, 256] and r0["pick_zx_wire"]["root"] == "exl3"
    assert sh_gate["pick_zx_contract"] == "source_bf16" and "pick_zx_rendered_sha256" not in sh_gate
    assert evaluator.arm_wants("zx_w", rows) == ["x3" + r["qname"] for r in rows[:-3]] + [None] * 3
    assert evaluator.arm_wants("zs_wa", rows)[-3:] == [None, None, "e8" + sh_down["qname"]]
    # W+A hooks: E4M3 rows quantized; SOURCE projections skipped one role at a time
    assert evaluator.hook_skip("zs_wa", rows) == frozenset({("shared", "gate_proj"), ("shared", "up_proj")})
    with pytest.raises(SystemExit):
        evaluator.hook_skip("zx_wa", rows)                     # EXL3 has no G3 activation model: w arm only
    with pytest.raises(SystemExit):
        evaluator.register_picks(m)                            # names collide on a second registration


@patch.dict(evaluator.ARMS)
def test_hook_skip_takes_the_routed_stack_as_one_unit():
    rows = _v3_rows()
    m = _pick_manifest(rows, {
        "t16": lambda r: "TESSERA_BF16_K1_R1024" if r["kind"] == "routed" else "TESSERA_E4M3_K1_R1024",
        "mix": lambda r: "TESSERA_BF16_K1_R1024" if r["kind"] == "routed" and r["expert"] == 0 else
               ("TESSERA_E4M3_K1_R1024" if r["kind"] == "routed" else "TESSERA_BF16_K1_R1024")})
    evaluator.register_picks(m)
    assert evaluator.hook_skip("t16_wa", rows) == frozenset({"routed"})
    with pytest.raises(SystemExit):
        evaluator.hook_skip("mix_wa", rows)                    # one contract per routed stack per layer
    assert evaluator.hook_skip("a8_wa", rows) == frozenset() and evaluator.hook_skip("a8_shared_src_wa", rows) == frozenset({"shared"})
    # legacy placement arms keep their kind-level skip
    assert evaluator.hook_skip("a8_routed_only_wa", []) == frozenset({"shared", "dense"})


@patch.dict(evaluator.ARMS)
def test_pick_plan_orders_decodes_and_keeps_source_rows():
    rows = _v3_rows()
    E, T = "TESSERA_E4M3_K1_R1024", "TESSERA_BF16_K1_R1024"
    m = _pick_manifest(rows, {
        "exl3": lambda r: "EXL3" if r["kind"] == "routed" else "SOURCE",
        "t16r": lambda r: T if r["kind"] == "routed" else "SOURCE",
        "a8s16k": lambda r: T if r["kind"] == "routed" else ("SOURCE" if r["role"] != "down_proj" else E),
        "a8s": lambda r: E if r["kind"] == "routed" or r["role"] == "down_proj" else "SOURCE"})
    evaluator.register_picks(m)
    arms = ["exl3_w", "t16r_w", "a8s16k_wa", "a8s_w", "a8s_wa"]
    plan, totals = evaluator.plan_arms(arms, {5: rows})
    n_r = sum(1 for r in rows if r["kind"] == "routed")
    assert totals["exl3_w"] == {"decoded": n_r, "carried": 0, "source_kept": 3}
    assert totals["t16r_w"] == {"decoded": n_r, "carried": 0, "source_kept": 3}
    assert totals["a8s16k_wa"] == {"decoded": 1, "carried": n_r, "source_kept": 2}
    assert totals["a8s_w"] == {"decoded": n_r, "carried": 1, "source_kept": 2}
    assert totals["a8s_wa"] == {"decoded": 0, "carried": n_r + 1, "source_kept": 2}
    with pytest.raises(SystemExit):
        evaluator.plan_arms(["a8s_w", "exl3_w"], {5: rows})     # exl3 needs the shared down back at source


@patch.dict(evaluator.ARMS)
def test_visit_layer_arms_passes_a_picks_per_layer_skip(tmp_path):
    rows = _v3_rows()
    m = _pick_manifest(rows, {"p": lambda r: "TESSERA_BF16_K1_R1024" if r["kind"] == "routed" else
                              ("SOURCE" if r["role"] == "down_proj" else "TESSERA_E4M3_K1_R1024")})
    evaluator.register_picks(m)
    arms = ["p_w", "p_wa", "a8_wa"]
    calls = []

    class Inst:
        def install(self, layer_, k, views):
            return {"arm": arms[k], "decoded": 0, "install_s": 0.0}

    def wa_hooks(mod, skip=None):
        calls.append(skip)
        return lambda: None

    recs = evaluator.visit_layer_arms(5, object(), arms, Inst(), [], [None], lambda t: None, profile_layer=-1,
                              out=tmp_path, wa_hooks=wa_hooks, sync=lambda: None, rows=rows)
    assert calls == [frozenset({"routed", ("shared", "down_proj")}), None]
    assert recs[1]["hook_skip"] == sorted(map(str, {"routed", ("shared", "down_proj")}))
