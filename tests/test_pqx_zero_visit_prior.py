"""Issue #6626 (Refs #6615): Rate-shape 2-level Bühlmann–Straub Empirical-Bayes routing prior over multi-span PQX B2."""
import copy
from fractions import Fraction
import json
import math

import numpy as np
import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import GATE_ESTIMATOR, write
from prismaquant.pact_campaign_prices import assemble_pqx_prices, verify_pqx_routing_prior
from prismaquant.pact_routed_tiered_dp import (
    DEFAULT_ROUTING_PRIOR_BETA,
    ROUTING_EVIDENCE_KIND,
    ROUTING_EVIDENCE_SCHEMA,
    ROUTING_PRIOR_SCHEMA,
    ROUTING_PRIOR_SOURCE,
    apply_buhlmann_straub_prior,
    apply_buhlmann_straub_rate_shape_prior,
    buhlmann_straub_rate_shape_moments,
)
from prismaquant.pact_v2_binder import WorkloadCaps, solve_pqx_schedule
from prismaquant.urtq_spec import URTQ1_QUARTER_RATES_TOKEN, format_urtq_name, quantized_format_q256

STACK = "model.layers.0.mlp.experts"
R1, R2, R3, R4 = "URTQ1_KA1_M0000", "URTQ1_KA2_M0000", "URTQ1_KA3_M0000", "URTQ1_KA4_M0000"
POLICY = dict(compat_profile="extended", must_understand=["per_expert_mixed_k", "split_gate_up_k"])
CLEAN = dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=[])
ESCAPED = dict(rel_frob=0.9, max_row_rel_frob=3.0, reasons=["rel_frob"])
PROJS = ("down", "gate", "up")


def _row(b2, **extra):
    return dict(b2=b2, guard=CLEAN, **extra)


def _exact_bs_moments_oracle(span_exposure, span_b2, span_weights):
    """Independent pure-Python exact Fraction oracle for Bühlmann–Straub stack moments."""
    r_count, e_count = len(span_exposure), len(span_exposure[0])
    w_tot = sum(Fraction(x) for x in span_weights)
    v = [[Fraction(x) for x in row] for row in span_exposure]
    b = [[(Fraction(span_weights[r]) / w_tot) * Fraction(span_b2[r][e]) for e in range(e_count)] for r in range(r_count)]
    v_e = [sum(v[r][e] for r in range(r_count)) for e in range(e_count)]
    b_e = [sum(b[r][e] for r in range(r_count)) for e in range(e_count)]
    n_tot = sum(v_e)
    active = [e for e in range(e_count) if v_e[e] > 0]
    pos = [(r, e) for r in range(r_count) for e in range(e_count) if v[r][e] > 0]
    df_w = len(pos) - len(active)
    s = {(r, e): b[r][e] / v[r][e] for r, e in pos}
    s_e = {e: b_e[e] / v_e[e] for e in active}
    m = sum(b_e) / n_tot
    w = sum(v[r][e] * (s[r, e] - s_e[e]) ** 2 for r, e in pos) / df_w
    q_b = sum(v_e[e] * (s_e[e] - m) ** 2 for e in active)
    c_denom = n_tot - sum(x * x for x in v_e) / n_tot
    t = (q_b - (len(active) - 1) * w) / c_denom
    if t <= 0:
        return "full_pool", None, w, t, df_w, n_tot
    return "eb", w / t, w, t, df_w, n_tot


def _exact_rate_shape_moments_oracle(cell_span_exp, cell_span_b2, span_weights):
    """Independent pure-Python exact Fraction oracle for 2-level rate-shape Bühlmann–Straub moments."""
    c_count, r_count, e_count = len(cell_span_exp), len(cell_span_exp[0]), len(cell_span_exp[0][0])
    w_tot = sum(Fraction(x) for x in span_weights)
    a = [Fraction(x) / w_tot for x in span_weights]
    p_c = []
    for c in range(c_count):
        num = sum(a[r] * Fraction(cell_span_b2[c][r][e]) for r in range(r_count) for e in range(e_count))
        den = sum(Fraction(cell_span_exp[c][r][e]) for r in range(r_count) for e in range(e_count))
        p_c.append(num / den)
    v_bar = [
        [sum(Fraction(cell_span_exp[c][r][e]) for c in range(c_count)) / c_count for e in range(e_count)]
        for r in range(r_count)
    ]
    y_se = [
        [sum(Fraction(cell_span_b2[c][r][e]) / p_c[c] for c in range(c_count)) / c_count for e in range(e_count)]
        for r in range(r_count)
    ]
    return _exact_bs_moments_oracle(v_bar, y_se, span_weights)


def _exact_rate_shape_prior_oracle(
    proj_exposure, cell_b2_raw, cell_proj_idx, common_indices, *, k, beta=Fraction(15, 100), avail=None,
):
    """Independent pure-Python exact Fraction oracle for 2-level rate-shape shrinkage."""
    n_proj, e_count = len(proj_exposure), len(proj_exposure[0])
    n_cells = len(cell_b2_raw)
    if avail is None:
        avail = [[True] * e_count for _ in range(n_cells)]
    v_pe = [[Fraction(x) for x in row] for row in proj_exposure]
    b_ce = [[Fraction(x) for x in row] for row in cell_b2_raw]
    beta_f = Fraction(beta)
    k_f = None if k is None else Fraction(k)

    y_e = [Fraction(0)] * e_count
    v_bar = [Fraction(0)] * e_count
    for c in common_indices:
        p = cell_proj_idx[c]
        act = [e for e in range(e_count) if v_pe[p][e] > 0]
        pc = sum(b_ce[c][e] for e in act) / sum(v_pe[p][e] for e in act)
        for e in range(e_count):
            if v_pe[p][e] > 0:
                y_e[e] += b_ce[c][e] / pc
            v_bar[e] += v_pe[p][e]
    y_e = [x / len(common_indices) for x in y_e]
    v_bar = [x / len(common_indices) for x in v_bar]

    theta = []
    for e in range(e_count):
        if k_f is None or v_bar[e] == 0:
            theta.append(Fraction(1))
        else:
            theta.append((y_e[e] + k_f) / (v_bar[e] + k_f))

    s_pool = []
    planned = [[Fraction(0)] * e_count for _ in range(n_cells)]
    for c in range(n_cells):
        p = cell_proj_idx[c]
        act_c = [e for e in range(e_count) if v_pe[p][e] > 0 and avail[c][e]]
        num = sum(b_ce[c][e] for e in act_c)
        if num == 0:
            s_pool.append(Fraction(0))
            continue
        sp = num / sum(v_pe[p][e] * theta[e] for e in act_c)
        s_pool.append(sp)
        n_p = sum(v_pe[p])
        for e in range(e_count):
            if avail[c][e]:
                plan_v = (1 - beta_f) * v_pe[p][e] + beta_f * (n_p / e_count)
                planned[c][e] = plan_v * theta[e] * sp
    return theta, s_pool, planned


def _moe_units(n_experts=4):
    return {
        f"{STACK}.{e}.{proj}": dict(structure="routed_moe", in_features=128, out_features=128,
                                    moe_role=[STACK, e, proj])
        for e in range(n_experts) for proj in PROJS
    }


def _build_sensitivity_doc(
    units, span_exp_by_unit, span_b2_by_unit, span_weights, *,
    escaped_cells=(), extra_bf16=False,
):
    """Build a valid multi-span v2 sensitivity document with exact reconciled routing_evidence."""
    n_spans = len(span_weights)
    w_tot = sum(span_weights)
    experts = sorted({u["moe_role"][1] for u in units.values()})
    escaped_set = set(escaped_cells)
    per_unit, unit_exposure, admitted = {}, {}, {}
    for name in sorted(units):
        fmts = sorted(span_b2_by_unit[name])
        per_unit[name] = {}
        admitted[name] = set()
        for fmt in fmts:
            if (name, fmt) in escaped_set:
                per_unit[name][fmt] = dict(guard=ESCAPED)
                continue
            pooled = float(sum(Fraction(span_b2_by_unit[name][fmt][r]) * span_weights[r] for r in range(n_spans)) / w_tot)
            per_unit[name][fmt] = _row(pooled)
            admitted[name].add(fmt)
        if extra_bf16:
            per_unit[name]["BF16"] = dict(b2=0.0)
        unit_exposure[name] = sum(span_exp_by_unit[name])

    span_exposure = [
        [[span_exp_by_unit[f"{STACK}.{e}.{p}"][r] for e in experts] for r in range(n_spans)]
        for p in PROJS
    ]
    cells = []
    for p in PROJS:
        active_e = [e for e in experts if unit_exposure[f"{STACK}.{e}.{p}"] > 0]
        common_p = sorted(set.intersection(*(admitted[f"{STACK}.{e}.{p}"] for e in active_e)))
        for fmt in common_p:
            if any(per_unit[f"{STACK}.{e}.{p}"][fmt]["b2"] > 0 for e in active_e):
                cells.append([p, fmt])
    span_cell_b2 = [
        [[span_b2_by_unit[f"{STACK}.{e}.{p}"][fmt][r] if unit_exposure[f"{STACK}.{e}.{p}"] > 0 else 0.0
          for e in experts] for r in range(n_spans)]
        for p, fmt in cells
    ]
    spans = [[r * 8, (r + 1) * 8] for r in range(n_spans)]
    return dict(
        per_unit=per_unit,
        sequences_with_gradient=dict(unit_exposure),
        total_seqs=spans[-1][1],
        completion_tokens=w_tot,
        routing_evidence=dict(
            schema=ROUTING_EVIDENCE_SCHEMA,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            unit_exposure=unit_exposure,
            stacks={
                STACK: dict(
                    projections=list(PROJS),
                    experts=experts,
                    spans=spans,
                    span_weights=list(span_weights),
                    span_exposure=span_exposure,
                    cells=cells,
                    span_cell_b2=span_cell_b2,
                ),
            },
        ),
    )


def test_rate_shape_matches_exact_fraction_oracle_with_and_without_unseen_experts(tmp_path):
    """All-active and partially-unseen cohorts match the exact Fraction rate-shape oracle and preserve BF16."""
    units = _moe_units(4)
    weights = [30, 10, 20]
    exp_by_e = [[10, 12, 8], [20, 15, 25], [6, 9, 15], [0, 0, 0]]
    proj_scale = dict(down=1.5, gate=1.0, up=0.7)
    span_exp, span_b2 = {}, {}
    for e in range(4):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            ex = list(exp_by_e[e])
            # Slightly different projection count on expert 2 span 1 (like sealed DSV4.1 L34 E344 77/76/77).
            if e == 2 and p == "down":
                ex[1] -= 1
            span_exp[name] = ex
            base_rate = (1.0, 4.0, 9.0, 0.0)[e] * proj_scale[p]
            span_b2[name] = {
                R2: [float(ex[r] * base_rate * (1.0 + 0.15 * r)) for r in range(3)],
                R3: [float(ex[r] * 0.4 * base_rate * (1.0 + 0.10 * r)) for r in range(3)],
            }
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights, extra_bf16=True)
    pin = write(tmp_path, "sens.json", codec.encoded(doc))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())

    prior = schedule["routing_prior"]
    assert prior["schema"] == ROUTING_PRIOR_SCHEMA == "prismaquant.pqx_routing_prior.v2"
    assert prior["source"] == ROUTING_PRIOR_SOURCE == "buhlmann_straub_rate_shape"
    assert prior["evidence_kind"] == ROUTING_EVIDENCE_KIND
    assert prior["beta"] == DEFAULT_ROUTING_PRIOR_BETA == 0.15
    assert "units" not in prior

    srec = doc["routing_evidence"]["stacks"][STACK]
    proj_idx = {p: pi for pi, p in enumerate(PROJS)}
    cell_exp = [srec["span_exposure"][proj_idx[p]] for p, _ in srec["cells"]]
    mode, k_f, w_f, t_f, df_w, n_tot = _exact_rate_shape_moments_oracle(cell_exp, srec["span_cell_b2"], weights)
    st = prior["stacks"][STACK]
    assert st["mode"] == mode == "eb" and st["cells"] == srec["cells"] and st["monotonicity_inversions"] == 0
    assert (st["experts"], st["active_experts"], st["zero_exposure_experts"], st["spans"], st["df_w"]) == (4, 3, 1, 3, df_w)
    assert st["total_exposure"] == pytest.approx(float(n_tot), rel=1e-12)
    assert st["k"] == pytest.approx(float(k_f), rel=1e-12)
    assert st["w"] == pytest.approx(float(w_f), rel=1e-12)
    assert st["t"] == pytest.approx(float(t_f), rel=1e-12)

    all_cells = [(p, f) for p in PROJS for f in (R2, R3)]
    proj_exp = [[doc["routing_evidence"]["unit_exposure"][f"{STACK}.{e}.{p}"] for e in range(4)] for p in PROJS]
    cell_b2 = [[doc["per_unit"][f"{STACK}.{e}.{p}"][f]["b2"] for e in range(4)] for p, f in all_cells]
    cell_pi = [proj_idx[p] for p, _ in all_cells]
    _, _, want_planned = _exact_rate_shape_prior_oracle(
        proj_exp, cell_b2, cell_pi, list(range(len(all_cells))), k=k_f,
    )
    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    for ci, (p, f) in enumerate(all_cells):
        for e in range(4):
            m = f"{STACK}.{e}.{p}"
            assert by_unit[m][f] == pytest.approx(float(want_planned[ci][e]), rel=1e-12)
            assert by_unit[m]["BF16"] == 0.0

    # Case 2: All-active cohort (zero_exposure_experts == 0) STILL receives rate-shape shrinkage.
    sub = tmp_path / "all_active"
    sub.mkdir()
    exp_all = [[10, 12, 8], [20, 15, 25], [6, 9, 15], [3, 5, 4]]
    span_exp2, span_b2_2 = {}, {}
    for e in range(4):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp2[name] = exp_all[e]
            base_rate = (1.0, 4.0, 9.0, 2.0)[e] * proj_scale[p]
            span_b2_2[name] = {
                R2: [float(exp_all[e][r] * base_rate * (1.0 + 0.2 * r)) for r in range(3)],
                R3: [float(exp_all[e][r] * 0.5 * base_rate * (1.0 + 0.1 * r)) for r in range(3)],
            }
    doc2 = _build_sensitivity_doc(units, span_exp2, span_b2_2, weights)
    pin2 = write(sub, "sens.json", codec.encoded(doc2))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin2], **POLICY), sub, sub)
    sched2 = json.loads((sub / "schedule.json").read_bytes())
    st2 = sched2["routing_prior"]["stacks"][STACK]
    assert st2["zero_exposure_experts"] == 0
    srec2 = doc2["routing_evidence"]["stacks"][STACK]
    cell_exp2 = [srec2["span_exposure"][proj_idx[p]] for p, _ in srec2["cells"]]
    mode2, k_f2, w_f2, t_f2, df_w2, n_tot2 = _exact_rate_shape_moments_oracle(cell_exp2, srec2["span_cell_b2"], weights)
    assert st2["mode"] == mode2 == "eb" and st2["df_w"] == df_w2
    assert st2["total_exposure"] == pytest.approx(float(n_tot2), rel=1e-12, abs=0.0)
    assert st2["k"] == pytest.approx(float(k_f2), rel=1e-12, abs=0.0)
    assert st2["w"] == pytest.approx(float(w_f2), rel=1e-12, abs=0.0)
    assert st2["t"] == pytest.approx(float(t_f2), rel=1e-12, abs=0.0)
    proj_exp2 = [[doc2["routing_evidence"]["unit_exposure"][f"{STACK}.{e}.{p}"] for e in range(4)] for p in PROJS]
    cell_b2_2 = [[doc2["per_unit"][f"{STACK}.{e}.{p}"][f]["b2"] for e in range(4)] for p, f in all_cells]
    _, _, want_planned2 = _exact_rate_shape_prior_oracle(
        proj_exp2, cell_b2_2, cell_pi, list(range(len(all_cells))), k=k_f2,
    )
    by_unit2 = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in sched2["blocks"]
    }
    for ci, (p, f) in enumerate(all_cells):
        for e in range(4):
            assert by_unit2[f"{STACK}.{e}.{p}"][f] == pytest.approx(float(want_planned2[ci][e]), rel=1e-12, abs=0.0)
    assert by_unit2[f"{STACK}.0.down"][R2] != pytest.approx(doc2["per_unit"][f"{STACK}.0.down"][R2]["b2"], rel=1e-3)


def test_guard_escape_unbiased_rate_shape_and_nonmonotone_reporting(tmp_path):
    """Guard escapes stay excluded from fitting, s_pool is unbiased by theta, and non-monotone steps are reported unclipped."""
    units = _moe_units(4)
    weights = [20, 20]
    exp_by_e = [[10, 10], [10, 10], [10, 10], [0, 0]]
    # Expert 2 is 10x more sensitive than experts 0 and 1, and escapes at R1 on gate; expert 3 (unseen) escapes at R2 on up.
    # Also make R3 > R2 on down (non-monotone reversal) to prove s_pool is reported without clipping.
    span_exp, span_b2 = {}, {}
    for e in range(4):
        sens = (1.0, 2.0, 10.0, 0.0)[e]
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = exp_by_e[e]
            r2_mul = 0.4 if p == "down" else 1.0
            r3_mul = 0.8 if p == "down" else 0.5
            span_b2[name] = {
                R1: [float(exp_by_e[e][r] * 4.0 * sens * (1.0 + 0.1 * r)) for r in range(2)],
                R2: [float(exp_by_e[e][r] * r2_mul * sens * (1.0 + 0.1 * r)) for r in range(2)],
                R3: [float(exp_by_e[e][r] * r3_mul * sens * (1.0 + 0.1 * r)) for r in range(2)],
            }
    escapes = ((f"{STACK}.2.gate", R1), (f"{STACK}.3.up", R2))
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights, escaped_cells=escapes)
    srec = doc["routing_evidence"]["stacks"][STACK]
    # gate/R1 escaped on an active expert -> excluded from common fitting cells; up/R2 escaped only on unseen expert -> kept.
    assert ["gate", R1] not in srec["cells"] and ["up", R2] in srec["cells"]

    pin = write(tmp_path, "sens.json", codec.encoded(doc))
    prices_ref = assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    prices = json.loads((tmp_path / prices_ref["path"]).read_bytes())
    schedule = json.loads((tmp_path / prices["schedule"]["path"]).read_bytes())
    verify_pqx_routing_prior(schedule, prices["inputs"], tmp_path)

    st = schedule["routing_prior"]["stacks"][STACK]
    # down has 1 monotonicity inversion (R2 < R3); gate and up are monotone.
    assert st["monotonicity_inversions"] == 1

    # Compare against exact Fraction oracle (proving unbiased s_pool[gate, R1] and unclipped non-monotone down R3 > R2).
    proj_idx = {p: pi for pi, p in enumerate(PROJS)}
    cell_exp = [srec["span_exposure"][proj_idx[p]] for p, _ in srec["cells"]]
    _, k_f, _, _, _, _ = _exact_rate_shape_moments_oracle(cell_exp, srec["span_cell_b2"], weights)
    all_cells = [(p, f) for p in PROJS for f in (R1, R2, R3)]
    proj_exp = [[doc["routing_evidence"]["unit_exposure"][f"{STACK}.{e}.{p}"] for e in range(4)] for p in PROJS]
    avail = [[(f"{STACK}.{e}.{p}", f) not in escapes for e in range(4)] for p, f in all_cells]
    cell_b2 = [[doc["per_unit"][f"{STACK}.{e}.{p}"][f]["b2"] if avail[ci][e] else 0.0 for e in range(4)]
               for ci, (p, f) in enumerate(all_cells)]
    common_idx = [all_cells.index((p, f)) for p, f in srec["cells"]]
    theta_f, s_pool_f, want_planned = _exact_rate_shape_prior_oracle(
        proj_exp, cell_b2, [proj_idx[p] for p, _ in all_cells], common_idx, k=k_f, avail=avail,
    )
    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    # Escaped cells stay absent from schedule menus.
    assert R1 not in by_unit[f"{STACK}.2.gate"] and R2 not in by_unit[f"{STACK}.3.up"]
    # Non-monotone down R3 > R2 is preserved unclipped.
    assert by_unit[f"{STACK}.0.down"][R3] > by_unit[f"{STACK}.0.down"][R2]
    # Exact match for every admitted cell including gate/R1 with active escape.
    for ci, (p, f) in enumerate(all_cells):
        for e in range(4):
            if avail[ci][e]:
                assert by_unit[f"{STACK}.{e}.{p}"][f] == pytest.approx(float(want_planned[ci][e]), rel=1e-12)
    # At beta=0, predicted active sum over offering experts equals observed sum exactly even with active guard escape!
    theta_b0, s_pool_b0, planned_b0 = apply_buhlmann_straub_rate_shape_prior(
        proj_exp, cell_b2, [proj_idx[p] for p, _ in all_cells], common_idx,
        k=float(k_f), beta=0.0, available_mask=avail,
    )
    gate_r1_ci = all_cells.index(("gate", R1))
    obs_sum = sum(cell_b2[gate_r1_ci][e] for e in (0, 1))
    pred_sum = float(planned_b0[gate_r1_ci, 0] + planned_b0[gate_r1_ci, 1])
    assert pred_sum == pytest.approx(obs_sum, rel=1e-12, abs=0.0)
    assert s_pool_b0[gate_r1_ci] == pytest.approx(float(s_pool_f[gate_r1_ci]), rel=1e-12, abs=0.0)
    assert theta_b0[3] == pytest.approx(1.0, rel=1e-12, abs=0.0) and by_unit[f"{STACK}.3.gate"][R1] > 0.0


def test_continuity_scale_invariance_and_exact_rational_rate_shape_boundaries():
    """Rate-shape moments & prior are continuous at v=0->1, scale-invariant, and exact-rational at cancellation boundaries."""
    cell_v = [
        [[10, 20, 30, 0], [12, 18, 32, 0], [8, 22, 28, 0]],
        [[10, 20, 30, 0], [12, 18, 32, 0], [8, 22, 28, 0]],
    ]
    cell_b = [
        [[12.0, 45.0, 130.0, 0.0], [16.0, 38.0, 150.0, 0.0], [9.0, 50.0, 115.0, 0.0]],
        [[3.6, 13.5, 39.0, 0.0], [4.8, 11.4, 45.0, 0.0], [2.7, 15.0, 34.5, 0.0]],
    ]
    weights = [100, 100, 100]
    m0 = buhlmann_straub_rate_shape_moments(cell_v, cell_b, weights)
    assert m0.mode == "eb" and m0.k is not None and m0.k > 0

    # 1) Exposure scaling: v -> 50*v scales k -> 50*k and leaves planned B2 invariant.
    m_scaled_v = buhlmann_straub_rate_shape_moments(
        [[[50 * x for x in row] for row in mat] for mat in cell_v], cell_b, weights,
    )
    assert m_scaled_v.k == pytest.approx(50.0 * m0.k, rel=1e-12)
    v_tot = [[sum(cell_v[0][r][e] for r in range(3)) for e in range(4)]]
    b_tot = [[sum(cell_b[c][r][e] for r in range(3)) / 3.0 for e in range(4)] for c in range(2)]
    _, _, p0 = apply_buhlmann_straub_rate_shape_prior(v_tot, b_tot, [0, 0], [0, 1], k=m0.k, beta=0.15)
    _, _, p_v = apply_buhlmann_straub_rate_shape_prior(
        [[50 * x for x in v_tot[0]]], b_tot, [0, 0], [0, 1], k=m_scaled_v.k, beta=0.15,
    )
    assert p_v == pytest.approx(p0, rel=1e-12)

    # 2) Extreme B2 scaling across 40 orders of magnitude (including different scales per cell): k invariant, planned linear.
    for factor in (1e-20, 1e20):
        scaled_b = [[[factor * (c + 1) * x for x in row] for row in mat] for c, mat in enumerate(cell_b)]
        m_b = buhlmann_straub_rate_shape_moments(cell_v, scaled_b, weights)
        assert m_b.k == pytest.approx(m0.k, rel=1e-11, abs=0.0)
        b_tot_s = [[factor * (c + 1) * x for x in b_tot[c]] for c in range(2)]
        _, _, p_b = apply_buhlmann_straub_rate_shape_prior(v_tot, b_tot_s, [0, 0], [0, 1], k=m_b.k, beta=0.15)
        for c in range(2):
            assert p_b[c] == pytest.approx(p0[c] * factor * (c + 1), rel=1e-11, abs=0.0)

    # 3) Exact rational normalization at zero-variance boundary (never fabricates k=0 from float roundoff in Y).
    v_z = [[[1, 1], [2, 10]], [[1, 1], [2, 10]]]
    b_z = [[[1.0, 1.0], [2.0, 10.0]], [[3.0, 3.0], [6.0, 30.0]]]
    m_zero = buhlmann_straub_rate_shape_moments(v_z, b_z, [1, 1])
    assert (m_zero.mode, m_zero.k, m_zero.w, m_zero.t) == ("full_pool", None, 0.0, 0.0)

    # 4) Exact rational normalization at nonzero-w cancellation boundary (q_b == (E-1)*w across differently scaled cells).
    v_c = [[[1, 1], [1, 1]], [[1, 1], [1, 1]]]
    b_c = [[[0.0, 8.0], [8.0, 8.0]], [[0.0, 24.0], [24.0, 24.0]]]
    m_cancel = buhlmann_straub_rate_shape_moments(v_c, b_c, [1, 1])
    o_mode, o_k, o_w, o_t, _, _ = _exact_rate_shape_moments_oracle(v_c, b_c, [1, 1])
    assert (m_cancel.mode, m_cancel.k, m_cancel.w, m_cancel.t) == (o_mode, o_k, float(o_w), float(o_t))
    assert m_cancel.mode == "full_pool" and m_cancel.k is None and m_cancel.t == 0.0 and m_cancel.w > 0.0

    # 5) Continuity from v=0 to v=1 and damping of single-visit 10x noise spike.
    v_zero = [[1000, 1000, 1000, 0]]
    b_zero = [[1000.0, 3000.0, 5000.0, 0.0]]
    _, sp_z, p_zero = apply_buhlmann_straub_rate_shape_prior(v_zero, b_zero, [0], [0], k=1000.0, beta=0.15)
    v_one = [[1000, 1000, 1000, 1]]
    b_one = [[1000.0, 3000.0, 5000.0, float(sp_z[0])]]
    _, _, p_one = apply_buhlmann_straub_rate_shape_prior(v_one, b_one, [0], [0], k=1000.0, beta=0.15)
    assert abs(p_one[0, 3] - p_zero[0, 3]) / p_zero[0, 3] < 0.01
    b_spike = [[1000.0, 3000.0, 5000.0, 10.0 * float(sp_z[0])]]
    theta_sp, _, _ = apply_buhlmann_straub_rate_shape_prior(v_one, b_spike, [0], [0], k=1000.0, beta=0.15)
    assert theta_sp[3] < 1.01

    # 6) Exact fallback preserves original int64 NumPy values (matches Python lists bit-for-bit above 2**53).
    big = 2**53
    v_big = [[[1, 1], [1, 1]]]
    b_big = [[[big, big + 1], [big, big + 1]]]
    w_big = [1, 1]
    m_big_list = buhlmann_straub_rate_shape_moments(v_big, b_big, w_big)
    m_big_arr = buhlmann_straub_rate_shape_moments(
        np.array(v_big, dtype=np.int64),
        np.array(b_big, dtype=np.int64),
        np.array(w_big, dtype=np.int64),
    )
    assert m_big_list.mode == "eb" and m_big_list.w == 0.0 and m_big_list.t > 0.0 and m_big_list.k == 0.0
    assert m_big_arr == m_big_list


def test_buhlmann_straub_edge_cases_and_zero_pool_cells():
    """Verify boundary conditions for the rate-shape Bühlmann–Straub estimator and base shrinkage helper."""
    # Structural moment guards hold on the live rate-shape entry point.
    with pytest.raises(ValueError, match="at least 2 spans"):
        buhlmann_straub_rate_shape_moments([[[10, 10]]], [[[1.0, 2.0]]], [10])
    with pytest.raises(ValueError, match="at least 2 active experts"):
        buhlmann_straub_rate_shape_moments([[[10, 0], [10, 0]]], [[[1.0, 0.0], [2.0, 0.0]]], [10, 10])
    with pytest.raises(ValueError, match="within-expert degrees of freedom"):
        buhlmann_straub_rate_shape_moments([[[10, 0], [0, 10]]], [[[1.0, 0.0], [0.0, 2.0]]], [10, 10])
    with pytest.raises(ValueError, match="zero-exposure span cell has nonzero B2"):
        buhlmann_straub_rate_shape_moments([[[10, 0], [10, 10]]], [[[1.0, 0.5], [1.0, 2.0]]], [10, 10])
    with pytest.raises(ValueError, match="zero-exposure routed expert has nonzero B2"):
        apply_buhlmann_straub_rate_shape_prior([[10, 0]], [[1.0, 0.5]], [0], [0], k=5.0)
    for bad_val in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite non-negative"):
            buhlmann_straub_rate_shape_moments([[[10, 10], [10, 10]]], [[[bad_val, 1.0], [1.0, 2.0]]], [10, 10])
        with pytest.raises(ValueError, match="finite non-negative"):
            apply_buhlmann_straub_rate_shape_prior([[10, 10]], [[bad_val, 1.0]], [0], [0], k=1.0)

    # Zero-pool cell cannot normalize rate shape, but can be reconstructed outside common_cell_indices when all visited.
    with pytest.raises(ValueError, match="non-positive pooled B2"):
        buhlmann_straub_rate_shape_moments([[[10, 10], [10, 10]]], [[[0.0, 0.0], [0.0, 0.0]]], [10, 10])
    with pytest.raises(ValueError, match="common cell 1 has zero pooled B2"):
        apply_buhlmann_straub_rate_shape_prior([[10, 10]], [[1.0, 2.0], [0.0, 0.0]], [0, 0], [0, 1], k=None)
    _, sp_z, plan_z = apply_buhlmann_straub_rate_shape_prior([[10, 10]], [[1.0, 2.0], [0.0, 0.0]], [0, 0], [0], k=None)
    assert sp_z[1] == 0.0 and (plan_z[1] == 0.0).all()
    with pytest.raises(ValueError, match="cannot derive nonzero routing prior at cell 1"):
        apply_buhlmann_straub_rate_shape_prior([[10, 10, 0]], [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]], [0, 0], [0], k=None)

    # Active expert with zero exposure on common cells fails closed.
    with pytest.raises(ValueError, match="active routed expert has zero exposure on common rate-shape cells"):
        apply_buhlmann_straub_rate_shape_prior(
            [[10, 10, 0], [10, 10, 10]],
            [[1.0, 2.0, 0.0], [1.0, 2.0, 3.0]],
            [0, 1],
            [0],
            k=None,
        )

    # w == 0, t > 0 -> k == 0.0; active experts keep Y/v_bar, unseen expert gets theta == 1.0 (no 0/0 NaN).
    m_k0 = buhlmann_straub_rate_shape_moments(
        [[[10, 10, 0], [10, 10, 0]]], [[[10.0, 40.0, 0.0], [10.0, 40.0, 0.0]]], [10, 10],
    )
    assert m_k0.mode == "eb" and m_k0.w == 0.0 and m_k0.t > 0.0 and m_k0.k == 0.0
    theta0, sp0, planned0 = apply_buhlmann_straub_rate_shape_prior(
        [[20, 20, 0]], [[10.0, 40.0, 0.0]], [0], [0], k=0.0, beta=0.15,
    )
    assert theta0 == pytest.approx([0.4, 1.6, 1.0], rel=1e-12)
    assert planned0[0, 2] == pytest.approx((0.15 * 40.0 / 3.0) * float(sp0[0]), rel=1e-12)

    # Cell offered only by unseen experts is rejected.
    with pytest.raises(ValueError, match="no active routed expert offers cell 1"):
        apply_buhlmann_straub_rate_shape_prior(
            [[10, 90, 0]], [[2.0, 18.0, 0.0], [0.0, 0.0, 0.0]], [0, 0], [0], k=5.0,
            available_mask=[[True, True, True], [False, False, True]],
        )
    # Overflowing w / t in rate-shape estimator degrades to full_pool.
    m_ovf = buhlmann_straub_rate_shape_moments([[[1e306, 1e306], [1e306, 1e306]]], [[[0.0, 8.0], [8.0, 8.001]]], [1, 1])
    assert m_ovf.mode == "full_pool" and m_ovf.k is None
    # Positive pooled B2 whose sensitivity underflows float64 fails closed instead of silently zeroing unseen experts.
    with pytest.raises(ValueError, match="pooled rate shape overflows or underflows float64 at cell 0"):
        apply_buhlmann_straub_rate_shape_prior([[1000, 1000, 0]], [[1e-321, 1e-321, 0.0]], [0], [0], k=None)
    with pytest.raises(ValueError, match="pooled sensitivity overflows or underflows float64 at column 0"):
        apply_buhlmann_straub_prior([1000, 1000, 0], [[1e-321], [1e-321], [0.0]], k=None)
    # Subnormal beta that rounds planned exposure to 0 before multiplying by s_pool > 1 fails closed in both helpers.
    sub_exp = [2, 2, 0, 0, 0, 0, 0, 0]
    sub_b2 = [8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="planned routing prior B2 underflows float64 at column 0"):
        apply_buhlmann_straub_prior(sub_exp, [[x] for x in sub_b2], k=None, beta=5e-324)
    with pytest.raises(ValueError, match="planned routing prior B2 underflows float64 at column 0"):
        apply_buhlmann_straub_rate_shape_prior([sub_exp], [sub_b2], [0], [0], k=None, beta=5e-324)
    # Two-projection case where common cell does not underflow in base helper, exercising rate-shape cell guard directly.
    with pytest.raises(ValueError, match="planned rate-shape routing prior B2 underflows float64 at cell 1"):
        apply_buhlmann_straub_rate_shape_prior(
            [[100, 100, 0, 0, 0, 0, 0, 0], sub_exp],
            [[100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], sub_b2],
            [0, 1],
            [0],
            k=None,
            beta=5e-324,
        )
    _, sp_base, s_eb_base, _ = apply_buhlmann_straub_prior([10, 20, 0], [[10.0], [40.0], [0.0]], k=None)
    assert s_eb_base[:, 0] == pytest.approx([sp_base[0]] * 3, rel=1e-12)


def test_unvisited_expert_does_not_collapse_to_minimum_rate_under_binding_cap(tmp_path):
    """Under a binding cap that forces one expert down to R2, the genuinely insensitive active expert drops first."""
    units = _moe_units(4)
    weights = [20, 20]
    span_exp, span_b2 = {}, {}
    for e in range(4):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            if e == 0:
                span_exp[name] = [5, 5]
                span_b2[name] = {R2: [0.40, 0.40], R3: [0.16, 0.16]}
            elif e in (1, 2):
                span_exp[name] = [5, 5]
                span_b2[name] = {R2: [9.0, 11.0], R3: [3.6, 4.4]}
            else:
                span_exp[name] = [0, 0]
                span_b2[name] = {R2: [0.0, 0.0], R3: [0.0, 0.0]}
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights)
    pin = write(tmp_path, "sens.json", codec.encoded(doc))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())

    all_r3 = solve_pqx_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0]
    assert set(dict(all_r3.assignment).values()) == {R3}

    first_block = {next(iter(o["assignment"].values())): o["resident_bytes"][0] for o in schedule["blocks"][0]}
    cap_bytes = all_r3.totals.resident_by_rank[0] - 3 * (first_block[R3] - first_block[R2])
    chosen = dict(solve_pqx_schedule(schedule, WorkloadCaps(None, (cap_bytes,), None, None)).points[0].assignment)
    for p in PROJS:
        assert chosen[f"{STACK}.3.{p}"] == R3
        assert chosen[f"{STACK}.0.{p}"] == R2


def test_legacy_keys_prepriored_rows_and_inconsistent_routing_evidence_fail_closed(tmp_path):
    """Legacy keys, v1 evidence, pre-priored rows, missing/single-span evidence, and unreconciled cells fail closed."""
    units = _moe_units(3)
    weights = [30, 10]
    span_exp, span_b2 = {}, {}
    for e in range(3):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = [5, 5] if e < 2 else [0, 0]
            base = (4.0, 12.0, 0.0)[e]
            span_b2[name] = {R1: [base * 2, base * 3], R2: [base, base * 1.5], R3: [base * 0.5, base * 0.75]}
    good = _build_sensitivity_doc(units, span_exp, span_b2, weights)

    def _run(tag, doc, spec_extra=None, match="."):
        sub = tmp_path / tag
        sub.mkdir()
        pin = write(sub, "sens.json", codec.encoded(doc))
        spec = dict(units=units, sensitivity=[pin], **POLICY) | (spec_extra or {})
        with pytest.raises(ValueError, match=match):
            assemble_pqx_prices(spec, sub, sub / "out")

    # 1) Legacy spec key & legacy v1 evidence schema refused.
    _run("legacy_beta", good, dict(zero_visit_prior_beta=0.15), "legacy zero_visit_prior_beta is removed")
    v1_doc = copy.deepcopy(good)
    v1_doc["routing_evidence"]["schema"] = "prismaquant.pqx_routing_evidence.v1"
    _run("legacy_v1_schema", v1_doc, match="unsupported routing_evidence schema")

    # 2) Pre-priored raw rows (both legacy zero_visit_prior and new routing_prior) refused.
    for key in ("zero_visit_prior", "routing_prior"):
        bad = copy.deepcopy(good)
        bad["per_unit"][f"{STACK}.0.down"][R2][key] = dict(beta=0.15)
        _run(f"raw_{key}", bad, match=f"raw sensitivity row must not carry {key}")

    # 3) Missing routing_evidence when zero-B2, zero-visit, or routing_prior_beta is set.
    no_ev = dict(per_unit=good["per_unit"], sequences_with_gradient={n: 10 for n in units}, routing_mass={n: 1.0 for n in units})
    _run("no_ev_zero", no_ev, match="requires complete multi-span routing_evidence")
    all_zero = {n: {R2: _row(0.0), R3: _row(0.0)} for n in units}
    _run("no_ev_all_zero", dict(per_unit=all_zero), match="requires complete multi-span routing_evidence")
    _run("no_ev_all_zero_visits", dict(per_unit=all_zero, sequences_with_gradient={n: 0 for n in units}),
         match="requires complete multi-span routing_evidence")
    pos_only = {n: {R2: _row(2.0), R3: _row(1.0)} for n in units}
    _run("no_ev_pos_with_zero_visit", dict(per_unit=pos_only, sequences_with_gradient={n: 0 if ".0." in n else 10 for n in units}),
         match="requires complete multi-span routing_evidence")
    _run("no_ev_beta", dict(per_unit=pos_only, sequences_with_gradient={n: 10 for n in units}),
         dict(routing_prior_beta=0.15), "requires complete multi-span routing_evidence")

    # 4) Single-span, gapped spans, incomplete draw coverage, wrong completion_tokens, and draw-cap overflow refused.
    one_span = copy.deepcopy(good)
    s = one_span["routing_evidence"]["stacks"][STACK]
    s["spans"], s["span_weights"] = [[0, 16]], [40]
    s["span_exposure"] = [[[10, 10, 0]] for _ in PROJS]
    s["span_cell_b2"] = [[[good["per_unit"][f"{STACK}.{e}.{p}"][f]["b2"] for e in range(3)]] for p, f in s["cells"]]
    _run("one_span", one_span, match="contiguously cover")

    gap_span = copy.deepcopy(good)
    gap_span["total_seqs"] = 24
    gap_span["routing_evidence"]["stacks"][STACK]["spans"] = [[0, 8], [16, 24]]
    _run("gap_span", gap_span, match="contiguously cover")

    short_draw = copy.deepcopy(good)
    short_draw["total_seqs"] = 32
    _run("short_draw", short_draw, match="contiguously cover")

    bad_ctok = copy.deepcopy(good)
    bad_ctok["completion_tokens"] = 999
    _run("bad_ctok", bad_ctok, match="summing to completion_tokens")

    over_cap = copy.deepcopy(good)
    over_cap.update(
        k_probes=1, seq_len=1, token_scope="completion", seed_base=0,
        probe_distribution="rademacher", temperature=1.0,
        components=["W", "A", "WA"], gate_estimator=GATE_ESTIMATOR,
    )
    over_cap["routing_evidence"]["stacks"][STACK]["span_exposure"][0][0][0] = 9
    over_cap["routing_evidence"]["unit_exposure"][f"{STACK}.0.down"] += 4
    over_cap["sequences_with_gradient"][f"{STACK}.0.down"] += 4
    _run("over_cap", over_cap, match="exceeds draw cap")

    # Swapping positive projection counts in unit_exposure disagrees with sequences_with_gradient.
    swapped_exp = copy.deepcopy(good)
    swapped_exp["routing_evidence"]["unit_exposure"][f"{STACK}.0.down"] += 1
    swapped_exp["routing_evidence"]["unit_exposure"][f"{STACK}.0.up"] -= 1
    _run("swapped_exp", swapped_exp, match="disagrees with sequences_with_gradient")

    # 5) Dropping a common positive-B2 cell from cells refused.
    bad_cells = copy.deepcopy(good)
    bad_cells["routing_evidence"]["stacks"][STACK]["cells"].pop()
    bad_cells["routing_evidence"]["stacks"][STACK]["span_cell_b2"].pop()
    _run("bad_cells", bad_cells, match="routing_evidence cells differ from expected")

    # 6) Per-projection span_exposure disagreeing with unit_exposure refused.
    bad_exp = copy.deepcopy(good)
    bad_exp["routing_evidence"]["stacks"][STACK]["span_exposure"][0][0][0] += 1
    _run("bad_exp_sum", bad_exp, match="span_exposure .* disagrees with unit_exposure")

    # 7) Weighted span_cell_b2 disagreeing with pooled unit b2 (including a 1-ULP discrepancy) refused.
    bad_sb2 = copy.deepcopy(good)
    bad_sb2["routing_evidence"]["stacks"][STACK]["span_cell_b2"][0][0][0] += 1.0
    _run("bad_span_b2", bad_sb2, match="weighted span_cell_b2 .* disagrees with")

    bad_ulp = copy.deepcopy(good)
    orig_b2 = bad_ulp["per_unit"][f"{STACK}.0.down"][R1]["b2"]
    bad_ulp["per_unit"][f"{STACK}.0.down"][R1]["b2"] = math.nextafter(orig_b2, math.inf)
    _run("bad_span_b2_ulp", bad_ulp, match="weighted span_cell_b2 .* disagrees with")

    # 8) Nonzero span_cell_b2 on a zero-exposure unit or on a zero-exposure span of an active unit refused.
    bad_zero_unit = copy.deepcopy(good)
    bad_zero_unit["routing_evidence"]["stacks"][STACK]["span_cell_b2"][0][0][2] = 0.25
    _run("bad_zero_unit_sb2", bad_zero_unit, match="zero-exposure span_cell_b2 must be zero")

    span_exp_gap = copy.deepcopy(span_exp)
    span_b2_gap = copy.deepcopy(span_b2)
    span_exp_gap[f"{STACK}.0.down"] = [0, 10]
    span_b2_gap[f"{STACK}.0.down"] = {R1: [0.0, 12.0], R2: [0.0, 6.0], R3: [0.0, 3.0]}
    bad_zero_span = _build_sensitivity_doc(units, span_exp_gap, span_b2_gap, weights)
    bad_zero_span["routing_evidence"]["stacks"][STACK]["span_cell_b2"][0][0][0] = 0.25
    _run("bad_zero_span_sb2", bad_zero_span, match="zero-exposure span cell has nonzero B2")

    # 9) Missing stack coverage refused.
    missing_stack = copy.deepcopy(good)
    missing_stack["routing_evidence"]["stacks"].clear()
    _run("missing_stack", missing_stack, match="does not cover all routed_moe stacks")


def test_quantized_format_q256_and_replay_menu_verification(tmp_path):
    """quantized_format_q256 resolves URTQ1/v1.1/FP8/EXL3 rates; replay rejects tampered menus, escapes, and split shards."""
    assert quantized_format_q256("BF16") is None
    assert quantized_format_q256(R1) == 256 and quantized_format_q256(R2) == 512
    q175, r25 = format_urtq_name(1.75, allow_v11=True), format_urtq_name(2.5)
    assert quantized_format_q256(q175, allow_v11=True) == 448 and quantized_format_q256(r25) == 640
    assert quantized_format_q256("FP8_E4M3") == 2048 and quantized_format_q256("FP8_E4M3_BLOCK") == 2048
    assert quantized_format_q256("EXL3_EXT_KA2_MAAAA") == 640 and quantized_format_q256("EXL3_K8") == 2048

    units = _moe_units(3)
    weights = [20, 20]
    span_exp, span_b2 = {}, {}
    for e in range(3):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = [5, 5] if e < 2 else [0, 0]
            base = (4.0, 10.0, 0.0)[e]
            span_b2[name] = {R2: [base, base * 1.5], R3: [base * 0.5, base * 0.75]}
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights)
    pin = write(tmp_path, "sens.json", codec.encoded(doc))
    prices_ref = assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    prices = json.loads((tmp_path / prices_ref["path"]).read_bytes())
    schedule = json.loads((tmp_path / prices["schedule"]["path"]).read_bytes())
    verify_pqx_routing_prior(schedule, prices["inputs"], tmp_path)

    # Dropping an admitted rung from schedule blocks is refused.
    dropped = copy.deepcopy(schedule)
    dropped["blocks"][0] = [o for o in dropped["blocks"][0] if next(iter(o["assignment"].values())) != R3]
    with pytest.raises(ValueError, match="routed block menus or losses differ"):
        verify_pqx_routing_prior(dropped, prices["inputs"], tmp_path)

    # Fabricating a row_collapse_escape for an admitted rung is refused.
    target_unit = next(iter(dropped["blocks"][0][0]["assignment"]))
    dropped["row_collapse_escapes"] = {target_unit: {R3: ESCAPED}}
    with pytest.raises(ValueError, match="row_collapse_escapes differs from pinned sensitivity"):
        verify_pqx_routing_prior(dropped, prices["inputs"], tmp_path)

    # Split-shard routing_evidence: non-routed shard carrying routing_evidence and cross-shard stack placement fail closed.
    dense_name = "model.layers.0.self_attn.q_proj"
    mixed_units = units | {dense_name: dict(structure="dense", in_features=128, out_features=128)}
    dense_clean = dict(per_unit={dense_name: {R2: _row(1.0), R3: _row(0.5)}})
    p_routed = write(tmp_path / "split_ok", "routed.json", codec.encoded(doc))
    p_dense = write(tmp_path / "split_ok", "dense.json", codec.encoded(dense_clean))
    ok_ref = assemble_pqx_prices(dict(units=mixed_units, sensitivity=[p_dense, p_routed], **POLICY),
                                 tmp_path / "split_ok", tmp_path / "split_ok")
    ok_prices = json.loads((tmp_path / "split_ok" / ok_ref["path"]).read_bytes())
    ok_sched = json.loads((tmp_path / "split_ok" / ok_prices["schedule"]["path"]).read_bytes())
    verify_pqx_routing_prior(ok_sched, ok_prices["inputs"], tmp_path / "split_ok")

    routed_no_stacks = copy.deepcopy(doc)
    routed_no_stacks["routing_evidence"]["stacks"] = {}
    dense_with_ev = dict(
        per_unit={dense_name: {R2: _row(1.0), R3: _row(0.5)}},
        routing_evidence=dict(
            schema=ROUTING_EVIDENCE_SCHEMA,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            unit_exposure={},
            stacks={STACK: copy.deepcopy(doc["routing_evidence"]["stacks"][STACK]) | dict(spans=[[0, 4], [4, 8]])},
        ),
    )
    p_r_empty = write(tmp_path / "split_bad", "routed.json", codec.encoded(routed_no_stacks))
    p_d_ev = write(tmp_path / "split_bad", "dense.json", codec.encoded(dense_with_ev))
    with pytest.raises(ValueError, match="non-routed sensitivity document must not carry routing_evidence"):
        assemble_pqx_prices(dict(units=mixed_units, sensitivity=[p_d_ev, p_r_empty], **POLICY),
                            tmp_path / "split_bad", tmp_path / "split_bad")
    bad_inputs = copy.deepcopy(ok_prices["inputs"])
    bad_inputs["sensitivity"] = [p_d_ev, p_r_empty]
    with pytest.raises(ValueError, match="non-routed sensitivity document must not carry routing_evidence"):
        verify_pqx_routing_prior(ok_sched, bad_inputs, tmp_path / "split_bad")

    # Cross-shard stack evidence: a routed shard for stack 1 cannot carry stack 0's evidence.
    stack1 = "model.layers.1.mlp.experts"
    units1 = {
        f"{stack1}.{e}.{p}": dict(structure="routed_moe", in_features=128, out_features=128, moe_role=[stack1, e, p])
        for e in range(3) for p in PROJS
    }
    doc1 = copy.deepcopy(doc)
    doc1["per_unit"] = {k.replace(STACK, stack1): v for k, v in doc["per_unit"].items()}
    doc1["sequences_with_gradient"] = {k.replace(STACK, stack1): v for k, v in doc["sequences_with_gradient"].items()}
    doc1["routing_evidence"]["unit_exposure"] = {k.replace(STACK, stack1): v for k, v in doc["routing_evidence"]["unit_exposure"].items()}
    doc1["routing_evidence"]["stacks"] = {
        stack1: copy.deepcopy(doc["routing_evidence"]["stacks"][STACK]),
        STACK: copy.deepcopy(doc["routing_evidence"]["stacks"][STACK]),
    }
    p_s0 = write(tmp_path / "split_xstack", "s0.json", codec.encoded(routed_no_stacks))
    p_s1 = write(tmp_path / "split_xstack", "s1.json", codec.encoded(doc1))
    with pytest.raises(ValueError, match="routing_evidence.stacks names stacks absent from this document"):
        assemble_pqx_prices(dict(units=units | units1, sensitivity=[p_s0, p_s1], **POLICY),
                            tmp_path / "split_xstack", tmp_path / "split_xstack")


def test_v11_quarter_rate_routed_pricing_and_replay(tmp_path):
    """Gated v1.1 quarter-rate routed pricing reconciles, counts quarter-rate inversions, replays, and solves."""
    q125 = format_urtq_name(1.25, allow_v11=True)
    q175 = format_urtq_name(1.75, allow_v11=True)
    units = _moe_units(3)
    weights = [20, 20]
    span_exp, span_b2 = {}, {}
    for e in range(3):
        sens = (1.0, 4.0, 0.0)[e]
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = [5, 5] if e < 2 else [0, 0]
            # Deliberate quarter-rate inversion on down (q175 > q125) to verify v1.1 q256 ordering.
            q125_mul = 1.5 if p == "down" else 3.0
            q175_mul = 2.0 if p == "down" else 1.8
            span_b2[name] = {
                q125: [float(sens * q125_mul * (1.0 + 0.1 * r)) for r in range(2)],
                q175: [float(sens * q175_mul * (1.0 + 0.1 * r)) for r in range(2)],
                R2: [float(sens * 1.0 * (1.0 + 0.1 * r)) for r in range(2)],
            }
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights)
    pin = write(tmp_path, "sens_v11.json", codec.encoded(doc))

    with pytest.raises(ValueError, match=URTQ1_QUARTER_RATES_TOKEN):
        assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path / "off")

    v11_policy = dict(
        compat_profile="extended",
        must_understand=["per_expert_mixed_k", "split_gate_up_k", URTQ1_QUARTER_RATES_TOKEN],
    )
    prices_ref = assemble_pqx_prices(dict(units=units, sensitivity=[pin], **v11_policy), tmp_path, tmp_path / "on")
    prices = json.loads((tmp_path / "on" / prices_ref["path"]).read_bytes())
    schedule = json.loads((tmp_path / "on" / prices["schedule"]["path"]).read_bytes())
    verify_pqx_routing_prior(schedule, prices["inputs"], tmp_path)

    st = schedule["routing_prior"]["stacks"][STACK]
    assert st["monotonicity_inversions"] == 1
    assert ["down", q125] in st["cells"] and ["down", q175] in st["cells"]
    solved = solve_pqx_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0]
    assert set(dict(solved.assignment).values()) == {R2}


def test_pooled_prices_charge_each_visit_once_and_keep_the_lower_envelope(tmp_path):
    units = _moe_units(2)
    visits = {u: [2, 2] for u in units}
    # The common R2 scores give full pooling. R3 costs 2 on average. R4 cannot raise that price.
    spans = {u: {R2: [6, 6], R3: [3, 3] if units[u]["moe_role"][1] == 0 else [1, 1], R4: [4, 4]} for u in units}
    ref = write(tmp_path, "raw.json", codec.encoded(_build_sensitivity_doc(units, visits, spans, [10, 10], extra_bf16=True)))
    for mu in (0, 2):
        spec = dict(units=units, sensitivity=[ref], flip_mu=mu, **POLICY)
        output = tmp_path / str(mu)
        assemble_pqx_prices(spec, tmp_path, output)
        schedule = json.loads((output / "schedule.json").read_bytes())
        verify_pqx_routing_prior(schedule, spec, tmp_path)
        for menu in schedule["blocks"]:
            # Each projection owns one sixth of the visits. The R4 penalty still uses R4 distortion.
            losses = {next(iter(o["assignment"].values())): Fraction(o["loss"]) for o in menu}
            assert losses == {"BF16": 0, R2: 6 + mu * (1 / 6) * .073125,
                              R3: 2 + mu * (1 / 6) * .01828125, R4: 2 + mu * (1 / 6) * .0045703125}


def test_pqx_menu_is_an_exact_disjoint_partition(tmp_path):
    from prismaquant.pact_campaign_prices import _check_pqx_roster

    topology = dict(blocks=[dict(members=["u"], candidate_formats=[[0, R1], [1, R2], [2, R3]])])
    spec = dict(units={"u": {}}, topology=write(tmp_path, "menu.json", codec.encoded(topology)), topology_sha256=codec.sha256(topology))

    def check(costs, escapes, absent):
        _check_pqx_roster(spec, tmp_path, {"u": dict.fromkeys(costs)}, {"u": dict.fromkeys(escapes)}, {"u": absent})

    check([R1], [R2], [R3])
    for extra in ([R1], [R2], [R3]):
        with pytest.raises(ValueError, match="planned menu"):
            check([R1], [R2], [R3] + extra)
    with pytest.raises(ValueError, match="planned menu"):
        check([R1, R2], [R2], [R3])
    with pytest.raises(ValueError, match="planned menu"):
        check([R1], [R2], [])
