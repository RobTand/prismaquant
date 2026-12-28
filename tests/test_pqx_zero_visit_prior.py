"""Issue #6615: Closed-form Bühlmann–Straub Empirical-Bayes routing prior over multi-span PQX B2 evidence."""
import copy
from fractions import Fraction
import json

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
    buhlmann_straub_stack_moments,
)
from prismaquant.pact_v2_binder import WorkloadCaps, solve_pqx_schedule
from prismaquant.urtq_spec import format_urtq_name, select_routing_reference_format

STACK = "model.layers.0.mlp.experts"
R1, R2, R3, R4 = "URTQ1_KA1_M0000", "URTQ1_KA2_M0000", "URTQ1_KA3_M0000", "URTQ1_KA4_M0000"
POLICY = dict(compat_profile="extended", must_understand=["per_expert_mixed_k", "split_gate_up_k"])
CLEAN = dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=[])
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


def _exact_bs_prior_oracle(exposure, raw_b2, *, k, beta=Fraction(15, 100), avail=None):
    """Independent pure-Python exact Fraction oracle for Bühlmann–Straub shrinkage in both mixture terms."""
    e_count = len(exposure)
    n_cols = len(raw_b2[0])
    if avail is None:
        avail = [[True] * n_cols for _ in range(e_count)]
    v = [Fraction(x) for x in exposure]
    n_tot = sum(v)
    beta_f = Fraction(beta)
    k_f = None if k is None else Fraction(k)
    out = [[Fraction(0)] * n_cols for _ in range(e_count)]
    for j in range(n_cols):
        act_j = [e for e in range(e_count) if v[e] > 0 and avail[e][j]]
        sp = sum(Fraction(raw_b2[e][j]) for e in act_j) / sum(v[e] for e in act_j)
        for e in range(e_count):
            if not avail[e][j]:
                continue
            plan_v = (1 - beta_f) * v[e] + beta_f * (n_tot / e_count)
            if k_f is None or (k_f == 0 and v[e] == 0):
                s_eb = sp
            else:
                s_eb = (Fraction(raw_b2[e][j]) + k_f * sp) / (v[e] + k_f)
            out[e][j] = plan_v * s_eb
    return out


def _moe_units(n_experts=4):
    return {
        f"{STACK}.{e}.{proj}": dict(structure="routed_moe", in_features=128, out_features=128,
                                    moe_role=[STACK, e, proj])
        for e in range(n_experts) for proj in PROJS
    }


def _build_sensitivity_doc(units, span_exp_by_unit, span_b2_by_unit, span_weights, *, ref_fmt=R2, extra_bf16=False):
    """Build a valid multi-span sensitivity document with exact reconciled routing_evidence."""
    n_spans = len(span_weights)
    w_tot = sum(span_weights)
    experts = sorted({u["moe_role"][1] for u in units.values()})
    per_unit, unit_exposure = {}, {}
    for name in sorted(units):
        fmts = sorted(span_b2_by_unit[name])
        per_unit[name] = {}
        for fmt in fmts:
            pooled = float(sum(Fraction(span_b2_by_unit[name][fmt][r]) * span_weights[r] for r in range(n_spans)) / w_tot)
            per_unit[name][fmt] = _row(pooled)
        if extra_bf16:
            per_unit[name]["BF16"] = dict(b2=0.0)
        unit_exposure[name] = sum(span_exp_by_unit[name])
    span_exp_sum = [
        [sum(span_exp_by_unit[f"{STACK}.{e}.{p}"][r] for p in PROJS) for e in experts]
        for r in range(n_spans)
    ]
    span_b2_ref = [
        [float(sum(Fraction(span_b2_by_unit[f"{STACK}.{e}.{p}"][ref_fmt][r]) for p in PROJS)) for e in experts]
        for r in range(n_spans)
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
                    reference_format=ref_fmt,
                    projections=list(PROJS),
                    experts=experts,
                    spans=spans,
                    span_weights=list(span_weights),
                    span_exposure_sum=span_exp_sum,
                    span_b2=span_b2_ref,
                ),
            },
        ),
    )


def test_buhlmann_straub_matches_exact_fraction_oracle_with_and_without_unseen_experts(tmp_path):
    """All-active and partially-unseen cohorts both match the exact Fraction Bühlmann–Straub oracle and preserve BF16."""
    units = _moe_units(4)
    weights = [30, 10, 20]
    # Case 1: Expert 3 has zero exposure; experts 0..2 vary across spans with positive within & between variance.
    exp_by_e = [[10, 12, 8], [20, 15, 25], [6, 9, 15], [0, 0, 0]]
    # Slightly different projection count on expert 2 span 1 (like sealed DSV4.1 L34 E344 77/76/77).
    span_exp, span_b2 = {}, {}
    for e in range(4):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            ex = list(exp_by_e[e])
            if e == 2 and p == "down":
                ex[1] -= 1
            span_exp[name] = ex
            base_rate = (1.0, 4.0, 9.0, 0.0)[e]
            span_b2[name] = {
                R2: [float(ex[r] * base_rate * (1.0 + 0.15 * r)) for r in range(3)],
                R3: [float(ex[r] * 0.4 * base_rate * (1.0 + 0.10 * r)) for r in range(3)],
            }
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights, ref_fmt=R2, extra_bf16=True)
    pin = write(tmp_path, "sens.json", codec.encoded(doc))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())

    prior = schedule["routing_prior"]
    assert prior["schema"] == ROUTING_PRIOR_SCHEMA
    assert prior["source"] == ROUTING_PRIOR_SOURCE
    assert prior["evidence_kind"] == ROUTING_EVIDENCE_KIND
    assert prior["beta"] == DEFAULT_ROUTING_PRIOR_BETA == 0.15
    assert "units" not in prior

    srec = doc["routing_evidence"]["stacks"][STACK]
    v_exp = [[Fraction(cell, 3) for cell in row] for row in srec["span_exposure_sum"]]
    mode, k_f, w_f, t_f, df_w, n_tot = _exact_bs_moments_oracle(v_exp, srec["span_b2"], weights)
    st = prior["stacks"][STACK]
    assert st["mode"] == mode == "eb" and st["reference_format"] == R2
    assert (st["experts"], st["active_experts"], st["zero_exposure_experts"], st["spans"], st["df_w"]) == (4, 3, 1, 3, df_w)
    assert st["total_exposure"] == pytest.approx(float(n_tot), rel=1e-12)
    assert st["k"] == pytest.approx(float(k_f), rel=1e-12)
    assert st["w"] == pytest.approx(float(w_f), rel=1e-12)
    assert st["t"] == pytest.approx(float(t_f), rel=1e-12)

    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    for p in PROJS:
        members = [f"{STACK}.{e}.{p}" for e in range(4)]
        raw_mat = [[doc["per_unit"][m][R2]["b2"], doc["per_unit"][m][R3]["b2"]] for m in members]
        want = _exact_bs_prior_oracle([doc["routing_evidence"]["unit_exposure"][m] for m in members], raw_mat, k=k_f)
        for e, m in enumerate(members):
            assert by_unit[m][R2] == pytest.approx(float(want[e][0]), rel=1e-12)
            assert by_unit[m][R3] == pytest.approx(float(want[e][1]), rel=1e-12)
            assert by_unit[m]["BF16"] == 0.0

    # Case 2: All-active cohort (zero_exposure_experts == 0) STILL receives Bühlmann–Straub shrinkage.
    sub = tmp_path / "all_active"
    sub.mkdir()
    exp_all = [[10, 12, 8], [20, 15, 25], [6, 9, 15], [3, 5, 4]]
    span_exp2, span_b2_2 = {}, {}
    for e in range(4):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp2[name] = exp_all[e]
            base_rate = (1.0, 4.0, 9.0, 2.0)[e]
            span_b2_2[name] = {R2: [float(exp_all[e][r] * base_rate * (1.0 + 0.2 * r)) for r in range(3)]}
    doc2 = _build_sensitivity_doc(units, span_exp2, span_b2_2, weights, ref_fmt=R2)
    pin2 = write(sub, "sens.json", codec.encoded(doc2))
    assemble_pqx_prices(dict(units=units, sensitivity=[pin2], **POLICY), sub, sub)
    sched2 = json.loads((sub / "schedule.json").read_bytes())
    assert sched2["routing_prior"]["stacks"][STACK]["zero_exposure_experts"] == 0
    by_unit2 = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in sched2["blocks"]
    }
    raw_b2_e0 = doc2["per_unit"][f"{STACK}.0.down"][R2]["b2"]
    assert by_unit2[f"{STACK}.0.down"][R2] != pytest.approx(raw_b2_e0, rel=1e-3)


def test_continuity_from_zero_to_one_and_scale_invariance():
    """Planned B2 is continuous from v=0 to v=1 and invariant to scaling exposure with k or rescaling B2."""
    span_v = [[10, 20, 30, 0], [12, 18, 32, 0], [8, 22, 28, 0]]
    span_b = [[12.0, 45.0, 130.0, 0.0], [16.0, 38.0, 150.0, 0.0], [9.0, 50.0, 115.0, 0.0]]
    weights = [100, 100, 100]
    m0 = buhlmann_straub_stack_moments(span_v, span_b, weights)
    assert m0.mode == "eb" and m0.k is not None and m0.k > 0

    # 1) Exposure scaling: v -> 50*v scales k -> 50*k and leaves planned B2 invariant.
    m_scaled_v = buhlmann_straub_stack_moments([[50 * x for x in row] for row in span_v], span_b, weights)
    assert m_scaled_v.k == pytest.approx(50.0 * m0.k, rel=1e-12)
    v_tot = [sum(span_v[r][e] for r in range(3)) for e in range(4)]
    b_tot = [[sum(span_b[r][e] for r in range(3)) / 3.0] for e in range(4)]
    _, _, _, p0 = apply_buhlmann_straub_prior(v_tot, b_tot, k=m0.k, beta=0.15)
    _, _, _, p_v = apply_buhlmann_straub_prior([50 * x for x in v_tot], b_tot, k=m_scaled_v.k, beta=0.15)
    assert p_v == pytest.approx(p0, rel=1e-12)

    # 2) B2 scaling across 40 orders of magnitude: k is invariant and planned scales linearly.
    for factor in (1e-20, 1e20):
        m_b = buhlmann_straub_stack_moments(span_v, [[factor * x for x in row] for row in span_b], weights)
        assert m_b.k == pytest.approx(m0.k, rel=1e-11)
        _, _, _, p_b = apply_buhlmann_straub_prior(v_tot, [[factor * x for x in row] for row in b_tot], k=m_b.k, beta=0.15)
        assert p_b == pytest.approx(p0 * factor, rel=1e-11)

    # 3) Continuity from v=0 to v=1: an expert with 1 typical visit (b2 = s_pool) matches v=0 closely.
    v_zero = [1000, 1000, 1000, 0]
    b_zero = [[1000.0], [3000.0], [5000.0], [0.0]]
    _, s_pool, _, p_zero = apply_buhlmann_straub_prior(v_zero, b_zero, k=1000.0, beta=0.15)
    v_one = [1000, 1000, 1000, 1]
    b_one = [[1000.0], [3000.0], [5000.0], [float(s_pool[0])]]
    _, _, _, p_one = apply_buhlmann_straub_prior(v_one, b_one, k=1000.0, beta=0.15)
    assert abs(p_one[3, 0] - p_zero[3, 0]) / p_zero[3, 0] < 0.01
    # Even a noisy 10x single-visit spike is damped by k=1000 instead of blowing up by 1/pf.
    b_spike = [[1000.0], [3000.0], [5000.0], [10.0 * float(s_pool[0])]]
    _, s_pool_spike, s_eb_spike, _ = apply_buhlmann_straub_prior(v_one, b_spike, k=1000.0, beta=0.15)
    assert s_eb_spike[3, 0] == pytest.approx(
        (1.0 / 1001.0) * (10.0 * float(s_pool[0])) + (1000.0 / 1001.0) * float(s_pool_spike[0]), rel=1e-12
    )
    assert s_eb_spike[3, 0] < 1.01 * s_pool_spike[0]


def test_buhlmann_straub_edge_cases_and_mixed_menus():
    """Verify every boundary condition in the dual-assented Bühlmann–Straub contract table."""
    # R < 2 rejected.
    with pytest.raises(ValueError, match="at least 2 spans"):
        buhlmann_straub_stack_moments([[10, 10]], [[1.0, 2.0]], [10])
    # E_act < 2 rejected.
    with pytest.raises(ValueError, match="at least 2 active experts"):
        buhlmann_straub_stack_moments([[10, 0], [10, 0]], [[1.0, 0.0], [2.0, 0.0]], [10, 10])
    # df_w <= 0 (each expert appears in only 1 span) rejected.
    with pytest.raises(ValueError, match="within-expert degrees of freedom"):
        buhlmann_straub_stack_moments([[10, 0], [0, 10]], [[1.0, 0.0], [0.0, 2.0]], [10, 10])
    # Zero exposure with nonzero B2 rejected (both in moments and prior).
    with pytest.raises(ValueError, match="zero-exposure span cell has nonzero B2"):
        buhlmann_straub_stack_moments([[10, 0], [10, 10]], [[1.0, 0.5], [1.0, 2.0]], [10, 10])
    with pytest.raises(ValueError, match="zero-exposure routed expert has nonzero B2"):
        apply_buhlmann_straub_prior([10, 0], [[1.0], [0.5]], k=5.0)
    # Negative or nonfinite B2 rejected.
    for bad_val in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite non-negative"):
            buhlmann_straub_stack_moments([[10, 10], [10, 10]], [[bad_val, 1.0], [1.0, 2.0]], [10, 10])
        with pytest.raises(ValueError, match="finite non-negative"):
            apply_buhlmann_straub_prior([10, 10], [[bad_val], [1.0]], k=1.0)

    # t <= 0 -> full_pool mode (k is None), s_eb == s_pool for all experts.
    m_pool = buhlmann_straub_stack_moments([[10, 10], [10, 10]], [[1.0, 1.0], [5.0, 5.0]], [10, 10])
    assert m_pool.mode == "full_pool" and m_pool.k is None and m_pool.t <= 0.0
    # Zero-variance roundoff boundary: exact w == t == 0 must stay full_pool (never fabricate k=0 from float roundoff).
    for div in (1, 3):
        v_z = [[1, 1], [2, 10]]
        b_z = [[1.0, 1.0], [2.0, 10.0]]
        w_z = [1, 1]
        m_zero = buhlmann_straub_stack_moments(v_z, b_z, w_z, exposure_divisor=div)
        o_mode, o_k, o_w, o_t, _, _ = _exact_bs_moments_oracle(
            [[Fraction(x, div) for x in row] for row in v_z], b_z, w_z,
        )
        assert (m_zero.mode, m_zero.k, m_zero.w, m_zero.t) == (o_mode, o_k, float(o_w), float(o_t)) == ("full_pool", None, 0.0, 0.0)
    # Exact nonzero-w cancellation (q_b == (E-1)*w => t == 0) must stay full_pool, and huge w/t overflow -> full_pool.
    m_cancel = buhlmann_straub_stack_moments([[1, 1], [1, 1]], [[0.0, 8.0], [8.0, 8.0]], [1, 1])
    assert m_cancel.mode == "full_pool" and m_cancel.k is None and m_cancel.w == 4.0 and m_cancel.t == 0.0
    m_ovf = buhlmann_straub_stack_moments([[1e295, 1e295], [1e295, 1e295]], [[0.0, 8.0], [8.0, 8.0 * (1.0 + 2.0**-52)]], [1, 1])
    assert m_ovf.mode == "full_pool" and m_ovf.k is None
    m_ovf_fast = buhlmann_straub_stack_moments([[1e306, 1e306], [1e306, 1e306]], [[0.0, 8.0], [8.0, 8.001]], [1, 1])
    assert m_ovf_fast.mode == "full_pool" and m_ovf_fast.k is None
    _, sp, s_eb, planned = apply_buhlmann_straub_prior([10, 20, 0], [[10.0], [40.0], [0.0]], k=m_pool.k, beta=0.15)
    assert s_eb[:, 0] == pytest.approx([sp[0], sp[0], sp[0]], rel=1e-12)
    want_pool = _exact_bs_prior_oracle([10, 20, 0], [[10.0], [40.0], [0.0]], k=None)
    assert planned[:, 0] == pytest.approx([float(r[0]) for r in want_pool], rel=1e-12)

    # w == 0, t > 0 -> k == 0.0; active experts keep b2/v, unseen expert gets s_pool (no 0/0 NaN).
    m_k0 = buhlmann_straub_stack_moments([[10, 10, 0], [10, 10, 0]], [[10.0, 40.0, 0.0], [10.0, 40.0, 0.0]], [10, 10])
    assert m_k0.mode == "eb" and m_k0.w == 0.0 and m_k0.t > 0.0 and m_k0.k == 0.0
    _, sp0, s_eb0, planned0 = apply_buhlmann_straub_prior([20, 20, 0], [[10.0], [40.0], [0.0]], k=0.0, beta=0.15)
    assert s_eb0[:, 0] == pytest.approx([0.5, 2.0, sp0[0]], rel=1e-12)
    assert planned0[2, 0] == pytest.approx((0.15 * 40.0 / 3.0) * sp0[0], rel=1e-12)

    # Positive exposure with zero B2 is accepted; whole-cohort zero B2 is accepted when all visited, refused when any v==0.
    _, _, s_eb_z, planned_z = apply_buhlmann_straub_prior([10, 10], [[0.0], [20.0]], k=5.0, beta=0.15)
    assert s_eb_z[0, 0] == pytest.approx((0.0 + 5.0 * 1.0) / 15.0, rel=1e-12) and planned_z[0, 0] > 0.0
    _, _, _, planned_all0 = apply_buhlmann_straub_prior([10, 10], [[0.0], [0.0]], k=None, beta=0.15)
    assert (planned_all0 == 0.0).all()
    with pytest.raises(ValueError, match="cannot derive nonzero routing prior"):
        apply_buhlmann_straub_prior([10, 0], [[0.0], [0.0]], k=None, beta=0.15)

    # Mixed menus preserve full-stack N and E while pooling each format over active offering experts only.
    avail = [[True, True], [True, False], [True, True]]
    raw = [[2.0, 1.0], [18.0, 0.0], [0.0, 0.0]]
    _, sp_m, _, planned_m = apply_buhlmann_straub_prior([10, 90, 0], raw, k=20.0, beta=0.15, available_mask=avail)
    want_m = _exact_bs_prior_oracle([10, 90, 0], raw, k=20, avail=avail)
    assert sp_m[1] == pytest.approx(1.0 / 10.0, rel=1e-12)
    for e in range(3):
        for j in range(2):
            if avail[e][j]:
                assert planned_m[e, j] == pytest.approx(float(want_m[e][j]), rel=1e-12)
    # Format offered only by unseen experts is rejected.
    with pytest.raises(ValueError, match="no active routed expert offers format column 1"):
        apply_buhlmann_straub_prior([10, 90, 0], [[2.0, 0.0], [18.0, 0.0], [0.0, 0.0]], k=5.0,
                                    available_mask=[[True, False], [True, False], [True, True]])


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
                span_b2[name] = {R2: [0.55, 0.55], R3: [0.50, 0.50]}
            elif e in (1, 2):
                span_exp[name] = [5, 5]
                span_b2[name] = {R2: [9.0, 11.0], R3: [3.6, 4.4]}
            else:
                span_exp[name] = [0, 0]
                span_b2[name] = {R2: [0.0, 0.0], R3: [0.0, 0.0]}
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights, ref_fmt=R2)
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
    """Legacy keys, pre-priored raw rows, missing/single-span evidence, and unreconciled span totals fail closed."""
    units = _moe_units(3)
    weights = [30, 10]
    span_exp, span_b2 = {}, {}
    for e in range(3):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = [5, 5] if e < 2 else [0, 0]
            base = (4.0, 12.0, 0.0)[e]
            span_b2[name] = {R1: [base * 2, base * 3], R2: [base, base * 1.5], R3: [base * 0.5, base * 0.75]}
    good = _build_sensitivity_doc(units, span_exp, span_b2, weights, ref_fmt=R2)

    def _run(tag, doc, spec_extra=None, match="."):
        sub = tmp_path / tag
        sub.mkdir()
        pin = write(sub, "sens.json", codec.encoded(doc))
        spec = dict(units=units, sensitivity=[pin], **POLICY) | (spec_extra or {})
        with pytest.raises(ValueError, match=match):
            assemble_pqx_prices(spec, sub, sub / "out")

    # 1) Legacy spec key refused.
    _run("legacy_beta", good, dict(zero_visit_prior_beta=0.15), "legacy zero_visit_prior_beta is removed")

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
    s["span_exposure_sum"] = [[30, 30, 0]]
    s["span_b2"] = [[sum(good["per_unit"][f"{STACK}.{e}.{p}"][R2]["b2"] for p in PROJS) for e in range(3)]]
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
    over_cap["routing_evidence"]["stacks"][STACK]["span_exposure_sum"][0][0] = 25
    over_cap["routing_evidence"]["unit_exposure"][f"{STACK}.0.down"] += 10
    over_cap["sequences_with_gradient"][f"{STACK}.0.down"] += 10
    _run("over_cap", over_cap, match="exceeds draw cap")

    # Swapping positive projection counts in unit_exposure (preserving span_exposure_sum) disagrees with sequences_with_gradient.
    swapped_exp = copy.deepcopy(good)
    swapped_exp["routing_evidence"]["unit_exposure"][f"{STACK}.0.down"] += 1
    swapped_exp["routing_evidence"]["unit_exposure"][f"{STACK}.0.up"] -= 1
    _run("swapped_exp", swapped_exp, match="disagrees with sequences_with_gradient")

    # 5) Reference format below R512 or not lowest common admitted refused.
    for tag, bad_fmt in (("ref_below_floor", R1), ("ref_not_lowest", R3)):
        bad_ref = copy.deepcopy(good)
        bad_ref["routing_evidence"]["stacks"][STACK]["reference_format"] = bad_fmt
        _run(tag, bad_ref, match="reference_format .* differs from")

    # 6) span_exposure_sum disagreeing with unit_exposure refused.
    bad_exp = copy.deepcopy(good)
    bad_exp["routing_evidence"]["stacks"][STACK]["span_exposure_sum"][0][0] += 1
    _run("bad_exp_sum", bad_exp, match="span_exposure_sum .* disagrees with unit_exposure")

    # 7) Weighted span_b2 disagreeing with pooled reference_format b2 refused.
    bad_sb2 = copy.deepcopy(good)
    bad_sb2["routing_evidence"]["stacks"][STACK]["span_b2"][0][0] += 1.0
    _run("bad_span_b2", bad_sb2, match="weighted span_b2 .* disagrees with")

    # 8) Missing stack coverage refused.
    missing_stack = copy.deepcopy(good)
    missing_stack["routing_evidence"]["stacks"].clear()
    _run("missing_stack", missing_stack, match="does not cover all routed_moe stacks")


def test_select_routing_reference_format_and_replay_menu_verification(tmp_path):
    """Reference format selection covers URTQ1, FP8_E4M3_BLOCK, EXL3_EXT_*, ties; replay rejects reduced menus/escapes."""
    assert select_routing_reference_format(["BF16", R1, R2, R3]) == R2
    q175, r25 = format_urtq_name(1.75, allow_v11=True), format_urtq_name(2.5)
    assert select_routing_reference_format(["BF16", q175, r25], allow_v11=True) == r25
    assert select_routing_reference_format(["BF16", q175], allow_v11=True, min_rung_q256=384) == q175
    assert select_routing_reference_format(["BF16", "FP8_E4M3_BLOCK"]) == "FP8_E4M3_BLOCK"
    assert select_routing_reference_format(["BF16", "EXL3_EXT_KA2_MAAAA", "EXL3_EXT_KA3_M0000"]) == "EXL3_EXT_KA2_MAAAA"
    assert select_routing_reference_format(["URTQ1_KA8_M0000", "FP8_E4M3_BLOCK", "FP8_E4M3", "EXL3_K8"]) == "EXL3_K8"
    assert select_routing_reference_format(["URTQ1_KA8_M0000", "FP8_E4M3_BLOCK", "FP8_E4M3"]) == "FP8_E4M3"
    with pytest.raises(ValueError, match="no common admitted quantized format at or above R512"):
        select_routing_reference_format(["BF16", R1])

    units = _moe_units(3)
    weights = [20, 20]
    span_exp, span_b2 = {}, {}
    for e in range(3):
        for p in PROJS:
            name = f"{STACK}.{e}.{p}"
            span_exp[name] = [5, 5] if e < 2 else [0, 0]
            base = (4.0, 10.0, 0.0)[e]
            span_b2[name] = {R2: [base, base * 1.5], R3: [base * 0.5, base * 0.75]}
    doc = _build_sensitivity_doc(units, span_exp, span_b2, weights, ref_fmt=R2)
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

    # Fabricating a row_collapse_escape for an admitted rung is refused (alone or paired with dropping the rung).
    target_unit = next(iter(dropped["blocks"][0][0]["assignment"]))
    dropped["row_collapse_escapes"] = {target_unit: {R3: dict(rel_frob=0.9, max_row_rel_frob=3.0, reasons=["rel_frob"])}}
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
