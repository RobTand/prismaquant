"""Audit B §1.5: PQX zero-visit MoE expert prior (beta = 0.15 uniform + layer median sensitivity)."""
import json
from fractions import Fraction
from statistics import median

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_prices import assemble_exl3_prices
from prismaquant.pact_routed_tiered_dp import DEFAULT_PRIOR_BETA
from prismaquant.pact_v2_binder import WorkloadCaps, solve_exl3_schedule

STACK = "model.layers.0.mlp.experts"
R2, R3, R4 = "UTQ1_KA2_M0000", "UTQ1_KA3_M0000", "UTQ1_KA4_M0000"
POLICY = dict(compat_profile="extended", must_understand=["per_expert_mixed_k", "split_gate_up_k"])
CLEAN = dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=[])


def _row(b2, **extra):
    return dict(b2=b2, guard=CLEAN, **extra)


def _independent_prior_oracle(mass, raw_b2, *, avail=None, beta=0.15):
    """Independent closed-form pure-Python oracle for the beta-uniform + layer-median sensitivity prior."""
    e_count = len(mass)
    total_mass = sum(mass)
    pf = [m / total_mass for m in mass]
    plan = [(1.0 - beta) * p + beta / e_count for p in pf]
    n_cols = len(raw_b2[0])
    if avail is None:
        avail = [[True] * n_cols for _ in range(e_count)]
    out = [[0.0] * n_cols for _ in range(e_count)]
    for j in range(n_cols):
        active_sens = [raw_b2[e][j] / pf[e] for e in range(e_count) if pf[e] > 0.0 and avail[e][j]]
        med_sens = median(active_sens)
        for e in range(e_count):
            if not avail[e][j]:
                continue
            cond = (raw_b2[e][j] / pf[e]) if pf[e] > 0.0 else med_sens
            out[e][j] = plan[e] * cond
    return out


def _moe_units(n_experts=4):
    return {
        f"{STACK}.{e}.{proj}": dict(structure="routed_moe", in_features=128, out_features=128,
                                    moe_role=[STACK, e, proj])
        for e in range(n_experts) for proj in ("gate", "up", "down")
    }


def test_zero_visit_expert_receives_exact_beta015_layer_median_prior(tmp_path):
    """Unvisited expert 3 matches the closed-form beta=0.15 uniform + layer median sensitivity prior."""
    units = _moe_units(4)
    costs, visits, mass = {}, {}, {}
    for e in range(4):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            if e == 3:
                costs[name] = {R2: _row(0.0), R3: _row(0.0)}
                visits[name] = 0
                mass[name] = 0.0
            else:
                base = (2.0, 10.0, 20.0)[e]
                costs[name] = {R2: _row(base), R3: _row(0.4 * base)}
                visits[name] = 4
                mass[name] = 1.0

    pin = write(tmp_path, "sens.json", codec.encoded(dict(
        per_unit=costs,
        sequences_with_gradient=visits,
        routing_mass=mass,
        unrouted_units=[f"{STACK}.3.{p}" for p in ("gate", "up", "down")],
    )))
    assemble_exl3_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())

    assert schedule["zero_visit_prior"]["beta"] == DEFAULT_PRIOR_BETA == 0.15
    assert schedule["zero_visit_prior"]["source"] == "layer_median_sensitivity"
    assert schedule["zero_visit_prior"]["units"][f"{STACK}.3.down"]["zero_visit"] is True
    assert schedule["zero_visit_prior"]["units"][f"{STACK}.3.down"]["visit_count"] == 0

    # Independent closed-form oracle: pf = [1/3, 1/3, 1/3, 0], median_sens(R2) = 10/(1/3) = 30.0,
    # plan(3) = 0.15/4 = 0.0375 -> planned(3, R2) = 1.125, planned(3, R3) = 0.45.
    expected = _independent_prior_oracle(
        [1.0, 1.0, 1.0, 0.0],
        [[2.0, 0.8], [10.0, 4.0], [20.0, 8.0], [0.0, 0.0]],
        beta=0.15,
    )
    assert expected[3][0] == pytest.approx(1.125, rel=1e-12)
    assert expected[3][1] == pytest.approx(0.45, rel=1e-12)
    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    for e in range(4):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            assert by_unit[name][R2] == pytest.approx(expected[e][0], rel=1e-12)
            assert by_unit[name][R3] == pytest.approx(expected[e][1], rel=1e-12)
    assert by_unit[f"{STACK}.3.down"][R2] > by_unit[f"{STACK}.3.down"][R3] > 0.0


def test_mixed_menu_preserves_full_layer_mass_and_expert_count(tmp_path):
    """Mixed-menu cohorts keep full layer pf and E (never renormalizing onto the offering subset)."""
    units = _moe_units(3)
    # Layer masses [1, 9, 0] -> pf = [0.1, 0.9, 0.0], E = 3, beta = 0.15 -> plan = [0.135, 0.815, 0.05].
    # R4 is offered ONLY by experts 0 and 2 (expert 1 omits R4):
    #   s_0(R4) = 1.0 / 0.1 = 10.0 -> planned_0(R4) = 0.135 * 10.0 = 1.35, planned_2(R4) = 0.05 * 10.0 = 0.50.
    costs, mass = {}, {}
    for e, m in enumerate((1.0, 9.0, 0.0)):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            mass[name] = m
            if e == 0:
                costs[name] = {R2: _row(2.0), R4: _row(1.0)}
            elif e == 1:
                costs[name] = {R2: _row(18.0)}
            else:
                costs[name] = {R2: _row(0.0), R4: _row(0.0)}

    pin = write(tmp_path, "mixed.json", codec.encoded(dict(per_unit=costs, routing_mass=mass)))
    assemble_exl3_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    expected = _independent_prior_oracle(
        [1.0, 9.0, 0.0],
        [[2.0, 1.0], [18.0, 0.0], [0.0, 0.0]],
        avail=[[True, True], [True, False], [True, True]],
        beta=0.15,
    )
    assert expected[0][1] == pytest.approx(1.35, rel=1e-12)
    assert expected[2][1] == pytest.approx(0.50, rel=1e-12)
    for proj in ("gate", "up", "down"):
        assert by_unit[f"{STACK}.0.{proj}"][R4] == pytest.approx(1.35, rel=1e-12)
        assert by_unit[f"{STACK}.2.{proj}"][R4] == pytest.approx(0.50, rel=1e-12)
        assert by_unit[f"{STACK}.0.{proj}"][R2] == pytest.approx(expected[0][0], rel=1e-12)
        assert by_unit[f"{STACK}.1.{proj}"][R2] == pytest.approx(expected[1][0], rel=1e-12)
        assert by_unit[f"{STACK}.2.{proj}"][R2] == pytest.approx(expected[2][0], rel=1e-12)


def test_unvisited_expert_does_not_collapse_to_minimum_rate_under_binding_cap(tmp_path):
    """Under a binding cap that forces one expert down to R2, the genuinely insensitive active expert drops first."""
    units = _moe_units(4)
    costs, visits = {}, {}
    for e in range(4):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            if e == 0:
                costs[name] = {R2: _row(0.55), R3: _row(0.50)}
                visits[name] = 10
            elif e in (1, 2):
                costs[name] = {R2: _row(10.0), R3: _row(4.0)}
                visits[name] = 10
            else:
                costs[name] = {R2: _row(0.0), R3: _row(0.0)}
                visits[name] = 0

    pin = write(tmp_path, "sens.json", codec.encoded(dict(per_unit=costs, sequences_with_gradient=visits)))
    assemble_exl3_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())

    all_r3 = solve_exl3_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0]
    assert set(dict(all_r3.assignment).values()) == {R3}

    first_block = {next(iter(o["assignment"].values())): o["resident_bytes"][0] for o in schedule["blocks"][0]}
    block_r2, block_r3 = first_block[R2], first_block[R3]
    cap_bytes = all_r3.totals.resident_by_rank[0] - 3 * (block_r3 - block_r2)
    chosen = dict(solve_exl3_schedule(schedule, WorkloadCaps(None, (cap_bytes,), None, None)).points[0].assignment)

    for proj in ("gate", "up", "down"):
        assert chosen[f"{STACK}.3.{proj}"] == R3
        assert chosen[f"{STACK}.0.{proj}"] == R2


def test_unpriored_zero_prices_and_forged_provenance_fail_closed(tmp_path):
    """All-zero routed MoE prices without valid prior provenance and forged/drifted pre-priored rows fail closed."""
    units = _moe_units(2)
    costs = {name: {R2: _row(0.0), R3: _row(0.0)} for name in units}
    pin = write(tmp_path, "unpriored.json", codec.encoded(dict(per_unit=costs)))
    with pytest.raises(ValueError, match="unpriored zero B2"):
        assemble_exl3_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path / "out1")

    (tmp_path / "all_zero_visits").mkdir()
    pin_all_zero = write(tmp_path / "all_zero_visits", "sens.json", codec.encoded(dict(
        per_unit=costs, sequences_with_gradient={name: 0 for name in units},
    )))
    with pytest.raises(ValueError, match="all routed MoE experts have zero visits"):
        assemble_exl3_prices(dict(units=units, sensitivity=[pin_all_zero], **POLICY),
                             tmp_path / "all_zero_visits", tmp_path / "out2")

    (tmp_path / "single").mkdir()
    single_units = _moe_units(1)
    single_costs = {name: {R2: _row(0.0), R3: _row(0.0)} for name in single_units}
    pin_single = write(tmp_path / "single", "sens.json", codec.encoded(dict(
        per_unit=single_costs, sequences_with_gradient={name: 0 for name in single_units},
    )))
    with pytest.raises(ValueError, match="single-expert cohort"):
        assemble_exl3_prices(dict(units=single_units, sensitivity=[pin_single], **POLICY),
                             tmp_path / "single", tmp_path / "out3")

    (tmp_path / "zero_active_b2").mkdir()
    visits_mixed = {name: (0 if ".1." in name else 5) for name in units}
    pin_zero_active = write(tmp_path / "zero_active_b2", "sens.json", codec.encoded(dict(
        per_unit=costs, sequences_with_gradient=visits_mixed,
    )))
    with pytest.raises(ValueError, match="cannot derive nonzero zero-visit prior"):
        assemble_exl3_prices(dict(units=units, sensitivity=[pin_zero_active], **POLICY),
                             tmp_path / "zero_active_b2", tmp_path / "out4")

    (tmp_path / "contradict").mkdir()
    pos_costs = {
        name: {R2: _row(0.0 if ".1." in name else 4.0), R3: _row(0.0 if ".1." in name else 2.0)}
        for name in units
    }
    pin_bad_mass = write(tmp_path / "contradict", "sens.json", codec.encoded(dict(
        per_unit=pos_costs,
        sequences_with_gradient=visits_mixed,
        routing_mass={name: 1.0 for name in units},
    )))
    with pytest.raises(ValueError, match="inconsistent sequences_with_gradient"):
        assemble_exl3_prices(dict(units=units, sensitivity=[pin_bad_mass], **POLICY),
                             tmp_path / "contradict", tmp_path / "out5")

    # Closed provenance checks: bogus prior_source, mismatched prior_beta, and visit_count=1 + routing_mass=0 + b2=0.
    valid_zero_prior = dict(visit_count=0, routing_mass=0.0, prior_beta=0.15,
                            prior_source="layer_median_sensitivity", zero_visit=True, raw_b2=0.0)
    # 2 experts, mass=[5, 0] -> pf=[1, 0], plan=[0.925, 0.075]; raw=[4.0, 2.0] -> planned_1=[0.30, 0.15], planned_0=[3.70, 1.85].
    for tag, bad_prior, bad_b2, extra_doc, pattern in (
        ("bad_source", valid_zero_prior | dict(prior_source="manual"), (0.30, 0.15),
         dict(sequences_with_gradient=visits_mixed), "prior_source must be"),
        ("bad_beta", valid_zero_prior | dict(prior_beta=0.25), (0.30, 0.15),
         dict(sequences_with_gradient=visits_mixed), "prior_beta .* differs from spec"),
        ("fake_active_zero_mass",
         dict(visit_count=1, routing_mass=0.0, prior_beta=0.15,
              prior_source="layer_median_sensitivity", zero_visit=False, raw_b2=0.0),
         (0.0, 0.0),
         dict(routing_mass={name: (0.0 if ".1." in name else 1.0) for name in units}),
         "routing_mass must be positive when zero_visit is False"),
        ("zero_b2_priored", valid_zero_prior, (0.0, 0.0),
         dict(sequences_with_gradient=visits_mixed), "priored zero-visit expert cannot keep b2 == 0"),
        ("drifted_b2", valid_zero_prior, (1.50, 0.75),
         dict(sequences_with_gradient=visits_mixed), "disagrees with single-pass zero-visit prior"),
    ):
        sub = tmp_path / tag
        sub.mkdir()
        bad_costs = {
            name: {
                R2: _row(bad_b2[0], zero_visit_prior=bad_prior) if ".1." in name else _row(4.0),
                R3: _row(bad_b2[1], zero_visit_prior=bad_prior) if ".1." in name else _row(2.0),
            }
            for name in units
        }
        pin_bad = write(sub, "sens.json", codec.encoded(dict(per_unit=bad_costs, **extra_doc)))
        with pytest.raises(ValueError, match=pattern):
            assemble_exl3_prices(dict(units=units, sensitivity=[pin_bad], **POLICY), sub, sub / "out")


def test_prepriored_siblings_are_verified_single_pass_without_double_application(tmp_path):
    """Pre-priored rows mixed with unpriored siblings in the same cohort never get the prior applied twice."""
    units = _moe_units(3)
    # 3 experts, masses [1, 1, 0]: expert 0 already pre-priored, expert 1 raw active, expert 2 raw zero-visit.
    expected = _independent_prior_oracle(
        [1.0, 1.0, 0.0],
        [[4.0, 2.0], [8.0, 4.0], [0.0, 0.0]],
        beta=0.15,
    )
    costs, mass = {}, {}
    for e, m in enumerate((1.0, 1.0, 0.0)):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            mass[name] = m
            if e == 0:
                costs[name] = {
                    R2: _row(expected[0][0], zero_visit_prior=dict(
                        visit_count=1, routing_mass=1.0, prior_beta=0.15,
                        prior_source="layer_median_sensitivity", zero_visit=False, raw_b2=4.0)),
                    R3: _row(expected[0][1], zero_visit_prior=dict(
                        visit_count=1, routing_mass=1.0, prior_beta=0.15,
                        prior_source="layer_median_sensitivity", zero_visit=False, raw_b2=2.0)),
                }
            elif e == 1:
                costs[name] = {R2: _row(8.0), R3: _row(4.0)}
            else:
                costs[name] = {R2: _row(0.0), R3: _row(0.0)}

    pin = write(tmp_path, "mixed_pre.json", codec.encoded(dict(per_unit=costs, routing_mass=mass)))
    assemble_exl3_prices(dict(units=units, sensitivity=[pin], **POLICY), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    by_unit = {
        next(iter(menu[0]["assignment"])): {next(iter(o["assignment"].values())): float(Fraction(o["loss"])) for o in menu}
        for menu in schedule["blocks"]
    }
    for e in range(3):
        for proj in ("gate", "up", "down"):
            name = f"{STACK}.{e}.{proj}"
            assert by_unit[name][R2] == pytest.approx(expected[e][0], rel=1e-12)
            assert by_unit[name][R3] == pytest.approx(expected[e][1], rel=1e-12)
