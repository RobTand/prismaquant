"""v91 zero-wire uplifts (#6457): tiered routed DP, BF16_K1 R640/R896, LDLQ sigma, routed Hessian eps, unpacked 4K.

One CPU, under 512 MiB. Expected values are hand-derived in each test, not recomputed by the module under test.
"""
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import math
import zlib

import numpy as np
import pytest
import torch
from safetensors.torch import save, save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import DEFAULT_MOE_HESSIAN_EPS, campaign_json, read_pin, routed_hessian_policy, write
from prismaquant.pact_routed_tiered_dp import (
    TieredDPConfig, default_target_rungs, solve_tiered_frontier, solve_tiered_per_expert_dp)
from tests.pact_campaign_checkout import put  # noqa: F401
from tests.pact_mixed_fixtures import backing, routed_case, routed_catalog_and_times, seal
from tests.pact_timing_fixtures import pin_measured_tuples
from tests.pact_v2_fixtures import BF, D

TIERS = (512, 640, 768)


# Deliverable 1: tiered per-expert DP.

def test_dp_is_the_exact_brute_force_optimum_and_conserves_bits():
    rng = np.random.default_rng(6457)
    mass = rng.integers(1, 50, 5)
    b2 = np.sort(rng.random((5, 3)) * 10, axis=1)[:, ::-1]
    # beta = 0 and "full" make each planned loss the raw B2 at that rung: pf * (b2 / pf).
    config = TieredDPConfig(prior_beta=0.0)
    for target in default_target_rungs(TIERS, 5):
        result = solve_tiered_per_expert_dp(mass, b2, target, config)
        feasible = [ks for ks in product(range(3), repeat=5) if sum(TIERS[k] for k in ks) == 5 * target]
        best = min(sum(b2[e, k] for e, k in enumerate(ks)) for ks in feasible)
        chosen = sum(b2[e, TIERS.index(q)] for e, q in enumerate(result.expert_rungs))
        assert chosen == pytest.approx(best, rel=1e-12) and result.expected_loss == pytest.approx(best, rel=1e-12)
        assert sum(result.expert_rungs) == 5 * target and result.effective_avg_q256 == target


def test_256_experts_conserve_every_default_target():
    rng = np.random.default_rng(1)
    mass = rng.integers(0, 1000, 256)
    mass[:7] = 0
    b2 = np.sort(rng.random((256, 3)), axis=1)[:, ::-1]
    targets = default_target_rungs(TIERS, 256)
    assert targets == (544, 576, 608, 640, 672, 704, 736)
    results = solve_tiered_frontier(mass, b2, config=TieredDPConfig())
    assert tuple(r.target_q256 for r in results) == targets
    for r in results:
        assert sum(r.expert_rungs) == 256 * r.target_q256 and r.effective_avg_q256 == Fraction(r.target_q256)
        assert set(r.expert_rungs) <= set(TIERS) and sum(r.tier_counts.values()) == 256
        assert list(r.tier_counts) == sorted(r.tier_counts) and all(n > 0 for n in r.tier_counts.values())
    assert [r.expected_loss for r in results] == sorted((r.expected_loss for r in results), reverse=True)


def test_routing_only_ignores_per_expert_sensitivity():
    mass = [1, 2, 3, 4]
    b2 = [[8, 1, 0], [2, 1.9, 1.8], [2, 1.9, 1.8], [2, 1.9, 1.8]]
    full = solve_tiered_per_expert_dp(mass, b2, 576)
    routing = solve_tiered_per_expert_dp(mass, b2, 576, TieredDPConfig(tier_mode="routing_only"))
    # Full spends both slots on expert 0's 7-unit drop; routing-only spends them on the hottest expert.
    assert full.expert_rungs == (768, 512, 512, 512)
    assert routing.expert_rungs == (512, 512, 512, 768)
    # Rotating which expert owns which conditional sensitivity keeps the layer medians.
    pf = np.array(mass) / sum(mass)
    rotated = [list(pf[e] * np.array(b2[(e + 1) % 4]) / pf[(e + 1) % 4]) for e in range(4)]
    assert solve_tiered_per_expert_dp(mass, rotated, 576, TieredDPConfig(tier_mode="routing_only")).expert_rungs == routing.expert_rungs
    assert solve_tiered_per_expert_dp(mass, rotated, 576).expert_rungs != full.expert_rungs


def test_routing_only_cold_guard_reads_only_the_layer_median():
    # Both B2 tables have medians B2 / pf = (5, 1) (in units of their largest B2) and assign (512, 768).
    # The cold expert's ratio is median(512) / interpolated median(640) = 5 / 3 for both, under the 1.7 cap.
    config = TieredDPConfig((512, 768), tier_mode="routing_only", max_cold_p95_mult=1.7)
    for b2 in ([[2, 0.25], [1.5, 0.75]], [[0.5, 0.25], [6, 0.75]]):
        result = solve_tiered_per_expert_dp([1, 3], b2, 640, config)
        assert result.expert_rungs == (512, 768) and result.cold_p95_mult == pytest.approx(5 / 3)
        assert result.passed_cold_guardrail is True


def test_large_finite_b2_keeps_the_true_optimum_or_refuses():
    # Equal mass and beta 0.15 make the objective B2 itself: (512, 768) costs 1e308 and (768, 512) 1.6e308.
    result = solve_tiered_per_expert_dp([1, 1], [[1e308, 8e307], [8e307, 0]], 640, TieredDPConfig((512, 768)))
    assert result.expert_rungs == (512, 768) and result.expected_loss == pytest.approx(1e308)
    with pytest.raises(ValueError, match="overflows"):
        solve_tiered_per_expert_dp([1, 1], [[1e308, 0], [1e308, 0]], 512, TieredDPConfig((512, 768)))
    for mass, b2 in (([True, 1], [[1, 0], [1, 0]]), ([1, 1], [[True, 1.0], [1.0, 1.0]]),
                     (np.array([1, 1]), np.array([[True, False], [True, True]]))):
        with pytest.raises(ValueError, match="booleans"):
            solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig((512, 768)))


def test_zero_median_prior_and_cold_half_tie_break():
    # The active expert's B2 is all zero, so the unrouted expert's prior is zero at every rung, whatever its own B2.
    result = solve_tiered_per_expert_dp([1, 0], [[0, 0], [5, 5]], 640, TieredDPConfig((512, 768)))
    assert (result.expert_rungs, result.expected_loss, result.cold_p95_mult) == ((768, 512), 0.0, 1.0)
    # Four equal masses: the cold half is experts 0 and 1 by index, not every expert tied at the cut.
    # They take R768: s = (4, 0.4), reference 2.2, ratio 0.4 / 2.2. Experts 2 and 3 (ratio 1.6) are not cold.
    tied = solve_tiered_per_expert_dp([1, 1, 1, 1], [[10, 1], [10, 1], [4, 1], [4, 1]], 640,
                                      TieredDPConfig((512, 768), prior_beta=0.0, max_cold_p95_mult=1.0))
    assert tied.expert_rungs == (768, 768, 512, 512) and tied.cold_p95_mult == pytest.approx(2 / 11)
    assert tied.passed_cold_guardrail and tied.expected_loss == pytest.approx(10)


def test_unrouted_expert_keeps_the_layer_median_sensitivity():
    # pf = (1/2, 1/2, 0); s = (2, 6, median 4); p_plan = 0.7 pf + 0.1. At R512: 0.45*2 + 0.45*6 + 0.1*4 = 4.0.
    config = TieredDPConfig(prior_beta=0.3)
    for cold in (100.0, 0.0):
        result = solve_tiered_per_expert_dp([1, 1, 0], [[1, 0, 0], [3, 0, 0], [cold, 0, 0]], 512, config)
        assert result.expected_loss == pytest.approx(4.0)


def test_cold_tail_guardrail_and_config_refusals():
    # Hot experts take R768, the cold half drops to R512: their error is s(512)/s(640) = 4/2 = 2.
    mass, b2 = [100, 100, 1, 1], [[4 * p, 2 * p, p] for p in (0.495, 0.495, 0.005, 0.005)]
    result = solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig(max_cold_p95_mult=2.5))
    assert result.expert_rungs == (768, 768, 512, 512) and result.cold_p95_mult == pytest.approx(2.0)
    assert result.passed_cold_guardrail
    assert not solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig(max_cold_p95_mult=1.5)).passed_cold_guardrail
    with pytest.raises(ValueError, match="min_rung_q256"):
        TieredDPConfig((384, 640, 896))
    assert TieredDPConfig((384, 640, 896), min_rung_q256=384).tier_rungs == (384, 640, 896)
    for bad in (dict(tier_rungs=(512,)), dict(tier_rungs=(640, 512)), dict(tier_rungs=(512, True)),
                dict(tier_rungs=[512, 640]), dict(tier_mode="hot"), dict(prior_beta=True), dict(prior_beta=1.5),
                dict(prior_beta=math.nan), dict(min_rung_q256=True), dict(max_cold_p95_mult=0.5),
                dict(max_cold_p95_mult=math.inf), dict(eps_mass=-1.0)):
        with pytest.raises(ValueError):
            TieredDPConfig(**bad)


def test_uneven_tiers_skip_unreachable_targets():
    # Slot costs (0, 2, 3) over two experts reach every total but 1, so R576 passes the modulus and is infeasible.
    assert default_target_rungs((512, 768, 896), 2) == (640, 704, 768, 832)
    with pytest.raises(ValueError, match="not reachable"):
        solve_tiered_per_expert_dp([1, 1], [[1, 0, 0], [1, 0, 0]], 576, TieredDPConfig((512, 768, 896)))
    with pytest.raises(ValueError, match="exact slot total"):
        solve_tiered_per_expert_dp([1, 1], [[1, 0, 0], [1, 0, 0]], 600, TieredDPConfig((512, 768, 896)))
    for targets in ((704, 640), (), (True,)):
        with pytest.raises(ValueError, match="target_rungs"):
            solve_tiered_frontier([1, 1], [[1, 0, 0], [1, 0, 0]], targets, TieredDPConfig((512, 768, 896)))
    for mass, b2 in (([1], [[1, 0, 0]]), ([0, 0], [[1, 0, 0]] * 2), ([1, -1], [[1, 0, 0]] * 2),
                     ([1, 1], [[1, 0]] * 2), ([1, 1], [[1, math.nan, 0]] * 2), ([True, True], [[1, 0, 0]] * 2)):
        with pytest.raises(ValueError):
            solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig((512, 768, 896)))


def _tiered(**fields):
    from prismaquant.pact_v2_mixed_domain import mixed_spec_from_json
    return mixed_spec_from_json(dict(kind="routed_mixed", granularity="tiered_dp", **fields))


def test_tiered_spec_json_is_fail_closed():
    from prismaquant.pact_v2_mixed_domain import RoutedMixedSpec, mixed_spec_from_json

    spec = _tiered(tier_rungs=[768, 1024], target_rungs=[896], tier_mode="routing_only")
    assert (spec.tier_rungs, spec.target_rungs, spec.tier_config().tier_mode) == ((768, 1024), (896,), "routing_only")
    assert _tiered().tier_config() == TieredDPConfig()
    for bad in (dict(tier_rungs=[384, 640]), dict(tier_rungs=[512, True]), dict(tier_rungs="512"),
                dict(target_rungs=[640.0]), dict(prior_beta=2)):
        with pytest.raises(ValueError):
            _tiered(**bad)
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        mixed_spec_from_json(dict(kind="routed_mixed", granularity="per_expert", tier_mode="full"))
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        RoutedMixedSpec("expert_strata", tier_rungs=(512, 640))
    assert RoutedMixedSpec("per_expert") == mixed_spec_from_json(dict(kind="routed_mixed", granularity="per_expert"))


def test_tiered_spec_prices_binds_and_frames(tmp_path):
    from prismaquant.pact_v2_mixed_domain import compose_routed_moe_mixed_options, compose_spec_menus

    # Two BF16 experts, routed 1:2. B2 at R768 is 1+2+3 = 6 and 4+5+6 = 15; R1024 is free. The one R896 target
    # moves one expert up; the hotter, more sensitive expert 1 wins.
    receipt, _, (use,), losses, blobs, resident = routed_case(tmp_path, BF, 2, True)
    module, members = use.module, use.members
    op = receipt.scope.operators[use.operator]
    low, high = op.candidate(768), op.candidate(1024)
    wire, times = routed_catalog_and_times(receipt, [use], blobs)
    spec = _tiered(tier_rungs=[768, 1024])
    menu, = compose_spec_menus(spec, receipt, module, members, "input", losses, wire, blobs, times)
    option, = menu.options
    assert option.assignment == dict.fromkeys(members[:3], low) | dict.fromkeys(members[3:], high)
    assert Fraction(option.loss) == 6 and option.time_source == "routed_class_additive_v1"
    assert option.resident_bytes == (resident([(768, 768), (1024, 1024)]),)
    assert menu.admitted_formats == dict.fromkeys(members, frozenset((low, high)))
    compose = partial(compose_routed_moe_mixed_options, receipt, [use], losses, blobs, granularity="tiered_dp",
                      wire_bytes=wire, isolated_phase_ms=times)
    # The cold expert keeps R768 where its interpolated R896 reference is half as sensitive: 18 / 9 = 2.
    assert compose(tier_config=TieredDPConfig((768, 1024), max_cold_p95_mult=2.0)).options == (option,)
    assert compose(tier_config=TieredDPConfig((768, 1024), max_cold_p95_mult=1.5)).options == ()
    assert compose(tier_config=TieredDPConfig((768, 1024), tier_mode="routing_only")).options == (option,)
    with pytest.raises(ValueError, match="covers every tier rung"):
        compose(tier_config=TieredDPConfig((768, 1280)))
    with pytest.raises(ValueError, match="target_rungs"):
        compose(tier_config=TieredDPConfig((768, 1024)), target_rungs=())
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        compose_routed_moe_mixed_options(receipt, [use], losses, blobs, granularity="per_expert", wire_bytes=wire,
                                         isolated_phase_ms=times, tier_config=TieredDPConfig((768, 1024)))

    _bind_and_frame(tmp_path, receipt, losses, blobs, wire, times, spec, module, members, {768: low, 1024: high}, option)


def _bind_and_frame(tmp_path, receipt, losses, blobs, wire, times, spec, module, members, fmts, option):
    """Bind the priced tiered option through the physical schedule and frame its wires."""
    from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells
    from prismaquant.pact_v2_block import BlockOption
    from prismaquant.pact_v2_schedule_builder import BlockTopology, ModelTopology, build_physical_schedule

    block = BlockTopology(0, module, module, members, "input", module,
                          candidate_formats=tuple((str(q), fmt) for q, fmt in fmts.items()))
    roles, catalog, costs = [], {}, {}
    for m in members:
        _, expert, projection = m.rsplit(".", 2)
        roles.append(dict(role=projection, expert=int(expert), group="w2" if projection == "down_proj" else "w13",
                          tensor=m + ".weight", rows=256, cols=256))
        for fmt in fmts.values():
            blob = bytes(blobs[m, fmt])
            sha = bytes_sha256hex(blob)
            catalog.setdefault(fmt, {})[m] = dict(blob_bytes=len(blob), blob_sha256=sha, source_wire_sha256=sha,
                                                  rel_path=write(tmp_path, f"{m}-{fmt}.wire", blob)["path"])
            costs.setdefault(m, {})[fmt] = dict(wire_sha256=sha, shape=[256, 256])
    parts = {}
    anchors, cells, headers = wire_cells(module, dict(roles=roles, source_layout="unpacked_per_expert"), block, [spec],
                                         catalog, costs, wire, parts, directory=tmp_path)
    priced = build_physical_schedule(ModelTopology((anchors,), ()), receipt, losses, wire, times,
                                     mixed_specs={0: spec}, role_blob_bytes=parts, byte_scope="frames")
    bound = next(BlockOption.from_json(o) for o in priced.schedule["blocks"][0]
                 if o["time_source"] == "routed_class_additive_v1")
    assert bound.assignment == option.assignment and bound.wire_bytes == option.wire_bytes
    frame, local = modeled_frame(bound, members, cells, headers, module, 1)
    assert local == [bound.wire_bytes] and sum(frame["projections"].values()) == bound.wire_bytes


def test_tiered_menu_admits_a_measured_tuple_only_through_the_dp(tmp_path):
    from prismaquant.pact_v2_mixed_domain import compose_routed_moe_mixed_options

    receipt, ref, (use,), losses, blobs, resident = routed_case(tmp_path, BF, 2, True)
    module, members = use.module, use.members
    op = receipt.scope.operators[use.operator]
    low, high = op.candidate(768), op.candidate(1024)
    wire, times = routed_catalog_and_times(receipt, [use], blobs)
    raw = ref.read_json()
    raw.pop("schema")
    raw["checkpoint_rows"] = []
    # The DP's own tuple (its cold ratio is 2) and a tuple whose expert 0 splits gate/up R768 from down R1024.
    # Each capture runs on the two-class lane, at the time its model predicts.
    model, = receipt.timing_models[D, use.operator, "routed_class_additive_v1"]
    captures = {"mixeddp/" + module: (768, 768, 768, 1024, 1024, 1024),
                "mixedsplit/" + module: (768, 768, 1024, 1024, 1024, 1024)}
    for key, rungs in captures.items():
        pairs = [(rungs[0], rungs[2]), (rungs[3], rungs[5])]
        raw["scope"]["operators"][key] = dict(raw["scope"]["operators"][use.operator], reference_rungs=list(rungs),
                                              launches={D: list(model.lane)})
        raw["resident_inventory"].append(backing(key, module, "stack", resident(pairs)))
        times[D, key] = model.ticks_for(pairs, lane=model.lane)
    pin_measured_tuples(tmp_path, raw, [(D, [key], times[D, key]) for key in captures])
    receipt, _ = seal(tmp_path, raw)
    compose = partial(compose_routed_moe_mixed_options, receipt, [use], losses, blobs, wire_bytes=wire,
                      isolated_phase_ms=times)
    split = dict(zip(members, (low, low, high, high, high, high)))
    assert split in [o.assignment for o in compose(granularity="per_expert").options]
    menu = compose(granularity="tiered_dp", tier_config=TieredDPConfig((768, 1024)))
    option, = menu.options
    assert option.assignment == dict.fromkeys(members[:3], low) | dict.fromkeys(members[3:], high)
    assert option.time_source == "measured_whole_tuple" and option.phase_ms == {D: str(times[D, "mixeddp/" + module])}
    assert menu.admitted_formats == dict.fromkeys(members, frozenset((low, high)))
    # The cap drops the DP's only target, and the measured tuple with it.
    capped = TieredDPConfig((768, 1024), max_cold_p95_mult=1.5)
    assert compose(granularity="tiered_dp", tier_config=capped, max_extensions=1).options == ()
    # The target is charged before it is solved, also when the cold guard then drops it.
    with pytest.raises(ValueError, match="search_limit"):
        compose(granularity="tiered_dp", tier_config=capped, max_extensions=0)


def _three_tier_case(root):
    """Three BF16 experts routed 1:2:3 over R512/R768/R1024; the routed lane admits two and three classes."""
    from tessera.fused_frame import pack_fused
    from tessera.serving.dispatch_spec import routed_class_launch_pair
    from prismaquant.pact_v2_block import OperatorUse
    from tests.pact_mixed_fixtures import controls, routed_size, setup_scope, trial
    from tests.pact_timing_fixtures import held_out_capture, pin_timing_capture, routed_control_capture

    module = "model.layers.0.mlp.experts"
    roles = tuple(f"{module}.{e}.{p}" for e in range(3) for p in ("gate_proj", "up_proj", "down_proj"))
    qs, hist, lane = (512, 768, 1024), (1, 2, 3), routed_class_launch_pair("value")
    raw = setup_scope(root, module, roles, qs, lane=routed_class_launch_pair("value", uniform=True), experts=3)
    w13, w2, overhead = {512: -2, 768: 0, 1024: 3}, {512: 1, 768: 0, 1024: -2}, {2: 5, 3: 7}

    def ticks(pairs):  # the routed class-additive model's own prediction
        total = sum(n * (w13[g] + w2[d]) for n, (g, d) in zip(hist, pairs))
        return 100 + round(Fraction(total, sum(hist))) + overhead[len(set(pairs))]

    def flat(pairs):
        return [q for pair in pairs for q in pair]

    two, three = [(768, 768), (1024, 1024), (1024, 1024)], [(512, 512), (768, 768), (1024, 1024)]
    model = dict(kind="routed_class_additive_v1", operator=f"768/{module}", phase=D, lane=lane,
                 predicate="executed_lane_and_routed_classes_v1", reference_q256=768, reference_ticks=100,
                 covered_w13_rungs=qs, covered_w2_rungs=qs, class_count_bounds=(2, 3), routing_histogram=hist,
                 w13_deltas=controls(lane, w13.items()), w2_deltas=controls(lane, w2.items()),
                 class_overhead_ticks=controls(lane, overhead.items()),
                 held_out=[trial(lane, flat(three), ticks(three))], evidence="routed-3")
    model["held_out"][0]["aa_evidence"] = "routed-3"
    raw["fused_models"] = [model]
    capture = routed_control_capture(model["operator"], D, lane, 768, 100, [
        *(("w13", q, 100 + t) for q, t in w13.items()), *(("w2", q, 100 + t) for q, t in w2.items()),
        ("class_count", 2, ticks(two), dict(q=flat(two))), ("class_count", 3, ticks(three), dict(q=flat(three)))])
    pin_timing_capture(root, raw, "routed-3", dict(routed_controls=[capture], held_out=[held_out_capture(model)]))
    raw["resident_inventory"] = [backing(f"{q}/{module}", module, "stack", routed_size(BF, [(q, q)] * 3)) for q in qs]
    table = bytes(1 << 15)  # one shared BF16 L14 table, as routed_case serves it
    (root / "served-table").write_bytes(table)
    for q in qs:
        for i in range(len(roles)):
            raw["evidence"][f"served_table.0.{module}.{BF}.bf16_unquantized.{i}.{q}"] = dict(
                path="served-table", byte_count=len(table), sha256=bytes_sha256hex(table))
    receipt, _ = seal(root, raw)
    fmts = {q: receipt.scope.operators[f"{q}/{module}"].formats[0] for q in qs}
    # Per-role B2 halves per rung; expert e's losses are 2**e times expert 0's.
    losses = {r: {fmts[q]: 2 ** (i // 3) * (1024 - q) // 256 for q in qs} for i, r in enumerate(roles)}
    blobs = {(r, fmts[q]): q // 256 for r in roles for q in qs}
    wire = {(module, fmt): sum(len(pack_fused([(m.rsplit(".", 1)[-1], 256, bytes(blobs[m, fmt]))])) for m in roles)
            for fmt in fmts.values()}
    times = {(D, f"{q}/{module}"): 100 + w13[q] + w2[q] for q in qs}
    return receipt, OperatorUse(f"768/{module}", module, roles), losses, blobs, wire, times, fmts, ticks(three)


def test_three_class_tiered_spec_prices_binds_and_frames(tmp_path):
    from prismaquant.pact_v2_mixed_domain import compose_spec_menus
    from tests.pact_mixed_fixtures import routed_size

    receipt, use, losses, blobs, wire, times, fmts, ticks = _three_tier_case(tmp_path)
    module, members = use.module, use.members
    spec = _tiered(tier_rungs=[512, 768, 1024])
    menu, = compose_spec_menus(spec, receipt, module, members, "input", losses, wire, blobs, times)
    option, = menu.options
    # The one default target R768 over three experts: cold expert 0 takes R512 and hot expert 2 R1024.
    # Group B2 (512, 768, 1024) is (6, 3, 0), (12, 6, 0) and (24, 12, 0); the planned objective picks
    # 6.9 + 6 + 0 over every other permutation and over the one-class tuple, which the lane does not admit.
    assert option.assignment == {m: fmts[q] for m, q in zip(members, [q for q in (512, 768, 1024) for _ in range(3)])}
    assert Fraction(option.loss) == 12 and option.time_source == "routed_class_additive_v1"
    assert option.resident_bytes == (routed_size(BF, [(512, 512), (768, 768), (1024, 1024)]),)
    assert menu.admitted_formats == dict.fromkeys(members, frozenset(fmts.values()))
    _bind_and_frame(tmp_path, receipt, losses, blobs, wire, times, spec, module, members, fmts, option)


# Deliverable 2: fractional BF16_K1 routed rungs.

def test_bf16_k1_routed_r640_r896_have_attested_served_wires():
    from prismaquant.activation_operators import resolve_activation_contract
    from prismaquant.pact_continuous_surface import continuous_domain, sparse_pact_anchors
    from prismaquant.tessera_formats import tessera_served_route_refusal, tessera_served_wire_recipe

    family = "TESSERA_BF16_K1"
    domain = continuous_domain(family, "routed_moe", resolve_activation_contract(family))
    assert {640, 896} <= set(domain.rates) and {640, 896} <= set(sparse_pact_anchors(domain))
    for q in (640, 896):
        assert tessera_served_route_refusal(family, q, structure="routed_moe") is None
        assert tessera_served_wire_recipe(family, q, structure="routed_moe") is not None
    dense = continuous_domain("TESSERA_E4M3_K1", "dense", resolve_activation_contract("TESSERA_E4M3_K1"))
    assert 896 in sparse_pact_anchors(dense)


# Deliverable 3: topology-aware LDLQ sigma.

def test_wire_damping_policy_is_planned_and_echoed_only():
    from prismaquant.pact_campaign_plan import RECOMMENDED_LDLQ_SIGMA, wire_damping_policy

    assert RECOMMENDED_LDLQ_SIGMA == {"dense": 0.05, "routed_moe": 1.0}
    assert wire_damping_policy({}) == {} and wire_damping_policy({}, {}) == {}
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        wire_damping_policy({}, dict(ldlq_sigma="role_aware"))
    planned = dict(ldlq_sigma="role_aware")
    assert wire_damping_policy(planned, dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1})) == {"dense": 0.05, "routed_moe": 1.0}
    assert wire_damping_policy(dict(ldlq_sigma={"dense": 1}), dict(ldlq_sigma={"dense": 1.0})) == {"dense": 1.0}
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        wire_damping_policy(planned, dict(ldlq_sigma={"dense": 0.05}))
    for bad in ({}, {"dense": True}, {"dense": 0}, {"dense": -1.0}, {"dense": math.nan}, {"dense": math.inf},
                {"attention": 1.0}, "default", [0.05], None):
        with pytest.raises(ValueError, match="ldlq_sigma"):
            wire_damping_policy(dict(ldlq_sigma=bad))


DENSE = dict(source_keys={"model.layers.0.o_proj": "model.layers.0.o_proj.weight"}, expert_units={}, stacks={})
MOE = DENSE | dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")})


def test_export_uses_only_the_wired_body_and_mtp_topologies():
    from prismaquant.pact_campaign_plan import export_ldlq_sigma

    assert export_ldlq_sigma(DENSE) is None and export_ldlq_sigma(MOE) is None
    assert export_ldlq_sigma(DENSE | dict(ldlq_sigma="role_aware")) == (0.05, None)
    assert export_ldlq_sigma(MOE | dict(ldlq_sigma={"dense": 0.5, "routed_moe": 0.5})) == (0.5, None)
    assert export_ldlq_sigma(MOE | dict(ldlq_sigma={"dense": 1.0})) == (1.0, None)
    routed_only = MOE | dict(source_keys={}, ldlq_sigma="role_aware")
    assert export_ldlq_sigma(routed_only) == (1.0, None)
    assert export_ldlq_sigma(MOE | dict(ldlq_sigma={"routed_moe": 0.25})) == (1.0, 0.25)
    for plan in (MOE | dict(ldlq_sigma="role_aware"), MOE | dict(ldlq_sigma={"dense": 0.05}),
                 DENSE | dict(mtp_plan=dict(stacks={"mtp.moe": {}}), ldlq_sigma="role_aware"),
                 routed_only | dict(mtp_plan=dict(source_keys={"mtp.o_proj": "mtp.o_proj.weight"}))):
        assert export_ldlq_sigma(plan) == (0.05, 1.0)
    with pytest.raises(ValueError, match="ldlq_sigma requires"):
        export_ldlq_sigma(dict(source_keys={}, stacks={}, ldlq_sigma="role_aware"))


def test_supplied_export_records_the_planned_sigma():
    from prismaquant.pact_campaign_plan import require_export_damping

    def served(sigma):
        return dict(activation_aware=dict(ldlq_sigma=sigma))

    dense = DENSE | dict(ldlq_sigma={"dense": 0.05})
    require_export_damping(dense, served(0.05))
    require_export_damping(dense, served(0.05), dict(ldlq_sigma={"dense": 0.05}))
    require_export_damping(MOE | dict(source_keys={}, ldlq_sigma="role_aware"), served(1))
    for manifest in (served(1.0), served(True), served(None), served(math.nan), dict(activation_aware=None), {}):
        with pytest.raises(ValueError, match="export ldlq_sigma"):
            require_export_damping(dense, manifest)
    mixed = MOE | dict(ldlq_sigma="role_aware")
    pair = dict(activation_aware=dict(ldlq_sigma=0.05, routed_ldlq_sigma=1))
    require_export_damping(mixed, pair)
    for value in (None, 0.05, -1, True, math.inf, math.nan, "1"):
        with pytest.raises(ValueError, match="routed_ldlq_sigma"):
            require_export_damping(mixed, dict(activation_aware=dict(ldlq_sigma=0.05, routed_ldlq_sigma=value)))
    with pytest.raises(ValueError, match="routed_ldlq_sigma"):
        require_export_damping(mixed, served(0.05))
    with pytest.raises(ValueError, match="unexpected export routed_ldlq_sigma"):
        require_export_damping(dense, pair)
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        require_export_damping(dense, served(0.05), dict(ldlq_sigma={"dense": 1.0}))
    # A plan without the key admits a legacy checkpoint, a weights-only one and any recorded sigma, as before.
    for manifest in ({}, dict(activation_aware=None), served(1.0), served(0.05)):
        require_export_damping(MOE, manifest)
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        require_export_damping(MOE, served(1.0), dict(ldlq_sigma="role_aware"))


def _sigma_role(root, name, sigma=1.0, *, calibrated=True):
    blob = write(root, name, b"physical wire " + name.encode())
    settings = {} if sigma is None else dict(ldlq_sigma=sigma)
    return dict(file=name, rel_path=name, blob_sha256=blob["sha256"], source_wire_sha256=blob["sha256"],
                blob_bytes=blob["byte_count"], weight_wire_key=codec.sha256(name),
                identity=dict(calibration=dict(settings=settings) if calibrated else None))


def test_wire_damping_reads_each_calibrated_wire_identity(tmp_path):
    from prismaquant.pact_campaign_plan import require_wire_damping

    names = iter(range(1000))

    def check(plan, dense, expert=1.0, **options):
        n = next(names)
        catalog = {"f": {"model.layers.0.o_proj": _sigma_role(tmp_path, f"{n}-d", dense, **options),
                         "moe.0.w1": _sigma_role(tmp_path, f"{n}-e", expert)}}
        require_wire_damping(plan, catalog)

    check(MOE | dict(ldlq_sigma={"dense": 0.05}), 0.05)
    check(MOE | dict(ldlq_sigma="role_aware"), 0.05)
    check(MOE, 1.0)
    check(MOE, None)  # a wire that records no sigma used Tessera's default
    check(MOE, 1.0, calibrated=False)  # legacy unconfigured plans allow weights-only records
    # Only the verified embedding owner may omit calibration on a configured ldlq_sigma plan.
    emb_plan = MOE | dict(ldlq_sigma={"dense": 0.05}, embedding=dict(owner="model.embed_tokens"))
    require_wire_damping(emb_plan, {"f": {
        "model.layers.0.o_proj": _sigma_role(tmp_path, "emb-d", 0.05),
        "moe.0.w1": _sigma_role(tmp_path, "emb-e", 1.0),
        "model.embed_tokens": _sigma_role(tmp_path, "emb-w", 1.0, calibrated=False),
    }})
    with pytest.raises(ValueError, match="uncalibrated wire"):
        check(MOE | dict(ldlq_sigma={"dense": 0.05}), 1.0, calibrated=False)
    with pytest.raises(ValueError, match="uncalibrated wire"):
        require_wire_damping(emb_plan, {"f": {
            "model.layers.0.o_proj": _sigma_role(tmp_path, "uncal-d", 0.05),
            "moe.0.w1": _sigma_role(tmp_path, "uncal-e", 1.0, calibrated=False),
        }})
    for plan, dense, expert in ((MOE | dict(ldlq_sigma={"dense": 0.05}), 1.0, 1.0),
                                (MOE | dict(ldlq_sigma={"dense": 0.05}), None, 1.0),
                                (MOE | dict(ldlq_sigma="role_aware"), 0.05, 0.05),
                                (MOE, 0.05, 1.0)):
        with pytest.raises(ValueError, match="wire ldlq_sigma"):
            check(plan, dense, expert)


def test_stage1_and_join_wire_refuse_a_wire_at_another_sigma(tmp_path, put):
    """A real-looking dense wire at Tessera's 1.0 under a plan pin and an echo that both say dense 0.05."""
    from prismaquant.pact_campaign_jobs import wire_catalog_records
    from prismaquant.pact_campaign_wire import stage1_wire_catalog

    damping = {"dense": 0.05}
    blocks = [dict(module=n, members=[n], candidate_formats=[["f", "f"]]) for n in ("model.layers.0.o_proj", "moe.0.w1")]
    topo = put("topo", dict(blocks=blocks))
    plan = MOE | dict(fixed_members={}, topology_sha256=topo["sha256"], ldlq_sigma=damping)
    refs = dict(plan_inputs=put("plan", plan), topology=topo, source_files=put("files", {}), hessian_reference=put("fit", {}),
                route_capture=put("routes", {}), routing_traces=put("traces", {}))

    def shards(label, dense):
        out = {}
        for name, sigma in ((blocks[0]["module"], dense), (blocks[1]["module"], 1.0)):
            inputs = refs | dict(block=name, start=0, end=1, ldlq_sigma=damping)
            root = tmp_path / label / name
            out[f"{name}-0-1"] = write(tmp_path, f"{label}/{name}/wire-shard.json", codec.encoded(
                dict(inputs=inputs, catalog={"f": {name: _sigma_role(root, "w.wire", sigma)}})))
        return out

    good, bad = shards("good", 0.05), shards("bad", 1.0)
    dense_ref = blocks[0]["module"] + "-0-1"
    assert stage1_wire_catalog(dict(refs, block=blocks[0]["module"], start=0, end=1, ldlq_sigma=damping,
                                    wire_shard=good[dense_ref]), tmp_path, plan)[0] == (tmp_path / "good" / blocks[0]["module"]).resolve()
    with pytest.raises(ValueError, match="wire ldlq_sigma"):
        stage1_wire_catalog(dict(refs, block=blocks[0]["module"], start=0, end=1, ldlq_sigma=damping,
                                 wire_shard=bad[dense_ref]), tmp_path, plan)
    assert set(wire_catalog_records(refs | dict(shards=good), tmp_path)["catalog"]["f"]) == {b["module"] for b in blocks}
    with pytest.raises(ValueError, match="wire ldlq_sigma"):
        wire_catalog_records(refs | dict(shards=bad), tmp_path)


def test_plan_records_sigma_only_when_configured(tmp_path):
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    spec = dict(model=str(model), lane="tessera", tensor_parallel=1, candidate_formats={"dense": ["TESSERA_E4M3_K1_R1024"]})

    def build(options):
        plan, topology = campaign_plan_documents(spec | options, tmp_path)
        return codec.encoded(plan), codec.encoded(topology)

    original, topology = build({})
    assert not {"ldlq_sigma", "window_source", "window_source_kurtosis_threshold"} & campaign_json(original).keys()
    assert build(dict(window_source="gaussian")) == (original, topology)
    planned = codec.encoded(campaign_json(original) | dict(window_source="auto_student_t5"))
    assert build(dict(window_source="auto:gaussian,student_t:5", window_source_kurtosis_threshold=0.5)) == (planned, topology)
    damped = codec.encoded(campaign_json(original) | dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1.0}))
    assert build(dict(ldlq_sigma="role_aware")) == (damped, topology)
    assert campaign_json(build(dict(ldlq_sigma={"dense": 0.05}))[0])["ldlq_sigma"] == {"dense": 0.05}
    with pytest.raises(ValueError, match="ldlq_sigma"):
        build(dict(ldlq_sigma={"routed_moe": 0}))


def test_wire_opens_one_activation_per_topology_sigma(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire

    calls = []

    @contextmanager
    def activation(plan, spec, base, units, **options):
        calls.append((list(units), options))
        yield options.get("ldlq_sigma", "tessera-default")

    monkeypatch.setattr(wire, "_wire_activation", activation)
    plan = dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")},
                source_keys={"attn": "attn.weight"})
    members = {"attn": ["attn"], "moe": ["moe.0.w1"]}
    with wire._wire_activations(plan, {}, tmp_path, plan, members) as source:
        assert (source("attn"), source("moe")) == ("tessera-default",) * 2
    assert calls == [(["attn", "moe.0.w1"], {})]
    calls.clear()
    damped = plan | dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1.0})
    with wire._wire_activations(damped, dict(ldlq_sigma="role_aware"), tmp_path, damped, members, mtp=True) as source:
        assert (source("attn"), source("moe")) == (0.05, 1.0)
    assert calls == [(["attn"], dict(mtp=True, ldlq_sigma=0.05)), (["moe.0.w1"], dict(mtp=True, ldlq_sigma=1.0))]
    calls.clear()
    with wire._wire_activations(plan | dict(ldlq_sigma={"dense": 0.05}), {}, tmp_path, plan, members) as source:
        assert (source("attn"), source("moe")) == (0.05, "tessera-default")
    with pytest.raises(ValueError, match="ldlq_sigma differs"):
        with wire._wire_activations(damped, dict(ldlq_sigma={"dense": 0.05}), tmp_path, damped, members):
            pass


# Deliverable 4: routed MoE Hessian eps default.

def test_routed_hessian_policy_default_and_legacy():
    assert DEFAULT_MOE_HESSIAN_EPS == 0.10
    mode = "routing_weighted_gate_up"
    assert routed_hessian_policy({}) == {}
    default = dict(moe_hessian_mode=mode, moe_hessian_eps=0.10)
    for spec in (dict(moe_hessian_eps="default"), dict(moe_hessian_mode=mode),
                 dict(moe_hessian_mode=mode, moe_hessian_eps="default"), dict(moe_hessian_eps=0.1)):
        assert routed_hessian_policy(spec) == default
    assert routed_hessian_policy(dict(moe_hessian_eps=0.01)) == dict(moe_hessian_mode=mode, moe_hessian_eps=0.01)
    assert routed_hessian_policy(dict(moe_hessian_eps=0)) == dict(moe_hessian_mode=mode, moe_hessian_eps=0)
    for bad, reason in ((dict(moe_hessian_budget_bytes=1 << 30), "requires moe_hessian_eps"),
                        (dict(moe_hessian_mode="shared"), "moe_hessian_mode"),
                        (dict(moe_hessian_mode=None, moe_hessian_eps=0.1), "moe_hessian_mode"),
                        *((dict(moe_hessian_eps=v), "blend fraction") for v in (True, math.nan, math.inf, 1.5, -0.1, "0.1", None))):
        with pytest.raises(ValueError, match=reason):
            routed_hessian_policy(bad)


def test_stage1_and_join_compare_the_resolved_hessian_policy(tmp_path, put):
    from prismaquant.pact_campaign_jobs import draw_field, names_field
    from prismaquant.pact_campaign_wire import stage1_wire_catalog

    def consume(label, b2, wire, plan=dict(stacks={})):
        ref = put(label, dict(inputs=wire, catalog={}))
        return stage1_wire_catalog(dict(wire_shard=ref) | b2, tmp_path, plan)

    for i, (b2, producer) in enumerate((({}, {}), (dict(moe_hessian_eps="default"), dict(moe_hessian_eps=0.1)),
                                       (dict(moe_hessian_mode="routing_weighted_gate_up"), dict(moe_hessian_eps="default")),
                                       (dict(moe_hessian_eps=0.01), dict(moe_hessian_eps=0.01)))):
        assert consume(f"same-{i}", b2, producer) == (tmp_path, {})
    for i, (b2, producer) in enumerate(((dict(moe_hessian_eps=0.01), dict(moe_hessian_eps="default")),
                                        ({}, dict(moe_hessian_eps=0.1)))):
        with pytest.raises(ValueError, match="routed Hessian policy"):
            consume(f"differ-{i}", b2, producer)
    with pytest.raises(ValueError, match="moe_hessian_mode"):
        consume("mode", dict(moe_hessian_mode="shared"), {})
    damped = dict(stacks={}, expert_units={}, ldlq_sigma={"dense": 0.05, "routed_moe": 1.0})
    assert consume("sigma", {}, dict(ldlq_sigma="role_aware"), damped) == (tmp_path, {})
    with pytest.raises(ValueError, match="ldlq_sigma differs"):
        consume("sigma-differs", {}, dict(ldlq_sigma={"dense": 0.05}), damped)
    # A join compares the blend by its resolved value: a legacy draw keeps its null field.
    pin = dict(path="x", sha256="a" * 64)
    assert draw_field(dict(fit_ids=pin), "fit_ids") == "a" * 64 and draw_field({}, "moe_hessian_eps") is None
    assert draw_field(dict(moe_hessian_eps="default"), "moe_hessian_eps") == 0.1
    assert draw_field(dict(moe_hessian_mode="routing_weighted_gate_up"), "moe_hessian_eps") == 0.1
    assert names_field(dict(moe_hessian_mode="routing_weighted_gate_up"), "moe_hessian_eps")
    assert not names_field({}, "moe_hessian_eps")


# Deliverable 5: unpacked 4K calibration.

def _model_dir(tmp_path):
    root = tmp_path / "model"
    root.mkdir(exist_ok=True)
    (root / "config.json").write_bytes(b'{"architectures": ["Fake"]}')
    (root / "tokenizer.json").write_bytes(b'{"model": {}}')
    (root / "model.safetensors").write_bytes(b"weights")
    return root


class ShortPromptModel:
    """Three-token prompts that open with BOS (1); the prompt text picks the middle token."""
    bos_token_id = 1

    def __init__(self, directory):
        from prismaquant.tokenizer_identity import build_tokenizer_identity

        names = ["config.json", "model.safetensors"]
        files = {name: bytes_sha256hex((directory / name).read_bytes()) for name in names}
        self.model_id, self.checkpoint = directory.name, dict(files=files, sha256=codec.sha256(files))
        self.tokenizer_sha256 = build_tokenizer_identity(directory)["content_sha256"]

    def render(self, messages, tools, template_kwargs):
        return [1, zlib.crc32("".join(m["content"] for m in messages).encode()) % 100_000 + 3, 2]

    def decode(self, ids):
        return " ".join(map(str, ids))


class CycleSampler:
    """Seed % 4: 1 = too short, 2 = repeats BOS inside the window, 0 and 3 = 30 kept completion tokens."""
    serving = {"backend": "hf", "device": "cpu"}

    def __init__(self):
        self.calls = 0

    def complete(self, request, sampling, seed):
        self.calls += 1
        tokens = [(seed * 7 + k) % 300 + 3 for k in range(30)]
        return {1: tokens[:4], 2: tokens[:4] + [1] + tokens[5:]}.get(seed % 4, tokens)


def _unpacked(tmp_path, seq_len=16, target=64, **options):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    model, sampler = ShortPromptModel(_model_dir(tmp_path)), CycleSampler()
    config = TraceConfig(seq_len, target, Sampling(0.7, 0.95, 32, 5), packing="unpacked", **options)
    return model, sampler, generate_trace(model, sampler, "calibration", config, backend="hf")


def test_unpacked_rows_hold_one_sequence_and_one_bos(tmp_path):
    from prismaquant.on_policy_traces import load_trace, write_trace

    model, sampler, trace = _unpacked(tmp_path)
    # Seeds 5..12: 5, 9 are short and 6, 10 repeat BOS, so 7, 8, 11 and 12 fill the four rows.
    assert sampler.calls == 8
    m = trace.manifest
    assert (m["packing"], m["max_sequences_per_row"], m["sequences"], m["rows"]) == ("unpacked", 1, 4, 4)
    assert (m["skipped_short_sequences"], m["bos_token_id"], m["max_bos_per_row"]) == (4, 1, 1)
    assert m["dropped_tokens"] == 4 * (33 - 16)
    assert int((trace.ids[:, 0] == 1).sum()) == 4 and int((trace.ids[:, 1:] == 1).sum()) == 0
    assert trace.completion_mask[:, :3].logical_not().all() and trace.completion_mask[:, 3:].all()
    roots = tmp_path / "trace"
    write_trace(trace, roots)
    manifest, ids = load_trace(roots)
    assert torch.equal(ids, trace.ids) and manifest["packing"] == "unpacked"


def test_packed_trace_keeps_its_schema(tmp_path):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    trace = generate_trace(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), "calibration",
                           TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5)), backend="hf")
    assert not {"packing", "max_sequences_per_row", "skipped_short_sequences", "bos_token_id", "max_bos_per_row"} & trace.manifest.keys()
    for bad in (dict(packing="loose"), dict(max_short_sequence_factor=0), dict(max_short_sequence_factor=True)):
        with pytest.raises(ValueError):
            TraceConfig(**bad)


def test_unpacked_draw_refuses_after_its_attempt_cap(tmp_path):
    # No completion reaches seq_len=64, so rows=4 stops after max(4 * 2, 4 + 32) = 36 samples.
    with pytest.raises(ValueError, match="36 of 36"):
        _unpacked(tmp_path, seq_len=64, target=256, max_short_sequence_factor=2)


def test_bind_ids_refuses_redigested_unpacked_tampering(tmp_path):
    from prismaquant.on_policy_verify import TraceDisjointnessError, _row_shas, bind_ids, completion_mask_sha256
    from prismaquant.tensor_digests import token_ids_int32_sha256

    _, _, trace = _unpacked(tmp_path)
    bind_ids(trace.manifest, trace.ids, completion_mask=trace.completion_mask)
    ids = trace.ids.clone()
    ids[2, 7] = 1
    with pytest.raises(TraceDisjointnessError, match="row_sha256"):
        bind_ids(trace.manifest, ids)
    # Even with every digest recomputed, a second BOS or a restarted completion is not one coherent sequence.
    forged = dict(trace.manifest, row_sha256=_row_shas(ids), packed_ids_sha256=token_ids_int32_sha256(ids))
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        bind_ids(forged, ids)
    mask = trace.completion_mask.clone()
    mask[1, 9] = False
    resealed = dict(trace.manifest, completion_mask_sha256=completion_mask_sha256(mask),
                    completion_tokens=int(mask.sum()), prompt_tokens=int((~mask).sum()))
    with pytest.raises(TraceDisjointnessError, match="completion_mask"):
        bind_ids(resealed, trace.ids, completion_mask=mask)
    with pytest.raises(TraceDisjointnessError, match="completion_mask"):
        bind_ids(trace.manifest, trace.ids, completion_mask=None)
    # load_trace binds ids without the split checks: an unpacked manifest without its BOS declaration is refused there.
    unbound = {k: v for k, v in trace.manifest.items() if k not in ("bos_token_id", "max_bos_per_row")}
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        bind_ids(unbound, trace.ids, completion_mask=trace.completion_mask)


def test_unpacked_manifest_fields_and_4k_floor(tmp_path):
    from prismaquant.on_policy_traces import generate_pair, verify_disjoint, verify_published_traces
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig
    from prismaquant.on_policy_verify import TraceDisjointnessError, _manifest_fields, require_unpacked_4k_trace

    out = tmp_path / "pair"
    generate_pair(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5),
                  packing="unpacked"), out, backend="hf", eval_target_tokens=32)
    cal, held = verify_published_traces(out)
    assert cal["packing"] == held["packing"] == "unpacked" and held["rows"] == 2
    for edit in (dict(packing="loose"), dict(max_sequences_per_row=2), dict(max_sequences_per_row=True),
                 dict(sequences=5), dict(skipped_short_sequences=-1), dict(max_bos_per_row=2),
                 dict(bos_token_id=None), dict(bos_token_id=True), dict(bos_token_id=-1), dict(max_bos_per_row=True)):
        with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
            verify_disjoint(cal | edit, held)
    unbound = {k: v for k, v in cal.items() if k not in ("bos_token_id", "max_bos_per_row")}
    for missing in ("skipped_short_sequences", "bos_token_id", "max_bos_per_row"):
        with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
            verify_disjoint({k: v for k, v in cal.items() if k != missing}, held)
    with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
        _manifest_fields(unbound, "calibration", "calibration")
    # One tokenizer declares one BOS in both splits.
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        verify_disjoint(cal | dict(bos_token_id=7), held)
    floor = dict(packing="unpacked", max_sequences_per_row=1, seq_len=4096, rows=128, bos_token_id=1, max_bos_per_row=1)
    assert require_unpacked_4k_trace(floor) == floor
    bosless = floor | dict(bos_token_id=None, max_bos_per_row=0)
    assert require_unpacked_4k_trace(bosless) == bosless
    for edit in (dict(rows=127), dict(seq_len=2048, rows=256), dict(packing="packed"), dict(max_bos_per_row=2),
                 dict(max_sequences_per_row=2), dict(max_sequences_per_row=True), dict(seq_len=True),
                 dict(bos_token_id=None)):
        with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
            require_unpacked_4k_trace(floor | edit)
    for missing in ("bos_token_id", "max_bos_per_row"):
        with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
            require_unpacked_4k_trace({k: v for k, v in floor.items() if k != missing})
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        require_unpacked_4k_trace(cal)


class BoslessPromptModel(ShortPromptModel):
    """The same prompts from a tokenizer without BOS: token 1 is an ordinary token."""
    bos_token_id = None


def test_bosless_tokenizer_declares_null_and_zero(tmp_path):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_pair, verify_published_traces

    out = tmp_path / "pair"
    generate_pair(BoslessPromptModel(_model_dir(tmp_path)), CycleSampler(), TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5),
                  packing="unpacked"), out, backend="hf", eval_target_tokens=32)
    for manifest in verify_published_traces(out):
        assert (manifest["bos_token_id"], manifest["max_bos_per_row"]) == (None, 0)


class ShortThenLongSampler(CycleSampler):
    """The first ``short`` draws are too short for a row; every later draw fills one."""

    def __init__(self, short):
        super().__init__()
        self.short = short

    def complete(self, request, sampling, seed):
        self.calls += 1
        return [(seed * 7 + k) % 300 + 3 for k in range(4 if self.calls <= self.short else 30)]


def test_unpacked_draw_never_samples_past_its_cap(tmp_path):
    # Two rows cap the draw at max(2 * 8, 2 + 32) = 34. Draw 34 fills one row; draw 35 is never requested.
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    sampler = ShortThenLongSampler(33)
    with pytest.raises(ValueError, match="33 of 34"):
        generate_trace(ShortPromptModel(_model_dir(tmp_path)), sampler, "calibration",
                       TraceConfig(16, 32, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), backend="hf")
    assert sampler.calls == 34
    sampler = ShortThenLongSampler(32)
    trace = generate_trace(ShortPromptModel(_model_dir(tmp_path)), sampler, "calibration",
                           TraceConfig(16, 32, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), backend="hf")
    assert (sampler.calls, trace.manifest["rows"], trace.manifest["skipped_short_sequences"]) == (34, 2, 32)


def test_cli_unpacked_4k_preset_is_a_floor(tmp_path, monkeypatch):
    from prismaquant import on_policy_sampling, on_policy_traces as traces

    seen = []
    monkeypatch.setattr(on_policy_sampling, "HfModel", lambda *args, **kwargs: ShortPromptModel(_model_dir(tmp_path)))
    monkeypatch.setattr(traces, "generate_pair", lambda model, sampler, config, out, **kwargs: seen.append(config) or {})
    base = ["generate", "--model", str(_model_dir(tmp_path)), "--out", str(tmp_path / "out")]
    assert traces.main(base) == 0
    assert (seen[-1].packing, seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == ("packed", 1024, 131072, 1024)
    assert traces.main([*base, "--preset", "unpacked-4k"]) == 0
    assert (seen[-1].packing, seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == ("unpacked", 4096, 524288, 4096)
    assert traces.main([*base, "--preset", "unpacked-4k", "--seq-len", "8192", "--max-new-tokens", "9000"]) == 0
    assert (seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == (8192, 524288, 9000)
    calls = len(seen)
    # 524288 // 5000 = 104 whole rows retain 520,000 tokens; one new token cannot fill a 4096-token row.
    for flags in (["--seq-len", "2048"], ["--target-tokens", "262144"], ["--packing", "packed"],
                  ["--seq-len", "5000", "--max-new-tokens", "5000"], ["--max-new-tokens", "1"],
                  ["--seq-len", "8192", "--max-new-tokens", "4096"]):
        with pytest.raises(ValueError, match="--preset unpacked-4k"):
            traces.main([*base, "--preset", "unpacked-4k", *flags])
    assert len(seen) == calls
    assert traces.main([*base, "--packing", "unpacked", "--seq-len", "64"]) == 0
    assert (seen[-1].packing, seen[-1].seq_len) == ("unpacked", 64)


class LongPromptModel(ShortPromptModel):
    """The local HF backend: one object renders, decodes and samples 4096 completion tokens without BOS."""
    serving = CycleSampler.serving

    def complete(self, request, sampling, seed):
        return [(seed * 7 + k) % 300 + 3 for k in range(sampling.max_new_tokens)]


def test_cli_unpacked_4k_preset_publishes_a_checked_pair(tmp_path, monkeypatch):
    from prismaquant import on_policy_sampling, on_policy_traces as traces
    from prismaquant.on_policy_verify import TraceDisjointnessError, require_unpacked_4k_trace

    monkeypatch.setattr(on_policy_sampling, "HfModel", lambda *args, **kwargs: LongPromptModel(_model_dir(tmp_path)))
    out = tmp_path / "pair"
    assert traces.main(["generate", "--model", str(_model_dir(tmp_path)), "--out", str(out), "--preset", "unpacked-4k"]) == 0
    cal, held = traces.verify_published_traces(out)
    assert require_unpacked_4k_trace(cal) == cal and (cal["rows"], cal["seq_len"], cal["bos_token_id"]) == (128, 4096, 1)
    # The held-out split keeps its 32768-token default: 8 rows, below the calibration floor and exempt from it.
    assert (held["packing"], held["rows"], held["seq_len"]) == ("unpacked", 8, 4096)
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        require_unpacked_4k_trace(held)
    # Publication checks the calibration floor itself: a small unpacked draw is refused and nothing is published.
    from prismaquant.on_policy_sampling import Sampling
    small = tmp_path / "small"
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        traces.generate_pair(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), traces.TraceConfig(
            16, 64, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), small, backend="hf", eval_target_tokens=32,
            require_calibration_4k=True)
    assert not small.exists()


AUTO = dict(window_source="auto_student_t5")
THRESHOLD = "window_source_kurtosis_threshold"
WINDOW = AUTO | {THRESHOLD: -2.5}
CHANNEL = dict(body="window", plane="channel", sigma=None)


def test_window_source_canonicalization_and_partial_echoes():
    from prismaquant.pact_campaign_plan import wire_window_policy as policy

    for default in ({}, dict(window_source=None), dict(window_source="gaussian")):
        assert policy(default, {THRESHOLD: None}) == {}
    for raw, canonical in (("student_t:5", "student_t5"), ("student_t:3.0", "student_t:3"),
                           ("student_t:2.50", "student_t:2.5"), ("student_t:1e16", "student_t:1e+16"),
                           ("auto:gaussian,student_t:5E+0", "auto_student_t5"),
                           ("auto:student_t:5,gaussian,laplace", "auto:student_t5,gaussian,laplace")):
        assert policy(dict(window_source=raw), dict(window_source=canonical)) == dict(window_source=canonical)
    assert policy(AUTO, {THRESHOLD: 0.5}, {THRESHOLD: None}) == AUTO
    assert policy(WINDOW, {THRESHOLD: -2.5}, dict(window_source="auto:gaussian,student_t:5")) == WINDOW
    assert codec.encoded(policy(AUTO | {THRESHOLD: -0.0})) == codec.encoded(AUTO | {THRESHOLD: 0.0})
    for request in (dict(window_source=None), dict(window_source="student_t5"), {THRESHOLD: None}, {THRESHOLD: 0.5}):
        with pytest.raises(ValueError, match="window_source"):
            policy(WINDOW, request)
    for source in (None, "gaussian", "student_t5", "student_t:3", "laplace"):
        plan = dict(window_source=source)
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(plan | {THRESHOLD: 0.5})
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(plan, {THRESHOLD: 0.5})
    for value in (True, False, math.nan, math.inf, -math.inf, "1"):
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(AUTO, {THRESHOLD: value})


def test_window_source_grammar_and_tessera_validator(monkeypatch):
    import tessera.encode as encode
    from tessera.errors import GrammarError
    from prismaquant.pact_campaign_plan import wire_window_policy as policy

    monkeypatch.delattr(encode, "validate_window_source", raising=False)
    eight = "auto:" + ",".join(f"student_t:{i}" for i in range(10, 18))
    assert policy(dict(window_source=eight)) == dict(window_source=eight)
    for source in ("", 5, False, " ", " gaussian", "gaussian\n", "auto:gaussian", "auto:gaussian,auto_student_t5",
                   "auto:auto:gaussian,laplace", "auto:student_t5,student_t:5", eight + ",laplace",
                   *("student_t:" + v for v in ("", "05", "5.", ".5", "+5", "-5", "1_0", "2.0", "1", "nan",
                                                "inf", "1e309", " 5", "5\n"))):
        with pytest.raises(ValueError, match="window_source"):
            policy(dict(window_source=source))
    def validate(value, *, allow_auto):
        assert allow_auto
        raise (GrammarError if value == "laplace" else ValueError)("producer veto")
    monkeypatch.setattr(encode, "validate_window_source", validate, raising=False)
    for name in ("laplace", "student_t5"):
        with pytest.raises(ValueError, match="producer veto"):
            policy(dict(window_source=name))


def test_window_recipe_fields_follow_sigma_and_embedding_ownership():
    from prismaquant.pact_campaign_plan import expected_recipe_window_source, require_wire_window_source
    from prismaquant.pact_campaign_wire import _check_recipe

    def role(recipe):
        return dict(identity=dict(recipe=recipe))
    plan = WINDOW | dict(embedding=dict(owner="lookup"))
    for bare in (dict(body="tcq"), dict(body="mcw1"), dict(body="window", plane="mx", sigma=None),
                 dict(body="window", plane="lut", sigma=None)):
        assert expected_recipe_window_source(WINDOW, bare) == {}
        assert expected_recipe_window_source(dict(window_source="auto:laplace,gaussian"), bare) == {}
        _check_recipe(role(bare)["identity"], WINDOW)
        for source in ("laplace", "student_t:3", "auto:student_t:3,laplace"):
            with pytest.raises(ValueError, match="window_source"):
                _check_recipe(dict(recipe=bare), dict(window_source=source))
        with pytest.raises(ValueError, match="unexpected window_source"):
            _check_recipe(dict(recipe=bare | WINDOW), WINDOW)
    for recipe in (CHANNEL, dict(body="window", plane="lut", sigma=0.7)):
        assert expected_recipe_window_source(WINDOW, recipe) == WINDOW
        _check_recipe(dict(recipe=recipe | WINDOW), WINDOW | dict(scale_refit=4))
        with pytest.raises(ValueError, match="window_source"):
            _check_recipe(dict(recipe=dict(body="tcq")), WINDOW, recipe=SimpleNamespace(to_config=lambda: recipe))
    ok = role(CHANNEL | WINDOW)
    require_wire_window_source(plan, {"f": {"dense": [ok, role(dict(body="tcq"))], "lookup": role(CHANNEL)}})
    require_wire_window_source({}, {"f": {"legacy": dict(identity={})}})
    for bad in (None, {}, CHANNEL, CHANNEL | AUTO, CHANNEL | AUTO | {THRESHOLD: False}):
        with pytest.raises(ValueError, match="window_source"):
            require_wire_window_source(plan, {"f": {"dense": [ok, role(bad)]}})
    for p in (plan, {}):
        with pytest.raises(ValueError, match="unexpected window_source"):
            require_wire_window_source(p, {"f": {"lookup": ok}})
    with pytest.raises(ValueError, match=THRESHOLD):
        _check_recipe(dict(recipe=CHANNEL | {THRESHOLD: None}), {})


def test_window_options_reach_all_planes_and_require_producer_support():
    from tessera import export
    from tessera.export_serving import cached_input_identity
    from tessera.manifest import ScalePlaneKind
    from prismaquant.pact_campaign_wire import _format_scale_policy, _require_options

    for grid, plane in (("E2M1x2", ScalePlaneKind.LUT), ("BF16", ScalePlaneKind.MX), ("E4M3", ScalePlaneKind.CHANNEL)):
        options = _format_scale_policy(WINDOW, SimpleNamespace(name=grid), SimpleNamespace(scale_plane=plane))
        assert options == WINDOW
    for fn in (cached_input_identity, export.encode_linears_planes):
        for key, value in WINDOW.items():
            with pytest.raises(ValueError, match=key):
                _require_options(fn, {key: value})
    with pytest.raises(ValueError, match=THRESHOLD):
        _require_options(lambda *, window_source: None, WINDOW)


def test_export_and_package_evidence_require_exact_canonical_fields():
    from prismaquant.pact_campaign_package import _producer_evidence
    from prismaquant.pact_campaign_plan import require_export_window_source

    require_export_window_source(WINDOW, WINDOW, {THRESHOLD: -2.5})
    require_export_window_source(AUTO | {THRESHOLD: 0.0}, AUTO | {THRESHOLD: -0.0})
    for doc in (None, [], {}, AUTO, WINDOW | dict(window_source="auto:gaussian,student_t:5"),
                *(AUTO | {THRESHOLD: v} for v in (True, math.inf, math.nan, "-2.5", 1))):
        with pytest.raises(ValueError, match="window_source"):
            require_export_window_source(WINDOW, doc)
    for plan, doc in (({}, dict(window_source="gaussian")), (AUTO, AUTO | {THRESHOLD: 0.5}),
                      (AUTO | {THRESHOLD: 1.0}, AUTO | {THRESHOLD: True})):
        with pytest.raises(ValueError, match="window_source"):
            require_export_window_source(plan, doc)
    gate = dict.fromkeys(("allow_unserveable", "allow_unrouted", "unserveable_overrides", "unrouted",
                          "research_selected_decoder_only"), False)
    base = dict(serving_gate=gate, source={}, git="abc", requires_lanes=[], totals={}, vllm_fp4_predicate=dict(attested=True),
                routed_moe=dict(reason="", packed_source_tensors=[], unpacked_source_tensors=[], modules={}))
    args = (dict(tensor_parallel=1), {}, {})
    evidence = _producer_evidence(base, *args)
    assert not evidence.keys() & WINDOW.keys()
    assert _producer_evidence(base | WINDOW, *args) == evidence | WINDOW


def test_stage1_and_both_joins_check_the_window_in_the_physical_wire(tmp_path, put):
    from prismaquant.pact_campaign_jobs import join_stage1, wire_catalog_records
    from prismaquant.pact_campaign_wire import stage1_wire_catalog

    topo = put("topology", dict(blocks=[], fixed_wire_manifest={"dense": "f"}))
    plan = DENSE | WINDOW | dict(topology_sha256=topo["sha256"], fixed_members={"dense": ["dense"]})
    refs = dict(plan_inputs=put("plan", plan), topology=topo, source_files=put("files", {"model": "a"*64}),
                hessian_reference=put("fit", {}), fit_ids=write(tmp_path, "ids", save({"input_ids": torch.ones(1, 3)})))
    bounds = dict(block="dense", start=0, end=1)
    inputs = refs | bounds | dict(k_probes=1, seed_base=1)
    role = _sigma_role(tmp_path, "dense.wire")
    for label, recipe in (("ok", CHANNEL | WINDOW), ("wrong", CHANNEL | AUTO)):
        role["identity"]["recipe"] = recipe
        shard = put(label, dict(inputs=inputs, catalog={"f": {"dense": role}}))
        b2 = put(label + "-b2", dict(inputs=inputs, cache=shard, **bounds))
        read = partial(stage1_wire_catalog, inputs | dict(wire_shard=shard), tmp_path, plan)
        wires = partial(wire_catalog_records, refs | dict(shards={"dense-0-1": shard}), tmp_path)
        join = partial(join_stage1, refs | dict(shards=[b2]), tmp_path, tmp_path / label.upper())
        if label == "ok":
            assert read()[1]["f"]["dense"] == role
            assert wires()["catalog"]["f"]["dense"]["identity"]["recipe"] == recipe
            join()
            joined = campaign_json((tmp_path / "OK/catalog.json").read_bytes())
            assert joined["catalog"]["f"]["dense"]["identity"]["recipe"] == recipe
        else:
            for consume in (read, wires, join):
                with pytest.raises(ValueError, match=THRESHOLD):
                    consume()


@pytest.fixture
def policy_inputs(tmp_path, monkeypatch, put):
    from tests.pact_v2_fixtures import QWEN4_ARCH

    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    config = dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", vocab_size=64, hidden_size=256,
                  num_hidden_layers=1, tie_word_embeddings=False)
    tensor = "model.language_model.embed_tokens.weight"
    weight = torch.arange(64 * 256, dtype=torch.float32).sin().reshape(64, 256).bfloat16()
    source = write(tmp_path, "model/model.safetensors", save({tensor: weight}))
    topology = put("topology", {})
    plan = DENSE | dict(model=str(tmp_path / "model"), config_sha256=put("model/config.json", config)["sha256"],
                        tensor_parallel=1, topology_sha256=topology["sha256"], index_sha256=None,
                        fixed_members={}, fixed_source_bytes={}, shared_files={})
    spec = dict(topology=topology, source_files=put("source", {"model.safetensors": source["sha256"]}),
                image="image", device="cpu", source_digest_cache=str(tmp_path / "cache"))
    return plan, spec


def test_wire_embedding_stays_gaussian_on_an_auto_plan(tmp_path, put, policy_inputs):
    from prismaquant.pact_campaign_plan import _plan_embedding
    from prismaquant.pact_campaign_wire import wire_embedding

    plan, spec = policy_inputs
    key, fmt = "model.language_model.embed_tokens.weight", BF + "_R1024"
    config = campaign_json((tmp_path / "model/config.json").read_bytes())
    emb = _plan_embedding(dict(embedding_format=fmt), config, {key: dict(dtype="BF16", shape=[64, 256])}, [], 1)
    spec["plan_inputs"] = put("plan", plan | WINDOW | dict(embedding=emb))
    with pytest.raises(ValueError, match="window_source"):
        wire_embedding(spec | dict(window_source="laplace"), tmp_path, tmp_path / "wrong")
    output = tmp_path / "wire"
    shard = read_pin(output, wire_embedding(spec | WINDOW, tmp_path, output))
    recipe = shard["catalog"][fmt][emb["owner"]]["identity"]["recipe"]
    assert recipe["body"] == "window" and not recipe.keys() & WINDOW.keys()


def _arm_inputs(put, plan, spec):
    capture = put("capture", dict(identity={}))
    pins = dict(plan_inputs=put("plan", plan), source_files=spec["source_files"],
                hessian_reference=put("body.references.json", dict(canonical_capture=capture)))
    return spec | pins | dict(assignment=put("assignment", {}), catalog=put("catalog", dict(
        **pins, catalog={}, input_scales=None)))


@pytest.mark.parametrize("policy,flags,manifest", [
    ({}, {}, {}),
    (dict(ldlq_sigma={"dense": 1.0}, window_source="gaussian"), {"--ldlq-sigma": "1.0"},
     dict(activation_aware=dict(ldlq_sigma=1))),
    (AUTO | {THRESHOLD: 0.5}, {"--window-source": "auto_student_t5"}, AUTO),
    (WINDOW | dict(ldlq_sigma="role_aware"),
     {"--ldlq-sigma": "0.05", "--routed-ldlq-sigma": "1.0", "--window-source": "auto_student_t5",
      "--window-source-kurtosis-threshold": "-2.5"},
     WINDOW | dict(activation_aware=dict(ldlq_sigma=0.05, routed_ldlq_sigma=1.0))),
])
def test_export_arm_authenticates_capabilities_and_the_manifest(tmp_path, monkeypatch, put, policy_inputs,
                                                               policy, flags, manifest):
    from prismaquant.pact_campaign_offload import export_arm

    plan, spec = policy_inputs
    arm = _arm_inputs(put, plan | MOE | policy, spec)
    probes = []
    required = set(flags) - {"--ldlq-sigma"}
    advertised = set(required)
    observed = []
    def exporter(cmd, **kw):
        assert "tessera.export_serving" in cmd
        if cmd[-1] == "--help":
            probes.append(cmd)
            return SimpleNamespace(stdout=" ".join(advertised))
        observed.append(cmd)
        dest = Path(cmd[cmd.index("--plan-json") - 1])
        config = campaign_json((tmp_path / "model/config.json").read_bytes())
        write(dest, "config.json", codec.encoded(config | dict(quantization_config=dict(config_groups={}))))
        write(dest, "model.safetensors", (tmp_path / "model/model.safetensors").read_bytes())
        write(dest, "tessera_serving_manifest.json", codec.encoded(manifest | dict(modules={})))
    monkeypatch.setattr("subprocess.run", exporter)
    export_arm(arm, tmp_path, tmp_path)
    cmd, = observed
    assert len(probes) == int(bool(required))
    assert {flag: cmd[i+1] for i, flag in enumerate(cmd) if flag.startswith("--window-source") or
            flag.endswith("ldlq-sigma")} == flags
    binding = campaign_json((tmp_path / "export_binding.json").read_bytes())
    assert binding["manifest_sha256"] == codec.sha256(manifest | dict(modules={}))
    for missing in sorted(required):
        advertised.remove(missing)
        advertised.add(missing + "-other")
        with pytest.raises(ValueError, match=missing):
            export_arm(arm, tmp_path, tmp_path)
        advertised.add(missing)
    assert len(observed) == 1
    if "--routed-ldlq-sigma" in required:
        for key in (THRESHOLD, "activation_aware"):
            output = tmp_path / key
            output.mkdir()
            removed = manifest.pop(key)
            with pytest.raises(ValueError, match=THRESHOLD if key == THRESHOLD else "ldlq_sigma"):
                export_arm(arm, tmp_path, output)
            assert not (output / "export_binding.json").exists()
            manifest[key] = removed


def test_export_refuses_conflicting_mtp_inputs_and_wire_policy(tmp_path, put, policy_inputs):
    from prismaquant.pact_campaign_offload import export_arm

    plan, spec = policy_inputs
    plan = plan | WINDOW | dict(mtp_plan=MOE, ldlq_sigma="role_aware")
    arm = _arm_inputs(put, plan, spec) | dict(mtp_hessian_reference=put("mtp.references.json", {}))
    for i, (echo, sigma, window, reason) in enumerate((
        (dict(ldlq_sigma={"dense": 1}), 1, WINDOW, "ldlq_sigma differs"),
        ({THRESHOLD: 2}, 1, WINDOW, "window_source policy"),
        ({}, 0.05, WINDOW, "wire ldlq_sigma"),
        ({}, 1, AUTO, THRESHOLD),
    )):
        role = _sigma_role(tmp_path, f"w{i}", sigma)
        role["identity"]["recipe"] = CHANNEL | window
        ref = put(f"mtp{i}", dict(inputs=arm | echo, catalog={"f": {"moe.0.w1": role}}))
        with pytest.raises(ValueError, match=reason):
            export_arm(arm | dict(mtp_wires=ref), tmp_path, tmp_path)


def test_package_and_runtime_validate_request_echoes_before_loading_weights(tmp_path, put, monkeypatch, policy_inputs):
    from prismaquant.pact_campaign_package import _arm_variants
    from tools import pact_runtime_measure as measure

    plan, spec = policy_inputs
    plan = plan | WINDOW | dict(ldlq_sigma={"dense": 0.05})
    spec["plan_inputs"] = put("plan", plan)
    doc = put("model/tessera_serving_manifest.json", WINDOW | dict(activation_aware=dict(ldlq_sigma=0.05)))
    binding = put("binding", dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
                                  source_files_sha256=spec["source_files"]["sha256"], manifest_sha256=doc["sha256"]))
    spec.update(exports=[dict(checkpoint="model", binding=binding)], checkpoint=plan["model"],
                export_binding=binding, manifest_sha256=doc["sha256"])
    priced = dict(inputs=spec, input_directory=str(tmp_path))
    monkeypatch.setattr(measure, "require_spark_host", lambda: None)
    monkeypatch.setattr(measure, "serving_identity", lambda *args: ({}, {}, b""))
    monkeypatch.setattr(measure, "readonly_files", lambda files: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda files: None)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "test")
    for change, reason in ((dict(ldlq_sigma={"dense": 1.0}), "ldlq_sigma differs"), ({THRESHOLD: 1}, "window_source")):
        with pytest.raises(ValueError, match=reason):
            _arm_variants(spec | change, tmp_path, tmp_path, {}, priced, plan, {}, expected={}, pruned={},
                          fixed={}, extra_fixed=[], fixed_floor=0, residency={}, fixed_source={}, config={},
                          scratch=tmp_path, catalog=spec, stored_blobs={})
        with pytest.raises(ValueError, match=reason):
            measure._measure_arm("stage2", spec | change, tmp_path, tmp_path)
