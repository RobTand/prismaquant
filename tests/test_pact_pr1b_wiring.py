"""PACT candidate prices, serving scope and bounded fused menus."""
from copy import deepcopy
from dataclasses import replace
from math import log2, prod, sqrt
from types import SimpleNamespace

import pytest

from prismaquant import allocator_candidates as ac, format_registry as fr, tessera_lane as lane
from prismaquant.allocator_solver import Candidate
from prismaquant.cost_currency import CostCurrencyError, require_run_currency
from prismaquant import tessera_runtime_contract as trc
from prismaquant.digests import bytes_sha256hex, canonical_json_sha256
from prismaquant.fused_tuple_pruner import compose_quality_and_bytes_frontier
from prismaquant.joint_aura_rows import (
    JOINT_CURRENCY, WHOLE_DRAW, joint_identity_sha256, make_joint_aura_entry,
)
from prismaquant.joint_projection_contract import REFERENCE_IDENTITY
from prismaquant.lane_eligibility import ServingContext
from prismaquant.pact_quality_resolver import QualityGap, ScopedSecondMomentResolver, is_measured_witness
from prismaquant.priced_cell import (
    CostPricingPolicy, TESSERA_INTERPOLATED_COST_SOURCE, synthesized_source_passthrough_cost_entry,
)

Q, K, V = (f"layer.attn.{role}_proj" for role in "qkv")
T4, T8 = "TESSERA_E2M1_K2", "TESSERA_E4M3_K1"
PROFILE = SimpleNamespace(fused_sibling_group=lambda name: "attn.qkv",
                          packed_expert_format_group=lambda name: "packed")


def _pr1b_fmt(q, family=T4):
    return f"{family}_R{q}"


def _pr1b_licence_with(**overrides):
    path = trc.contract_path()
    base = trc.read_tessera_contract(str(path), bytes_sha256hex(path.read_bytes()), "installed").fused_module
    fields = dict(base.fields)
    for name, value in overrides.items():
        if value is None:
            fields.pop(name, None)
        else:
            fields[name] = value
    return replace(base, fields=fields)


def _pr1b_signed_row(q, activation, residual, *, seed=42, family=T4, unit=Q, shape=(2, 2)):
    weights = {"shape": list(shape), "dtype": "torch.float32", "logical_bytes": 4 * prod(shape)}
    teacher = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    arithmetic = {"aggregation": "sum_signed_invocations_then_square",
                  "projection_backend": REFERENCE_IDENTITY, "projection_dtype": "torch.float32",
                  "delta_dtype": "torch.float32"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": seed, "n_probes": len(activation),
             "source_model": {**teacher, "schema": "prismaquant.streamed_model.identity.v1",
                              "content_sha256": canonical_json_sha256(teacher, where="test teacher")},
             "temperature": 1.0, "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
             "calibration_shape": [1, 4], "token_scope": "all", "distribution": "rademacher",
             "normalization": "global_kl_fisher", "arithmetic": arithmetic}
    operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit, "format": _pr1b_fmt(q, family),
                "source_weight": {**weights, "content_sha256": "a" * 64},
                "rendered_weight": {**weights, "content_sha256": f"{q:064x}"},
                "activation": {"schema": "prismaquant.joint_aura.activation.v1",
                               "quantizes_input": family != "TESSERA_BF16_K1",
                               "activation_max_abs": 2.0, "input_global_scale": 1.0},
                "arithmetic": arithmetic, "probe_identity_sha256": joint_identity_sha256(probe)}
    components = [dict(activation=float(a), weight=float(w) - 0.5, mixed=0.5, total=float(a + w))
                  for a, w in zip(activation, residual, strict=True)]
    return make_joint_aura_entry(operator_identity=operator, probe_identity=probe, signed_components=components)


@pytest.fixture(autouse=True)
def research_menu(monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")


def tables(units, *, rates=(384, 512, 640), family=T4, middle=2, shapes=None, structure="dense"):
    stats, costs = {}, {}
    for unit in units:
        shape = (shapes or {}).get(unit, (64, 256))
        stats[unit] = dict(n_params=prod(shape), out_features=shape[0], in_features=shape[1],
                           unit_structure=structure)
        costs[unit] = {_pr1b_fmt(q, family): _pr1b_signed_row(q, (1, 0), (w, 0), family=family, unit=unit, shape=shape)
                       for q, w in zip(rates, (4, middle, 1), strict=True)}
    context = ServingContext(platform="sm_121", structure=structure, residency="resident",
                             runtime_image="localhost/test@sha256:" + "0" * 64, execution_mode="eager")
    return stats, costs, dict.fromkeys(units, context)


def prepare(tables_, names, *, owners=None, z=0, compose_tuples=compose_quality_and_bytes_frontier, **kwargs):
    stats, costs, contexts = tables_
    return lane.prepare_quality_resolver(fit_scope=ScopedSecondMomentResolver, costs=costs, stats=stats, context_by_unit=contexts,
        rung_allowability=owners, estimator=WHOLE_DRAW, ucb_z=z, formats=names,
        target_profile="research", allowability_m=8, compose_tuples=compose_tuples, **kwargs)


def candidate(name, size, loss):
    return Candidate(name, 0.0, size, loss)


def test_explicit_menu_and_per_unit_admission_bind_the_resolved_price():
    # R896 needs an even column count to realize its 3.5-bit rate.
    inputs = tables([Q, K], rates=(768, 1024, 1280), family=T8, shapes={K: (64, 255)})
    stats, costs, contexts = inputs
    stock = _pr1b_signed_row(1024, (0, 0), (0, 0), family="TESSERA_BF16_K1", unit=K, shape=(64, 255))
    costs[K]["BF16"] = make_joint_aura_entry(operator_identity={**stock["joint_operator_identity"], "format": "BF16"},
        probe_identity=stock["probe_identity"], signed_components=stock["signed_components_per_probe"])
    raw = deepcopy(costs)
    target = _pr1b_fmt(896, T8)
    assert prepare(inputs, [target], owners={}).names(Q) == ()
    # This published cell admits both units at M=8. K still fails the wire geometry.
    cells = {(896, unit, "dense", 8) for unit in (Q, K)}
    owner = SimpleNamespace(format=T8, scoped=True, scope_for_unit=lambda name, **scope: scope,
        refusal=lambda q, *, scope: "" if (q, scope["unit"], scope["structure"], scope["m"]) in cells else "unmeasured")
    owners = {T8: owner}
    assert prepare(inputs, [_pr1b_fmt(1024, T8)], owners=owners).names(Q) == ()
    resolver = prepare(inputs, [target], owners=owners)
    assert resolver.names(Q) == (target,) and resolver.names(K) == ()
    assert resolver.resolve(K, target).reason == "rung_not_admitted"
    assert resolver.resolve(Q, _pr1b_fmt(1024, T8)).reason == "rung_not_admitted"
    assert lane.allocation_menu(["BF16", "TESSERA"], list(costs[Q]), context_by_unit=contexts,
                                is_producer_eligible=fr.format_is_producer_eligible,
                                quality_resolver=resolver).formats == ["BF16", target]
    # Three measured anchors lie outside the explicit single-format menu.
    price = resolver.resolve(Q, target)
    expected = (1 + sqrt(8)) ** 2 / 4
    assert price.source == "second_moment" and price.row["predicted_dloss"] == pytest.approx(expected)
    specs = [fr.get_format(name) for name in [target, "BF16"]]
    build = ac.build_candidates(stats, costs, specs, target_profile="research", context_by_unit=contexts,
                                rung_allowability=owners, allowability_m=8, quality_resolver=resolver)
    assert {c.fmt for c in build.candidates[K]} == {"BF16"}
    chosen, = (c for c in build.candidates[Q] if c.fmt == target)
    assert chosen.predicted_dloss == pytest.approx(expected)
    assert target not in build.cost_rows[Q] and costs == raw
    payload = dict(costs=costs, provenance=dict(cost_mode="aura", joint_activation=True, cost_currency=JOINT_CURRENCY))
    assert require_run_currency(payload)["joint_aura_rows"] == 7
    costs[Q][target] = price.row
    with pytest.raises(CostCurrencyError, match="joint AURA requires at least two probes"):
        require_run_currency(payload)


def test_only_a_validated_measurement_can_witness_a_scoped_loo_drop():
    _, costs, _ = inputs = tables([Q], middle=3)
    names = list(map(_pr1b_fmt, (500, 501, 512)))
    resolver = prepare(inputs, names)
    first, second, anchor = [resolver.resolve(Q, name) for name in names]
    loss = lambda price: price.row["predicted_dloss"]
    limited = prepare(inputs, names, max_loo_abs_log2_error=0)
    assert limited.resolve(Q, names[1]).reason == "loo_error_exceeds_limit"
    assert is_measured_witness(limited.resolve(Q, names[2]))
    for other in (first, anchor):
        assert abs(log2(loss(other) / loss(second))) <= second.max_abs_log2_error
    assert is_measured_witness(anchor)
    missing = _pr1b_fmt(502)
    rows = [candidate(names[0], 1, loss(first)), candidate(names[1], 2, loss(second)),
            candidate(missing, 1, loss(second))]
    retained = ac.drop_census_interpolated_within_loo({Q: rows}, costs, None, quality_resolver=resolver)
    assert retained[Q] == rows
    kept = ac.drop_census_interpolated_within_loo(
        {Q: [*rows, candidate(names[2], 1, 0.0)]}, costs, None, quality_resolver=resolver)
    assert {c.fmt for c in kept[Q]} == {missing, names[2]}


@pytest.mark.parametrize("licence", ["shared", None, "per_member"])
def test_fused_selection_uses_the_served_wire_and_keeps_uniform_interiors(monkeypatch, licence):
    members = (Q, K)
    stats, costs, contexts = inputs = tables(members, rates=(768, 832, 896))
    names = list(map(_pr1b_fmt, (800, 896)))
    resolver = prepare(inputs, names)
    specs = [fr.get_format(name) for name in names]
    built = ac.build_candidates(stats, costs, specs, target_profile="research", context_by_unit=contexts,
                                quality_resolver=resolver, defer_menu_reduction=members)
    # Leave one uniform derived option. Q also has its measured cap rung.
    menus = {Q: built.candidates[Q], K: [c for c in built.candidates[K] if c.fmt == names[0]]}
    from prismaquant import allocator_solver
    monkeypatch.setattr(allocator_solver, "lane_fused_module_licence",
                        lambda: None if licence is None else _pr1b_licence_with(q256=licence))
    grouped, rows, options = ac.aggregate_fused_siblings(stats, costs, specs, menus, PROFILE, quality_resolver=resolver)
    group, = grouped
    expected = (1 + sqrt(8)) ** 2 / 2
    assert rows[group][names[0]]["predicted_dloss"] == pytest.approx(expected)
    assert any(c.fmt == names[0] for c in options[group])
    mixed = {Q: names[1], K: names[0]}
    assert any(c.member_formats == mixed for c in options[group]) == (licence == "per_member")
    assert dict(fr.fused_signature_for(names[1], {"body"})) == {"body": "TCQ"}
    assert dict(fr.fused_signature_for(names[1], {"structure", "body"}, structure="dense")) == {"body": "WINDOW"}


@pytest.mark.parametrize("rate_licence", ["per_member", "shared"])
@pytest.mark.parametrize(("field", "shape", "structure"), [
    ("structure", (64, 256), "routed_moe"), ("columns", (64, 512), "dense"), ("rows", (128, 256), "dense"),
    ("columns", None, "dense"),
])
def test_uniform_served_rung_must_share_the_licensed_shape_fields(monkeypatch, field, shape, structure, rate_licence):
    stats, costs, contexts = inputs = tables([Q, K], shapes={K: shape or (64, 256)})
    contexts[K] = replace(contexts[K], structure=structure)
    stats[K]["unit_structure"] = structure
    name = _pr1b_fmt(448)
    resolver = prepare(inputs, [name])
    assert all(resolver.resolve(m, name).source == "second_moment" for m in stats)
    if shape is None:
        for stat in stats.values():
            del stat["in_features"]
    from prismaquant import allocator_solver
    monkeypatch.setattr(allocator_solver, "lane_fused_module_licence",
                        lambda: _pr1b_licence_with(q256=rate_licence, **{field: "shared"}))
    menus = {m: [candidate(name, 10, 0)] for m in stats}
    with pytest.raises(AssertionError, match=rf"fused_module\.{field} is shared"):
        ac.aggregate_fused_siblings(stats, costs, [fr.get_format(name)], menus, PROFILE, quality_resolver=resolver)
    for member in stats:
        menus[member].append(candidate("BF16", 100, 0))
        costs[member]["BF16"] = {"weight_mse": 0.0, "predicted_dloss": 0.0}
    groups, _, options = ac.aggregate_fused_siblings(
        stats, costs, [fr.get_format(name), fr.get_format("BF16")], menus, PROFILE, quality_resolver=resolver)
    group, = groups
    assert [(c.fmt, c.memory_bytes, c.predicted_dloss) for c in options[group]] == [("BF16", 200, 0.0)]


@pytest.mark.parametrize("aggregate", [ac.aggregate_fused_siblings, ac.aggregate_packed_serving_groups])
def test_research_candidate_bytes_cannot_price_a_served_group(aggregate):
    stats, costs, _ = inputs = tables([Q, K], rates=(768, 832, 896))
    spec = fr.get_format(_pr1b_fmt(896))
    menus = ac.build_candidates(stats, costs, [spec], target_profile="research").candidates
    assert all([c.fmt for c in menus[m]] == [spec.name] for m in stats)
    resolver = prepare(inputs, [spec.name])
    with pytest.raises(ValueError, match="different wire structures"):
        aggregate(stats, costs, [spec], menus, PROFILE, quality_resolver=resolver)


def test_packed_group_requires_uncertainty_from_every_member():
    stats, costs, _ = inputs = tables([Q, K], structure="routed_moe")
    names = list(map(_pr1b_fmt, (448, 512)))
    hedge = prepare(inputs, names, z=1)
    assert hedge.resolve(K, names[0]).reason == "ucb_requires_paired_signed_probes"
    specs = [fr.get_format(name) for name in names]
    menus = {m: [candidate(name, 10, 0) for name in names] for m in stats}
    kwargs = dict(pricing_policy=CostPricingPolicy(1.0))
    with pytest.raises(ValueError, match="paired signed probes"):
        ac.aggregate_packed_serving_groups(stats, costs, specs, menus, PROFILE, quality_resolver=hedge, **kwargs)
    measured_menus = {m: [items[1]] for m, items in menus.items()}
    _, rows, options = ac.aggregate_packed_serving_groups(stats, costs, specs, measured_menus, PROFILE,
                                                          quality_resolver=hedge, **kwargs)
    group, = options
    assert rows[group][names[1]] == dict(predicted_dloss=4.5, predicted_dloss_stderr=4.5)
    assert options[group][0].predicted_dloss == 9
    costs[K][names[1]] = _pr1b_signed_row(512, (1, 0), (2, 0), unit=K, shape=(64, 256), seed=43)
    different_draws = prepare(inputs, [names[1]], z=1)
    with pytest.raises(ValueError, match="same coordinates"):
        ac.aggregate_packed_serving_groups(stats, costs, specs, measured_menus, PROFILE,
                                           quality_resolver=different_draws, **kwargs)


def test_511_rungs_per_member_recover_the_three_byte_mixed_winner(monkeypatch):
    members = (Q, K, V)
    stats, costs, _ = inputs = tables(members, rates=(513, 768, 1023), family=T8)
    resolver = prepare(inputs, [T8])
    menus = {}
    expected = dict(zip(members, [_pr1b_fmt(q, T8) for q in (600, 750, 900)], strict=True))
    for member in members:
        names = resolver.names(member)
        assert len(names) == 511
        menus[member] = [candidate(name, 1 if name == expected[member] else 2 if name == _pr1b_fmt(1023, T8) else 100,
                                   resolver.resolve(member, name).row["predicted_dloss"]) for name in names]
    from prismaquant import allocator_solver
    monkeypatch.setattr(allocator_solver, "lane_fused_module_licence", _pr1b_licence_with)
    specs = [SimpleNamespace(name=name) for name in names]
    grouped, _, options = ac.aggregate_fused_siblings(stats, costs, specs, menus, PROFILE, quality_resolver=resolver)
    group, = grouped
    winner, = [c for c in options[group] if c.memory_bytes <= 3]
    assert ac.expand_fused_sibling_assignment({group: winner.fmt}, grouped) == expected
    cell, = [record for key, record in grouped[group]["_tessera_group_menu"].items() if not key.startswith("__")]
    assert cell["surviving_per_role"] == [2, 2, 2]
    assert cell["attempted_extensions"] <= 14


@pytest.mark.parametrize(("witness", "source", "loss"), [
    ("NVFP4", "aura", 1.0), (_pr1b_fmt(416), "canonical_qualified_chord", 1.0),
    ("FP8_SOURCE", "source_passthrough", 0.0), ("FP8_SOURCE", None, 0.0),
    (_pr1b_fmt(512), "joint_aura", 1.0),
])
def test_legacy_loo_accepts_each_non_interpolated_witness(witness, source, loss):
    # The first interpolation is cheaper than the witness. Both lie exactly on its loss.
    cheap, costly = _pr1b_fmt(432), _pr1b_fmt(448)
    rows = {name: {"cost_source": TESSERA_INTERPOLATED_COST_SOURCE} for name in (cheap, costly)}
    if source == "joint_aura":
        # The legacy filter reads the candidate loss even if the row names another unit.
        rows[witness] = _pr1b_signed_row(512, (0, 0), (2, 0), unit=K)
    elif source == "source_passthrough":
        rows[witness] = synthesized_source_passthrough_cost_entry(witness)
    elif source is not None:
        rows[witness] = {"cost_source": source, "output_mse_measured": False}
    menu = [candidate(cheap, 1, loss), candidate(witness, 2, loss), candidate(costly, 3, loss)]
    band = {Q: {T4: {"max_abs_log2_error": 0}}}
    predictions = [menu[0], menu[2]]
    assert ac.drop_census_interpolated_within_loo({Q: predictions}, {Q: rows}, band)[Q] == predictions
    kept = ac.drop_census_interpolated_within_loo({Q: menu}, {Q: rows}, band)
    assert [c.fmt for c in kept[Q]] == [cheap, witness]


@pytest.mark.parametrize("different", ["unit", "format", "shape"])
def test_anchor_must_name_the_unit_format_and_source_shape(different):
    _, costs, _ = inputs = tables([Q])
    costs[Q][_pr1b_fmt(512)] = _pr1b_signed_row(384 if different == "format" else 512, (1, 0), (2, 0),
        unit=K if different == "unit" else Q, shape=(32, 256) if different == "shape" else (64, 256))
    with pytest.raises(ValueError, match=f"{Q}/{_pr1b_fmt(512)}: measured quality differs from the unit, format or source shape"):
        prepare(inputs, [_pr1b_fmt(512)])


def test_overlapping_probe_draws_require_an_explicit_quality_scope():
    _, costs, _ = inputs = tables([Q])
    for rate, weight in ((352, 8), (544, 4), (736, 2)):
        costs[Q][_pr1b_fmt(rate)] = _pr1b_signed_row(rate, (1, 0), (weight, 0), seed=43, unit=Q, shape=(64, 256))
    target = _pr1b_fmt(448)
    resolver = prepare(inputs, [target, _pr1b_fmt(384), _pr1b_fmt(352)])
    assert resolver.resolve(Q, target) == QualityGap(Q, target, "quality", "ambiguous_quality_scope", "")
    # Both draws bracket R448 at their midpoint. Their weight energies differ by a factor of four.
    for anchor, energy in ((384, 8), (352, 32)):
        scope = resolver.resolve(Q, _pr1b_fmt(anchor)).scope
        price = resolver.resolve(Q, target, scope)
        assert price.row["predicted_dloss"] == pytest.approx((1 + sqrt(energy)) ** 2 / 4)


@pytest.mark.parametrize("use_group", [False, True], ids=["candidate", "fused_siblings"])
def test_quality_price_must_match_the_serving_structure(use_group):
    stats, costs, contexts = inputs = tables([Q, K])
    name = _pr1b_fmt(512)
    resolver = prepare(inputs, [name])
    assert resolver.resolve(Q, name).scope.served_structure == "dense"
    contexts[Q] = replace(contexts[Q], structure="routed_moe")
    stats[Q]["unit_structure"] = "routed_moe"
    specs = [fr.get_format(name)]
    with pytest.raises(ValueError, match=f"{Q}: quality price differs from the serving structure"):
        if use_group:
            menus = {m: [candidate(name, 10, 0)] for m in stats}
            ac.aggregate_fused_siblings(stats, costs, specs, menus, PROFILE, quality_resolver=resolver)
        else:
            ac.build_candidates(stats, costs, specs, target_profile="research",
                                context_by_unit=contexts, quality_resolver=resolver)


def test_unadmitted_measured_rung_cannot_fill_an_empty_menu():
    stats, costs, contexts = inputs = tables([Q])
    resolver = prepare(inputs, [_pr1b_fmt(384)])
    name = _pr1b_fmt(512)
    assert name in costs[Q] and resolver.names(Q) == (_pr1b_fmt(384),)
    with pytest.raises(ValueError) as exc:
        ac.build_candidates(stats, costs, [fr.get_format(name)], target_profile="research",
                            context_by_unit=contexts, quality_resolver=resolver)
    assert str(exc.value) == f"{Q}: no eligible quality price ({name}: rung_not_admitted)"


def test_packed_members_with_disjoint_prices_cannot_fall_back_to_individual_rows():
    stats, costs, _ = inputs = tables([Q, K], structure="routed_moe")
    costs[K] = tables([K], rates=(640, 768, 896), structure="routed_moe")[1][K]
    names = [_pr1b_fmt(512), _pr1b_fmt(768)]
    resolver = prepare(inputs, names)
    assert (resolver.names(Q), resolver.names(K)) == ((names[0],), (names[1],))
    menus = {m: [candidate(name, 10, 0) for name in names] for m in stats}
    with pytest.raises(ValueError, match="packed: packed group has no common eligible quality price"):
        ac.aggregate_packed_serving_groups(stats, costs, [fr.get_format(n) for n in names], menus, PROFILE,
                                           quality_resolver=resolver)


@pytest.mark.parametrize("rate", [448, 512], ids=["derived", "measured"])
def test_calibrated_gain_cannot_rescale_a_scoped_price(rate):
    stats, costs, contexts = inputs = tables([Q])
    name = _pr1b_fmt(rate)
    resolver = prepare(inputs, [name])
    with pytest.raises(ValueError, match="joint AURA refuses calibrated gain"):
        ac.build_candidates(stats, costs, [fr.get_format(name)], target_profile="research",
                            context_by_unit=contexts, calibrated_gains={name: 2}, quality_resolver=resolver)


@pytest.mark.parametrize("consumer", [ac.build_candidates, ac.aggregate_fused_siblings, ac.aggregate_packed_serving_groups])
@pytest.mark.parametrize(("fit_z", "policy_z"), [(0, 1), (1, 0), (1, 2)])
def test_all_price_consumers_refuse_different_ucb_multipliers(consumer, fit_z, policy_z):
    stats, costs, contexts = inputs = tables([Q, K])
    name = _pr1b_fmt(512)
    resolver = prepare(inputs, [name], z=fit_z)
    specs = [fr.get_format(name)]
    menus = {m: [candidate(name, 10, 0)] for m in stats}
    kwargs = (dict(target_profile="research", context_by_unit=contexts) if consumer is ac.build_candidates
              else dict(candidates=menus, profile=PROFILE))
    with pytest.raises(ValueError, match=f"quality resolver ucb_z={fit_z} differs from pricing policy ucb_z={policy_z}"):
        consumer(stats, costs, specs, pricing_policy=CostPricingPolicy(policy_z), quality_resolver=resolver, **kwargs)


def test_paired_fused_trade_prices_all_four_assignments_or_refuses_the_extension_limit(monkeypatch):
    from prismaquant import allocator_solver

    monkeypatch.setattr(allocator_solver, "lane_fused_module_licence", _pr1b_licence_with)
    stats, costs, contexts = inputs = tables([Q, K])
    low, high = _pr1b_fmt(384), _pr1b_fmt(512)
    for unit, totals in ((Q, (1, 3)), (K, (3, 1))):
        costs[unit] = {name: _pr1b_signed_row(rate, (0, 0), signed, unit=unit, shape=(64, 256))
                       for name, rate, signed in ((low, 384, totals), (high, 512, (1, 1)))}
    specs = [fr.get_format(low), fr.get_format(high)]
    kwargs = dict(pricing_policy=CostPricingPolicy(2), quality_resolver=prepare(inputs, [low, high], z=2))
    menus = ac.build_candidates(stats, costs, specs, target_profile="research", context_by_unit=contexts,
                                defer_menu_reduction=stats, **kwargs).candidates
    profile = SimpleNamespace(fused_sibling_group=PROFILE.fused_sibling_group)
    kwargs["baseline_assignment"] = {Q: high, K: high}

    # Two choices for the first member and four full pairs require six extensions.
    monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", 5)
    with pytest.raises(ValueError, match="search_limit") as exc:
        ac.aggregate_fused_siblings(stats, costs, specs, menus, profile, **kwargs)
    assert "'attempted_count': 6" in str(exc.value) and "'max_extensions': 5" in str(exc.value)
    monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", 6)
    groups, costs_by_group, options = ac.aggregate_fused_siblings(stats, costs, specs, menus, profile, **kwargs)
    group, = groups
    # Each mixed pair has probe losses 1 and 5. The baseline has 1 on both probes.
    # Both-low has 5 on both probes because the two members' deviations cancel.
    expected = {(high, high): (1, 0, 1), (low, low): (5, 0, 5),
                (low, high): (3, 2, 7), (high, low): (3, 2, 7)}
    seen = set()
    for option in options[group]:
        assignment = ac.expand_fused_sibling_assignment({group: option.fmt}, groups)
        pair = assignment[Q], assignment[K]
        trade = costs_by_group[group][option.fmt]["paired_rate_trade"]
        assert (trade["candidate_point_cost"], trade["paired_standard_error"], option.predicted_dloss) == expected[pair]
        seen.add(pair)
    assert seen == expected.keys()


def test_quality_resolver_keeps_attested_two_term_anchors_and_interpolates(monkeypatch):
    from hashlib import sha256
    import json

    import torch

    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.joint_aura import SignedJointProjectionLease, activation_identity
    from prismaquant.joint_served_activation import ROW_TERM_BINDINGS_KEY, row_term_bindings
    from prismaquant.production_weight_cache import _cb_cache_tensor_identity
    from tessera_runtime_contract_v72_fixtures import BUILDS, FIXTURE, IMAGE, PLATFORM

    rates = (768, 1024, 1280)
    inputs = tables([Q], rates=rates, family=T8)
    _stats, costs, _contexts = inputs
    bases = [_pr1b_fmt(q, T8) for q in rates]
    names = [candidate_format(fmt, FP8_T2) for fmt in bases]
    t2 = names[1]
    interior = candidate_format(_pr1b_fmt(896, T8), FP8_T2)
    original = costs[Q][bases[1]]
    probe = original["probe_identity"]

    def publish(operator, components):
        return make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
                                    signed_components=components)

    relabeled = deepcopy(original["joint_operator_identity"])
    relabeled["format"] = t2
    relabeled["activation"].update(activation_contract=FP8_T2, input_global_scale=None)
    costs[Q][t2] = publish(relabeled, original["signed_components_per_probe"])
    with pytest.raises(ValueError, match="row_terms_v1 activation provenance"):
        prepare(inputs, [t2])

    raw = FIXTURE.read_bytes()
    table = trc._parse_activation_quantizers(json.loads(raw), str(FIXTURE))
    monkeypatch.setattr(trc, "packaged_activation_quantizers", lambda: (sha256(raw).hexdigest(), table))
    scopes = {FP8_T2: dict(platform=PLATFORM, executing_image=IMAGE, kernel_build=BUILDS[FP8_T2])}
    bindings = row_term_bindings({Q: names}, scopes)
    relabeled["activation"]["row_terms_v1"] = bindings[FP8_T2]
    assert relabeled["activation"]["activation_max_abs"] == 2.0
    costs[Q][t2] = publish(relabeled, original["signed_components_per_probe"])
    with pytest.raises(ValueError, match="T2 activation identity differs"):
        prepare(inputs, [t2])

    maxima = {ROW_TERM_BINDINGS_KEY: bindings}
    layer = torch.nn.Linear(256, 64, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, 2] = 2
    x = torch.zeros(1, 256)
    x[0, :3] = torch.tensor([448., 432., 426.])
    deltas = {}
    for fmt, weight_projection in zip(names, (4., 2., 1.), strict=True):
        delta = torch.zeros_like(layer.weight)
        delta[0, 0] = weight_projection / 448
        deltas[Q, fmt] = delta
    specs = {fmt: fr.get_format(fmt) for fmt in names}
    components = {fmt: [] for fmt in names}
    with SignedJointProjectionLease({Q: layer}, {Q: specs}, deltas,
                                    activation_max_abs=maxima) as lease:
        for column in (0, 1):
            lease.begin_probe()
            layer(x)[0, column].backward()
            signed = lease.finish_probe()
            for fmt in names:
                components[fmt].append(signed[Q, fmt])
    for fmt in names:
        operator = dict(original["joint_operator_identity"], format=fmt,
            source_weight=_cb_cache_tensor_identity(layer.weight),
            rendered_weight=_cb_cache_tensor_identity(layer.weight + deltas[Q, fmt]),
            activation=activation_identity(specs[fmt], maxima, Q))
        assert operator["activation"]["activation_max_abs"] is None
        costs[Q][fmt] = publish(operator, components[fmt])

    # Term zero maps 426 to 416. Term one adds E4M3FN code 288 at scale 16/448.
    dq = torch.tensor(416 + 288 * (16 / 448)).item()
    activation = 2 * (dq - 426)
    assert components[t2][0]["activation"] == pytest.approx(activation)
    resolver = prepare(inputs, [t2, interior])
    price = resolver.resolve(Q, t2)
    assert price.row["predicted_dloss"] == pytest.approx((activation + 2) ** 2 / 4)
    assert is_measured_witness(price)
    prediction = resolver.resolve(Q, interior)
    assert getattr(prediction, "source", None) == "second_moment", prediction
    assert prediction.row["predicted_dloss"] == pytest.approx((activation + sqrt(8)) ** 2 / 4)
    assert not is_measured_witness(prediction)

    row = costs[Q][t2]
    operator = deepcopy(row["joint_operator_identity"])
    operator["activation"]["activation_max_abs"] = 2.0
    costs[Q][t2] = publish(operator, components[t2])
    with pytest.raises(ValueError, match="T2 activation identity differs"):
        prepare(inputs, [t2])
    costs[Q][t2] = dict(row, input_global_scale=1.0)
    with pytest.raises(ValueError, match="dynamic activation has a donor-scale policy or static scale"):
        prepare(inputs, [t2])
    operator = dict(row["joint_operator_identity"], served_activation_policy={"source": "donor"})
    costs[Q][t2] = publish(operator, components[t2])
    with pytest.raises(ValueError, match="dynamic activation has a donor-scale policy or static scale"):
        prepare(inputs, [t2])


def test_menu_allowability_refuses_t1_timing_for_t2():
    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.tessera_menu import _admission_runtime, _route_admission

    base = _pr1b_fmt(1024, T8)
    t2 = candidate_format(base, FP8_T2)
    runtime = _admission_runtime()
    for measured, eligible in (("W8A8", False), (FP8_T2, True)):
        owner = SimpleNamespace(format=T8, kernel_build={"activation_contract": measured},
                                refusal=lambda q, *, scope: "" if q == 1024 else "not measured")
        verdict = _route_admission(t2, runtime, allowability=owner, require_allowability=True)
        assert verdict.measured_allowable is eligible


@pytest.mark.parametrize("tp_degree", [1, 2])
def test_allocator_scopes_candidates_to_the_cost_world(tmp_path, monkeypatch, tp_degree):
    import json
    import pickle
    from functools import partial

    from safetensors.torch import save_file
    import torch
    from prismaquant import allocator
    from prismaquant.layer_config import load_assignment
    from prismaquant.rung_allowability import RungAllowability, V3_SCHEMA

    family = T8
    geometry = SimpleNamespace(_table={"schema": V3_SCHEMA}, format=family)
    owner = SimpleNamespace(
        format=family, scoped=True, provenance=lambda: {},
        scope_for_unit=partial(RungAllowability.scope_for_unit, geometry),
        chord_cost=lambda fmt, *, unit, costs, fallback: fallback,
        refusal=lambda rung, *, scope: "" if (scope["rows"], scope["columns"]) == (64, 128)
        else "unmeasured rank-local geometry",
    )
    monkeypatch.setattr(lane, "allocation_rung_allowability", lambda _: {family: owner})
    unit = "model.layers.0.mlp.down_proj"
    fmt = f"{family}_R1024"
    model, probe, costs, recipe = (tmp_path / name for name in ("model", "probe", "costs", "recipe.json"))
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": True,
    }))
    save_file({unit + ".weight": torch.zeros((64, 256), dtype=torch.bfloat16)}, model / "model.safetensors")
    probe.write_bytes(pickle.dumps({"meta": {"model": str(model)}, "stats": {unit: {
        "in_features": 256, "out_features": 64, "n_params": 16384, "h_trace": 1.0,
        "router_path": None, "expert_id": None,
    }}}))
    row = _pr1b_signed_row(1024, (1, 0), (2, 0), family=family, unit=unit, shape=(64, 256))
    costs.write_bytes(pickle.dumps({"provenance": {
        "tp_degree": tp_degree, "cost_mode": "aura", "joint_activation": True,
        "cost_currency": JOINT_CURRENCY,
    }, "formats": [fmt], "costs": {unit: {fmt: row}}}))
    image = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    argv = ["--probe", str(probe), "--costs", str(costs), "--layer-config", str(recipe),
            "--pareto-csv", str(tmp_path / "pareto.csv"), "--target-bits", "16",
            "--target-profile", "research", "--tessera-platform", "sm_121",
            "--tessera-residency", "resident", "--tessera-execution-mode", "eager",
            "--tessera-runtime-image", image]
    if tp_degree == 1:
        with pytest.raises(ValueError, match="no serving-eligible"):
            allocator.main(argv)
        assert not recipe.exists()
    else:
        allocator.main(argv)
        assert load_assignment(recipe) == {unit: fmt}
        metadata = json.loads(recipe.read_text())["__prismaquant__"]
        assert metadata["tessera_serving_scope"]["tp_degree"] == 2
