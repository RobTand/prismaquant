"""Exact whole-tuple oracles for sparse bindings, lane prices and refusal budgets."""

from dataclasses import replace
from itertools import product
from operator import and_
from random import Random

import pytest

from prismaquant.fused_tuple_pruner import (
    MeasuredTuplePrice, RoleAlternative, compose_enumerated_domain, compose_factorized_domain,
)
from prismaquant.measured_runtime_prices import RuntimeBinding


ROLES = ("q_proj", "k_proj", "v_proj")
PHASES = ("prefill", "decode")


def alt(role, q, loss, wire, *, delta=(0, 0), resident=(3, 4), key=(), state=True):
    return RoleAlternative(role, f"TESSERA_BF16_K1_R{q}", q, loss, wire, resident, delta, key, state)


def factor(members, **kwargs):
    options = dict(lane="native", phases=PHASES, base_ticks=(40, 20),
                   initial_state=True, combine_state=and_, admits_state=bool)
    return compose_factorized_domain("qkv", members, **{**options, **kwargs})


def roster_511():
    menus = {}
    for role, best, wire, loss in zip(ROLES, (600, 750, 900), (5, 4, 3), (8, 5, 3)):
        menus[role] = [alt(role, q, 0, wire) if q == best else
                       alt(role, q, loss, 1) if q == 513 else
                       alt(role, q, loss + q, 10 + q, delta=(2, 1))
                       for q in range(513, 1024)]
    return menus


def binding_for(formats, lane="native"):
    return RuntimeBinding(formats, {r: "a" * 64 for r in formats}, {r: (64, 128) for r in formats}, lane)


def test_sparse_511_menus_visit_only_the_twelve_admitted_whole_bindings():
    members = roster_511()
    def sparse():
        for i in range(12):
            formats = {r: members[r][i].fmt for r in ROLES}
            if i == 11:
                formats["v_proj"] = "excluded"
            yield MeasuredTuplePrice(binding_for(formats), 1000 + i, (2000, 3000), (51 - i, 20 + i))

    result = compose_enumerated_domain("qkv", members, sparse(), phases=PHASES)
    assert result.status == "complete" and result.attempted_extensions == 12
    assert result.surviving_per_role == (511, 511, 511)
    assert len(result.tuples) == 11
    for i, candidate in enumerate(sorted(result.tuples, key=lambda c: c.wire_bytes)):
        assert candidate.assignment == tuple(sorted((r, members[r][i].fmt) for r in ROLES))
        assert candidate.loss == sum(members[r][i].loss for r in ROLES)
        assert candidate.wire_bytes == 1000 + i and candidate.resident_bytes == (2000, 3000)
        assert candidate.phase_ticks == (51 - i, 20 + i)
        assert (candidate.lane, candidate.provenance) == ("native", "measured_whole_tuple")


def test_role_pruning_recovers_the_mixed_winner_at_511_rungs_per_role():
    result = factor(roster_511())
    assert result.status == "complete" and result.surviving_per_role == (2, 2, 2)
    assert result.attempted_extensions == 14
    # Nine bytes buy q and v. Buying k and v leaves loss 8. Buying q and k costs 10 bytes.
    winner = min((c for c in result.tuples if c.wire_bytes <= 9), key=lambda c: c.loss)
    assert dict(winner.assignment) == {r: f"TESSERA_BF16_K1_R{q}" for r, q in zip(ROLES, (600, 513, 900))}
    assert (winner.loss, winner.wire_bytes, winner.phase_ticks, winner.resident_bytes) == (5, 9, (40, 20), (9, 12))
    assert winner.provenance == "lane_additive_fused_v1"


def test_a_single_role_switch_survives_both_per_role_and_partial_pruning():
    v, q, k = "v_proj", "q_proj", "k_proj"
    members = {v: [alt(v, 900, 3, 5), alt(v, 901, 2, 4, state=False)],
               q: [alt(q, 768, 0, 2)], k: [alt(k, 768, 0, 2)]}
    native = factor(members, base_ticks=(7, 3))
    fallback = factor(members, lane="triton", base_ticks=(95, 40), admits_state=lambda state: not state)
    assert native.surviving_per_role == fallback.surviving_per_role == (2, 1, 1)
    fast, = native.tuples
    small, = fallback.tuples
    assert (fast.lane, fast.phase_ticks, fast.loss, fast.wire_bytes) == ("native", (7, 3), 3, 9)
    assert (small.lane, small.phase_ticks, small.loss, small.wire_bytes) == ("triton", (95, 40), 2, 8)
    assert dict(fast.assignment)[v].endswith("900") and dict(small.assignment)[v].endswith("901")


def test_resolved_shared_key_prunes_only_after_the_matching_role_joins():
    q, k, v = ROLES
    members = {q: [alt(q, 600, 0, 1, key=("A",)), alt(q, 700, 2, 1, key=("B",))],
               k: [alt(k, 600, 3, 1, key=("A",)), alt(k, 700, 0, 1, key=("B",))],
               v: [alt(v, 800, 0, 1)]}

    def shared_key(prefix, role_key, remaining):
        if k in remaining:
            return role_key
        if remaining and prefix != role_key:
            return None
        return ()  # q and k now agree. The shared field has no downstream cost.

    result = factor(members, remaining_key=shared_key, max_extensions=7)
    winner, = result.tuples
    assert result.attempted_extensions == 2 + 4 + 1 and result.status == "complete"
    assert (winner.loss, dict(winner.assignment)) == (2, {q: members[q][1].fmt, k: members[k][1].fmt, v: members[v][0].fmt})


@pytest.mark.parametrize(("width", "budget"), [(20, 5000), (511, None)])
def test_oversized_frontier_refuses_before_visiting_the_next_role(width, budget):
    # Distinct radix digits keep every prefix on a loss/wire tradeoff.
    members = {role: [alt(role, 513 + i, i * scale, (width - i) * scale) for i in range(width)]
               for role, scale in zip(ROLES, (width * width, width, 1))}
    def no_complete_tuple(_state):
        pytest.fail("the extension limit must be checked before any final tuple")
    result = factor(members, admits_state=no_complete_tuple, **({} if budget is None else {"max_extensions": budget}))
    total = width + width**2 + width**3
    assert result.status == "search_limit" and result.tuples == ()
    assert result.attempted_extensions == total and result.surviving_per_role == (width,) * 3
    assert result.refusal_detail == dict(group_name="qkv", role="v_proj", attempted_count=total,
                                         surviving_per_role=(width,) * 3, max_extensions=budget or 8_000_000)


def test_coplanar_511_rung_roles_stop_during_the_dominance_scan():
    width, budget = 511, 37
    q, k, v = ROLES
    members = {q: [alt(q, 513 + i, i, width - i, resident=(0,)) for i in range(width)],
               k: [alt(k, 513 + i, i, 0, resident=(width - i,)) for i in range(width)],
               v: [alt(v, 513 + i, i, width - i, resident=(0,)) for i in range(width)]}
    # At the second role all width**2 vectors are distinct and sum to 2 * width.
    for _ in range(2):
        visited = 0

        def check_prefix(prefix, key, remaining):
            nonlocal visited
            visited += 1
            assert remaining, "the scan must stop before the final role"
            assert visited <= 2 * width + 64, "the scan visited the wide prefix after exhausting its budget"
            return ()

        result = factor(members, remaining_key=check_prefix, max_dominance_checks=budget)
        assert result.status == "search_limit" and result.tuples == ()
        assert result.refusal_detail == dict(group_name="qkv", role=k, attempted_count=width + width**2,
                                             surviving_per_role=(width,) * 3, dominance_checks=budget,
                                             max_dominance_checks=budget)
        members = {role: menu[::-1] for role, menu in members.items()}


def test_each_scan_spends_the_same_group_budget_and_can_use_the_last_comparison():
    q = ROLES[0]
    low, dominated = (alt(q, 512, 1, 1), alt(q, 513, 2, 2))
    members = {q: [low, dominated]}
    prices = [MeasuredTuplePrice(binding_for({q: a.fmt}), a.wire_bytes, (7,), (3, 4)) for a in members[q]]
    for compose in (lambda n: factor(members, max_dominance_checks=n),
                    lambda n: compose_enumerated_domain("qkv", members, prices, phases=PHASES,
                                                        max_dominance_checks=n)):
        refusal = compose(0)
        assert refusal.status == "search_limit" and refusal.refusal_detail["dominance_checks"] == 0
        assert [c.assignment for c in compose(1).tuples] == [((q, low.fmt),)]
    # Each role costs one comparison even before the prefix fold starts.
    k = ROLES[1]
    members[k] = [replace(a, role=k) for a in members[q]]
    refusal = factor(members, max_dominance_checks=1)
    assert refusal.refusal_detail["role"] == k and refusal.attempted_extensions == 0
    assert refusal.surviving_per_role == (1,)


def test_cumulative_budget_includes_previous_roles_and_admits_exact_limit():
    members = {r: [alt(r, 512, 1, 1)] for r in ROLES}
    assert factor(members, max_extensions=2).attempted_extensions == 3
    assert factor(members, max_extensions=2).status == "search_limit"
    assert factor(members, max_extensions=3).status == "complete"


def test_canonical_choice_on_exact_ties_and_exact_integer_comparisons():
    big = 2**60
    q, k = ROLES[:2]
    menu = [alt(q, 900, big, 3), alt(q, 700, big, 3), alt(q, 600, big + 1, 3)]
    for alternatives in (menu, list(reversed(menu))):
        winner, = factor({q: alternatives, k: [alt(k, 512, 1, 2)]}).tuples
        assert (winner.loss, dict(winner.assignment)[q]) == (big + 1, menu[1].fmt)
    protected = replace(menu[2], continuation_key=("different exit",))
    assert len(factor({q: [*menu, replace(protected, fmt="distinct")]}).tuples) == 2


@pytest.mark.parametrize(("base", "delta"), [(None, (0, 0)), ((1,), (0, 0)), ((1, 1), (0,)),
                                            ((1, 1), (False, 0)), ((1, 1), (1.5, 0))])
def test_incomplete_or_inexact_phase_prices_refuse_before_pruning(base, delta):
    q = ROLES[0]
    result = factor({q: [alt(q, 500, 1, 1), alt(q, 600, 99, 99, delta=delta)]}, base_ticks=base)
    assert result.status == "coverage_error" and result.tuples == ()
    assert result.attempted_extensions == 0 and "decode" in result.refusal_detail["reason"]


def test_whole_tuple_timing_is_required_even_with_complete_member_deltas():
    q = ROLES[0]
    option = alt(q, 512, 1, 2)
    price = MeasuredTuplePrice(binding_for({q: option.fmt}), 2, (3, 4), (7,))
    result = compose_enumerated_domain("qkv", {q: [option]}, [price], phases=PHASES)
    assert result.status == "coverage_error" and result.attempted_extensions == 1


def test_enumerated_group_reports_empty_and_illegal_binding_rosters():
    q = ROLES[0]
    members = {q: [alt(q, 512, 1, 1)]}
    empty = compose_enumerated_domain("qkv", members, [], phases=PHASES)
    assert empty.status == "coverage_error" and empty.refusal_detail["reason"] == "no_bindings"
    prices = [MeasuredTuplePrice(binding_for(formats), 12, (1,), (1, 2))
              for formats in ({q: "excluded"}, {"other": members[q][0].fmt})]
    result = compose_enumerated_domain("qkv", members, prices, phases=PHASES)
    assert result.status == "coverage_error" and result.tuples == ()
    assert result.refusal_detail == dict(reason="no_legal_tuple",
                                         skipped={"binding_roles_mismatch": 1, "member_format_not_admitted": 1})


def test_factorized_group_reports_rejected_lane_states_and_illegal_joins():
    q = ROLES[0]
    members = {q: [alt(q, 512, 1, 1, state=False), alt(q, 513, 1, 1, key=("other",))]}
    result = factor(members, remaining_key=lambda prefix, key, remaining: None if key else ())
    assert result.status == "coverage_error" and result.tuples == ()
    assert result.refusal_detail == dict(reason="no_legal_tuple", role=q, lane="native",
                                         skipped={"lane_state_rejected": 1, "illegal_continuation": 1})
    rejected = factor(members, admits_state=lambda _: False)
    assert rejected.status == "coverage_error" and rejected.refusal_detail["skipped"] == {"lane_state_rejected": 2}


@pytest.mark.parametrize("seed", [9, 113, 733])
def test_seeded_small_frontier_matches_every_exhaustive_integer_tuple(seed):
    rng = Random(seed)
    shared_sum, final_state = rng.randrange(3), rng.randrange(2)
    carry_role = rng.choice((0, 1))
    bucket_count = rng.choice((2, 3))
    menus = {r: [alt(r, 512 + i, rng.randrange(5), rng.randrange(5),
                     resident=(rng.randrange(4), rng.randrange(4)),
                     delta=(rng.randrange(-3, 3), rng.randrange(-3, 3)),
                     key=(rng.randrange(3),), state=rng.randrange(2)) for i in range(6)] for r in ROLES}

    def remaining_key(prefix, key, remaining):
        if len(remaining) == 2:
            return key
        if remaining:
            return (prefix, key)[carry_role] if (prefix[0] + key[0]) % 3 == shared_sum else None
        return ((prefix[0] + key[0]) % bucket_count,)

    by_bucket = {}
    for choices in product(*menus.values()):
        keys = [a.continuation_key[0] for a in choices]
        if (keys[0] + keys[1]) % 3 != shared_sum or sum(a.lane_predicate_state for a in choices) % 2 != final_state:
            continue
        bucket = (keys[carry_role] + keys[2]) % bucket_count
        assignment = tuple(sorted((a.role, a.fmt) for a in choices))
        loss, wire = sum(a.loss for a in choices), sum(a.wire_bytes for a in choices)
        ranks = tuple(map(sum, zip(*(a.resident_bytes for a in choices))))
        ticks = tuple(map(sum, zip((40, 20), *(a.latency_deltas for a in choices))))
        vector = (loss, wire, *ranks, *ticks)
        by_vector = by_bucket.setdefault(bucket, {})
        by_vector[vector] = min(assignment, by_vector.get(vector, assignment))
    assert len(by_bucket) > 1
    expected = {(v, a) for bucket in by_bucket.values() for v, a in bucket.items()
                if not any(other != v and all(x <= y for x, y in zip(other, v)) for other in bucket)}
    result = factor(menus, initial_state=0, combine_state=int.__xor__,
                    admits_state=lambda state: state == final_state, remaining_key=remaining_key)
    actual = {((c.loss, c.wire_bytes, *c.resident_bytes, *c.phase_ticks), c.assignment) for c in result.tuples}
    assert result.status == "complete" and actual == expected and len(actual) == len(result.tuples)
