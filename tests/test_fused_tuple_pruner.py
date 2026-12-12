"""Exact whole-tuple oracles for sparse bindings, lane prices and refusal budgets."""

from dataclasses import replace
from itertools import product
from operator import and_
from random import Random

import pytest

from prismaquant.fused_tuple_pruner import (
    MeasuredTuplePrice, RoleAlternative, SharingKeys, compose_enumerated_domain, compose_factorized_domain,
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


def test_measured_role_payload_reuses_the_locally_dominated_six_byte_role():
    x = [alt("x", q, loss, 3*q) for q, loss in ((1, 2), (2, 1))]
    y = [alt("y", q, loss, q) for q, loss in ((3, 3), (4, 1), (5, 0))]
    pairs = [(x[0], y[1]), (x[1], y[0]), (x[1], y[2])]
    prices, roles = [], {}
    for left, right in pairs:
        size = left.wire_bytes + right.wire_bytes
        binding = binding_for({"x": left.fmt, "y": right.fmt})
        prices.append(MeasuredTuplePrice(binding, size, (size,), (1, 1)))
        roles[tuple(binding.member_formats.items())] = left, right

    def solve(sharing):
        result = compose_enumerated_domain("xy", {"x": x, "y": y}, prices, phases=PHASES,
                                           preserve_sharing_keys=sharing)
        rows = {c.wire_bytes: c for c in result.tuples}
        refs = [min(197 + c.loss for c in rows.values() if c.resident_bytes[0] <= cap) for cap in (9, 11)]
        assert refs == [200, 198]
        menus = [[c for c in rows.values() if c.resident_bytes[0] <= cap and 200*(197+c.loss) <= 201*ref]
                 for cap, ref in zip((9, 11), refs)]
        best = min((sum(a.wire_bytes for a in set(roles[first.assignment] + roles[last.assignment])),
                    first.wire_bytes, last.wire_bytes) for first, last in product(*menus)
                   if all(a.q256 <= b.q256 for a, b in zip(roles[first.assignment], roles[last.assignment])))
        return {size: 197 + c.loss for size, c in rows.items()}, best

    assert solve(False) == ({7: 200, 11: 198}, (18, 7, 11))
    assert solve(True) == ({7: 200, 9: 201, 11: 198}, (14, 9, 11))


def test_sharing_scope_protects_expanded_roles_prefixes_and_repriced_completions():
    members = {r: [replace(alt(r, q, q, q), expanded_assignment=((r+".gate", str(q)), (r+".up", str(q))))
                   for q in (1, 2)] for r in ROLES}
    kwargs = dict(remaining_key=lambda *_: (), complete_vector=lambda assignment, vector: vector)
    expected = {tuple(sorted((r+suffix, q) for r, q in zip(ROLES, path) for suffix in (".gate", ".up")))
                for path in product("12", repeat=3)}
    with RoleAlternative.sharing_scope(True):
        result = factor(members, max_dominance_checks=0, max_extensions=14, **kwargs)
        assert {c.assignment for c in result.tuples} == expected
        refused = factor(members, max_extensions=13, **kwargs)
        assert refused.status == "search_limit" and not refused.tuples
    winner, = factor(members, **kwargs).tuples
    assert winner.loss == 3


def test_sharing_ties_require_a_subset_and_interchangeable_transitions():
    base = SharingKeys((("F", 1),), 1, frozenset({0, 1}), frozenset("x"))
    profiles = {"z": base, "a": replace(base, keys=frozenset("xy"), eligible=frozenset({0})),
                "b": replace(base, keys=frozenset("y")), "c": replace(base, eligible=frozenset({2})),
                "d": replace(base, rates=(("F", 2),)), "e": replace(base, wire_rank=2),
                "f": replace(base, rates=(("G", 1),))}
    options = [replace(alt("r", p.rates[0][1], 0, 1), fmt=name) for name, p in profiles.items()]
    for menu in (options, options[::-1]):
        result = factor({"r": menu}, preserve_sharing_keys=lambda a: profiles[a[0][1]])
        assert [c.assignment[0][1] for c in result.tuples] == list("bdefzc")
    limited = factor({"r": options}, preserve_sharing_keys=lambda a: profiles[a[0][1]], max_dominance_checks=0)
    assert limited.status == "search_limit" and not limited.tuples


def test_fewer_openings_cannot_offset_a_local_cost_or_missing_role_rate():
    narrow = SharingKeys((("F", 1),), None, frozenset({0}), frozenset("x"))
    wide = replace(narrow, keys=frozenset("xy"))
    a = alt("r", 1, 1, 1)
    b = replace(a, fmt="alias")
    profiles = {a.fmt: narrow, b.fmt: wide}
    for costly in (replace(a, loss=2), replace(a, wire_bytes=2), replace(a, resident_bytes=(3, 5)),
                   replace(a, latency_deltas=(0, 1))):
        result = factor({"r": [costly, b]}, preserve_sharing_keys=lambda row: profiles[row[0][1]])
        assert {c.assignment for c in result.tuples} == {(("r", a.fmt),), (("r", b.fmt),)}
    invalid = factor({"r": [a], "s": [alt("s", 1, 1, 1)]}, preserve_sharing_keys=lambda _: narrow)
    assert invalid.status == "coverage_error" and not invalid.tuples


@pytest.mark.parametrize("order", ["total", "family"])
@pytest.mark.parametrize("seed", [None, 17, 41, 83, 311])
def test_four_release_two_block_minimum_unique_bytes(order, seed):
    """One CPU worker. Keep at most 2,500 paths under 8 MiB and stream their product."""
    rng = Random(seed or 0)
    releases = range(4)
    fees = {"shared": 6}
    witness = "BDBC" if order == "family" else "BBCC"

    def block(i):
        # E uses B's rates and an extra physical object. D permits family re-entry.
        rates = dict(A=(1, 4), B=(2, 3), C=(2, 5), D=(1, 1), E=(2, 3))
        members = {"x": [], "y": []}
        prices, profiles, costs = [], {}, {}
        for name, (x, y) in rates.items():
            family = "G" if name == "D" else "F"
            keys = ["shared" if x == 2 else (i, family, "x", x), (i, family, "y", y)]
            for k, size in zip(keys, (3*x, y)):
                fees.setdefault(k, size if seed is None else rng.randrange(1, 9))
            eligible = frozenset(m for m in releases if name == witness[m] or seed is None or rng.randrange(2))
            if name == "E":
                keys.append((i, "extra"))
                fees[i, "extra"] = 1
                eligible = profiles["B"].eligible
                loss, size = costs["B"]
            elif seed is None:
                loss, size = dict(A=3, B=4, C=1, D=6)[name], 3*x+y
            else:
                loss, size = rng.randrange(1, 10), rng.randrange(3) + 3*x+y
            wire = sum(fees[k] for k in keys)
            costs[name] = loss, size
            profiles[name] = SharingKeys(((family, x), (family, y)), None, eligible, frozenset(keys))
            for r, q in zip(members, (x, y)):
                members[r].append(replace(alt(r, q, loss if r == "x" else 0, 0), fmt=name))
            prices.append(MeasuredTuplePrice(binding_for(dict.fromkeys(members, name)), wire, (size,), (1, 1)))
        if order == "total":
            for rank, name in enumerate(sorted(rates, key=lambda n: (costs[n][1], n))):
                profiles[name] = replace(profiles[name], wire_rank=rank)
        result = compose_enumerated_domain("xy", members, prices, phases=PHASES,
                                           preserve_sharing_keys=lambda a: profiles[a[0][1]])
        kept = {c.assignment[0][1] for c in result.tuples}
        assert kept == set("ABCD" if order == "family" else "ABCDE")

        def paths(names):
            for path in product(*[[n for n in names if m in profiles[n].eligible] for m in releases]):
                rows = [profiles[n] for n in path]
                if order == "total" and any(a.wire_rank > b.wire_rank for a, b in zip(rows, rows[1:])):
                    continue
                if any(f == g and q > t for m, a in enumerate(rows) for b in rows[m+1:]
                       for (f, q), (g, t) in zip(a.rates, b.rates)):
                    continue
                yield tuple(costs[n] for n in path), set.union(*(set(r.keys) for r in rows))
        return costs, list(paths(rates)), list(paths(sorted(kept)))

    left, right = block(0), block(1)
    caps = [tuple(a+b for a, b in zip(left[0][n], right[0][n])) for n in witness]

    def optimum(index):
        return min(sum(fees[k] for k in ka | kb) for (a, ka), (b, kb) in product(left[index], right[index])
                   if all(x+y <= limit for u, v, cap in zip(a, b, caps) for x, y, limit in zip(u, v, cap)))
    assert optimum(1) == optimum(2)
