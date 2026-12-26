"""Package 14: ordered maps, evidence read-ahead and the sorted rank inversion give the results and refusals of the serial code.

The process maps live here: PQ #1294 lets only ``io_engine`` make pools in the package. No test reads a clock."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from fractions import Fraction
from functools import partial
import multiprocessing
import random
from threading import Barrier
from types import SimpleNamespace

import pytest

from prismaquant import pact_campaign_control as control, pact_release_master as release, pact_v2_binder as binder
from prismaquant import pact_stage2_affine as affine, pact_v2_mixed_domain as mixed
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.fused_tuple_pruner import RoleAlternative, _sharing_mode
from prismaquant.pact_continuous_surface import Choice, water_fill
from prismaquant.pact_frontier_acquisition import propose
from prismaquant.pact_release_master import ReleaseMaster
from prismaquant.pact_release_schedule import share_releases, verified_release_rows
from prismaquant.pact_release_sharing import ReleaseBlock, ReleaseOption
from prismaquant.select_validated_frontier import _rank, _surrogate_pairs, worst_rank_inversion
from tests.pact_mixed_fixtures import dense_case, dense_catalog, dense_times, routed_case, routed_catalog_and_times, seal
from tests.parallel_fixtures import historical_releases, one_block_schedule, reversed_map, thread_map
from tests.pact_v2_fixtures import BF, D, WIDE, build_menu_case, pin

THREADS = {"serial": map, "one": partial(thread_map, 1), "two": partial(thread_map, 2), "all": partial(thread_map, 8),
           "reversed": reversed_map}


@pytest.fixture(scope="module")
def processes():
    """Maps over one, two and four spawned workers: each input and result crosses a process boundary."""
    pools = {}

    def ordered(n, fn, items):
        if n not in pools:
            pools[n] = ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))
        return list(pools[n].map(fn, items))

    yield {n: partial(ordered, n) for n in (1, 2, 4)}
    for pool in pools.values():
        pool.shutdown()


# ---------------------------------------------------------------------------------------------- rank inversion
def scan_inversion(rows):
    """The full pair scan of ``worst_rank_inversion`` before the sort (71aa1559): ``(gap, i, j)`` in pair positions."""
    paired = _surrogate_pairs(rows)[0]
    if len(paired) < 3:
        return None
    sur, kl = (_rank([p[k] for p in paired]) for k in (1, 2))
    worst, worst_gap = None, 0.0
    for i in range(len(paired)):
        for j in range(i + 1, len(paired)):
            a, b = sur[i] - sur[j], kl[i] - kl[j]
            if a == 0.0 or b == 0.0 or (a > 0) == (b > 0):
                continue
            if abs(b) > worst_gap:
                worst_gap, worst = abs(b), (paired[i][0], paired[j][0])
    return worst and (worst_gap, *worst)


def reported(rows):
    result = worst_rank_inversion(rows)
    return result and (result["rank_gap"], *sorted(int(result[k]) for k in ("predicted_best_label", "predicted_worse_label")))


def frontier(pairs):
    return [dict(label=str(i), surrogate_loss=s, kl=k) for i, (s, k) in enumerate(pairs)]


def test_rank_inversion_equals_the_full_scan_with_ties_and_equal_gaps():
    rng, ties, found = random.Random(1405), 0, 0
    for _ in range(3000):
        levels = rng.choice((1, 2, 3, 5, 40))
        rows = frontier([(float(rng.randrange(levels)), float(rng.randrange(levels))) for _ in range(rng.randrange(14))])
        expected = scan_inversion(rows)
        assert reported(rows) == expected, rows
        if expected:
            found += 1
            sur, kl = (_rank([r[k] for r in rows]) for k in ("surrogate_loss", "kl"))
            ties += sum((sur[i] - sur[j]) * (kl[i] - kl[j]) < 0 and abs(kl[i] - kl[j]) == expected[0]
                        for i in range(len(rows)) for j in range(i)) > 1
    assert found > 1000 and ties > 500  # Many cases must have more than one pair at the largest gap.


@pytest.mark.parametrize("pairs, expected", [
    ([(1., 1.), (1., 9.), (1., 5.)], None),  # One surrogate rank: no order to invert.
    ([(1., 5.), (2., 5.), (3., 5.)], None),  # One KL rank.
    ([(1., 1.), (2., 2.), (3., 3.)], None),
    ([(3., 1.), (1., 9.), (2., 9.), (3., 1.)], (2.0, 0, 1)),  # Four pairs at one gap: the first pair in row order.
    ([(2., 0.), (1., 5.), (1., 5.), (2., 0.), (0., 1.)], (3.0, 0, 1)),
    ([(1., 9.), (1., 1.), (2., 5.)], (1.0, 0, 2)),  # The larger gap (0, 1) is a surrogate tie.
])
def test_rank_inversion_cases(pairs, expected):
    assert scan_inversion(frontier(pairs)) == reported(frontier(pairs)) == expected


def test_rank_inversion_skips_unusable_rows_and_mixed_bases():
    rows = frontier([(1., 3.), (float("nan"), 0.), (2., 2.), (3., 1.), (None, 9.)])
    assert reported(rows) == scan_inversion(rows) == (2.0, 0, 3)
    assert worst_rank_inversion([dict(r, surrogate_basis=i % 2) for i, r in enumerate(rows)]) is None


# --------------------------------------------------------------------------------------------- release master
def random_release(seed, **maps):
    """Four blocks and three rank-pair caps that bind. One wire is shared by all blocks."""
    rng, blocks, payload = random.Random(seed), {}, {"table": 7}
    for b in range(4):
        menu = []
        for q in range(1, 5):
            key = f"{b}/{q}"
            payload[key] = 10 * q + rng.randrange(9)
            keys = (key, "table") if b % 2 else (key,)
            rates = (("A", q),) * len(keys)
            menu.append(ReleaseOption(f"f{q}", rates, keys, (q + rng.randrange(2), 2 * q + rng.randrange(2)),
                                      Fraction(rng.randrange(1, 60), 7 * q)))
        blocks[f"b{b}"] = ReleaseBlock((tuple(menu),) * 3)
    return ReleaseMaster(blocks, payload, [(12, 21), (14, 26), (18, 34)], [(1, 1)] * 3, fixed_payload=11, **maps)


@pytest.mark.parametrize("options", [dict(alpha=".3"), dict(gamma=2), dict(alpha=".3", pin_flagship=True)])
@pytest.mark.parametrize("seed", range(3))
def test_release_reports_do_not_depend_on_the_maps(processes, seed, options):
    serial = random_release(seed)
    expected, references = serial.solve(**options), serial.independent()
    for run in (*THREADS.values(), *processes.values()):
        master = random_release(seed, cap_map=run, block_map=run)
        assert master.independent() == references
        assert codec.encoded(master.solve(**options)) == codec.encoded(expected)


def test_the_historical_five_caps_keep_their_exact_replay(processes):
    serial, parallel = historical_releases(), historical_releases()
    parallel.cap_map = parallel.block_map = processes[2]
    assert codec.encoded(parallel.solve()) == codec.encoded(serial.solve())


def test_shared_releases_replay_flagship_union_and_the_refusal_of_a_changed_row(processes):
    schedule, catalog, plan, members = one_block_schedule([(3, 1, 1152, 5), (2, 4, 1088, 4), (1, 9, 1024, 3)])
    policy = dict(budgets=[dict(resident_bytes=2), dict(resident_bytes=3)], alpha=".1")
    args = dict(members=members, frames={})
    expected = share_releases(policy, schedule, catalog, plan, **args)
    for run in (THREADS["reversed"], processes[4]):
        report = share_releases(policy, schedule, catalog, plan, **args, cap_map=run, block_map=run)
        assert codec.encoded(report) == codec.encoded(expected)
        rows = verified_release_rows(policy, report, schedule, catalog, plan, **args, cap_map=run)
        assert rows == verified_release_rows(policy, expected, schedule, catalog, plan, **args)
        damaged = deepcopy(report)
        damaged["releases"][0]["b2_exact"] = "0"
        with pytest.raises(ValueError, match="hard-cap replay"):
            verified_release_rows(policy, damaged, schedule, catalog, plan, **args, cap_map=run)


def test_a_block_task_keeps_the_preference_for_encoded_wires():
    """Two options tie at each price. The block must take the wire that is encoded, from only its own part of that set."""
    menu = tuple(ReleaseOption(f, ((f, 1),), (f,), (1,), Fraction(3)) for f in "ab")
    paths = []

    def price(fn, tasks):
        for task in tasks:
            block, *rest = task
            assert rest[3] == {"b"}
            column = fn(task)
            assert column == fn((block, *rest[:3], frozenset("bz"), *rest[4:]))  # The whole set gives the same column.
            assert fn((block, *rest[:3], set(), *rest[4:]))[1] == ("a",)
            paths.append(column[1])
            yield column

    master = ReleaseMaster({"t": ReleaseBlock((menu,))}, dict(a=5, b=5), [2], [0], encoded="b", block_map=price)
    master.encoded = frozenset("bz")  # Another block owns z.
    master.solve()
    assert set(paths) == {("b",)}


def test_a_solve_with_default_threads_does_not_break_the_release_master():
    """HiGHS keeps the scheduler of a thread. The latency solve sizes that of a new thread with default threads; at 71aa1559
    the next ``threads=1`` solve on the thread ended with 'HiGHS Status 0: Not Set'."""
    choices = [Choice({"a": "lo"}, 2., 1, 1.), Choice({"a": "hi"}, 1., 2, 1.)]

    def after_default_solve(_):
        assert water_fill({"a": choices}, 1, latency_budget_ms=1)["a"] == choices[0]
        return codec.encoded(random_release(0).solve(alpha=".3"))

    assert thread_map(1, after_default_solve, [0]) == [codec.encoded(random_release(0).solve(alpha=".3"))]


def test_caps_refuse_in_release_order():
    """The first and the last cap have no assignment. Each map must report the first, also if the last ends sooner."""
    menu = tuple(ReleaseOption(f"f{n}", (("A", n),), (f"k{n}",), (n,), Fraction(1, n)) for n in (5, 6))
    for name, run in THREADS.items():
        seen = []

        def spy(task, solve=release._independent_picks):
            try:
                return solve(task)
            except ValueError as error:
                seen.append(task[1])
                raise type(error)(f"cap {task[1]}") from error

        master = ReleaseMaster({"b": ReleaseBlock((menu,) * 3)}, {"k5": 1, "k6": 1}, [4, 9, 3], [0] * 3,
                               cap_map=lambda fn, tasks, run=run: run(spy, tasks))
        with pytest.raises(ValueError, match=r"cap \(4,\)"):
            master.independent()
        assert name != "reversed" or seen[0] == (3,)


# ------------------------------------------------------------------------------------------- budget incumbents
def _campaign(seed=5):
    rng, formats = random.Random(seed), [f"{BF}_R{q}" for q in (512, 640, 768)]
    units = [f"u{i}" for i in range(5)]
    legal = {u: dict(layer=i, choices=[dict(assignment={u: f}, resident_bytes=(n + 1) * (i + 2), latency_ms=n + 1)
                                       for n, f in enumerate(formats)]) for i, u in enumerate(units)}
    observations = {u: {f: dict(b2=float(rng.randrange(1, 90) // (n + 1))) for n, f in enumerate(formats)} for u in units}
    return observations, legal, {(u, f) for u in units for f in formats}


def test_proposals_do_not_depend_on_the_budget_map(processes):
    observations, legal, wires = _campaign()
    budgets = [dict(resident_bytes=n) for n in (24, 31, 40, 60)] + [dict(resident_bytes=19), dict(resident_bytes=40, isolated_latency_ms=9)]
    expected = propose(observations, legal, budgets, wires)
    assert [r["assignment"] is None for r in expected["releases"]] == [False] * 4 + [True, False]
    for run in (*THREADS.values(), *processes.values()):
        assert codec.encoded(propose(observations, legal, budgets, wires, ordered_map=run)) == codec.encoded(expected)


@pytest.mark.parametrize("name", THREADS)
def test_a_budget_refuses_at_its_turn(monkeypatch, name):
    """Budget 1 has a wrong fixed charge and budgets 0 and 2 fail in the solver. The first in budget order must refuse."""
    observations, legal, wires = _campaign()
    monkeypatch.setattr("prismaquant.pact_frontier_acquisition.water_fill",
                        lambda known, cap, **_: (_ for _ in ()).throw(ValueError(f"solver at {cap}")))
    budgets = [dict(resident_bytes=30), dict(resident_bytes=31, fixed_bytes=1), dict(resident_bytes=32)]
    run = partial(propose, observations, legal, inventory=wires, ordered_map=THREADS[name])
    with pytest.raises(ValueError, match="solver at 30"):
        run(budgets=budgets)
    with pytest.raises(ValueError, match="fixed resident charge"):
        run(budgets=budgets[1:])


# --------------------------------------------------------------------------------------------- menus and cases
def _same_menus(left, right):
    assert left == right  # Dataclass equality: exact loss and duration tokens, option order, admitted formats.
    for a, b in zip(left, right, strict=True):
        assert [(o.loss, dict(o.phase_ms), list(o.assignment.items()), o.resident_bytes, o.wire_bytes) for o in a.options] == [
            (o.loss, dict(o.phase_ms), list(o.assignment.items()), o.resident_bytes, o.wire_bytes) for o in b.options]
        assert a.tuple_extensions == b.tuple_extensions


@pytest.mark.parametrize("roles", [("gate", "up"), ("q", "k", "v")])
def test_dense_menus_do_not_depend_on_the_map(tmp_path, processes, roles):
    raw, uses, losses, blobs = dense_case(tmp_path, roles)
    receipt, _ = seal(tmp_path, raw)
    use, = uses
    spec = mixed.DenseMixedSpec(roles)
    args = (spec, receipt, use.module, use.members, receipt.scope.operators[use.operator].alias, losses,
            dense_catalog(uses, blobs), blobs, dense_times(uses))
    expected = mixed.compose_spec_menus(*args)
    assert len(expected[0].options) > 1
    for run in (*THREADS.values(), *processes.values()):
        _same_menus(mixed.compose_spec_menus(*args, ordered_map=run), expected)


@pytest.mark.parametrize("granularity", ["per_projection", "per_expert"])
def test_routed_menus_do_not_depend_on_the_map(tmp_path, processes, granularity):
    receipt, _, uses, losses, blobs, _ = routed_case(tmp_path, BF, 2, granularity == "per_expert")
    frames, times = routed_catalog_and_times(receipt, uses, blobs)
    use, = uses
    args = (mixed.RoutedMixedSpec(granularity), receipt, use.module, use.members,
            receipt.scope.operators[use.operator].alias, losses, frames, blobs, times)
    expected = mixed.compose_spec_menus(*args)
    assert expected[0].options
    for run in (*THREADS.values(), *processes.values()):
        _same_menus(mixed.compose_spec_menus(*args, ordered_map=run), expected)


def test_each_scope_gets_the_sharing_policy_of_the_builder_and_scopes_never_nest_a_map(monkeypatch):
    """Two format scopes: the map runs the scopes and each scope runs its options in turn. One scope: the reverse."""
    seen = []

    def compose(receipt, uses, *args, ordered_map, **options):
        seen.append((uses[0].operator, _sharing_mode(False), ordered_map))
        return uses[0].operator

    monkeypatch.setattr(mixed, "compose_routed_moe_mixed_options", compose)
    ops = {key: SimpleNamespace(modules=("m",), alias="a", rank=0, structure="dense", format_scope=("family", key, "act"))
           for key in "xy"}
    run = partial(thread_map, 2)
    for keys in ("xy", "x"):
        receipt = SimpleNamespace(scope=SimpleNamespace(operators={k: ops[k] for k in keys}),
                                  fused_models=[SimpleNamespace(operator=k, kind="routed_class_additive_v1") for k in keys])
        with RoleAlternative.sharing_scope(True):
            menus = mixed.compose_spec_menus(mixed.RoutedMixedSpec("per_expert"), receipt, "m", ("r",), "a", {}, {}, {}, {},
                                             ordered_map=run)
        assert menus == tuple(keys)
        assert sorted(seen, key=lambda row: row[0]) == [(k, True, run if keys == "x" else map) for k in keys]
        seen.clear()
    assert _sharing_mode(False) is False


def test_schedule_blocks_and_batched_cases_do_not_depend_on_the_map(tmp_path, processes):
    menu = build_menu_case(tmp_path)
    inputs = menu.inputs()
    cases = [inputs | dict(caps=binder.replace(WIDE, latency_ms=cap)) for cap in ("0.135", "0.2", None)]
    expected = [codec.encoded(d) for d in binder.solve_and_publish_batch_v2(cases)]
    assert expected == [codec.encoded(binder.solve_and_publish_v2(**case)) for case in cases]
    schedule = binder.PhysicalSchedule.read(inputs["schedule"])
    for run in (*THREADS.values(), *processes.values()):
        assert binder.PhysicalSchedule.read(inputs["schedule"], ordered_map=run) == schedule
        assert [codec.encoded(d) for d in binder.solve_and_publish_batch_v2(cases, ordered_map=run)] == expected


def test_threads_keep_the_shared_plan_of_a_replay_cache(tmp_path, monkeypatch):
    menu = build_menu_case(tmp_path)
    inputs = menu.inputs()
    scope = pin(tmp_path, "scope", inputs["expected_scope"])
    cached = inputs | dict(expected_scope=scope, replay_cache=binder.ReplayBindingCache(inputs["receipt"], inputs["schedule"], scope))
    cases = [cached | dict(caps=binder.replace(WIDE, latency_ms=cap)) for cap in ("0.135", "0.2", "0.3")]
    plans, solve = [], binder.solve_pact_v2_batch
    monkeypatch.setattr(binder, "solve_pact_v2_batch", lambda items, **kw: plans.append({id(p.plan) for p, *_ in items}) or solve(items, **kw))
    expected = [codec.encoded(d) for d in binder.solve_and_publish_batch_v2(cases)]
    for run in THREADS.values():
        assert [codec.encoded(d) for d in binder.solve_and_publish_batch_v2(cases, ordered_map=run)] == expected
    assert {len(p) for p in plans} == {1}  # One engine run for all cases.
    bad = [cases[0], cases[1] | dict(objective="first"), cases[2] | dict(objective="last")]
    for run in THREADS.values():
        with pytest.raises(ValueError, match="objective or goal: first"):
            binder.solve_and_publish_batch_v2(bad, ordered_map=run)


# ------------------------------------------------------------------------------------------- frozen evidence
def test_read_ahead_keeps_order_and_raises_at_the_turn_of_the_pin():
    reads = Counter()

    def read(key):
        reads[key] += 1
        if key.startswith("bad"):
            raise OSError(key)
        return key.upper()

    groups = [["a", "b"], ["bad1", "c"], ["d"], ["e"], ["f", "bad2"], ["g"]]
    walked = []
    with affine.read_ahead(read, groups) as takes:
        for group, take in zip(groups, takes):
            for i, key in enumerate(group):
                if key.startswith("bad"):
                    with pytest.raises(OSError, match=key):
                        take(i)
                else:
                    walked.append(take(i))
    assert walked == list("ABCDEFG") and set(reads.values()) == {1} and len(reads) == 9


def test_read_ahead_holds_at_most_one_window_and_stops_with_its_caller():
    reads = []
    with pytest.raises(KeyError), affine.read_ahead(reads.append, ([i] for i in range(40))) as takes:
        next(takes)(0)
        raise KeyError
    assert set(reads) <= set(range(affine.PIN_READERS))


def test_both_checkpoints_of_a_control_hash_at_the_same_time_and_the_candidate_refuses_first(tmp_path, monkeypatch):
    """The barrier opens only if the two digests overlap. Both arms are wrong, so a serial walk names the candidate."""
    pytest.importorskip("tessera.uniform_control")
    meet, seen = Barrier(2), []

    def digest(path):
        meet.wait(60)
        seen.append(path.name)
        return "observed"

    class Weights(dict):
        def __init__(self, name):
            super().__init__(weight_content_sha256="recorded")
            self.name = name

        def __getitem__(self, key):
            asked.append(self.name)
            return super().__getitem__(key)

    asked = []
    monkeypatch.setattr(control, "require_spark_host", lambda: None)
    monkeypatch.setattr(control, "served_weight_digest", digest)
    monkeypatch.setattr(control, "read_pin", lambda *_: dict(control={}))
    arms = dict(p=dict(kind="pact", artifact=Weights("candidate")), u=dict(kind="uniform", artifact=Weights("control")))
    spec = dict(control="u", candidate_dir="one", control_dir="two", control_plan_report={})
    with pytest.raises(ValueError, match="shipcard checkpoint differs"):
        control.fill_control(spec, tmp_path, tmp_path / "out", "p", arms)
    assert sorted(seen) == ["one", "two"] and asked == ["candidate"] and not (tmp_path / "out").exists()


def test_an_arm_snapshot_defers_the_refusal_of_its_census(tmp_path):
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_select import _read_arm

    census = write(tmp_path, "arm/census.json", codec.encoded(dict(resident_bytes=4)))
    arm = dict(arm_name="x", resident=dict(census, path="census.json"))
    good = write(tmp_path, "arm/good.json", codec.encoded(arm))
    assert _read_arm((tmp_path, dict(good, path="arm/good.json"))) == (arm, dict(resident_bytes=4))
    stale = write(tmp_path, "arm/stale.json", codec.encoded(arm | dict(resident=dict(arm["resident"], sha256="0" * 64))))
    read, error = _read_arm((tmp_path, dict(stale, path="arm/stale.json")))
    assert read["arm_name"] == "x" and isinstance(error, ValueError)
    with pytest.raises(ValueError):
        _read_arm((tmp_path, dict(stale, path="arm/stale.json", sha256="1" * 64)))
