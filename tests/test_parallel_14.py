"""Package 14: ordered maps, evidence read-ahead and the sorted rank inversion give the results and refusals of the serial code.

The process maps live here: PQ #1294 lets only ``io_engine`` make pools in the package. No test reads a clock."""
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import copy
from copy import deepcopy
import dataclasses
from fractions import Fraction
from functools import partial
import gzip
import json
import multiprocessing
from pathlib import Path
import pickle
import random
import subprocess
import sys
from threading import Barrier, Event
from types import MappingProxyType, SimpleNamespace

import pytest

from prismaquant import pact_campaign_control as control, pact_release_master as release, pact_v2_binder as binder, pact_v2_block as block
from prismaquant import pact_stage2_affine as affine, pact_v2_mixed_domain as mixed
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.fused_tuple_pruner import RoleAlternative, _sharing_mode
from prismaquant.pact_campaign_roles import format_lane
from prismaquant.pact_continuous_surface import Choice, water_fill
from prismaquant.pact_frontier_acquisition import propose
from prismaquant.pact_release_master import ReleaseMaster
from prismaquant.pact_release_schedule import share_releases, verified_release_rows
from prismaquant.pact_release_sharing import ReleaseBlock, ReleaseOption
from prismaquant.pact_v2_block import MapTask, checked_map
from prismaquant.select_validated_frontier import _rank, _surrogate_pairs, worst_rank_inversion
from tests.pact_mixed_fixtures import dense_case, dense_catalog, dense_times, routed_case, routed_catalog_and_times, seal
from tests.pact_v2_fixtures import BF, D, WIDE, build_menu_case, pin

def thread_map(workers, fn, items):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def reversed_map(fn, items, exits=None):
    """Start all items together and make each one end after the item that follows it. Return the results in order.

    ``exits`` gets the position of each item as it ends."""
    items = list(items)
    if not items:
        return []
    start, ended = Barrier(len(items)), [Event() for _ in items]

    def run(i):
        start.wait(60)
        try:
            return fn(items[i])
        finally:
            assert i + 1 == len(items) or ended[i + 1].wait(60)
            if exits is not None:
                exits.append(i)
            ended[i].set()

    with ThreadPoolExecutor(len(items)) as pool:
        futures = [pool.submit(run, i) for i in range(len(items))]
        return [f.result() for f in futures]


def historical_releases():
    """The recorded five-cap Blackwell release problem of 232 blocks."""
    source = json.loads(gzip.decompress(Path("tests/fixtures/pact_v86_blackwell_block_prices.json.gz").read_bytes()))
    blocks, payload = {}, {}
    for name, entries in source["blocks"].items():
        menu = []
        for fmt, size, loss in entries:
            family, _, q = format_lane(fmt)
            key = f"{name}/{fmt}"
            payload[key] = source["wire_bytes"][name][fmt]
            menu.append(ReleaseOption(fmt, ((family, q),), (key,), (size,), Fraction(loss)))
        blocks[name] = ReleaseBlock((tuple(menu),) * 5)
    return ReleaseMaster(blocks, payload, [n * 10**9 for n in (16, 20, 24, 28, 32)], [source["fixed_resident"]] * 5,
                         fixed_payload=source["fixed_source_bytes_total"])


def one_block_schedule(rows):
    """``(schedule, catalog, plan, members)`` of one block from ``(resident bytes, loss, rate, wire bytes)`` rows."""
    options, catalog = [], {}
    for size, loss, rate, wire in rows:
        fmt, digest = f"TESSERA_E4M3_K1_R{rate}", bytes_sha256hex(bytes([rate % 251]) * wire)
        catalog[fmt] = {"w": dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=wire)}
        options.append(dict(operators=[dict(module="b")], assignment={"w": fmt}, resident_bytes=[size], wire_bytes=wire, loss=loss))
    return (dict(scope_digest="e" * 64, blocks=[options], fixed_resident=[0], fixed_wire=0), catalog,
            dict(fixed_source_bytes={}), dict(b=["w"]))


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
        assert verified_release_rows(policy, report, schedule, catalog, plan, **args) == verified_release_rows(
            policy, expected, schedule, catalog, plan, **args)
        damaged = deepcopy(report)
        damaged["releases"][0]["b2_exact"] = "0"
        with pytest.raises(ValueError, match="hard-cap replay"):
            verified_release_rows(policy, damaged, schedule, catalog, plan, **args)


def test_a_block_task_keeps_the_preference_for_encoded_wires():
    """Two options tie at each price. The block must take the wire that is encoded, from only its own part of that set."""
    menu = tuple(ReleaseOption(f, ((f, 1),), (f,), (1,), Fraction(3)) for f in "ab")
    paths = []

    def price(fn, tasks):
        for task in tasks:
            block_column, (block, *rest) = task.payload
            assert rest[3] == {"b"}
            column = block_column((block, *rest))
            assert column == block_column((block, *rest[:3], frozenset("bz"), *rest[4:]))  # The whole set gives the same column.
            assert block_column((block, *rest[:3], set(), *rest[4:]))[1] == ("a",)
            paths.append(column[1])
            yield fn(task)

    master = ReleaseMaster({"t": ReleaseBlock((menu,))}, dict(a=5, b=5), [2], [0], encoded="b", block_map=price)
    master.encoded = frozenset("bz")  # Another block owns z.
    master.solve()
    assert set(paths) == {("b",)}


def test_a_latency_solve_does_not_break_the_release_master():
    """HiGHS keeps the scheduler of a thread. The latency solve used to select the default thread count; at 71aa1559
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
        exits = []

        def spy(task, solve=block._answer):
            try:
                return solve(task)
            except ValueError as error:
                raise type(error)(f"cap {task.identity}") from error

        run = partial(reversed_map, exits=exits) if name == "reversed" else run
        master = ReleaseMaster({"b": ReleaseBlock((menu,) * 3)}, {"k5": 1, "k6": 1}, [4, 9, 3], [0] * 3,
                               cap_map=lambda fn, tasks, run=run: run(spy, tasks))
        with pytest.raises(ValueError, match=r"cap \(4,\)"):
            master.independent()
        assert name != "reversed" or exits == [2, 1, 0]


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
    """Budgets 0 and 2 fail in the solver: the first in budget order must refuse. A malformed budget refuses before any solve."""
    observations, legal, wires = _campaign()
    monkeypatch.setattr("prismaquant.pact_frontier_acquisition.water_fill",
                        lambda known, cap, **_: (_ for _ in ()).throw(ValueError(f"solver at {cap}")))
    budgets = [dict(resident_bytes=30), dict(resident_bytes=32)]
    run = partial(propose, observations, legal, inventory=wires, ordered_map=THREADS[name])
    with pytest.raises(ValueError, match="solver at 30"):
        run(budgets=budgets)
    with pytest.raises(ValueError, match="fixed resident charge"):
        run(budgets=[*budgets, dict(resident_bytes=31, fixed_bytes=1)])


@pytest.mark.parametrize("name", ["serial", "two"])
@pytest.mark.parametrize("budgets, message", [
    ([dict(resident_bytes=-1), dict(resident_bytes=40)], "invalid release cap"),
    ([dict(resident_bytes=40), dict(resident_bytes=-1)], "invalid release cap"),
    ([dict(resident_bytes=40, fixed_bytes=999), dict(resident_bytes=None)], "fixed resident charge"),
    ([dict(resident_bytes=40, fixed_bytes=999), {}], "fixed resident charge"),
    ([dict(resident_bytes=None), dict(resident_bytes=40, fixed_bytes=999)], "invalid release cap"),
    ([{}, dict(resident_bytes=40)], "invalid release cap"),
    ([dict(resident_bytes=40), dict(resident_bytes=True)], "invalid release cap"),
])
def test_the_first_malformed_budget_refuses_before_any_solve(monkeypatch, name, budgets, message):
    observations, legal, wires = _campaign()
    solved = []
    monkeypatch.setattr("prismaquant.pact_frontier_acquisition.water_fill", lambda known, cap, **_: solved.append(cap))
    with pytest.raises(ValueError, match=message):
        propose(observations, legal, budgets, wires, ordered_map=THREADS[name])
    assert not solved


def test_a_cap_of_the_sharing_policy_is_checked_too():
    observations, legal, wires = _campaign()
    with pytest.raises(ValueError, match="invalid release cap"):
        propose(observations, legal, [dict(resident_bytes=40)], wires, release_sharing=dict(budgets=[dict(resident_bytes=-1)]))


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


class Weights(dict):
    """The artifact of an arm. ``asked`` gets its name when the control reads its recorded digest."""
    def __init__(self, name, asked):
        super().__init__(weight_content_sha256="recorded")
        self.name, self.asked = name, asked

    def __getitem__(self, key):
        self.asked.append(self.name)
        return super().__getitem__(key)


@pytest.fixture
def fill(tmp_path, monkeypatch):
    """``fill(digest)`` runs ``fill_control`` with that hash of a checkpoint and gives the arms whose record was read."""
    pytest.importorskip("tessera.uniform_control")
    monkeypatch.setattr(control, "require_spark_host", lambda: None)
    monkeypatch.setattr(control, "read_pin", lambda *_: dict(control={}))

    def run(digest):
        asked = []
        monkeypatch.setattr(control, "served_weight_digest", digest)
        arms = dict(p=dict(kind="pact", artifact=Weights("candidate", asked)), u=dict(kind="uniform", artifact=Weights("control", asked)))
        spec = dict(control="u", candidate_dir="one", control_dir="two", control_plan_report={})
        with pytest.raises(ValueError, match="shipcard checkpoint differs"):
            control.fill_control(spec, tmp_path, tmp_path / "out", "p", arms)
        assert not (tmp_path / "out").exists()
        return asked
    return run


@pytest.mark.parametrize("budget, shares", [(2, [1, 1]), (5, [3, 2]), (8, [4, 4])])
def test_both_checkpoints_of_a_control_hash_together_within_one_thread_budget(fill, monkeypatch, budget, shares):
    """The barrier opens only if the two digests overlap. Both arms are wrong, so a serial walk names the candidate."""
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", str(budget))
    meet, seen = Barrier(2), {}

    def digest(path, threads=None):
        seen[path.name] = threads
        meet.wait(60)
        return "observed"

    assert fill(digest) == ["candidate"] and [seen["one"], seen["two"]] == shares


def test_one_thread_hashes_the_checkpoints_in_turn(fill, monkeypatch):
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "1")
    seen = []
    assert fill(lambda path, threads=None: seen.append((path.name, threads)) or "observed") == ["candidate"]
    assert seen == [("one", None)]  # The candidate refuses before the control is read.


def test_a_refused_candidate_does_not_wait_for_the_control_hash(fill, monkeypatch):
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "2")
    entered, release, ended = Event(), Event(), Event()

    def digest(path, threads=None):
        if path.name == "two":
            entered.set()
            release.wait(20)
            ended.set()
        else:
            assert entered.wait(60)
        return "observed"

    try:
        assert fill(digest) == ["candidate"] and not ended.is_set()
    finally:
        release.set()
    assert ended.wait(60)


def test_the_share_of_a_hash_reaches_the_engine(tmp_path, monkeypatch):
    from prismaquant import shipcard, shipcard_rs

    calls = []
    monkeypatch.setattr(control, "require_spark_host", lambda: None)
    monkeypatch.setattr(shipcard_rs, "shipcard_engine", lambda: "engine")
    monkeypatch.setattr(shipcard_rs, "run_shipcard", lambda *args, **options: calls.append((args, options)) or dict(files={}))
    (tmp_path / "a.safetensors").touch()
    assert control.served_weight_digest(tmp_path, 3) == control.served_weight_digest(tmp_path)
    (args, options), whole = calls
    assert options.pop("threads") == 3 and (args, options) == whole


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


# ---------------------------------------------------------------------------------------------------- faulty maps
def _late(fn, items):
    list(map(fn, items))
    raise OSError("late")


def _cut(fn, items):
    items.pop()
    return list(map(fn, items))


FAULTS = dict(cut=_cut, duplicate=lambda fn, items: (lambda r: r[:1] * len(r))(list(map(fn, items))), short=lambda fn, items: list(map(fn, items))[:-1],
              empty=lambda fn, items: [], swapped=lambda fn, items: list(map(fn, items))[::-1],
              extra=lambda fn, items: (lambda r: r + r[-1:])(list(map(fn, items))), none=lambda fn, items: [None for _ in items],
              unrun=lambda fn, items: list(items))


def _refuses(call, faults=FAULTS):
    """Each faulty map refuses, and an error of the map itself passes through."""
    for name in faults:
        with pytest.raises(ValueError, match="too many values" if name == "unrun" else "the ordered map lost"):
            call(FAULTS[name])
    with pytest.raises(OSError, match="late"):
        call(_late)


def _exact_only(fault):
    """A block map that fails in the last, exact pricing pass alone."""
    def run(fn, tasks):
        tasks = list(tasks)
        return FAULTS[fault](fn, tasks) if tasks[0].payload[1][-1] else list(map(fn, tasks))
    return run


def test_faulty_maps_cannot_change_a_release_report():
    _refuses(lambda run: random_release(0, cap_map=run).independent())
    _refuses(lambda run: random_release(0, cap_map=run).solve(pin_flagship=True))
    _refuses(lambda run: random_release(0, block_map=run).solve(alpha=".3"))
    for fault in FAULTS:
        with pytest.raises(ValueError, match="too many values" if fault == "unrun" else "the ordered map lost"):
            random_release(0, block_map=_exact_only(fault)).solve(alpha=".3")


def test_a_short_map_cannot_lower_the_exact_bound():
    """Neon F-14-02: without the check, the exact pass left out a block and the bound fell without a refusal."""
    rows = lambda n, size: ReleaseBlock((tuple([ReleaseOption("f0", (("A", 1),), (f"{n}",), (1,), Fraction(1))]),))
    blocks, payload = dict(a=rows("a", 1), b=rows("b", 1)), dict(a=100, b=450)
    assert ReleaseMaster(blocks, payload, [9], [0]).solve()["pricing_lower_bound"] == 550
    with pytest.raises(ValueError, match="the ordered map lost"):
        ReleaseMaster(blocks, payload, [9], [0], block_map=_exact_only("short")).solve()


def test_a_map_that_remembers_answers_by_position_refuses():
    """The answers of the first pricing pass have the positions of the next pass, but not its identity."""
    memory = {}

    def remember(fn, tasks):
        return [memory.setdefault(i, fn(task)) for i, task in enumerate(tasks)]

    with pytest.raises(ValueError, match="the ordered map lost"):
        random_release(0, block_map=remember).solve(alpha=".3")


def test_a_duplicate_cap_refuses_the_solve_and_the_check_takes_no_map():
    """Astra P1: the duplicate replaced the second optimum, and a check through the same map accepted it."""
    schedule, catalog, plan, members = one_block_schedule([(3, 1, 1152, 5), (2, 4, 1088, 4), (1, 9, 1024, 3)])
    policy, args = dict(budgets=[dict(resident_bytes=2), dict(resident_bytes=3)], alpha=".1"), dict(members=members, frames={})
    report = share_releases(policy, schedule, catalog, plan, **args)
    assert [r["b2_exact"] for r in report["releases"]] == ["4", "1"]
    _refuses(lambda run: share_releases(policy, schedule, catalog, plan, **args, cap_map=run))
    with pytest.raises(TypeError, match="cap_map"):
        verified_release_rows(policy, report, schedule, catalog, plan, **args, cap_map=FAULTS["duplicate"])
    forged = deepcopy(report)
    forged["releases"][1] = dict(forged["releases"][0], cap_by_rank=[3])
    with pytest.raises(ValueError):
        verified_release_rows(policy, forged, schedule, catalog, plan, **args)


def test_faulty_maps_cannot_change_a_schedule_or_a_document(tmp_path):
    inputs = build_menu_case(tmp_path).inputs()
    cases = [inputs | dict(caps=binder.replace(WIDE, latency_ms=cap)) for cap in ("0.135", "0.2", None)]
    blocks = json.loads(Path(inputs["schedule"].path).read_bytes())["blocks"]
    assert len(blocks) > 1
    _refuses(lambda run: binder.PhysicalSchedule.read(inputs["schedule"], ordered_map=run))
    _refuses(lambda run: binder.solve_and_publish_batch_v2(cases, ordered_map=run))


def test_faulty_maps_cannot_change_a_menu(tmp_path):
    raw, uses, losses, blobs = dense_case(tmp_path, ("gate", "up"))
    receipt, _ = seal(tmp_path, raw)
    use, = uses
    alias = receipt.scope.operators[use.operator].alias
    dense = (mixed.DenseMixedSpec(("gate", "up")), receipt, use.module, use.members, alias, losses, dense_catalog(uses, blobs), blobs, dense_times(uses))
    _refuses(lambda run: mixed.compose_spec_menus(*dense, ordered_map=run))


def test_faulty_maps_cannot_drop_a_captured_routed_tuple(tmp_path, monkeypatch):
    receipt, _, uses, losses, blobs, _ = routed_case(tmp_path, BF, 2, True)
    frames, times = routed_catalog_and_times(receipt, uses, blobs)
    use, = uses
    args = (mixed.RoutedMixedSpec("per_expert"), receipt, use.module, use.members, receipt.scope.operators[use.operator].alias, losses, frames, blobs, times)
    sizes = []
    mixed.compose_spec_menus(*args, ordered_map=lambda fn, items: sizes.append(len(items)) or list(map(fn, items)))
    assert sizes[0] >= 1
    _refuses(lambda run: mixed.compose_spec_menus(*args, ordered_map=run), [f for f in FAULTS if sizes[0] > 1 or f not in ("duplicate", "swapped")])


def test_faulty_maps_cannot_change_the_menu_of_a_scope(monkeypatch):
    monkeypatch.setattr(mixed, "compose_routed_moe_mixed_options", lambda receipt, uses, *args, **options: uses[0].operator)
    ops = {key: SimpleNamespace(modules=("m",), alias="a", rank=0, structure="dense", format_scope=("family", key, "act")) for key in "xy"}
    receipt = SimpleNamespace(scope=SimpleNamespace(operators=ops),
                              fused_models=[SimpleNamespace(operator=k, kind="routed_class_additive_v1") for k in "xy"])
    _refuses(lambda run: mixed.compose_spec_menus(mixed.RoutedMixedSpec("per_expert"), receipt, "m", ("r",), "a", {}, {}, {}, {}, ordered_map=run))


def test_faulty_maps_cannot_change_a_proposal():
    """Astra P1: the duplicate gave the second budget the weaker incumbent of the first."""
    observations, legal, wires = _campaign()
    _refuses(lambda run: propose(observations, legal, [dict(resident_bytes=24), dict(resident_bytes=60)], wires, ordered_map=run))


# ---------------------------------------------------------------------------------------- pickling of read-only maps
def _pickling():
    """What Python does with an unrelated read-only map: one line for each operation."""
    @dataclasses.dataclass
    class Holder:
        table: object

    cycle = {}
    cycle["self"] = MappingProxyType(cycle)
    plain, lines = MappingProxyType(dict(a=[1])), []
    for name, call in dict(pickle=lambda: pickle.dumps(plain), copy=lambda: copy.copy(plain), deepcopy=lambda: deepcopy(plain),
                           asdict=lambda: dataclasses.asdict(Holder(plain)), klass=lambda: copy.copy(Holder.__dict__),
                           cycle=lambda: deepcopy(cycle["self"]), cycle_pickle=lambda: pickle.dumps(cycle["self"])).items():
        try:
            lines.append(f"{name}: {type(call()).__name__}")
        except Exception as error:
            lines.append(f"{name}: {type(error).__name__} {error}")
    return lines


def test_the_package_does_not_change_the_pickling_of_read_only_maps():
    """A fresh interpreter answers before and after the import."""
    import inspect

    code = ("import copy, dataclasses, pickle\nfrom copy import deepcopy\nfrom types import MappingProxyType\n" + inspect.getsource(_pickling)
            + "before = _pickling()\nimport prismaquant.pact_release_schedule, prismaquant.pact_v2_binder, prismaquant.pact_v2_mixed_domain\n"
            "assert _pickling() == before, (before, _pickling())\nprint(*before, sep='\\n')\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert len(done.stdout.splitlines()) == 7 and all("TypeError" in line for line in done.stdout.splitlines())


def test_a_task_carries_read_only_maps_and_gives_them_back_read_only():
    inner = MappingProxyType(dict(a=[1]))
    task = MapTask(3, ("k",), (len, dict(outer=MappingProxyType(dict(inner=inner)), again=inner)))
    back = pickle.loads(pickle.dumps(task))
    assert back == task and type(back.payload[1]["outer"]["inner"]) is MappingProxyType
    assert back.payload[1]["again"] is back.payload[1]["outer"]["inner"]  # One object stays one object.
    with pytest.raises(TypeError):
        back.payload[1]["again"]["a"] = 2


def test_a_checked_map_gives_the_results_in_order(processes):
    items = [(f"n{i}", i) for i in range(5)]
    for run in (*THREADS.values(), *processes.values()):
        assert checked_map(run, abs, items) == list(range(5))
    assert checked_map(map, abs, []) == []


# ------------------------------------------------------------------------------------------------ private SciPy name
def test_a_scipy_without_the_private_reset_refuses_the_solve_and_not_the_import(monkeypatch):
    code = ("import sys, types\nimport scipy.optimize\n"
            "sys.modules['scipy.optimize._highspy._core'] = types.ModuleType('moved')\nimport prismaquant.pact_release_master\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for highs in (None, SimpleNamespace()):
        monkeypatch.setattr(release, "_Highs", highs)
        with pytest.raises(RuntimeError, match="no scipy.optimize._highspy._core._Highs.resetGlobalScheduler"):
            random_release(0).solve()


def test_partial_control_submission_cancels_the_accepted_hash(monkeypatch):
    from concurrent.futures import Future
    from prismaquant.io_engine import ENGINE

    first = Future()

    def submit(fn, path, threads):
        if path == "one":
            return first
        raise OSError("second submission")

    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "2")
    monkeypatch.setattr(ENGINE, "submit", submit)
    with pytest.raises(OSError, match="second submission"), control._weight_digests(["one", "two"]):
        pytest.fail("submission succeeded")
    assert first.cancelled()


def _replay():
    answers = []

    def run(fn, tasks):
        if not answers:
            answers.extend(map(fn, tasks))
        return answers

    return run


def test_previous_bind_cannot_attest_a_new_mode_or_receipt(tmp_path):
    inputs = build_menu_case(tmp_path).inputs()
    for override in (dict(mode="invalid-mode"), dict(receipt=None)):
        run = _replay()
        binder.solve_and_publish_batch_v2([inputs], ordered_map=run)
        with pytest.raises(ValueError, match="the ordered map lost"):
            binder.solve_and_publish_batch_v2([inputs | override], ordered_map=run)


def test_old_menu_and_price_answers_refuse_even_at_identical_caps():
    caps, blocks, budgets = _replay(), _replay(), _replay()
    random_release(0, cap_map=caps).independent()
    with pytest.raises(ValueError, match="the ordered map lost"):
        random_release(1, cap_map=caps).independent()
    for seed in (0, 1):
        observations, legal, wires = _campaign(seed)
        if not seed:
            propose(observations, legal, [dict(resident_bytes=60)], wires, ordered_map=budgets)
        else:
            with pytest.raises(ValueError, match="the ordered map lost"):
                propose(observations, legal, [dict(resident_bytes=60)], wires, ordered_map=budgets)

    def first_pass(fn, tasks):
        if not saved:
            saved.extend(blocks(fn, tasks))
            raise OSError("saved prices")
        return saved

    saved = []
    with pytest.raises(OSError, match="saved prices"):
        random_release(0, block_map=first_pass).solve(alpha=".3")
    with pytest.raises(ValueError, match="the ordered map lost"):
        random_release(1, block_map=first_pass).solve(alpha=".3")


def test_all_highs_calls_request_one_thread():
    """One CPU. Parse one module at a time. Include aliases and qualified calls."""
    root = Path(__file__).resolve().parents[1]
    targets = {"milp", "linprog", "LinearConstraint"}
    seen = set()
    for sources in ((root / "prismaquant").rglob("*.py"), (root / "tools").rglob("*.py")):
        for path in sources:
            source = path.read_text()
            if not any(name in source for name in targets):
                continue
            tree = ast.parse(source, filename=str(path))
            aliases = {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                       for a in node.names if a.asname and a.name in targets}
            for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
                f = call.func
                name = f.attr if isinstance(f, ast.Attribute) else aliases.get(f.id, f.id) if isinstance(f, ast.Name) else None
                if name not in targets:
                    continue
                seen.add(name)
                where = f"{path}:{call.lineno}"
                args = {k.arg: k.value for k in call.keywords}
                if name == "LinearConstraint":
                    matrix = call.args[0] if call.args else args["A"]
                    assert isinstance(matrix, (ast.Name, ast.Attribute)) or (
                        isinstance(matrix, ast.Call) and ast.unparse(matrix.func).split(".")[-1] in
                        {"vstack", "csr_matrix", "csc_matrix", "coo_matrix", "tocsr", "tocsc"}), where
                    continue
                assert name != "milp" or "constraints" in args, where  # SciPy creates a dense default.
                options = args.get("options")
                assert isinstance(options, ast.Dict) and all(isinstance(k, ast.Constant) for k in options.keys), where
                threads = dict(zip((k.value for k in options.keys), options.values)).get("threads")
                assert isinstance(threads, ast.Constant) and type(threads.value) is int and threads.value == 1, where
    assert seen == targets


def _highs_cases():
    from prismaquant import pact_campaign_jobs as jobs
    from tests.test_pact_masked_replay import HIGH, LOW, block, schedule
    from tools.pact_masked_replay import masked_replay

    def affine_cover():
        arms, = jobs._affine_cover([dict(a=1, b=2, c=3), dict(a=3, b=2, c=1)], "abc", 4)
        assert arms[0] == ("a", "a") and sorted(arms[1:]) == [("b", "b"), ("c", "c")]
        return arms

    def path_cover():
        assert jobs._path_cover(["edge"], [("a",), ("b",)], set(), 0, 1) == [("a", "b")]

    def latency():
        choices = [Choice({"a": "lo"}, 2., 1, 1.), Choice({"a": "big"}, 1., 2, 1.), Choice({"a": "slow"}, 0., 1, 2.)]
        assert water_fill({"a": choices}, 1, latency_budget_ms=1) == {"a": choices[0]}

    def master():
        menu = tuple(ReleaseOption(f, (("A", n),), (f,), (n,), 3 - n) for n, f in enumerate(("lo", "hi"), 1))
        result = ReleaseMaster({"a": ReleaseBlock((menu,))}, {"lo": 1, "hi": 2}, [1], [0]).solve()
        assert result["releases"][0]["formats"] == {"a": "lo"}

    def replay():
        result = masked_replay(schedule(block("a", (LOW, 1, 2), (HIGH, 2, 1))), [2, 3])
        assert [r["formats"] for r in result["sharing"]["pinned"]["releases"]] == [{"a": LOW}, {"a": HIGH}]

    return affine_cover, path_cover, latency, master, replay


def _check_highs_engines():
    from scipy.optimize._highspy import _core

    engines, highs = [], _core._Highs

    def record():
        engines.append(highs())
        return engines[-1]

    def reset(wait):
        assert not engines, "reset between solves"
        highs.resetGlobalScheduler(wait)

    # Observe the native constructor and reset before any PACT module binds them.
    record.resetGlobalScheduler = reset
    _core._Highs = record
    from tests.test_parallel_14 import _highs_cases

    cases = _highs_cases()
    for solve in (*cases, *reversed(cases)):
        start = len(engines)
        solve()
        models = engines[start:]
        assert {bool(len(m.getLp().integrality_)) for m in models} == ({True} if solve in cases[:3] else {True, False})
        assert all(m.getOptionValue("threads") == (_core.HighsStatus.kOk, 1) for m in models)
        assert all(m.getModelStatus() == _core.HighsModelStatus.kOptimal for m in models)


def test_highs_engines_share_one_width_in_a_fresh_process():
    import inspect

    code = inspect.getsource(_check_highs_engines) + "\n_check_highs_engines()"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr


def test_highs_after_an_unrelated_two_thread_solve():
    from scipy.optimize import linprog

    def first_use(solve):
        assert linprog([1.], options={"threads": 2}).success
        solve()

    for solve in _highs_cases():
        thread_map(1, first_use, [solve])


def test_concurrent_highs_solves_use_only_sparse_constraints(monkeypatch):
    """Four CPUs, under 1 GiB. Check even the constraints that SciPy constructs inside milp."""
    from threading import local
    from scipy.optimize import LinearConstraint
    from scipy.optimize._highspy import _core
    from scipy.sparse import issparse

    init = LinearConstraint.__init__

    def sparse(self, A, *args, **kwargs):
        assert issparse(A), "a dense constraint changes the process warning filter"
        init(self, A, *args, **kwargs)

    start, worker, highs = Barrier(4, timeout=60), local(), _core._Highs

    def engine():
        if worker.first:
            worker.first = False
            start.wait()  # All four workers must reach the real solver wrapper together.
        return highs()

    def run(solve):
        worker.first = True
        start.wait()
        return solve()

    monkeypatch.setattr(LinearConstraint, "__init__", sparse)
    affine_cover, path_cover, latency, master, replay = _highs_cases()
    expected = affine_cover()
    with ThreadPoolExecutor(4) as pool:
        # Each new worker must first reset its own scheduler while the other solvers are idle.
        assert list(pool.map(run, (affine_cover, path_cover, latency, master))) == [expected, None, None, None]
        monkeypatch.setattr(_core, "_Highs", engine)
        for fourth in (master, replay) * 4:
            assert list(pool.map(run, (affine_cover, path_cover, latency, fourth))) == [expected, None, None, None]
