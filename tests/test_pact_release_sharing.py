import gzip
import json
from fractions import Fraction
from itertools import combinations_with_replacement, product
from pathlib import Path

import pytest

from prismaquant.pact_campaign_roles import format_lane
from prismaquant.pact_release_master import ReleaseMaster
from prismaquant.pact_release_sharing import ReleaseBlock, ReleaseOption


def historical():
    source = json.loads(gzip.decompress(Path("tests/fixtures/pact_v86_blackwell_block_prices.json.gz").read_bytes()))
    blocks, payload = {}, {}
    for name, entries in source["blocks"].items():
        menu = []
        for fmt, size, loss in entries:
            family, _, q = format_lane(fmt)
            key = name + "/" + fmt
            payload[key] = source["wire_bytes"][name][fmt]
            menu.append(ReleaseOption(fmt, ((family, q),), (key,), (size,), Fraction(loss)))
        blocks[name] = ReleaseBlock((tuple(menu),) * 5)
    return ReleaseMaster(blocks, payload, [n*10**9 for n in (16, 20, 24, 28, 32)],
                         [source["fixed_resident"]]*5, fixed_payload=source["fixed_source_bytes_total"])


def test_blackwell_path_parity():
    master = historical()
    names = [next(iter(master.blocks)), "lm_head", next(n for n in master.blocks if n.endswith(".mlp.experts"))]
    for name in names:
        block = master.blocks[name]
        fees = {k: .07 * master.payload[k]/1e9 for k, in block.layouts}
        costs = [{r.fmt: 30*float(r.loss) + lam*r.resident[0]/1e9 for r in menu}
                 for menu, lam in zip(block.menus, (4., 1.7, .4, .1, .02))]
        rows = sorted(block.menus[0], key=lambda r: (r.resident, r.fmt))
        for cap in (2, 5):
            oracle = ReleaseBlock(block.menus, support_cap=cap)
            val, path = oracle.price(costs, fees)
            brute = min(sum(c[r.fmt] for c, r in zip(costs, p)) + sum(fees[k] for k in {r.keys[0] for r in p})
                        for p in combinations_with_replacement(rows, 5) if len(set(p)) <= cap)
            assert val == pytest.approx(brute, abs=1e-12)
            assert oracle.feasible(path)


def test_five_cap_integer_replay():
    master = historical()
    joint = master.solve()
    ref = joint["independent"]
    assert ref["repo_bytes"]/1e9 == pytest.approx(95.549, abs=.01)
    assert 93.10e9 <= joint["pricing_lower_bound"] <= joint["repo_bytes"] <= 93.55e9, joint["integer_status"]
    expected = [.033894115, .011190814] + [.003695009]*3
    assert [r["b2"] for r in ref["releases"]] == pytest.approx(expected, abs=1e-8)
    for r in joint["releases"]:
        assert r["resident_by_rank"][0] <= r["cap_by_rank"][0]
        assert Fraction(r["b2_exact"]) <= Fraction(201, 200)*Fraction(r["reference_b2_exact"])
    weighted = master.solve(gamma=0)
    assert [r["b2_exact"] for r in weighted["releases"]] == [r["b2_exact"] for r in ref["releases"]]
    pinned = master.solve(pin_flagship=True)
    assert pinned["releases"][-1] == ref["releases"][-1]
    assert pinned["pricing_lower_bound"] <= pinned["repo_bytes"] < ref["repo_bytes"]
    print("pinned savings in frame bytes", ref["repo_bytes"] - pinned["repo_bytes"], pinned["status"])
    print("five_cap", json.dumps({k: joint[k] for k in ("repo_bytes", "pricing_lower_bound", "status", "integer_status",
                                                         "adjacent_new_wire_bytes")}),
          "independent", ref["repo_bytes"],
          "replay", [(r["b2"], r["relative_b2_delta"], r["resident_by_rank"]) for r in joint["releases"]])


def option(fmt, family, q, keys, loss=1, size=(2,)):
    return ReleaseOption(fmt, ((family, q),), tuple(keys), size, Fraction(loss))


def test_binding_cap_prefers_resident_then_format_even_at_zero_gap():
    from prismaquant.pact_release_master import _exact_reference

    x, y = (option(f, "A", 1, [f], 0, (n,)) for f, n in (("x", 4), ("y", 6)))
    b1, b2 = (option(f, "B", 1, [f], loss, (n,)) for f, loss, n in (("b1", 5, 3), ("b2", 1, 7)))
    # At price 1 the gap is 3. Both feasible pairs cost 5, but y uses two more bytes.
    assert _exact_reference([[x, y], [b1, b2]], (10,), [y, b1], [Fraction(1)]) == [x, b1]

    a, b, c = (option(f, "A", 1, [f], 0, (2, n)) for f, n in (("a", 3), ("b", 3), ("c", 4)))
    assert _exact_reference([[c, b, a]], (2, 4), [c], [1, 0]) == [a]
    # The first block decides a tie between (x, z) and (z, x) at the same total bytes.
    z = option("z", "A", 1, ["z"], 3, (1,))
    assert _exact_reference([[z, x], [x, z]], (5,), [z, x], [1]) == [x, z]


def test_highs_receives_zero_absolute_and_relative_gaps(monkeypatch):
    from scipy.optimize._highspy import _core
    from prismaquant.pact_continuous_surface import Choice, water_fill

    engines, highs = [], _core._Highs
    def record():
        engines.append(highs())
        return engines[-1]
    monkeypatch.setattr(_core, "_Highs", record)
    menu = (option("lo", "A", 1, ["a"], 2, (1,)), option("hi", "A", 2, ["b"], 1, (2,)))
    master = ReleaseMaster({"a": ReleaseBlock((menu,))}, {"a": 1, "b": 2}, [1], [0])
    assert master.independent() == ({"a": ["lo"]}, [0.])
    choices = [Choice({"a": r.fmt}, float(r.loss), r.resident[0], 1.) for r in menu]
    assert water_fill({"a": choices}, 1, latency_budget_ms=1)["a"] == choices[0]
    # The independent solve also runs a continuous LP. Inspect only the integer models.
    assert [engine.getOptionValue(key) for engine in engines if len(engine.getLp().integrality_)
            for key in ("mip_abs_gap", "mip_rel_gap")] == [(_core.HighsStatus.kOk, 0.)] * 4


@pytest.mark.parametrize("status, vector, expected", [
    pytest.param(1, (0, 1, 0, 1, 0, 1), ("high", "low", "low"), id="over-byte-cap"),
    pytest.param(1, (1, 1, 0, 0, 1, 0), ("high", "low", "low"), id="duplicate-row"),
    pytest.param(1, (1, 0, 0, 1, 0, 1), ("low", "high", "high"), id="better-incumbent"),
    pytest.param(1, (1, 0, 1, 0, 1, 0), ("high", "low", "low"), id="better-fallback"),
    pytest.param(1, None, ("high", "low", "low"), id="no-incumbent"),
    pytest.param(0, (1, 0, 1, 0, 1, 0), ("high", "low", "low"), id="success-with-higher-b2"),
    pytest.param(0, (1, 1, 0, 0, 1, 0), None, id="invalid-success"),
    pytest.param(2, None, None, id="infeasible"),
])
def test_highs_result_replays_budget_and_block_choices(monkeypatch, status, vector, expected):
    from types import SimpleNamespace
    from scipy import optimize
    from prismaquant.pact_continuous_surface import Choice, water_fill

    def solve(*args, options, **kwargs):
        assert options["time_limit"] == 12.5
        return SimpleNamespace(success=status == 0, status=status, x=vector, message="solver result")

    monkeypatch.setattr(optimize, "milp", solve)
    # The rounded allocation upgrades A. Only the joint B and C upgrade can beat it.
    menus = {u: [Choice({u:"low"}, loss, 1), Choice({u:"high"}, 0., size)]
             for u, loss, size in [("a", 5., 4), ("b", 3., 3), ("c", 3., 3)]}
    if expected is None:
        with pytest.raises(ValueError, match="no verified allocation: solver result"):
            water_fill(menus, 7, time_limit=12.5)
    else:
        picks = water_fill(menus, 7, time_limit=12.5)
        assert {u: c.assignments[u] for u, c in picks.items()} == dict(zip(menus, expected, strict=True))
        assert sum(c.resident_bytes for c in picks.values()) == (7 if expected[0] == "low" else 6)


@pytest.mark.parametrize("status, vector, byte_cap, latency_cap, accepted", [
    (1, (1, 1, 1), 6, 4., True),
    (1, (1, 1, 0), 5, 4., False),
    (1, (1, 1, 1), 6, 3., False),
    (1, None, 6, 4., False),
    (2, None, 6, 3., False),
])
def test_highs_result_replays_shared_bytes_and_latency(monkeypatch, status, vector, byte_cap, latency_cap, accepted):
    from types import SimpleNamespace
    from scipy import optimize
    from prismaquant.pact_continuous_surface import Choice, water_fill

    def solve(*args, options, **kwargs):
        assert options["time_limit"] == 30.
        return SimpleNamespace(success=False, status=status, x=vector, message="solver result")

    monkeypatch.setattr(optimize, "milp", solve)
    menus = {u: [Choice({u:"high"}, 0., 1, 2., (("table", 4),))] for u in ("a", "b")}
    if accepted:
        assert water_fill(menus, byte_cap, latency_budget_ms=latency_cap) == {u: row[0] for u, row in menus.items()}
    else:
        with pytest.raises(ValueError, match="no verified allocation: solver result"):
            water_fill(menus, byte_cap, latency_budget_ms=latency_cap)


def test_reentry_aliases_and_wire_order():
    a = option("T1", "A", 1, ["a"])
    alias = option("T2", "A", 1, ["a"])
    b = option("B2", "B", 2, ["b"])
    hi = option("A3", "A", 3, ["c"])
    menu = (a, alias, b, hi)
    block = ReleaseBlock((menu, (b, hi), menu), "family")
    fees = dict(a=6, b=3, c=7)
    costs = [dict(T1=0, T2=2, B2=20, A3=8), dict(B2=0, A3=9), dict(T1=5, T2=1, B2=17, A3=6)]
    price, path = block.price(costs, fees)
    assert (price, path) == (10, ("T1", "B2", "T2"))
    brute = []
    for p in product(*block.menus):
        if all(sorted(qs := [r.rates[0][1] for r in p if r.rates[0][0] == f]) == qs for f in ("A", "B")):
            brute.append(sum(costs[i][r.fmt] for i, r in enumerate(p)) + sum(fees[k] for k in {r.keys[0] for r in p}))
    assert price == min(brute)
    with pytest.raises(ValueError, match="reverses q256"):
        ReleaseBlock((menu,), wire_order=("c", "a", "b"))
    assert ReleaseBlock(((a, b),)).price([{"T1": 3, "B2": 3}], {"a": 1, "b": 1}, {"b"})[1] == ("B2",)


def test_shared_openings_partial_overlap_tp_and_cap_refusal():
    low = option("lo", "A", 1, ["gate", "up", "down"], 10, (2, 4))
    high = option("hi", "A", 2, ["gate", "up", "new"], 6, (5, 3))
    side = option("side", "A", 1, ["gate"], 1, (1, 1))
    block = ReleaseBlock(((low, high),)*2)
    fees = dict(gate=13, up=7, down=3, new=4)
    master = ReleaseMaster({"stack": block, "side": ReleaseBlock(((side,),)*2)}, fees, [(5, 9), (8, 9)],
                           [(2, 3)]*2, encoded={"gate"}, encode_cost={k: 1 for k in fees})
    paths = dict(stack=("lo", "hi"), side=("side", "side"))
    result = master.solve(incumbent=paths | {"stack": ("hi", "hi")}, indifference=1)
    assert result["repo_bytes"] == 27 and result["adjacent_new_wire_bytes"] == [4]
    assert result["incremental_encode_cost"] == 3
    assert [r["resident_by_rank"] for r in result["releases"]] == [[5, 8], [8, 7]]
    assert [r["formats"]["stack"] for r in result["releases"]] == ["lo", "hi"]
    with pytest.raises(ValueError, match="resident cap"):
        master.replay(paths | {"stack": ("hi", "hi")}, [11, 7])
    with pytest.raises(ValueError, match="B2 cap"):
        master.replay(paths | {"stack": ("lo", "lo")}, [11, 7])


def test_eval_duals_and_incumbent_regret():
    from dataclasses import replace
    slow = replace(option("accurate", "A", 1, ["wire"], loss=100), latency=3)
    fast = replace(slow, fmt="fast", loss=Fraction(101), latency=1)
    block = ReleaseBlock(((slow, fast), (slow, fast)))
    _, path = block.price_duals([1, 1], [(0,), (1,)], {"wire": 10}, latency_prices=[0, 1])
    assert path == ("accurate", "fast")
    problem = ReleaseMaster({"b": block}, {"wire": 10}, [2, 2], [0, 0])
    incumbent = {"b": ("accurate", "fast")}
    retained = problem.solve(alpha=[0, .02], incumbent=incumbent, indifference=[0, .01])
    assert retained["hysteresis_b2_charge"] == ["0", "1"]
    denied = problem.solve(alpha=[.02, 0], incumbent=incumbent, indifference=1)
    assert denied["releases"][1]["formats"] == {"b": "accurate"}


def _one_block_schedule(sizes, losses, rates, *, aliases=False):
    from prismaquant.digests import bytes_sha256hex
    rows, catalog = [], {}
    for size, price, (rate, fee) in zip(sizes, losses, rates, strict=True):
        for m, loss in enumerate(price):
            fmt = f"TESSERA_E4M3_K1_R{rate}" + ("@e4m3_per_row_unfloored_t2" if aliases and m else "")
            wire = bytes_sha256hex(bytes([rate % 251]) * fee)
            catalog[fmt] = {"w": dict(blob_sha256=wire, source_wire_sha256=wire, blob_bytes=fee)}
            rows.append(dict(operators=[dict(module="b")], assignment={"w": fmt}, resident_bytes=[size],
                             wire_bytes=fee, loss=loss))
    return (dict(scope_digest="e" * 64, blocks=[rows], fixed_resident=[0], fixed_wire=0),
            catalog, {"fixed_source_bytes": {}}, {"b": ["w"]})


def test_independent_reference_keeps_legal_on_cap_option_and_refuses_unproven_reference(monkeypatch):
    from prismaquant import pact_release_master
    from prismaquant.pact_release_schedule import share_releases, verified_release_rows

    cap = 16 * 10**9
    schedule, catalog, plan, members = _one_block_schedule(
        [cap+1, cap, cap-10**8], [[1], [100], [150]], [(1152, 2), (1088, 3), (1024, 1)])
    policy = dict(budgets=[dict(resident_bytes=cap)])
    args = dict(members=members, frames={})
    report = share_releases(policy, schedule, catalog, plan, **args)
    release, = report["releases"]
    assert (release["b2_exact"], release["reference_b2_exact"], release["resident_by_rank"]) == ("100", "100", [cap])
    assert verified_release_rows(policy, report, schedule, catalog, plan, **args)[0][3] == "100"
    cheap = schedule["blocks"][0][-1]["assignment"]["w"]
    forged = report | {"releases": [release | {"formats": {"b": cheap}}]}
    with pytest.raises(ValueError, match="hard B2 cap"):
        verified_release_rows(policy, forged, schedule, catalog, plan, **args)

    # Exact replay repairs a loss-150 incumbent on success. A timeout still refuses it.
    from numpy import array
    from scipy.optimize import OptimizeResult
    monkeypatch.setattr(pact_release_master, "milp", lambda *a, **kw: OptimizeResult(
        x=array([0., 0., 1.]), status=0, mip_gap=1/3, message="Optimal within tolerance"))
    assert verified_release_rows(policy, report, schedule, catalog, plan, **args)[0][3] == "100"
    monkeypatch.setattr(pact_release_master, "milp", lambda *a, **kw: OptimizeResult(
        x=array([0., 0., 1.]), status=1, mip_gap=1/3, mip_dual_bound=100e5, message="Time limit"))
    with pytest.raises(ValueError, match="independent B2 optimum is unproven"):
        share_releases(policy, schedule, catalog, plan, **args)
    with pytest.raises(ValueError, match="independent B2 optimum is unproven"):
        verified_release_rows(policy, report, schedule, catalog, plan, **args)


@pytest.mark.parametrize(("extra_block", "incumbent"), [(False, False), (True, False), (True, True)])
def test_integer_feasibility_outside_fractional_lp(extra_block, incumbent):
    from prismaquant.pact_release_schedule import share_releases

    schedule, catalog, plan, members = _one_block_schedule(
        [1, 1, 1], [(200, 202), (201, 201), (202, 200)], [(1024, 1), (1088, 3), (1152, 1)], aliases=True)
    menus = [list(catalog)[m::2] for m in range(2)]
    expected = {"b": tuple(menu[1] for menu in menus)}
    if extra_block:
        row = schedule["blocks"][0][0]
        fmt = row["assignment"]["w"]
        catalog[fmt]["side"] = catalog[fmt]["w"]
        members["side"] = ["side"]
        schedule["blocks"].append([row | dict(operators=[dict(module="side")], assignment={"side": fmt}, loss=0)])
        expected["side"] = (fmt, fmt)
    # This feasibility case needs both releases to move to their second choice.
    policy = dict(pin_flagship=False, support_cap=1, budgets=[dict(resident_bytes=2, formats={"b": menu}) for menu in menus])
    if incumbent:
        policy["incumbent"] = expected
    result = share_releases(policy, schedule, catalog, plan, members=members, frames={})
    for m, row in enumerate(result["releases"]):
        assert row["formats"] == {name: path[m] for name, path in expected.items()}
        assert (row["b2_exact"], row["reference_b2_exact"]) == ("201", "200")
    assert result["repo_bytes"] == 3 + int(extra_block)


def test_independent_exact_b2_below_binary64_resolution():
    larger = 1 + Fraction(1, 2**54)
    for rank in ((2,), (2, 2)):
        for losses in ((1, larger), (larger, 1)):
            menu = tuple(option(str(i), "A", i or 3, [str(i)], loss, (size,) * len(rank))
                         for i, (loss, size) in enumerate(zip((0, *losses), (3, 2, 2))))
            master = ReleaseMaster({"b": ReleaseBlock((menu,))}, dict.fromkeys("012", 1), [rank], [(0,)*len(rank)])
            assert master.independent()[0] == {"b": [str(1 + losses.index(1))]}


def test_release_class_limit_uses_stack_roster():
    from prismaquant.pact_release_schedule import share_releases
    units = [f"experts.{e}.w{p}" for e in range(2) for p in (1, 3, 2)]
    lo, hi = ("TESSERA_BF16_K1_R" + q for q in ("512", "640"))
    rows = [dict(operators=[dict(module="b")], assignment=dict(zip(units, [lo]*3 + [f]*3)),
                 resident_bytes=[1], wire_bytes=6, loss=loss) for f, loss in ((lo, 10), (hi, 1))]
    catalog = {f: dict.fromkeys(units, dict(blob_sha256=d*64, source_wire_sha256=d*64, blob_bytes=1))
               for f, d in ((lo, "a"), (hi, "b"))}
    result = share_releases(dict(budgets=[dict(resident_bytes=1)], max_classes=1),
        dict(scope_digest="a"*64, blocks=[rows], fixed_wire=0, fixed_resident=[0]), catalog,
        dict(stacks={"b": {}}, fixed_source_bytes={}), members={"b": units}, frames={})
    assert result["releases"][0]["reference_b2_exact"] == "10"


def test_large_release_recovery_and_disjoint_role_paths(monkeypatch):
    side = option("s", "B", 1, ["s"], 0, (1,))
    mandatory = ReleaseBlock(((side,),)*2)
    blocks = {str(i): mandatory for i in range(1500)}
    menus = tuple(tuple(option(f"{m}{i}", "A", i, [str(i)], 201 + (i-1)*sign, (1,))
                        for i in range(3)) for m, sign in enumerate((1, -1)))
    blocks["b"] = ReleaseBlock(menus, support_cap=1)
    master = ReleaseMaster(blocks, {"s":1, "0":1, "1":3, "2":1}, [1501]*2, [0]*2)
    assert master._feasible_columns([201, 201]) == dict(dict.fromkeys(list(blocks)[:-1], ("s", "s")), b=("01", "11"))

    menu = tuple(option(f"{i:02}", "A", i, [str(3*i+j) for j in range(3)], i+1) for i in range(32))
    block = ReleaseBlock((menu,)*8)
    price = block.price
    def priced(costs, fees, encoded):
        assert any(fees.values()) or any(any(row.values()) for row in costs)
        return price(costs, fees, encoded)
    monkeypatch.setattr(block, "price", priced)
    master = ReleaseMaster({"b": block}, {k:1 for r in menu for k in r.keys}, [2]*8, [0]*8)
    assert master.solve()["repo_bytes"] == 3


def test_step1a_pin_flagship_rejects_equal_loss_substitution():
    from prismaquant.pact_release_schedule import share_releases, verified_release_rows

    schedule, catalog, plan, members = _one_block_schedule(
        [1, 2], [[201], [200]], [(512, 2), (640, 3)])
    policy = dict(budgets=[dict(resident_bytes=b) for b in (1, 2)], pin_flagship=True)
    args = dict(members=members, frames={})
    report = share_releases(policy, schedule, catalog, plan, **args)
    assert report["releases"][-1]["formats"] == report["independent"]["releases"][-1]["formats"]
    assert report["repo_bytes"] == 5
    assert verified_release_rows(policy, report, schedule, catalog, plan, **args)[-1][3] == "200"
    low = next(iter(catalog))
    default = share_releases(dict(budgets=policy["budgets"], incumbent={"b": [low, low]}, indifference=1),
                             schedule, catalog, plan, **args)
    assert default["pin_flagship"] and default["releases"] == report["releases"]
    with pytest.raises(ValueError, match="pin_flagship"):
        share_releases(policy | dict(pin_flagship=1), schedule, catalog, plan, **args)
    schedule["blocks"][0][0]["loss"] = 200
    schedule["blocks"][0][0]["wire_bytes"] = 4
    single = dict(budgets=policy["budgets"][1:], pin_flagship=False)
    other = share_releases(single, schedule, catalog, plan, **args)
    assert other["repo_bytes"] == 3
    pinned = single | dict(pin_flagship=True)
    with pytest.raises(ValueError, match="flagship"):
        verified_release_rows(pinned, other | dict(policy=pinned, pin_flagship=True), schedule, catalog, plan, **args)
