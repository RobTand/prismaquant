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
    assert 93.10e9 <= joint["pricing_lower_bound"] <= joint["repo_bytes"] <= 93.55e9
    expected = [.033894115, .011190814] + [.003695009]*3
    assert [r["b2"] for r in ref["releases"]] == pytest.approx(expected, abs=1e-8)
    for r in joint["releases"]:
        assert r["resident_by_rank"][0] <= r["cap_by_rank"][0]
        assert Fraction(r["b2_exact"]) <= Fraction(201, 200)*Fraction(r["reference_b2_exact"])
    weighted = master.solve(gamma=0)
    assert [r["b2_exact"] for r in weighted["releases"]] == [r["b2_exact"] for r in ref["releases"]]
    print("five_cap", json.dumps({k: joint[k] for k in ("repo_bytes", "pricing_lower_bound", "status",
                                                         "adjacent_new_wire_bytes")}),
          "independent", ref["repo_bytes"],
          "replay", [(r["b2"], r["relative_b2_delta"], r["resident_by_rank"]) for r in joint["releases"]])


def option(fmt, family, q, keys, loss=1, size=(2,)):
    return ReleaseOption(fmt, ((family, q),), tuple(keys), size, Fraction(loss))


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
