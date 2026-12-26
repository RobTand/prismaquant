"""CPU only. One worker and one child use two cores and at most 3 GiB together."""
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from prismaquant import pqx_cache as cache, pact_campaign_mixed, pact_v2_cli as cli
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.joint_served_activation import static_activation_contract_for
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_campaign_plan import format_entry
from prismaquant.pact_campaign_prices import allowed_decoder_rates, assemble_pqx_prices, assemble_prices
from prismaquant.pact_campaign_probe import _unrouted_cells, measure_b2
from prismaquant.pact_campaign_wire import pqx_wires, render_groups, scored_wires, stage1_wire_catalog
from prismaquant.pact_campaign_workspace import stage1_space
from prismaquant.pact_planning_contracts import completion_logit_mask, stage1_token_scope
from prismaquant.pact_v2_binder import (
    CoverageError, WorkloadCaps, balanced_workload_spec, bind_pqx_problem, pqx_fixed_bytes, solve_pqx_schedule,
    validate_pqx_assignment,
)

K1, K2, K3 = "EXL3_K1", "EXL3_K2", "EXL3_K3"
HALF = "EXL3_K1P5"
CAPS = WorkloadCaps(None, None, None, None)


def key(rate=2):
    return cache.CacheKey("q_proj", rate, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")


def tensors(rate):
    return dict(trellis=torch.full((16, 24, int(16 * rate)), 3, dtype=torch.int16),
                suh=(torch.arange(256) % 3 - 1).half(), svh=(torch.arange(384) % 5 - 2).half(),
                mul1=torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32))


class Decoder:
    had_k, had_n = 7, 11

    def __init__(self, rate):
        self.rate = rate

    def reconstruct(self, w, wire, rate, first, second):
        assert type(rate) is type(self.rate) and rate == self.rate and first is False and second is True
        assert w.shape == (256, 384) and w.dtype == torch.half and w.device == wire.device
        w.copy_(torch.arange(256)[:, None] % 7 + torch.arange(384) % 13 + wire[0, 0, 0])

    def preapply_had_l_(self, w, k):
        return w.flip(0) + k

    def preapply_had_r_(self, w, n):
        return w.flip(1) - n


def expected():
    out, inp = torch.arange(257)[:, None], torch.arange(129)
    values = (255 - inp) % 7 + (383 - out) % 13 + 10
    return ((values * (inp % 3 - 1) - 11) * (out % 5 - 2)).bfloat16()


@pytest.mark.parametrize("rate", [2, 1.5])
def test_decode_exact_padded_layout_and_misses(tmp_path, rate):
    pool, k, data = cache.PqxCache(tmp_path), key(rate), tensors(rate)
    decoder = Decoder(rate)
    pin = pool.put_tensors(k, data)
    with patch.object(hashlib, "sha256", side_effect=AssertionError("hashed a pool hit")):
        rendered = pool.decode_linear(k, 129, 257, size=pin["size"], dtype=torch.bfloat16, backend=decoder)
        assert rendered.is_contiguous() and rendered.dtype == torch.bfloat16 and torch.equal(rendered, expected())
    assert torch.equal(cache.decode_linear_tensors(data, 129, 257, rate, backend=decoder), expected().half())
    for miss in (replace(k, seed=1), replace(k, unit="missing")):
        with pytest.raises(FileNotFoundError):
            pool.decode_linear(miss, 129, 257, backend=decoder)
    with pytest.raises(ValueError, match="CUDA"):
        cache.decode_linear_tensors(data, 129, 257, rate, device="cpu")
    with pytest.raises(ValueError, match="device"):
        cache.decode_linear_tensors(data, 129, 257, rate, device=True, backend=decoder)


def test_strict_decode_inventory():
    data = tensors(2)
    marker, trellis, suh = (data[n] for n in ("mul1", "trellis", "suh"))
    for fields in (dict(mul1=marker + 1), dict(mul1=marker.long()), dict(mul1=marker[None]), dict(mcg=marker),
                   {"ext.trellis": trellis}, dict(trellis=trellis.int()), dict(trellis=trellis[:, :-1]),
                   dict(suh=suh.bfloat16()), dict(svh=suh), dict(suh=suh[None])):
        with pytest.raises(ValueError):
            cache.decode_linear_tensors(data | fields, 129, 257, 2, backend=Decoder(2))
    extended = {"ext.trellis": trellis, "mul1": marker, "suh": suh.bfloat16(), "svh": data["svh"].bfloat16()}
    with pytest.raises(ValueError, match="strict profile requires FP16"):
        cache.decode_linear_tensors(extended, 129, 257, 2, backend=Decoder(2))
    for i, o in [(0, 257), (129, -1), (128, 257), (257, 257), (129, 385), (129, 256)]:
        with pytest.raises(ValueError):
            cache.decode_linear_tensors(data, i, o, 2, backend=Decoder(2))


def stage_prices(root):
    assert static_activation_contract_for("EXL3_K4") is None
    for fmt in ("EXL3_K01", K1 + "@fp16_unquantized"):
        with pytest.raises((ValueError, KeyError)):
            static_activation_contract_for(fmt)
    assert format_entry(HALF) == dict(grid="mul1", q256=384)
    assert allowed_decoder_rates([K1, HALF, "PQ_BF16_R512"], "EXL3_MUL1", "fp16_unquantized") == {256, 384}
    k = key()
    size = cache.PqxCache(root).put_tensors(k, tensors(2))["size"]
    record = dict(cache_key=asdict(k), size=size, file=k.path)
    shard = dict(inputs={}, catalog={K2: {k.unit: record}})
    ref = write(root, "wire.json", codec.encoded(shard))
    path, catalog = stage1_wire_catalog(dict(wire_shard=ref), root, dict(lane="pqx", stacks={}))
    assert path == root.resolve()
    assert list(render_groups(catalog, [K2], k.unit, path)) == [[(K2, [record])]]
    weight = expected() / 2
    weights = {k.unit: weight}
    space = stage1_space(weights, catalog[K2], cuda=True, sigma_bytes=0, graph_bytes=1)
    assert space.renders == 4 * weight.numel() and space.decode >= 256 * 384 * 2 and space.host >= size
    renders, cells = scored_wires(weights, [K2], path, catalog, {}, {}, exl3_backend=Decoder(2))
    assert renders[k.unit, K2].dtype == torch.float32 and renders[k.unit, K2].nbytes == space.renders
    assert cells[k.unit][K2] == dict(shape=[257, 129], wire_sha256=None, cache_key=asdict(k), cache_path=k.path, cache_size=size)
    assert torch.equal(renders[k.unit, K2], expected())
    with patch.object(os, "pread", wraps=os.pread) as reads:
        assert _unrouted_cells(weights, [K2], path, catalog) == cells
        assert [(c.args[1], c.args[2]) for c in reads.call_args_list] == [(8, 0), (size - 25860 - 8, 8)]
    with pytest.raises(ValueError):
        _unrouted_cells({k.unit: weight[:2]}, [K2], path, catalog)
    for change in (dict(file="other"), dict(size=size + 1), dict(in_pad=128), dict(out_pad=256),
                   dict(cache_key=asdict(replace(k, rate=1))),
                   dict(cache_key=asdict(replace(k, unit="other")))):
        with pytest.raises(ValueError):
            scored_wires(weights, [K2], path, {K2: {k.unit: record | change}}, {}, {}, exl3_backend=Decoder(2))
    gen = torch.Generator().manual_seed(37)
    x = torch.randint(-2, 3, (4, 129), generator=gen).bfloat16()
    g = torch.randint(-1, 2, (3, 4, 257), generator=gen).bfloat16()
    fit = torch.tensor([[2, 4, 0, 1]])
    mask = torch.tensor([[False, False, True, True]])
    for completion in (False, True):
        scope = stage1_token_scope({}, completion)
        grad = g * completion_logit_mask(mask, fit.shape).T if scope == "completion" else g
        taps = [[((k.unit,), x, (weight,), grad)]]
        result, seen = measure_b2(fit, {}, renders, [K2], {}, 3, windows=taps)
        delta = x.double() @ (expected().double() - weight.double()).T
        z = (g.double() * delta).sum(-1)[:, 1:3] if completion else (g.double() * delta).sum(-1)
        assert result[k.unit, K2] == pytest.approx(float(z.sum(1).square().mean() / 2), rel=1e-12)
        assert seen == {k.unit: 1}


@pytest.mark.parametrize("owner", ["spec", "shard", "both"])
@pytest.mark.parametrize("pinned", [False, True])
def test_stage1_reads_second_pool(tmp_path, owner, pinned):
    from prismaquant.hardware_tiers import Tier

    k, drive0, drive1 = key(), tmp_path / "drive0", tmp_path / "drive1"
    drive0.mkdir()
    pin = cache.PqxCache(drive1).put_tensors(k, tensors(2))
    record = dict(cache_key=asdict(k), file=k.path)
    if pinned:
        record["size"] = pin["size"]
    shard = dict(inputs={}, catalog={K2: {k.unit: record}})
    if owner != "spec":
        shard["pools"] = ["../drive0", "../drive1"]
    spec = dict(wire_shard=write(tmp_path, "meta/wire.json", codec.encoded(shard)))
    if owner == "spec":
        spec["pools"] = ("drive0", Path("drive1"))
    elif owner == "both":
        spec["pools"] = [Tier("device", 1e12, bool), Tier(str(drive0), 1e10, bool), Tier(str(drive1), 1e9, bool)]
    plan = dict(lane="pqx", stacks={})
    pools, catalog = stage1_wire_catalog(spec, tmp_path, plan)
    if owner == "both":
        assert all(t is s for t, s in zip(pools, spec["pools"], strict=True))
    else:
        assert pools == [drive0.resolve(), drive1.resolve()]
    assert list(render_groups(catalog, [K2], k.unit, pools)) == [[(K2, [record | dict(size=pin["size"])])]]
    weights = {k.unit: expected() / 2}
    renders, cells = scored_wires(weights, [K2], pools, catalog, {}, {}, exl3_backend=Decoder(2))
    assert torch.equal(renders[k.unit, K2], expected())
    assert cells[k.unit][K2]["cache_size"] == pin["size"]
    assert _unrouted_cells(weights, [K2], pools, catalog) == cells
    assert not list(drive0.iterdir())
    if owner != "spec":
        with pytest.raises(ValueError, match="wire producer and B2 differ on pools"):
            stage1_wire_catalog(dict(spec, pools=["drive1", "drive0"]), tmp_path, plan)


def test_stage1_checks_pool_declarations_and_pinned_size(tmp_path):
    k = key()
    size = cache.PqxCache(tmp_path).put_tensors(k, tensors(2))["size"]
    shard = dict(inputs={}, catalog={K2: {k.unit: dict(cache_key=asdict(k), size=size + 1)}})
    spec = dict(wire_shard=write(tmp_path, "wire.json", codec.encoded(shard)))
    plan = dict(lane="pqx", stacks={})
    with pytest.raises(ValueError, match="pinned size"):
        stage1_wire_catalog(spec, tmp_path, plan)
    for i, bad in enumerate(("drive", b"drive", {}, [], (), [""], [1])):
        with pytest.raises(ValueError, match="pool"):
            stage1_wire_catalog(dict(spec, pools=bad), tmp_path, plan)
        if not isinstance(bad, bytes):
            ref = write(tmp_path, f"bad{i}.json", codec.encoded(dict(shard, pools=bad)))
            with pytest.raises(ValueError, match="pool"):
                stage1_wire_catalog(dict(wire_shard=ref), tmp_path, plan)


def prices(root, units, costs=None, *, pin=None, **options):
    if pin is None:
        pin = write(root, "costs.json", codec.encoded(dict(per_unit=costs, token_scope="all")))
    spec = dict(lane="pqx", units=units, sensitivity=[pin], **options)
    ref = assemble_prices(spec, root, root)
    return read_pin(root, read_pin(root, ref)["schedule"])


def dense_prices(root):
    units = {n: dict(in_features=129, out_features=130, has_bias=n == "q_proj", structure="dense")
             for n in ("q_proj", "k_proj", "v_proj")}
    costs = {n: {fmt: dict(b2=v) for fmt, v in zip((K1, K2, K3), values)}
             for n, values in zip(units, [(20, 8, 0), (6, 1, 0), (2, 1, 0)])}
    return prices(root, units, costs)


def rust_allocation(root):
    schedule = dense_prices(root)
    assert len(schedule["blocks"]) == 3
    for menu in schedule["blocks"]:
        for rate, row in enumerate(menu, 1):
            size = 8192 * rate + 1024 + (512 if "q_proj" in row["assignment"] else 0)
            assert row["wire_bytes"] == size + 4 and row["resident_bytes"] == [size]
    cap = 52736
    result = solve_pqx_schedule(schedule, replace(CAPS, resident=(cap,)))
    assert result.status == "complete" and result.solver_binary_sha256
    winner, = result.points
    expected_rates = dict(q_proj=K3, k_proj=K2, v_proj=K1)
    assert dict(winner.assignment) == expected_rates and winner.totals.loss == 3
    assert winner.totals.resident_by_rank == (cap,) and winner.totals.wire == cap + 12
    output = root / "frontier.json"
    args = ["--pact-lane", "pqx", "--pact-objective", "workload_ms", "--pact-resident-cap-bytes", str(cap),
            "--pact-wire-cap-bytes", "99999", "--pact-latency-cap-ms", "0"]
    workload = write(root, "workload.json", codec.encoded(dict(unit="step", denominator=1, phases=[[1, 1]])))
    for name, ref in (("workload", workload), ("physical-schedule", json.loads((root / "prices.json").read_bytes())["schedule"])):
        args += ["--pact-" + name, str(root / ref["path"]), "--pact-" + name + "-sha256", ref["sha256"]]
    assert cli.main(["--output", str(output), *args]) == 0
    doc = json.loads(output.read_bytes())
    assert doc["independent_python_verified"] and doc["receipt_sha256"] is None and doc["time_claim"] == "capacity_only"
    assert doc["points"][0]["assignment"] == expected_rates
    replay = root / "replayed.json"
    assert cli.replay_main(["--frontier", str(output), "--layer-config", str(replay), *args]) == 0
    assert json.loads(replay.read_bytes()).items() >= expected_rates.items()


def test_stage_and_rust_without_optional_packages(tmp_path):
    subprocess.run([sys.executable, "-c", """
import sys, runpy
sys.modules['pqx'] = sys.modules['exllamav3'] = None
ns = runpy.run_path(sys.argv[1])
ns['torch'].set_num_threads(1)
for check in ('stage_prices', 'rust_allocation'):
    ns[check](ns['Path'](sys.argv[2]))
""", __file__, str(tmp_path)], check=True, timeout=120)


def test_bind_rejects_changed_ownership_and_one_byte(tmp_path):
    original = dense_prices(tmp_path)
    for field in ("wire_bytes", "resident_bytes"):
        option = original["blocks"][0][0]
        exact = option[field] if field == "wire_bytes" else option[field][0]
        for value in (exact + 1, exact - 1, True, -1, float(exact)):
            schedule = deepcopy(original)
            schedule["blocks"][0][0][field] = value if field == "wire_bytes" else [value]
            with pytest.raises(CoverageError):
                bind_pqx_problem(schedule, CAPS)
    for blocks in (original["blocks"][:-1], original["blocks"] * 2):
        with pytest.raises(CoverageError):
            bind_pqx_problem(original | dict(blocks=blocks), CAPS)


def test_fixed_tables_and_two_rank_prices(tmp_path):
    unit = dict(in_features=129, out_features=130, has_bias=True, allow_half_bits=False, tp_axis="column", structure="dense")
    times = {"1": "0.05", "32": "0.2"}
    schedule = prices(tmp_path, {"q": unit}, {"q": {f: dict(b2=0.5, phase_ms=times) for f in (K1, HALF, K2)}},
                      fixed_wire=7, fixed_resident=[1, 3], allowed_formats=[K2],
                      embedding=dict(vocab_size=3, hidden_size=257), ngram=dict(rows=2, dim=16, bits=3))
    with pytest.raises(ValueError, match="without legacy commingling inputs"):
        assemble_prices(dict(lane="pqx", receipt=dict(path="unused-stage2.json", sha256="a" * 64)), tmp_path, tmp_path)
    assert schedule["fixed_wire"] == 1565 and schedule["fixed_resident"] == [1543, 1545]
    workload = balanced_workload_spec(1, 32)
    caps = replace(CAPS, latency_ms="0.125")
    problem = bind_pqx_problem(schedule, caps, workload=workload)
    (option,), = problem.plan.blocks
    assert option.assignment == (("q", K2),)
    assert option.wire == 17924 and option.resident == (9216, 9216)
    assert Fraction(option.loss, problem.loss_scale) == Fraction(1, 2)
    assert Fraction(problem.caps.latency, problem.ticks_per_ms) == Fraction(1, 8)
    assert solve_pqx_schedule(schedule, caps, workload=workload).status == "complete"
    assert solve_pqx_schedule(schedule, replace(caps, latency_ms="0.124"), workload=workload).status == "infeasible"
    schedule["fixed"]["ngram"]["rows"] += 1
    with pytest.raises(CoverageError, match="fixed bytes"):
        bind_pqx_problem(schedule, caps)


def test_rank_owners_and_offload_tiers():
    unit = dict(in_features=256, out_features=256, structure="dense")
    # K2 at 256 x 256: 16384 trellis and 1024 scale bytes plus a 4-byte marker; a 128-wide column half keeps 8960.
    disk, whole, half = 17412, 17408, 8960

    def price(change, degree=2):
        return validate_pqx_assignment({"p": K2}, {"p": dict(unit, **change)}, {}, True, degree)

    assert price({}) == price(dict(ranks=(1, 0))) == (disk, (whole, whole))
    assert price(dict(tp_axis="column")) == (disk, (half, half)) and price(dict(rank=1)) == (disk, (0, whole))
    assert price(dict(ranks=[0, 2], tp_axis="column"), 3) == (disk, (half, 0, half))
    for change, degree in ((dict(rank=2), 2), (dict(rank=True), 2), (dict(ranks=[]), 2), (dict(ranks=[1, 1]), 2),
                           (dict(rank=0, ranks=[0]), 2), (dict(rank=0, tp_axis="row"), 2), (dict(ranks="01"), 2),
                           ({}, 0), ({}, True), (dict(rank=0), 1.0)):
        with pytest.raises(ValueError):
            price(change, degree)
    legacy = dict(fixed_wire=7, fixed_resident=[1, 3], embedding=dict(vocab_size=3, hidden_size=257),
                  ngram=dict(rows=2, dim=16, bits=3))
    assert pqx_fixed_bytes(legacy) == (1565, (1543, 1545))
    raw = dict(kind="raw", tier="resident", rank=1, disk_bytes=100)
    ring = dict(kind="ngram", tier="remote_rdma", rows=2, dim=16, bits=4, tensor="t")
    # K6 trellis: 3 rows of 1 + 16 x 6 words and one 256-wide sign group, at two bytes each.
    trellis = dict(kind="embedding", tier="resident", ranks=[0, 1], vocab_size=3, hidden_size=256, mode="trellis", bits=6)
    pinned = dict(kind="embedding", tier="host_pinned", vocab_size=3, hidden_size=4)
    spec = dict(fixed_wire=7, fixed_resident=[1, 3], unified_memory=False, tables=[raw, ring, trellis, pinned])
    assert pqx_fixed_bytes(spec) == (7 + 100 + 20 + 1094 + 24, (1 + 1094, 3 + 100 + 1094))
    remote = [dict({k: v for k, v in t.items() if k not in ("rank", "ranks")}, tier="remote_rdma") for t in (raw, trellis)]
    assert pqx_fixed_bytes(dict(tables=remote)) == (100 + 1094, (0,))
    tables = (dict(raw, rank=2), dict(ring, rank=0), remote[0] | dict(tier="resident"), dict(raw, disk_bytes=0),
              dict(raw, disk_bytes=True), dict(ring, streamed=False), dict(remote[1], mode="resident"), dict(raw, kind="blob"),
              dict(raw, tier="disk"), dict(raw, extra=1), dict(ring, tensor=1), dict(ring, tier=None))
    for bad in (*(dict(spec, unified_memory=u) for u in (True, None, 0)), {k: v for k, v in spec.items() if k != "unified_memory"},
                dict(spec, fixed_wire=True), *(dict(tables=[t]) for t in tables),
                dict(embedding=dict(legacy["embedding"], kind="ngram"))):
        with pytest.raises((ValueError, TypeError)):
            pqx_fixed_bytes(bad)
    # A named table is priced once, a name is not empty, a kind is a string, and the totals stay below 2**63.
    for bad in (dict(tables=[ring, ring]), dict(ngram=dict(legacy["ngram"], tensor="t"), tables=[ring]),
                dict(tables=[dict(ring, tensor="")]), dict(fixed_wire=2**63 - 1, tables=[remote[0]]),
                dict(fixed_resident=[2**63 - 100], tables=[dict(raw, rank=0)]),
                *(dict(tables=[dict(remote[0], kind=k)]) for k in ([], {}))):
        with pytest.raises(ValueError, match="repeated table tensor|table kind or tier|fixed bytes total"):
            pqx_fixed_bytes(bad)


def test_moe_day_one_cohorts(tmp_path):
    units = {f"layer.experts.{e}.{role}_proj": dict(in_features=32, out_features=32, structure="routed_moe")
             for e in range(2) for role in ("gate", "up", "down")}
    wanted = {n: K3 if n.endswith("down_proj") else K2 for n in units}
    costs = {n: {fmt: dict(b2=int(fmt != wanted[n])) for fmt in (K2, K3)} for n in units}
    schedule = prices(tmp_path, units, costs)
    assert len(schedule["blocks"]) == 2
    winner, = solve_pqx_schedule(schedule, CAPS).points
    assert dict(winner.assignment) == wanted and winner.totals.loss == 0
    for error, names in (("split_gate_up_k", ["0.gate", "1.gate"]),
                         ("per_expert_mixed_k", ["0.gate", "0.up"])):
        copy = deepcopy(schedule)
        row = next(menu[0] for menu in copy["blocks"] if len(menu[0]["assignment"]) == 4)
        for n in names:
            row["assignment"][f"layer.experts.{n}_proj"] = K3
        with pytest.raises(CoverageError, match=error):
            bind_pqx_problem(copy, CAPS)


    missing = deepcopy(schedule)
    del missing["units"]["layer.experts.0.gate_proj"]["structure"]
    with pytest.raises(CoverageError, match="missing PQX structure"):
        bind_pqx_problem(missing, CAPS)
    # Cross-block routed stack rank splits must be rejected before per-block pricing.
    split_units = {f"layers.0.ffn.experts.0.{p}": dict(in_features=256, out_features=256, structure="routed_moe",
                                                       rank=1 if p == "w2" else 0) for p in ("w1", "w3", "w2")}
    split_costs = {n: {K2: dict(b2=0.1, phase_ms={"capacity": "0"})} for n in split_units}
    split_sched = prices(tmp_path / "split_stack", split_units, split_costs, fixed_wire=0, fixed_resident=[0, 0])
    with pytest.raises(CoverageError, match="split PQX stage cohort"):
        solve_pqx_schedule(split_sched, replace(CAPS, resident=(34816, 17408)))
    mislabeled = deepcopy(schedule)
    mislabeled["units"]["layer.experts.0.gate_proj"]["structure"] = "dense"
    with pytest.raises(CoverageError, match="expert-named unit cannot be dense"):
        bind_pqx_problem(mislabeled, CAPS)
    dense_names = ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.shared_expert.up_proj")
    dense_dir = tmp_path / "dense_mlp"
    dense_dir.mkdir()
    single = {k: dict(in_features=32, out_features=32, structure="dense") for k in dense_names}
    assert len(prices(dense_dir, single, {k: {K2: dict(b2=0)} for k in dense_names})["blocks"]) == 2
    split = deepcopy(schedule)
    down_menu = next(m for m in split["blocks"] if len(m[0]["assignment"]) == 2)
    split_blocks = [[dict(down_menu[0], assignment={u: K2}, wire_bytes=4612, resident_bytes=[4608])]
                    for u in sorted(down_menu[0]["assignment"])]
    split["blocks"] = [m for m in split["blocks"] if len(m[0]["assignment"]) != 2] + split_blocks
    with pytest.raises(CoverageError, match="split PQX cohort"):
        bind_pqx_problem(split, CAPS)
    idx = 0
    for bad_name in ("layer.experts.0.gate_proj", "layer.experts.1.w1", "layer.0.up", "0.down_proj"):
        for bad_unit, match in ((dict(in_features=32, out_features=32), "missing PQX structure"),
                                (dict(in_features=32, out_features=32, structure="dense"), "expert-named"),
                                (dict(in_features=32, out_features=32, structure=None), "invalid PQX structure"),
                                (dict(in_features=32, out_features=32, structure=True), "invalid PQX structure"),
                                (dict(in_features=32, out_features=32, structure="other"), "invalid PQX structure")):
            case_dir = tmp_path / f"bad_{idx}"
            case_dir.mkdir()
            idx += 1
            with pytest.raises(CoverageError, match=match):
                prices(case_dir, {bad_name: bad_unit}, {bad_name: {K2: dict(b2=0)}})


def test_refuse_bad_sensitivity_inputs(tmp_path):
    units = {n: dict(in_features=8, out_features=4, structure="dense") for n in "ab"}
    def sensitivity(name, unit, value, scope="all"):
        raw = json.dumps(dict(token_scope=scope, per_unit={unit: {K1: dict(b2=value)}})).encode()
        return write(tmp_path, name, raw)
    a = sensitivity("a", "a", 1)
    for refs in ([a], [a, a], [a, sensitivity("scope", "b", 1, "completion")],
                 [a, sensitivity("negative", "b", -1)], [a, sensitivity("nan", "b", float("nan"))]):
        with pytest.raises(ValueError):
            assemble_pqx_prices(dict(units=units, sensitivity=refs), tmp_path, tmp_path)
    assert not (tmp_path / "schedule.json").exists()


EXT_HALF, EXT45 = "extended_half_rates", "EXL3_EXT_KA4_MAAAA"
EXT_ROT = dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16")


class ExtendedDecoder:
    EXL3_EXTENDED_CAPABILITIES = {EXT_HALF, "custom_rotation", "bf16_scales"}
    had_k, had_n = 1, 4

    def reconstruct(self, w, wire, rate, first, second):
        assert not first and second and wire.shape == (8, 8, int(rate * 16))
        w.copy_(4 * torch.arange(128)[:, None] + torch.arange(128) + wire[0, 0, 0])

    def preapply_had_l_(self, w, k):
        return w + k

    def preapply_had_r_(self, w, n):
        return w + n


def ext_pool_case(root, rate=4.5, *, wide=False):
    k = cache.CacheKey("p", rate, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32",
                       quant_format="exl3_ext", scale_dtype="bf16" if wide else "fp16",
                       rotation={"sides": "in_only"} if wide else None)
    dtype = torch.bfloat16 if wide else torch.float16
    data = {
        "ext.trellis": torch.ones(8, 8, int(16 * rate), dtype=torch.int16),
        "suh": torch.full((128,), 2**20 if wide else 2, dtype=dtype),
        "svh": torch.full((128,), 2**-20 if wide else 3, dtype=dtype),
        "mul1": torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32),
    }
    pin = cache.PqxCache(root).put_tensors(k, data)
    record = dict(cache_key=asdict(k), file=k.path, size=pin["size"], suffix=".ext.trellis",
                  sha256=bytes_sha256hex((root / k.path).read_bytes()), descriptor=asdict(k.descriptor))
    plan = dict(lane="pqx", stacks={}, compat_profile="extended",
                must_understand=[EXT_HALF, "bf16_scales", "custom_rotation"] if wide else [EXT_HALF])
    return k, record, plan


def ext_wire_ref(root, fmt, record):
    shard = dict(inputs={}, catalog={fmt: {"p": record}})
    return dict(wire_shard=write(root, f"wire-{codec.sha256(shard)}.json", codec.encoded(shard)))


@pytest.mark.parametrize("fmt,rate,decode", [(EXT45, 4.5, 173824), ("EXL3_EXT_KA5_MAAAA", 5.5, 175872),
                                             ("EXL3_EXT_KA6_MAAAA", 6.5, 177920)])
@pytest.mark.parametrize("wide", [False, True])
def test_extended_cache_to_score(tmp_path, fmt, rate, decode, wide):
    k, record, plan = ext_pool_case(tmp_path, rate, wide=wide)
    root, catalog = stage1_wire_catalog(ext_wire_ref(tmp_path, fmt, record), tmp_path, plan)
    expected = torch.tensor([[2., 6., 10.], [3., 7., 11.]] if wide else [[24., 48., 72.], [30., 54., 78.]])
    weight = expected.clone()
    weight[0, 0] = weight[1, 2] = 0  # Keep both probed deltas while giving each row a live source.
    space = stage1_space({"p": weight}, catalog[fmt], cuda=True, sigma_bytes=0, graph_bytes=0)
    assert (space.renders, space.host, space.decode) == (24, 4 * record["size"], decode)
    renders, cells = scored_wires({"p": weight}, [fmt], root, catalog, {}, {}, exl3_backend=ExtendedDecoder())
    assert cells == {"p": {fmt: dict(shape=[2, 3], cache_key=asdict(k), cache_path=k.path, cache_size=record["size"],
                                     wire_sha256=record["sha256"])}}
    assert pqx_wires({"p": weight}, [fmt], root, catalog, plan=plan, header_only=True) == ({}, cells)
    cached = cache.PqxCache(root).decode_linear(k, 3, 2, size=record["size"], backend=ExtendedDecoder())
    assert torch.equal(cached, expected) and torch.equal(renders["p", fmt], expected)
    assert renders["p", fmt].dtype == weight.dtype and renders["p", fmt].is_contiguous()
    x = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    g = torch.tensor([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]]])
    scores, seen = measure_b2(torch.tensor([[1, 2]]), {}, renders, [fmt], {}, 2, windows=[[(("p",), x, (weight,), g)]])
    assert scores == {("p", fmt): 31.25 if wide else 1665.0} and seen == {"p": 1}


def test_wire_policy_descriptor_and_decoder_before_reads(tmp_path, monkeypatch):
    k, record, plan = ext_pool_case(tmp_path, wide=True)
    weights, catalog = {"p": torch.zeros(2, 3)}, {EXT45: {"p": record}}
    spec = ext_wire_ref(tmp_path, EXT45, record)
    monkeypatch.setattr(cache.PqxReader, "_entry", lambda *a, **kw: pytest.fail("read an unverified entry"))
    for policy in (dict(lane="pqx", stacks={}), dict(plan, must_understand=[EXT_HALF]),
                   dict(plan, must_understand=["custom_rotation", "bf16_scales"]), dict(plan, must_understand=["other"])):
        with pytest.raises(ValueError, match="must_understand|strict PQX"):
            stage1_wire_catalog(spec, tmp_path, policy)
        with pytest.raises(ValueError, match="must_understand|strict PQX"):
            pqx_wires(weights, [EXT45], tmp_path, catalog, plan=policy, header_only=True)
    for cap in ExtendedDecoder.EXL3_EXTENDED_CAPABILITIES:
        decoder = ExtendedDecoder()
        decoder.EXL3_EXTENDED_CAPABILITIES = ExtendedDecoder.EXL3_EXTENDED_CAPABILITIES - {cap}
        with pytest.raises(ValueError, match=cap):
            scored_wires(weights, [EXT45], tmp_path, catalog, {}, {}, exl3_backend=decoder)
    for change in (dict(rate=5.5), dict(period16_mask=0x5555), dict(scale_dtype="fp16"),
                   dict(rotation=EXT_ROT), dict(descriptor=dict(tile_words=88)), dict(descriptor=[]),
                   dict(quant_format="mul1"), dict(suffix=".trellis"), dict(size=True), dict(sha256="bad"),
                   dict(cache_key=asdict(replace(k, period16_mask=0x5555)), file=replace(k, period16_mask=0x5555).path)):
        bad = record | change
        with pytest.raises(ValueError, match="PQX"):
            stage1_wire_catalog(ext_wire_ref(tmp_path, EXT45, bad), tmp_path, plan)
        with pytest.raises(ValueError, match="PQX"):
            scored_wires(weights, [EXT45], tmp_path, {EXT45: {"p": bad}}, {}, {}, exl3_backend=ExtendedDecoder())


@pytest.mark.parametrize("wide,old,new", [
    (False, "F16", "BF16"), (False, "F16", "I16"), (True, "BF16", "F16"), (True, "BF16", "I16"),
    (False, "I16", "F16"), (True, "I16", "BF16"), (False, "ext.trellis", "trellis"), (False, None, None),
])
def test_same_size_corruption_at_each_read(tmp_path, wide, old, new):
    k, record, plan = ext_pool_case(tmp_path, wide=wide)
    path = tmp_path / k.path
    raw = path.read_bytes()
    if old:
        size = int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:8 + size])
        # Reserve space for the longer BF16 tag in a valid header of the same size.
        raw = (size + 8).to_bytes(8, "little") + raw[8:8 + size] + b" " * 8 + raw[8 + size:]
        size += 8
        record["size"] = path.write_bytes(raw)
        assert cache.PqxCache(tmp_path).get(k) == dict(path=k.path, size=record["size"])
        if old == "ext.trellis":
            header[new] = header.pop(old)
        else:
            for field in header.values():
                if field.get("dtype") == old:
                    field["dtype"] = new
        raw = raw[:8] + codec.encoded(header).ljust(size) + raw[8 + size:]
        del record["sha256"]  # The header alone must reject equal-width substitutions.
        error = "corrupt PQX cache"
    else:
        raw = raw[:-1] + bytes([raw[-1] ^ 1])
        error = "sha256 mismatch"
    assert path.write_bytes(raw) == record["size"]
    options = dict(size=record["size"], sha256=record.get("sha256"))
    pool = cache.PqxCache(tmp_path)
    for read in (pool.get, pool.read_tensors):
        with pytest.raises(ValueError, match=error):
            read(k, **options)
    with pytest.raises(ValueError, match=error):
        stage1_wire_catalog(ext_wire_ref(tmp_path, EXT45, record), tmp_path, plan)
    for header_only in (False, True):
        with pytest.raises(ValueError, match=error):
            pqx_wires({"p": torch.zeros(2, 3)}, [EXT45], tmp_path, {EXT45: {"p": record}},
                       plan=plan, backend=ExtendedDecoder(), header_only=header_only)


def test_a_stage1b_row_is_priced_by_its_measured_minimum_and_exports_its_fold_key(tmp_path):
    """R1 P1-05: a fold-winning Stage 1b row, beside its b2_rows pin, is priced by its measured minimum, and the
    solved allocation carries the fold entry's pool key and wire digest."""
    from prismaquant.pact_stage1b import allocation_from_prices

    fold = asdict(replace(key(), scale_fit="kl_kfac_full"))
    row = dict(b2=1.0, b2_raw=3.0, b2_fold=1.0, render="kl_fold_full", codec="mul1", cache_key=fold,
               cache_path="p/fold.safetensors", cache_size=1234, wire_sha256="a" * 64, b2_seq="b" * 64, b2_z="c" * 64)
    costs = {"q_proj": {K2: row}}
    rows = write(tmp_path, "b2_rows.safetensors", b"rows")
    doc = write(tmp_path, "costs.json", codec.encoded(dict(per_unit=costs, token_scope="all", b2_rows=rows)))
    units = {"q_proj": dict(in_features=129, out_features=130, has_bias=False, structure="dense")}
    ref = assemble_prices(dict(lane="pqx", units=units, sensitivity=[doc]), tmp_path, tmp_path)
    winner, = solve_pqx_schedule(read_pin(tmp_path, read_pin(tmp_path, ref)["schedule"]), CAPS).points
    assert dict(winner.assignment) == {"q_proj": K2} and winner.totals.loss == 1.0
    allocation = allocation_from_prices(dict(winner.assignment), costs)
    assert allocation == {"q_proj": dict(format=K2, cache_key=fold, size=1234, sha256="a" * 64)}
    with pytest.raises(ValueError, match="measured minimum"):  # A row that prices its losing render is refused.
        allocation_from_prices(dict(winner.assignment), {"q_proj": {K2: dict(row, b2=3.0)}})


def test_pqx_output_head_and_routed_experts_score_fp8_at_a16_while_dense_body_keeps_a8(monkeypatch):
    """Astra R3 P1: PQX untied output heads and routed experts score FP8_E4M3 with A16 inputs (matching vllm-pqx),
    avoiding signed W+A cancellation on heads, while dense body projections retain A8 scoring."""
    from prismaquant import perturbed_x_cache as pxc
    from prismaquant.pact_campaign_probe import stage1_a16_only_members
    from prismaquant.pqx_native_encode import render_native_pqx_weight

    body, head, expert = "layers.0.q_proj", "model.embed_out", "layers.0.mlp.experts.0.gate_proj"
    rosters = [
        ({}, {"module": body}, [body], ["FP8_E4M3"]),
        ({}, {"module": "layers.0.mlp.experts"}, [expert], ["FP8_E4M3"]),
        ({}, {"module": head}, [head], ["FP8_E4M3"]),
    ]
    pqx_plan = dict(
        lane="pqx",
        output_head_tensor="model.embed_out.weight",
        source_keys={body: "layers.0.q_proj.weight", head: "model.embed_out.weight"},
        stacks={"layers.0.mlp.experts": {"layer": 0}},
        fixed_members={},
    )
    a16_only = stage1_a16_only_members(pqx_plan, rosters)
    assert a16_only == frozenset({head, expert})
    assert stage1_a16_only_members(dict(pqx_plan, lane="other"), rosters) == frozenset()
    assert stage1_a16_only_members(dict(pqx_plan, output_head_tensor=None), rosters) == frozenset({expert})

    # Real FP8_E4M3 weight + real activation quantizer with outlier-heavy input: head matches exact weight-only A16,
    # while dense body differs because A8 activation QDQ alters x.
    torch.manual_seed(7)
    w_real = torch.randn(4, 16, dtype=torch.bfloat16)
    w_fp8 = render_native_pqx_weight("FP8_E4M3", w_real)
    x_real = torch.randn(1, 2, 16, dtype=torch.bfloat16)
    x_real[0, 0, 0] = 50.0  # forces noticeable per-token FP8 quantization error on other channels
    g_real = torch.randn(1, 2, 2, 4, dtype=torch.float32)
    fit_ids = torch.tensor([[1, 2]], dtype=torch.long)
    dw = (w_fp8 - w_real).float()
    expected_z = torch.einsum("bptn,btn->bp", g_real, x_real.float() @ dw.T)
    expected_a16 = float((expected_z.double().square().sum() / (2 * 2)).item())
    real_scores, _ = measure_b2(
        fit_ids, {},
        {(head, "FP8_E4M3"): w_fp8, (body, "FP8_E4M3"): w_fp8, (expert, "FP8_E4M3"): w_fp8},
        {head: ["FP8_E4M3"], body: ["FP8_E4M3"], expert: ["FP8_E4M3"]},
        {}, 2,
        structures={head: "dense", body: "dense", expert: "routed_moe"},
        windows=[[( (head,), x_real, (w_real,), g_real ),
                  ( (body,), x_real, (w_real,), g_real ),
                  ( (expert,), x_real, (w_real,), g_real )]],
        a16_only=a16_only,
    )
    assert real_scores[head, "FP8_E4M3"] == pytest.approx(expected_a16, rel=1e-5, abs=1e-8)
    assert real_scores[expert, "FP8_E4M3"] == pytest.approx(expected_a16, rel=1e-5, abs=1e-8)
    assert abs(real_scores[body, "FP8_E4M3"] - expected_a16) > 1e-3

    # Signed W+A cancellation counterexample: w=1.0, w_hat=0.9, x=1.0, q(x)=1.1 -> A8=0.00005, A16=0.005.
    w_c = torch.zeros(1, 16, dtype=torch.float32)
    w_c[0, 0] = 1.0
    r_c = torch.zeros(1, 16, dtype=torch.float32)
    r_c[0, 0] = 0.9
    x_c = torch.zeros(1, 2, 16, dtype=torch.float32)
    x_c[0, 0, 0] = 1.0
    g_c = torch.ones(1, 1, 2, 1, dtype=torch.float32)
    comp = torch.tensor([[False, True]], dtype=torch.bool)

    def fake_qdq_cancel(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        out[..., 0] = out[..., 0] * 1.1
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_cancel)
    wins = [[((head,), x_c, (w_c,), g_c), ((body,), x_c, (w_c,), g_c), ((expert,), x_c, (w_c,), g_c)]]
    renders_c = {(head, "FP8_E4M3"): r_c, (body, "FP8_E4M3"): r_c, (expert, "FP8_E4M3"): r_c}
    menus_c = {head: ["FP8_E4M3"], body: ["FP8_E4M3"], expert: ["FP8_E4M3"]}
    structs_c = {head: "dense", body: "dense", expert: "routed_moe"}
    scores_raw, _ = measure_b2(fit_ids, {}, renders_c, menus_c, {}, 1, structures=structs_c,
                               windows=wins, decode_always_a16=False, a16_only=a16_only)
    assert scores_raw[head, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)
    assert scores_raw[expert, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)
    assert scores_raw[body, "FP8_E4M3"] == pytest.approx(0.00005, rel=1e-5, abs=1e-8)
    # decode_always_a16=True must also accept PQX routed_moe FP8_E4M3 without raising bad_routed.
    scores_guard, _ = measure_b2(fit_ids, {}, renders_c, menus_c, {}, 1, structures=structs_c,
                                 windows=wins, decode_always_a16=True, completion_mask=comp, a16_only=a16_only)
    assert scores_guard[head, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)
    assert scores_guard[expert, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)
    assert scores_guard[body, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)


def test_pqx_stage1_wire_health_escapes_only_flipped_row_in_prices(tmp_path):
    k, record, plan = ext_pool_case(tmp_path, 4.5, wide=False)
    root, catalog = stage1_wire_catalog(ext_wire_ref(tmp_path, EXT45, record), tmp_path, plan)
    expected = torch.tensor([[24., 48., 72.], [30., 54., 78.]])
    weight = expected.clone()
    weight[1].mul_(-0.3)
    _, cells = scored_wires({"p": weight}, [EXT45], root, catalog, {}, {}, exl3_backend=ExtendedDecoder())
    verdict = cells["p"][EXT45]["wire_health"]
    assert "row=1 sign-flip" in verdict
    units = {"p": dict(structure="dense", in_features=129, out_features=130)}
    costs = {"p": {EXT45: dict(b2=1.0, guard=dict(rel_frob=0.1, max_row_rel_frob=0.5, reasons=[]), wire_health=verdict),
                   "FP8_E4M3": dict(b2=2.0)}}
    schedule = prices(tmp_path, units, costs, compat_profile="extended", must_understand=[EXT_HALF])
    assert schedule["row_collapse_escapes"] == {"p": {EXT45: dict(wire_health=verdict)}}
    assert [option["assignment"] for block in schedule["blocks"] for option in block] == [{"p": "FP8_E4M3"}]
