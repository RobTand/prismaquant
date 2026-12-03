"""Differential parity of ``pq-shape-prices-rs`` against the Python reference (PQ #5645).

The native core is opt-in (``PQ_SHAPE_PRICES_RS`` plus its SHA-256 pin). With it selected,
every case below runs the reference and the native core on the same input and requires the
same outcome: the same value on accept, and a refusal wherever the reference refuses. The
native core may decline what the reference accepts (the caller then runs the reference); it
may never accept what the reference refuses. ``PQ_SHAPE_PRICES_RS_CASES`` sets the case count.
"""
import copy
import json
import os
import random

import pytest

from prismaquant import shape_prices_rs as native
from prismaquant import shape_runtime_prices as srp

CASES = int(os.environ.get("PQ_SHAPE_PRICES_RS_CASES", "300"))
needs_binary = pytest.mark.skipif(not native.enabled(), reason="PQ_SHAPE_PRICES_RS is not set")
IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
         "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5")
CONTEXT = {"runtime_image_digest": IMAGE, "tessera_commit": "e" * 40, "contract_sha256": "c" * 64,
           "tensor_parallel": 2, "platform": "sm_121", "execution_mode": "eager",
           "residency": "resident", "batch_size": 1}
JUNK = [True, False, None, 0, -1, 1.5, 2 ** 70, float("nan"), 1e308, "", " x", "x\x1c", "　",
        "a​", [], {}, "E1:w13=2x1:w2=1x1", "4x4", "A" * 64]


def test_native_is_opt_in_and_pinned(tmp_path, monkeypatch):
    monkeypatch.delenv(native.BINARY_ENV, raising=False)
    assert not native.enabled()
    assert native.call({"rows": (1,)}) is None  # a tuple would change in transit
    assert native.call({"rows": [type("F", (float,), {})(1.0)]}) is None  # so would a subclass
    fake = tmp_path / "bin"
    fake.write_bytes(b"not a binary")
    monkeypatch.setenv(native.BINARY_ENV, str(fake))
    monkeypatch.setenv(native.PIN_ENV, "0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        native.call({"op": "operators", "tp": 1, "units": []})


def _table(rng):
    regimes = sorted(rng.sample([1, 8, 512, 2048], rng.randint(1, 3)))
    shapes = [("dense", f"{rng.randint(1, 9000)}x{rng.randint(1, 9000)}") for _ in range(3)]
    inter, hidden = rng.randint(1, 4000), rng.randint(1, 4000)
    shapes.append(("routed_moe", f"E{rng.randint(1, 300)}:w13={2 * inter}x{hidden}:w2={hidden}x{inter}"))
    lane = {"symbol": "s", "decoder": "d"}
    rows = [{"structure": s, "rank_local_shape": shape, "family": rng.choice("FG"), "rate_q256": rate,
             "m": m, "kernel_lane": dict(lane),
             "measurement": {"method": rng.choice(["cuda_events", "gpu_profiler"]),
                             "samples_ms": [rng.choice([rng.uniform(0.01, 90), rng.randint(1, 40)])
                                            for _ in range(rng.randint(3, 8))],
                             "warmup_iterations": rng.randint(1, 9), "receipt_path": "r.json",
                             "receipt_sha256": "".join(rng.choices("0123456789abcdef", k=64))}}
            for s, shape in shapes for m in regimes for rate in rng.sample(range(1, 12), 4)]
    rows = list({(r["structure"], r["rank_local_shape"], r["family"], r["rate_q256"], r["m"]): r
                 for r in rows}.values())
    pools = []
    for r in rows:
        group = sorted({x["rate_q256"] for x in rows if (x["structure"], x["rank_local_shape"], x["family"])
                        == (r["structure"], r["rank_local_shape"], r["family"])})
        if len(group) > 1 and rng.random() < .5:
            pools.append({"structure": r["structure"], "rank_local_shape": r["rank_local_shape"],
                          "family": r["family"], "kernel_lane": dict(lane), "rates_q256": group})
            break
    return {"schema": srp.SCHEMA, "table_id": "t", "status": "proposal_data",
            "composition": "sequential_operator_sum", "claims": dict(srp.CLAIMS),
            "context": dict(CONTEXT, regimes=regimes), "rows": rows, "rate_pools": pools}


def _mutate(rng, body):
    for _ in range(rng.randint(1, 3)):
        part = rng.choice([body["rows"], body["rate_pools"]] if body["rate_pools"] else [body["rows"]])
        node = rng.choice(part) if part else body
        while isinstance(node, (dict, list)) and rng.random() < .8 and node:
            key = rng.choice(list(node) if isinstance(node, dict) else range(len(node)))
            if rng.random() < .25 and isinstance(node, dict):
                del node[key]
                break
            if not isinstance(node[key], (dict, list)) or rng.random() < .3:
                node[key] = rng.choice(JUNK)
                break
            node = node[key]
        else:
            if isinstance(node, dict):
                node["extra"] = 1
    if rng.random() < .1 and body["rows"]:
        body["rows"].append(copy.deepcopy(rng.choice(body["rows"])))


def _outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # the reference refusing in any way is a refusal
        return "refused", exc


@needs_binary
def test_parse_agrees_with_the_reference():
    rng, accepted = random.Random(5645), 0
    for _ in range(CASES):
        body = _table(rng)
        if rng.random() < .8:
            _mutate(rng, body)
        context = srp.ShapeRuntimeContext(**body["context"])
        kind, ref = _outcome(lambda: srp._reference_table(body, context, ""))
        got = native.parse_rows(context.regimes, body["rows"], body["rate_pools"])
        if kind == "refused":
            assert got is None, (body, ref)
            continue
        accepted += 1
        assert got is not None or str(2 ** 70) in json.dumps(body), body  # only an int beyond u64 may decline
        table = srp._parse_shape_table(body, "")
        assert table == ref and srp.identity_sha256(table.as_dict()) == srp.identity_sha256(ref.as_dict())
    assert accepted > CASES // 10


@needs_binary
def test_lookup_agrees_with_the_reference():
    rng = random.Random(5646)
    for _ in range(CASES):
        table = srp.parse_shape_table(_table(rng))
        keys = []
        for _ in range(12):
            row = rng.choice(table.rows)
            keys.append(srp.ShapeKey(row.key.structure, row.key.rank_local_shape,
                                     rng.choice([row.key.family, "Z"]),
                                     rng.choice([row.key.rate_q256, rng.randint(1, 12)]),
                                     rng.choice([row.key.m, 3])))
        assert table.lookup_many([(k, None) for k in keys]) == [table.lookup(k) for k in keys]
        assert _answers(table, keys) is not None


def _answers(table, keys):
    """The native answer itself, so a decline cannot hide behind the reference fallback."""
    return native.lookup([r.as_dict() for r in table.rows], [p.as_dict() for p in table.rate_pools],
                         [[k.structure, k.rank_local_shape, k.family, k.rate_q256, k.m] for k in keys])


def _unit(rng):
    leaves = ["q_proj", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3", "weird"]
    inter, hidden = rng.randint(1, 64) * 4, rng.randint(1, 64)
    members = {}
    if rng.random() < .6:
        for e in range(rng.randint(1, 4)):
            for leaf, shape in (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden)),
                                ("down_proj", (hidden, inter))):
                members[f"m.{e}.{leaf}"] = shape
    else:
        for i in range(rng.randint(1, 3)):
            members[f"m.{i}.{rng.choice(leaves)}"] = (rng.randint(1, 99), hidden)
    for name in rng.sample(sorted(members), rng.randint(0, 1)):
        members[name] = rng.choice([(inter, hidden + 1), (0, 3), (1, 2, 3), (True, 2), (2.0, 2), (), 5])
    if rng.random() < .1:
        members[rng.choice(["x", "a.b.c", "y.w1"])] = (inter, hidden)
    return rng.choice(["dense", "routed_moe", "dense", "routed_moe", "other"]), members


@needs_binary
def test_served_operator_agrees_with_the_reference():
    rng, accepted = random.Random(5647), 0
    for _ in range(CASES):
        tp = rng.choice([1, 2, 4])
        units = [_unit(rng) for _ in range(8)]
        got = native.operators(tp, [{"structure": s, "members": {n: list(v) if isinstance(v, tuple) else v
                                                                  for n, v in m.items()}} for s, m in units])
        assert got is not None
        for (structure, members), shape in zip(units, got):
            kind, ref = _outcome(lambda: srp.served_operator(
                {n: tuple(v) if isinstance(v, tuple) else v for n, v in members.items()},
                structure=structure, tensor_parallel=tp))
            assert (shape is None) == (kind == "refused"), (structure, tp, members, shape, ref)
            accepted += kind == "ok"
            assert shape is None or shape == ref
    assert accepted > CASES // 4


@needs_binary
def test_the_native_core_refuses_what_json_cannot_carry():
    body = _table(random.Random(1))
    for junk in (float("nan"), float("inf"), True):
        bad = copy.deepcopy(body)
        bad["rows"][0]["measurement"]["samples_ms"][0] = junk
        assert native.parse_rows(body["context"]["regimes"], bad["rows"], bad["rate_pools"]) is None
