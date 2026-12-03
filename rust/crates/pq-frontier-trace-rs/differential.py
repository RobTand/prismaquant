"""Randomized differential: the Python reference against the Rust engine, bit for bit.

Usage: differential.py CASES SEED   (PQ_FRONTIER_TRACE_RS and PQ_FRONTIER_TRACE_RS_SHA256 name the binary)
Each case runs the reference with the engine off and then with it on. The engine may answer or decline.
When it answers, the answer must equal the reference's outcome exactly (float bit patterns and key
order included). A case on which the reference raises but the engine answered is the dangerous
direction and fails the run. Cases built to be inside the engine's domain must all be answered.
The last line printed is the evidence.
"""
import contextlib
import json
import os
import random
import sys
from collections import Counter

from prismaquant import frontier_trace_rs as bridge
from prismaquant import tessera_route_trace_gate as gate
from prismaquant.measured_runtime_prices import bootstrap_sum

os.environ[bridge.ALWAYS_ENV] = "1"
CONFIG = {k: os.environ[k] for k in (bridge.BINARY_ENV, bridge.PIN_ENV)}
POOL = [0.0, -0.0, 5e-324, 1e-310, 0.1, 0.3, 1.0, 2.5, 3.0, 7.7, 1e10, 1e300, 1.7976931348623157e308, 8.98846567431158e307]
SEEDS = [0, 1, 237, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**63, 2**64 - 1]
counts = Counter()


@contextlib.contextmanager
def engine(on):
    saved = {k: os.environ.pop(k, None) for k in CONFIG}
    if on:
        os.environ.update(CONFIG)
    try:
        yield
    finally:
        for k in CONFIG:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


def outcome(fn):
    try:
        return "ok", fn()
    except Exception as exc:  # noqa: BLE001 - the exception type and text ARE the outcome
        return type(exc).__name__, str(exc)


def canon(value):
    return json.dumps(value, allow_nan=True, sort_keys=False).encode()


def compare(kind, reference_fn, engine_fn, in_domain):
    engine_answer["used"] = False
    with engine(False):
        want = outcome(reference_fn)
    with engine(True):
        got = outcome(engine_fn)
    answered = got[0] == "ok" and engine_answer.get("used")
    counts[f"{kind}.cases"] += 1
    counts[f"{kind}.in_domain"] += bool(in_domain and want[0] == "ok")
    if answered:
        counts[f"{kind}.answered"] += 1
        if want[0] != "ok":
            sys.exit(f"DANGER {kind}: reference raised {want} but the engine answered {got}")
        if canon(want[1]) != canon(got[1]):
            sys.exit(f"MISMATCH {kind}:\n want {canon(want[1])[:400]}\n got  {canon(got[1])[:400]}")
        counts[f"{kind}.bit_identical"] += 1
    else:
        if in_domain and not (want[0] == "ok" and any(x != x for x in want[1].values() if isinstance(x, float))):
            sys.exit(f"UNANSWERED in-domain {kind}: reference={want} engine={got}")
        if (got[0], canon(got[1])) != (want[0], canon(want[1])):
            sys.exit(f"DECLINE CHANGED OUTCOME {kind}: want {want} got {got}")
        counts[f"{kind}.declined"] += 1
        if want[0] == "ok":
            counts[f"{kind}.declined_reference_ok"] += 1
            if counts[f"{kind}.declined_reference_ok"] <= 3:
                print("declined-but-reference-ok", kind, repr(sample[0])[:600])


engine_answer = {}
sample = [None]
real_bootstrap, real_trace = bridge.bootstrap, bridge.route_trace


def tracking(real):
    def call(*a, **k):
        result = real(*a, **k)
        engine_answer["used"] = result is not None
        return result
    return call


bridge.bootstrap, bridge.route_trace = tracking(real_bootstrap), tracking(real_trace)


def bootstrap_case(rng):
    rows = [[rng.choice(POOL) if rng.random() < 0.5 else rng.uniform(0.001, 50) for _ in range(rng.randint(1, 12))]
            for _ in range(rng.choice([0, 1, 1, 2, 3, 5, 8]))]
    in_domain = True
    flavour = rng.random()
    if flavour < 0.08 and rows:
        rows[0][0] = rng.choice([1, True, float("nan"), float("inf"), -float("inf")]); in_domain = False
    elif flavour < 0.12 and rows:
        rows[0] = []; in_domain = False
    offset = rng.choice([0.0, -0.0, 3.0, -7.5, 1e300, rng.uniform(-10, 100)])
    seed, draws = rng.choice(SEEDS + [rng.getrandbits(64)]), rng.choice([1, 2, 3, 7, 40, 200, 401])
    sample[0] = (rows, offset)
    run = lambda: bootstrap_sum(rows, draws=draws, seed=seed, offset_ms=offset)
    compare("bootstrap", run, run, in_domain)


def trace_doc(rng):
    contracts, ms = [f"c{i}" for i in range(rng.randint(1, 4))], sorted(rng.sample(range(1, 40), rng.randint(1, 4)))
    names = {c: [f"model.layers.{rng.randint(0, 99)}.{c}.w{j}" for j in range(rng.randint(1, 4))] for c in contracts}
    names = {c: sorted(set(v)) for c, v in names.items()}
    flat = [n for v in names.values() for n in v]
    if len(flat) != len(set(flat)):
        names = {c: [f"{c}.m{j}" for j in range(len(v))] for c, v in names.items()}
    exact = rng.random() < 0.7
    entries = []
    for m in ms:
        for c in contracts:
            kind = rng.choice(["dense", "moe"]) if rng.random() < 0.3 else "dense"
            entry = {"policy": f"fam{contracts.index(c) % 2}:{rng.choice(['hbm', 'smem'])}", "shape": f"M{m}:N{rng.randint(1, 9)}:K{rng.randint(1, 9)}",
                     "symbol": rng.choice(["s1", "s2"]), "decoder": "dec", "contract": c, "kind": kind, "launches": rng.randint(1, 5),
                     "modules": len(names[c])}
            if exact:
                entry.update(module_names=list(names[c]), unnamed_modules=0, dispatches_without_prefix=0)
            entries.append(entry)
    doc = {"schema": "tessera.route_trace/1", "entries": entries}
    if exact:
        doc.update(rank=0, world_size=rng.choice([1, 2]), rank_source="torch.distributed", rank_conflict=None,
                   platform="sm121", identity_version=1)
    return doc


def mutate(rng, doc):
    """Break or bend one thing; returns (text, in_domain)."""
    text = json.dumps(doc)
    k = rng.randrange(21)
    d = json.loads(text)
    e = d["entries"][0]
    if k == 0: d["schema"] = "x"
    elif k == 1: e["modules"] = 0
    elif k == 2: e["shape"] = "M*:N1:K1"
    elif k == 3: e["shape"] = e["shape"] + "\n"
    elif k == 4: e["kind"] = "other"
    elif k == 5: d["entries"] = []
    elif k == 6: d["entries"].append(dict(e))
    elif k == 7: d["rank"] = True if "rank" in d else 0
    elif k == 8: d["platform"] = ""
    elif k == 9: d["rank_conflict"] = {"a": [1, 2.5e300, None]}
    elif k == 10: d["identity_version"] = 2
    elif k == 11: e["module_names"] = e.get("module_names", []) + [e.get("module_names", ["z"])[0]]
    elif k == 12: e["launches"] = 1.0
    elif k == 13: d["extra"] = 1e400
    elif k == 14: d["rank_source"] = "unavailable"
    elif k == 15: e["symbol"] = "é中\U0001f600\"\\\n"
    elif k == 16: d.pop("rank_conflict", None)
    elif k == 17: d["entries"][-1]["modules"] = e["modules"] + 1
    elif k == 20: e["shape"] = "M007:N0:K00"
    text = json.dumps(d, ensure_ascii=bool(rng.getrandbits(1)))
    if k == 18: text = text.replace('"schema"', '"schema": "tessera.route_trace/1", "schema"', 1)
    elif k == 19: text = text[: rng.randrange(1, len(text))]
    return text, k in (15, 20)


def trace_case(rng):
    doc = trace_doc(rng)
    text, in_domain = (json.dumps(doc, indent=rng.choice([None, 1])), True) if rng.random() < 0.55 else mutate(rng, doc)
    payload = text if rng.getrandbits(1) else text.encode()
    sample[0] = payload
    if rng.random() < 0.03:
        payload = "﻿" + text; in_domain = False

    def chain():
        entries, header = gate.parse_route_trace_document(payload, where="t")
        grade = gate.trace_identity(entries, header, where="t")
        return header, grade, gate.served_histogram(entries, where="t"), (
            gate.exact_served_modules(entries, where="t") if grade == gate.EXACT else None)

    engine_chain = lambda: bridge.route_trace(payload) or chain()
    with engine(False):
        reference = outcome(chain)
    compare("trace", chain, engine_chain, in_domain and reference[0] == "ok")


if __name__ == "__main__":
    cases, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    for _ in range(cases):
        (bootstrap_case if rng.random() < 0.5 else trace_case)(rng)
    print(json.dumps({"cases": cases, "seed": seed, **dict(sorted(counts.items()))}))
