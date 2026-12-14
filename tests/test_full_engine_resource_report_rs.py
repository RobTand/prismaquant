"""The Rust engine, differenced against the Python reader that stays its oracle.

The differential tests run the engine that ``rust_engines.locate_engine`` finds. Each case runs the public read/consume with and without the engine and demands the same
verdict or refusal text; the sweep also counts what Rust decided, since a count padded with deferrals is a screen.
"""
import collections
import dataclasses
import hashlib
import copy
import json
import os
import random
import re
from pathlib import Path

import pytest

from prismaquant import full_engine_resource_report as consumer
from prismaquant import resource_report_rs as bridge
from prismaquant.measured_runtime_prices import RuntimePriceError
from prismaquant.rust_engines import locate_engine
from prismaquant.full_engine_resource_report import DOMAINS
from tests.full_engine_report_fixtures import CLOSED_STEPS, NON_STEP_ROWS, closed_report, stepped, supplied, written

PIN_ENV = "PQ_RESOURCE_REPORT_RS_SHA256"
ENGINE, PIN = locate_engine("pq-resource-report-rs")
_RR_ENGINE = bridge._rr_engine


def rank_report(rank):
    path = Path(__file__).parent / "fixtures" / "tessera_full_engine_tp2" / f"report-rank{rank}.json"
    return json.loads(path.read_bytes())


def as_v2(doc):
    doc = copy.deepcopy(doc)
    doc["schema"] = consumer.REPORT_SCHEMA_V2
    doc["partition"]["observer_allocations"] = []
    for scope in (doc["partition"]["scope"], doc["derived"]["scope"]):
        scope["observer_allocation_count"] = 0
    states = {name: doc["partition"]["domains"][name]["state"] for name in DOMAINS}
    doc["derived"].update(
        admission={"closed": [n for n in DOMAINS if states[n] == "closed"], "domains": states,
                   "expressible": False, "open": [n for n in DOMAINS if states[n] != "closed"],
                   "reason": "synthetic", "refused": [], "scope": "synthetic", "verdict": "open",
                   "uncharged_allocation_count": 0, "unclassified_allocation_count": 0},
        fixed_resources={}, timing_terms=None)
    return doc


def with_startup_and_kv(doc):
    doc = copy.deepcopy(doc)
    obs, derived = doc["observations"], doc["derived"]
    obs.update(allocator_config="expandable_segments:True", worker_startup_records=[{
        "rank": 0, "memory_allocated_bytes": 10**6, "memory_reserved_bytes": 2 * 10**6, "scope": "after load",
        "receipt_resident_bytes": 4096, "workspace_resident_bytes": 0, "workspace_locked": True}],
        kv_observations=[{"group_page_size_bytes": [16], "num_blocks": 1, "runtime_admission": True, "scope": "pool",
                          "resolved_limits": {"max_num_batched_tokens": 8, "max_num_seqs": 2},
                          "storage": {"unique_physical_storage_bytes": 2048, "storages": [
                              {"address": 4096, "bytes": 2048, "device_id": 0, "device_type": "cuda", "owners": ["kv"]}]}}])
    derived.update(reserved_peak_bytes=2 * 10**6, reservation_slack_peak_bytes=10**6,
                   reservation_witness={"rank": 0, "memory_allocated_bytes": 10**6, "scope": "after load"})
    for name, evidence in (("worker_startup", "worker_startup_records"), ("cache_capacity", "kv_observations")):
        doc["partition"]["domains"][name] = {"state": "closed", "evidence": [evidence], "reason": None}
    return doc


def v3_with_views(rank):
    doc = rank_report(rank)
    obs, rows = doc["observations"], doc["observations"]["torch_allocations"]
    begin = min(row["allocate_index"] for row in rows) + 1
    obs["step_intervals"] = [{"step_id": "s0", "begin_index": begin, "end_index": begin + 3}]
    obs["step_coverage"] = {"declared": 1, "executed": 1, "state": "complete", "reason": None, "scope": "synthetic"}
    obs["owner_views"] = {"schema": "tessera.full_engine_ownership_observation.v1", "views": {
        "rules": ["r2", "r1"], "views": [{"allocation_id": row["allocation_id"], "class": "observer" if n else "fixed"}
                                         for n, row in enumerate(rows)]}}
    return doc


def random_rows(rng):
    rows = []
    for n in range(rng.randint(1, 6)):
        alloc = rng.randint(0, 45)
        free = rng.choice([None, alloc + rng.randint(2, 12)])
        owner = rng.choice(["fixed", "candidate", "kv", None])
        unit = rng.choice([None, "unit.a", "unit.b", "unit.c"])
        lifetime = rng.choice(["resident", "scratch", "activation", "non_step", "unclassified"])
        rows.append((f"0:{20000 + n * 100}:1", alloc, free, rng.choice([0, 64, 512, 4096]),
                     rng.choice(["outside_units", "inside_unit", "escapes_unit"]), owner, lifetime, unit))
    return rows


def paths(node, path=()):
    yield path
    for key, child in (node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()):
        yield from paths(child, path + (key,))


def edit(doc, path, new):
    """``doc`` with the leaf at ``path`` replaced, or removed when ``new`` is the type ``object``; other branches are shared."""
    doc = copy.copy(doc)
    if len(path) > 1:
        doc[path[0]] = edit(doc[path[0]], path[1:], new)
    elif new is object:
        del doc[path[0]]
    else:
        doc[path[0]] = new
    return doc


def mutations(doc, rng, limit):
    """``(path, new)`` single-leaf edits that pass or fail the reader at every depth."""
    every = [p for p in paths(doc) if p]
    for path in rng.sample(every, min(limit, len(every))):
        old, parent = doc, doc
        for key in path:
            parent, old = old, old[key]
        for new in (None, True, False, -1, 0, 1, old + 1 if type(old) is int else 2, "", " x", "x", 1.5, [], {}, ["x"], "0:9:9",
                    *([object] if isinstance(parent, dict) else [])):
            yield path, new


def fixtures():
    return {"supplied": supplied(), "stepped": stepped(), "closed": closed_report(),
            "closed_steps": closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS),
            "closed_row": closed_report(steps=CLOSED_STEPS, rows=[("0:30000:1", 3, 6, 100, "outside_units", "candidate", "non_step", None)]),
            "v2": as_v2(closed_report(steps=CLOSED_STEPS)), "rank0": rank_report(0), "rank1": rank_report(1),
            "startup": with_startup_and_kv(closed_report(steps=CLOSED_STEPS)),
            "startup_v2": as_v2(with_startup_and_kv(closed_report(steps=CLOSED_STEPS))), "views": v3_with_views(0)}


@pytest.fixture
def parity(monkeypatch, tmp_path, request):
    """``same(label, doc, mode, **kwargs)``: engine and oracle must agree. Counts are this test's own."""
    tally, found, asked, decide = collections.Counter(), [], [], bridge.decide
    monkeypatch.setattr(bridge, "decide", lambda *args, **kw: asked.append(decide(*args, **kw)) or asked[-1])

    digest = hashlib.sha256()

    def run(reference, engine, mode, kwargs):
        asked.clear()
        for name, value in ((bridge.ENV, ENGINE), (PIN_ENV, PIN)):
            monkeypatch.setenv(name, value) if engine else monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(bridge, "_rr_engine", _RR_ENGINE if engine else lambda: None)
        call = consumer.consume_full_engine_resource_report if mode == "consume" else consumer.read_full_engine_resource_report
        try:
            return "ok", call(reference, root=tmp_path, **kwargs)
        except RuntimePriceError as refusal:
            return "raise", str(refusal)

    def same(label, doc, mode="consume", **kwargs):
        python, rust = run(reference := written(tmp_path, doc), False, mode, kwargs), run(reference, True, mode, kwargs)
        if rust != python:
            found.append((label, mode, kwargs, python, rust))
        # The engine run already asked the engine about these bytes; ask again only if the reader refused before it.
        answered = (asked or [decide(mode, Path(reference["path"]).read_bytes(), kwargs.get("expected_run_identity"))])[-1] is not None
        tally[f"{label}/{mode}/{'decided' if answered else 'deferred'}/{python[0]}"] += 1
        result = python if answered else ("defer",)
        digest.update(json.dumps(result, sort_keys=True, default=dataclasses.asdict).encode())
        return python

    def settle(min_decided=0.9):
        decided = sum(n for key, n in tally.items() if "/decided/" in key)
        assert not found, [str(m)[:1200] for m in found[:6]]
        assert decided >= min_decided * sum(tally.values()), dict(tally)
        print("REPORT_BASELINE", request.node.name, digest.hexdigest())
        return tally

    same.settle = settle
    yield same
    if os.environ.get("PQ_PARITY_STATS"):
        name = re.sub(r"\W", "_", request.node.name)
        (Path(os.environ["PQ_PARITY_STATS"]) / f"{name}.json").write_text(json.dumps(tally, sort_keys=True))


@pytest.mark.parametrize("name", sorted(fixtures()))
def test_every_fixture_reads_and_consumes_identically(parity, name):
    doc = fixtures()[name]
    assert name != "views" or consumer._whole_off_step_peak(doc["observations"]) is not None
    for mode in ("read", "consume"):
        parity(name, doc, mode)
    parity(name, doc, expected_run_identity={"device_id": 0, "rank": True, "x": [1]})
    parity.settle()


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("name", sorted(fixtures()))
def test_single_leaf_mutations_agree_with_the_oracle(parity, name, part):
    # A quarter of each fixture's sampled paths in each node, so the round-robin Bazel shards divide the work.
    rng, doc, quarters = random.Random(f"5648:{name}"), fixtures()[name], {}
    for number, (path, new) in enumerate(mutations(doc, rng, 40 if name.startswith("rank") else 150)):
        if quarters.setdefault(path, len(quarters)) % 4 == part:
            parity(name, edit(doc, path, new), "consume" if number % 3 else "read")
    parity.settle()


def test_perturbed_consistent_ledgers_reach_the_recomputation_and_agree(parity):
    rng = random.Random(2026)
    for number in range(400):
        doc = closed_report(steps=rng.choice([None, CLOSED_STEPS, CLOSED_STEPS[:1]]), rows=random_rows(rng))
        for allocation in rng.sample(doc["observations"]["torch_allocations"], 2):
            allocation["bytes"] = allocation["allocator_block_bytes_observed"][0] = rng.choice([0, 1, 4096])
        parity("ledger", as_v2(doc) if number % 2 else doc)
    assert sum(n for key, n in parity.settle().items() if "/decided/ok" in key) > 200


@pytest.mark.parametrize("edit", [
    lambda t: t.replace('"device_id": 0', '"device_id": true', 1), lambda t: t.replace('"bytes": 4096', '"bytes": 4096.0', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": -0', 1), lambda t: t.replace('"bytes": 4096', '"bytes": NaN', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": 99999999999999999999999', 1),
    lambda t: t.replace('{"allocate_index"', '{"bytes": 1, "allocate_index"', 1), lambda t: "\ufeff" + t,
    lambda t: t + " x", lambda t: t[:-3], lambda t: t.replace('"schema"', '"schema": 1, "schema"', 1),
    lambda t: t.replace('"fixed"', '"fixed\\ud800"', 1), lambda t: t.replace('"unit.a"', '"unit.\u00e9"', 1),
    lambda t: "[" * 90 + t + "]" * 90, lambda t: t.replace('"eager"', '"ea\\u0000ger"', 1),
    lambda t: t.replace('"schema": "tessera', '"schema": "tessera\\u00a0', 1)])
def test_exotic_bytes_agree_or_defer(parity, edit):
    parity("bytes", edit(json.dumps(closed_report(steps=CLOSED_STEPS))).encode())
    parity.settle(0)


@pytest.mark.parametrize("mode", ["read", "consume"])
def test_invalid_admission_domain_states_refuse_in_member_order(parity, mode):
    doc = as_v2(closed_report(steps=CLOSED_STEPS))
    domains = doc["derived"]["admission"]["domains"]
    bad = {"timing_partition": "bogus", "worker_startup": "other"}
    doc["derived"]["admission"]["domains"] = {**bad, **{n: s for n, s in domains.items() if n not in bad}}
    outcome = parity("order", doc, mode)
    assert "timing_partition" in outcome[1]
    parity.settle()


def test_an_expected_string_of_surrogate_code_units_is_not_a_unicode_character(parity):
    doc = supplied()
    doc["identity"]["run"]["device_uuid"] = doc["partition"]["identity"]["device_uuid"] = "\U0001f600"
    verdict = parity("surrogate", doc, expected_run_identity={"device_uuid": "\ud83d\ude00"})
    assert any("stale device_uuid" in reason for reason in verdict[1].disagreements)
    parity.settle(0)
