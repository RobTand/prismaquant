"""The Rust engine is differenced against the Python reader, which stays the oracle.

``PQ_RESOURCE_REPORT_RS`` names the built binary; without it the differential
tests skip, because the Bazel gate does not build the crate. Each case runs the
public ``consume``/``read`` once with the engine and once without, and demands
the same verdict or the same refusal text. ``defer`` is a legitimate answer, so
the sweep also counts what Rust decided: a parity count padded with deferrals
is a screen, not evidence.
"""
import copy
import json
import os
import random
from pathlib import Path

import pytest

from prismaquant import full_engine_resource_report as consumer
from prismaquant import resource_report_rs as bridge
from prismaquant.measured_runtime_prices import RuntimePriceError
from tests.test_full_engine_resource_report import (
    CLOSED_STEPS, DOMAINS, NON_STEP_ROWS, closed_report, stepped, supplied, written)
from tests.test_full_engine_resource_report_v3 import report as rank_report

ENGINE = os.environ.get(bridge.ENV)
needs_engine = pytest.mark.skipif(not ENGINE, reason=f"{bridge.ENV} names no built engine")
STATS, MISMATCHES = {}, []


def as_v2(doc):
    """The v1 closed fixture spelled as a v2 envelope: same ledger, v2 blocks."""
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
    """Observations that close worker_startup and cache_capacity against the ledger's own rows."""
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
    """A real v3 producer report given complete step coverage and ownership views."""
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


def mutations(doc, rng, limit):
    """Single-leaf edits that pass or fail the reader at every depth."""
    every = [p for p in paths(doc) if p]
    for path in (rng.sample(every, min(limit, len(every)))):
        node = doc
        for key in path[:-1]:
            node = node[key]
        old = node[path[-1]]
        for new in (None, True, False, -1, 0, 1, old + 1 if type(old) is int else 2, "", " x", "x", 1.5, [], {}, ["x"], "0:9:9"):
            edited = copy.deepcopy(doc)
            target = edited
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = new
            yield edited
        if isinstance(node, dict):
            edited = copy.deepcopy(doc)
            parent = edited
            for key in path[:-1]:
                parent = parent[key]
            del parent[path[-1]]
            yield edited


def decide(monkeypatch, tmp_path, doc, engine, mode="consume", **kwargs):
    if engine:
        monkeypatch.setenv(bridge.ENV, ENGINE)
    else:
        monkeypatch.delenv(bridge.ENV, raising=False)
    reference = written(tmp_path, doc)
    call = (consumer.consume_full_engine_resource_report if mode == "consume"
            else consumer.read_full_engine_resource_report)
    try:
        return "ok", call(reference, root=tmp_path, **kwargs)
    except RuntimePriceError as refusal:
        return "raise", str(refusal)


def same(monkeypatch, tmp_path, label, doc, mode="consume", **kwargs):
    """Assert engine and oracle agree; tally whether the engine decided it."""
    python = decide(monkeypatch, tmp_path, doc, False, mode, **kwargs)
    rust = decide(monkeypatch, tmp_path, doc, True, mode, **kwargs)
    if rust != python:
        MISMATCHES.append((label, mode, kwargs, python, rust))
    raw = Path(written(tmp_path, doc)["path"]).read_bytes()
    answered = bridge.run(mode, raw, kwargs.get("expected_run_identity")) is not None
    key = f"{label}/{mode}/{'decided' if answered else 'deferred'}/{python[0]}"
    STATS[key] = STATS.get(key, 0) + 1


def settled():
    found = list(MISMATCHES)
    MISMATCHES.clear()
    assert not found, [str(m)[:1200] for m in found[:6]]


def fixtures():
    rows = [("0:30000:1", 3, 6, 100, "outside_units", "candidate", "non_step", None)]
    return {"supplied": supplied(), "stepped": stepped(), "closed": closed_report(),
            "closed_steps": closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS),
            "closed_row": closed_report(steps=CLOSED_STEPS, rows=rows),
            "v2": as_v2(closed_report(steps=CLOSED_STEPS)), "rank0": rank_report(0), "rank1": rank_report(1),
            "startup": with_startup_and_kv(closed_report(steps=CLOSED_STEPS)),
            "startup_v2": as_v2(with_startup_and_kv(closed_report(steps=CLOSED_STEPS))), "views": v3_with_views(0)}


@needs_engine
@pytest.mark.parametrize("name", sorted(fixtures()))
def test_every_fixture_reads_and_consumes_identically(monkeypatch, tmp_path, name):
    doc = fixtures()[name]
    assert name != "views" or consumer._whole_off_step_peak(doc["observations"]) is not None
    for mode in ("read", "consume"):
        same(monkeypatch, tmp_path, name, doc, mode)
    same(monkeypatch, tmp_path, name, doc, expected_run_identity={"device_id": 0, "rank": True, "x": [1]})
    settled()


@needs_engine
def test_single_leaf_mutations_agree_with_the_oracle(monkeypatch, tmp_path):
    rng = random.Random(5648)
    for name, doc in fixtures().items():
        for number, edited in enumerate(mutations(doc, rng, 40 if name.startswith("rank") else 150)):
            same(monkeypatch, tmp_path, name, edited, "consume" if number % 3 else "read")
    settled()


@needs_engine
def test_perturbed_consistent_ledgers_reach_the_recomputation_and_agree(monkeypatch, tmp_path):
    rng = random.Random(2026)
    for number in range(400):
        steps = rng.choice([None, CLOSED_STEPS, CLOSED_STEPS[:1]])
        doc = closed_report(steps=steps, rows=random_rows(rng))
        for allocation in rng.sample(doc["observations"]["torch_allocations"], 2):
            allocation["bytes"] = allocation["allocator_block_bytes_observed"][0] = rng.choice([0, 1, 4096])
        doc = as_v2(doc) if number % 2 else doc
        same(monkeypatch, tmp_path, "ledger", doc)
    settled()
    reached = sum(n for key, n in STATS.items() if key.startswith("ledger") and "/decided/ok" in key)
    assert reached > 200, STATS


@needs_engine
@pytest.mark.parametrize("edit", [
    lambda t: t.replace('"device_id": 0', '"device_id": true', 1), lambda t: t.replace('"bytes": 4096', '"bytes": 4096.0', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": -0', 1), lambda t: t.replace('"bytes": 4096', '"bytes": NaN', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": 99999999999999999999999', 1),
    lambda t: t.replace('{"allocate_index"', '{"bytes": 1, "allocate_index"', 1), lambda t: "﻿" + t,
    lambda t: t + " x", lambda t: t[:-3], lambda t: t.replace('"schema"', '"schema": 1, "schema"', 1),
    lambda t: t.replace('"fixed"', '"fixed\\ud800"', 1), lambda t: t.replace('"unit.a"', '"unit.é"', 1),
    lambda t: "[" * 90 + t + "]" * 90, lambda t: t.replace('"eager"', '"ea\\u0000ger"', 1),
    lambda t: t.replace('"schema": "tessera', '"schema": "tessera\\u00a0', 1)])
def test_exotic_bytes_agree_or_defer(monkeypatch, tmp_path, edit):
    text = json.dumps(closed_report(steps=CLOSED_STEPS))
    same(monkeypatch, tmp_path, "bytes", edit(text).encode())
    settled()


def test_without_the_variable_python_decides_and_the_engine_is_never_run(monkeypatch):
    monkeypatch.delenv(bridge.ENV, raising=False)
    assert bridge.run("consume", b"{}") is None


def test_a_crashing_engine_raises_instead_of_falling_back(monkeypatch, tmp_path):
    monkeypatch.setenv(bridge.ENV, "/bin/false")
    reference = written(tmp_path, supplied())
    with pytest.raises(RuntimeError, match="exited 1"):
        consumer.read_full_engine_resource_report(reference, root=tmp_path)


def test_an_expected_identity_the_engine_cannot_read_stays_with_python(monkeypatch, tmp_path):
    monkeypatch.setenv(bridge.ENV, "/bin/false")
    reference = written(tmp_path, supplied())
    verdict = consumer.consume_full_engine_resource_report(
        reference, root=tmp_path, expected_run_identity={"device_id": (0,)})
    assert any("stale device_id" in reason for reason in verdict.disagreements)


@needs_engine
def test_zz_the_sweep_reports_what_the_engine_decided():
    decided = sum(n for key, n in STATS.items() if "/decided/" in key)
    deferred = sum(n for key, n in STATS.items() if "/deferred/" in key)
    if os.environ.get("PQ_PARITY_STATS"):
        Path(os.environ["PQ_PARITY_STATS"]).write_text(json.dumps(STATS, indent=1, sort_keys=True))
    assert decided > 9 * deferred, STATS
