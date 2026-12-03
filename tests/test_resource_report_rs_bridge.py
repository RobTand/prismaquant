"""The bridge's fail-closed contract, run against stub engines so it needs no built binary."""
import hashlib
import json
import os

import pytest

from prismaquant import full_engine_resource_report as consumer
from prismaquant import resource_report_rs as bridge
from tests.full_engine_report_fixtures import supplied, written

TERMS = dict.fromkeys(consumer.TERMS)
VERDICT = {"outcome": "verdict", "schema": consumer.REPORT_SCHEMA, "fixture_provenance": None, "terms": TERMS,
           "budget": None, "non_step": None, "obligation": None, "open_domains": [], "unclassified": [],
           "disagreements": [], "blocking": []}
DEFER = {"outcome": "defer", "why": "stub"}


def stub(tmp_path, monkeypatch, reply, name="engine", code=0):
    """A shell script that drains stdin and prints ``reply``, pinned by its own digest."""
    path = tmp_path / name
    path.write_text(f"#!/bin/sh\ncat >/dev/null\ncat <<'EOF'\n{reply if isinstance(reply, str) else json.dumps(reply)}\nEOF\nexit {code}\n")
    monkeypatch.setenv(bridge.ENV, str(path))
    monkeypatch.setenv(bridge.PIN_ENV, hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def reference(tmp_path):
    return written(tmp_path, supplied())


@pytest.mark.parametrize("fault", ["blank", "spaces", "relative", "no pin", "bad pin", "missing", "directory", "symlink", "fifo", "other bytes"])
def test_a_bad_engine_configuration_raises_before_the_input_is_considered(tmp_path, monkeypatch, fault):
    real = stub(tmp_path, monkeypatch, DEFER)
    env = {"blank": ("", None), "spaces": ("  ", None), "relative": ("engine", None), "no pin": (str(real), ""),
           "bad pin": (str(real), "A" * 64), "missing": (str(tmp_path / "gone"), None), "directory": (str(tmp_path), None),
           "symlink": (str(tmp_path / "link"), None), "fifo": (str(tmp_path / "fifo"), None),
           "other bytes": (str(real), "0" * 64)}[fault]
    os.symlink(real, tmp_path / "link")
    os.mkfifo(tmp_path / "fifo")
    monkeypatch.setenv(bridge.ENV, env[0])
    monkeypatch.setenv(bridge.PIN_ENV, env[1] if env[1] is not None else hashlib.sha256(real.read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match=bridge.ENV):
        bridge.decide("read", b"{}", {"ineligible": (1,)})
    with pytest.raises(RuntimeError, match=bridge.ENV):
        consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path, expected_run_identity={"k": (1,)})


def test_unset_means_python_and_a_pinned_stub_runs_the_verified_bytes(tmp_path, monkeypatch):
    monkeypatch.delenv(bridge.ENV, raising=False)
    assert bridge.decide("consume", b"{}") is None
    path = stub(tmp_path, monkeypatch, {"outcome": "refusal", "message": "STUB"})
    with pytest.raises(consumer.RuntimePriceError, match="STUB"):
        consumer.read_full_engine_resource_report(reference(tmp_path), root=tmp_path)
    original = path.read_bytes()
    path.write_bytes(original.replace(b"STUB", b"EDIT"))  # changed after the pin was set: refused, never run
    with pytest.raises(RuntimeError, match="does not hash"):
        bridge.decide("read", b"{}")
    path.write_bytes(original)
    assert bridge.decide("read", b"{}")["message"] == "STUB"


@pytest.mark.parametrize("mode, reply", [
    ("read", VERDICT), ("consume", {"outcome": "ok"}), ("read", {"outcome": "nope"}), ("read", {"outcome": ["ok"]}),
    ("read", {"outcome": "ok", "extra": 1}), ("read", {"outcome": "refusal"}), ("read", {"outcome": "refusal", "message": 1}),
    ("read", {"outcome": "defer"}), ("read", {**DEFER, "extra": 1}), ("consume", {**DEFER, "why": None}),
    ("consume", {k: v for k, v in VERDICT.items() if k != "blocking"}), ("consume", {**VERDICT, "extra": 1}),
    ("consume", {**VERDICT, "budget": True}), ("consume", {**VERDICT, "obligation": -1}), ("consume", {**VERDICT, "budget": 1.0}),
    ("consume", {**VERDICT, "schema": 1}), ("consume", {**VERDICT, "fixture_provenance": 1}),
    ("consume", {**VERDICT, "terms": {**TERMS, "fixed_kv": False}}), ("consume", {**VERDICT, "terms": {**TERMS, "candidate_scratch": {"u": True}}}),
    ("consume", {**VERDICT, "blocking": [1]}), ("consume", {**VERDICT, "open_domains": "x"}),
    ("read", "not json"), ("read", "[]"), ("read", '{"outcome": "ok", "outcome": "ok"}'), ("read", '{"outcome": NaN}')])
def test_a_reply_of_the_wrong_kind_shape_or_type_raises(tmp_path, monkeypatch, mode, reply):
    stub(tmp_path, monkeypatch, reply)
    with pytest.raises(RuntimeError, match=bridge.ENV):
        bridge.decide(mode, b"{}")


def test_a_crashing_engine_raises_and_a_valid_defer_falls_back_to_python(tmp_path, monkeypatch):
    stub(tmp_path, monkeypatch, DEFER, code=3)
    with pytest.raises(RuntimeError, match="exited 3"):
        bridge.decide("read", b"{}")
    stub(tmp_path, monkeypatch, DEFER)
    python = consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path)
    monkeypatch.delenv(bridge.ENV)
    assert python == consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path)


def test_a_verdict_must_have_the_terms_the_report_type_has(tmp_path, monkeypatch):
    stub(tmp_path, monkeypatch, {**VERDICT, "terms": {"fixed_kv": None}})
    with pytest.raises(RuntimeError, match="not a verdict"):
        consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path)
    stub(tmp_path, monkeypatch, {**VERDICT, "terms": {**TERMS, "fixed_kv": {"u": 1}}})
    with pytest.raises(RuntimeError, match="not a verdict"):
        consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path)


def test_an_expected_identity_that_json_cannot_carry_exactly_stays_with_python(tmp_path, monkeypatch):
    stub(tmp_path, monkeypatch, {"outcome": "refusal", "message": "STUB"})
    cycle = {}
    cycle["self"] = cycle
    deep = current = {}
    for _ in range(5000):
        current["k"] = current = {}
    for value in ({"d": chr(0xD83D)}, {"cycle": cycle}, {"deep": deep}, {"t": (0,)}, {"f": float("nan")}, {1: 0}):
        assert bridge._expected_line(value) is None
        assert consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path, expected_run_identity=value)
    assert bridge._expected_line({"device_id": [0, {"k": None}], "u": "é"}) is not None
    with pytest.raises(consumer.RuntimePriceError, match="STUB"):
        consumer.consume_full_engine_resource_report(reference(tmp_path), root=tmp_path, expected_run_identity={"device_id": 0})
