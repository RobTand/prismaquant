"""The bridge's fail-closed contract, run against stub engines so it needs no built binary."""
import errno
import hashlib
import json
import os
import threading
import types

import pytest

from prismaquant import full_engine_resource_report as consumer
from prismaquant import resource_report_rs as bridge, rust_engines
from tests.full_engine_report_fixtures import supplied, written

TERMS = dict.fromkeys(consumer.TERMS)
VERDICT = {"outcome": "verdict", "schema": consumer.REPORT_SCHEMA, "fixture_provenance": None, "terms": TERMS,
           "budget": None, "non_step": None, "obligation": None, "open_domains": [], "unclassified": [],
           "disagreements": [], "blocking": []}
DEFER = {"outcome": "defer", "why": "stub"}


def stub(tmp_path, monkeypatch, reply, name="engine", code=0):
    """A shell script that drains stdin and prints ``reply`` (bytes, text or JSON), pinned by its own digest."""
    path, body = tmp_path / name, tmp_path / f"{name}.reply"
    body.write_bytes(reply if isinstance(reply, bytes) else (reply if isinstance(reply, str) else json.dumps(reply)).encode())
    path.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{body}'\nexit {code}\n")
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


def test_no_engine_refuses_and_a_pinned_stub_runs_the_verified_bytes(tmp_path, monkeypatch):
    for name in (bridge.ENV, bridge.PIN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rust_engines, "_manifest_docs", lambda: ())
    monkeypatch.setattr(rust_engines, "_engines", {})
    with pytest.raises(rust_engines.RustEnvError, match="no pq-resource-report-rs engine"):
        bridge.decide("consume", b"{}")
    path = stub(tmp_path, monkeypatch, {"outcome": "refusal", "message": "STUB"})
    with pytest.raises(consumer.RuntimePriceError, match="STUB"):
        consumer.read_full_engine_resource_report(reference(tmp_path), root=tmp_path)
    original = path.read_bytes()
    path.write_bytes(original + b"# edited\n")  # changed after the pin was set: refused, never run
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
    monkeypatch.setattr(bridge, "_rr_engine", lambda: None)  # the Python reference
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


def test_a_pin_without_a_path_raises_even_for_an_identity_python_keeps(tmp_path, monkeypatch):
    monkeypatch.delenv(bridge.ENV, raising=False)
    monkeypatch.setenv(bridge.PIN_ENV, "0" * 64)
    with pytest.raises(rust_engines.RustEnvError, match=bridge.PIN_ENV):
        bridge.decide("read", b"{}", {"k": (1,)})
    with pytest.raises(rust_engines.RustEnvError, match=bridge.PIN_ENV):
        consumer.read_full_engine_resource_report(reference(tmp_path), root=tmp_path)


def lowest_free_descriptor():
    probe = os.dup(0)
    os.close(probe)
    return probe


class Failing:
    """``os`` or ``fcntl`` with one call that raises ``exc``, so the other calls stay real."""

    def __init__(self, real, name, exc):
        self.real, self.name, self.exc = real, name, exc

    def __getattr__(self, attribute):
        if attribute == self.name:
            def fail(*args):
                raise self.exc("injected")
            return fail
        return getattr(self.real, attribute)


@pytest.mark.parametrize("exc", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("module, name", [("os", "write"), ("fcntl", "fcntl")])
def test_a_failure_while_sealing_the_engine_closes_that_descriptor(tmp_path, monkeypatch, module, name, exc):
    stub(tmp_path, monkeypatch, DEFER)
    before, made, real_memfd = lowest_free_descriptor(), [], bridge._rr_memfd
    monkeypatch.setattr(bridge, "_rr_memfd", lambda: made.append(real_memfd()) or made[-1])
    monkeypatch.setattr(bridge, module, Failing(getattr(bridge, module), name, exc))
    for _ in range(3):
        with pytest.raises(exc, match="injected"):
            bridge.decide("read", b"{}")
    assert len(made) == 3 and lowest_free_descriptor() == before
    for descriptor in made:
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF


class Published(dict):
    """The descriptor cache, announcing every store so a test can order threads at the publication."""

    def __init__(self, announce):
        super().__init__()
        self.announce = announce

    def __setitem__(self, key, descriptor):
        super().__setitem__(key, descriptor)
        self.announce(descriptor)


def test_threads_that_race_to_seal_the_engine_never_close_a_descriptor_another_is_launching(tmp_path, monkeypatch):
    """Events order the threads at the publication and the launch; no timed delay orders them.

    Both threads seal. The first to publish then waits at its launch until the second has published or
    reached its own launch. Without the lock the second publication replaces the entry and closes the
    first descriptor, so it is closed when the first thread launches. With the lock the second thread finds
    the first one's entry and the descriptor stays open.
    """
    stub(tmp_path, monkeypatch, {"outcome": "refusal", "message": "STUB"})
    real_memfd, real_run = bridge._rr_memfd, bridge.subprocess.run
    guard, state = threading.Lock(), types.SimpleNamespace(arrived=0, first=None, descriptor=None, open_at_launch=[])
    both_sealing, first_stored, ready = threading.Event(), threading.Event(), threading.Event()

    def memfd():
        own = real_memfd()
        with guard:
            state.arrived += 1
            position = state.arrived
            both_sealing.set() if position == 2 else None
        if position == 1:
            both_sealing.wait(timeout=1)  # bounded: under the lock the second thread cannot arrive
        else:
            assert first_stored.wait(timeout=5)  # the second thread checks the cache only after the first has stored
        return own

    def announce(descriptor):
        with guard:
            if state.first is None:
                state.first, state.descriptor = threading.current_thread(), descriptor
                first_stored.set()
            else:
                ready.set()

    def run(*args, **kwargs):
        if threading.current_thread() is state.first:
            assert ready.wait(timeout=5)
            try:
                os.fstat(state.descriptor)
                state.open_at_launch.append(True)
            except OSError:
                state.open_at_launch.append(False)
        else:
            ready.set()
        return real_run(*args, **kwargs)

    monkeypatch.setattr(bridge, "_rr_memfd", memfd)
    monkeypatch.setattr(bridge, "_sealed", Published(announce))
    monkeypatch.setattr(bridge, "subprocess", types.SimpleNamespace(run=run))
    answers, start = [], threading.Barrier(2, timeout=5)

    def call():
        start.wait()
        try:
            answers.append(bridge.decide("read", b"{}"))
        except Exception as exc:  # collected so the failure names the fault, not a thread traceback
            answers.append(exc)

    threads = [threading.Thread(target=call) for _ in range(2)]
    [thread.start() for thread in threads]
    [thread.join(timeout=10) for thread in threads]
    assert not any(thread.is_alive() for thread in threads)
    assert state.open_at_launch == [True]
    assert answers == [{"outcome": "refusal", "message": "STUB"}] * 2
    os.fstat(state.descriptor)  # still open once both have returned


@pytest.mark.parametrize("reply", [
    '{"outcome": "ok"}'.encode("utf-16"), '{"outcome": "ok"}'.encode("utf-16-le"), '{"outcome": "ok"}'.encode("utf-32"),
    b'{"outcome": "defer", "why": "\xed\xa0\x80"}', b'{"outcome": "defer", "why": "\xff"}', b'\xef\xbb\xbf{"outcome": "ok"}'])
def test_a_reply_that_is_not_strict_utf8_raises(tmp_path, monkeypatch, reply):
    stub(tmp_path, monkeypatch, reply)
    with pytest.raises(RuntimeError, match="not strict"):
        bridge.decide("read", b"{}")


ESCAPE = "\\" + "u"  # a JSON escape written without the tool chain turning it into a character


@pytest.mark.parametrize("reply", [
    '{"outcome": "defer", "why": "' + ESCAPE + 'd800"}', '{"outcome": "refusal", "message": "x' + ESCAPE + 'dfff"}',
    '{"outcome": "defer", "why": "' + ESCAPE + 'dc00' + ESCAPE + 'd800"}'])
def test_a_reply_string_with_an_escaped_lone_surrogate_raises(tmp_path, monkeypatch, reply):
    stub(tmp_path, monkeypatch, reply)
    with pytest.raises(RuntimeError, match="surrogate"):
        bridge.decide("read", b"{}")


def test_an_escaped_surrogate_pair_is_one_character_and_is_accepted(tmp_path, monkeypatch):
    stub(tmp_path, monkeypatch, '{"outcome": "defer", "why": "' + ESCAPE + 'd83d' + ESCAPE + 'de00"}')
    assert bridge.decide("read", b"{}") is None
