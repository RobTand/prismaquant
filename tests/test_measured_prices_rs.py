"""The measured-price kernel's process boundary, checked against stand-in binaries.

The real kernel's bit-for-bit agreement with Python is shown by
rust/crates/pq-measured-prices-rs/differential.py in the Flux job that builds it.
"""
import json
import os
import stat
import sys
from types import SimpleNamespace

import pytest

from prismaquant import measured_prices_rs as bridge
from prismaquant.digests import bytes_sha256hex
from prismaquant.measured_runtime_prices import bootstrap_sum

ROWS = [[1.0, 2.5, 3.0], [0.5, 0.7, 0.9, 1.1]]
REPLIES = {
    "decline": {"schema": bridge.RESULT, "status": "decline", "reason": "stand-in"},
    "values": {"schema": bridge.RESULT, "status": "ok", "values": [1.5, 2.5, 3.5]},
}


def kernel(tmp_path, monkeypatch, body, pin=True):
    """Install a stand-in binary: `body` runs with the decoded request as `request`."""
    program = tmp_path / "pq-measured-prices-rs"
    program.write_text(f"#!{sys.executable}\nimport json, sys\nrequest = json.load(sys.stdin)\n{body}\n")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(bridge.BINARY_ENV, str(program))
    monkeypatch.setenv(bridge.PIN_ENV, bytes_sha256hex(program.read_bytes()) if pin else "0" * 64)
    return tmp_path / "request.json"


def record(tmp_path, reply):
    return (f"open({str(tmp_path / 'request.json')!r}, 'w').write(json.dumps(request))\n"
            f"print(json.dumps({reply!r}))")


def test_unconfigured_runs_the_python_reference(monkeypatch):
    monkeypatch.delenv(bridge.BINARY_ENV, raising=False)
    monkeypatch.delenv(bridge.PIN_ENV, raising=False)
    monkeypatch.setattr(bridge.subprocess, "run", lambda *a, **k: pytest.fail("spawned a kernel"))
    result = bootstrap_sum(ROWS, draws=200, seed=237)
    assert [result["p2.5"], result["p50"], result["p97.5"]] == [1.6, 3.3, 4.0]


def test_configured_kernel_needs_its_pin_and_never_falls_back_silently(tmp_path, monkeypatch):
    monkeypatch.setenv(bridge.BINARY_ENV, str(tmp_path / "absent"))
    monkeypatch.delenv(bridge.PIN_ENV, raising=False)
    with pytest.raises(ValueError, match="trusted binary SHA-256"):
        bootstrap_sum(ROWS, draws=10, seed=1)
    kernel(tmp_path, monkeypatch, "print('{}')", pin=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bootstrap_sum(ROWS, draws=10, seed=1)
    kernel(tmp_path, monkeypatch, "sys.exit(3)")
    with pytest.raises(RuntimeError, match="exited 3"):
        bootstrap_sum(ROWS, draws=10, seed=1)
    kernel(tmp_path, monkeypatch, "print('{\"schema\": \"x\"}')")
    with pytest.raises(RuntimeError, match="malformed"):
        bootstrap_sum(ROWS, draws=10, seed=1)


def test_bootstrap_wire_and_decline(tmp_path, monkeypatch):
    monkeypatch.delenv(bridge.BINARY_ENV, raising=False)
    monkeypatch.delenv(bridge.PIN_ENV, raising=False)
    expected = bootstrap_sum(ROWS, draws=200, seed=3)
    seen = kernel(tmp_path, monkeypatch, record(tmp_path, REPLIES["values"]))
    result = bootstrap_sum(ROWS, draws=200, seed=-(2**40 + 5), offset_ms=2)
    assert (result["p2.5"], result["p50"], result["p97.5"]) == (1.5, 2.5, 3.5)
    request = json.loads(seen.read_text())
    assert request["schema"] == bridge.REQUEST and request["op"] == "bootstrap"
    assert (request["seed_key"], request["indices"], request["offset_ms"]) == ([5, 256], [5, 100, 195], 2.0)
    assert request["rows"] == ROWS and request["multiplicities"] is None
    kernel(tmp_path, monkeypatch, record(tmp_path, REPLIES["decline"]))
    assert bootstrap_sum(ROWS, draws=200, seed=3) == expected


@pytest.mark.parametrize("rows, kwargs", [
    ([[1, 2, 3]], {}), ([[]], {}), ([[float("nan")]], {}), ([], {}), (ROWS, {"offset_ms": 2**60})])
def test_inputs_outside_the_exact_subset_never_reach_the_kernel(tmp_path, monkeypatch, rows, kwargs):
    seen = kernel(tmp_path, monkeypatch, record(tmp_path, REPLIES["values"]))
    try:
        bootstrap_sum(rows, draws=20, seed=1, **kwargs)
    except Exception:  # the reference decides, and may refuse (empty rows)
        pass
    assert not seen.exists()



def test_configuration_is_checked_before_the_input_is_looked_at(tmp_path, monkeypatch):
    kernel(tmp_path, monkeypatch, "pass", pin=False)
    for rows, seed in (([[1, 2, 3]], 1), (ROWS, True), ([], 1)):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            bootstrap_sum(rows, draws=10, seed=seed)
    for pin in ("", " " + "0" * 63, "0" * 64 + "\n", "A" * 64):
        monkeypatch.setenv(bridge.PIN_ENV, pin)
        with pytest.raises(ValueError, match="trusted binary SHA-256"):
            bootstrap_sum([[1, 2, 3]], draws=10, seed=1)
    monkeypatch.delenv(bridge.BINARY_ENV)
    with pytest.raises(ValueError, match="without"):
        bootstrap_sum([[1, 2, 3]], draws=10, seed=1)


def test_binary_is_an_absolute_regular_file_and_never_a_link_or_path_lookup(tmp_path, monkeypatch):
    kernel(tmp_path, monkeypatch, "pass")
    real, pin = os.environ[bridge.BINARY_ENV], os.environ[bridge.PIN_ENV]
    (tmp_path / "link").symlink_to(real)
    os.mkfifo(tmp_path / "fifo")
    for path, message in ((tmp_path / "link", "cannot open"), (tmp_path / "fifo", "not a regular file"),
                          (tmp_path / "absent", "cannot open"), ("pq-measured-prices-rs", "absolute")):
        monkeypatch.setenv(bridge.BINARY_ENV, str(path))
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(ValueError, match=message):
            bootstrap_sum(ROWS, draws=10, seed=1)
    assert pin == bytes_sha256hex(open(real, "rb").read())


def test_the_verified_bytes_are_the_bytes_that_run(tmp_path, monkeypatch):
    kernel(tmp_path, monkeypatch, record(tmp_path, REPLIES["values"]))
    verified = bridge._verified_bytes

    def swap_after_check(path, pin):
        data = verified(path, pin)
        open(path, "w").write("#!/bin/sh\nexit 9\n")
        return data

    monkeypatch.setattr(bridge, "_verified_bytes", swap_after_check)
    result = bootstrap_sum(ROWS, draws=200, seed=1)
    assert (result["p2.5"], result["p50"], result["p97.5"]) == (1.5, 2.5, 3.5)


@pytest.mark.parametrize("reply", [
    [], {"schema": bridge.RESULT}, {"schema": "x", "status": "ok", "values": [1, 2, 3]},
    {"schema": bridge.RESULT, "status": "maybe"},
    {"schema": bridge.RESULT, "status": "decline"},
    {"schema": bridge.RESULT, "status": "ok", "values": [True, 2.0, 3.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": [None, 2.0, 3.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": ["1", "2", "3"]},
    {"schema": bridge.RESULT, "status": "ok", "values": [float("nan"), 2.0, 3.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": [1.0, 2.0, float("inf")]},
    {"schema": bridge.RESULT, "status": "ok", "values": [3.0, 2.0, 1.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": [1.0, 2.0, 3.0, 4.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": [1.0, 2.0]},
    {"schema": bridge.RESULT, "status": "ok", "values": [1.0, 2.0, 3.0], "extra": 1}])
def test_a_malformed_ok_reply_is_refused(tmp_path, monkeypatch, reply):
    kernel(tmp_path, monkeypatch, f"print({json.dumps(reply)!r})")
    with pytest.raises(RuntimeError, match="malformed"):
        bootstrap_sum(ROWS, draws=10, seed=1)


def test_a_count_outside_the_native_subset_declines_to_python(tmp_path, monkeypatch):
    seen = kernel(tmp_path, monkeypatch, record(tmp_path, REPLIES["values"]))
    result = bootstrap_sum([[1.0]], draws=10, seed=1, multiplicities=[2**64])
    assert (result["p2.5"], result["p50"], result["p97.5"]) == (2.0**64,) * 3 and not seen.exists()


@pytest.mark.parametrize("text", [
    '{"schema": "%s", "status": "decline", "status": "ok", "values": [1, 2, 3]}' % bridge.RESULT,
    '{"schema": "%s", "status": "ok", "values": [3, 2, 1], "values": [1, 2, 3]}' % bridge.RESULT])
def test_a_reply_with_a_repeated_key_is_refused(tmp_path, monkeypatch, text):
    kernel(tmp_path, monkeypatch, f"print({text!r})")
    with pytest.raises(RuntimeError, match="malformed"):
        bootstrap_sum(ROWS, draws=10, seed=1)


def test_the_sealed_descriptor_is_closed_when_sealing_fails(tmp_path, monkeypatch):
    kernel(tmp_path, monkeypatch, "pass")
    made = []
    create = bridge._memfd_create
    monkeypatch.setattr(bridge, "_memfd_create", lambda: made.append(create()) or made[-1])
    monkeypatch.setattr(bridge, "fcntl", SimpleNamespace(fcntl=lambda *a: (_ for _ in ()).throw(OSError("seal"))))
    with pytest.raises(OSError, match="seal"):
        bootstrap_sum(ROWS, draws=10, seed=1)
    with pytest.raises(OSError):
        os.fstat(made[0])


def test_a_failing_rows_iterator_cannot_mask_a_bad_pin(tmp_path, monkeypatch):
    kernel(tmp_path, monkeypatch, "pass", pin=False)

    def rows():
        raise KeyError("rows failed")
        yield

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bootstrap_sum(rows(), draws=10, seed=1)
