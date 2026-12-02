"""The measured-price kernel's process boundary, checked against stand-in binaries.

The real kernel's bit-for-bit agreement with Python is shown by
rust/crates/pq-measured-prices-rs/differential.py in the Flux job that builds it.
"""
import json
import stat
import sys

import pytest

from prismaquant import measured_prices_rs as bridge
from prismaquant.digests import bytes_sha256hex
from prismaquant.measured_runtime_prices import (
    bootstrap_sum, parse_measured_runtime_table, parse_runtime_context)
from tests.test_measured_runtime_prices import NOW, SHA, payload  # noqa: F401 (fixture)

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


def test_declined_measurements_take_the_python_path(tmp_path, monkeypatch, payload):  # noqa: F811
    context = parse_runtime_context(payload["context"])
    reference = parse_measured_runtime_table(payload, expected_context=context, expected_cost_sha256=SHA, now=NOW)
    medians = "print(json.dumps({'schema': 'prismaquant.measured_prices.result.v1', 'status': 'ok', 'medians': %s}))"
    for reply in ("[None, None, None, None]", "[2.0, None, 6.0, None]"):
        kernel(tmp_path, monkeypatch, medians % reply)
        table = parse_measured_runtime_table(payload, expected_context=context, expected_cost_sha256=SHA, now=NOW)
        assert table.identity() == reference.identity() and table.rows == reference.rows
    # A kernel median that disagrees with the declared resource time is refused.
    kernel(tmp_path, monkeypatch, medians % "[2.5, None, 6.0, None]")
    with pytest.raises(Exception, match="resource times must equal medians"):
        parse_measured_runtime_table(payload, expected_context=context, expected_cost_sha256=SHA, now=NOW)
