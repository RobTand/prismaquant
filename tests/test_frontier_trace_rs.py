"""The opt-in Rust bootstrap and route-trace engine may change speed, never an outcome.

Unset config runs the Python reference. A configured engine that is unusable, crashes, or answers
wrongly raises; only exit status 2 with no output, or input outside the exact domain, runs Python.
"""
import hashlib
import json
import os
import struct
import subprocess

import pytest

from prismaquant import frontier_trace_rs as rs
from prismaquant.measured_runtime_prices import bootstrap_sum

REAL = {k: os.environ[k] for k in (rs.BINARY_ENV, rs.PIN_ENV) if k in os.environ}
ROWS = [[1.5, 2.5, 4.0], [2.0, 2.0, 9.0, 3.5]]
HEADER = {"rank": 0, "world_size": 1, "rank_source": "torch.distributed", "rank_conflict": None,
          "platform": "sm121", "identity_version": 1, "present": sorted(
              ["rank", "world_size", "rank_source", "rank_conflict", "platform", "identity_version"])}
TRACE = {"schema": rs.TRACE_SCHEMA, "grade": "exact", "header": HEADER, "histogram": {"f/dense/c": 2},
         "token_counts": [1, 4], "symbols": ["s"], "decoders": ["d"], "residencies": ["r"],
         "modules": {"a": "f/dense/c", "b": "f/dense/c"}}


@pytest.fixture(autouse=True)
def engine_off(monkeypatch):
    for name in (rs.BINARY_ENV, rs.PIN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rs.ALWAYS_ENV, "1")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """Install a shell script as the pinned engine; ``reply`` is what it prints, ``code`` its exit."""
    def install(code=0, reply=b"", name="engine"):
        (tmp_path / "reply").write_bytes(reply)
        path = tmp_path / name
        path.write_text(f"#!/bin/sh\ncat > {tmp_path}/stdin.$1\ncat {tmp_path}/reply\nexit {code}\n")
        path.chmod(0o755)
        monkeypatch.setenv(rs.BINARY_ENV, str(path))
        monkeypatch.setenv(rs.PIN_ENV, hashlib.sha256(path.read_bytes()).hexdigest())
        return path
    return install


def trace(reply, **kw):
    return json.dumps(reply, **kw).encode()


def test_unset_config_answers_nothing():
    assert rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0) is None and rs.route_trace(b"{}") is None


@pytest.mark.parametrize("env", [
    {rs.BINARY_ENV: "/bin/sh"}, {rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: ""}, {rs.BINARY_ENV: "sh", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: "A" * 64}, {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: "0" * 63},
])
def test_bad_config_raises_before_the_input_is_judged(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.bootstrap([[1]], draws=0, seed=-1, offset_ms=1)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(object())


def test_binary_that_is_not_the_pinned_regular_file_raises(engine, tmp_path, monkeypatch):
    path = engine()
    link, fifo = tmp_path / "link", tmp_path / "fifo"
    link.symlink_to(path)
    os.mkfifo(fifo)
    for bad in (link, fifo, tmp_path, tmp_path / "missing"):
        monkeypatch.setenv(rs.BINARY_ENV, str(bad))
        with pytest.raises(rs.FrontierTraceRsError):
            rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0)
    monkeypatch.setenv(rs.BINARY_ENV, str(path))
    monkeypatch.setenv(rs.PIN_ENV, "0" * 64)
    with pytest.raises(rs.FrontierTraceRsError, match="does not hash"):
        rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0)


def test_the_hash_binds_the_bytes_that_run(engine):
    path = engine(reply=b"original")
    fd = rs._sealed_binary(str(path), os.environ[rs.PIN_ENV])
    path.write_text("#!/bin/sh\necho swapped\n")
    try:
        ran = subprocess.run([f"/proc/self/fd/{fd}", "x"], input=b"", capture_output=True, pass_fds=(fd,))
        assert ran.stdout == b"original"
        with pytest.raises(OSError):
            os.write(fd, b"x")
    finally:
        os.close(fd)


@pytest.mark.parametrize("code,reply", [(2, b"x"), (3, b""), (1, b""), (101, b""), (137, b""), (0, b"")])
def test_engine_status_other_than_a_clean_decline_raises(engine, code, reply):
    engine(code=code, reply=reply)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0)


def test_clean_decline_runs_python(engine):
    engine(code=2)
    assert rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0) is None
    assert rs.route_trace(b"{}") is None
    assert bootstrap_sum(ROWS, draws=9, seed=1, offset_ms=0.0)["draws"] == 9


@pytest.mark.parametrize("tails", [(1.0, 2.0), (3.0, 2.0, 1.0), (float("nan"), 1.0, 2.0)])
def test_malformed_or_unordered_bootstrap_replies_raise(engine, tails):
    engine(reply=struct.pack(f"<{len(tails)}d", *tails))
    with pytest.raises(rs.FrontierTraceRsError):
        rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0)


def test_bootstrap_request_and_reply_wire(engine, tmp_path):
    engine(reply=struct.pack("<3d", 1.0, 2.0, 3.0))
    assert rs.bootstrap(ROWS, draws=9, seed=2**64 - 1, offset_ms=-0.0) == (1.0, 2.0, 3.0)
    raw = (tmp_path / "stdin.bootstrap").read_bytes()
    assert struct.unpack_from("<4Q", raw) == (9, 2**64 - 1, struct.unpack("<Q", struct.pack("<d", -0.0))[0], 2)
    assert struct.unpack_from("<Q3d", raw, 32) == (3, 1.5, 2.5, 4.0) and len(raw) == 32 + 8 * 4 + 8 * 5


@pytest.mark.parametrize("args", [
    dict(rows=[[1]], draws=9, seed=1, offset=0.0), dict(rows=[[True]], draws=9, seed=1, offset=0.0),
    dict(rows=[[float("nan")]], draws=9, seed=1, offset=0.0), dict(rows=[[float("inf")]], draws=9, seed=1, offset=0.0),
    dict(rows=[[]], draws=9, seed=1, offset=0.0), dict(rows=ROWS, draws=0, seed=1, offset=0.0),
    dict(rows=ROWS, draws=True, seed=1, offset=0.0), dict(rows=ROWS, draws=9, seed=-1, offset=0.0),
    dict(rows=ROWS, draws=9, seed=2**64, offset=0.0), dict(rows=ROWS, draws=9, seed=1, offset=0),
    dict(rows=ROWS, draws=9, seed=1, offset=float("inf")), dict(rows=ROWS, draws=10**9, seed=1, offset=0.0),
])
def test_input_outside_the_exact_domain_never_reaches_the_engine(engine, args):
    engine(code=17)
    assert rs.bootstrap(args["rows"], draws=args["draws"], seed=args["seed"], offset_ms=args["offset"]) is None


def test_size_floors_keep_small_inputs_in_python(engine, monkeypatch):
    engine(code=17)
    monkeypatch.delenv(rs.ALWAYS_ENV)
    assert rs.bootstrap(ROWS, draws=9, seed=1, offset_ms=0.0) is None and rs.route_trace(b"{}") is None


def test_trace_reply_is_accepted_only_when_it_satisfies_the_contract(engine):
    engine(reply=trace(TRACE))
    header, grade, served, modules = rs.route_trace(b"{}")
    assert (grade, list(header), modules) == ("exact", [*HEADER], TRACE["modules"])
    assert list(served) == ["histogram", "token_counts", "symbols", "decoders", "residencies"]
    assert rs.route_trace('{"x": "\ud800"}') is None


@pytest.mark.parametrize("change", [
    {"schema": "x"}, {"grade": "other"}, {"extra": 1}, {"histogram": {}}, {"histogram": {"f/dense/c": 3}},
    {"histogram": {"f/dense/c": True}}, {"token_counts": [4, 1]}, {"token_counts": [-1]}, {"symbols": ["b", "a"]},
    {"modules": None}, {"modules": {"b": "f/dense/c", "a": "f/dense/c"}}, {"modules": {"a": 1, "b": "x"}},
    {"header": {**HEADER, "present": ["rank"]}}, {"header": {k: v for k, v in HEADER.items() if k != "rank"}},
    {"grade": "histogram"},
])
def test_wrong_typed_or_inconsistent_trace_replies_raise(engine, change):
    engine(reply=trace({**TRACE, **change}))
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


@pytest.mark.parametrize("body", [b"", b"{", b'{"schema": 1} x', b'{"a":1,"a":2}', b'{"x": NaN}', b"[]", b"\xff"])
def test_unreadable_trace_replies_raise(engine, body):
    engine(reply=body)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


@pytest.mark.skipif(len(REAL) != 2, reason="no real engine configured (PQ_FRONTIER_TRACE_RS, PQ_FRONTIER_TRACE_RS_SHA256)")
def test_real_engine_matches_python_bit_for_bit(monkeypatch):
    for key, value in REAL.items():
        monkeypatch.setenv(key, value)
    on = bootstrap_sum(ROWS, draws=400, seed=237, offset_ms=3.0)
    for key in REAL:
        monkeypatch.delenv(key)
    off = bootstrap_sum(ROWS, draws=400, seed=237, offset_ms=3.0)
    assert on == off and [x.hex() for x in (on["p2.5"], on["p50"], on["p97.5"])] == [x.hex() for x in (off["p2.5"], off["p50"], off["p97.5"])]
