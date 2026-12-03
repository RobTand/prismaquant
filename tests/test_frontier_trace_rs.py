"""The opt-in Rust route-trace engine may change speed, never an outcome.

Unset config runs the Python reference. A configured engine that is unusable, crashes, or answers
wrongly raises; only exit status 2 with no output, or input outside the exact domain, runs Python.
"""
import hashlib
import json
import os
import subprocess
import threading

import pytest

from prismaquant import frontier_trace_rs as rs

REAL = {k: os.environ[k] for k in (rs.BINARY_ENV, rs.PIN_ENV) if k in os.environ}
FIELDS = ["rank", "world_size", "rank_source", "rank_conflict", "platform", "identity_version"]
HEADER = {"rank": 0, "world_size": 1, "rank_source": "torch.distributed", "rank_conflict": None,
          "platform": "sm121", "identity_version": 1, "present": sorted(FIELDS)}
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
    def install(code=0, reply=b"", name="engine", mode=0o755):
        (tmp_path / "reply").write_bytes(reply)
        path = tmp_path / name
        path.write_text(f"#!/bin/sh\ncat > {tmp_path}/stdin\ncat {tmp_path}/reply\nexit {code}\n")
        path.chmod(mode)
        monkeypatch.setenv(rs.BINARY_ENV, str(path))
        monkeypatch.setenv(rs.PIN_ENV, hashlib.sha256(path.read_bytes()).hexdigest())
        return path
    return install


def trace(reply):
    return json.dumps(reply).encode()


def test_unset_config_answers_nothing():
    assert rs.route_trace(b"{}") is None


@pytest.mark.parametrize("env", [
    {rs.BINARY_ENV: "/bin/sh"}, {rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: " ", rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: " /bin/sh", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: ""}, {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: " " * 64},
    {rs.BINARY_ENV: "sh", rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "./sh", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "//bin/sh", rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "/bin//sh", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "/bin/./sh", rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "/bin/../bin/sh", rs.PIN_ENV: "0" * 64},
    {rs.BINARY_ENV: "/bin/sh/", rs.PIN_ENV: "0" * 64}, {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: "A" * 64},
    {rs.BINARY_ENV: "/bin/sh", rs.PIN_ENV: "0" * 63},
])
@pytest.mark.parametrize("payload", [object(), b"{}"])
def test_bad_config_raises_before_the_input_is_judged(monkeypatch, env, payload):
    monkeypatch.delenv(rs.ALWAYS_ENV)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(payload)


def test_a_binary_that_is_not_the_pinned_executable_regular_file_raises_before_the_floor(engine, tmp_path, monkeypatch):
    path = engine()
    pin = os.environ[rs.PIN_ENV]
    real = tmp_path / "real"
    real.mkdir()
    (real / "engine").write_bytes(path.read_bytes())
    (real / "engine").chmod(0o755)
    (tmp_path / "parent").symlink_to(real)
    (tmp_path / "leaf").symlink_to(path)
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "plain").write_bytes(path.read_bytes())
    (tmp_path / "plain").chmod(0o644)
    monkeypatch.delenv(rs.ALWAYS_ENV)
    for bad in (tmp_path / "parent" / "engine", tmp_path / "leaf", tmp_path / "fifo", tmp_path, tmp_path / "missing",
                tmp_path / "plain"):
        monkeypatch.setenv(rs.BINARY_ENV, str(bad))
        monkeypatch.setenv(rs.PIN_ENV, pin)
        with pytest.raises(rs.FrontierTraceRsError):
            rs.route_trace(b"{}")
    monkeypatch.setenv(rs.BINARY_ENV, str(path))
    monkeypatch.setenv(rs.PIN_ENV, "0" * 64)
    with pytest.raises(rs.FrontierTraceRsError, match="does not hash"):
        rs.route_trace(b"{}")


def test_the_hash_binds_the_bytes_that_run(engine):
    path = engine(reply=b"original")
    memfd = rs._engine(rs._pinned_engine_config())
    path.write_text("#!/bin/sh\necho swapped\n")
    ran = subprocess.run([f"/proc/self/fd/{memfd}"], input=b"", capture_output=True, pass_fds=(memfd,))
    assert ran.stdout == b"original"
    with pytest.raises(OSError):
        os.write(memfd, b"x")
    with pytest.raises(rs.FrontierTraceRsError, match="does not hash"):  # the file changed: re-read and refused
        rs.route_trace(b"{}")


def test_one_sealed_copy_serves_every_thread(engine):
    engine(reply=trace(TRACE))
    first, seen, errors = rs._engine(rs._pinned_engine_config()), set(), []

    def call():
        try:
            seen.add(rs._engine(rs._pinned_engine_config()))
            assert rs.route_trace(b"{}")[1] == "exact"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=call) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and seen == {first}


def test_a_failed_seal_closes_its_descriptor(engine, monkeypatch):
    engine()
    made = []
    real = rs._memfd_create
    monkeypatch.setattr(rs, "_memfd_create", lambda name: made.append(real(name)) or made[-1])
    monkeypatch.setattr(rs, "_write_all", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        rs.route_trace(b"{}")
    for fd in made:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_the_libc_fallback_makes_a_memfd(monkeypatch):
    monkeypatch.delattr(os, "memfd_create", raising=False)
    monkeypatch.setattr(rs, "_libc_memfd_create", None)
    fd = rs._memfd_create("probe")
    os.write(fd, b"x")
    os.close(fd)
    assert rs._libc_memfd_create.restype is not None and rs._libc_memfd_create.argtypes


@pytest.mark.parametrize("code,reply", [(2, b"x"), (3, b""), (1, b""), (101, b""), (137, b""), (0, b"")])
def test_engine_status_other_than_a_clean_decline_raises(engine, code, reply):
    engine(code=code, reply=reply)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


def test_clean_decline_runs_python(engine):
    engine(code=2)
    assert rs.route_trace(b"{}") is None


@pytest.mark.parametrize("payload", [{"schema": 1}, bytearray(b"{}"), "\ud800", None, 7])
def test_input_outside_the_exact_domain_never_reaches_the_engine(engine, payload):
    engine(code=17)
    assert rs.route_trace(payload) is None


def test_the_size_floor_keeps_small_traces_in_python(engine, monkeypatch):
    engine(code=17)
    monkeypatch.delenv(rs.ALWAYS_ENV)
    assert rs.route_trace(b"{}") is None


def test_a_valid_reply_is_unpacked_in_gate_order(engine):
    engine(reply=trace(TRACE))
    header, grade, served, modules = rs.route_trace(b"{}")
    assert (grade, list(header), modules) == ("exact", [*HEADER], TRACE["modules"])
    assert list(served) == ["histogram", "token_counts", "symbols", "decoders", "residencies"]


@pytest.mark.parametrize("change", [
    {"schema": "x"}, {"grade": "other"}, {"extra": 1}, {"histogram": {}}, {"histogram": {"f/dense/c": 3}},
    {"histogram": {"f/dense/c": True}}, {"token_counts": [4, 1]}, {"token_counts": [-1]}, {"token_counts": [True]},
    {"token_counts": "ab"}, {"symbols": ["b", "a"]}, {"symbols": "s"}, {"symbols": ["\ud800"]},
    {"modules": None}, {"modules": {"b": "f/dense/c", "a": "f/dense/c"}}, {"modules": {"a": 1, "b": "x"}},
    {"modules": {"\ud800": "f/dense/c", "b": "f/dense/c"}},
    {"header": {**HEADER, "present": ["rank"]}}, {"header": {k: v for k, v in HEADER.items() if k != "rank"}},
    {"header": {**HEADER, "rank_source": "\udfff"}}, {"grade": "histogram"},
])
def test_wrong_typed_or_inconsistent_trace_replies_raise(engine, change):
    engine(reply=trace({**TRACE, **change}))
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


@pytest.mark.parametrize("body", [b"", b"{", b'{"schema": 1} x', b'{"a":1,"a":2}', b'{"x": NaN}', b'{"x": Infinity}',
                                  b"[]", b"\xff", b"\xed\xa0\x80", b"null"])
def test_unreadable_trace_replies_raise(engine, body):
    engine(reply=body)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


@pytest.mark.skipif(len(REAL) != 2, reason="no real engine configured (PQ_FRONTIER_TRACE_RS, PQ_FRONTIER_TRACE_RS_SHA256)")
def test_real_engine_answers_a_legacy_trace(monkeypatch):
    for key, value in REAL.items():
        monkeypatch.setenv(key, value)
    entry = {"policy": "fam:res", "shape": "M1:N2:K3", "symbol": "s", "decoder": "d", "contract": "c", "kind": "dense",
             "launches": 1, "modules": 2}
    header, grade, served, modules = rs.route_trace(json.dumps({"schema": "tessera.route_trace/1", "entries": [entry]}))
    assert (grade, modules, served["histogram"], header["present"]) == ("histogram", None, {"fam/dense/c": 2}, [])
