"""The opt-in Rust route-trace engine may change speed, never an outcome.

Unset config runs the Python reference. A configured engine that is unusable, crashes, or answers
wrongly raises; only exit status 2 with no output, or input outside the exact domain, runs Python.
"""
import errno
import hashlib
import json
import os
import subprocess
import sys
import threading

import pytest

from prismaquant import frontier_trace_rs as rs
from prismaquant import tessera_route_trace_gate as gate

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
        path.write_text(f"#!/bin/sh\necho \"$@\" > {tmp_path}/args\ncat > {tmp_path}/stdin\ncat {tmp_path}/reply\nexit {code}\n")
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
    memfd = rs._ft_engine(rs._pinned_engine_config())
    path.write_text("#!/bin/sh\necho swapped\n")
    ran = subprocess.run([f"/proc/self/fd/{memfd}"], input=b"", capture_output=True, pass_fds=(memfd,))
    assert ran.stdout == b"original"
    with pytest.raises(OSError):
        os.write(memfd, b"x")
    with pytest.raises(rs.FrontierTraceRsError, match="does not hash"):  # the file changed: re-read and refused
        rs.route_trace(b"{}")


def test_one_sealed_copy_serves_every_thread(engine):
    engine(reply=trace(TRACE))
    first, seen, errors = rs._ft_engine(rs._pinned_engine_config()), set(), []

    def call():
        try:
            seen.add(rs._ft_engine(rs._pinned_engine_config()))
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
    real = rs._ft_memfd_create
    monkeypatch.setattr(rs, "_ft_memfd_create", lambda name: made.append(real(name)) or made[-1])
    monkeypatch.setattr(rs, "_write_all", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        rs.route_trace(b"{}")
    for fd in made:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_the_libc_fallback_makes_a_memfd(monkeypatch):
    monkeypatch.delattr(os, "memfd_create", raising=False)
    monkeypatch.setattr(rs, "_libc_memfd_create", None)
    fd = rs._ft_memfd_create("probe")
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
    {"header": {**HEADER, "rank": True}}, {"header": {**HEADER, "world_size": "1"}},
    {"header": {**HEADER, "platform": ""}}, {"header": {**HEADER, "platform": None}},
    {"header": {**HEADER, "rank": 1}}, {"header": {**HEADER, "world_size": 0, "rank": None}},
    {"header": {**HEADER, "rank_source": "unavailable"}}, {"header": {**HEADER, "rank_conflict": {"a": 1}}},
    {"header": {**HEADER, "identity_version": 2}}, {"header": {**HEADER, "identity_version": True}},
    {"grade": "histogram", "modules": None, "header": {**HEADER, "rank": -1}},
    {"grade": "histogram", "modules": None, "header": {**HEADER, "platform": 3}},
])
def test_wrong_typed_or_inconsistent_trace_replies_raise(engine, change):
    engine(reply=trace({**TRACE, **change}))
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


@pytest.mark.parametrize("where", ["rank_conflict", "rank_source"])
@pytest.mark.parametrize("number", [b"1e400", b"-1e400", b"[1, {\"a\": 1e999}]"])
def test_a_reply_holding_a_non_finite_number_raises_and_only_for_that(engine, where, number):
    # a valid histogram-grade header: no identity stamp, and only `where` present, so nothing else can fail it
    header = {**{f: None for f in FIELDS}, "present": [where]}
    body = trace({**TRACE, "grade": "histogram", "modules": None, "header": {**header, where: "MARK"}})
    engine(reply=body.replace(b'"MARK"', b"[1, {\"a\": 1e300}]"))  # positive control: the same reply, finite
    assert rs.route_trace(b"{}")[1] == "histogram"
    engine(reply=body.replace(b'"MARK"', number))
    with pytest.raises(rs.FrontierTraceRsError, match="non-finite"):
        rs.route_trace(b"{}")


@pytest.mark.parametrize("body", [b"", b"{", b'{"schema": 1} x', b'{"a":1,"a":2}', b'{"x": NaN}', b'{"x": Infinity}',
                                  b"[]", b"\xff", b"\xed\xa0\x80", b"null"])
def test_unreadable_trace_replies_raise(engine, body):
    engine(reply=body)
    with pytest.raises(rs.FrontierTraceRsError):
        rs.route_trace(b"{}")


def test_the_active_integer_digit_limit_travels_with_the_request(engine, tmp_path):
    engine(code=2)
    old = sys.get_int_max_str_digits()
    try:
        for limit in (0, 640, 5000):
            sys.set_int_max_str_digits(limit)
            assert rs.route_trace(b"{}") is None
            assert (tmp_path / "args").read_text().split() == ["trace", str(limit)]
    finally:
        sys.set_int_max_str_digits(old)


def test_the_bytes_that_were_hashed_are_checked_on_every_call_whatever_the_stat_says(engine, monkeypatch):
    path = engine(reply=trace(TRACE))
    assert rs.route_trace(b"{}")[1] == "exact"
    snapshot, real_fstat = os.stat(path), os.fstat
    path.write_bytes(path.read_bytes().replace(b"cat", b"cap"))  # same size, other bytes
    os.utime(path, ns=(snapshot.st_atime_ns, snapshot.st_mtime_ns))
    # a stat that reports the old device, inode, size and times, as a forged or coarse clock would
    monkeypatch.setattr(os, "fstat", lambda fd: snapshot if real_fstat(fd).st_ino == snapshot.st_ino else real_fstat(fd))
    with pytest.raises(rs.FrontierTraceRsError, match="does not hash"):
        rs.route_trace(b"{}")


def test_an_interrupt_while_closing_the_parent_directory_leaks_no_descriptor(engine, monkeypatch):
    engine()
    opened, closed, state, close, real_open = [], [], {}, os.close, os.open

    def tracked(path, flags, *a, **k):
        fd = real_open(path, flags, *a, **k)
        opened.append(fd)
        if flags & os.O_NONBLOCK:
            state["leaf"] = fd
        return fd

    def closing(fd):
        closed.append(fd)
        close(fd)
        if "leaf" in state and not state.get("raised"):  # the leaf is open: this is the parent directory's close
            state["raised"] = True
            raise KeyboardInterrupt
    monkeypatch.setattr(os, "open", tracked)
    monkeypatch.setattr(os, "close", closing)
    with pytest.raises(KeyboardInterrupt):
        rs.route_trace(b"{}")
    assert state["leaf"] in opened and state["raised"]
    assert sorted(closed) == sorted(opened)  # every descriptor closed, each exactly once
    for fd in opened:
        with pytest.raises(OSError) as gone:
            os.fstat(fd)
        assert gone.value.errno == errno.EBADF


@pytest.mark.parametrize("fault", ["fstat", "read"])
def test_an_os_error_while_checking_or_reading_the_binary_is_an_engine_error(engine, monkeypatch, fault):
    engine()
    monkeypatch.setattr(os, fault, lambda *a, **k: (_ for _ in ()).throw(OSError(5, "injected")))
    with pytest.raises(rs.FrontierTraceRsError, match="injected"):
        rs.route_trace(b"{}")


def digit_doc(shape):
    entry = {"policy": "fam:res", "shape": shape, "symbol": "s", "decoder": "d", "contract": "c", "kind": "dense",
             "launches": 1, "modules": 2}
    return json.dumps({"schema": "tessera.route_trace/1", "entries": [entry]})


@pytest.mark.skipif(len(REAL) != 2, reason="no real engine configured (PQ_FRONTIER_TRACE_RS, PQ_FRONTIER_TRACE_RS_SHA256)")
@pytest.mark.parametrize("shape", ["M1:N{d}:K3", "M1:N2:K{d}", "M{d}:N2:K3"])
def test_the_real_engine_declines_every_shape_dimension_python_refuses_on_digits(monkeypatch, shape):
    for key, value in REAL.items():
        monkeypatch.setenv(key, value)
    doc = digit_doc(shape.format(d="7" * 4304))
    old = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(4300)
        with pytest.raises(ValueError, match="limit"):
            gate.parse_route_trace_document(doc, where="t")
        assert rs.route_trace(doc) is None
        sys.set_int_max_str_digits(0)
        gate.parse_route_trace_document(doc, where="t")
        assert (rs.route_trace(doc) is not None) == (not shape.startswith("M{d}"))
    finally:
        sys.set_int_max_str_digits(old)


@pytest.mark.skipif(len(REAL) != 2, reason="no real engine configured (PQ_FRONTIER_TRACE_RS, PQ_FRONTIER_TRACE_RS_SHA256)")
def test_real_engine_answers_a_legacy_trace(monkeypatch):
    for key, value in REAL.items():
        monkeypatch.setenv(key, value)
    entry = {"policy": "fam:res", "shape": "M1:N2:K3", "symbol": "s", "decoder": "d", "contract": "c", "kind": "dense",
             "launches": 1, "modules": 2}
    header, grade, served, modules = rs.route_trace(json.dumps({"schema": "tessera.route_trace/1", "entries": [entry]}))
    assert (grade, modules, served["histogram"], header["present"]) == ("histogram", None, {"fam/dense/c": 2}, [])
