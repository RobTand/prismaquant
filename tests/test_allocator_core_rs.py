"""pq-allocator-core-rs bridge (#5660): fail-closed configuration and engine parity.

The configuration tests always run. The parity tests also always run: with
``PQ_ALLOCATOR_CORE_RS_LIB`` unset both sides are the Python reference and the
test asserts the kernel never ran; with it set, every in-domain case must be
answered by Rust and match the reference exactly.
"""
from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import math
import os
import random
import struct
import sys
import threading
import warnings

import numpy as np
import pytest

from prismaquant import allocator_core_rs as rs, rust_engines
from prismaquant.allocator_solver import Candidate, _dp_options, solve_allocation


def _configured():
    """True when an engine resolves: from its variables, this checkout's build or the fleet build."""
    try:
        return bool(rust_engines.locate_engine("pq-allocator-core-rs"))
    except rust_engines.RustEnvError:
        return False


CONFIGURED = _configured()
GOOD_PIN = "0" * 64
_RUST_ENGINE = rs.allocator_core_engine


def _use(monkeypatch, engine):
    """Select the Python reference (``python``) or the configured Rust engine."""
    monkeypatch.setattr(rs, "allocator_core_engine", (lambda: None) if engine == "python" else _RUST_ENGINE)


@pytest.fixture
def clean_env(monkeypatch):
    for name in (rs.ENGINE_ENV, rs.LIB_ENV, rs.SHA_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rust_engines, "_manifest_docs", lambda: ())
    monkeypatch.setattr(rust_engines, "_engines", {})
    return monkeypatch


def _refusal(match):
    with pytest.raises((rs.AllocatorCoreError, rust_engines.RustEnvError), match=match):
        # Empty inputs return before any eligibility check: the config is read first.
        solve_allocation({}, {}, 4.0)


@pytest.mark.parametrize("env, match", [
    ({rs.ENGINE_ENV: "fast"}, "must be rust, not 'fast'"),
    ({rs.ENGINE_ENV: "auto"}, "must be rust, not 'auto'"),
    ({rs.ENGINE_ENV: "python"}, "must be rust, not 'python'"),
    ({}, "no pq-allocator-core-rs engine: set PQ_ALLOCATOR_CORE_RS_LIB"),
    ({rs.ENGINE_ENV: "rust"}, "no pq-allocator-core-rs engine"),
    ({rs.SHA_ENV: GOOD_PIN}, "set without"),
    ({rs.LIB_ENV: "/x.so"}, "SHA-256"),
    ({rs.LIB_ENV: "/x.so", rs.SHA_ENV: ""}, "SHA-256"),
    ({rs.LIB_ENV: "/x.so", rs.SHA_ENV: GOOD_PIN.upper()[:-1] + "A"}, "SHA-256"),
    ({rs.LIB_ENV: "libpq.so", rs.SHA_ENV: GOOD_PIN}, "absolute path"),
    ({rs.LIB_ENV: "", rs.SHA_ENV: GOOD_PIN}, "absolute path"),
    ({rs.LIB_ENV: "/nonexistent/libpq.so", rs.SHA_ENV: GOOD_PIN}, "cannot open"),
])
def test_bad_configuration_raises_before_input(clean_env, env, match):
    for name, value in env.items():
        clean_env.setenv(name, value)
    _refusal(match)


def test_symlink_fifo_directory_and_wrong_bytes_are_refused(clean_env, tmp_path):
    real = tmp_path / "lib.so"
    real.write_bytes(b"\x7fELF not a library")
    (tmp_path / "link.so").symlink_to(real)
    os.mkfifo(tmp_path / "fifo.so")
    pin = hashlib.sha256(real.read_bytes()).hexdigest()
    clean_env.setenv(rs.SHA_ENV, pin)
    (tmp_path / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    for name, match in [("link.so", "cannot open"), ("linkdir/lib.so", "cannot open"), ("fifo.so", "not a regular file"),
                        ("", "not a regular file"),
                        ("lib.so", "cannot load")]:  # the pin matches, but the bytes are not a library
        clean_env.setenv(rs.LIB_ENV, str(tmp_path / name))
        _refusal(match)
    clean_env.setenv(rs.LIB_ENV, str(real))
    clean_env.setenv(rs.SHA_ENV, GOOD_PIN)
    _refusal("SHA-256 mismatch")


@pytest.mark.parametrize("path", ["/a/../x.so", "//x.so", "/x.so ", " /x.so", "/a//x.so", "/a/./x.so"])
def test_a_path_that_is_not_normalized_is_refused(clean_env, path):
    clean_env.setenv(rs.SHA_ENV, GOOD_PIN)
    clean_env.setenv(rs.LIB_ENV, path)
    _refusal("normalized absolute path")


class _Stub:
    """A library double: the DP returns ``code`` and writes ``value`` to every unit's output."""

    def __init__(self, code, value=None):
        self.code, self.value = code, value

    def pqalloc_dp(self, n_units, *args):
        self.traps = args[-2]
        for unit in range(n_units if self.value is not None else 0):
            ctypes.c_int64.from_address(args[-1] + 8 * unit).value = self.value
        return self.code


def _toy():
    stats = {f"u{i}": {"n_params": 1000} for i in range(3)}
    return stats, {n: [Candidate("NVFP4", 4.5, 562, 2.0), Candidate("FP8", 8.25, 1031, 0.5)] for n in stats}


@pytest.mark.parametrize("code, value", [(3, None), (99, None), (-1, None), (0, 2), (0, -1)])
def test_internal_errors_and_invalid_replies_raise(monkeypatch, code, value):
    monkeypatch.setattr(rs, "allocator_core_engine", lambda: _Stub(code, value))
    with pytest.raises(rs.AllocatorCoreError):
        solve_allocation(*_toy(), 6.0)


def test_answers_and_declines_are_taken_as_given(clean_env):
    _use(clean_env, "python")  # the reference answers until a stub stands in for the kernel
    want = solve_allocation(*_toy(), 6.0)
    clean_env.setattr(rs, "allocator_core_engine", lambda: _Stub(2))
    before = dict(rs.declines)
    assert repr(solve_allocation(*_toy(), 6.0)) == repr(want)  # a decline runs the reference
    assert rs.declines["dp"] == before["dp"] + 1
    clean_env.setattr(rs, "allocator_core_engine", lambda: _Stub(1))
    assert solve_allocation(*_toy(), 6.0) is None
    clean_env.setattr(rs, "allocator_core_engine", lambda: _Stub(0, 1))
    assert set(solve_allocation(*_toy(), 6.0)[0].values()) == {"FP8"}


def test_float_subclasses_decline_and_numpy_traps_reach_the_kernel(clean_env):
    _use(clean_env, "python")  # the reference answers until a stub stands in for the kernel
    class Loss(float):  # its own arithmetic: the gain it yields is a Loss, not a float
        def __rsub__(self, other):
            return Loss(float(other) - float(self))
    stats, cands = _toy()
    want = solve_allocation(stats, cands, 6.0)
    stub = _Stub(0, 1)
    clean_env.setattr(rs, "allocator_core_engine", lambda: stub)
    for cs in cands.values():
        cs[1].predicted_dloss = Loss(0.5)
    before = rs.declines["dp"]
    assert repr(solve_allocation(stats, cands, 6.0)) == repr(want)
    assert rs.declines["dp"] == before + 1
    for errstate, traps in [({}, 3), ({"all": "ignore"}, 0), ({"all": "ignore", "invalid": "raise"}, 2)]:
        with np.errstate(**errstate):
            solve_allocation(*_toy(), 6.0)
        assert stub.traps == traps


def _overflow_case():
    stats = {"u0": {"n_params": 1000}, "u1": {"n_params": 1000}}
    menu = lambda: [Candidate("F0", 4.5, 562, 1e308), Candidate("F1", 8.25, 1031, 0.0)]  # noqa: E731
    return stats, {"u0": menu(), "u1": menu()}, 9.0, 0.01


@pytest.mark.parametrize("over", ["raise", "warn", "ignore"])
def test_numpy_overflow_reporting_matches_the_reference(monkeypatch, over):
    outcomes, before, case = [], rs.calls["dp"], _overflow_case()
    for engine in ("rust", "python"):
        _use(monkeypatch, engine)
        with np.errstate(over=over), pytest.warns(RuntimeWarning) if over == "warn" else contextlib.nullcontext():
            outcomes.append(_outcome(solve_allocation, *case))
    assert _same(*outcomes)
    assert outcomes[0][0] == ("raise" if over == "raise" else [("u1", "F1"), ("u0", "F1")])
    assert rs.calls["dp"] - before == (CONFIGURED and over == "ignore")  # a reported event declines


def test_concurrent_first_calls_load_the_library_once(clean_env):
    class SignalLock:
        def __init__(self):
            self.inner, self.contended = threading.Lock(), threading.Event()

        def __enter__(self):
            if self.inner.locked():
                self.contended.set()
            self.inner.acquire()

        def __exit__(self, *exc):
            self.inner.release()

    lock, entered, loads, results = SignalLock(), threading.Event(), [], []

    def load(path, pin):
        loads.append(path)
        entered.set()
        assert lock.contended.wait(timeout=30)
        return object()

    clean_env.setattr(rs, "_load_lock", lock, raising=False)
    clean_env.setattr(rs, "_alloc_core_open_library", load)
    clean_env.setenv(rs.LIB_ENV, "/concurrent/lib.so")
    clean_env.setenv(rs.SHA_ENV, "1" * 64)
    first = threading.Thread(target=lambda: results.append(rs.allocator_core_engine()))
    first.start()
    assert entered.wait(timeout=30)
    second = threading.Thread(target=lambda: results.append(rs.allocator_core_engine()))
    second.start()
    first.join(timeout=60)
    second.join(timeout=60)
    assert len(loads) == 1 and len(results) == 2 and results[0] is results[1]


def test_an_interrupted_load_closes_its_memfd(clean_env, tmp_path):
    lib = tmp_path / "interrupt.so"
    lib.write_bytes(b"\x7fELF interrupted")
    fds, memfd, cdll = [], rs._alloc_core_memfd, rs.ctypes.CDLL

    def interrupted(name, *args, **kwargs):
        if name is None:  # libc, for the memfd_create fallback
            return cdll(name, *args, **kwargs)
        raise KeyboardInterrupt

    clean_env.setattr(rs, "_alloc_core_memfd", lambda: fds.append(memfd()) or fds[-1])
    clean_env.setattr(rs.ctypes, "CDLL", interrupted)
    clean_env.setenv(rs.LIB_ENV, str(lib))
    clean_env.setenv(rs.SHA_ENV, hashlib.sha256(lib.read_bytes()).hexdigest())
    with pytest.raises(KeyboardInterrupt):
        rs.allocator_core_engine()
    with pytest.raises(OSError) as closed:
        os.fstat(fds[0])
    assert closed.value.errno == errno.EBADF


def test_a_numpy_scalar_operand_warns_once(clean_env):
    big = np.float64(sys.float_info.max)
    stats = {"u0": {"n_params": 1000}}
    counts = []
    for engine in (None, _Stub(3)):  # the stub raises if it is ever called
        clean_env.setattr(rs, "allocator_core_engine", lambda: engine)
        cands = {"u0": [Candidate("F0", 4.5, 562, big), Candidate("F1", 8.25, 1031, -big)]}
        with warnings.catch_warnings(record=True) as seen, np.errstate(over="warn"):
            warnings.simplefilter("always")
            solve_allocation(stats, cands, 9.0, 0.01)
        counts.append(sum(issubclass(w.category, RuntimeWarning) for w in seen))
    assert counts == [1, 1]


def test_a_rate_type_that_compares_equal_to_float_declines(clean_env):
    _use(clean_env, "python")  # the reference answers until a stub stands in for the kernel
    class Lying(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            return True

    class Rate(float, metaclass=Lying):
        pass

    stats, cands = _toy()
    for cs in cands.values():
        cs[1].bits_per_param = Rate(cs[1].bits_per_param)
    want = solve_allocation(stats, cands, 6.0)
    clean_env.setattr(rs, "allocator_core_engine", lambda: _Stub(3))  # the stub raises if it is ever called
    assert repr(solve_allocation(stats, cands, 6.0)) == repr(want)


def test_a_signaling_nan_gain_raises_invalid_as_numpy_does():
    snan = struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000001))[0]
    lib = rs.allocator_core_engine() if CONFIGURED else None
    for gain in (snan, math.nan):
        try:
            with np.errstate(invalid="raise"):
                np.zeros(2) + gain
            numpy_raises = False
        except FloatingPointError:
            numpy_raises = True
        assert numpy_raises == (gain is snan)
        for invalid in ("raise", "ignore") if lib is not None else ():
            got = rs.dp(lib, 2, [[(0, gain, 0)]], [0], [1], {"over": "ignore", "invalid": invalid})
            assert got is (rs.DECLINED if numpy_raises and invalid == "raise" else None)


def test_an_interrupt_after_the_leaf_open_closes_the_leaf(clean_env, tmp_path):
    (tmp_path / "leaf.so").write_bytes(b"leaf")
    seen, real_open, real_close = {}, os.open, os.close

    def opening(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if path == "leaf.so":
            seen["leaf"] = fd
        return fd

    def closing(fd):
        real_close(fd)
        if "leaf" in seen and fd != seen["leaf"] and not seen.get("fired"):
            seen["fired"] = True
            raise KeyboardInterrupt

    clean_env.setattr(rs.os, "open", opening)
    clean_env.setattr(rs.os, "close", closing)
    with pytest.raises(KeyboardInterrupt):
        rs._open_nofollow(str(tmp_path / "leaf.so"))
    with pytest.raises(OSError) as closed:
        os.fstat(seen["leaf"])
    assert closed.value.errno == errno.EBADF


def test_an_interrupted_memfd_write_leaks_no_descriptor(clean_env, tmp_path):
    lib = tmp_path / "write.so"
    lib.write_bytes(b"\x7fELF write")
    fds, memfd, dup, fdopen = [], rs._alloc_core_memfd, os.dup, os.fdopen

    def writing(fd, mode="r", *args, **kwargs):
        if "w" in mode:
            raise KeyboardInterrupt
        return fdopen(fd, mode, *args, **kwargs)

    clean_env.setattr(rs, "_alloc_core_memfd", lambda: fds.append(memfd()) or fds[-1])
    clean_env.setattr(rs.os, "dup", lambda fd: fds.append(dup(fd)) or fds[-1])
    clean_env.setattr(rs.os, "fdopen", writing)
    clean_env.setenv(rs.LIB_ENV, str(lib))
    clean_env.setenv(rs.SHA_ENV, hashlib.sha256(lib.read_bytes()).hexdigest())
    with pytest.raises(KeyboardInterrupt):
        rs.allocator_core_engine()
    for fd in fds:
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF


# ---- differential parity --------------------------------------------------
_LOSSES = [0.0, -0.0, 5e-324, 1e-310, 1.0, 2.5, 1e14, 1e300, 3e30, -3e30, math.inf, -math.inf, math.nan]


def _loss(rng):
    pick = rng.random()
    if pick < 0.6:
        return rng.uniform(0.0, 10.0)
    if pick < 0.9:
        return rng.choice(_LOSSES)
    return rng.choice([1, True, 10**4300, 2**53 + 1, -(2**63)])  # ineligible: the reference runs


def _case(rng):
    n_units = rng.randint(1, 6)
    stats, candidates = {}, {}
    for i in range(rng.randint(1, n_units)):
        params = rng.choice([1, 16, 1000, 4096, 2**60])
        stats[f"u{i}"] = {"n_params": params}
        bits = rng.sample([4.5, 4.5, 5.0, 6.25, 8.25, 16.0], rng.randint(1, 4))
        candidates[f"u{i}"] = [Candidate(f"F{j}", b, int(b * params / 8), _loss(rng)) for j, b in enumerate(bits)]
    return stats, candidates, rng.uniform(3.0, 17.0), rng.choice([0.5, 0.05, 0.01, 0.003])


def _outcome(fn, *args):
    try:
        result = fn(*args)
    except Exception as exc:  # noqa: BLE001 - exception parity is the point
        return ("raise", type(exc), str(exc))
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict):
        return list(result[0].items()), [(k, id(v)) for k, v in result[1].items()]
    return result


def _same(a, b):
    return a == b or repr(a) == repr(b)


def _dp_in_domain(stats, candidates, target, precision):
    """True when the reference reaches the DP, every loss is a float, and numpy reports no event."""
    try:
        total = sum(s["n_params"] for s in stats.values())
        baselines = {n: min(cs, key=lambda c: c.bits_per_param) for n, cs in candidates.items()}
        floor = sum(baselines[n].bits_per_param * stats[n]["n_params"] for n in candidates) / total
        n_bins = int(round((target - floor) / precision)) + 2
        for n, cs in candidates.items():
            _dp_options(baselines[n], cs, stats[n]["n_params"] / total, n_bins, precision)
        with np.errstate(over="raise", invalid="raise"):
            solve_allocation(stats, candidates, target, precision)  # numpy would report an event
    except Exception:  # noqa: BLE001 - the reference raises before or inside the DP
        return False
    return target >= floor - 1e-6 and all(type(c.predicted_dloss) is float for cs in candidates.values() for c in cs)


def _inf_baseline_case():
    """Gain inf - inf = NaN is never written, so bin 0 stays unreached and the backtrack falls back."""
    stats = {"u0": {"n_params": 1000}, "u1": {"n_params": 1000}}
    return stats, {"u0": [Candidate("F0", 4.5, 562, math.inf)],
                   "u1": [Candidate("F0", 4.5, 562, 1e300), Candidate("F1", 8.25, 1031, 0.0)]}, 7.0, 0.01


def test_an_inf_baseline_takes_the_fallback_backtrack():
    assignment, _ = solve_allocation(*_inf_baseline_case())
    assert list(assignment.items()) == [("u1", "F1"), ("u0", "F0")]


@pytest.mark.parametrize("engine", ["rust", "python"])
def test_a_target_inside_the_floor_tolerance_solves_at_the_floor(monkeypatch, engine):
    """#6093: the floor check admits ``min_bits - 1e-6``, so the bin count must not go below 2."""
    _use(monkeypatch, engine)
    stats, candidates = _toy()  # the floor is exactly 4.5 bits
    for below, unclamped_bins in ((9e-7, -1), (6e-7, 0)):
        assert int(round((4.5 - below - 4.5) / 3e-7)) + 2 == unclamped_bins
        before = rs.calls["dp"]
        assignment, _ = solve_allocation(stats, candidates, 4.5 - below, 3e-7)
        assert set(assignment.values()) == {"NVFP4"}
        assert rs.calls["dp"] - before == (engine == "rust"), "a decline is not a Rust answer"
    assert solve_allocation(stats, candidates, 4.5 - 2e-6, 3e-7) is None


def _large_case(seed, units):
    rng = random.Random(seed)
    stats = {f"u{i}": {"n_params": rng.choice([2**20, 5120 * 1024, 5120 * 5120])} for i in range(units)}
    menu = [(4.5, 1.0), (8.25, 0.05), (16.0, 0.0)]
    return stats, {n: [Candidate(f"F{j}", b, int(b * s["n_params"] / 8), w * rng.lognormvariate(-3, 2))
                       for j, (b, w) in enumerate(menu)] for n, s in stats.items()}, 4.9, 1e-4


def test_engine_parity_differential(monkeypatch):
    rng = random.Random(5660)
    answered = in_domain = cases = 0
    fixed = [_inf_baseline_case(), _large_case(1, 300), _large_case(2, 700)]
    for k in range(6000 + len(fixed)):
        stats, candidates, target, precision = fixed[k - 6000] if k >= 6000 else _case(rng)
        before = rs.calls["dp"]
        got = _outcome(solve_allocation, stats, candidates, target, precision)
        answered += rs.calls["dp"] - before
        _use(monkeypatch, "python")
        want = _outcome(solve_allocation, stats, candidates, target, precision)
        in_domain += _dp_in_domain(stats, candidates, target, precision)
        _use(monkeypatch, "rust")
        assert _same(got, want), (stats, candidates, target, precision)
        cases += 1
    print("allocator-core-rs differential", {"cases": cases, "answered": answered, "in_domain": in_domain})
    assert in_domain > cases // 3
    assert answered == (in_domain if CONFIGURED else 0)
