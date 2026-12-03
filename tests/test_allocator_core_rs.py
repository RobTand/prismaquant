"""pq-allocator-core-rs bridge (#5660): fail-closed configuration and engine parity.

The configuration tests always run. The parity tests also always run: with
``PQ_ALLOCATOR_CORE_RS_LIB`` unset both sides are the Python reference and the
test asserts the kernel never ran; with it set, every in-domain case must be
answered by Rust and match the reference exactly.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import random

import pytest

from prismaquant import allocator_core_rs as rs
from prismaquant.allocator_solver import Candidate, _dp_options, solve_allocation

CONFIGURED = bool(os.environ.get(rs.LIB_ENV))
GOOD_PIN = "0" * 64


@pytest.fixture
def clean_env(monkeypatch):
    for name in (rs.ENGINE_ENV, rs.LIB_ENV, rs.SHA_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _refusal(match):
    with pytest.raises(rs.AllocatorCoreError, match=match):
        # Empty inputs return before any eligibility check: the config is read first.
        solve_allocation({}, {}, 4.0)


@pytest.mark.parametrize("env, match", [
    ({rs.ENGINE_ENV: "fast"}, "auto, python or rust"),
    ({rs.ENGINE_ENV: "rust"}, "requires PQ_ALLOCATOR_CORE_RS_LIB"),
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
    for name, match in [("link.so", "cannot open"), ("fifo.so", "not a regular file"), ("", "not a regular file"),
                        ("lib.so", "cannot load")]:  # the pin matches, but the bytes are not a library
        clean_env.setenv(rs.LIB_ENV, str(tmp_path / name))
        _refusal(match)
    clean_env.setenv(rs.LIB_ENV, str(real))
    clean_env.setenv(rs.SHA_ENV, GOOD_PIN)
    _refusal("SHA-256 mismatch")


def test_python_engine_checks_the_config_but_never_loads_the_library(clean_env):
    clean_env.setenv(rs.ENGINE_ENV, "python")
    clean_env.setenv(rs.LIB_ENV, "/nonexistent/libpq.so")
    _refusal("SHA-256")
    clean_env.setenv(rs.SHA_ENV, GOOD_PIN)
    assert rs.engine() is None


class _Stub:
    """A library double: the DP returns ``code`` and writes ``value`` to every unit's output."""

    def __init__(self, code, value=None):
        self.code, self.value = code, value

    def pqalloc_dp(self, n_units, *args):
        for unit in range(n_units if self.value is not None else 0):
            ctypes.c_int64.from_address(args[-1] + 8 * unit).value = self.value
        return self.code


def _toy():
    stats = {f"u{i}": {"n_params": 1000} for i in range(3)}
    return stats, {n: [Candidate("NVFP4", 4.5, 562, 2.0), Candidate("FP8", 8.25, 1031, 0.5)] for n in stats}


@pytest.mark.parametrize("code, value", [(3, None), (99, None), (-1, None), (0, 2), (0, -1)])
def test_internal_errors_and_invalid_replies_raise(monkeypatch, code, value):
    monkeypatch.setattr(rs, "engine", lambda: _Stub(code, value))
    with pytest.raises(rs.AllocatorCoreError):
        solve_allocation(*_toy(), 6.0)


def test_answers_and_declines_are_taken_as_given(clean_env):
    want = solve_allocation(*_toy(), 6.0)
    clean_env.setattr(rs, "engine", lambda: _Stub(2))
    before = dict(rs.declines)
    assert repr(solve_allocation(*_toy(), 6.0)) == repr(want)  # a decline runs the reference
    assert rs.declines["dp"] == before["dp"] + 1
    clean_env.setattr(rs, "engine", lambda: _Stub(1))
    assert solve_allocation(*_toy(), 6.0) is None
    clean_env.setattr(rs, "engine", lambda: _Stub(0, 1))
    assert set(solve_allocation(*_toy(), 6.0)[0].values()) == {"FP8"}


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
    """True when the reference reaches the DP and every in-range gain is a float."""
    try:
        total = sum(s["n_params"] for s in stats.values())
        baselines = {n: min(cs, key=lambda c: c.bits_per_param) for n, cs in candidates.items()}
        floor = sum(baselines[n].bits_per_param * stats[n]["n_params"] for n in candidates) / total
        n_bins = int(round((target - floor) / precision)) + 2
        gains = [g for n, cs in candidates.items() for _, g, _ in
                 _dp_options(baselines[n], cs, stats[n]["n_params"] / total, n_bins, precision)]
    except Exception:  # noqa: BLE001 - the reference raises before the DP
        return False
    return target >= floor - 1e-6 and all(isinstance(g, float) for g in gains)


def _inf_baseline_case():
    """Gain inf - inf = NaN is never written, so bin 0 stays unreached and the backtrack falls back."""
    stats = {"u0": {"n_params": 1000}, "u1": {"n_params": 1000}}
    return stats, {"u0": [Candidate("F0", 4.5, 562, math.inf)],
                   "u1": [Candidate("F0", 4.5, 562, 1e300), Candidate("F1", 8.25, 1031, 0.0)]}, 7.0, 0.01


def test_an_inf_baseline_takes_the_fallback_backtrack():
    assignment, _ = solve_allocation(*_inf_baseline_case())
    assert list(assignment.items()) == [("u1", "F1"), ("u0", "F0")]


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
        monkeypatch.setenv(rs.ENGINE_ENV, "python")
        want = _outcome(solve_allocation, stats, candidates, target, precision)
        monkeypatch.delenv(rs.ENGINE_ENV)
        assert _same(got, want), (stats, candidates, target, precision)
        in_domain += _dp_in_domain(stats, candidates, target, precision)
        cases += 1
    print("allocator-core-rs differential", {"cases": cases, "answered": answered, "in_domain": in_domain})
    assert in_domain > cases // 3
    assert answered == (in_domain if CONFIGURED else 0)
