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
from prismaquant.allocator import _kneedle_convex_decreasing
from prismaquant.allocator_solver import Candidate, _dp_options, prune_dominated, solve_allocation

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
    with pytest.raises(rs.AllocatorCoreError, match=match):
        _kneedle_convex_decreasing([], [])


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
    for name, match in [("link.so", "cannot open"), ("fifo.so", "not a regular file"), ("", "not a regular file")]:
        clean_env.setenv(rs.LIB_ENV, str(tmp_path / name))
        _refusal(match)
    clean_env.setenv(rs.LIB_ENV, str(real))
    clean_env.setenv(rs.SHA_ENV, GOOD_PIN)
    _refusal("SHA-256 mismatch")


def test_python_engine_never_loads_the_library(clean_env):
    clean_env.setenv(rs.ENGINE_ENV, "python")
    clean_env.setenv(rs.LIB_ENV, "/nonexistent/libpq.so")
    assert rs.engine() is None


class _Stub:
    """A library double: every kernel returns ``code`` and writes ``value`` to its first output."""

    def __init__(self, code, value=None):
        self.code, self.value = code, value

    def _reply(self, out):
        if self.value is not None:
            ctypes.c_int64.from_address(out).value = self.value
        return self.code

    def pqalloc_dp(self, *args):
        return self._reply(args[-1])

    def pqalloc_kneedle(self, n, x, y, out):
        return self._reply(out)

    def pqalloc_prune(self, n, size, cost, out, count):
        return self._reply(count)


def _toy():
    stats = {f"u{i}": {"n_params": 1000} for i in range(3)}
    return stats, {n: [Candidate("NVFP4", 4.5, 562, 2.0), Candidate("FP8", 8.25, 1031, 0.5)] for n in stats}


_CALLS = {
    "dp": lambda: solve_allocation(*_toy(), 6.0),
    "kneedle": lambda: _kneedle_convex_decreasing([1.0, 2.0, 3.0], [3.0, 1.0, 0.5]),
    "prune": lambda: prune_dominated([(2, 0.5, "b"), (1, 1.0, "a")]),
}


@pytest.mark.parametrize("kernel", _CALLS)
@pytest.mark.parametrize("code, value", [(3, None), (99, None), (-1, None), (0, 7)])
def test_internal_errors_and_invalid_replies_raise(monkeypatch, kernel, code, value):
    monkeypatch.setattr(rs, "engine", lambda: _Stub(code, value))
    with pytest.raises(rs.AllocatorCoreError):
        _CALLS[kernel]()


@pytest.mark.parametrize("kernel", _CALLS)
def test_a_decline_runs_the_reference(clean_env, kernel):
    want = _CALLS[kernel]()
    clean_env.setattr(rs, "engine", lambda: _Stub(2))
    before = rs.declines[kernel]
    assert repr(_CALLS[kernel]()) == repr(want)
    assert rs.declines[kernel] == before + 1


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


def test_engine_parity_differential(monkeypatch):
    rng = random.Random(5660)
    answered = {k: 0 for k in rs.calls}
    in_domain = {k: 0 for k in rs.calls}
    for _ in range(4000):
        stats, candidates, target, precision = _case(rng)
        losses = [c.predicted_dloss for cs in candidates.values() for c in cs]
        x = sorted(rng.uniform(4, 9) for _ in range(rng.randint(0, 12)))
        y = [rng.choice([rng.uniform(0, 5), *_LOSSES]) for _ in x]
        rows = [(int(c.memory_bytes), c.predicted_dloss, c.fmt) for cs in candidates.values() for c in cs]
        before = dict(rs.calls)
        got = [_outcome(solve_allocation, stats, candidates, target, precision),
               _outcome(_kneedle_convex_decreasing, x, y), _outcome(prune_dominated, rows)]
        for kernel in rs.calls:
            answered[kernel] += rs.calls[kernel] - before[kernel]
        monkeypatch.setenv(rs.ENGINE_ENV, "python")
        want = [_outcome(solve_allocation, stats, candidates, target, precision),
                _outcome(_kneedle_convex_decreasing, x, y), _outcome(prune_dominated, rows)]
        monkeypatch.delenv(rs.ENGINE_ENV)
        assert all(map(_same, got, want)), (stats, candidates, target, precision, x, y)
        in_domain["dp"] += _dp_in_domain(stats, candidates, target, precision)
        in_domain["kneedle"] += 1
        in_domain["prune"] += all(isinstance(v, float) and not math.isnan(v) for v in losses)
    print("allocator-core-rs differential", {"answered": answered, "in_domain": in_domain})
    assert answered == (in_domain if CONFIGURED else {k: 0 for k in rs.calls})
