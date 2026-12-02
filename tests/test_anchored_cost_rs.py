"""Rust anchored-cost engine (#5647): selection, bit parity and refusal parity with Python.

Kernel tests need the built library: set ``PQ_ANCHORED_COST_RS_LIB`` and its SHA-256.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
import random
import struct
from types import SimpleNamespace

import pytest

from prismaquant import anchored_cost, anchored_cost_rs as rs
from prismaquant.anchored_cost import (
    AnchoredCostError, RenderRequest, ScalarRenderResult, SegmentKey, ShapeFit, ShapeObservation,
    anchors_from_results, fit_segment_shape, plan_anchor_requests, price_anchored_candidates,
)
from prismaquant.anchored_shape import AnchoredShapeError, LogShapeObservation, fit_centered_log_shape
from test_anchored_cost import (
    _SyntheticPlugin, _fits, _observations, _receipt, _render_receipts, _segment_candidates, _unit,
)

needs_lib = pytest.mark.skipif(not os.environ.get(rs.LIB_ENV), reason="no pq-anchored-cost-rs library")
CASES = int(os.environ.get("PQ_ANCHORED_COST_PARITY_CASES", "4000"))
EXTREMES = (5e-324, 1e-300, 1e300, 1.7976931348623157e308, 0.0, -0.0, -1.0, math.inf, math.nan)


def _bits(*values) -> tuple[bytes, ...]:
    return tuple(struct.pack("<d", float(v)) for v in values)


def test_engine_selection_never_falls_back_silently(monkeypatch):
    monkeypatch.delenv(rs.LIB_ENV, raising=False)
    monkeypatch.delenv(rs.SHA_ENV, raising=False)
    monkeypatch.setenv(rs.ENGINE_ENV, "python")
    assert rs.engine() is None
    monkeypatch.setenv(rs.ENGINE_ENV, "auto")
    assert rs.engine() is None
    monkeypatch.setenv(rs.ENGINE_ENV, "rust")
    with pytest.raises(RuntimeError, match=rs.LIB_ENV):
        rs.engine()
    monkeypatch.setenv(rs.LIB_ENV, "/nonexistent/libpq.so")
    with pytest.raises(RuntimeError, match=rs.SHA_ENV):
        rs.engine()
    monkeypatch.setenv(rs.ENGINE_ENV, "fast")
    with pytest.raises(RuntimeError, match=rs.ENGINE_ENV):
        rs.engine()


def test_wrong_digest_refuses_the_library(tmp_path, monkeypatch):
    fake = tmp_path / "lib.so"
    fake.write_bytes(b"not a library")
    monkeypatch.setenv(rs.ENGINE_ENV, "rust")
    monkeypatch.setenv(rs.LIB_ENV, str(fake))
    monkeypatch.setenv(rs.SHA_ENV, "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        rs.engine()


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.setenv(rs.ENGINE_ENV, "rust")
    return rs.engine()


def _panel(rng: random.Random):
    width, n_keys = rng.randint(1, 3), rng.randint(2, 6)
    scale = rng.choice((1.0, 1.0, 1e-7, 1e3, 1e150, 1e-150, 1e308))
    pick = lambda: rng.choice((rng.uniform(-1, 1), float(rng.randint(-3, 3)), 0.0)) * scale  # noqa: E731
    features = {f"k{i}": tuple(pick() for _ in range(width)) for i in range(n_keys)}
    if rng.random() < 0.1:  # rank-deficient: one repeated column
        features = {k: (row[0],) + row[:1] * (width - 1) for k, row in features.items()}
    slope = [rng.uniform(-2, 2) for _ in range(width)]
    observations = []
    for u in range(rng.randint(1, 6)):
        level = rng.uniform(-5, 5)
        for key in rng.sample(sorted(features), 1 if rng.random() < 0.04 else rng.randint(2, n_keys)):
            value = 10.0 ** max(-300.0, min(300.0, level + sum(s * f for s, f in zip(slope, features[key]))))
            if rng.random() < 0.05:
                value = rng.choice(EXTREMES[:4])  # the positive finite extremes
            observations.append(LogShapeObservation(f"unit{u}", key, value))
    if rng.random() < 0.03:
        observations.append(observations[0])
    return observations, features


@needs_lib
def test_fit_kernel_matches_python_bit_for_bit_and_refuses_together(lib):
    rng, accepted, before = random.Random(5647), 0, rs.calls["fit"]
    for _ in range(CASES):
        observations, features = _panel(rng)
        reference = rng.choice(sorted(features))
        fast = rs.fit_shape(lib, [o.unit for o in observations], [o.key for o in observations],
                            [o.value for o in observations], features, reference)
        try:
            fit = fit_centered_log_shape(observations, features, reference_key=reference)
        except Exception:
            assert fast is None
            continue
        accepted += 1
        assert fast is not None
        coefficients, log_shape, rank, n_units = fast
        assert _bits(*coefficients) == _bits(*fit.coefficients)
        assert list(log_shape) == list(fit.log_shape_by_key)
        assert _bits(*log_shape.values()) == _bits(*fit.log_shape_by_key.values())
        assert (rank, n_units) == (fit.design_rank, fit.n_units)
    assert rs.calls["fit"] - before == accepted > CASES // 10
    print(f"fit parity: {CASES} cases, {accepted} bit-identical, {CASES - accepted} refused together")


def _floats(rng: random.Random, n: int) -> list[float]:
    return [rng.choice(EXTREMES) if rng.random() < 0.08 else 10.0 ** rng.uniform(-30, 30) for _ in range(n)]


@needs_lib
def test_dex_kernel_matches_the_reference_diagnostic(lib):
    rng, accepted, before = random.Random(5648), 0, rs.calls["dex"]
    for _ in range(CASES):
        n = rng.randint(1, 6)
        aura, weight = _floats(rng, n), _floats(rng, n)
        fast = rs.dex(lib, aura, weight)
        try:
            diff = [math.log10(a / w) for a, w in zip(aura, weight)]
            rms = math.sqrt(math.fsum(d * d for d in diff) / len(diff))
            worst = max(abs(d) for d in diff)
        except (ZeroDivisionError, ValueError, OverflowError):
            assert fast is None
            continue
        accepted += 1
        assert fast is not None and _bits(*fast[0], fast[1], fast[2]) == _bits(*diff, rms, worst)
    assert rs.calls["dex"] - before == accepted > CASES // 10
    print(f"dex parity: {CASES} cases, {accepted} bit-identical, {CASES - accepted} refused together")


@needs_lib
def test_extrapolate_kernel_matches_the_reference_loop(lib):
    rng, accepted, before = random.Random(5649), 0, rs.calls["extrapolate"]
    segment = SegmentKey("f", "r", "e")
    for _ in range(CASES):
        names = [f"c{i}" for i in range(rng.randint(1, 5))]
        g = dict(zip(names, _floats(rng, len(names))))
        anchor = SimpleNamespace(format_name=rng.choice(names), predicted_dloss=_floats(rng, 1)[0])
        fit = ShapeFit(segment, g, names[0], (1.0,), 1, 1, 1, 2, "a" * 64, "b" * 64, "c" * 64)
        candidates = [SimpleNamespace(format_name=name) for name in names]
        fast = rs.extrapolate(lib, [g[n] for n in names], [g[anchor.format_name]] * len(names),
                              [anchor.predicted_dloss] * len(names))
        try:
            cells = anchored_cost._extrapolate_python([(fit, anchor, candidates)])
        except AnchoredCostError:
            assert fast is None
            continue
        accepted += 1
        assert fast is not None and _bits(*fast[0], *fast[1]) == _bits(*(r for r, _ in cells), *(v for _, v in cells))
    assert rs.calls["extrapolate"] - before == accepted > CASES // 10
    print(f"extrapolate parity: {CASES} cases, {accepted} bit-identical, {CASES - accepted} refused together")


@pytest.mark.parametrize("engine", ["python", pytest.param("rust", marks=needs_lib)])
def test_public_api_agrees_across_engines_and_keeps_refusal_order(monkeypatch, engine):
    units, plugin = (_unit("unit.0"), _unit("unit.1")), _SyntheticPlugin()
    requests = plan_anchor_requests(units, plugin)
    anchors = anchors_from_results(requests, _render_receipts(requests, plugin))
    monkeypatch.setenv(rs.ENGINE_ENV, "python")
    expected = (_fits(units, plugin), price_anchored_candidates(units, plugin, anchors, _fits(units, plugin)))
    before = dict(rs.calls)
    monkeypatch.setenv(rs.ENGINE_ENV, engine)
    fits = _fits(units, plugin)
    assert (fits, price_anchored_candidates(units, plugin, anchors, fits)) == expected
    assert (rs.calls != before) == (engine == "rust")
    segment = next(iter(fits))
    broken = {**fits, segment: replace(fits[segment], g_by_format={**fits[segment].g_by_format, "A1": 0.0})}
    unanchored = {key: value for key, value in anchors.items() if key[0] != "unit.1"}
    # An earlier unit's invalid extrapolation outranks a later unit's missing anchor...
    with pytest.raises(AnchoredCostError, match="not strictly positive"):
        price_anchored_candidates(units, plugin, unanchored, broken)
    # ...and a missing earlier anchor outranks nothing later.
    with pytest.raises(AnchoredCostError, match="no same-segment real anchor"):
        price_anchored_candidates(units, plugin, {k: v for k, v in anchors.items() if k[0] != "unit.0"}, broken)


@pytest.mark.parametrize("engine", ["python", pytest.param("rust", marks=needs_lib)])
def test_blank_unit_label_refuses_before_a_later_bad_cell(monkeypatch, engine):
    monkeypatch.setenv(rs.ENGINE_ENV, engine)
    units, plugin = (_unit("unit.0"), _unit("unit.1")), _SyntheticPlugin()
    rows = list(_observations(units, "direction_alpha", plugin))
    segment = rows[0].segment
    for index, (qname, value) in ((0, (" ", 1.0)), (3, (rows[3].qname, 0.0))):
        scalar = ScalarRenderResult(value, 11.0)
        request = RenderRequest(qname, segment, rows[index].format_name, "panel")
        rows[index] = ShapeObservation(qname, segment, rows[index].format_name, value, 11.0,
                                       _receipt(request, scalar, plugin))
    with pytest.raises(AnchoredShapeError, match="observation unit"):
        fit_segment_shape(rows, segment=segment, candidates=_segment_candidates(units[0], "direction_alpha"))
