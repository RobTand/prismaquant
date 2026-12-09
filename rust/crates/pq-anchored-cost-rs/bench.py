"""Whole-public-call benchmark of anchored_cost; one case per process, one JSON line out.

Usage: python bench.py CASE [python|rust]   (run it from a checkout root with PYTHONPATH=.)
``python`` patches the engine lookup to None, so the Python reference answers (#6074).
Peak RSS is process-wide, so every case runs in its own process.
"""
from __future__ import annotations

import hashlib
import json
import random
import resource
import statistics
import sys
import time

from prismaquant.anchored_cost import (
    AnchorScalar, CandidateSpec, PluginDeclaration, RenderRequest, ScalarRenderResult,
    SegmentKey, ShapeObservation, UnitSpec, fit_segment_shape, make_production_render_receipt,
    price_anchored_candidates,
)

CASES = {  # name: (panel/priced units, rungs per segment, feature width, repetitions)
    "fit_8x4w1": (8, 4, 1, 3000),
    "fit_64x16w2": (64, 16, 2, 150),
    "price_1000x2x8": (1000, 8, 1, 5),
}
ARM, PAYLOAD = "bench-arm", {"bench": "payload"}


class Plugin:
    def __init__(self, candidates):
        self.by_name = {c.format_name: c for c in candidates}

    def plugin_identity(self):
        return PluginDeclaration("bench", "1", "bench-v1")

    def describe_candidate(self, unit, format_name):
        return self.by_name[format_name]

    def select_anchor(self, unit, segment, candidates):
        return candidates[len(candidates) // 2].format_name

    def provenance_identity_fields(self):
        return {"arm_identity": ARM}


def ladder(rungs: int, width: int) -> tuple[CandidateSpec, ...]:
    out = []
    for klass in ("alpha", "beta"):
        for i in range(rungs):
            features = tuple(float(i) ** (j + 1) / (rungs ** (j + 1)) for j in range(width))
            out.append(CandidateSpec(f"{klass}{i}", 1.0 + i, 100 * (i + 1), "fam", klass, features, float(i)))
    out.append(CandidateSpec("SOURCE", 16.0, 1600, "source", "passthrough", (), 0.0, terminal=True))
    return tuple(out)


def receipt(qname, segment, name, purpose, scalar):
    return make_production_render_receipt(
        RenderRequest(qname, segment, name, purpose), scalar, arm_identity=ARM, payload_identity=PAYLOAD)


def observations(units, klass, candidates, width, rng):
    segment = SegmentKey("fam", "proj", klass)
    slope = [-0.3 - 0.1 * j for j in range(width)]
    rows = []
    for unit in units:
        level = rng.uniform(-3.0, 1.0)
        for c in candidates:
            value = 10.0 ** (level + sum(s * f for s, f in zip(slope, c.shape_features)) + rng.gauss(0, 0.02))
            scalar = ScalarRenderResult(value, value * 3.0)
            rows.append(ShapeObservation(unit, segment, c.format_name, value, scalar.weight_mse_diagnostic,
                                         receipt(unit, segment, c.format_name, "panel", scalar)))
    return segment, tuple(rows)


def main(case: str) -> None:
    n, rungs, width, reps = CASES[case]
    rng, cands = random.Random(5647), ladder(rungs, width)
    alpha = tuple(c for c in cands if c.equivalence_class == "alpha")
    names = [f"unit.{i}" for i in range(n)]
    segment, panel = observations(names, "alpha", alpha, width, rng)
    if case.startswith("fit"):
        def call():
            return fit_segment_shape(panel, segment=segment, candidates=alpha)
    else:
        plugin = Plugin(cands)
        units = tuple(UnitSpec(q, "proj", "bench", cands, 800) for q in names)
        fits = {}
        for klass in ("alpha", "beta"):
            members = tuple(c for c in cands if c.equivalence_class == klass)
            sample = names[:32]
            seg, rows = observations(sample, klass, members, width, rng)
            fits[seg] = fit_segment_shape(rows, segment=seg, candidates=members)
        anchors = {}
        for unit in units:
            for seg in fits:
                name = plugin.select_anchor(unit, seg, tuple(c for c in cands if c.equivalence_class == seg.equivalence_class))
                scalar = ScalarRenderResult(rng.uniform(0.1, 2.0))
                anchors[(unit.qname, seg)] = AnchorScalar(unit.qname, seg, name, scalar.predicted_dloss,
                                                          receipt(unit.qname, seg, name, "anchor", scalar))

        def call():
            return price_anchored_candidates(units, plugin, anchors, fits)
    call()  # warm-up: imports, library load, caches
    walls, cpu0 = [], time.process_time()
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        result = call()
        walls.append(time.perf_counter_ns() - t0)
    cpu = time.process_time() - cpu0
    try:
        from prismaquant import anchored_cost_rs
        calls = dict(anchored_cost_rs.calls)
    except ImportError:
        calls = None
    shown = (result.g_by_format, result.coefficients) if case.startswith("fit") else [
        (q, c.candidate.format_name, c.predicted_dloss, c.shape_ratio) for q, cells in result.items() for c in cells]
    print(json.dumps({
        "case": case, "reps": reps, "median_ms": statistics.median(walls) / 1e6,
        "mean_ms": statistics.fmean(walls) / 1e6, "cpu_ms_per_call": cpu / reps * 1e3,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "engine_calls": calls, "result_sha256": hashlib.sha256(repr(shown).encode()).hexdigest()[:16],
    }))


if __name__ == "__main__":
    engine = (sys.argv[2:] or ["rust"])[0]
    if len(sys.argv) > 3 or engine not in ("python", "rust"):
        sys.exit(__doc__)
    if engine == "python":
        from prismaquant import anchored_cost_rs
        anchored_cost_rs.engine = lambda: None
    main(sys.argv[1])
