"""Time the public Tessera allocator entry points on one synthetic menu.

Usage: bench.py WORKLOAD [--profile]   (set PQ_TESSERA_ALLOCATOR_RS to time the Rust path)
Setup (candidate construction) is outside the timed region. One workload runs per
process so peak RSS belongs to it. Output is one JSON line.
"""
import cProfile
import json
import math
import os
import pstats
import random
import resource
import subprocess
import sys
import time

from prismaquant.tessera_allocator import (
    adaptive_trellis_rate_surface, build_tessera_allocator_candidate,
    tessera_pareto_frontier, tessera_rate_distortion_hull,
)
from prismaquant.tessera_formats import get_tessera_family
from prismaquant import tessera_allocator as _ta

if "PQ_TESSERA_ALLOCATOR_RS" not in os.environ:  # the Python reference arm
    _ta._engine = lambda: None

FAMILY = "TESSERA_E4M3_K1"
# name: (candidates, repetitions, max_new_points)
WORKLOADS = {"representative": (24, 20, 4), "wide": (200, 5, 64), "stress": (1500, 3, 500)}


def menu(count, seed=7):
    rng = random.Random(seed)
    lo, hi = get_tessera_family(FAMILY).mathematical_q256_bounds
    rates = sorted(rng.sample(range(lo, hi + 1), min(count * 2, hi - lo + 1)))
    records, seen = [], set()
    for q in rates:
        # A noisy exponential makes the measured curve non-convex so the hull prunes.
        loss = 40.0 * math.exp(-4.0 * (q - lo) / (hi - lo)) * (1 + 0.15 * rng.random()) + 1e-3
        record = build_tessera_allocator_candidate(
            "u", (512, 512), family=FAMILY, body_rate_q256=q, layout="tight", schedule=None,
            alphabets=None, predicted_dloss=loss, predicted_dloss_stderr=0.02 * loss,
            target_profile="research")
        if record.memory_bytes not in seen:
            seen.add(record.memory_bytes)
            records.append(record)
    return records[:count]


def calls(records, points):
    alpha = sorted(r.predicted_dloss_mean for r in records)[len(records) // 2] / 1e5
    return {
        "frontier": lambda: tessera_pareto_frontier(records),
        "hull": lambda: tessera_rate_distortion_hull(records),
        "adaptive": lambda: adaptive_trellis_rate_surface(FAMILY, records, max_new_points=points),
        "adaptive_alpha": lambda: adaptive_trellis_rate_surface(
            FAMILY, records, alpha_loss_per_byte=alpha, max_new_points=points),
    }


def engine_profile(records, points):
    """Replay each request the adaptive call sends and read the engine's own clock and peak RSS."""
    from prismaquant import tessera_allocator as ta
    sent = []
    real = ta._rust

    def spy(op, **body):
        sent.append({"schema": ta._RS_REQUEST, "op": op, **body})
        return real(op, **body)

    ta._rust = spy
    adaptive_trellis_rate_surface(FAMILY, records, max_new_points=points)
    ta._rust = real
    rows = []
    for request in sent:
        done = subprocess.run([os.environ["PQ_TESSERA_ALLOCATOR_RS"]], input=json.dumps(request).encode(),
                              capture_output=True, env={**os.environ, "PQ_TESSERA_ALLOCATOR_RS_PROFILE": "1"})
        rows.append({"op": request["op"], **json.loads(done.stderr.decode().splitlines()[-1])})
    return rows


def main():
    name = sys.argv[1]
    count, reps, points = WORKLOADS[name]
    start = time.perf_counter()
    records = menu(count)
    setup = time.perf_counter() - start
    out = {"workload": name, "candidates": len(records), "max_new_points": points,
           "setup_s": round(setup, 3), "rust": bool(os.environ.get("PQ_TESSERA_ALLOCATOR_RS")),
           "calls": {}}
    for label, call in calls(records, points).items():
        call()  # warm imports, caches and the Rust binary's page cache
        walls, cpus = [], []
        for _ in range(reps):
            w0, c0 = time.perf_counter(), time.process_time()
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            call()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            walls.append(time.perf_counter() - w0)
            cpus.append(time.process_time() - c0 + after.ru_utime + after.ru_stime
                        - before.ru_utime - before.ru_stime)
        walls.sort()
        out["calls"][label] = {"wall_median_s": walls[len(walls) // 2], "wall_min_s": walls[0],
                               "cpu_mean_s": sum(cpus) / len(cpus), "reps": reps}
    out["peak_rss_self_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["peak_rss_child_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(json.dumps(out), flush=True)
    if out["rust"]:
        out["engine"] = engine_profile(records, points)
        print(json.dumps(out["engine"]), flush=True)
    if "--profile" in sys.argv:
        profiler = cProfile.Profile()
        call = calls(records, points)["adaptive_alpha"]
        profiler.runcall(call)
        pstats.Stats(profiler, stream=sys.stderr).sort_stats("cumulative").print_stats(18)


main()
