"""Time one fused-group fold engine on one workload; print one JSON line.

Usage: python bench.py python|rust WORKLOAD [BINARY [PROFILE]]
With PROFILE, cProfile records the fold call alone into that file.
Run each engine in its own process so peak RSS belongs to that engine. The
digest lets the caller compare the two engines' rows without holding both.
"""
from __future__ import annotations

import cProfile
import json
import math
import os
import random
import resource
import sys
import time

from prismaquant import alloc_candidates_rs, allocator_candidates as ac
from prismaquant.digests import bytes_sha256hex

# (members as (rows, cols), rungs per member, lowest bpp, Pareto mode)
WORKLOADS = {
    "representative": ([(4096, 4096), (1024, 4096), (1024, 4096)], 384, 3.0, True),
    "large": ([(5120, 5120), (5120, 5120), (5120, 5120)], 1024, 2.0, True),
    "preserve": ([(17408, 5120), (17408, 5120)], 2048, 2.0, False),
}


def menus(workload):
    shapes, rungs, low, _ = WORKLOADS[workload]
    rng = random.Random(5644)
    out = []
    for rows, cols in shapes:
        params = rows * cols
        out.append([(params * (int(low * 256) + k) // 2048,
                     math.exp(-1.4 * (low + k / 256)) * params * 1e-9 * (1 + 0.002 * rng.random()),
                     f"tessera_t1_q{int(low * 256) + k}")
                    for k in range(rungs)])
    return out


def main(engine, workload, binary=None, profile=None):
    for name in (alloc_candidates_rs.ENV, alloc_candidates_rs.PIN_ENV):
        os.environ.pop(name, None)
    if engine == "rust":
        os.environ[alloc_candidates_rs.ENV] = binary
        with open(binary, "rb") as program:
            os.environ[alloc_candidates_rs.PIN_ENV] = bytes_sha256hex(program.read())
    data = menus(workload)
    usage = lambda who: resource.getrusage(who)
    before = [usage(resource.RUSAGE_SELF), usage(resource.RUSAGE_CHILDREN)]
    profiler = cProfile.Profile() if profile else None
    start = time.perf_counter()
    if profiler:
        profiler.enable()
    frontier, sizes = ac._legacy_fused_frontier(data, WORKLOADS[workload][3], workload)
    if profiler:
        profiler.disable()
        profiler.dump_stats(profile)
    wall = time.perf_counter() - start
    after = [usage(resource.RUSAGE_SELF), usage(resource.RUSAGE_CHILDREN)]
    cpu = sum(a.ru_utime + a.ru_stime - b.ru_utime - b.ru_stime for a, b in zip(after, before))
    print(json.dumps({
        "engine": engine, "workload": workload, "sizes": sizes, "rows": len(frontier),
        "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
        "peak_rss_self_kib": after[0].ru_maxrss, "peak_rss_child_kib": after[1].ru_maxrss,
        "digest": bytes_sha256hex(repr((frontier, sizes)).encode()),
    }))


if __name__ == "__main__":
    main(*sys.argv[1:])
