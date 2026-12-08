"""Time the bootstrap_sum call whole (encode, spawn, hash, decode included).

    python bench.py OP [--rows N] [--samples S] [--repeats R] [--draws D]

OP is bootstrap or roundtrip (one tiny draw, the fixed cost of the process boundary). The same
script runs against the Python reference (no PRISMAQUANT_MEASURED_PRICES_RS) and the Rust
kernel (binary and pin set), one process per OP so peak RSS belongs to that OP. It prints one
JSON line: wall seconds per repeat, CPU seconds of this process and of its children, peak RSS
of both, and a digest of the result.
"""
import argparse
import contextlib
import hashlib
import json
import os
import random
import resource
import statistics
import time

from prismaquant import measured_prices_rs
from prismaquant.measured_runtime_prices import bootstrap_sum

if "PRISMAQUANT_MEASURED_PRICES_RS" not in os.environ:  # the Python reference arm
    measured_prices_rs.kernel = contextlib.nullcontext


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("bootstrap", "roundtrip"))
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    rng = random.Random(1)  # synthetic timings, not GPU evidence
    count, draws = (args.rows, args.draws) if args.op == "bootstrap" else (1, 1)
    series = [[rng.uniform(0.5, 9.0) for _ in range(args.samples)] for _ in range(count)]
    walls, cpu, result = [], time.process_time(), None
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = bootstrap_sum(series, draws=draws, seed=237)
        walls.append(time.perf_counter() - start)
    cpu = time.process_time() - cpu
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({
        "op": args.op, "rows": count, "samples": args.samples, "draws": draws, "repeats": args.repeats,
        "wall_s": walls, "median_wall_s": statistics.median(walls), "cpu_s": cpu,
        "child_cpu_s": children.ru_utime + children.ru_stime,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "child_peak_rss_kb": children.ru_maxrss,
        "result_sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()}))


if __name__ == "__main__":
    main()
