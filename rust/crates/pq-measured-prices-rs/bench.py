"""One measured-price operation on a synthetic table, timed whole (encode, spawn, decode included).

    python bench.py OP [--units N] [--samples S] [--repeats R]

OP is parse, price, compose or bootstrap. The same script runs against the
Python reference (no PRISMAQUANT_MEASURED_PRICES_RS) and against the Rust kernel
(binary and pin set), one process per OP so peak RSS belongs to that OP. It
prints one JSON line: wall seconds per repeat, CPU seconds of this process and
of its children, peak RSS of both, and a digest of the result.
"""
import argparse
import hashlib
import json
import random
import resource
import statistics
import time
from dataclasses import replace
from datetime import datetime, timezone
from types import MappingProxyType, SimpleNamespace

from prismaquant.measured_runtime_prices import (
    CONTEXT_SCHEMA, SCHEMA, bootstrap_sum, build_runtime_resources, compose_rank_totals,
    parse_measured_runtime_table, parse_runtime_context)

SHA = "a" * 64
NOW = datetime(2026, 9, 5, tzinfo=timezone.utc)
FORMATS = ("W4A4", "W4A16", "FP8")


def synthetic(units: int, samples: int) -> dict:
    """A scalar table of units x 3 formats; every timing is synthetic, not GPU evidence."""
    rng = random.Random(1)
    routes = {f"layer.{u}": {fmt: f"route-{fmt}" for fmt in FORMATS} for u in range(units)}
    context = {"schema": CONTEXT_SCHEMA,
               "serving_context": {"platform": "sm_121", "structure": "dense", "residency": "resident",
                                   "runtime_image": "example.invalid/runtime@sha256:" + SHA,
                                   "execution_mode": "eager"},
               "gpu_identity": "synthetic-gpu", "runtime_sha256": SHA, "source_sha256": SHA,
               "calibration_sha256": SHA, "prompt_tokens": 1024, "batch_size": 1,
               "tensor_parallel": 1, "graph_mode": "eager", "operator_routes": routes}
    resources = dict(prefill_ms=0.0, decode_ms=None, serialized_bytes=100, resident_bytes=200,
                     peak_scratch_bytes=40, activation_bytes=80, kv_bytes=0)
    rows = []
    for unit in routes:
        for fmt in FORMATS:
            values = [rng.uniform(0.5, 9.0) for _ in range(samples)]
            rows.append({
                "unit": unit, "format": fmt,
                "binding": {"member_formats": {unit: fmt}, "member_operator_identity_sha256": {unit: SHA},
                            "member_shapes": {unit: [8, 16]}, "operator_route": routes[unit][fmt]},
                "resources": dict(resources, prefill_ms=statistics.median(values)),
                "prefill": {"method": "cuda_events", "samples_ms": values, "warmup_iterations": 3,
                            "receipt_path": "receipt.txt", "receipt_sha256": SHA},
                "decode": None})
    return {"schema": SCHEMA, "table_id": "synthetic-only", "status": "proposal_data",
            "composition": "sequential_operator_sum", "context": context, "cost_sha256": SHA,
            "measured_at": "2026-09-04T00:00:00Z", "valid_until": "2026-09-06T00:00:00Z",
            "fixed_assignment": {"lm_head": "BF16"},
            "fixed_resources": dict(resources, serialized_bytes=800, resident_bytes=1600, activation_bytes=160),
            "fixed_resources_receipt_path": "receipt.txt", "fixed_resources_receipt_sha256": SHA, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("parse", "price", "compose", "bootstrap"))
    parser.add_argument("--units", type=int, default=400)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    payload = synthetic(args.units, args.samples)
    context = parse_runtime_context(payload["context"])
    parse = lambda: parse_measured_runtime_table(payload, expected_context=context, expected_cost_sha256=SHA, now=NOW)
    table = parse()
    if args.op == "parse":
        run = lambda: len(parse().rows)
    elif args.op == "price":
        admitted = replace(table, runtime_provenance=MappingProxyType({}), native_rows_admitted=True)
        candidates = {unit: [SimpleNamespace(fmt=fmt, memory_bytes=100, member_formats=None) for fmt in FORMATS]
                      for unit in context.operator_routes}
        bindings = {row.key: row.binding for row in table.rows}
        run = lambda: len(build_runtime_resources(admitted, candidates, expected_bindings=bindings))
    elif args.op == "compose":
        chosen = [row.resources for row in table.rows[::len(FORMATS)]]
        run = lambda: compose_rank_totals(chosen).as_dict()["wire_bytes"]
    else:
        series = [list(row.prefill.samples_ms) for row in table.rows[:args.units]]
        run = lambda: bootstrap_sum(series, draws=args.draws, seed=237)
    walls, cpu, result = [], time.process_time(), None
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = run()
        walls.append(time.perf_counter() - start)
    cpu = time.process_time() - cpu
    if args.op == "parse":
        result = table.identity()["sha256"]
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({
        "op": args.op, "units": args.units, "samples": args.samples, "repeats": args.repeats,
        "wall_s": walls, "median_wall_s": statistics.median(walls), "cpu_s": cpu,
        "child_cpu_s": children.ru_utime + children.ru_stime,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "child_peak_rss_kb": children.ru_maxrss,
        "result_sha256": hashlib.sha256(json.dumps(result, sort_keys=True, default=str).encode()).hexdigest()}))


if __name__ == "__main__":
    main()
