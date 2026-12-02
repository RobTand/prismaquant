"""Before/after timings of the shape-price core: Python reference against the native bridge (PQ #5645).

Usage: benchmark.py DRIVER OUTPUT.json BINARY   (run from the repository root with PYTHONPATH=.)
Each case runs in a fresh process, so peak RSS is that case's own. The native case includes the
bridge: JSON encoding, the subprocess and decoding. CPU time counts the process and its children. Peak RSS is the Python process's; the binary's own is
measured by GNU time in the breakdown.
"""
import hashlib
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time

REPEATS = 5


def _table(rows):
    rng, lane = random.Random(7), {"symbol": "s", "decoder": "d"}
    body_rows = [{"structure": "dense", "rank_local_shape": f"{i + 1}x{i % 97 + 1}", "family": "F",
                  "rate_q256": 1 + i % 8, "m": 2048, "kernel_lane": lane,
                  "measurement": {"method": "cuda_events", "samples_ms": [rng.uniform(.1, 90) for _ in range(8)],
                                  "warmup_iterations": 5, "receipt_path": "r.json", "receipt_sha256": "a" * 64}}
                 for i in range(rows)]
    context = {"runtime_image_digest": "localhost/prismaquant/spark-vllm-nccl230@sha256:" + "f" * 64,
               "tessera_commit": "e" * 40, "contract_sha256": "c" * 64, "tensor_parallel": 2,
               "platform": "sm_121", "execution_mode": "eager", "residency": "resident", "batch_size": 1,
               "regimes": [2048]}
    from prismaquant import shape_runtime_prices as srp
    return {"schema": srp.SCHEMA, "table_id": "bench", "status": "proposal_data",
            "composition": "sequential_operator_sum", "claims": dict(srp.CLAIMS), "context": context,
            "rows": body_rows, "rate_pools": []}


def _units(count, experts):
    units = []
    for u in range(count):
        if u % 10:
            units.append(("dense", {f"model.layers.{u}.mlp.gate_proj": (11008 + u % 7 * 8, 4096),
                                    f"model.layers.{u}.mlp.up_proj": (11008 + u % 7 * 8, 4096)}))
        else:
            units.append(("routed_moe", {f"model.layers.{u}.mlp.experts.{e}.{leaf}": shape
                                         for e in range(experts)
                                         for leaf, shape in (("gate_proj", (2048, 4096)), ("up_proj", (2048, 4096)),
                                                             ("down_proj", (4096, 2048)))}))
    return units


def case(mode, size, variant):
    from prismaquant import shape_runtime_prices as srp
    from prismaquant import shape_prices_rs
    native = variant == "native"
    if mode == "parse":
        body = _table(size)
        work = lambda: srp._parse_shape_table(body, "")
    elif mode == "lookup":
        table = srp.parse_shape_table(_table(5000))
        keys = [(srp.ShapeKey("dense", f"{i % 5000 + 1}x{i % 5000 % 97 + 1}", "F", 1 + i % 5000 % 8, 2048), None)
                for i in range(size)]
        work = lambda: table.lookup_many(keys)
    else:
        units = _units(size, 128)
        if native:
            work = lambda: shape_prices_rs.operators(2, [{"structure": s, "members": {n: list(v) for n, v in m.items()}}
                                                         for s, m in units])
        else:
            work = lambda: [srp.served_operator(m, structure=s, tensor_parallel=2) for s, m in units]
    walls, cpus = [], []
    for _ in range(REPEATS):
        t0, c0 = time.perf_counter(), os.times()
        work()
        c1 = os.times()
        walls.append(time.perf_counter() - t0)
        cpus.append(sum(c1[i] - c0[i] for i in (0, 1, 2, 3)))
    rss = lambda who: resource.getrusage(who).ru_maxrss / 1024
    return {"mode": mode, "size": size, "variant": variant, "wall_s_median": statistics.median(walls),
            "wall_s_min": min(walls), "cpu_s_median": statistics.median(cpus),
            "peak_rss_mib": rss(resource.RUSAGE_SELF)}


def breakdown(binary):
    """Where one native call's time goes: encode, the bridge's exact-type check, the binary, decode."""
    from prismaquant import shape_prices_rs
    from prismaquant import shape_runtime_prices as srp
    body = _table(50000)
    table = srp.parse_shape_table(_table(5000))
    requests = {
        "parse 50000 rows": {"op": "rows", "regimes": [2048], "rows": body["rows"], "rate_pools": []},
        "lookup 20000 keys on 5000 rows": {
            "op": "lookup", "rows": [row.as_dict() for row in table.rows], "rate_pools": [],
            "keys": [["dense", f"{i % 5000 + 1}x{i % 5000 % 97 + 1}", "F", 1 + i % 5000 % 8, 2048] for i in range(20000)]},
        "operators 5000 units": {"op": "operators", "tp": 2, "units": [
            {"structure": s, "members": {n: list(v) for n, v in m.items()}} for s, m in _units(5000, 128)]}}
    out = {}
    for name, request in requests.items():
        t = [time.perf_counter()]
        text = json.dumps(request, allow_nan=False, separators=(",", ":"))
        t.append(time.perf_counter())
        shape_prices_rs._plain(request)
        t.append(time.perf_counter())
        child = subprocess.run(["/usr/bin/time", "-f", "%M", binary], input=text.encode(), capture_output=True, check=True)
        t.append(time.perf_counter())
        json.loads(child.stdout)
        t.append(time.perf_counter())
        out[name] = dict(zip(("encode_s", "guard_s", "binary_s", "decode_s"), (b - a for a, b in zip(t, t[1:]))),
                         request_mib=len(text) / 2 ** 20, response_mib=len(child.stdout) / 2 ** 20,
                         binary_peak_rss_mib=int(child.stderr.split()[-1]) / 1024)
    return out


if __name__ == "__main__":
    if sys.argv[1] != "DRIVER":
        print(json.dumps(case(sys.argv[1], int(sys.argv[2]), sys.argv[3])))
        sys.exit()
    results = []
    for mode, size in (("parse", 100), ("parse", 5000), ("parse", 50000), ("lookup", 2000), ("lookup", 20000),
                       ("operators", 500), ("operators", 5000)):
        for variant in ("reference", "native"):
            env = dict(os.environ)
            env.pop("PQ_SHAPE_PRICES_RS", None)
            if variant == "native":
                env["PQ_SHAPE_PRICES_RS"] = sys.argv[3]
                env["PQ_SHAPE_PRICES_RS_SHA256"] = hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
            out = subprocess.run([sys.executable, __file__, mode, str(size), variant], env=env, check=True,
                                 capture_output=True, text=True).stdout
            results.append(json.loads(out))
            print(out.strip(), flush=True)
    results.append({"breakdown": breakdown(sys.argv[3])})
    print(json.dumps(results[-1]), flush=True)
    json.dump(results, open(sys.argv[2], "w"), indent=1)
