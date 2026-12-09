"""Paired Python-vs-engine benchmark of the route-trace analysis, with whole-call cProfile and Netdata.

Usage: bench.py   (PQ_FRONTIER_TRACE_RS and PQ_FRONTIER_TRACE_RS_SHA256 name the release binary)
Every row times the public path (the trace chain) with the engine off, then on
with the size floors disabled, so the table shows where the engine starts to win. "On" includes the
pin hash, the sealed copy and the process start. CPU is this process plus waited-for children.
"""
import cProfile
import hashlib
import io
import json
import os
import pstats
import random
import resource
import sys
import time
import urllib.request

from prismaquant import frontier_trace_rs as bridge
from prismaquant import prefill_frontier as pf
from prismaquant import tessera_route_trace_gate as gate

CONFIG = {k: os.environ[k] for k in (bridge.BINARY_ENV, bridge.PIN_ENV)}
NETDATA = "http://localhost:19999/api/v1/data?chart=system.cpu&after={}&before={}&format=json"
rng = random.Random(5662)
SAVE = sys.argv[1] if len(sys.argv) > 1 else None  # a directory that keeps every full Netdata reply


def netdata(label, after, before):
    """Mean non-idle share of ``system.cpu`` over the absolute epoch window [after, before], and the query that read it.

    The full reply is saved beside its SHA-256 when a directory is given, so the window can be re-read.
    """
    url = NETDATA.format(after, before)
    try:
        raw = urllib.request.urlopen(url, timeout=10).read()
        doc = json.loads(raw)
        cols = doc["labels"]
        busy = [sum(v for c, v in zip(cols, row) if c not in ("time", "iowait", "idle")) for row in doc["data"]]
        out = {"query": url, "after": after, "before": before, "samples": len(busy),
               "mean_busy_pct": round(sum(busy) / len(busy), 2), "reply_sha256": hashlib.sha256(raw).hexdigest()}
        if SAVE:
            os.makedirs(SAVE, exist_ok=True)
            with open(os.path.join(SAVE, f"netdata-{label}.json"), "wb") as handle:
                handle.write(raw)
        return out
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        return {"query": url, "unavailable": repr(exc)}


def cpu():
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


_CONFIGURED = bridge._pinned_engine_config


def set_engine(on):
    os.environ.pop(bridge.ALWAYS_ENV, None)
    bridge._pinned_engine_config = _CONFIGURED if on else lambda: None
    if on:
        os.environ[bridge.ALWAYS_ENV] = "1"


def timed(fn, on):
    set_engine(on)
    fn()  # warm: imports, page cache
    reps, wall, used = 0, 0.0, 0.0
    while reps < 3 or (wall < 1.0 and reps < 200):
        w0, c0 = time.perf_counter(), cpu()
        fn()
        wall, used, reps = wall + time.perf_counter() - w0, used + cpu() - c0, reps + 1
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"wall_ms": round(wall / reps * 1e3, 3), "cpu_ms": round(used / reps * 1e3, 3), "reps": reps, "child_maxrss_kib": kids}


def trace_case(m_count, contracts, modules):
    entries = [{"policy": "fam:res", "shape": f"M{m}:N16:K32", "symbol": "s", "decoder": "d", "contract": f"c{c}", "kind": "dense",
                "launches": 1, "modules": modules, "unnamed_modules": 0, "dispatches_without_prefix": 0,
                "module_names": [f"model.layers.{j}.mlp.{c}.proj" for j in range(modules)]}
               for m in range(1, m_count + 1) for c in range(contracts)]
    raw = json.dumps({"schema": "tessera.route_trace/1", "rank": 0, "world_size": 1, "rank_source": "torch.distributed",
                      "rank_conflict": None, "platform": "sm121", "identity_version": 1, "entries": entries}).encode()

    def chain():
        got = bridge.route_trace(raw)
        if got is None:
            parsed, header = gate.parse_route_trace_document(raw, where="t")
            gate.trace_identity(parsed, header, where="t")
            gate.served_histogram(parsed, where="t")
            gate.exact_served_modules(parsed, where="t")
    chain.size = len(raw)
    return chain


def profile(fn, on, label):
    set_engine(on)
    fn()
    pr = cProfile.Profile()
    pr.enable()
    fn()
    pr.disable()
    out = io.StringIO()
    pstats.Stats(pr, stream=out).sort_stats("cumulative").print_stats(7)
    print(f"--- cProfile {label} engine={'on' if on else 'off'}\n" + "\n".join(out.getvalue().splitlines()[2:16]), flush=True)


def main():
    start = int(time.time())
    rows = []
    for label, fn in [(f"trace bytes={(c := trace_case(*a)).size}", c)
                      for a in ((4, 2, 50), (8, 4, 150), (8, 4, 500), (8, 4, 1000), (8, 4, 2000), (16, 8, 1000), (16, 8, 5000), (16, 8, 25000))]:
        off, on = timed(fn, False), timed(fn, True)
        rows.append({"case": label, "python": off, "engine": on, "wall_speedup": round(off["wall_ms"] / on["wall_ms"], 2)})
        print(json.dumps(rows[-1]), flush=True)
    for n in (64, 1024, 16384):
        pts = [{"feasible": True, "assignment_path": "p", "attained_prefill_ms": rng.uniform(1, 100), "predicted_dloss": rng.uniform(0, 1)} for _ in range(n)]
        print(json.dumps({"case": f"nondominated_flags n={n} (Python only)", "python": timed(lambda: pf.nondominated_flags(pts, loss_noise_floor=0.0), False)}), flush=True)
    big = trace_case(16, 8, 5000)
    profile(big, False, f"trace {big.size} bytes")
    profile(big, True, f"trace {big.size} bytes")
    end = int(time.time())
    time.sleep(2)  # Netdata publishes a second after it ends
    print(json.dumps({"netdata_before": netdata("before", start - 60, start), "netdata_run": netdata("run", start, end)}), flush=True)


if __name__ == "__main__":
    main()
