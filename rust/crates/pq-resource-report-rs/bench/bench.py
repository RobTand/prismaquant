"""Python oracle vs Rust engine through the public consume, on scaled ledgers.

Run from the repository root in the test venv, with PQ_RESOURCE_REPORT_RS naming the
release binary:  python rust/crates/pq-resource-report-rs/bench/bench.py <out-dir>
Each measurement is its own process, so peak RSS is that run's own.
"""
import cProfile, hashlib, json, os, pstats, random, resource, statistics, subprocess, sys, time
from pathlib import Path

ENV = "PQ_RESOURCE_REPORT_RS"


def build(n_alloc, n_ckpt, seed=1):
    from tests.test_full_engine_resource_report import CLOSED_STEPS, closed_report
    rng, rows = random.Random(seed), []
    for i in range(n_alloc):
        alloc = rng.randint(0, 40)
        kind = rng.choice(["resident", "scratch", "activation"])
        free = None if kind == "resident" else alloc + 2 + rng.randint(0, 30)
        owner, unit = rng.choice(["fixed", "candidate"]), rng.choice([None, "unit.a", "unit.b"] if kind == "resident" else ["unit.a", "unit.b"])
        if owner == "candidate" and unit is None:
            unit = "unit.a"
        scope = {"resident": "outside_units", "scratch": "inside_unit", "activation": "escapes_unit"}[kind]
        rows.append((f"0:{100000 + i * 64}:1", alloc, free, rng.randint(1, 1 << 20), scope, owner, kind, unit))
    doc = closed_report(steps=CLOSED_STEPS, rows=rows)
    allocs = doc["observations"]["torch_allocations"]
    for c in range(n_ckpt):
        t = c * 80 // max(n_ckpt, 1)
        live = [a for a in allocs if a["allocate_index"] <= t and (a["free_completed_index"] is None or t < a["free_completed_index"]) and a["observed_owners"]]
        doc["observations"]["checkpoints"].append({
            "label": f"c{c}", "trace_index": t, "owner_count": len({o for a in live for o in a["observed_owners"]}),
            "unique_owned_storage_bytes": sum(a["bytes"] for a in live), "unique_pinned_host_backing_bytes": 0,
            "pinned_host_storages": [], "unmatched_storage_observations": [],
            "storages": [{"address": a["address"], "allocation_id": a["allocation_id"], "bytes": a["bytes"],
                          "category": a["observed_categories"][0], "owners": a["observed_owners"],
                          "owner_categories": {o: a["observed_categories"][0] for o in a["observed_owners"]}} for a in live]})
    return doc


def measure(path, reps=5):
    from prismaquant import full_engine_resource_report as c
    ref = {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    walls = []
    for _ in range(reps):
        start = time.perf_counter()
        verdict = c.consume_full_engine_resource_report(ref, root=Path("/"))
        walls.append(time.perf_counter() - start)
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"wall_median_s": statistics.median(walls), "wall_min_s": min(walls), "cpu_s_per_run": (me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime) / reps,
            "peak_rss_mb": max(me.ru_maxrss, kids.ru_maxrss) / 1024, "verdict_sha": hashlib.sha256(repr(verdict).encode()).hexdigest()[:16],
            "disagreements": len(verdict.disagreements)}


def child(args):
    out = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True, env=os.environ, check=True)
    return json.loads(out.stdout)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        print(json.dumps(measure(sys.argv[2])))
    elif sys.argv[1] == "profile":
        profiler = cProfile.Profile()
        profiler.runcall(measure, sys.argv[2], 2)
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(14)
    else:
        out = Path(sys.argv[1])
        binary = os.environ[ENV]
        for n_alloc, n_ckpt in [(60, 3), (2000, 20), (20000, 50), (100000, 50)]:
            path = out / f"report-{n_alloc}-{n_ckpt}.json"
            path.write_text(json.dumps(build(n_alloc, n_ckpt)))
            env = {k: v for k, v in os.environ.items() if k != ENV}
            runs = {}
            for mode in ("python", "rust"):
                os.environ.clear(); os.environ.update(env | ({ENV: binary} if mode == "rust" else {}))
                runs[mode] = child(["measure", str(path)])
            assert runs["python"]["verdict_sha"] == runs["rust"]["verdict_sha"], runs
            print(json.dumps({"allocations": n_alloc, "checkpoints": n_ckpt, "file_mb": round(path.stat().st_size / 1e6, 2), **runs}), flush=True)
            if n_alloc == 20000:
                for mode in ("python", "rust"):
                    os.environ.clear(); os.environ.update(env | ({ENV: binary} if mode == "rust" else {}))
                    print(f"=== cProfile {mode} {n_alloc}x{n_ckpt}", flush=True)
                    print(subprocess.run([sys.executable, __file__, "profile", str(path)], capture_output=True, text=True, env=os.environ).stdout, flush=True)
