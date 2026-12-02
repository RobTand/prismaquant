# Rate-surface Rust core: before/after (PQ #5643)

Date: 2026-12-02. Code under test: `rust/crates/pq-rate-surface-rs` and the bridge in `prismaquant/tessera_rate_surface.py`.
Engine switch: `PQ_RATE_SURFACE_RS=<binary>`. Unset, the Python reference runs.

## What was measured

One process per run, three repetitions per cell, on a Flux job (host dl380g10, Xeon Gold 6230, 4 CPUs pinned, 12 GiB declared).
`before` is `origin/main` at b63c2554f. `after (python)` is this branch with the variable unset. `after (rust)` is this branch with the
variable set. Wall time and CPU time are for the call only (data generation is outside the timer). CPU time is self + children.
Peak RSS is `ru_maxrss` of the Python process; for Rust the binary's own peak (children) is the second number.
The host was shared with other Flux jobs. The Netdata series was **not** read, so none of these numbers carries a load check.

Every run printed `result_sha256` of the full result. It was identical across `before`, `after (python)` and `after (rust)`
for each workload (07708d6987f41d23, f853d8a9fab2e294, 52f508cf9ca5ab37).

| Workload | Engine | Wall s (median) | CPU s (median) | Peak RSS MiB (python / binary) |
|---|---|---|---|---|
| `stack_transfer_regret_gate`, 12 stacks x 128 experts x 3 projections, 32 sampled, 3 targets, 64 draws | before | 1.536 | 1.536 | 34.4 / - |
| | after (python) | 1.409 | 1.408 | 34.5 / - |
| | after (rust) | **0.0871** | **0.0882** | 34.6 / 34.6 |
| same, 28 stacks x 256 experts, 24 sampled | before | 8.142 | 8.124 | 34.2 / - |
| | after (python) | 7.174 | 7.153 | 34.4 / - |
| | after (rust) | **0.5003** | **0.5015** | 37.3 / 36.7 |
| `allocation_regret`, 400 units x 6 rungs (chord + greedy) | before | 0.526 | 0.521 | 33.9 / - |
| | after (python) | 0.465 | 0.465 | 34.0 / - |
| | after (rust) | **0.0449** | **0.0442** | 33.9 / 33.9 |

Speedup `before` to `after (rust)`: 17.6x, 16.3x and 11.7x. The `before` and `after (python)` columns differ by run-to-run noise
(the three repetitions of one cell span 1.19-1.89 s); the bridge adds no measurable cost when the variable is unset.

## What is not claimed

* `densify_rate_surface` and `production_stack_transfer_regret_gate` stay in Python. The first spends its time in schedule and
  candidate building; the second needs per-cell outputs. A one-surface call would also pay a process spawn.
* The speedup is for the batched calls above. One spawn costs about 1 ms.
* No profiler run (`py-spy`, `perf`) was taken; the table says how long, not where the time went in the Python reference.

## Parity

`tests/test_tessera_rate_surface.py` holds the differential oracle: the Python reference is run with the variable unset, then the
Rust core with it set, and the full results (or the exception type and message) must be equal with `==`, so every float matches bit for bit.
The tests also count the spawns and their exit codes, so a pass proves that Rust served the cases it did not refuse.
See the delivery report of the PR for the counts of the last run.

## Reproduce

Build: `cargo build --release --locked` in `rust/crates/pq-rate-surface-rs`. Run the script below with
`PYTHONPATH=. python bench.py <workload>` where the workload is `transfer-gate-12x128`, `transfer-gate-28x256` or `allocation-regret-400`.

```python
"""One timed run: bench.py WORKLOAD  (PYTHONPATH picks the tree, PQ_RATE_SURFACE_RS picks the engine).
Prints one JSON line: wall s, cpu s (self+children), peak RSS MiB (self, children), sha256 of the result."""
import hashlib, json, random, resource, sys, time
import prismaquant.tessera_rate_surface as rates

def gate_case(stacks, experts, sampled, projections, targets, draws, seed=0):
    rng = random.Random(seed)
    proj = ("down", "gate", "up")[:projections]
    tg = (640, 768, 896, 1024)[:targets]
    records = {}
    for i in range(stacks):
        frame = tuple(range(experts))
        smp = tuple(sorted(rng.sample(frame, sampled)))
        ref = {e: {p: 2.0 ** (rng.uniform(-4, 4) - 6) for p in proj} for e in frame}
        sm = {r: {e: {p: ref[e][p] ** rng.uniform(0.8, 1.1) * 2.0 ** rng.uniform(-0.5, 0.5) for p in proj}
                  for e in smp} for r in tg}
        records[f"s{i}"] = rates.StackRateSample(f"s{i}", proj, frame, 960, ref, smp, sm,
                                                 {e: rng.uniform(0.5, 2.0) for e in frame}, "c")
    menu = (*tg, 960)
    sizes = {n: {r: r * rng.randint(900, 1100) for r in menu} for n in records}
    cheap = sum(min(v.values()) for v in sizes.values()); full = sum(max(v.values()) for v in sizes.values())
    return records, dict(unit_bytes=sizes, byte_budget=int(cheap + 0.55 * (full - cheap)), draws=draws, seed=7)

def regret_case(units, grid=6, seed=0):
    rng = random.Random(seed)
    g = sorted(rng.sample(range(256, 2048, 16), grid))
    surfaces, truth, sizes = {}, {}, {}
    for u in range(units):
        steps = [2.0 ** -(i * 0.7 + rng.uniform(0, 0.3)) for i in range(grid)]
        surfaces[f"u{u}"] = rates.TesseraRateSurface(f"u{u}", "TESSERA_E2M1_K1", "tight", "c", tuple(g[:3]),
                                                     tuple(steps[:3]), (0.1,) * 3)
        truth[f"u{u}"] = {q: steps[i] for i, q in enumerate(g) if q <= g[2]}
        sizes[f"u{u}"] = {q: q * rng.randint(1, 3) for q in truth[f"u{u}"]}
    cheap = sum(min(v.values()) for v in sizes.values()); full = sum(max(v.values()) for v in sizes.values())
    return surfaces, truth, dict(unit_bytes=sizes, byte_budget=int(cheap + 0.5 * (full - cheap)))

name = sys.argv[1]
if name.startswith("transfer-gate"):
    records, kwargs = gate_case(*{"transfer-gate-12x128": (12, 128, 32, 3, 3, 64), "transfer-gate-28x256": (28, 256, 24, 3, 3, 64)}[name])
    WORK = lambda: rates.stack_transfer_regret_gate(records, **kwargs)
else:
    surfaces, truth, kwargs = regret_case(400)
    WORK = lambda: rates.allocation_regret(surfaces, truth, **kwargs)
t0, c0 = time.perf_counter(), time.process_time()
result = WORK()
wall, cpu = time.perf_counter() - t0, time.process_time() - c0
kid = resource.getrusage(resource.RUSAGE_CHILDREN)
mib = lambda kib: round(kib / 1024, 1)
print(json.dumps(dict(work=sys.argv[1], wall_s=round(wall, 4),
    cpu_s=round(cpu + kid.ru_utime + kid.ru_stime, 4), rss_self_mib=mib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    rss_child_mib=mib(kid.ru_maxrss), result_sha256=hashlib.sha256(repr(result).encode()).hexdigest()[:16])))
```
