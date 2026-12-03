# Rate-surface Rust core: before/after (PQ #5643)

Date: 2026-12-02. Code under test: `rust/crates/pq-rate-surface-rs` and the bridge in `prismaquant/tessera_rate_surface.py`.
Engine switch: `PQ_RATE_SURFACE_RS=<binary>`. Unset, the Python reference runs.
Revisions: the timing, memory and Netdata tables and the transfer-gate, production-gate and `densify_rate_surface` profiles ran on 91055f7f7
(job `bench3`); the binary's own memory ran on the same commit (job `rss`). The `allocation_regret` profile ran on 9deed84e2 with the binary
built after the review fixes (job `prof`). Between the two commits the Python bridge gained input checks and reply validation and the binary
gained an explicit stdout flush; neither changes the arithmetic, and every timed run printed the same result hash (the profile runs print none).

## What moved to Rust

| Python call | In Rust | Spawns per call |
|---|---|---|
| `allocation_regret` | `predict` for every surface (chord and second-moment) in one call, then `greedy` twice | 3 |
| `densify_rate_surface` | `predict` for all dense rungs of the surface | 1 |
| `_greedy_allocate` | `greedy` | 1 |
| `stack_transfer_regret_gate` | law fit, resampled intercepts, totals, regret for every budget | 1 (+ none for the greedy runs inside it) |
| `production_stack_transfer_regret_gate` | the same predictions, summed into the per-unit score tables | 1 |

The production gate's solver (`problem.prepare`) stays in Python: it is the scalar solver, not rate-surface arithmetic.
`fit_stack_transfer_law`, `predict_stack_rates`, `leave_one_anchor_out` and `uniform_column_schedule` stay in Python: a lone call
is dominated by a process spawn, and the gates fit their own laws inside the binary. Surfaces with an `allowability` (canonical quality),
subclasses of the sample or surface types, and stacks that disagree on projections, currency or target rungs stay in Python by design.
Scope: Rust takes every rate-surface evaluation that is a pure numeric loop; nothing in `tessera_campaign_table.py` changes.

## Method

One process per run, three repetitions per cell, on a Flux job (host dl380g10, Xeon Gold 6230, 4 CPUs pinned, 12 GiB declared).
`before` is `origin/main` at b63c2554f. `after (python)` is this branch with the variable unset. `after (rust)` is this branch with the
variable set. Wall time and CPU time are for the call only (data generation is outside the timer). CPU time is self + children.
Every timed run printed `result_sha256` of the full result. It was identical across `before`, `after (python)` and `after (rust)` for each workload.

Workloads (script below): the transfer gate on 12 stacks x 128 experts and on 28 stacks x 256 experts (3 projections, 3 target rungs,
64 draws, 4 budgets); the production gate on 12 stacks x 128 experts with 6 units and a stub solver; `densify_rate_surface` of one surface
at 63 rungs; `allocation_regret` on 400 units with 6 rungs each (3 anchors, so 3 interior rungs per unit are interpolated, 2 400 `predict` calls, 1 200 of them interpolated, and two greedy allocations per call).

## Wall and CPU time (median of 3, seconds)

| Workload | before wall / CPU | after (python) wall / CPU | after (rust) wall / CPU | before to Rust |
|---|---|---|---|---|
| transfer gate 12x128 | 1.311 / 1.288 | 1.473 / 1.472 | **0.0823 / 0.0830** | 15.9x |
| transfer gate 28x256 | 5.307 / 5.306 | 5.636 / 5.581 | **0.473 / 0.476** | 11.2x |
| production gate 12x128 | 1.417 / 1.416 | 1.435 / 1.435 | **0.1725 / 0.1731** | 8.2x |
| `densify_rate_surface`, 63 rungs | 2.095 / 2.091 | 2.066 / 2.048 | 2.029 / 2.014 | 1.03x (not significant) |
| `allocation_regret`, 400 units | 1.041 / 1.041 | 0.964 / 0.964 | **0.0479 / 0.0491** | 22x |

`densify_rate_surface` does not speed up: its time is lazy imports and candidate building (`build_tessera_allocator_candidate`,
`tessera_served_wire_recipe`), and the 63 chords it prices take microseconds in Python. The batched call is there for scope, and costs one spawn.
The three repetitions of one cell span up to 40% (for example 1.15-1.65 s for the same Python run): the host was busy, see below.

## Peak memory

| Workload | Python process before / after (python) / after (rust), MiB | Rust binary alone, MiB |
|---|---|---|
| transfer gate 12x128 | 34.5 / 35.6 / 34.9 | 3.8 |
| transfer gate 28x256 | 34.5 / 34.6 / 37.3 | 7.0 |
| production gate 12x128 | 37.0 / 38.0 / 35.3 | 5.1 |
| `densify_rate_surface`, 63 rungs | 223.0 / 223.7 / 223.3 | 2.6 |
| `allocation_regret`, 400 units | 34.5 / 34.6 / 34.6 | 3.2 |

The binary's own peak comes from `/usr/bin/time -v` on the same requests (job `rss`). The `ru_maxrss` of a child that Python forks
reports the parent's image until `exec`, so the `rss_child_mib` column of the raw runs is not the binary's memory and is not used here.

## Load on the host (Netdata)

Endpoint, queried from inside the job: `http://localhost:19999/api/v1/data?chart=<chart>&after=1796257466&before=1796257566&points=12&group=average&format=json`
(window = the benchmark loop, 100 s; the host mirrors only dl380g10). Window means: `system.cpu` user 52.0%, system 12.9%, iowait 1.1%
(about 65% busy); `system.load` load1 63.9, load5 64.1, load15 69.0 on 80 threads; `system.io` reads 85 346, writes -193 919 KiB/s.
The job was pinned to 4 CPUs of a host that other jobs kept 65% busy, so absolute times are noisy; the ratios hold across all three repetitions.
The raw responses are in the job directory (`netdata-*.json`). Only dl380g10 was measured; the Sparks were not.

## In-process profile (cProfile, one run each, profiler overhead included)

Transfer gate 28x256, `before` (14.8 s profiled): `_predict_stack_rates` 3.24 s own / 8.88 s cumulative (1 820 calls), `math.fsum` 2.25 s own /
6.47 s cumulative (1.9 M calls), a generator in it 1.39 s, `StackRateSample.weight` 0.97 s (4.7 M calls), `_check_positive_mse` 0.91 s,
`StackRateSample.__post_init__` 0.52 s own / 3.54 s cumulative (1 792 `dataclasses.replace` calls, one per draw and stack).
`after (rust)` (0.39 s profiled): `select.poll` 0.279 s (waiting for the binary), `json` encoding 0.032 s, `random.choices` 0.017 s
(the resamples, drawn in Python so the seed contract holds), `_rs_floats` 0.014 s. The binary itself ran 0.26 s.

Production gate 12x128, `before` (4.32 s profiled): `_predict_stack_rates` 0.84 s own / 2.35 s cumulative, `math.fsum` 0.57 s / 1.93 s,
`weight` 0.33 s, `__post_init__` 0.18 s / 1.14 s. `after (rust)` (0.24 s profiled): `select.poll` 0.079 s, `json` encoding 0.034 s,
`dataclasses.asdict` of the evidence digest 0.027 s, the stub solver 0.041 s.

`allocation_regret` 400 units, `before` (2.16 s profiled): `_greedy_allocate` 1.57 s own / 2.15 s cumulative (2 calls), of which `sorted` 0.38 s
(710 802 calls) and `list.index` 0.20 s (710 000 calls); the 2 400 `predict` calls cost 0.009 s in total. So this speedup comes from the greedy loop,
not from the chords. `after (rust)` (0.068 s profiled): `select.poll` 0.037 s (waiting for the binary), `json` encoding 0.007 s,
`fork_exec` 0.004 s, `_rs_floats` 0.005 s cumulative; the whole call is 3 spawns (one `predict`, two `greedy`).

`densify_rate_surface` 63 rungs, `before` and `after (rust)` profile alike (3.29 s and 3.46 s profiled): extension and bytecode loading
(`_imp.create_dynamic` 0.29 s, `marshal.loads` 0.14 s), `alphabet.tuple_grid` 0.22 s, `build_tessera_allocator_candidate` 0.54 s cumulative.
`predict` does not appear in the top rows of either.

## Parity

`tests/test_tessera_rate_surface.py` holds the differential oracle: the Python reference runs with the variable unset, then the
Rust core with it set, and the full results (or the exception type and message) must be equal with `==`, so every float matches bit for bit.
Each test also records `(op, exit status)` of every spawn, so a pass proves which call Rust served and which it refused.
Cases: 120 transfer gates (including overflow and invalid inputs), 200 `allocation_regret` runs with interior rungs, 200 `_greedy_allocate` runs,
7 surfaces for `predict` (chord, second moment, anchors and interior points, spans of exactly 2**53, spans above 2**53, `i64::MIN`),
2 `densify_rate_surface` surfaces, 12 production gates, and the subclass, exception-order and exit-code cases. The bridge tests that need no
binary (a stub `subprocess.run`) run in every gate: `null`, wrong lengths, out-of-range indices, wrong types, exit codes 1, 3, 101 and -9 all raise.

## Reproduce

Build: `cargo build --release --locked` in `rust/crates/pq-rate-surface-rs`. Run the script below with
`PYTHONPATH=. python bench.py <workload> [profile]`, where the workload is `transfer-gate-12x128`, `transfer-gate-28x256`,
`production-gate-12x128`, `densify-64-rungs` or `allocation-regret-400`.

```python
"""One timed run: bench.py WORKLOAD [profile]  (PYTHONPATH picks the tree, PQ_RATE_SURFACE_RS picks the engine).
Prints one JSON line: wall s, cpu s (self+children), peak RSS MiB (self, children), sha256 of the result.
With `profile` it runs the same call under cProfile and prints the top rows by tottime and cumtime instead."""
import cProfile, hashlib, io, itertools, json, math, pstats, random, resource, sys, time, types
import prismaquant.tessera_rate_surface as rates

def gate_case(stacks, experts, sampled, projections, targets, seed=0):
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
    return records, tg

def regret_case(units, grid=6, seed=0):
    """`grid` rungs per unit; three anchors (first, third, last), so the other three rungs are interpolated."""
    rng = random.Random(seed)
    g = sorted(rng.sample(range(256, 2048, 16), grid))
    anchors = (0, 2, grid - 1)
    surfaces, truth, sizes = {}, {}, {}
    for u in range(units):
        steps = [2.0 ** -(i * 0.7 + rng.uniform(0, 0.3)) for i in range(grid)]
        surfaces[f"u{u}"] = rates.TesseraRateSurface(f"u{u}", "TESSERA_E2M1_K1", "tight", "c", tuple(g[i] for i in anchors),
                                                     tuple(steps[i] for i in anchors), (0.1,) * 3)
        truth[f"u{u}"] = dict(zip(g, steps))
        sizes[f"u{u}"] = {q: q * rng.randint(1, 3) for q in g}
    cheap = sum(min(v.values()) for v in sizes.values()); full = sum(max(v.values()) for v in sizes.values())
    return surfaces, truth, dict(unit_bytes=sizes, byte_budget=int(cheap + 0.5 * (full - cheap)))

class Problem:
    currency, solver_contract = "c", "stub"
    sizes = {"A": 100, "B": 60}
    def __init__(self, units): self.legal_formats = {f"u{i}": ("A", "B") for i in range(units)}
    def budget_scope(self): return {"stub": 1}
    def evidence_inputs(self): return {"stub": 1}
    def prepare(self, table):
        loss = lambda a: math.fsum(table[u][f] for u, f in a.items())
        def solve(cap):
            options = [dict(zip(table, c)) for c in itertools.product("AB", repeat=len(table))
                       if sum(self.sizes[f] for f in c) <= cap]
            best = min(options, key=loss, default=None)
            return best and types.SimpleNamespace(assignment=best, exact_bytes=sum(self.sizes[f] for f in best.values()))
        return solve, loss

name = sys.argv[1]
if name.startswith("transfer-gate"):
    records, tg = gate_case(*{"transfer-gate-12x128": (12, 128, 32, 3, 3), "transfer-gate-28x256": (28, 256, 24, 3, 3)}[name])
    menu = (*tg, 960); rng = random.Random(1)
    sizes = {n: {r: r * rng.randint(900, 1100) for r in menu} for n in records}
    cheap = sum(min(v.values()) for v in sizes.values()); full = sum(max(v.values()) for v in sizes.values())
    WORK = lambda: rates.stack_transfer_regret_gate(records, unit_bytes=sizes, byte_budget=int(cheap + 0.55 * (full - cheap)), draws=64, seed=7)
elif name == "production-gate-12x128":
    records, tg = gate_case(12, 128, 32, 3, 3)
    stacks = list(records.values())
    population = {f"u{i}": tuple((s.stack, e, p) for s in stacks[2 * i:2 * i + 2] for e in s.experts for p in s.projections) for i in range(6)}
    WORK = lambda: rates.production_stack_transfer_regret_gate(records, problem=Problem(6), population=population,
        format_rates={"A": 960, "B": 640}, byte_budget=450, draws=64, seed=7)
elif name == "densify-64-rungs":
    surface = rates.TesseraRateSurface("u", "TESSERA_E2M1_K1", "tight", "c", (256, 512, 768), (4.0, 2.0, 1.0), (0.1,) * 3)
    alphabets = {1: [0] * 4, 2: [0] * 8, 3: [0] * 16}
    WORK = lambda: [(c.body_rate_q256, c.predicted_dloss_mean) for c in rates.densify_rate_surface(
        surface, (96, 256), q256_values=range(264, 768, 8), alphabets=alphabets)]
else:
    surfaces, truth, kwargs = regret_case(400)
    WORK = lambda: rates.allocation_regret(surfaces, truth, **kwargs)

if len(sys.argv) > 2:
    prof = cProfile.Profile(); prof.runcall(WORK)
    for key in ("tottime", "cumtime"):
        out = io.StringIO(); pstats.Stats(prof, stream=out).strip_dirs().sort_stats(key).print_stats(9)
        print(f"--- {name} top by {key}"); print("\n".join(l for l in out.getvalue().splitlines() if l.strip())[:3000])
    sys.exit()
t0, c0 = time.perf_counter(), time.process_time()
result = WORK()
wall, cpu = time.perf_counter() - t0, time.process_time() - c0
kid = resource.getrusage(resource.RUSAGE_CHILDREN)
mib = lambda kib: round(kib / 1024, 1)
print(json.dumps(dict(work=name, wall_s=round(wall, 4),
    cpu_s=round(cpu + kid.ru_utime + kid.ru_stime, 4), rss_self_mib=mib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    rss_child_mib=mib(kid.ru_maxrss), result_sha256=hashlib.sha256(repr(result).encode()).hexdigest()[:16])))
```
