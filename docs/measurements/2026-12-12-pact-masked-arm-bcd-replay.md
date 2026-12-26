# PACT masked replay on LFM and Qwen4, 2026-12-12

> Historical PACT measurements. Family labels use current notation. These runs do not qualify PQX.

The fine grid let LFM fit **9,876,560 bytes earlier**. At the first sparse fit, it cut B2 by **12.20%**.
On Qwen4 it cut B2 by **6.35% at 12.5 GB**. The gain fell below 0.15% from 16 GB on this ladder.

Arm D matched all 17 feasible Arm C assignments. It bought **every** wire and probe to do so.
Stopping after one round on Qwen4 saved 18.07% of the requests but missed five assignments.
Use the tight caps for the Step 3 served comparison. These results do not establish forward KL, throughput, task quality or a production menu.

## Scope and method

This is Step 2 of #6247. Both TP1 schedules give the same one-class choices, calibration and fixed resident charge to all arms.
Each row binds a whole block to its measured Stage 1 B2 sum, frame length, Stage 2 resident charge and isolated phase times.
The only constraint here is resident bytes. The JSON records the sum of isolated times for each phase.
These sums exclude boundary effects. No arm runs a teacher, an encoder or a serving engine.

- **B** keeps rates divisible by 128 in q256 units. If a family and activation lane has no such rate, B keeps its highest rate.
- **C** uses every choice in the captured schedule. Both archives mix families across blocks. Neither contains mixed rates within a block.
- **D** starts from B. It passes known resident sizes, visible B2 rows and wire identities to `pact_frontier_acquisition.propose`.
  It reveals the requested batches together across caps. A block observation discloses all its members.
  The planner uses its default batch costs, no pilot and the dual bound without integer bound tightening.
  The stop requires zero B2 or a gap strictly below 0.5% of a positive lower bound at every feasible cap.
  Full coverage also permits an exact solve. The round budget can stop an uncertified run.
- After acquisition, `solve_exact_mckp` minimizes integer-scaled B2 on each visible menu. It breaks ties by bytes and then format names.
  Gain is `(B − C) / B`. Regret is `(D − C) / C`. The JSON keeps exact fractions. The tables round for display.

The LFM Stage 1 table includes additional formats without a matching row in this schedule.
Only the 146 complete choices enter C. All 3,824 Qwen4 choices have complete rows.
A separate check summed the member B2 values as binary rationals. All 3,970 sums matched exactly.
The check verified all 232 Qwen4 sensitivity file digests against the joined index.
Both captures use 512-token sequences, 16 probes and seed base 7000. LFM uses 24 sequences. Qwen4 uses 256.

## LFM2.5-8B-A1B

The 38 blocks have 2,142 members. Fixed residency is 1,147,961,696 B.
D started with 114 block observations and added 12, 12 and 8. That took 6,486 member evaluations against 6,426 for B.
C and D used the same 6,486 wires. D saved zero unit-cost seconds.

| Cap in bytes | B B2 | C and D B2 | Gain | C resident bytes |
|---:|---:|---:|---:|---:|
| 4,998,876,423 | infeasible | infeasible | — | — |
| 4,998,876,424 | infeasible | 0.24066279 | fit | 4,998,876,424 |
| 5,000,000,000 | infeasible | 0.20493180 | fit | 4,999,993,816 |
| 5,008,752,984 | 0.14230304 | 0.12494676 | 12.1967% | 5,008,707,224 |
| 5,100,000,000 | 0.08983963 | 0.08983963 | 0 | 5,095,246,308 |
| 5,200,000,000 | 0.08228122 | 0.08228122 | 0 | 5,198,006,756 |
| 5,400,000,000 | 0.07598489 | 0.07598489 | 0 | 5,399,462,660 |
| 5,600,000,000 | 0.07274465 | 0.07274465 | 0 | 5,583,358,436 |

## Qwen4 Blackwell

The v87 driver used the `v86-optb` Stage 1 join and the `stage3-opta` schedule.
The 232 blocks have 31,033 members. Fixed residency is 1,161,785,912 B.
D started with 2,936 block observations. Seven rounds added 106, 141, 142, 140, 142, 119 and 98.
D matched all 232 block choices at every cap. The last three columns show a separate one-round limit.
That run certified no cap. The last four caps select the same assignment at 23,727,339,468 B.

| Cap in decimal GB | B B2 | C and D B2 | Gain | One-round B2 | Regret | Blocks equal to C |
|---:|---:|---:|---:|---:|---:|---:|
| 12.5 | 0.128596284 | 0.120424633 | 6.3545% | 0.126047429 | 4.6691% | 51.29% |
| 15 | 0.047818036 | 0.047275998 | 1.1335% | 0.047818036 | 1.1465% | 83.62% |
| 16 | 0.033943052 | 0.033894115 | 0.1442% | 0.033943052 | 0.1444% | 97.41% |
| 18 | 0.018474960 | 0.018470180 | 0.0259% | 0.018474960 | 0.0259% | 96.98% |
| 20 | 0.011190830 | 0.011190814 | 0.000143% | 0.011190830 | 0.000143% | 95.69% |
| 21 | 0.008536425 | 0.008536425 | 0 | 0.008536425 | 0 | 100% |
| 24, 28, 32, 64 | 0.003695009 | 0.003695009 | 0 | 0.003695009 | 0 | 100% |

### Cost sensitivity

A wire is one member and weight format. A probe here is one complete member and activation-format evaluation.
Activation aliases can share a wire. The unit model charges one second per wire and one second per evaluation.

| Qwen4 arm | Wires | Evaluations | Unit seconds | Estimated encode seconds | Estimated Stage 1 seconds |
|---|---:|---:|---:|---:|---:|
| B | 341,989 | 341,989 | 683,978 | 47,731.96 | 12,316.70 |
| C and D | 435,401 | 435,401 | 870,802 | 58,114.54 | 15,727.47 |
| D, one round | 356,728 | 356,728 | 713,456 | 49,847.81 | 13,085.89 |

One round avoids 78,673 wires and 78,673 evaluations. The unit model saves 157,346 s.
The second model estimates 8,266.74 s of encode work and 2,641.58 s of Stage 1 work saved, or **3.03 serial hours**.
The archive gives job durations. It does not separate teacher passes, setup, overlap or per-format times.
These estimates allocate total work to cells. They cannot establish actual elapsed time saved.
Each extra teacher pass of T seconds would reduce the one-round saving by T and the seven-round saving by 7T.

The Qwen4 encode model uses `v86-optb-wire-0a41409e93.log` and `v86-optb-wire-recover.log`.
It uses 4 dense chunks, 38 complete expert timings and 1 head job. It excludes two partial waits.
It splits each member's mean encode time in proportion to the q256 rates in that structure.
The score model allocates 6,899.9 s across layers 21–39 in proportion to the number of parameters evaluated.
It splits the 1,195.4 s head job equally across 17 formats.
The source logs are `v86-optb-wave2-chunk1-l21-39.log` and `v86-optb-wave2-chunk2-l40-40.log`.
The LFM score windows cover only T2 work. They cannot price a complete three-family run.

## Sharing sensitivity

Arm E uses the full measured menu and the ordered paths from #6228.
The independent reference already shares identical frames. The joint solve allows at most 0.5% more B2 per release.
The pinned solve fixes every block of the last release to its independent winner. Each independent assignment matched the exact solve.
The totals count variable frame payload once per block and physical weight layout. Fixed payload cancels in the differences.
The archives have no packaged files for these new winners. Adjacent bytes below count new frames only.
The JSON leaves `adjacent_new_file_bytes` null until a file inventory is available.

| Model and policy | Unique bytes | Saved bytes | Adjacent new frame bytes | Regret in cap order | Open gap in bytes |
|---|---:|---:|---|---|---:|
| LFM independent | 7,335,148,698 | 0 | 2310745822, 1437926682 | 0, 0, 0 | — |
| LFM unpinned | 6,988,609,432 | 346,539,266 | 2143947388, 1258185850 | 0, 0.2792%, 0.4656% | 208,618,471 |
| LFM pinned | 7,168,350,264 | 166,798,434 | 2143947355, 1437926715 | 0, 0.4289%, 0 | 196,807,517 |
| Qwen4 independent | 52,892,594,716 | 0 | 18707287624, 18720939297, 0, 0 | all zero | — |
| Qwen4 unpinned | 50,841,747,139 | 2,050,847,577 | 17790707217, 17590071845, 0, 0 | 0.4995%, 0.4996%, 0.4984%, 0.4984%, 0.4984% | 386,367,284 |
| Qwen4 pinned | 50,931,247,588 | 1,961,347,128 | 17773575668, 17696662835, 0, 0 | 0.4997%, 0.4999%, 0, 0, 0 | 219,959,395 |

LFM uses 5.1, 5.4 and 5.6 GB. Qwen4 uses 16, 20, 24, 28 and 32 GB.
All four shared results are feasible. The gaps prevent a claim of minimum payload.
The Qwen4 check with only 16, 20 and 24 GB returned the same byte totals and gaps.
Both unpinned Qwen4 integer solves reached the existing 70 s limit. Their incumbents can vary across runs.

## Reproduce the replay

Run the commands in a CPU-only Flux job from the repository root.
Use one x86 core, 2 GiB of RAM, one native thread per library and a local output directory in `$OUT`.
The runs used Python 3.12.12, NumPy 2.5.4, SciPy 1.18.1 and the original runtime source at `23b4a4c144900089d5bf3017d411fefa1ebc7887`.
The original runtime supplied only the format metadata. This replay does not qualify a runtime.

| Input | SHA-256 of schedule.json |
|---|---|
| LFM | `ef4acaf6c26d08274a8d3caf3676eb06ec3761587537be74bce4877af896284a` |
| Qwen4 | `05688249d858fe8e75d01a72f316e9649845aaf6a25e058a4c987ba08ece41e7` |

```bash
L=/mnt/shared/flux-jobs/pact-lfm-moe-t2-20261203/stage3-t2/full_3family_native_t2/schedule.json
Q=/mnt/shared/flux-jobs/pq-5774-qwen4-prep-dec04/run-256x512/v86-optb/stage3-opta/blackwell/prices/schedule.json
python -m tools.pact_masked_replay "$L" --batch-size 6 \
  --caps 4998876423 4998876424 5000000000 5008752984 5100000000 5200000000 5400000000 5600000000 \
  --share-caps 5100000000 5400000000 5600000000 --json "$OUT/lfm.json" --markdown "$OUT/lfm.md"

python - "$Q" "$OUT/timing.json" <<'PY'
import json, sys
from pathlib import Path
rates = {}
for rows in json.loads(Path(sys.argv[1]).read_bytes())["blocks"]:
    name = rows[0]["operators"][0]["module"]
    kind = "routed_moe" if name.endswith(".experts") else "head" if name == "lm_head" else "dense"
    formats = [next(iter(r["assignment"].values())) for r in rows]
    rates[kind] = {f: int(f.partition("@")[0].split("_R")[1]) for f in formats}
costs = {"dense": (15.370833333333334, 0.13894030987404113),
         "routed_moe": (1.6305612664473683, 0.0320757370262804),
         "head": (3228.0, 70.31764705882354)}
model = {}
for kind, menu in rates.items():
    encode, score = costs[kind]
    fields = model[kind] = {}
    for f, rate in menu.items():
        fields[f.partition("@")[0]] = dict(encode_seconds=encode * rate / sum(menu.values()))
        fields.setdefault(f, {})["score_seconds"] = score
Path(sys.argv[2]).write_text(json.dumps(model))
PY

caps=(12500000000 15000000000 16000000000 18000000000 20000000000 21000000000
      24000000000 28000000000 32000000000 64000000000)
python -m tools.pact_masked_replay "$Q" --batch-size 24 --caps "${caps[@]}" \
  --share-caps 16000000000 20000000000 24000000000 28000000000 32000000000 \
  --timings "$OUT/timing.json" --json "$OUT/q.json" --markdown "$OUT/q.md"
python -m tools.pact_masked_replay "$Q" --batch-size 24 --caps "${caps[@]}" --max-rounds 1 \
  --share-caps --timings "$OUT/timing.json" --json "$OUT/one.json" --markdown "$OUT/one.md"
```

Use `--share-caps` without values to omit E. For the shorter sharing check, remove the final two sharing caps.
Omit `--timings` for unit costs only.
Optional `teacher_seconds` in the timing file charges one pass per wave, including the seed wave.
For mixed choices include `per_unit[unit][format].b2` in the schedule. Each sum must equal the recorded row loss.
For one packaged file per block, supply `packaged_files[module][block_format_key]` with `sha256` and `bytes`.
Each replay writes a JSON receipt with the schedule digest, acquisition batches, block selections, exact losses and solver status.

The x86 Flux records are under `/home/rob/tmp/pq6247-9jTnH6/`.
Each directory contains the command, job ID, status, event log, stdout and stderr.
The replay directories also contain `report.json` and `results.md`.

| Check | Directory | Flux ID |
|---|---|---|
| Stage 1 parity | `verify-inputs` | `f7opcWv7yiw` |
| LFM | `lfm-final` | `f7otEJefY5V` |
| Qwen4, five sharing caps | `qwen3` | `f7oqXxzgCby` |
| Qwen4, one acquisition round | `q-budget-final` | `f7otERui27R` |
| Qwen4, three sharing caps | `qwen-final` | `f7otMVrmRjm` |
