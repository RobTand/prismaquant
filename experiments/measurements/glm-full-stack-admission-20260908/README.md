# Full GLM routed-stack admission — 2026-09-08

**Current metadata admission accepts all 132 groups and all 36,423 units**,
without sampling. The maximum is 105,271,281,496 bytes (98.041521 GiB), rounded
to a 99 GiB request under the declared 104 GiB box budget.

The 124.783 GiB rejection belongs to the **old v1 Hessian export phase**.
Merged PR #379 changed that ownership before main `9ff3b97f7ba569d18e6bcecc69539abad8909591`:
the selected-anchor v2 plan prices a bounded, verified tensor-record file-page
window. No new memory mechanism or statistical approximation is required to
remove that historical planning rejection. Native full-stack execution and fit
are still separate gates.

This audit recomputes current source-header/census arithmetic through PrismaBuild.
It does not run `cmd_plan`, generate a complete capture, read tensor payloads,
start a probe or authorize a native action. The earlier draft is consulted only
for existing resource settings: max activation rows 512, streaming slots 2,
prefetch workers 1, headroom 24 GiB, anchor batch size 1 and box budget 104 GiB.
Its stale container/menu/timeout fields are not an executable specification.

## Current all-group result

The table names the widest complete row in each class. Its phase columns belong
to that row; they are not independent maxima assembled from different rows.

| Group class | Rows | Widest group | Source preparation GiB | Export GiB | Resident anchors GiB | Requested GiB |
|---|---:|---|---:|---:|---:|---:|
| Routed stack | 42 | layer 4 experts | 68.220791 | 84.368271 | 98.041521 | 99 |
| Dense fused | 45 | layer 10 shared gate/up | 54.752041 | 24.915146 | 38.588396 | 55 |
| Dense singleton | 45 | layer 10 shared down | 54.736416 | 24.637802 | 38.115724 | 55 |

The earlier 28.140/30.141 GiB dense examples described layer 0, not the maxima
across all 45 layers. A small shared-expert selection still prepares its
containing routed layer. The routed maximum retains 40.5 GiB H, 5.625 GiB X and
13.5 GiB selected weights, plus the existing source-validation, memo, scratch
and 24 GiB headroom terms. No H alias credit or smaller headroom was introduced.
`resource-summary.json` binds the complete 4 MiB inspection output and records
all group counts, request histograms and maximum-row phase terms.

## Historical execution plan

The plan used one row per group and one row per box. All rows used the same capture.
The scheduler checked the fit of each row before dispatch.
The 132 groups contained 45 dense fused groups, 45 dense singletons and
42 routed stacks of 864 units each. Together they covered 36,423 units.

Each group used one rate grid. Its worst eligible leave-one-out error determined refinement.
A batch size of one did not release the other members’ resident Hessians, inputs or weights.
The merge required exactly one complete record per group, all units and all measured costs.
A partial result with 90 rows could not pass this check.

## Why the plan charged each sibling separately

The collector shared forward accumulation for packed gate and up inputs.
It produced separate CPU outputs and input files for each unit.
Prefetch loaded and retained each selected unit’s Hessian and inputs separately.
Equal values did not reduce the resident allocation.

## Sampling limits

The sampled estimate used a probe-weighted draw and Horvitz–Thompson weights.
The standard error was approximate. The allocator did not use it.
The audit measured interpolation error for sampled experts only.
A full census has no sampling error and saves no memory.
The sampled costs could not replace the required measurements for every unit.

## Provenance and limits

The original v1 estimate is retained as dated history in
`docs/measurements/selected-source-anchors-2026-09-08.md`. The superseding writer
measurement and representative v2 derivation are in
`docs/measurements/bounded-hessian-writer-2026-09-08.md` (PR #379 / issue #377).
That measured a 1 GiB sidecar with exact byte/content-seal parity and lower
file-page ownership; it did not qualify a full GLM stack. The present all-group
metadata derivation adds coverage of the current planner, not a native fit claim.

The canonical complete capture, actual source-preparation/anchor residency,
encoder compatibility and quality/wire gates still bind. Page advice is checked
and guarded but does not guarantee physical reclamation. Runtime refusal and
PrismaBuild's fresh external-load admission remain authoritative. No model,
format menu, budget, production default or native qualification is changed.

## PrismaBuild receipt audit

- Metadata action `b597d4bfad1fd360ef215a4452e4f00d86d7d724803e0df70095271b44fe1546`:
  actual exit 0, all 132/132 admissible, zero declined, complete disjoint 36,423
  unit coverage. CPU 1 / 4 GiB, x86 dl380g10, no GPU, priority -10, native
  OMP/MKL/OpenBLAS threads each one. The inspection output SHA-256 is
  `d66555b4895bd63da5c87eca104d38da34c48903fc10de5bb5018edd6e22b307`.
- Compile/runtime inventory action
  `7f7ca771153ac269681e8447ecab2ccdf4e446517bc0a54f4543e02be20c79c3`:
  actual exit 0; helper compiles, Torch `2.10.0+cpu`, Transformers `5.16.1`,
  CUDA uninitialized. CPU 1 / 2 GiB, same worker class and native thread bounds.
- An initial compile submission was rejected before queue publication because
  the checkout changed during snapshotting. It executed no action; the clean
  resubmission above completed. No test or native result is claimed for it.

`pb-audit.json` records actual log hashes, source-bundle comparisons, terminal
status and native CAS receipt/result verification. Both actions had no live
processes in final telemetry. Full sanitized audits and the original inspection
remain at `glm-canonical-census-20260908/full-stack-admission-inspection-01/`.
No production code changed, so no new behavioral regression was needed; the
helper ran through the real current planner and its compile check passed.
