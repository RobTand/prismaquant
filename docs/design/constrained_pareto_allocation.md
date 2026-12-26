# Constrained Pareto allocation: serving SLOs as a second selection axis

Use measured costs for each deployment. The allocator can reject an infeasible proposal.
A serving run must establish whether a selected artifact meets its latency limits.

## 1. The problem, and why it needed a second axis

The selection problem has one objective and several hard constraints.

```text
minimize    predicted_quality_loss(a)

subject to  exact_whole_artifact_bytes(a) <= B
            p95_TTFT(a, workload)          <= SLO_prefill
            p95_ITL(a, workload)           <= SLO_decode_itl
            p05_TPS(a, workload)           >= SLO_decode_tps
            resident + KV + peak_scratch   <= device_budget
            backend, shape, TP, fallback and serving-unit coupling are legal
```

## 2. Selection rules

**Latency limits.** Reject an assignment that misses a service limit.
A weighted sum would let a quality gain hide a latency violation.

**Workload.** Supply the deployment workload explicitly.
Without serving constraints, the allocator uses only its usual byte and quality criteria.
An explicit latency or device-memory constraint requires both the dispatch
table and mix; incomplete context refuses instead of ignoring the limit.
The separate measured-runtime-table path keeps its own admission contract.

**No change to `solve_allocation`.** The bits-DP's semantics for the
unconstrained case are byte-identical and pinned by
`tests/test_allocator_solver_bins.py` plus the end-to-end identity test in
`tests/test_allocator_serve_constraints.py`.

**Reference costs.** Each `(phase, M-regime)` group uses one reference route.
Ratios from different reference routes cannot establish a measured speedup.

## 3. The three pieces

### 3.1 `prismaquant/serve_dispatch_table.py` — the declarative input

Schema `prismaquant.serve_dispatch_table.v1`. Torch-free, stdlib only.

* An **arena** is one `(phase, m_regime)` cell: the reference route every row
  in it is measured against, the metric (`ttft_ms`, `itl_ms`, `decode_tok_s`,
  `operator_ms`), the reference's absolute value when one is published, the
  `statistic` it is (`p95`, `median_of_repeated_samples`,
  `single_seed_point_measurement`, `ratio_only_no_absolute`), and the `m` it
  was measured at.
* A **row** is one `(format_family, phase, m_regime, lane)` relative cost
  against that arena's reference.
* **Provenance is mandatory on every row and arena**: `source`, `date`, `gpu`,
  `measured_quantity`, `units`, `derivation`. A missing or blank field is a
  load error. `derivation` is the field that keeps this honest — published
  numbers are quoted as speedups, slowdowns, throughputs or wall times, and the
  transform into a slowdown ratio is a modelling step that belongs in the
  artifact next to the number it produced.
* `operator_ms` arenas and arenas with no absolute reference are loaded and
  kept but marked **not SLO-eligible**. They are real evidence (they are the
  only published numbers for some lanes) but policy §5 is binding: "Raw
  standalone kernel timing is never served evidence."

The same format family can select different kernels at different shapes.
Use the cost measured for the dispatched kernel.

### 3.2 `prismaquant/serve_constraints.py` — the aggregation and the verdict

**Aggregation model** (stamped as
`additive_layer_time__param_share_weighted__table_driven_proposal`): for one
phase and one arena,

```text
predicted_phase_ms = reference_ms(arena) * SUM_u  share_u * relative_cost(u)
```

summed across the workload's arenas with the mix weights, where `share_u` is
unit `u`'s share of allocated parameters and `relative_cost(u)` is the row for
`(dispatch family of u's format, phase, regime, u's resolved serving lane)`.

**The eight named assumptions**, all stamped into every artifact:

| | Assumption |
|---|---|
| A1 | **Additivity.** Whole-phase time is the sum of per-unit times: no overlap, no scheduler batching, no CUDA-graph effect, no attention/KV/router or other non-Linear work. |
| A2 | **Parameter-share weighting.** A unit's share of the reference phase time equals its share of allocated parameters. Sound only while the phase is traffic-bound. |
| A3 | **Route locality.** A unit's relative cost depends only on `(family, phase, regime, lane)`. |
| A4 | **Regime uniformity.** One workload mix applies to every unit. |
| A5 | **Baseline transfer.** The arena reference was measured on another model / shape / runtime. |
| A6 | **Resident bytes.** Resident weight bytes are the exact serialized tensor payload; runtime scratch is the operator's `peak_scratch` input. |
| A7 | **Single-stream identity.** `p05_TPS = 1000 / p95_ITL_ms`. Exact for batch-1 single-stream, not served throughput under concurrency. |
| A8 | **Statistic transfer.** Where the SLO is a percentile and the arena reference is a point measurement, the mismatch is recorded as a caveat on the check. |

A1–A8 are why the output is proposal data and why the served protocol remains
the gate. They are listed in the artifact rather than in a docstring nobody
reads at review time.

**Fail-closed rules.** A phase is UNPRICED — and therefore infeasible, never
"passed" — when any unit has no dispatch row, when the arena has no absolute
reference, or when the arena is an isolated-operator microbenchmark. "We could
not price it" is not "it met the SLO".

**Determinism.** Fixed constraint order, sorted iteration, no wall-clock, no
RNG. The binding constraint is the first violated in canonical order when
infeasible, and the satisfied check with the least relative slack when
feasible.

### 3.3 Where it is enforced, and why there

In `allocator.py`'s byte-budget ratchet: `_artifact_for_target` evaluates the
verdict on the same exact expanded assignment it just byte-priced, and `_fits`
becomes `_fits_bytes(cand) and _serve_ok(cand)`.

Three reasons for that point rather than a second DP dimension:

1. **The DP must not change for the unconstrained case.** A second bin axis
   would change `solve_allocation` for every run, constrained or not.
2. **The aggregation needs the object that ships.** It is a parameter-share
   sum over the EXPANDED, promoted assignment — super-item expansion and
   serving-unit promotion included. The DP does not see that object; the exact
   filter does. Certifying the pre-promotion proposal would certify an
   assignment nobody ships.
3. **Honesty of the claim.** The byte axis already stamps
   `additive_candidate_proposal_then_exact_assignment_filter` with
   `global_optimality_claimed: false`. A latency axis inside the DP would
   invite a global-optimality claim the outer exact loop cannot support. The
   assignment-level filter makes the weaker, true claim: every assignment the
   ratchet ACCEPTS is feasible on both axes; the ratchet probes a bounded set
   and does not enumerate the feasible set.

Candidate-level pruning was considered and rejected. A per-unit bound on a
parameter-share-weighted sum is only provable when one unit alone busts the
budget, which cannot happen for a unit whose share is small — i.e. never on a
real model. A prune that fires only on degenerate inputs is cost without
benefit, and it would require the DP to carry a second price.

## 4. Relative-tax reporting

Policy §1's reference rule travels with every verdict and every harness report:

> the reference is the fastest **globally feasible assignment under the same
> whole-artifact byte budget**, memory limits, legality rules, and
> serving-unit coupling, defined **independently for prefill and decode**.
> Summing each unit's independently fastest format is invalid.

The allocator records a `fastest_feasible_reference` per phase — but scoped
honestly, because the ratchet probed a bounded set (grid rungs, the
near-lossless cap, bisection midpoints) rather than enumerating feasible
assignments. The scope note says so in the same object as the number. Anything
narrower than the rule's denominator must declare itself narrower.

## 5. CLI and pipeline surface

Allocator flags (all optional; none supplied ⇒ pre-P5c behaviour):

```
--serve-dispatch-table PATH
--serve-workload-mix   'prefill:dense_prefill_1400=1.0,decode:decode_batch1=1.0'
--slo-prefill-p95-ttft-ms FLOAT
--slo-decode-p95-itl-ms   FLOAT
--slo-decode-p05-tps      FLOAT
--serve-device-budget-bytes INT
--serve-kv-bytes            INT
--serve-peak-scratch-bytes  INT
```

`run-pipeline.sh` exposes them as `SERVE_DISPATCH_TABLE`,
`SERVE_WORKLOAD_MIX`, `SLO_PREFILL_P95_TTFT_MS`, `SLO_DECODE_P95_ITL_MS`,
`SLO_DECODE_P05_TPS`, `SERVE_DEVICE_BUDGET_BYTES`, `SERVE_KV_BYTES`,
`SERVE_PEAK_SCRATCH_BYTES`, all recorded in `STAGE_SETTINGS_ENV`. Setting a
latency SLO without a dispatch table is refused by name.

## 6. Serving validation

Measure each route on the deployment hardware, model and workload.
Reject a proposal if any selected route lacks an applicable measurement.
Check predicted ranks against end-to-end runs with the same input requests.
Keep prefill, decode and memory limits separate.
