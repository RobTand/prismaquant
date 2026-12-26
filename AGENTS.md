# PrismaQuant Agent Rules

These rules are mandatory for coding agents working in this repository.
Before implementing new functionality, read this file,
`docs/design/design_guidelines.md`, and `docs/ARCHITECTURE.md`.

**GGUF is deprecated, per Rob on 2026-10-17.** Preserve the existing GGUF code,
but do not fix, enhance or extend it. The GGUF contracts below describe the
retained implementation, not an ongoing support commitment. Focus new work on
the supported compressed-tensors and PQX/URTQ1 paths within their existing gates.

## Repository change delivery

Every change to `main` must start with an issue in this repository and arrive
through a pull request. Never push commits directly to `main`. When the change
completes an issue, put a supported closing reference such as `Closes #123` in
the pull request description so GitHub links its native closing relationship.
For a partial slice, instead add an explicit `Refs #123` or `Part of #123` line
naming an OPEN parent issue in this repository. The merge queue reads only the
text: it needs one such line in the body and a `prismaquant-<N>` branch. It does
not check that the issue exists or is open, so name a real OPEN issue yourself.
Do not create a bookkeeping issue just to deliver a slice.

## Core Principles

1. **GPU-bound by default.** Production probes, cache fills, recache,
   polish, export, and validation must be designed so the GPU is the
   bottleneck. A hot path that is CPU-bound, disk-bound, or NVMe-bound is a
   bug unless the user explicitly requested an offline data-prep step.
2. **Self-contained, deterministic operation.** Agents may design, diagnose,
   review, and improve PrismaQuant, but they must not be required to operate
   it. Ordinary quantization, distributed scheduling, barriers, retries,
   recovery, allocation, export, and validation must run from explicit
   versioned configuration and machine-readable state through deterministic
   code paths. If execution needs intelligence to decide what to do next, the
   application is missing a contract or state-machine transition. Ambiguous
   state must fail closed; an operator or agent may repair the implementation
   or supply a new explicit input, but may not serve as the runtime scheduler.
3. **Use the existing cache and prefetch system.** Do not create a parallel
   cache, preload, or residency mechanism for rendered weights or
   activations. Extend `ProductionWeightCache`, `PerturbedActivationCache`,
   the streaming model prefetch path, or the existing pipeline wiring.
   Production paths should fail fast when required resident data cannot be
   prefetched instead of silently streaming from NVMe.
4. **Right quantization for the right layer.** Preserve PrismaQuant's core
   contract: per-Linear empirical selection with measured quality/cost
   tradeoffs. Avoid model-wide defaults unless they are only a fallback or
   have been validated against the per-Linear path.
5. **Only ship formats the target engine serves performantly.** A format can
   appear in research menus before it is production-ready, but it must not
   become a production default until the engine for its container loads it,
   generates correctly, and uses a performant kernel on representative shapes.
   Use vanilla vLLM for `compressed-tensors`. Do not add PrismaQuant kernels
   to that lane. Use `prismaquant.pqx_compile` for native PQX releases with
   URTQ1, FP8 E4M3 and BF16. PQX is a format-only lane. The shell pipeline
   does not select it for automatic export. Preserve the deprecated GGUF
   path and its bit-exact checks against `gguf-py`.

   Use the public `vllm-pqx` APIs and the pin in `prismaquant/pqx_runtime.py`.
   Verify the runtime contract before pricing or admitting a PQX route.
   Keep export and serving checks independent. Load the serving stack only
   in its declared environment. Use producer metadata for metadata checks.
   Core vLLM patches require an explicit exception.
6. **Measure on the same calibration contract.** New levers need apples-to-
   apples KL, bpp, and runtime measurements. Compare against the relevant
   shipped or current baseline using the same calibration set, sequence
   length, layer assignment semantics, and production cache behavior.
7. **Report bpp over quantizable parameters only.** Count an untied output
   head if the target lane admits it, including when the allocator selects
   BF16. Exclude tied heads, heads the lane refuses, and other immutable
   model components. Compare published uniform NVFP4 and GGUF k-quants on
   the same population. Use exact-scale FP8 for the FP8 comparison.
8. **Reuse local abstractions.** Prefer the existing format registry,
   allocator, production cache, recache, validation harness, and pipeline
   flags. If an abstraction is missing, add it at the shared layer rather
   than building a one-off call site.
9. **Keep cross-layer machinery archived unless explicitly requested.**
   The archived CLADO, propagated-cost, output-Fisher, PrismaSCOUT iteration,
   QUBO, and polish-of-many code is research context, not a production
   shipping lever.
10. **Use the known-good Docker environments.** PrismaQuant has Docker images
   with the required CUDA, PyTorch, Transformers, vLLM, and pipeline
   dependencies already installed. For GPU runs, validation, export, and
   large-model experiments, use those working containers first instead of
   assuming the host Python environment is sufficient or rebuilding ad hoc.
11. **Acquire required dependencies and artifacts.** Agents are authorized to
    download and install task-required files, model checkpoints, CLI tools,
    libraries, packages, and container images without asking solely for
    download/install permission. Prefer scoped, user-local, or containerized
    installs where practical, pin or record versions needed for reproducibility,
    and continue to use the known-good Docker environments for GPU work.
12. **Keep `docs/ARCHITECTURE.md` current in the same commit.** A change to
    pipeline defaults, the stage graph, the format menu, the plugin contract,
    serving-lane defaults, or ship gates is incomplete until
    `docs/ARCHITECTURE.md` (and its diagrams, if topology changed) reflects it.
    `tests/test_docs_staleness.py` and
    `tests/test_architecture_doc.py` enforce the mechanical subset. Dated
    results docs and handovers are append-only history, never a substitute.

13. **Measurement is first-class, and telemetry counts as measurement.** Any
    claim about speed, cost, residency, or "where the time went" is carried by
    a measurement, never by log-line reasoning. Profile BEFORE the change and
    AFTER it -- the delta is the claim, and a bench number without a profile
    does not establish where the time went. Two instruments, both required,
    because they answer different questions: an **in-process profiler**
    (`torch.profiler`, py-spy, `/proc/PID/io`, `nsys`) says where time goes
    *inside* a run; the **Netdata series on both boxes** says whether the box
    was actually loaded, which no in-process tool can see. Attach the evidence
    to the finding, and put it in the acceptance criteria of every perf
    delegation.

    On GB10, **`nvidia_smi.gpu_utilization` is non-diagnostic under load**: it
    means "at least one kernel is resident", not "the SMs are working", and it
    reads 96% for a memory-stalled kernel exactly as for a saturated one
    (measured 2026-08-28: 96% on both sides of a 5.83x throughput change).
    `utilization.memory` is worse -- a fake hard 0. Read **power against the
    ~140 W envelope** instead, and rank implementations by **work per joule**;
    the envelope fraction also estimates remaining headroom, which wall-clock
    cannot. Do not diagnose a GPU hot path from utilization.

14. **Fix the finding where you found it -- file only what you cannot.** A
    defect you noticed and neither fixed nor filed dies with your context. But a
    ticket is not the only record, and it is usually the worse one: whoever
    tripped over the defect understands it better than any fresh agent will, and
    that understanding evaporates the moment the task returns. A filed one-liner
    then costs a brief, a worktree, a fresh-context ramp-up, a report and a
    merge, to re-derive what somebody already knew. (Rob, 2026-09-03, watching a
    dozen tickets arrive in an hour: *"we're just proliferating issues right now
    that may make sense to fix in the context of the way in which they were
    discovered."*)

    **Default: fix it, on your branch, in a separate commit.** One commit does
    one thing so a reviewer can take it or drop it alone -- that constraint is
    satisfied by a second *commit*, and was never a reason to leave a defect
    unfixed. Only the mixed commit is forbidden.

    **File instead when the fix is not yours to make:**
    - it needs a decision only Rob prices -- a default moves (outside a lead's
      Principle 15 standing discretion for receipt-verified, strictly-better
      knobs), an artifact's bytes move, a format menu or serving lane changes,
      a ship gate is involved;
    - it needs a measurement you are not set up to take -- a served A/B, a
      second model, the other box;
    - it lives in another agent's live branch (read theirs, never edit theirs);
    - it is large enough to swamp the diff of the task you came for.

    Two bounds, so this is not a licence to widen scope: it covers what you
    **trip over** doing the task you came for, never a hunt for adjacent work;
    and every off-task fix is named in the report, one line each, so nothing
    lands unannounced.

    **When you do file, timeliness still binds.** Same working session, before
    starting the next task -- not at the end of the day, not in a handover, not
    in a summary. A finding held in context for "later" has already failed. The
    bar is **"I believe this is wrong"**, not "I have proved it is wrong and
    scoped the fix": over-filing beats losing a finding, and fixing beats both.

    **Say which it was.** An issue filed under this principle records whether the
    filer could have fixed it and chose not to, and why. Without that, a backlog
    stops describing the work and starts hiding it.

    What a filed issue otherwise owes is little: the **evidence at `file:line`**
    (read the line, do not repeat a claim), what breaks and under what inputs, a
    **severity** from the rubric below, and what would fix it -- or, when the fix
    is a judgment call, the options and who decides. Say plainly what you did
    *not* measure, and file an uncertain finding with its uncertainty stated.

    **Severity rubric.** `P0` -- can ship or serve a wrong artifact. `P1` -- a
    gate that cannot catch its own defect, or a wrong or underived number that
    a decision reads. `P2` -- provenance, observability, or a claim beyond its
    evidence. `P2+` -- an important `P2` with a documented objective urgency
    trigger: it blocks a named, already required near-term acceptance or
    handoff from obtaining trustworthy evidence, irreplaceable evidence sits
    at a concrete retention/deletion deadline, or measured recurring resource
    waste threatens an approved campaign's admitted resource window. Name the
    milestone/deadline or measurement and its causal effect; a generic
    blocker, annoyance, or assertion of importance is not a trigger, and
    `P2+` is never a `P1` downgrade -- if missing provenance defeats a safety
    gate or changes a decision number, file `P1` or `P0`. `P3` -- cleanup with
    no decision riding on it. Two orthogonal labels: `measurement-needed` when
    a GPU or served A/B decides it, and `needs-decision` when the answer is a
    trade only Rob prices.

    **One visible canonical priority.** Every newly filed, reopened, or
    materially triaged owned issue carries exactly one leading title prefix --
    `[P0]`, `[P1]`, `[P2+]`, `[P2]`, or `[P3]` -- before handoff; body prose,
    a local ledger, or a status label alone does not satisfy this. Where the
    matching repository priority label exists (`P0`, `P1`, `P2`, `P2+`, `P3`
    all do), apply exactly that one priority label and remove other priority
    labels; the orthogonal labels above may coexist. If the matching label is
    absent, the leading prefix supplies the canonical priority until an
    authorized maintainer adds it: never substitute `P2` for `P2+` and never
    create labels without authority. A missing prefix, multiple priority
    labels, or a title/label mismatch blocks handoff and closure until the
    owner encodes one evidence-backed classification, and the issue routes at
    the highest displayed tier meanwhile. The review parent reviews severity,
    disposition and acceptance within its authority; urgent safe action need
    not wait for that review. Severity stays orthogonal to status: a GPU
    hold, missing owner, or user decision neither lowers it nor by itself
    promotes `P2` to `P2+`. A material reprioritization leaves an audit
    comment (old -> new priority, changed evidence, reason, reviewer), title
    and label updated together. No mass relabel or retrospective
    reprioritization of historical issues; a demonstrated `P0` path stays
    `P0`.

    **One exception, narrower than it was.** A finding in prose -- a doc, a
    comment, a docstring -- is *fixed on sight* and never filed: reading the
    cited line IS the verification, so a stale sentence is a one-line commit.
    (The former second exception, that a delegated worker neither fixes nor
    files, is withdrawn: it described a constraint workers do not have.)

15. **Standing discretion on strictly-better knobs; strip old cruft immediately (Rob, 2026-12-02 16:55 UTC).**
    Leads have Rob's standing discretion to approve and promote knobs that are
    **strictly better** (receipt-verified with zero regression) directly to
    default-ON; escalate only genuine multi-objective trade-offs. Alongside
    this authority, **strip old cruft as soon as new uplifts are enabled, and
    do not pollute the codebase with feature flags**: delete superseded opt-in
    flags, dead compatibility shims, and replaced scoring paths once the
    strictly-better uplift lands rather than retaining toggleable legacy code.

16. **One path: the auto-parallelizing fleet DAG (Rob, 2026-12-26 02:29 UTC).**
    *"One code path is the only allowable course of action. [...] Nothing aside
    the auto parallelizing DAG should be supported."* All campaign execution
    runs only through the fleet DAG (`dag_graph.py`, `dag_reconciler.py` and
    `pact_campaign_reconcile.py`): capture, probe, wire, URTQ1 encode, B2,
    solve, export and validation. Each run writes the efficiency telemetry of
    `dag_telemetry.py`, and no setting turns it off. Do not add or keep another
    campaign controller, a fan-out script or a serial execution path. Add a
    stage as nodes of the graph. Add a host through a pinned
    `host_evidence.v1`. When `dag_efficiency_summary.json` ranks an alert, fix
    its cause. `tests/test_single_dag_path.py` enforces this rule.

## Code design principles — Rob, 2026-09-30

When two principles collide, pick the one that cuts future cost in THIS codebase.

HARD RULE: refactor to the principle FIRST, then change behavior.

1. Separation of Concerns — one kind of work per part (UI / domain / persistence / infra). Root principle.
2. Encapsulation / Information Hiding — small stable contract; hide internals.
3. High Cohesion + Loose Coupling — change-together lives together; independents talk narrow.
4. DRY — one authoritative representation of each piece of *knowledge* (not every similar line). Avoid over-DRY.
5. KISS — simplest design that works; complexity is the long-term tax.
6. Single Responsibility — one reason to change.
7. Depend on Abstractions — policy doesn't depend on details; both depend on contracts.
8. YAGNI — no speculative features, frameworks, or "later" hooks.
9. Composition over Inheritance — assemble pieces; don't grow fragile hierarchies.
10. Open/Closed (with discipline) — extend at stable boundaries; only where change showed up twice.

Honorable: Law of Demeter · fail fast / illegal states unrepresentable · optimize for deletion · Unix do-one-thing + compose.

Treat as constraints. Violate slogans when judgment says so.

## Implementation Checklist

Before editing:

- Identify the existing mechanism this change should extend.
- Decide how the change stays GPU-bound and resident-prefetched.
- Decide what the before/after measurement is, and which instrument
  produces it (in-process profiler, Netdata series, or both).
- Define the vLLM compatibility gate if formats, export metadata, kernels,
  or compressed-tensors layout are touched.
- Define the KL/bpp/runtime comparison and calibration set.

When writing tests:

- Use ownership-scoped observable oracles and positive evidence against
  independently known expectations. Counters alone, assertions that repeat
  implementation calculations, and assertions of a mock's configured return
  value do not prove the behavior under test.
- Synchronize ownership transfer and completion publication with explicit
  events, conditions, or bounded condition polls. Exercise the publication
  boundary; do not assume worker scheduling or callback order, or sleep for
  readiness. Scheduling quiet does not prove worker-owned references are gone.
- Inject or fake clocks for time-dependent behavior. Never assert wall-clock
  or elapsed-time thresholds; timeouts are generous failure bounds, not
  correctness or performance oracles.
- Seed randomness, use `tmp_path` and fake network transports, and declare
  explicit CPU and memory budgets that account for parallel workers, including
  xdist. Do not depend on host load, host CPU count, test order, environmental
  identity reuse (such as inode or mtime reuse), unseeded randomness, real
  network calls, or fixed temporary paths.
- Ambient cgroup totals include unrelated allocations and cannot establish
  ownership release. Positive mapping-lifetime observations prove the scoped
  mapping behavior, not an exact cgroup-wide physical-memory delta, and do not
  replace separately scoped committed-memory semantics coverage.
- Fix the cause of a failing test. Never retry, quarantine, skip (including
  isolation skips), enlarge tolerances, or weaken a failing assertion to obtain
  a pass. Retries and isolation skips fix neither an ambient-total oracle nor
  an ownership-publication race.
- Require substantive independent review of the guidance and existing positive
  regression coverage. Mechanical checks and passing commands alone cannot
  establish their quality.

Before finishing:

- Run targeted tests and compile checks for touched modules.
- Attach before/after profiler evidence for any hot-path or perf change;
  rank GPU work by work-per-joule, never by utilization.
- Add or update tests for new policies, format gates, cache residency, or
  validation behavior.
- Record measured results, commands, and log paths in docs when a claim is
  based on a run.
- Leave experimental methods opt-in until the validation gate in
  `docs/design/design_guidelines.md` is satisfied.

## PACT v2 & PQX Serving Standing Traps

1. **Zero-byte resident reconciliation (`#5575`, `pact_v2_promotion.py`).**
   Verify live vLLM `resident_tensors(mod)` unique CUDA storage matches solver
   `resident_by_rank` to `0 B` (`--max-resident-delta-bytes 0`) in the same
   accounting scope; never join raw storage pointers across separate process
   lifetimes.
2. **Fail-closed promotion & standing (`#5575`, `select_validated_frontier.py`).**
   Never strip `__prismaquant__` metadata or bypass `pact_v2_promotion`. Raw
   `prismaquant.pact_v2_assignment.v1` and unadmitted
   `prismaquant.prefill_frontier.replay.v1` configs must fail closed at
   selection. Verify inputs through single-read SHA-256 pins and keep uniform
   control rows identity-bound (`assignment_sha256`).
3. **R9 `kl_max` population basis (`validate_assignments_kl.py`).**
   Production R9 computes `kl_max` over per-sequence KL window means, not
   per-token maxima. Always state the tail basis explicitly and, under
   `--tail-eta auto`, record `eta=0` (`reason: absent`) when single-seed
   receipts lack repeat-tail series (explicit numeric `--tail-eta` keeps its
   supplied value).
4. **Explicit `PASSTHROUGH` for eligible plan entries and hybrid schedules (`#5576`, `#5592`, `#5594`).**
   Preserve explicit `"PASSTHROUGH"` for eligible entries that the profile
   pins to BF16. For LFM2.5, use the checkpoint names
   `model.layers.<N>.conv.in_proj.weight` and `model.layers.<N>.conv.out_proj.weight`.
   Exclude norms and other tensors outside the plan. In historical plans,
   omission from `--plan-json` applied the default grid. The `--cached-units`
   path refused vLLM's sliced `short_conv.in_proj`. Per-block
   `candidate_formats` menus for hybrid dense+MoE schedules and `fixed_owners`
   propagation from `fixed_wire_manifest` into `PhysicalSchedule` / `bind_fixed`
   landed in `#5594`; `#5592` validated per-block menus and `ModelTopology`
   `fixed_resident` accounting end-to-end on `LFM2.5-8B-A1B` (`fixed_wire = 0`,
   without exercising `fixed_wire_manifest` -> `fixed_owners` propagation).
5. **PQX runtime and MoE telemetry.**
   Check the runtime package, commit, contract digest and wheel digest in the
   served receipt. Use the bind-time static route census. Reject any fallback
   route. Keep that census separate from the per-leaf activation census and
   the same-process allocator census after load. Compare allocated and
   reserved bytes per rank against the declared limit.
   Bind routed leaves in producer order. Include MoE tables and slab padding
   in resident bytes. Use the actual payload lengths for wire costs. Do not
   infer routed shapes from dense telemetry. For routed A4 scoring, use
   the two group scales (`w13`, `w2`) only when the runtime uses them.
6. **Exact 4D solver & replay attribution (`#5574`, `pact_exact_v2.py`).**
   Require byte-identical `replay_pareto_v2` verification on every promoted
   proposal. Check `dominance_checks` before attributing recoveries to 4D CDQ
   skyline pruning, and always state both solver cap mode (e.g., CUDA-graph
   M512 cap) and live serving execution mode (e.g., eager stock vLLM).
7. **Stream-primed isolated CUDA timing in eager commingling probes (`#5592`).**
   In eager-mode commingling probes, starting an isolated CUDA event pair on a
   drained (synchronized) stream folds host-launch latency into `pos == 0`
   draws and explodes A/A equivalence bands (`3,061/3,200 = 95.66%` spike rate
   across the 16 unprimed fit arms before priming). Prime the CUDA stream with
   a calibrated spin before recording `start`, stamp `isolated_stream_prime_cycles`
   into every census and trial (recorded as `census_isolated_stream_prime_cycles`
   and `trial_isolated_stream_prime_cycles` in `protocol.json`), and enforce
   uniformity across all assembled arms (`f63Lo5uugWK` vs `f62YbVKvV1h`:
   `238 -> 0` `> +100 µs` spikes; `M512` band `338.75 -> 37.38 µs`, `9.06×`).
