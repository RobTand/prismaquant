# PACT exact search on dl380g10

The first measurements use the native backend before independent proof became a publication requirement.
The reviewed measurements include native replay and the independent Python proof. [Reviewed publication timings](#reviewed-publication-timings)

The Rust solver completed the Qwen3-0.6B tight-RAM, fast-prefill search under its original limits.
The M512 CUDA-graph receipt caps wire at 220,200,960 B, rank-0 resident storage at 243,715,533 B, and prefill at 14.493 ms.
The optimum uses 219,880,164 wire bytes, 243,606,360 resident bytes, and 14,487,080,670 workload ticks. Its loss is 2,882,408,462,369 ticks.
The time scale is 1,000,000,000 ticks/ms. Its assignment SHA-256 is `7ba6179b153760e5be360e282cf401a7c7beca995f6aaf248e9f6fc5df4a24b2`.

## Search and replay

The Python reference exhausted its 8,000,000 dominance checks at block 55.
We supplied the Rust assignment as an incumbent to a second Python search. Python repriced it and proved the same canonical optimum under the original limits.
That independent solve took 69.45 s, examined 3,757,152 transitions, and made 5,185,317 dominance checks.
It reproduced the complete point, including the physical price breakdown.

The December 2 GB10 report lists six Qwen cases that reached a historical search limit.
At base commit `611b937ee9794b9016f27ef3eeb5a2f7fc0fb24d`, Python already solves five.
All six use 112 physical blocks and the original 500,000-state, 40,000,000-transition, and 8,000,000-check limits.
The CPU search uses archived CUDA-graph M512 prices. The earlier served measurements used eager stock vLLM.
This benchmark measures offline CPU search and reuses the archived GPU prices.

[Original GB10 campaign](2026-12-02-pact-v2-full-model-gb10-e2e.md)

## Measurements

Times cover the first `solve_pact_v2` call. The Rust time includes process startup, binary verification, JSON transfer, search, and independent signed repricing.
The publication replay is a separate solve. Each backend used the same bound inputs, caps, and resource limits.
The full-model jobs each admitted two cores and ran up to two cases at once. Fixing CPU admission leaves host load free to vary.
Each table entry is one observation.

| Case | Python s | Rust s | Speedup | Checks, Python / Rust | Peak states, Python / Rust | Replay discrepancies |
|---|---:|---:|---:|---:|---:|---:|
| Qwen v1, wire and 6.8286 ms | 42.886 | 1.651 | 26.0× | 0 / 0 | 7,540 / 7,032 | 0 |
| Qwen v1, wire, RAM and 14.493 ms | 159.317 (limit) | 7.429 | Recovered | 8,000,000 / 1,077,235 | 69,696 / 18,711 | 0 |
| Qwen v1, tight RAM and 12.5 ms | 11.966 | 0.895 | 13.4× | 0 / 0 | 1,839 / 558 | 0 |
| Qwen v1, tight RAM and 14.5 ms | 190.982 | 15.248 | 12.5× | 0 / 0 | 54,588 / 45,116 | 0 |
| Qwen v2, strict RAM and 12.5 ms | 232.133 | 3.410 | 68.1× | 0 / 0 | 37,004 / 12,169 | 0 |
| Qwen v2, strict RAM and 14.5 ms | 173.512 | 6.199 | 28.0× | 0 / 0 | 35,704 / 23,165 | 0 |
| Synthetic MoE, 45 layers | 0.653 | 0.062 | 10.6× | 461 / 338 | 7 / 7 | 0 |
| Synthetic MoE, 80 layers | 1.867 | 0.173 | 10.8× | 3,144 / 1,579 | 17 / 17 | 0 |
| Historical frontier, one block | 0.00317 | 0.01358 | 0.2× | 0 / 0 | 2 / 2 | 0 |

The synthetic routed schedules contain one attention block and one eight-expert block per layer.
Each block has three whole-block choices. Wire, resident storage, and latency each have a cap.
The 45-layer and 80-layer cases bind 405 and 720 logical members, respectively.
The one-block historical fixture has two frontier points. Both native frontier bytes and its canonical digest match `pact_v2_frontier_292083c93.json`.

Each Rust publication repeated the full solve from pinned inputs and compared the canonical frontier bytes.
The comparison job also checked every published point against Python, including the assignment, all integer prices, and the full breakdown.
Counters record each implementation's search work.

## Profiles and host load

Python sampled the active solver frame with a 10 ms process CPU timer.
On the tight-RAM, fast-prefill refusal, it recorded 1,321 samples in `extend`, 1,298 in `_add_columns`, and 1,082 in the recursive skyline function `survivors`.
The most frequent frame was `<genexpr>` (4,478 samples), which covers several call sites.
Rust measured folding, construction of bounds and incumbents, and search with an in-process monotonic clock. Its skyline timer runs inside the search timer.

In the first recovered Rust solve, folding took 3.11 ms, and bounds and incumbent construction took 1.48 s.
Search took 5.89 s, including 3.98 s in the skyline. The adapter and solve together took 7.43 s.
The separate native replay took 6.78 s.

Netdata reported mean host CPU user plus system time of 67.3% on dl380g10 during the Qwen Python window and 72.4% during the native window.
The corresponding means were 2.2% and 3.8% on sparky, and 2.0% and 0.6% on sparklina.
The synthetic Python window averaged 58.8% on dl380g10. The compressed series contains CPU, RAM, and I/O for all three hosts.

A native run with one-block incumbent repair used all 8,000,000 comparisons at block 85 of the tight-RAM, fast-prefill case.
It had reached 20,332,770 transitions and 108,673 peak states. Paired moves gave the proof a better feasible loss bound.
Every accepted move went through the signed pricer. The change in search work accounts for recovery at the fixed budget.
The other five Qwen cases used zero dominance checks in both implementations.

## Reproduction and receipts

Use `rust/flux-rust.sh LABEL` to build the release binary, run Clippy, and run the protocol and differential suites.
The job writes `pact-solve-rs` and `binary.sha256` under `/mnt/shared/flux-jobs/LABEL/`.
Set `PACT_SOLVE_RS` to the binary and `PACT_SOLVE_RS_SHA256` to its trusted digest for native runs.
For example, run these commands from the checkout. Use a fresh label on each submission.

```bash
build_label="pact-verify-$(date -u +%Y%m%dT%H%M%SZ)"
rust/flux-rust.sh "$build_label"
rust/flux-rust.sh "$build_label-moe80" bash -ec '
  export PACT_SOLVE_RS="$1/pact-solve-rs" PACT_SOLVE_RS_PROFILE=1
  export PACT_SOLVE_RS_SHA256
  PACT_SOLVE_RS_SHA256=$(cat "$1/binary.sha256")
  python rust/benchmark.py rust moe80
' _ "/mnt/shared/flux-jobs/$build_label"
```


Use `python rust/benchmark.py compare PYTHON_QWEN PYTHON_SYNTHETIC RUST PYTHON_WITH_INCUMBENT` inside Flux to repeat the comparisons and collect Netdata.

The fleet keeps each job under `/mnt/shared/flux-jobs/`. Each directory contains the source commit, job allocation, event log, stdout, stderr, verdict, and exit status.

| Receipt directory | Flux job | Evidence |
|---|---|---|
| `pact-5609-baseline-a` | `f61hgY1nZnf` | Python on all six Qwen cases |
| `pact-5609-synthetic-before-a` | `f61mgXR2LUF` | Python on the fixture and both synthetic cases |
| `pact-5609-native-a` | `f61k7fQFJQ7` | Native skyline with one-block incumbent repair |
| `pact-5609-pairs-a` | `f61mPJvN3EF` | Paired incumbent repair on the recovered case |
| `pact-5609-python-witness-a` | `f61nH63dEDM` | Independent Python proof and replay of the recovered point |
| `pact-5609-rust-a` | `f61jYwESqPD` | Initial native release tests and Clippy |
| `pact-5609-check-a` | `f61kyWeQguu` | First randomized and existing-suite differential |
| `pact-5609-check-b` | `f61o6hsfJwH` | Exact limit and wire refusal checks |
| `pact-5609-graph-a` | `f61mjmX5DHq` | First Bazel graph, wire tests, compile and I/O checks |
| `pact-5609-format-graph` | `f61par3w11H` | Generated Bazel graph, architecture, staleness and I/O checks |
| `pact-5609-verify-final` | `f61qC6s6RkT` | Release tests, Clippy, CLI, contract and differential suites |
| `pact-5609-native-final` | `f61rhiZxgkF` | All nine native measurements and in-process profiles |
| `pact-5609-comparison-final` | `f61sTxt1Uvb` | Independent point comparison and Netdata series |
| `pact-5609-gates-final` | `f61tPu3t6Wb` | The graph check found a missing fixture dependency for `rust/benchmark.py` |
| `pact-5609-gates-corrected` | `f61uaTbRjHR` | Regenerated graph and compiled Python modules. All 42 wire, I/O, architecture and staleness tests passed |
| `pact-5609-head-check` | See `jobid` | Graph and pure-Python checks on the pushed commit |

The release job used rustc 1.99.1 on x86-64. Its ELF links libc, libm, and libgcc. The binary SHA-256 is `893cf46194098e931048b442eebd89d225ce47db7c5d3987edd7438eb62962a5`.

The release job passed 2 Rust tests, Clippy with warnings as errors, 20 pure-Python protocol tests, and 186 existing PACT tests.
The differential driver used 96 seeded problems and compared 2,236 native points with the reference across those runs.
One Python dominance limit required a larger reference-only budget to verify a completed native frontier.
The historical frontier SHA-256 is `55191882152f918e2536661e83f4c93338f773cc53701cc942359706fee3ffc9`.

Three early submit clients encountered an edit to their local launcher after the jobs finished.
The saved job IDs recovered the exit statuses, event logs, and allocations for `baseline-a`, `check-a`, and `pairs-a`. All three payloads exited 0.
The final launcher reads the complete collection step before waiting.

## Reviewed publication timings

The reviewed solver uses the same recursive four-dimensional skyline cuts and comparison accounting as Python.
Native publication repeats the search from pinned inputs and independently proves the optimum, full frontier or infeasibility with Python.
An optimum witness supplies the Python incumbent. All three solves use the original limits.
The adapter hashes and executes a sealed Linux descriptor. The receipt records the digest of those bytes.

These measurements use `367beee0e78e544041fdb5bae0b3a92504165404` on dl380g10.
The executable SHA-256 is `7fb89864eb05fbedbc42c2392be8e69674d85f73f08bcad2e9ae8508f0345832`.
Each row is one publication. Elapsed time also includes loading the pinned inputs, binding prices, and encoding and checking the frontier.
The comparison job matched every point against the original Python receipts with zero discrepancies.
The historical fixture retained all point bytes. The four new provenance fields change its native document digest.

| Case | Native search s | Native replay s | Independent Python proof s | Publication elapsed s | Native checks | Peak states |
|---|---:|---:|---:|---:|---:|---:|
| Qwen v1, wire and 6.8286 ms | 1.761 | 1.446 | 16.581 | 25.977 | 0 | 7,032 |
| Qwen v1, wire, RAM and 14.493 ms | 7.078 | 6.230 | 85.170 | 104.262 | 6,442,563 | 18,711 |
| Qwen v1, tight RAM and 12.5 ms | 1.012 | 1.175 | 6.447 | 16.170 | 0 | 558 |
| Qwen v1, tight RAM and 14.5 ms | 15.325 | 18.038 | 55.781 | 94.718 | 0 | 45,116 |
| Qwen v2, strict RAM and 12.5 ms | 3.595 | 3.915 | 5.808 | 19.202 | 0 | 12,169 |
| Qwen v2, strict RAM and 14.5 ms | 8.281 | 7.742 | 24.634 | 46.545 | 0 | 23,165 |
| Synthetic MoE, 45 layers | 0.064 | 0.066 | 0.615 | 2.857 | 461 | 7 |
| Synthetic MoE, 80 layers | 0.212 | 0.199 | 2.394 | 5.866 | 3,144 | 17 |
| Historical frontier, one block | 0.01234 | 0.00914 | 0.00050 | 1.959 | 0 | 2 |

Both backends spent one comparison on the two-row four-dimensional regression and returned the first assignment.
The differential driver compares status and all points at the supplied budgets. It also compares exact frontier dominance counts.
Each of the 96 seeds includes a frontier solve with a small dominance budget.
Revision `dfbb3d71e` also checked the remaining transition budget before allocating a dynamic folding table.

| Receipt directory under `/mnt/shared/flux-jobs/` | Flux job | Evidence |
|---|---|---|
| `pact-5609-review-red` | `f626Synowxs` | Four Rust regressions and five Python cases failed against the original implementation |
| `pact-5609-review-native` | `f62736T9RPd` | Rust release tests, structured refusals and Clippy passed after the native fixes |
| `pact-5609-review-green` | `f628Uzbi6uV` | Native build passed. Portable CPython lacked `os.memfd_create` |
| `pact-5609-review-bench` | `f629B4A2Vm1` | The same missing Python binding stopped the first benchmark attempt |
| `pact-5609-review-parity` | `f629gQjPiPH` | The fleet libc memfd wrapper passed the wire and same-budget differential suites |
| `pact-5609-review-graph` | `f628XXgGrRd` | Graph impact found a test-to-test import and a duplicate validation helper |
| `pact-5609-proof-graph` | `f62AFABKZVR` | Corrected BUILD files and graph impact passed |
| `pact-5609-proof-bench` | `f629o4gLkPq` | Reviewed measurements in this table |
| `pact-5609-proof-comparison` | `f62BKo15hoM` | All nine point comparisons and Netdata series |
| `pact-5609-budget-proof` | `f62CG6PU3HZ` | Remaining transition budget, zero-edge tables, sealed binary identity and same-budget differential |
| `pact-5609-reviewed-head` | See `jobid` | Pushed revision, release tests, Clippy, protocol, published CLI replay and differential |
| `pact-5609-reviewed-graph` | See `jobid` | Generated Bazel files and graph impact on the pushed revision |
| `pact-5609-reviewed-bench` | See `jobid` | All nine publications on the pushed revision with its release binary |
| `pact-5609-reviewed-comparison` | See `jobid` | Pushed-revision point comparison and Netdata |

The final review reproduced a two-phase, one-choice case that needs one transition and two phase cells. The corrected solver charges the option once and bounds folding by the separate 1,048,576-cell ceiling.
The comparison now checks the stored frontier bytes, including native proof provenance, against canonical JSON. Set `PACT_SOLVE_RS_SHA256` to the release digest to check the native receipts against that pin.
The Flux directories `pact-5609-final-red`, `pact-5609-final-release`, `pact-5609-final-static`, `pact-5609-final-bench`, and `pact-5609-final-comparison` contain the regression, release, gate, publication, and comparison logs.
