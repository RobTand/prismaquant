# Pipeline test timing on 2026-11-30

The baseline used `4506fb1a6`. Both timed runs used the same x86 Flux shape and warm Python 3.12.3 environment.
The payload used `pytest -vv --durations=30` under cProfile.
The per-file times sum pytest setup, call, and teardown for each node.

| Test file | Passed before and after | Before (s) | After (s) |
| --- | ---: | ---: | ---: |
| `test_run_pipeline_additivity_identity_audit.py` | 16 | 303.797 | 138.648 |
| `test_run_pipeline_frontier_identity_audit.py` | 25 | 206.764 | 88.730 |
| `test_select_validated_frontier.py` | 64 | 207.706 | 28.365 |
| `test_profile_scoped_walk_1492.py` | 74 | 107.429 | 7.105 |
| `test_quality_prefill_dry_run.py` | 5 | 548.436 | 285.329 |
| `test_native_receipt_table_routed.py` | 62 | 212.947 | 222.595 |

The timed command took 1759.66 s before and 949.23 s after. User plus system CPU time fell from 1757.87 s to 948.09 s.
Both runs passed the same 307 nodes. All 921 phase outcomes matched.
The combined run reused the CPU results. The focused run started a child and passed the same 134 node IDs as the baseline child.

The pytest process made 86 subprocess calls before and 47 after. Cumulative time in those calls fell from 841.111 s to 273.716 s.
The fresh `prismaquant.footprint` import took 18.00 s before and 5.11 s after.
The baseline import trace recorded 9.012 s in compressed-tensors imports.

Disk load varied between runs. Two receipt searches added disk load during the baseline until they were stopped.
Netdata sampled mean host I/O wait at 34.99% during the baseline job and 49.66% during the verification job.

- Baseline `f5cZKH1BKe7`. Commands, exit status, reports, profile, and telemetry in `/mnt/shared/tl3b/jobs/pq-opt3-before-B5LRxXrR/`.
- Import baseline `f5cb82NWDcj`. Import traces and timing in `/mnt/shared/tl3b/jobs/pq-opt3-imports-before-wT8zrES8/`.
- Verification `f5coSkcET5R`. Commands, exit status, reports, profile, telemetry, and focused replay in `/mnt/shared/tl3b/jobs/pq-opt3-after-mnxQUg9d/`.
- The importer run `f5cx2zi9H7u` passed 2,933 tests and 59 subtests across 133 additional files. CUDA and Triton availability accounted for 28 skips. The spill suite reads `/proc/self/fd`, which the x86 host rule prohibits. Commands and results in `/mnt/shared/tl3b/jobs/pq-opt3-importers-eoMh5Acz/`.
