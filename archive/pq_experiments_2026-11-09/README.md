# Archived PrismaQuant experiments (2026-11-09, migration slice 6)

These files record past experiments and their tests. They include the pq87 GPU
comparison, Docker launchers and checks for the former execution system.
No live code imports, runs or tests these files. Git retains the original drivers.

The former execution system used by the pre-migration drivers is retired. Do not revive a file here: write the experiment again against the native
Flux stack (`prismaquant/flux_jobs.py`, `prismaquant/native_results.py`). Library behaviour that a test here pinned was ported to a test
of that library (`tests/test_serve_fingerprint_descendants.py::test_normalize_performance_argv_masks_only_arm_identity`).

Round 3 of the graph migration also retired `tools/native_result_cpu_proof.py` and
`tools/unit2_staged_proof.py`, the completed CPU result and staged-input qualification
drivers. Neither has a live caller or entry point. Their bytes remain here as
historical evidence; the native result and staged-reader library tests remain live.
