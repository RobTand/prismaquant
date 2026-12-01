# CPU test execution on 2026-12-01

BuildBuddy ran one pytest process on x86_64 AMD EPYC with one native thread
per library. Both runs used Python 3.12.3, Torch 2.15.0+cpu, Transformers
5.16.1, and Tessera commit `e89757b9e39866dd253ca76215c112226724921f`.
The base was `944707153` and the test changes were at `6b0037246`.

The 17-file baseline used `pytest --durations=50`. It reported 732 passes
and seven skips in 406.615 seconds of process wall time. Its log has the
file list and ranked node durations. [Baseline](https://app.buildbuddy.io/invocation/acf5d1dd-1c2a-45cf-ad69-016c5a7d753e)

```sh
time python -m pytest -q --tb=short --durations=50 --durations-min=0.05 \
  tests/test_tessera_legal_domain.py tests/test_tessera_menu.py
```

| Two-file run | Base | Test changes |
| --- | ---: | ---: |
| Process wall time | 89.213 s | 82.225 s |
| Process user plus system CPU time | 88.943 s | 81.834 s |
| Test outcomes | 139 passed, 1 skipped | 139 passed, 1 skipped |

Both runs exited 0. The wall time fell by 6.988 seconds, or 7.8%. The skip
requires the mounted GLM configuration. These measurements cover the two
files on BuildBuddy. [Base log](https://app.buildbuddy.io/invocation/eb949dec-c6eb-49aa-9c63-e62df8641abb) · [Changed log](https://app.buildbuddy.io/invocation/bf77a743-5c01-4343-9232-3e466eec403c)

- Three legal-domain tests ran under `python -m cProfile -m pytest`.
  Calls to `_shape_refusals` fell from 13,061 to 7,427. The report and
  candidate tests share the actual inventory. The drift case uses one GLM
  shape. [Base profile](https://app.buildbuddy.io/invocation/205fdcaf-16fb-4207-8687-c4cc8a63b56c) · [Changed profile](https://app.buildbuddy.io/invocation/baa8245b-03bc-4a8f-90b3-d21f7d83cd6d)
- Seven shard geometry cases keep the same formats, rates, and column
  count. With 16 rows in place of 64, inclusive `viterbi_window` time
  fell from 4.736 to 2.824 seconds in the profiler. [Base profile](https://app.buildbuddy.io/invocation/fc7125f2-88a1-4439-b6eb-93e8c3412b66) · [Changed profile](https://app.buildbuddy.io/invocation/82ae164b-701d-4d2a-8edc-20fc6048d300)

With `TL3B_OUT` set and pytest's base temp directory under `/tmp`, the KL
intake and Tessera profile modules went from 5 failures and 13 passes to
18 passes. The CPU run checked the recorded traces. Live trace collection
requires the TL3b GPU lane. [Base run](https://app.buildbuddy.io/invocation/043b07c3-80f0-4bf2-a5e3-5ea9f4e8ad24) · [Changed run](https://app.buildbuddy.io/invocation/8cd6fb7e-0f92-4bf1-b4d1-390d36bc4355) · [Sandbox prerequisites](https://github.com/RobTand/prismaquant/issues/5451)
