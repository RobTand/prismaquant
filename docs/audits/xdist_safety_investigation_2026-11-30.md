# CPU xdist safety investigation

## Shared paths

- `tests/test_tessera_row_stream.py:69-178` puts the source, capture, selection, cache, and checkpoint under the test's `tmp_path`. The clean, killed, and resumed arms share `tmp_path` only within one test (lines 404-448). The test compares output files byte for byte. It excludes the execution record (lines 204-216).
- `tests/test_conftest_reach.py:80-105` puts the generated child suite and its base temp directory under the calling test's `tmp_path`. It removes the parent's `PYTEST_*` settings from the child's environment.
- `tests/conftest.py:436-441,530-592` puts the `own_process` reports and child scratch under the run's base temp directory. Workers share the `own_process` root for that run. A lock keyed by the selected node IDs protects each module's child run and report. The child starts before the proxy's per-test timer (lines 728-746).
- The Flux probe `tests/test_own_process_isolation.py::test_xdist_workers_share_one_child_per_module` passed (1 test, exit 0; `xdist-audit-own-process.log`). The probe uses two workers with `--dist worksteal`. It checks the mapped outcomes and counts one module child import (lines 144-152).

## Mutable globals

- `tests/test_tessera_row_stream.py:43-52,87-94,159-160,267-271` uses `monkeypatch` for process settings and module functions. Fixture teardown restores these changes.
- `tests/conftest.py:104-279` restores the profile registry state and the incoming `PRISMAQUANT_PROD_ACT_SCALES` setting. It resets served-quantizer identity and staged-tier policy. These resets prevent a worker from passing this state to a later test. `tests/test_conftest_reach.py:132-188` changes the globals in one child test. The next test in that process checks the clean state.

## Setup order

- `tests/conftest.py:50-101` applies resets at once for modules already loaded. For a later import, the loader applies the resets in registration order after the module body runs. Fixture teardown removes the registrations. `tests/test_conftest_reach.py:191-228` checks early and late imports. It removes its probe modules from `sys.modules`.
- The file-order probe kept the order inside each scenario. It reversed the two file arguments for the last run. The outcomes matched for these orders.

The TL3b Flux CPU box on `sparklina` (aarch64) used Python 3.12.3, CPU torch 2.15.0+cpu, Transformers 5.16.1, and the pinned tessera-quant 0.1.0. The audited source revision was `6ad18e2180fcb2a27e9ca67a17100cbc5d8e1737`.

Plain pytest ran `tests/test_tessera_row_stream.py` and `tests/test_conftest_reach.py` with `-p no:cacheprovider --basetemp="$TMPDIR/pytest"`. The run set the OMP, MKL, OpenBLAS, NumExpr, vecLib, and BLIS thread limits to 1.

| Run | Workers | Exit | Passed | Failed | Skipped | Flux JUnit output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Serial | 0 | 0 | 30 | 0 | 0 | `xdist-audit-serial.xml` |
| Parallel | 2 | 0 | 30 | 0 | 0 | `xdist-audit-parallel.xml` |
| Serial, reversed files | 0 | 0 | 30 | 0 | 0 | `xdist-audit-reversed.xml` |

The sorted JUnit tuples (file, class name, case name, outcome) gave the same SHA-256 of their JSON bytes in each run: `97603bf93b31fae0b228dfa13931b05552ed2b7f13e55652ef585806e981422d`. This probe does not cover the whole CPU selection. It does not certify `-n auto` or large-core scaling. It does not qualify serving or numerical results.

## Privileged lane

`pytest.ini:8` documents the separate `own_cgroup` lane. `tests/cgroup_readings.py:37-50` checks cgroup v2 membership. It skips a reading when another worker in the same xdist session shares the cgroup. The other worker's allocations would affect the reading.

**Unavailable on this CPU arm.** The TL3b Flux box set `NoNewPrivs: 1`. `sudo -n systemd-run --scope --quiet -- true` exited 1. `sudo` reported that the flag prevented elevation. The GB10 device fixture also requires a visible GPU (`tests/test_reclaim_readings_gb10.py:90-95`). `CUDA_VISIBLE_DEVICES` was empty.

Plain pytest collected three `own_cgroup` cases from `tests/test_reclaim_readings_gb10.py` (exit 0; `xdist-audit-own-cgroup.log`). It did not run the cases. This probe does not verify current CI lane execution.

## Release failure owners

The owner issue records are the references for the existing release failures: [#2749](https://github.com/RobTand/prismaquant/issues/2749), [#2750](https://github.com/RobTand/prismaquant/issues/2750), [#2751](https://github.com/RobTand/prismaquant/issues/2751), and [#2753](https://github.com/RobTand/prismaquant/issues/2753). The [prepare-I/O audit](umbrella_acceptance_1295.md#digest-consolidation-1301) records the #2751 hold.

The Flux archive search timed out (exit 124; `xdist-audit-release-evidence.log`). It did not return original failure logs. These probes did not rerun the release failures. The issue history records the API-name repair in [#2705](https://github.com/RobTand/prismaquant/issues/2705) as shipped.
