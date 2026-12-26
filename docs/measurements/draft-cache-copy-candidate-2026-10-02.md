# Draft cache copy: bounded CPU candidate

Refs #1514. The issue reports a defect in vLLM commit
`fd4a1512628ad17944095263c1fe89598710a3ce` (image `sha256:f8dbe1a0…`).
After `dataclasses.replace()`, `CacheConfig._apply_block_size_default` can mark an automatic block size as operator-specified.
MTP draft construction can then pass the resolved size to backend selection.
The reported sparse-MLA kernel supports sizes 64 and 256, not 16.
The issue cites `mtp-launcher/src/evidence/u4-A16-2c-20260927T1220Z-2c/census.log`.
This checkout does not contain the upstream source or that log.

Issue #1514 reports that launcher revision `8bcc6c1` drops redundant draft `speculative_config.kv_cache_dtype`.
This checkout does not contain `mtp-launcher/src/mtp-census-launch.sh`.
This record does not verify the revision.
If the draft requires an explicit dtype, Issue #1514 documents `--block-size 64`.

The serving image and general `CacheConfig` code remain unchanged.
The serving-image patch remains a candidate. The recorded owner decision must precede any image patch.
Issue #1514 does not authorize a PrismaQuant source fix or a serving-image patch.

The candidate accepts only the original `eagle/utils.py` from the stopped container of
`localhost/prismaquant/spark-vllm-nccl230@sha256:c2e75e03cfc52c15489b40fe58e65acb7347f6fa3ddf2e81afda86760698147b`.
The original file has SHA-256 `65d882b8fb476eb0dd6161247346cd7b0392b22832abf36fbb11e795979f9e28`.
The candidate validates the dtype with `replace` and restores `user_specified_block_size` before nested `VllmConfig` validation.
It does not change backend support tables.
The CPU tests model the pinned Pydantic validator and check automatic and explicit sizes 16, 64 and 256.
RED uses the original `replace(cache_config, cache_dtype=...)` with the same assertions.
These tests do not import or serve the vLLM runtime.

| PB action | Result |
| --- | --- |
| `7e265cd554b223475f46fd8e4f4e34af80fe4448e4c795b3b4b7c32149ddf582` | RED: four expected flag failures, four passes, zero skips, exit 1. |
| `6ccc882e46195ed6d35046d8bfde1bba6169c00e2740d16a8d86bfbd203d3658` | GREEN: eight passes, zero skips, two touched modules compiled, exit 0. |
| `fa5951f82b77fd9a6e6511ab35acffe6babfb511a0a334c64f737c985aa62f64` | Candidate applied to the exact original image file and compiled; exit 0. |

CPU regression environment on dl380g10: Python 3.14.4, Pydantic 2.13.5, pytest 9.1.1.
PB preserved CPU affinity. Regression limits: one CPU, 4 GiB, one native thread, priority -10, 180 seconds.
Original-image application limits: one CPU, 1 GiB, 60 seconds.

| Evidence | SHA-256 or receipt |
| --- | --- |
| GREEN CAS (4191 bytes) | `80aa6ee8b97397763f807a1e7798339b0d4be444fab2149719e37936b037c97e` |
| GREEN receipt | `1865462af186aed322b4a7147f618cf4e8cd7dcdf7f7c038e1cefcfcbcdd17fe` |
| Application CAS (434 bytes) | `116a226383b35dc7beebd5d9a34ac26cea12b4554ea1ec769d9affa35bf6e62b` |
| Application receipt | `2e7711061bb7553979a5baf6cd1c43ce239bde3cdd4fa6b4e4df8a1b19212e5f` |
| Transformed file | `7bd432ae331d66cc95ca1ef3687e6b526d99aebb6a0a2dc4f8f9763a70a04e65` |
| CPU driver `draft_cpu_driver.py` | `be9ce602809b1ca8f004c2f6b650df73d7e183e022a1277b884bddee8fddda1c` |
| Patch file | `95bc14ee78d2471d3d478af55b1e13839d142ed1dcf86ace236d7399c8628462` |
| Test file at measurement | `da0d1d6a4b666fd39725bd4bcd34a7e78690fbcb6b09c66350cc698737fb56eb` |

The shared evidence bundle `pq-serving-instrumentation-20261002` holds commands, source digests, runtime inventories, JUnit, application output and compiled files.

Actions `f340d9ff...` and `2cef8f36...` failed before collection because the interpreter lacked Pydantic.
Neither failure shows the defect. PB refused a source-application submission because an external `.py` input was outside the code closure.
The successful action included the driver and original file in its validation snapshot. The evidence retains those files outside the repository.

No action built a derived image or changed a runtime, pin, default or gate.
The actions did not measure MTP or EAGLE load, GPU backend selection, acceptance, performance or energy.
CPU results do not qualify serving, artifacts or numerical behavior. Use Flux for any GPU or served validation.
Keep Issue #1514 open for image qualification or an upstream fix, and let the PR owner or readiness lead resolve the references in PR #2657.

## Reviewed CPU environment

Clean-source action `a7d53544a8bd63bed6a2b9ead46c3e01dba4730056e8e77e2240e5fb77dbdc8e`:
15 passed (eight candidate cases and seven duplication/digest-ratchet checks), zero skipped, exit 0.
The coordinator used the PB and producer virtual environment on dl380g10.
Preflight verified PB `95a59051d48cda82eea7927f31870c6c862d7174`, producer `b40c93cb73745097e57a1ba4cf5b9eee166c759a` and RECORD/import ownership.
Limits: two CPUs, 4 GiB, one native thread, priority -10, 180 seconds.
CAS result (5217 bytes): `0c88527fc118e1044415f59748f0c4e623aa4d79eb4f47419f3aa0684b5a9b40`.
Receipt: `e4948263c1ecaf20e20d0210b301a6bff4826c6a062e4486606984353a14c5d8`.
Snapshot parent: delivery commit `baf436b0598aedf6dba6206373cf33d94a2a14d2`.
The executable candidate/test bytes matched the earlier field-shape checks.
Action `a87edfb4...` had 14 passes and one digest-site ratchet failure due to temporary drivers under `tools/`.
The clean action verified the source without those drivers. The evidence retains the drivers.
The ratchet and its baseline did not change.
