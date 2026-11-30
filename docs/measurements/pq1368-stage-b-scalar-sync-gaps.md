# Stage B scalar sync gaps (#1368)

**Recommendation: retain provisional P2.** The evidence does not place the current row cost below or above the issue's 1–2% bar. Do not treat this recommendation as confirmation of P2.

## Retained inputs

The CPU check box exposed the `ws-ra-1291` Tessera measurement workspace. Each completed profile has a timing receipt, key averages, and a compressed trace under `pass-profile/`, with stem `layer-007-w5-render`.

| Arm | Identity check |
| --- | --- |
| `prof-1` | `plan.json` and `records/layer-007.json` matched the hashes in [the #1366 design note](../design/checkpoint_streaming_1366.md). The note binds the sparky PB action `f3f4489d2106b73f876fb3212ab0ef9ef03cbd3afa64a7678178c3a7cc3c2701` to snapshot `b016190cddf415f216738cdd98003b13d0fcf7ce`. The compressed trace SHA-256 is `53e4129d47c27cad120b23e30695041ad5eacb344bc76ddc9df5ab72ad67e6fa`. |
| `prof-2` | The workspace has no pass-profile for this arm. [Architecture](../ARCHITECTURE.md#L6948) records a refusal 60 MB over the cgroup limit. The old guard counted reported render-cache frees toward the cgroup shortfall. It stopped with memfd read-ahead still held. A CUDA free did not lower the cgroup charge on GB10. This arm cannot supply a comparison trace. |
| `prof-3` | `layer-quanta/layer-007/status.json` says `complete`. The timing receipt gives commit `679ef516032289b49e27ca16ef8a545f33fcfdb4` and record identity `b896d46c602b5a0d5680b6731f8f9a94914bf03cba07da77a4097c5462a3a1eb`. The compressed trace SHA-256 is `1f3c27cd13b9a584ea2122b1354e44349d088a632a6478bc578630815f769668`. |

Both timing receipts name the corresponding trace file, render window 5, active probe index 2, and 59 window units. The receipt host is `183f894541d1` for `prof-1` and `29209164890d` for `prof-3`. The status and layer record agree on their identity hash within each arm. Both layer records list 15 windows. The `prof-1` layer-7 reference uses no chain layers, checkpoint 8, and 2,048 incoming rows. The `prof-3` receipt shows spill and the same replay settings: `capture_batch=4`, `accumulation=operator_gemm`, and `chunk_rows=65536`. Both layer records list checkpoint 8. These checks establish a candidate window match. They do not establish a full row match or physical host equivalence. The `prof-3` layer-7 counters include 1,062 render-cache hits and 354 misses. These counters verify that the row used the render cache. They do not identify the cache outcome of each probe.

SHA-256 checks for the retained row counters and window-5 receipts:

| Artifact within arm | `prof-1` | `prof-3` |
| --- | --- | --- |
| `layer-quanta/layer-007/counters.json` | `1d7ec3b3dc70ef6a11360569366a3025131fa4f011dda7c57ba2fb5f86fd4811` | `495e472c96514cbe6a2aafb005a3aba00b23e8b93ae0e29efea9b687418c6fae` |
| `pass-profile/layer-007-w5-render.timing.json` | `9940e09b095c38047a3bf8039560822f71603cfcf9a4790fa47a70814345ae71` | `128e15b565fd73303558988e1d3db977a34611e29b28001c28d84aa8d090a3d9` |

## Synthetic test evidence

- `tests/test_stage_b_scalar_sync_gaps.py::test_shared_gap` checks that two returns share one counted gap. It checks that the export stall does not change the totals.
- `tests/test_stage_b_scalar_sync_gaps.py::test_overlap` checks item and copy attribution when GPU activity overlaps.
- `tests/test_stage_b_scalar_sync_gaps.py::test_cli_uses_configured_paths` checks two configured trace and output paths.

## Cost and limits

The `prof-1` key-averages file has SHA-256 `64000cf9f492fc4f90067ac879595183005cacebcf1e6bc537825e776d85c503`. Both retained key-averages files report 826 `aten::item` calls. In `prof-3`, `pass-profile/layer-007-w5-render.key_averages.txt` (SHA-256 `85ae1fb28c00d4f9090a37d0f225c7eff05f1a9307467bcf2806927eba710e9b`) reports 851 `cudaStreamSynchronize` calls and 736.454 ms self CPU. The issue quotes 736.515 ms. Use the retained value. A call count does not give a duration. A host wait can overlap kernels or transfers on other streams. It does not measure GPU idle time.

| Profile | Export (s) | Render unit (ms) | Sync self CPU (ms) | Host waits, item / copy (ms) | GPU gaps, item / copy (ms) | Distinct gaps | Row share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| prof-1 | 12.833 | 4,013.676 | 511.629 | 503.791 / 7.827 | 879.076 / 41.027 | 1,179 | Not estimated |
| prof-3 | 11.725 | 3,346.510 | 736.454 | 736.415 / 0 | 214.390 / 0 | 825 | Not estimated |

The adapter found 826 item-attributed sync calls in each trace. It found 354 copy-attributed calls in `prof-1` and none in `prof-3`. Neither trace had a gap with both attributions. These results cover only the active render unit. The verified post-cache window-5 result is 214.390 ms of item-associated GPU gaps. It measures one probe of the cache-active row, not the row cost or the causal benefit of caching.

The issue gives a pre-cache upper bound of 879.8 ms or 5.5%. Those rounded figures imply a denominator of about 16 s. This inspection did not verify that row time. Do not combine the measured window gaps with that denominator to estimate the current row share.

The named `experiments/chrome_trace_summary.py` reader is absent from the leaf checkout. The CPU box exposed a copy with SHA-256 `4fa25632bbf810c54910d60ef41ac0d79f80c7707cd3bf5077edec5a6c19cb3e`. The adapter used that reader on both traces after the identity checks. The reader decodes the trace in chunks. The adapter keeps only GPU activity, render annotations, and candidate host spans. The memory for these spans grows with their count. The adapter does not load the full trace. Run it once for each verified trace:

```sh
python tests/test_stage_b_scalar_sync_gaps.py "$READER" "$TRACE" "$TRACE_SHA256" "$TL3B_OUT/$ARM-sync-gaps.json"
```

Use the render annotation's host thread. Merge overlapping GPU kernels, copies, and sets across streams. Count only internal gaps that contain a sync return. Count each pair of gap boundaries once. Keep a shared item and copy gap in its own bucket. A sync inside an item takes the item label even if a nested copy also contains it. `test_shared_gap` checks that two sync returns produce exactly one gap. It checks the gap boundaries at 10 and 30 µs and the 20 µs shared total. It also checks that removing the export tail leaves all totals unchanged. `test_gap_return_boundaries` checks sync returns at both gap boundaries. `test_cli_uses_configured_paths` runs the adapter with two trace and output paths. It uses a synthetic reader. `test_overlap` checks item precedence inside a nested copy. It checks separate idle totals of 20 µs for item and 5 µs for copy. The last check passed all five tests under their earlier file name. The code ignores syncs outside the render annotation. The profiler exports after it closes the annotation, so the export delay does not enter this metric. The measured gap shows an association with a sync return. It does not prove that removing the sync would recover the entire gap.

The retained `layer-quanta/layer-007/counters.json` files report `wall_s` of 895.191 and 781.123 for `prof-1` and `prof-3`. These are the recorded profile-run row counters, not verified unprofiled denominators. Use the full unprofiled Stage B layer-7 row wall time as the denominator. Do not use the window-5 render-pass time or any export time. A row estimate needs coverage or measured weights for all 15 retained windows and their probes. Do not multiply the active probe's result by 15.

The retained traces do not establish a row cost. The missing measurement is paired, export-free Stage B layer-7 data on the same host and checkpoint-8 input: GPU activity and render-thread sync returns across the retained windows and probes, plus each full unprofiled row wall time. Use the original no-chain spill regime with 2,048 incoming rows, four probes, and 15 retained windows. Keep the replay settings fixed. Confirm the cache state before and after. Report the deduplicated post-cache scalar-associated idle share and its range against the 1–2% bar. Do not pick a new threshold.

Aligned Netdata power was unavailable. The workspace search found no Netdata, power, or pqtel files. The render pass receipt spans are `1790391788.435–1790391820.953` Unix seconds for `prof-1` and `1790407301.174–1790407331.180` for `prof-3`. Use the receipt host and align the series to the measured intervals, not to the export delay. No new GPU or serving run was part of this inspection.

The supplied open-issue titles show no apparent duplicate. The broad performance title of #2818 does not establish duplication. TrustLadder owns filing, issue transitions, and publication.
