# PQ #2932: Stage B replay-mode disposition

**Keep the #1280 prerequisite open.** This evidence does not select spill or sync-free windowed replay.
Keep this item at P2. It applies to the next Stage B launch, not the finished GLM Stage B.

## #1269 delivery

The checkout records profiler delivery on `claude/stageb-pass-profile-1269` ([Architecture](../ARCHITECTURE.md#L8345-L8361), [branch record](../ARCHITECTURE.md#L11409-L11414)).
The checkout search used #1269, that branch, and the `<quantum>-p<probe>-capture.*` and `<quantum>-p<probe>-windowed.*` output names.
The [runtime flags](../design/runtime_flags.md#L256) describe profiler settings, not a measured run configuration.
[#2881](pq2881-stage-b-allocation-snapshot.md) and [#2883](pq2883-stage-b-capture-memory.md) measure capture memory.
[#1368](pq1368-stage-b-scalar-sync-gaps.md) measures sync gaps. None of these records selects a replay mode.
#2932 reports that its original inspection at `6d8288adc94b3c4b624c143ed372fb6513f32784` found no result that made #1280 moot.
That unverified report describes the original inspection only.

The [profiler](../../prismaquant/stage_b_pass_profile.py#L1-L40) is off by default.
When enabled, [`profiled_spill_capture`](../../prismaquant/joint_cost_quantum.py#L3335-L3388) can run a bounded windowed shadow with a throwaway lease before it times spill capture.
A profiled row is a measurement, not a campaign row. These probes do not establish that sync-free windowed replay beats spill.
The [retained replay](../../prismaquant/joint_statistics_replay.py#L759-L785) still supports both paths.

The Flux CPU maker job checked the #1269 delivery copy at `tessera-measurements/ws-prof-1269` on its read-only shared mount.
It found `stage-b-spec.v9-pass-profile-1269.json` and the layer 007 profiles.
The spec sets `PRISMAQUANT_STAGE_B_PASS_PROFILE_SPEC=capture=1+2:stack,windowed=1,shadow_batches=48,wait=8,warmup=1,active=2,shadow_wait=16,shadow_warmup=2,shadow_active=8`.
It sets `PRISMAQUANT_STAGE_B_SPILL_MAX_BYTES` to 196494753792 bytes.
The `prof/records/layer-007.json` row names `spill` for a 512-window campaign scope.
The layer’s `results.json` names GLM-5.3-Flash-BF16.

| File under `prof/pass-profile/` | Units | Pass wall (s) | Mean unprofiled unit wall (s) |
| --- | ---: | ---: | ---: |
| `layer-007-p1-capture.timing.json` | 128 | 87.287 | 0.5460 |
| `layer-007-p1-windowed.timing.json` | 48 | 32.505 | 0.2834 |
| `layer-007-p2-capture.timing.json` | 128 | 148.582 | 0.5440 |

The shadow ran probe 1 for window 0. It stopped at its configured bound with `ShadowPassDone`.
The lower shadow unit mean does not compare complete windowed and spill replay runs.
The search found no accepted mode comparison in this delivery copy or in the linked material it checked.
The job searched for issue and branch references in `tl3-evidence`, `trustladder-gates`, and the `prismaquant-{experiments,measurements,refactor-evidence,runs}` stores.
The profile records do not establish a configuration match or a mode choice for the next Stage B launch.

## #1280 Phase 3 evidence

- Control: `cd7c4377a9d`
- Streamed: `232ed70639e`

#1280 supplies these run IDs and roles for band 008, layers 007 and 006.
The supplied issue evidence places `ws-handoff/phase3/analysis/ab-table.txt` under `home/rob/tmp` from the root.
The issue does not name the host or environment.
The Flux CPU maker job did not verify that original table.

The shared owner copy is `tessera-measurements/ws-handoff-1251/ab-l007`.
The job found neither run ID in the owner files it searched.
It found no readable `bands/band-008.json` under `tessera-measurements/glm-campaign-takeover-20260913/r13-stageb-20260923` to confirm the band.
The rows below use the arm labels from `{control,streamed}/layer-quanta/layer-{007,006}/counters.json` in the owner copy.
The sampler gives a power median and a sample count for each layer.
The UTC intervals below use the first and last I/O span timestamps and the individual handoff spans on 2026-09-25. They are not raw sampler timestamps.

| Arm | Layer | Wall (s) | GPU power p50 (W) | Samples | I/O span extent (UTC) | Handoff load (UTC) | Handoff out (UTC) |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Control | 007 | 1202.235 | 17.89 | 1202 | 18:54:52.095–19:14:53.815 | — | 19:12:57.104–19:14:53.048 |
| Streamed | 007 | 1465.270 | 16.07 | 1465 | 19:16:42.354–19:41:06.609 | — | 19:40:49.938–19:41:05.841 |
| Control | 006 | 1418.299 | 21.51 | 1418 | 19:45:37.785–20:09:15.468 | 19:47:52.271–19:49:51.670 | 20:07:17.252–20:09:14.666 |
| Streamed | 006 | 1369.244 | 22.92 | 1369 | 20:11:39.159–20:34:27.587 | 20:11:51.448–20:11:51.700 | 20:34:11.305–20:34:26.806 |

Layer 006 handoff load took 119.399 s in the control and 0.252 s in the streamed run.
Layer 007 took longer overall in the streamed run despite its shorter handoff out.
The owner copy contains layer counters, not the original A/B table rows.
The file name search found no matching sampler trace or Netdata export in the handoff copy.

## Handoff decision

Keep the prerequisite unresolved until the #1269 delivery lane supplies an applicable result.
Use the #1280 evidence owner for the missing Phase 3 rows and windows.
Do not authorize the W2 mitigation now.
If an accepted result selects spill for the next launch, authorize only the scoped pass-aware deferral in #1280’s W2.
If it selects windowed replay without spill, close the spill-mitigation option for that launch.
The [windowed incoming path](../../prismaquant/joint_cost_quantum.py#L2350-L2400) loads the whole handoff plane. The spill path streams each probe’s rows in its final pass.
Do not assume that the spill consumer win carries over to the windowed path.
