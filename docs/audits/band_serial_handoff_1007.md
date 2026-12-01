# Band-serial handoff: PB gap report (#1007)

Main no longer supports this handoff through PrismaBuild (PB).
The [retirement record](../ARCHITECTURE.md#L188-L203) lists the PB client and test runtime removals.
The [mechanism guard](../../tests/test_prismabuild_ban.py#L97) and the [import guard](../../tests/test_prismabuild_ban.py#L206) check live source.
These gaps apply to this repository, not to an external PB installation.

## PB gap: L output declaration

L does not declare the handoff to PB as a generic produced output.
The [dispatcher](../../tools/dispatch_joint_quanta.py#L2) submits native Flux jobs.
The [producer](../../prismaquant/stage_a_produced_output.py#L182-L196) binds a native output declaration.
It does not publish the groups to PB.
The [emitter](../../prismaquant/joint_quantum_handoff.py#L24-L43) writes the record group after the plane entries.
It writes the record files directly in unbound runs.
The [native publication tests](../../tests/test_band_serial_handoff_produced.py#L153-L171) check publication and the write-only template.

## PB gap: L-1 input declaration

L-1 does not declare L's output groups to PB as inputs.
The [native pair](../../tools/band_serial_handoff_live_pair.py#L1-L6) derives a readset for staged reads.
The [old PB path](../ARCHITECTURE.md#L34804-L34812) used a static readset without the produced-batch edge.

## PB gap: Egress after L-1 commits

Main has no PB egress owner to retire the handoff after L-1 commits.
The [`consumed` lifetime](../../prismaquant/joint_quantum_handoff.py#L40-L44) does not start a cleanup service.
The [disposal test](../../tests/test_band_serial_handoff_disposal_real_pb.py#L45-L63) covers a failed producer's uncommitted files.
It uses [native publication](../../tests/test_band_serial_handoff_disposal_real_pb.py#L1-L5), not PB egress after consumer success.

## PB gap: Executed stage-read proof

Main cannot run the pair through PB to prove that L-1 read the handoff from stage.
The [live pair tool](../../tools/band_serial_handoff_live_pair.py#L350-L409) checks native reads from stage or RAM.
The [staged record test](../../tests/test_handoff_record_staged_1007.py#L55-L64) blocks pool opens.
Neither executes a PB action.

## Historical PB runs (not verified here)

The [historical record](../ARCHITECTURE.md#L34830-L34846) lists PB producer `0e748c47c927` and consumer `074394f797b8`.
It reports a two-row qualification run with `--residency stage`.
The record reports 11 tier entries and no pool bytes.
It also notes incomplete byte counts.
On sparklina, a later PB run used a fresh output root.
That consumer (`f0afbfae4ec0`) counted all 17,332 bytes from RAM and zero from stage.
Neither run verifies PB egress after L-1 commits on main.

Issue #1007 cites WS-BR's #996 report for the earlier diagnosis.
That source remains unverified here.
The issue reports direct pool writes for `owner-states.pkl` and `handoff.json`.
It reports an unused producer stage window.
It attributes the action order to publication order.
It estimates about 1.25 TB of retained generations at R12, plus orphans from failed attempts.
That estimate is not a limit.
