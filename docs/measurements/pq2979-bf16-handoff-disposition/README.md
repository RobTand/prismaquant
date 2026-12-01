# #2979: BF16 handoff disposition

[The matrix](disposition.json) counts four cell IDs, not rungs or profile runs.
The contract refuses all four at the requested TP2 scope. The [#3677 amendment](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L343-L351)
narrows BF16 to TP1 on [IMG-N](../../ARCHITECTURE.md#L2507-L2514). The [v69 pin](../../../prismaquant/tessera_runtime/README.md#L42-L54)
keeps that limit. The [admission test](../../../tests/test_pq2471_t8_scope_admission.py#L68-L81)
expects `no world_size_receipt` at BF16 TP2. The [historical four-layer stub receipt](../pq1317-fused-proof/route_gaps.json#L10)
does not attest full-model BF16 at TP2.

**Execution-environment limit.** The issue reports one GB10 and no vLLM TP2 gang.
Do not infer an artifact or runtime refusal from this limit. No vLLM serve ran for this handoff.
The Flux CPU box read files only. No single-GPU substitute ran.

## Owner checks

The search used the read-only shared measurement and MoE run stores in the Flux CPU box.
It found no #2515 or #2459 attempt-4 owner marker in the metadata it checked across
36,116 measurement files and 363 MoE run files. It did not inspect fleet internals
or verify outside issue comments. W1 does not authorize execution.

- **#2515 export (unverified).** The [bindings](../pq1317-fused-proof/bindings.json#L3-L29)
  separate the source checkpoint, X-picks export and A8S composition receipt.
  The [#2281 experiment](../../results/pq2281-confirming-arm.md#L24) uses the all-priced T8 export.
  The CPU check read these files in shared archive `t8-v1-allocation-20261005T022641Z`, record `release-all-priced-T8-BF16`:

  | File | Raw SHA-256 |
  | --- | --- |
  | `complete-artifact-receipt.json` | `b45ee6561623ebf33df1ea3174fbdefbe1b2e29d0d7cc8c962d576e2ae501ed0` |
  | `exported-progress/tessera_serving_manifest.json` | `6481baace89d19860765b6d7a2dafc18d133996ea7dbb0fb496581b49a76511f` |
  | `exported-progress/config.json` | `b1d8666e6002ffd296c7b6ccba2b583248edf08e6064d394dc1759e7f5f1c629` |
  | `exported-progress/model.safetensors.index.json` | `9ec31811694b650ee0ab91bb0b69510223127f4067a2fcdc0451c49d8a885987` |

  The receipt's config and index digests match the files above.
  The check could not read a manifest under `exported/`.
  No checked source binds the inspected manifest to the #2515 producer handoff.
  The selected export path and digests remain unverified.
- **#2459 attempt-4 gang (unverified).** The [authorization](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L12-L72)
  identifies the historical A8S TP2/RoCE run, the engine file and rank traces.
  The [coordinator section](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L287-L304) records a historical scope grant.
  The A8S config and index match the authorization hashes. The `engine-tr3.json` digest also matches.
  The A8S composition receipt has raw SHA-256
  `80e5d072c1d74ce458d08563deb80cc64965c520a67f2c48e9ada33d928d682f`.
  In the shared R1 run archive, the check read `preflight.json`, rank traces and five scripts under `cmd/`.
  These include `cmd/deadline-tr3.sh` (SHA-256 `2402d5f44c741e7b4119d2fcd854491d2d8c9421b17e3bac0ea02c1ca7122b6b`)
  and `cmd/deadline-latency.sh` (SHA-256 `9b255dd496f0c6b1b33b61a08f4b15957b6a178feab78681277f7a3948bd40b9`).
  No checked source binds these files to the attempt-4 entrypoint or full configuration.
  The historical A8S artifact and [serving identity](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L74-L85) do not identify the selected BF16 input.

The [reported Tessera #1095 producer identity](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L101-L108)
remains a separate, unverified prerequisite here. The issue names #2945 for TP2 evidence,
#2944 for the harness and #2917 for immutable serving code. No verified result from those owners binds this handoff.

## Conditional serve

Live qualification requires an admitted TP2 vLLM gang that runs the profiles in the matrix.
Verify the selected BF16 path, manifest and digests against the #2515 producer evidence.
Recover the exact entrypoint and configuration from the #2459 attempt-4 owner record.
Substitute only that BF16 export. Use the same entrypoint and configuration.
The issue gives no command. Use the immutable stock vLLM image in the matrix with the Tessera plugin. Do not patch vLLM core.

Use [PrismaBuild through Flux](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L233-L250) at priority 0.
Limit each GPU action to 30 minutes or less. Run a D38 CPU dry run before the GPU action for each new or changed GPU entrypoint.
Keep [`cell_evidence_admits`](../../../prismaquant/lane_eligibility.py#L1393) and
[`tessera_tp_world_attested`](../../../prismaquant/tessera_menu.py#L489) for admission.
Use [the existing route gate](../../../prismaquant/tessera_route_trace_gate.py) for exact-module verdicts.
Use the scoped route census for cell dispatch. Require observed dispatch of the intended BF16 dense or routed targets on every rank.
Check the rungs and profile shapes in the matrix.
This record test permits no qualified cell. A later qualification must verify the raw rank traces for each cell and profile.
An export, CPU preflight, CPU skip, BF16 passthrough, synthetic trace or empty trace cannot qualify a row.

Record `runtime.tessera_commit` and `runtime.serving_source_sha256` for each target cell.
Compute the digest with `tessera.serving.source_identity.serving_source_sha256` under `tessera.package_source.v1`.
Do not use the provisioner checksum. Require the same digest on every trace rank.
Retain raw traces, logs, action keys and verified CAS receipts with the matrix. Record failures and exclusions.

## Numerical evidence

Batch requires `tr3_batch` and `speed_batch`. Decode requires fresh eager `speed_decode`.
The historical graph traces give geometry only. Retain the selected BF16 export's full-vocabulary TR3 KL. Record the scored population.
The [historical eager TR3 result](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L35-L42)
reports KL `0.027885896312391557` over 25 windows and 51,175 positions. It supplies neither a BF16 result nor a new threshold.
Route-only evidence does not attest arithmetic. No TR3 or fresh eager speed result binds the selected BF16 export.

The [prior CPU suite](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L265-L270) reports 20 passes.
The [CPU delivery check](../../results/pq2471_serve_evidence_authorization_2026-10-09.md#L310-L328) reports `qualified_cells=0`.
Neither action supplies serving or numerical qualification.

TrustLadder owns publication and workflow transitions. This record adds no parent blocker.
