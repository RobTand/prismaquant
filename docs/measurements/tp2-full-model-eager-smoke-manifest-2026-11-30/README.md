# Full-model eager TP2 and scoped smoke (#2982)

## Search for owner evidence

The first search ran on `dl380g10` in the Flux CPU test box at 03:15:01 UTC on 2026-12-01.
The shared store did not contain entries named `projects` or `evidence`.
The search read 153 files in `models` and reported no matches there.
It also read metadata in `pq-receipts`, `prismaquant-measurements`,
`prismaquant-runs`, `prismaquant-validation`, `tessera-measurements`,
`tessera-runs`, `tessera-suite-receipts`, `test-evidence` and related stores.
It found no issue or work-package identity in the names or text it checked.
The scope matches included a resource estimate, a research plan and test selection records.
They did not verify the named run.
The depth and byte limits left some metadata unread.

Find the first search log in the TL3b wait results for #2982 at the UTC time above.
The artifact is `$TL3B_OUT/2982-owner-evidence-20261201T031501Z.log`.
Its SHA-256 is `7f48de6f9bc9f427d8cbebfd09b30aa633dee4d306444aae4ea493d926231dc4`.
Flux did not expose a job ID in the box.

The follow-up search ran in the Flux CPU test box at 03:30:31 UTC on 2026-12-01.
It checked shared metadata for issue numbers, work-package terms and TP2 scope.
It reported no issue-number matches in the data it checked.
The displayed W2 matches refer to a routed intermediate, not the candidate.
The search reached its time limit in `tessera-measurements`, `tessera-runs`,
`test-evidence`, `astra-pq-2010-evidence-20261002`, `pq-refactor-20261014-source-capsules`,
`prismaquant-architecture-audit`, `prismaquant-refactor-evidence` and `tessera-suite-envs`.
The available results do not verify a compatible owner receipt.
The availability of compatible evidence remains unknown.

Find the follow-up log in the TL3b wait results for #2982 at the follow-up time above.
The artifact is `$TL3B_OUT/2982-owner-metadata-20261201T033031Z.jsonl`.
Its SHA-256 is `a457fec319801a688b97f48a15a070cdab7c252db6164c3a6893b0248deef3e0`.

## Record status

Issue #2982 names W1 and W2. Their identities are unverified.
The issue reports that the supplied environment cannot run vLLM on two GPUs for TP2.
This record does not verify that report.
The manifest leaves the full-model run and both scoped smoke results open.
It contains no raw TP2 logs and makes no serving or numerical qualification claim.

## CPU replay

Run this command from the checkout root in the Flux CPU test box:

```sh
python -m pytest -q tests/test_tp2_full_model_eager_smoke_manifest_2982.py::test_tp2_full_model_eager_smoke_manifest
```

The test checks schema `prismaquant.tp2_full_model_eager_smoke_manifest.v1`.
An `unmeasured` entry gives the reason for a gap.
A recorded item gives a `source` and a `sha256` digest.
For a repository source, use a path relative to the checkout.
For an external source, give the `store` and use a path relative to that store.
Set `unverified` to `true` for external sources.
The test compares the digest with the file bytes for repository sources.
For the raw logs in this record, the test checks only the gap reasons.
It checks smoke status against `prismaquant/lane_eligibility.py`.
CPU replay does not run vLLM or qualify serving or numerical results.
