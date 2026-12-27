# PQ #2900 pooled stack costs

This record describes the pricing study at `2e62978d1` and its follow-up.
The campaign pricing tables and journals have since been retired.
`prismaquant/calibration_census.py` retains the sampling routine `draw_stack_sample`.

## Evidence and accounting

The study identified two risks in the original table builder. A single stack
could lack the peer measurements needed to predict a held-out price. A second
fully measured rung could also make the reference ambiguous.

| Check | Expected result |
| --- | --- |
| Distributed evidence | Pool authenticated anchors before fitting. The result must match a single campaign, independent of journal order. |
| Held-out prediction | Exclude the target stack from its slope fit. Without a peer, price only the reference. |
| Refresh | Keep the original reference when a second rung becomes complete. Replace the prediction at the same packed key. |
| Provenance | Remove interpolation and transfer-law metadata from completed measurements. Never assign a sampling error to a model prediction. |
| Full-stack cost | Use the full shape and parameter count for packed bytes and MSE. Do not charge individual members again. |

The journal tests used a sample plan and synthetic member wire records.
They checked integrity and cost construction. Production wire validation
and joint intake required an authenticated campaign artifact.

## Explicit reference follow-up

Criteria 1–3 have CPU coverage for pooled pricing and refresh. The stack plan can bind `reference_q256` in the journal identity.
The refit keeps completed targets in peer fits. Older records still require exactly one census rung.
Criterion 4 has CPU accounting and journal coverage. Live cross-row refresh and authenticated joint intake remain open.
Criterion 5 has CPU cases for resume, old records, and byte equality. Flux `f3dNJt2YQw1` at `e8d02713a`: 90 passed; the eight byte cases (dense, solo, peers, five LFM subsets) have the same digests on main and on this head (Flux `f3dCiUPoqEX`); the order mutant, the absent-as-present mutant and main's source each fail the cases built against them.
The inventory found the defect in 0 of 28 readable tables. Four tables were dense. One named table was absent.
The 14 checkpoints without `cost.pkl` list zero packed units. The live campaign has no two-tier plan generator.
At the time of the study, only the tests set `reference_q256`. Without this field, the builder refused two complete census rungs.
