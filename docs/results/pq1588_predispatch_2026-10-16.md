# #1588 pre-dispatch packet — 2026-10-16

This is an API-only pin refresh of the [October 9 packet](pq1588_predispatch_2026-10-09.md). Requested rows, unpriced flags and inferred GPU-hour estimates retain that evidence. The packaged v60 contract, export bytes and grammar bytes are unchanged. This refresh authorizes no dispatch and creates no namespace.

This refresh records the API pin for the 14 requested rungs of
RobTand/prismaquant#1588. It mints no cost row and starts no GPU work.
Its machine-readable twin is `pq1588_predispatch_2026-10-16.json`. The test
`tests/test_pq1588_predispatch_packet.py` re-derives each claim through the
repo APIs. This packet serves RobTand/prismaquant#2558.

## Source and pins

- PrismaQuant source: `968b6aacda0b03704293b59169939ce950ec5b80` (reference only).
- Short id `968b6aac` derives from the full source SHA above.
- Tessera pin: commit `aaa417003f0ee690e8ace138acd18df7f9531369`, contract `ee065629b081d913a0351e43160c5c6e1bd38fa628cafd51e756e9caf3bb334e`.
- Export and grammar fingerprints still match the frozen `reader-pin-fca4c6ce0` state. That fingerprint names these two files; installed Git provenance is separately qualified at `aaa417003f0ee690e8ace138acd18df7f9531369`.

## Requested rows and current state

The 11 unique producer-legal rates and cell states still match the unchanged
v60 contract. Unpriced flags below retain the October 9 packet state. This
refresh does not reconcile current campaign outputs.

| Family | Rate | Class | Producer legal | Priced | Cell for class |
|---|---|---|---|---|---|
| TESSERA_BF16_K1 | 960 | routed | yes | no | no (dense only) |
| TESSERA_BF16_K1 | 1088 | routed | yes | no | no (dense only) |
| TESSERA_BF16_K1 | 1152 | routed | yes | no | no (dense only) |
| TESSERA_BF16_K1 | 1152 | dense | yes | no | yes (dense) |
| TESSERA_BF16_K1 | 1408 | dense | yes | no | yes (dense) |
| TESSERA_BF16_K1 | 1792 | dense | yes | no | yes (dense) |
| TESSERA_E4M3_K1 | 768 | routed | yes | no | no (dense only) |
| TESSERA_E4M3_K1 | 1152 | routed | yes | no | yes (dense, routed_moe) |
| TESSERA_E4M3_K1 | 1152 | dense | yes | no | yes (dense, routed_moe) |
| TESSERA_E4M3_K1 | 1536 | dense | yes | no | yes (dense) |
| TESSERA_E4M3_K1 | 2048 | dense | yes | no | yes (dense) |
| TESSERA_E2M1_K2 | 640 | routed | yes | no | no (no cell) |
| TESSERA_E2M1_K2 | 768 | routed | yes | no | no (no cell) |
| TESSERA_E2M1_K2 | 768 | dense | yes | no | no (no cell) |

Cells carry route-only evidence with smoke not recorded.
They name eager execution under resident serve flags on sm_121.
Cells belong to Tessera #689. Absent cells never block honest prices.

## Retained October 9 estimate

- Cost rows: 145–190 GPU-h for encode plus joint AURA rows.
- The 30–41 GPU-h receipt half is gone under per-shape time.
- Shape-time rows: 140 bench cells, each seconds long.
- The dispatcher re-estimates before dispatch.
- Basis: `PACT-APPLICATION-DESIGN-2026-09-28` sections 3.1 and 3.2.

## Namespace

- Proposed root: `/mnt/shared/tessera-measurements/pq-stageb-1588-v2-20261016-968b6aac/`.
- The root does not exist yet. This packet creates no directory.
- The short id in the root derives from the packet full source SHA.
- Keep the fresh-namespace decision. Never migrate the old namespace in place.
- Bind the reviewed head at dispatch, not the reference commit.

## Reconciliation

- The 102 legacy rows were not located from this box.
- The campaign lead reconciles at dispatch through the census.
- Never reuse a published path. Never rewrite a sealed request.
- Adopt seeds only through the existing content gates.

## Scope note

The 42 historical gamut rungs do not define the full legal domain.
See `docs/measurements/glm-full-domain-acquisition-2026-09-13.md:123-127`.
This packet covers the 14 requested rows only.

The October 9 packet recorded no price row for these requested rungs. That is
the state retained here; live campaign outputs were not reconciled.

## Contract v68 refresh, 2026-11-16

The packet now records the v68 API values from Flux mode A.
The source is `/mnt/shared/flux-jobs/pq-3694-packet-20261116T072543Z/A-3516cc085a009f280440e85e56556e9a0234310e/values.json`.

- Old Tessera pin: `aaa417003f0ee690e8ace138acd18df7f9531369`.
- Old contract SHA-256: `ee065629b081d913a0351e43160c5c6e1bd38fa628cafd51e756e9caf3bb334e`.
- New Tessera pin: `8bf496abdb7d598a3132f6b4b7cb7d7e96199d13`.
- New contract SHA-256: `145a6dac54a63f9bac5ed3eda5d59b5c0f09c4233b4e95ffa63f9b4009a73be4`.

Three requested rows have changed cell state:

- `TESSERA_BF16_K1 R1408 dense`: qualified structures changed from `["dense"]` to `[]`; `cell_for_requested_class` changed from `true` to `false`.
- `TESSERA_BF16_K1 R1792 dense`: qualified structures changed from `["dense"]` to `[]`; `cell_for_requested_class` changed from `true` to `false`.
- `TESSERA_E4M3_K1 R768 routed`: qualified structures changed from `["dense"]` to `["dense", "routed_moe"]`; `cell_for_requested_class` changed from `false` to `true`.

## Contract v69 refresh, 2026-11-16

The packet records the v69 API values from Flux prepare mode.
The source is `/mnt/shared/flux-jobs/pq-3720-v69-20261116T104500Z/prepare-2/packet-values.json`.
The pin is `e89757b9e39866dd253ca76215c112226724921f`.
The contract SHA-256 is `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`.
The exporter and grammar retain the `reader-pin-8bf496ab` byte state.
All 14 requested rows retain their cell state, unpriced flags, and hour estimates.
The new routed E2M1 admission covers R896, outside these requested rows.

## Contract v75 refresh, 2026-12-03

The packet records the v75 API values from Flux job `f672rrZewdR`.
The source is `/mnt/shared/flux-jobs/pq-5602-v75-pin-prep2-20261203T075419Z/packet_values.json`.
The pin is `ea05d50e11a26230fc9134a9938462d3a9005857`.
The contract SHA-256 is `649033447596afda37abbcb776527a40e80e3567b2042f59b7c294b1dda2bb67`.
The exporter, wire recipes, and grammar record the `reader-pin-ea05d50e` byte state (`export.py` `17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318`, `wire_recipes.py` `7bfca65daec216c1a283151c87474eaf0edf9258ebe6b59f4a065c6a902dc6ba`, `grammar.py` `9f7b3d5be84802ce3f5ae3288b02a0e03ea230d40fa47946b136bf1b31e95606`).
All 14 requested rows retain their cell state, unpriced flags, and hour estimates.

## ShortConv pin refresh, 2026-12-03

The producer and serving pin is `130ae7679d7f699a3898a2ec98ee16fb04a6db7f`.
The packet uses the same v75 contract and audited `reader-pin-ea05d50e` source bytes.

## Contract v78 refresh, 2026-12-04

The producer and serving pin is `304bcd597387a3c7f34f31c0901b9bb20d2ffea6` (PQ #5602 Order 7).
The contract SHA-256 is `dba627710ce99daa8b1e0f9042a2f90a748372b12206ae00cc8b41e56e9f71fa`.
The exporter, wire recipes, and grammar record the `reader-pin-304bcd59` byte state (`export.py` `17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318`, `wire_recipes.py` `a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d`, `grammar.py` `9f7b3d5be84802ce3f5ae3288b02a0e03ea230d40fa47946b136bf1b31e95606`).
All 14 requested rows retain their cell state, unpriced flags, and hour estimates.

## Contract v81 refresh, 2026-12-05

The producer and serving pin is `d983ef2dc9f42a8c42dfbe2559d4b4ee05674160` (PQ #5774).
The contract SHA-256 is `a65bd3726820ef5f9bea504202020ca18f2efb91a1f83a09ba3ede36481a5bd0`.
The exporter, wire recipes, and grammar have the same SHA-256 values as in the v78 refresh.
The packet covers the original GLM rows. Their hour estimates and unpriced flags remain the October evidence.

## Contract v81 pin update, 2026-12-05

The producer and serving pin is `47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea`.
The contract, exporter, and wire recipe digests match the preceding refresh.
The grammar SHA-256 is `a63724def606fde4cd531c6525084598ae944011add8c147a2ff086a0a324f6a`.

## Contract v83 pin update, 2026-12-06

The producer and serving pin is `4313b26ba64b188c0c4d5dd30287507788f64b48`.
The contract SHA-256 is `0b5170be878c81e9482c279d42193a3b866c883017756eec2a3d51ef98226d06`.
The grammar SHA-256 is `ba216df21824500f83cd347ec5da1c6eb112eaa67fd6bffc9c28d3121aebc0e8`.
The JSON records the current cell coverage for the 14 requested rows.
The hour estimates and unpriced flags retain their October values.

## Contract v86 pin update, 2026-12-09

The producer and serving pin is `d4cc54645c7adee5cc89dcb1de49df25101d293f`.
The contract SHA-256 is `04fa6ed23f6e547d4a34d38fbaaf08c3c5d39f96f004e89b93eea3e563c5090c`.
The grammar SHA-256 is `9bafb08dc651b8c7bef98e1f5a227b7d3995c00b86ea42f0860458bdc0c4b1d5`.
The exporter and wire recipe digests are unchanged. The 14 requested rows retain their cell coverage and October estimates.

## Contract v87 pin update, 2026-12-09

The producer and serving pin is `e9e959e00ca3f80669c2bf38c7fc62ceedeb6378`.
The contract SHA-256 is `2941fc6c4d8fc8e73840fcd11fe1eb6388292f995cc9aedaf0b5423f62e0658c`.
The grammar SHA-256 is `87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4`.
The new Qwen4 cells do not change the 14 GLM rows or their October estimates.

## Contract v88 pin update, 2026-12-11

The producer and serving pin is `23b4a4c144900089d5bf3017d411fefa1ebc7887`.
The contract SHA-256 is `dbca0f83ef2f5e0050c6125bb18d69c28596aa70ed41a669ecec895e14faa6f1`.
The grammar SHA-256 is `87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4`.
The new Qwen4 cells do not change the 14 GLM rows or their October estimates.

## Contract v88 producer pin update, 2026-12-12

The producer and serving pin is `8c6fa26cd7fe84701ea90897f3bf75d143217799`.
The contract SHA-256 is unchanged at `dbca0f83ef2f5e0050c6125bb18d69c28596aa70ed41a669ecec895e14faa6f1`.
The grammar SHA-256 is unchanged at `87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4`.
The exporter digest moves for destination/name validation (`e4f8cb92f`) and the producer pulls in `#2977`/`#2905`/`#3003`/`#3004`; the 14 GLM rows and their October estimates are unchanged.

## Contract v89 pin update, 2026-12-14

The producer and serving pin is Tessera 1.89.0 at `d5fab08085aa2551cfaa8a69d392cc5c262f7fb9`.
The contract SHA-256 is `5884ee14d92bb99e795b2795fa428df68aa50be722a9f69efba2c80d727565f7`.
`export.py`, `wire_recipes.py` and `grammar.py` match `8c6fa26cd7fe`. The 14 GLM rows and their October estimates stay the same.

## Contract v89 v91 staging RC pin update, 2026-12-16

The producer and serving pin is the Tessera 1.89.0 v91 staging RC at `fd7b0af2d198846d243c71414a763b6dd2ebd17e`.
The contract SHA-256 is `30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef`.
The exporter, wire recipes and grammar bytes change. The grammar adds only window-source names and validators.
The recipes and the exporter add an E4M3 MX wire only for an explicit `scale_group_k` or explicit `scale_plane=MX` with a valid `group`.
The 8 new Qwen4 cells leave the 14 GLM rows and their October estimates unchanged.
