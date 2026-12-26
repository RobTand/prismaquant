# GLM-5.3 MTP BF16-grid R1024 fixed selection — 2026-09-26

This historical control used a compact BF16 grid at R1024 for all 864 MTP
routed experts, source BF16 for the three shared-expert Linears. This leaves
the exported body allocation unchanged. The earlier E4M3-grid R1024 MTP
selection remains a valid research measurement but is superseded for this
comparison. Neither is a served quality or prefill measurement.

The existing M3 R1024 panel has all 864 original BF16-grid cached wires and
measured cost rows. Its routed wire total is 3,657,566,880 bytes; the three
source BF16 shared Linears add 50,331,648 bytes. The exact measured M6 cost
`m6/layer45/merged-cost.pkl` has SHA-256
`052adde6bb66ff9b32eb05fd2326ee0aacd7435b812a48c0c7c29841f7d2fbba`.
The fixed-group input is
`m6/bf16-fixed-20260926/fixed-formats.json`, SHA-256
`fadeb7af63418145b1b9b266fafa96932a13fd7322282067b9f2363951c65dad`.
The source body config is the exact completed export input, SHA-256
`b0cc6063d49ede76b5e5e0b1b00ca0c76a4f0b857dd108b47e38dbc03e14e657`.
The group selector checked the fixed formats and joined the bound cost receipts.
The original CPU check ran as PrismaBuild
action `370bdce3b3c2b59c19bc6a01fedcae9ee257a9826d4ace3fa9a0b639691d7213`
passed (CAS receipt SHA-256
`d4d165eee8b6675aa48f138f19d5bd53f68866c022fff16465263b95963746e4`).
The final metadata-corrected layer config is
`m6/bf16-fixed-20260926/layer_config.routes.json`, SHA-256
`02f7ef17ce848f1590c7fb714d337d739317bbda3f001d47ccd03be59fd6143b`.
It selects 3,707,898,528 bytes and reports MTP-head self-KL proxy
`E=0.0005112509337531043`. The prior 4.068181779 body bpp and exact body
unit choices are unchanged. The original body plus MTP assignment has 37,414
units: 37,173 encoded routes backed with a serve flag, 241 plain BF16; 36,302
W16A16 and 871 W8A8 activation contracts. This full census replaces an
intermediate body-only route histogram; that intermediate config is retained
as bounded evidence and is not the final handoff.

The new whole-artifact budget stamp uses the 175,642,157,752-byte EXL3
120-shard reference as a **strict all-file ceiling**. Its selected tensor
payload estimate is 175,542,306,328 bytes: the original body's
186,380,254,072-byte estimate minus 14,545,846,272 source BF16 MTP bytes
plus 3,707,898,528 selected MTP bytes. The completed body's observed
all-file inventory was 186,468,866,053 bytes, 88,611,981 above its payload
estimate. The reselect adds an explicit 4 MiB allowance for new metadata,
making the provisional reserve 92,806,285 bytes and upper estimate
175,635,112,613 bytes, 7,045,139 below the strict ceiling. This is a
selection estimate, not a claimed final file inventory; the exporter must
stat every output file and refuse if the actual total exceeds the ceiling.

## Historical export checks

The original export combined 864 MTP receipts with the unchanged body.
Two CPU checks failed. The first expected a single producer identity.
The second read both producer identities and failed the strict byte ceiling.
It exited 1 without a CAS receipt. It established the following facts before refusal.

- The exporter log ends with the finished line for this output.
- 37,173 planned units, with a 37,152-unit routed-expert intake.
- Two producers, both `established: committed`, including `0833671b…` and
  `da5805bc…`. Two cached cohorts and two producer packages.
- 120 `model-*-of-00120.safetensors` shards. The index shard roster is
  those 120.
- For each shard, the header extent equals the file size, and every header
  tensor is indexed to the shard that holds it. The header and index tensor
  name sets are equal.
- The index `total_size` equals the measured shard bytes,
  175,576,305,954 B.

The last check, the strict all-file ceiling, refused:
175,643,087,583 B > 175,642,157,752 B, over by **929,831 B**.
The export stored the serving manifest as indented JSON (42,445,119 B).
The same object in compact JSON is 29,341,610 B, so the whitespace alone is
13,103,509 B. By Rob's decision the artifact is **not
re-exported** over this miss. It stands as exported, and the ceiling
acceptance criterion in PR #1416 is waived by that decision, not met.

A separate metadata read found 120 shards, 38,764 indexed tensors and 58 config groups.
Layer 45 used the BF16 grid at R1024.

### Size against the EXL3 reference

The reference is `brandonmusic/GLM-5.3-Flash-tr3-4bpw` at revision
`a5fee929cf4888b1824323e33e8a19b60129e025`. Both sides count every regular
file.

| Accounting | This export | Reference | Difference |
| --- | ---: | ---: | ---: |
| Safetensors shards (120 each) | 175,576,305,954 B | 175,642,157,752 B | 65,851,798 B smaller |
| All files | 175,643,087,583 B | 175,790,111,275 B | 147,023,692 B smaller |

This is a size comparison only. It makes no quality, speed or serving claim.

## TP2 MTP draft census: not run

The team planned eager TP2 vLLM serving with one speculative step.
The run could not start. The estimated footprint exceeded the memory budget on sparky.
No server ran. The estimate supplies no generation, acceptance or memory-fit evidence
this document makes no generation, draft-route, acceptance or memory-fit claim
for the artifact.

The derivation uses this artifact's manifest totals and the measured x-picks
routed retention: 72.87 GiB per rank at TP2 from a 153.3 GB wire, which is
51.04% of the wire per rank (PB `ac0ff9cbfe14`).

| Term | Per rank |
| --- | ---: |
| Routed and MTP wire, 156,973,875,200 B × 0.5104 | 74.6 GiB |
| Passthrough, 18,567,773,048 B (sharded … replicated; unmeasured) | 8.6 … 17.3 GiB |
| KV cache (`--kv-cache-memory-bytes 268435456`) | 0.25 GiB |
| Runtime and activation peak (eager, `max-model-len 512`) | ~6.5 GiB |
| **Footprint** | **89.9 … 98.6 GiB** |
| + 16 GiB watchdog floor | 105.9 … 114.6 GiB |
| + 24 GiB launcher READY floor instead | 113.9 … 122.6 GiB |

With the GPU idle and PB drained, sparky's MemAvailable was 105.9 GiB at
2026-09-27 00:20Z, and sparklina's was about 116 GiB. The most optimistic
bound leaves sparky exactly at the 16 GiB watchdog floor, and no bound clears
the launcher's 24 GiB READY floor. A census on the two Sparks needs either a
smaller per-rank footprint or about 8 to 17 GiB more free memory on sparky.

The runtime-plus-activation term and passthrough sharding are estimates, not
measurements. A real TP2 load is still the only per-rank measurement.

## Path expansion correction — 2026-09-27

Resolve `m6/` and `integration/` relative to `ws-mtp-20260925/` in the original campaign.
The correction does not change any historical digest or measurement.
