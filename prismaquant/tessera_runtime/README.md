# Tessera serving-runtime pin

`tessera_serving_runtime_pin.json` is PrismaQuant's whole producer-side
boundary to Tessera's vLLM serving plugin, read by
`prismaquant/tessera_serving_runtime_pin.py`. PrismaQuant never vendors or
imports the serving half of that runtime; compatibility crosses the repository
boundary through this pin and through the contract Tessera packages
(`tessera/serving/runtime_contract.json`, read via `importlib.resources`).

**This pin is an exact commit plus the contract's digest — not a release
tag.** Until 2026-09-04 `commit` and `version` were the sentinels
`PENDING_TESSERA_RELEASE_COMMIT` / `PENDING_TESSERA_RELEASE_VERSION` and
admission was fail-closed because no Tessera release tag existed. Rob retired
that: *"can we just pin prismaquant to latest version of tessera? then we won't
have to keep cutting releases."* "Latest" is read here as **an exact commit
plus the packaged contract's raw SHA-256**, never as a floating ref — `main`,
"the installed source tree" and "whatever imports" are precisely the failure
principle 14 exists to prevent.

Of the two, the **digest is the enforced half**. PrismaQuant cannot verify a
sibling checkout's git history from inside its own process, but it can hash the
contract bytes it is about to read, and those bytes are the only thing about
the runtime a gate here consumes. So `require_pinned_tessera_runtime()` refuses
whenever the installed `tessera/serving/runtime_contract.json` does not hash to
`contract_sha256` — which keeps the stray-checkout property the PENDING
sentinels used to provide: a Tessera source tree on `PYTHONPATH` that is not
the pinned one is refused exactly as before. The `commit` is recorded identity:
it says which reviewed tree those bytes came from, and `git` settles any
question the digest raises. The two are bound at review time by one pair of
commands, so they cannot become two independent assertions about one runtime:

```bash
TS=/home/rob/tmp/tessera-pin-probe-$$ && mkdir -p "$TS" && git -C "$TS" init -q
git -C "$TS" fetch -q https://github.com/RobTand/tessera master
SHA=$(git -C "$TS" rev-parse FETCH_HEAD)
git -C "$TS" cat-file -p "$SHA:src/tessera/serving/runtime_contract.json" | sha256sum
```

The commands name the canonical remote rather than somebody's checkout,
because a digest bound from a working tree records what that tree happened to
contain, which nobody else can re-derive.

## Current v89 pin

The v2 pin selects the Tessera 1.89.0 v91 staging RC at `fd7b0af2d198846d243c71414a763b6dd2ebd17e` for production and serving.
No tag names this commit, so `version_is_release` is `false`.
The contract SHA-256 is `30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef`.
Contract v89 retains all 98 prior cells and adds 8 Qwen4 cells for `192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:593d0337c08e3e02af8967725bef192ce3da29e97a4f62eaddb4ce9625d370bc`
(Tessera `83b282dd4abb`), which both Qwen4 construction censuses now select. They cover eager, resident TP1
BF16 dense and routed and E4M3 dense T1 and T2 routes only. The `tessera_mcw1_gather_` extension row joins the pin.
Tessera #3135 requires the `tessera-wire-rs` engine for CPU wire work; Bazel builds it from the pinned archive.

## Previous v89 pin at d5fab080

The v2 pin selected Tessera 1.89.0 at `d5fab08085aa2551cfaa8a69d392cc5c262f7fb9` for production and serving.
The contract SHA-256 is `5884ee14d92bb99e795b2795fa428df68aa50be722a9f69efba2c80d727565f7`.
Contract v89 retains all 82 prior cells and adds 16 Qwen4 cells for `192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:008bfe7b637722ea22255f2149c19755faee6a14bac58c1e2f9f9d9c1db8e61e`.
The body and MTP draft construction censuses use this image with Tessera `46de4f36c438`.
The 98 cells use lane schema v12. The new cells cover eager, resident TP1 routes only.

## Previous v88 pin

The v2 producer and serving pin was `8c6fa26cd7fe84701ea90897f3bf75d143217799`.
The contract SHA-256 is `dbca0f83ef2f5e0050c6125bb18d69c28596aa70ed41a669ecec895e14faa6f1` (unchanged from `23b4a4c144900089d5bf3017d411fefa1ebc7887`).
Contract v88 retains the 66 prior cells and adds 16 Qwen4 cells on `sha256:bb9a79c4709c1d2aed234b486b17175bac662764ac40e210b53794b63532259d` (Tessera `980c6d76b353`, adding full-band E4M3 T1 `256..2048` dense/routed and restoring E2M1 T2 routed from `R128`).
The producer pin move to `8c6fa26cd7fe` pulls in Tessera `#2977` (`hout_diags` partition options fix + whole-dense cache unit binding), `#2905`/`#2959` cached embedding and blob prefetch, and `#3003`/`#3004` export speedups without changing `runtime_contract.json`.
The v88 Qwen4 model and draft construction rows named this image.

## Previous v87 pin

The producer and serving pin was `e9e959e00ca3f80669c2bf38c7fc62ceedeb6378`.
The contract SHA-256 was `2941fc6c4d8fc8e73840fcd11fe1eb6388292f995cc9aedaf0b5423f62e0658c`.
Contract v87 retained the 54 prior cells and added 12 Qwen4 cells on `sha256:a9f987fdbd3e4493973ca4715eeb707620ef7d4fb3c8c391a0a9b7d730fbb70d`.

## Previous v86 pin

The producer and serving pin was `d4cc54645c7adee5cc89dcb1de49df25101d293f`.
Contract v86 uses lane schema v12. Its SHA-256 is `04fa6ed23f6e547d4a34d38fbaaf08c3c5d39f96f004e89b93eea3e563c5090c`.

- v84 (Tessera #2255): publishes `native_libraries` naming `tessera-wire-rs.so` (`memfd:tessera-wire-rs.so*`, `when_unavailable: {status: "substituted", decoder: "python_reference"}`). Transcribed into `serving_native_libraries`, with the library's `abi_version` and per-architecture `sha256` (#6050), and tracked by `tools/serve_fingerprint.py`.
- v85 (Tessera #1239/#2371): moves `tessera_routed_fused_{e4m3,mma_e4m3,value}` `when_unavailable` to `refused` (`decoder: null`) and `lane.decoder` to `native_routed_window_classes{,_e4m3mma,_bf16}`.
- v86 (Tessera #2747): publishes the `Qwen4ExpMTP` draft construction census (`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.layers.0.*`, excluding router/shared-expert gates and hyper-connection mixers). All 54 cells and serving gates are unchanged.

## Previous v83 pin

The producer and serving pin was `4313b26ba64b188c0c4d5dd30287507788f64b48`.
Contract v83 uses lane schema v12. Its SHA-256 is `0b5170be878c81e9482c279d42193a3b866c883017756eec2a3d51ef98226d06`.

Contract v82 adds 16 resident, eager cells on gfx1201. Eight have full-vocabulary KL evidence in v83.
Contract v83 expands the measured BF16, FP8 T2, and E2M1 T2 rungs for 12 Qwen4 cells on the reviewed image.
The Qwen4 TP1 receipts cover mixed-rung fused modules and the untied ParallelLMHead.

## Previous v81 pin

The pin names `47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea`, contract v81, and lane schema v12.
The packaged contract SHA-256 is `a65bd3726820ef5f9bea504202020ca18f2efb91a1f83a09ba3ede36481a5bd0`.

- v79 adds four RDNA register-direct HIP libraries to the seven existing native extensions.
- v80 adds the Qwen4 text-body construction census and its `selected_targets`.
- v81 adds 20 image-bound Qwen4 cells to the 18 existing cells. Each Qwen4 cell carries `exact_image_only: true` and `must_understand: ["exact_image_only"]`.
  Four legacy FP8 cells record repetitive smoke output. The evidence gate refuses those cells.
  The PACT plan uses the BF16, FP8 T2, and E2M1 T2 cells for resident, eager TP1 on `sm_121`.

## Previous v78 pin

The pin names `304bcd597387a3c7f34f31c0901b9bb20d2ffea6`, contract v78, lane schema v12, with 18 cells.
The packaged contract SHA-256 is `dba627710ce99daa8b1e0f9042a2f90a748372b12206ae00cc8b41e56e9f71fa`.
Changes from contract v75 (`130ae767`) through v78 (`304bcd597`):

- v76 (Tessera #2230, Order 6C): adds two routed FP8 `T=2` native extensions (`tessera_regdirect_routed*.so` with `lane.decoder = "native_routed_regdirect_e4m3_t2"` and `requires` `{column_rates: [2,3,4,5], window_bits: [14], body: "window", plane: "channel"}`, plus `tessera_two_term_fp8_quant*.so` with `lane.decoder = "native_routed_regdirect_e4m3_t2"` and no `requires`, both `refused` when unavailable). Both are transcribed into `serving_native_extensions` (now 7 rows) and tracked by `tools/serve_fingerprint.py`.
- v77 (Tessera #2049/#2372/#2390): below `sm_89`, Triton E4M3 stamps `native_window_gemm_f16` for dense MMA and `native_window_moe_compact_f16` for compact expert MMA using FP16 operands; from `sm_89`, native E4M3 stamps remain unchanged.
- v78 (Tessera #1841 Option A): publishes per-`(platform, family)` `arithmetic_identities` under `lane_eligibility.platforms[*]`, optional cell `arithmetic_identity`, and `evidence.arithmetic.silicon_receipt` (required before minting any non-`sm_121` cell). All 18 `sm_121` cells remain unchanged (`route_only`, `smoke.status: not_recorded`); no new serving qualification is inferred. Export and serving gates remain independent.

## Previous v75 pin

The previous pin named `130ae7679d7f699a3898a2ec98ee16fb04a6db7f`, contract v75, lane schema v12, with 18 cells.
On native IMG-N `tessera_activation_v1` T=2 routes, Tessera #2339 fills the ShortConv profile output from the returned states.
The packaged contract SHA-256 was `649033447596afda37abbcb776527a40e80e3567b2042f59b7c294b1dda2bb67`.
Changes from contract v69 (`e89757b9`) through v75 (`ea05d50e`):

- v70 (Tessera #1699): IMG-N routed E4M3 decode/batch cells scope `executes` to `native_routed_window_classes_e4m3mma` at `R896`, `R928`, `R1024`, and `R1088`.
- v71 (Tessera #1805): `TESSERA_E2M1_K2` publishes `allowable_rungs` (`[128, 1024]`, step 1, rates 1..8 and adjacent pairs on span-1 LUT16 L14); its four route-only cells cover `R896` on `run_tables: [[7]]`.
- v72–v75: publishes `activation_operators` (4 quantizers), `supported_quant_methods` (`["tessera", "tessera_activation_v1"]`), `stock_activation_overrides` (SM121 IMG-N `compressed-tensors` NVFP4 T2), `fused_module.fields.activation_contract = "shared"`, and `tessera.activation-quantizer.v3` `row_terms_v1` vectors for `sm_121` and bare-metal ROCm `gfx1151`/`gfx1201`.
- Native extension rows (`serving_native_extensions`, 5 rows) and cell count (18, all `route_only` grade) are unchanged; `serving_stock_override_libraries` carries all three published stock kernel/activation override libraries (`tessera_mla_prefill_*.so`, `tessera_mhc_fused_*.so`, `tessera_multi_term_nvfp4*.so`) into `tools/serve_fingerprint.py`. Export and serving gates remain independent.

## Previous v69 pin

The previous pin named `e89757b9e39866dd253ca76215c112226724921f`, contract v69, lane schema v12, with 18 cells.
The packaged contract SHA-256 was `e819d2e90c0b5fe27f11283890d1fec53054d88fbe29d7f9cc473a08682e7b5a`.
E2M1 R896 covers IMG-G at TP1.
Tessera #1719 removes the routed E2M1 start-state requirement. Whole TP1 units now pass the lane predicate.
Receipt-bound launches retain their measured scope. No cell, wire, or arithmetic evidence changes.
BF16 covers IMG-N at TP1. E4M3 keeps TP2.
All 18 cell grades are `route_only`; none has an arithmetic receipt. Admission records show the parsed grade.
Tessera #1718 makes refusal text name `evidence.grade`. It states that route-only evidence does not attest arithmetic.
The evidence policy stays unchanged.
PQ #3677 narrows PrismaQuant-owned grants and records all upstream evidence changes.
Historical results below retain their measured source identity.

## Contract v60 pin history

The v60 pin move used Tessera `fca4c6ce0e16c41d94a1a3c4cfc21c4548dec6bb` (Tessera #1033, PQ #2426).
The contract uses v60 and lane schema v11.
Its raw SHA-256 is `ee065629b081d913a0351e43160c5c6e1bd38fa628cafd51e756e9caf3bb334e`.
The canonical remote supplies these bytes, not a working checkout.

The v56-to-v60 contract changes are:

- The construction table uses the selective constructor override and the current GLM receipt.
- The producer interface adds `src/tessera/export_serving.py` to the reuse-authority drivers.
- The stock override table adds the default-off `TESSERA_GLM53_MHC_FUSED` method.
- Tessera #1033 adds the attention projection APIs and routes.

The lane cells, format rows, activation rows, and four native-extension rows remain unchanged.
Construction shows module reachability, not a successful weight load or forward result.
No default, seal, active measurement, or D13 overlay changes in this pin move.
The isolated CPU interpreter is `/home/rob/venvs/pq-pin-fca4c6ce0/bin/python`.
The review parent checks the exact head before the independent pool review.
The PrismaQuant integrator owns the merge.

Resolve the exact commit from the canonical remote:

```bash
TS=/home/rob/tmp/tessera-pin-probe-$$
mkdir -p "$TS"
git -C "$TS" init -q
SHA=fca4c6ce0e16c41d94a1a3c4cfc21c4548dec6bb
git -C "$TS" fetch -q https://github.com/RobTand/tessera "$SHA"
git -C "$TS" cat-file -p "$SHA:src/tessera/serving/runtime_contract.json" | sha256sum
```

Use `tools/resolve_tessera_dev_pin.py` to read the development pin.
Use `tools/provision_tessera_pin.py` to install and compare the package bytes.
Install the canonical Git URL in the isolated interpreter to retain its exact commit metadata.
Generate the admission answer with `contract_answer` in that interpreter.
Generate the identity snapshot with `tests.tessera_serving_identity_snapshot`.
Run each CPU action as an admitted Flux job (`prismaquant/flux_jobs.py`) with `TMPDIR=/tmp` in its environment.


Retired-system action `da8fbb6d706a668c98cbe2f2841a6365eaff90d3e3851a6bab76c849f851cd87`
generates the answer and snapshot from the installed contract.
The answer remains unchanged; the snapshot changes only its pin commit and contract digest.
The installed package digest is `68486e33ae4d8ba93d83fd94b0e396e153a69aeece7a75da84524b2ee0ba88c2` over 127 files.
The Git metadata names the canonical remote and exact commit.

Retired-system action `92867be921aec5d64f5c1361bfb5817d281badba94661e01f0231c39e5a246a7`
passes `require_pinned_tessera_runtime` and both real export preflights.
The action uses CPU metadata only, with no model weights.
It records these exact commands:

```bash
/home/rob/venvs/pq-pin-fca4c6ce0/bin/python -m prismaquant.tessera_export_lane --model /tmp/pq-v60-preflight-z234_i73/dense --tessera-platform sm_121 --tessera-runtime-image vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14 --tessera-execution-mode eager --tessera-residency resident

/home/rob/venvs/pq-pin-fca4c6ce0/bin/python -m prismaquant.tessera_export_lane --model /tmp/pq-v60-preflight-z234_i73/routed_moe --tessera-platform sm_121 --tessera-runtime-image localhost/prismaquant/spark-vllm-nccl230@sha256:f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5 --tessera-execution-mode eager --tessera-residency resident
```

The output reports `tessera lane OK` for `dense` and `routed_moe`.
Both commands return zero and produce no stderr.
The complete commands and output are in `/mnt/shared/tessera-measurements/pq-pin-fca4c6ce0/preflight.json`.
The earlier failed actions `b1df45193f42` and `dce89e57985c` remain in the owned record.
The first action had no build backend. The second installed Tessera, but its inline data probe failed.

The installed producer also adds `tessera.rung_allowability`, which the previous pin does not package.
The test population includes `test_rung_allowability.py` and `test_rung_allowability_versions.py`.
Keep the overlay packages unchanged after the six conditions pass.


## CPU population for the v60 pin

The 49-file population used four x86 shards and one targeted correction.
The initial result was 1,065 passed, one failed, and one skipped.
The failed test copied the audited source roster.
Its wire checks remain and pass in correction action `ce33bde128ff`.
The reconciled population has 1,066 passed, one skipped, zero failed, and zero errors.
The reconciliation replaces earlier outcomes by node ID; it does not add duplicate passes.

All 1,067 selected nodes have outcomes.
All 49 modules collected tests; no module remains uncollected.
The sole skip is `test_explicit_publisher_v5_contract_admits_only_complete_matching_contexts`.
Its reason is: "explicit immutable v5 publisher contract was not supplied".
That skip supplies no historical-v5 qualification.

The runs used Python 3.14.4, Torch 2.11.0+cpu, pytest 9.1.1, and xdist 3.8.0 on dl380g10.
The device population was CPU only; CUDA was unavailable and `CUDA_VISIBLE_DEVICES` was empty.
No GPU arm ran.
Each shard used one CPU, four GiB, one native thread, and scratch under `/tmp`.

| Initial shard | Action | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| 1 | `b231a219ed47029f03e59bede14b3dfe257ca2a5f788b2f87872c6a3fd1902a1` | 349 | 0 | 0 |
| 2 | `a07852542c2e4105625e22417d53a17e463a888712247fccb818d2f99a09ea70` | 266 | 0 | 0 |
| 3 | `b5d55c096ab10238a8ae4a930a190220c3c5e592ed5599339f374c808d85d184` | 265 | 1 | 1 |
| 4 | `5526fc51e45ed45564161d118bae5af2316919774d59d3ee0bad7e2ef0f5fa04` | 185 | 0 | 0 |

The correction action is `ce33bde128ffcfe8d856849b56e08e30cff8637c7d7e37a78412e301fc04fff9`; its three targeted tests pass.
The failed shard remains failed in the record.
A retired-system action `65e5a0168bab` uses the published snapshot owner to compare the four initial snapshots.
Their 3,470 tracked source files agree after only owner-verified generated metadata leaves the comparison.
The source digest is `15ca467cbaa0bd9eba93929892a2be19545ab0702f6c77d523fe181f45963fa5`.

The new canonical producer changes which tests can reach the D41 validators.
Both `test_rung_allowability.py` and `test_rung_allowability_versions.py` pass 26 tests in shard 1.
The previous pin does not package `tessera.rung_allowability`.
Without the external test override, its positive admission and version-dispatch cases cannot reach that API.
That old result follows from source inspection, not a second test run on D13.
The no-table refusal controls do not depend on the missing API.

A retired-system action `f05313eeee06` compares captured origin/main `50ec6c1` on D13 with branch source on the new overlay.
Both overlays remain unchanged.
Only `contract_version` and `reviewed_contract_sha256` differ in its fixture outputs.
The canonical layer oracle excludes only those two fields.
It retains the commit, read digest, read-byte comparison, contract path, and every other value.
Both stored outputs hash to `57b8f9b3498d25ca3fd67b541c86ff731bca9fb265d8878bd9ac8fd803c35ec9` over 13,622 bytes.

The evidence directory is `/mnt/shared/tessera-measurements/pq-pin-fca4c6ce0`.
It contains the preparation, preflight, shard summaries, complete outcomes, source audit, and retained allocation outputs.
These results prove CPU reader and metadata behavior, not a served model or performance change.
The final oracle check is retired-system action `62678617d06b38f536343af36ad2a3fe96beeee9c30da605d01f56831fb1f90d`.
It calls the final normalizer on both retained outputs and passes without another allocator run.
The six-field proposal remains historical; the final test excludes only the two observed fixture fields.



## Previous pin: contract v56 (PQ #2262)

The previous pin named Tessera
`2dbac1910c88254d9c6391f02a34c4b07e516803`, contract v56, raw SHA-256
`47f180efaf97faa5c411df5d48f9da7dff4b9c9fc0c3ddbf9f815bcd4d0aed78`.
The v11 rule covers a non-census rung only when its derived run table was
censused in that exact cell. Census rungs remain separate. The complete
answer, four native-extension rows, runtime scope, plugin, lane and
evidence predicates are retained; 22 cells remain eager and none compiled.
The previous v45 package still refuses by digest and reviewed-answer drift.

Retired-system action `bb2911530f0390c7ede9504761d620e8e35468fe766fcaf3902ce4ea62352f2c`
installed the exact source in isolated DL380 overlay
`/home/rob/venvs/pq-d13-candidate-2dbac191/bin/python`, without replacing
any shared default interpreter. Under `-I`, the installed package and
source both hash to `322d21bc03f7e936f836da098cd202b0b9d9d5db869422dd0f2cf0bef985fbe8`
over 118 shipped files. Root `tessera.graph_receipt` imports v2 with
`verify(receipt, serve) -> str | None` and all nine fields including fabric;
TP1 uses `none`, TP2+ uses `socket` or `roce`, and v1 card verification refuses.
This is Python/install availability, not native binary or model qualification.
Raw log: `/home/rob/fleet/inventory/kernels-d13-preparation-20261005.log`;
identities and full old-answer drift:
`/mnt/shared/tessera-measurements/d13-public-master-2dbac191/preparation.json`.

The final non-editable Git install is retired-system action `7f50b73fca5cfab880bbffcf8ff7e939803975c1e37883e30cec6c776d6dd16e`;
`direct_url.json` records the real public remote and exact full commit, not
a manually restamped local install. The verified source manifest hashes
all 1,910 archived files to
`f7f331f6fb77d7dd5a688ff773a6a571e1cb8ade961b6a6c8c3a82736175958f`.
Retired-system action `7da66126cebfe7e1c88b6e07e3fa7b56a8c850d6a95cabb11e8052ec67f21eb8`
ran valid LSP references for all eight authoritative pin constants using
python-lsp-server 1.12.2, Jedi 0.19.2 and Parso 0.8.5. The initial
Parso 0.8.4/Python 3.14 zero-result queries are not qualification.
The admitted 37-file test action `30f1aeb54b128dc241796e9efe5e2405719a92a9af5728d289876716506704bf`
was refused before pytest because the owned overlay inherited duplicate
Tessera metadata. Its zero-execution failure is retained; no dependency
guard or shared default interpreter is changed to make it pass.

The duplicate metadata was removed only from the owned overlay search path
through a dependency shadow; inherited parent/default environments remain
untouched. Actual installed-v11 behavioral control
`6852eb7392c7e9d1e8b8f414906e5690ffc6e750a4b917948fb2a7f77179abdc`
failed all three original policy cases. Both scope classifiers now use
`SCOPED_LANE_SCHEMAS`; #214 exact flat fill/verify refusals are preserved.
The corrected v56 fixture/coverage population
`b53bd4c5367a1d11542207d3f2b761ab771708418da4c85c9472f8602768ef0c`
passed 31 tests with zero failures/skips, including the real-loader v11
scoped fill/replay control and explicit rate/rule-boundary controls.
This does not erase the earlier failed full candidate run or its data faults.

The completed full tracked-live AST/schema-LSP audit
`0dffad99abd5ca416fac29d60f1e94cf10015e4614679eeaa7da7bba38616f14`
scanned 1,747 Python files and all 51 relevant comparisons. No production
old-v10/legacy-label equality remains. The five v11 equalities deliberately
kept select run-table grammar, coverage inventory and allowance projection,
not generic scope. Full inventory and reviewed rationale:
`/mnt/shared/tessera-measurements/d13-public-master-2dbac191/schema-comparison-sweep.json`
and `/home/rob/fleet/inventory/kernels-d13-schema-comparison-reviewed-20261005.json`.
Retired-system action `80662975483d47eefb21d733ec666751309053555947d34893052b47b8d363fc`
compiled all five affected reader/pin modules, rechecked the installed
contract/package with no drift and sealed the inventory/control file hashes
in its actual CAS output. These are CPU correctness/install facts only.


The composed 39-file pin/provisioning/reader/export/fingerprint/doc population
then completed under the exact Git-installed overlay: retired-system action `357857d174f6a5fac067c865eb7810ef32d410d02f4a54d6f12130a849b8d89d`,
907 passed, zero failed, one skipped. The sole skip is the separately
opt-in immutable historical-v5 publisher fixture not being supplied; active
v56 pin/install/API controls ran. Log and per-shard record:
`/home/rob/fleet/inventory/kernels-d13-final-composed-20261005.log` and
`/home/rob/fleet/inventory/kernels-d13-final-composed-results-20261005.json`.
CPU-only, two workers/cores, eight GiB total, one native thread per worker;
CUDA/native serving, model equality, speed, power and release qualification
are not claimed by these 907 passes.



D13 still requires fresh exact-source performance/profiles/both-Spark power
and CEO review before landing/promotion. CEO approved Option A in
`dec-1005-023421-75cf`: qualify and review this exact candidate first,
then measure only that candidate in the controlled window. Main and
promotion stay held. Private `608bb`/1770 receipts do not transfer.
Neither zero compiled cells nor a missing future artifact is invented as
a module-availability prerequisite; both keep their real independent
release gates. Pin schema v2 and the advisory release label do not change.
No serving-runtime code is imported or vendored into PrismaQuant.

The previous pin was Tessera `b40c93cb73745097e57a1ba4cf5b9eee166c759a`,
master's merge of #730 on 2026-09-29 (tessera#729, PQ #1739). It fixes the
routed MoE loader, which stored the tensor-parallel row-cut start state in the
original column order and so corrupted rank-1 gate/up weights on mixed-rate
stacks. The crossing is three merges: #726 (the census tool passes
`--compilation-config` through), #728 (a partition identity records the
producer authority's digest instead of its path) and #730. The package diff is
`export_serving.py`, `native_window_moe.py` and `serving_parts.py`. The
contract (v45, `0869f326…`), `export.py` and `grammar.py` are byte-identical
to `83460680`, so the reviewed answer does not move, the legal inventory
renames the `reader-pin-83460680` byte-state `reader-pin-b40c93cb`, and no
rate count moves. The pin stays schema v2. The route-census tool moves to SHA-256
`e449db34197d2e415a00de9c91a6abde0e3030f381e7a7be25946fc97fcb1c14`
(`tools/tessera_route_census.py`); this is a source identity, not a new census run.
The serving-identity snapshot was re-taken under the installed pin by retired-system action `8321ca113e50` and differs only in `pin.commit`. Retired-system action `c0d0779923a9` repeated
the #1304 check: 1 passed, 0 failed, 0 skipped, with all four normalized
allocator output digests unchanged. Full keys and commands are in PR #1740.
The full x86 CPU suite under the new interpreter is GREEN: retired-system action `4cbd37811088`
and `c552682c2843`, 15,473 passed, 354 skipped, 1 xfailed and 0 failed, plus
88 passed subtests across 872 files. Skips do not qualify GPU or serving
behavior. An inherited stale citation was resolved by the #1748 rebase;
a separate test-only correction distinguishes concurrent reader callback
starts from ordered stream delivery. No production IO behavior changed.

The previous pin was Tessera `83460680ed84e33c82eb62b31345381cc151aa58`,
master's merge of #725 on 2026-09-29 (tessera#724, PQ #1719): the routed
window intake repacks each unit in place into the loader's scratch, and the
legal inventory renamed the `reader-pin-a21d74d8` byte-state
`reader-pin-83460680`.

The pin before that was Tessera `a21d74d89bd4eca0493a2f913c71b28b03a39d8b`,
master's merge of #701 on 2026-09-29 (contract v45, tessera#694, PQ #1702).
It crosses the 15 master merges since
`a5f3b232cb` (#656, #699, #700, #705, #707, #709, #711, #713, #715-#718, #720,
#722, #723), all at contract v44, and #701's v45: the two fused routed lanes
read `column_rates` [1..8] (was [4]) and publish the structure-scoped
`column_rates_routed_moe` [1..6], the rates their routed-expert launch reaches.
Every rung the four window routed cells list plans rates inside [1..6], so a
mixed-rate routed stack (q832 to q1088) now records the fused pair beside the
compact one instead of the compact pair alone. No cell id, rung, flag or
activation contract moves, the pin JSON's extension rows are unchanged, and
the reviewed answer moves only in the two lanes' `requires`. `export.py` moves
inside `ActivationSource` only (#709's seal-header fold, `427a8f97…` ->
`2127e82b…`) and `grammar.py` does not, so the legal inventory adds the
equivalent `reader-pin-a21d74d8` byte-state and no rate count moves. The SHA-256
moves to `0869f326…`. The pin stays schema v2.

The previous pin was Tessera `a5f3b232cb3c424b537a06713c728c86153d55fb`,
master's merge of #691 on 2026-09-28 (contract v44, tessera#687, on top of
#693's v43; PQ #1616). v43 names the fused window kernel's dense identity as a
second launch in the six dense window cells; v44 moves the supported exporter
into the installed package and moves no admission answer. `export.py` moved by
one docstring line (`e54f3f1b…` -> `427a8f97…`), so the legal inventory added
the equivalent `reader-pin-a5f3b232` byte-state. The SHA-256 was `47b01355…`.
This README was not updated for that pin; PQ #1702 records it here.

The pin before that was Tessera `38e960127478b651e42c14d52acf2274b54bca38`, master
on 2026-09-28 after #678 (contract v41), #685 (contract v42, tessera#640) and
#686 (PQ #1274). v41 lets a cell's `runtime` stamp `tessera_commit` and
`serving_source_sha256`; no packaged cell does. v42 adds the fused routed
window MoE lane: two lane-bearing native extensions,
`tessera_routed_fused_e4m3` (route `TESSERA_FP8`) and
`tessera_routed_fused_value` (route `TESSERA_BF16`), whose `when_unavailable`
substitutes the compact adapter's decoder, and the four window routed cells
name the fused pair beside the compact pair. The pin JSON's
`serving_native_extensions` gains both rows, and the reviewed answer moves in
exactly those two places. `export.py` and `grammar.py` are byte-identical to
`db5b6e23`, so the legal inventory renames that byte-state
`reader-pin-38e96012` and no rate count moves. The SHA-256 moves to
`4aeba5dc…`.

v42 is the first pinned table in which a cell names a lane launch beside a
lane-free one, and PrismaQuant's lane gate refused a whole cell whenever its
lane refused the plan. That would have dropped routed E4M3 at every q256 rung
but 1024, where the fused lane cannot read the mixed-rate plan and the
dispatch keeps the compact adapter. `lane_eligibility.cell_rung_launches` now
drops only the launches through a refusing lane, as Tessera's own
`executes` derivation does, and a route records the launches its rung makes.

The pin stays schema v2. A v3 pin admits only cells censused with the code
fields, and none is. For the record, `serving_source_sha256()` of the
`38e96012` tree is
`445da73b1960f2de20fe248184f49f50c1b1d2f0809a6ab47d2057f43982244d` on all five
of its interpreters.

The previous pin was Tessera `db5b6e23a06869e87d778cb223c1ac5a5154aec5`, master
on 2026-09-28: the merge of Tessera #675 (tessera#599 step 2, PQ #1537), whose
tree equals the PR head `43da1c39` that this change was first tested at. Tessera
no longer names PrismaQuant's record schemas: a rooted cached-unit bundle
(`tessera.cached_units.v2`) takes a `ReuseAuthority` from its caller, and a
Hessian reference takes the canonical `(schema, source)` pair from its caller.
Both refuse by name without one. PrismaQuant's authority is
`prismaquant/tessera_reuse_authority.py`, stdlib-only, with the checks moved
verbatim: `read_cached_unit_bundle`, `open_hessian_reference` and
`tessera_hessian` pass it in process. Tessera's export drivers take its path
as `--producer-authority`, and contract **v40** publishes which drivers do
(`producer_interface.reuse_authority.drivers`: the serving exporter,
`export_glm53_tessera.py`, `glm_routed_owner_inputs.py`,
`bf16_reach_roster.py` and `tools/glm_cpu_cached_pack_probe.py`). PrismaQuant
reads that block and never asserts it: `run-pipeline.sh` adds the option only when the
checkout the export runs from publishes it
(`tessera_export_lane.producer_authority_argv`), so an older pin such as the
live campaign's `a3e83875` gets exactly the argv it got before. v40 is
additive: the contract SHA-256 moves to `d6768313…` and the reviewed admission
answer does not. `grammar.py` is unchanged. `export.py` moves (`from_capture`
gains `canonical_capture`) to `e54f3f1b…` with the wire functions
byte-identical, so the legal inventory adds the equivalent
`reader-pin-db5b6e23` byte-state and no rate count moves.

The previous pin was Tessera `20bf53464f9113f3115f454f8fa80453e71c0308`, master
on 2026-09-27 after #669 (tessera#668, PQ #1527). At a mixed-rate window rung,
the batched LDLQ encode runs a window span's rate calls on per-rate CUDA
streams, bit-exact, which cuts the G2 w01b encode by 18.5-22.4 % a batch. Only
`encode.py` and docs move: the contract, admission answer, `grammar.py` and
`export.py` are byte-identical to `a3e83875d`, so the legal inventory keeps the
`reader-pin-f94929de` byte-state and no rate count moves.

The previous pin was Tessera `a3e83875d20f54c685307da13a34992d70256f02`, master
on 2026-09-27 after #671 (tessera#670, PQ #1524). The rooted cached-unit
reader accepts `prismaquant.joint_catalog_extension.v3`, the schema of the
real Stage B catalog extension. The contract, admission answer, `grammar.py`
and `export.py` are byte-identical to `f94929def`, so the legal inventory
keeps the `reader-pin-f94929de` byte-state and no rate count moves.

The previous pin was Tessera `f94929defd9fa00b8726160a2cd436f02733b6dc`, master
on 2026-09-27 after #663 (tessera#662, PQ #1502). The contract, admission
answer and `grammar.py` are unchanged from `4c4ff1c2e`. `export.py` gains
`served_recipe(grid, q256, structure)`, and the cached-unit receipts stamp it
per structure. The legal inventory records the new `export.py` bytes as the
additive byte-state `reader-pin-f94929de`; no rate count moves.

The previous pin was Tessera `4c4ff1c2eb68d4ffc3f8e0d3fcf9e019db5ab253`, master
on 2026-09-27 after #646 (explicit cached-reader proof mode and v2 multi-rung
activation policies, PQ #1456). Contract **v39**, lane schema **v10**, SHA-256
`f2f909486841c6e21ef6825fdc67ea5f57cf8ff8ffc241ccd89a521ea781c0bb`.
Relative to the previous `09d6559d7…`/v38 pin, the reviewed answer adopts
#641's withdrawn, minted and widened scopes: `f8dbe1a0…` carries every
GLM-image cell while the vanilla image retains dense E4M3 q1024.
`TESSERA_DEV_PIN_ANSWER`, `tests/test_tessera_pin_v38_scope.py` and
`docs/ARCHITECTURE.md` record that review. `grammar.py` and `export.py` are
byte-identical to the previous pin; the legal inventory keeps its unique
`reader-pin-09d6559d` byte-state and unchanged wire counts.
For current provisioning, use the exact commit in `tessera_serving_runtime_pin.json`.
Submit provisioning and verification as Flux jobs (see the flux skill).

The previous interpreter
`/home/rob/venvs/pq-pb059953bc-tessera-b40c93cb` carried Tessera `b40c93cb`
(PQ #1541/#1740). It was a copy of
`pq-pb059953bc-tessera-83460680` with only Tessera reinstalled, non-editable,
provisioned by host-pinned admitted build actions on 2026-09-29: dl380g10
`04db45b6e214`, sparky `6e595022a3d5` and sparklina `18820b4622bf`.
Each Spark action also built the `-tf516` sibling. All five interpreters
passed the exact dependency-pin preflight, `provision_tessera_pin.py
--check-only`, and the Tessera import check. Pin publication is recorded as action
`d4c602dbe103`; the full keys, commands and receipts are recorded in PR #1740
(closes #1739).
The `83460680` interpreters (PQ #1719) are copies of the `a21d74d8` ones
built the same way: dl380g10 `05240c885661`, sparklina `a2f3caa3007c` and
sparky `3a14fa1bb30c`.
The `a21d74d8` interpreters (PQ #1702) are copies of the `a5f3b232` ones
built the same way: dl380g10 `177cb8e57a27`, sparky `53dff8124e53` and
sparklina `8323b283eb2d`.
The `a5f3b232` interpreters (PQ #1616) are copies of the `38e96012` ones
built the same way. The `38e96012` interpreter is a copy of
`pq-pb059953bc-tessera-db5b6e23` with only Tessera reinstalled, non-editable,
provisioned by host-pinned admitted build actions on 2026-09-28: dl380g10
`c94b89b4e2ac`, sparky `d36bf663315b`, sparklina `13d94ab22f4d`. Each Spark
also has a `-tf516` sibling, copied from `pq-pb059953bc-tessera-db5b6e23-tf516`
with only Tessera reinstalled (sparky `07013de7488f`, sparklina
`e8cb68eab74e`). Each of those builds also ran the dependency-pin preflight
against this tree's resolver. The
`db5b6e23` interpreters (dl380g10 `18ee90816fc6`, sparky `7d203c3cdacb`,
sparklina `27b513d61205`; `-tf516` sparky `cb5f94eae9b2`, sparklina
`ddd47cb807ed`) came from `20bf5346` and `43da1c39-tf516`. Each build asserts the Tessera commit in `direct_url.json`
(distribution `tessera-quant`, not editable), the
contract, `export.py` and `grammar.py` digests, that `tessera.cached_unit`
defines `ReuseAuthority` and no PQ schema roster, that
`tessera.hessian_capture` names no canonical capture, that
`tessera.producer_authority` spells the option. The `43da1c39` interpreters (#675's
head, never a merged pin), the `cadc200c` ones, the
`pq-pb059953bc-tessera-20bf5346` ones (PQ #1541's test interpreter), and the
`20bf5346` interpreters (dl380g10 `68bdb80acd8d`, sparky `6940c8f1c592`,
sparklina `062be8b71f67`) and the `a3e83875` ones stay in place. Old interpreters remain untouched for running
sessions.

dl380g10's x86 interpreter descends from `pq881-pb461728e4` (Python 3.14,
CPU torch, no `base-shadow` and no `-tf516` sibling). Each build action's
request in CAS (`cas/requests/<key[:2]>/<key>.json`) carries the exact script
it ran, with its assertions.

**The GLM test modules need transformers 5.16 (PQ #1090).** On the Sparks,
the base interpreter takes transformers 5.6.0 from `pq-cu130`, and
`tests/test_glm5_next_streamed_forward_parity.py` skips at collection below
5.16 (`importorskip("transformers.models.glm5_next")`). Five modules import
from it and skip with it: `test_glm_campaign_streaming`,
`test_tessera_stack_group_cli`, `test_selected_snapshot_scope`,
`test_collector_source_release` and `test_streamed_capture_admission`. Until
2026-09-23 none of the six had run in an admitted test run.

The historical sibling `/home/rob/venvs/pq-pb059953bc-tessera-b40c93cb-tf516`
was the interpreter above with transformers 5.16.1, tokenizers 0.23.1 and
safetensors 0.8.0, the versions in the campaign's `prismaquant-tf516` venv.
Tessera, torch and every other package were the same, so
the pin check saw the same exact pin. Each pin move copied the previous pin's
`-tf516` sibling in the Spark build actions above; the `b40c93cb` siblings
descend from `83460680-tf516`, the `83460680` ones from `a21d74d8-tf516`, the `a21d74d8` ones from `a5f3b232-tf516`,
the `a5f3b232` ones from `38e96012-tf516`, the
`38e96012` ones from `db5b6e23-tf516`, the `db5b6e23` ones from `43da1c39-tf516`, the
`43da1c39` ones from `cadc200c-tf516`, the `cadc200c` ones from `20bf5346-tf516`, the `20bf5346` ones from `a3e83875-tf516`, the `a3e83875` ones from `f94929de-tf516`, and the `4c4ff1c2` ones from `09d6559d-tf516`. The original
transformers installations came from actions `fa510fbf5a02` (sparky) and
`29ec7048687b` (sparklina, 2026-09-25). dl380g10's interpreter of the base name is a
different base (`pq881`, Python 3.14, CPU torch).

Every session prints a `pq-test-environment:` line with the interpreter and
its torch, transformers and tessera-quant versions
(`tests/conftest.py`), so each shard's result names the transformers it ran
under.

The whole suite passes on this interpreter too. At `26683550bdbf`, 40 shards
on sparky collected and ran 12,040 tests: 11,821 passed, 216 skipped and 3
xfailed, and no skip names transformers (keys in PQ #1090's pull
request). So no test needs transformers 5.6.0. Whether this interpreter
replaces its base as the PrismaQuant test interpreter is a separate decision;
until then the base keeps running everything else.

The previous interpreter, `pq-pb461728e4-tessera-acf9eafa`, stays on sparky
and sparklina for work sealed against that pin.

**v32 -> v34 (2026-09-22).** The answer diff is five additions and no
removals. v33 (#568) publishes the `sm_121` fp4 activation-quantiser table as a
list of per-image attestations: the stock-image row is byte-identical to v32's,
and a second row for the `glm53-nope-sm121` serving image carries the same
rounding vectors. v34 (#579) attests the fused window GEMM
(`tessera::window_gemm_dense`) and mints four dense `sm_121` cells:
`TESSERA_BF16_K1` q1792 and `TESSERA_E4M3_K1` q1024, batch and decode, graded
`route_only` with `smoke.status: not_recorded`. The status-only evidence gate
does not refuse that grade, so this pin admits those two dense rungs on
`sm_121` as `backed_with_serve_flag` where the v32 pin answered
`unattested`/`no_cell`. `export.py` and `grammar.py` are byte-identical to the
v32 pin, so the legal domain is a re-transcription.

The history below describes the v32 pin (`cc739a55`, 2026-09-19).

It moves the contract from **v29** to **v32**, and the lane-eligibility schema
stays at **v10**: every bump in between is additive for a v10 reader. Four
admission facts move, and `TESSERA_DEV_PIN_ANSWER`'s diff is their review:

- **withdrawn (master-side, v30/v31):** all eight non-`E2M1_K2` dense cells
  -- the four `TESSERA_BF16_K1` rows on `sm_121` and `gfx1201` (which carried
  `recorded` evidence and were the only cells on the AMD platform) and the
  four `TESSERA_E4M3_K1` dense rows, resident and streamed (Tessera #538 and
  the A4 whole-weight retirement). Accepting this pin therefore admits
  STRICTLY LESS than v29 did on dense routes: `TESSERA_BF16_K1_R1792`
  answers `unattested`/`no_cell` everywhere again. The routed-MoE
  `recorded` pair (`TESSERA_E4M3_K1`, q1024) is byte-identical, so the
  status-only evidence gate admits the same scope it did at v29.
- **v32 (#560):** the routed `TESSERA_E2M1_K2` reader domain widens from the
  single rung `[896, 896]` to the full trellis domain `[128, 896]` step 128,
  and the two routed-MoE cells widen with it. The receipt is the seven-rung
  green load (retired-system action `a186d7bc6f1f…`). The cells stay `route_only` /
  `not_recorded`, so that widening is Rob's call under principle 9 (#198),
  flagged in the answer diff rather than decided by it.
- **D2/D2b (#562):** the unreceipted DENSE half of #560's widen is reverted
  (the dense `E2M1_K2` cells keep rung 896 only), and served KL receipts are
  scoped to the rung they measured -- the `q256` key this reader now parses
  and projects as `@q<rung>` in the answer's kl token.
- **A4 retirement:** the span-2 CUDA decoder is gone, so
  `native_extensions` (and this pin's `serving_native_extensions`
  transcription) drops the `tessera_nvfp4_` row and keeps the one
  window-GEMV row.

Nothing else moved: lane schema v10, the TP ceiling stays 2 on the same
receipt, the quantiser table is byte-identical, and `TESSERA_E4M3_K1`'s
family row is unchanged.

**Gated landing (PrismaQuant #760), executed.** The pin is repointed to
Tessera master's merge of #563 -- the head at which the #562/#563 union is
complete -- and the digest is the measured hash at that commit:

```
union contract sha256
3cb67d98b325abdfc1c11c16b6e2edb3dff915ba673dd941f6b0ed41a9c4df34
```

The union digest predicted while the gate was written (`712a15e4…`) went
stale: #563's rework resolved two master conflicts on its branch, so the
landed union bytes differ from the prediction. Verified by the `git
cat-file` command below. Tessera master has since advanced to contract v33
(#568); this pin deliberately does not chase it.

Re-check the exact commit:

```bash
git -C "$TS" cat-file -p b40c93cb73745097e57a1ba4cf5b9eee166c759a:src/tessera/serving/runtime_contract.json | sha256sum
```

No tag names this commit, so `version_is_release` remains `false`.

History worth keeping: this paragraph named `ba582d47` (Tessera #356,
2026-09-05, the `--priced-inputs` producer API) while the JSON beside it had
already moved to `387eda36` (Tessera #441) — regenerated prose that was not
regenerated. The commands below are the procedure; running them is what keeps
this section true.

**`version_is_release` is advisory.** Still required, still parsed, still
recorded, and still unable to be `true` over a PENDING commit — so it keeps
saying something true for an actual release. It gates nothing: a gate that
demanded it would re-impose the tag Rob just removed, and the immutability it
stood in for is now carried directly by the digest.

**Moving the pin is one reviewed commit** that resolves, together: `commit`,
`version` and `contract_sha256` in this file, and
`TESSERA_SERVING_RUNTIME_PINNED_VERSION` /
`TESSERA_SERVING_RUNTIME_PINNED_COMMIT` /
`TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256` in
`prismaquant/tessera_serving_pin_core.py`. The reader requires the file to
equal the constants, so neither half admits anything alone.

**A consequence, by design.** A developer checkout of Tessera that has moved
past the pin makes PrismaQuant's Tessera tests red: the installed contract is
not the pinned contract, and fail-closed is the whole point. The fix is
environmental — install Tessera at the pinned commit — never a check that reads
whatever is installed.

**`serving_native_extensions` names what the plugin LOADS, not what it
executes — and it is DERIVED, not asserted.** Tessera's serving plugin
JIT-builds a CUDA decoder and loads it as `tessera_nvfp4_<identity>.so`
(`tessera/serving/ext.py`), and §7.4's reproducibility contract keys KL
comparability on whether a lane's `.so` was resident in the serving process:
two KLs are comparable only across serves whose native-extension residency
matches. Since Tessera contract v7 the runtime publishes that itself, in
`native_extensions`, as four values a consumer can act on — the
`module_name_prefix` the JIT load path itself passes to `cpp_extension.load`,
the `filename_glob` that produces (there is no exact basename: the module name
carries a build-identity hash), `match`, the name of the RULE a gate
applies (`basename_fnmatch`), and `when_unavailable`, what a serve does when
the library is absent (per residency mode: the substitute decoder it keeps
running on, or that there is no serve at all).  The fourth is what lets a
manifest say "the Tessera decoder was expected and is missing" instead of
recording the same absent-basename list as a stack with no Tessera in it
(PrismaQuant #142).

The chain is **contract → pin → fingerprint, with a refusal at each link**:

* `tessera_runtime_contract.require_pin_native_extensions_match_contract`
  refuses a pin whose rows are not the pinned contract's table, in both
  directions — a library the contract publishes and the pin omits makes the
  fingerprint go quietly short, and a library the pin invents is a claim about
  a runtime that does not load it. `contract_answer` carries the table, so a
  Tessera commit that renames the library re-stales the dev pin with a
  field-level diff instead of widening silently.
* `tools/serve_fingerprint.py` is stdlib-only by construction — it runs
  *inside* the serving container from a bootstrapped snapshot of five tool
  files and no package data — so it cannot read either file at runtime and
  carries the same rows as a constant;
  `tests/test_tessera_serve_fingerprint.py` refuses any disagreement, and also
  refuses a tool whose PREDICATE stops being the rule the contract names.
* the member is required, so the JSON and `tessera_serving_pin_core.py`'s
  member set move in one commit, the same rule the release constants carry.

History worth keeping: until 2026-09-03 this field was a hand-written
`serving_extension_basenames` with nothing here able to refuse it on drift
(principle 14 read backwards), and it was already wrong by one character —
`"tessera_nvfp4"` where the load path's constant is `"tessera_nvfp4_"`. The
fingerprint also matched it with a bare substring search over the whole mapped
path, which answers yes for
`/root/.cache/torch_extensions/tessera_nvfp4_9f2c/unrelated.so` and is not the
runtime's predicate. RobTand/tessera#28 published the table; PrismaQuant #133
consumed it.

**`repository` is the reviewed identity of the runtime**, not a reachability
claim: nothing in this repository fetches it, and the pin is satisfied by the
contract bytes an installed Tessera packages, never by an origin.

**No wheel digest.** Gridbook's serving pin binds an exact reviewed wheel
SHA-256 because Gridbook is installed into a serving container from a published
archive. Tessera's plugin is installed from a source checkout
(`pip install --no-deps --no-build-isolation -e <tessera>`) and publishes no
wheel; asserting a digest for an archive that does not exist would be exactly
the hand-asserted claim principle 14 refuses. What it DOES bind, since
2026-09-04, is `contract_sha256` — the digest of the one Tessera artifact that
both exists and is read by a gate on this side. When Tessera publishes wheels, a
`wheel_sha256` member joins it here and in the reader in one reviewed commit.

---

## Pin schema v3: the serving code identity (#1561)

The reader accepts a second schema, `prismaquant.tessera_serving_runtime_pin.v3`,
which splits `commit` into three members. The tracked pin stays v2 until a
reviewed bump activates v3.

| Member | What it names | Who reads it |
|---|---|---|
| `producer_commit` | The Tessera the producer venv carries. It equals `TESSERA_DEV_PIN_COMMIT`, and it is the only member that names a venv. | `require_producer_repo_is_pinned`, the venv name |
| `serving_commit` | The Tessera the serve installs. `pin.commit` reads it. | People, and the serve recipe |
| `serving_source_sha256` | `tessera.serving.source_identity.serving_source_sha256()` of `serving_commit`: every source file in the package, algorithm `tessera.package_source.v1` (Tessera #678, contract v41). | The cell matcher and the `route.trace` gate |
| `contract_sha256` | Unchanged: the contract bytes every export and admission gate reads. | Every gate |

A v3 pin admits no PENDING sentinel. The module constants split to match:
`TESSERA_SERVING_RUNTIME_PINNED_COMMIT` is the serving commit, and
`TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT` and
`TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256` join it. The pin file
and the constants are still one reviewed change.

Under a v3 pin, a lane cell matches only if its `runtime.serving_source_sha256`
equals the pinned digest. A cell that names no code does not match. Every rank
of a traced serve must stamp the pinned digest in its trace header: a
different digest is refused, and an absent one is not verified. A v2 pin names
no digest, so neither check runs.

**Activating v3 needs a cell re-census.** No cell in contract v41 names its
code, so a v3 pin admits nothing until the cells are censused with
`tessera_commit` and `serving_source_sha256` stamped at `serving_commit`. The
same bump adds the code column to `contract_answer`, so the development pin's
answer is re-reviewed then. A code-only bump needs no contract re-take only
when the package's source files are unchanged; every pin bump so far changed
them.

---

## Split-pin legal-domain provenance (#1768; Refs #1549)

`DomainPins` also transcribes the separately reviewed v3 producer commit and
serving-source digest. These optional fields are omitted when absent, so the
tracked v2 `FROZEN_PINS` and its six-field serialized report stay unchanged.
`live_pins()` reads the split constants from their owner when the pinned
source digest is present; it does not infer them from the serving commit,
contract bytes or the provisioner's separate installed-package checksum.
`pin_drift()` compares the ordered union of frozen/live fields and reports an
absent value as null. A v2/v3 transition in either direction, or a change to
only one split identity, is drift rather than a silently ignored field or a
missing-key exception. A future activating review must transcribe both v3
identities into its frozen state; this change does not fabricate them for v2.

This metadata-report slice was deferred by #1574. At #1768 the v45
contract had 14 cells and none named its serving code; producer requalification,
`contract_answer`'s code-column review and a separately reviewed v3 pin remain
required. No cell promotion, new GPU/serving measurement or live pin change is
claimed by the CPU reader tests. The existing package-source matcher and
trace-header checks are unchanged.

## Moving the pin

Verified against `RobTand/tessera` master on 2026-09-29, at its merge of #730:

```
commit           b40c93cb73745097e57a1ba4cf5b9eee166c759a
contract_sha256  0869f326543374dbd26b75e1d736befed378280d9a5724c4f170bf398aefdbaa
versions.tessera 0.1.0
contract_version 45
lane schema      tessera.lane-eligibility.v10
```

Five values, two files, one commit — plus the same commit and digest in the
three places that copy them on purpose, each of which refuses on its own if it
is left behind: the development pin (`TESSERA_DEV_PIN_COMMIT` /
`TESSERA_DEV_PIN_CONTRACT_SHA256` in `prismaquant/tessera_runtime_contract.py`,
which `tools/resolve_tessera_dev_pin.py` reads as a literal, so it cannot be
derived), and `FROZEN_PINS` in `prismaquant/tessera_legal_domain.py`, whose
`pin_drift` is what forces the legal-domain re-audit on a pin move. The third
script below edits all of them; when the contract bytes do not move, that
script and this block are the whole code change. Resolve the new commit, digest and version
first — from one `git` object fetched from the canonical remote, so they name
the same tree and no local checkout is trusted:

```bash
TS=/home/rob/tmp/tessera-pin-probe-$$ && mkdir -p "$TS" && git -C "$TS" init -q
git -C "$TS" fetch -q https://github.com/RobTand/tessera master
SHA=$(git -C "$TS" rev-parse FETCH_HEAD)
BLOB="$SHA:src/tessera/serving/runtime_contract.json"
DIGEST=$(git -C "$TS" cat-file -p "$BLOB" | sha256sum | cut -d' ' -f1)
VER=$(git -C "$TS" cat-file -p "$BLOB" | python3 -c "import json,sys; print(json.load(sys.stdin)['versions']['tessera'])")
echo "$SHA $DIGEST $VER"
```

Then edit both halves in one commit — the JSON:

```bash
python3 - "$SHA" "$DIGEST" "$VER" <<'EDIT_JSON'
import json, sys, pathlib
sha, digest, ver = sys.argv[1:4]
p = pathlib.Path("prismaquant/tessera_runtime/tessera_serving_runtime_pin.json")
d = json.loads(p.read_text())
d["commit"], d["contract_sha256"], d["version"] = sha, digest, ver
p.write_text(json.dumps(d, indent=2) + "\n")
EDIT_JSON
```

...and the three reader constants, which the reader requires to EQUAL the pin:

```bash
python3 - "$SHA" "$DIGEST" "$VER" <<'EDIT_CONSTS'
import re, sys, pathlib
sha, digest, ver = sys.argv[1:4]
p = pathlib.Path("prismaquant/tessera_serving_pin_core.py")
s = p.read_text()
s = re.sub(r'TESSERA_SERVING_RUNTIME_PINNED_COMMIT = \(\n    "[^"]*"\n\)',
           'TESSERA_SERVING_RUNTIME_PINNED_COMMIT = (\n    "%s"\n)' % sha, s, count=1)
s = re.sub(r'TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256 = \(\n    "[^"]*"\n\)',
           'TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256 = (\n    "%s"\n)' % digest, s, count=1)
s = re.sub(r'TESSERA_SERVING_RUNTIME_PINNED_VERSION = "[^"]*"',
           'TESSERA_SERVING_RUNTIME_PINNED_VERSION = "%s"' % ver, s, count=1)
p.write_text(s)
EDIT_CONSTS
```

...and the development pin plus the legal domain's frozen copy, which name the
same object:

```bash
python3 - "$SHA" "$DIGEST" "$VER" <<'EDIT_COPIES'
import re, sys, pathlib
sha, digest, ver = sys.argv[1:4]
p = pathlib.Path("prismaquant/tessera_runtime_contract.py")
s = p.read_text()
s, a = re.subn(r'TESSERA_DEV_PIN_COMMIT = "[0-9a-f]{40}"',
               'TESSERA_DEV_PIN_COMMIT = "%s"' % sha, s, count=1)
s, b = re.subn(r'TESSERA_DEV_PIN_CONTRACT_SHA256 = \(\n    "[0-9a-f]{64}"\n\)',
               'TESSERA_DEV_PIN_CONTRACT_SHA256 = (\n    "%s"\n)' % digest, s, count=1)
assert (a, b) == (1, 1)
p.write_text(s)
p = pathlib.Path("prismaquant/tessera_legal_domain.py")
s = p.read_text()
head, sep, tail = s.partition("FROZEN_PINS = DomainPins(")
body, close, rest = tail.partition("\n)\n")
body = re.sub(r'"[0-9a-f]{40}"', '"%s"' % sha, body)
body = re.sub(r'"[0-9a-f]{64}"', '"%s"' % digest, body)
body = re.sub(r'serving_runtime_pinned_version="[^"]*"',
              'serving_runtime_pinned_version="%s"' % ver, body)
p.write_text(head + sep + body + close + rest)
EDIT_COPIES
```

A contract whose gate-read values moved also moves the reviewed admission
answer. Regenerate `prismaquant/tessera_runtime/reviewed_answer.json` with
`contract_answer` on the new bytes and review the data diff. Prose-only byte
drift leaves the development answer unchanged; the serving pin still binds
the exact reviewed bytes.
Hash `src/tessera/grammar.py` and `src/tessera/export.py` at the new commit
before touching `tessera_legal_domain.py`'s prose; new bytes there are a
re-measurement, not a re-transcription.

Every admitted test lane must check the INSTALLED Tessera against
`TESSERA_DEV_PIN_COMMIT` before pytest runs (`tools/resolve_tessera_dev_pin.py`), so a pin move also needs one new sibling interpreter per
lane, named `pq-<lane>-tessera-<short commit>`, installed from a git commit and
never re-pinned in place: bundle the commit into `/mnt/shared/tessera-pins/`,
then on each box clone the bundle and `pip install --no-deps
--no-build-isolation git+file://<clone>@<commit>`. For the `-tessera-4c384e60`
interpreters that was one bundle plus three builds (dl380g10, sparky,
sparklina), 72-211 s each as admitted jobs.

Use a fleet interpreter provisioned at the reviewed pin, then run CPU
verification as an admitted Flux job (4 CPUs, 8 GB, one native thread per
worker) whose `argv` is:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q -n 4 \
  tests/test_tessera_serving_pin.py tests/test_tessera_lane_v6.py \
  tests/test_tessera_lane_admission.py tests/test_tessera_export_lane.py
```

**A moved contract is a re-review, not a bump.** The development pin
(`TESSERA_DEV_PIN_COMMIT` / `TESSERA_DEV_PIN_CONTRACT_SHA256` in
`prismaquant/tessera_runtime_contract.py`, plus the reviewed answer data) names
the SAME Tessera object, and `tests/test_tessera_serving_pin.py` refuses a
drift between the two. So moving the serving pin means regenerating the
dev-pin answer in the same commit, and the git diff of that data IS the
review: it shows every value an admission gate decides on, including each
cell's `evidence` block. That is the mechanism which keeps promoting a
`routed_moe` cell a human decision under principle 9, rather than a
consequence of Tessera merging a PR.

**Tests whose content is "the pin refuses everything" are spent.** The
2026-09-04 commit deleted `tests/test_tessera_release_pin_flip.py` (its whole
subject was a tag that no longer gates anything) and inverted the four
PENDING-asserting tests in `test_tessera_lane_admission.py`,
`test_tessera_export_lane.py`, `test_tessera_formats.py` and
`test_tessera_contract_v4.py`. What replaced them asserts the property the tag
stood in for: an exact commit, the installed contract's digest, and a refusal
for any other Tessera.
