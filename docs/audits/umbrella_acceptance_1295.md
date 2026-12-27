# Umbrella acceptance record — #1295 / #2768

**Verdict: pending, not accepted.** This is acceptance documentation, not a consolidation implementation or a campaign request. Inspection is bound to checkout revision `90e072d27a1f451fc0b91943490621d3253741dd`; supplied inspected main is `6d8288adc94b3c4b624c143ed372fb6513f32784`. References below are repository-relative current source/test definitions unless explicitly historical. Rob's delivered dispositions are retained; they are not inferred from this document's tests.

Evidence classes are deliberately separate: **source inspection** establishes mechanisms; **test-source coverage** establishes assertions that exist, not passing results; **observed runs** below establish only their executed checks; **historical delivery reports** retain their own source/environment identities and are not relabelled as current results. **Unavailable evidence** is not a pass or proof of failure. Documentary checks cannot authenticate receipts or prove semantic completeness: source and provenance claims require reviewer inspection.

## Acceptance matrix

| Child | Outcome | Source | Verification | Status | Limitations |
| --- | --- | --- | --- | --- | --- |
| #1292 | Exposed-wait ledger/report and derived power-band wait bound | `prismaquant/io_spans.py` | Test-source coverage: `tests/test_exposed_wait_1292.py`; child-specific tests not run here | Delivered — Rob's status retained | Measured host/power sampling is not proof of kernel inactivity or a genuine pilot result. |
| #1293 | Verified pilot/counter/result binding and fanout prerequisite | `prismaquant/joint_dispatch_pilot.py`, `tools/dispatch_joint_quanta.py`, `prismaquant/calibration_capture_cache.py` | `tests/test_pilot_verified_result_1293.py`, `tests/test_pilot_counter_reference_1293.py`; historical CPU reports only, no genuine GPU receipt available | Blocked / not accepted | Source/lifetime qualification and genuine full-shape plus matched before/after evidence remain owed under #2767/#2836/#2837. |
| #1294 | Shared budgeted IO engine and thread-site freeze | `prismaquant/io_engine.py` | `tests/test_io_engine.py`, `tests/test_io_site_freeze.py`; test-source coverage; test evidence for the observed guard run below is not child-specific qualification; engine suite not run here | Delivered — Rob's status retained | Freeze controls additions, not eradication of all historical sites; no loader migration reopened. |
| #1299 | Shared telemetry readers and tool sampling | `prismaquant/io_spans.py` | `tests/test_telemetry_readers_1299.py`, `tests/test_telemetry_tools_1299.py`; test-source coverage, not run here | Delivered — Rob's status retained | Controlled reader fixtures do not prove production telemetry/performance. |
| #1300 | Shared JSON/contract validation primitives | `prismaquant/schemas.py` | `tests/test_contract_checks_1300.py`; test-source coverage, not run here | Delivered — Rob's status retained | Caller-selected schema/refusal contracts remain distinct. |
| #1301 | Digest, profile and framing owners | `prismaquant/digests.py` | `tests/test_digest_profiles_1301.py`, `tests/test_duplication_baseline.py`. See the historical receipts below. | Incomplete / pending at inspection | The inventory guard alone cannot prove byte identity or replay. |
| #1302 | Shared functions and the historical extension contract | `prismaquant/io_spans.py` | `tests/test_function_pairs_1302.py` was not run here. The extension test retired with its module. | Delivered — Rob's status retained | Twelve `probe_inventory` rows intentionally propagate declared profile failures. |
| #1303 | Shared numerical/container/name owners and bounded later migrations | `prismaquant/source_read_plan.py`, `prismaquant/kl_fisher.py`, `prismaquant/qnames.py` | `tests/test_container_qname_owner_1303.py`, `tests/test_kl_fisher.py`; historical delivery reports, not run here | Incomplete / pending | Non-exhaustive census and residual semantic families require dispositions and compatibility evidence. |
| #1304 | Lane-independent owners and retired-codebook refusals | `prismaquant/format_registry.py`, `prismaquant/schemas.py`, `prismaquant/footprint.py`, `prismaquant/moe_imatrix.py` | `tests/test_retired_codebook_refusals_1304.py`, `tests/test_allocator_output_pin_1304.py`, `tests/test_lane_independent_moves_1304.py`; test-source coverage, not run here | Delivered — Rob's status retained | Protected live format behavior and explicit retirement refusals remain; no codebook revival or GPU claim. |

The loader in `prismaquant/production_weight_cache.py`, the exposed-wait reporter and the PR #2238 admission guard predate this review. The earlier T4 qualification tool is absent from this checkout.

## Digest consolidation (#1301)

`docs/audits/digest_site_census_pq1301_2026-10-04.json` explicitly makes `refresh_2540` supersede earlier top-level fields. Earlier totals remain historical: original 485 gated scopes, 501 rows including 16 owner rows; later top-level 334 remaining scopes after recorded slices. These are not today's backlog. The refresh source `30b6231df000726beda55fb6706e641a5cb2ccb0` records **304 gated scopes and 420 individual calls**, with 320 scanned scopes including owner implementations. Its call families are 213 hashlib and 207 sorted-JSON; 16 owner calls are included. Its separate supplemental 275 calls and singleton contract cohorts are not extra gated scopes.

The current `tests/fixtures/duplication_baseline.json` lists 30 scopes, including 22 hashlib and 8 sorted-JSON scopes.
The later `docs/audits/digest_closure_audit_2544.json` records closure of #1301 and #2544. The matrix preserves the earlier inspection verdict.
Removed scopes do not prove completed digest migrations.
`tools/duplication_inventory.py` recognizes selected hashlib and literal sort_keys forms.
Its scope counts do not prove complete call or profile coverage.

`prismaquant/digests.py` owns JSON profiles, checkpoint streaming, source framing, byte and text hashes, rosters, file reads and publication recipes. Preserve the exact input bytes, order, encoding, framing and refusal behavior of each consumer. A shared SHA-256 algorithm alone cannot establish identity.

The historical reports `docs/design/digest_census_stream_2079.md` and `docs/design/digest_census_publisher_2087.md` describe 18 byte or error outcomes and 19 publisher outcomes. `docs/design/digest_legacy_nul_source_1774.md` records an ambiguous input. `docs/design/digest_spaced_json_1884.md` separates 40 verified routes from 18 residual calls. The export test for #1599 retired with its lane. `tests/test_digest_profiles_1301.py` checks selected consumers against frozen results and refusals.

The seven-site review tracked four consumers separately from the seven census-union scopes.

- `prismaquant/kl_fisher.py`: global-row seed uses an ASCII domain-tagged string, raw SHA-256 first eight bytes interpreted little-endian; legacy row-local RNG remains separate.
- `tools/band_serial_handoff_live_pair.py`: raw SHA-256 of the fixed head label repeated into a 4096-byte head, distinct from the hex hash of that resulting payload.
- The former campaign sampler converted a hexadecimal digest to four big-endian 64-bit fractions. The campaign pricing path has since been retired.
- `prismaquant/dev_mode.py`: long display values use sorted, default-spaced ASCII/lax JSON with `default=repr`, falling back to repr/text bytes on encoding refusal and displaying a truncated hex digest. This is display behavior, not an artifact admission identity.

The original bootstrap and two sample-parallel activation-priority sites are historical evidence. The bootstrap used raw SHA-256 bytes. Activation priority used eight BLAKE2b bytes and little-endian words. `prismaquant/digests.py` now provides `bytes_sha256digest` and `diagnostic_json_bytes`. Inspection alone cannot establish original freeze or replay admission.

The inspection recorded these owners and **unmet** acceptance criteria.

| Existing owner | Criterion still required for closure; no competing implementation authorized here |
| --- | --- |
| #2649/#2660/#2662/#2663 seven-site leaf; #2841 freeze reconciliation | Admit the original source-bound freeze and old outcomes through the existing freeze owner, accounting explicitly for four live consumers and three archived originals; establish original replay/admission rather than replacing it with new goldens. |
| #2842 existing recipe owner | After freeze admission, supply the three exact stdlib-only raw SHA-256, parameterized raw BLAKE2b and repr-JSON contracts, preserving bytes/refusals. Missing capabilities are not authorization to implement them here. |
| #2843 existing routing/integration owner | Complete live routing, reconcile all seven existing dispositions and verify final integration with admitted old outcomes; do not infer retirement from missing paths. |
| #2648 framing | Reconcile exact length/NUL framing and caller ordering/refusals with retained old identity evidence. |
| #2646 byte hashes | Establish byte/text/raw-result distinctions, exact input construction and consumer parity for the owned slice. |
| #2638 tensor identities | Preserve bounded tensor acquisition, dtype/layout/bytes and identity/refusal semantics, with consumer evidence. |
| #2637 guarded reads | Preserve descriptor/read-window/stat/error ordering and substantiate retained identities with accessible receipts. |
| #2636 calibration reads; #2635 shipcard reads | Reconcile exact acquisition/read/publication boundaries and old digest/refusal outcomes in each owned slice. |
| #2630/#2629/#2628/#2627/#2626 tool consumers | Prove actual tool input construction, standalone imports, profiles and failures, not just generic owner goldens/source routing. |
| #2650/#2651 JSON contracts | Reconcile exact direct/normalized profiles, sorting/escaping/nonfinite/fallback settings and exception ordering under their existing contracts. |
| #2751 prepare-I/O failures | Resolve and revalidate the already-owned prepare-I/O failures; guard success is not evidence that this consumer suite passed. |
| #2544 final closure audit | Produce current exact-call/profile dispositions, reconcile moved/retired/new scopes and supplemental calls, link compatible retained evidence, and show logical duplication exhausted or explicitly justified without flattening protected contracts. |

These are closure gates, not claims that every listed owner has delivered nothing. The #2637 census annotation reports 330 passed and six CUDA-gated skips, operation `995fc9a2695ff05fad85da77b952de0b38ec6bcc3cf7adeefb8365ad8571c9de`. Its retained evidence was unavailable in this Work Package (evidence service: operation has no retained test evidence). It is a **historical reported receipt, not independently verified** here. Other delivery action references above were not retrieved/authenticated here either. A receipt's textual presence and a shrinking baseline cannot close #1301.

## Domain numerics (#1303)

`docs/design/domain_numerics_census_1303_20261002.md` is explicitly **non-exhaustive**. `docs/ARCHITECTURE.md` around lines 2575–2627 records subsequent header, constant and grammar migrations but retains residual families. Current source supersedes stale remaining-reader descriptions. Disposition below concerns the stated semantic boundary, not acceptance of the whole child.

| Family | Disposition | Current source and exact numerical/acquisition/refusal boundary |
| --- | --- | --- |
| Header grammar and migrated readers | delegated | `prismaquant/source_read_plan.py` owns bounded safetensors prefix/header grammar. `prismaquant/model_profiles/validate.py` and `tools/chain_roll_bench.py` now delegate parsing; `prismaquant/shipcard.py` and `prismaquant/export_structure.py` delegate portions including decoded-length diagnostics. Acquisition, stat checks, body reads, hashing, metadata policy and contextual refusals remain caller-owned. Valid-header parity is not parity of every corrupt-file diagnostic. |
| Index resolution / shard enumeration / export verification | still owed | `prismaquant/source_read_plan.py` resolves sorted unique index weight_map shard values or single model.safetensors and attributes tensors from actual headers. `prismaquant/source_prefetch.py` validates a dict, stringifies names, resolves paths and returns an empty list if no source exists, without reading headers. Strict `prismaquant/export_structure.py` verification has body/structure obligations. Shared header grammar does not equate fallback, collision, traversal, acquisition or refusal policies. #1303 still owes exact equivalence partitions or justified retained contracts. |
| RTN screening ties versus activation ties | intentionally different | `prismaquant/build_rtn_cache.py` E2M1 midpoint comparisons choose lower magnitude at equality; `prismaquant/nvfp4_activation_contract.py` defines activation-contract ties-to-even. Common constants do not authorize replacing the screening rule. `prismaquant/kernels/nvfp4_fused.py` also requires separate device/compiler qualification. |
| RTN FP8 and legacy/dynamic activation | intentionally different | Current `prismaquant/build_rtn_cache.py` widens FP16 intermediates to FP32 and casts back; FP32/BF16 retain the historical recipe. Do not repeat the old FP16 NaN finding as a current regression. `prismaquant/fp8_dynamic.py` weight versus per-token activation scaling, signed-zero and dtype/cast boundaries differ. Legacy FP8 behavior remains protected, not silently replaced by dynamic QDQ. |
| MX scales / repeated 448 | intentionally different | `prismaquant/mx_formats.py` block UE8M0/power-of-two scale admissibility differs from dynamic FP8 and activation scale policies in `prismaquant/fp8_dynamic.py` and `prismaquant/nvfp4_activation_contract.py`. Repeated 448 rails do not imply duplicate scale arithmetic: quotient rounding can make naive ceil(log2(amax/448)) inadmissible. Preserve MXFP4/MXFP8 format-specific behavior. |
| Layer grammar / per-model anchored translation | still owed | `prismaquant/qnames.py` owns demonstrated equivalent grammars; `prismaquant/streaming_initialization.py` delegates prefix extraction. Greedy Unicode-digit LAYER_QNAME requiring a preceding dot differs from first-complete dotted-component selection. This does not establish equivalence to `prismaquant/cost_streaming.py` or anchored model-key translation in `prismaquant/model_profiles/deepseek_v4.py`. #1303 owes per-family input-language/refusal and mapping dispositions, not a universal regex substitution. |
| Forward-KL common expression | delegated | `prismaquant/kl_fisher.py` shares exp/subtract/multiply/vocabulary reduction; teacher acquisition, FP32 log-softmax, transfer/regrouping, batching, token/window normalization, refusals and restoration stay with consumers such as `prismaquant/kl_measurement.py`. |
| Device and vendored numeric contracts | intentionally different | `prismaquant/glm_mtp.py` FP32 fused norm/cast placement and model-specific vendored/generated implementations are not automatically equivalent. Preserve device-kernel and vendored provenance/precision contracts pending qualified comparison. |

The header checks include `tests/test_safetensors_reader_owner.py` and `tests/test_safetensors_prefix_diagnostics_2172.py`. Other sources include `tests/test_container_qname_owner_1303.py`, `tests/test_qname_grammar_1780.py`, `tests/test_build_rtn_cache.py`, `tests/test_fp8_dynamic_native_parity.py`, `tests/test_mxfp8_ue8m0.py` and `tests/test_kl_fisher.py`. They cover selected cases. `docs/design/qname_grammar_1780.md` reports CLI parity after path, digest and timing normalization. The census reports 74 reconciled #2099 cases. This review did not retrieve the external receipts or run new numerical or GPU checks.

**Unmet #1303 criteria:** refresh the non-exhaustive census against later deliveries; disposition every residual index/shard, rounding/scale and model-grammar contract with exact input/acquisition/refusal/numerical boundaries; provide actual consumer compatibility evidence for claimed equivalences and justified retentions. Intentionally different contracts are not bugs to flatten. Existing bounded receipts do not prove semantic exhaustion or parent completion. No numerical rewrite is initiated here.

## W1 pilot verdict (#1293)

The paired original acceptance owner is **#2767**. Its [public stop record](https://github.com/RobTand/prismaquant/issues/2767#issuecomment-6361951894) positively records **externally blocked**, not accepted or completed. The [#1293 recorded status](https://github.com/RobTand/prismaquant/issues/1293#issuecomment-6363482741) says no genuine pilot, no matched receipts and no GPU execution in that stopped package. These are supplied public status records, not newly authenticated execution receipts. No separate W1 final report was available; absence of that report is distinct from the positively recorded blocked disposition.

`docs/results/2026-10-02_pilot_sdk4_consumer.md` and `docs/results/2026-10-02_pilot_counter_reference.md` establish CPU prerequisites only. SDK4 reports selected-result/source/request binding controls, including historical 111-case pre-full-selection results, with controlled GPU numerical/power/wait doubles. Its earlier failed provisioning/control attempts remain failed evidence and its source variants are not interchangeable. The external report files/action receipts were not independently fetched here. `tests/test_pilot_verified_result_1293.py`, `tests/test_pilot_counter_reference_1293.py` and `tests/test_joint_dispatch_pilot.py` cover sealed references, substituted bytes/attempts and invalid fanout bindings; test definitions and CPU controls are **not GPU qualification**.

`tools/dispatch_joint_quanta.py` has the fanout guard; it is not work to rebuild. `prismaquant/calibration_capture_cache.py` still refuses original material GPU loads/transfers without qualification, and refuses automatic capture without an enforced immutable source provider. Descriptor/seal/stat validation alone does not establish source-generation identity or lifetime enforcement. No override or weakening is authorized.

Outstanding acceptance remains under existing owners:

- **#2767** retains the original paired acceptance reconciliation, including source/lifetime qualification and an evidence-bound verdict.
- **#2836** owns the existing campaign lane's genuine **full-shape** #1293 follow-up: qualified source and lifetime, sealed inputs and row geometry, resource approval, actual GPU execution, counters/power/exposed-wait telemetry and attributable driver/result receipts. Synthetic or CPU-only evidence cannot substitute.
- **#2837** owns matched #1291 **before-refusal / after-admission** on the same qualified inputs and genuine driver receipts, with genuine-receipt controls; admission guard existence alone is insufficient.

No new campaign, GPU test, duplicate ticket or request for resources is made here. #1293 remains blocked/not accepted until those owners supply the missing evidence.

## Parent verdict and authority

**#1295 remains pending on #1293, #1301 and #1303.** Preserve delivered #1292/#1294/#1299/#1300/#1302/#1304. The exact unmet gates are genuine source/lifetime-qualified full-shape and matched-execution W1 evidence; current exact-call/profile digest closure including the existing seven-site freeze/recipe/routing and #2544 audit; and complete semantic numerics dispositions with consumer compatibility evidence. A closed issue, receipt-shaped text, shrinking inventory or documentary test success is not enough.

TrustLadder owns **issue transitions and publication**. This record recommends no completion, performs neither, and authorizes no child implementation. No GPU tests ran here; CPU documentary and freeze/duplication guards are not GPU qualification, child-specific identity/numerical compatibility, production performance or universal consolidation evidence.

### Verification provenance

Implementation verification ran `python -m pytest tests/test_umbrella_acceptance_2768.py tests/test_io_site_freeze.py tests/test_duplication_baseline.py -q --basetemp="$TMPDIR/pytest"`. The first run had one documentary wording failure (#1294's verification cell did not explicitly label its test evidence) and 12 passes. That cell was clarified; no tests or mechanisms changed.

[Test evidence {"artifacts":{"stderr":{"digest":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","size":0},"stdout":{"digest":"5b00545f503e9a2cc432fef1fd5c1bacace738c48d542100acfe7b8df528d090","size":2802}},"operation":"20d59ff08c34fafb25baa321f95c787efba8c07e4e98e751259a10e9e71d599c","receipt":"20ec8712da1d76b7de2a3ddb20d259e7e89d5275941aacba2a258513807f7575"}]

The repeated command passed **13 tests** (four documentary checks plus nine CPU guards), exit 0, in 85.09 seconds. Retained stdout was inspected. No GPU tests ran and child-specific compatibility suites were not run. This result validates documentary structure and the existing guards, not the acceptance claims themselves.

[Test evidence {"artifacts":{"stderr":{"digest":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","size":0},"stdout":{"digest":"6b704c5c281dc27bea7ac49ac3ab232ddf18b5467b7ccad2c7f7fde39c6eacad","size":280}},"operation":"5fa85e22e511c4e0ddcbd389b40e73b8cddf3129da4c587a0a60feb0c773f72d","receipt":"388f2856459d0ee8625c86c71b02a0f2913300d0383df65ec7babf29e80d7389"}]

Research reported four documentary failures caused by the then-missing record, not collection/import/setup failures, and nine passing CPU guards. Retained stdout for both was inspected during research. These supplied historical diagnostic runs do not establish child acceptance:

[Test evidence {"artifacts":{"stderr":{"digest":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","size":0},"stdout":{"digest":"f1957553e4e5d8081e196559e82be88eb7a0f149503939219abd69428199e2c2","size":5485}},"operation":"e4009398abd7e57c2546f3c5d388db1328820d568de7877cd1fb145b3c76aec7","receipt":"3693cfb348e01ebb0e609c29a78ccd238acc6ed88196d39f34a63fa3569f3fb8"}]
[Test evidence {"artifacts":{"stderr":{"digest":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","size":0},"stdout":{"digest":"6fd4abef0950e062869ae972de0e5c8b8b6955ef5ecde681ca771b246d6243a6","size":269}},"operation":"6de44e6b72a0f9f4d038a979c3543a042c5626f2fbea2a13efcce3c590628d58","receipt":"ff5cc29bdecd9d636f059e4f5922497d8af33139e9d41b4ddea4dc3f0a954abe"}]
