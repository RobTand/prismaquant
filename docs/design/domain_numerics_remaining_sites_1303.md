# Current domain-numeric census (#1303)

Refs #2916 and #3010. This is a source census, not a new #2768 acceptance record.
The [dated census](domain_numerics_census_1303_20261002.md) retains its historical
scope and results. The [umbrella audit](../audits/umbrella_acceptance_1295.md)
and the [architecture record](../ARCHITECTURE.md) distinguish shared code from
contracts that must stay separate. Use current calls, not the older lists of
remaining readers. For example, the architecture record at line 249 records
the deletion of `tools/stage_fed_demonstration.py`.

The issue reports that W1/W2 and the PR2224 follow-ups landed. The local
material does not map those labels to specific symbols. The tables verify
current delegates and owners without assigning them to those labels. The
unrelated #1293 W1 pilot is not evidence for this census.

## Method and limits

No separate C1/C2 draft or exact C1 column schema was available in the local
material. The original column names, order, and disposition vocabulary are
unverified. The tables reconstruct a single schema from the dated per-site
record, the architecture record, the umbrella audit, and current source.

**Owner** means the site supplies the stated contract. **Delegate** means it
uses that owner only for the stated part. **Retain** means the site has a
separate contract. **Candidate** means a possible shared part needs more
evidence. **Exclude** means the site is not another live owner of that contract.
A site can delegate one part and retain the rest.

The live search covers `.py` files under `prismaquant/`, `tools/`,
`calib-study/`, and `research-alloc/`. The file search found no Python files
under `research-alloc/`. The review uses selected text searches and reads at
named sites. For RMSNorm it checks norm names, epsilon, reciprocal square
roots, square-and-mean forms, and their consumers. It follows local aliases, dense/MoE imports, profile registration,
HF auto-class registration and config shims, module-name injection, the
`module.kv_norm` pool helper, and hub-kernel decorators. Other families include
local imports in functions, regex aliases, and staged header callbacks. It does
not resolve every dynamically constructed name or trace any runtime dispatch.

Vendored Python under `prismaquant/vendored/` stays in the search but has a
separate source class. Generated modeling files can execute. Modular source
copies supply lineage, not additional consumers on the inspected routes.
`tests/` supplies selected references, not live census sites. The review does
not count archive or retired-code references, generated reports, data or
checkpoint files, external packages or kernels, or code outside the roots as
live sites. Documentation supplies history and locators, not runtime evidence.

The cited reads showed no read failures. There was no full-tree read-failure
inventory. Some exploratory match lists had caps. The review used narrower
queries for cited sites and does not use capped output to prove absence. It did
not run a Python parser, import the models, or scan runtime objects. Parse and
runtime results are therefore unavailable, not zero-failure results. Literal
searches can miss split expressions, other spellings, or dynamic references.

## Safetensors headers and index/shard enumeration

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`source_read_plan.py:176–226`](../../prismaquant/source_read_plan.py#L176-L226) | `safetensors_prefix_length`, `safetensors_header_length`, and `read_safetensors_header` | First-party | The prefix must be exactly eight bytes. The unsigned little-endian length must be positive and fit the cap and file extent. The header reader returns an ordinary JSON object, payload base, and file size. It checks the staged range before decoding. | Owner | The owner accepts caller refusal text or a decoded-length message factory. It does not verify tensor data. |
| [`calibration_data.py:29–60`](../../prismaquant/calibration_data.py#L29-L60); [`layer_streaming.py:1710–1745`](../../prismaquant/layer_streaming.py#L1710-L1745) | `_decode_calibration_buffer` and `_advise_consumed_safetensors_pages` use the prefix owner | First-party | Calibration keeps whole-buffer input, provenance and its two prefix refusal texts. Page release keeps `pread`, the file-size fence, selected spans and page advice. | Delegate | The shared length rule does not share acquisition, parsing or page policy. |
| [`residency_shard_reader.py:168–195`](../../prismaquant/residency_shard_reader.py#L168-L195); [`:378–407`](../../prismaquant/residency_shard_reader.py#L378-L407) | `_read_shard_header` and staged reader `_parse` use the prefix owner | First-party | The direct path fences a file descriptor. The staged path uses resolver bytes and its own short-header checks. | Delegate | No change to residency or staged-range policy follows from the shared prefix. |
| [`shipcard.py:738–773`](../../prismaquant/shipcard.py#L738-L773); [`export_structure.py:26–57`](../../prismaquant/export_structure.py#L26-L57) | `_verify_open_safetensors_fd` and `_read_metadata` use the prefix owner | First-party | Shipcard keeps exact reads and content hashes. Export structure keeps regular-file and stat fences, metadata-only reads, and a separate unprefixed index size limit. Both keep decoded-length diagnostics. | Delegate | A shared prefix does not imply shared structure or content verification. |
| [`model_profiles/validate.py:327`](../../prismaquant/model_profiles/validate.py#L327); [`tools/chain_roll_bench.py:117–130`](../../tools/chain_roll_bench.py#L117-L130) | `_safetensors_header` and `_safetensors_spans` use the header owner. Other readers include footprint, autoscale, pipeline, streaming, and `tools/tp2_budget_plan.py`. | First-party and tool | The validator returns the header. The tool imports the reader when it builds spans and keeps its span merging. The bounded prefix now rejects short or corrupt prefixes before JSON parsing. | Delegate | [`test_container_qname_owner_1303.py`](../../tests/test_container_qname_owner_1303.py) checks selected valid results and named refusals. |
| [`source_read_plan.py:283–318`](../../prismaquant/source_read_plan.py#L283-L318); [`source_prefetch.py:29–42`](../../prismaquant/source_prefetch.py#L29-L42) | `read_artifact_shard_headers` and `read_artifact_header` serve artifact inspection. `_unique_safetensor_shards` serves `prefetch_safetensors_checkpoint`. | First-party | Artifact inspection reads sorted unique index shard values or `model.safetensors`. It takes names from actual headers and updates the merged map in order. Prefetch requires a dict, stringifies values, resolves paths, and returns an empty list without a source. It reads no headers at this step. | Candidate | Compare input validation, fallback, collisions and path resolution before sharing enumeration. |
| [`export_structure.py:60–153`](../../prismaquant/export_structure.py#L60-L153) | `_read_index` and `verify_export_structure` serve strict export checks | First-party | The index must name a nonempty map and shard basenames. Verification checks the exact roster, tensor spans, unique indexed placement and optional byte totals. It checks metadata and file extents, not tensor payload reads or hashes. A dangling index does not select the single-file fallback. | Retain | Do not substitute the prefetch or artifact inventory for strict verification. |

## QName and layer grammar

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`qnames.py:11–15`](../../prismaquant/qnames.py#L11-L15) | `LAYER_QNAME` serves `joint_cost_read_schedule` and `joint_layer_quanta`. `DOTTED_LAYER_QNAME` serves `capture_layer_chain`, `export_native_compressed`, `tessera_campaign`, `compare_joint_layer_gate`, and `pq_block_trial`. | First-party and tool | The legacy roster match is greedy. It requires a preceding dot and permits a trailing dot or end of string. Both use Unicode decimal digits. The dotted search returns the first complete `.layers.N.` component. | Owner | Consumers still control ambiguity, exact names and refusals. |
| [`streaming_initialization.py:39–42`](../../prismaquant/streaming_initialization.py#L39-L42) | `_prefix_layer_index` serves the initialization and prefix inventories in that file | First-party | A full match requires the supplied literal prefix, Unicode decimal digits, a dot and a nonempty suffix. A miss returns `None`. | Owner | This is in-file sharing, not delegation to the legacy roster regex. |
| [`measure_quant_cost.py:61`](../../prismaquant/measure_quant_cost.py#L61); [`:96–133`](../../prismaquant/measure_quant_cost.py#L96-L133) | `_PER_EXPERT_NAME_RE` serves expert-name decomposition and grouping | First-party | The anchored grammar splits an expert path, decimal expert index and a single non-dot leaf. | Owner | The container/qname test checks selected expert and prefix results. |
| [`cost_streaming.py:91–105`](../../prismaquant/cost_streaming.py#L91-L105) | `StreamedCausalLM.layer_index_for_qname` serves streamed cost pinning and grouping | First-party | The match starts at the configured literal prefix, uses ASCII digits, and accepts dot or end. The caller rejects indices outside the decoder or source layer set. | Retain | This language and its refusals differ from the initialization and roster rules. |
| [`model_profiles/deepseek_v4.py:168–237`](../../prismaquant/model_profiles/deepseek_v4.py#L168-L237) | The DeepSeek-V4 profile translates local checkpoint keys for the probe model | First-party | Anchored `layers.N.<leaf>` parsing selects checkpoint translations. Expert `w1/w2/w3` map to gate/down/up. Other branches map norm and compressor keys, or give no mapping. | Retain | A similar digit group does not make model-key translation a generic layer lookup. |

## Forward KL

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`kl_fisher.py:25–33`](../../prismaquant/kl_fisher.py#L25-L33) | `forward_kl_per_token` serves the callers below | First-party | Inputs are log probabilities. The owner exponentiates the teacher, subtracts student log probabilities from teacher log probabilities, multiplies and sums over vocabulary. It adds no cast, log-softmax or final mean. | Owner | Broadcast and dtype follow the expression. |
| [`expert_empirical_cost.py:221`](../../prismaquant/expert_empirical_cost.py#L221), [`:496`](../../prismaquant/expert_empirical_cost.py#L496), [`:1220`](../../prismaquant/expert_empirical_cost.py#L1220) | Packed `_unit_kl`, `_unpacked_unit_kl`, and forked expert-cost windows | First-party | Callers keep FP32 log-softmax, teacher transfer, batch and window pairing, token/window reductions and weight restoration. | Delegate | [`test_forward_kl_owner_1303.py`](../../tests/test_forward_kl_owner_1303.py) has selected raw-bit and routing checks. |
| [`kl_measurement.py:763–826`](../../prismaquant/kl_measurement.py#L763-L826) | `_replay_lane_kl_totals` uses the KL owner | First-party | Replay controls teacher scope and regrouping, row-count refusals, lane broadcast, and position mean followed by row sum. | Delegate | [`test_lane_forward_kl_owner_1303.py`](../../tests/test_lane_forward_kl_owner_1303.py) covers selected replay behavior. |
| [`build_rtn_cache.py:429–432`](../../prismaquant/build_rtn_cache.py#L429-L432); [`emu_forward_kl._KLAccumulator`](../../prismaquant/emu_forward_kl.py#L234) | `kl_divergence` and `_KLAccumulator` use the KL owner | First-party | The RTN metric widens student log probabilities and takes a mean. The accumulator keeps its position/confidence selections and normalization. | Delegate | These are caller policies, not part of the shared expression. |
| [`tools/measure_vllm_full_kl.py:726–761`](../../tools/measure_vllm_full_kl.py#L726-L761) | `_student` uses the KL owner for full-vocabulary final scoring | Tool | The caller prepares teacher floats, acquires student log probabilities, refuses nonfinite results and summarizes per-sample values. The separate all-position route does not use this call. | Delegate | Source evidence only. No served tool run. |

## E2M1

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`format_grids._E2M1_POSITIVE`](../../prismaquant/format_grids.py#L10) and [`nvfp4_activation_contract.E2M1_MIDPOINTS`](../../prismaquant/nvfp4_activation_contract.py#L608) | `_E2M1_POSITIVE` and `E2M1_MIDPOINTS` supply magnitudes and boundaries. Consumers include the scalar and batched functions in `native_render_codec`, `format_registry`, `mxfp4_widen`, and the Torch helpers in `kernels/nvfp4_fused.py`. | First-party | Eight nonnegative magnitudes define fifteen distinct values but sixteen sign/magnitude wire codes, with negative zero. The activation contract uses ties-to-even, not a general rule for every consumer. | Owner | Shared constants do not share scale, tie, or packing policy. |
| [`build_rtn_cache.py:73–96`](../../prismaquant/build_rtn_cache.py#L73-L96) | `_nvfp4_round_rtn` uses the shared constants for RTN screening | First-party | It pads groups, derives per-group scales, and uses `<=` thresholds to choose the lower magnitude on midpoint ties. It removes padding and returns the input dtype. | Delegate / retain | This tie rule is not the activation rule. |
| [`kernels/nvfp4_fused.py:151–170`](../../prismaquant/kernels/nvfp4_fused.py#L151-L170); [`:231`](../../prismaquant/kernels/nvfp4_fused.py#L231) | `_tl_quantize_e2m1_dequant` serves the fused Triton matmul | Device source | The Triton thresholds use strict `>` for the higher magnitude. The kernel keeps its compiler, scaling and packed decode contract. | Retain | The Torch helper's shared tuple does not qualify the compiled path. No #2666 kernel work here. |

## FP8 and adjacent MX scales

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`build_rtn_cache.py:52–70`](../../prismaquant/build_rtn_cache.py#L52-L70) | `_fp8_round` serves RTN screening at lines 367 and 371 | First-party | The per-row amax floor is `1e-8` and the rail is `448`. FP16 now widens intermediates, including dequantization, to FP32 and casts back. FP32/BF16 keep the legacy recipe, which casts back from FP8 before scaling. | Retain | The old FP16 intermediate finding is not a current regression. `test_build_rtn_cache.py` has bounded controls. |
| [`fp8_dynamic.py:43–84`](../../prismaquant/fp8_dynamic.py#L43-L84) | `fp8_dynamic_weight_qdq` serves the format registry and native render codec | First-party | Static per-channel weight QDQ uses FP32 rows and compressed-tensors qparams and quantization for E4M3FN. Other element dtypes use the explicit fallback. Dequantization uses FP32. | Owner | This is not the RTN floor, cast order, or activation path. |
| [`fp8_dynamic.py:26–40`](../../prismaquant/fp8_dynamic.py#L26-L40); [`:87–116`](../../prismaquant/fp8_dynamic.py#L87-L116) | `fp8_dynamic_activation_qdq_vllm` serves the registry activation closure and `mx_formats` token mode | First-party | One FP32 scale per row/token uses the on-device denominator and the `1/(element_max*512)` floor. The direct divide, clamp and cast do not add a zero point, which preserves negative zero. | Owner | `test_fp8_dynamic_native_parity.py` is bounded evidence, not a new serving check. |
| [`mx_formats.py:135–245`](../../prismaquant/mx_formats.py#L135-L245) | `mxfp8_ue8m0_shared_exponent` supplies the block rule to `mxfp8_ue8m0_qdq` and its registry weight/activation routes | First-party | The smallest admissible power-of-two scale holds the group below or at the rail when the exponent is in range. The exponent fits the UE8M0 domain. A rounded `amax/448` can make naive `ceil(log2(...))` select too small a scale. | Retain | A repeated 448 rail does not share scale arithmetic. Keep MXFP4 and NVFP4 scale contracts separate as well. |

## RMSNorm and related second moments

| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |
| --- | --- | --- | --- | --- | --- |
| [`glm_mtp_skeleton.py:80–90`](../../prismaquant/glm_mtp_skeleton.py#L80-L90), [`forward:133–155`](../../prismaquant/glm_mtp_skeleton.py#L133-L155) | `_fused_eh_norm` runs in `Glm5NextMtpLayer.forward` before `eh_proj`. [`mtp_logits`](../../prismaquant/glm_mtp.py#L234-L237) calls the layer for [local MTP calibration](../../prismaquant/glm_mtp_quantum.py#L154). | First-party | The helper masks position-zero embeddings, not the previous hidden state. Both paths use last-axis mean square, epsilon and reciprocal square root in FP32. Each multiplies by its FP32 weight. The helper concatenates the two FP32 results and casts once to the embedding input dtype. | Owner / retain | `enorm` and `hnorm` supply weights. The helper takes epsilon from `enorm` and does not call either norm forward. This is a local Torch route. |
| [`glm_mtp_skeleton.py:13–17`](../../prismaquant/glm_mtp_skeleton.py#L13-L17), [`_SharedHead:93–98`](../../prismaquant/glm_mtp_skeleton.py#L93-L98), [`Glm5NextMtpLayer:101–155`](../../prismaquant/glm_mtp_skeleton.py#L101-L155), [`model_runtime.py:225–236`](../../prismaquant/model_runtime.py#L225-L236) | `_glm5_modeling()` first calls `initialize_model_runtime()`, then imports `transformers.models.glm5_next.modeling_glm5_next`. `Glm5NextTextRMSNorm` supplies `enorm`, `hnorm`, input and post-attention norms, and `_SharedHead.norm`. | First-party route to HF | The last three sites call the framework norm forwards. The two fused inputs use the parameters and epsilon as above. | Delegate / retain | Class imports and a source pin do not establish vLLM dispatch. |
| [`modeling_qwen3.py:49–64`](../../prismaquant/vendored/transformers_qwen3/modeling_qwen3.py#L49-L64); [`:288–289`](../../prismaquant/vendored/transformers_qwen3/modeling_qwen3.py#L288-L289), [`:341–356`](../../prismaquant/vendored/transformers_qwen3/modeling_qwen3.py#L341-L356), [`:474`](../../prismaquant/vendored/transformers_qwen3/modeling_qwen3.py#L474) | `Qwen3RMSNorm.forward` serves attention Q/K, decoder input and post-attention, and final model output. | Vendor, generated, live local HF | Same inspected body as DeepSeek-V4. It normalizes in FP32 and casts the activation to the input dtype before multiplying by the weight. It does not force the weight to FP32 or cast the product. | Candidate | The class has `@use_kernel_forward_from_hub("RMSNorm")`. Matching Python text does not establish matching dispatched kernels. |
| [`modeling_deepseek_v4.py:49–64`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L49-L64); [`:508`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L508), [`:915–919`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L915-L919), [`:1384–1385`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L1384-L1385), [`:1491`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L1491) | `DeepseekV4RMSNorm.forward` serves compressor and indexer KV through the pooling helper, attention Q/KV, decoder input and post-attention, and final model output. | Vendor, generated, live local HF | The inspected body has the same cast-before-weight sequence as Qwen3. Both differ from GLM's FP32 weight multiply and single cast after concatenation. | Candidate | This class also has `@use_kernel_forward_from_hub("RMSNorm")`. The body is not evidence of dispatch parity. |
| [`modeling_deepseek_v4.py:917`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L917); [`:1120–1121`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L1120-L1121); [`:1159–1160`](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L1159-L1160) | Attention query rescale, hyperconnection and hyper-head in DeepSeek-V4 | Vendor, generated, live local HF | Query rescale is unweighted and per head. It casts the reciprocal factor to query dtype before multiplication. The other two flatten the streams and use an FP32 second moment to scale projection results, not a learned elementwise norm weight. | Retain | The modular forms at lines 840 and 872 are lineage, not additional consumers. |
| [`model_profiles/qwen3_5.py:286–351`](../../prismaquant/model_profiles/qwen3_5.py#L286-L351) | `MtpModule` selects dense or MoE HF norms as `_RMSNorm`. Its forward calls both pre-FC norms and the final norm. | First-party route to HF | It passes config epsilon and does not mask position-zero embeddings at the pre-FC calls. An effective weight offset such as `1 + weight` is a separate framework contract, not an epsilon or masking choice. | Delegate / retain | The external dense and MoE forward bodies and their offset arithmetic are unverified here. The [`qwen4_exp.py` profile note](../../prismaquant/model_profiles/qwen4_exp.py#L33) is also not a local implementation of an offset. |
| [`calibration_stability.py:287–306`](../../calib-study/calibration_stability.py#L287-L306); [`moe_imatrix.py:221`](../../prismaquant/moe_imatrix.py#L221), [`:341`](../../prismaquant/moe_imatrix.py#L341), [`:524`](../../prismaquant/moe_imatrix.py#L524) | `_scan_activation_energy` supplies study statistics. `moe_imatrix` supplies column moments for importance. | Live experiment and first-party statistics | Row energy and column moments summarize inputs. Neither applies learned RMS normalization. | Exclude | Other square-and-mean hits include weight error metrics and deprecated GGUF block or importance signals. |
| [`tools/tp2_budget_plan.py:109`](../../tools/tp2_budget_plan.py#L109); [`build_rtn_cache.py:255`](../../prismaquant/build_rtn_cache.py#L255); [`model_profiles/lfm2_moe.py:8–9`](../../prismaquant/model_profiles/lfm2_moe.py#L8-L9) | Budget name classification, RTN weight filtering, and LFM2 norm naming | Tool and first-party descriptions | Names label or exclude norm parameters. They do not implement an RMS forward. | Exclude | The inspected tool name hits do not add a norm body. |
| [`test_glm_mtp_layer.py:118–127`](../../tests/test_glm_mtp_layer.py#L118-L127); [`test_glm_mtp_layer.py`](../../tests/test_glm_mtp_layer.py) (derivative reach) | `_rms` serves the separate float64 MTP reference. The derivative-reach tests trace HF class use and guard the source pin. | Test reference | A test oracle and a source guard have different purposes from the live fused helper. | Exclude | No new test result or served check follows from these references. |

### Vendor lineage and registration

- [Qwen3 header](../../prismaquant/vendored/transformers_qwen3/modeling_qwen3.py#L1-L20):
  copyright 2025, the Qwen team, Alibaba Group and the HuggingFace Inc. team.
  The header gives an Apache License 2.0 notice and names
  `src/transformers/models/qwen3/modular_qwen3.py` as the generator input.
  The local vendor directory does not contain `modular_qwen3.py`.
- [DeepSeek-V4 header](../../prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py#L1-L13):
  copyright 2026, the HuggingFace Inc. team, with an Apache License 2.0 notice.
  The header names `src/transformers/models/deepseek_v4/modular_deepseek_v4.py`.
  The local [modular import](../../prismaquant/vendored/transformers_deepseek_v4/modular_deepseek_v4.py#L33)
  names `DeepseekV3RMSNorm`. The [pass-through subclass](../../prismaquant/vendored/transformers_deepseek_v4/modular_deepseek_v4.py#L189-L190)
  has an expanded body in the generated modeling file. The import does not
  establish a local definition of the base class.
- The [vendor package](../../prismaquant/vendored/__init__.py#L1-L15) describes
  Qwen3 as the cached-RoPE copy and DeepSeek-V4 as a copy from Transformers PR
  #45643. These are local provenance statements, not verified upstream history.
- In [`model_runtime._polyfill_transformers`](../../prismaquant/model_runtime.py#L183-L191),
  the local alias calls [`register_qwen3`](../../prismaquant/vendored/__init__.py#L208-L232).
  The [Qwen3 profile](../../prismaquant/model_profiles/qwen3.py#L150-L152) also
  calls it. Registration maps the vendored causal LM into HF auto classes.
  It checks class resolution and can use a config subclass when direct
  registration does not take effect. [`test_vendored_qwen3.py`](../../tests/test_vendored_qwen3.py)
  checks this route, not a served norm kernel.
- [`DeepseekV4Profile.register_vendored_modeling`](../../prismaquant/model_profiles/deepseek_v4.py#L439-L440)
  calls [`register_deepseek_v4`](../../prismaquant/vendored/__init__.py#L235-L332).
  It loads the vendored package as `transformers.models.deepseek_v4`, refuses
  a foreign preloaded package and registers the config and causal LM. The
  per-expert patch is for local probe construction. Neither HF registration
  route establishes what vLLM loads or dispatches.

## Residual work and qualification

- The apparent duplicate is the standalone body in the two generated RMSNorm
  classes. A consolidation would need the framework source and generator
  provenance, model-specific weight/epsilon and dtype contracts, and evidence
  for both fallback and decorated device forwards. Compare the actual local HF
  and served routes before claiming equivalence. Do not edit the generated
  files to make them look alike. GLM fused MTP, query rescale, and projection
  scaling are not equivalent replacement sites.
- Index enumeration and model-layer grammar still have possible shared
  subsets. Show equivalent input languages, path selection, acquisition and
  refusals on real consumers first. Keep export verification and model-key
  translation intact. E2M1 ties and FP8/MX scale differences are reasons to
  retain contracts, not reasons to unify them.
- #1303 must remain open without consumer compatibility evidence and
  qualification on shipped paths. Source text and historical CPU receipts do
  not give device/compiler parity or representative serving dispatch, artifact
  compatibility or served quality. Required runtime qualification belongs to
  the existing owners and the PrismaBuild route. This record claims no new
  numerical, GPU or serving closure. It starts no kernel, fallback or serving
  qualification work and does not change umbrella acceptance.

## Combined verification

The transferred review asks for the exact combined O8 gate and manual
locator/contract review. The available material gives no literal O8 command
or expected historical hash. No exact historical gate invocation is claimed.
The local combined check passed on the two-document draft. `git diff --check`
reported no whitespace errors. The Git diff listed only these two documents
and showed no change to the dated census. The architecture link and all 82
census link targets and locator ranges resolved. Manual review checked the
cited contracts against local source. The tracked Python RMSNorm search
outside the package returned the calibration study's row-energy expression
for its selected patterns. The tables also use separate targeted reads. No
test suite, model run, or device check ran.
