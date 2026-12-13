# pq3061: residual duplication census (2026-12-13)

This census lists each entry that remains in `tests/fixtures/duplication_baseline.json`
after this change, with its contract and disposition. The `file:line` values come from
the AST of this commit. A same-name entry is a name, not a proof of duplication.

## Counts

| Section | Before (staging 2026-12-13) | After |
|---|---|---|
| `near_duplicates` | 0 | 0 |
| `must_differ` | 0 | 0 |
| `primitive_digest_sites` | 38 | 38 |
| `same_name_helpers` | 90 | 89 |

## Consolidated in this change

- `_io_counters` (3 copies in `joint_cost_quantum.py`, `joint_cost_stage_a.py`,
  `tessera_joint_aura.py`): each was a forwarder to `io_spans.read_proc_io`. The callers
  now call `read_proc_io` directly. The entry is removed.
- `_json` writers (3 copies): each was `atomic_write_bytes(Path(path),
  indent2_json_file_bytes(value))`. They now call the new
  `cost_stage_checkpoint.atomic_write_json`, next to `atomic_write_bytes`. The bytes
  are the same `indent2_json_file_bytes` bytes. The entry shrinks from 5 files to the 2
  readers.

## Not consolidated, with the reason

- The 38 primitive digest sites are the retained set of
  `docs/audits/digest_closure_audit_2544.json`.
  `tests/test_tensor_digest_owner_recipes_2638.py` requires the baseline to equal that
  set. A change to one of them needs a new audit row. This change edits none of them.
- A forwarder that tests call or patch by name stays (`_actual_execution`,
  `derive_retained_window_budget._sha256`, `measure_vllm_wikitext_ppl._canonical_sha256`,
  `drop_client_cache`).
- A stdlib-only tool (`kl_ab.py`, `build_diverse_calibration.py`,
  `prismaquant_runtime_snapshot.py`, `tessera_fleet/model_worker.py`,
  `container_runtime_identity.py`) does not get a new package import. Graph impact
  refuses a new import edge that increases test reach.
- Wrappers that change only the refusal type keep their type (`_require_sha256`,
  `canonical_json_bytes`, `canonical_sha256`, `_require`, `_enum`).

## primitive_digest_sites

| Site | file:line | Category (2544 audit) | Disposition |
|---|---|---|---|
| `hashlib` `_receipt_sha256` | `prismaquant/container_runtime_identity.py:185` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `hashlib` `image_content_sha256` | `prismaquant/container_runtime_identity.py:61` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `hashlib` `prismaquant_source_sha256` | `prismaquant/container_runtime_identity.py:118` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `hashlib` `export_gguf` | `prismaquant/export_gguf.py:198` | deprecated_gguf_2541 | Preserved exclusion: deprecated GGUF code (frozen 2026-10-17). No edits. |
| `hashlib` `_source_digest` | `prismaquant/kernels/joint_projection_reduce.py:21` | standalone_2543 | Retained: Standalone CUDA/Triton kernel source-cache digest with zero package imports. |
| `hashlib` `_code_sha256` | `prismaquant/kernels/kda_chunk.py:355` | standalone_2543 | Retained: Standalone CUDA/Triton kernel build-cache digest with zero package imports. |
| `hashlib` `probe_digest` | `prismaquant/kernels/kda_chunk.py:401` | standalone_2543 | Retained: Standalone CUDA/Triton kernel probe-cache digest with zero package imports. |
| `hashlib` `source_sha256` | `prismaquant/kernels/kda_chunk.py:351` | standalone_2543 | Retained: Standalone CUDA/Triton kernel source-cache digest with zero package imports. |
| `hashlib` `_read_exact_entry` | `prismaquant/perturbed_x_cache.py:1300` | guarded_or_tensor_2542 | Retained: Guarded direct-IO exact entry verification explicitly retained under #2637. |
| `hashlib` `_seed_from` | `prismaquant/perturbed_x_cache.py:1596` | guarded_or_tensor_2542 | Retained: Scientific BLAKE2b seed derivation explicitly retained under #2637. |
| `hashlib` `calibration_data_hash` | `prismaquant/perturbed_x_cache.py:1565` | guarded_or_tensor_2542 | Retained: Guarded calibration BLAKE2b identity explicitly retained under #2637. |
| `hashlib` `_cb_cache_tensor_identity` | `prismaquant/production_weight_cache.py:3247` | guarded_or_tensor_2542 | Retained: Chunked tensor view stream identity explicitly retained under #2638. |
| `hashlib` `_source_weight_value_identity` | `prismaquant/production_weight_cache.py:3126` | guarded_or_tensor_2542 | Retained: Chunked FP32 tensor value stream identity explicitly retained under #2638. |
| `hashlib` `_verify_open_safetensors_fd` | `prismaquant/shipcard.py:1790` | guarded_or_tensor_2542 | Retained: Stat-fenced open file-descriptor safetensors verification explicitly retained under #2635. |
| `hashlib` `sha256` | `prismaquant/tessera_calibration_cache.py:75` | guarded_or_tensor_2542 | Retained: Guarded stat-fenced source-file SHA-256 with page-cache eviction (release_read_pages) at SOURCE_HASH_BLOCK_BYTES. |
| `hashlib` `_busy_consumer` | `tools/bench_fence_rehash.py:200` | standalone_2543 | Retained: Raw CPU-consumer hashlib microbenchmark loop measuring fence-rehash throughput. |
| `hashlib` `_read_digest` | `tools/bench_fence_rehash.py:195` | standalone_2543 | Retained: Raw hashlib.file_digest microbenchmark measuring stat-fenced read throughput. |
| `hashlib` `_json_digest` | `tools/build_diverse_calibration.py:135` | standalone_2543 | Retained: Standalone stdlib-only calibration builder retained under reconciliation_2646_closure. |
| `hashlib` `_sha256_text` | `tools/build_diverse_calibration.py:131` | standalone_2543 | Retained: Standalone stdlib-only calibration builder retained under reconciliation_2646_closure. |
| `hashlib` `_shingles` | `tools/duplication_inventory.py:134` | standalone_2543 | Retained: Standalone stdlib inventory scanner's own 8-byte BLAKE2b MinHash shingle helper, pinned by test_duplication_inventory_retains_its_own_shingles_digest_site. |
| `hashlib` `_hash` | `tools/measure_wire_rehash_readers.py:54` | standalone_2543 | Retained: Raw unbuffered readinto() wire-rehash microbenchmark loop. |
| `hashlib` `_file_sha256` | `tools/prismaquant_runtime_snapshot.py:99` | standalone_2543 | Retained: Standalone runtime snapshot file-hash helper retained under reconciliation_2628. |
| `hashlib` `_decode_record_sha256` | `tools/serve_fingerprint.py:1874` | standalone_2543 | Retained: Standalone serve fingerprint record-hash helper retained under reconciliation_2627. |
| `hashlib` `_file_identity` | `tools/serve_fingerprint.py:1863` | standalone_2543 | Retained: Standalone serve fingerprint file-identity helper retained under reconciliation_2627. |
| `hashlib` `digest_file` | `tools/tessera_fleet/model_worker.py:36` | standalone_2543 | Retained: Single-file fleet worker staged alone as worker.py by dispatch_model.stage_checkout without the prismaquant package. |
| `hashlib` `digest_json` | `tools/tessera_fleet/model_worker.py:44` | standalone_2543 | Retained: Single-file fleet worker staged alone as worker.py by dispatch_model.stage_checkout without the prismaquant package. |
| `sorted-json` `image_content_sha256` | `prismaquant/container_runtime_identity.py:61` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `sorted-json` `main` | `prismaquant/container_runtime_identity.py:403` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `sorted-json` `write_or_verify_identity` | `prismaquant/container_runtime_identity.py:234` | standalone_2543 | Retained: Protected single-file container identity module executed inside containers without the prismaquant package. |
| `sorted-json` `IoSpanLog.close` | `prismaquant/io_spans.py:226` | standalone_2543 | Retained: Standalone stdlib-only sampler/observer module loaded via spec_from_file_location under python -S with prismaquant forbidden in sys.modules. |
| `sorted-json` `ReadRateReporter._emit` | `prismaquant/io_spans.py:383` | standalone_2543 | Retained: Standalone stdlib-only sampler/observer module loaded via spec_from_file_location under python -S with prismaquant forbidden in sys.modules. |
| `sorted-json` `PassProfileSession.__exit__` | `prismaquant/stage_b_pass_profile.py:432` | graph_impact_blocked | Retained: Dev-only torch.profiler timing JSON log; test_stage_b_pass_profile does not reach prismaquant/digests.py so adding an import violates CI graph_impact edge_tolerance=0. |
| `sorted-json` `hessian_capture_sha256` | `prismaquant/tessera_export_lane.py:1641` | guarded_or_tensor_2542 | Retained: AST-pinned tensor-capture digest explicitly retained under #2638. |
| `sorted-json` `_json_digest` | `tools/build_diverse_calibration.py:135` | standalone_2543 | Retained: Standalone stdlib-only calibration builder retained under reconciliation_2646_closure. |
| `sorted-json` `main` | `tools/duplication_inventory.py:462` | standalone_2543 | Retained: Standalone stdlib inventory scanner's own baseline/coverage report writer. |
| `sorted-json` `atomic_json` | `tools/tessera_fleet/model_worker.py:52` | standalone_2543 | Retained: Single-file fleet worker staged alone as worker.py by dispatch_model.stage_checkout without the prismaquant package. |
| `sorted-json` `digest_json` | `tools/tessera_fleet/model_worker.py:44` | standalone_2543 | Retained: Single-file fleet worker staged alone as worker.py by dispatch_model.stage_checkout without the prismaquant package. |
| `sorted-json` `main` | `tools/tessera_fleet/model_worker.py:278` | standalone_2543 | Retained: Single-file fleet worker staged alone as worker.py by dispatch_model.stage_checkout without the prismaquant package. |

## same_name_helpers

| Name | file:line | Disposition |
|---|---|---|
| `_actual_execution` | `prismaquant/joint_aura_retained_budget_transition.py:228`<br>`prismaquant/joint_aura_run_transition.py:110`<br>`prismaquant/joint_aura_source_transition.py:149` | Distinct + test seam. Two copies call `joint_aura_transition_base.actual_execution` with their own `source_proof`; the source copy runs Git and refuses a dirty tree. Tests patch `_actual_execution` on each module. |
| `_admit` | `prismaquant/stage_b_workspace_profile.py:237`<br>`prismaquant/tessera_runtime_contract.py:1199` | Distinct. Memory-guard step admission vs. tolerant contract-field reader (#1548). |
| `_bound` | `prismaquant/joint_aura_transition_base.py:154`<br>`tools/derive_retained_window_budget.py:38` | Distinct. Path/SHA-256 record check with `ValueError` vs. optional digest with `SystemExit`. |
| `_build_payload` | `tools/build_streamed_full_kl_teacher.py:167`<br>`tools/prepare_dsv4_wikitext_inputs.py:66` | Distinct. Streamed full-KL teacher build vs. DSv4 WikiText input build. |
| `_bytes` | `prismaquant/glm_capture_compatibility.py:32`<br>`prismaquant/native_operator_panel.py:49` | Distinct. Bound file bytes vs. nonnegative-int byte count check. |
| `_canonical_sha256` | `tools/measure_vllm_wikitext_ppl.py:83`<br>`tools/serve_fingerprint.py:1090` | Distinct profile. `DIRECT_UTF8_STRICT` vs. `DIRECT_ASCII_STRICT`. Both route through `digests`. Test seam: tests call or patch this name on the module. |
| `_classify` | `prismaquant/full_engine_resource_report.py:1357`<br>`tools/chain_roll_bench.py:488` | Distinct. Allocation owner/lifetime class vs. py-spy frame class. |
| `_cmd_show` | `prismaquant/shipcard_cli.py:68`<br>`tools/serve_fingerprint.py:3528` | Distinct. Shipcard slot report vs. manifest dump. |
| `_cost_entry` | `prismaquant/kl_measurement.py:147`<br>`tools/build_sensitivity_ablation_assignments.py:89` | Distinct. Alias lookup that skips `error` rows vs. alias walk with a seen-set. |
| `_domain` | `prismaquant/adaptive_anchored_shape.py:43`<br>`prismaquant/tessera_sampled_stack_proposal.py:35` | Distinct. Integer coordinate domain vs. legal family roster. |
| `_enum` | `prismaquant/full_engine_resource_report.py:407`<br>`prismaquant/quality_prefill_contract.py:307` | Distinct refusal: `RuntimePriceError` vs. the quality-prefill `_fail` text. |
| `_env_flag` | `prismaquant/incremental_probe.py:68`<br>`prismaquant/production_weight_cache.py:2170` | Distinct parse: exact token set vs. strip/lower with `off`. |
| `_fail` | `prismaquant/schemas.py:123`<br>`tools/dspark_memavailable_sampler.py:157`<br>`tools/regenerate_joint_quanta.py:121` | Distinct. Schema error, sampler error and CLI exit code. |
| `_finite` | `prismaquant/anchored_shape.py:33`<br>`tools/exl3_grouped_down_replay.py:140`<br>`tools/kl_ab.py:103` | Distinct. Validated float with error, tensor finite counts, and bool predicate. |
| `_finite_float` | `prismaquant/shipcard_slots.py:1107`<br>`prismaquant/tessera_allocator.py:93` | Distinct. Optional float vs. field-named refusal with bounds. |
| `_fp16_bytes` | `prismaquant/gguf_formats.py:460`<br>`prismaquant/gguf_iq_formats.py:112` | Preserved exclusion: deprecated GGUF code (frozen 2026-10-17). No edits. |
| `_fp16r` | `prismaquant/gguf_formats.py:56`<br>`prismaquant/gguf_iq_formats.py:83` | Preserved exclusion: deprecated GGUF code (frozen 2026-10-17). No edits. |
| `_git_commit` | `prismaquant/emu_forward_kl.py:58`<br>`prismaquant/expert_empirical_cost.py:68`<br>`prismaquant/export_gguf.py:67` | Distinct. `aura_provenance` owner (None on failure) vs. `"unknown"` fallback; the third copy is in deprecated `export_gguf.py`. |
| `_group_key` | `prismaquant/production_cache_stripes.py:45`<br>`tools/build_sensitivity_ablation_assignments.py:73` | Distinct. Stripe group key vs. ablation category key. |
| `_hash` | `tools/exl3_grouped_down_replay.py:98`<br>`tools/measure_wire_rehash_readers.py:54` | Distinct. Tensor bytes via `bytes_sha256hex` vs. a measured file-read benchmark loop. |
| `_identity_fields` | `prismaquant/tessera_hessian.py:66`<br>`prismaquant/tessera_route_trace_gate.py:277` | Distinct. Tessera field roster vs. route-trace entry parse. |
| `_json` | `prismaquant/measured_runtime_prices.py:92`<br>`prismaquant/native_receipt_table.py:175` | Consolidated in this PR: the three identical writers (`tessera_calibration_cache`, `tessera_joint_aura`, `tessera_materialization`) now call `cost_stage_checkpoint.atomic_write_json`. The two readers stay distinct: strict duplicate-key refusal vs. plain `json.loads`, with different messages. |
| `_label` | `prismaquant/anchored_shape.py:27`<br>`prismaquant/schemas.py:119` | Distinct. Nonempty-string check vs. path label. |
| `_load` | `tools/band_serial_handoff_live_pair.py:172`<br>`tools/kl_ab.py:81`<br>`tools/stage_b_preparation_submission.py:63` | Distinct. Pair records, result object, and a bound manifest via `regenerate_joint_quanta._load_json`. |
| `_load_costs` | `prismaquant/validate_assignments_kl.py:109`<br>`tools/build_sensitivity_ablation_assignments.py:40` | Same body except the optional calibration-hash output. Kept: the tool does not import `validate_assignments_kl`, and that import would increase test reach (graph impact). |
| `_load_inputs` | `prismaquant/joint_aura_retained_budget_transition.py:233`<br>`prismaquant/joint_aura_run_transition.py:115`<br>`prismaquant/joint_aura_source_transition.py:161` | Distinct. Each transition binds its own input labels and checks. |
| `_load_json` | `prismaquant/joint_quanta_join.py:115`<br>`prismaquant/select_validated_frontier.py:57`<br>`tools/check_readset_coverage.py:49`<br>`tools/dispatch_joint_quanta.py:318`<br>`tools/regenerate_joint_quanta.py:126` | Distinct. gzip-member reader, strict duplicate-key reader, optional digest, object-only dispatch reader, and bounded gzip reader. Each has its own refusal type. |
| `_load_llm` | `tools/measure_vllm_full_kl.py:175`<br>`tools/measure_vllm_wikitext_ppl.py:348` | Distinct thin adapters over `gold_engine_options.load_gold_llm` (#6142): `max_model_len` and the spec-decode refusal differ. |
| `_load_unit` | `prismaquant/cost_stage_checkpoint.py:345`<br>`tools/compare_joint_layer_gate.py:47` | Distinct. Owner vs. a tool adapter that calls `aura_checkpoint_journal.load_unit`. |
| `_log` | `prismaquant/aura_cost.py:66`<br>`prismaquant/expert_empirical_cost.py:64`<br>`prismaquant/glm53_stock_harvest.py:69` | Distinct prefix per stage (`aura`, `expert-cost`, `glm53-harvest`). |
| `_manifest` | `tools/band_serial_handoff_live_pair.py:51`<br>`tools/kl_ab.py:110` | Distinct. Builds a band-serial manifest vs. reads `serve_manifest`. |
| `_object` | `prismaquant/joint_cost_read_schedule.py:68`<br>`prismaquant/tessera_route_receipt.py:212` | Distinct. Exact key set vs. any mapping. |
| `_optional_int` | `prismaquant/serving_profiles.py:1440`<br>`prismaquant/validation_harness.py:905` | Distinct. Strict `int()` vs. tolerant parse that returns None. |
| `_parse` | `prismaquant/joint_replay_regime.py:58`<br>`prismaquant/tessera_runtime_contract.py:3008` | Distinct. Replay-regime text vs. Tessera runtime contract. |
| `_parser` | `prismaquant/container_runtime_identity.py:374`<br>`tools/prismaquant_runtime_snapshot.py:437`<br>`tools/prismaquant_source_bootstrap.py:158` | Distinct CLIs. Two are stdlib-only bootstrap tools. |
| `_percentile` | `prismaquant/production_recache.py:354`<br>`prismaquant/tessera_rate_surface.py:1594` | Distinct. Fraction with 0.0 on empty vs. percent with refusal on empty. |
| `_phase` | `prismaquant/quality_prefill_contract.py:163`<br>`tools/dspark_memavailable_sampler.py:66`<br>`tools/smoke_graph_memory.py:182` | Distinct. Phase spec, sampler phase file, CUDA memory phase. |
| `_pin` | `tools/build_stagea_seed_package.py:189`<br>`tools/dispatch_stage_a_split.py:48` | Distinct. Pinned-digest refusal vs. records the observed digest. |
| `_pinned` | `prismaquant/stage_a_chain_seed.py:77`<br>`prismaquant/transient_charge_boundary.py:367` | Distinct. `{path, sha256}` binding vs. positive-int predicate. |
| `_plan_block` | `prismaquant/joint_layer_quanta.py:325`<br>`tools/dispatch_joint_quanta.py:2765` | Distinct. Refuses a non-object block vs. returns `{}`. |
| `_provenance` | `tools/measure_vllm_full_kl.py:90`<br>`tools/measure_vllm_wikitext_ppl.py:106` | Distinct gold-tool provenance; shared parts already route through `gold_engine_options` (#6114, #6142). |
| `_py_spy` | `tools/render_window_bench.py:98`<br>`tools/unit_journal_bench.py:300` | Distinct. One copy also requires `is_file()`. |
| `_quantile` | `prismaquant/kl_measurement.py:938`<br>`prismaquant/stage_a_chain_seed.py:493` | Distinct. Linear interpolation (torch rule) vs. nearest-rank. |
| `_reject_duplicate_members` | `prismaquant/container_runtime_identity.py:94`<br>`tools/prismaquant_runtime_snapshot.py:72` | Stdlib-only: runs before or without the package (#1605/#2543). Cannot import an owner. Error types differ. |
| `_require` | `prismaquant/glm_source_derivative.py:39`<br>`prismaquant/joint_aura_transition_base.py:31`<br>`prismaquant/serving_runtime_patch_set.py:131`<br>`prismaquant/tessera_route_receipt.py:207`<br>`prismaquant/tessera_runtime_contract.py:1193` | Distinct refusal type and prefix per module. |
| `_require_sha256` | `prismaquant/prepriced_cost.py:48`<br>`prismaquant/tessera_joint_aura.py:169`<br>`prismaquant/union_production_cache.py:156`<br>`tools/full_kl_teacher_payload.py:130` | Distinct contracts. `ValueError` text A; `_require` error type; `strip().lower()` coercion; `TeacherPayloadError`. No two share type and text. |
| `_resolve` | `prismaquant/model_profiles/registry.py:340`<br>`prismaquant/native_receipt_table.py:155` | Distinct. Profile detection vs. relative-path join. |
| `_round_half_away` | `prismaquant/gguf_formats.py:66`<br>`prismaquant/gguf_iq_formats.py:92` | Preserved exclusion: deprecated GGUF code (frozen 2026-10-17). No edits. |
| `_runtime_identity` | `prismaquant/glm_kda_capture_kernel.py:153`<br>`prismaquant/joint_projection_backend.py:112` | Distinct. Triton KDA identity vs. projection backend identity. |
| `_safe_inv` | `prismaquant/gguf_formats.py:61`<br>`prismaquant/gguf_iq_formats.py:87` | Preserved exclusion: deprecated GGUF code (frozen 2026-10-17). No edits. |
| `_sample` | `prismaquant/quality_prefill_coverage.py:90`<br>`prismaquant/tessera_route_trace_gate.py:655`<br>`tools/dspark_memavailable_sampler.py:130` | Distinct. Name preview text, bounded name list, memory sampler loop. |
| `_seal` | `prismaquant/joint_catalog_extension.py:254`<br>`prismaquant/joint_stage_b_head.py:58`<br>`prismaquant/quality_prefill_contract.py:433`<br>`prismaquant/stage_a_chain_resume.py:192` | Distinct. Two dev-mode run seals with different refusals; two digest-field seals with different fields. |
| `_sha` | `prismaquant/joint_cost_read_schedule.py:55`<br>`tools/band_serial_handoff_live_pair.py:30`<br>`tools/dispatch_stage_a_split.py:42` | Distinct. SHA-256 grammar check, bytes digest and file digest (all on `digests` owners). |
| `_sha256` | `prismaquant/prepriced_cost.py:39`<br>`tools/derive_retained_window_budget.py:32`<br>`tools/kl_ab.py:115` | Distinct. `shipcard.file_sha256` with refusal, a test seam (`test_tools_hash_routing_1680`), and a stdlib grammar predicate in `kl_ab`. |
| `_shape_of` | `prismaquant/glm53_stock_reprice.py:238`<br>`tools/make_uniform_assignment.py:100` | Distinct. Probe row shape vs. graph tensor shape. |
| `_simultaneous_peak` | `prismaquant/full_engine_resource_report.py:1436`<br>`prismaquant/transient_charge_boundary.py:207` | Distinct inputs: allocation mappings vs. index tuples. |
| `_source_digest` | `prismaquant/kernels/joint_projection_reduce.py:21`<br>`prismaquant/runtime_provenance.py:29` | Distinct. Kernel build-source digest (pinned, #2544) vs. Tessera legacy source digest. |
| `_summary` | `prismaquant/boundary_control.py:210`<br>`prismaquant/stage_b_workspace_profile.py:193`<br>`prismaquant/union_production_cache.py:1946`<br>`tools/unit_journal_bench.py:426` | Distinct. Each summarizes a different record. |
| `_tensor_bytes` | `prismaquant/artifact_collection_legacy.py:73`<br>`tools/exl3_grouped_down_replay.py:85` | Distinct. Declared byte size vs. host bit pattern. |
| `_write_json` | `tools/dispatch_stage_a_split.py:52`<br>`tools/tp_decode_feasibility.py:410` | Distinct bytes: `DIRECT_ASCII_INDENT2_LAX` + tmp/rename vs. unsorted `indent=2` direct write. |
| `bound_json` | `prismaquant/glm_source_derivative.py:44`<br>`tools/check_t4_overlay_prepare.py:35`<br>`tools/rebind_t4_qualified_results.py:67` | Distinct refusal: `_require` `ValueError` vs. `assert` in two tools. |
| `build` | `tools/build_stagea_seed_package.py:196`<br>`tools/build_stagea_split_package.py:309` | Distinct. Seed package vs. split package. |
| `canonical_json_bytes` | `prismaquant/digests.py:152`<br>`prismaquant/quality_prefill_contract.py:418`<br>`tools/dsv4_wikitext_inputs.py:82`<br>`tools/full_kl_teacher_payload.py:105` | Distinct refusal wrappers over `digests` owners: `QualityPrefillContractError`, `DSv4WikiTextInputsError`, `TeacherPayloadError`. `digests.py` is the owner. |
| `canonical_sha256` | `prismaquant/joint_layer_quanta.py:108`<br>`prismaquant/quality_prefill_contract.py:407`<br>`tools/dsv4_wikitext_inputs.py:93`<br>`tools/full_kl_teacher_payload.py:115` | Distinct refusal wrappers over `digests` owners. The `joint_layer_quanta` copy is a re-export with a default `where`; about 40 call sites and tests import it. |
| `checkout_commit` | `tools/dispatch_stage_a_split.py:73`<br>`tools/tessera_campaign_container.py:1082` | Distinct. Refuses any change vs. tracked `prismaquant/` drift only, and returns None outside Git. |
| `cmd_analyze` | `tools/chain_roll_bench.py:603`<br>`tools/render_window_bench.py:401` | Distinct benchmark analyses. |
| `cmd_child` | `tools/chain_roll_bench.py:327`<br>`tools/render_window_bench.py:213`<br>`tools/unit_journal_bench.py:236` | Distinct benchmark children. |
| `cmd_host` | `tools/chain_roll_bench.py:201`<br>`tools/render_window_bench.py:106`<br>`tools/unit_journal_bench.py:322` | Distinct benchmark hosts. |
| `compare` | `prismaquant/boundary_control.py:394`<br>`tools/cost_layer0_identity_gate.py:54`<br>`tools/exl3_grouped_down_replay.py:149`<br>`tools/kl_ab.py:390` | Distinct comparisons (boundary control, layer-0 gate, EXL3 replay, KL A/B). |
| `create_transition` | `prismaquant/joint_aura_retained_budget_transition.py:251`<br>`prismaquant/joint_aura_run_transition.py:126`<br>`prismaquant/joint_aura_source_transition.py:289` | Distinct per transition; the shared lifecycle is in `joint_aura_transition_base` (#6082). |
| `derive_policy` | `prismaquant/joint_served_activation.py:80`<br>`prismaquant/joint_stageb_resources.py:234` | Distinct. Served-activation scale policy vs. Stage B resource policy. |
| `drop_client_cache` | `tools/staged_exact_read_bench.py:105`<br>`tools/staged_read_stream_ab.py:36` | Distinct return (count vs. None). Test seam: tests call or patch this name on the module. (`test_function_pairs_1302`). |
| `file_sha256` | `prismaquant/shipcard.py:2440`<br>`tools/full_kl_teacher_payload.py:124` | Distinct. `shipcard` returns None on error; the teacher-payload copy raises and is public API. |
| `freeze_execution_panel` | `prismaquant/native_execution_binding.py:17`<br>`prismaquant/native_moe_execution_binding.py:15` | Distinct. Dense vs. MoE panels. |
| `git_provenance` | `prismaquant/shipcard.py:2447`<br>`tools/serve_fingerprint.py:1933` | Distinct. Shipcard launch-boundary rules vs. standalone serve fingerprint (#2543). |
| `load_manifest` | `prismaquant/readset_coverage.py:227`<br>`tools/serve_fingerprint.py:3401` | Distinct. Bound gzip manifest vs. plain JSON read. |
| `load_record` | `prismaquant/artifact_collection.py:134`<br>`tools/profile_stage_b_head.py:388` | Distinct. Strict collection record vs. bound profile record. |
| `load_round` | `tools/build_stagea_split_package.py:106`<br>`tools/dispatch_stage_a_split.py:467` | Distinct. Split-package round vs. dispatch round. |
| `load_transition` | `prismaquant/joint_aura_retained_budget_transition.py:310`<br>`prismaquant/joint_aura_run_transition.py:202`<br>`prismaquant/joint_aura_source_transition.py:346`<br>`prismaquant/joint_aura_transitions.py:55` | Distinct per transition; `joint_aura_transitions` dispatches by version. |
| `measure_assignment_kl` | `prismaquant/gguf_kl_evaluator.py:153`<br>`prismaquant/kl_measurement.py:991` | Distinct. Deprecated GGUF evaluator vs. torch KL. |
| `prepare` | `tools/band_serial_handoff_live_pair.py:76`<br>`tools/prepare_extended_joint_quanta.py:259` | Distinct. Live-pair campaign vs. extended quanta. |
| `read_safetensors_header` | `prismaquant/source_read_plan.py:285`<br>`tools/tp2_budget_plan.py:152` | Tool adapter over the `source_read_plan` owner; it maps the refusal to `HeaderError`. |
| `require_verified_transition` | `prismaquant/joint_aura_retained_budget_transition.py:338`<br>`prismaquant/joint_aura_run_transition.py:240`<br>`prismaquant/joint_aura_source_transition.py:362` | Distinct per transition receipt. |
| `roster_sha256` | `prismaquant/joint_replay_frontier.py:131`<br>`prismaquant/joint_stage_b_head.py:88` | Distinct recipes: length-framed name roster vs. canonical JSON format roster. |
| `source_proof` | `prismaquant/joint_aura_retained_budget_transition.py:143`<br>`prismaquant/joint_aura_run_transition.py:82`<br>`prismaquant/joint_aura_source_transition.py:142` | Distinct per transition (new files, rewrites, dev-mode stamp). |
| `stage_a_argv` | `prismaquant/joint_adjoint_band.py:451`<br>`tools/dispatch_joint_quanta.py:2046` | Distinct. Parses argv vs. builds argv. |
| `stage_multimodal` | `prismaquant/build_rtn_cache.py:100`<br>`prismaquant/sensitivity_probe.py:214` | Distinct. Strips vision config vs. preserves it. |
| `verify_policy` | `prismaquant/joint_served_activation.py:129`<br>`prismaquant/joint_stageb_resources.py:393` | Distinct cache rules and dependency checks. |
| `verify_quanta_coverage` | `prismaquant/joint_head_walk_quanta.py:174`<br>`prismaquant/joint_layer_quanta.py:949` | Distinct. Head-walk roster vs. layer quanta tiling. |

## Preserved exclusions

- Deprecated GGUF code (`export_gguf.py`, `gguf_formats.py`, `gguf_iq_formats.py`,
  `gguf_kl_evaluator.py`) is kept without edits.
- `archive/`, `vendored/` and `serving_runtime_patches/` are not scanned
  (`tools/duplication_inventory.py` `EXCLUDED_PARTS`).
