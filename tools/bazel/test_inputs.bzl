"""Inputs a test reads that no static evidence names, each with its reason.

tools/bazel/build_files.py derives every other input from the source. A test
listed here reads files through a root it receives as a parameter, or runs a
child process the analysis can't follow. The remote executor makes such a read
fail rather than pass, which is how an entry is found. Keep each entry to the
files named, and the reason true.

data and deps are labels. modules are repository modules the test runs by a
name no evidence shows; the generator turns each into its library.
"""

TEST_INPUTS = {
    "//tests:test_rust_env": struct(
        data = ["//tools/bazel:rust_bins"],
        reason = "it checks that tools/bazel/runtime.py sets every engine variable from the runfiles rust_bins.",
    ),
    "//tests:test_research_instrument_metadata_boundaries_audit": struct(
        modules = ["experiments/glm_manifest_read.py", "experiments/glm_nfs_row_read.py"],
        reason = "the reader module names are composed from parametrized f-strings.",
    ),
    "//tests:test_campaign_registry_and_rce_guard": struct(
        data = ["//:files/prismaquant", "//:files/tools", "//:files/scripts", "//:files/examples/launchers"],
        reason = "test_complete_loader_policy scans every .py and .sh file under prismaquant, tools, scripts and examples/launchers.",
    ),
    "//tests:test_conftest_names_the_test_environment": struct(
        deps = ["@pq_pip//torch", "@pq_pip//transformers"],
        reason = "it checks the terminal summary names torch and transformers versions, which conftest reads from installed metadata without importing them.",
    ),
    "//tests:test_cost_surrogate_calibration_anchors": struct(
        data = ["//:archive/grouped_kl_2026-05-28/docs/grouped_kl_allocator_results_2026-05-20.md"],
        reason = "tests/fixtures/cost_surrogate_calibration_anchors.json names the source_doc it checks exists.",
    ),
    "//tests:test_duplication_baseline": struct(
        data = ["//:files/prismaquant", "//:files/tools"],
        reason = "tools/duplication_inventory.py scans prismaquant and tools under the root its caller passes.",
    ),
    "//tests:test_gate_node_partition": struct(
        deps = ["@pq_pip//pytest_xdist"],
        modules = ["tools/ci/gate_collect.py"],
        reason = "it runs tools/ci/gate_run.py, whose child pytest loads the gate_collect plugin by name (-p gate_collect) and runs xdist (-n).",
    ),
    "//tests:test_gate_run": struct(
        deps = ["@pq_pip//pytest_xdist"],
        modules = ["tools/ci/gate_collect.py"],
        reason = "its child pytest loads the gate_collect plugin by name (-p gate_collect) and runs xdist (-n).",
    ),
    "//tests:test_io_site_freeze": struct(
        data = ["//:files/prismaquant", "//:files/tools"],
        reason = "it scans every module under prismaquant and tools from a root it computes.",
    ),
    "//tests:test_model_profile_conformance": struct(
        data = ["//:files/prismaquant"],
        reason = "it scans every prismaquant module for readers of each serving spec field (_PACKAGE_ROOT.rglob).",
    ),
    "//tests:test_package_tools_boundary": struct(
        data = ["//:files/prismaquant"],
        reason = "it scans every prismaquant module for imports of tools.",
    ),
    "//tests:test_mul1_ring_embed": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "The test loads compiled embeddings with the pinned vllm-pqx reader and ring method.",
    ),
    "//tests:test_pact_urtq_solve": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test validating Stage 2 fused-group solve against the pinned vllm-pqx runtime contract.",
    ),
    "//tests:test_pqx_export": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test: a release exports only from a solve that is priced with the pinned vllm-pqx runtime contract.",
    ),
    "//tests:test_pqx_export_runtime": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test validating exported DeepSeek-V4.1 releases through the pinned vllm-pqx reader.",
    ),
    "//tests:test_pqx_joint_embed_ple_rd": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "The joint solver test reads compiled embeddings and checks the pinned runtime shard layout.",
    ),
    "//tests:test_pqx_mxl1": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test: MXL1 plans price and export with the pinned vllm-pqx runtime contract.",
    ),
    "//tests:test_pqx_tiered_solve": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test: a release arm is priced with the pinned vllm-pqx runtime contract.",
    ),
    "//tests:test_pqx_universal_mixed": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test verifying mixed-format wire and dequant parity against the pinned vllm-pqx reader.",
    ),
    "//tests:test_pqx_vllm_pqx_contract": struct(
        deps = ["@vllm_pqx_src//:vllm_pqx"],
        reason = "PQX contract lane test validating pqx-1.0 releases and Zstd sidecars through the pinned vllm-pqx reader.",
    ),
    "//tests:test_prismabuild_ban": struct(
        data = ["//:files/prismaquant", "//:files/tools", "//tests:files"],
        reason = "it scans the live source tree for retired execution-system mechanisms.",
    ),
    "//tests:test_profile_export_lanes": struct(
        modules = ["prismaquant/validate_assignments_kl.py", "prismaquant/gguf_kl_evaluator.py"],
        reason = "it imports each lane's kl_evaluator.entrypoint named in lane_specs/*.json.",
    ),
    "//tests:test_serving_runtime_patch_set": struct(
        data = ["//:files/prismaquant/serving_runtime_patches"],
        reason = "it reads each patch set's MANIFEST.json through SERVING_RUNTIME_PATCH_SETS_DIR, a path imported from the module.",
    ),
    "//tests:test_task_suite": struct(
        deps = [
            "@pq_pip//aiohttp",
            "@pq_pip//requests",
            "@pq_pip//tenacity",
            "@pq_pip//tiktoken",
        ],
        reason = "lm-eval LocalCompletionsAPI checks and imports the api extra packages (aiohttp, requests, tenacity, tiktoken), which uv export flattens out of lm-eval's Bazel wheel metadata.",
    ),
    "//tests:test_tool_imports_1304": struct(
        modules = ["scripts/", "tools/"],
        reason = "it parses every file under tools and scripts and imports each prismaquant and tools module they name.",
    ),
}
