import re
from pathlib import Path


def _run_pipeline_script() -> str:
    return (
        Path(__file__).resolve().parent.parent / "prismaquant" / "run-pipeline.sh"
    ).read_text()


def _shell_default(script: str, name: str) -> str:
    match = re.search(rf'^\s*:\s*"\$\{{{re.escape(name)}:=([^}}]*)\}}"\s*$',
                      script, re.MULTILINE)
    assert match is not None, f"missing shell default for {name}"
    return match.group(1)


def test_production_recache_default_enabled_after_smoke_ladder():
    script = _run_pipeline_script()

    assert "PRODUCTION_CACHE:=1" in script
    assert "PRODUCTION_RECACHE:=1" in script
    assert "PRODUCTION_RECACHE=0" in script
    assert "PIPELINE_SPEC_PATH:=${WORK_DIR}/artifacts/pipeline_spec.json" in script
    # COST_MODE flipped to `aura` 2026-07-30 (re-vet R2); the flip itself is
    # pinned in tests/test_architecture_doc.py alongside the doc it must match.
    assert "COST_MODE:=aura" in script
    assert "PRODUCTION_CACHE_LEVERS:=gptq,static_act_order,joint_scale_opt" in script
    assert "includes static_act_order" not in script
    assert "production-render-staged|production-render-tail" in script  # exit-2 gate arm
    assert "python3 -m prismaquant.pipeline" in script
    assert "--write-default-production" in script
    # re-vet R11: the spec invocation records the RESOLVED profile, and the
    # allocator only receives --target-profile when one was requested.
    assert "--target-profile \"$TARGET_PROFILE_RESOLVED\"" in script
    assert "--target-profile-default \"$TARGET_PROFILE_DEFAULT\"" in script
    assert "require_lane_supported" in script
    assert ': "${HADAMARD_DUQUANT' not in script
    assert "HADAMARD_DUQUANT:-" in script
    assert "archive/hdq_2026-05-14" in script
    assert "H_DETAIL_DIR" not in script
    assert "LEVER_CACHE_TAG" not in script
    assert "PROD_H_DETAIL_ARGS" not in script


def test_production_render_staged_is_archived_and_blocked():
    """COST_MODE=production-render-staged fails fast (re-vet R17): its own 27B
    result doc improved the last-token-KL screen (0.0232 vs 0.0280) while
    direct WikiText PPL regressed (10.83 vs 8.33) — "Do not ship". See
    archive/production_render_staged_2026-07-30/README.md."""
    script = _run_pipeline_script()

    assert "archive/production_render_staged_2026-07-30" in script
    assert "10.83 vs 8.33" in script
    assert "COST_MODE must be aura" in script
    # The staged execution stages and their knobs are gone.
    assert "--select-tail-output" not in script
    assert "--promotion-qnames-file" not in script
    assert "--bf16-policy" not in script
    assert "PRODUCTION_RENDER_COST_PROMOTE_FRACTION" not in script
    assert "PRODUCTION_RENDER_COST_TAIL_QNAMES" not in script


def test_multi_shot_passes_is_archived_and_blocked():
    """MULTI_SHOT_PASSES>1 fails fast with a pointer to the archive after the
    cross-layer-interaction work landed null. See
    archive/multi_shot_2026-05-19/README.md for the validation record."""
    script = _run_pipeline_script()

    assert "MULTI_SHOT_PASSES" in script
    assert "archive/multi_shot_2026-05-19" in script
    assert ': "${MULTI_SHOT_PASSES' not in script  # no opt-in default; user must explicitly opt out of vanilla


def test_grouped_kl_is_archived_and_blocked():
    """COST_MODE=grouped-kl fails fast with a pointer to the archive after it
    lost the shipped vLLM A/B on Qwen3.6-27B. See
    archive/grouped_kl_2026-05-28/README.md for the validation record."""
    script = _run_pipeline_script()

    # grouped-kl is now a fail-fast dispatch arm pointing at the archive.
    assert "archive/grouped_kl_2026-05-28" in script
    # It is no longer advertised as a valid COST_MODE in the catch-all error.
    assert "COST_MODE must be aura" in script
    assert "grouped-kl" not in script.split("COST_MODE must be", 1)[1].split(
        "\n", 1)[0]
    # The grouped-kl measurement invocation and its env knobs are gone.
    assert "prismaquant.grouped_kl_cost" not in script
    assert "GROUPED_KL_NSAMPLES" not in script
    assert "GROUPED_KL_MAX_LANES" not in script
    # aura is the one ACCEPTED mode since #3448, which is what makes the
    # grouped-kl arm's "Use aura." advice honest.
    assert "production-render-score|production-render)" not in script
    assert "Use aura." in script


def test_mse_promotion_is_archived_and_blocked():
    """MSE_PROMOTION fails fast with a pointer to the archive (re-vet R18).
    The post-frontier local-MSE rewrite lost to both the shipped 4.75 artifact
    and the 5.16 kneedle on 35B and is superseded by the AURA cost. See
    archive/mse_promotion_2026-07-30/README.md."""
    script = _run_pipeline_script()

    assert "archive/mse_promotion_2026-07-30" in script
    assert ': "${MSE_PROMOTION' not in script  # no opt-in default survives
    assert "build_mse_promotion_assignment" not in script
    assert "layer_config_before_mse_promotion" in script  # cited in the gate text
    assert "MSE_PROMOTION_TARGET_BPP" not in script


def test_production_cache_union_is_archived_and_blocked():
    """PRODUCTION_CACHE_UNION fails fast with a pointer to the archive
    (re-vet R18): the smart-union render pre-decided which Linears deserved an
    FP8 rung from a surrogate percentile. See
    archive/union_cache_2026-07-30/README.md."""
    script = _run_pipeline_script()

    assert "archive/union_cache_2026-07-30" in script
    assert ': "${PRODUCTION_CACHE_UNION' not in script
    assert "tools.build_union_cache" not in script


# RETIRED 2026-09-25 (#1304): `test_production_render_score_is_unlicensed_on_a_cb_menu`
# pinned run-pipeline.sh's refusal of COST_MODE=production-render-score on a
# codebook menu. A codebook rung no longer resolves at all (RetiredFormatError,
# tests/test_retired_codebook_refusals_1304.py), so the guard and its test went
# to archive/gridbook_lane_2026-09-02/ with the lane.


# RETIRED 2026-09-02 with the Gridbook codebook lane
# (archive/gridbook_lane_2026-09-02/): two tests that drove the CB export gate
# (`test_cb_export_gate_accepts_inherited_lane_and_wires_strict_producer_policy`,
# `test_cb_activation_scope_is_validated_exported_and_stage_bound`). Their
# subject -- `EXPORT_CONTAINER=nvfp4_cb`'s lane inheritance, strict producer
# policy and CB_ACTIVATION_SCOPE plumbing -- no longer exists; that container
# now `exit 2`s.


# RETIRED 2026-09-02 with the Gridbook codebook lane
# (archive/gridbook_lane_2026-09-02/). Every gate these tests executed --
# the CB learned-bundle trainer-version enum and its four v2 preconditions,
# CB_ACTIVATION_SCOPE, the three `EXPORT_CONTAINER=nvfp4_cb` preconditions,
# and the three CB producer-policy resolutions -- lived behind that container,
# which now `exit 2`s before any of them is reached. They are deleted, not
# skipped: a gate test for a gate that cannot be reached asserts nothing.


def test_retired_codebook_lane_is_refused_by_the_container_gate():
    """Execute the retired-container gate's real predicate.

    Until 2026-09-25 this also executed a `FORMATS == *_CB_*` limb inside the
    `production-render-score` cost mode, because the CB format/cost/render
    plumbing outlived the Gridbook lane (debt D34) and a CB menu was still
    nameable. That plumbing is archived now (#1304), and the registry refuses
    every NVFP4_CB_K* / FP8_CB_K* name with `RetiredFormatError` before any
    stage prices it (pinned per reader in
    `tests/test_retired_codebook_refusals_1304.py`). A shell guard for an input
    the registry already refuses would be a second gate for the same fact.
    """
    import subprocess

    path = (
        Path(__file__).resolve().parent.parent / "prismaquant" / "run-pipeline.sh"
    )
    script = path.read_text()
    assert '== *_CB_*' not in script

    container_cond = None
    for line in script.splitlines():
        if '"$EXPORT_CONTAINER" == "nvfp4_cb"' in line and line.strip().startswith("if "):
            container_cond = line.strip().removeprefix("if ").removesuffix("; then")
            break
    assert container_cond is not None, "retired-container gate not found in script"

    def fires(export_container: str) -> bool:
        proc = subprocess.run(
            ["bash", "-c", f"if {container_cond}; then exit 7; else exit 0; fi"],
            env={"PATH": "/usr/bin:/bin", "EXPORT_CONTAINER": export_container},
            check=False,
        )
        assert proc.returncode in (0, 7), proc.returncode
        return proc.returncode == 7

    assert fires("nvfp4_cb")
    assert not fires("compressed-tensors")
    assert not fires("gguf")


def test_core_recipe_defaults_are_pinned():
    script = _run_pipeline_script()

    assert _shell_default(script, "FORMATS") == "NVFP4,FP8_DYNAMIC,BF16"
    assert _shell_default(script, "TARGET_BITS") == "4.75"
    # re-vet R1: SELECTION_MODE is conditional — surrogate by default,
    # validated-surrogate under a byte budget (an explicit value wins).
    assert ': "${SELECTION_MODE:=surrogate}"' in script
    assert ': "${SELECTION_MODE:=validated-surrogate}"' in script
    assert ': "${TARGET_DISK_GB:=}"' in script
    assert ': "${ARTIFACT_OVERHEAD_RESERVE_BYTES:=}"' in script
    assert '--artifact-overhead-reserve-bytes "$ARTIFACT_OVERHEAD_RESERVE_BYTES"' in script
    assert "TARGET_DISK_GB requires ARTIFACT_OVERHEAD_RESERVE_BYTES" in script
    assert ': "${VALIDATED_FRONTIER_PICK:=budget}"' in script


def test_aura_streaming_identity_path_is_explicit_and_stage_bound():
    from prismaquant.pipeline import STAGE_SETTINGS_KEYS

    script = _run_pipeline_script()

    assert _shell_default(script, "AURA_COST_STREAMING") == "0"
    assert _shell_default(script, "AURA_COST_CHECKPOINT_DIR") == ""
    assert "streamed AURA requires an absolute" in script
    assert "AURA_COST_STREAMING=1" in script
    assert "--streaming --production-anchors" in script
    assert '--checkpoint-dir "$AURA_COST_CHECKPOINT_DIR"' in script
    assert '"AURA_COST_STREAMING=$AURA_COST_STREAMING"' in script
    assert '"AURA_COST_CHECKPOINT_DIR=$AURA_COST_CHECKPOINT_DIR"' in script
    aura_cost_sources = {
        source for _manifest, source in STAGE_SETTINGS_KEYS["aura-cost"]
    }
    assert "AURA_COST_STREAMING" in aura_cost_sources
    assert "AURA_COST_CHECKPOINT_DIR" in aura_cost_sources


def test_aura_streaming_also_streams_and_resumes_empirical_expert_tail():
    from prismaquant.pipeline import STAGE_SETTINGS_KEYS

    script = _run_pipeline_script()
    invocation = script.split("# [2d] Hybrid finalize", 1)[1].split("# 3. Allocator", 1)[0]
    for flag in ("--capture-boundaries", "--unit-format", "--layer-range", "--reduce-units", "--resume"):
        assert flag in invocation
    assert '--checkpoint-dir "$EXPERT_ROOT/${fmt}-${layer}"' in invocation
    assert "AURA_EXPERT_EXECUTION_ARGS" not in invocation
    hybrid_sources = {
        source for _manifest, source in STAGE_SETTINGS_KEYS["aura-hybrid-cost"]
    }
    assert "AURA_COST_STREAMING" in hybrid_sources
    assert "AURA_COST_CHECKPOINT_DIR" in hybrid_sources


def test_large_or_moe_validated_frontier_has_pre_gpu_inplace_gate():
    script = _run_pipeline_script()
    gate = script.split(
        'if [[ "$SELECTION_MODE" == "validated-surrogate" ]]', 1
    )[1].split("# COST_MODE=aura settings", 1)[0]

    assert "--check-frontier-materialization" in gate
    assert '--frontier-materialization "$VALIDATED_FRONTIER_MATERIALIZATION"' in gate
    assert "|| exit $?" in gate


def test_selected_cache_keeps_resident_expert_gate_before_recache():
    script = _run_pipeline_script()
    block = script.split("ensure_raw_cache() {", 1)[1]
    assert script.count('--output "$PROD_CACHE_RAW"') == 1
    assert block.index("ensure_raw_cache production-cache-raw") < block.index("recache_selected production-cache-recached")
    assert block.index("ensure_raw_cache frontier-cache") < block.index("recache_selected frontier-recache")
    build, recache = block.split("python3 -m prismaquant.production_recache", 1)
    assert "--streaming" not in build
    assert '--expert-gate-dataset "$EXPERT_GATE_DATASET"' in build
    assert '--output "$PROD_CACHE_RAW"' in build
    assert '--production-weight-cache "$PROD_CACHE_RAW"' in recache


def test_mtp_format_default_is_bf16():
    assert _shell_default(_run_pipeline_script(), "MTP_FORMAT") == "BF16"
