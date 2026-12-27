"""Launch PACT containers with the namespace publication checks."""

from prismaquant import pact_campaign_container as _runner
from prismaquant.pact_campaign_container import (  # noqa: F401
    ADMISSION_SCHEMA, AMBIENT_SETTINGS, BOUNDED_CAPTURE_ENV, CHECKOUT_COMMIT_ENV,
    CONTAINER_CACHE_DIRNAME, CONTAINER_CACHE_ENV, CONTAINER_CACHE_SCRATCH_ENV,
    COTANGENT_SCRATCH_ENV, DEFAULT_GPU_RUNTIME, DEV_MODE_ENV, EXECUTION_SCHEMA,
    EXIT_CLEANUP_FAILED, EXIT_CREATE_FAILED, GPU_RUNTIME_FLAGS, INTERRUPTED_CLEANUP_BUDGET_S,
    LOCAL_SCRATCH_KINDS, NORMAL_CLEANUP_BUDGET_S, NORMAL_EXISTS_RESERVE_S,
    NORMAL_RM_RESERVE_S, NORMAL_RM_STEP_S, PACT_KERNEL_CACHE_ENV, PACT_KERNEL_CACHE_TARGET,
    PODMAN, SAFE_PATH_ENV, SCRATCH_TIERS_ENV, STAGE_B_SPILL_ENV, STAGED_ENV,
    STAGED_MANIFEST_ENV, STAGED_READ_PATH_ENV, STAGED_READ_SHA_ENV, STAGED_SHA_ENV, STAGED_TIERS_ENV,
    canonical_absolute, container_cache_environment, container_cache_scratch_environment,
    container_checkout_commit, container_memory_budget_gb, cotangent_scratch_environment,
    gpu_attachment, guarded_import_root, host_path, image_content_sha256, import_search_roots, inspect_or_load,
    local_scratch_environment, local_scratch_request_environment, mount_paths_overlap, native_admission,
    pinned_source_root, podman_command, prismaquant_source_sha256, refuse_path_symlinks,
    require_namespace_native_profile, require_producer_image, run_owned_container,
    stage2_l3, stage_b_spill_environment, stage_b_spill_tiers_environment,
    staged_input_environment, validate_container, verify_pinned_import,
)

checkout_commit = container_checkout_commit


def main(argv=None):
    from tools.pact_campaign_namespace import validate_namespace_launch

    return _runner.main(argv, namespace_validator=validate_namespace_launch)


if __name__ == "__main__":
    raise SystemExit(main())
