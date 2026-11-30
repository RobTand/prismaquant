"""Plan admission checks campaign chain bindings before CUDA (PQ #1293).

Without the inputs check, prepare raised KeyError after projection prewarm.
See run-01 S3 of ``issues-pq-1293-nonrelease-20261001-v1/run-01``.
Stage B can bind a subset of the chain (PQ #1024).
"""
from __future__ import annotations

import hashlib
import json

import pytest


@pytest.fixture
def plan(tmp_path):
    return {
        "schema": "prismaquant.tessera_joint_aura.plan.v1",
        "model": "fixture", "inputs": {}, "output_root": str(tmp_path / "run"),
        "canonical_capture": {"path": "fixture-capture", "sha256": "b" * 64},
        "calibration_input": {"path": "fixture", "sha256": "a" * 64},
        "execution": {"n_calib_samples": 512, "calib_seqlen": 512, "probe_microbatch": 1,
                      "n_probes": 4, "seed_base": 7000, "token_scope": "all", "temperature": 1.0,
                      "production_act_scales": "0"},
        "profile_tool": "cprofile", "max_render_bytes": 1024, "max_gpu_bytes": 2048,
        "min_free_gib": 0,
        "source_prefetch": {"max_cache_slots": 24, "prefetch_workers": 4, "prefetch_lookahead": 4,
                            "cache_headroom_gb": 4.0, "prefetch_min_available_gb": 2.0,
                            "require_prefetched_residency": True},
    }


def _write(tmp_path, config):
    path = tmp_path / "plan.json"
    raw = json.dumps(config).encode()
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_plan_without_inputs_is_refused_at_admission_by_name(tmp_path, plan):
    """The run-01 S3 shape: no ``inputs`` block, refused at load, not in CUDA."""
    from prismaquant.tessera_joint_aura import load_joint_anchor_plan

    del plan["inputs"]
    path, sha = _write(tmp_path, plan)
    with pytest.raises(ValueError, match="campaign chain"):
        load_joint_anchor_plan(path, sha)


def test_plan_without_canonical_capture_is_refused_at_admission_by_name(tmp_path, plan):
    """Refused by name at load, not as a bare KeyError inside prepare.

    This admits nothing new: every prepare arm reads
    ``config["canonical_capture"]`` bare (``_prepare_source_owner``,
    ``prepare_cache``), and a campaign scope's artifacts always name it
    (``joint_catalog_extension.SCOPE_ARTIFACT_BINDINGS``), so a plan without
    the binding never executed -- it died later, after the prewarm.
    """
    from prismaquant.tessera_joint_aura import load_joint_anchor_plan

    del plan["canonical_capture"]
    path, sha = _write(tmp_path, plan)
    with pytest.raises(ValueError, match="canonical capture"):
        load_joint_anchor_plan(path, sha)


@pytest.mark.parametrize("defer_pool_reads", [False, True])
def test_malformed_chain_binding_is_refused_at_admission_by_shape(
        tmp_path, plan, defer_pool_reads):
    """A bound chain key that is not a path/SHA256 pair refuses by name.

    Shape-only: the admission reads the parsed plan and never touches the
    bound file, so the deferred Stage B load still stats nothing (PQ #1024).
    """
    from prismaquant.tessera_joint_aura import load_joint_anchor_plan

    plan["inputs"]["census"] = {"path": "census.json"}
    path, sha = _write(tmp_path, plan)
    with pytest.raises(ValueError, match="census.*path/SHA256"):
        load_joint_anchor_plan(path, sha, defer_pool_reads=defer_pool_reads)


def test_chain_loader_names_missing_chain_keys(tmp_path):
    """The walk's own admission names every missing key, once, in one refusal."""
    from prismaquant.tessera_joint_aura import (
        HEAD_WALK_INPUT_KEYS, load_measured_anchor_input)

    with pytest.raises(ValueError) as exc:
        load_measured_anchor_input({})
    message = str(exc.value)
    for key in HEAD_WALK_INPUT_KEYS:
        assert key in message, f"{key} is not named in the refusal: {message}"


def test_synthesize_census_read_names_a_missing_binding(tmp_path, plan):
    """The standalone synthesis census read refuses by name, not by KeyError."""
    from prismaquant.tessera_joint_aura import synthesize_renders

    _, sha = _write(tmp_path, plan)
    with pytest.raises(ValueError, match="census"):
        synthesize_renders(plan, plan_sha256=sha,
                           mirror_root=str(tmp_path / "mirror"))


def test_plan_binding_a_subset_still_admits(tmp_path, plan):
    """The Stage B quantum shape (PQ #1024) keeps loading, both modes."""
    from prismaquant.tessera_joint_aura import load_joint_anchor_plan

    boundaries = tmp_path / "pool" / "boundaries"
    boundaries.mkdir(parents=True)
    plan["execution"]["boundary_storage"] = {
        "schema": "prismaquant.aura.boundary_storage.v1",
        "directory": str(boundaries),
        "max_resident_bytes": 1, "max_auxiliary_bytes": 1,
        "max_artifact_bytes": 1, "prefetch_batches": 1}
    path, sha = _write(tmp_path, plan)
    assert load_joint_anchor_plan(path, sha) == plan
    assert load_joint_anchor_plan(path, sha, defer_pool_reads=True)
