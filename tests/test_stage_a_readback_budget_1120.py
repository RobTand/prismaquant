"""Preflight prices exact geometry from a launch-bound native declaration."""
from types import SimpleNamespace

import pytest
import torch
from prismaquant import joint_cost_stage_a as stage_a
from prismaquant.joint_adjoint_checkpoints import adjoint_space
import hashlib
import json
from prismaquant.digests import bytes_sha256hex, indent2_json_file_bytes
from prismaquant.stage_a_chain_split import PREP_RECEIPT_SCHEMA
from tests.delegation_recording import record_unary_calls


N_PROBES, STRIDE = 2, 8


def _preflight(tmp_path, budget, *, probe_microbatch=0):
    from prismaquant.joint_adjoint_checkpoints import adjoint_space
    from prismaquant.joint_cost_stage_a import _run_artifact_preflight
    from prismaquant.model_profiles import DefaultProfile

    embed = torch.nn.Embedding(23, 16, device="meta")
    runner = SimpleNamespace(base_model=SimpleNamespace(embed_tokens=embed),
                             dtype=torch.float32, profile=DefaultProfile(), num_layers=2)
    draw = torch.empty((5, 4), dtype=torch.long, device="meta")
    return _run_artifact_preflight(runner, draw, {'n_probes': N_PROBES,
        'probe_microbatch': probe_microbatch,
        'boundary_storage': {'max_auxiliary_bytes': 1 << 20}},
        STRIDE, adjoint_space(tmp_path / 'out'), {'run_used': int(budget), 'override': None})


def _numbers(tmp_path, monkeypatch, *, probe_microbatch=0):
    monkeypatch.delenv('FLUX_JOB_ID', raising=False)
    result = _preflight(tmp_path, 1 << 40, probe_microbatch=probe_microbatch)
    floor, allowance = result['required_floor_bytes'], result['planning_estimate_bytes']
    assert floor < allowance
    return floor, allowance, result


def _bind_spool(tmp_path, monkeypatch, *, spool=True, write_only=False):
    from produced_native_fixtures import publication
    from prismaquant import native_results
    pub = publication(tmp_path / 'launch', spool_bytes=(1 << 24) if spool else None,
        write_only=write_only)
    monkeypatch.setenv('FLUX_JOB_ID', pub.producer['job_id'])
    monkeypatch.setattr(native_results, 'execution_context', lambda: pub.producer)


def test_a_spool_bound_owner_below_its_allowance_refuses_at_the_preflight(
        tmp_path, monkeypatch):
    from prismaquant.joint_cost_stage_a import AdjointIdentityRefused

    floor, allowance, _ = _numbers(tmp_path, monkeypatch)
    between = floor + (allowance - floor) // 2
    _bind_spool(tmp_path, monkeypatch)
    with pytest.raises(AdjointIdentityRefused) as refused:
        _preflight(tmp_path, between)
    message = str(refused.value)
    assert str(floor) in message and str(allowance) in message, message
    assert str(between) in message, message


def test_a_spool_bound_owner_at_its_allowance_passes_as_before(
        tmp_path, monkeypatch):
    floor, allowance, _ = _numbers(tmp_path, monkeypatch)
    _bind_spool(tmp_path, monkeypatch)
    for budget in (allowance, allowance + 1):
        result = _preflight(tmp_path, budget)
        assert result["declared_bytes"] == budget
        assert result["required_floor_bytes"] == floor
        assert result["planning_estimate_bytes"] == allowance


@pytest.mark.parametrize('mode', ['unadmitted', 'no-spool', 'write-only'])
def test_without_a_spool_bound_owner_the_floor_still_gates(tmp_path, monkeypatch, mode):
    from prismaquant.joint_cost_stage_a import AdjointIdentityRefused
    floor, allowance, _ = _numbers(tmp_path, monkeypatch)
    _bind_spool(tmp_path, monkeypatch, spool=mode != 'no-spool', write_only=mode == 'write-only')
    if mode == 'unadmitted':
        monkeypatch.delenv('FLUX_JOB_ID')
    between = floor + (allowance - floor) // 2
    assert _preflight(tmp_path, between)['declared_bytes'] == between
    with pytest.raises(AdjointIdentityRefused, match='hard geometry floor'):
        _preflight(tmp_path, floor - 1)


def test_a_partial_last_batch_is_charged_at_the_full_bound(
        tmp_path, monkeypatch):
    """Five rows at four per batch: a 4-row entry and a 1-row entry.

    The declaration bounds each entry of a group at the bound entry size, the
    full batch's, so a read-back owner's 1-row entries are charged as 4-row
    ones: one per retained boundary group, live probe plane and checkpoint
    copy. The planning allowance prices them at their own size, so a budget
    at that allowance still falls short.
    """

    from prismaquant.joint_cost_stage_a import AdjointIdentityRefused

    _, allowance, result = _numbers(tmp_path, monkeypatch, probe_microbatch=4)
    demand = result["demand"]
    assert demand["remainder_rows"] == 1 and demand["n_full_batches"] == 1
    unit_sets = (demand["n_retained_boundary_groups"] + demand["n_probes"]
                 + demand["n_checkpoints"] * demand["n_probes"])
    charged = allowance + unit_sets * (
        demand["per_full_tensor_nbytes"] - demand["per_remainder_tensor_nbytes"])
    assert charged > allowance
    _bind_spool(tmp_path, monkeypatch)
    with pytest.raises(AdjointIdentityRefused) as refused:
        _preflight(tmp_path, allowance, probe_microbatch=4)
    assert str(charged) in str(refused.value), str(refused.value)
    assert _preflight(tmp_path, charged,
                      probe_microbatch=4)["declared_bytes"] == charged


# Moved from test_stagea_startup_hygiene (PQ #6031).
# Stage A refuses occupied checkpoint paths before GPU work.
#
# R10 left checkpoints/boundary-045. R11 would have failed with FileExistsError
# during capture. These tests check the startup refusal and its boundary.
class _GpuWorkStarted(AssertionError):
    pass


class _PastStartupCheck(AssertionError):
    pass


def _start_stage_a(tmp_path, monkeypatch):
    """Run ``run_adjoint_capture`` up to its first input read.

    The CUDA guard is a no-op, and every GPU entry the startup could reach
    raises ``_GpuWorkStarted``. The prepared-anchor read (``stage_inputs.bound``, the
    first step after the startup checks) raises ``_PastStartupCheck``, so a
    run that passes the occupancy check stops there, before any GPU work.
    """
    from prismaquant import gpu_guard, joint_projection_backend, stage_inputs, joint_statistics_replay
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *a, **kw: None)

    def gpu_work(*_args, **_kwargs):
        raise _GpuWorkStarted("GPU work started")

    monkeypatch.setattr(joint_projection_backend, "prewarm_projection_backend", gpu_work)
    monkeypatch.setattr(stage_a, "GpuPowerSampler", gpu_work)

    def past_check(*_args, **_kwargs):
        raise _PastStartupCheck("startup checks passed")

    monkeypatch.setattr(stage_inputs, "bound", past_check)
    # run_adjoint_capture sets this process-wide; register it for restore.
    monkeypatch.setenv(joint_statistics_replay.ACTIVATION_SCALE_ENV, "0")
    root = tmp_path / "campaign"
    config = {"execution": {"production_act_scales": "0"}, "output_root": str(root)}
    return lambda: stage_a.run_adjoint_capture(
        config, plan_sha256="a" * 64,
        prepared={"path": str(tmp_path / "prepared.json"), "sha256": "b" * 64},
        output_root=root, stride=8)


def test_an_occupied_checkpoint_refuses_before_gpu_work(tmp_path, monkeypatch):
    run = _start_stage_a(tmp_path, monkeypatch)
    occupied = adjoint_space(tmp_path / "campaign") / "checkpoints" / "boundary-045"
    occupied.mkdir(parents=True)
    with pytest.raises(stage_a.AdjointIdentityRefused, match="boundary-045"):
        run()


def test_a_renamed_checkpoint_does_not_block_startup(tmp_path, monkeypatch):
    run = _start_stage_a(tmp_path, monkeypatch)
    checkpoints = adjoint_space(tmp_path / "campaign") / "checkpoints"
    (checkpoints / "boundary-045.r10-superseded-20260922").mkdir(parents=True)
    (checkpoints / "boundary-45").mkdir()
    with pytest.raises(_PastStartupCheck):
        run()


def test_an_empty_space_passes_the_check(tmp_path, monkeypatch):
    run = _start_stage_a(tmp_path, monkeypatch)
    with pytest.raises(_PastStartupCheck):
        run()


# Moved from test_stage_a_routing_1731 (PQ #6031).
# PQ #1731: stage-A capture hashes delegate to digests owners.
#
# Routing: load_prefetch_override must call bytes_sha256hex;
# _write_split_receipt must call indent2_json_file_bytes + bytes_sha256hex.
# run_adjoint_capture_core + run_adjoint_capture share the same one-line
# recipes but are full campaign runners; their rows are pinned by the
# baseline tripwire. Values: byte-identical to the verbatim old spellings.
def _override():
    return {
        "schema": stage_a.PREFETCH_OVERRIDE_INPUT_SCHEMA,
        "reason": "test override",
        "source_prefetch": {
            "max_cache_slots": 8, "prefetch_workers": 2,
            "prefetch_lookahead": 4, "cache_headroom_gb": 1.0,
            "prefetch_min_available_gb": 0.5,
            "require_prefetched_residency": True,
        },
    }


def test_stage_a_hashes_route_to_owners(monkeypatch, tmp_path):
    calls = {
        "dumps": record_unary_calls(monkeypatch, stage_a, "indent2_json_file_bytes"),
        "hash": record_unary_calls(monkeypatch, stage_a, "bytes_sha256hex"),
    }
    override_path = tmp_path / "override.json"
    override_path.write_bytes(json.dumps(_override()).encode())
    loaded = stage_a.load_prefetch_override(override_path)
    assert loaded["reason"] == "test override"
    assert loaded["sha256"] == hashlib.sha256(override_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        stage_a.load_prefetch_override(tmp_path / "missing.json")
    receipt = {"schema": PREP_RECEIPT_SCHEMA, "resume": {"index": 0}}
    out = stage_a._write_split_receipt(tmp_path / "space", receipt)
    from pathlib import Path
    assert out["receipt"]["sha256"] == hashlib.sha256(
        Path(out["receipt"]["path"]).read_bytes()).hexdigest()
    assert len(calls["hash"]) == 2
    assert len(calls["dumps"]) == 1


def test_stage_a_values_match_verbatim_spellings():
    raw = b"\x00\x01stage-a"
    assert bytes_sha256hex(raw) == hashlib.sha256(raw).hexdigest()
    document = {"b": [1, 2], "a": "x"}
    assert indent2_json_file_bytes(document) == (
        json.dumps(document, sort_keys=True, indent=2,
                   allow_nan=False) + "\n").encode()
