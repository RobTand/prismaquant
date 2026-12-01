"""The no-slice Stage B head walk honours the plan's encoder reuse (PQ #1023).

A record without a head slice runs the whole-journal intake inside the
quantum. That call omitted ``historical_encoder_reuse``, so a plan that admits
a historical encoder seal (the GLM plan does: the Stage B pin's seal is not
the checkpoint's) was admitted by Stage A, the prepare and the slice producer
and refused only here. The walk now passes the plan's allowance, like every
other intake of the same journal.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
from cpu_staged_fixtures import empty_native_staged_inputs, native_staged_state  # noqa: F401


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def producer_digest():
    from prismaquant.aura_provenance import producer_package_sha256

    return producer_package_sha256()


@pytest.fixture
def legacy_walk(tmp_path, monkeypatch, empty_native_staged_inputs, producer_digest):
    """``run_layer_quantum`` up to its no-slice intake, GPU body stubbed."""
    import prismaquant.aura_provenance as provenance
    import prismaquant.gpu_guard as gpu_guard
    import prismaquant.joint_cost_quantum as quantum
    import prismaquant.joint_projection_backend as backend
    import prismaquant.tessera_joint_aura as aura

    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *a, **k: None)
    monkeypatch.setattr(backend, "executing_image", lambda: "fixture-image")
    monkeypatch.setattr(backend, "prewarm_projection_backend",
                        lambda *a, **k: SimpleNamespace(identity={"name": "torch"}))
    monkeypatch.setattr(quantum, "bind_joint_served_quantizer", lambda formats: {})
    monkeypatch.setattr(quantum.GpuPowerSampler, "start", lambda self: self)
    monkeypatch.setattr(provenance, "producer_package_sha256", lambda: producer_digest)
    monkeypatch.setattr(aura, "_preflight_run_prepared", lambda *a, **k: None)
    monkeypatch.setenv(aura.ACTIVATION_SCALE_ENV, "0")

    def intake(inputs, **kwargs):
        raise _Stop(kwargs)

    monkeypatch.setattr(aura, "load_measured_anchor_input", intake)
    prepared = tmp_path / "prepared.json"
    raw = b'{"formats_by_qname": {}}'
    prepared.write_bytes(raw)
    record = {"layer": 1, "quantum_id": "layer-001", "identity_sha256": "a" * 64,
              "campaign": {}, "adjoint": {"slice_sha256": "b" * 64},
              "output_space": {"root": str(tmp_path / "space")}}
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    bf16 = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction

    def run(**overrides):
        config = {"model": "fixture", "inputs": {},
                  "execution": {"production_act_scales": "0"}, **overrides}
        with pytest.raises(_Stop) as stopped:
            quantum.run_layer_quantum(
                config, record=record, adjoint_slice={}, plan_sha256="c" * 64,
                prepared={"path": str(prepared),
                          "sha256": hashlib.sha256(raw).hexdigest()},
                output_root=tmp_path)
        return stopped.value.args[0]

    try:
        yield run
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bf16


def test_legacy_walk_passes_the_plan_reuse_policy(legacy_walk):
    policy = {"schema": "prismaquant.tessera_joint_aura.historical_encoder_reuse.v1",
              "fixture": True}
    kwargs = legacy_walk(historical_encoder_reuse=policy)
    assert kwargs["historical_encoder_reuse"] == policy


def test_legacy_walk_without_a_policy_stays_strict(legacy_walk):
    kwargs = legacy_walk()
    assert kwargs["historical_encoder_reuse"] is None
