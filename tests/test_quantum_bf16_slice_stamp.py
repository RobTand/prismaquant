"""The Stage B quantum runs Stage A's bf16 reduction setting (PQ #1065).

Stage A stamps ``allow_bf16_reduced_precision_reduction: false`` into its run
identity when it ran with the flag off, and nothing at PyTorch's default
(PQ #1028). A quantum rebuilds Stage A's chain from its checkpoint, so its
own setting must be the one the slice records: certified mode refuses a
mismatch and names both settings, dev mode records it.
"""
from __future__ import annotations

from types import MappingProxyType

import pytest
import torch

from cpu_staged_fixtures import bind, fixture, native_staged_state  # noqa: F401
from prismaquant.dev_mode import DEV_MODE_ENV
from prismaquant.joint_cost_quantum import (
    QuantumIdentityRefused,
    require_slice_bf16_reduction,
    run_layer_quantum,
)
from prismaquant.joint_replay_regime import REPLAY_REGIME_ENV
from prismaquant.matmul_arithmetic import (
    BF16_REDUCTION_ENV,
    BF16_REDUCTION_FIELD,
)

MATMUL = torch.backends.cuda.matmul


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def staged_binding(tmp_path_factory):
    return MappingProxyType(fixture(tmp_path_factory.mktemp("bf16-slice-staged"))[2])


@pytest.fixture
def stop_at_staged_head(monkeypatch, native_staged_state, staged_binding):
    from prismaquant import joint_stage_b_head, residency_map, tessera_joint_aura

    bind(monkeypatch, staged_binding)
    binder = residency_map.bind_residency_manifest

    def bind_manifest(expected):
        return binder(staged_binding["read_contract_sha256"] if expected is None else expected)

    def read_slice(*_args, **_kwargs):
        raise _Stop()

    monkeypatch.setattr(tessera_joint_aura, "bind_residency_manifest", bind_manifest)
    monkeypatch.setattr(residency_map, "bind_residency_manifest", bind_manifest)
    monkeypatch.setattr(joint_stage_b_head, "read_quantum_head_slice", read_slice)


@pytest.fixture
def launcher(monkeypatch):
    """A CPU launcher: no CUDA gate, no replay regime, flags restored after."""
    import prismaquant.gpu_guard as gpu_guard

    saved = (MATMUL.allow_bf16_reduced_precision_reduction,
             MATMUL.allow_fp16_reduced_precision_reduction, MATMUL.allow_tf32)
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *a, **k: None)
    monkeypatch.delenv(REPLAY_REGIME_ENV, raising=False)
    monkeypatch.delenv(BF16_REDUCTION_ENV, raising=False)
    yield monkeypatch
    (MATMUL.allow_bf16_reduced_precision_reduction,
     MATMUL.allow_fp16_reduced_precision_reduction, MATMUL.allow_tf32) = saved


def _launch(tmp_path, adjoint_slice):
    record = {"layer": 1, "quantum_id": "layer-001", "campaign": {},
              "output_space": {"root": str(tmp_path / "space")},
              "executable_readset": {"head_slice": {"path": "slice.json",
                                                    "sha256": "a" * 64}}}
    return run_layer_quantum(
        {"execution": {}}, record=record, adjoint_slice=adjoint_slice,
        plan_sha256="c" * 64, prepared={"path": "p", "sha256": "b" * 64},
        output_root=tmp_path)


def test_a_slice_stamped_off_refuses_a_quantum_at_the_default(tmp_path, launcher):
    slice_off = {"run_identity": {BF16_REDUCTION_FIELD: False}}
    with pytest.raises(QuantumIdentityRefused) as refused:
        _launch(tmp_path, slice_off)
    message = str(refused.value)
    assert "quantum layer-001" in message
    assert f"{BF16_REDUCTION_FIELD}=False ({BF16_REDUCTION_ENV}=off)" in message
    assert f"{BF16_REDUCTION_FIELD}=True ({BF16_REDUCTION_ENV} unset)" in message
    assert not (tmp_path / "space").exists()


def test_a_quantum_run_off_refuses_an_unstamped_slice(tmp_path, launcher):
    launcher.setenv(BF16_REDUCTION_ENV, "off")
    with pytest.raises(QuantumIdentityRefused) as refused:
        _launch(tmp_path, {"run_identity": {}})
    message = str(refused.value)
    assert message.index(f"({BF16_REDUCTION_ENV} unset)") < message.index(
        f"({BF16_REDUCTION_ENV}=off)")


@pytest.mark.parametrize("env, stamp", [
    (None, {}),
    ("off", {BF16_REDUCTION_FIELD: False}),
])
@pytest.mark.usefixtures("stop_at_staged_head")
def test_matching_settings_reach_the_head(tmp_path, launcher, env, stamp):
    if env is not None:
        launcher.setenv(BF16_REDUCTION_ENV, env)
    with pytest.raises(_Stop):
        _launch(tmp_path, {"run_identity": stamp})


@pytest.mark.usefixtures("stop_at_staged_head")
def test_dev_mode_records_the_mismatch_and_goes_on(tmp_path, launcher, capsys):
    launcher.setenv(DEV_MODE_ENV, "1")
    with pytest.raises(_Stop):
        _launch(tmp_path, {"run_identity": {BF16_REDUCTION_FIELD: False}})
    out = capsys.readouterr().out
    assert "[DEV-MODE] quantum layer-001: Stage A ran its chain with" in out
    assert "recorded, not gated (dev mode)" in out


@pytest.mark.parametrize("identity", [
    {BF16_REDUCTION_FIELD: True},
    {BF16_REDUCTION_FIELD: "off"},
    {BF16_REDUCTION_FIELD: 0},
])
def test_a_malformed_stamp_refuses_in_either_mode(monkeypatch, identity):
    for mode in ("0", "1"):
        monkeypatch.setenv(DEV_MODE_ENV, mode)
        with pytest.raises(QuantumIdentityRefused, match="bf16 reduction stamp"):
            require_slice_bf16_reduction({"run_identity": identity}, True, where="q")


@pytest.mark.parametrize("adjoint_slice", [{}, {"run_identity": None}, None])
def test_a_slice_without_a_run_identity_refuses(adjoint_slice):
    with pytest.raises(QuantumIdentityRefused, match="carries no run identity"):
        require_slice_bf16_reduction(adjoint_slice, True, where="q")

