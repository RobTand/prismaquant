"""``run_layer_quantum_core`` refuses an unholdable cotangent plane before the load (PQ #1141).

The dispatcher checks the plane against the sealed host bound at admission; a
quantum launched some other way (a resume, a hand launch) still reaches
``run_layer_quantum_core``, whose own check runs before the checkpoint load.
The tests drive the real quantum on the runtime fixture with a policy whose
host bound cannot hold the plane and no scratch pair in the environment. The
driver is what is mutated, not the fixture: with the guard neutralised the
same launch reaches the load, so the guard is what stops it.
"""
from __future__ import annotations

from functools import partial

import pytest

from prismaquant import aura_provenance, joint_adjoint_checkpoints, joint_stageb_resources
from prismaquant.joint_stageb_resources import COTANGENT_SCRATCH_ENV
from prismaquant.production_weight_cache import ProductionWeightCache

import test_joint_cost_quantum_runtime as runtime
from test_quantum_probe_identity_once_1183 import _campaign

#: Owners at zero and a one-byte host bound: any plane is over it.
_POLICY = {
    "budget": {"safety_margin_bytes": 0, "metadata_reserve_bytes": 0,
               "load_buffer_bytes": 0, "read_page_reserve_bytes": 0,
               "retained_render_cap_bytes": 0},
    "limits": {"host_bytes": 1},
}


@pytest.fixture(scope="module")
def sealed_campaign(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PRISMAQUANT_DEV_MODE", "0")
        return _campaign(tmp_path_factory.mktemp("cotangent-campaign"), patch)


@pytest.fixture
def run_quantum(tmp_path, monkeypatch, sealed_campaign):
    single, receipt, output_root = sealed_campaign
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    for name in COTANGENT_SCRATCH_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ProductionWeightCache, "_joint_stage_b_resource_policy",
                        _POLICY, raising=False)

    yield partial(runtime._run_quantum, tmp_path, monkeypatch, single=single,
                  layer=1, receipt=receipt, output_root=output_root,
                  plan_sha="d" * 64, prepared_sha="e" * 64)
    for path in (output_root / "layer-quanta").glob("layer-[0-9]*"):
        path.rename(tmp_path / path.name)


@pytest.fixture
def loads(monkeypatch):
    calls = []

    def load(*args, **kwargs):
        calls.append(1)
        raise InterruptedError("checkpoint load reached")

    monkeypatch.setattr(joint_adjoint_checkpoints, "load_adjoint_checkpoint", load)
    return calls


def test_a_plane_the_host_cannot_hold_refuses_before_the_checkpoint_load(run_quantum, loads):
    with pytest.raises(ValueError, match="cotangent plane is held on the host"):
        run_quantum()
    assert loads == [], "the guard must refuse before the checkpoint is read"


def test_with_the_guard_neutralised_the_same_launch_reaches_the_load(monkeypatch, run_quantum, loads):
    """Mutate the driver: the refusal above is the guard's, not a later failure."""
    monkeypatch.setattr(joint_stageb_resources, "verify_cotangent_plane_fits",
                        lambda *args, **kwargs: None)
    with pytest.raises(InterruptedError, match="checkpoint load reached"):
        run_quantum()
    assert loads == [1]


def test_a_scratch_pair_that_covers_the_plane_passes_the_guard(tmp_path, monkeypatch, run_quantum, loads):
    root, ceiling = COTANGENT_SCRATCH_ENV
    (tmp_path / "scratch").mkdir()
    for name, value in ((root, str(tmp_path / "scratch")), (ceiling, str(1 << 40))):
        monkeypatch.setenv(name, value)
    with pytest.raises(InterruptedError, match="checkpoint load reached"):
        run_quantum()
    assert loads == [1]
