"""Check prepared records, checkpoint identity, and container settings in dev mode."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from cpu_staged_fixtures import empty_native_staged_inputs, native_staged_state
import torch

from prismaquant import aura_provenance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from container_inspection_fixture import inspection
from prismaquant import dev_mode
from prismaquant.digests import DIRECT_UTF8_STRICT, file_sha256hex
from prismaquant.joint_head_walk_quanta import PREPARED_SCHEMA
from prismaquant.joint_stage_b_head import verify_stage_preparation
from prismaquant.stage_inputs import read_bound
from streamed_cost_checkpoints_fixtures import _dense_runner, _DenseTinyLM
from test_streamed_cost_checkpoints import _anchored_streamed_aura

DEV_ENV = dev_mode.DEV_MODE_ENV


# prepared-record digest comparisons in the run path

def _prepared_completion(tmp_path):
    prepared = tmp_path / "prepared.json"
    prepared.write_text(json.dumps({
        "schema": PREPARED_SCHEMA, "status": "complete",
        "plan_sha256": "a" * 64, "implementation_sha256": "b" * 64}))
    binding = {"path": str(prepared), "sha256": file_sha256hex(prepared)}
    return json.loads(read_bound(binding, "prepared completion"))


def test_prepared_digest_mismatch_still_refuses_without_dev_mode(tmp_path):
    completion = _prepared_completion(tmp_path)
    with pytest.raises(ValueError, match="prepared plan_sha256"):
        verify_stage_preparation(completion, plan_sha256="c" * 64,
                                 implementation_sha256="b" * 64,
                                 reader_identity=None, projection_backend=None)
    with pytest.raises(ValueError, match="prepared implementation_sha256"):
        verify_stage_preparation(completion, plan_sha256="a" * 64,
                                 implementation_sha256="d" * 64,
                                 reader_identity=None, projection_backend=None)


def test_prepared_digest_mismatch_is_recorded_under_dev_mode(tmp_path, monkeypatch, capsys):
    completion = _prepared_completion(tmp_path)
    monkeypatch.setenv(DEV_ENV, "1")
    verify_stage_preparation(completion, plan_sha256="c" * 64,
                             implementation_sha256="d" * 64,
                             reader_identity=None,
                             projection_backend=None)
    assert completion["plan_sha256"] == "a" * 64
    out = capsys.readouterr().out
    # The loud warning names BOTH digests, for both digest bindings.
    for stored, running in (("a" * 64, "c" * 64), ("b" * 64, "d" * 64)):
        assert stored in out and running in out
    assert "DEV-MODE" in out


def test_prepared_non_digest_fields_still_wall_under_dev_mode(tmp_path, monkeypatch):
    completion = _prepared_completion(tmp_path)
    monkeypatch.setenv(DEV_ENV, "1")
    with pytest.raises(ValueError, match="prepared reader_identity"):
        verify_stage_preparation(completion, plan_sha256="a" * 64,
                                 implementation_sha256="b" * 64,
                                 reader_identity={"reader": "other"},
                                 projection_backend=None)


# ----------------------------------------------------------------- gate 3: a
# checkpoint-lineage identity mismatch is reused under dev (PQ #1147)

def _aura_run(tmp_path, monkeypatch, *, source_sha, resume):
    """One durable streamed AURA run; returns ``(streaming context, payload)``.

    The context's ``install_calls`` counts layer installs, so zero means every
    unit came from the checkpoint lineage. (Until 2026-09-25 this ran the
    resident path against a codebook cache identity; that lane was archived,
    #1304, and durable AURA checkpoints are streamed-only.)
    """
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "7" * 40)
    monkeypatch.setattr(aura_provenance, "producer_package_sha256", lambda: source_sha)
    torch.manual_seed(2026)
    state = {name: value.detach().clone()
             for name, value in _DenseTinyLM().state_dict().items()}
    _model, context, runner = _dense_runner(state)
    payload = _anchored_streamed_aura(
        runner, torch.tensor([[1, 2, 3, 4]]), tmp_path / "checkpoints",
        resume=resume)
    return context, payload


def test_checkpoint_identity_mismatch_still_refuses_without_dev_mode(tmp_path, monkeypatch):
    _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=False)
    # The iteration changes the producer package; tonight's 752 s failure.
    with pytest.raises(RuntimeError, match="identity mismatch"):
        _aura_run(tmp_path, monkeypatch, source_sha="b" * 64, resume=True)


def test_checkpoint_identity_mismatch_reuses_the_lineage_under_dev_mode(
        tmp_path, monkeypatch, capsys):
    # PQ #1147: dev mode reuses a mismatched lineage with a stamp; it never
    # archives and never recomputes (the 2026-09-19 archive did the work twice).
    _, first = _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=False)
    root = tmp_path / "checkpoints"
    old_manifest = json.loads((root / "manifest.json").read_text())
    monkeypatch.setenv(DEV_ENV, "1")
    context, payload = _aura_run(tmp_path, monkeypatch, source_sha="b" * 64, resume=True)
    out = capsys.readouterr().out
    assert "[DEV-MODE]" in out and "AURA checkpoint identity" in out
    assert "a" * 64 in out and "b" * 64 in out  # both producer digests are named
    assert not sorted(root.parent.glob("checkpoints.dev-archived-*"))
    assert json.loads((root / "manifest.json").read_text()) == old_manifest
    assert context.install_calls == 0  # every unit was reused, none recomputed
    assert repr(payload["costs"]) == repr(first["costs"])


# ----------------------------------------------------------------- gates 4+5:
# dispatch digests become records; PRISMAQUANT_DEV_MODE reaches the container


def _launch_container(monkeypatch, launcher_args):
    from prismaquant import pact_campaign_container as launcher
    monkeypatch.setattr(launcher, "inspect_or_load", lambda _: [inspection()])
    monkeypatch.setattr(launcher, "verify_pinned_import", lambda *args, **kwargs: {})
    monkeypatch.setattr(launcher, "container_checkout_commit", lambda cwd: None)
    monkeypatch.setattr(launcher, "gpu_attachment", lambda *args, **kwargs: (False, "CPU test"))
    executed = []
    from container_admission import stub_launch
    stub_launch(monkeypatch, launcher, executed)
    launcher.main(launcher_args)
    docker_env = dict(item.split("=", 1) for index, item in enumerate(executed[0])
                      if index and executed[0][index - 1] == "--env")
    return docker_env


def test_a_hand_sealed_spec_carries_dev_mode_to_the_container(monkeypatch):
    # The LAYER_READ_THREADS mirror: an env the spec itself declares travels
    # to the container without any dispatch-side merge. The launcher takes
    # the spec as an inline JSON document, exactly as the submitter seals it.
    spec = json.dumps({"container": {"image": "x"},
                       "env": {dev_mode.DEV_MODE_ENV: "1"}})
    docker_env = _launch_container(
        monkeypatch, ["--spec", spec, "--", "python", "-c", "pass"])
    assert docker_env[dev_mode.DEV_MODE_ENV] == "1"
