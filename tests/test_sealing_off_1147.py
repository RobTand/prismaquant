"""Sealing is off unless a run asks for it (PQ #1147).

Rob, 2026-09-24: "All sealing should be disabled until further notice." Dev
mode is the default: ``PRISMAQUANT_DEV_MODE`` unset (or anything but ``0``)
prints a ``[DEV-MODE]`` line at every run-gate seal and continues. ``0`` is
certified mode, where every seal refuses exactly as before.

``tests/conftest.py`` sets ``0`` for every test, so each test here unsets the
variable explicitly: the unset default is what these tests pin.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

from prismaquant import dev_mode
from prismaquant.cost_stage_checkpoint import canonical_json_sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

ENV = dev_mode.DEV_MODE_ENV
ONE, TWO = "1" * 64, "2" * 64


@pytest.fixture
def unset(monkeypatch, capsys):
    """The default: the variable unset. Returns a reader of captured stdout."""
    monkeypatch.delenv(ENV, raising=False)
    capsys.readouterr()
    return lambda: capsys.readouterr().out


# -- the switch --------------------------------------------------------------

@pytest.mark.parametrize("value,dev", [
    (None, True), ("", True), ("1", True), ("yes", True), ("0", False)])
def test_dev_mode_is_on_unless_the_variable_is_zero(value, dev):
    environ = {} if value is None else {ENV: value}
    assert dev_mode.dev_mode_enabled(environ) is dev


def test_the_unset_default_is_dev_mode(unset):
    assert dev_mode.dev_mode_enabled() is True


# -- the helper --------------------------------------------------------------

class _Refused(ValueError):
    pass


def test_seal_check_agrees_silently(unset):
    assert dev_mode.seal_check("plan", "a", "a", where="here") is True
    assert unset() == ""


@pytest.mark.parametrize("refusal", [
    _Refused("the original message"),
    lambda: _Refused("the original message"),
])
def test_certified_mode_raises_the_sites_own_refusal(monkeypatch, refusal):
    monkeypatch.setenv(ENV, "0")
    with pytest.raises(_Refused, match="^the original message$"):
        dev_mode.seal_check("plan", "a", "b", where="here", refusal=refusal)


def test_certified_mode_builds_a_message_from_a_class(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    with pytest.raises(_Refused, match="here: plan differs"):
        dev_mode.seal_check("plan", "a", "b", where="here", refusal=_Refused)


def test_dev_mode_prints_both_values_and_continues(unset):
    assert dev_mode.seal_check(
        "policy", {"budget": {"workspace_reserve_bytes": 1}},
        {"budget": {"workspace_reserve_bytes": 2}}, where="here",
        refusal=_Refused("never")) is False
    out = unset()
    assert out.startswith("[DEV-MODE] seal policy differs at "
                          "budget.workspace_reserve_bytes (here): expected 1, actual 2")


def test_dev_mode_names_an_input_it_did_not_compute(unset):
    assert dev_mode.seal_check("source", {"schema": "x"}, dev_mode.NOT_COMPUTED,
                               where="here") is False
    assert "[DEV-MODE] seal source not computed (here)" in unset()


def test_same_overrides_equality(unset, monkeypatch):
    assert dev_mode.seal_check("status", "running", "complete", where="here",
                               same=True) is True
    monkeypatch.setenv(ENV, "0")
    with pytest.raises(RuntimeError, match="status differs"):
        dev_mode.seal_check("status", "running", "running", where="here", same=False)


# -- the campaign join --------------------------------------------------------


def _restamp_probe(root, quantum, field, value, *, first_only=False):
    """Rewrite a quantum's joint rows with ``probe_identity[field] = value``.

    Every digest over the probe identity is recomputed, so each row still
    validates on its own. Returns ``(rewritten, joint_rows)``.
    """
    import pickle

    from prismaquant.joint_aura_rows import joint_identity_sha256

    path = root / "layer-quanta" / quantum / "cost.pkl"
    payload = pickle.loads(path.read_bytes())
    rewritten = total = 0
    for rows in payload["costs"].values():
        for fmt, entry in list(rows.items()):
            if not isinstance(entry, dict) or "error" in entry:
                continue
            total += 1
            if first_only and rewritten:
                continue
            entry = copy.deepcopy(entry)
            entry["probe_identity"][field] = value
            operator = entry["joint_operator_identity"]
            digest = joint_identity_sha256(entry["probe_identity"])
            entry["probe_identity_sha256"] = operator["probe_identity_sha256"] = digest
            entry["joint_operator_identity_sha256"] = joint_identity_sha256(operator)
            rows[fmt] = entry
            rewritten += 1
    path.write_bytes(pickle.dumps(payload))
    return rewritten, total


_PROBE_IDENTITY = {
    "schema": "prismaquant.joint_aura.probes.v2", "calibration_sha256": "1" * 64,
    "calibration_shape": [2, 4], "calibration_dtype": "torch.int64", "n_probes": 2,
    "seed_base": 1, "token_scope": "all", "temperature": 1.0,
    "distribution": "rademacher", "normalization": "global_kl_fisher",
    "source_model": {"content_sha256": "2" * 64}, "source_execution": {"schema": "v1"},
    "producer_source_sha256": "3" * 64,
    "arithmetic": {"dtype": "torch.bfloat16", "execution_partition": {"rows": 2}},
}


@pytest.mark.parametrize('field,value,wall', [
    ('calibration_sha256', '9' * 64, True), ('calibration_shape', [1, 4], True),
    ('calibration_dtype', 'torch.int32', True), ('n_probes', 3, True), ('seed_base', 7, True),
    ('token_scope', 'tail', True), ('temperature', 2.0, True),
    ('normalization', 'mean_per_weight', True), ('distribution', 'gaussian', True),
    ('noise_layout', {'rows': 2}, True), ('source_model', {'content_sha256': '8' * 64}, False),
    ('source_execution', {'schema': 'v2'}, False), ('producer_source_sha256', '9' * 64, False),
    ('arithmetic', {'dtype': 'torch.float16', 'execution_partition': {'rows': 2}}, False),
    ('arithmetic', {'dtype': 'torch.bfloat16', 'execution_partition': {'rows': 4}}, False),
])
def test_row_mathematics_is_separate_from_provenance(field, value, wall):
    from prismaquant.joint_aura_rows import probe_identity_walls_differ
    assert probe_identity_walls_differ(_PROBE_IDENTITY, {**_PROBE_IDENTITY, field: value}) is wall


# -- the quantum record and the stage-A header ---------------------------------


CAMPAIGN = {"plan_sha256": "a" * 64, "prepared_sha256": "b" * 64,
            "read_manifest_sha256": "c" * 64, "unit_roster_sha256": "d" * 64,
            "campaign_scope": {"campaign": "sealed"}}


# -- the joint projection qualification ------------------------------------------

def test_a_runtime_that_differs_from_the_qualification_runs(unset, monkeypatch):
    from prismaquant.joint_projection_backend import _require_runtime

    expected = {"image": "sha256:" + "a" * 64, "torch": "2.11.0+cu130"}
    actual = {"image": "sha256:" + "b" * 64, "torch": "2.11.0+cu130"}
    _require_runtime(actual, expected)
    assert "[DEV-MODE] seal joint projection runtime identity differs at image" in unset()
    monkeypatch.setenv(ENV, "0")
    with pytest.raises(RuntimeError, match="unqualified runtime identity: image"):
        _require_runtime(actual, expected)


# -- the dispatchers and the prepared completion ---------------------------------


# -- forward recovery -----------------------------------------------------------


# -- AURA checkpoints --------------------------------------------------------------

def test_an_aura_lineage_of_another_producer_is_reused_by_default(tmp_path, monkeypatch, capsys):
    from tests.test_dev_mode_provenance_gates import _aura_run

    _, first = _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=False)
    monkeypatch.delenv(ENV, raising=False)
    capsys.readouterr()
    context, payload = _aura_run(tmp_path, monkeypatch, source_sha="b" * 64, resume=True)
    assert "[DEV-MODE] seal AURA checkpoint identity differs" in capsys.readouterr().out
    assert context.install_calls == 0
    assert repr(payload["costs"]) == repr(first["costs"])
    assert not sorted(tmp_path.glob("checkpoints.dev-archived-*"))


def test_aura_units_without_a_manifest_are_archived_and_recomputed_by_default(
        tmp_path, monkeypatch, capsys):
    """Units with no manifest have no recorded identity to be reused under.
    Dev mode archives the lineage whole and recomputes, as it did before
    PQ #1147; certified mode refuses, as before."""
    from tests.test_dev_mode_provenance_gates import _aura_run

    _, first = _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=False)
    root = tmp_path / "checkpoints"
    (root / "manifest.json").unlink()
    units = sorted(path.name for path in (root / "units").glob("*.pkl"))
    assert units
    with pytest.raises(RuntimeError, match="without a manifest"):
        _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=True)
    assert not sorted(tmp_path.glob("checkpoints.dev-archived-*"))
    monkeypatch.delenv(ENV, raising=False)
    capsys.readouterr()
    context, payload = _aura_run(tmp_path, monkeypatch, source_sha="a" * 64, resume=True)
    assert "[DEV-MODE] archived AURA checkpoint lineage" in capsys.readouterr().out
    archived = sorted(tmp_path.glob("checkpoints.dev-archived-*"))
    assert len(archived) == 1
    assert sorted(path.name for path in (archived[0] / "units").glob("*.pkl")) == units
    assert (root / "manifest.json").is_file()
    assert context.install_calls > 0
    assert repr(payload["costs"]) == repr(first["costs"])


# -- the boundary generation a chain resume reopens -----------------------------

def _bound_generation(tmp_path):
    """An interrupted run's boundary generation: status ``running``."""
    from prismaquant.streamed_boundary_artifacts import BOUNDARY_STORAGE_SCHEMA, StreamedBoundaryArtifacts

    config = {"schema": BOUNDARY_STORAGE_SCHEMA, "directory": str(tmp_path / "exact"),
              "max_resident_bytes": 1 << 20, "max_auxiliary_bytes": 1 << 20,
              "max_artifact_bytes": 1 << 20, "prefetch_batches": 4}
    owner = StreamedBoundaryArtifacts(config)
    owner.bind({"source_model": "fixture"}, n_probes=2, published=True)
    (owner.directory / "entries").mkdir(exist_ok=True)
    return config, dict(owner.session)


@pytest.mark.parametrize("field,value", [
    ("max_resident_bytes", 1 << 21), ("max_auxiliary_bytes", 1 << 21),
    ("max_artifact_bytes", 1 << 21)])
def test_rebind_stamps_a_byte_ceiling_difference(tmp_path, unset, monkeypatch, field, value):
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    config, session = _bound_generation(tmp_path / "dev")
    owner = StreamedBoundaryArtifacts({**config, field: value})
    owner.rebind(session, identity={"source_model": "fixture"}, n_probes=2)
    assert f"[DEV-MODE] seal boundary storage policy differs at {field}" in unset()
    assert owner.session == session
    # The dev rebind republished the generation under its own ceilings, so
    # certified mode is shown on a generation of its own.
    config, session = _bound_generation(tmp_path / "certified")
    monkeypatch.setenv(ENV, "0")
    with pytest.raises(RuntimeError, match="another boundary storage policy"):
        StreamedBoundaryArtifacts({**config, field: value}).rebind(
            session, identity={"source_model": "fixture"}, n_probes=2)


@pytest.mark.parametrize("field,value", [
    ("prefetch_batches", 8), ("schema", "prismaquant.aura.boundary_storage.v2")])
def test_rebind_refuses_a_boundary_layout_difference(tmp_path, unset, field, value):
    """The schema, the capture order and the read window lay out the stored
    entries: a wall in dev mode too (PQ #1147)."""
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    config, session = _bound_generation(tmp_path)
    running = {**config, field: value}
    if value == "prismaquant.aura.boundary_storage.v2":
        running["capture_order"] = "layer_major"
    with pytest.raises(RuntimeError, match="another boundary storage policy"):
        StreamedBoundaryArtifacts(running).rebind(
            session, identity={"source_model": "fixture"}, n_probes=2)
    assert "[DEV-MODE]" not in unset()


@pytest.mark.parametrize("status", ["complete", "attached", "retained"])
def test_rebind_refuses_a_generation_that_did_not_stop_partway(tmp_path, unset, status):
    """Another owner or reader holds it: a wall in dev mode too (PQ #1147)."""
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    config, session = _bound_generation(tmp_path)
    path = Path(config["directory"]) / session["generation"] / "generation.json"
    document = json.loads(path.read_text())
    document["status"] = status
    path.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match=f"status is '{status}'"):
        StreamedBoundaryArtifacts(config).rebind(
            session, identity={"source_model": "fixture"}, n_probes=2)
    assert "[DEV-MODE]" not in unset()
