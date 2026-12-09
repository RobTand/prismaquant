from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from prismaquant import aura_checkpoint_journal, aura_provenance, joint_price_step
import prismaquant.aura_cost as aura
import hashlib
from prismaquant import cost_stage_checkpoint
from prismaquant import production_weight_cache as cache


@pytest.mark.parametrize("length", [39, 41, 63, 65])
def test_aura_git_override_rejects_non_object_id_lengths(monkeypatch, length):
    monkeypatch.setenv("PRISMAQUANT_IDENTITY_GIT_COMMIT", "a" * length)
    with pytest.raises(RuntimeError, match="40- or 64-character"):
        aura_provenance.producer_git_commit()


#: Every module whose code builds, encodes, restores or stamps an AURA
#: checkpoint: the cost driver, the journal, the price step and the provenance
#: recipe itself.
CHECKPOINT_OWNERS = ("aura_cost.py", "aura_checkpoint_journal.py",
                     "joint_price_step.py", "aura_provenance.py")


@pytest.fixture(scope="module")
def committed_producer(tmp_path_factory):
    root = tmp_path_factory.mktemp("aura-producer")
    package = root / "prismaquant"
    package.mkdir()
    for name in CHECKPOINT_OWNERS + ("unrelated.py",):
        (package / name).write_text(f"# recorded {name}\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", "--template=", str(root)], check=True)
    subprocess.run(["git", "add", "prismaquant"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=AURA test", "-c",
                    "user.email=aura@example.invalid", "commit", "--quiet",
                    "-m", "Record the producer"], cwd=root, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                            check=True, capture_output=True, text=True).stdout.strip()
    return root, commit


@pytest.fixture
def producer_git(tmp_path, monkeypatch, committed_producer):
    seed, commit = committed_producer
    root = tmp_path / "producer"
    shutil.copytree(seed, root)
    package = root / "prismaquant"
    monkeypatch.setattr(aura_provenance, "__file__", str(package / "aura_provenance.py"))
    monkeypatch.delenv("PRISMAQUANT_IDENTITY_GIT_COMMIT", raising=False)
    return root, package / "aura_cost.py", commit


def test_dirty_producer_dev_mode_publishes_and_reuses_checkpoint(
    tmp_path, monkeypatch, capsys, producer_git
):
    _root, source, commit = producer_git
    source.write_text("# changed producer\n", encoding="utf-8")
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    assert aura_provenance.checkpoint_git_commit() == commit
    stamp = capsys.readouterr().out
    assert "[DEV-MODE]" in stamp
    assert commit in stamp
    assert "prismaquant/aura_cost.py" in stamp
    checkpoint = tmp_path / "checkpoint"
    identity = {"git_commit": commit, "label": "dirty producer"}
    journal = aura_checkpoint_journal.AuraCheckpointJournal.open(
        checkpoint, resume=False, identity=identity, names=["unit-雪"])
    root, digest = journal.root, journal.identity_sha256
    assert journal.completed == set()
    journal.writer.publish(qname="unit-雪", state={"value": [1.25]})
    retained = {path.relative_to(root): path.read_bytes()
                for path in root.rglob("*") if path.is_file()}
    assert json.loads((root / "manifest.json").read_bytes())["identity"] == identity
    resumed = aura_checkpoint_journal.AuraCheckpointJournal.open(
        root, resume=True, identity=identity, names=["unit-雪"])
    restored = {}
    class Prices:
        def restore_unit(self, name, state):
            restored[name] = state
    assert resumed.identity_sha256 == digest
    assert resumed.resume_units(Prices()) == {"unit-雪"}
    assert restored == {"unit-雪": {"value": [1.25]}}
    assert {path.relative_to(root): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} == retained


def test_checkpoint_open_refuses_an_existing_manifest_without_resume(tmp_path):
    identity = {"fixture": "existing checkpoint"}
    aura_checkpoint_journal.AuraCheckpointJournal.open(
        tmp_path, resume=False, identity=identity, names=[])
    retained = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError) as error:
        aura_checkpoint_journal.AuraCheckpointJournal.open(
            tmp_path, resume=False, identity=identity, names=[])
    assert str(error.value) == f"AURA checkpoint manifest already exists at {tmp_path / 'manifest.json'}; pass --resume to validate and reuse it"
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == retained
    assert identity == {"fixture": "existing checkpoint"}


def test_dirty_producer_certified_mode_keeps_refusal(monkeypatch, capsys, producer_git):
    _root, source, commit = producer_git
    source.write_text("# changed producer\n", encoding="utf-8")
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    with pytest.raises(RuntimeError, match="aura_cost.py differs"):
        aura_provenance.checkpoint_git_commit()
    assert "[DEV-MODE]" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["1", "0"])
def test_git_diff_execution_error_refuses_in_both_modes(
    monkeypatch, capsys, producer_git, mode
):
    root, _source, commit = producer_git
    # HEAD still resolves, but Git cannot read its commit object.
    (root / ".git" / "objects" / commit[:2] / commit[2:]).unlink()
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    assert aura_provenance.producer_git_commit() == commit
    with pytest.raises(RuntimeError, match="AURA checkpoint git identity is not exact"):
        aura_provenance.checkpoint_git_commit()
    assert "[DEV-MODE]" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["1", "0"])
def test_git_diff_timeout_refuses_in_both_modes(monkeypatch, capsys, producer_git, mode):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    real_run = aura_provenance.subprocess.run

    def run(command, **kwargs):
        if command[:2] == ["git", "diff"]:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return real_run(command, **kwargs)

    monkeypatch.setattr(aura_provenance.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        aura_provenance.checkpoint_git_commit()
    assert "[DEV-MODE]" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["1", "0"])
def test_missing_git_refuses_in_both_modes(monkeypatch, capsys, producer_git, mode):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    monkeypatch.setenv("PATH", "/no-aura-git-executable")
    with pytest.raises(RuntimeError, match="cannot resolve git commit"):
        aura_provenance.checkpoint_git_commit()
    assert "[DEV-MODE]" not in capsys.readouterr().out


@pytest.mark.parametrize("owner", CHECKPOINT_OWNERS)
@pytest.mark.parametrize("mode", ["1", "0"])
def test_dirty_producer_keeps_explicit_git_override(
    monkeypatch, capsys, producer_git, mode, owner
):
    root, _source, _commit = producer_git
    (root / "prismaquant" / owner).write_text("# changed producer\n", encoding="utf-8")
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    monkeypatch.setenv("PRISMAQUANT_IDENTITY_GIT_COMMIT", "a" * 40)
    assert aura_provenance.checkpoint_git_commit() == "a" * 40
    assert "[DEV-MODE]" not in capsys.readouterr().out


def test_checkpoint_owner_set_is_the_live_producer_modules():
    # A pathspec naming a file that no longer exists matches nothing, so a
    # renamed owner would silently drop out of the exactness check.
    root = Path(aura_provenance.__file__).resolve().parents[1]
    live = {Path(module.__file__).resolve().relative_to(root).as_posix()
            for module in (aura, aura_checkpoint_journal, joint_price_step,
                           aura_provenance)}
    assert set(aura_provenance.CHECKPOINT_PRODUCER_SOURCES) == live
    assert live == {f"prismaquant/{name}" for name in CHECKPOINT_OWNERS}


@pytest.mark.parametrize("owner", CHECKPOINT_OWNERS)
def test_certified_mode_refuses_drift_in_every_checkpoint_owner(
    monkeypatch, capsys, producer_git, owner
):
    root, _source, commit = producer_git
    (root / "prismaquant" / owner).write_text("# changed producer\n", encoding="utf-8")
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    with pytest.raises(RuntimeError, match=(
            rf"AURA checkpoint git identity is not exact: {re.escape(owner)} "
            rf"differs from commit {commit}; commit it before checkpoint/resume")):
        aura_provenance.checkpoint_git_commit()
    assert "[DEV-MODE]" not in capsys.readouterr().out


@pytest.mark.parametrize("owner", CHECKPOINT_OWNERS)
def test_dev_mode_stamps_drift_in_every_checkpoint_owner(
    monkeypatch, capsys, producer_git, owner
):
    root, _source, commit = producer_git
    (root / "prismaquant" / owner).write_text("# changed producer\n", encoding="utf-8")
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    assert aura_provenance.checkpoint_git_commit() == commit
    stamp = capsys.readouterr().out
    assert "[DEV-MODE]" in stamp
    assert commit in stamp
    assert f"(prismaquant/{owner})" in stamp


def test_owner_refusal_names_each_drifted_owner_and_staged_edits(
    monkeypatch, producer_git
):
    root, _source, commit = producer_git
    package = root / "prismaquant"
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    # The whole-package digest binds every other module; this commit label
    # certifies the checkpoint owners.
    (package / "unrelated.py").write_text("# changed\n", encoding="utf-8")
    assert aura_provenance.checkpoint_git_commit() == commit
    for name in ("joint_price_step.py", "aura_checkpoint_journal.py"):
        (package / name).write_text("# changed producer\n", encoding="utf-8")
    # A staged edit is still not the recorded commit.
    subprocess.run(["git", "add", "prismaquant/joint_price_step.py"], cwd=root, check=True)
    with pytest.raises(RuntimeError, match=(
            "not exact: aura_checkpoint_journal.py, joint_price_step.py differ "
            f"from commit {commit};")):
        aura_provenance.checkpoint_git_commit()


# --- moved from test_aura_digest_routing_1683.py --------------------------------------
# Check actual checkpoint bytes against the retained manifest recipe.

@pytest.mark.parametrize("identity,names", [
    ({"z": 2, "a": {"unicode": "雪", "values": [None, True, -0.0]}},
     ["unit-z", "unit-雪", "unit-a"]),
    ({"empty": [], "nested": {"b": 2, "a": 1}}, []),
])
def test_manifest_publication_preserves_exact_input_bytes(
    tmp_path, monkeypatch, identity, names
):
    source_digest = "d" * 64
    source_files = {"prismaquant/z.py": "b" * 64, "prismaquant/雪.py": "a" * 64}
    monkeypatch.setattr(cache, "_production_cache_source_profile",
                        lambda: (source_digest, source_files))
    identity_bytes = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False).encode("utf-8")
    expected_digest = hashlib.sha256(identity_bytes).hexdigest()
    manifest = {
        "schema": aura_checkpoint_journal.AURA_CHECKPOINT_MANIFEST_SCHEMA,
        "identity": identity,
        "identity_sha256": expected_digest,
        "units": [{"qname": name, "file": str(cost_stage_checkpoint.unit_path(
            tmp_path, name).relative_to(tmp_path))} for name in names],
        "producer_source_sha256": source_digest,
        "producer_source_files_sha256": source_files,
    }
    expected = json.dumps(manifest, indent=2, sort_keys=True,
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert aura_checkpoint_journal._write_aura_checkpoint_manifest(tmp_path, identity, names) == expected_digest
    published = (tmp_path / "manifest.json").read_bytes()
    assert published == expected
    assert not published.endswith(b"\n")
    assert [unit["qname"] for unit in json.loads(published)["units"]] == names
    assert list(tmp_path.iterdir()) == [tmp_path / "manifest.json"]


@pytest.mark.parametrize("bad,error", [
    (float("nan"), ValueError),
    (float("inf"), ValueError),
    ("\ud800", UnicodeEncodeError),
    (object(), TypeError),
])
def test_manifest_encoding_error_preserves_published_bytes(tmp_path, monkeypatch, bad, error):
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"retained checkpoint")
    # Invalid diagnostic data reaches the manifest encoder after identity hashing.
    monkeypatch.setattr(cache, "_production_cache_source_profile", lambda: ("d" * 64, {"bad": bad}))
    with pytest.raises(error):
        aura_checkpoint_journal._write_aura_checkpoint_manifest(tmp_path, {"valid": True}, [])
    assert manifest.read_bytes() == b"retained checkpoint"
    assert list(tmp_path.iterdir()) == [manifest]


def test_aura_checkpoint_refuses_a_boolean_byte_limit(tmp_path):
    writer = aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64)
    path = cost_stage_checkpoint.unit_path(tmp_path, "unit")
    writer.publish(qname="unit", state={"value": 1})
    published = path.read_bytes()
    with pytest.raises(ValueError) as exc:
        writer.publish(qname="unit", state={"value": 2}, max_bytes=True)
    assert str(exc.value) == "checkpoint encoding bytes limit must be a positive integer"
    assert path.read_bytes() == published
