"""Content-addressed PrismaQuant runtime snapshot boundary."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import prismaquant_runtime_snapshot as snapshot_tool


REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "prismaquant_runtime_snapshot.py"


def _run(*args: object):
    return subprocess.run(
        [sys.executable, str(TOOL), *(str(value) for value in args)],
        check=False,
        capture_output=True,
        text=True,
    )


def _repository(root: Path) -> tuple[Path, str]:
    source = root / "source"
    (source / "prismaquant").mkdir(parents=True)
    (source / "tools").mkdir()
    (source / "prismaquant" / "__init__.py").write_text("VALUE = 1\n")
    (source / "prismaquant" / "container_runtime_identity.py").write_text("# tool\n")
    (source / "tools" / "prismaquant_runtime_snapshot.py").write_text("# self\n")
    (source / "tools" / "café.py").write_text("# unicode path\n")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git", "-C", str(source), "-c", "user.name=test",
            "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture",
        ],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return source, commit


def test_materialize_is_content_addressed_and_ignores_live_worktree(tmp_path):
    source, commit = _repository(tmp_path)
    cache = tmp_path / "cache"
    first = _run(
        "materialize", "--source-root", source,
        "--cache-root", cache, "--commit", commit,
    )
    assert first.returncode == 0, first.stderr
    payload = json.loads(first.stdout)
    snapshot = Path(payload["snapshot"])
    assert snapshot.is_dir()
    assert payload["commit"] == commit
    assert (snapshot / "prismaquant" / "__init__.py").read_text() == "VALUE = 1\n"
    manifest = snapshot / snapshot_tool.MANIFEST
    raw = manifest.read_bytes()
    record = json.loads(raw)
    entries = record["entries"]
    assert [entry["path"] for entry in entries] == [
        "prismaquant/__init__.py", "prismaquant/container_runtime_identity.py",
        "tools/café.py", "tools/prismaquant_runtime_snapshot.py",
    ]
    assert record["closure_sha256"] == payload["closure_sha256"] == hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert raw == (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

    (source / "prismaquant" / "__init__.py").write_text("VALUE = 2\n")
    repeated = _run(
        "materialize", "--source-root", source,
        "--cache-root", cache, "--commit", commit,
    )
    assert repeated.returncode == 0, repeated.stderr
    assert json.loads(repeated.stdout) == payload
    assert manifest.read_bytes() == raw
    assert (snapshot / "prismaquant" / "__init__.py").read_text() == "VALUE = 1\n"


def test_verify_refuses_mutation_extra_files_and_wrong_transport_hash(tmp_path):
    source, commit = _repository(tmp_path)
    created = _run(
        "materialize", "--source-root", source,
        "--cache-root", tmp_path / "cache", "--commit", commit,
    )
    assert created.returncode == 0, created.stderr
    payload = json.loads(created.stdout)
    verify_args = (
        "verify", "--snapshot", payload["snapshot"],
        "--expected-commit", commit,
        "--expected-tree", payload["tree"],
        "--expected-closure-sha256", payload["closure_sha256"],
    )
    exact = _run(*verify_args)
    assert exact.returncode == 0, exact.stderr

    wrong = list(verify_args)
    wrong[-1] = "0" * 64
    refused_hash = _run(*wrong)
    assert refused_hash.returncode == 2
    assert "caller-attested" in refused_hash.stderr

    snapshot = Path(payload["snapshot"])
    (snapshot / "untracked.txt").write_text("unexpected\n")
    refused_extra = _run(*verify_args)
    assert refused_extra.returncode == 2
    assert "files differ" in refused_extra.stderr


def test_materialize_refuses_abbreviated_commit(tmp_path):
    source, commit = _repository(tmp_path)
    result = _run(
        "materialize", "--source-root", source,
        "--cache-root", tmp_path / "cache", "--commit", commit[:12],
    )
    assert result.returncode == 2
    assert "full lowercase 40-hex" in result.stderr


def test_closure_digest_calls_owner_with_original_entry_bytes(monkeypatch):
    load_owner = getattr(snapshot_tool, "_closure_digest_owner", None)
    assert callable(load_owner)
    owner = load_owner()
    real = owner["bytes_sha256hex"]
    seen = []

    def record(raw):
        seen.append(raw)
        return real(raw)

    monkeypatch.setitem(owner, "bytes_sha256hex", record)
    entries = [{"type": "symlink", "path": "café.py", "target": "a"}, {"path": "z"}]
    expected = b'[{"path":"caf\\u00e9.py","target":"a","type":"symlink"},{"path":"z"}]'
    assert snapshot_tool._closure_sha256(entries) == hashlib.sha256(expected).hexdigest()
    assert seen == [expected]
    with pytest.raises(ValueError, match="Out of range float values"):
        snapshot_tool._closure_sha256([{"bytes": float("inf")}])
    assert seen == [expected]


def test_retained_file_hash_keeps_read_width_and_error_cause(monkeypatch):
    class Reader(io.BytesIO):
        def read(self, size):
            assert size == 8 << 20
            raise cause

    cause = OSError("fixture read failure")
    monkeypatch.setattr(Path, "open", lambda *_: Reader())
    with pytest.raises(snapshot_tool.SnapshotError, match="cannot hash runtime source file") as error:
        snapshot_tool._file_sha256(Path("entry"))
    assert error.value.__cause__ is cause
