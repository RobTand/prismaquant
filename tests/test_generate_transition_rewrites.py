"""The generator that writes a closed transition's literal source-rewrite table."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tools.generate_transition_rewrites import _hunks, _package_digest, main

ROOT = Path(__file__).resolve().parents[1]
# The ``hashlib:...::_package_digest`` and ``transition_rewrites_cli`` keys in
# this fixture are hand-maintained census entries rather than GoldenTable rows.
FROZEN = json.loads((ROOT / "tests/fixtures/digest_profiles_1301_files.json").read_text(encoding="utf-8"))


def _tree(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def _restore(payload, hunks):
    for old, new in reversed(hunks):
        assert payload.count(new) == 1
        payload = payload.replace(new, old, 1)
    return payload


@pytest.fixture
def trees(tmp_path):
    sealed = {"a.py": "one\ntwo\nthree\nfour\n", "b.py": "keep\n", "c.py": "same\n"}
    executing = {**sealed, "a.py": "one\nTWO\nthree\nfour\n", "new.py": "added\n"}
    argv = ["--sealed-dir", str(_tree(tmp_path / "sealed", sealed)),
            "--executing-dir", str(_tree(tmp_path / "executing", executing))]
    return {"sealed": sealed, "executing": executing, "argv": argv}


def test_the_generated_table_reconstructs_the_sealed_package(trees, tmp_path):
    result = subprocess.run([sys.executable, "-I", "-S", ROOT / "tools/generate_transition_rewrites.py",
                             *trees["argv"], "--new-file", "new.py"], cwd=tmp_path, check=True,
                            capture_output=True, text=True)
    assert {"stdout": result.stdout, "stderr": result.stderr} == FROZEN["transition_rewrites_cli"]
    namespace = {}
    exec(result.stdout, namespace)  # noqa: S102
    rewrites = namespace["_SOURCE_REWRITES"]
    assert set(rewrites) == {"a.py"}
    assert {name: _restore(text, rewrites.get(name, ()))
            for name, text in trees["executing"].items() if name != "new.py"} == trees["sealed"]


def test_an_unnamed_new_file_refuses(trees):
    with pytest.raises(SystemExit, match="new.py"):
        main(trees["argv"])


def test_a_dropped_file_refuses(trees, tmp_path):
    (tmp_path / "executing" / "c.py").unlink()
    with pytest.raises(SystemExit, match="dropped"):
        main([*trees["argv"], "--new-file", "new.py"])


def test_a_stated_sealed_digest_is_required_to_hold(trees):
    with pytest.raises(SystemExit, match="hashes to"):
        main([*trees["argv"], "--new-file", "new.py", "--expect-sealed-sha256", "0" * 64])


@pytest.mark.parametrize("names", [("a.py", "b.py"), ("a/b.py", "a.py")])
def test_package_digest_matches_source_proof_path_order(tmp_path, monkeypatch, names):
    from prismaquant import joint_aura_source_transition as transition

    # Explicit source_proof order: a directory component precedes a.py, even
    # though the POSIX string a.py sorts before a/b.py.
    files = {name: f"payload for {name}\n" for name in names}
    digest = hashlib.sha256()
    for name in names:
        encoded, payload = name.encode(), files[name].encode()
        digest.update(len(encoded).to_bytes(4, "big") + encoded)
        digest.update(len(payload).to_bytes(8, "big") + payload)
    expected = digest.hexdigest()
    sealed = _tree(tmp_path / "sealed", files)
    module = "joint_aura_source_transition.py"
    executing = _tree(tmp_path / "executing", {**files, module: "verifier\n"})
    monkeypatch.setattr(transition, "_SOURCE_REWRITES", {})
    monkeypatch.setattr(transition, "_CONTRACT", {"source_sha256": expected})
    assert transition.source_proof(executing)["reconstructed_source_sha256"] == expected
    # Insertion order, including Git's string-sorted listing, cannot decide it.
    for ordered in (files, dict(reversed(list(files.items())))):
        assert _package_digest({name: text.encode() for name, text in ordered.items()}) == expected
    assert main(["--sealed-dir", str(sealed), "--executing-dir", str(executing),
                 "--new-file", module, "--expect-sealed-sha256", expected]) == 0


def test_package_digest_matches_the_frozen_rows(monkeypatch):
    rows = FROZEN["hashlib:tools/generate_transition_rewrites.py::_package_digest@40:13"]
    one, two = rows["one_record_with_nuls"], rows["two_records"]
    for row in (one, two):
        nul_stream = b"".join(name.encode() + b"\0" + bytes(raw) + b"\0" for name, raw in row["entries"])
        assert nul_stream == b"a\0x\0b\0y\0"
    assert one["outcome"] != two["outcome"]
    for case, row in rows.items():
        files = {name: bytes(payload) if isinstance(payload, list) else payload
                 for name, payload in row["entries"]}
        expected = row["outcome"]
        recording = Mock(wraps=hashlib.sha256())
        with monkeypatch.context() as patch:
            patch.setattr(hashlib, "sha256", lambda: recording)
            if "raised" in expected:
                with pytest.raises((UnicodeEncodeError, TypeError)) as refusal:
                    _package_digest(files)
                exc = refusal.value
                kind = type(exc)
                assert f"{kind.__module__}.{kind.__qualname__}" == expected["raised"], case
                assert str(exc) == expected["text"], case
                assert exc.__cause__ is expected["cause"], case
            else:
                assert {"returned": repr(_package_digest(files))} == expected, case
                frame = b"".join(call.args[0] for call in recording.update.call_args_list)
                assert frame.hex() == row["frame_hex"], case


def test_package_digest_delegates_to_length_framed_owner(monkeypatch):
    import tools.generate_transition_rewrites as generator

    owner_cls = generator.LengthFramedSourceSha256
    recorded: list[tuple[str, bytes]] = []
    owner_digests: list[str] = []

    class _OwnerSpy:
        def __init__(self) -> None:
            self._inner = owner_cls()

        def update(self, name: str, payload: bytes) -> None:
            recorded.append((name, payload))
            self._inner.update(name, payload)

        def hexdigest(self) -> str:
            digest = self._inner.hexdigest()
            owner_digests.append(digest)
            return digest

    monkeypatch.setattr(generator, "LengthFramedSourceSha256", _OwnerSpy)
    got = _package_digest({"a.py": b"1", "a/b.py": b"2"})
    assert recorded == [("a/b.py", b"2"), ("a.py", b"1")]
    assert owner_digests == [got]


def test_each_hunk_is_unique_in_both_files():
    """A repeated line is grown with context until both sides name one place."""
    old = "x\ny\nx\ny\nEND\n"
    new = "x\ny\nx\nZ\nEND\n"
    pairs = _hunks(old, new)
    assert pairs
    for old_snippet, new_snippet in pairs:
        assert old.count(old_snippet) == 1
        assert new.count(new_snippet) == 1
    assert _restore(new, pairs) == old


def test_sealed_git_tree_reads_committed_bytes_and_skips_bytecode(tmp_path):
    from tools.generate_transition_rewrites import _sealed_tree

    package = _tree(tmp_path / "package", {"a.py": "sealed", "data.txt": "data",
        "a.pyc": "cache", "b.pyo": "cache", "__pycache__/keep.txt": "cache"})
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-f", "package"], check=True)
    subprocess.run([*git, "-c", "user.name=Test", "-c", "user.email=test@invalid",
                    "commit", "-qm", "test package"], check=True)
    (package / "a.py").write_text("changed")
    (package / "untracked.py").write_text("untracked")
    assert _sealed_tree("HEAD", "package", tmp_path) == {"a.py": b"sealed", "data.txt": b"data"}
    assert (package / "a.py").read_text() == "changed"
