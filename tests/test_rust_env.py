"""Unit tests for prismaquant.rust_env."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform

import pytest

from prismaquant.rust_env import (
    ALLOWED_ENV_KEYS,
    KNOWN_CRATES,
    MANIFEST_SCHEMA,
    RustEnvError,
    format_shell_exports,
    load_rust_env,
)


def _write_full_manifest(tmp_path: Path, *, arch: str | None = None) -> tuple[Path, dict[str, Path], dict[str, str]]:
    crates_doc: dict[str, dict[str, object]] = {}
    paths: dict[str, Path] = {}
    shas: dict[str, str] = {}
    for name, (path_env, sha_env, mode_pair) in sorted(KNOWN_CRATES.items()):
        payload = f"fake-elf-{name}".encode("utf-8")
        art = tmp_path / name
        art.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        paths[name] = art
        shas[name] = sha
        entry: dict[str, object] = {
            "kind": "cdylib" if mode_pair is not None else "bin",
            "artifact": name,
            "path": str(art),
            "sha256": sha,
            "path_env": path_env,
            "sha256_env": sha_env,
        }
        if mode_pair is not None:
            entry["mode_env"] = mode_pair[0]
            entry["mode_value"] = mode_pair[1]
        crates_doc[name] = entry

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": MANIFEST_SCHEMA,
                "arch": platform.machine() if arch is None else arch,
                "commit": "0" * 40,
                "short_commit": "000000000",
                "crates": crates_doc,
            }
        ),
        encoding="utf-8",
    )
    return manifest, paths, shas


def test_all_12_crates_and_25_env_keys(tmp_path: Path) -> None:
    manifest, paths, shas = _write_full_manifest(tmp_path)
    env = load_rust_env(manifest)
    assert len(KNOWN_CRATES) == 12
    assert len(ALLOWED_ENV_KEYS) == 25
    assert set(env) == ALLOWED_ENV_KEYS
    for name, (path_env, sha_env, mode_pair) in KNOWN_CRATES.items():
        assert env[path_env] == str(paths[name])
        if sha_env is not None:
            assert env[sha_env] == shas[name]
        if mode_pair is not None:
            assert env[mode_pair[0]] == mode_pair[1]


def test_shell_exports_quoting_and_injection_rejection() -> None:
    quoted = format_shell_exports({"PACT_SOLVE_RS": "/opt/with space/it's/bin"})
    assert quoted == "export PACT_SOLVE_RS='/opt/with space/it'\"'\"'s/bin'"

    with pytest.raises(RustEnvError, match="disallowed env key"):
        format_shell_exports({"EVIL=$(id)": "/bin/true"})
    with pytest.raises(RustEnvError, match="disallowed env key"):
        format_shell_exports({"PATH": "/tmp"})
    with pytest.raises(RustEnvError, match="invalid env value"):
        format_shell_exports({"PACT_SOLVE_RS": "/tmp/bad\x00path"})


def test_rejects_unknown_crate_bad_mode_missing_pin_and_duplicate_json(tmp_path: Path) -> None:
    manifest, _, _ = _write_full_manifest(tmp_path)
    doc = json.loads(manifest.read_text(encoding="utf-8"))

    # Unknown crate in manifest
    bad = json.loads(json.dumps(doc))
    bad["crates"]["evil-crate"] = dict(bad["crates"]["pact-solve-rs"])
    manifest.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RustEnvError, match="unknown crate"):
        load_rust_env(manifest)

    # Bad mode value
    bad = json.loads(json.dumps(doc))
    bad["crates"]["pq-allocator-core-rs"]["mode_value"] = "python"
    manifest.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RustEnvError, match="requires PQ_ALLOCATOR_CORE_ENGINE='rust'"):
        load_rust_env(manifest)

    # Missing required sha256_env pin
    bad = json.loads(json.dumps(doc))
    bad["crates"]["pact-solve-rs"]["sha256_env"] = None
    manifest.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RustEnvError, match="sha256_env must be 'PACT_SOLVE_RS_SHA256'"):
        load_rust_env(manifest)

    # Shell-injection path_env in manifest
    bad = json.loads(json.dumps(doc))
    bad["crates"]["pact-solve-rs"]["path_env"] = "PACT_SOLVE_RS;id"
    manifest.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RustEnvError, match="path_env must be 'PACT_SOLVE_RS'"):
        load_rust_env(manifest)

    # Duplicate crate key in raw JSON
    raw_dup = (
        '{"schema":"' + MANIFEST_SCHEMA + '","arch":"' + platform.machine() + '",'
        '"crates":{"pact-solve-rs":' + json.dumps(doc["crates"]["pact-solve-rs"]) + ","
        '"pact-solve-rs":' + json.dumps(doc["crates"]["pact-solve-rs"]) + "}}"
    )
    manifest.write_text(raw_dup, encoding="utf-8")
    with pytest.raises(RustEnvError, match="duplicate JSON key"):
        load_rust_env(manifest)


def test_arch_mismatch_symlink_and_unpinned_tamper_rejection(tmp_path: Path) -> None:
    manifest, paths, _ = _write_full_manifest(tmp_path, arch="sparc64")
    with pytest.raises(RustEnvError, match="does not match expected arch"):
        load_rust_env(manifest)
    # Explicit expected_arch override succeeds
    env = load_rust_env(manifest, expected_arch="sparc64")
    assert "PACT_SOLVE_RS" in env

    # Symlink rejection (O_NOFOLLOW)
    target = tmp_path / "real-bin"
    target.write_bytes(paths["pact-solve-rs"].read_bytes())
    paths["pact-solve-rs"].unlink()
    paths["pact-solve-rs"].symlink_to(target)
    with pytest.raises(RustEnvError, match="without following symlinks"):
        load_rust_env(manifest, expected_arch="sparc64", crates=["pact-solve-rs"])

    # Unpinned consumer (pq-tessera-allocator-rs) MUST still verify SHA-256 even when verify_sha256=False
    paths["pq-tessera-allocator-rs"].write_bytes(b"tampered-unpinned")
    with pytest.raises(RustEnvError, match="sha256 mismatch"):
        load_rust_env(manifest, expected_arch="sparc64", verify_sha256=False, crates=["pq-tessera-allocator-rs"])
