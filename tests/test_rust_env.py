"""Unit tests for prismaquant.rust_env."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from prismaquant.rust_env import MANIFEST_SCHEMA, RustEnvError, format_shell_exports, load_rust_env


def _write_manifest(tmp_path: Path, payload: bytes = b"fake-elf") -> tuple[Path, Path, str]:
    art = tmp_path / "pact-solve-rs"
    art.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    lib = tmp_path / "libpq_allocator_core_rs.so"
    lib.write_bytes(payload)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": MANIFEST_SCHEMA,
                "arch": "x86_64",
                "commit": "0" * 40,
                "short_commit": "000000000",
                "crates": {
                    "pact-solve-rs": {
                        "kind": "bin",
                        "artifact": "pact-solve-rs",
                        "path": str(art),
                        "sha256": sha,
                        "path_env": "PACT_SOLVE_RS",
                        "sha256_env": "PACT_SOLVE_RS_SHA256",
                    },
                    "pq-allocator-core-rs": {
                        "kind": "cdylib",
                        "artifact": "libpq_allocator_core_rs.so",
                        "path": str(lib),
                        "sha256": sha,
                        "path_env": "PQ_ALLOCATOR_CORE_RS_LIB",
                        "sha256_env": "PQ_ALLOCATOR_CORE_RS_SHA256",
                        "mode_env": "PQ_ALLOCATOR_CORE_ENGINE",
                        "mode_value": "rust",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest, art, sha


def test_load_rust_env_and_shell_exports(tmp_path: Path) -> None:
    manifest, art, sha = _write_manifest(tmp_path)
    env = load_rust_env(manifest, verify_sha256=True)
    assert env == {
        "PACT_SOLVE_RS": str(art),
        "PACT_SOLVE_RS_SHA256": sha,
        "PQ_ALLOCATOR_CORE_ENGINE": "rust",
        "PQ_ALLOCATOR_CORE_RS_LIB": str(tmp_path / "libpq_allocator_core_rs.so"),
        "PQ_ALLOCATOR_CORE_RS_SHA256": sha,
    }
    subset = load_rust_env(manifest, crates=["pact-solve-rs"])
    assert subset == {"PACT_SOLVE_RS": str(art), "PACT_SOLVE_RS_SHA256": sha}
    exports = format_shell_exports(subset)
    assert f"export PACT_SOLVE_RS={art}" in exports or f"export PACT_SOLVE_RS='{art}'" in exports
    assert f"export PACT_SOLVE_RS_SHA256={sha}" in exports


def test_load_rust_env_rejects_bad_sha_and_unknown_crate(tmp_path: Path) -> None:
    manifest, art, _ = _write_manifest(tmp_path)
    art.write_bytes(b"tampered")
    with pytest.raises(RustEnvError, match="sha256 mismatch"):
        load_rust_env(manifest, verify_sha256=True)
    with pytest.raises(RustEnvError, match="unknown crate"):
        load_rust_env(manifest, verify_files=False, crates=["no-such-crate"])
