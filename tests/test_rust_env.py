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


EXPECTED_CRATE_CONTRACT: dict[str, tuple[str, str | None, tuple[str, str] | None]] = {
    "pact-solve-rs": ("PACT_SOLVE_RS", "PACT_SOLVE_RS_SHA256", None),
    "pq-alloc-candidates-rs": ("PQ_ALLOC_CANDIDATES_RS", "PQ_ALLOC_CANDIDATES_RS_SHA256", None),
    "pq-allocator-core-rs": (
        "PQ_ALLOCATOR_CORE_RS_LIB",
        "PQ_ALLOCATOR_CORE_RS_SHA256",
        ("PQ_ALLOCATOR_CORE_ENGINE", ("rust",)),
    ),
    "pq-anchored-cost-rs": (
        "PQ_ANCHORED_COST_RS_LIB",
        "PQ_ANCHORED_COST_RS_SHA256",
        ("PQ_ANCHORED_COST_ENGINE", ("rust",)),
    ),
    "pq-catalog-rs": ("PQ_CATALOG_RS", "PQ_CATALOG_RS_SHA256", None),
    "pq-frontier-trace-rs": ("PQ_FRONTIER_TRACE_RS", "PQ_FRONTIER_TRACE_RS_SHA256", None),
    "pq-graph-rs": ("PQ_GRAPH_RS_BIN", None, None),
    "pq-io-rs": ("PQ_IO_RS", "PQ_IO_RS_SHA256", None),
    "pq-joint-quanta-rs": (
        "PQ_JOINT_QUANTA_RS",
        "PQ_JOINT_QUANTA_RS_SHA256",
        ("PQ_JOINT_QUANTA_RS_MODE", ("auto", "rust")),
    ),
    "pq-measured-prices-rs": (
        "PRISMAQUANT_MEASURED_PRICES_RS",
        "PRISMAQUANT_MEASURED_PRICES_RS_SHA256",
        None,
    ),
    "pq-rate-surface-rs": ("PQ_RATE_SURFACE_RS", "PQ_RATE_SURFACE_RS_SHA256", None),
    "pq-resource-report-rs": ("PQ_RESOURCE_REPORT_RS", "PQ_RESOURCE_REPORT_RS_SHA256", None),
    "pq-shipcard-rs": ("PQ_SHIPCARD_RS", "PQ_SHIPCARD_RS_SHA256", None),
    "pq-tessera-allocator-rs": ("PQ_TESSERA_ALLOCATOR_RS", None, None),
}


def _write_full_manifest(tmp_path: Path, *, arch: str | None = None) -> tuple[Path, dict[str, Path], dict[str, str]]:
    crates_doc: dict[str, dict[str, object]] = {}
    paths: dict[str, Path] = {}
    shas: dict[str, str] = {}
    for name, (path_env, sha_env, mode_pair) in sorted(EXPECTED_CRATE_CONTRACT.items()):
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
            entry["mode_value"] = mode_pair[1][0]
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


def test_all_14_crates_and_29_env_keys(tmp_path: Path) -> None:
    manifest, paths, shas = _write_full_manifest(tmp_path)
    env = load_rust_env(manifest)
    expected_keys = {
        key
        for path_env, sha_env, mode_pair in EXPECTED_CRATE_CONTRACT.values()
        for key in (path_env, sha_env, mode_pair[0] if mode_pair is not None else None)
        if key is not None
    }
    assert KNOWN_CRATES == EXPECTED_CRATE_CONTRACT
    assert ALLOWED_ENV_KEYS == expected_keys
    assert len(expected_keys) == 29
    assert set(env) == expected_keys
    for name, (path_env, sha_env, mode_pair) in EXPECTED_CRATE_CONTRACT.items():
        assert env[path_env] == str(paths[name])
        if sha_env is not None:
            assert env[sha_env] == shas[name]
        if mode_pair is not None:
            assert env[mode_pair[0]] == mode_pair[1][0]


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

    # Symlinked parent directory rejection (component-wise O_NOFOLLOW)
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "pq-shipcard-rs"
    real_file.write_bytes(paths["pq-shipcard-rs"].read_bytes())
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    doc["crates"]["pq-shipcard-rs"]["path"] = str(link_dir / "pq-shipcard-rs")
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RustEnvError, match="without following symlinks"):
        load_rust_env(manifest, expected_arch="sparc64", crates=["pq-shipcard-rs"])

    # Unpinned consumer (pq-tessera-allocator-rs) refuses verify_files=False and verifies SHA-256 even when verify_sha256=False
    with pytest.raises(RustEnvError, match="cannot be exported with verify_files=False"):
        load_rust_env(manifest, expected_arch="sparc64", verify_files=False, crates=["pq-tessera-allocator-rs"])
    paths["pq-tessera-allocator-rs"].write_bytes(b"tampered-unpinned")
    with pytest.raises(RustEnvError, match="sha256 mismatch"):
        load_rust_env(manifest, expected_arch="sparc64", verify_sha256=False, crates=["pq-tessera-allocator-rs"])


def test_bazel_runtime_loads_runfiles_engines_through_rust_env(tmp_path):
    import importlib.util
    import platform

    spec = importlib.util.spec_from_file_location('bazel_runtime', Path(__file__).parents[1] / 'tools/bazel/runtime.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    output = tmp_path / 'output' / 'pact-solve-rs'
    output.parent.mkdir()
    output.write_bytes(b'engine')
    runfiles = tmp_path / 'runfiles'
    link = runfiles / '_main/tools/bazel/pact-solve-rs'
    link.parent.mkdir(parents=True)
    link.symlink_to(output)  # a local runfiles tree links into the output base

    def engines(digest):
        (runfiles / runtime.RUST_BINS).write_text(json.dumps({
            'schema': 'prismaquant.rust_bins_runfiles.v1', 'arch': platform.machine(), 'crates': {
                'pact-solve-rs': {'path': '_main/tools/bazel/pact-solve-rs', 'sha256': digest},
                'unknown-rs': {'path': '_main/tools/bazel/unknown-rs', 'sha256': digest}}}))
        return runtime.rust_engines({'RUNFILES_DIR': str(runfiles)}, tmp_path)

    digest = hashlib.sha256(b'engine').hexdigest()
    assert engines(digest) == {'PACT_SOLVE_RS': str(output.resolve()), 'PACT_SOLVE_RS_SHA256': digest}
    with pytest.raises(RustEnvError, match='sha256 mismatch'):
        engines('b' * 64)
    assert runtime.rust_engines({'RUNFILES_DIR': str(tmp_path / 'absent')}, tmp_path) == {}


@pytest.mark.skipif(not Path.cwd().parent.name.endswith('.runfiles'), reason='runs in Bazel runfiles only')
def test_bazel_tests_receive_every_known_engine():
    import os

    assert {path_env for path_env, _, _ in KNOWN_CRATES.values()} <= os.environ.keys()


def test_activate_default_rust_env_loads_and_respects_overrides(tmp_path):
    from prismaquant.rust_env import (
        MANIFEST_SCHEMA,
        MANIFESTS_INDEX_SCHEMA,
        KNOWN_CRATES,
        activate_default_rust_env,
    )

    assert "pq-catalog-rs" in KNOWN_CRATES
    art_dir = tmp_path / "bins"
    art_dir.mkdir()
    art = art_dir / "libpq_catalog_rs.so"
    art.write_bytes(b"fake-catalog-elf")
    sha = hashlib.sha256(art.read_bytes()).hexdigest()
    index_path = tmp_path / "rust_bins_manifests.json"
    index_path.write_text(json.dumps({
        "schema": MANIFESTS_INDEX_SCHEMA,
        "commit": "0" * 40,
        "architectures": {
            "x86_64": {
                "schema": MANIFEST_SCHEMA,
                "arch": "x86_64",
                "commit": "0" * 40,
                "crates": {
                    "pq-catalog-rs": {
                        "artifact": "libpq_catalog_rs.so",
                        "kind": "cdylib",
                        "path": str(art),
                        "path_env": "PQ_CATALOG_RS",
                        "sha256": sha,
                        "sha256_env": "PQ_CATALOG_RS_SHA256",
                    }
                },
            }
        },
    }))
    env = {"PQ_CATALOG_RS": "/custom/override.so"}
    loaded = activate_default_rust_env(index_path, expected_arch="x86_64", environ=env)
    assert loaded == {}
    assert env == {"PQ_CATALOG_RS": "/custom/override.so"}
    fresh_env: dict[str, str] = {}
    loaded_fresh = activate_default_rust_env(index_path, expected_arch="x86_64", environ=fresh_env)
    assert loaded_fresh == {"PQ_CATALOG_RS": str(art), "PQ_CATALOG_RS_SHA256": sha}
    assert fresh_env == {"PQ_CATALOG_RS": str(art), "PQ_CATALOG_RS_SHA256": sha}


def test_activate_default_rust_env_absent_root_returns_empty(tmp_path):
    from prismaquant.rust_env import (
        MANIFEST_SCHEMA,
        MANIFESTS_INDEX_SCHEMA,
        activate_default_rust_env,
    )

    index_path = tmp_path / "rust_bins_manifests.json"
    index_path.write_text(json.dumps({
        "schema": MANIFESTS_INDEX_SCHEMA,
        "commit": "0" * 40,
        "architectures": {
            "x86_64": {
                "schema": MANIFEST_SCHEMA,
                "arch": "x86_64",
                "commit": "0" * 40,
                "crates": {
                    "pq-catalog-rs": {
                        "artifact": "libpq_catalog_rs.so",
                        "kind": "cdylib",
                        "path": str(tmp_path / "nonexistent" / "libpq_catalog_rs.so"),
                        "path_env": "PQ_CATALOG_RS",
                        "sha256": "a" * 64,
                        "sha256_env": "PQ_CATALOG_RS_SHA256",
                    }
                },
            }
        },
    }))
    env = {}
    assert activate_default_rust_env(index_path, expected_arch="x86_64", environ=env) == {}
    assert env == {}


def test_activate_default_rust_env_tampered_artifact_fails_closed(tmp_path):
    from prismaquant.rust_env import (
        MANIFEST_SCHEMA,
        MANIFESTS_INDEX_SCHEMA,
        RustEnvError,
        activate_default_rust_env,
    )

    art_dir = tmp_path / "bins"
    art_dir.mkdir()
    art = art_dir / "libpq_catalog_rs.so"
    art.write_bytes(b"tampered")
    index_path = tmp_path / "rust_bins_manifests.json"
    index_path.write_text(json.dumps({
        "schema": MANIFESTS_INDEX_SCHEMA,
        "commit": "0" * 40,
        "architectures": {
            "x86_64": {
                "schema": MANIFEST_SCHEMA,
                "arch": "x86_64",
                "commit": "0" * 40,
                "crates": {
                    "pq-catalog-rs": {
                        "artifact": "libpq_catalog_rs.so",
                        "kind": "cdylib",
                        "path": str(art),
                        "path_env": "PQ_CATALOG_RS",
                        "sha256": "b" * 64,
                        "sha256_env": "PQ_CATALOG_RS_SHA256",
                    }
                },
            }
        },
    }))
    with pytest.raises(RustEnvError, match="sha256 mismatch"):
        activate_default_rust_env(index_path, expected_arch="x86_64", environ={})


@pytest.mark.parametrize('mode', ['auto', 'rust', 'python'])
def test_joint_quanta_manifest_accepts_auto_and_the_published_rust_mode(tmp_path, mode):
    manifest, _, _ = _write_full_manifest(tmp_path)
    doc = json.loads(manifest.read_text())
    doc['crates']['pq-joint-quanta-rs']['mode_value'] = mode
    manifest.write_text(json.dumps(doc))
    if mode == 'python':
        with pytest.raises(RustEnvError, match='PQ_JOINT_QUANTA_RS_MODE'):
            load_rust_env(manifest)
    else:
        assert load_rust_env(manifest)['PQ_JOINT_QUANTA_RS_MODE'] == mode
