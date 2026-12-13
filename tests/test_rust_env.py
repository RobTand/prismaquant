"""Unit tests for prismaquant.rust_env."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import re
import shutil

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


def test_all_14_crates_and_30_env_keys(tmp_path: Path) -> None:
    manifest, paths, shas = _write_full_manifest(tmp_path)
    env = load_rust_env(manifest)
    expected_keys = {
        key
        for path_env, sha_env, mode_pair in EXPECTED_CRATE_CONTRACT.values()
        for key in (path_env, sha_env, mode_pair[0] if mode_pair is not None else None)
        if key is not None
    }
    expected_keys.add("PQ_TESSERA_ALLOCATOR_RS_SHA256")  # rust_engines.PIN_EXPORTS
    assert KNOWN_CRATES == EXPECTED_CRATE_CONTRACT
    assert ALLOWED_ENV_KEYS == expected_keys
    assert len(expected_keys) == 30
    assert set(env) == expected_keys
    assert env["PQ_TESSERA_ALLOCATOR_RS_SHA256"] == shas["pq-tessera-allocator-rs"]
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


def _engine_sources(monkeypatch, tmp_path, *, local=None, published=None):
    """Point locate_engine at a local manifest and a published index under tmp_path."""
    import prismaquant.rust_engines as rust_env

    monkeypatch.setattr(rust_env, "_engines", {})
    monkeypatch.setattr(rust_env, "LOCAL_MANIFEST_PATH", tmp_path / "local.json")
    monkeypatch.setattr(rust_env, "DEFAULT_MANIFESTS_PATH", tmp_path / "published.json")
    monkeypatch.setattr(rust_env, "crate_source_sha256", lambda crate: f"sources of {crate}")
    if local is not None:
        doc = json.loads(local.read_text())
        for crate, entry in doc["crates"].items():
            entry["source_sha256"] = f"sources of {crate}"
        rust_env.LOCAL_MANIFEST_PATH.write_text(json.dumps(doc))
    if published is not None:
        rust_env.DEFAULT_MANIFESTS_PATH.write_text(json.dumps({
            "schema": rust_env.MANIFESTS_INDEX_SCHEMA,
            "architectures": {platform.machine(): json.loads(published.read_text())}}))
    return rust_env


def test_engine_prefers_the_environment_then_the_local_then_the_published_build(tmp_path, monkeypatch):
    local_dir, published_dir = tmp_path / "local", tmp_path / "published"
    local_dir.mkdir()
    published_dir.mkdir()
    local, local_paths, local_shas = _write_full_manifest(local_dir)
    published, published_paths, published_shas = _write_full_manifest(published_dir)
    rust_env = _engine_sources(monkeypatch, tmp_path, published=published)
    assert rust_env.locate_engine("pq-io-rs", {}) == (str(published_paths["pq-io-rs"]), published_shas["pq-io-rs"])
    rust_env = _engine_sources(monkeypatch, tmp_path, local=local, published=published)
    assert rust_env.locate_engine("pq-io-rs", {}) == (str(local_paths["pq-io-rs"]), local_shas["pq-io-rs"])
    # A crate whose bridge has no pin variable still gets the manifest's pin.
    assert rust_env.locate_engine("pq-tessera-allocator-rs", {}) == (
        str(local_paths["pq-tessera-allocator-rs"]), local_shas["pq-tessera-allocator-rs"])
    assert rust_env.locate_engine("pq-io-rs", {"PQ_IO_RS": "/env.so", "PQ_IO_RS_SHA256": "a" * 64}) == ("/env.so", "a" * 64)
    with pytest.raises(RustEnvError, match="PQ_IO_RS_SHA256 is set without PQ_IO_RS"):
        rust_env.locate_engine("pq-io-rs", {"PQ_IO_RS_SHA256": "a" * 64})


def test_engine_refuses_a_missing_or_tampered_engine(tmp_path, monkeypatch):
    rust_env = _engine_sources(monkeypatch, tmp_path)
    monkeypatch.setattr(rust_env, "BUILD_SCRIPT", tmp_path / "builder.py")
    with pytest.raises(RustEnvError, match="no pq-io-rs engine") as error:
        rust_env.locate_engine("pq-io-rs", {})
    assert rust_env.BUILD_COMMAND not in str(error.value) and "install a prismaquant platform wheel" in str(error.value)
    rust_env.BUILD_SCRIPT.touch()
    with pytest.raises(RustEnvError, match=re.escape(f"no pq-io-rs engine: set PQ_IO_RS, or build the engines with {rust_env.BUILD_COMMAND}")):
        rust_env.locate_engine("pq-io-rs", {})
    manifest, paths, _ = _write_full_manifest(tmp_path)
    rust_env = _engine_sources(monkeypatch, tmp_path, published=manifest)
    paths["pq-io-rs"].write_bytes(b"tampered")
    with pytest.raises(RustEnvError, match="sha256 mismatch"):
        rust_env.locate_engine("pq-io-rs", {})
    paths["pq-io-rs"].unlink()
    with pytest.raises(RustEnvError, match="cannot be opened"):
        rust_env.locate_engine("pq-io-rs", {})


def _bundle(tmp_path, monkeypatch, damage=lambda directory: None, **sources):
    """Point locate_engine at the engines of an installed platform wheel under tmp_path, after ``damage``."""
    directory = tmp_path / "site" / "package" / "_rust_engines"
    directory.mkdir(parents=True)
    manifest, paths, shas = _write_full_manifest(directory)
    doc = json.loads(manifest.read_text())
    for entry in doc["crates"].values():
        entry["path"] = Path(entry["path"]).name
    manifest.rename(directory / "engines.json").write_text(json.dumps(doc))
    damage(directory)
    rust_env = _engine_sources(monkeypatch, tmp_path, **sources)
    monkeypatch.setattr(rust_env, "BUNDLED_MANIFEST_PATH", directory / "engines.json")
    return rust_env, paths, shas


def _edit(change):
    def damage(directory):
        doc = json.loads((directory / "engines.json").read_text())
        change(doc)
        (directory / "engines.json").write_text(json.dumps(doc))
    return damage


def test_engine_prefers_the_local_build_then_the_platform_wheel_then_the_published_build(tmp_path, monkeypatch):
    local_dir, published_dir = tmp_path / "local", tmp_path / "published"
    local_dir.mkdir()
    published_dir.mkdir()
    local, local_paths, local_shas = _write_full_manifest(local_dir)
    published, _, _ = _write_full_manifest(published_dir)
    rust_env, paths, shas = _bundle(tmp_path, monkeypatch, published=published)
    assert len(paths) == 14
    for crate in EXPECTED_CRATE_CONTRACT:  # each bundled engine, pq-graph-rs included, before the published one
        assert rust_env.locate_engine(crate, {}) == (str(paths[crate]), shas[crate])
    assert rust_env.locate_engine("pq-io-rs", {"PQ_IO_RS": "/env.so", "PQ_IO_RS_SHA256": "a" * 64}) == ("/env.so", "a" * 64)
    _engine_sources(monkeypatch, tmp_path, local=local, published=published)
    assert rust_env.locate_engine("pq-io-rs", {}) == (str(local_paths["pq-io-rs"]), local_shas["pq-io-rs"])


@pytest.mark.parametrize("damage,reason", [
    (lambda d: (d / "pq-io-rs").write_bytes(b"other bytes"), "sha256 mismatch"),
    (lambda d: (d / "pq-io-rs").unlink(), "cannot be opened"),
    (lambda d: ((d / "pq-io-rs").rename(d / "kept"), (d / "pq-io-rs").symlink_to(d / "kept")), "without following symlinks"),
    (lambda d: (d.rename(d.with_name("kept")), d.symlink_to(d.with_name("kept"))),
     r"cannot read rust manifest \S+ without following symlinks"),
    (lambda d: ((d / "engines.json").rename(d / "kept"), (d / "engines.json").symlink_to(d / "kept")), "symbolic link"),
    (lambda d: ((d / "engines.json").unlink(), (d / "engines.json").mkdir()), "manifest .* is not a regular file"),
    (lambda d: (d / "engines.json").write_bytes(b"\xff{}"), "cannot read rust manifest .* codec can't decode"),
    (lambda d: (d / "engines.json").unlink(), "cannot read rust manifest"),
    (lambda d: (d / "engines.json").write_text((d / "engines.json").read_text()[:-1] + ', "arch": "x"}'), "duplicate JSON key"),
    (_edit(lambda doc: doc.update(arch="riscv64")), "does not match expected arch"),
    (_edit(lambda doc: doc.update(schema="other")), "unexpected rust manifest schema"),
    (_edit(lambda doc: doc["crates"].pop("pq-graph-rs")), "must list each of the 14 known crates"),
    (_edit(lambda doc: doc["crates"].update({"evil-rs": doc["crates"]["pq-io-rs"]})), "must list each of the 14 known crates"),
    (_edit(lambda doc: doc["crates"]["pq-io-rs"].update(sha256="A" * 64)), "invalid lowercase sha256"),
    (_edit(lambda doc: doc["crates"]["pq-io-rs"].update(path="../_rust_engines/pq-io-rs")), "must be one file name"),
    (_edit(lambda doc: doc["crates"]["pq-io-rs"].update(path="sub/pq-io-rs")), "must be one file name"),
    (_edit(lambda doc: doc["crates"]["pq-io-rs"].update(path="..")), "must be one file name"),
    (_edit(lambda doc: doc["crates"]["pq-io-rs"].pop("path")), "must be one file name"),
], ids=["tampered", "missing", "linked-file", "linked-directory", "linked-manifest", "manifest-not-regular",
        "manifest-not-utf8", "no-manifest", "duplicate-key", "arch", "schema",
        "crate-missing", "crate-unknown", "pin", "parent", "subdirectory", "dot-dot", "no-path"])
def test_a_damaged_platform_wheel_never_selects_the_published_build(tmp_path, monkeypatch, damage, reason):
    published_dir = tmp_path / "published"
    published_dir.mkdir()
    published, _, _ = _write_full_manifest(published_dir)
    rust_env, _, _ = _bundle(tmp_path, monkeypatch, damage, published=published)
    with pytest.raises(RustEnvError, match=reason):
        rust_env.locate_engine("pq-io-rs", {})
    with pytest.raises(RustEnvError, match=reason):
        rust_env.optional_engine("pq-io-rs", {})


def test_a_platform_wheel_that_goes_after_its_manifest_was_read_never_selects_the_published_build(tmp_path, monkeypatch):
    """Only the fleet mount may be absent: before the source kinds, the resolver continued to the published engine."""
    published_dir = tmp_path / "published"
    published_dir.mkdir()
    published, published_paths, _ = _write_full_manifest(published_dir)
    rust_env, paths, _ = _bundle(tmp_path, monkeypatch, published=published)
    read = rust_env._bundled_doc
    monkeypatch.setattr(rust_env, "_bundled_doc", lambda: (read(), shutil.rmtree(paths["pq-io-rs"].parent))[0])
    with pytest.raises(RustEnvError, match="'pq-io-rs' artifact cannot be opened"):
        rust_env.optional_engine("pq-io-rs", {})
    assert published_paths["pq-io-rs"].is_file()  # the valid engine that the resolver must not reach


def test_the_absolute_path_of_a_bundled_engine_is_refused(tmp_path, monkeypatch):
    """A correct engine named by its absolute path is still not one file name of the bundle."""
    def absolute(directory):
        _edit(lambda doc: doc["crates"]["pq-io-rs"].update(path=str(directory / "pq-io-rs")))(directory)

    rust_env, _, _ = _bundle(tmp_path, monkeypatch, absolute)
    with pytest.raises(RustEnvError, match="must be one file name"):
        rust_env.locate_engine("pq-io-rs", {})


def test_engine_skips_a_local_build_of_other_sources(tmp_path, monkeypatch):
    local_dir, published_dir = tmp_path / "local", tmp_path / "published"
    local_dir.mkdir()
    published_dir.mkdir()
    local, _, _ = _write_full_manifest(local_dir)
    published, published_paths, published_shas = _write_full_manifest(published_dir)
    rust_env = _engine_sources(monkeypatch, tmp_path, local=local, published=published)
    monkeypatch.setattr(rust_env, "crate_source_sha256", lambda crate: "the sources after a checkout")
    assert rust_env.locate_engine("pq-io-rs", {}) == (str(published_paths["pq-io-rs"]), published_shas["pq-io-rs"])


def test_engine_checks_the_published_directory_of_each_crate_alone(tmp_path, monkeypatch):
    manifest, paths, shas = _write_full_manifest(tmp_path)
    doc = json.loads(manifest.read_text())
    doc["crates"]["pq-io-rs"]["path"] = str(tmp_path / "gone" / "libpq_io_rs.so")
    manifest.write_text(json.dumps(doc))
    rust_env = _engine_sources(monkeypatch, tmp_path, published=manifest)
    assert rust_env.locate_engine("pq-catalog-rs", {}) == (str(paths["pq-catalog-rs"]), shas["pq-catalog-rs"])
    with pytest.raises(RustEnvError, match="no pq-io-rs engine"):
        rust_env.locate_engine("pq-io-rs", {})


def test_crate_source_digest_follows_the_build_inputs(tmp_path, monkeypatch):
    import prismaquant.rust_engines as rust_engines

    crate = tmp_path / "pq-x-rs"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text("[package]\n")
    (crate / "src" / "lib.rs").write_text("fn a() {}\n")
    (crate / "bench.py").write_text("# not a build input\n")
    monkeypatch.setattr(rust_engines, "CRATES_ROOT", tmp_path)
    first = rust_engines.crate_source_sha256("pq-x-rs")
    (crate / "bench.py").write_text("# changed\n")
    assert rust_engines.crate_source_sha256("pq-x-rs") == first
    (crate / "src" / "lib.rs").write_text("fn b() {}\n")
    assert rust_engines.crate_source_sha256("pq-x-rs") != first


def test_engine_skips_a_published_build_whose_root_is_not_on_this_host(tmp_path, monkeypatch):
    gone = tmp_path / "gone"
    gone.mkdir()
    manifest, _, _ = _write_full_manifest(gone)
    rust_env = _engine_sources(monkeypatch, tmp_path, published=manifest)
    shutil.rmtree(gone)
    with pytest.raises(RustEnvError, match="no pq-io-rs engine"):
        rust_env.locate_engine("pq-io-rs", {})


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


def test_fleet_root_is_the_private_directory_of_one_architecture(tmp_path: Path, monkeypatch) -> None:
    from prismaquant import rust_engines

    published = json.loads(rust_engines.DEFAULT_MANIFESTS_PATH.read_text())
    root = Path(rust_engines.fleet_root("aarch64"))
    crates = published["architectures"]["aarch64"]["crates"].values()
    assert root.parts[:4] == ("/", "mnt", "shared", "rust-bins")  # a private directory below the shared pool
    assert all(Path(crate["path"]).parent.is_relative_to(root) for crate in crates)  # it holds every aarch64 engine
    index = tmp_path / "rust_bins_manifests.json"
    monkeypatch.setattr(rust_engines, "DEFAULT_MANIFESTS_PATH", index)
    crate = {"path": "/mnt/shared/rust-bins/aarch64/abc/pact-solve-rs"}
    good = {"schema": "prismaquant.rust_bins_manifests.v1", "architectures": {"aarch64": {"crates": {"pact-solve-rs": crate}}}}
    index.write_text(json.dumps(good))
    assert rust_engines.fleet_root("aarch64") == "/mnt/shared/rust-bins/aarch64/abc"
    wide = {"pq-io-rs": {"path": "/mnt/shared/other/pq-io-rs"}, "pact-solve-rs": crate}
    for raw, reason in [
        (json.dumps(good | {"schema": "other"}), "publishes no aarch64"),
        (json.dumps(good).replace('"aarch64"', '"x86_64"'), "publishes no aarch64"),
        (json.dumps(good)[:-1] + ', "schema": "prismaquant.rust_bins_manifests.v1"}', "duplicate JSON key"),
        (json.dumps(good).replace("/aarch64/abc/", "/aarch64/abc/../abc/"), "normalized absolute"),
        (json.dumps(good).replace('{"pact-solve-rs":', '{"pact-solve-rs": null, "x":'), "non-empty string"),
        (json.dumps(good | {"architectures": {"aarch64": {"crates": wide}}}), "share no private directory"),
    ]:
        index.write_text(raw)
        with pytest.raises(RustEnvError, match=reason):
            rust_engines.fleet_root("aarch64")

