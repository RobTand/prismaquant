"""Check wheel callers without a Cargo checkout or a mounted fleet build."""
import hashlib
import json
import platform

import pytest

from prismaquant import allocator_core_rs, catalog_rs, io_rs, rust_engines
from prismaquant.allocator_solver import Candidate, solve_allocation
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_checkpoint_catalog import CheckpointCatalog, INDEX_SCHEMA, SENSITIVITY_SCHEMA, encode_choices
from prismaquant.pact_checkpoint_files import freeze_file


@pytest.fixture(autouse=True)
def wheel(monkeypatch, tmp_path):
    for key in rust_engines.ALLOWED_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(rust_engines, "_engines", {})
    monkeypatch.setattr(rust_engines, "CRATES_ROOT", tmp_path / "rust" / "crates")
    monkeypatch.setattr(rust_engines, "LOCAL_MANIFEST_PATH", tmp_path / "rust" / "target" / "engines.json")
    index = json.loads(rust_engines.DEFAULT_MANIFESTS_PATH.read_bytes())
    doc = index["architectures"]["x86_64"]
    doc["arch"] = platform.machine()
    for crate, entry in doc["crates"].items():
        release = "io" if crate == "pq-io-rs" else "release"
        entry["path"] = str(tmp_path / "fleet" / release / crate)
    index["architectures"] = {doc["arch"]: doc}
    path = tmp_path / "published.json"
    path.write_text(json.dumps(index))
    monkeypatch.setattr(rust_engines, "DEFAULT_MANIFESTS_PATH", path)
    return path


def test_select_without_catalog_engine():
    low, high = "TESSERA_BF16_K1_R1024", "TESSERA_BF16_K1_R2048"
    file = dict(bytes=4, sha256="a" * 64)
    empty = dict(shards=[], resident_bytes=0, params=0)
    table = codec.encoded(dict(
        schema=SENSITIVITY_SCHEMA, formats=[low, high], mixed_formats={}, fixed_formats={}, choice_width=1,
        shards={"a": file, "b": file}, assets={"tokenizer_config.json": file, "tokenizer.json": file},
        blocks={"0": [[0, 0, 4, 4, 5], [1, 1, 4, 8, 3]]}, loss_scale=1, quantizable_params=1, total_unique_params=1,
        components=dict(base=empty | dict(params=1), ple=empty, vision=empty, mtp=empty | dict(refusal=None)),
        frontiers={edition: [[4, 5, "AA=="], [8, 3, "AQ=="]] for edition in ("a16", "fp8", "blackwell")}))
    index = codec.encoded(dict(schema=INDEX_SCHEMA, sensitivity_sha256=hashlib.sha256(table).hexdigest(),
                               serving_sha256="b" * 64, optional_residency_sha256=codec.sha256({}),
                               text_only_engine_args=[], tiers={}))
    catalog = CheckpointCatalog(index, table)
    with pytest.raises(rust_engines.RustEnvError, match="no pq-catalog-rs engine"):
        catalog.select(7, "a16")
    with pytest.raises(rust_engines.RustEnvError, match="no pq-catalog-rs engine"):
        encode_choices([1, 0, 1], 1)


def test_freeze_without_io_engine(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"payload")
    pin = hashlib.sha256(b"payload").hexdigest()
    with pytest.raises(rust_engines.RustEnvError, match="no pq-io-rs engine"):
        freeze_file(source, target, pin)
    assert not target.exists()
    with pytest.raises(rust_engines.RustEnvError, match="no pq-io-rs engine"):
        io_rs.SpillRing(0, workers=1)


def test_solve_without_allocator_engine():
    low, high = Candidate("NVFP4", 4, 4, 2.0), Candidate("FP8", 8, 8, 0.5)
    with pytest.raises(rust_engines.RustEnvError, match="no pq-allocator-core-rs engine"):
        solve_allocation({"x": {"n_params": 8}}, {"x": [low, high]}, 8)


@pytest.mark.parametrize("bridge,resolve,error", [
    (catalog_rs, catalog_rs.catalog_rs_engine, catalog_rs.CatalogRsError),
    (io_rs, io_rs.library, io_rs.IoRsError),
    (allocator_core_rs, allocator_core_rs.allocator_core_engine, allocator_core_rs.AllocatorCoreError),
])
def test_invalid_override_never_selects_python(monkeypatch, tmp_path, bridge, resolve, error):
    monkeypatch.setenv(bridge.LIB_ENV, "")
    with pytest.raises(error, match="SHA-256"):
        resolve()
    monkeypatch.delenv(bridge.LIB_ENV)
    monkeypatch.setenv(bridge.SHA_ENV, "0" * 64)
    with pytest.raises(rust_engines.RustEnvError, match="set without"):
        resolve()
    monkeypatch.setenv(bridge.LIB_ENV, str(tmp_path / "missing.so"))
    with pytest.raises(error, match="cannot open"):
        resolve()
    path = tmp_path / "broken.so"
    path.write_bytes(b"invalid")
    monkeypatch.setenv(bridge.LIB_ENV, str(path))
    with pytest.raises(error, match="SHA-256 mismatch"):
        resolve()
    monkeypatch.setenv(bridge.SHA_ENV, hashlib.sha256(b"invalid").hexdigest())
    with pytest.raises(error, match="cannot load"):
        resolve()


def test_required_engine_has_installed_instructions(monkeypatch):
    monkeypatch.setenv(allocator_core_rs.ENGINE_ENV, "rust")
    with pytest.raises(rust_engines.RustEnvError, match="set PQ_ALLOCATOR_CORE_RS_LIB") as error:
        allocator_core_rs.allocator_core_engine()
    assert rust_engines.BUILD_COMMAND not in str(error.value)
    with pytest.raises(rust_engines.RustEnvError, match="set PQ_IO_RS and PQ_IO_RS_SHA256"):
        io_rs.hash_files([], workers=1)
    with pytest.raises(rust_engines.RustEnvError, match="set PACT_SOLVE_RS and PACT_SOLVE_RS_SHA256"):
        rust_engines.locate_engine("pact-solve-rs")


def test_partial_checkout_still_requires_rust(tmp_path):
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust" / "Cargo.toml").touch()
    with pytest.raises(rust_engines.RustEnvError, match="no pq-io-rs engine"):
        io_rs.library()


def test_invalid_pin_is_fatal_even_without_a_mount(wheel):
    index = json.loads(wheel.read_bytes())
    index["architectures"][platform.machine()]["crates"]["pq-io-rs"]["sha256"] = "bad"
    wheel.write_text(json.dumps(index))
    with pytest.raises(rust_engines.RustEnvError, match="invalid lowercase sha256"):
        io_rs.library()


def test_broken_fleet_library_is_fatal(tmp_path):
    release = tmp_path / "fleet" / "io"
    release.parent.mkdir()
    with pytest.raises(rust_engines.RustEnvError, match="no pq-io-rs engine"):
        io_rs.library()
    release.mkdir()
    with pytest.raises(rust_engines.RustEnvError, match="cannot be opened"):
        io_rs.library()
    (release / "pq-io-rs").write_bytes(b"changed")
    with pytest.raises(rust_engines.RustEnvError, match="sha256 mismatch"):
        io_rs.library()
