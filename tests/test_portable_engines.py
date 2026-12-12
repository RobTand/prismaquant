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


def test_select_without_catalog_engine():
    fmt = "TESSERA_BF16_K1_R1024"
    file = dict(bytes=4, sha256="a" * 64)
    empty = dict(shards=[], resident_bytes=0, params=0)
    table = codec.encoded(dict(
        schema=SENSITIVITY_SCHEMA, formats=[fmt], mixed_formats={}, fixed_formats={}, choice_width=1,
        shards={"block": file}, assets={"tokenizer_config.json": file, "tokenizer.json": file},
        blocks={"0": [[0, 0, 4, 8, 3]]}, loss_scale=1, quantizable_params=1, total_unique_params=1,
        components=dict(base=empty | dict(params=1), ple=empty, vision=empty, mtp=empty | dict(refusal=None)),
        frontiers={edition: [[8, 3, "AA=="]] for edition in ("a16", "fp8", "blackwell")}))
    index = codec.encoded(dict(schema=INDEX_SCHEMA, sensitivity_sha256=hashlib.sha256(table).hexdigest(),
                               serving_sha256="b" * 64, optional_residency_sha256=codec.sha256({}),
                               text_only_engine_args=[], tiers={}))
    choice = CheckpointCatalog(index, table).select(8, "a16")
    assert choice.formats == (fmt,) and choice.shards == ("block",)
    assert encode_choices([1, 0, 1], 1) == "BQ=="


def test_freeze_without_io_engine(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"payload")
    pin = hashlib.sha256(b"payload").hexdigest()
    assert freeze_file(source, target, pin) == dict(bytes=7, sha256=pin)
    assert target.read_bytes() == b"payload"
    with pytest.raises(ValueError, match="file identity differs"):
        freeze_file(source, tmp_path / "bad", "0" * 64)


def test_solve_without_allocator_engine():
    low, high = Candidate("NVFP4", 4, 4, 2.0), Candidate("FP8", 8, 8, 0.5)
    assert solve_allocation({"x": {"n_params": 8}}, {"x": [low, high]}, 8) == ({"x": "FP8"}, {"x": high})


@pytest.mark.parametrize("resolve,env,error", [
    (catalog_rs.catalog_rs_engine, catalog_rs.LIB_ENV, catalog_rs.CatalogRsError),
    (io_rs.library, io_rs.LIB_ENV, io_rs.IoRsError),
    (allocator_core_rs.allocator_core_engine, allocator_core_rs.LIB_ENV, allocator_core_rs.AllocatorCoreError),
])
def test_explicit_path_still_requires_a_pin(monkeypatch, resolve, env, error):
    monkeypatch.setenv(env, "")
    with pytest.raises(error, match="SHA-256"):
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
