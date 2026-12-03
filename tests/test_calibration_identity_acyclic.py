"""Keep calibration entry I/O and checkpoint cache validation below their callers."""
import json
from pathlib import Path

from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = "prismaquant/tessera_calibration_cache.py"
ACTIVATION_IO = "prismaquant/activation_cache_io.py"
IDENTITY_CACHE = "prismaquant/streamed_identity_cache.py"


def test_calibration_modules_are_singletons():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    for path in (CALIBRATION, "prismaquant/streamed_model_identity.py",
                 "prismaquant/build_rtn_cache.py", ACTIVATION_IO, IDENTITY_CACHE):
        assert path not in members, f"{path} belongs to {members[path]['target']}"
        assert (ROOT / path).is_file()


def test_calibration_imports_point_downward():
    forbidden = {"prismaquant.perturbed_x_cache", "prismaquant.streamed_model_identity"}
    for path in (CALIBRATION, ACTIVATION_IO, IDENTITY_CACHE):
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        assert imports.isdisjoint(forbidden), (path, imports & forbidden)
        if path != CALIBRATION:
            assert "prismaquant.tessera_calibration_cache" not in imports


def test_entry_io_and_identity_reexports():
    from prismaquant import activation_cache_io, perturbed_x_cache
    from prismaquant import streamed_identity_cache, streamed_model_identity

    for name in (
        "SerializedEntryDigest", "write_activation_cache_entry", "_preflight_torch_zip_directory",
        "_preflight_pickle_opcodes", "_preflight_torch_pickle_storage", "torch_archive_storage_bytes",
        "_advise_activation_descriptor", "release_activation_cache_file_pages",
        "bounded_cpu_float32_isfinite", "_verified_payload_storage", "_acquire_bulk_window",
        "_acquire_open_bulk_window", "_enter_and_open_window", "_record_served_bytes",
        "load_verified_activation_cache_entry",
    ):
        assert getattr(perturbed_x_cache, name) is getattr(activation_cache_io, name)
    for name in (
        "STREAMED_MODEL_IDENTITY_SCHEMA", "STREAMED_MODEL_IDENTITY_CACHE_SCHEMA", "stat_fingerprint",
        "_local_checkpoint_shards", "_REUSE_FINGERPRINT_FIELDS", "_FINGERPRINT_FIELDS",
        "_CLIENT_LOCAL_DEVICE_FILESYSTEMS", "_MOUNTINFO", "_mount_filesystem_type",
        "device_number_is_client_local", "_well_formed_fingerprint", "stat_fingerprint_reuse",
        "stat_fingerprint_reusable", "_read_streamed_model_identity_cache", "validate_streamed_model_identity",
    ):
        assert getattr(streamed_model_identity, name) is getattr(streamed_identity_cache, name)
