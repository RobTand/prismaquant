"""Differential tests for pq-catalog-rs against Python reference implementations."""
from __future__ import annotations

import json
import os
import pytest

from prismaquant.catalog_rs import (
    CatalogRsError,
    DuplicateJsonKeyError,
    NonFiniteJsonError,
    catalog_rs_engine,
    rs_bytes_sha256hex,
    rs_canonical_encode_and_hash,
    rs_decode_choices,
    rs_encode_choices,
    rs_hash_files_parallel,
    rs_strict_json_validate_and_hash,
)
from prismaquant.contract_checks import strict_json_loads
from prismaquant.digests import (
    DIRECT_ASCII_LAX,
    DIRECT_ASCII_STRICT,
    DIRECT_UTF8_STRICT,
    bytes_sha256hex,
    file_sha256hex,
)
from prismaquant.pact_checkpoint_catalog import encode_choices


def _require_rs():
    if os.environ.get("PQ_CATALOG_RS") is None:
        pytest.skip("PQ_CATALOG_RS not set")
    assert catalog_rs_engine() is not None


def test_duplicate_keys_and_constants_parity():
    _require_rs()
    dup_cases = [
        b'{"a": 1, "a": 2}',
        b'{"x": [{"k": 1, "m": {"z": 1, "z": 2}}]}',
    ]
    for raw in dup_cases:
        with pytest.raises(DuplicateJsonKeyError):
            rs_strict_json_validate_and_hash(raw, reject_constants=True)
        with pytest.raises(ValueError, match="dup:"):
            strict_json_loads(raw, duplicate=lambda k: ValueError(f"dup:{k}"))

    for const in ("NaN", "Infinity", "-Infinity"):
        raw = f'{{"v": {const}}}'.encode("utf-8")
        with pytest.raises(NonFiniteJsonError) as exc:
            rs_strict_json_validate_and_hash(raw, reject_constants=True)
        assert exc.value.constant == const
        assert rs_strict_json_validate_and_hash(raw, reject_constants=False) == bytes_sha256hex(raw)
        with pytest.raises(ValueError, match=f"const:{const}"):
            strict_json_loads(
                raw,
                duplicate=lambda k: ValueError(f"dup:{k}"),
                constant=lambda c: ValueError(f"const:{c}"),
            )


def test_canonical_encode_and_hash_parity():
    _require_rs()
    cases = [
        {"z": -0.0, "a": 0.0, "big": 10**40, "neg_big": -(10**40), "u": "hello\u0001\t\n😀é"},
        {"f1": 1e-5, "f2": 1e20, "f3": -1.5, "f4": 100.0, "nested": [{"b": True, "a": None}]},
    ]
    for obj in cases:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        for profile in (DIRECT_ASCII_STRICT, DIRECT_UTF8_STRICT, DIRECT_ASCII_LAX):
            rs_bytes, rs_sha = rs_canonical_encode_and_hash(
                raw, ensure_ascii=profile.ensure_ascii, allow_nan=profile.allow_nan,
            )
            assert rs_bytes == profile.encoded(obj)
            assert rs_sha == profile.sha256(obj)


def test_encode_decode_choices_parity():
    _require_rs()
    for width in (1, 2, 5, 8, 9, 12, 16):
        max_val = (1 << width) - 1
        indices = [0, 1, max_val // 2, max_val, 0, max_val - 1]
        rs_b64 = rs_encode_choices(indices, width)
        assert rs_b64 == encode_choices(indices, width)
        assert rs_decode_choices(rs_b64, len(indices), width) == indices

    with pytest.raises(ValueError, match="unused frontier choice bits"):
        rs_decode_choices("BA==", 1, 2)


def test_parallel_file_hashing_and_bytes_sha256(tmp_path):
    _require_rs()
    payloads = [b"", b"abc", b"x" * 100_000]
    paths = []
    for i, data in enumerate(payloads):
        assert rs_bytes_sha256hex(data) == bytes_sha256hex(data)
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(data)
        paths.append(str(p))
    assert rs_hash_files_parallel(paths) == [file_sha256hex(p) for p in paths]


def test_sha_mismatch_refused(monkeypatch, tmp_path):
    dummy = tmp_path / "lib.so"
    dummy.write_bytes(b"not a real library")
    monkeypatch.setenv("PQ_CATALOG_RS", str(dummy))
    monkeypatch.setenv("PQ_CATALOG_RS_SHA256", "0" * 64)
    with pytest.raises(CatalogRsError, match="SHA-256 mismatch"):
        catalog_rs_engine()
