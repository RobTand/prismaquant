"""Differential and regression tests for pq-catalog-rs against pure-Python oracles."""
from __future__ import annotations

from binascii import b2a_base64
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
from prismaquant.digests import (
    DIRECT_ASCII_LAX,
    DIRECT_ASCII_STRICT,
    DIRECT_UTF8_STRICT,
    bytes_sha256hex,
    file_sha256hex,
)


def _require_rs():
    if os.environ.get("PQ_CATALOG_RS") is None:
        pytest.skip("PQ_CATALOG_RS not set")
    assert catalog_rs_engine() is not None


def _py_encode_choices(indices, width: int) -> str:
    """Independent pure-Python oracle for bit-packed choice encoding."""
    size = (len(indices) * width + 7) // 8
    packed = sum(index << (i * width) for i, index in enumerate(indices))
    return b2a_base64(packed.to_bytes(size, "little"), newline=False).decode("ascii")


def test_duplicate_keys_constants_and_json_edge_cases():
    _require_rs()
    for raw in (b'{"a": 1, "a": 2}', b'{"x": [{"k": 1, "m": {"z": 1, "z": 2}}]}'):
        with pytest.raises(DuplicateJsonKeyError):
            rs_strict_json_validate_and_hash(raw, reject_constants=True)

    for const in ("NaN", "Infinity", "-Infinity"):
        raw = f'{{"v": {const}}}'.encode("utf-8")
        with pytest.raises(NonFiniteJsonError) as exc:
            rs_strict_json_validate_and_hash(raw, reject_constants=True)
        assert exc.value.constant == const
        assert rs_strict_json_validate_and_hash(raw, reject_constants=False) == bytes_sha256hex(raw)

    # P2 #5: reject leading '+' in \uXXXX escape and escape DEL (0x7f) in ASCII mode
    with pytest.raises(ValueError, match="invalid JSON"):
        rs_strict_json_validate_and_hash(b'"\\u+041"', reject_constants=True)
    del_raw = json.dumps({"del": "\x7f"}, ensure_ascii=False).encode("utf-8")
    rs_bytes, rs_sha = rs_canonical_encode_and_hash(del_raw, ensure_ascii=True, allow_nan=False)
    assert rs_bytes == DIRECT_ASCII_STRICT.encoded({"del": "\x7f"})
    assert rs_sha == DIRECT_ASCII_STRICT.sha256({"del": "\x7f"})


def test_canonical_encode_and_hash_parity():
    _require_rs()
    cases = [
        {"z": -0.0, "a": 0.0, "big": 10**40, "neg_big": -(10**40), "u": "hello\u0001\t\n😀é\x7f"},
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


def test_encode_decode_choices_parity_and_p1_regressions():
    _require_rs()
    for width in (1, 2, 5, 8, 9, 12, 16):
        max_val = (1 << width) - 1
        indices = [0, 1, max_val // 2, max_val, 0, max_val - 1]
        rs_b64 = rs_encode_choices(indices, width)
        assert rs_b64 == _py_encode_choices(indices, width)
        assert rs_decode_choices(rs_b64, len(indices), width) == indices

    # P1 #2: bytes(4) iterates as 4 choice indices, and invalid width/index fails closed
    assert rs_encode_choices(bytes(4), 2) == _py_encode_choices(bytes(4), 2)
    with pytest.raises(ValueError, match="invalid frontier choice width"):
        rs_encode_choices([0], 0)
    with pytest.raises(ValueError, match="invalid frontier choice index"):
        rs_encode_choices([4], 2)

    # P1 #3: nonzero Base64 padding bits (AB==) match Python a2b_base64(..., strict_mode=True)
    assert rs_decode_choices("AB==", 1, 1) == [0]
    with pytest.raises(ValueError, match="unused frontier choice bits"):
        rs_decode_choices("BA==", 1, 2)


def test_parallel_file_hashing_inode_binding_and_bytes_subclass(tmp_path):
    _require_rs()

    # P1 #4: bytes subclass with spoofed __len__ must not spoof FFI length
    class SpoofBytes(bytes):
        def __len__(self):
            return 10**9

    spoof = SpoofBytes(b"abc")
    assert rs_bytes_sha256hex(spoof) == bytes_sha256hex(b"abc")

    # P1 #1: checked parallel hashing verifies O_NOFOLLOW + (dev, ino, size)
    entries, paths = [], []
    for i, data in enumerate((b"", b"abc", b"x" * 100_000)):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(data)
        st = p.stat()
        entries.append((str(p), st.st_dev, st.st_ino, st.st_size))
        paths.append(str(p))
    assert rs_hash_files_parallel(entries) == [file_sha256hex(p) for p in paths]

    # Wrong inode fails closed
    bad_entry = (entries[0][0], entries[0][1], entries[0][2] + 1, entries[0][3])
    with pytest.raises(ValueError, match="file identity differs"):
        rs_hash_files_parallel([bad_entry])

    # Symlink refused by O_NOFOLLOW
    link = tmp_path / "link.bin"
    link.symlink_to(paths[1])
    st = os.stat(paths[1])
    with pytest.raises(OSError):
        rs_hash_files_parallel([(str(link), st.st_dev, st.st_ino, st.st_size)])


def test_sha_mismatch_refused(monkeypatch, tmp_path):
    dummy = tmp_path / "lib.so"
    dummy.write_bytes(b"not a real library")
    monkeypatch.setenv("PQ_CATALOG_RS", str(dummy))
    monkeypatch.setenv("PQ_CATALOG_RS_SHA256", "0" * 64)
    with pytest.raises(CatalogRsError, match="SHA-256 mismatch"):
        catalog_rs_engine()
