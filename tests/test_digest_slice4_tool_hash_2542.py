"""Slice 4 of #1301: tool hashlib calls use their byte-identical digests owners (#2542)."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from prismaquant import digests
from tools import duplication_inventory as inventory

ROOT = Path(__file__).resolve().parents[1]
# Stems, not paths: a literal path would make each tool a library edge of this test.
MIGRATED = ("audit_existing_t4", "audit_t4_render_paths", "build_stagea_forward_recovery_package",
            "build_stagea_seed_package", "build_stagea_split_package", "check_readset_coverage",
            "pilot_existing_t4", "prepare_extended_joint_quanta", "profile_stage_b_head",
            "provision_tessera_pin", "publish_artifact", "regenerate_joint_quanta", "reselect_mtp_fixed",
            "stage_b_preparation_submission")
PAYLOADS = (b"", b"\x00", "café \U0001F600".encode(), bytearray(b"ab" * 4097), memoryview(b"xyz" * 999))
TEXTS = ("", "café ☃ \U0001F600", "\ud800")
ROWS = {
    "manifest": [{"path": "café/☃.bin", "bytes": 3, "sha256": "0" * 64}, {"path": "a", "bytes": 0}],
    "surrogate": {"\ud800": "\udfff"},
    "nonfinite": [float("nan")],
    "mixed-keys": {1: "x", "a": 2},
}


def _outcome(call, value):
    try:
        return call(value)
    except (TypeError, ValueError) as error:
        return type(error), str(error)


@pytest.mark.parametrize("payload", PAYLOADS)
def test_bytes_and_incremental_digests_match_hashlib(payload):
    assert digests.bytes_sha256hex(payload) == hashlib.sha256(payload).hexdigest()
    whole, raw = digests.IncrementalSha256(), hashlib.sha256()
    for start in range(0, len(payload), 1000):
        whole.update(payload[start:start + 1000])
        raw.update(payload[start:start + 1000])
    assert whole.hexdigest() == raw.hexdigest() == hashlib.sha256(bytes(payload)).hexdigest()


@pytest.mark.parametrize("text", TEXTS)
def test_text_digest_matches_both_replaced_encodings(text):
    for replaced in (lambda t: hashlib.sha256(t.encode()).hexdigest(),
                     lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()):
        assert _outcome(digests.text_sha256hex, text) == _outcome(replaced, text)
    if text == "\ud800":
        with pytest.raises(UnicodeEncodeError):
            digests.text_sha256hex(text)


@pytest.mark.parametrize("rows", ROWS)
def test_strict_profile_matches_the_replaced_manifest_digest(rows):
    def replaced(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("utf-8")).hexdigest()
    assert _outcome(digests.DIRECT_ASCII_STRICT.sha256, ROWS[rows]) == _outcome(replaced, ROWS[rows])


def test_the_strict_parity_cases_refuse_as_before():
    with pytest.raises(ValueError, match="Out of range float values"):
        digests.DIRECT_ASCII_STRICT.sha256(ROWS["nonfinite"])
    with pytest.raises(TypeError, match="not supported between instances"):
        digests.DIRECT_ASCII_STRICT.sha256(ROWS["mixed-keys"])


def test_migrated_tools_keep_no_primitive_digest_site():
    for stem in MIGRATED:
        rel = f"tools/{stem}.py"
        assert not inventory._digest_sites(rel, ast.parse((ROOT / rel).read_text(encoding="utf-8"))), rel

