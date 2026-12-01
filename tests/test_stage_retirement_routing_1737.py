"""The successor check delegates to the SHA-256 owner on both paths (#1737)."""
import hashlib
import json

import pytest

import prismaquant.stage_a_retirement as retire
from prismaquant.digests import bytes_sha256hex
from tests.delegation_recording import record_unary_calls


def test_successor_pinned_check_routes_to_owner(monkeypatch, tmp_path):
    calls = record_unary_calls(monkeypatch, retire, "bytes_sha256hex")
    successor = {"generation": "7", "run_identity_sha256": "a" * 64}
    record = {"boundary_storage": {"session": successor}}
    target = tmp_path / "successor.json"
    raw = (json.dumps(record, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    target.write_bytes(raw)
    space = tmp_path / "space"
    space.mkdir()
    session = {"generation": "6", "run_identity_sha256": "b" * 64}
    out = retire._successor(target, digest, space=space, session=session)
    assert out["sha256"] == digest
    with pytest.raises(retire.RetirementRefused, match="pinned digest"):
        retire._successor(target, "0" * 64, space=space, session=session)
    assert len(calls) == 2


def test_stage_retirement_values_match_verbatim_spelling():
    raw = b"\x00\x01stage-retirement"
    assert bytes_sha256hex(raw) == hashlib.sha256(raw).hexdigest()
