"""Slice 4 of #1301: real consumers keep their digests after the #2542 route.

Kept apart from the owner-parity test, whose site scan reads every tool as data.
"""
import hashlib
import os
from types import SimpleNamespace

import pytest

from tools import check_readset_coverage as coverage
from tools import provision_tessera_pin as provision
from tools import publish_artifact as publish


def test_publish_scan_and_replay_keep_whole_and_block_digests(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "SNAPSHOT_BLOCK_BYTES", 7)
    data = "café-☃-".encode() * 3
    path = tmp_path / "w.bin"
    path.write_bytes(data)
    fd = os.open(path, os.O_RDONLY)
    try:
        scanned = publish._scan_file(fd, len(data))
        assert scanned.sha256 == hashlib.sha256(data).hexdigest()
        assert scanned.block_sha256 == tuple(
            hashlib.sha256(data[i:i + 7]).hexdigest() for i in range(0, len(data), 7))
        assert (scanned.content, scanned.read_calls) == (data, -(-len(data) // 7))
        entry = SimpleNamespace(fd=fd, size=len(data), sha256=scanned.sha256, relative_path="w.bin")
        publish._replay_frozen_digests(SimpleNamespace(entries=[entry, SimpleNamespace(fd=None)]))
        path.write_bytes(data[:-1] + b"!")
        with pytest.raises(publish.FrozenSnapshotError, match="held bytes diverged during upload: w.bin"):
            publish._replay_frozen_digests(SimpleNamespace(entries=[entry]))
    finally:
        os.close(fd)
    empty = tmp_path / "empty.bin"
    empty.touch()
    fd = os.open(empty, os.O_RDONLY)
    try:
        assert publish._scan_file(fd, 0).sha256 == hashlib.sha256(b"").hexdigest()
    finally:
        os.close(fd)


def test_readset_loader_keeps_its_pin_and_refusal(tmp_path):
    path = tmp_path / "r.json"
    path.write_bytes(b'{"a": "\\u00e9"}')
    assert coverage._load_json(str(path), hashlib.sha256(path.read_bytes()).hexdigest()) == {"a": "é"}
    with pytest.raises(ValueError, match=f"does not hash to {'0' * 64}"):
        coverage._load_json(str(path), "0" * 64)


def test_provision_contract_digest_is_the_owner_bytes_digest():
    assert provision.bytes_sha256hex(b"{}\n") == hashlib.sha256(b"{}\n").hexdigest()
