"""Current #2635 consumers, after 60060a69c0 removed the private file hasher."""
from __future__ import annotations

import builtins
import hashlib
import json
import os

import pytest

from prismaquant import digests, shipcard


def test_file_wrapper_uses_one_owner_stream(tmp_path, monkeypatch):
    assert shipcard.file_sha256hex is digests.file_sha256hex
    path = tmp_path / "payload"
    raw = b"x" * digests.FILE_BLOCK_BYTES + b"\x00"
    path.write_bytes(raw)
    real_open = builtins.open
    opens, reads, calls = [], [], []

    class Reader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def read(self, size):
            chunk = self.handle.read(size)
            reads.append((size, len(chunk)))
            return chunk

    def observe_open(name, *args, **kwargs):
        handle = real_open(name, *args, **kwargs)
        if os.fspath(name) == str(path):
            opens.append((args, kwargs))
            return Reader(handle)
        return handle

    def owner(name, **kwargs):
        calls.append((name, kwargs))
        return digests.file_sha256hex(name, **kwargs)

    monkeypatch.setattr(builtins, "open", observe_open)
    monkeypatch.setattr(shipcard, "file_sha256hex", owner)
    assert shipcard.file_sha256(path) == hashlib.sha256(raw).hexdigest()
    assert calls == [(path, {})]
    assert opens == [(("rb",), {})]
    assert reads == [(digests.FILE_BLOCK_BYTES, digests.FILE_BLOCK_BYTES),
                     (digests.FILE_BLOCK_BYTES, 1), (digests.FILE_BLOCK_BYTES, 0)]


@pytest.mark.parametrize("error", [OSError("read failed"), ValueError("owner refused")])
def test_file_wrapper_keeps_error_to_none(tmp_path, monkeypatch, error):
    calls = []

    def refuse(path):
        calls.append(path)
        raise error

    monkeypatch.setattr(shipcard, "file_sha256hex", refuse)
    path = tmp_path / "payload"
    assert shipcard.file_sha256(path) is None
    assert calls == [path]


def test_model_and_manifest_hashes_match_the_input_bytes(tmp_path, monkeypatch):
    config = b'{"model_type":"tiny"}'
    auxiliary = "café\x00tokenizer".encode()
    (tmp_path / "config.json").write_bytes(config)
    (tmp_path / "tokenizer.json").write_bytes(auxiliary)
    monkeypatch.setattr(shipcard, "file_sha256hex", lambda *_: pytest.fail("Python file hash"))
    payload = {
        "config_sha": hashlib.sha256(config).hexdigest(),
        "weights": {},
        "auxiliary_files": {
            name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            for name, raw in (("config.json", config), ("tokenizer.json", auxiliary))
        },
    }
    expected = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()).hexdigest()
    assert shipcard.compute_model_sha(tmp_path) == expected
    raw = b"finished weight bytes\x00\xff"
    (tmp_path / "weights.safetensors").write_bytes(raw)
    manifest = shipcard.build_weight_content_manifest(tmp_path)
    assert manifest == {
        "schema": shipcard.WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {"weights.safetensors": {
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        }},
    }


@pytest.mark.parametrize("drift", [False, True], ids=["one-pass", "stat-drift"])
def test_rust_receipt_binds_one_read_to_the_file_stat(tmp_path, drift):
    header = json.dumps({
        "b": {"dtype": "U8", "shape": [3], "data_offsets": [3, 6]},
        "a": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]},
    }).encode()
    raw = len(header).to_bytes(8, "little") + header + b"abc\x00\xffz"
    path = tmp_path / "weights.safetensors"
    path.write_bytes(raw)
    ledger = {"a": hashlib.sha256(b"abc").hexdigest(), "b": hashlib.sha256(b"\x00\xffz").hexdigest()}
    initial = path.stat()
    expected = dict(expected_weight_manifest=shipcard.build_weight_content_manifest(tmp_path),
                    expected_tensor_sha256=ledger, expected_tensor_to_file=dict.fromkeys(ledger, path.name))
    receipt = shipcard.verify_safetensors_content_once(tmp_path, **expected)
    assert receipt["files"] == {path.name: {
        "stat": shipcard._content_stat(initial), "sha256": hashlib.sha256(raw).hexdigest(), "tensor_sha256": ledger}}
    assert (receipt["content_read_passes"], receipt["content_bytes_read"], receipt["read_calls"]) == (1, len(raw), 4)
    if drift:
        os.utime(path, ns=(initial.st_atime_ns, initial.st_mtime_ns + 1_000_000_000))
        with pytest.raises(ValueError, match="weight container changed after content receipt"):
            shipcard.validate_safetensors_content_receipt(tmp_path, receipt, **expected)
    else:
        shipcard.validate_safetensors_content_receipt(tmp_path, receipt, **expected)
