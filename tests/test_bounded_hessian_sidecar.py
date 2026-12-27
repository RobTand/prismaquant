"""Capture entries must preserve Hessian bytes and survive a failed replacement."""
from hashlib import sha256

import pytest
import torch

from prismaquant import activation_cache_io as cache
from prismaquant.calibration_capture_cache import _write_capture_entry


def write_entry(root, hessian):
    return _write_capture_entry(root, "unit", inputs=torch.ones(2, 128),
                                hessian=hessian, count=512, max_abs=1.)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("directory", ["ascii", "café"])
def test_capture_binds_exact_tensor_and_archive_bytes(tmp_path, dtype, directory):
    root = tmp_path / directory
    expected = torch.arange(128 * 128, dtype=torch.float32).to(dtype).reshape(128, 128).t()
    path, record, fingerprint = write_entry(root, expected)
    raw = path.read_bytes()
    assert record == {"path": str(path.relative_to(root)), "sha256": sha256(raw).hexdigest()}
    assert fingerprint["size"] == len(raw)
    restored = torch.load(path, weights_only=True)
    assert restored["name"] == "unit" and restored["count"] == 512
    assert restored["max_abs"] == 1.
    assert restored["hessian"].dtype == dtype
    assert torch.equal(restored["hessian"].contiguous().view(torch.uint8),
                       expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("failure", ["serialization", "fsync"])
def test_record_failure_preserves_previous_published_capture(tmp_path, monkeypatch, failure):
    import os

    path, record, _ = write_entry(tmp_path, torch.eye(128))
    def refuse(*args, **kwargs):
        raise OSError("capture write failed")

    if failure == "serialization":
        monkeypatch.setattr(cache.torch, "save", refuse)
    else:
        monkeypatch.setattr(os, "fsync", refuse)
    with pytest.raises(OSError, match="capture write failed"):
        write_entry(tmp_path, torch.zeros(128, 128))
    assert sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert torch.equal(torch.load(path, weights_only=True)["hessian"], torch.eye(128))


def test_bounded_writer_refuses_an_undersized_entry(tmp_path, monkeypatch):
    path, record, _ = write_entry(tmp_path, torch.eye(128))
    limit = 1024
    def serialize(entry, sink):
        sink.write(bytes(limit))
        sink.write(b"x")

    monkeypatch.setattr(cache.torch, "save", serialize)
    with pytest.raises(RuntimeError, match="serialized entry exceeds its preallocated ceiling"):
        cache.write_activation_cache_entry(path.parent, "unit", torch.ones(128, 128),
            serialized_digest=cache.SerializedEntryDigest(max_bytes=limit), preallocate_bytes=limit)
    assert sha256(path.read_bytes()).hexdigest() == record["sha256"]
