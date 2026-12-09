"""Safetensors header readers delegate to one owner (PQ #1303 slice).

The owning reader is ``prismaquant.source_read_plan.read_safetensors_header``
(the only one with length bounds, staged-read support and a header-is-object
check). Every other site that hand-parsed the 8-byte length prefix and the
JSON header must route through it. These tests compare real fixture bytes
and consumer results with the pre-consolidation parse, and retain the tool
reader's malformed-header refusal.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import io
import math
import os
import stat
from types import SimpleNamespace
from prismaquant import safetensors_header as shard
from prismaquant import source_read_plan as source
import hashlib
import torch
from safetensors.torch import save
from prismaquant.calibration_data import _decode_calibration_buffer, load_calibration_input
from prismaquant.layer_streaming import _advise_consumed_safetensors_pages


def _write_shard(path: Path, *, metadata=True) -> dict:
    """Write one small, real safetensors shard; return its header dict."""
    header = {
        "__metadata__": {"format": "pt"} if metadata else {"x": "1"},
        "tensor.a.weight": {"dtype": "F32", "shape": [2, 2],
                            "data_offsets": [0, 16]},
        "tensor.b.weight": {"dtype": "BF16", "shape": [4],
                            "data_offsets": [16, 24]},
    }
    blob = json.dumps(header, separators=(",", ":")).encode()
    payload = bytes(24)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
    return header


def _old_parse(path: Path) -> dict:
    """The pre-consolidation inline parse, kept here as the equality oracle."""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(length))


def _checkpoint(tmp_path):
    shard = tmp_path / "model-00001-of-00002.safetensors"
    header = _write_shard(shard)
    other = tmp_path / "model-00002-of-00002.safetensors"
    _write_shard(other, metadata=False)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"tensor.a.weight": shard.name,
                        "tensor.b.weight": shard.name}}))
    return tmp_path, shard, header


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return _checkpoint(tmp_path_factory.mktemp("header-checkpoint"))


def test_footprint_header_is_the_inline_parse(checkpoint):
    from prismaquant import footprint
    _dir, shard, _header = checkpoint
    assert footprint._read_safetensors_header(str(shard)) == _old_parse(shard)


def test_artifact_completeness_header_filters_metadata_like_before(checkpoint):
    from prismaquant import source_read_plan
    _dir, shard, _header = checkpoint
    old = {k: v for k, v in _old_parse(shard).items() if k != "__metadata__"}
    assert source_read_plan.read_tensor_header(shard) == old


def test_pipeline_parameter_count_matches_the_inline_parse(checkpoint):
    from prismaquant import pipeline
    directory, _shard, _header = checkpoint
    # the model carries an index, so the counter reads exactly the indexed
    # shards -- the same set the old inline parse read
    index = json.loads((Path(directory) / "model.safetensors.index.json").read_text())
    old_total = 0
    for name in sorted(set(index["weight_map"].values())):
        shard = Path(directory) / name
        for tensor, meta in _old_parse(shard).items():
            if tensor == "__metadata__":
                continue
            old_total += int(meta["shape"][0]) * (
                int(meta["shape"][1]) if len(meta["shape"]) > 1 else 1)
    assert pipeline._safetensors_parameter_count(directory) == old_total


def test_autoscale_resident_bytes_matches_the_inline_parse(checkpoint):
    from prismaquant import autoscale
    _dir, shard, header = checkpoint
    old_bytes = sum(int(m["shape"][0]) * (int(m["shape"][1])
                                          if len(m["shape"]) > 1 else 1) * 2
                    for k, m in header.items() if k != "__metadata__")
    assert autoscale._shard_resident_bytes(shard, dtype_bytes=2) == old_bytes


# Real malformed containers, not mocks: a file shorter than the u64 length
# prefix, and a real 8-byte prefix naming an impossible header length.
_MALFORMED_PREFIXES = [
    (b"\x01\x02\x03", "is too short to be a safetensors file"),
    (struct.pack("<Q", 1 << 40) + b"junk",
     "has an invalid safetensors header length"),
]


@pytest.mark.parametrize("consumer", [
    "footprint", "artifact_completeness", "pipeline", "autoscale",
])
@pytest.mark.parametrize("malformed,owner_refusal", _MALFORMED_PREFIXES)
def test_malformed_header_prefix_is_the_owner_refusal(
        tmp_path, consumer, malformed, owner_refusal):
    """Each consumer surfaces the container grammar owner's named refusal on
    a genuinely malformed shard — the error boundary a caller actually sees,
    never a bare JSON decode error, a silent raw-size fallback, or a
    swallowed header problem."""
    directory, shard, _header = _checkpoint(tmp_path)
    shard.write_bytes(malformed)
    expected = owner_refusal
    if consumer == "pipeline":
        # the parameter counter wraps the owner's refusal and names the shard
        expected = "cannot inspect safetensors shard .*" + owner_refusal
    with pytest.raises(ValueError, match=expected):
        if consumer == "footprint":
            from prismaquant import footprint
            footprint._read_safetensors_header(str(shard))
        elif consumer == "artifact_completeness":
            from prismaquant import source_read_plan
            source_read_plan.read_tensor_header(shard)
        elif consumer == "pipeline":
            from prismaquant import pipeline
            pipeline._safetensors_parameter_count(directory)
        else:
            from prismaquant import autoscale
            autoscale._shard_resident_bytes(shard, dtype_bytes=2)


def test_tp2_header_is_the_inline_parse(checkpoint):
    from tools import tp2_budget_plan
    _dir, shard, _header = checkpoint
    assert tp2_budget_plan.read_safetensors_header(shard) == _old_parse(shard)


def test_tp2_refusals_stay_header_errors(tmp_path):
    from tools import tp2_budget_plan
    truncated = tmp_path / "trunc.safetensors"
    truncated.write_bytes(b"\x01\x02\x03")
    with pytest.raises(tp2_budget_plan.HeaderError):
        tp2_budget_plan.read_safetensors_header(truncated)


# Moved from test_safetensors_prefix_owner_1800 (PQ #6031).
# Share prefix validation, not acquisition or refusal policy (PQ #1800).
class _PrefixAccepted(Exception):
    """Stop at the unchanged body read without allocating a large header."""


class _LengthStream(io.BytesIO):
    def __init__(self, raw):
        super().__init__(raw)
        self.reads = []

    def read(self, size: int | None = -1) -> bytes:
        self.reads.append(size)
        return super().read(size)


def _fd_fixture(monkeypatch, raw, *, size, body=None, regular=True):
    calls = []
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)

    def open_file(path, given_flags):
        calls.append(("open", path, given_flags))
        assert given_flags == flags
        return 47

    def file_stat(fd):
        calls.append(("fstat", fd))
        return SimpleNamespace(
            st_size=size, st_mode=(stat.S_IFREG if regular else stat.S_IFIFO) | 0o600)

    def read_at(fd, length, offset):
        calls.append(("pread", fd, length, offset))
        if offset == 0:
            return raw
        if body is None:
            raise _PrefixAccepted
        return body

    def close_file(fd):
        calls.append(("close", fd))

    # Replace only this module's OS surface, never pytest's global os functions.
    monkeypatch.setattr(shard, "os", SimpleNamespace(
        O_RDONLY=os.O_RDONLY, O_NONBLOCK=os.O_NONBLOCK,
        O_CLOEXEC=getattr(os, "O_CLOEXEC", 0), open=open_file,
        fstat=file_stat, pread=read_at, close=close_file))
    return calls


@pytest.mark.parametrize("raw", [b"x" * length for length in range(8)])
def test_short_prefixes_keep_distinct_refusals_and_read_counts(raw, monkeypatch):
    stream = _LengthStream(raw)
    with pytest.raises(ValueError) as refused:
        source.safetensors_header_length(stream, "source.safetensors", 64)
    assert str(refused.value) == "source.safetensors is too short to be a safetensors file"
    assert stream.reads == [8]
    assert stream.tell() == len(raw)

    calls = _fd_fixture(monkeypatch, raw, size=64)
    with pytest.raises(ValueError) as refused:
        shard._read_shard_header("source.safetensors")
    assert str(refused.value) == "source shard has no safetensors header length"
    assert calls[1:] == [("fstat", 47), ("pread", 47, 8, 0), ("close", 47)]


@pytest.mark.parametrize("length,size,bound,accepted", [
    (0, 64, 64, False),
    (1, 9, 1, True),
    (2, 10, 2, True),
    (2, 9, 64, False),
    (100_000_000, 100_000_008, 100_000_000, True),
    (100_000_001, 100_000_009, 100_000_000, False),
    (2**64 - 1, 2**64 + 7, 100_000_000, False),
    (256, 264, 256, True),
    (256, 264, 255, False),
    (1, 8, 64, False),
    (1, 7, 64, False),
])
def test_prefix_boundaries_keep_unsigned_little_endian_and_each_bound(
        length, size, bound, accepted, monkeypatch):
    raw = struct.pack("<Q", length)
    monkeypatch.setattr(source, "SAFETENSORS_HEADER_MAX_BYTES", bound)
    monkeypatch.setattr(shard, "MAX_HEADER_BYTES", bound)
    stream = _LengthStream(raw)
    calls = _fd_fixture(monkeypatch, raw, size=size)
    if accepted:
        assert source.safetensors_header_length(stream, "source.safetensors", size) == length
        with pytest.raises(_PrefixAccepted):
            shard._read_shard_header("source.safetensors")
        assert calls[1:] == [
            ("fstat", 47), ("pread", 47, 8, 0),
            ("pread", 47, length, 8), ("close", 47)]
    else:
        with pytest.raises(ValueError) as refused:
            source.safetensors_header_length(stream, "source.safetensors", size)
        assert str(refused.value) == "source.safetensors has an invalid safetensors header length"
        with pytest.raises(ValueError) as refused:
            shard._read_shard_header("source.safetensors")
        assert str(refused.value) == "source shard header length is out of range"
        assert calls[1:] == [("fstat", 47), ("pread", 47, 8, 0), ("close", 47)]
    assert stream.reads == [8]
    assert stream.tell() == 8


def test_stream_routes_only_the_eight_bytes_and_its_own_profile(monkeypatch):
    owner = source.safetensors_prefix_length
    seen = []

    def record(raw, size, **profile):
        seen.append((raw, size, profile))
        return owner(raw, size, **profile)

    monkeypatch.setattr(source, "safetensors_prefix_length", record)
    monkeypatch.setattr(source, "SAFETENSORS_HEADER_MAX_BYTES", 4)
    raw = struct.pack("<Q", 2)
    stream = _LengthStream(raw + b"{}trailing")
    assert source.safetensors_header_length(stream, "source.safetensors", 32) == 2
    assert seen == [(raw, 32, {
        "max_bytes": 4,
        "short_error": "source.safetensors is too short to be a safetensors file",
        "range_error": "source.safetensors has an invalid safetensors header length",
    })]
    assert stream.reads == [8]
    assert stream.tell() == 8


def test_fd_routes_only_the_eight_bytes_and_its_own_profile(monkeypatch):
    owner = source.safetensors_prefix_length
    seen = []

    def record(raw, size, **profile):
        seen.append((raw, size, profile))
        return owner(raw, size, **profile)

    monkeypatch.setattr(shard, "safetensors_prefix_length", record)
    monkeypatch.setattr(shard, "MAX_HEADER_BYTES", 3)
    raw = struct.pack("<Q", 2)
    calls = _fd_fixture(monkeypatch, raw, size=32)
    with pytest.raises(_PrefixAccepted):
        shard._read_shard_header("source.safetensors")
    assert seen == [(raw, 32, {
        "max_bytes": 3,
        "short_error": "source shard has no safetensors header length",
        "range_error": "source shard header length is out of range",
    })]
    assert calls[-2:] == [("pread", 47, 2, 8), ("close", 47)]


def test_fd_regular_file_fence_precedes_any_prefix_read(monkeypatch):
    calls = _fd_fixture(monkeypatch, b"", size=64, regular=False)
    with pytest.raises(ValueError) as refused:
        shard._read_shard_header("source.safetensors")
    assert str(refused.value) == "source shard is not a regular file"
    assert calls[1:] == [("fstat", 47), ("close", 47)]


@pytest.mark.parametrize("body,declared,error,message", [
    (b"{}", 3, ValueError, "source shard header is shorter than it declares"),
    (b"[]", 2, ValueError, "source shard header is not an object"),
    (b"not-json", 8, json.JSONDecodeError, None),
    (b"\xff", 1, UnicodeDecodeError, None),
])
def test_fd_body_policy_and_finally_close_stay_local(
        body, declared, error, message, monkeypatch):
    if message is None:
        with pytest.raises(error) as old_parser:
            json.loads(body)
        message = str(old_parser.value)
    calls = _fd_fixture(monkeypatch, struct.pack("<Q", declared),
                        size=declared + 11, body=body)
    with pytest.raises(error) as refused:
        shard._read_shard_header("source.safetensors")
    assert str(refused.value) == message
    assert refused.value.__cause__ is None
    assert calls[-2:] == [("pread", 47, declared, 8), ("close", 47)]


def test_fd_ordinary_json_policy_is_not_replaced_by_strict_shipcard(monkeypatch):
    body = b'{"x":1,"x":2,"nan":NaN}'
    calls = _fd_fixture(monkeypatch, struct.pack("<Q", len(body)),
                        size=len(body) + 11, body=body)
    header, base, size = shard._read_shard_header("source.safetensors")
    assert header["x"] == 2
    assert math.isnan(header["nan"])
    assert (base, size) == (8 + len(body), 11 + len(body))
    assert calls[-2:] == [("pread", 47, len(body), 8), ("close", 47)]


def test_staged_header_keeps_one_prefix_request_and_never_opens_path(tmp_path, monkeypatch):
    path = tmp_path / "source.safetensors"
    raw = struct.pack("<Q", 2) + b"{}payload"
    path.write_bytes(raw)
    reads = []

    def prefix(given_path, **request):
        reads.append((given_path, request))
        return raw

    def refuse_open(*args, **kwargs):
        pytest.fail("staged header unexpectedly opened the declared path")

    monkeypatch.setattr(source, "open", refuse_open, raising=False)
    assert source.read_safetensors_header(
        str(path), source_reads=SimpleNamespace(prefix=prefix)) == ({}, 10, len(raw))
    assert reads == [(str(path), {"nbytes": 8, "where": "safetensors header"})]


# Moved from test_safetensors_prefix_consumers_2166 (PQ #6031).
# Real-byte prefix compatibility; no GPU or serving qualification.
@pytest.mark.parametrize("raw", [b"", b"\x00", b"\xff" * 7, bytes(8),
                                 (1).to_bytes(8, "little"),
                                 (2**64 - 1).to_bytes(8, "little")])
def test_malformed_prefix_keeps_each_consumer_refusal(raw, tmp_path):
    error = ("exact calibration input has no safetensors header length"
             if len(raw) < 8 else "exact calibration input header length is out of range")
    with pytest.raises(ValueError) as exc:
        _decode_calibration_buffer(raw)
    assert str(exc.value) == error
    path = tmp_path / "bad.safetensors"
    path.write_bytes(raw)
    with pytest.raises(ValueError) as exc:
        _advise_consumed_safetensors_pages(str(path), [])
    assert str(exc.value) == "invalid safetensors header for consumed-page release"


def test_calibration_public_api_and_buffer_preserve_exact_draw(tmp_path):
    ids = torch.arange(32, dtype=torch.int64).reshape(4, 8)
    provenance = {"source": "fixture", "fit_tokens": 32, "nsamples": 4, "seqlen": 8,
                  "fit_ids_sha256": hashlib.sha256(ids.to(torch.int32).numpy().tobytes()).hexdigest()}
    raw = save({"calibration_ids": ids}, metadata={"calibration_provenance": json.dumps(provenance)})
    decoded, metadata = _decode_calibration_buffer(raw)
    assert decoded.numpy().tobytes() == ids.numpy().tobytes()
    assert metadata == provenance
    path = tmp_path / "tokens.safetensors"
    path.write_bytes(raw)
    result = load_calibration_input(path, expected_sha256=hashlib.sha256(raw).hexdigest(),
                                    n_samples=4, seqlen=8)
    assert result[0].numpy().tobytes() == ids.numpy().tobytes()


def test_exact_end_header_still_uses_each_local_parser(tmp_path):
    # Prefix is valid at EOF; calibration refuses missing metadata, while an
    # empty page-release roster is valid and emits no payload advice.
    raw = (2).to_bytes(8, "little") + b"{}"
    with pytest.raises(ValueError, match="^exact calibration input requires calibration_provenance JSON$"):
        _decode_calibration_buffer(raw)
    path = tmp_path / "empty.safetensors"
    path.write_bytes(raw)
    _advise_consumed_safetensors_pages(str(path), [])
    assert path.read_bytes() == raw
