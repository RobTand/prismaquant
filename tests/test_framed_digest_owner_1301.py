"""Framing and domains retain their existing identities through one owner."""
from __future__ import annotations

import pytest

from prismaquant import digests


def test_source_v2_reuses_frame_owner_with_its_distinct_domain(monkeypatch):
    owner = getattr(digests, "length_framed_bytes_sha256", None)
    seen = []

    def framed(frames, *, prefix):
        assert owner is not None
        rows = list(frames)
        seen.append((prefix, rows))
        return owner(rows, prefix=prefix)

    monkeypatch.setattr(digests, "length_framed_bytes_sha256", framed)
    digests.source_tree_profiles([("é.py", b"\0\xff"), ("a.py", b"first")])
    assert seen == [(b"prismaquant.source_tree.v2\0",
                     [b"a.py", b"first", "é.py".encode(), b"\0\xff"])]


def test_frame_owner_propagates_stream_failure_without_consuming_more():
    observed = []

    def frames():
        observed.append("first")
        yield b"first"
        observed.append("failure")
        raise RuntimeError("fixture stream failed")

    with pytest.raises(RuntimeError, match="fixture stream failed"):
        digests.length_framed_bytes_sha256(frames(), prefix=b"domain\n")
    assert observed == ["first", "failure"]
