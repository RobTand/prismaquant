"""Newline roster digest profile checks (#1446)."""
from __future__ import annotations

from prismaquant import digests


def test_newline_profiles_keep_order_and_delimiters():
    assert digests.newline_utf8_bytes(["z", "é"]) == b"z\n\xc3\xa9"
    assert digests.newline_utf8_bytes(["é", "z"]) == b"\xc3\xa9\nz"
    assert digests.newline_utf8_bytes([]) == b""
    assert digests.newline_utf8_bytes([""]) == b""
    assert digests.newline_utf8_bytes(["a\n", "b"]) == b"a\n\nb"
    assert digests.sorted_newline_utf8_sha256(["z", "a"]) == (
        "64c921e065cd064a44d3489523757c632d4ce09132e80a1ef6d58cee9456e913"
    )
