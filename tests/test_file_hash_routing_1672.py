"""File-hash helpers route through the digests owners (issue #1672).

The three recorder/sentinel wiring tests this file once carried (union,
teacher and document routes) only re-asserted which owner each helper
forwards to, so they are removed. What stays pins actual behavior: each
helper's digest matches hashlib over the same bytes, and the document
serialization recipe is checked over its bytes.
"""

from __future__ import annotations

import hashlib

from prismaquant.digests import bytes_sha256hex, canonical_json_bytes
from tools.full_kl_teacher_payload import file_sha256


def test_values_match_hashlib(tmp_path):
    blob = b"abc" * 1000
    target = tmp_path / "v.bin"
    target.write_bytes(blob)
    want = hashlib.sha256(blob).hexdigest()
    assert file_sha256(target) == want
    encoded = canonical_json_bytes({'a': 1}, where='document') + b'\n'
    assert encoded == b'{"a":1}\n'
    assert bytes_sha256hex(encoded) == hashlib.sha256(encoded).hexdigest()
