"""Package JSON writers and the KL row seed use digests profiles (#1301, #2646).

Each profile gives the bytes and the refusal of the raw call it replaced.
test_tensor_digest_retention_2638.py checks the migrated module sources; it already reads the tree.
"""
import ast
import hashlib
import json
import math
from pathlib import Path

import pytest

from prismaquant import digests

ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT / "docs/audits/digest_site_census_pq1301_2026-10-04.json"
RAW = {
    "DIRECT_ASCII_INDENT1_LAX": {"indent": 1},
    "DIRECT_ASCII_INDENT2_LAX": {"indent": 2},
    "DIRECT_ASCII_INDENT2_STRICT": {"indent": 2, "allow_nan": False},
    "DIRECT_ASCII_SPACED_LAX": {},
}
VALUES = [
    {"b": [1, 2.5, None, True, False], "a": {"z": "caf\u00e9 \U0001f600", "y": [], "x": {}}},
    {"nonfinite": [math.nan, math.inf, -math.inf]},
    {"surrogate": "\ud800", "\udfff": "line\nfeed"},
    {1: "x", "a": 2},
    [], {}, "", 0, -0.0, 1e308,
]
def _outcome(encode, value):
    try:
        return encode(value)
    except (TypeError, ValueError) as error:
        return type(error), str(error)



@pytest.mark.parametrize("name", RAW)
def test_profile_gives_the_raw_bytes_and_refusals(name):
    profile, options = getattr(digests, name), {"sort_keys": True, **RAW[name]}
    for value in VALUES:
        raw = _outcome(lambda item: json.dumps(item, **options), value)
        assert _outcome(profile.text, value) == raw
        encoded = raw if isinstance(raw, tuple) else raw.encode()
        assert _outcome(profile.encoded, value) == encoded
        if name == "DIRECT_ASCII_INDENT2_STRICT":
            framed = raw if isinstance(raw, tuple) else (raw + "\n").encode("utf-8")
            assert _outcome(digests.indent2_json_file_bytes, value) == framed
    assert _outcome(profile.text, {1: "x", "a": 2})[0] is TypeError
    nonfinite = _outcome(profile.text, VALUES[1])
    assert (nonfinite[0] is ValueError) if options.get("allow_nan") is False else "NaN" in nonfinite


def test_bytes_sha256digest_gives_the_raw_digest():
    for data in (b"", b"prismaquant.kl_fisher.global_row.v1:19:last:7:1:4", "caf\u00e9".encode(), b"\x00\xff\n"):
        assert digests.bytes_sha256digest(data) == hashlib.sha256(data).digest()
        assert digests.bytes_sha256digest(bytearray(data))[:8] == hashlib.sha256(data).digest()[:8]


def test_the_2646_closure_accounts_for_each_census_call():
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    closure = census["reconciliation_2646_closure"]
    ids = [rid for group in ("migrated", "deleted", "retained") for rid in closure[group]]
    assert len(ids) == len(set(ids)) == 20
    calls = {row["id"]: row for row in census["refresh_2540"]["calls"]}
    assert set(ids) <= calls.keys()
    live = {rid for row in census["live_byte_consumers_2646"]["records"] for rid in row["historical_ids"]}
    earlier = census["reconciliation_2646_live"]
    by_route = lambda route: {rid for rid, how in closure["migrated"].items() if how == route}
    assert by_route("live_byte_consumers_2646") == live
    assert by_route("reconciliation_2646_live") == set(earlier["completed_calls"])
    assert closure["retained"].keys() == set(earlier["deferred_calls"])
    assert {calls[rid]["callee"] for rid in ids} == {"hashlib.sha256"}
    assert closure["route"] == "prismaquant.digests.bytes_sha256hex"
