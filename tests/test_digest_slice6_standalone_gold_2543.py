"""Slice 6 of #1301: standalone and gold-producer tools use byte-identical digests profiles."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from prismaquant import digests
from tools import duplication_inventory as inventory

ROOT = Path(__file__).resolve().parents[1]
# Each profile and the json.dumps keywords of the calls it replaced.
ORIGINAL_KWARGS = {
    "DIRECT_ASCII_STRICT": {"separators": (",", ":"), "allow_nan": False},
    "DIRECT_ASCII_LAX": {"separators": (",", ":")},
    "DIRECT_ASCII_LAX_DEFAULT_STR": {"separators": (",", ":"), "default": str},
    "DIRECT_ASCII_INDENT2_STRICT": {"indent": 2, "allow_nan": False},
    "DIRECT_ASCII_SPACED_STRICT": {"allow_nan": False},
    "DIRECT_ASCII_INDENT2_LAX": {"indent": 2},
    "DIRECT_UTF8_STRICT": {"separators": (",", ":"), "ensure_ascii": False, "allow_nan": False},
}
# Stems, not paths: a literal path would make each tool a library edge of this test.
RETAINED = {
    "build_streamed_full_kl_teacher": set(),
    "dsv4_wikitext_inputs": set(),
    "gold_engine_options": set(),
    "prepare_dsv4_wikitext_inputs": set(),
    "prismaquant_runtime_snapshot": {"_file_sha256"},
    "serve_fingerprint": {"_decode_record_sha256", "_file_identity"},
}
VALUES = {
    "nested-unicode": {"b": [1, {"z": None, "a": "café ☃ \U0001F600"}], "a": {"y": True, "x": 1.5}},
    "empty": [{}, [], ""],
    "surrogate": "\ud800",
    "nonfinite": {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")},
    "custom-object": {"p": Path("café")},
    "mixed-keys": {1: "x", "a": 2},
    "token-ids": [0, 7, 151643],
}


def _outcome(encode, value):
    try:
        return encode(value)
    except (TypeError, ValueError) as error:
        return type(error), str(error)


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("profile", ORIGINAL_KWARGS)
def test_profile_matches_the_replaced_json_dumps(profile, value):
    def old(v):
        return json.dumps(v, sort_keys=True, **ORIGINAL_KWARGS[profile]).encode("utf-8")

    owner = getattr(digests, profile)
    assert _outcome(owner.encoded, VALUES[value]) == _outcome(old, VALUES[value])
    assert _outcome(owner.sha256, VALUES[value]) == _outcome(
        lambda v: hashlib.sha256(old(v)).hexdigest(), VALUES[value])


@pytest.mark.parametrize("raw", [b"", b"\x00\xff", "café".encode(), bytes(range(256)) * 9])
def test_byte_and_text_hashes_match_hashlib(raw):
    assert digests.bytes_sha256hex(raw) == hashlib.sha256(raw).hexdigest()
    text = raw.decode("latin-1")
    assert digests.text_sha256hex(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_parity_cases_exercise_each_option():
    nonfinite, custom = VALUES["nonfinite"], VALUES["custom-object"]
    assert digests.DIRECT_ASCII_LAX.text(nonfinite) == '{"-inf":-Infinity,"inf":Infinity,"nan":NaN}'
    for strict in ("DIRECT_ASCII_STRICT", "DIRECT_ASCII_SPACED_STRICT", "DIRECT_ASCII_INDENT2_STRICT",
                   "DIRECT_UTF8_STRICT"):
        with pytest.raises(ValueError, match="Out of range float values"):
            getattr(digests, strict).text(nonfinite)
    with pytest.raises(TypeError, match="not JSON serializable"):
        digests.DIRECT_ASCII_LAX.text(custom)
    assert digests.DIRECT_ASCII_LAX_DEFAULT_STR.text(custom) == '{"p":"caf\\u00e9"}'
    assert digests.DIRECT_UTF8_STRICT.text(custom | {"p": "café"}) == '{"p":"café"}'
    assert digests.DIRECT_ASCII_SPACED_STRICT.text({"b": 1, "a": [2]}) == '{"a": [2], "b": 1}'
    assert digests.DIRECT_ASCII_INDENT2_STRICT.text({"a": [2]}) == '{\n  "a": [\n    2\n  ]\n}'


@pytest.mark.parametrize("stem", RETAINED)
def test_migrated_tools_keep_only_the_retained_raw_sites(stem):
    rel = f"tools/{stem}.py"
    sites = inventory._digest_sites(rel, ast.parse((ROOT / rel).read_text(encoding="utf-8")))
    assert sites == {f"hashlib:{rel}::{scope}" for scope in RETAINED[stem]}
