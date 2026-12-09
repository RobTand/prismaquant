"""Slice 7A of #1301 (#2541): the last package JSON and hashlib calls use digests owners."""
import hashlib
import json
import math
from pathlib import Path

import pytest

# joint_cost_quantum and joint_cost_stage_a are checked in test_quantum_failure_counters and
# test_stage_a_produced_readahead: importing them here takes this test over the reach budget.
from prismaquant import digests, stage_b_workspace_profile, validation_harness

# Each new profile and the json.dumps keywords of the calls it replaced.
RECIPES = {
    "DIRECT_ASCII_INDENT2_STRICT_DEFAULT_STR": {"indent": 2, "allow_nan": False, "default": str},
    "DIRECT_ASCII_SPACED_STRICT_DEFAULT_REPR": {"default": repr, "allow_nan": False},
}
REFUSED = [math.nan, {"x": math.inf}, [-math.inf], {1: "a", "b": 2}, {(1, 2): 1}]


class Opaque:
    def __str__(self):
        return "opaque-\u00e9"

    def __repr__(self):
        return "Opaque(\u2603)"


def outcome(call):
    try:
        return call()
    except (TypeError, ValueError) as exc:
        return type(exc), str(exc)


def oracle(value, **kwargs):
    return json.dumps(value, sort_keys=True, **kwargs)


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("value", [
    {"b": [1, 2.5, None, -0.0], "a": {"\u00e9": "\u2603\ud800", "z": True}},
    {"p": Path("/x/\u00e9"), "o": Opaque()}, {10: "ten", 9: "nine"}, [], "", *REFUSED,
])
def test_profile_text_and_refusals_match_the_replaced_recipe(name, value):
    profile = getattr(digests, name)
    assert outcome(lambda: profile.text(value)) == outcome(lambda: oracle(value, **RECIPES[name]))


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("value", REFUSED)
def test_profile_refusals_raise(name, value):
    assert type(outcome(lambda: getattr(digests, name).text(value))) is tuple


def test_profile_literals():
    assert (digests.DIRECT_ASCII_INDENT2_STRICT_DEFAULT_STR.text({"b": Path("p"), "a": ["\u00e9"]})
            == '{\n  "a": [\n    "\\u00e9"\n  ],\n  "b": "p"\n}')
    assert (digests.DIRECT_ASCII_SPACED_STRICT_DEFAULT_REPR.text({"b": Opaque(), "a": [1, 2]})
            == '{"a": [1, 2], "b": "Opaque(\\u2603)"}')


@pytest.mark.parametrize("data", [b"", b"abc", bytearray(b"abc"), memoryview(b"\x00\xff" * 9)])
def test_blake2b_16_hex_matches_hashlib(data):
    assert digests.blake2b_16_hex(data) == hashlib.blake2b(data, digest_size=16).hexdigest()


def test_blake2b_16_hex_literals():
    assert digests.blake2b_16_hex(b"") == "cae66941d9efbd404e4d88758ea67670"
    assert digests.blake2b_16_hex(memoryview(b"abc")) == "cf4ab791c62b8d2b2109c90275287816"


def test_write_profile_bytes_and_refusal(tmp_path):
    value = {"b": tmp_path, "a": [1.5, "\u00e9"]}
    raw = (oracle(value, indent=2, allow_nan=False, default=str) + "\n").encode()
    assert stage_b_workspace_profile.write_profile(tmp_path / "p.json", value) == hashlib.sha256(raw).hexdigest()
    assert (tmp_path / "p.json").read_bytes() == raw
    with pytest.raises(ValueError):
        stage_b_workspace_profile.write_profile(tmp_path / "n.json", {"x": math.nan})
    assert not (tmp_path / "n.json").exists()


def test_model_reference_digest(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b.bin").write_bytes(b"\x00b")
    (tmp_path / "d" / "a.txt").write_bytes(b"a")
    tree = hashlib.sha256(b"a.txt\0a" + b"b.bin\0\x00b").hexdigest()
    assert validation_harness._sha256_model_reference(str(tmp_path / "d")) == (tree, "local_content")
    one = validation_harness._sha256_model_reference(str(tmp_path / "d" / "a.txt"))
    assert one == (hashlib.sha256(b"a").hexdigest(), "local_content")
    remote = validation_harness._sha256_model_reference("org/m\u00e9")
    assert remote == (hashlib.sha256("hf:org/m\u00e9".encode()).hexdigest(), "remote_identifier")

