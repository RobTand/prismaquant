"""Independent literal bytes and routing seams for PQ #1988 (Refs #1301)."""

import hashlib
from pathlib import PurePosixPath

import pytest

from prismaquant import digests, footprint
from collections.abc import Mapping
from typing import cast


@pytest.mark.parametrize(("value", "raw"), [
    ({}, b"{}"),
    ({"z": "é😀", "a": "\n\x00\t\"\\"},
     b'{"a":"\\n\\u0000\\t\\\"\\\\","z":"\xc3\xa9\xf0\x9f\x98\x80"}'),
    ({"n": float("nan"), "p": float("inf"), "m": float("-inf")},
     b'{"m":-Infinity,"n":NaN,"p":Infinity}'),
    ({"z": -0.0, "a": [True, False, None, 1.0, 1e-7]},
     b'{"a":[true,false,null,1.0,1e-07],"z":-0.0}'),
    ({10: "x", 9: "y"}, b'{"9":"y","10":"x"}'),
    ({"tuple": (1, "é")}, b'{"tuple":[1,"\xc3\xa9"]}'),
])
def test_direct_utf8_lax_literal_bytes(value, raw):
    profile = digests.DIRECT_UTF8_LAX
    assert profile.text(value) == raw.decode("utf-8")
    assert profile.encoded(value) == raw
    assert profile.sha256(value) == hashlib.sha256(raw).hexdigest()
    assert profile.sha256_streamed(value) == hashlib.sha256(raw).hexdigest()


def test_direct_utf8_lax_options():
    profile = digests.DIRECT_UTF8_LAX
    assert profile.name == "direct-utf8-lax"
    assert profile.ensure_ascii is False
    assert profile.allow_nan is True
    assert profile.default is None
    assert profile.separators == (",", ":")
    assert profile.indent is None
    with pytest.raises(ValueError, match="Out of range float values"):
        digests.DIRECT_UTF8_STRICT.encoded(float("nan"))


@pytest.mark.parametrize(("value", "message"), [
    (PurePosixPath("/x"), "Object of type PurePosixPath is not JSON serializable"),
    (b"raw", "Object of type bytes is not JSON serializable"),
    ({(1, 2): 3}, "keys must be str, int, float, bool or None, not tuple"),
])
def test_direct_utf8_lax_native_type_refusal(value, message):
    with pytest.raises(TypeError) as refused:
        digests.DIRECT_UTF8_LAX.encoded(value)
    assert str(refused.value) == message
    assert refused.value.__cause__ is None


def test_direct_utf8_lax_cycle_refusal():
    cycle = []
    cycle.append(cycle)
    with pytest.raises(ValueError) as refused:
        digests.DIRECT_UTF8_LAX.encoded(cycle)
    assert str(refused.value) == "Circular reference detected"
    assert refused.value.__cause__ is None


@pytest.mark.parametrize("value", ["\ud800", {"\ud800": "x"}, {"x": "\udfff"}])
def test_direct_utf8_lax_strict_utf8_refusal(value):
    with pytest.raises(UnicodeEncodeError) as refused:
        digests.DIRECT_UTF8_LAX.encoded(value)
    assert refused.value.encoding == "utf-8"
    assert refused.value.reason == "surrogates not allowed"
    assert refused.value.__cause__ is None


def test_assignment_preserves_coercion_collision_and_call_order(monkeypatch):
    calls = []

    class Coerced:
        def __init__(self, label, text):
            self.label, self.text = label, text

        def __str__(self):
            calls.append(self.label)
            return self.text

    class Entries(dict):
        def items(self):
            calls.append("items")
            return {
                Coerced("name1", "é"): Coerced("fmt1", " fp8 "),
                Coerced("name2", "é"): Coerced("fmt2", " bf16 "),
            }.items()

    original = footprint.fr.canonical_format_name

    def canonical(value):
        calls.append(value)
        return original(value)

    def digest(raw):
        calls.append("bytes")
        assert raw == b'{"\xc3\xa9":"BF16"}'
        return "c" * 64

    monkeypatch.setattr(footprint.fr, "canonical_format_name", canonical)
    monkeypatch.setattr(footprint, "bytes_sha256hex", digest)
    assert footprint.assignment_serialization_sha256(Entries()) == "c" * 64
    assert calls == ["items", "name1", "fmt1", "FP8", "name2", "fmt2", "BF16", "bytes"]


@pytest.mark.parametrize(("value", "raw"), [
    ([float("nan"), float("inf"), float("-inf"), -0.0],
     b'{"a":[NaN,Infinity,-Infinity,-0.0]}'),
    ({10: "x", 9: "y"}, b'{"a":{"9":"y","10":"x"}}'),
    ((True, None, "é"), b'{"a":[true,null,"\xc3\xa9"]}'),
])
def test_assignment_registry_values_keep_direct_lax_bytes(monkeypatch, value, raw):
    monkeypatch.setattr(footprint.fr, "canonical_format_name", lambda fmt: value)
    assert footprint.assignment_serialization_sha256({"a": "fp8"}) == hashlib.sha256(raw).hexdigest()


def test_assignment_registry_cause_and_early_refusal(monkeypatch):
    cause = RuntimeError("registry cause")
    calls = []

    def refuse(fmt):
        calls.append(fmt)
        raise ValueError("registry sentinel") from cause

    def forbidden(raw):
        pytest.fail("refusal must precede byte hashing")

    monkeypatch.setattr(footprint.fr, "canonical_format_name", refuse)
    monkeypatch.setattr(footprint, "bytes_sha256hex", forbidden)
    with pytest.raises(ValueError, match="^registry sentinel$") as refused:
        footprint.assignment_serialization_sha256({"z": " fp8 ", "a": "bf16"})
    assert refused.value.__cause__ is cause
    assert calls == ["FP8"]


def test_assignment_routes_normalized_mapping_to_direct_utf8_lax(monkeypatch):
    calls = []

    class ProfileSeam:
        def encoded(self, value):
            calls.append(("encoded", value))
            return b"profile sentinel"

    def digest(raw):
        calls.append(("bytes", raw))
        return "d" * 64

    monkeypatch.setattr(footprint, "DIRECT_UTF8_LAX", ProfileSeam())
    monkeypatch.setattr(footprint, "bytes_sha256hex", digest)
    assert footprint.assignment_serialization_sha256({"z": " fp8 ", "a": " bf16 "}) == "d" * 64
    assert calls == [("encoded", {"z": "FP8_E4M3", "a": "BF16"}), ("bytes", b"profile sentinel")]
    assert footprint.DIRECT_UTF8_LAX is not digests.DIRECT_UTF8_STRICT


# --- moved from test_assignment_digest_routing_1816.py --------------------------------
# Pin assignment metadata bytes before delegating its final hash (#1816).

@pytest.mark.parametrize(
    ("assignment", "encoded"),
    [
        ({}, b"{}"),
        ({"z": " fp8 ", "a": " bf16 "}, b'{"a":"BF16","z":"FP8_E4M3"}'),
        (
            {"layers.é.weight": " fp8 ", "a\n\x00": "bf16"},
            '{"a\\n\\u0000":"BF16","layers.é.weight":"FP8_E4M3"}'.encode(),
        ),
        (
            {"a": " int4_w4a16_g128 "},
            b'{"a":"INT4_W4A16_g128"}',
        ),
        ({1: "fp8", "1": "bf16"}, b'{"1":"BF16"}'),
        ({"1": "bf16", 1: "fp8"}, b'{"1":"FP8_E4M3"}'),
        ({False: None, "empty": "  "}, b'{"False":"NONE","empty":""}'),
        ({"a": "unknown-format"}, b'{"a":"UNKNOWN-FORMAT"}'),
    ],
)
def test_assignment_digest_preserves_literal_bytes(assignment, encoded):
    expected = hashlib.sha256(encoded).hexdigest()
    actual = footprint.assignment_serialization_sha256(assignment)
    assert actual == expected
    assert len(actual) == 64


def test_assignment_digest_preserves_utf8_refusal():
    with pytest.raises(UnicodeEncodeError) as refused:
        footprint.assignment_serialization_sha256({"\ud800": "fp8"})
    assert refused.value.encoding == "utf-8"
    assert refused.value.reason == "surrogates not allowed"
    assert refused.value.__cause__ is None


def test_assignment_digest_preserves_input_attribute_refusal():
    with pytest.raises(AttributeError) as refused:
        footprint.assignment_serialization_sha256(cast(Mapping[str, str], None))
    assert str(refused.value) == "'NoneType' object has no attribute 'items'"
    assert refused.value.__cause__ is None


def test_assignment_digest_preserves_registry_refusal(monkeypatch):
    calls = []

    def refuse(name):
        calls.append(name)
        raise ValueError("registry sentinel")

    monkeypatch.setattr(footprint.fr, "canonical_format_name", refuse)
    with pytest.raises(ValueError, match="^registry sentinel$") as refused:
        footprint.assignment_serialization_sha256({"z": " fp8 ", "a": "bf16"})
    assert calls == ["FP8"]
    assert refused.value.__cause__ is None


def test_assignment_digest_routes_only_final_serialized_bytes(monkeypatch):
    calls = []
    encoded = b'{"a":"BF16","z":"FP8_E4M3"}'

    def record(raw):
        calls.append(raw)
        assert isinstance(raw, bytes)
        return "b" * 64

    monkeypatch.setattr(footprint, "bytes_sha256hex", record)
    assert footprint.assignment_serialization_sha256(
        {"z": " fp8 ", "a": "bf16"},
    ) == "b" * 64
    assert calls == [encoded]
