"""Byte and refusal goldens for the shrink-only capture-chain repair."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import capture_layer_chain as chain
from prismaquant import digests
from prismaquant import calibration_capture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dispatch_capture_chain as dispatch  # noqa: E402

_PRETTY_CASES = [
    ({}, b"{}\n"),
    ({"z": 1, "a": [True, None]},
     b'{\n  "a": [\n    true,\n    null\n  ],\n  "z": 1\n}\n'),
    ({"\u00e9": "\u96ea\x00\n"}, b'{\n  "\\u00e9": "\\u96ea\\u0000\\n"\n}\n'),
    ({"values": [float("nan"), float("inf"), -float("inf"), -0.0]},
     b'{\n  "values": [\n    NaN,\n    Infinity,\n    -Infinity,\n    -0.0\n  ]\n}\n'),
    ({"surrogate": "\ud800"}, b'{\n  "surrogate": "\\ud800"\n}\n'),
]


@pytest.mark.parametrize("value,expected", _PRETTY_CASES)
def test_existing_dispatch_writers_emit_literal_bytes(tmp_path, value, expected):
    for index, writer in enumerate((dispatch._write_capture_json,)):
        path = tmp_path / str(index) / "record.json"
        writer(path, value)
        assert path.read_bytes() == expected


def test_named_pretty_profile_encodes_literal_legacy_bytes():
    profile = digests.DIRECT_ASCII_INDENT2_LAX
    for value, expected in _PRETTY_CASES:
        assert profile.text(value) + "\n" == expected.decode("ascii")
        assert profile.encoded(value) + b"\n" == expected
        assert profile.sha256(value) == hashlib.sha256(expected[:-1]).hexdigest()
        assert profile.sha256_streamed(value) == profile.sha256(value)


@pytest.mark.parametrize("value", [{"bad": object()}, {"bad": {1, 2}}])
def test_json_writer_native_refusal_after_parent_creation(tmp_path, value):
    path = tmp_path / "parent" / "record.json"
    with pytest.raises(TypeError) as refused:
        dispatch._write_capture_json(path, value)
    assert refused.value.__cause__ is None
    assert path.parent.is_dir()
    assert not path.exists()


def test_capture_execution_receipt_emits_literal_bytes(tmp_path):
    writer = SimpleNamespace(load_execution={"rows": ["\u00e9", float("nan")]},
                             seal_load_execution={"sha": "x"})
    calibration_capture._write_capture_load_execution(
        SimpleNamespace(cache_dir=tmp_path), writer, guard=None, resources={"z": 1})
    assert (tmp_path / "capture-load-execution.json").read_bytes() == (
        b'{\n  "memory_guard": null,\n  "replay": {\n    "rows": [\n'
        b'      "\\u00e9",\n      NaN\n    ]\n  },\n'
        b'  "resources": {\n    "z": 1\n  },\n'
        b'  "schema": "prismaquant.capture_load_run.v1",\n'
        b'  "seal": {\n    "sha": "x"\n  }\n}\n')


@pytest.mark.parametrize("writer", [None, SimpleNamespace(load_execution=None)])
def test_capture_execution_absence_has_no_io(tmp_path, writer):
    calibration_capture._write_capture_load_execution(
        SimpleNamespace(cache_dir=tmp_path), writer, guard=None, resources={})
    assert not list(tmp_path.iterdir())


def test_capture_seal_and_reader_preserve_literal_body_and_digest(tmp_path):
    body = {"z": [True, None, -0.0], "schema": "golden", "\u00e9": "\u96ea"}
    encoded = b'{"schema":"golden","z":[true,null,-0.0],"\xc3\xa9":"\xe9\x9b\xaa"}'
    expected = {"schema": "golden", "z": [True, None, -0.0], "\u00e9": "\u96ea",
                "seal": hashlib.sha256(encoded).hexdigest()}
    document = chain._seal(body, where="golden body", field="seal")
    assert document == expected
    path = tmp_path / "sealed.json"
    path.write_bytes(json.dumps(document).encode("utf-8"))
    assert chain._read_sealed(path, schema="golden", field="seal", what="golden body") == expected


@pytest.mark.parametrize("raw,message,cause", [
    (b"{", "no readable golden body at", json.JSONDecodeError),
    (b"\xff", "no readable golden body at", UnicodeDecodeError),
    (b"[]", "is not a golden document", None),
    (b'{"schema":"golden","seal":"wrong"}', "does not seal its own content", None),
])
def test_capture_sealed_reader_preserves_refusals(tmp_path, raw, message, cause):
    path = tmp_path / "sealed.json"
    path.write_bytes(raw)
    with pytest.raises(chain.CaptureChainRefused, match=message) as refused:
        chain._read_sealed(path, schema="golden", field="seal", what="golden body")
    if cause is None:
        assert refused.value.__cause__ is None
    else:
        assert isinstance(refused.value.__cause__, cause)


def test_capture_seal_hashes_an_existing_selected_field():
    body = {"schema": "golden", "seal": "previous"}
    encoded = b'{"schema":"golden","seal":"previous"}'
    assert chain._seal(body, where="golden body", field="seal") == {
        "schema": "golden", "seal": hashlib.sha256(encoded).hexdigest()}


def test_legacy_capture_aliases_retain_function_identity():
    for old, primary in [
        ("fragment_path", "capture_fragment_path"),
        ("generation_directory", "capture_generation_directory"),
        ("owner_status_path", "capture_owner_status_path"),
        ("_seal", "_seal_capture_document"),
        ("_read_sealed", "_read_capture_document"),
        ("prepare", "prepare_capture_chain"),
    ]:
        assert getattr(chain, old) is getattr(chain, primary)
    for old, primary in [
        ("load_round", "load_capture_round"),
        ("require_ready", "require_capture_ready"),
    ]:
        assert getattr(dispatch, old) is getattr(dispatch, primary)


def test_capture_layout_public_contracts(tmp_path):
    prep = {"boundary_storage": {"directory": str(tmp_path / "windows")},
            "session": {"generation": "generation-\u00e9"}}
    assert chain.fragment_path(tmp_path, 1, 12) == tmp_path / "chain/capture-001-012.fragment.json"
    assert chain.generation_directory(prep) == tmp_path / "windows/generation-\u00e9"
    assert chain.owner_status_path(prep, 1, 12) == (
        tmp_path / "windows/generation-\u00e9/owners/capture-001-012.json")


def test_capture_chain_seal_refuses_a_census_for_another_model(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "model": "source-model",
        "campaign_argv": ["--streaming"],
        "cwd": str(tmp_path),
        "python": "python3",
        "env": {},
    }))
    (tmp_path / "census.json").write_text(json.dumps({"model": "other-model"}))
    with pytest.raises(dispatch.ChainDispatchRefused) as refused:
        dispatch.seal(spec, tmp_path, ranges="0:1", boundary_storage={},
                      timeout_s=60, bookend_timeout_s=60)
    assert str(refused.value) == "capture census and spec name different models"
    assert not dispatch.round_directory(tmp_path).exists()


def _seal_native_attempt(tmp_path, name="prep", *, status="succeeded", payload_exit=0, query_error=None):
    round_dir = tmp_path / "round"
    row = {"argv": ["python3", "-c", "pass"], "demand": {"gpu": 0}}
    dispatch._write_capture_json(round_dir / dispatch.ROUND_NAME, {"rows": [{"name": name, "row": row}]})
    state_dir = (round_dir / "native" / name / "attempt-1").resolve()
    dispatch._write_capture_json(state_dir / "manifest.json", {"rows": [row]})
    saved = {
        "schema": dispatch.NATIVE_SUBMISSION_SCHEMA,
        "name": name,
        "attempt": "attempt-1",
        "state_dir": str(state_dir),
        "row": row,
    }
    dispatch._write_capture_json(dispatch.submission_path(round_dir, name), saved)
    result = {"status": status, "payload_exit": payload_exit, "query_error": query_error}
    return round_dir, state_dir, saved, result


def test_native_ending_accepts_verified_succeeded_row(tmp_path, monkeypatch):
    from prismaquant import campaign_rows
    round_dir, _state_dir, _saved, result = _seal_native_attempt(tmp_path)
    monkeypatch.setattr(campaign_rows, "collect_rows", lambda expected, wait=False: [result])
    assert dispatch.native_ending(round_dir, "prep") == result


def test_unsuccessful_rows_refuse_downstream_reuse(tmp_path, monkeypatch):
    from prismaquant import campaign_rows
    round_dir, _state_dir, _saved, result = _seal_native_attempt(tmp_path, status="failed", payload_exit=1)
    monkeypatch.setattr(campaign_rows, "collect_rows", lambda expected, wait=False: [result])
    with pytest.raises(dispatch.ChainDispatchRefused, match="downstream reuse refused"):
        dispatch.native_ending(round_dir, "prep")


def test_old_submission_schema_does_not_pass_ending(tmp_path):
    round_dir, _state_dir, saved, _result = _seal_native_attempt(tmp_path)
    saved["schema"] = "prismaquant.old.pb.v1"
    dispatch._write_capture_json(dispatch.submission_path(round_dir, "prep"), saved)
    with pytest.raises(dispatch.ChainDispatchRefused, match="cannot resume as Flux"):
        dispatch.native_ending(round_dir, "prep")


def test_changed_sealed_row_cannot_reuse_earlier_success(tmp_path):
    round_dir, _state_dir, saved, _result = _seal_native_attempt(tmp_path)
    saved["row"] = {"argv": ["python3", "-c", "different"], "demand": {"gpu": 0}}
    dispatch._write_capture_json(dispatch.submission_path(round_dir, "prep"), saved)
    with pytest.raises(dispatch.ChainDispatchRefused, match="submission differs from sealed scientific row"):
        dispatch.native_ending(round_dir, "prep")


def test_native_ending_refuses_foreign_attempt_state_dir(tmp_path):
    round_dir, _state_dir, saved, _result = _seal_native_attempt(tmp_path)
    saved["state_dir"] = str((tmp_path / "foreign").resolve())
    dispatch._write_capture_json(dispatch.submission_path(round_dir, "prep"), saved)
    with pytest.raises(dispatch.ChainDispatchRefused, match="native attempt path differs"):
        dispatch.native_ending(round_dir, "prep")
