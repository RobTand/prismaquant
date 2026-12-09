"""A negative retirement proof must read every declared binding document."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from prismaquant import stage_a_retirement as retirement
import builtins
import os
import hashlib
import prismaquant.stage_a_retirement as retire
from prismaquant.digests import bytes_sha256hex
from tests.delegation_recording import record_unary_calls


@pytest.mark.parametrize("kind", [
    "malformed-json", "malformed-gzip", "oversized", "inflated-gzip",
    "symlink-file", "symlink-directory",
])
def test_unreadable_binding_cannot_certify_no_live_consumer(tmp_path, monkeypatch, kind):
    space = tmp_path / "retired"
    space.mkdir()
    root = tmp_path / "bindings"
    root.mkdir()
    live = {"checkpoint": {"path": str(space / "checkpoints" / "boundary-2")}}
    document = root / "consumer.json"
    if kind == "malformed-json":
        document.write_text('{"checkpoint":')
    elif kind == "malformed-gzip":
        document = root / "consumer.json.gz"
        document.write_bytes(b"not a gzip document")
    elif kind == "oversized":
        document.write_text(json.dumps(live))
        monkeypatch.setattr(retirement, "BINDING_MAX_BYTES", 8)
    elif kind == "inflated-gzip":
        document = root / "consumer.json.gz"
        document.write_bytes(gzip.compress(json.dumps({"padding": "x" * 1000}).encode()))
        assert document.stat().st_size <= 64
        monkeypatch.setattr(retirement, "BINDING_MAX_BYTES", 64)
    else:
        target = tmp_path / "actual-consumers"
        target.mkdir()
        (target / "consumer.json").write_text(json.dumps(live))
        if kind == "symlink-file":
            document.symlink_to(target / "consumer.json")
        else:
            document = root / "consumer-directory"
            document.symlink_to(target, target_is_directory=True)

    with pytest.raises(retirement.RetirementRefused, match="binding") as refused:
        retirement.check_bindings([root], space=space, digests={})
    assert str(document) in str(refused.value)
    assert document.exists(), "the proof must not mutate the binding"
    assert not retirement.retirement_record_path(space).exists()


def test_unreadable_directory_cannot_certify_an_empty_binding_root(tmp_path, monkeypatch):
    root = tmp_path / "bindings"
    root.mkdir()

    def denied_walk(path, *, onerror=None):
        if onerror is not None:
            onerror(PermissionError(13, "Permission denied", str(path)))
        return iter(())

    monkeypatch.setattr(retirement.os, "walk", denied_walk)
    with pytest.raises(retirement.RetirementRefused, match="binding") as refused:
        retirement.check_bindings([root], space=tmp_path / "retired", digests={})
    assert str(root) in str(refused.value)


def test_complete_unrelated_scan_and_retired_subtree_exclusion_remain_valid(tmp_path):
    root = tmp_path / "bindings"
    root.mkdir()
    space = root / "retired"
    space.mkdir()
    (space / "old.json").write_text("old run's unfinished document")
    (root / "unrelated.json").write_text(json.dumps({"path": "/another/run/checkpoint"}))
    assert retirement.check_bindings([root], space=space, digests={}) == 1


# Moved from test_stage_a_retirement_duplicate_binding (PQ #6031).
# Ambiguous JSON cannot establish a negative live-binding proof.
@pytest.mark.parametrize("duplicate", ["path", "binding"])
def test_duplicate_member_cannot_hide_a_retirement_binding(tmp_path, duplicate):
    root = tmp_path / "bindings"
    root.mkdir()
    space = tmp_path / "retired"
    space.mkdir()
    live = json.dumps(str(space / "checkpoints" / "boundary-2"))
    if duplicate == "path":
        raw = '{"path": ' + live + ', "path": "/another/run"}'
    else:
        raw = ('{"binding": {"path": ' + live
               + '}, "binding": {"path": "/another/run"}}')
    document = root / "consumer.json"
    document.write_text(raw)

    with pytest.raises(retirement.RetirementRefused, match="binding.*duplicate") as refused:
        retirement.check_bindings([root], space=space, digests={})
    assert str(document) in str(refused.value)
    assert document.read_text() == raw
    assert not retirement.retirement_record_path(space).exists()


# Moved from test_stage_a_retirement_json_constants (PQ #6031).
# Non-standard JSON constants cannot establish a negative binding proof.
@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_binding_scan_refuses_nonstandard_json_constants(tmp_path, constant):
    root = tmp_path / "bindings"
    root.mkdir()
    space = tmp_path / "retired"
    space.mkdir()
    document = root / "consumer.json"
    raw = '{"binding": ' + constant + '}'
    document.write_text(raw)

    with pytest.raises(
        retirement.RetirementRefused, match="binding.*non-standard JSON"
    ) as refused:
        retirement.check_bindings([root], space=space, digests={})
    assert str(document) in str(refused.value)
    assert document.read_text() == raw
    assert not retirement.retirement_record_path(space).exists()


# Moved from test_stage_a_retirement_path_aliases (PQ #6031).
# A live absolute path alias still binds the Stage A namespace (Refs #1088).
@pytest.mark.parametrize("alias_kind", ["dot-root", "dot-child", "link-root", "link-child"])
def test_absolute_binding_alias_cannot_certify_no_live_consumer(tmp_path, alias_kind):
    space = tmp_path / "retired"
    space.mkdir()
    checkpoint = space / "checkpoints" / "boundary-2" / "checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{}')
    if alias_kind.startswith("dot"):
        transit = tmp_path / "transit"
        transit.mkdir()
        alias = transit / ".." / space.name
    else:
        alias = tmp_path / "linked-run"
        alias.symlink_to(space, target_is_directory=True)
    if alias_kind.endswith("child"):
        alias = alias / "checkpoints" / "boundary-2" / "checkpoint.json"
    binding = tmp_path / "consumer.json"
    payload = json.dumps({"checkpoint": {"path": str(alias)}})
    binding.write_text(payload)

    with pytest.raises(retirement.RetirementRefused, match="a live binding holds the run") as refused:
        retirement.check_bindings([binding], space=space, digests={})
    assert str(binding) in str(refused.value) and str(alias) in str(refused.value)
    assert checkpoint.read_text() == '{}'
    assert binding.read_text() == payload
    assert not retirement.retirement_record_path(space).exists()


def test_canonical_sibling_and_nonpath_string_are_unrelated(tmp_path):
    space = tmp_path / "retired"
    space.mkdir()
    outside = tmp_path / "retired-other"
    outside.mkdir()
    binding = tmp_path / "consumer.json"
    binding.write_text(json.dumps({"path": str(outside / "checkpoint.json"),
                                   "qname": "model.layers.0.attn.q_proj"}))
    assert retirement.check_bindings([binding], space=space, digests={}) == 1


def test_lexically_inside_binding_still_refuses_if_symlink_points_outside(tmp_path):
    space = tmp_path / "retired"
    space.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (space / "linked-out").symlink_to(outside, target_is_directory=True)
    binding = tmp_path / "consumer.json"
    binding.write_text(json.dumps({"path": str(space / "linked-out" / "checkpoint.json")}))
    with pytest.raises(retirement.RetirementRefused, match="a live binding holds the run"):
        retirement.check_bindings([binding], space=space, digests={})


# Moved from test_stage_a_retirement_regular_binding (PQ #6031).
# A binding proof must not open a special file and wait for an unbounded writer.
def test_binding_scan_refuses_named_pipe_before_open(tmp_path, monkeypatch):
    root = tmp_path / "bindings"
    root.mkdir()
    pipe = root / "consumer.json"
    os.mkfifo(pipe)
    original_open = builtins.open

    def forbid_pipe(path, *args, **kwargs):
        if Path(path) == pipe:
            raise AssertionError("binding scanner opened a named pipe")
        return original_open(path, *args, **kwargs)

    # Trap the opening instead of blocking an admitted test on a pipe writer.
    monkeypatch.setattr(retirement, "open", forbid_pipe, raising=False)
    with pytest.raises(retirement.RetirementRefused, match="binding") as refused:
        retirement.check_bindings([root], space=tmp_path / "retired", digests={})
    assert str(pipe) in str(refused.value)
    assert pipe.exists()


# Moved from test_stage_retirement_routing_1737 (PQ #6031).
# The successor check delegates to the SHA-256 owner on both paths (#1737).
def test_successor_pinned_check_routes_to_owner(monkeypatch, tmp_path):
    calls = record_unary_calls(monkeypatch, retire, "bytes_sha256hex")
    successor = {"generation": "7", "run_identity_sha256": "a" * 64}
    record = {"boundary_storage": {"session": successor}}
    target = tmp_path / "successor.json"
    raw = (json.dumps(record, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    target.write_bytes(raw)
    space = tmp_path / "space"
    space.mkdir()
    session = {"generation": "6", "run_identity_sha256": "b" * 64}
    out = retire._successor(target, digest, space=space, session=session)
    assert out["sha256"] == digest
    with pytest.raises(retire.RetirementRefused, match="pinned digest"):
        retire._successor(target, "0" * 64, space=space, session=session)
    assert len(calls) == 2


def test_stage_retirement_values_match_verbatim_spelling():
    raw = b"\x00\x01stage-retirement"
    assert bytes_sha256hex(raw) == hashlib.sha256(raw).hexdigest()
