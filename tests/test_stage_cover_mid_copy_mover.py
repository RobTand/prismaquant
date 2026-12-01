"""Immutable readiness replaces PB mover rediscovery and sidecar polling.

Complete-before-consume inputs serve their known header/body bytes. Missing or
changed inputs refuse. Real warm/afterok exclusion is proved separately in the
native dependency proof, not simulated by a mutable mover here.
"""
import os
from pathlib import Path
from types import MappingProxyType

import pytest

from prismaquant.residency_map import RANGE_HIT, RANGE_UNDECLARED, StagedReadRefused
from prismaquant.residency_shard_reader import await_staged_spans
from prismaquant.staged_lease import acquire_entry_window
from prismaquant.staged_manifest import ManifestRefused, load_staged_manifest, publish_staged_json
from prismaquant.staged_tier_policy import staged_tier_policy_test_context
from staged_native_fixtures import bind, fixture, native_staged_state, publish_inputs

HEADER = b'known-header\x00\xff' * 64
BODY = b'known-body\x01\xfe' * 64


@pytest.fixture(autouse=True)
def _policy(native_staged_state):
    with staged_tier_policy_test_context('ssd'):
        yield


def _write_sources(root):
    paths = (root / 'header.bin', root / 'body.bin')
    for path, raw in zip(paths, (HEADER, BODY)):
        path.write_bytes(raw)
    return paths


@pytest.fixture(scope='module')
def _published_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('published-extents')
    return root, MappingProxyType(publish_inputs(root, _write_sources(root)))


def _inputs(root, binding=None, *, monkeypatch):
    paths = _write_sources(root)
    try:
        return bind(monkeypatch, binding or publish_inputs(root, paths)), paths
    finally:
        for path in paths:
            path.unlink()


def _read(resolver, source, size):
    entry = resolver.staged_range(source, 0, size)
    assert entry is not None
    window, key = acquire_entry_window(resolver, source, entry)
    with window:
        fd, _serving = window.open(key)
        return os.read(fd, size)


def test_published_inputs_serve_both_known_extents(_published_inputs, monkeypatch):
    resolver, paths = _inputs(*_published_inputs, monkeypatch=monkeypatch)
    assert _read(resolver, paths[0], len(HEADER)) == HEADER
    assert _read(resolver, paths[1], len(BODY)) == BODY
    assert resolver.report()['bytes_from_pool'] == 0 and resolver._windows == 0


@pytest.mark.parametrize('fault', ['missing', 'changed'])
def test_a_ready_declaration_cannot_make_bad_object_bytes_readable(tmp_path, monkeypatch, fault):
    resolver, paths = _inputs(tmp_path, monkeypatch=monkeypatch)
    assert _read(resolver, paths[0], len(HEADER)) == HEADER
    assert _read(resolver, paths[1], len(BODY)) == BODY
    body = Path(next(e.object_path for e in resolver.manifest.extents if e.source_path == str(paths[1])))
    if fault == 'missing':
        body.unlink()
    else:
        body.chmod(0o600)
        body.write_bytes(b'!' * len(BODY))
    refusal = FileNotFoundError if fault == 'missing' else StagedReadRefused
    with pytest.raises(refusal):
        _read(resolver, paths[1], len(BODY))
    assert resolver.report()['bytes_from_pool'] == 0 and resolver._windows == 0


def test_native_readiness_checks_exact_declared_spans(_published_inputs, monkeypatch):
    resolver, paths = _inputs(*_published_inputs, monkeypatch=monkeypatch)
    spans = [(path, 0, size, size) for path, size in zip(paths, [len(HEADER), len(BODY)])]
    assert await_staged_spans(resolver, spans) == RANGE_HIT
    assert await_staged_spans(resolver, [*spans, (paths[0].with_name('undeclared'), 0, 1, 1)]) == RANGE_UNDECLARED
    assert _read(resolver, paths[1], len(BODY)) == BODY
    assert resolver.report()['bytes_from_pool'] == 0 and resolver._windows == 0


def test_staged_manifest_rejects_an_empty_phase_identity(tmp_path):
    _, data, binding, _ = fixture(tmp_path)
    original = load_staged_manifest(binding['path'], binding['sha256'])
    assert original.phase_id == 'unit2-fixture'

    target = tmp_path / 'empty-phase.json'
    digest = publish_staged_json(target, {**data, 'phase_id': ''})
    with pytest.raises(ManifestRefused) as refusal:
        load_staged_manifest(target, digest)
    assert str(refusal.value) == 'phase identity required'
