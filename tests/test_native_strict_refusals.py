"""Retained strict refusals and explicit offline reads, without PB transport."""
from pathlib import Path

import pytest
import torch

from prismaquant import io_engine, layer_streaming, perturbed_x_cache as pxc
from prismaquant import joint_adjoint_checkpoints as checkpoints
from prismaquant.staged_manifest import load_staged_manifest
from prismaquant.staged_tier_policy import active_policy, TierPolicyRefused, staged_tier_policy_test_context
from prismaquant.staged_whole_file import read_staged_whole_file
from prismaquant.tessera_joint_aura import _read_verified_wire_blob
from staged_native_fixtures import bind, native_staged_state, publish_inputs, sha
from test_native_strict_reader_contract import _forbid_source, _shard
from test_native_strict_app_consumers import _checkpoint

pytestmark = pytest.mark.usefixtures('native_staged_state')


def test_native_undeclared_input_never_uses_existing_canonical_payload(tmp_path, monkeypatch):
    source = tmp_path / 'canonical'
    source.write_bytes(b'existing-but-undeclared')
    other = tmp_path / 'declared'
    other.write_bytes(b'only-admitted-input')
    resolver = bind(monkeypatch, publish_inputs(tmp_path, [other]))
    opened = _forbid_source(monkeypatch, source)
    with staged_tier_policy_test_context('ssd'):
        with pytest.raises(TierPolicyRefused):
            read_staged_whole_file(source, sha(b'existing-but-undeclared'), label='undeclared')
    assert opened == [] and resolver._windows == 0
    assert resolver.report()['bytes_from_pool'] == resolver.report()['bytes_from_stage'] == 0


def test_equal_sized_sources_keep_their_own_bytes_and_never_adopt_a_changed_object(tmp_path, monkeypatch):
    payloads = [b'owned-A-0123456789', b'owned-B-0123456789']
    sources = [tmp_path / 'a.wire', tmp_path / 'b.wire']
    for path, raw in zip(sources, payloads):
        path.write_bytes(raw)
    binding = publish_inputs(tmp_path, sources)
    resolver = bind(monkeypatch, binding)
    opened = [_forbid_source(monkeypatch, path) for path in sources]
    for path in sources:
        path.unlink()
    def read(index):
        return _read_verified_wire_blob({'wire': str(sources[index]),
            'record': {'blob_bytes': len(payloads[index]), 'blob_sha256': sha(payloads[index])}})
    with staged_tier_policy_test_context('ssd'):
        for index, raw in enumerate(payloads):
            assert read(index) == (raw, sha(raw))
        before = resolver.report()['bytes_from_stage']
        extent = load_staged_manifest(binding['path'], binding['sha256']).extents[0]
        obj = Path(extent.object_path)
        replacement = obj.with_name('wrong-object')
        replacement.write_bytes(payloads[1])
        replacement.replace(obj)
        with pytest.raises((RuntimeError, TierPolicyRefused), match='changed|digest|checksum'):
            read(0)
        assert resolver.report()['bytes_from_stage'] == before
    assert all(not rows for rows in opened) and resolver._windows == 0
    assert resolver.report()['bytes_from_pool'] == 0


@pytest.fixture(scope='module')
def checkpoint_inputs(tmp_path_factory):
    _, record, _, _, _, files = _checkpoint(tmp_path_factory.mktemp('strict-checkpoint'))
    refs = tuple(checkpoints.reference_from_record(row) for row in record['activation_entries'])
    return refs, tuple(files), tuple(checkpoints.checkpoint_entry_session(record).items())


@pytest.mark.parametrize('fault', ['unmapped', 'corrupt', 'missing'])
def test_exact_group_integrity_failure_exposes_nothing_and_releases_charges(
        tmp_path, monkeypatch, fault, checkpoint_inputs):
    refs, files, session = checkpoint_inputs
    victim = Path(refs[2].path)
    binding = publish_inputs(tmp_path, [p for p in files if fault != 'unmapped' or p != victim])
    resolver = bind(monkeypatch, binding)
    opened = [_forbid_source(monkeypatch, path) for path in files]
    if fault != 'unmapped':
        extent = next(e for e in load_staged_manifest(binding['path'], binding['sha256']).extents
                      if e.source_path == str(victim))
        obj = Path(extent.object_path)
        if fault == 'missing':
            obj.unlink()
        else:
            raw = obj.read_bytes()
            obj.chmod(0o600)
            obj.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    held, exposed = [0], []
    def charge(delta):
        held[0] += delta
    with staged_tier_policy_test_context('ssd'):
        with pytest.raises((TierPolicyRefused, RuntimeError, OSError)):
            with pxc.prefetch_exact_activation_cache_entries(refs, max_tensor_bytes=192,
                    expected_session=dict(session),
                    residency_check=charge) as window:
                exposed.append(window.get(refs[0]))
    assert exposed == [] and held == [0] and resolver._windows == 0
    assert all(not calls for calls in opened)
    assert resolver.report()['bytes_from_pool'] == 0


def test_forked_shard_cannot_use_payload_but_keeps_known_header_metadata(tmp_path, monkeypatch):
    import os
    source, tensors = _shard(tmp_path)
    resolver = bind(monkeypatch, publish_inputs(tmp_path, [source]))
    with staged_tier_policy_test_context('ssd'):
        with layer_streaming._source_safe_open(str(source), framework='pt') as reader:
            assert torch.equal(reader.get_tensor('f32'), tensors['f32'])
            with monkeypatch.context() as child:
                pid = os.getpid()
                child.setattr(os, 'getpid', lambda: pid + 100000)
                assert set(reader.keys()) == set(tensors)
                with pytest.raises(RuntimeError, match='forked child'):
                    reader.get_tensor('bf16')
                with pytest.raises(RuntimeError, match='forked child'):
                    reader.get_slice('f32')
        assert resolver._windows == 0


def test_staged_header_stays_unpublished_until_verification_finishes(tmp_path, monkeypatch):
    import os
    import threading
    source, tensors = _shard(tmp_path)
    raw = source.read_bytes()
    header_end = int.from_bytes(raw[:8], 'little') + 8
    resolver = bind(monkeypatch, publish_inputs(
        tmp_path, [source], ranges={source: [(0, header_end), (header_end, len(raw))]}))
    with staged_tier_policy_test_context('ssd'):
        # Real fork mid-verification (single-threaded): child must not observe unverified keys.
        with layer_streaming._source_safe_open(str(source), framework='pt') as reader:
            verify = reader._verify_staged_span
            child_status = []
            def fork_during_verify(row, bounds, data):
                assert bounds == (0, header_end)
                pid = os.fork()
                if pid == 0:
                    try:
                        reader.keys()
                    except RuntimeError as exc:
                        os._exit(0 if 'forked child' in str(exc) else 2)
                    os._exit(3)
                _, status = os.waitpid(pid, 0)
                child_status.append(status)
                return verify(row, bounds, data)
            monkeypatch.setattr(reader, '_verify_staged_span', fork_during_verify)
            assert set(reader.keys()) == set(tensors)
            assert child_status == [0]
        # Concurrent owner threads wait for parse and verification at both early and late boundaries.
        orig_source_size = resolver.source_size
        for pause in ('prefix', 'verify'):
            entered, release, verified = threading.Event(), threading.Event(), threading.Event()
            waiter_checked_owner, waiter_done = threading.Event(), threading.Event()
            owner_result, waiter_result = {}, {}
            with monkeypatch.context() as mp:
                with layer_streaming._source_safe_open(str(source), framework='pt') as reader:
                    verify = reader._verify_staged_span
                    require_owner = reader._require_owner
                    def gated_size(name, _pause=pause, _entered=entered, _release=release):
                        if _pause == 'prefix':
                            _entered.set()
                            assert _release.wait(timeout=10.0)
                        return orig_source_size(name)
                    def gated_verify(row, bounds, data, _pause=pause, _entered=entered,
                                     _release=release, _verified=verified, _verify=verify):
                        assert bounds == (0, header_end)
                        if _pause == 'verify':
                            _entered.set()
                            assert _release.wait(timeout=10.0)
                        result = _verify(row, bounds, data)
                        _verified.set()
                        return result
                    def observed_owner(op, _entered=entered, _checked=waiter_checked_owner, _req=require_owner):
                        _req(op)
                        if _entered.is_set() and op == 'header':
                            _checked.set()
                    mp.setattr(resolver, 'source_size', gated_size)
                    mp.setattr(reader, '_verify_staged_span', gated_verify)
                    mp.setattr(reader, '_require_owner', observed_owner)
                    t1 = threading.Thread(target=lambda: owner_result.setdefault('keys', set(reader.keys())))
                    t2 = threading.Thread(target=lambda: (
                        waiter_result.update(keys=set(reader.keys()), verified=verified.is_set()),
                        waiter_done.set()))
                    try:
                        t1.start()
                        assert entered.wait(timeout=10.0)
                        t2.start()
                        assert waiter_checked_owner.wait(timeout=10.0)
                        assert not waiter_done.is_set()
                    finally:
                        release.set()
                    t1.join(timeout=10.0)
                    t2.join(timeout=10.0)
                    assert not t1.is_alive() and not t2.is_alive()
                    assert owner_result == {'keys': set(tensors)}
                    assert waiter_result == {'keys': set(tensors), 'verified': True}
    assert resolver._windows == 0


def test_explicit_offline_unstaged_read_preserves_known_bytes(tmp_path):
    payload = b'explicit-offline-known-input'
    source = tmp_path / 'offline'
    source.write_bytes(payload)
    assert active_policy() is None
    value, observed = io_engine.load_file(source, len(payload), binding=None,
        decode=lambda raw, receipt, staged: (bytes(raw), None))
    assert value == payload and observed[0]['sha256'] == sha(payload)


def test_immutable_reader_has_no_configured_wait():
    from prismaquant import residency_shard_reader as reader
    assert not hasattr(reader, 'STAGED_RANGE_WAIT_S')
    assert not hasattr(reader, 'staged_range_wait_s')


def test_sealed_original_file_requires_a_staged_binding(tmp_path, monkeypatch):
    from prismaquant.staged_whole_file import read_staged_sealed_file

    path = tmp_path / 'original.bin'
    payload = b'sealed original'
    path.write_bytes(payload)
    digest = sha(payload)
    receipt = {}
    assert active_policy() is None
    with monkeypatch.context() as child:
        opened = _forbid_source(child, path)
        with pytest.raises(TierPolicyRefused) as caught:
            read_staged_sealed_file(path, digest, len(payload), label='original-material',
                                    delivery_receipt=receipt)
    assert str(caught.value) == f'staged-tier-forbidden: original-material-not-staged: {path}'
    assert opened == []
    assert receipt == {}

    bind(monkeypatch, publish_inputs(tmp_path, [path]))
    path.unlink()
    sealed = read_staged_sealed_file(path, digest, len(payload), label='original-material')
    try:
        sealed.require_sealed()
        assert bytes(sealed) == payload
    finally:
        sealed.close()
