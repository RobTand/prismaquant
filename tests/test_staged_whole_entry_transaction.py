"""Whole-entry payload fences and exact native descriptor release."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path

import pytest

from staged_native_fixtures import bind, native_staged_state, publish_inputs
from prismaquant.residency_map import StagedReadRefused
from prismaquant.staged_tier_policy import staged_tier_policy_test_context
from descriptor_observers import deny_pool_opens
import torch


pytestmark = pytest.mark.usefixtures('native_staged_state')


@pytest.mark.parametrize("manifest", [False, True])
@pytest.mark.parametrize("fault", [
    None, "size-divergent", "changed-before-read", "truncated", "grew-during-read",
    "changed-under-pin", "unreadable", "open-refused",
])
def test_checkpoint_owned_payload_transaction(tmp_path, monkeypatch, manifest, fault):
    from prismaquant import joint_adjoint_checkpoints as checkpoints, staged_lease

    blob = b"owned-checkpoint-payload\x00\xff"
    path = tmp_path / "pool" / "payload.bin"
    path.parent.mkdir()
    path.write_bytes(blob)
    resolver = bind(monkeypatch, publish_inputs(tmp_path, [path]))
    staged = Path(resolver.staged_read(path)['stage_path'])
    staged.chmod(0o600)
    path.unlink()
    events, held = [], []
    label = "checkpoint-manifest" if manifest else "shared-state"
    entry = {"name": checkpoints.CHECKPOINT_MANIFEST_NAME if manifest else "state",
             "file_bytes": len(blob) + (fault == "size-divergent"),
             "sha256": hashlib.sha256(blob).hexdigest()}
    real_open = staged_lease.LeaseWindow.open
    real_exit = staged_lease.LeaseWindow.__exit__
    real_preadv = os.preadv
    real_serving, real_account = resolver.record_serving_tier, resolver.record_stage_read

    def opened(window, key):
        if fault == "open-refused":
            events.append("open-refused")
            raise staged_lease.LeaseRefused("unpublished", kind="availability")
        fd, serving = real_open(window, key)
        held.append(fd)
        events.append("open")
        with pytest.raises(RuntimeError, match='live reader windows'):
            resolver.close()
        if fault == "changed-before-read":
            os.truncate(staged, len(blob) - 1)
        return fd, serving

    def serving(*args, **kwargs):
        events.append("serving")
        assert kwargs["pin_id"] and kwargs["range_ref"]
        return real_serving(*args, **kwargs)

    def preadv(fd, buffers, offset, *args, **kwargs):
        if fd not in held:
            return real_preadv(fd, buffers, offset, *args, **kwargs)
        events.append("fill")
        if fault == "truncated":
            return 0
        if fault == "unreadable":
            raise OSError(errno.EIO, "injected payload I/O failure")
        moved = real_preadv(fd, buffers, offset, *args, **kwargs)
        if fault == "grew-during-read":
            with staged.open('ab') as stream:
                stream.write(b'x')
        if fault == "changed-under-pin":
            before = staged.stat()
            os.utime(staged, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        return moved

    def exited(window, *args):
        events.append("exit")
        try:
            return real_exit(window, *args)
        finally:
            for fd in held:
                with pytest.raises(OSError):
                    os.fstat(fd)
            assert resolver._windows == 0
            events.append("closed-and-released")

    def accounted(*args, **kwargs):
        assert events[-1] == "closed-and-released"
        events.append("account")
        return real_account(*args, **kwargs)

    monkeypatch.setattr(staged_lease.LeaseWindow, "open", opened)
    monkeypatch.setattr(staged_lease.LeaseWindow, "__exit__", exited)
    monkeypatch.setattr(resolver, "record_serving_tier", serving)
    monkeypatch.setattr(resolver, "record_stage_read", accounted)
    monkeypatch.setattr(os, "preadv", preadv)
    with staged_tier_policy_test_context('ssd'):
        _check_transaction(checkpoints, staged_lease, resolver, path, entry, blob,
                           events, fault, label)
    assert resolver.report()["bytes_from_pool"] == 0
    assert resolver._windows == 0


def _check_transaction(checkpoints, staged_lease, resolver, path, entry, blob,
                       events, fault, label):
    if fault is None:
        raw = checkpoints._read_shared_state_payload(path, entry)
        assert type(raw) is bytearray
        assert raw == blob
        assert events == ["open", "serving", "fill", "exit",
                          "closed-and-released", "account"]
        assert resolver.report()["bytes_from_stage"] == len(blob)
    else:
        changed = fault in {'changed-before-read', 'changed-under-pin', 'grew-during-read'}
        reason = ('object changed during reader lifetime' if changed else
                  'unpublished' if fault == 'open-refused' else f'{label}-{fault}')
        with pytest.raises(StagedReadRefused if changed else staged_lease.LeaseRefused) as failure:
            checkpoints._read_shared_state_payload(path, entry)
        assert str(failure.value).startswith(reason)
        if not changed:
            assert failure.value.kind == ("availability" if fault in {
                "unreadable", "open-refused"} else "integrity")
        assert events[-2:] == ["exit", "closed-and-released"]
        assert "account" not in events
        assert resolver.report()["bytes_from_stage"] == 0


# Moved from test_staged_group_owner (PQ #6031).
# Both real group consumers update the same lease-owner accounting.
def test_engine_and_activation_group_reads_share_exact_process_counters(tmp_path, monkeypatch):
    from prismaquant import io_engine, staged_lease
    from prismaquant.perturbed_x_cache import (
        write_exact_activation_cache_entry, prefetch_exact_activation_cache_entries)

    monkeypatch.setenv("PRISMAQUANT_LAYER_READ_THREADS", "1")
    directory = tmp_path / 'entries'
    directory.mkdir()
    tensors = [torch.arange(32, dtype=torch.float32).reshape(8, 4) + 100 * i
               for i in range(4)]
    refs = [write_exact_activation_cache_entry(directory, f'entry-{i}', tensor,
        identity={'session': 'strict-tier-session', 'slot': f'entry-{i}',
                  'kind': 'boundary', 'coordinates': {'batch': 0, 'boundary': 0, 'probe': None}},
        max_tensor_bytes=128, max_file_bytes=128 + 65536)
        for i, tensor in enumerate(tensors)]
    wire = {ref.path: Path(ref.path).read_bytes() for ref in refs}
    resolver = bind(monkeypatch, publish_inputs(tmp_path, wire))
    # Exact references retain canonical metadata fences but never read its bytes.
    deny_pool_opens(monkeypatch, wire)
    before = staged_lease.exact_lease_counters()
    live = []
    descriptors = []
    real_open = staged_lease.LeaseWindow.open

    def observed(window, key):
        fd, serving = real_open(window, key)
        descriptors.append(fd)
        assert resolver._windows == 1
        return fd, serving

    monkeypatch.setattr(staged_lease.LeaseWindow, 'open', observed)
    with staged_tier_policy_test_context('ssd'):
        try:
            assignments = io_engine.pin_group([(ref.path, ref.sha256) for ref in refs], live)
            assert len(live) == 1 and len(assignments) == len(refs)
            for ref in refs:
                raw, receipt, _signature = io_engine.read_file(
                    Path(ref.path), ref.file_bytes,
                    staged=assignments[ref.path][2], lease=assignments[ref.path])
                assert hashlib.sha256(raw).hexdigest() == ref.sha256 == receipt["sha256"]
                assert raw == wire[ref.path]
                with pytest.raises(OSError):
                    os.fstat(descriptors[-1])
            # Each descriptor closes before the borrowed group releases its pin.
            assert resolver._windows == 1 and not live[0]._fds
            with pytest.raises(RuntimeError, match='live reader windows'):
                resolver.close()
        finally:
            io_engine.unpin(live)
    assert resolver._windows == 0
    engine = staged_lease.exact_lease_counters()
    assert {key: engine[key] - before[key] for key in engine} == {
        "windows_batched": 1, "entries_batched": 4, "entries_single": 0,
        "batch_fallbacks": 0}
    with staged_tier_policy_test_context('ssd'):
        with prefetch_exact_activation_cache_entries(refs, max_tensor_bytes=4 * 128,
                expected_session='strict-tier-session', release_file_pages=False) as window:
            actual = {ref: window._tensors[ref].clone() for ref in refs}
    for ref, expected in zip(refs, tensors):
        assert torch.equal(actual[ref], expected)
    activation = staged_lease.exact_lease_counters()
    assert {key: activation[key] - engine[key] for key in activation} == {
        "windows_batched": 1, "entries_batched": 4, "entries_single": 0,
        "batch_fallbacks": 0}
    assert len(descriptors) == 8
    assert resolver.report()["bytes_from_pool"] == 0
    assert resolver._windows == 0
