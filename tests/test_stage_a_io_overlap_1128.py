"""Existing IO futures publish copied groups independently of the writer."""
import threading
import pytest
import torch
from produced_native_fixtures import owner
from prismaquant import io_engine
from prismaquant.produced_output_spool import ProducedExportRefused

GROUP_SIZE = 4
TOP = 4


def _spool_owner(tmp_path, monkeypatch):
    entry_bytes = (1 << 14) + 65536
    storage, pub = owner(tmp_path, n_batches=2 * GROUP_SIZE, n_probes=2,
        group_size=GROUP_SIZE, tensor_bytes=1 << 14,
        payload_max=GROUP_SIZE * entry_bytes * (TOP * 2 + 8),
        spool_bytes=8 * GROUP_SIZE * entry_bytes)
    monkeypatch.setattr(pub, 'finalize', lambda *a, **k: None)
    return storage, pub


def _tail(batch):
    return torch.linspace(-1.0, 1.0, 16).reshape(2, 8) + batch


def _cotangent_groups(storage, groups):
    return [storage.write(_tail(b), batch_index=b, boundary_index=TOP, probe_index=0)
            for b in range(groups * GROUP_SIZE)]


def test_the_writer_submits_existing_io_and_progress_follows_durable_bytes(tmp_path, monkeypatch):
    storage, pub = _spool_owner(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    writer = threading.get_ident()
    copies, progress = [], []
    class Progress:
        def entry(self, **kwargs):
            progress.append(kwargs)
    storage.watch_progress(Progress())
    original = io_engine.publish_copy
    def copy(*args, **kwargs):
        copies.append(threading.get_ident())
        entered.set()
        assert release.wait(30)
        return original(*args, **kwargs)
    monkeypatch.setattr(io_engine, 'publish_copy', copy)
    refs = _cotangent_groups(storage, 2)
    try:
        assert entered.wait(30)
        assert not progress and not pub._groups
        assert all(thread != writer for thread in copies)
    finally:
        release.set(); storage._local_output_spool.join_copies()
    with storage:
        storage.settle_local_output()
    assert len(copies) == len(refs) == 2 * GROUP_SIZE
    assert sorted(progress, key=lambda row: row['partition']) == [
        {'layer': TOP, 'partition': b, 'kind': 'cotangent'}
        for b in range(2 * GROUP_SIZE)]


def test_an_asynchronous_copy_failure_surfaces_at_the_next_owner_call_once(tmp_path, monkeypatch):
    storage, _ = _spool_owner(tmp_path, monkeypatch)
    def copy(*args, **kwargs):
        raise OSError('fixture: exact copy failure')
    monkeypatch.setattr(io_engine, 'publish_copy', copy)
    _cotangent_groups(storage, 1)
    storage._local_output_spool.join_copies()
    with pytest.raises(ProducedExportRefused, match='exact copy failure'):
        storage.write(_tail(GROUP_SIZE), batch_index=GROUP_SIZE,
            boundary_index=TOP, probe_index=0)
    with pytest.raises(ProducedExportRefused, match='exact copy failure'):
        storage.settle_local_output()
    records = storage.produced_output_report()['local_spool']['refusals']
    assert len(records) == 1 and 'exact copy failure' in records[0]['publication_error']
