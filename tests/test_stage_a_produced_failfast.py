"""Conclusive copy failure, cancellation and publication remain distinct facts."""
from pathlib import Path
import threading
import pytest
import torch
from prismaquant import io_engine
from prismaquant.produced_output_spool import ProducedExportRefused, ProducedOutputWaitCancelled
from produced_native_fixtures import owner


@pytest.mark.parametrize('cancel', [False, True])
def test_a_copy_failure_or_cancelled_wait_never_authorizes_release(tmp_path, monkeypatch, cancel):
    storage, pub = owner(tmp_path)
    copying, release = threading.Event(), threading.Event()
    def copy(*args, **kwargs):
        copying.set()
        assert release.wait(30)
        raise OSError('independent IO failure')
    monkeypatch.setattr(io_engine, 'publish_copy', copy)
    refs = [storage.write(torch.arange(8, dtype=torch.float32) + i,
        batch_index=i, boundary_index=0) for i in range(2)]
    assert copying.wait(30)
    spool = storage._local_output_spool
    group = next(iter(storage._produced_groups.values()))
    try:
        if cancel:
            spool.cancel_waits()
            with pytest.raises(ProducedOutputWaitCancelled):
                spool.await_group(group['batch_id'])
    finally:
        release.set()
        spool.join_copies()
    if not cancel:
        with pytest.raises(ProducedExportRefused, match='independent IO failure'):
            spool.await_group(group['batch_id'])
    assert not pub._groups and not any(Path(ref.path).exists() for ref in refs)
    assert all(Path(row[0].path).is_file() for g in spool._groups.values() for row in g['references'])
    assert len(spool.refusals) == 1 and 'independent IO failure' in spool.refusals[0]['publication_error']
    assert spool.report()['retained_ceiling_bytes'] > 0


def test_writer_reports_reservation_wait_until_prior_group_is_durable(tmp_path, monkeypatch):
    from prismaquant.io_spans import ExposedWaitLedger

    now = 10.0
    ledger = ExposedWaitLedger(clock=lambda: now)
    storage, pub = owner(tmp_path, n_batches=1, group_size=1, tensor_bytes=32,
                         spool_bytes=65568, write_only=True, observe_wait=ledger.measure)
    monkeypatch.setattr(pub, "finalize", lambda *a, **kw: None)
    copying, waiting = threading.Event(), threading.Event()
    copy = io_engine.publish_copy
    spool = storage._local_output_spool
    wait = spool._cond.wait

    def publish_copy(*args, **kwargs):
        if not copying.is_set():
            copying.set()
            assert waiting.wait(30)
        return copy(*args, **kwargs)

    def await_room(timeout=30):
        nonlocal now
        if not waiting.is_set():
            now += 3
            waiting.set()
        return wait(timeout)

    monkeypatch.setattr(io_engine, "publish_copy", publish_copy)
    monkeypatch.setattr(spool._cond, "wait", await_room)
    try:
        with storage:
            tensor = torch.arange(8, dtype=torch.float32)
            first = storage.write(tensor, batch_index=0, boundary_index=0, read_back=False)
            assert copying.wait(30)
            second = storage.write(tensor, batch_index=0, boundary_index=1, read_back=False)
            storage.settle_local_output()
            assert Path(first.path).is_file() and Path(second.path).is_file()
            assert len(pub._groups) == 2 and spool.evictions
    finally:
        waiting.set()

    assert {"kind": "boundary-reservation", "start_unix": 10.0, "end_unix": 13.0} in (
        ledger.snapshot()["intervals"])


@pytest.mark.parametrize("read_ahead", [False, True])
def test_spool_restore_records_distinct_reservation_and_read_waits(tmp_path, monkeypatch, read_ahead):
    from prismaquant.io_spans import ExposedWaitLedger

    now = 10.0
    ledger = ExposedWaitLedger(clock=lambda: now)
    storage, pub = owner(tmp_path, n_batches=1, group_size=1, tensor_bytes=32,
                         spool_bytes=2 * 65568, observe_wait=ledger.measure)
    monkeypatch.setattr(pub, "finalize", lambda *a, **kw: None)
    spool = storage._local_output_spool
    copying, waiting = threading.Event(), threading.Event()
    copy, wait = io_engine.publish_copy, spool._cond.wait

    def publish_copy(source, target, **kwargs):
        nonlocal now
        if source == first.path:
            now += 5
        elif not copying.is_set():
            copying.set()
            assert waiting.wait(30)
        return copy(source, target, **kwargs)

    def await_room(timeout=30):
        nonlocal now
        if not waiting.is_set():
            now += 3
            waiting.set()
        return wait(timeout)

    tensor = torch.arange(8, dtype=torch.float32)
    with storage:
        first = storage.write(tensor, batch_index=0, boundary_index=0)
        second = storage.write(tensor + 1, batch_index=0, boundary_index=1)
        spool.join_copies()
        monkeypatch.setattr(io_engine, "publish_copy", publish_copy)
        with spool.local_reads([second]):
            try:
                storage.write(tensor + 2, batch_index=0, boundary_index=2)
                assert copying.wait(30) and spool.evictions
                monkeypatch.setattr(spool._cond, "wait", await_room)
                if read_ahead:
                    storage.stage_produced_reads_ahead([first])
                with storage.prefetch([first]) as window:
                    assert torch.equal(storage.get(window, first), tensor)
            finally:
                waiting.set()
    assert [r for r in ledger.snapshot()["intervals"] if r["end_unix"] > r["start_unix"]] == [
        {"kind": "boundary-reservation", "start_unix": 10.0, "end_unix": 13.0},
        {"kind": "boundary-read", "start_unix": 13.0, "end_unix": 18.0},
    ]
