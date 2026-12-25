"""The bounded ordered maps and the background writer of the IO engine (PQ #1294).

Each test holds workers on an event, a barrier or a FIFO, and compares with a
ledger that the test owns. No test reads a clock or the CPU count of the host.
A wait has a long bound only so that a fault fails instead of hangs.
"""
from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool
import itertools
import multiprocessing
import os
import signal
import threading
import traceback
import weakref

import pytest

from prismaquant import io_engine
from prismaquant.io_engine import (
    AsyncWriteError, BoundedAsyncWriter, ordered_process_map, ordered_thread_map,
)

BOUND_S = 120
PINS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS")
# A spawned child imports this module before it runs a task.
PINS_AT_IMPORT = {name: os.environ.get(name) for name in PINS}


@pytest.fixture(autouse=True)
def _four_cpus_and_no_leak(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    yield
    assert multiprocessing.active_children() == []
    assert [t.name for t in threading.enumerate() if t.name.startswith(("pq-map", "pq-writer"))] == []


def _await(event):
    assert event.wait(BOUND_S), "the event never came"


class _Payload:
    """A buffer whose lifetime a test can see."""


def _payload(refs):
    value = _Payload()
    refs.append(weakref.ref(value))
    return value


# -- children (each must pickle by name) ------------------------------------

def _finish_after_the_next(task):
    """Item ``index`` of a group ends only after item ``index + 1`` of it."""
    directory, index, width = task
    signal.alarm(BOUND_S)
    if (index + 1) % width:
        with open(f"{directory}/{index + 1}") as fifo:  # Blocks until the next item opens it.
            fifo.read()
    if index % width:
        with open(f"{directory}/{index}", "w"):
            pass
    signal.alarm(0)
    return index, os.getpid()


def _pins(_item):
    return os.getpid(), PINS_AT_IMPORT, {name: os.environ.get(name) for name in PINS}


def _torch_threads(_item):
    import torch
    return torch.get_num_threads()


def _fail_from_two(index):
    if index >= 2:
        raise ValueError(index)
    return index


def _die(_item):
    os._exit(3)


# -- order ------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2, 4])
def test_thread_results_keep_input_order_when_completion_is_reversed(workers):
    done = [threading.Event() for _ in range(8)]
    completed = []

    def run(index):
        if (index + 1) % workers:
            _await(done[index + 1])
        completed.append(index)
        done[index].set()
        return index * 10

    assert list(ordered_thread_map(run, range(8), max_workers=workers)) == [i * 10 for i in range(8)]
    for start in range(0, 8, workers):
        group = range(start, start + workers)
        assert [i for i in completed if i in group] == list(reversed(group))


@pytest.mark.parametrize("workers", [2, 4])
def test_process_results_keep_input_order_when_completion_is_reversed(tmp_path, workers):
    for index in range(2 * workers):
        os.mkfifo(tmp_path / str(index))
    tasks = [(str(tmp_path), index, workers) for index in range(2 * workers)]
    results = list(ordered_process_map(_finish_after_the_next, tasks, max_workers=workers))
    assert [index for index, _pid in results] == list(range(2 * workers))
    # A group ends only when all its items run at once, each in its own child.
    assert len({pid for _index, pid in results[:workers]}) == workers
    assert os.getpid() not in {pid for _index, pid in results}


@pytest.mark.parametrize("engine_map", [ordered_thread_map, ordered_process_map])
def test_one_worker_runs_in_the_caller_and_takes_one_item_at_a_time(engine_map, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    pulled = []
    results = engine_map(
        lambda i: (i, threading.get_ident(), os.getpid(), os.environ["OMP_NUM_THREADS"]),  # Cannot pickle.
        (pulled.append(i) or i for i in range(3)), max_workers=1)
    for index, result in enumerate(results):
        assert result == (index, threading.get_ident(), os.getpid(), "7")
        assert pulled == list(range(index + 1))


# -- the environment and the CPU set of a child -----------------------------

def test_children_load_with_one_native_thread_and_the_parent_is_restored(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    before = dict(os.environ)
    results = list(ordered_process_map(_pins, range(4), max_workers=2))
    assert dict(os.environ) == before
    for pid, at_import, live in results:
        assert pid != os.getpid()
        assert at_import == live == dict.fromkeys(PINS, "1")
    assert list(ordered_process_map(_torch_threads, range(2), max_workers=2)) == [1, 1]


def test_children_inherit_the_environment_when_not_pinned(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    [(_pid, at_import, _live), _] = ordered_process_map(
        _pins, range(2), max_workers=2, single_thread_children=False)
    assert at_import["OMP_NUM_THREADS"] == "7"


def test_single_thread_children_refuse_a_start_method_that_cannot_pin():
    with pytest.raises(ValueError, match="spawn"):
        ordered_process_map(_pins, range(2), mp_context="fork")


def test_children_keep_the_cpu_set_of_the_parent(monkeypatch):
    monkeypatch.undo()  # The real CPU set, in the parent and in the children.
    real = os.sched_getaffinity(0)
    monkeypatch.setattr(io_engine, "_digest_verify_workers", lambda: 2)
    assert list(ordered_process_map(os.sched_getaffinity, [0, 0])) == [real, real]


@pytest.mark.parametrize("requested,used", [(None, 2), (8, 2)])
def test_process_workers_never_exceed_the_affinity(monkeypatch, requested, used):
    from concurrent import futures
    pools = []

    class Recorder(futures.ProcessPoolExecutor):
        def __init__(self, workers, **kwargs):
            super().__init__(workers, **kwargs)
            pools.append(workers)

    monkeypatch.setattr(futures, "ProcessPoolExecutor", Recorder)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3, 9})
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert list(ordered_process_map(abs, [-1, -2, -3], max_workers=requested)) == [1, 2, 3]
    assert pools == [used]


# -- the window -------------------------------------------------------------

@pytest.mark.parametrize("engine_map,options,window", [
    (ordered_thread_map, {"max_in_flight": 3}, 3),
    (ordered_thread_map, {}, 4),
    (ordered_process_map, {"max_in_flight": 3}, 3),
    (ordered_process_map, {"max_in_flight": 4, "chunksize": 2}, 4),
    (ordered_process_map, {"max_in_flight": 3, "chunksize": 9}, 3),
])
def test_items_pulled_and_not_yielded_reach_the_window_and_never_exceed_it(engine_map, options, window):
    pulled = yielded = peak = 0

    def items():
        nonlocal pulled, peak
        for index in range(12):
            pulled += 1
            peak = max(peak, pulled - yielded)
            yield -index

    for index, result in enumerate(engine_map(abs, items(), max_workers=2, **options)):
        assert result == index
        yielded += 1
    assert (yielded, peak) == (12, window)


def test_admitted_bytes_reach_the_limit_and_never_exceed_it():
    pair = threading.Barrier(2)  # Two items of 4 bytes fit in 8, so two must run at once.
    admitted = yielded = peak = 0

    def items():
        nonlocal admitted, peak
        for index in range(8):
            # The engine pulls an item only after it admitted the one before.
            admitted = 4 * index
            peak = max(peak, admitted - yielded)
            yield index

    def run(index):
        pair.wait(BOUND_S)
        return index

    results = ordered_thread_map(run, items(), max_workers=4, max_in_flight_bytes=8, size_fn=lambda _i: 4)
    for index, result in enumerate(results):
        assert result == index
        yielded += 4
    assert (yielded, peak) == (32, 8)


@pytest.mark.parametrize("workers", [1, 2])
def test_an_item_is_dropped_before_its_result_is_yielded(workers):
    refs = []
    for index, _result in enumerate(ordered_thread_map(
            id, (_payload(refs) for _ in range(6)), max_workers=workers)):
        assert refs[index]() is None
    assert len(refs) == 6


# -- failure ----------------------------------------------------------------

def _prefix_and_error(results, kind):
    prefix = []
    with pytest.raises(kind) as caught:
        for result in results:
            prefix.append(result)
    return prefix, caught.value


@pytest.mark.parametrize("workers", [1, 4])
def test_the_first_failing_item_in_input_order_raises(workers):
    later_failed = threading.Event()
    pulled = []

    def run(index):
        if index == 3:
            later_failed.set()
            raise KeyError(index)
        if index == 2:
            if workers > 1:
                _await(later_failed)
            raise ValueError(index)
        return index

    prefix, error = _prefix_and_error(
        ordered_thread_map(run, (pulled.append(i) or i for i in itertools.count()),
                           max_workers=workers, max_in_flight=4), ValueError)
    assert (prefix, error.args, error.__notes__) == ([0, 1], (2,), ["ordered map item 2"])
    assert len(pulled) <= 6  # Two yielded, and a window of four.


@pytest.mark.parametrize("chunksize", [1, 3])
def test_a_child_failure_raises_in_order_and_ends_every_child(chunksize):
    prefix, error = _prefix_and_error(
        ordered_process_map(_fail_from_two, itertools.count(), max_workers=2, chunksize=chunksize), ValueError)
    assert prefix == ([0, 1] if chunksize == 1 else [])  # A chunk yields whole or not at all.
    assert (error.args, error.__notes__) == ((2,), ["ordered map item 2"])
    assert multiprocessing.active_children() == []


def test_a_dead_child_raises_and_leaves_no_process():
    assert _prefix_and_error(ordered_process_map(_die, range(9), max_workers=2), BrokenProcessPool)[0] == []


@pytest.mark.parametrize("workers", [1, 2])
def test_an_input_error_raises_after_the_items_before_it(workers):
    def items():
        yield from (4, 5)
        raise OSError("input")

    assert _prefix_and_error(ordered_thread_map(abs, items(), max_workers=workers), OSError)[0] == [4, 5]
    prefix, error = _prefix_and_error(
        ordered_thread_map(abs, [4, 5, 9, 1], max_workers=workers, max_in_flight_bytes=8, size_fn=int), ValueError)
    assert prefix == [4, 5] and "9 bytes" in str(error)


def test_a_partial_chunk_runs_before_the_input_error():
    def items():
        yield from (4, 5, 6)
        raise OSError("input")

    assert _prefix_and_error(
        ordered_process_map(abs, items(), max_workers=2, chunksize=2), OSError)[0] == [4, 5, 6]


@pytest.mark.parametrize("engine_map", [ordered_thread_map, ordered_process_map])
def test_an_abandoned_map_ends_its_workers(engine_map):
    results = engine_map(abs, itertools.count(), max_workers=2)
    assert next(results) == 0
    results.close()  # The fixture then finds no thread and no child.


@pytest.mark.parametrize("engine_map,options", [
    (ordered_thread_map, {"max_workers": 0}), (ordered_thread_map, {"max_in_flight": 0}),
    (ordered_thread_map, {"max_in_flight_bytes": 0, "size_fn": len}), (ordered_thread_map, {"max_in_flight_bytes": 8}),
    (ordered_process_map, {"max_workers": 0}), (ordered_process_map, {"max_in_flight": -1}),
    (ordered_process_map, {"chunksize": 0}), (ordered_process_map, {"chunksize": 0, "max_in_flight": 2}),
])
def test_a_bad_limit_is_refused_at_the_call(engine_map, options):
    with pytest.raises(ValueError):
        engine_map(abs, [], **options)


def test_no_items_give_no_results():
    assert list(ordered_thread_map(abs, [])) == list(ordered_process_map(abs, [])) == []


# -- the background writer --------------------------------------------------

class _TellingCondition(threading.Condition):
    """Opens ``gate`` when a caller really blocks, or when the writer is told to stop."""

    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def wait(self, timeout=None):
        self.gate.set()
        return super().wait(timeout)

    def notify_all(self):
        self.gate.set()
        super().notify_all()


def _gated_writer(**limits):
    writer, gate = BoundedAsyncWriter(**{"max_pending": 9, "max_pending_bytes": 99, **limits}), threading.Event()
    writer._cond = _TellingCondition(gate)
    return writer, gate


def test_writes_run_in_order_on_one_other_thread(tmp_path):
    threads = set()
    with open(tmp_path / "shard", "wb") as shard, BoundedAsyncWriter(max_pending=2, max_pending_bytes=8) as writer:
        def write(data):
            threads.add(threading.get_ident())
            shard.write(data)

        for index in range(50):
            writer.submit(write, bytes([index]) * 4, nbytes=4)
        writer.flush()
        shard.flush()
        assert (tmp_path / "shard").read_bytes() == b"".join(bytes([i]) * 4 for i in range(50))
    assert len(threads) == 1 and threading.get_ident() not in threads


@pytest.mark.parametrize("limits", [{"max_pending": 2}, {"max_pending_bytes": 8}])
def test_submit_blocks_at_the_count_and_at_the_byte_limit(limits):
    writer, gate = _gated_writer(**limits)
    finished, peak = [], 0

    def write(index):
        _await(gate)  # No write ends before a submit blocks.
        finished.append(index)

    with writer:
        for index in range(6):
            writer.submit(write, index, nbytes=4)
            peak = max(peak, index + 1 - len(finished))
            assert gate.is_set() == (index >= 2)
    assert (finished, peak) == (list(range(6)), 2)


def test_a_failed_write_wakes_a_blocked_submit_and_drops_the_later_writes():
    writer, gate = _gated_writer(max_pending=2)
    ran = []

    def fail():
        _await(gate)
        raise OSError("disk full")

    writer.submit(fail, nbytes=1)
    writer.submit(ran.append, 1, nbytes=1)
    for call in (lambda: writer.submit(ran.append, 2, nbytes=1), writer.flush, writer.close, writer.close):
        with pytest.raises(AsyncWriteError) as caught:
            call()
        assert isinstance(caught.value.__cause__, OSError)
    assert ran == []


def test_the_writer_drops_each_payload_before_it_returns_the_credit():
    refs = []

    def fail(value):
        held = [value]
        try:
            raise OSError("first")
        except OSError as exc:
            raise RuntimeError(len(held)) from exc

    writer = BoundedAsyncWriter(max_pending=1, max_pending_bytes=1)
    for _ in range(4):
        writer.submit(id, _payload(refs), nbytes=1)
        assert [ref() for ref in refs[:-1]] == [None] * (len(refs) - 1)
    writer.flush()
    assert refs[-1]() is None
    writer.submit(fail, _payload(refs), nbytes=1)
    with pytest.raises(AsyncWriteError) as caught:
        writer.close()
    assert refs[-1]() is None  # The kept error holds no payload, and still names the line.
    assert "raise RuntimeError(len(held))" in "".join(traceback.format_exception(caught.value.__cause__))


def test_an_error_in_the_body_drops_the_queue_and_is_not_replaced():
    writer, gate = _gated_writer()
    ran = []

    def first():
        _await(gate)
        ran.append(0)

    started = threading.Event()
    with pytest.raises(KeyError, match="body"), writer:
        writer.submit(lambda: (started.set(), first()), nbytes=1)
        writer.submit(ran.append, 1, nbytes=1)
        _await(started)
        raise KeyError("body")
    assert ran == [0]


def test_a_clean_exit_raises_the_write_error():
    with pytest.raises(AsyncWriteError), BoundedAsyncWriter(max_pending=1, max_pending_bytes=1) as writer:
        writer.submit(_fail_from_two, 2, nbytes=1)


def test_a_closed_writer_and_a_bad_charge_are_refused():
    writer = BoundedAsyncWriter(max_pending=1, max_pending_bytes=8)
    for nbytes in (9, -1):
        with pytest.raises(ValueError):
            writer.submit(print, nbytes=nbytes)
    writer.close()
    writer.close()
    for call in (writer.flush, lambda: writer.submit(print, nbytes=1)):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    for limits in ({"max_pending": 0, "max_pending_bytes": 1}, {"max_pending": 1, "max_pending_bytes": 0}):
        with pytest.raises(ValueError):
            BoundedAsyncWriter(**limits)
