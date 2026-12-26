"""The bounded ordered maps and the background writer of the IO engine (PQ #1294).

Each test holds workers on an event, a barrier or a FIFO, and compares with a
ledger that the test owns. No test reads a clock or the CPU count of the host.
A wait has a long bound only so that a fault fails instead of hangs.
"""
from __future__ import annotations

from concurrent import futures
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from contextvars import ContextVar
import copy
import gc
import itertools
import multiprocessing
import os
import pickle
import signal
import subprocess
import sys
import threading
import traceback
import weakref

import pytest

from prismaquant import io_engine
from prismaquant.io_engine import (
    AsyncWriteError, BoundedAsyncWriter, EntryError, ordered_process_map, ordered_thread_map,
)

BOUND_S = 120
pytestmark = pytest.mark.timeout(2 * BOUND_S)
PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "POLARS_MAX_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false"}
# A spawned child imports this module before it runs a task.
PINS_AT_IMPORT = {name: os.environ.get(name) for name in PINS}


@pytest.fixture(autouse=True)
def _four_cpus_and_no_leak(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    children, threads = multiprocessing.active_children(), threading.enumerate()
    yield
    assert [c for c in multiprocessing.active_children() if c not in children] == []
    assert [t.name for t in threading.enumerate()
            if t not in threads and t.name.startswith(("pq-map", "pq-writer"))] == []


@pytest.fixture
def pools(monkeypatch):
    """Each pool that a map makes, as ``(workers, weak reference, futures)``."""
    made = []

    def recorder(base):
        class Recorder(base):
            def __init__(self, workers, **kwargs):
                super().__init__(workers, **kwargs)
                self.sent = []
                made.append((workers, weakref.ref(self), self.sent))

            def submit(self, *call):
                future = super().submit(*call)
                self.sent.append(future)
                return future
        return Recorder

    monkeypatch.setattr(futures, "ProcessPoolExecutor", recorder(futures.ProcessPoolExecutor))
    monkeypatch.setattr(io_engine, "ThreadPoolExecutor", recorder(io_engine.ThreadPoolExecutor))
    return made


@pytest.fixture
def no_cycle_collector():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _await_done(sent):
    assert not futures.wait(sent, BOUND_S).not_done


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
    return torch.get_num_threads(), torch.get_num_interop_threads()


def _torch_after(order):
    """Import Torch in this order, in a child that did not import it. Also count the import hooks that remain."""
    import importlib.util

    fresh = "torch" not in sys.modules
    if order == "find_spec":
        importlib.util.find_spec("torch"), importlib.util.find_spec("torch")
    elif order == "transformers":
        import transformers  # noqa: F401
    elif order == "concurrent_lookup":
        lookup = iter(sys.meta_path)
        assert isinstance(next(lookup), io_engine._TorchCap)
        following = sys.meta_path[1]
    import torch
    if order == "concurrent_lookup":
        assert next(lookup) is following
    return fresh, (torch.get_num_threads(), torch.get_num_interop_threads()), sum(
        isinstance(finder, io_engine._TorchCap) for finder in sys.meta_path)


def _hold(path):
    """Block until the test opens the FIFO."""
    signal.alarm(BOUND_S)
    with open(path) as fifo:
        fifo.read()
    signal.alarm(0)


def _release(path):
    with open(path, "w"):
        pass


def _mark_and_act(task):
    """Leave a mark, then follow the plan of this item: hold on a FIFO, fail, or return."""
    directory, index, hold, fail = task
    with open(f"{directory}/ran-{index}", "w"):
        pass
    if hold:
        _hold(f"{directory}/hold-{index}")
    if fail:
        raise ValueError(index)
    return index


class _TwoPartError(Exception):
    def __init__(self, code, text):
        super().__init__(f"{code}: {text}")
        self.code = code


class _RewordingError(Exception):
    def __init__(self, item):
        super().__init__(f"item {item}")


def _raise(kind):
    if kind == "entry":
        raise EntryError(("layer", 3), OSError("lost"))
    if kind == "two-part":
        raise _TwoPartError(7, "text")
    if kind == "rewording":
        raise _RewordingError(5)
    raise type("Local", (Exception,), {})("cannot pickle")


def _child_state(_item):
    return os.getpid(), multiprocessing.get_start_method()


def _nested(_item):
    signal.alarm(BOUND_S)
    result = list(ordered_process_map(abs, [-1, -2], max_workers=2))
    signal.alarm(0)
    return result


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
        assert at_import == live == PINS
    assert list(ordered_process_map(_torch_threads, range(2), max_workers=2)) == [(1, 1), (1, 1)]


@pytest.mark.parametrize("order", ["torch", "find_spec", "transformers", "concurrent_lookup"])
def test_the_torch_limits_hold_for_each_import_order(order):
    """Transformers looks for Torch, drops the answer, and imports Torch later."""
    [(fresh, counts, hooks)] = ordered_process_map(_torch_after, [order])
    assert fresh and counts == (1, 1) and hooks == 0


def test_a_copy_of_a_child_name_is_a_plain_string(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    before = dict(os.environ)
    with closing(ordered_process_map(_pins, range(4), max_workers=2)) as results:
        next(results)
        children = multiprocessing.active_children()
        assert children
        for child in children:
            for name in (copy.copy(child.name), copy.deepcopy(child.name), pickle.loads(pickle.dumps(child.name))):
                assert type(name) is str and name == child.name
        assert dict(os.environ) == before
        assert all(live == PINS for _pid, _at, live in results)


def test_the_limits_are_set_before_the_child_imports_main(tmp_path):
    script = tmp_path / "main.py"
    script.write_text(
        "import os\nAT_IMPORT = os.environ.get('OMP_NUM_THREADS')\nimport torch\n"
        "def state(_):\n    return AT_IMPORT, torch.get_num_threads(), torch.get_num_interop_threads()\n"
        "if __name__ == '__main__':\n    from prismaquant.io_engine import ordered_process_map\n"
        "    print(AT_IMPORT, list(ordered_process_map(state, range(2), max_workers=2)))\n")
    root = os.path.dirname(os.path.dirname(io_engine.__file__))
    out = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, timeout=BOUND_S,
                         check=True, env={**os.environ, "OMP_NUM_THREADS": "3", "PYTHONPATH": os.pathsep.join([root, *sys.path])})
    assert out.stdout.strip() == "3 [('1', 1, 1), ('1', 1, 1)]"


@pytest.mark.parametrize("pinned", [True, False])
def test_a_map_never_writes_the_environment_of_the_parent(monkeypatch, pinned):
    writes = []
    for name in ("putenv", "unsetenv"):
        monkeypatch.setattr(os, name, lambda *call: writes.append(call))
    assert list(ordered_process_map(abs, range(9), max_workers=2, single_thread_children=pinned)) == list(range(9))
    assert writes == []


def test_two_maps_at_once_keep_their_own_environment(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    both = threading.Barrier(2)

    def run(pinned):
        both.wait(BOUND_S)
        return {live["OMP_NUM_THREADS"] for _pid, _at, live in ordered_process_map(
            _pins, range(8), max_workers=2, single_thread_children=pinned)}

    assert list(ordered_thread_map(run, [True, False], max_workers=2)) == [{"1"}, {"7"}]


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_can_run_its_own_map():
    results = ordered_process_map(_nested, range(2), max_workers=2, mp_context="fork", single_thread_children=False)
    assert list(results) == [[1, 2], [1, 2]]


@pytest.mark.parametrize("pinned", [True, False])
def test_no_context_means_spawn(pinned):
    [(_pid, method)] = ordered_process_map(_child_state, [0], mp_context=None, single_thread_children=pinned)
    assert method == "spawn"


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
def test_process_workers_never_exceed_the_affinity(monkeypatch, pools, requested, used):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3, 9})
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert list(ordered_process_map(abs, [-1, -2, -3], max_workers=requested)) == [1, 2, 3]
    assert [workers for workers, _pool, _sent in pools] == [used]


@pytest.mark.parametrize("requested,used", [(None, 4), (6, 6)])
def test_thread_workers_default_to_the_affinity_and_can_exceed_it(pools, requested, used):
    assert list(ordered_thread_map(abs, [-1, -2], max_workers=requested)) == [1, 2]
    assert [workers for workers, _pool, _sent in pools] == [used]


def test_only_max_workers_selects_the_inline_run(monkeypatch):
    [(pid, _method)] = ordered_process_map(_child_state, [0], max_workers=2, max_in_flight=1)
    assert pid != os.getpid()
    [thread] = ordered_thread_map(lambda _i: threading.get_ident(), [0], max_workers=2, max_in_flight=1)
    assert thread != threading.get_ident()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {5})
    [(pid, _method)] = ordered_process_map(_child_state, [0])
    assert pid != os.getpid()


@pytest.mark.parametrize("workers", [1, 2])
def test_an_item_reads_the_context_of_the_caller_and_keeps_its_own_writes(workers):
    scope = ContextVar("scope", default="lost")
    scope.set("caller")

    def run(index):
        seen = scope.get()
        scope.set(index)
        return seen

    assert list(ordered_thread_map(run, range(4), max_workers=workers)) == ["caller"] * 4
    assert scope.get() == "caller"


# -- the window -------------------------------------------------------------

@pytest.mark.parametrize("engine_map,options,window", [
    (ordered_thread_map, {"max_in_flight": 3}, 3),
    (ordered_thread_map, {}, 4),
    (ordered_process_map, {}, 4),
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
    pulled = yielded = peak = 0

    def items():
        nonlocal pulled, peak
        for index in range(8):
            pulled += 4
            peak = max(peak, pulled - yielded)  # A full window also reads no item ahead.
            yield index

    def run(index):
        pair.wait(BOUND_S)
        return index

    results = ordered_thread_map(run, items(), max_workers=4, max_in_flight_bytes=8, size_fn=lambda _i: 4)
    for index, result in enumerate(results):
        assert result == index
        yielded += 4
    assert (yielded, peak) == (32, 8)


def test_an_item_waits_while_it_does_not_fit_beside_the_others(pools):
    results = ordered_thread_map(abs, range(6), max_workers=2, max_in_flight_bytes=8, size_fn=lambda _i: 5)
    for index, result in enumerate(results):
        assert (result, len(pools[0][2])) == (index, index + 1)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_refused_item_is_dropped_before_the_results_ahead_of_it(workers, no_cycle_collector):
    refs = []
    results = ordered_thread_map(lambda _item: None, (_payload(refs) for _ in range(3)), max_workers=workers,
                                 max_in_flight_bytes=8, size_fn=lambda _item: 9 if len(refs) == 3 else 1)
    assert next(results) is None
    assert workers == 1 or (len(refs) == 3 and refs[2]() is None)  # Two workers have read it by now.
    assert next(results) is None
    with pytest.raises(ValueError, match="9 bytes"):
        next(results)
    assert [ref() for ref in refs] == [None] * 3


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


@pytest.mark.parametrize("workers,chunksize", [(1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (2, 8)])
def test_a_child_failure_raises_after_every_result_before_it(workers, chunksize):
    prefix, error = _prefix_and_error(
        ordered_process_map(_fail_from_two, itertools.count(), max_workers=workers, chunksize=chunksize), ValueError)
    assert (prefix, error.args, error.__notes__) == ([0, 1], (2,), ["ordered map item 2"])


def test_a_failure_cancels_the_queued_threads_items_at_once(pools):
    ran, full = [], threading.Event()

    def run(index):
        ran.append(index)
        _await(full)
        if index == 1:
            raise ValueError(index)
        _await_done(pools[0][2][2:])  # Item 0 ends only when each queued item was run or cancelled.
        return index

    def items():
        yield from range(5)
        full.set()
        yield 5

    prefix, error = _prefix_and_error(ordered_thread_map(run, items(), max_workers=2, max_in_flight=6), ValueError)
    assert (prefix, error.args, sorted(ran)) == ([0], (1,), [0, 1])
    assert all(future.cancelled() for future in pools[0][2][2:])


def test_a_failure_during_a_pull_stops_the_admission_of_that_item(pools):
    ran, watched, settled = [], threading.Event(), threading.Event()

    def run(index):
        ran.append(index)
        _await(watched)
        raise ValueError(index)

    def items():
        yield 0
        pools[0][2][0].add_done_callback(lambda _future: settled.set())  # Runs after the callback of the map.
        watched.set()
        _await(settled)
        yield 1

    assert _prefix_and_error(ordered_thread_map(run, items(), max_workers=2), ValueError)[1].args == (0,)
    assert (ran, len(pools[0][2])) == ([0], 1)


def test_a_failure_keeps_every_later_item_out_of_the_children(tmp_path, pools):
    for index in (0, 1):
        os.mkfifo(tmp_path / f"hold-{index}")
    tasks = [(str(tmp_path), index, index < 2, index == 1) for index in range(6)]

    def release():
        _release(tmp_path / "hold-1")
        _await_done(pools[0][2][1:])
        _release(tmp_path / "hold-0")

    def items():
        yield from tasks[:5]
        releaser.start()
        yield tasks[5]

    releaser = threading.Thread(target=release)
    prefix, error = _prefix_and_error(
        ordered_process_map(_mark_and_act, items(), max_workers=2, max_in_flight=6), ValueError)
    releaser.join(BOUND_S)
    assert (prefix, error.args) == ([0], (1,))
    # Items 2 to 4 were in the call queue of the pool, where no future can be cancelled.
    assert sorted(path.name for path in tmp_path.glob("ran-*")) == ["ran-0", "ran-1"]


def test_close_keeps_every_queued_item_out_of_the_children(tmp_path, pools):
    for index in (1, 2):
        os.mkfifo(tmp_path / f"hold-{index}")
    tasks = [(str(tmp_path), index, index in (1, 2), False) for index in range(10)]
    results = ordered_process_map(_mark_and_act, tasks, max_workers=2, max_in_flight=10)
    assert next(results) == 0
    holds = [os.open(tmp_path / f"hold-{index}", os.O_WRONLY) for index in (1, 2)]  # Both items run now.
    pools[0][2][9].add_done_callback(lambda _future: [os.close(fd) for fd in holds])  # ``close`` cancels it.
    results.close()
    assert sorted(path.name for path in tmp_path.glob("ran-*")) == ["ran-0", "ran-1", "ran-2"]


def test_a_failed_submit_raises_after_the_items_before_it(monkeypatch):
    real, calls = io_engine.ThreadPoolExecutor.submit, []

    def submit(pool, *call):
        calls.append(call)
        if len(calls) == 3:
            raise RuntimeError("can't start new thread")
        return real(pool, *call)

    monkeypatch.setattr(io_engine.ThreadPoolExecutor, "submit", submit)
    prefix, _error = _prefix_and_error(ordered_thread_map(abs, range(9), max_workers=2), RuntimeError)
    assert (prefix, len(calls)) == ([0, 1], 3)


def test_a_kept_error_holds_no_result_and_no_pool(pools, no_cycle_collector):
    refs = []

    def run(index):
        if index == 0:
            _await(full)
            _await_done(pools[0][2][1:])
            pools[0][2].clear()
            raise ValueError(index)
        return _payload(refs)

    def items():
        yield from range(3)
        full.set()
        yield 3

    full = threading.Event()
    _prefix, error = _prefix_and_error(ordered_thread_map(run, items(), max_workers=2, max_in_flight=4), ValueError)
    assert error.__traceback__ is not None
    assert [ref() for ref in refs] == [None] * 3
    assert pools[0][1]() is None


@pytest.mark.parametrize("engine_map", [ordered_thread_map, ordered_process_map])
def test_closing_ends_the_map_when_the_loop_body_fails(engine_map, pools):
    results = engine_map(abs, itertools.count(), max_workers=2)
    with pytest.raises(KeyError) as kept, closing(results):
        for _ in results:
            raise KeyError("body")
    assert kept.value.__traceback__ is not None and list(results) == []
    assert all(future.done() for future in pools[0][2])


@pytest.mark.parametrize("kind,error_type,text", [
    ("entry", EntryError, "io entry ('layer', 3): OSError: lost"), ("two-part", _TwoPartError, "7: text"),
    ("rewording", _RewordingError, "item 5"), ("local", RuntimeError, "cannot pickle")])
def test_each_child_error_arrives_with_its_text_and_its_traceback(kind, error_type, text):
    _prefix, error = _prefix_and_error(ordered_process_map(_raise, [kind], max_workers=2), error_type)
    assert type(error) is error_type and (text in str(error) if kind == "local" else text == str(error))
    assert "in _raise" in "".join(traceback.format_exception(error))
    assert "ordered map item 0" in "".join(traceback.format_exception(error))
    assert kind != "entry" or error.key == ("layer", 3)
    assert kind != "two-part" or error.code == 7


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
    (ordered_thread_map, {"size_fn": len}),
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


@pytest.mark.parametrize("fails", [False, True])
def test_the_writer_drops_a_payload_before_it_returns_the_credit(fails, no_cycle_collector):
    refs, seen, submitted = [], [], threading.Event()

    class Watch(threading.Condition):
        def notify_all(self):  # The credit is back, and a blocked caller can wake.
            if writer._admitted == 0:
                seen.append(refs[0]())
            super().notify_all()

    def write(value):
        _await(submitted)
        held = [value]
        if fails:
            try:
                raise OSError("first")
            except OSError as exc:
                raise RuntimeError(len(held)) from exc

    writer = BoundedAsyncWriter(max_pending=1, max_pending_bytes=1)
    writer._cond = Watch()
    writer.submit(write, _payload(refs), nbytes=1)
    submitted.set()
    if fails:
        with pytest.raises(AsyncWriteError) as caught:
            writer.close()
        assert "raise RuntimeError(len(held))" in "".join(traceback.format_exception(caught.value.__cause__))
    else:
        writer.flush()
        writer.close()
    assert set(seen) == {None}


def test_a_write_whose_thread_cannot_start_never_reaches_the_file(tmp_path, monkeypatch, no_cycle_collector):
    writer, gate = _gated_writer()
    refs, real = [], threading.Thread.start

    def refuse(_thread):
        monkeypatch.setattr(threading.Thread, "start", real)
        raise RuntimeError("can't start new thread")

    with open(tmp_path / "shard", "wb", buffering=0) as shard:
        def write(data, _payload=None):
            _await(gate)  # Opens when ``flush`` really waits.
            shard.write(data)

        monkeypatch.setattr(threading.Thread, "start", refuse)
        try:
            writer.submit(write, b"A", _payload(refs), nbytes=1)
        except RuntimeError as exc:
            assert "start new thread" in str(exc)
        else:
            pytest.fail("the submit was accepted")
        assert refs[0]() is None
        writer.submit(write, b"B", nbytes=1)
        writer.flush()
        assert (tmp_path / "shard").read_bytes() == b"B"
        writer.close()
    assert (tmp_path / "shard").read_bytes() == b"B"


@pytest.mark.parametrize("state", ["failed", "closed", "aborted", "bad size", "not callable"])
def test_a_refused_write_never_runs(state):
    writer, ran = BoundedAsyncWriter(max_pending=2, max_pending_bytes=8), []
    if state == "failed":
        writer.submit(_fail_from_two, 2, nbytes=1)
        with pytest.raises(AsyncWriteError):
            writer.flush()
    elif state in ("closed", "aborted"):
        writer.close() if state == "closed" else writer.abort()
    write, nbytes = (None if state == "not callable" else ran.append), (-1 if state in ("failed", "bad size") else 1)
    kind = {"failed": AsyncWriteError, "bad size": ValueError, "not callable": TypeError}.get(state, RuntimeError)
    with pytest.raises(kind):  # A failure comes before a bad size.
        writer.submit(write, 1, nbytes=nbytes)
    if state in ("bad size", "not callable"):  # A bad call changes nothing.
        writer.submit(ran.append, 2, nbytes=8)
        writer.close()
    elif state == "failed":
        with pytest.raises(AsyncWriteError):
            writer.close()
    assert ran == ([2] if state in ("bad size", "not callable") else [])


class _HostileError(OSError):
    armed = False

    def __getattribute__(self, name):
        if name in ("__traceback__", "__cause__") and _HostileError.armed:
            raise MemoryError("accessor")
        return super().__getattribute__(name)


@pytest.mark.parametrize("fault", ["clear_frames", "format_exception", "accessor"])
def test_a_cleanup_fault_never_hides_the_write_error(monkeypatch, fault):
    def broken(*_args, **_kwargs):
        raise MemoryError("cleanup")

    if fault == "accessor":
        monkeypatch.setattr(_HostileError, "armed", True)
    else:
        monkeypatch.setattr(traceback, fault, broken)
    writer, gate = _gated_writer(max_pending=2)
    ran = []

    def fail():
        _await(gate)
        raise _HostileError("disk full")

    writer.submit(fail, nbytes=1)
    writer.submit(ran.append, 1, nbytes=1)
    for call in (writer.flush, lambda: writer.submit(ran.append, 2, nbytes=1), writer.close):
        try:
            call()
        except AsyncWriteError as exc:
            assert type(exc.__cause__) is _HostileError
        else:
            pytest.fail("the write error was hidden")
    assert ran == []


def test_a_woken_caller_reads_an_error_without_frames(monkeypatch):
    """The dropped queue gives its credit back, and that wakes a blocked caller."""
    writer, gate = _gated_writer(max_pending=2)
    order, real = [], io_engine._release_frames

    def release(error):
        order.append(("release", len(writer._queue)))
        real(error)

    monkeypatch.setattr(io_engine, "_release_frames", release)
    monkeypatch.setattr(writer, "_drop_queue", lambda drop=writer._drop_queue: (order.append(("drop", len(writer._queue))), drop())[1])

    def fail():
        _await(gate)
        raise OSError("disk full")

    writer.submit(fail, nbytes=1)
    writer.submit(order.append, "ran", nbytes=1)
    with pytest.raises(AsyncWriteError) as caught:
        writer.submit(order.append, "ran", nbytes=1)  # Blocks until the failure drops the queue.
    assert caught.value.__cause__.__traceback__ is None and "disk full" in "".join(caught.value.__cause__.__notes__)
    assert order[:2] == [("release", 1), ("drop", 1)] and "ran" not in order
    with pytest.raises(AsyncWriteError):
        writer.close()


def test_a_second_failure_beside_an_error_without_notes_still_ends(monkeypatch):
    class Frozen(OSError):
        def add_note(self, _note):
            raise TypeError("frozen")

    writer, both, first = BoundedAsyncWriter(max_pending=2, max_pending_bytes=9, max_workers=2), threading.Barrier(2), threading.Event()
    released, real = [], io_engine._release_frames
    monkeypatch.setattr(io_engine, "_release_frames", lambda error: (real(error), released.append(type(error)), first.set()))

    def fail(kind, wait):
        both.wait(BOUND_S)
        if wait:
            _await(first)
        raise kind("disk full")

    writer.submit(fail, Frozen, False, nbytes=1)
    writer.submit(fail, ValueError, True, nbytes=1)
    with pytest.raises(AsyncWriteError) as caught:
        writer.close()
    assert type(caught.value.__cause__) is Frozen and released == [Frozen, ValueError]


def test_the_kept_error_holds_no_closure_no_group_member_and_no_writer(no_cycle_collector):
    refs = []

    def closure_write():
        payload = _payload(refs)

        def write():
            held = payload  # noqa: F841 -- a local and a closure cell
            raise OSError("member")
        return write

    def group(*writes):
        errors = []
        for write in writes:
            try:
                write()
            except OSError as exc:
                errors.append(exc)
        raise ExceptionGroup("shards", errors)

    for in_group in (False, True):
        writer = BoundedAsyncWriter(max_pending=1, max_pending_bytes=1)
        if in_group:
            writer.submit(group, closure_write(), closure_write(), nbytes=1)
        else:
            writer.submit(closure_write(), nbytes=1)
        with pytest.raises(AsyncWriteError) as caught:
            writer.close()
        assert [ref() for ref in refs] == [None] * len(refs)
        assert 'raise OSError("member")' in "".join(traceback.format_exception(caught.value))
        gone = weakref.ref(writer)
        cause = caught.value.__cause__
        del writer, caught
        assert gone() is None and cause is not None
    assert len(refs) == 3


def test_a_write_runs_in_the_context_of_its_submit():
    scope, seen = ContextVar("scope", default="lost"), []
    with BoundedAsyncWriter(max_pending=4, max_pending_bytes=4) as writer:
        for value in ("first", "second"):
            scope.set(value)
            writer.submit(lambda: seen.append(scope.get()), nbytes=1)
    assert seen == ["first", "second"]


def test_a_write_above_the_byte_limit_runs_alone():
    writer, gate = _gated_writer(max_pending_bytes=8)
    ledger = []

    def write(index):
        if index == 0:
            _await(gate)  # Opens when the large write really waits.
        ledger.append(index)

    with writer:
        writer.submit(write, 0, nbytes=1)
        writer.submit(write, 1, nbytes=12)
        assert ledger[0] == 0  # Admitted only when no byte was pending.
        writer.submit(write, 2, nbytes=1)
        assert ledger[:2] == [0, 1]
    assert ledger == [0, 1, 2]


def test_a_reservation_counts_the_buffer_that_the_caller_makes():
    refs = []
    with BoundedAsyncWriter(max_pending=9, max_pending_bytes=4) as writer:
        for _ in range(4):
            with writer.reserve(4) as submit:
                assert [ref() for ref in refs] == [None] * len(refs)  # One buffer lives at a time.
                submit(id, _payload(refs))
        with pytest.raises(KeyError), writer.reserve(4):  # The credit comes back without a write.
            raise KeyError("staging")
        with writer.reserve(4) as submit:
            submit(id, 0)
            with pytest.raises(RuntimeError, match="one write"):
                submit(id, 1)


def test_two_workers_write_at_once_and_one_failure_is_final():
    pair = threading.Barrier(2)
    writer = BoundedAsyncWriter(max_pending=2, max_pending_bytes=8, max_workers=2)
    for _ in range(4):
        writer.submit(pair.wait, BOUND_S, nbytes=4)
    writer.flush()

    def fail(index):
        pair.wait(BOUND_S)
        raise OSError(index)

    writer.submit(fail, 0, nbytes=4)
    writer.submit(fail, 1, nbytes=4)
    with pytest.raises(AsyncWriteError) as caught:
        writer.close()
    [first] = caught.value.__cause__.args
    assert f"another background write failed: OSError({1 - first})" in caught.value.__cause__.__notes__


def test_a_blocked_reservation_does_not_start_after_a_failure():
    writer, gate = _gated_writer(max_pending=1)
    staged = []

    def fail():
        _await(gate)
        raise OSError("disk full")

    writer.submit(fail, nbytes=1)
    with pytest.raises(AsyncWriteError), writer.reserve(1):
        staged.append(1)
    with pytest.raises(AsyncWriteError):
        writer.close()
    assert staged == []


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


@pytest.mark.parametrize("leave", ["body", "abort"])
def test_a_write_error_survives_an_error_in_the_body_and_an_abort(leave):
    writer, gate = _gated_writer()

    def fail():
        _await(gate)
        raise OSError("disk full")

    started = threading.Event()
    with pytest.raises(AsyncWriteError) as caught:
        with writer:
            writer.submit(lambda: (started.set(), fail()), nbytes=1)
            _await(started)
            if leave == "body":
                raise KeyError("body")
            writer.abort()
    assert isinstance(caught.value.__cause__, OSError)
    context = caught.value.__context__
    assert type(context) is (KeyError if leave == "body" else AsyncWriteError)


def test_a_clean_exit_raises_the_write_error():
    with pytest.raises(AsyncWriteError), BoundedAsyncWriter(max_pending=1, max_pending_bytes=1) as writer:
        writer.submit(_fail_from_two, 2, nbytes=1)


def test_a_closed_writer_and_a_bad_limit_are_refused():
    writer = BoundedAsyncWriter(max_pending=1, max_pending_bytes=8)
    writer.close()
    writer.close()
    for call in (writer.flush, lambda: writer.submit(print, nbytes=1)):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    for limits in ({"max_pending": 0, "max_pending_bytes": 1}, {"max_pending": 1, "max_pending_bytes": 0},
                   {"max_pending": 1, "max_pending_bytes": 1, "max_workers": 0}):
        with pytest.raises(ValueError):
            BoundedAsyncWriter(**limits)
