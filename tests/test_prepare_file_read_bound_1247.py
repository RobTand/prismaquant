"""Render-bound metadata: one stat per distinct path, together on the IO engine (#1247)."""
from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from prismaquant import tessera_joint_aura as bridge
from prismaquant.tessera_joint_aura import _prepare_file_read_bound

io_engine = bridge.io_engine  # the module object the helper reads ENGINE from


@pytest.fixture
def engine_of(monkeypatch):
    """Install a fresh IO engine of a given width. Join its pool afterwards."""
    engines = []

    def install(width):
        engine = io_engine.IOEngine()
        engine.width = width
        monkeypatch.setattr(io_engine, "ENGINE", engine)
        engines.append(engine)
        return engine

    yield install
    for engine in engines:
        if engine._pool is not None:
            engine._pool.shutdown()


def _renders(tmp_path, sizes):
    """One render file per size; two cells share each file."""
    paths = [tmp_path / f"render-{index}.pt" for index in range(len(sizes))]
    for path, size in zip(paths, sizes):
        path.write_bytes(b"x" * size)
    return paths, SimpleNamespace(cells={
        (index, copy): {"render": str(path)}
        for copy in range(2) for index, path in enumerate(paths)})


def test_shared_render_path_is_statted_once(tmp_path, monkeypatch):
    small = tmp_path / "small.pt"
    large = tmp_path / "large.pt"
    small.write_bytes(b"a" * 3)
    large.write_bytes(b"b" * 7)
    data = SimpleNamespace(cells={
        "a": {"render": str(small)}, "b": {"render": str(small)},
        "c": {"render": str(large)}, "d": {"render": str(large)},
    })
    calls = {small: 0, large: 0}
    original = Path.stat

    def count_stat(path, *args, **kwargs):
        if path in calls:
            calls[path] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", count_stat)
    assert _prepare_file_read_bound(data, max_render_bytes=7) == 7
    assert calls == {small: 1, large: 1}


def test_render_bound_rechecks_sizes_on_each_call(tmp_path):
    render = tmp_path / "render.pt"
    render.write_bytes(b"abc")
    data = SimpleNamespace(cells={"a": {"render": str(render)},
                                  "b": {"render": str(render)}})
    assert _prepare_file_read_bound(data, max_render_bytes=7) == 3
    render.write_bytes(b"1234567")
    assert _prepare_file_read_bound(data, max_render_bytes=7) == 7
    with pytest.raises(ValueError, match="original render shard exceeds"):
        _prepare_file_read_bound(data, max_render_bytes=6)


def test_missing_distinct_render_still_refuses(tmp_path):
    valid = tmp_path / "valid.pt"
    valid.write_bytes(b"abc")
    missing = tmp_path / "missing.pt"
    data = SimpleNamespace(cells={"a": {"render": str(valid)},
                                  "b": {"render": str(valid)},
                                  "c": {"render": str(missing)}})
    with pytest.raises(FileNotFoundError):
        _prepare_file_read_bound(data, max_render_bytes=7)


@pytest.mark.parametrize("width", [1, 2, 4])
def test_distinct_render_stats_overlap_up_to_the_engine_width(
        tmp_path, monkeypatch, engine_of, width):
    paths, data = _renders(tmp_path, [3, 7, 5, 2, 6])
    engine = engine_of(width)
    caller = threading.current_thread()
    together = threading.Barrier(width, timeout=20)
    lock = threading.Lock()
    threads, futures = [], []
    active = peak = 0
    original, submit = Path.stat, engine.submit

    def bounded_submit(fn, *args):
        # A later batch starts only after every result of the batch before it.
        assert sum(not future.done() for future in futures) < width
        futures.append(submit(fn, *args))
        return futures[-1]

    def tracked_stat(path, *args, **kwargs):
        nonlocal active, peak
        if path not in paths:
            return original(path, *args, **kwargs)
        with lock:
            threads.append(threading.current_thread())
            first_batch = len(threads) <= width
            active += 1
            peak = max(peak, active)
        try:
            if first_batch:
                together.wait()  # passes only with the whole first batch in flight
            return original(path, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(engine, "submit", bounded_submit)
    monkeypatch.setattr(Path, "stat", tracked_stat)
    assert _prepare_file_read_bound(data, max_render_bytes=7) == 7
    assert len(threads) == len(paths) and caller not in threads
    assert peak == width


def test_first_seen_refusal_is_raised_when_a_later_path_fails_first(
        tmp_path, monkeypatch, engine_of):
    first, second = tmp_path / "first-missing.pt", tmp_path / "second-missing.pt"
    data = SimpleNamespace(cells={"a": {"render": str(first)},
                                  "b": {"render": str(second)}})
    engine_of(2)
    second_failed = threading.Event()
    original = Path.stat

    def ordered_stat(path, *args, **kwargs):
        if path == first:
            assert second_failed.wait(20)
        try:
            return original(path, *args, **kwargs)
        finally:
            if path == second:
                second_failed.set()

    monkeypatch.setattr(Path, "stat", ordered_stat)
    with pytest.raises(FileNotFoundError) as refusal:
        _prepare_file_read_bound(data, max_render_bytes=7)
    assert refusal.value.filename == str(first)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("sizes, expected", [
    ([5], 5), ([3, 7], 7), ([7, 3, 7], 7), ([0, 5], 5), ([0], None), ([3, 8], None)])
def test_render_bound_keeps_the_serial_maximum_and_refusals(
        tmp_path, engine_of, width, sizes, expected):
    _, data = _renders(tmp_path, sizes)
    engine_of(width)
    if expected is not None:
        assert _prepare_file_read_bound(data, max_render_bytes=7) == expected
    else:
        with pytest.raises(ValueError, match="original render shard exceeds"):
            _prepare_file_read_bound(data, max_render_bytes=7)


def test_no_render_refuses_before_any_engine_call(engine_of):
    engine = engine_of(2)
    with pytest.raises(ValueError, match=r"max\(\)"):
        _prepare_file_read_bound(SimpleNamespace(cells={}), max_render_bytes=7)
    assert engine._pool is None
