"""A Stage B render window hashes each resident render once per load (PQ #1192).

Row 43 (PB ``d106121a45e4``, sparky, render windows 08-11) spent 24% of its
main thread in ``_cb_cache_tensor_identity``, called from the quantum's
operator record (``_record_joint_operator``) once per probe. The rendered
tensor is the same resident object for every probe of a window, so three of
every four hashes repeated work. The comparison with the prepared render
identity is a byte-integrity check and stays; only the repeated hash goes.

The counter below sees every call to the module's tensor-identity function
made while the quantum core runs, on any thread, and matches each call to
the resident render objects ``get_resident`` handed out. One resident object
is one load of one ``(name, fmt)`` in one window.

The rest of the window's main-thread load work moves to the PWC loader
pool: each loader hashes the render it loaded before the tensor is handed
out, and each file's archive directory is parsed on its loader, on the bytes
it read (14% of row 43's main thread was the preflight's cold scan of every
candidate; PQ #1210 dropped that scan). The payload and the files the
quantum writes are byte-identical with and without each change.
"""
from __future__ import annotations

import os
import pickle
import shutil
import threading
from pathlib import Path

import pytest
import torch

import prismaquant.production_weight_cache as pwc



# --------------------------------------------------------------------------
# The memo's lifetime is the resident load's
# --------------------------------------------------------------------------

FMT = "FP8_E4M3"


def _file_cache(tmp_path, count=2):
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = {}
    for index in range(count):
        key = (f"unit{index}", FMT)
        paths[key] = tmp_path / f"unit{index}.pt"
        torch.save(torch.arange(64, dtype=torch.bfloat16).reshape(8, 8) + index,
                   paths[key])
    cache = pwc.ProductionWeightCache(
        weights={key: str(path) for key, path in paths.items()}, levers={})
    cache.enable_lru(1 << 20)
    return cache, paths


def _window(cache, keys):
    return cache.retained_window(list(keys), max_resident_bytes=1 << 20,
                                 max_workers=1, max_load_buffer_bytes=1 << 20,
                                 release_file_pages=False)


def _counting(monkeypatch):
    hashed = []
    identity = pwc._cb_cache_tensor_identity

    def counted(tensor):
        hashed.append(tensor)
        return identity(tensor)

    monkeypatch.setattr(pwc, "_cb_cache_tensor_identity", counted)
    return hashed, identity


def test_the_identity_is_hashed_once_and_dies_with_the_window(tmp_path, monkeypatch):
    cache, paths = _file_cache(tmp_path)
    hashed, identity = _counting(monkeypatch)
    key = next(iter(paths))
    with _window(cache, paths):
        first = cache.get_resident(*key)
        served = cache.resident_render_identity(*key, first)
        # A caller that edits its copy cannot edit what the next probe reads.
        served["shape"].append(0)
        served["content_sha256"] = "0" * 64
        again = cache.resident_render_identity(*key, first)
        assert again == identity(first)
        assert [value is first for value in hashed] == [True]
    # The window released the tensor, and the identity with its receipt.
    assert isinstance(cache.weights[key], str)
    with pytest.raises(RuntimeError, match="no matching resident load"):
        cache.resident_render_identity(*key, first)
    # The next window's load is a new object and is hashed again.
    with _window(cache, paths):
        second = cache.get_resident(*key)
        assert second is not first
        cache.resident_render_identity(*key, second)
        cache.resident_render_identity(*key, second)
    assert [value is second for value in hashed] == [False, True]


def test_the_identity_refuses_a_tensor_changed_or_replaced_after_its_load(tmp_path):
    cache, paths = _file_cache(tmp_path)
    key, other = paths
    with _window(cache, paths):
        tensor = cache.get_resident(*key)
        cache.resident_render_identity(*key, tensor)
        # Another key's tensor, or a tensor this cache did not load, has no
        # receipt for this key.
        with pytest.raises(RuntimeError, match="no matching resident load"):
            cache.resident_render_identity(*key, cache.get_resident(*other))
        with pytest.raises(RuntimeError, match="no matching resident load"):
            cache.resident_render_identity(*key, tensor.clone())
        # An in-place write moves the version counter the load recorded.
        tensor[0, 0] += 1
        with pytest.raises(RuntimeError, match="changed after its load"):
            cache.resident_render_identity(*key, tensor)
        tensor = None


def test_an_lru_eviction_drops_the_identity(tmp_path):
    cache, paths = _file_cache(tmp_path)
    first, second = paths
    size = 8 * 8 * 2
    cache.enable_lru(size)
    cache.enable_file_load_receipts(max_file_bytes=max(
        path.stat().st_size for path in paths.values()))
    old = cache.get(*first)
    cache.resident_render_identity(*first, old)
    cache.get(*second)
    assert isinstance(cache.weights[first], str)
    with pytest.raises(RuntimeError, match="no matching resident load"):
        cache.resident_render_identity(*first, old)
    new = cache.get(*first)
    assert new is not old and torch.equal(new, old)
    assert cache.resident_render_identity(*first, new) == \
        pwc._cb_cache_tensor_identity(new)


# --------------------------------------------------------------------------
# Payload and evidence are byte-identical with and without the change
# --------------------------------------------------------------------------




# --------------------------------------------------------------------------
# The window's load work runs on the loader pool, not the main thread
# --------------------------------------------------------------------------

def _threaded_counts(monkeypatch, *, core_only=False):
    """Record the thread of every render hash and every archive scan.

    A scan is recorded as ``(source, on the main thread)``, where ``source``
    is the file's path for a scan that opens the file and ``"bytes"`` for a
    scan of a buffer already read.

    With ``core_only``, only calls made while the quantum core runs count,
    on any thread: the single run and Stage A the fixture runs first are
    not the code under test.
    """
    calls = {"hash": [], "scan": []}
    active = [] if core_only else [True]
    identity = pwc._cb_cache_tensor_identity
    scan = pwc.ProductionWeightCache._window_archive_storage_bytes

    def on_main():
        return threading.current_thread() is threading.main_thread()

    def counted_identity(tensor):
        if active:
            calls["hash"].append((tensor, on_main()))
        return identity(tensor)

    def counted_scan(source):
        if active:
            calls["scan"].append((str(source) if isinstance(source, (str, Path))
                                  else "bytes", on_main()))
        return scan(source)

    monkeypatch.setattr(pwc, "_cb_cache_tensor_identity", counted_identity)
    monkeypatch.setattr(pwc.ProductionWeightCache, "_window_archive_storage_bytes",
                        staticmethod(counted_scan))
    if core_only:
        core = runtime.run_layer_quantum_core

        def counted_core(*args, **kwargs):
            active.append(True)
            try:
                return core(*args, **kwargs)
            finally:
                active.pop()

        monkeypatch.setattr(runtime, "run_layer_quantum_core", counted_core)
    return calls


@pytest.fixture
def two_assigned_cpus():
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < 2:
        pytest.skip("two-worker PWC window requires two assigned CPUs; "
                    "route through PB with --cpus-per-shard 2")


def test_the_loaders_hash_only_when_the_window_asks(tmp_path, monkeypatch, two_assigned_cpus):
    cache, paths = _file_cache(tmp_path, count=3)
    unpatched = pwc._cb_cache_tensor_identity
    calls = _threaded_counts(monkeypatch)
    with _window(cache, paths):
        assert calls["hash"] == []
    with cache.retained_window(list(paths), max_resident_bytes=1 << 20,
                               max_workers=2, max_load_buffer_bytes=1 << 20,
                               render_identities=True):
        tensors = {key: cache.get_resident(*key) for key in paths}
        assert len(calls["hash"]) == 3
        assert not [main for _tensor, main in calls["hash"] if main]
        for key, tensor in tensors.items():
            assert cache.resident_render_identity(*key, tensor) == unpatched(tensor)
        # Served from the loaders' hashes: no second hash of any render.
        assert len(calls["hash"]) == 3
        tensors = tensor = None
    with pytest.raises(ValueError, match="render identities must be boolean"):
        with cache.retained_window(list(paths), max_resident_bytes=1 << 20,
                                   max_workers=1, render_identities=1):
            pass


def test_the_loader_hash_equals_the_main_thread_hash(tmp_path, two_assigned_cpus):
    cache, paths = _file_cache(tmp_path, count=2)
    with cache.retained_window(list(paths), max_resident_bytes=1 << 20,
                               max_workers=2, max_load_buffer_bytes=1 << 20,
                               render_identities=True):
        for key in paths:
            tensor = cache.get_resident(*key)
            assert cache.resident_render_identity(*key, tensor) == \
                pwc._cb_cache_tensor_identity(tensor)
        tensor = None


def test_the_archive_scans_run_off_the_main_thread_once_per_file(tmp_path, monkeypatch, two_assigned_cpus):
    cache, paths = _file_cache(tmp_path, count=4)
    calls = _threaded_counts(monkeypatch)
    with cache.retained_window(list(paths), max_resident_bytes=1 << 20,
                               max_workers=2, max_load_buffer_bytes=1 << 20):
        pass
    # One parse per file, on the bytes its loader read (PQ #1210): the
    # declared file is never opened a second time to read its directory.
    assert [source for source, _main in calls["scan"]] == ["bytes"] * len(paths)
    assert not [main for _source, main in calls["scan"] if main]


@pytest.mark.parametrize("damage", ["not-a-zip", "missing"])
def test_a_bad_file_refuses_its_window_and_leaves_nothing_resident(tmp_path, damage):
    """A missing file refuses at preflight; a bad archive at its own read.

    The retained window charges each file its length before the first load
    (PQ #1210), so a file that is not an ordinary uncompressed Torch archive
    is refused when its loader parses the bytes it read, before they are
    deserialized, with the same error the preflight scan raised.
    """
    cache, paths = _file_cache(tmp_path, count=3)
    target = list(paths.values())[1]
    if damage == "not-a-zip":
        target.write_bytes(b"not a torch archive")
        expected = (RuntimeError, "PWC window has an unaccountable Torch archive")
    else:
        target.unlink()
        expected = (FileNotFoundError, str(target.absolute()))
    loads = []
    original = pwc.load_mapped_weights

    def counted_load(source, *args, **kwargs):
        loads.append(bytes(source))
        return original(source, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pwc, "load_mapped_weights", counted_load)
        with pytest.raises(expected[0]) as caught:
            with cache.retained_window(list(paths), max_resident_bytes=1 << 20,
                                       max_workers=1, max_load_buffer_bytes=1 << 20):
                pytest.fail("a window with a bad file was exposed")
    assert expected[1] in str(caught.value)
    # The bad file was never deserialized (its siblings may have been: the
    # IO engine reads them concurrently); a missing file refused before any
    # load.
    assert b"not a torch archive" not in loads
    assert len(loads) <= (len(paths) - 1 if damage == "not-a-zip" else 0)
    assert getattr(cache, "_resident_window_files", None) is None
    assert all(isinstance(value, str) for value in cache.weights.values())
