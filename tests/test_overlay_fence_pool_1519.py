"""The overlay fence re-hashes drifted wires through the IO engine and reports as it admits (#1519, #1531).

A4 r7 spent its last 600 s in one thread re-hashing stat-drifted overlay wires
(``joint_catalog_extension._artifact_fence``), reported nothing, and was killed
``no_progress``. #1519 moved the re-hash onto a pool of the fence's own; #1531
moved it onto the process's one IO engine (``io_engine.read_stream``, #1294),
which decides how many files are read at once. These tests pin the contract,
not a pool: the reads go through the engine, cells are admitted in catalog
order however the reads complete, one bad digest refuses and admits nothing
after it, each file is hashed once, and progress counts every admission.
"""
import hashlib
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import joint_catalog_extension as jce
from tests.test_joint_catalog_extension import _overlay_case, _touch_ctime, catalog_contract  # noqa: F401
from tests.test_joint_quanta_join import campaign, probe  # noqa: F401 - fixtures


class _DigestProbe:
    """Record digest calls and completion order for the case's wires and renders."""

    def __init__(self, monkeypatch, case, *, release=None, blocked=None):
        watch = {str(row[field]) for row in case.rows for field in ('wire', 'render')}
        self.paths = []
        self.completed = []
        self.threads = set()
        lock = threading.Lock()
        released = threading.Event()
        real = hashlib.file_digest

        def probe_digest(handle, digest):
            path = str(handle.name)
            if path not in watch:
                return real(handle, digest)
            with lock:
                self.paths.append(path)
                self.threads.add(threading.current_thread().name)
            if path == blocked:
                assert released.wait(timeout=10), 'the second wire did not finish hashing'
            try:
                return real(handle, digest)
            finally:
                with lock:
                    self.completed.append(path)
                if path == release:
                    released.set()

        monkeypatch.setattr(hashlib, 'file_digest', probe_digest)


@pytest.fixture
def engine(monkeypatch):
    """A fresh IO engine four reads wide, whatever this runner's CPU set, and its streams.

    Width is the engine's to decide in production; a fixed width here lets a
    test make reads complete out of order on any runner.
    """
    from prismaquant import io_engine
    fresh = io_engine.IOEngine()
    fresh.width = 4
    streams = []
    real = io_engine.read_stream

    def spy(*args, **kwargs):
        stream = real(*args, **kwargs)
        streams.append(stream)
        return stream

    monkeypatch.setattr(io_engine, 'ENGINE', fresh)
    monkeypatch.setattr(io_engine, 'read_stream', spy)
    yield SimpleNamespace(engine=fresh, streams=streams)
    if fresh._pool is not None:
        fresh._pool.shutdown(wait=True)


def _read_through_engine(engine, digests, files):
    """Every hashed file was read by one engine stream, on the engine's own threads."""
    fence = [s for s in engine.streams if s.counters['entries'] == len(files)]
    assert len(fence) == 1, f'{len(fence)} engine streams of {len(files)} entries'
    counters = fence[0].counters
    assert counters['entries_read'] == len(files)
    assert counters['pool_width'] == engine.engine.width
    assert digests.threads and all(name.startswith('pq-io') for name in digests.threads), digests.threads


def _drift_every_wire(case):
    wires = []
    for row in case.rows:
        wire = Path(row['wire'])
        _touch_ctime(wire)
        row['wire_stat']['ctime_ns'] = wire.stat().st_ctime_ns - 1
        wires.append(wire)
    return wires


def test_drifted_wires_are_admitted_in_catalog_order_when_reads_complete_out_of_order(
        tmp_path, campaign, probe, monkeypatch, engine):
    case = _overlay_case(tmp_path, campaign, probe)
    wires = _drift_every_wire(case)
    data, bound = case.bind()
    assert len(wires) >= 4
    digests = _DigestProbe(monkeypatch, case, release=str(wires[1]), blocked=str(wires[0]))
    monkeypatch.setattr(jce, 'FENCE_REHASHED', {})
    seen = []
    result = jce.attach_candidate_overlay(data, bound, verify_payloads=False,
                                          progress=lambda admitted, unit: seen.append((admitted, unit)))
    assert digests.completed != [str(w) for w in wires], 'the reads completed in order; nothing was tested'
    _read_through_engine(engine, digests, wires)
    assert sorted(digests.paths) == sorted(str(w) for w in wires), 'each drifted wire hashed exactly once'
    assert jce.FENCE_REHASHED == {'overlay current wire fence': len(wires)}
    assert len(result.cells) == 12
    # Catalog order, cumulative, one report per admitted cell.
    selected = [f"{row['qname']}@{row['format']}" for row in case.rows]
    assert seen == list(enumerate(selected, start=1))


def test_a_mismatched_rehash_refuses_and_names_the_file(tmp_path, campaign, probe, monkeypatch, engine):
    case = _overlay_case(tmp_path, campaign, probe)
    wires = _drift_every_wire(case)
    data, bound = case.bind()
    bad = wires[len(wires) // 2]
    before = bad.stat()
    body = bytearray(bad.read_bytes())
    body[-1] ^= 1
    bad.write_bytes(bytes(body))
    os.utime(bad, ns=(before.st_atime_ns, before.st_mtime_ns))
    _DigestProbe(monkeypatch, case)
    monkeypatch.setattr(jce, 'FENCE_REHASHED', {})
    seen = []
    with pytest.raises(ValueError, match=re.escape(str(bad))) as refused:
        jce.attach_candidate_overlay(data, bound, verify_payloads=False,
                                     progress=lambda admitted, unit: seen.append(unit))
    assert 'content re-hash after stat drift' in str(refused.value)
    # Every cell before the bad one in catalog order is admitted and reported;
    # the bad one and every cell after it are not.
    order = [(row['qname'], row['format']) for row in case.rows]
    cut = next(i for i, row in enumerate(case.rows) if Path(row['wire']) == bad)
    assert seen == [f'{name}@{fmt}' for name, fmt in order[:cut]]
    assert all(pair in data.cells for pair in order[:cut])
    assert not any(pair in data.cells for pair in order[cut:]), 'an unproven cell was admitted'


def test_a_size_change_refuses_without_hashing(tmp_path, campaign, probe, monkeypatch):
    case = _overlay_case(tmp_path, campaign, probe)
    wires = _drift_every_wire(case)
    data, bound = case.bind()
    with open(wires[0], 'ab') as handle:
        handle.write(b'grown')
    digests = _DigestProbe(monkeypatch, case)
    with pytest.raises(ValueError, match='overlay current wire fence differs'):
        jce.attach_candidate_overlay(data, bound, verify_payloads=False)
    assert str(wires[0]) not in digests.paths, 'a size change must refuse before any hash'


def test_an_undigested_render_drift_keeps_the_strict_fence(tmp_path, campaign, probe, monkeypatch):
    case = _overlay_case(tmp_path, campaign, probe)
    row = case.rows[0]
    render = Path(row['render'])
    _touch_ctime(render)
    row['render_stat']['ctime_ns'] = render.stat().st_ctime_ns - 1
    data, bound = case.bind()
    digests = _DigestProbe(monkeypatch, case)
    with pytest.raises(ValueError, match='overlay current render fence differs'):
        jce.attach_candidate_overlay(data, bound, verify_payloads=False)
    assert str(render) not in digests.paths


def test_verify_payloads_hashes_each_drifted_file_once(tmp_path, campaign, probe, monkeypatch):
    case = _overlay_case(tmp_path, campaign, probe)
    wires = _drift_every_wire(case)
    data, bound = case.bind()
    renders = [Path(row['render']) for row in case.rows]
    digests = _DigestProbe(monkeypatch, case)
    monkeypatch.setattr(jce, 'FENCE_REHASHED', {})
    result = jce.attach_candidate_overlay(data, bound, verify_payloads=True)
    assert sorted(digests.paths) == sorted(str(p) for p in wires + renders), \
        'the drifted fence and payload verification share one wire hash'
    assert jce.FENCE_REHASHED == {'overlay current wire fence': len(wires)}
    for row in case.rows:
        cell = result.cells[row['qname'], row['format']]
        assert cell['render_file_sha256'] == hashlib.sha256(Path(row['render']).read_bytes()).hexdigest()


def test_deferred_render_hashes_are_not_read(tmp_path, campaign, probe, monkeypatch):
    case = _overlay_case(tmp_path, campaign, probe)
    data, bound = case.bind()
    digests = _DigestProbe(monkeypatch, case)
    result = jce.attach_candidate_overlay(data, bound, verify_payloads=True, defer_render_hashes=True)
    assert sorted(digests.paths) == sorted(row['wire'] for row in case.rows)
    assert all('render_file_sha256' not in result.cells[row['qname'], row['format']] for row in case.rows)
