"""PQ #1369: reject changed spill operands before the IO engine delivers them."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time

import pytest
import torch
from torch import nn

import prismaquant.joint_replay_spill as spill
from prismaquant import perturbed_x_cache as cache


@contextmanager
def _captured(tmp_path, monkeypatch, *, threads=False, probes=2, arena_blocks=None,
              scatter_reads=False):
    # The x86 PB worker's older kernel does not report STATX_DIOALIGN.
    # Model a 4 KiB reported grid; keep the real local file and O_DIRECT
    # syscalls. Grid discovery/refusal is covered by the scratch tests.
    monkeypatch.setattr(cache, "_direct_io_block", lambda fd: 4096)
    base = Path(os.environ.get("PQ_STAGE_B_SPILL_TEST_ROOT") or tmp_path)
    root = base / f"spill-{os.getpid()}-{tmp_path.name}"
    root.mkdir(parents=True, exist_ok=True)
    cache.StageBSpillScratch.require_local_root(root)
    modules = {"a": nn.Linear(8, 8, bias=False)}
    geometry = spill.spill_geometry(
        modules, [("a",)], pending={"a"}, batch_tokens=[4, 4],
        n_probes=probes, element_size=2, experts_per_token=None)
    with spill.StageBReplaySpill(
            root=root,
            max_bytes=1 << 20, geometry=geometry,
            window_names=[("a",)], n_probes=probes, dtype=torch.bfloat16,
            device="cpu", threads=threads, scatter_reads=scatter_reads) as session:
        if arena_blocks is not None:
            session.arena_bytes = arena_blocks * session._block
        for probe in range(probes):
            session._probe = probe
            session._records_seen = 0
            window = session._windows[0]
            window.entry_cursor = {}
            window.record_cursor = 0
            window.g_logical = {}
            session._start_arenas()
            for invocation in range(2):
                x = (torch.arange(32).reshape(4, 8) + invocation * 64).to(torch.bfloat16)
                g = torch.full_like(x, probe + invocation + 1)
                session._record("a", x, g)
                session._end_batch()
            session._end_capture()
            session._captured += 1
        yield session


def _payload_range(session, kind, probe):
    window = session._windows[0]
    if kind == "x":
        entry = window.entries["a"][0]
        offset = session._physical(window.x_runs["a"], window.x_starts["a"],
                                   entry.logical, entry.nbytes)
        return offset, entry.nbytes
    record = window.records[0]
    offset = session._physical(window.g_runs[("a", probe)],
                               window.g_starts[("a", probe)], record[3], record[4])
    return offset, record[4]


def _error_chain(error):
    result = []
    while error is not None:
        result.append(str(error))
        error = error.__cause__ or error.__context__
    return "\n".join(result)


@pytest.mark.parametrize("kind,probe", [("x", 0), ("g", 0), ("g", 1)])
@pytest.mark.parametrize("threads", [False, True])
def test_disk_bit_flip_is_rejected_and_restored_chunk_is_bitwise(
        tmp_path, monkeypatch, kind, probe, threads):
    with _captured(tmp_path, monkeypatch, threads=threads) as session:
        window = session._windows[0]
        item = window.plan[0]
        original, _ = session._read_chunk(window, probe, item)
        low, nbytes = _payload_range(session, kind, probe)
        block = session._block
        start = low - low % block
        sector = spill._aligned_buffer(block, block, False)
        view = memoryview(sector.numpy())
        session._scratch.read_into(start, [view])
        sector[low - start] ^= 1
        session._scratch.write(start, [view], call_bytes=block)

        stream = session._open_replay_stream()
        assert stream is not None
        with pytest.raises(Exception) as caught:
            # The stream enforces capture/probe order; consume the prefix
            # before asking for probe 1. Read-ahead may fail the stream early.
            for reading_probe in range(probe + 1):
                for chunk in range(len(window.plan)):
                    stream.take((0, reading_probe, chunk))
                    stream.release()
        text = _error_chain(caught.value)
        assert "checksum mismatch" in text, text
        assert "window 0" in text and f"probe {probe}" in text
        assert f"[{low}, {low + nbytes})" in text
        session.close_replay_stream()

        sector[low - start] ^= 1
        session._scratch.write(start, [view], call_bytes=block)
        restored, _ = session._read_chunk(window, probe, item)
        used = item[1][3]
        assert torch.equal(restored[:used], original[:used])


@pytest.mark.parametrize("scatter_reads", [False, True])
def test_same_length_wrong_offset_is_rejected(tmp_path, monkeypatch, scatter_reads):
    with _captured(tmp_path, monkeypatch, probes=1, scatter_reads=scatter_reads) as session:
        window = session._windows[0]
        low, _ = _payload_range(session, "x", 0)
        other = window.entries["a"][1]
        wrong = session._physical(window.x_runs["a"], window.x_starts["a"],
                                  other.logical, other.nbytes)
        real_read = session._scratch.read_into
        block = session._block
        sector = spill._aligned_buffer(block, block, False)
        wrong_view = memoryview(sector.numpy())
        real_read(wrong - wrong % block, [wrong_view])
        wrong_payload = wrong_view[wrong % block:wrong % block + other.nbytes].tobytes()
        import xxhash
        assert xxhash.xxh3_64_intdigest(wrong_payload) != window.entries["a"][0].checksum

        def misdirected(offset, views):
            # Inject the different slot's operand at the expected residue.
            # Whole-slot replacement is allocator-dependent: when residues
            # differ it may copy stale padding that equals the expected X.
            got = real_read(offset, views)
            if offset == low - low % block:
                views[0][low % block:low % block + other.nbytes] = wrong_payload
            return got

        monkeypatch.setattr(session._scratch, "read_into", misdirected)
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            session._read_chunk(window, 0, window.plan[0])


def test_verification_runs_in_engine_reader_not_consumer(tmp_path, monkeypatch):
    import xxhash

    with _captured(tmp_path, monkeypatch) as session:
        consumer = threading.current_thread()
        observed = []
        observed_lock = threading.Lock()
        reading = threading.local()
        real_hash = xxhash.xxh3_64_intdigest
        real_fill = spill.StageBReplaySpill._fill

        def traced_fill(target_session, window, probe, item, view):
            if target_session is not session:
                return real_fill(target_session, window, probe, item, view)
            previous = getattr(reading, "active", False)
            reading.active = True
            try:
                return real_fill(target_session, window, probe, item, view)
            finally:
                reading.active = previous

        def traced_hash(payload):
            checksum = real_hash(payload)
            if getattr(reading, "active", False):
                with observed_lock:
                    observed.append((threading.current_thread(), len(payload), checksum))
            return checksum

        monkeypatch.setattr(spill.StageBReplaySpill, "_fill", traced_fill)
        monkeypatch.setattr(xxhash, "xxh3_64_intdigest", traced_hash)
        stream = session._open_replay_stream()
        assert stream is not None
        assert xxhash.xxh3_64_intdigest(b"unrelated checksum") == real_hash(
            b"unrelated checksum")
        for probe in range(2):
            for chunk in range(len(session._windows[0].plan)):
                stream.take((0, probe, chunk))
                stream.release()
        session.close_replay_stream()
        assert len(observed) == 8, (
            "spill chunks were delivered without verifying all expected checksums"
        )
        assert all(
            thread is not consumer and thread.name.startswith("pq-io")
            for thread, _, _ in observed
        )
        assert [size for _, size, _ in observed] == [64] * 8
        window = session._windows[0]
        expected = [entry.checksum for entry in window.entries["a"]] * 2
        expected.extend(
            checksum for probe_checksums in window.g_checksums.values()
            for checksum in probe_checksums
        )
        assert sorted(checksum for _, _, checksum in observed) == sorted(expected)
        telemetry = session.telemetry
        assert telemetry["checksum_algorithm"] == "xxh3_64"
        # Two X slots written once; four G slots across two probes.
        assert telemetry["checksum_bytes_written"] == 6 * 64
        # Every probe reads both its X and G slots.
        assert telemetry["checksum_bytes_verified"] == 8 * 64
        assert telemetry["checksums_verified"] == 8
        assert telemetry["checksum_write_cpu_s"] >= 0
        assert telemetry["checksum_read_cpu_s"] >= 0


def test_reader_verification_with_reproduced_order(tmp_path, monkeypatch):
    import xxhash
    from prismaquant import io_engine

    real_hash = xxhash.xxh3_64_intdigest
    real_fill = spill.StageBReplaySpill._fill
    real_take = io_engine.ReadStream.take
    reader_in_fill = threading.Event()
    consumer_hashed = threading.Event()
    gate_lock = threading.Lock()
    intercepted_reader = False
    consumer_hashes = []

    def ordered_fill(session, window, probe, item, view):
        nonlocal intercepted_reader
        should_pause = False
        if probe == 0:
            with gate_lock:
                if not intercepted_reader:
                    intercepted_reader = True
                    should_pause = True
        if should_pause:
            reader_in_fill.set()
            if not consumer_hashed.wait(timeout=10.0):
                raise RuntimeError("timed out waiting for reproduced consumer hash")
        return real_fill(session, window, probe, item, view)

    def ordered_take(stream, group):
        if group == (0, 0, 0):
            if not reader_in_fill.wait(timeout=10.0):
                raise RuntimeError("timed out waiting for engine reader in _fill")
            try:
                consumer_hashes.append(
                    xxhash.xxh3_64_intdigest(b"unrelated consumer checksum")
                )
            finally:
                consumer_hashed.set()
        return real_take(stream, group)

    monkeypatch.setattr(spill.StageBReplaySpill, "_fill", ordered_fill)
    monkeypatch.setattr(io_engine.ReadStream, "take", ordered_take)
    try:
        test_verification_runs_in_engine_reader_not_consumer(tmp_path, monkeypatch)
    finally:
        consumer_hashed.set()
    assert reader_in_fill.is_set()
    assert consumer_hashed.is_set()
    assert consumer_hashes == [real_hash(b"unrelated consumer checksum")]


@pytest.mark.parametrize("threads", [False, True])
def test_verified_replay_preserves_live_operands(tmp_path, monkeypatch, threads):
    class Lease:
        modules = {"a": nn.Linear(8, 8, bias=False)}

        def __init__(self):
            self.observed = []

        def _observe_invocation(self, name, weight, x, gradient):
            assert name == "a" and weight is self.modules[name].weight
            self.observed.append((x.clone(), gradient.clone()))

    with _captured(tmp_path, monkeypatch, threads=threads) as session:
        for probe in range(2):
            lease = Lease()
            session.replay(0, probe, lease)
            assert len(lease.observed) == 2
            for invocation, (x, gradient) in enumerate(lease.observed):
                expected_x = (torch.arange(32).reshape(4, 8) + invocation * 64).to(
                    torch.bfloat16)
                expected_g = torch.full_like(expected_x, probe + invocation + 1)
                assert torch.equal(x, expected_x)
                assert torch.equal(gradient, expected_g)


def test_transient_read_ahead_corruption_is_terminal_without_reread(tmp_path, monkeypatch):
    from prismaquant import io_engine

    with _captured(tmp_path, monkeypatch) as session:
        low, _ = _payload_range(session, "g", 1)
        real_read = session._scratch.read_into
        victim_reads = []

        def transient(offset, views):
            got = real_read(offset, views)
            if offset <= low < offset + got:
                victim_reads.append(offset)
                if len(victim_reads) == 1:
                    # Only this undemanded read is wrong. A second disk read
                    # would succeed, so retrying would hide the integrity fault.
                    views[0][low - offset] ^= 1
            return got

        monkeypatch.setattr(session._scratch, "read_into", transient)
        stream = session._open_replay_stream()
        assert stream is not None
        deadline = time.monotonic() + 30
        with stream._cond:
            while stream._active or stream._gating:
                remaining = deadline - time.monotonic()
                assert remaining > 0, "the stream never went quiet"
                stream._cond.wait(remaining)
        assert len(victim_reads) == 1
        assert not stream._demanded
        stream.take((0, 0, 0))
        stream.release()
        with pytest.raises(io_engine.EntryError, match="checksum mismatch") as caught:
            stream.take((0, 1, 0))
        assert "window 0, probe 1" in str(caught.value)
        assert len(victim_reads) == 1, "an integrity failure must not reread the spill"
        assert stream.counters["rereads"] == 0


def test_checksum_writes_run_on_existing_writer_thread(tmp_path, monkeypatch):
    import xxhash

    consumer = threading.current_thread()
    observed = []
    writing = threading.local()
    real_hash = xxhash.xxh3_64_intdigest
    real_write = spill.StageBReplaySpill._write_arena

    def traced_write(session, arena):
        assert threading.current_thread() is session._writer
        writing.active = True
        try:
            return real_write(session, arena)
        finally:
            writing.active = False

    def traced_hash(payload):
        checksum = real_hash(payload)
        if getattr(writing, "active", False):
            observed.append((threading.current_thread(), len(payload), checksum))
        return checksum

    monkeypatch.setattr(spill.StageBReplaySpill, "_write_arena", traced_write)
    monkeypatch.setattr(xxhash, "xxh3_64_intdigest", traced_hash)
    with _captured(tmp_path, monkeypatch, threads=True) as session:
        assert xxhash.xxh3_64_intdigest(b"unrelated checksum") == real_hash(
            b"unrelated checksum")
        assert len(observed) == 6
        assert all(thread is not consumer for thread, _, _ in observed)
        assert [size for _, size, _ in observed] == [64] * 6
        window = session._windows[0]
        stored = [entry.checksum for entry in window.entries["a"]]
        stored.extend(checksum for probe in window.g_checksums.values()
                      for checksum in probe)
        assert sorted(checksum for _, _, checksum in observed) == sorted(stored)
        assert session.telemetry["checksum_bytes_written"] == 6 * 64


@pytest.mark.parametrize("threads", [False, True])
def test_checksums_survive_arena_rollover_between_input_and_gradient(
        tmp_path, monkeypatch, threads):
    # One tensor envelope fits an arena. Staging G must flush its X, and
    # staging the next X must flush the preceding G's checksum slot.
    with _captured(tmp_path, monkeypatch, threads=threads, arena_blocks=1) as session:
        stream = session._open_replay_stream()
        assert stream is not None
        for probe in range(2):
            stream.take((0, probe, 0))
            stream.release()
        assert session.telemetry["checksums_verified"] == 8


# ---- FABLE-2 T7: an rdma scratch tier before the declared root ----------------------------------------------

def test_stage_b_spill_takes_rdma_tiers_fastest_first_and_falls_back_to_its_declared_root(tmp_path, monkeypatch, capsys):
    GB = 10**9
    slow, fast, nvme, root = (tmp_path / name for name in ("slow-ram", "fast-ram", "nvme", "root"))
    declared = [dict(path=str(nvme), bytes_per_second=1.5 * GB),
                dict(path=str(slow), bytes_per_second=6 * GB, rdma=True, max_bytes=1 << 30),
                dict(path=str(fast), bytes_per_second=12 * GB, rdma=True, max_bytes=1 << 16)]
    homes = spill.spill_homes(str(root), 1 << 20, {"PRISMAQUANT_SCRATCH_TIERS": json.dumps(declared)})
    # The local tier is not a home, and an rdma tier never holds more than its declared bytes.
    assert homes == [(str(fast), 1 << 16, True), (str(slow), 1 << 20, True), (str(root), 1 << 20, False)]
    assert spill.spill_homes(str(root), 7, {}) == [(str(root), 7, False)]

    for path in (slow, fast, root):
        path.mkdir()
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps(declared))
    # Each RAM disk is its own NFS-over-RDMA mount, found by the mount ID of the open directory; all else is ext4.
    table = tmp_path / "mountinfo"
    table.write_text("1 0 8:1 / / rw - ext4 /dev/root rw\n" + "".join(
        f"9{i} 1 0:9{i} / {path} rw - nfs4 host:/ram rw,proto=rdma\n" for i, path in enumerate((slow, fast))))
    ids = {os.path.realpath(path): 90 + i for i, path in enumerate((slow, fast))}
    monkeypatch.setattr(cache, "MOUNTINFO", table)
    def mount_id(fd):  # of an open directory, or of the unnamed file that the spill made in it
        place = os.readlink(f"/proc/self/fd/{fd}")
        return ids.get(place, ids.get(os.path.dirname(place), 1))
    monkeypatch.setattr(cache, "descriptor_mount_id", mount_id)
    opened, check = [], cache.StageBSpillScratch.require_local_root.__func__
    monkeypatch.setattr(cache.StageBSpillScratch, "require_local_root", classmethod(
        lambda cls, directory, rdma=False: opened.append(Path(directory)) or check(cls, directory, rdma)))
    def block(fd):  # the fast RAM disk reports no STATX_DIOALIGN; the others report a 4 KiB grid
        if opened[-1] == fast:
            raise RuntimeError("Stage B spill root does not support direct I/O (statx reports no STATX_DIOALIGN)")
        return 4096
    monkeypatch.setattr(cache, "_direct_io_block", block)
    geometry = spill.spill_geometry({"a": nn.Linear(8, 8, bias=False)}, [("a",)], pending={"a"}, batch_tokens=[4, 4],
                                    n_probes=2, element_size=2, experts_per_token=None)
    def session():
        with spill.StageBReplaySpill(root=root, max_bytes=1 << 20, geometry=geometry, window_names=[("a",)],
                                     n_probes=2, dtype=torch.bfloat16, device="cpu", threads=False) as live:
            return live._scratch.root
    # The fast tier refuses (no direct I/O), so the next tier in bandwidth order takes the spill.
    assert session() == slow.resolve()
    assert f"[stage-b-spill] skips rdma tier {fast}: Stage B spill root does not support direct I/O" in capsys.readouterr().out
    # No rdma tier accepts: the declared local root serves, and its own refusal is still the spill's error.
    ids.clear()
    assert session() == root.resolve()
    with pytest.raises(ValueError, match="absolute"):
        spill.StageBReplaySpill(root="relative", max_bytes=1 << 20, geometry=geometry, window_names=[("a",)],
                                n_probes=2, dtype=torch.bfloat16, device="cpu", threads=False)
