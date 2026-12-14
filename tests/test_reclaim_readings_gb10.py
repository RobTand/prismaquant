"""What each Stage B reclaimer's frees lower, read on the GB10 (PQ #1383).

Before the capture guard refuses a check, it asks its reclaimers to free
bytes, and then it reads the process again. Each reclaimer is registered with
the readings its frees lower (``CaptureMemoryGuard.add_reclaimer(...,
lowers=...)``): the cgroup's committed bytes, the CUDA caching allocator's
reservation and the host's MemAvailable. The guard asks a reclaimer only for
a refused term that reads one of those. A declaration that names a reading
the frees do not move makes the guard ask a step that cannot help, and one
that leaves out a reading they do move makes it skip a step that could.
prof-2 of #1348 was refused because the render device cache's frees counted
against a cgroup shortfall, and on the GB10 a CUDA allocation is not charged
to the memcg.

This test frees about a gigabyte through each reclaimer that the Stage B
replay registers (``joint_statistics_replay.register_replay_reclaimers``).
It reads all three before and after each free, and holds each declaration to
what moved:

- the render stream (``io_engine.ReadStream.reclaim``): renders read ahead
  into sealed memfds (#1315);
- the render device cache (``RetainedRenderDeviceCache.reclaim``): CUDA
  allocations;
- the spill replay (``StageBReplaySpill.reclaim_replay``): chunks read ahead
  into pinned host buffers, with the caching host allocator's idle blocks
  handed back. On the GB10 these are shmem charged to the cgroup.

The readings after a free are taken at once, as the guard takes them. A
reading moved when it moved by more than half of what was freed, the
midpoint between "all of it" and "none of it". The cgroup reading is also
held to the grain the kernel keeps it to: the render stream's and the spill
replay's drops must be the freed pages, and the device cache's must be none.
MemAvailable is the whole host's reading, and other processes move it too, so
it is held only to the midpoint.

The host reading has a second source. A freed page can park on the kernel's
per-CPU free lists, which MemAvailable does not count until the kernel trims
them, so the same free reads as +755 MB at once on one run and as -1 MB on the
next (#1431: both were measured). Those pages are free memory the host can
allocate, so the host reading is the guard's own: MemAvailable plus the
per-CPU list pages (``io_spans.host_memory``), and the probe takes its rise. Each line also records both host readings
again two seconds later, held to nothing: they say where freed pages went.

It needs CUDA and its own cgroup. A run that hides every GPU on purpose sets
``CUDA_VISIBLE_DEVICES`` to the empty string, as CI and PrismaBuild's CPU-only
shards do. That run declares that no GB10 is present, so the probe skips and
says why. Anywhere else, a missing CUDA device or cgroup fails the probe
rather than skipping it: a skipped probe certifies nothing. Each reading is
printed as one ``reclaim-reading`` JSON line, so a run with ``-s`` is the
receipt.

A passing run also keeps its evidence (PQ #3352). Each case writes one
``reclaim_evidence_<case>.json`` (``reclaim_evidence.evidence_dir`` says
where) before it asserts anything. The record holds the device that torch
reports, the kernel driver's version line, the cgroup and its processes, the
readings, the payload and the device allocator's bytes. A case then fails
unless its record qualifies: the device is a GB10, and the cgroup and the
device allocator account for the host's rise. A host rise that they do not
account for is another process's, so it is not evidence of this reclaimer.
"""
from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prismaquant import io_engine, io_spans
from prismaquant import joint_replay_spill as spill_mod
from prismaquant import joint_statistics_replay as replay
from prismaquant import memory_management as mm

from cgroup_readings import READING_GRAIN, committed, own_cgroup, pages, quiet, renders
from reclaim_evidence import evidence, evidence_dir, write_evidence

pytestmark = pytest.mark.own_cgroup

#: A 32 MiB BF16 render; 32 of them are the gigabyte each reclaimer holds.
SHAPE = (4096, 4096)
COUNT = 32
PER_GROUP = 8
#: Freed by each reclaim: three quarters of what is held, so a reclaimer
#: that frees farthest first leaves some of its values behind.
FREED_FRACTION = (3, 4)
#: How long after a free the host readings are taken again: two of the
#: kernel's vmstat intervals, in which it trims the per-CPU lists.
SETTLE_SECONDS = 2.0


@pytest.fixture(autouse=True)
def _no_residency_map(monkeypatch):
    monkeypatch.delenv("PRISMAQUANT_STAGED_MANIFEST", raising=False)


@pytest.fixture
def device():
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("CUDA_VISIBLE_DEVICES is empty: this run hides every GPU, so "
                    "there are no GB10 CUDA allocations to probe")
    assert torch.cuda.is_available(), "this probe measures the GB10's CUDA allocations"
    return torch.device("cuda")


def _host():
    """The guard's host reading; the per-CPU pages inside it, for diagnosis."""
    host = mm._host_memory_info()
    assert host is not None, "MemAvailable is unreadable"
    return {"available": host[0], "per_cpu_free": io_spans.per_cpu_free_bytes()}


def _reading(scope, device):
    """The guard's three readings, in its order, with the rest of the cgroup's."""
    torch.cuda.synchronize(device)
    reading = committed(scope)
    reading["reserved"] = int(torch.cuda.memory_reserved(device))
    reading["allocated"] = int(torch.cuda.memory_allocated(device))
    reading.update(_host())
    return reading


def _identity(scope, device):
    """The device, the driver and the cgroup that a case is read on, taken before its first reading."""
    properties = torch.cuda.get_device_properties(device)
    try:  # the NVIDIA kernel driver's own version line; a record without it does not qualify
        driver = Path("/proc/driver/nvidia/version").read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        driver = None
    return dict(
        device=dict(name=torch.cuda.get_device_name(device),
                    capability=list(torch.cuda.get_device_capability(device)),
                    total_memory=properties.total_memory, uuid=str(getattr(properties, "uuid", "")),
                    integrated=getattr(properties, "is_integrated", None),
                    torch=str(torch.__version__), cuda=torch.version.cuda, driver_version=driver),
        cgroup=dict(scope=str(scope), pid=os.getpid(),
                    pids=[int(pid) for pid in (scope / "cgroup.procs").read_text().split()]))


def _retained(tmp_path, case, identity, before, after, settled, freed, declared):
    """Keep the case's evidence before anything is asserted on it; why it does not qualify."""
    record = evidence(case, before=before, after=after, settled=dict(settled, seconds=SETTLE_SECONDS),
                      freed=freed, declared=declared, grain=READING_GRAIN, **identity)
    print("reclaim-evidence " + str(write_evidence(evidence_dir(tmp_path), record)))
    return record["unqualified"]


def _settled():
    time.sleep(SETTLE_SECONDS)
    return _host()


def _moved(name, before, after, settled, freed):
    """Which readings the free lowered, each by more than half of ``freed``."""
    drops = {"committed": before["committed"] - after["committed"],
             "reserved": before["reserved"] - after["reserved"],
             "available": after["available"] - before["available"]}
    lowered = frozenset(reading for reading, drop in drops.items() if 2 * drop > freed)
    print("reclaim-reading " + json.dumps(dict(
        reclaimer=name, freed_bytes=freed, drops=drops, lowered=sorted(lowered),
        per_cpu_free_rise=after["per_cpu_free"] - before["per_cpu_free"],
        settled=dict(available_rise=settled["available"] - before["available"],
                     per_cpu_free_rise=settled["per_cpu_free"] - before["per_cpu_free"],
                     seconds=SETTLE_SECONDS),
        before=before, after=after, reading_grain_bytes=READING_GRAIN), sort_keys=True))
    return drops, lowered


def _freed(total):
    return total * FREED_FRACTION[0] // FREED_FRACTION[1]


def test_a_render_stream_reclaim_lowers_what_it_declares(tmp_path, device):
    scope = own_cgroup()
    identity = _identity(scope, device)
    cache, keys, each = renders(tmp_path, COUNT, SHAPE)
    entries = [entry for group in range(COUNT // PER_GROUP)
               for entry in cache.retained_read_entries(
                   keys[group * PER_GROUP:(group + 1) * PER_GROUP], group=group)]
    budget = io_engine.FixedBudget(buffer_bytes=PER_GROUP * each, headroom=1 << 40)
    with io_engine.read_stream(entries, budget=budget) as stream:
        assert quiet(stream) == COUNT * each
        with stream.paused():
            before = _reading(scope, device)
            freed = stream.reclaim(_freed(COUNT * each))
            after = _reading(scope, device)
            settled = _settled()
    unqualified = _retained(tmp_path, "render_stream", identity, before, after, settled, freed,
                            replay.RENDER_STREAM_RECLAIM_LOWERS)
    dropped = freed // each
    assert freed == dropped * each > 0
    drops, lowered = _moved("render_stream", before, after, settled, freed)
    # The freed memfds' pages, to within the cgroup reading's grain.
    assert freed - READING_GRAIN <= drops["committed"] <= dropped * pages(each) + READING_GRAIN
    assert drops["reserved"] == 0
    assert lowered == replay.RENDER_STREAM_RECLAIM_LOWERS
    assert not unqualified, unqualified


def test_a_render_device_cache_reclaim_lowers_what_it_declares(tmp_path, device):
    scope = own_cgroup()
    identity = _identity(scope, device)
    source = torch.zeros(SHAPE, dtype=torch.float32, device=device)
    rendered = torch.ones(SHAPE, dtype=torch.bfloat16)
    each = rendered.numel() * rendered.element_size()
    cache = replay.RetainedRenderDeviceCache(lambda: 1 << 40)
    for index in range(COUNT):
        cache.delta(("unit", index), rendered, source, keep=True)
    assert cache.bytes_held == COUNT * each
    # The deltas' blocks go back to the device, so the reservation left is
    # the kept renders and the source.
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before = _reading(scope, device)
    freed = cache.reclaim(_freed(COUNT * each))
    after = _reading(scope, device)
    settled = _settled()
    unqualified = _retained(tmp_path, "render_cache", identity, before, after, settled, freed,
                            replay.RENDER_CACHE_RECLAIM_LOWERS)
    assert freed == _freed(COUNT * each)
    drops, lowered = _moved("render_cache", before, after, settled, freed)
    # None of it was charged to the memcg.
    assert abs(drops["committed"]) <= READING_GRAIN
    assert lowered == replay.RENDER_CACHE_RECLAIM_LOWERS
    assert not unqualified, unqualified


def test_a_spill_replay_reclaim_lowers_what_it_declares(tmp_path, device):
    scope = own_cgroup()
    identity = _identity(scope, device)
    block = spill_mod.SPILL_SEAL_BLOCK_BYTES
    read_bytes = spill_mod.READ_BYTES - block
    held = spill_mod._host_buffer_bytes(read_bytes, block, True)
    count = (COUNT * 32 << 20) // held

    def read_chunk(index):
        # The spill's own reader: a new pinned buffer, filled.
        buffer = spill_mod._aligned_buffer(read_bytes, block, True)
        buffer.fill_(index % 251)
        return buffer, (read_bytes,)

    entries = [io_engine.ReadEntry(
        key=("chunk", index), path=None, size=read_bytes, limit=read_bytes,
        held_bytes=held, expected_sha256=None, decoder=None, group=("chunk", index),
        reader=partial(read_chunk, index)) for index in range(count)]
    budget = io_engine.FixedBudget(buffer_bytes=held, headroom=1 << 40)
    with io_engine.read_stream(entries, budget=budget) as stream:
        quiet(stream)
        assert stream.held_bytes() == count * held
        # The replay's reclaimer, on a spill that holds only this stream.
        spill = SimpleNamespace(_replay_stream=stream, _cuda=True,
                                telemetry={"replay_reclaims": 0, "replay_reclaimed_bytes": 0})
        with stream.paused():
            before = _reading(scope, device)
            freed = spill_mod.StageBReplaySpill.reclaim_replay(spill, _freed(count * held))
            after = _reading(scope, device)
            settled = _settled()
    unqualified = _retained(tmp_path, "spill_replay", identity, before, after, settled, freed,
                            replay.SPILL_REPLAY_RECLAIM_LOWERS)
    assert freed >= _freed(count * held)
    drops, lowered = _moved("spill_replay", before, after, settled, freed)
    # The pinned buffers' pages, to within the cgroup reading's grain.
    assert freed - READING_GRAIN <= drops["committed"] <= freed + READING_GRAIN
    assert drops["reserved"] == 0
    assert lowered == replay.SPILL_REPLAY_RECLAIM_LOWERS
    assert not unqualified, unqualified
