"""Capability comes from the device. Scratch tiers follow bandwidth, never host names."""
import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from prismaquant import hardware_tiers, perturbed_x_cache
from prismaquant.hardware_tiers import Capability, capability, planes, scratch_tiers

GB = 10**9


@pytest.mark.parametrize("integrated", [True, False])
def test_capability_reads_unified_memory_from_the_device(monkeypatch, integrated):
    from prismaquant import memory_management as mm
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(total_memory=8 << 30, is_integrated=integrated))
    # T1: no environment setting states the opposite of the device, and the memory guard reads the same fact.
    monkeypatch.setenv("PRISMAQUANT_UMA_MEMORY_INFO", "cuda" if integrated else "host")
    assert capability("cuda") == Capability("cuda", integrated, 8 << 30)
    assert mm._use_host_available_for_uma(torch.device("cuda")) is mm._use_host_available_for_uma() is integrated
    assert capability("cpu")[:2] == ("cpu", True)


@pytest.mark.parametrize("cap, declared, order", [
    # GB10, Apple silicon, Strix Halo: one pool, so host RAM is not a tier. RDMA RAM disk before local NVMe.
    (Capability("cuda", True, 128 * GB), [("/nvme", 1.5), ("/rdma-ram", 12.5)], ["device", "/rdma-ram", "/nvme"]),
    (Capability("mps", True, 128 * GB), [("/nvme", 6)], ["device", "/nvme"]),
    # 8 GB 4070 to H100: pinned host RAM, then the NVMe drives fastest first.
    (Capability("cuda", False, 8 * GB), [("/nvme1", 3), ("/nvme0", 7)], ["device", "pinned", "/nvme0", "/nvme1"]),
])
def test_tiers_follow_declared_bandwidth(cap, declared, order):
    tiers = scratch_tiers(cap, [dict(path=p, bytes_per_second=rate * GB) for p, rate in declared],
                          fits=None)
    assert [tier.name for tier in tiers] == order


def mount_table(monkeypatch, tmp_path, mounts):
    """Each directory of ``mounts`` is its own mount ``(fstype, options)``; every other directory is on ext4."""
    rows = ["1 0 8:1 / / rw - ext4 /dev/root rw"]
    rows += [f"{100 + i} 1 0:{100 + i} / {path} rw,relatime - {fstype} host:/src {options}"
             for i, (path, (fstype, options)) in enumerate(mounts.items())]
    table = tmp_path / "mountinfo"
    table.write_text("\n".join(rows) + "\n")
    ids = {os.path.realpath(path): 100 + i for i, path in enumerate(mounts)}
    monkeypatch.setattr(perturbed_x_cache, "MOUNTINFO", table)
    def mount_id(fd):  # of an open directory, or of the unnamed file that a store made in it
        place = os.readlink(f"/proc/self/fd/{fd}")
        return ids.get(place, ids.get(os.path.dirname(place), 1))
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", mount_id)


def no_device(cpu_bytes, device_bytes):
    """A guard that refuses each device plane and admits the host bytes of a directory's staging buffers."""
    return not device_bytes


def fake_disk_usage(monkeypatch, disks):
    """Track ``shutil.disk_usage`` as each ``ExactCotangentScratch`` preallocates on open and frees on close."""
    state = {str(path): spec if isinstance(spec, list) else list(spec) for path, spec in disks.items()}
    monkeypatch.setattr(hardware_tiers.shutil, "disk_usage",
                        lambda p: SimpleNamespace(free=state[str(p)][0], total=state[str(p)][1]))
    real = perturbed_x_cache.ExactCotangentScratch

    def scratch(records, *, directory, **kwargs):
        store = real(records, directory=directory, **kwargs)
        key, size, real_close, closed = str(directory), store.tensor_bytes, store.close, False
        assert os.fstat(store._file.fileno()).st_size == size
        if key in state:
            state[key][0] -= size

            def close():
                nonlocal closed
                try:
                    return real_close()
                finally:
                    if not closed:
                        closed = True
                        state[key][0] += size

            store.close = close
        return store

    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", scratch)
    return state


def record_scratch_homes(monkeypatch):
    homes, real = [], perturbed_x_cache.ExactCotangentScratch
    def scratch(records, *, directory, **kwargs):
        homes.append(directory)
        return real(records, directory=directory, **kwargs)
    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", scratch)
    return homes


@pytest.mark.parametrize("unified", [False, True])
def test_planes_fill_the_fastest_admitting_tier_and_keep_disk_headroom(tmp_path, monkeypatch, unified):
    fast, slow = tmp_path / "fast", tmp_path / "slow"
    fast.mkdir(), slow.mkdir()
    # 10 % of each file system stays free: the fast disk takes 40,000 more bytes.
    fake_disk_usage(monkeypatch, {fast: (60_000, 200_000), slow: (5 * 10**9, 10**10)})
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    homes = record_scratch_homes(monkeypatch)
    # The host holds one pinned plane (32,768 B) and the staging buffers of a directory (at most 24,576 B).
    free, host, pins, real_empty = 4096, 32_768 + 24_576, [], torch.empty
    def empty(*size, pin_memory=False, **kwargs):  # this host has no CUDA to pin with
        pins.append((size, pin_memory))
        return real_empty(*size, **kwargs)
    monkeypatch.setattr(torch, "empty", empty)
    tiers = scratch_tiers(Capability("cuda", unified, 0),
                          [dict(path=str(slow), bytes_per_second=1.5 * GB), dict(path=str(fast), bytes_per_second=12.5 * GB)],
                          fits=lambda cpu_bytes, device_bytes: cpu_bytes <= host and device_bytes <= free)
    one, eight = [(0, 0)], [(0, s) for s in range(8)]
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        a = place("a", (1024,), torch.float32, one)  # 4,096 B: device
        free -= a.slots[0, 0].untyped_storage().nbytes()
        b = place("b", (1024,), torch.float32, eight)  # 32,768 B: pinned below a discrete device, else the fast disk
        if not unified:  # the guard's next reading holds the live pinned slab, as it holds a device slab
            host -= b.slots[0, 0].untyped_storage().nbytes()
        c = place("c", (1024,), torch.float32, eight)
        d = place("d", (1024,), torch.float32, eight)
        with pytest.raises(RuntimeError, match="no scratch tier admits the e plane"):
            place("e", (10**9,), torch.float32, one)
        # The device plane is one allocation from placement on, and an unwritten slot refuses a read.
        assert isinstance(a, hardware_tiers._Slab) and a.slots[0, 0].numel() == 1024
        with pytest.raises(KeyError):
            a[0, 0]
        if unified:
            assert homes == [str(fast), str(slow), str(slow)] and not any(pinned for _, pinned in pins)
        else:
            # T2: one pinned allocation for the plane at placement, and a write is one copy into it.
            assert isinstance(b, hardware_tiers._Slab) and homes == [str(fast), str(slow)]
            assert [size for size, pinned in pins if pinned][0] == ((8, 1024),)
            pins.clear()
            b[0, 1] = torch.arange(1024, dtype=torch.float32)
            assert torch.equal(b[0, 1], torch.arange(1024, dtype=torch.float32)) and not pins
            with pytest.raises(KeyError):
                b[0, 0]
        for plane in (a, c, d):
            value = torch.arange(1024, dtype=torch.float32)
            plane[0, 0] = value
            assert torch.equal(plane[0, 0], value)


def test_live_device_planes_are_charged_once():
    live = []
    def fits(cpu_bytes, device_bytes):
        return device_bytes + sum(slab.slots[0, 0].untyped_storage().nbytes() for slab in live) <= 10
    tiers = scratch_tiers(Capability("cuda", True, 10), [], fits=fits)
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        for size in (3, 6):
            slab = place("plane", (size,), torch.uint8, [(0, 0)])
            assert slab.slots[0, 0].numel() == size
            live.append(slab)
        with pytest.raises(RuntimeError, match="no scratch tier"):
            place("overflow", (2,), torch.uint8, [(0, 0)])


def test_slab_limits_count_each_allocation_and_spill_only_the_excess(tmp_path, monkeypatch):
    # One CPU worker. Meta slabs model 256 MiB without committing the bytes.
    mount_table(monkeypatch, tmp_path, {})
    fake_disk_usage(monkeypatch, {tmp_path: (1 << 20, 1 << 20)})
    tiers = scratch_tiers(Capability("cuda", True, 0), [dict(path=str(tmp_path))],
                          fits=lambda **_: True, device_max_bytes=256 << 20)
    with ExitStack() as scope:
        place = planes(tiers, scope, "meta")
        assert isinstance(place("first", ((256 << 20) - 4096,), torch.uint8, [(0, 0)]), hardware_tiers._Slab)
        assert isinstance(place("excess", (8192,), torch.uint8, [(0, 0)]), hardware_tiers._Disk)
        assert isinstance(place("last", (4096,), torch.uint8, [(0, 0)]), hardware_tiers._Slab)
        assert isinstance(place("full", (4096,), torch.uint8, [(0, 0)]), hardware_tiers._Disk)


def test_pinned_ceiling_counts_the_rounded_size_of_each_slab(monkeypatch):
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory, **kw: empty(*a, **kw))
    tier = hardware_tiers.Tier("pinned", 1, lambda _: True, max_bytes=16)
    with ExitStack() as scope:
        place = planes([tier], scope, "cpu")
        for size in (5, 7):  # Two 8-byte allocations, with 12 bytes of data.
            assert place("fits", (size,), torch.uint8, [(0, 0)]).slots[0, 0].numel() == size
        with pytest.raises(RuntimeError, match="no scratch tier"):
            place("full", (1,), torch.uint8, [(0, 0)])


def test_preallocated_disk_planes_charge_live_free_once_and_keep_max_bytes(tmp_path, monkeypatch):
    # #6488: ExactCotangentScratch runs posix_fallocate at open, so live disk_usage.free already reflects
    # earlier planes; open_on must not add placed[i] again to the live free-space check, while still
    # enforcing cumulative max_bytes across planes on the tier.
    nvme, rdma, stripe_a, stripe_bad = (tmp_path / name for name in ("nvme", "rdma", "a", "bad"))
    for path in (nvme, rdma, stripe_a, stripe_bad):
        path.mkdir()
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    mount_table(monkeypatch, tmp_path, {
        rdma: ("nfs4", "rw,vers=4.2,proto=rdma,nconnect=16"),
        stripe_bad: ("tmpfs", "rw"),
    })
    p1_keys, p2_keys, one_key = [(0, i) for i in range(4)], [(0, i) for i in range(10)], [(0, 0)]
    p1, p2 = 4 * 4096, 10 * 4096  # 16,384 B and 40,960 B (mirrors 128 GiB + 320 GiB)
    shared = [10_000 + p1, 100_000]
    state = fake_disk_usage(monkeypatch, {
        nvme: (0, 100_000), rdma: (10_000_000, 10_000_000), stripe_a: shared, stripe_bad: shared,
    })

    # Exact headroom boundary: reserve = 10,000; free_after_p1 - reserve = 40,960 (< p1 + p2 = 57,344).
    for free_0, fits_second in ((10_000 + p1 + p2, True), (10_000 + p1 + p2 - 1, False)):
        state[str(nvme)][:] = [free_0, 100_000]
        tiers = scratch_tiers(Capability("cuda", True, 0), [dict(path=str(nvme), max_bytes=80_000)], fits=no_device)
        with ExitStack() as scope:
            place = planes(tiers, scope, "cpu")
            assert isinstance(place("cotangent", (1024,), torch.float32, p1_keys), hardware_tiers._Disk)
            assert state[str(nvme)][0] == free_0 - p1
            if fits_second:
                assert isinstance(place("boundary", (1024,), torch.float32, p2_keys), hardware_tiers._Disk)
                assert state[str(nvme)][0] == 10_000
                # Another 4,096 B fits max_bytes (61,440 <= 80,000) but violates 10 % headroom.
                with pytest.raises(RuntimeError, match="no scratch tier admits the extra plane"):
                    place("extra", (1024,), torch.float32, one_key)
            else:
                with pytest.raises(RuntimeError, match="no scratch tier admits the boundary plane"):
                    place("boundary", (1024,), torch.float32, p2_keys)
        assert state[str(nvme)][0] == free_0

    # Cumulative max_bytes stays enforced even when live free space is huge, and direct 1-arg admits checks it.
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(rdma), bytes_per_second=12 * GB, max_bytes=50_000, rdma=True)],
                          fits=no_device)
    assert tiers[1].admits(50_000) and not tiers[1].admits(50_001)
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        assert isinstance(place("first", (1024,), torch.float32, p1_keys), hardware_tiers._Disk)
        with pytest.raises(RuntimeError, match="no scratch tier admits the over-cap plane"):
            place("over-cap", (1024,), torch.float32, p2_keys)  # 40,960 <= 50,000 alone, 57,344 > 50,000 total
        assert isinstance(place("within-cap", (1024,), torch.float32, [(0, i) for i in range(8)]), hardware_tiers._Disk)
    assert state[str(rdma)][0] == 10_000_000

    # NaN max_bytes fails closed even with ample free space.
    state[str(nvme)][:] = [10_000_000, 10_000_000]
    nan_tiers = scratch_tiers(Capability("cuda", True, 0), [dict(path=str(nvme), max_bytes=float("nan"))], fits=no_device)
    with ExitStack() as scope, pytest.raises(RuntimeError, match="no scratch tier admits the nan plane"):
        planes(nan_tiers, scope, "cpu")("nan", (1024,), torch.float32, one_key)

    # Failed stripe rollback frees member a and leaves placed[a] == 0 so single-member retry fits exactly.
    homes = record_scratch_homes(monkeypatch)
    stripe_tiers = scratch_tiers(Capability("cuda", True, 0), [
        dict(path=str(stripe_a), bytes_per_second=3 * GB, max_bytes=p1),
        dict(path=str(stripe_bad), bytes_per_second=3 * GB, max_bytes=p1),
    ], fits=no_device)
    with ExitStack() as scope:
        plane = planes(stripe_tiers, scope, "cpu")("striped", (1024,), torch.float32, p1_keys)
        assert isinstance(plane, hardware_tiers._Disk) and shared[0] == 10_000
        assert homes == [str(stripe_a), str(stripe_bad), str(stripe_a)]
    assert shared[0] == 10_000 + p1


@pytest.mark.parametrize("host, home", [(0, "device"), (4000, "disk")])
def test_a_memory_plane_is_charged_beside_the_host_and_device_demand(tmp_path, monkeypatch, host, home):
    # GB10 2026-12-08: a device plane admitted beside the device demand only left no room for the host demand
    # that the same pool serves, and the guard refused 17 min later. Here one 22,000-byte pool serves both sides,
    # and it holds the three staging buffers of the directory (13,824 B) beside the demand.
    homes = record_scratch_homes(monkeypatch)
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    tiers = scratch_tiers(Capability("cuda", True, 0), [dict(path=str(tmp_path))],
                          fits=lambda cpu_bytes, device_bytes: cpu_bytes + device_bytes <= 22_000, beside=(4000, host))
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("cotangent", (1024,), torch.float32, [(0, s) for s in range(4)])  # 16,384 B
        assert isinstance(plane, hardware_tiers._Slab) == (home == "device")
        assert homes == ([str(tmp_path)] if home == "disk" else [])


def test_rdma_tier_declares_its_byte_cap():
    with pytest.raises(ValueError, match="an rdma tier declares max_bytes"):
        scratch_tiers(Capability("cuda", True, 0), [dict(path="/ram/spill", bytes_per_second=12.5 * GB, rdma=True)],
                      fits=None)


def test_declared_rdma_ram_disk_is_capped_buffered_without_o_direct_and_fails_over_to_nvme(tmp_path, monkeypatch):
    import errno
    import fcntl
    import os

    ram, nvme = tmp_path / "ram", tmp_path / "nvme"
    ram.mkdir(), nvme.mkdir()
    mount_table(monkeypatch, tmp_path, {ram: ("nfs4", "rw,vers=4.2,proto=rdma,nconnect=16")})
    records = [dict(name="cotangent-0-0", dtype="float32", shape=[2048], tensor_bytes=8192)]
    with pytest.raises(ValueError, match="local disk, or for a tier declared rdma an NFS mount over RDMA"):
        perturbed_x_cache.ExactCotangentScratch(records, directory=str(ram), max_bytes=8192)
    with pytest.raises(ValueError, match="local disk, or for a tier declared rdma an NFS mount over RDMA"):
        perturbed_x_cache.ExactCotangentScratch(records, directory=str(nvme), max_bytes=8192, rdma=True)
    # The RAM disk refuses O_DIRECT. The store keeps the synced, page-dropping buffered path.
    real_fcntl, refused = fcntl.fcntl, []
    def no_direct(fd, command, *args):
        if command == fcntl.F_SETFL and args[0] & os.O_DIRECT:
            refused.append(fd)
            raise OSError(errno.EINVAL, "O_DIRECT")
        return real_fcntl(fd, command, *args)
    monkeypatch.setattr(fcntl, "fcntl", no_direct)
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    homes = record_scratch_homes(monkeypatch)
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(nvme), bytes_per_second=1.5 * GB),
                           dict(path=str(ram), bytes_per_second=12.5 * GB, max_bytes=8192, rdma=True)],
                          fits=no_device)
    assert [tier.name for tier in tiers] == ["device", str(ram), str(nvme)]
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        boundary = place("boundary", (2048,), torch.float32, [(0, 0)])  # 8,192 B: the RAM disk is full
        cotangent = place("cotangent", (1024,), torch.float32, [(0, 0)])  # over its cap: local NVMe
        assert homes == [str(ram), str(nvme)] and refused and boundary.store._direct is None
        for plane, size in ((boundary, 2048), (cotangent, 1024)):
            value = torch.arange(size, dtype=torch.float32) - 7.5
            plane[0, 0] = value
            assert torch.equal(plane[0, 0], value)


def test_a_refused_tier_falls_through_and_einval_on_data_calls_leaves_o_direct(tmp_path, monkeypatch):
    import errno
    import os

    tmpfs, nvme = tmp_path / "tmpfs", tmp_path / "nvme"
    tmpfs.mkdir(), nvme.mkdir()
    mount_table(monkeypatch, tmp_path, {tmpfs: ("tmpfs", "rw")})
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    real_write, refused = os.pwritev, []

    def write_once_einval(fd, buffers, offset):
        if not refused:
            refused.append(fd)
            raise OSError(errno.EINVAL, "aligned write refused")
        return real_write(fd, buffers, offset)

    monkeypatch.setattr(os, "pwritev", write_once_einval)
    homes = record_scratch_homes(monkeypatch)
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(tmpfs), bytes_per_second=9 * GB), dict(path=str(nvme), bytes_per_second=1 * GB)],
                          fits=no_device)
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("cotangent", (1024,), torch.float32, [(0, 0)])
        assert homes == [str(tmpfs), str(nvme)] and plane.store._direct is not None
        value = torch.arange(1024, dtype=torch.float32) / 3
        plane[0, 0] = value
        assert refused and plane.store._direct is None and torch.equal(plane[0, 0], value)


def test_an_unreadable_tier_falls_through_and_a_sibling_fallback_keeps_each_call_whole(tmp_path, monkeypatch):
    import errno
    from prismaquant.perturbed_x_cache import ExactCotangentScratch

    nvme = tmp_path / "nvme"
    nvme.mkdir()
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(tmp_path / "unmounted"), bytes_per_second=9 * GB),
                           dict(path=str(nvme), bytes_per_second=1 * GB)],
                          fits=no_device)
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("cotangent", (1024,), torch.float32, [(0, 0)])
        store = plane.store
        assert store._direct is not None
        # A sibling worker leaves O_DIRECT while this call is between its mode check and its buffer.
        buffer = ExactCotangentScratch._device_buffer
        def sibling_falls_back(self, tensor, size, direct):
            self._buffered(OSError(errno.EINVAL, "sibling"))
            return buffer(self, tensor, size, direct)
        monkeypatch.setattr(ExactCotangentScratch, "_device_buffer", sibling_falls_back)
        value = torch.arange(1024, dtype=torch.float32) + 0.5
        plane[0, 0] = value
        assert store._direct is None and torch.equal(plane[0, 0], value)


def test_two_or_more_tiers_each_declare_a_positive_rate():
    cap = Capability("cuda", True, 0)
    for rates in ((None, 3 * GB), (3 * GB, 0), (None, None), (3 * GB, -1)):
        declared = [dict(path=f"/nvme{i}", **({} if rate is None else dict(bytes_per_second=rate)))
                    for i, rate in enumerate(rates)]
        with pytest.raises(ValueError, match="each of several tiers declares a positive bytes_per_second"):
            scratch_tiers(cap, declared, fits=None)  # T5: an undeclared rate would keep the listed order
    assert [t.name for t in scratch_tiers(cap, [dict(path="/nvme0")], fits=None)] == ["device", "/nvme0"]


def disk_tiers(monkeypatch, *paths, unified=True, host=float("inf")):
    """Tiers whose guard refuses each device plane and admits ``host`` bytes of host memory."""
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    return scratch_tiers(Capability("cuda", unified, 0), [dict(path=str(path), bytes_per_second=rate * GB) for path, rate in paths],
                         fits=lambda cpu_bytes, device_bytes: not device_bytes and cpu_bytes <= host)


def test_directories_of_equal_bandwidth_stripe_a_plane_slot_by_slot(tmp_path, monkeypatch, capsys):
    a, b, slow, tmpfs = (tmp_path / name for name in ("a", "b", "slow", "tmpfs"))
    for path in (a, b, slow, tmpfs):
        path.mkdir()
    homes, keys = record_scratch_homes(monkeypatch), [(0, s) for s in range(5)]
    values = {key: torch.arange(1024, dtype=torch.float32) + key[1] for key in keys}
    with ExitStack() as scope:
        plane = planes(disk_tiers(monkeypatch, (slow, 1), (a, 3), (b, 3)), scope, "cpu")("x", (1024,), torch.float32, keys)
        # T6: slot j is on drive j % 2, so two drives of 3 GB/s serve one plane at 6 GB/s; the slower drive has none.
        assert isinstance(plane, hardware_tiers._Stripe) and homes == [str(a), str(b)]
        assert [list(member.store) for member in dict.fromkeys(plane.home.values())] == [keys[0::2], keys[1::2]]
        for key, value in values.items():
            plane[key] = value
        assert all(torch.equal(plane[key], value) for key, value in values.items())
        out = capsys.readouterr().out
        assert f"x plane: 12288 bytes on tier {a} (direct I/O)" in out and f"x plane: 8192 bytes on tier {b} (direct I/O)" in out
        # One slot has one home. A member that refuses leaves the plane whole on the other.
        one = planes(disk_tiers(monkeypatch, (a, 3), (b, 3)), scope, "cpu")("one", (1024,), torch.float32, keys[:1])
        mount_table(monkeypatch, tmp_path, {tmpfs: ("tmpfs", "rw")})
        del homes[:]
        rest = planes(disk_tiers(monkeypatch, (a, 3), (tmpfs, 3), (b, 3)), scope, "cpu")("rest", (1024,), torch.float32, keys)
        assert isinstance(one, hardware_tiers._Disk) and isinstance(rest, hardware_tiers._Stripe)
        assert homes == [str(a), str(tmpfs), str(a), str(b)] and f"rest plane skips tier {tmpfs}" in capsys.readouterr().out
        rest[0, 4] = values[0, 4]
        assert torch.equal(rest[0, 4], values[0, 4])


def unpinned_buffers(monkeypatch):
    """The ``pinned`` flag of each aligned buffer that the store makes; this host has no CUDA to pin with."""
    made, real = [], perturbed_x_cache._aligned_buffer
    def aligned(nbytes, block, pinned):
        made.append(pinned)
        return real(nbytes, block, False)
    monkeypatch.setattr(perturbed_x_cache, "_aligned_buffer", aligned)
    return made


@pytest.mark.parametrize("unified", [True, False])
def test_a_disk_plane_moves_its_slots_through_staging_buffers_that_it_keeps(tmp_path, monkeypatch, capsys, unified):
    made, keys = unpinned_buffers(monkeypatch), [(0, s) for s in range(8)]
    with ExitStack() as scope:
        # A plane of 32,768 B is over the host's 24,576 B, so below a discrete device it goes to the directory.
        plane = planes(disk_tiers(monkeypatch, (tmp_path, 3), unified=unified, host=24_576), scope, "cpu")(
            "x", (1024,), torch.float32, keys)
        # The plane makes its three buffers at placement: pinned below a discrete device, never on unified memory.
        assert made == [not unified] * 3 and len(plane.free) == 3
        for key in keys:
            plane[key] = torch.full((1024,), float(key[1]))
        for _ in range(3):
            assert [float(plane[key][7]) for key in keys] == [float(s) for s in range(8)]
        # T3: eight writes and 24 reads made no buffer and took no bounce buffer.
        assert len(made) == 3 and plane.store._bounce is None and plane.store.io_mode == "direct"
        held = [plane[0, s] for s in range(3)]  # a tensor that lives keeps its buffer
        assert len({tensor.data_ptr() for tensor in held}) == 3 and not plane.free and len(made) == 3
        # With each kept buffer in use, a call takes a pageable buffer for that call only.
        extra = plane[0, 3]
        plane[0, 4] = torch.full((1024,), 9.0)
        assert made[3:] == [False, False] and [float(tensor[0]) for tensor in (*held, extra)] == [0.0, 1.0, 2.0, 3.0]
        view = held[0][5:]  # the buffer returns when the last tensor on its bytes dies, not when the first name does
        address = held[0].data_ptr()
        del held[0]
        assert not plane.free and float(view[0]) == 0.0
        del view, held, extra
        assert address in {stage.data_ptr() for stage in plane.free} and len(plane.free) == 3  # the extra buffer is not kept
        assert float(plane[0, 4][0]) == 9.0 and len(made) == 5
        with pytest.raises(ValueError, match="changed shape/dtype"):
            plane[0, 0] = torch.zeros(1)  # copy_ would broadcast it
        with pytest.raises(ValueError, match="changed shape/dtype"):
            plane[0, 0] = torch.zeros(1024, dtype=torch.float64)
    assert f"x plane: 32768 bytes on tier {tmp_path} (direct I/O)" in capsys.readouterr().out


@pytest.mark.parametrize("unified, staging", [(True, 3 * (4096 + 512)), (False, 3 * 8192)])
def test_the_host_guard_admits_the_staging_buffers_of_a_directory_before_placement(tmp_path, monkeypatch, capsys, unified, staging):
    # Astra R1 P1-1: the buffers were made on demand, and no guard was asked for them. Below a discrete device a
    # pinned request of 4,608 B (the slot and one grid block) holds 8,192 B.
    made, keys = unpinned_buffers(monkeypatch), [(0, s) for s in range(8)]
    with ExitStack() as scope:
        with pytest.raises(RuntimeError, match="no scratch tier admits the x plane"):
            planes(disk_tiers(monkeypatch, (tmp_path, 3), unified=unified, host=staging - 1), scope, "cpu")(
                "x", (1024,), torch.float32, keys)
        assert made == [] and f"the host refuses 3 staging buffers ({staging} bytes)" in capsys.readouterr().out
        plane = planes(disk_tiers(monkeypatch, (tmp_path, 3), unified=unified, host=staging), scope, "cpu")(
            "x", (1024,), torch.float32, keys)
        assert isinstance(plane, hardware_tiers._Disk) and made == [not unified] * 3
        # A plane of one slot serves one read and one write: it keeps two buffers. ``stages`` sets the number.
        assert len(planes(disk_tiers(monkeypatch, (tmp_path, 3)), scope, "cpu")("y", (1024,), torch.float32, keys[:1]).free) == 2
        assert len(planes(disk_tiers(monkeypatch, (tmp_path, 3)), scope, "cpu", stages=6)("z", (1024,), torch.float32, keys).free) == 6


def test_a_pinned_plane_is_charged_the_power_of_two_that_its_request_holds(monkeypatch):
    # Astra R1 P1-1: a 5 GiB pinned slab passed a 6 GiB host guard, and its one pinned request held 8 GiB.
    gib, requests, real_empty = 1 << 30, [], torch.empty
    def empty(size, pin_memory=False, **kwargs):
        requests.append((size[0] * size[1], pin_memory))
        return real_empty((size[0], 1), **kwargs)
    monkeypatch.setattr(torch, "empty", empty)
    tiers = scratch_tiers(Capability("cuda", False, 0), [], fits=lambda cpu_bytes, device_bytes: not device_bytes and cpu_bytes <= 6 * gib)
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        with pytest.raises(RuntimeError, match="no scratch tier admits the five plane"):
            place("five", (gib,), torch.uint8, [(0, s) for s in range(5)])
        assert requests == []
        assert isinstance(place("four", (gib,), torch.uint8, [(0, s) for s in range(4)]), hardware_tiers._Slab)
        assert requests == [(4 * gib, True)]  # a power of two holds what it asks for


def test_concurrent_slots_of_a_disk_plane_each_hold_their_own_buffer(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    keys = [(0, s) for s in range(32)]
    with ExitStack() as scope, ThreadPoolExecutor(8) as pool:
        plane = planes(disk_tiers(monkeypatch, (tmp_path, 3)), scope, "cpu")("x", (4096,), torch.float32, keys)
        def roll(key):
            for turn in range(20):
                plane[key] = torch.full((4096,), float(key[1] * 100 + turn))
                got = plane[key]
                if not bool((got == key[1] * 100 + turn).all()):
                    return False
            return True
        assert all(pool.map(roll, keys))
        assert len(plane.free) == 3  # the kept buffers are back, and no buffer of one call stayed
