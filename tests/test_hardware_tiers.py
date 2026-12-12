"""Capability comes from the device. Scratch tiers follow bandwidth, never host names."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from prismaquant import hardware_tiers, perturbed_x_cache
from prismaquant.hardware_tiers import Capability, capability, planes, scratch_tiers

GB = 10**9


@pytest.mark.parametrize("integrated", [True, False])
def test_capability_reads_unified_memory_from_the_device(monkeypatch, integrated):
    monkeypatch.delenv("PRISMAQUANT_UMA_MEMORY_INFO", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(total_memory=8 << 30, is_integrated=integrated))
    assert capability("cuda") == Capability("cuda", integrated, 8 << 30)
    # The free-memory override does not change what the device is.
    monkeypatch.setenv("PRISMAQUANT_UMA_MEMORY_INFO", "cuda" if integrated else "host")
    assert capability("cuda") == Capability("cuda", integrated, 8 << 30)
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
    # 10 % of each file system stays free: the fast disk takes 10,000 more bytes.
    disks = {str(fast): (20_000, 100_000), str(slow): (5 * 10**9, 10**10)}
    monkeypatch.setattr(hardware_tiers.shutil, "disk_usage", lambda p: SimpleNamespace(free=disks[p][0], total=disks[p][1]))
    homes = record_scratch_homes(monkeypatch)
    free = 4096
    tiers = scratch_tiers(Capability("cuda", unified, 0),
                          [dict(path=str(slow), bytes_per_second=1.5 * GB), dict(path=str(fast), bytes_per_second=12.5 * GB)],
                          fits=lambda cpu_bytes, device_bytes: cpu_bytes <= 8192 and device_bytes <= free)
    one, two = [(0, 0)], [(0, 0), (0, 1)]
    with ExitStack() as scope:
        place = planes(tiers, scope, "cpu")
        a = place("a", (1024,), torch.float32, one)  # 4,096 B: device
        free -= a.slots[0, 0].untyped_storage().nbytes()
        b = place("b", (1024,), torch.float32, two)  # 8,192 B: pinned below a discrete device, else the fast disk
        c = place("c", (1024,), torch.float32, two)
        d = place("d", (1024,), torch.float32, one)
        with pytest.raises(RuntimeError, match="no scratch tier admits the e plane"):
            place("e", (10**9,), torch.float32, one)
        # The device plane is one allocation from placement on, and an unwritten slot refuses a read.
        assert isinstance(a, hardware_tiers._Slab) and a.slots[0, 0].numel() == 1024
        with pytest.raises(KeyError):
            a[0, 0]
        if unified:
            assert homes == [str(fast), str(slow), str(slow)]
        else:
            assert isinstance(b, hardware_tiers._Pinned) and homes == [str(fast), str(slow)]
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


@pytest.mark.parametrize("host, home", [(0, "device"), (4000, "disk")])
def test_a_memory_plane_is_charged_beside_the_host_and_device_demand(tmp_path, monkeypatch, host, home):
    # GB10 2026-12-08: a device plane admitted beside the device demand only left no room for the host demand
    # that the same pool serves, and the guard refused 17 min later. Here one 12,000-byte pool serves both sides.
    homes = record_scratch_homes(monkeypatch)
    tiers = scratch_tiers(Capability("cuda", True, 0), [dict(path=str(tmp_path))],
                          fits=lambda cpu_bytes, device_bytes: cpu_bytes + device_bytes <= 12_000, beside=(4000, host))
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("cotangent", (1024,), torch.float32, [(0, 0)])  # 4,096 B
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
    mounts = perturbed_x_cache._mountinfo()
    monkeypatch.setattr(perturbed_x_cache, "_mountinfo", lambda: mounts + (
        f"9999 1 0:99 / {ram} rw,relatime - nfs4 host:/ram/spill rw,vers=4.2,proto=rdma,nconnect=16\n"))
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
                          fits=lambda **charge: False)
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
    mounts = perturbed_x_cache._mountinfo()
    monkeypatch.setattr(perturbed_x_cache, "_mountinfo", lambda: mounts + f"9998 1 0:98 / {tmpfs} rw - tmpfs tmpfs rw\n")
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
                          fits=lambda **charge: False)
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
                          fits=lambda **charge: False)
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
