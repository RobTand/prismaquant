"""Campaign tier topology (PQ #6197): UMA rule, bandwidth order, HCA-local NUMA placement, bounded read-ahead."""
import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from prismaquant import campaign_tier_store as store
from prismaquant import hardware_tiers, layer_major
from prismaquant.campaign_tier_store import AsyncDoubleBufferedPrefetcher
from prismaquant.hardware_tiers import Capability, capability, planes, scratch_tiers
from prismaquant.staged_tier_policy import parse_allowed_tiers, staged_tier_policy_test_context

GB = 10**9
WAIT = 60  # a failure bound, never an oracle


# ---- unified memory versus a discrete device ---------------------------------------------------------------

@pytest.mark.parametrize("kind, unified, spills", [("cuda", True, False), ("mps", True, False), ("cuda", False, True)])
def test_host_ram_is_a_spill_tier_only_below_a_discrete_device(kind, unified, spills):
    cap = Capability(kind, unified, 8 * GB)
    assert cap.allow_host_ram_spill is spills
    tiers = scratch_tiers(cap, [dict(path="/nvme", bytes_per_second=GB)], fits=None)
    assert ("pinned" in [t.name for t in tiers]) is spills


def test_a_unified_device_asks_the_guard_for_no_host_tier(tmp_path):
    cap = Capability("cuda", True, 8 * GB)
    calls = []
    def fits(cpu_bytes, device_bytes):
        calls.append(cpu_bytes)
        return device_bytes <= 1024
    tiers = scratch_tiers(cap, [dict(path=str(tmp_path), bytes_per_second=GB)], fits=fits)
    assert [t.name for t in tiers] == ["device", str(tmp_path)]
    assert not tiers[0].admits(4096)
    assert calls == [0]  # only the device tier was asked, and with 0 host bytes charged


def test_a_unified_non_cuda_device_sizes_itself_from_physical_pages_not_proc(monkeypatch):
    # macOS has no /proc/meminfo; an Apple device is unified and its pool is the physical page count.
    import os
    monkeypatch.setattr(os, "sysconf", lambda name: {"SC_PHYS_PAGES": 1000, "SC_PAGE_SIZE": 4096}[name])
    assert capability("cpu") == Capability("cpu", True, 4_096_000)
    assert not capability("cpu").allow_host_ram_spill


# ---- bandwidth order, RDMA absent -----------------------------------------------------------------------

@pytest.mark.parametrize("cap, declared, order", [
    (Capability("cuda", False, 8 * GB), [("/nvme", 1.5), ("/rdma", 11.0)], ["device", "pinned", "/rdma", "/nvme"]),
    (Capability("cuda", True, 128 * GB), [("/nvme", 1.5), ("/rdma", 11.0)], ["device", "/rdma", "/nvme"]),
    (Capability("cuda", True, 128 * GB), [("/nvme", 1.5)], ["device", "/nvme"]),
    (Capability("cuda", False, 8 * GB), [("/nvme1", 0.75), ("/nvme0", 1.5)], ["device", "pinned", "/nvme0", "/nvme1"]),
])
def test_tiers_rank_by_bandwidth(cap, declared, order):
    tiers = scratch_tiers(cap, [dict(path=p, bytes_per_second=r * GB, **(dict(rdma=True, max_bytes=GB) if "rdma" in p else {}))
                                for p, r in declared], fits=None)
    assert [t.name for t in tiers] == order


def test_an_absent_rdma_tier_degrades_to_the_next_tier(tmp_path, capsys):
    nvme = tmp_path / "nvme"
    nvme.mkdir()
    gone = str(tmp_path / "missing-rdma")  # a mount that is not there
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=gone, bytes_per_second=11 * GB, rdma=True, max_bytes=GB),
                           dict(path=str(nvme), bytes_per_second=GB)], fits=lambda **_: False)
    from contextlib import ExitStack
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("a", (16,), torch.float32, [(0, 0)])
        assert isinstance(plane, hardware_tiers._Disk)
        assert plane.store.__class__.__name__ == "ExactCotangentScratch"
    placed = capsys.readouterr().out
    assert f"plane skips tier {gone}" in placed and f"a plane: 64 bytes on tier {nvme}" in placed


# ---- sysfs: HCA to NUMA distance -------------------------------------------------------------------------

def sysfs(tmp_path, matrix, packages, hcas):
    nodes = tmp_path / "devices/system/node"
    for n, row in enumerate(matrix):
        (nodes / f"node{n}").mkdir(parents=True)
        (nodes / f"node{n}/distance").write_text(" ".join(map(str, row)) + "\n")
        (nodes / f"node{n}/cpulist").write_text(f"{n * 8}-{n * 8 + 7}\n")
        (nodes / f"node{n}/meminfo").write_text(f"Node {n} MemTotal: 100 kB\nNode {n} MemFree: 80 kB\n")
        cpu = tmp_path / f"devices/system/cpu/cpu{n * 8}/topology"
        cpu.mkdir(parents=True)
        (cpu / "physical_package_id").write_text(f"{packages[n]}\n")
    for name, node in hcas.items():
        device = tmp_path / f"class/infiniband/{name}/device"
        device.mkdir(parents=True)
        (device / "numa_node").write_text(f"{node}\n")
    return tmp_path


DL380 = [[10, 21, 31, 31], [21, 10, 31, 31], [31, 31, 10, 21], [31, 31, 21, 10]]


def test_snc_hcas_and_distances_are_read_from_sysfs(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"rocep55s0": 0, "rocep134s0": 2})
    assert store.discover_hcas(root) == [store.Hca("rocep134s0", 2), store.Hca("rocep55s0", 0)]
    distances = store.numa_distances(root)
    assert distances[0] == {0: 10, 1: 21, 2: 31, 3: 31}
    sockets = store.node_sockets(root)
    assert sockets == {0: 0, 1: 0, 2: 1, 3: 1}
    # Local node, then the SNC sibling on the same socket, then the other socket.
    assert store.bind_groups(0, distances, sockets) == ((0,), (1,), (2, 3))
    assert store.bind_groups(2, distances, sockets) == ((2,), (3,), (0, 1))


def test_placement_stays_on_the_hca_socket_until_it_overflows(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    groups = store.bind_groups(2, store.numa_distances(root), store.node_sockets(root))
    free = lambda *amounts: dict(enumerate(amounts))  # noqa: E731
    assert store.placement_nodes(groups, 50, free(900, 900, 100, 100)) == (2,)
    assert store.placement_nodes(groups, 150, free(900, 900, 100, 100)) == (2, 3)  # sibling, never a socket hop
    assert store.placement_nodes(groups, 250, free(900, 900, 100, 100)) == (2, 3, 0, 1)  # hard overflow only
    assert store.placement_nodes((), 1, {}) == ()
    assert store.node_free_bytes(root) == {n: 80 * 1024 for n in range(4)}


def test_without_socket_data_only_the_hca_node_is_local(tmp_path):
    distances = {0: {0: 10, 1: 21}, 1: {0: 21, 1: 10}}
    assert store.bind_groups(0, distances, {}) == ((0,), (1,))


@pytest.mark.parametrize("node", [None, 7])
def test_an_hca_without_a_known_node_is_never_bound(node):
    assert store.bind_groups(node, {0: {0: 10}}, {}) == ()


def test_no_node_one_node_and_no_hca_hosts_are_never_bound(tmp_path):
    assert store.hca_binder(sys_root=sysfs(tmp_path / "a", DL380, [0, 0, 1, 1], {"h": -1})) is None
    assert store.hca_binder(sys_root=sysfs(tmp_path / "b", [[10]], [0], {"h": 0})) is None
    assert store.hca_binder(sys_root=sysfs(tmp_path / "c", DL380, [0, 0, 1, 1], {})) is None
    assert store.hca_binder(sys_root=tmp_path / "empty") is None


def test_dual_hca_binds_each_declared_hca_to_its_own_socket(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"rocep134s0": 2, "rocep55s0": 0})
    hcas = store.discover_hcas(root)
    assert store.resolve_hca(hcas) is None  # two HCAs and none declared: never a guess
    assert store.resolve_hca(hcas, "rocep55s0").numa_node == 0
    with pytest.raises(ValueError, match="not on this host"):
        store.resolve_hca(hcas, "mlx5_9")
    bound = []
    for name in ("rocep134s0", "rocep55s0"):
        store.hca_binder(name, sys_root=root, bind=lambda a, n, nodes: bound.append(nodes))(4096, 4096)
    assert bound == [(2,), (0,)]  # 2 and 0 are the HCAs' own nodes: no cross-socket node appears


def test_a_refused_bind_keeps_default_placement(tmp_path, capsys):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 0})
    def refuse(*_):
        raise PermissionError(1, "mbind")
    store.hca_binder(sys_root=root, bind=refuse)(4096, 4096)
    assert "default placement stands" in capsys.readouterr().out


# ---- mbind and get_mempolicy -----------------------------------------------------------------------------

def test_mbind_sends_a_bind_policy_with_the_node_mask_and_moves_pages():
    seen = []
    def syscall(number, *args):
        seen.append((number, args))
        return 0
    page = 4096
    assert store.mbind(page * 10 + 5, 100, (0, 3), syscall=syscall, machine="x86_64")
    number, (start, length, mode, mask, maxnode, flags) = seen[0]
    assert number == 237 and start.value == page * 10 and length.value == 105
    assert mode == store.MPOL_BIND and flags == store.MPOL_MF_MOVE
    assert mask[0] == 0b1001 and maxnode.value >= 4
    assert store.mbind(0, 1, (0,), syscall=syscall, machine="riscv64") is False
    assert store.mbind(0, 1, (), syscall=syscall, machine="x86_64") is False
    with pytest.raises(OSError):
        store.mbind(0, 1, (0,), syscall=lambda *_: -1, machine="x86_64")


def test_page_node_reads_the_node_of_a_touched_page():
    def syscall(number, node, mask, maxnode, address, flags):
        assert number == 239 and flags == store.MPOL_F_NODE | store.MPOL_F_ADDR and address.value == 4096
        node._obj.value = 3
        return 0
    assert store.page_node(4096, syscall=syscall, machine="x86_64") == 3
    assert store.page_node(4096, machine="riscv64") is None


def test_buffer_address_releases_its_export_so_the_buffer_can_close():
    import mmap
    buffer = mmap.mmap(-1, mmap.PAGESIZE)
    assert store.buffer_address(buffer) % mmap.PAGESIZE == 0
    buffer.close()  # raises BufferError while an export is held


def test_a_scratch_store_binds_the_buffers_its_reads_fill(tmp_path):
    from prismaquant.perturbed_x_cache import ExactCotangentScratch
    bound = []
    scratch = ExactCotangentScratch([dict(name="cotangent-0-0", dtype="float32", shape=[1024], tensor_bytes=4096)],
                                    directory=tmp_path, max_bytes=4096, numa_bind=lambda a, n: bound.append((a, n)))
    try:
        buffer = scratch.aligned_buffer((0, 0))
    finally:
        scratch.close()
    assert bound == [(buffer.data_ptr(), 4096)]


def test_a_plane_read_fills_a_buffer_the_rdma_tier_bound(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from prismaquant import perturbed_x_cache
    ram = tmp_path / "ram"
    ram.mkdir()
    mounts = perturbed_x_cache._mountinfo()
    monkeypatch.setattr(perturbed_x_cache, "_mountinfo", lambda: mounts + (
        f"9999 1 0:99 / {ram} rw,relatime - nfs4 host:/ram rw,vers=4.2,proto=rdma,nconnect=16\n"))
    bound = []
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(ram), bytes_per_second=11 * GB, rdma=True, max_bytes=1 << 20, hca="h")],
                          fits=lambda **_: False, binder=lambda tier: (lambda a, n: bound.append((tier["hca"], a, n))))
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("a", (256,), torch.float32, [(0, 0)])
        value = torch.arange(256, dtype=torch.float32)
        plane[0, 0] = value
        got = plane[0, 0]
    assert torch.equal(got, value)
    assert bound[0] == ("h", got.data_ptr(), 1024)  # the tensor the read filled was bound before its first touch


# ---- bounded double-buffered read-ahead ------------------------------------------------------------------

class Plane:
    """Reads block on ``release`` so a test decides when a read finishes; ``started`` shows that it began."""
    def __init__(self):
        self.started, self.release, self.order = {}, threading.Event(), []

    def __getitem__(self, key):
        self.started.setdefault(key, threading.Event()).set()
        assert self.release.wait(WAIT)
        self.order.append(key)
        return torch.tensor([key[1]])


def test_the_next_read_runs_while_this_thread_computes():
    plane, io = Plane(), layer_major._Overlap("cpu", ahead=1)
    try:
        io.ahead(plane, (0, 1))
        assert plane.started.setdefault((0, 1), threading.Event()).wait(WAIT)  # began before any compute here ended
        assert plane.order == []  # and it is still in flight: read and compute overlap
        plane.release.set()
        assert io.get(plane, (0, 1)).tolist() == [1]
    finally:
        plane.release.set()
        io.close()


def test_a_read_past_the_window_refuses_and_a_taken_read_frees_its_slot():
    plane, io = Plane(), layer_major._Overlap("cpu", ahead=2)
    plane.release.set()
    io.ahead(plane, (0, 0))
    io.ahead(plane, (0, 1))
    with pytest.raises(RuntimeError, match="window is full"):
        io.ahead(plane, (0, 2))
    assert io.get(plane, (0, 0)).tolist() == [0]
    io.ahead(plane, (0, 2))  # the taken slot is free again
    io.ahead(plane, (0, 2))  # a repeat replaces its own read; it takes no new slot
    io.close()


def test_a_write_over_a_slot_drops_its_read_ahead():
    class Writable(Plane):
        def __setitem__(self, key, value):
            self.order.append(("w", key))
    plane, io = Writable(), layer_major._Overlap("cpu", ahead=1)
    plane.release.set()
    io.ahead(plane, (0, 0))
    io.put(plane, {(0, 0): torch.zeros(1)})
    assert (0, 0) not in io.reads[id(plane)]  # the stale read is dropped, so a later get reads the new bytes
    io.drain()
    assert ("w", (0, 0)) in plane.order


def test_close_cancels_reads_that_never_started_and_joins_the_rest():
    gate, ran = threading.Event(), []
    def read(name):
        ran.append(name)
        assert gate.wait(WAIT)
        return name
    with ThreadPoolExecutor(1) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit, slots=2)
        prefetch.ahead("a", read, "a")
        prefetch.ahead("b", read, "b")  # queued behind "a" on the one worker
        closer = threading.Thread(target=prefetch.close)
        closer.start()
        gate.set()
        closer.join(WAIT)
        assert not closer.is_alive()
    assert ran == ["a"]  # "b" was cancelled before it started, so it never read into a released buffer
    assert prefetch.pending == {} and prefetch.replaced == []


def test_a_failed_read_surfaces_on_take_and_close_still_returns():
    def bad():
        raise OSError("tier gone")
    with ThreadPoolExecutor(1) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit)
        prefetch.ahead("a", bad)
        with pytest.raises(OSError, match="tier gone"):
            prefetch.take("a")
        prefetch.ahead("b", bad)
        prefetch.close()  # an unconsumed failed read never raises from teardown


def test_a_prefetcher_needs_a_slot():
    with pytest.raises(ValueError):
        AsyncDoubleBufferedPrefetcher(lambda fn: None, slots=0)


# ---- the declared tier grammar ---------------------------------------------------------------------------

@pytest.mark.parametrize("value, tiers", [
    ("ssd", {"ssd"}), (" SSD ", {"ssd"}),
    ("rdma_ramdisk,ssd", {"rdma_ramdisk", "ssd"}),
    ("pinned_host,rdma_ramdisk,ssd", {"pinned_host", "rdma_ramdisk", "ssd"}),
    ("pinned_host, ssd", {"pinned_host", "ssd"}),
])
def test_bandwidth_ordered_tier_declarations_parse(value, tiers):
    assert parse_allowed_tiers(value) == frozenset(tiers)


@pytest.mark.parametrize("bad", ["", "rdma_ramdisk", "ssd,rdma_ramdisk", "pinned_host,ssd,rdma_ramdisk", "ssd,ssd",
                                 "pool,ssd", "hdd", "ssd,hdd", "ram,ssd", "nvme", "rdma_ramdisk,rdma_ramdisk,ssd"])
def test_unknown_unordered_or_ssdless_declarations_refuse(bad):
    with pytest.raises(ValueError, match="--allowed-tiers"):
        parse_allowed_tiers(bad)


def test_an_ordered_declaration_activates_the_same_strict_policy():
    with staged_tier_policy_test_context("rdma_ramdisk,ssd") as allowed:
        assert allowed == frozenset({"rdma_ramdisk", "ssd"})
