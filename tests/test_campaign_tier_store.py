"""Campaign tier topology (PQ #6197): UMA rule, bandwidth order, HCA-local NUMA placement, bounded read-ahead."""
import ctypes
import gc
import sys
import threading
import weakref
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, wait

import pytest
import torch

from prismaquant import campaign_tier_store as store
from prismaquant import hardware_tiers, layer_major
from prismaquant.campaign_tier_store import AsyncDoubleBufferedPrefetcher
from prismaquant.hardware_tiers import Capability, capability, planes, scratch_tiers
from prismaquant.staged_tier_policy import parse_allowed_tiers, staged_tier_policy_test_context

GB = 10**9
WAIT = 60  # a failure bound, never an oracle
SHORT = 10  # the same, where the pre-fix code blocks on purpose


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


@pytest.mark.parametrize("props, unified", [
    (dict(is_integrated=True), True), (dict(is_integrated=False), False), (dict(is_integrated=0), False),
    (dict(is_integrated=None), True), (dict(), True),  # topology the driver does not state is one shared pool
])
def test_only_an_explicit_discrete_report_enables_host_spill(monkeypatch, props, unified):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=8 << 30, **props))
    cap = capability("cuda")
    assert cap == Capability("cuda", unified, 8 << 30) and cap.allow_host_ram_spill is (not unified)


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
                           dict(path=str(nvme), bytes_per_second=GB)], fits=lambda cpu_bytes, device_bytes: not device_bytes)
    from contextlib import ExitStack
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("a", (16,), torch.float32, [(0, 0)])
        assert isinstance(plane, hardware_tiers._Disk)
        assert plane.store.__class__.__name__ == "ExactCotangentScratch"
    placed = capsys.readouterr().out
    assert f"plane skips tier {gone}" in placed and f"a plane: 64 bytes on tier {nvme}" in placed


def test_a_declared_hca_that_is_absent_skips_the_rdma_tier_and_keeps_ssd(tmp_path, capsys):
    nvme = tmp_path / "nvme"
    nvme.mkdir()
    root = tmp_path / "sys"  # a host with no HCA at all
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(tmp_path / "ram"), bytes_per_second=11 * GB, rdma=True, max_bytes=GB, hca="mlx5_9"),
                           dict(path=str(nvme), bytes_per_second=GB)], fits=lambda **_: False,
                          binder=lambda tier: store.hca_binder(tier.get("hca"), sys_root=root))
    assert [t.name for t in tiers] == ["device", str(nvme)]
    out = capsys.readouterr().out
    assert "skips rdma tier" in out and "mlx5_9" in out
    with pytest.raises(store.HcaUnavailable, match="mlx5_9"):
        store.hca_binder("mlx5_9", sys_root=root)  # the identity check itself stays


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


def test_a_sibling_missing_its_own_distance_row_stays_in_the_hca_row(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    (root / "devices/system/node/node3/distance").unlink()
    groups = store.bind_groups(2, store.numa_distances(root), store.node_sockets(root))
    assert groups == ((2,), (3,), (0, 1))  # the HCA's own row names node 3, so it is not remote


def test_a_node_of_unknown_socket_closes_the_remote_group(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    (root / "devices/system/node/node3/cpulist").unlink()  # node 3 might be the sibling; no remote node is then proven
    groups = store.bind_groups(2, store.numa_distances(root), store.node_sockets(root))
    assert groups == ((2,),)


def test_a_sibling_whose_package_id_is_minus_one_is_an_unknown_socket(tmp_path):
    # Linux reports physical_package_id -1 for a CPU it cannot place: that is unknown, not a socket of its own.
    valid = sysfs(tmp_path / "ok", DL380, [0, 0, 1, 1], {"h": 2})
    assert store.bind_groups(2, store.numa_distances(valid), store.node_sockets(valid)) == ((2,), (3,), (0, 1))
    root = sysfs(tmp_path / "bad", DL380, [0, 0, 1, -1], {"h": 2})
    assert 3 not in store.node_sockets(root)
    assert store.bind_groups(2, store.numa_distances(root), store.node_sockets(root)) == ((2,),)  # no remote group
    # Room on the own node is short: with node 3 unknown the buffer never spills to NUMA nodes 0 and 1 (socket 0).
    for r in (valid, root):
        (r / "devices/system/node/node2/meminfo").write_text("Node 2 MemTotal: 100 kB\nNode 2 MemFree: 1 kB\n")
    bound = []
    store.hca_binder(sys_root=valid, bind=lambda a, n, nodes: bound.append(nodes))(4096, 4096)
    store.hca_binder(sys_root=root, bind=lambda a, n, nodes: bound.append(nodes))(4096, 4096)
    assert bound == [(2, 3)]  # the control binds the socket; the -1 host binds nothing and spills to no other socket


def test_a_host_that_states_only_the_hca_nodes_distance_row_still_binds(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    for node in (0, 1, 3):
        (root / f"devices/system/node/node{node}/distance").unlink()
    assert list(store.numa_distances(root)) == [2]  # one row, naming four nodes: not a one-node host
    bound = []
    binder = store.hca_binder(sys_root=root, bind=lambda a, n, nodes: bound.append(nodes))
    assert binder is not None
    binder(4096, 4096)
    assert bound == [(2,)]


def test_unknown_free_memory_is_not_zero_and_never_proves_an_overflow(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    groups = store.bind_groups(2, store.numa_distances(root), store.node_sockets(root))
    known = {0: 900, 1: 900, 2: 100}  # node 3 reports no MemFree
    assert store.placement_nodes(groups, 50, known) == (2,)
    assert store.placement_nodes(groups, 150, known) is None  # node 3 may hold it: do not go remote, keep the default
    assert store.placement_nodes(groups, 150, known | {3: 100}) == (2, 3)
    assert store.placement_nodes(groups, 250, known | {3: 100}) == (2, 3, 0, 1)  # proven overflow only
    assert store.placement_nodes(groups, 10**6, known | {3: 100}) is None  # nothing holds it: default placement
    (root / "devices/system/node/node2/meminfo").write_text("Node 2 MemTotal: 100 kB\n")
    assert 2 not in store.node_free_bytes(root)


def test_a_bind_without_proven_local_room_keeps_default_placement(tmp_path, capsys):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    (root / "devices/system/node/node2/meminfo").write_text("Node 2 MemTotal: 100 kB\n")
    called = []
    store.hca_binder(sys_root=root, bind=lambda *a: called.append(a))(4096, 4096)
    assert called == [] and "default placement stands" in capsys.readouterr().out


def test_placement_stays_on_the_hca_socket_until_it_overflows(tmp_path):
    root = sysfs(tmp_path, DL380, [0, 0, 1, 1], {"h": 2})
    groups = store.bind_groups(2, store.numa_distances(root), store.node_sockets(root))
    free = lambda *amounts: dict(enumerate(amounts))  # noqa: E731
    assert store.placement_nodes(groups, 50, free(900, 900, 100, 100)) == (2,)
    assert store.placement_nodes(groups, 150, free(900, 900, 100, 100)) == (2, 3)  # sibling, never a socket hop
    assert store.placement_nodes(groups, 250, free(900, 900, 100, 100)) == (2, 3, 0, 1)  # hard overflow only
    assert store.placement_nodes((), 1, {}) is None
    assert store.node_free_bytes(root) == {n: 80 * 1024 for n in range(4)}


def test_without_socket_data_only_the_hca_node_is_local(tmp_path):
    distances = {0: {0: 10, 1: 21}, 1: {0: 21, 1: 10}}
    assert store.bind_groups(0, distances, {}) == ((0,),)  # no sibling is guessed and no remote node is proven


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
    with pytest.raises(store.HcaUnavailable, match="not on this host"):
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

def test_mbind_sends_a_bind_policy_with_the_node_mask_and_moves_pages(monkeypatch):
    monkeypatch.setattr(store.sys, "platform", "linux")
    seen = []
    def syscall(number, *args):
        seen.append((number, args))
        return 0
    page = 4096
    assert store.mbind(page * 10 + 5, 100, (0, 3), syscall=syscall, machine="x86_64")
    number, (start, length, mode, mask, maxnode, flags) = seen[0]
    assert number.value == 237 and start.value == page * 10 and length.value == 105
    assert mode.value == store.MPOL_BIND and flags.value == store.MPOL_MF_MOVE
    # A variadic call passes a bare Python integer as a C int: each argument states its width (R12).
    assert [type(a) for a in (number, start, length, mode, maxnode, flags)] == [
        ctypes.c_long, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_long, ctypes.c_ulong, ctypes.c_ulong]
    assert store._libc_syscall().restype is ctypes.c_long
    assert mask[0] == 0b1001 and maxnode.value >= 4
    assert store.mbind(0, 1, (0,), syscall=syscall, machine="riscv64") is False
    assert store.mbind(0, 1, (), syscall=syscall, machine="x86_64") is False
    with pytest.raises(OSError):
        store.mbind(0, 1, (0,), syscall=lambda *_: -1, machine="x86_64")


@pytest.mark.parametrize("nodes", [(0,), (63,), (64,), (127,), (0, 63), (5, 64, 127)])
def test_the_node_mask_survives_the_kernels_maxnode_decrement(nodes, monkeypatch):
    monkeypatch.setattr(store.sys, "platform", "linux")
    seen = []
    store.mbind(4096, 1, nodes, syscall=lambda *args: seen.append(args) or 0, machine="x86_64")
    _, _, _, _, mask, maxnode, _ = seen[0]  # the syscall number, then its six arguments
    usable = maxnode.value - 1  # mm/mempolicy.c get_nodes: maxnode-- before it reads the mask
    bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    assert usable == len(mask) * bits
    for node in nodes:
        assert node < usable and mask[node // bits] >> (node % bits) & 1
    assert sum(bin(word).count("1") for word in mask) == len(nodes)


def test_a_linux_syscall_number_is_never_sent_from_another_platform(monkeypatch):
    monkeypatch.setattr(store.sys, "platform", "darwin")
    sent = []
    assert store.mbind(0, 1, (0,), syscall=lambda *a: sent.append(a) or 0, machine="x86_64") is False
    assert store.page_node(4096, syscall=lambda *a: sent.append(a) or 0, machine="x86_64") is None
    assert sent == []


def test_page_node_reads_the_node_of_a_touched_page(monkeypatch):
    monkeypatch.setattr(store.sys, "platform", "linux")
    def syscall(number, node, mask, maxnode, address, flags):
        assert number.value == 239 and address.value == 4096 and type(number) is ctypes.c_long
        assert flags.value == store.MPOL_F_NODE | store.MPOL_F_ADDR and type(flags) is type(maxnode) is ctypes.c_ulong
        node._obj.value = 3
        return 0
    assert store.page_node(4096, syscall=syscall, machine="x86_64") == 3
    assert store.page_node(4096, machine="riscv64") is None


def rdma_plane(tmp_path, monkeypatch, bound, shape=(256,)):
    import os
    from prismaquant import perturbed_x_cache
    ram = tmp_path / "ram"
    ram.mkdir()
    table = tmp_path / "mountinfo"
    table.write_text("1 0 8:1 / / rw - ext4 /dev/root rw\n"
                     f"99 1 0:99 / {ram} rw,relatime - nfs4 host:/ram rw,vers=4.2,proto=rdma,nconnect=16\n")
    monkeypatch.setattr(perturbed_x_cache, "MOUNTINFO", table)
    def mount_id(fd):  # the RAM disk's directory and the unnamed file that the store makes in it are on mount 99
        place = os.readlink(f"/proc/self/fd/{fd}")
        return 99 if os.path.realpath(ram) in (place, os.path.dirname(place)) else 1
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", mount_id)
    tiers = scratch_tiers(Capability("cuda", True, 0),
                          [dict(path=str(ram), bytes_per_second=11 * GB, rdma=True, max_bytes=1 << 20, hca="h")],
                          fits=lambda cpu_bytes, device_bytes: not device_bytes,
                          binder=lambda tier: (lambda a, n: bound.append((a, n))))
    return tiers


def test_a_plane_read_fills_whole_pages_that_only_it_owns(tmp_path, monkeypatch):
    import mmap
    from contextlib import ExitStack
    bound = []
    tiers = rdma_plane(tmp_path, monkeypatch, bound)
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("a", (256,), torch.float32, [(0, 0), (0, 1)])
        value = torch.arange(256, dtype=torch.float32)
        plane[0, 0] = value
        plane[0, 1] = value + 1
        first, second = plane[0, 0], plane[0, 1]
    assert torch.equal(first, value) and torch.equal(second, value + 1)
    # The plane bound its three staging buffers at placement. A 1,024 B slot owns one whole page: mbind never
    # reaches a neighbour's heap bytes on a shared page.
    addresses = {a for a, _ in bound}
    assert len(bound) == len(addresses) == 3 and all(a % mmap.PAGESIZE == 0 and n == mmap.PAGESIZE for a, n in bound)
    assert first.data_ptr() != second.data_ptr() and {first.data_ptr(), second.data_ptr()} < addresses


def mapped(address):
    with open("/proc/self/maps") as maps:
        for line in maps:
            low, high = (int(part, 16) for part in line.split()[0].split("-"))
            if low <= address < high:
                return True
    return False


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/maps")
def test_the_bound_pages_serve_every_later_read_and_end_with_the_plane(tmp_path, monkeypatch):
    import mmap
    from contextlib import ExitStack
    bound = []
    tiers = rdma_plane(tmp_path, monkeypatch, bound)
    with ExitStack() as scope:
        plane = planes(tiers, scope, "cpu")("a", (256,), torch.float32, [(0, 0), (0, 1)])
        assert [n for _, n in bound] == [mmap.PAGESIZE] * 3  # bound one time, at placement
        plane[0, 0] = torch.zeros(256)
        plane[0, 1] = torch.ones(256)
        got = plane[0, 0]
        address = got.data_ptr()
        del got
        for _ in range(8):  # T4: no read maps, zero-fills and binds new pages
            assert plane[0, 1].data_ptr() == address
        held = plane[0, 1]
        other = plane[0, 0]  # a read while a tensor lives takes other pages: the held bytes do not change
        assert other.data_ptr() != address and len(bound) == 3
        assert torch.equal(held, torch.ones(256)) and torch.equal(other, torch.zeros(256))
        del held, other, plane
        gc.collect()
        assert not mapped(address)  # the pages end with the plane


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


def test_a_repeated_read_of_an_unchanged_key_is_one_read():
    submitted = []
    with ThreadPoolExecutor(1) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(lambda fn, *a: submitted.append(fn) or pool.submit(fn, *a), slots=1)
        prefetch.ahead("k", lambda: [1])
        prefetch.ahead("k", lambda: [2])
        assert len(submitted) == 1 and prefetch.take("k") == [1]
        assert not hasattr(prefetch, "replaced")  # nothing keeps a finished tensor until close


def test_a_discard_joins_a_running_read_before_its_slot_is_reused():
    started, gate, entered, order = threading.Event(), threading.Event(), threading.Event(), []
    def read():
        started.set()
        assert gate.wait(WAIT)
        order.append("read finished")
    with ThreadPoolExecutor(2) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit, slots=1)
        prefetch.ahead("k", read)
        assert started.wait(WAIT)
        future = prefetch.pending["k"]
        real_cancel = future.cancel
        future.cancel = lambda: (entered.set(), real_cancel())[1]  # discard must first try to cancel the read
        def discard():
            prefetch.discard("k")
            order.append("slot free")
        thread = threading.Thread(target=discard)
        thread.start()
        assert entered.wait(SHORT)
        gate.set()
        thread.join(WAIT)
        assert order == ["read finished", "slot free"]  # the slot was free only after the running read ended
        prefetch.ahead("k2", lambda: None)
        prefetch.close()


def test_a_discarded_read_releases_its_tensor_at_once():
    class Blob:
        pass
    with ThreadPoolExecutor(1) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit, slots=1)
        blob = Blob()
        prefetch.ahead("k", lambda: blob)
        prefetch.pending["k"].result()
        ref = weakref.ref(blob)
        del blob
        prefetch.discard("k")
        gc.collect()
        assert ref() is None


def test_close_cancels_queued_reads_and_never_waits_on_an_unrelated_task():
    gate, ran, closed = threading.Event(), [], threading.Event()
    with ThreadPoolExecutor(1) as pool:
        blocker = pool.submit(gate.wait, WAIT)  # an unrelated task holds the shared pool's only worker
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit, slots=2)
        prefetch.ahead("a", lambda: ran.append("a"))  # queued behind the blocker
        thread = threading.Thread(target=lambda: (prefetch.close(), closed.set()))
        thread.start()
        returned = closed.wait(SHORT)
        gate.set()
        thread.join(WAIT)
        assert blocker.result(WAIT) and returned  # close() returned while the blocker still held the worker
    assert ran == [] and prefetch.pending == {}


def test_close_joins_a_read_that_is_running(monkeypatch):
    started, gate, cancelled, joining, order, joined = *(threading.Event() for _ in range(4)), [], []
    def read():
        started.set()
        assert gate.wait(WAIT)
        order.append("a")
    monkeypatch.setattr(store, "wait", lambda reads: (joined.append(list(reads)), joining.set(), wait(reads))[2])
    with ThreadPoolExecutor(1) as pool:
        prefetch = AsyncDoubleBufferedPrefetcher(pool.submit, slots=2)
        prefetch.ahead("a", read)
        assert started.wait(WAIT)
        prefetch.ahead("b", lambda: order.append("b"))  # queued behind the running read
        a, b = prefetch.pending["a"], prefetch.pending["b"]
        b.add_done_callback(lambda _: cancelled.set())
        thread = threading.Thread(target=lambda: (prefetch.close(), order.append("closed")))
        thread.start()
        assert cancelled.wait(WAIT) and joining.wait(WAIT)  # close() cancelled "b" and now joins "a" ...
        assert b.cancelled() and joined == [[a]] and not a.done() and order == []  # ... which the gate still blocks
        gate.set()
        thread.join(WAIT)
    assert order == ["a", "closed"] and prefetch.pending == {}  # the buffer it fills outlives the read; "b" never ran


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
