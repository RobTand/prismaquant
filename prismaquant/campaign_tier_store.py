"""Campaign tier topology: which HCA serves which NUMA nodes, and bounded read-ahead.

Tier order and the unified-memory rule live in :mod:`hardware_tiers`; this module adds the
two facts it lacks. The topology comes from sysfs, never from a host name:

* ``bind_groups`` orders the NUMA nodes of one HCA by distance: its own node, the nodes of
  its socket, then the other sockets. A buffer that an RDMA tier fills is bound to the
  nearest groups that hold it, so a transfer crosses the socket link only when the HCA's
  own socket cannot hold the buffer. An HCA with no node (``numa_node == -1``) and a host
  with one node are never bound.
* :class:`AsyncDoubleBufferedPrefetcher` bounds the reads that run ahead of a consumer and
  joins them on close. :mod:`layer_major` reads every plane through it.
"""
import ctypes
import os
import platform
from collections.abc import Callable
from concurrent.futures import Future, wait
from pathlib import Path
from typing import NamedTuple

SYS = Path("/sys")
MPOL_BIND, MPOL_MF_MOVE = 2, 1 << 1
MPOL_F_NODE, MPOL_F_ADDR = 1 << 0, 1 << 1
# x86-64 and arm64 syscall numbers; any other machine is never bound.
_SYSCALLS = {"x86_64": dict(mbind=237, get_mempolicy=239), "aarch64": dict(mbind=235, get_mempolicy=236)}


def usable_tiers(cap, allowed):
    """The declared staged tiers this device can use, fastest first.

    ``pinned_host`` is dropped on unified memory (``0 B`` of host spill); ``rdma_ramdisk`` and ``ssd`` stay,
    so an absent RDMA tier is the caller's graceful degrade to the next one.
    """
    from .staged_tier_policy import TIER_ORDER
    return tuple(t for t in TIER_ORDER if t in allowed and (t != "pinned_host" or cap.allow_host_ram_spill))


class Hca(NamedTuple):
    name: str
    numa_node: int | None  # None: the kernel reports -1, or no node


def _sysfs_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def discover_hcas(sys_root=SYS):
    """Every InfiniBand/RoCE device, by name, with the NUMA node of its PCI function."""
    base = Path(sys_root) / "class/infiniband"
    names = sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    nodes = {name: _sysfs_text(base / name / "device/numa_node") for name in names}
    return [Hca(name, int(node) if node not in (None, "-1") else None) for name, node in nodes.items()]


def numa_distances(sys_root=SYS):
    """``{node: {other: distance}}``; the columns of ``nodeN/distance`` follow the sorted node ids."""
    base = Path(sys_root) / "devices/system/node"
    ids = sorted(int(p.name[4:]) for p in base.glob("node[0-9]*")) if base.is_dir() else []
    rows = {node: (_sysfs_text(base / f"node{node}/distance") or "").split() for node in ids}
    return {node: dict(zip(ids, map(int, row))) for node, row in rows.items() if len(row) == len(ids)}


def node_sockets(sys_root=SYS):
    """``{node: physical package id}`` from the first CPU of each node; absent when the host does not say."""
    base = Path(sys_root) / "devices/system/node"
    sockets = {}
    for path in sorted(base.glob("node[0-9]*")) if base.is_dir() else []:
        cpus = (_sysfs_text(path / "cpulist") or "").split(",")[0].split("-")[0]
        package = _sysfs_text(Path(sys_root) / f"devices/system/cpu/cpu{cpus}/topology/physical_package_id") if cpus else None
        if package is not None:
            sockets[int(path.name[4:])] = int(package)
    return sockets


def bind_groups(node, distances, sockets):
    """The node groups that may hold a buffer of the HCA on ``node``, nearest first.

    Group 0 is the HCA's own node, group 1 its socket's other nodes (SNC siblings), group 2 the
    other sockets. Empty groups are dropped; a node the host does not describe has no group.
    Without socket data only the node itself counts as local: a sibling is never guessed.
    """
    if node is None or node not in distances:
        return ()
    near = lambda n: (distances[node][n], n)  # noqa: E731
    others = sorted((n for n in distances if n != node), key=near)
    mine = sockets.get(node) if sockets else None
    siblings = [n for n in others if mine is not None and sockets.get(n) == mine]
    remote = [n for n in others if n not in siblings]
    return tuple(tuple(group) for group in ((node,), siblings, remote) if group)


def placement_nodes(groups, nbytes, free):
    """The nodes to bind a buffer of ``nbytes`` to: the fewest nearest groups whose free bytes hold it.

    ``free`` maps node to free bytes. When every group together cannot hold it, all nodes are
    returned (the host is full, so the kernel's own choice is no worse). No groups, no binding.
    """
    nodes = ()
    for group in groups:
        nodes += group
        if sum(free.get(n, 0) for n in nodes) >= nbytes:
            return nodes
    return nodes


def node_free_bytes(sys_root=SYS):
    """``{node: MemFree bytes}`` from each node's meminfo."""
    base = Path(sys_root) / "devices/system/node"
    free = {}
    for path in base.glob("node[0-9]*") if base.is_dir() else []:
        for line in (_sysfs_text(path / "meminfo") or "").splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[2] == "MemFree:":
                free[int(path.name[4:])] = int(fields[3]) * 1024
    return free


def resolve_hca(hcas, declared=None, rank=None):
    """The HCA a tier uses: the declared one; else the only one; else ``rank % count``; else none (never a guess)."""
    if declared is not None:
        match = [h for h in hcas if h.name == declared]
        if not match:
            raise ValueError(f"declared HCA {declared!r} is not on this host")
        return match[0]
    if len(hcas) == 1:
        return hcas[0]
    return hcas[rank % len(hcas)] if hcas and rank is not None else None


def buffer_address(buffer):
    """The address of a writable buffer such as an ``mmap``; the export is released before this returns."""
    view = ctypes.c_char.from_buffer(buffer)
    address = ctypes.addressof(view)
    del view
    return address


def _libc_syscall():
    return ctypes.CDLL(None, use_errno=True).syscall


def _mask(nodes):
    bits = max(nodes) + 1
    words = (bits + 63) // 64
    return (ctypes.c_ulong * words)(*[sum(1 << (n - 64 * w) for n in nodes if n // 64 == w) for w in range(words)]), words * 64


def mbind(address, nbytes, nodes, *, syscall=None, machine=None):
    """Bind the pages of ``[address, address + nbytes)`` to ``nodes`` and move those already present.

    Returns False on a machine whose syscall numbers are unknown; raises ``OSError`` when the
    kernel refuses.
    """
    numbers = _SYSCALLS.get(machine or platform.machine())
    if numbers is None or not nodes:
        return False
    syscall = syscall or _libc_syscall()
    mask, maxnode = _mask(nodes)
    page = os.sysconf("SC_PAGE_SIZE")
    start = address - address % page
    if syscall(numbers["mbind"], ctypes.c_void_p(start), ctypes.c_ulong(address + nbytes - start), MPOL_BIND,
               mask, ctypes.c_ulong(maxnode), MPOL_MF_MOVE) != 0:
        raise OSError(ctypes.get_errno(), "mbind failed")
    return True


def page_node(address, *, syscall=None, machine=None):
    """The NUMA node that holds the touched page at ``address`` (``get_mempolicy`` with ``MPOL_F_NODE | MPOL_F_ADDR``)."""
    numbers = _SYSCALLS.get(machine or platform.machine())
    if numbers is None:
        return None
    syscall = syscall or _libc_syscall()
    node = ctypes.c_int(-1)
    if syscall(numbers["get_mempolicy"], ctypes.byref(node), None, ctypes.c_ulong(0), ctypes.c_void_p(address),
               MPOL_F_NODE | MPOL_F_ADDR) != 0:
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    return node.value


def hca_binder(declared=None, rank=None, *, sys_root=SYS, bind=mbind):
    """A ``bind(address, nbytes)`` hook for the buffers one RDMA tier fills, or None when nothing may be bound.

    None means no HCA, an HCA with no node, or a one-node host: the kernel's default placement stands.
    """
    hca = resolve_hca(discover_hcas(sys_root), declared, rank)
    distances = numa_distances(sys_root)
    groups = bind_groups(hca.numa_node, distances, node_sockets(sys_root)) if hca else ()
    if len(distances) < 2 or not groups:
        return None
    def place(address, nbytes):
        try:
            bind(address, nbytes, placement_nodes(groups, nbytes, node_free_bytes(sys_root)))
        except OSError as error:  # placement never changes the bytes a campaign reads; a refused bind keeps the default
            print(f"[scratch] NUMA bind refused, default placement stands: {error}", flush=True)
    return place


class AsyncDoubleBufferedPrefetcher:
    """Reads that run ahead of one consumer, at most ``slots`` unconsumed at a time.

    ``ahead(key, fn)`` starts ``fn()`` through ``submit`` while the consumer computes; ``take(key)`` joins
    and returns it. A read ahead of a full window refuses: the consumer would hold more than ``slots``
    buffers. ``close`` cancels the reads that never started, joins the rest, and returns, so no read
    outlives the buffers it fills. A repeated ``ahead`` of a key replaces its read; the replaced read is
    joined at close.
    """

    def __init__(self, submit: Callable[..., Future], slots: int = 2):
        if type(slots) is not int or slots < 1:
            raise ValueError("a prefetcher needs at least one slot")
        self.submit, self.slots = submit, slots
        self.pending: dict = {}
        self.replaced: list[Future] = []

    def ahead(self, key, fn, *args):
        if key not in self.pending and len(self.pending) >= self.slots:
            raise RuntimeError(f"prefetch window is full: {self.slots} reads wait for the consumer")
        if key in self.pending:
            self.replaced.append(self.pending[key])
        self.pending[key] = self.submit(fn, *args)

    def __contains__(self, key):
        return key in self.pending

    def take(self, key):
        """Join the read that ran ahead for ``key`` and return its result."""
        return self.pending.pop(key).result()

    def discard(self, key):
        if read := self.pending.pop(key, None):
            self.replaced.append(read)

    def close(self):
        reads = [*self.pending.values(), *self.replaced]
        for read in reads:
            read.cancel()
        wait(reads)
        self.pending.clear()
        self.replaced.clear()
