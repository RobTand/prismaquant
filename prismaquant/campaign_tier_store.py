"""Campaign tier topology: which HCA serves which NUMA nodes, and bounded read-ahead.

Tier order and the unified-memory rule live in :mod:`hardware_tiers`; this module adds the
two facts it lacks. The topology comes from sysfs, never from a host name:

* ``bind_groups`` orders the NUMA nodes of one HCA by distance: its own node, the nodes of
  its socket, then the other sockets. A buffer that an RDMA tier fills is bound to the
  nearest groups that hold it, so a transfer crosses the socket link only when the HCA's
  own socket is proven too full. Data that the host does not state (an HCA with no node,
  a node with no socket or no ``MemFree``) never counts as room or as overflow: the kernel's
  default placement stands.
* :class:`AsyncDoubleBufferedPrefetcher` bounds the reads that run ahead of a consumer and
  joins them on close. :mod:`layer_major` reads every plane through it.
"""
import ctypes
import os
import platform
import sys
from collections.abc import Callable
from concurrent.futures import Future, wait
from pathlib import Path
from typing import NamedTuple

SYS = Path("/sys")
MPOL_BIND, MPOL_MF_MOVE = 2, 1 << 1
MPOL_F_NODE, MPOL_F_ADDR = 1 << 0, 1 << 1
# x86-64 and arm64 Linux syscall numbers; any other machine or platform is never bound.
_SYSCALLS = {"x86_64": dict(mbind=237, get_mempolicy=239), "aarch64": dict(mbind=235, get_mempolicy=236)}


class HcaUnavailable(LookupError):
    """The HCA that a tier names is not on this host."""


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
    """``{node: {other: distance}}``; the columns of ``nodeN/distance`` follow the sorted node ids.

    A node whose row is missing or short has no entry, but it stays a column of every other row.
    """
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
        if package is not None and int(package) >= 0:  # -1 is Linux's "no package": an unknown socket
            sockets[int(path.name[4:])] = int(package)
    return sockets


def bind_groups(node, distances, sockets):
    """The node groups that may hold a buffer of the HCA on ``node``, nearest first.

    Candidates are the columns of the HCA node's own distance row. Group 0 is the node itself, group 1
    its socket's other nodes (SNC siblings), group 2 the other sockets. Group 2 exists only when every
    candidate's socket is known: a node of unknown socket may be a sibling, so no remote node is proven.
    """
    row = distances.get(node) if node is not None else None
    if not row:
        return ()
    others = sorted((n for n in row if n != node), key=lambda n: (row[n], n))
    mine = sockets.get(node)
    siblings = [n for n in others if mine is not None and sockets.get(n) == mine]
    remote = [n for n in others if n not in siblings]
    if mine is None or any(n not in sockets for n in others):
        remote = []
    return tuple(tuple(group) for group in ((node,), siblings, remote) if group)


def placement_nodes(groups, nbytes, free):
    """The nodes to bind a buffer of ``nbytes`` to, or None to keep the kernel's placement.

    ``free`` maps a node to its free bytes; a node it lacks is unknown, which is not ``0``. The
    answer is the fewest nearest groups whose known free bytes hold the buffer, and a group is
    left behind only when every node so far reports its room (a proven overflow). Unknown room
    on the way, or no group that holds it, gives None.
    """
    nodes = ()
    for group in groups:
        nodes += group
        known = [free[n] for n in nodes if n in free]
        if sum(known) >= nbytes:
            return nodes
        if len(known) != len(nodes):
            return None
    return None


def node_free_bytes(sys_root=SYS):
    """``{node: MemFree bytes}`` from each node's meminfo; a node that does not state it is absent."""
    base = Path(sys_root) / "devices/system/node"
    free = {}
    for path in base.glob("node[0-9]*") if base.is_dir() else []:
        for line in (_sysfs_text(path / "meminfo") or "").splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[2] == "MemFree:":
                free[int(path.name[4:])] = int(fields[3]) * 1024
    return free


def resolve_hca(hcas, declared=None):
    """The HCA a tier uses: the declared one; else the only one; else none (never a guess)."""
    if declared is not None:
        match = [h for h in hcas if h.name == declared]
        if not match:
            raise HcaUnavailable(f"declared HCA {declared!r} is not on this host")
        return match[0]
    if len(hcas) == 1:
        return hcas[0]
    return None


def _libc_syscall():
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long  # a variadic call takes its argument widths from the wrappers at each site
    return syscall


def _numbers(machine):
    return _SYSCALLS.get(machine or platform.machine()) if sys.platform == "linux" else None


def _mask(nodes):
    """The node mask and the ``maxnode`` that the kernel reads it with.

    ``get_nodes`` in mm/mempolicy.c decrements ``maxnode`` before it reads the mask, so the
    count passed is one more than the bits the mask holds: ``words * bits`` alone drops the last node.
    """
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    words = max(nodes) // bits + 1
    mask = (ctypes.c_ulong * words)(*[sum(1 << (n % bits) for n in nodes if n // bits == w) for w in range(words)])
    return mask, words * bits + 1


def mbind(address, nbytes, nodes, *, syscall=None, machine=None):
    """Bind the pages of ``[address, address + nbytes)`` to ``nodes`` and move those already present.

    The range must be whole pages that nothing else shares: the kernel binds every page it touches.
    Returns False on a platform or machine whose syscall numbers are unknown; raises ``OSError``
    when the kernel refuses.
    """
    numbers = _numbers(machine)
    if numbers is None or not nodes:
        return False
    syscall = syscall or _libc_syscall()
    mask, maxnode = _mask(nodes)
    page = os.sysconf("SC_PAGE_SIZE")
    start = address - address % page
    if syscall(ctypes.c_long(numbers["mbind"]), ctypes.c_void_p(start), ctypes.c_ulong(address + nbytes - start),
               ctypes.c_long(MPOL_BIND), mask, ctypes.c_ulong(maxnode), ctypes.c_ulong(MPOL_MF_MOVE)) != 0:
        raise OSError(ctypes.get_errno(), "mbind failed")
    return True


def page_node(address, *, syscall=None, machine=None):
    """The NUMA node that holds the touched page at ``address`` (``get_mempolicy`` with ``MPOL_F_NODE | MPOL_F_ADDR``)."""
    numbers = _numbers(machine)
    if numbers is None:
        return None
    syscall = syscall or _libc_syscall()
    node = ctypes.c_int(-1)
    if syscall(ctypes.c_long(numbers["get_mempolicy"]), ctypes.byref(node), None, ctypes.c_ulong(0),
               ctypes.c_void_p(address), ctypes.c_ulong(MPOL_F_NODE | MPOL_F_ADDR)) != 0:
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    return node.value


def hca_binder(declared=None, *, sys_root=SYS, bind=mbind):
    """A ``bind(address, nbytes)`` hook for the pages that one RDMA tier's reads fill, or None when nothing may be bound.

    None means no HCA, an HCA with no node, or a one-node host: the kernel's default placement stands.
    Raises :class:`HcaUnavailable` when ``declared`` names an HCA that this host lacks.
    """
    hca = resolve_hca(discover_hcas(sys_root), declared)
    distances = numa_distances(sys_root)
    groups = bind_groups(hca.numa_node, distances, node_sockets(sys_root)) if hca else ()
    if not groups or len(distances[hca.numa_node]) < 2:  # groups exist only for a node with a row; one node, by that row
        return None

    def place(address, nbytes):
        nodes = placement_nodes(groups, nbytes, node_free_bytes(sys_root))
        if nodes is None:
            print("[scratch] NUMA bind skipped: no proven room on the HCA's own socket, default placement stands", flush=True)
            return
        try:
            bind(address, nbytes, nodes)
        except OSError as error:  # placement never changes the bytes a campaign reads; a refused bind keeps the default
            print(f"[scratch] NUMA bind refused, default placement stands: {error}", flush=True)
    return place


class AsyncDoubleBufferedPrefetcher:
    """Reads that run ahead of one consumer, at most ``slots`` unconsumed at a time.

    ``ahead(key, fn)`` starts ``fn()`` through ``submit`` while the consumer computes; a repeat for a key
    that already reads ahead is the same read. ``take(key)`` joins and returns it. A read ahead of a full
    window refuses: the consumer would hold more than ``slots`` buffers. ``discard`` frees a slot only after
    its read has ended, and drops the result at once. ``close`` cancels the reads that never started and
    joins the rest, so no read outlives the buffers it fills; it waits for nothing else on a shared pool.
    """

    def __init__(self, submit: Callable[..., Future], slots: int = 2):
        if type(slots) is not int or slots < 1:
            raise ValueError("a prefetcher needs at least one slot")
        self.submit, self.slots = submit, slots
        self.pending: dict[object, Future] = {}

    def ahead(self, key, fn, *args):
        if key in self.pending:
            return
        if len(self.pending) >= self.slots:
            raise RuntimeError(f"prefetch window is full: {self.slots} reads wait for the consumer")
        self.pending[key] = self.submit(fn, *args)

    def __contains__(self, key):
        return key in self.pending

    def take(self, key):
        """Join the read that ran ahead for ``key`` and return its result."""
        return self.pending.pop(key).result()

    def discard(self, key):
        """Drop the read for ``key``: cancel it, or wait for it to end, and release its result."""
        if read := self.pending.get(key):
            if not read.cancel():
                wait([read])
            del self.pending[key]

    def close(self):
        running = [read for read in self.pending.values() if not read.cancel()]
        self.pending.clear()
        wait(running)
