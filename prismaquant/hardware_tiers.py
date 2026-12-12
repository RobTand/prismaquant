"""Device capability and bandwidth-ordered scratch tiers.

The facts come from the device, never from a host name. On unified memory the
device and the host share one physical pool: a host copy frees nothing, so host
RAM is never a spill tier there. Below a discrete device, pinned host RAM is the
first tier. Storage tiers follow in their declared bandwidth order, and tiers of
equal bandwidth share a plane slot by slot. The scratch store refuses network and
RAM file systems, except a tier declared ``rdma``: an NFS mount over RDMA, such as
a RAM disk on another host. Never declare a ZFS export as a spill tier.
"""
import math
import shutil
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from itertools import groupby
from typing import NamedTuple

from .memory_management import Capability, capability  # noqa: F401  (the one home of the unified-memory fact)

MEMORY = ("device", "pinned")


class Tier(NamedTuple):
    name: str  # "device", "pinned" or a scratch directory
    bytes_per_second: float
    admits: Callable[[int], bool]  # whether the tier can hold this many bytes of planes
    rdma: bool = False
    numa_bind: Callable[[int, int], object] | None = None  # places the host buffers an rdma tier's reads fill


def declared_tiers(declared):
    """The declared scratch directories, checked, fastest first.

    Two or more tiers each declare a positive ``bytes_per_second``: an undeclared rate would keep the listed
    order, whatever the hardware.
    """
    for d in declared:
        if set(d) - {"path", "bytes_per_second", "max_bytes", "rdma", "hca"} or (d.get("rdma") and "max_bytes" not in d):
            raise ValueError(f"invalid scratch tier {d}: an rdma tier declares max_bytes")
        if len(declared) > 1 and not d.get("bytes_per_second", 0) > 0:
            raise ValueError(f"invalid scratch tier {d}: each of several tiers declares a positive bytes_per_second")
    return sorted(declared, key=lambda tier: -tier.get("bytes_per_second", 0))


def scratch_tiers(cap, declared, *, fits, beside=(0, 0), headroom=0.10, binder=None):
    """Memory first, then each declared directory, fastest first.

    ``fits(cpu_bytes=, device_bytes=)`` reads the memory guard. A memory tier
    charges its planes beside the ``(device, host)`` bytes that the phase still
    needs, on both sides: the guard's host floor counts both, and on unified
    memory one pool serves them. A directory keeps ``headroom`` of its file
    system free and holds at most its declared ``max_bytes``. An ``rdma`` tier
    declares ``max_bytes``: the hosts that share it must not each claim all of
    its free bytes. ``binder(declared_tier)`` (``campaign_tier_store.hca_binder``) returns the NUMA
    placement hook of an ``rdma`` tier, which may name its ``hca``; it raises ``LookupError`` when that HCA
    is not on this host, and the tier is then left out with its reason printed.
    """
    def admits_disk(path, cap=math.inf):
        def admits(nbytes):
            usage = shutil.disk_usage(path)
            return nbytes <= min(cap, usage.free - headroom * usage.total)
        return admits

    device, host = beside
    memory = [Tier("device", math.inf, lambda nbytes: fits(cpu_bytes=host, device_bytes=device + nbytes))]
    if cap.allow_host_ram_spill:
        memory.append(Tier("pinned", math.inf, lambda nbytes: fits(cpu_bytes=host + nbytes, device_bytes=device)))
    def bound(d):
        try:
            return True, binder(d) if binder and d.get("rdma") else None
        except LookupError as error:  # a declared HCA this host lacks: the tier is unavailable here, the next one serves
            print(f"[scratch] skips rdma tier {d['path']}: {error}", flush=True)
            return False, None
    placed = [(d, *bound(d)) for d in declared_tiers(declared)]
    return memory + [Tier(d["path"], d.get("bytes_per_second", 0), admits_disk(d["path"], d.get("max_bytes", math.inf)),
                          d.get("rdma", False), hook) for d, available, hook in placed if available]


class _Slab:
    """A memory plane as one allocation made at placement: on the device, or pinned host memory below a discrete one.

    Its slots never share allocator segments with transients, and the guard's reading holds all its bytes from the start.
    """
    def __init__(self, shape, dtype, keys, device, pin_memory=False):
        import torch
        self.slots = dict(zip(keys, torch.empty((len(keys), *shape), dtype=dtype, device=device, pin_memory=pin_memory)))
        self.written = set()

    def __setitem__(self, key, tensor):
        self.slots[key].copy_(tensor)
        self.written.add(key)

    def __getitem__(self, key):
        if key not in self.written:
            raise KeyError(key)
        return self.slots[key]


class _Disk:
    """A plane on one scratch store, moved through staging buffers that the plane keeps.

    A buffer is on the store's direct-I/O grid, so no call takes the store's shared bounce buffer. It is pinned
    below a discrete device and never on unified memory. For an ``rdma`` tier it is whole pages that only it
    owns, bound one time: mbind moves whole pages, so a heap tensor would drag its neighbours' pages along, and
    pinned pages do not move. A read returns a tensor over one buffer; the buffer serves the next call when no
    tensor shares its bytes. Each call in flight holds its own buffer, so the calls in flight bound their number.
    """
    def __init__(self, store, numa_bind, shape, dtype, pin):
        self.store, self.numa_bind, self.shape, self.dtype, self.pin = store, numa_bind, tuple(shape), dtype, pin
        self.free = deque()  # its appends and pops are atomic

    def _stage(self):
        try:
            return self.free.pop()
        except IndexError:
            pass
        if self.numa_bind is None:
            return self.store.aligned_buffer(next(iter(self.store)), self.pin)
        import mmap
        import torch
        size = math.prod(self.shape) * self.dtype.itemsize
        pages = mmap.mmap(-1, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)
        flat = torch.frombuffer(pages, dtype=torch.uint8)
        self.numa_bind(flat.data_ptr(), len(pages))
        return flat[:size].view(self.dtype).view(self.shape)

    def __setitem__(self, key, tensor):
        if tuple(tensor.shape) != self.shape or tensor.dtype != self.dtype:  # copy_ would broadcast and convert
            raise ValueError("scratch plane slot changed shape/dtype")
        stage = self._stage()
        try:
            stage.copy_(tensor.detach())
            self.store[key] = stage
        finally:
            self.free.append(stage)

    def __getitem__(self, key):
        import weakref
        import torch
        stage = self._stage()
        # The read's storage holds ``owner``, so it dies with the last tensor on these bytes, and not before.
        owner = stage.view(torch.uint8).numpy()
        weakref.finalize(owner, self.free.append, stage)
        return self.store.read_into(key, torch.from_numpy(owner).view(self.dtype).view(self.shape), bounce=False)


class _Stripe:
    """Slot ``j`` of a plane on member ``j % k``: directories of equal bandwidth add their rates."""
    def __init__(self, members, keys):
        self.home = {key: members[j % len(members)] for j, key in enumerate(keys)}

    def __setitem__(self, key, tensor):
        self.home[key][key] = tensor

    def __getitem__(self, key):
        return self.home[key][key]


def planes(tiers, scope, device):
    """Put each requested plane on the fastest tier that admits it and opens, in request order.

    A directory that its file system or the store refuses falls through to the next tier. Directories of
    equal bandwidth stripe the plane; one that refuses leaves the stripe to the others.
    """
    placed = [0] * len(tiers)
    pin = any(tier.name == "pinned" for tier in tiers)  # scratch_tiers lists it only below a discrete device

    def place(name, shape, dtype, keys):
        keys, slot = list(keys), math.prod(shape) * dtype.itemsize

        def open_on(i, share):
            """The plane of ``share`` on tier ``i``, or None after its refusal is printed."""
            tier = tiers[i]
            try:
                if not tier.admits(placed[i] + slot * len(share)):
                    return None
                if tier.name in MEMORY:
                    return _Slab(shape, dtype, share, device if tier.name == "device" else "cpu", tier.name == "pinned")
                from .perturbed_x_cache import ExactCotangentScratch
                records = [dict(name=f"cotangent-{a}-{b}", dtype=str(dtype), shape=list(shape), tensor_bytes=slot)
                           for a, b in share]
                return _Disk(ExactCotangentScratch(records, directory=tier.name, max_bytes=slot * len(share), rdma=tier.rdma),
                             tier.numa_bind, shape, dtype, pin)
            except (OSError, ValueError) as error:  # an unreadable directory, such as a missing mount, or a refused one
                print(f"[scratch] {name} plane skips tier {tier.name}: {error}", flush=True)

        for _, group in groupby(range(len(tiers)), lambda i: tiers[i].name if tiers[i].name in MEMORY else tiers[i].bytes_per_second):
            members = list(group)
            while members:
                k = min(len(members), len(keys)) or 1
                with ExitStack() as attempt:  # a member that refuses closes the stores opened beside it
                    opened = []
                    for i in members[:k]:
                        plane = open_on(i, keys[len(opened)::k])
                        if plane is None:
                            break
                        if isinstance(plane, _Disk):
                            attempt.callback(plane.store.close)
                        opened.append(plane)
                    else:
                        scope.push(attempt.pop_all())
                        for n, (i, plane) in enumerate(zip(members, opened)):
                            nbytes, mode = slot * len(keys[n::k]), ""
                            if isinstance(plane, _Disk):  # The next guard reading already includes a live memory slab.
                                placed[i] += nbytes
                                mode = f" ({plane.store.io_mode} I/O)"
                            print(f"[scratch] {name} plane: {nbytes} bytes on tier {tiers[i].name}{mode}", flush=True)
                        return opened[0] if k == 1 else _Stripe(opened, keys)
                del members[len(opened)]
        raise RuntimeError(f"no scratch tier admits the {name} plane ({slot * len(keys)} bytes)")
    return place
