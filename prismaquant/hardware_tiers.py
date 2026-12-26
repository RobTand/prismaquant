"""Device capability and bandwidth-ordered scratch tiers.

The facts come from the device, never from a host name. On unified memory the
device and the host share one physical pool: a host copy frees nothing, so host
RAM is never a spill tier there. Below a discrete device, pinned host RAM is the
first tier. Storage tiers follow in their declared bandwidth order, and tiers of
equal bandwidth share a plane slot by slot. ``planes(weighted=True)`` also shares a
plane between storage tiers of unequal bandwidth on separate links, in proportion to
their rates. Memory never joins such a stripe. The scratch store refuses network and
RAM file systems, except a tier declared ``rdma``: an NFS mount over RDMA, such as
a RAM disk on another host. Never declare a ZFS export as a spill tier.
"""
import math
import mmap
import os
import shutil
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from itertools import groupby
from typing import NamedTuple

from .memory_management import Capability, capability, pinned_allocation_bytes  # noqa: F401  (capability: its one home)

MEMORY = ("device", "pinned")


class Tier(NamedTuple):
    name: str  # "device", "pinned" or a scratch directory
    bytes_per_second: float
    admits: Callable[[int], bool]  # whether the tier can hold this many additional bytes of planes
    rdma: bool = False
    numa_bind: Callable[[int, int], object] | None = None  # places the host buffers an rdma tier's reads fill
    host_fits: Callable[[int], bool] | None = None  # whether the host holds this many bytes of a directory's staging buffers
    max_bytes: float = math.inf  # cumulative byte ceiling across planes placed on this tier
    hca: str | None = None  # the HCA that an rdma tier's bytes cross, when it is declared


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
    def host_fits(nbytes):
        return fits(cpu_bytes=host + nbytes, device_bytes=device)
    memory = [Tier("device", math.inf, lambda nbytes: fits(cpu_bytes=host, device_bytes=device + nbytes))]
    if cap.allow_host_ram_spill:
        memory.append(Tier("pinned", math.inf, host_fits))
    def bound(d):
        try:
            return True, binder(d) if binder and d.get("rdma") else None
        except LookupError as error:  # a declared HCA this host lacks: the tier is unavailable here, the next one serves
            print(f"[scratch] skips rdma tier {d['path']}: {error}", flush=True)
            return False, None
    from .perturbed_x_cache import declared_scratch_tiers
    placed = [(d, *bound(d)) for d in declared_scratch_tiers(declared)]
    def disk_tier(d, hook):
        limit = d.get("max_bytes", math.inf)
        return Tier(d["path"], d.get("bytes_per_second", 0), admits_disk(d["path"], limit),
                    d.get("rdma", False), hook, host_fits, limit, d.get("hca"))
    return memory + [disk_tier(d, hook) for d, available, hook in placed if available]


def _link(tier):
    """The link that a directory's bytes cross. Directories on one link do not add their rates."""
    if tier.rdma:
        return "rdma", tier.hca
    try:
        return os.stat(tier.name).st_dev
    except OSError:  # an absent mount: ``planes`` prints its refusal and skips it
        return tier.name


def measure_scratch_tiers(declared, *, slot_bytes=1 << 26, slots=8, clock=time.perf_counter):
    """The declared directories with measured rates: all of them write and read ``slots`` slots together.

    The rate is the slower of the two directions, so a shared link gives each of its directories only its share. A
    directory that the scratch store refuses, such as one that is not mounted on this host, is left out.
    """
    import torch
    from .io_engine import ENGINE
    from .perturbed_x_cache import ExactCotangentScratch

    def rate(tier):
        records = [dict(name=f"cotangent-0-{slot}", dtype="uint8", shape=[slot_bytes], tensor_bytes=slot_bytes)
                   for slot in range(slots)]
        store = ExactCotangentScratch(records, directory=tier["path"], max_bytes=slots * slot_bytes,
                                      rdma=tier.get("rdma", False))
        try:
            stage = store.aligned_buffer((0, 0), False)
            stage.random_(generator=torch.Generator().manual_seed(0))  # a file system cannot compress it
            marks = [clock()]
            for move in (store.__setitem__, store.read_into):
                for key in list(store):
                    move(key, stage)
                marks.append(clock())
        finally:
            store.close()
        return slots * slot_bytes / max(marks[1] - marks[0], marks[2] - marks[1])

    measured = []
    for tier, future in [(tier, ENGINE.submit(rate, tier)) for tier in declared]:
        try:
            measured.append({**tier, "bytes_per_second": future.result()})
        except (OSError, ValueError) as error:
            print(f"[scratch] leaves out tier {tier['path']}: {error}", flush=True)
    return measured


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
    """A plane on one scratch store, moved through ``stages`` staging buffers that it makes at placement.

    The host guard admits their bytes before the plane exists, and a pinned request holds its size rounded up
    to a power of two. A buffer is on the store's direct-I/O grid, so no call takes the store's shared bounce
    buffer. It is pinned below a discrete device and never on unified memory. For an ``rdma`` tier it is whole
    pages that only it owns, bound one time: mbind moves whole pages, so a heap tensor would drag its neighbours'
    pages along, and pinned pages do not move. A read returns a tensor over one buffer; the buffer serves the
    next call when no tensor shares its bytes. When each kept buffer is in use, a call takes a pageable buffer
    for that call only, as each call did before the plane kept buffers: ``planes(stages=)`` is the number of
    calls in flight that never do so.
    A caller that copies a read to a device finishes the copy before it drops the tensor, as the blocking copy in
    ``layer_major._Overlap.get`` does: a ``non_blocking`` copy from a pinned buffer could still be queued when the
    next read fills that buffer.
    """
    def __init__(self, store, tier, shape, dtype, pin, stages):
        self.store, self.numa_bind, self.shape, self.dtype = store, tier.numa_bind, tuple(shape), dtype
        self.size = math.prod(self.shape) * dtype.itemsize
        self.pages = -(-self.size // mmap.PAGESIZE) * mmap.PAGESIZE
        pin = pin and self.numa_bind is None
        held = stages * (self.pages if self.numa_bind else store.aligned_buffer_bytes(next(iter(store)), pin))
        if not tier.host_fits(held):
            raise ValueError(f"the host refuses {stages} staging buffers ({held} bytes)")
        self.free = deque(self._buffer(pin) for _ in range(stages))  # its appends and pops are atomic

    def _buffer(self, pin):
        if self.numa_bind is None:
            return self.store.aligned_buffer(next(iter(self.store)), pin)
        import torch
        pages = mmap.mmap(-1, self.pages)
        flat = torch.frombuffer(pages, dtype=torch.uint8)
        self.numa_bind(flat.data_ptr(), len(pages))
        return flat[:self.size].view(self.dtype).view(self.shape)

    def _stage(self):
        """``(buffer, kept)``: a kept buffer, or a buffer for this call only when each kept one is in use."""
        try:
            return self.free.pop(), True
        except IndexError:
            return self._buffer(False), False

    def __setitem__(self, key, tensor):
        if tuple(tensor.shape) != self.shape or tensor.dtype != self.dtype:  # copy_ would broadcast and convert
            raise ValueError("scratch plane slot changed shape/dtype")
        stage, kept = self._stage()
        try:
            stage.copy_(tensor.detach())
            self.store[key] = stage
        finally:
            if kept:
                self.free.append(stage)

    def __getitem__(self, key):
        import weakref
        import torch
        stage, kept = self._stage()
        if kept:
            # The read's storage holds ``owner``, so it dies with the last tensor on these bytes, and not before.
            owner = stage.view(torch.uint8).numpy()
            weakref.finalize(owner, self.free.append, stage)
            stage = torch.from_numpy(owner).view(self.dtype).view(self.shape)
        return self.store.read_into(key, stage, bounce=False)


def _shares(keys, rates):
    """Each member's keys: slot by slot to the member that would finish it first, the first member on a tie.

    For slots of one size this gives the shortest longest transfer. Members of equal rate take turns, and a member
    whose one slot would end last gets none.
    """
    shares = [[] for _ in rates]
    for key in keys:
        shares[min(range(len(rates)), key=lambda i: (len(shares[i]) + 1) / (rates[i] or 1))].append(key)
    return shares


class _Stripe:
    """A plane whose slots live on several directories, which add their rates."""
    def __init__(self, members, shares):
        self.home = {key: member for member, share in zip(members, shares) for key in share}

    def __setitem__(self, key, tensor):
        self.home[key][key] = tensor

    def __getitem__(self, key):
        return self.home[key][key]


def planes(tiers, scope, device, stages=3, *, weighted=False):
    """Put each requested plane on the fastest tier that admits it and opens, in request order.

    A directory that its file system or the store refuses falls through to the next tier. Directories of
    equal bandwidth stripe the plane; one that refuses leaves the stripe to the others. A directory plane keeps
    at most ``stages`` staging buffers: the default serves one read ahead, one direct read and one write.

    ``weighted`` first stripes a plane over the fastest directory of each link, in proportion to their rates
    (:func:`measure_scratch_tiers`). A member that refuses its share leaves the stripe to the others, and with
    fewer than two the plane goes where it goes without ``weighted``.
    """
    placed = [0] * len(tiers)
    pin = any(tier.name == "pinned" for tier in tiers)  # scratch_tiers lists it only below a discrete device

    def place(name, shape, dtype, keys):
        keys, slot = list(keys), math.prod(shape) * dtype.itemsize

        def open_on(i, share, attempt):
            """The plane of ``share`` on tier ``i``, or None after its refusal is printed."""
            tier, nbytes = tiers[i], slot * len(share)
            try:
                # A pinned slab is one pinned request, and the guard is asked for what that request holds.
                # Live memory slabs and posix_fallocate'd disk stores are already reflected in admits(),
                # so placed[i] enforces only the cumulative max_bytes ceiling across planes on the tier.
                need = pinned_allocation_bytes(nbytes) if tier.name == "pinned" else nbytes
                if not (placed[i] + need <= tier.max_bytes) or not tier.admits(need):
                    return None
                if tier.name in MEMORY:
                    return _Slab(shape, dtype, share, device if tier.name == "device" else "cpu", tier.name == "pinned")
                from .perturbed_x_cache import ExactCotangentScratch
                records = [dict(name=f"cotangent-{a}-{b}", dtype=str(dtype), shape=list(shape), tensor_bytes=slot)
                           for a, b in share]
                store = ExactCotangentScratch(records, directory=tier.name, max_bytes=nbytes, rdma=tier.rdma)
                attempt.callback(store.close)
                return _Disk(store, tier, shape, dtype, pin, min(stages, len(share) + 1))
            except (OSError, ValueError) as error:  # an unreadable directory, such as a missing mount, or a refused one
                print(f"[scratch] {name} plane skips tier {tier.name}: {error}", flush=True)

        groups = [(1, list(group)) for _, group in groupby(range(len(tiers)), lambda i: (
            tiers[i].name if tiers[i].name in MEMORY else tiers[i].bytes_per_second))]
        links = {}
        for i, tier in enumerate(tiers):  # fastest first
            if weighted and tier.name not in MEMORY:
                links.setdefault(_link(tier), i)
        if len(links) > 1:
            groups.insert(sum(tier.name in MEMORY for tier in tiers), (2, list(links.values())))
        for least, members in groups:
            while len(members) >= least:
                shares = _shares(keys, [tiers[i].bytes_per_second for i in members])
                homes = [(i, share) for i, share in zip(members, shares) if share] or [(members[0], [])]
                with ExitStack() as attempt:  # a member that refuses closes the stores opened beside it
                    opened = []
                    for i, share in homes:
                        plane = open_on(i, share, attempt)
                        if plane is None:
                            break
                        opened.append(plane)
                    else:
                        scope.push(attempt.pop_all())
                        for (i, share), plane in zip(homes, opened):
                            nbytes, mode = slot * len(share), ""
                            if isinstance(plane, _Disk):  # Live readings already include prior slabs and fallocated files; placed tracks max_bytes.
                                placed[i] += nbytes
                                mode = f" ({plane.store.io_mode} I/O)"
                            print(f"[scratch] {name} plane: {nbytes} bytes on tier {tiers[i].name}{mode}", flush=True)
                        return opened[0] if len(opened) == 1 else _Stripe(opened, [share for _, share in homes])
                members.remove(homes[len(opened)][0])
        raise RuntimeError(f"no scratch tier admits the {name} plane ({slot * len(keys)} bytes)")
    return place
