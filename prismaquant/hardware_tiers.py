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
from bisect import bisect_left
import math
import mmap
import os
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from itertools import groupby
from numbers import Real
from pathlib import Path
from typing import NamedTuple

from .memory_management import Capability, capability, pinned_allocation_bytes  # noqa: F401  (capability: its one home)

MEMORY = ("device", "pinned")
HEADROOM = 0.10  # the part of its file system that a scratch directory leaves free
BLOCK_DEVICES = Path("/sys/dev/block")


class Tier(NamedTuple):
    name: str  # "device", "pinned" or a scratch directory
    bytes_per_second: float
    admits: Callable[[int], bool]  # whether the tier can hold this many additional bytes of planes
    rdma: bool = False
    numa_bind: Callable[[int, int], object] | None = None  # places the host buffers an rdma tier's reads fill
    host_fits: Callable[[int], bool] | None = None  # whether the host holds this many bytes of a directory's staging buffers
    max_bytes: float = math.inf  # cumulative byte ceiling across planes placed on this tier
    hca: str | None = None  # the HCA that an rdma tier's bytes cross, when it is declared


def _disk_room(path, ceiling=math.inf, headroom=HEADROOM):
    """The bytes a directory can still take under its ceiling, with ``headroom`` of its file system left free."""
    usage = shutil.disk_usage(path)
    return min(ceiling, usage.free - headroom * usage.total)


def _usable_rate(rate):
    """Whether a rate can weigh a tier: a finite positive number. Zero is a tier nobody measured."""
    return isinstance(rate, Real) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0


def scratch_tiers(cap, declared, *, fits, beside=(0, 0), headroom=HEADROOM, binder=None):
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
    declared = declared_scratch_tiers(declared)
    for d in declared:
        rate = d.get("bytes_per_second", 0)
        if not _usable_rate(rate) and (rate != 0 or isinstance(rate, bool)):
            raise ValueError(f"invalid scratch tier {d}: bytes_per_second is a finite positive number")
    placed = [(d, *bound(d)) for d in declared]
    def disk_tier(d, hook):
        limit = d.get("max_bytes", math.inf)
        return Tier(d["path"], d.get("bytes_per_second", 0),
                    lambda nbytes: nbytes <= _disk_room(d["path"], limit, headroom),
                    d.get("rdma", False), hook, host_fits, limit, d.get("hca"))
    return memory + [disk_tier(d, hook) for d, available, hook in placed if available]


def _link(tier):
    """The link that a directory's bytes cross. Directories on one link do not add their rates.

    Two partitions of one drive are that drive. A device with no block-device entry (ZFS, btrfs) is itself.
    """
    if tier.rdma:
        return "rdma", tier.hca
    try:
        device = os.stat(tier.name).st_dev
        entry = BLOCK_DEVICES / f"{os.major(device)}:{os.minor(device)}"
        if (entry / "partition").exists():
            return os.makedev(*map(int, (entry.resolve().parent / "dev").read_text().split(":")))
        return device
    except OSError:  # an absent mount: ``planes`` prints its refusal and skips it
        return tier.name


def _links(tiers):
    """Each tier's link. An ``rdma`` tier that names no HCA can cross any of them, so then all of them share one."""
    links = [_link(tier) for tier in tiers]
    if any(tier.rdma and tier.hca is None for tier in tiers) and sum(tier.rdma for tier in tiers) > 1:
        print("[scratch] an rdma tier declares no hca: the rdma tiers count as one link", flush=True)
        links = [("rdma", None) if tier.rdma else link for tier, link in zip(tiers, links)]
    return links


def measure_scratch_tiers(declared, *, slot_bytes=1 << 26, slots=8, clock=time.perf_counter):
    """The declared directories with measured rates: each group that is printed starts and runs together.

    The rate is the slower of the two directions, so a shared link gives each of its directories only its share.
    A group is as wide as the I/O engine, and the directories of one link stay beside each other. Each directory
    takes at most the ``slots`` that its ``max_bytes`` and its file system's headroom admit. One that has no room for
    a slot, that the scratch store refuses (such as a missing mount), or that gives no finite positive rate is left out.
    """
    from concurrent.futures import wait
    import torch
    from .io_engine import ENGINE
    from .perturbed_x_cache import ExactCotangentScratch

    def refused(tier, error):
        print(f"[scratch] leaves out tier {tier['path']}: {error}", flush=True)

    def rate(store, stage, together):
        together.wait()
        keys, marks = list(store), [clock()]
        for move in (store.__setitem__, store.read_into):
            for key in keys:
                move(key, stage)
            marks.append(clock())
        seconds = marks[1] - marks[0], marks[2] - marks[1]
        if not all(map(_usable_rate, seconds)):
            raise ValueError(f"the clock gave no finite positive intervals: {seconds}")
        return len(keys) * slot_bytes / max(seconds)

    with ExitStack() as stores:
        opened = []
        for index, tier in enumerate(declared):
            try:
                fit = min(slots, int(max(0, _disk_room(tier["path"], tier.get("max_bytes", math.inf))) // slot_bytes))
                if not fit:
                    raise ValueError(f"no room for one {slot_bytes}-byte slot")
                store = ExactCotangentScratch(
                    [dict(name=f"cotangent-0-{slot}", dtype="uint8", shape=[slot_bytes], tensor_bytes=slot_bytes)
                     for slot in range(fit)],
                    directory=tier["path"], max_bytes=fit * slot_bytes, rdma=tier.get("rdma", False))
                stores.callback(store.close)
                stage = store.aligned_buffer((0, 0), False)
                stage.random_(generator=torch.Generator().manual_seed(0))  # a file system cannot compress it
                opened.append((index, store, stage))
            except (OSError, ValueError, RuntimeError) as error:
                refused(tier, error)
        links = _links([Tier(tier["path"], 0, None, tier.get("rdma", False), hca=tier.get("hca")) for tier in declared])
        opened.sort(key=lambda entry: links.index(links[entry[0]]))
        measured = {}
        for first in range(0, len(opened), ENGINE.width):
            group = opened[first:first + ENGINE.width]
            print(f"[scratch] measures together: {[declared[index]['path'] for index, *_ in group]}", flush=True)
            together = threading.Barrier(len(group), timeout=60)
            futures = [ENGINE.submit(rate, store, stage, together) for _, store, stage in group]
            wait(futures)  # each store outlives its reads, whatever fails beside it
            for (index, *_), future in zip(group, futures):
                try:
                    measured[index] = {**declared[index], "bytes_per_second": future.result()}
                except (OSError, ValueError, RuntimeError) as error:
                    refused(declared[index], error)
    return [measured[index] for index in sorted(measured)]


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


def _shares(keys, rates, room=None, links=None):
    """Each member's keys, or ``None`` when the members lack room: each slot goes where it would finish first.

    The first member wins a tie. For slots of one size and members with room this gives the shortest longest
    transfer. Members of equal rate take turns, and a member whose one slot would end last gets none. ``room`` is
    the slots that each member holds: past it, its slots go to the others. Members of one of ``links`` do not add
    their rates, so a link fills its first member that has room, then the next. A member without a usable rate gets
    nothing, unless no member has one: then all take turns.
    """
    usable = [i for i, rate in enumerate(rates) if _usable_rate(rate)]
    if not usable:
        usable, rates = range(len(rates)), [1] * len(rates)
    room = [math.inf] * len(rates) if room is None else room
    links = range(len(rates)) if links is None else links
    shares, load = [[] for _ in rates], dict.fromkeys(links, 0)
    for key in keys:
        heads = {}
        for i in usable:
            if len(shares[i]) < room[i]:
                heads.setdefault(links[i], i)
        if not heads:
            return None
        i = min(heads.values(), key=lambda i: (load[links[i]] + 1) / rates[i])
        shares[i].append(key)
        load[links[i]] += 1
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

    ``weighted`` first stripes a plane over the links, in proportion to their rates (:func:`measure_scratch_tiers`)
    and up to each directory's room. A directory that refuses its share leaves it to the next one on its link and to
    the other links. When fewer than two links take part, the plane goes whole to one tier: directories that share a
    link never stripe.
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

        def slots_on(i):
            """How many of the plane's slots tier ``i`` admits."""
            tier = tiers[i]
            try:
                ceiling = int(min(len(keys) * slot, max(0, tier.max_bytes - placed[i])) // slot)
                return bisect_left(range(1, ceiling + 1), True, key=lambda n: not tier.admits(n * slot))
            except OSError as error:
                print(f"[scratch] {name} plane skips tier {tier.name}: {error}", flush=True)
                return 0

        if weighted:  # memory, then a stripe over the rated directories, then each directory whole
            order = sorted(range(len(tiers)), key=lambda i: (
                tiers[i].name not in MEMORY, not _usable_rate(tiers[i].bytes_per_second)))  # stable: fastest first
            whole = [(False, [i]) for i in order]
            memory = sum(tier.name in MEMORY for tier in tiers)
            rated = [i for i in order[memory:] if _usable_rate(tiers[i].bytes_per_second)]
            groups = [*whole[:memory], (True, rated), *whole[memory:]]
        else:
            groups = [(False, list(group)) for _, group in groupby(range(len(tiers)), lambda i: (
                tiers[i].name if tiers[i].name in MEMORY else tiers[i].bytes_per_second))]
        for striped, members in groups:
            rates = [tiers[i].bytes_per_second for i in members]
            links = _links([tiers[i] for i in members]) if striped else members
            room = [slots_on(i) if striped else math.inf for i in members]
            while any(room) and (shares := _shares(keys, rates, room, links)) is not None:
                homes = [(i, share) for i, share in zip(members, shares) if share] or [
                    (next(i for i, slots in zip(members, room) if slots), [])]
                if striped and len(homes) > 1 and len({link for link, share in zip(links, shares) if share}) < 2:
                    break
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
                room[members.index(homes[len(opened)][0])] = 0
        raise RuntimeError(f"no scratch tier admits the {name} plane ({slot * len(keys)} bytes)")
    return place
