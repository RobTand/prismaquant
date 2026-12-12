"""Device capability and bandwidth-ordered scratch tiers.

The facts come from the device, never from a host name. On unified memory the
device and the host share one physical pool: a host copy frees nothing, so host
RAM is never a spill tier there. Below a discrete device, pinned host RAM is the
first tier. Storage tiers follow in their declared bandwidth order. The scratch
store refuses network and RAM file systems, except a tier declared ``rdma``: an
NFS mount over RDMA, such as a RAM disk on another host. Never declare a ZFS
export as a spill tier.
"""
import math
import shutil
from collections.abc import Callable
from typing import NamedTuple


class Capability(NamedTuple):
    kind: str  # "cuda", "mps" or "cpu"
    unified: bool  # one physical pool serves the device and the host
    device_bytes: int

    @property
    def allow_host_ram_spill(self):
        """Host RAM is a spill tier only below a discrete device; on unified memory a host copy frees nothing."""
        return not self.unified


def capability(device):
    """The device reports unified memory (``is_integrated``); no environment setting overrides it.

    Only an explicit ``is_integrated == False`` is discrete. A missing or ``None`` report is unified, so the
    host-spill tier fails closed.
    """
    import os
    import torch

    device = torch.device(device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        # Host spill needs an explicit discrete report; a driver that does not state it is one shared pool.
        integrated = getattr(props, "is_integrated", None)
        return Capability("cuda", integrated is None or bool(integrated), int(props.total_memory))
    # One pool serves a CPU or Apple device; the physical page count reads the same on Linux and macOS.
    return Capability(device.type, True, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


class Tier(NamedTuple):
    name: str  # "device", "pinned" or a scratch directory
    bytes_per_second: float
    admits: Callable[[int], bool]  # whether the tier can hold this many bytes of planes
    rdma: bool = False
    numa_bind: Callable[[int, int], object] | None = None  # places the host buffers an rdma tier's reads fill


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
    for d in declared:
        if set(d) - {"path", "bytes_per_second", "max_bytes", "rdma", "hca"} or (d.get("rdma") and "max_bytes" not in d):
            raise ValueError(f"invalid scratch tier {d}: an rdma tier declares max_bytes")
    def admits_disk(path, cap=math.inf):
        def admits(nbytes):
            usage = shutil.disk_usage(path)
            return nbytes <= min(cap, usage.free - headroom * usage.total)
        return admits

    device, host = beside
    memory = [Tier("device", math.inf, lambda nbytes: fits(cpu_bytes=host, device_bytes=device + nbytes))]
    if cap.allow_host_ram_spill:
        memory.append(Tier("pinned", math.inf, lambda nbytes: fits(cpu_bytes=host + nbytes, device_bytes=device)))
    disks = sorted(declared, key=lambda tier: -tier.get("bytes_per_second", 0))
    def bound(d):
        try:
            return True, binder(d) if binder and d.get("rdma") else None
        except LookupError as error:  # a declared HCA this host lacks: the tier is unavailable here, the next one serves
            print(f"[scratch] skips rdma tier {d['path']}: {error}", flush=True)
            return False, None
    placed = [(d, *bound(d)) for d in disks]
    return memory + [Tier(d["path"], d.get("bytes_per_second", 0), admits_disk(d["path"], d.get("max_bytes", math.inf)),
                          d.get("rdma", False), hook) for d, available, hook in placed if available]


class _Pinned(dict):
    def __setitem__(self, key, tensor):
        super().__setitem__(key, tensor.detach().cpu().pin_memory())


class _Slab:
    """A device plane as one allocation made at placement.

    Its slots never share allocator segments with transients, and the guard's reading holds all its bytes from the start.
    """
    def __init__(self, shape, dtype, keys, device):
        import torch
        self.slots, self.written = dict(zip(keys, torch.empty((len(keys), *shape), dtype=dtype, device=device))), set()

    def __setitem__(self, key, tensor):
        self.slots[key].copy_(tensor)
        self.written.add(key)

    def __getitem__(self, key):
        if key not in self.written:
            raise KeyError(key)
        return self.slots[key]


class _Disk:
    def __init__(self, store, numa_bind=None, shape=None, dtype=None):
        self.store, self.numa_bind, self.shape, self.dtype = store, numa_bind, shape, dtype

    def __setitem__(self, key, tensor):
        self.store[key] = tensor.detach().cpu()

    def __getitem__(self, key):
        if self.numa_bind is None:
            return self.store[key]
        # An rdma tier's read fills pages that only this tensor owns, bound before their first touch: mbind
        # moves whole pages, so a heap tensor would drag its neighbours' pages along. The mapping is page
        # aligned, which any direct-I/O grid divides, and it ends with the tensor.
        import mmap
        import torch
        size = math.prod(self.shape) * self.dtype.itemsize
        pages = mmap.mmap(-1, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)
        flat = torch.frombuffer(pages, dtype=torch.uint8)
        self.numa_bind(flat.data_ptr(), len(pages))
        return self.store.read_into(key, flat[:size].view(self.dtype).view(self.shape))


def planes(tiers, scope, device):
    """Put each requested plane on the fastest tier that admits it and opens, in request order.

    A directory that its file system or the store refuses falls through to the next tier.
    """
    placed = [0] * len(tiers)

    def place(name, shape, dtype, keys):
        slot = math.prod(shape) * dtype.itemsize
        total = slot * len(keys)
        for i, tier in enumerate(tiers):
            try:
                if not tier.admits(placed[i] + total):
                    continue
            except OSError as error:  # an unreadable directory, such as a missing mount
                print(f"[scratch] {name} plane skips tier {tier.name}: {error}", flush=True)
                continue
            if tier.name in ("device", "pinned"):
                plane = _Slab(shape, dtype, keys, device) if tier.name == "device" else _Pinned()
            else:
                from .perturbed_x_cache import ExactCotangentScratch
                try:
                    store = ExactCotangentScratch([dict(name=f"cotangent-{a}-{b}", dtype=str(dtype), shape=list(shape),
                                                        tensor_bytes=slot) for a, b in keys],
                                                  directory=tier.name, max_bytes=total, rdma=tier.rdma)
                except (OSError, ValueError) as error:
                    print(f"[scratch] {name} plane skips tier {tier.name}: {error}", flush=True)
                    continue
                scope.callback(store.close)
                plane = _Disk(store, tier.numa_bind, shape, dtype)
            if tier.name != "device":  # The next guard reading already includes the live slab.
                placed[i] += total
            print(f"[scratch] {name} plane: {total} bytes on tier {tier.name}", flush=True)
            return plane
        raise RuntimeError(f"no scratch tier admits the {name} plane ({total} bytes)")
    return place
