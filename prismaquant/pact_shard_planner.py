"""Plan contiguous Stage 1 scores. Each shard runs its own sweep through the head."""
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import isfinite


@dataclass(frozen=True)
class HostEnvelope:
    """Usable bytes after host floors. Speed is relative to the layer profiles."""

    name: str
    device_bytes: int
    host_bytes: int = 0
    uma: bool = True
    speed: float = 1.0
    startup_s: float = 0.0

    def admits(self, device: int, boundary: int) -> bool:
        # hardware_tiers.planes places a whole plane on one tier.
        if self.uma:
            return device + boundary <= min(self.device_bytes, self.host_bytes or self.device_bytes)
        return device <= self.device_bytes and boundary <= max(self.device_bytes - device, self.host_bytes)


@dataclass(frozen=True)
class LayerCostProfile:
    """One decoder layer in forward order. Workspace is additional live device memory."""

    forward_s: float
    reverse_s: float
    score_s: float
    score_workspace_bytes: int = 0


@dataclass(frozen=True)
class ShardSlice:
    host: str
    first: int
    last: int
    cost_s: float
    boundary_slots: int
    boundary_bytes: int
    peak_bytes: int


@dataclass(frozen=True)
class ShardPlan:
    shards: tuple[ShardSlice, ...]
    makespan_s: float


def plan_shards(
    layers: Sequence[LayerCostProfile], hosts: Sequence[HostEnvelope], *,
    boundary_slot_bytes: int, prelude_bytes: int = 160 * 1024 * 1024,
    write_behind_bytes: int = 0, beside_bytes: int = 0, head_peak_bytes: int = 0,
    allocator_margin_bytes: int = 0,
) -> ShardPlan:
    """Use one shard per available host when possible. Minimize the longest host time.

    Include the resident cotangent and teacher in beside_bytes and fixed head time in startup_s.
    All hosts run in parallel. Each host runs its assigned shards in series.
    """
    count = len(layers)
    if not count or not hosts:
        raise ValueError("Stage 1 needs layers and hosts")
    fixed = (prelude_bytes, write_behind_bytes, beside_bytes, head_peak_bytes, allocator_margin_bytes)
    sizes = [*fixed, boundary_slot_bytes, *(layer.score_workspace_bytes for layer in layers)]
    times = [t for layer in layers for t in (layer.forward_s, layer.reverse_s, layer.score_s)]
    for host in hosts:
        if (not isinstance(host.name, str) or not host.name.strip() or type(host.uma) is not bool
                or type(host.speed) not in (float, int) or not isfinite(host.speed) or host.speed <= 0):
            raise ValueError("invalid Stage 1 host")
        sizes.extend((host.device_bytes, host.host_bytes))
        times.append(host.startup_s)
    if len({host.name for host in hosts}) != len(hosts):
        raise ValueError("duplicate Stage 1 host")
    if any(type(b) is not int or b < 0 for b in sizes) or not boundary_slot_bytes:
        raise ValueError("invalid Stage 1 byte count")
    if any(type(t) not in (float, int) or not isfinite(t) or t < 0 for t in times):
        raise ValueError("invalid Stage 1 time")

    # Every shard runs the full forward pass. Only scoring stops at last.
    sweep = sum(layer.forward_s for layer in layers)
    fixed_bytes = sum(fixed)
    options = [[] for _ in layers]
    minimum = [0] * (count + 1)
    for first in reversed(range(count)):
        sweep += layers[first].reverse_s
        # LayerMajor._slot stores inputs 1..count, including the head. From zero-based
        # first onward it keeps count-first+1 inputs, plus at most two earlier rolling slots.
        slots = min(count, count - first + 3)
        boundary = slots * boundary_slot_bytes
        workspace = 0
        work = sweep
        for last in range(first, count):
            work += layers[last].score_s
            workspace = max(workspace, layers[last].score_workspace_bytes)
            device = fixed_bytes + workspace
            choices = tuple(i for i, h in enumerate(hosts) if h.admits(device, boundary))
            if not choices:
                break
            options[first].append((work, slots, boundary, device + boundary, choices))
        if not options[first]:
            raise ValueError(f"no host can fit Stage 1 layer {first}")
        # Removing leading layers can only release memory. The longest fit gives the minimum count.
        minimum[first] = 1 + minimum[first + len(options[first])]

    @cache
    def partition(first: int, left: int, repeats: int, loads: tuple[float | None, ...]) -> ShardPlan | None:
        """Close a host after its last shard. Only a repeated host needs a running sum."""
        if not left:
            return ShardPlan((), 0.0)
        best = None
        earliest = count if left == 1 else first + 1
        latest = min(count - left + 1, first + len(options[first]))
        for stop in range(earliest, latest + 1):
            if minimum[stop] > left - 1:
                continue
            work, slots, boundary, peak, choices = options[first][stop - first - 1]
            equivalent = set()
            for i in choices:
                h = hosts[i]
                state = h.device_bytes, h.host_bytes, h.uma, h.speed, h.startup_s, loads[i]
                if loads[i] is None or state in equivalent:
                    continue
                equivalent.add(state)
                cost = h.startup_s + work / h.speed
                total = loads[i] + cost
                if not isfinite(total):
                    raise ValueError("Stage 1 time overflow")
                if best and total >= best.makespan_s:
                    continue
                for reuse in (False, True) if repeats else (False,):
                    updated = loads[:i] + (total if reuse else None,) + loads[i + 1:]
                    tail = partition(stop, left - 1, repeats - reuse, updated)
                    if tail and (best is None or max(total, tail.makespan_s) < best.makespan_s):
                        shard = ShardSlice(h.name, first, stop - 1, cost, slots, boundary, peak)
                        best = ShardPlan((shard, *tail.shards), max(total, tail.makespan_s))
        return best

    # Try distinct hosts first. An unusable host must not cause another full sweep.
    idle = (0.0,) * len(hosts)
    for shards in range(min(count, len(hosts)), minimum[0] - 1, -1):
        result = partition(0, shards, 0, idle)
        if result:
            return result
    for repeats in range(max(1, minimum[0] - len(hosts)), minimum[0]):
        result = partition(0, minimum[0], repeats, idle)
        if result:
            return result
    raise ValueError("no feasible Stage 1 partition")
