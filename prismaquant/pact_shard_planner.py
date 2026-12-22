"""Partition an ordered Stage 1 roster over a full decoder traversal."""
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import isfinite

from .pact_planning_contracts import layer_major_slot_count as layer_major_slot_count


@dataclass(frozen=True)
class HostEnvelope:
    """Usable bytes after host floors. Speed is relative to the layer profiles."""

    name: str
    device_bytes: int
    host_bytes: int = 0
    uma: bool = True
    speed: float = 1.0
    startup_s: float = 0.0

    def relative_speed(self, overrides=None):
        speed = self.speed if overrides is None else overrides.get(self.name, self.speed)
        if type(speed) not in (float, int) or not isfinite(speed) or speed <= 0:
            raise ValueError(f"invalid speed for {self.name}")
        return speed

    def admits(self, device: int, boundary: int) -> bool:
        # hardware_tiers.planes places a whole plane on one tier.
        if self.uma:
            return device + boundary <= min(self.device_bytes, self.host_bytes or self.device_bytes)
        return device <= self.device_bytes and boundary <= max(self.device_bytes - device, self.host_bytes)


@dataclass(frozen=True)
class LayerCostProfile:
    """Traversal and score costs for one position. Fixed positions use score costs for decode."""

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
    allocator_margin_bytes: int = 0, head: LayerCostProfile | None = None,
    score_layers: Sequence[int] | None = None, fixed_layers: Sequence[int] = (), max_span_layers: int | None = None,
) -> ShardPlan:
    """Use one shard per available host when possible. Minimize the longest host time.

    Supply all decoder profiles. An optional head has position L. Each sweep pays its traversal
    time. Without a head profile, include head time in startup_s as before. Include the teacher
    and resident cotangent in beside_bytes. Score only the requested positions (default all).
    Fixed-only positions decode before scratch placement. They need no reverse sweep.
    All hosts run in parallel. Each host runs its assigned shards in series.
    """
    if not layers or not hosts:
        raise ValueError("Stage 1 needs layers and hosts")
    if max_span_layers is not None and (type(max_span_layers) is not int or max_span_layers < 1):
        raise ValueError("invalid Stage 1 max_span_layers")
    profiles = layers if head is None else (*layers, head)
    if score_layers is None:
        score_layers = [i for i in range(len(profiles)) if i not in fixed_layers]
    positions = [*score_layers, *fixed_layers]
    if (any(type(i) is not int or not 0 <= i < len(profiles) for i in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("invalid Stage 1 layer roster")
    positions.sort()
    count = len(positions)
    fixed = set(fixed_layers)
    sizes = [prelude_bytes, write_behind_bytes, beside_bytes, head_peak_bytes, allocator_margin_bytes,
             boundary_slot_bytes, *(layer.score_workspace_bytes for layer in profiles)]
    times = [t for layer in profiles for t in (layer.forward_s, layer.reverse_s, layer.score_s)]
    for host in hosts:
        if not isinstance(host.name, str) or not host.name.strip() or type(host.uma) is not bool:
            raise ValueError("invalid Stage 1 host")
        sizes.extend((host.device_bytes, host.host_bytes))
        times.append(host.startup_s)
    speeds = [host.relative_speed() for host in hosts]
    if len({host.name for host in hosts}) != len(hosts):
        raise ValueError("duplicate Stage 1 host")
    if any(type(b) is not int or b < 0 for b in sizes) or not boundary_slot_bytes:
        raise ValueError("invalid Stage 1 byte count")
    if any(type(t) not in (float, int) or not isfinite(t) or t < 0 for t in times):
        raise ValueError("invalid Stage 1 time")

    # Traversal includes gaps. Partition only the requested positions.
    sweep = sum(layer.forward_s for layer in profiles)
    sweeps = [0.] * len(profiles)
    for i in reversed(range(len(profiles))):
        sweep += profiles[i].reverse_s
        sweeps[i] = sweep
    resident = beside_bytes + allocator_margin_bytes
    options = [[] for _ in positions]
    minimum = [count + 1] * count + [0]
    for first in reversed(range(count)):
        slots = boundary = device = decode = 0
        work = 0.
        for pos in positions[first:]:
            if max_span_layers is not None and pos - positions[first] >= max_span_layers:
                break
            layer = profiles[pos]
            if pos in fixed:
                decode = max(decode, resident + layer.score_workspace_bytes)
            else:
                if not slots:
                    work += sweeps[pos]
                    slots = layer_major_slot_count(len(layers), pos)
                    boundary = slots * boundary_slot_bytes
                device = max(device, resident + prelude_bytes + write_behind_bytes
                             + max(head_peak_bytes, layer.score_workspace_bytes))
            work += layer.score_s
            choices = tuple(i for i, h in enumerate(hosts) if h.admits(device, boundary) and h.admits(decode, 0))
            if not choices:
                break
            options[first].append((work, slots, boundary, max(decode, device + boundary), choices))
        # On a one- or two-layer decoder the head alone needs more slots than a joint sweep.
        if options[first]:
            minimum[first] = 1 + min(minimum[first + 1:first + 1 + len(options[first])])
    if minimum[0] > count:
        raise ValueError(f"no host can fit Stage 1 layer {positions[options.index([])]}")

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
                cost = h.startup_s + work / speeds[i]
                total = loads[i] + cost
                if not isfinite(total):
                    raise ValueError("Stage 1 time overflow")
                if best and total >= best.makespan_s:
                    continue
                for reuse in (False, True) if repeats else (False,):
                    updated = loads[:i] + (total if reuse else None,) + loads[i + 1:]
                    tail = partition(stop, left - 1, repeats - reuse, updated)
                    if tail and (best is None or max(total, tail.makespan_s) < best.makespan_s):
                        shard = ShardSlice(h.name, positions[first], positions[stop - 1], cost, slots, boundary, peak)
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
