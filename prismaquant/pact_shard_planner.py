"""Partition an ordered Stage 1 roster over a full decoder traversal. State which measured hosts can run each role."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from functools import cache
from math import isfinite
import re

from .contract_checks import Contract
from .pact_planning_contracts import layer_major_slot_count as layer_major_slot_count

_check = Contract()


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


HOST_ELIGIBILITY_SCHEMA = "prismaquant.host_eligibility.v1"
HOST_EVIDENCE_SCHEMA = "prismaquant.host_evidence.v1"
#: The device ISA names of each GPU runtime.
_DEVICES = {"cuda": re.compile(r"sm_[0-9]+[a-z]?"), "rocm": re.compile(r"gfx[0-9a-f]+")}
#: Each role needs its own measurement. A qualification for one role never admits a host to another role.
HOST_ROLES = ("capture", "probe", "encode", "timing", "serving")
SPARK_SHARED_GIB = 36


@dataclass(frozen=True)
class Qualification:
    """One measured role of one host. Hosts of one numeric class passed the same exact parity gate.

    ``rate`` is the measured throughput relative to one GB10. ``image`` and ``kernel`` name what the measurement
    ran. Only a built-in host can omit them: there the campaign's own pins decide.
    """

    numeric_class: str
    rate: float = 1.0
    image: str | None = None
    kernel: str | None = None
    evidence: Mapping | None = None


@dataclass(frozen=True)
class HostCapability:
    """Schedulable resources, measured memory and separate role qualifications of one host."""

    host: str
    platform: str
    device: str | None
    gpus: int
    cores: int
    memory_gib: int
    qualifications: Mapping[str, Qualification]
    device_bytes: int = 0
    host_bytes: int = 0
    uma: bool = True
    shares_per_gpu: int = 1
    exclusive_pools: tuple[str, ...] = ()
    host_only: bool = False
    shared_memory_gib: int | None = None
    scratch: tuple[str, str] | None = None

    @classmethod
    def measured(cls, record):
        """Read one host of a pinned eligibility document. Every claim of a new host is explicit.

        Such a host is always ``host_only``: it takes its measured GPU roles, and no CPU job or multi-node rank.
        """
        names = {f.name for f in fields(cls)} - {"host_only"}
        required = {"host", "platform", "device", "gpus", "cores", "memory_gib", "qualifications", "device_bytes",
                    "host_bytes", "uma", "scratch", "shares_per_gpu"}
        _check.require(isinstance(record, Mapping) and required <= record.keys() <= names, "incomplete or unknown host fields")
        host = _check.string(record["host"], where="host")
        roles = _check.mapping(record["qualifications"], where=f"qualifications of {host}")
        _check.require(roles and roles.keys() <= set(HOST_ROLES), f"{host} names an unknown role")
        _check.require(type(record["uma"]) is bool, f"{host}: uma must be a boolean")
        for key in ("gpus", "cores", "memory_gib", "shares_per_gpu"):
            _check.integer(record[key], where=f"{host} {key}", minimum=1)
        runtime = _check.string(record["platform"], where="platform").partition("-")[2]
        _check.require(runtime in _DEVICES, f"{host}: unknown GPU runtime in platform {record['platform']}")
        _check.string(record["device"], where="device", pattern=_DEVICES[runtime])
        for key in ("scratch", "exclusive_pools"):
            _check.require(isinstance(record.get(key, []), list), f"{host}: {key} must be a list")
            for item in record.get(key, []):
                _check.string(item, where=f"{host} {key}")
        _check.require(len(record["scratch"]) == 2, f"{host}: scratch needs a root and its filesystem")
        _check.absolute_posix_path(record["scratch"][0], where=f"{host} scratch")
        shared = record.get("shared_memory_gib")
        _check.require(shared is not None or not record["uma"], f"{host}: a unified-memory host needs shared_memory_gib")
        if shared is not None:
            _check.integer(shared, where=f"{host} shared_memory_gib", minimum=1, maximum=record["memory_gib"])
        _check.integer(record["device_bytes"], where="device_bytes", minimum=1)
        _check.integer(record["host_bytes"], where="host_bytes", minimum=0 if record["uma"] else 1)
        measured = {}
        for role, item in roles.items():
            where = f"{host} {role}"
            _check.require(isinstance(item, Mapping) and item.keys() == {f.name for f in fields(Qualification)},
                           f"{where} needs numeric_class, rate, image, kernel and evidence")
            for key in ("numeric_class", "image", "kernel"):
                _check.string(item[key], where=f"{where} {key}")
            _check.require(isinstance(item["evidence"], Mapping) and item["evidence"].keys() == {"path", "sha256"},
                           f"{where} needs an evidence pin")
            measured[role] = Qualification(**item)
            HostEnvelope(host, 1, speed=item["rate"]).relative_speed()
        lists = {k: tuple(record[k]) for k in ("scratch", "exclusive_pools") if k in record}
        return cls(**(record | lists | dict(qualifications=measured, host_only=True)))

    def attest(self, role, evidence):
        """Refuse a qualification whose evidence file does not state the same measured facts.

        A host whose device differs from its numeric class also needs the exact parity count against that class.
        """
        held = self.qualifications[role]
        claims = dict(schema=HOST_EVIDENCE_SCHEMA, role=role, **{k: getattr(self, k) for k in (
            "host", "platform", "device", "gpus", "shares_per_gpu", "uma", "device_bytes", "host_bytes")},
            **{k: getattr(held, k) for k in ("numeric_class", "rate", "image", "kernel")})
        where = f"{self.host} {role} evidence"
        _check.mapping(evidence, where=where)
        wrong = [k for k, v in claims.items() if type(evidence.get(k)) is not type(v) or evidence[k] != v]
        _check.require(not wrong, f"{where} does not attest {', '.join(wrong)}")
        if held.numeric_class != self.device:
            parity = _check.mapping(evidence.get("parity"), where=f"{where} parity")
            _check.require(parity.get("device") == held.numeric_class, f"{where} does not attest parity with {held.numeric_class}")
            _check.integer(parity.get("different"), where=f"{where} different", minimum=0, maximum=0)
            _check.integer(parity.get("compared"), where=f"{where} compared", minimum=1)

    def shortage(self, memory_bytes, device_bytes):
        """Say why the measured memory cannot hold a request, or return None. The scheduler's own memory is no measurement.

        ``device_bytes`` is the stage's device footprint, or None if nothing states it. Unified memory holds both.
        """
        if self.uma:
            usable, needed = min(self.device_bytes, self.host_bytes or self.device_bytes), max(memory_bytes, device_bytes or 0)
            return None if needed <= usable else f"{self.host} has too little measured memory"
        if device_bytes is None:
            return f"{self.host} is a discrete device and this stage states no device_memory_gib"
        if memory_bytes > self.host_bytes or device_bytes > self.device_bytes:
            return f"{self.host} has too little measured memory"
        return None

    def envelope(self, role):
        return HostEnvelope(self.host, self.device_bytes, host_bytes=self.host_bytes, uma=self.uma,
                            speed=self.qualifications[role].rate)

    def refusal(self, role, *, image=None, kernel=None, device_bytes=0, boundary_bytes=0):
        """Say why this host cannot run ``role`` with the campaign's pins, or return None."""
        held = self.qualifications.get(role)
        if held is None:
            return f"{self.host} has no {role} qualification"
        for name, wanted in (("image", image), ("kernel", kernel)):
            if getattr(held, name) not in (None, wanted):
                return f"{self.host} is qualified for {role} with another {name}"
        if not self.envelope(role).admits(device_bytes, boundary_bytes):
            return f"{self.host} has too little measured memory for {role}"
        return None


@dataclass(frozen=True)
class HostFleet:
    """One versioned host generation. A stage population that must agree bit for bit uses one numeric class."""

    generation: int
    hosts: tuple[HostCapability, ...]

    def __post_init__(self):
        names = [h.host for h in self.hosts]
        _check.require(names and len(set(names)) == len(names), "duplicate host in the eligibility generation")
        for role in HOST_ROLES:
            classes = {}
            for h in self.hosts:
                if role in h.qualifications:
                    # Each encoded wire names its producer. Other roles have no such record, so they mix nothing.
                    key = h.platform if role == "encode" else role
                    classes.setdefault(key, set()).add(h.qualifications[role].numeric_class)
            _check.require(all(len(c) == 1 for c in classes.values()), f"{role} hosts have different numeric classes")

    def extended(self, document):
        """Add the measured hosts of a pinned document. The built-in hosts and their order do not change."""
        _check.require(isinstance(document, Mapping) and document.keys() == {"schema", "generation", "hosts"}
                       and document["schema"] == HOST_ELIGIBILITY_SCHEMA and isinstance(document["hosts"], list)
                       and document["hosts"], "invalid host eligibility document")
        generation = _check.integer(document["generation"], where="generation", minimum=self.generation + 1)
        return HostFleet(generation, (*self.hosts, *map(HostCapability.measured, document["hosts"])))

    def host(self, name):
        found = [h for h in self.hosts if h.host == name]
        _check.require(found, f"{name} is not in the eligibility generation")
        return found[0]

    def __contains__(self, host):
        return any(h.host == host for h in self.hosts)

    def admitted(self, role, *, platform=None, **needs):
        """The hosts that can run ``role`` in inventory order."""
        return tuple(h for h in self.hosts if platform in (None, h.platform) and h.refusal(role, **needs) is None)

    def names(self, role, **needs):
        return tuple(h.host for h in self.admitted(role, **needs))


_SPARK_ROLES = dict.fromkeys(HOST_ROLES, Qualification("sm_121"))
#: Generation 1 keeps the placement policy of PrismaQuant #5489. Later hosts come from a pinned document.
BUILTIN_FLEET = HostFleet(1, (
    HostCapability("dl380g10", "x86_64", None, 0, 40, 128, {}),
    HostCapability("celestia", "x86_64-rocm", "gfx1201", 1, 6, 24, dict(encode=Qualification("gfx1201", 0.88)),
                   12 << 30, 61 << 30, False, host_only=True),
    *(HostCapability(h, "aarch64-cuda", "sm_121", 1, 10, 108, _SPARK_ROLES, 120 << 30, shares_per_gpu=4,
                     exclusive_pools=("gb10",), shared_memory_gib=SPARK_SHARED_GIB) for h in ("sparky", "sparklina")),
))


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
