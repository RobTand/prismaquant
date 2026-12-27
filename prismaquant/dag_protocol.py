"""Campaign jobs. Only the backend can interpret a submission ID."""

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, asdict, dataclass, field, replace
from enum import StrEnum
from typing import NewType, Protocol

from .contract_checks import Contract
from .dag_identity import DiskUsage, compute_node_key  # noqa: F401

check = Contract()
SubmissionId = NewType("SubmissionId", str)


class JobState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    DEPENDENCY_FAILED = "DEPENDENCY_FAILED"
    UNKNOWN = "UNKNOWN"


class FailureClass(StrEnum):
    UNCLASSIFIED = "UNCLASSIFIED"
    CONTRACT_FAILURE = "CONTRACT_FAILURE"
    RESOURCE_REFUSAL = "RESOURCE_REFUSAL"
    TRANSIENT_INFRA = "TRANSIENT_INFRA"
    #: Work outside the fleet, such as a lab container, held the host. Nothing failed, so this uses up no retry.
    HOST_YIELD = "HOST_YIELD"


#: Another attempt can follow only these.
RETRYABLE = frozenset((FailureClass.TRANSIENT_INFRA, FailureClass.HOST_YIELD))
#: A host that yielded gets no job for this time.
HOST_YIELD_PAUSE_S = 120


class HostYield(RuntimeError):
    """A worker found work outside the fleet on its host, and ran nothing or lost its GPU to it."""


def placement_limits(limits):
    return {check.string(name, where="placement"): check.integer(cap, where=f"slot cap for {name}", minimum=1)
            for name, cap in check.mapping(limits, where="max_concurrent_per_placement").items()}


def _check_host(host):
    check.string(host, where="host")
    check.require(not set(host) & set(",/") and host not in (".", ".."), "invalid host")


@dataclass(frozen=True)
class StorageTier:
    name: str
    bandwidth_gbps: float
    capacity_gib: int
    shared: bool

    def __post_init__(self):
        check.string(self.name, where="tier name")
        check.require(type(self.bandwidth_gbps) in (int, float) and 0 < self.bandwidth_gbps < float("inf"),
                      "tier bandwidth_gbps must be positive and finite")
        check.integer(self.capacity_gib, where="tier capacity_gib", minimum=1)
        check.require(type(self.shared) is bool, "invalid shared tier")


@dataclass(frozen=True)
class HostCapacity:
    host: str
    platform: str
    arch: str
    gpus: int
    cores: int
    memory_gib: int
    shares_per_gpu: int = 1
    exclusive_pools: tuple[str, ...] = ()
    host_only: bool = False
    shared_memory_gib: int | None = None
    uma: bool = False
    storage_tiers: tuple[StorageTier, ...] = ()

    @classmethod
    def from_dict(cls, fields):
        tiers = tuple(t if isinstance(t, StorageTier) else StorageTier(**t) for t in fields.get("storage_tiers", ()))
        return cls(**(fields | dict(exclusive_pools=tuple(fields.get("exclusive_pools", ())), storage_tiers=tiers)))

    def __post_init__(self):
        for name in ("platform", "arch"):
            check.string(getattr(self, name), where=name)
        check.require(self.arch == self.platform.partition("-")[0], "architecture differs from platform")
        _check_host(self.host)
        check.integer(self.gpus, where="gpus", minimum=0)
        for name in ("cores", "memory_gib", "shares_per_gpu"):
            check.integer(getattr(self, name), where=name, minimum=1)
        check.require(type(self.host_only) is bool and type(self.uma) is bool, "invalid host_only or uma")
        if self.shared_memory_gib is not None:
            check.integer(self.shared_memory_gib, where="shared_memory_gib", minimum=1, maximum=self.memory_gib)
        pools = self.exclusive_pools
        check.require(isinstance(pools, tuple) and
                      len({check.string(p, where="exclusive pool") for p in pools}) == len(pools),
                      "expected unique exclusive pools")
        tiers = self.storage_tiers
        check.require(isinstance(tiers, tuple) and all(isinstance(t, StorageTier) for t in tiers)
                      and len({t.name for t in tiers}) == len(tiers), "expected unique storage tiers")


def rank_cache_tiers(cap: HostCapacity) -> tuple[StorageTier, ...]:
    """Rank measured paths. A host copy on UMA consumes the same physical memory."""
    spill = {"host_pinned", "pinned_host", "pinned_host_ram", "host_ram", "pinned"} if cap.uma else ()
    tiers = (t for t in cap.storage_tiers if t.name not in spill)
    return tuple(sorted(tiers, key=lambda t: (-t.bandwidth_gbps, t.name)))


class AdmissionHold(BlockingIOError, ValueError):
    """Fleet data is valid, but the job must wait for a new sample."""


class LeasePool(str):
    """Carry the width and candidate hosts through the three-argument reservation call."""

    def __new__(cls, pool, nodes, hosts=()):
        value = super().__new__(cls, check.string(pool, where="exclusive pool"))
        value.nodes = check.integer(nodes, where="lease count", minimum=1)
        check.require(isinstance(hosts, tuple), "lease hosts must be a tuple")
        for host in hosts:
            _check_host(host)
        value.hosts = hosts
        return value

    def __getnewargs__(self):
        return str(self), self.nodes, self.hosts


@dataclass(frozen=True)
class ResourceReq:
    cores: int = 1
    memory_gib: int = 1
    gpus: int = 0
    walltime_s: int = 600
    placement: str = "portable"
    filesystem: str = "/mnt/shared"
    output_bytes: int = 0
    exclusive: str | None = None
    ttl_s: int = 600
    extra_bytes: Mapping[str, int] = field(default_factory=dict)
    nodes: int = 1
    eligible_hosts: tuple[str, ...] = ()
    estimated_duration_s: int | None = None
    #: A mixed fleet can need different amounts and a drain on only the large UMA placements.
    per_host: Mapping[str, Mapping[str, int | str]] = field(default_factory=dict)

    host_limit_bytes: int | None = None
    vram_limit_bytes: int = 0
    # Preserve the original asdict format for backend request digests.
    io_preload: InitVar[bool] = False
    preload_tier: InitVar[str | None] = None

    def on(self, host):
        """The request as it runs on ``host``."""
        return replace(self, per_host={}, **self.per_host.get(host, {})) if self.per_host else self

    @classmethod
    def from_dict(cls, fields):
        if isinstance(hosts := fields.get("eligible_hosts"), list):
            fields = fields | dict(eligible_hosts=tuple(hosts))
        return cls(**fields)

    def __post_init__(self, io_preload, preload_tier):
        object.__setattr__(self, "io_preload", io_preload)
        object.__setattr__(self, "preload_tier", preload_tier)
        for name in ("cores", "memory_gib", "walltime_s", "ttl_s", "nodes"):
            check.integer(getattr(self, name), where=name, minimum=1)
        check.integer(self.gpus, where="gpus", minimum=0)
        check.integer(self.output_bytes, where="output_bytes", minimum=0)
        check.absolute_posix_path(self.filesystem, where="filesystem")
        for path, size in check.mapping(self.extra_bytes, where="extra_bytes").items():
            check.absolute_posix_path(path, where="storage pool")
            check.integer(size, where="extra_bytes", minimum=0)
        check.string(self.placement, where="placement")
        hosts = self.eligible_hosts
        check.require(isinstance(hosts, tuple) and
                      len({check.string(h, where="eligible_hosts") for h in hosts}) == len(hosts),
                      "expected a tuple of unique eligible_hosts")
        if self.estimated_duration_s is not None:
            check.integer(self.estimated_duration_s, where="estimated_duration_s", minimum=1)
        if self.host_limit_bytes is not None:
            check.integer(self.host_limit_bytes, where="host_limit_bytes", minimum=1)
        check.integer(self.vram_limit_bytes, where="vram_limit_bytes", minimum=0)
        check.require(type(self.io_preload) is bool and (not self.io_preload or
                      not self.gpus and self.exclusive is None and not self.vram_limit_bytes),
                      "io_preload requires a non-exclusive CPU request")
        if self.preload_tier is not None:
            check.require(self.io_preload, "preload_tier requires io_preload")
            check.string(self.preload_tier, where="preload_tier")
        for host, amounts in check.mapping(self.per_host, where="per_host").items():
            _check_host(host)
            check.require(self.nodes == 1 and check.mapping(amounts, where=host).keys() <= {"cores", "memory_gib", "exclusive", "host_limit_bytes", "vram_limit_bytes"}, "invalid per_host request")
            for name, value in amounts.items():
                check.require(not self.io_preload or name not in ("exclusive", "vram_limit_bytes"),
                              "io_preload cannot request a lease or VRAM")
                if name == "exclusive":
                    check.require(self.exclusive is None and value == host, "per_host lease must name that host")
                else:
                    check.integer(value, where=f"{host} {name}", minimum=1)
        if self.exclusive is not None:
            pool = str(self.exclusive) if isinstance(self.exclusive, LeasePool) else self.exclusive
            check.string(pool, where="exclusive")
            object.__setattr__(self, "exclusive", LeasePool(pool, self.nodes) if self.nodes > 1 else pool)


def placement_hosts_for(req: ResourceReq, capacities: Mapping[str, HostCapacity]) -> tuple[str, ...]:
    """Resolve producer policy in inventory order, before scheduling CPU and memory."""
    check.require(all(isinstance(c, HostCapacity) and c.host == h for h, c in capacities.items()),
                  "invalid host capacity inventory")
    placement = req.placement
    allowed = set(req.eligible_hosts)
    check.require(allowed <= capacities.keys(), "unknown host in eligible_hosts")
    pins = placement[5:].split(",") if placement.startswith("host:") else ()
    check.require(len(set(pins)) == len(pins) and set(pins) <= capacities.keys(), "no worker for host placement")

    def matches(cap):
        if pins:
            return cap.host in pins
        if placement == "gpu":
            return cap.gpus > 0
        if placement == "portable" or placement == "cpu" and req.io_preload:
            return not cap.host_only
        if placement == cap.arch:
            return not cap.host_only or req.gpus > 0
        if placement == "unified-memory":
            return cap.uma or "gb10" in cap.exclusive_pools
        return placement in (cap.platform, cap.platform.partition("-")[2], *cap.exclusive_pools)

    hosts = tuple(h for h, c in capacities.items() if (not allowed or h in allowed) and matches(c)
                  and c.gpus >= req.gpus and (req.nodes == 1 or not c.host_only)
                  and (not req.exclusive or c.exclusive_pools and (req.exclusive == h or req.exclusive in c.exclusive_pools)))
    check.require(len(hosts) >= req.nodes, f"no worker for placement {placement} and lease {req.exclusive} ({req.nodes} nodes)")
    return hosts


def host_cohorts(req, capacities, hosts):
    """Group multi-node GPU hosts by the share count of one GPU."""
    if req.nodes == 1 or not req.gpus:
        return (hosts,)
    cohorts = {}
    for host in hosts:
        cohorts.setdefault(capacities[host].shares_per_gpu, []).append(host)
    return cohorts.values()


def eligible_hosts_for(req: ResourceReq, capacities: Mapping[str, HostCapacity]) -> tuple[str, ...]:
    """Reject a request that cannot fit even on an idle fleet."""
    def fits(cap):
        need = req.on(cap.host)
        envelope = (need.host_limit_bytes or 0) + (need.vram_limit_bytes if cap.uma else 0)
        return (need.cores <= cap.cores and envelope <= need.memory_gib << 30 and need.memory_gib <= cap.memory_gib
                and (bool(cap.exclusive_pools) if need.exclusive else cap.shared_memory_gib is None or need.memory_gib <= cap.shared_memory_gib))

    candidates = tuple(h for h in placement_hosts_for(req, capacities) if fits(capacities[h]))
    hosts = tuple(sorted(h for group in host_cohorts(req, capacities, candidates) if len(group) >= req.nodes for h in group))
    check.require(len(hosts) >= req.nodes, f"insufficient host capacity for {req.placement} ({req.nodes} nodes)")
    return hosts


@dataclass(frozen=True)
class JobSpec:
    node_key: str
    argv: tuple[str, ...]
    resource_req: ResourceReq = ResourceReq()
    after_keys: tuple[str, ...] = ()
    attempt: int = 1
    operation: str | None = None

    def to_dict(self):
        """Only preload intents need the new fields on a shared ledger."""
        doc = asdict(self)
        if self.resource_req.io_preload:
            doc["resource_req"]["io_preload"] = True
            if self.resource_req.preload_tier is not None:
                doc["resource_req"]["preload_tier"] = self.resource_req.preload_tier
        return doc

    def __post_init__(self):
        if self.operation is not None:
            check.string(self.operation, where="operation")
        check.sha256(self.node_key, where="node_key")
        check.integer(self.attempt, where="attempt", minimum=1)
        check.require(isinstance(self.argv, tuple) and self.argv and self.argv[0]
                      and all(isinstance(s, str) and "\0" not in s for s in self.argv), "invalid argv")
        for parent in self.after_keys:
            check.sha256(parent, where="parent key")


@dataclass(frozen=True)
class ExclusiveLease:
    resource_id: str
    owner: str
    expires_at: float
    hosts: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        hosts = tuple(self.resource_id.split(","))
        check.require(all(hosts) and hosts == tuple(sorted(set(hosts)))
                      and isinstance(self.hosts, (tuple, list))
                      and (not self.hosts or tuple(self.hosts) == hosts), "invalid exclusive host roster")
        object.__setattr__(self, "hosts", hosts)

    @property
    def leased_hosts(self) -> tuple[str, ...]:
        return self.hosts


@dataclass(frozen=True)
class SubmissionRecord:
    """Only a confirmed infrastructure failure or a host that yielded can precede another attempt."""

    node_key: str
    submission_id: SubmissionId | None
    previous: tuple[SubmissionId, ...] = ()
    lease: ExclusiveLease | None = None

    def __post_init__(self):
        check.sha256(self.node_key, where="node key")
        ids = self.previous if self.submission_id is None else (*self.previous, self.submission_id)
        check.require(len(ids) == len(set(ids)) and all(isinstance(i, str) and i for i in ids), "invalid submission IDs")
        check.require(self.lease is None or self.lease.owner == self.node_key, "foreign lease")

    @property
    def attempt(self) -> int:
        return len(self.previous) + 1


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    failure: FailureClass | None = None
    detail: str = ""

    def __post_init__(self):
        check.require(isinstance(self.state, JobState) and (
            isinstance(self.failure, FailureClass) if self.state == JobState.FAILED else self.failure is None
        ), "only FAILED jobs require a failure class")

    @property
    def active(self) -> bool:
        return self.state in (JobState.PENDING, JobState.RUNNING, JobState.UNKNOWN)


class JobBackend(Protocol):
    """Submit at most once per (node_key, attempt). None means proven absence.

    An indeterminate submission has a record with no ID. Keep it until resolved.
    Raise BlockingIOError for a busy resource. Never reclaim a live owner's lease.
    """

    def host_capacity(self) -> Mapping[str, HostCapacity]: ...
    def check_worker(self, host: str, argv: tuple[str, ...]) -> str: ...
    def submit(self, spec: JobSpec, *, after: Sequence[SubmissionId]) -> SubmissionRecord: ...
    def reconcile(self, node_key: str) -> SubmissionRecord | None: ...
    def poll(self, ids: Sequence[SubmissionId]) -> Mapping[SubmissionId, JobStatus]: ...
    def acquire_exclusive_lease(self, host_or_pool: str, owner: str, ttl_s: int, *, count: int = 1) -> ExclusiveLease: ...
    def reclaim_expired_leases(self, *, protected=frozenset(), terminal=frozenset()) -> None: ...
