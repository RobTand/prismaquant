"""Built-in fleet inventory, host capability envelopes, and role qualification records."""
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
import re

from .contract_checks import Contract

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
    storage_tiers: tuple[Mapping, ...] = ()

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
        lists = {}
        for key, validate in (("scratch", _check.string), ("exclusive_pools", _check.string), ("storage_tiers", _check.mapping)):
            if key in record:
                _check.require(isinstance(record[key], list), f"{host}: {key} must be a list")
                lists[key] = tuple(validate(item, where=f"{host} {key}") for item in record[key])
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
