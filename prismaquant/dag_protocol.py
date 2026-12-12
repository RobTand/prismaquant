"""Campaign jobs. Only the backend can interpret a submission ID."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NewType, Protocol

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT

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
    CONTRACT_FAILURE = "CONTRACT_FAILURE"
    RESOURCE_REFUSAL = "RESOURCE_REFUSAL"
    TRANSIENT_INFRA = "TRANSIENT_INFRA"


def compute_node_key(stage: str, spec_digest: str, input_pins: Mapping[str, str]) -> str:
    check.string(stage, where="stage")
    check.sha256(spec_digest, where="spec_digest")
    for role, digest in check.mapping(input_pins, where="input_pins").items():
        check.string(role, where="input role")
        check.sha256(digest, where=role)
    return DIRECT_ASCII_STRICT.sha256(dict(stage=stage, spec_digest=spec_digest, input_pins=dict(input_pins)))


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

    def __post_init__(self):
        for name in ("cores", "memory_gib", "walltime_s", "ttl_s"):
            check.integer(getattr(self, name), where=name, minimum=1)
        check.integer(self.gpus, where="gpus", minimum=0)
        check.integer(self.output_bytes, where="output_bytes", minimum=0)
        check.absolute_posix_path(self.filesystem, where="filesystem")
        check.string(self.placement, where="placement")
        if self.exclusive is not None:
            check.string(self.exclusive, where="exclusive")


@dataclass(frozen=True)
class JobSpec:
    node_key: str
    argv: tuple[str, ...]
    resource_req: ResourceReq = ResourceReq()
    after_keys: tuple[str, ...] = ()
    attempt: int = 1
    operation: str | None = None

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


@dataclass(frozen=True)
class SubmissionRecord:
    """Only a confirmed infrastructure failure can precede another attempt."""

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

    def submit(self, spec: JobSpec, *, after: Sequence[SubmissionId]) -> SubmissionRecord: ...
    def reconcile(self, node_key: str) -> SubmissionRecord | None: ...
    def poll(self, ids: Sequence[SubmissionId]) -> Mapping[SubmissionId, JobStatus]: ...
    def cancel(self, id: SubmissionId) -> None: ...
    def acquire_exclusive_lease(self, host_or_pool: str, owner: str, ttl_s: int) -> ExclusiveLease: ...
    def reclaim_expired_leases(self) -> None: ...
    def status_lines(self, ids: Sequence[SubmissionId]) -> list[str]: ...
