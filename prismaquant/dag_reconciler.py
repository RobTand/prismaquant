"""One controller per local ledger. Backend records and terminal pins survive its loss."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import fcntl
from fractions import Fraction
import os
from pathlib import Path
import sqlite3

from .dag_graph import CampaignGraph
from .dag_protocol import (
    FailureClass, JobBackend, JobState, JobStatus, SubmissionRecord, check,
)
from .mount_facts import descriptor_mount_id, find_mount
from .staged_manifest import decode_document, publish_staged_json, read_document


def filesystem_usage(path: str) -> tuple[str, int, int]:
    """Charge aliases of one filesystem together, including space unavailable to this user."""
    if path == "/mnt/shared" and not os.path.ismount(path):
        raise ValueError("shared filesystem is not mounted")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        stats, device = os.fstatvfs(fd), os.fstat(fd).st_dev
    finally:
        os.close(fd)
    total = stats.f_blocks * stats.f_frsize
    return str(device), total - stats.f_bavail * stats.f_frsize, total


class ControllerLedger:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        mount = find_mount(self.path, read_mount_id=descriptor_mount_id)
        if (self.path.is_relative_to("/mnt/shared") or mount is None
                or mount.filesystem not in {"ext4", "xfs", "btrfs", "zfs", "overlay", "tmpfs"}):
            raise ValueError("controller ledger requires a known local filesystem, never NFS")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, isolation_level=None)
        check.require(self.db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",), "unsafe journal mode")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            node TEXT, attempt INTEGER, id TEXT, state TEXT, failure TEXT,
            fs TEXT, reserved INTEGER, resource TEXT, expires REAL, PRIMARY KEY(node, attempt))""")

    def close(self):
        self.db.close()

    @contextmanager
    def controller(self):
        # Keep admission serialized across the durable intent commit and the remote call.
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def rebuild(self, graph, result, space):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for name, spec in graph.specs.items():
                record = result.records.get(name)
                self._restore_history(spec.node_key, record)
                if record:
                    job, req = result.jobs[name], spec.resource_req
                    fs = space(req)[0] if job.active else None
                    self.record(record, job, fs, req.output_bytes if job.active else 0)

    def _restore_history(self, key, record):
        previous = record.previous if record else ()
        ids = (*previous, record.submission_id) if record else ()
        for attempt, saved in self.db.execute("SELECT attempt,id FROM attempts WHERE node=?", (key,)):
            if saved is not None:
                check.require(attempt <= len(ids) and ids[attempt - 1] == saved, "lost or conflicting submission")
        # Only an intent that never reached the backend may disappear.
        self.db.execute("DELETE FROM attempts WHERE node=? AND attempt>?", (key, len(ids)))
        for i, sid in enumerate(previous, 1):
            self.db.execute("INSERT OR REPLACE INTO attempts VALUES (?,?,?,?,?,NULL,0,NULL,NULL)",
                            (key, i, sid, JobState.FAILED, FailureClass.INFRA_FAULT))

    def record(self, record: SubmissionRecord, status: JobStatus, fs=None, size=0):
        lease = record.lease
        self.db.execute("""INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(node,attempt) DO UPDATE SET id=excluded.id,state=excluded.state,
            failure=excluded.failure,fs=excluded.fs,reserved=excluded.reserved,
            resource=coalesce(excluded.resource,resource),expires=coalesce(excluded.expires,expires)""",
                        (record.node_key, record.attempt, record.submission_id, status.state, status.failure,
                         fs, size, lease and lease.resource_id, lease and lease.expires_at))

    def reserved(self, fs: str) -> int:
        return sum(row[0] for row in self.db.execute("SELECT reserved FROM attempts WHERE fs=?", (fs,)))


@dataclass
class CampaignStatus:
    records: dict[str, SubmissionRecord] = field(default_factory=dict)
    jobs: dict[str, JobStatus] = field(default_factory=dict)
    waiting: dict[str, str] = field(default_factory=dict)
    waiting_for_lease: bool = False

    @property
    def replan_needed(self):
        return any(job.failure == FailureClass.RESOURCE_REFUSAL for job in self.jobs.values())

    @property
    def halted(self):
        return self.replan_needed or any(job.failure == FailureClass.CONTRACT_FAILURE for job in self.jobs.values())


_UNKNOWN = JobStatus(JobState.UNKNOWN)


class Reconciler:
    def __init__(self, graph: CampaignGraph, backend: JobBackend, ledger: ControllerLedger, pins: Path, *,
                 max_concurrent: int = 8, max_retries: int = 2, ceiling: float = 0.88,
                 usage: Callable[[str], tuple[str, int, int]] = filesystem_usage):
        self.graph, self.backend, self.ledger = graph, backend, ledger
        self.pins = Path(pins).resolve()
        self.max_concurrent = check.integer(max_concurrent, where="max_concurrent", minimum=1)
        self.max_retries = check.integer(max_retries, where="max_retries", minimum=0)
        self.ceiling = Fraction(str(ceiling))
        check.require(0 < self.ceiling <= 1, "invalid filesystem ceiling")
        self.usage = usage

    def _space(self, req):
        if not req.output_bytes:
            return None, 0
        fs, used, total = self.usage(req.filesystem)
        check.string(fs, where="filesystem identity")
        check.integer(total, where="total_bytes", minimum=1)
        check.integer(used, where="used_bytes", minimum=0, maximum=total)
        return fs, int(total * self.ceiling) - used - self.ledger.reserved(fs)

    def _pin(self, record):
        return self.pins / f"{record.node_key}.{record.attempt}.json"

    def _outcome(self, name, record, job, publish):
        path = self._pin(record)

        def read_pin():
            return check.mapping(decode_document(read_document(path, 1 << 20)[0]), where="terminal pin")

        data = None
        if job is None:
            data = read_pin()
            job = JobStatus(JobState(data["state"]), FailureClass(data["failure"]) if data["failure"] else None)
            check.require(not job.active and record.submission_id is not None, "unconfirmed job pin")
        elif job.active:
            return job
        receipt = None
        if job.state == JobState.SUCCEEDED:
            try:
                receipt = self.graph.receipt_digest(name)
            except (OSError, ValueError) as exc:
                job = JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, str(exc))
        expected = dict(node_key=record.node_key, submission_id=record.submission_id, attempt=record.attempt,
                        state=job.state, failure=job.failure, receipt=receipt)
        if publish:
            try:
                publish_staged_json(path, expected)
            except FileExistsError:
                data = read_pin()
        if data is not None and data != expected:
            return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, f"conflicting pin for {name}")
        return job

    def _observe(self, *, publish: bool):
        result = CampaignStatus()
        pending = {}
        for name, spec in self.graph.specs.items():
            record = self.backend.reconcile(spec.node_key)
            if record is None:
                check.require(not self._pin(SubmissionRecord(spec.node_key, None)).exists(), "pin without submission")
                result.waiting[name] = "not submitted"
                continue
            check.require(record.node_key == spec.node_key, "backend returned the wrong node")
            result.records[name] = record
            if record.submission_id is not None and not self._pin(record).exists():
                pending[name] = record.submission_id
        ids = [r.submission_id for r in result.records.values() if r.submission_id is not None]
        check.require(len(set(ids)) == len(ids), "duplicate submission ID")
        polled = self.backend.poll(tuple(pending.values())) if pending else {}
        for name, record in result.records.items():
            if any(result.jobs.get(p, _UNKNOWN).state != JobState.SUCCEEDED for p in self.graph.parents[name]):
                raise ValueError(f"{name} has a submission without verified prerequisites")
            if record.submission_id is None:
                check.require(not self._pin(record).exists(), "pin without acknowledgement")
                result.jobs[name] = _UNKNOWN
            elif name in pending:
                result.jobs[name] = self._outcome(name, record, polled.get(pending[name], _UNKNOWN), publish)
            else:
                result.jobs[name] = self._outcome(name, record, None, False)
        return result

    def status(self) -> CampaignStatus:
        return self._observe(publish=False)

    def reconcile(self, **filters) -> CampaignStatus:
        targets = self.graph.select(**filters)
        with self.ledger.controller():
            self.pins.mkdir(parents=True, exist_ok=True)
            result = self._observe(publish=True)
            self.ledger.rebuild(self.graph, result, self._space)
            self.backend.reclaim_expired_leases()
            if result.halted:
                return result
            slots = self.max_concurrent - sum(j.active for j in result.jobs.values())
            for name in targets:
                prior = result.records.get(name)
                if prior and (result.jobs[name].failure != FailureClass.INFRA_FAULT or prior.attempt > self.max_retries):
                    continue
                parents = self.graph.parents[name]
                if any(p not in result.jobs or result.jobs[p].state != JobState.SUCCEEDED for p in parents):
                    result.waiting[name] = "waiting for dependencies"
                    continue
                if slots <= 0:
                    result.waiting[name] = "concurrency limit"
                    continue
                spec = self.graph.specs[name]
                req = spec.resource_req
                fs, available = self._space(req)
                if req.output_bytes > available:
                    result.waiting[name] = f"byte ceiling on {req.filesystem}"
                    continue
                lease = None
                if req.exclusive:
                    try:
                        lease = self.backend.acquire_exclusive_lease(req.exclusive, spec.node_key, req.ttl_s)
                    except BlockingIOError:
                        result.waiting[name] = "exclusive resource busy"
                        result.waiting_for_lease = True
                        continue
                    check.require(lease.owner == spec.node_key, "foreign lease")
                history = (*prior.previous, prior.submission_id) if prior else ()
                intent = SubmissionRecord(spec.node_key, None, history, lease)
                self.ledger.record(intent, _UNKNOWN, fs, req.output_bytes)
                try:
                    record = self.backend.submit(replace(spec, attempt=intent.attempt),
                                                 after=tuple(result.records[p].submission_id for p in parents))
                except (TimeoutError, ConnectionError):
                    record = intent
                check.require((record.node_key, record.previous) == (spec.node_key, history), "wrong submission")
                job = JobStatus(JobState.PENDING) if record.submission_id else _UNKNOWN
                self.ledger.record(record, job, fs, req.output_bytes)
                result.records[name], result.jobs[name] = record, job
                result.waiting.pop(name, None)
                slots -= 1
            return result
