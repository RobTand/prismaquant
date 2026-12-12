"""Translate campaign jobs into saved native launches and owned Spark drains."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
import shlex
import subprocess
import time

from . import flux_jobs as flux
from .dag_protocol import (
    ExclusiveLease, FailureClass, JobSpec, JobState, JobStatus, SubmissionId, SubmissionRecord, check,
)
from .digests import DIRECT_ASCII_STRICT
from .staged_manifest import decode_document, publish_staged_json, read_document, unlink_owned

_SPARKS = ("sparky", "sparklina")


@dataclass(frozen=True)
class _DrainLease(ExclusiveLease):
    prior_attempts: int


def _fv1e(host, *args):
    tool = "/mnt/shared/flux-migration/lead-1114/tools/fxe.sh"
    return subprocess.run(["/bin/bash", tool, host, *args], capture_output=True, text=True,
                          check=True, timeout=30).stdout.strip()


def failure_record(directory, job_id, operation, code, failure):
    return dict(schema="prismaquant.pact_failure.v1", node_key=directory.parent.name,
                attempt=int(directory.name), job_id=flux.job_id_number(job_id), operation=operation,
                payload_exit=code, failure=failure)


def _campaign_verdict(result, saved, argv):
    unknown = JobStatus(JobState.UNKNOWN, detail=result.query_error or "unconfirmed native result")
    if (result.query_error or result.status == "unknown" or result.record_dir != saved.record_dir
            or result.job_id != saved.job_id):
        return unknown
    code = result.payload_exit
    if result.status == "failed" and code == 255 and argv[0] == "/usr/bin/ssh":
        return unknown
    if result.status == "running":
        return JobStatus(JobState.RUNNING)
    path = saved.record_dir / "failure.json"
    try:
        failure = None
        if path.exists() or path.is_symlink():
            doc = decode_document(read_document(path, 4096)[0])
            failure = FailureClass(doc["failure"])
            launch = shlex.split(argv[-1]) if argv[0] == "/usr/bin/ssh" else argv
            operation = launch[launch.index("--worker") + 1]
            expected = failure_record(path.parent, saved.job_id, operation, code, failure)
            if (result.status != "failed" or not code
                    or DIRECT_ASCII_STRICT.encoded(doc) != DIRECT_ASCII_STRICT.encoded(expected)):
                return unknown
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        return unknown
    if result.status == "failed":
        if failure is None:
            if code in (None, 0, 137, 143, -9, -15):
                return unknown
            failure = FailureClass.TRANSIENT_INFRA if code == 75 else FailureClass.CONTRACT_FAILURE
        return JobStatus(JobState.FAILED, failure, f"exit {code}")
    if result.status == "canceled":
        return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, "canceled")
    if result.status == "dependency-failed":
        return JobStatus(JobState.DEPENDENCY_FAILED)
    return JobStatus(JobState.SUCCEEDED) if result.status == "succeeded" and code == 0 else unknown


class FluxBackend:
    def __init__(self, checkout: Path, records: Path, *, proxy_hosts=("void", "mac"), clock=time.time):
        self.checkout, self.records = Path(checkout).resolve(), Path(records).resolve()
        self.proxy_hosts = frozenset(proxy_hosts)
        self.clock = clock
        self.leases = self.records / "leases"

    @cached_property
    def _source(self):
        return flux._source_identity(self.checkout)

    def _saved(self, sid):
        key, attempt, native = sid.split("/")
        check.sha256(key, where="submission key")
        check.require(attempt.isdecimal() and int(attempt) > 0, "invalid attempt")
        saved = flux.load_submission(self.records / key / attempt)
        check.require(saved.job_id == native, "changed job ID")
        return saved

    def attempts(self):
        """Account for records outside the selected campaign, even after ledger loss."""
        return {(root.name, int(attempt.name)) for root in self.records.iterdir() if len(root.name) == 64
                for attempt in root.iterdir()}

    def reconcile(self, node_key: str) -> SubmissionRecord | None:
        return self._load_record(node_key, check_source=True)

    def accounting_record(self, node_key: str) -> SubmissionRecord | None:
        """Account for other checkouts without adopting their jobs."""
        return self._load_record(node_key, check_source=False)

    def _load_record(self, node_key: str, *, check_source: bool) -> SubmissionRecord | None:
        root = self.records / check.sha256(node_key, where="node key")
        try:
            entries = {p.name for p in root.iterdir()}
        except FileNotFoundError:
            return None
        check.require(entries == {str(i + 1) for i in range(len(entries))}, "incomplete submission history")
        lease = self._owned_lease(node_key)
        ids = []
        for i in range(1, len(entries) + 1):
            try:
                saved = flux.load_submission(root / str(i))
            except (flux.SubmissionUnknown, FileNotFoundError):
                check.require(i == len(entries), "retry after an unknown attempt")
                return SubmissionRecord(node_key, None, tuple(ids), lease)
            if check_source:
                check.require(flux._saved_launch(saved)["source"] == self._source, "saved source differs from checkout")
            ids.append(SubmissionId(f"{node_key}/{i}/{saved.job_id}"))
        return SubmissionRecord(node_key, ids[-1], tuple(ids[:-1]), lease) if ids else None

    def _settings(self, spec, dependencies, host_override):
        req = spec.resource_req
        argv, placement = spec.argv, req.placement
        host = placement.removeprefix("host:")
        if placement.startswith("host:") and host in self.proxy_hosts:
            check.require(not req.exclusive and not req.gpus, "proxy jobs require CPU resources")
            argv = ("/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "--", host, shlex.join(argv))
            placement = "host:dl380g10"
        if req.exclusive:
            check.require(host_override in _SPARKS and req.exclusive in ("gb10", host_override)
                          and placement in {"portable", "aarch64", "unified-memory", "gb10", f"host:{host_override}"},
                          "lease does not cover placement")
            placement = f"host:{host_override}"
        elif req.memory_gib > 36:
            check.require(placement in {"x86_64", "host:dl380g10", "host:celestia"},
                          "large Spark jobs need an exclusive host or gb10 lease")
        check.require(req.gpus <= 1, "only one physical device per host is supported")
        shares = req.gpus if placement == "host:celestia" else 4 * req.gpus
        resources = flux.FluxResources(req.cores, req.memory_gib, shares, req.walltime_s, placement)
        return dict(argv=argv, resources=resources, afterok=tuple(dep.job_id for dep in dependencies),
                    environment={"XDG_RUNTIME_DIR": "/run/user/1000"})

    def validate_record(self, spec, record, after):
        saved = self._saved(record.submission_id)
        host = flux._saved_launch(saved)["resources"]["placement"].removeprefix("host:")
        # The controller has already accepted these artifacts. Only standalone jobs need native edges.
        dependencies = [] if spec.operation else [self._saved(sid) for sid in after]
        flux.validate_launch(saved, source=self._source, **self._settings(spec, dependencies, host))

    def submit(self, spec: JobSpec, *, after: Sequence[SubmissionId]) -> SubmissionRecord:
        key, req = spec.node_key, spec.resource_req
        check.require(tuple(sid.split("/")[0] for sid in after) == spec.after_keys, "wrong dependencies")
        # The controller has already accepted these artifacts. Only standalone jobs need native edges.
        dependencies = [] if spec.operation else [self._saved(sid) for sid in after]
        prior = self.reconcile(key)
        if prior and prior.attempt == spec.attempt:
            if prior.submission_id is not None:
                self.validate_record(spec, prior, after)
            return prior
        history = ()
        if prior:
            sid = prior.submission_id
            check.require(sid and self.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA,
                          "only a confirmed infrastructure fault permits retry")
            history = (*prior.previous, sid)
        check.require(spec.attempt == len(history) + 1, "attempt sequence mismatch")
        for saved in dependencies:
            flux.validate_dependency(saved)
        lease = self.acquire_exclusive_lease(req.exclusive, key, req.ttl_s) if req.exclusive else None
        settings = self._settings(spec, dependencies, lease and lease.resource_id)
        try:
            saved = flux.submit_job(checkout=self.checkout, record_dir=self.records / key / str(spec.attempt), **settings)
        except (FileExistsError, flux.SubmissionUnknown):
            winner = self.reconcile(key)
            if not winner or winner.attempt != spec.attempt:
                raise
            if winner.submission_id is not None:
                flux.validate_launch(self._saved(winner.submission_id), source=self._source, **settings)
            return winner
        return SubmissionRecord(key, SubmissionId(f"{key}/{spec.attempt}/{saved.job_id}"), history, lease)

    def _job_status(self, sid, *, cancel=False):
        saved = self._saved(sid)
        result = flux.cancel_job(saved) if cancel else flux.collect_job(saved, wait=False)
        return _campaign_verdict(result, saved, flux._saved_launch(saved)["argv"])

    def poll(self, ids: Sequence[SubmissionId]) -> dict[SubmissionId, JobStatus]:
        return {sid: self._job_status(sid) for sid in ids}

    def cancel(self, id: SubmissionId) -> None:
        if self._job_status(id, cancel=True).active:
            raise RuntimeError("cancellation unconfirmed")

    def status_lines(self, ids: Sequence[SubmissionId]) -> list[str]:
        return [f"{sid} {job.state} {job.detail}".rstrip() for sid, job in self.poll(ids).items()]

    def _reason(self, lease):
        return "pq-" + DIRECT_ASCII_STRICT.sha256([str(self.records), asdict(lease)])

    def _lease_files(self):
        for path in self.leases.glob("*.json"):
            raw, identity = read_document(path, 4096)
            lease = _DrainLease(**decode_document(raw))
            check.integer(lease.prior_attempts, where="prior attempts", minimum=0)
            check.require(lease.resource_id in _SPARKS and path.stem == lease.resource_id, "invalid lease host")
            yield path, lease, identity

    def _owned_lease(self, owner):
        matches = [lease for _, lease, _ in self._lease_files() if lease.owner == owner]
        check.require(len(matches) <= 1, "conflicting exclusive leases")
        return matches[0] if matches else None

    def acquire_exclusive_lease(self, host_or_pool: str, owner: str, ttl_s: int) -> ExclusiveLease:
        check.sha256(owner, where="lease owner")
        check.integer(ttl_s, where="lease TTL", minimum=1)
        hosts = _SPARKS if host_or_pool == "gb10" else (host_or_pool,)
        self.leases.mkdir(parents=True, exist_ok=True)
        held = self._owned_lease(owner)
        if held:
            check.require(held.resource_id in hosts, "owner already holds a different host")
            hosts = (held.resource_id,)
        for host in hosts:
            check.require(host in _SPARKS, "unknown exclusive resource")
            path = self.leases / f"{host}.json"
            if held:
                lease = held
            else:
                if path.exists() or _fv1e(host, "resource", "drain", "-no", "{reason}"):
                    continue
                prior = self.reconcile(owner)
                lease = _DrainLease(host, owner, self.clock() + ttl_s, prior.attempt if prior else 0)
                try:
                    publish_staged_json(path, asdict(lease))
                except FileExistsError:
                    continue
            reason = self._reason(lease)
            current = _fv1e(host, "resource", "drain", "-no", "{reason}")
            if not current:
                _fv1e(host, "resource", "drain", "0", reason)
                current = _fv1e(host, "resource", "drain", "-no", "{reason}")
            if current == reason and not _fv1e(host, "jobs", "--filter=running", "-no", "{id}"):
                return lease
            break
        raise BlockingIOError("exclusive lease unavailable")

    def reclaim_expired_leases(self, *, protected=frozenset()) -> None:
        for path, lease, identity in self._lease_files():
            if lease.owner in protected:
                continue
            host = lease.resource_id
            record = self._load_record(lease.owner, check_source=False)
            if record and record.attempt > lease.prior_attempts:
                sid = record.submission_id
                if sid is None or self.poll([sid])[sid].active:
                    continue
            elif lease.expires_at > self.clock():
                continue
            if _fv1e(host, "resource", "drain", "-no", "{reason}") == self._reason(lease):
                _fv1e(host, "resource", "undrain", "0")
            unlink_owned(path, identity)
