"""Translate campaign jobs into saved native launches and owned Spark drains."""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
import shlex
import subprocess
import time

from . import flux_jobs as flux
from .dag_protocol import (
    ExclusiveLease, FailureClass, JobSpec, JobState, JobStatus, SubmissionId, SubmissionRecord, check,
)
from .digests import DIRECT_ASCII_STRICT
from .staged_manifest import decode_document, publish_staged_json, read_document

_SPARKS = ("sparky", "sparklina")


def _fv1e(host, *args):
    tool = "/mnt/shared/flux-migration/lead-1114/tools/fxe.sh"
    return subprocess.run(["/bin/bash", tool, host, *args], capture_output=True, text=True,
                          check=True, timeout=30).stdout.strip()


def _campaign_verdict(result):
    if result.query_error or result.status == "unknown":
        return JobStatus(JobState.UNKNOWN, detail=result.query_error or "")
    if result.status == "failed":
        # EX_TEMPFAIL explicitly permits replay. An unclassified payload error must stop.
        code = result.payload_exit
        if code in (137, 143, -9, -15):
            failure = FailureClass.RESOURCE_REFUSAL
        elif code in (75, None):
            failure = FailureClass.INFRA_FAULT
        elif code == 255:  # A proxy disconnect leaves the remote outcome unknown.
            return JobStatus(JobState.UNKNOWN, detail="lost connection")
        else:
            failure = FailureClass.CONTRACT_FAILURE
        return JobStatus(JobState.FAILED, failure, f"exit {code}")
    if result.status == "canceled":
        return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, "canceled")
    return JobStatus({"dependency-failed": JobState.DEPENDENCY_FAILED, "succeeded": JobState.SUCCEEDED,
                      "running": JobState.RUNNING}[result.status])


class FluxBackend:
    def __init__(self, checkout: Path, records: Path, *, proxy_hosts=("void", "mac"), clock=time.time):
        self.checkout, self.records = Path(checkout).resolve(), Path(records).resolve()
        self.proxy_hosts = frozenset(proxy_hosts)
        self.clock = clock
        self.leases = self.records / "leases"

    def _saved(self, sid):
        key, attempt, native = sid.split("/")
        check.sha256(key, where="submission key")
        check.require(attempt.isdecimal() and int(attempt) > 0, "invalid attempt")
        saved = flux.load_submission(self.records / key / attempt)
        check.require(saved.job_id == native, "changed job ID")
        return saved

    def reconcile(self, node_key: str) -> SubmissionRecord | None:
        root = self.records / check.sha256(node_key, where="node key")
        try:
            entries = {p.name for p in root.iterdir()}
        except FileNotFoundError:
            return None
        check.require(entries == {str(i + 1) for i in range(len(entries))}, "incomplete submission history")
        ids = []
        for i in range(1, len(entries) + 1):
            try:
                saved = flux.load_submission(root / str(i))
            except (flux.SubmissionUnknown, FileNotFoundError):
                check.require(i == len(entries), "retry after an unknown attempt")
                return SubmissionRecord(node_key, None, tuple(ids))
            ids.append(SubmissionId(f"{node_key}/{i}/{saved.job_id}"))
        return SubmissionRecord(node_key, ids[-1], tuple(ids[:-1])) if ids else None

    def submit(self, spec: JobSpec, *, after: Sequence[SubmissionId]) -> SubmissionRecord:
        key, req = spec.node_key, spec.resource_req
        prior = self.reconcile(key)
        if prior and prior.attempt == spec.attempt:
            return prior
        history = ()
        if prior:
            sid = prior.submission_id
            check.require(sid and self.poll([sid])[sid].failure == FailureClass.INFRA_FAULT,
                          "only a confirmed infrastructure fault permits retry")
            history = (*prior.previous, sid)
        check.require(spec.attempt == len(history) + 1, "attempt sequence mismatch")
        check.require(tuple(sid.split("/")[0] for sid in after) == spec.after_keys, "wrong dependencies")
        dependencies = [self._saved(sid) for sid in after]
        for saved in dependencies:
            flux.validate_dependency(saved)
        argv, placement = spec.argv, req.placement
        host = placement.removeprefix("host:")
        if placement == f"host:{host}" and host in self.proxy_hosts:
            check.require(not req.exclusive and not req.gpus, "proxy jobs require CPU resources")
            argv = ("/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "--", host, shlex.join(argv))
            placement = "host:dl380g10"
        if req.exclusive:
            lease = self.acquire_exclusive_lease(req.exclusive, key, req.ttl_s)
            check.require(placement in {"portable", "aarch64", "unified-memory", "gb10", f"host:{lease.resource_id}"},
                          "lease does not cover placement")
            placement = f"host:{lease.resource_id}"
        elif req.memory_gib > 36:
            check.require(placement in {"x86_64", "host:dl380g10", "host:celestia"},
                          "large Spark jobs need an exclusive host or gb10 lease")
        if req.gpus and placement != "host:celestia":
            check.require(req.gpus == 4, "timed Spark jobs require four GPU shares")
        resources = flux.FluxResources(req.cores, req.memory_gib, req.gpus, req.walltime_s, placement)
        try:
            saved = flux.submit_job(argv, checkout=self.checkout, resources=resources,
                                    record_dir=self.records / key / str(spec.attempt),
                                    afterok=tuple(dep.job_id for dep in dependencies),
                                    environment={"XDG_RUNTIME_DIR": "/run/user/1000"})
        except (FileExistsError, flux.SubmissionUnknown):
            return self.reconcile(key) or SubmissionRecord(key, None, history)
        return SubmissionRecord(key, SubmissionId(f"{key}/{spec.attempt}/{saved.job_id}"), history)

    def poll(self, ids: Sequence[SubmissionId]) -> dict[SubmissionId, JobStatus]:
        return {sid: _campaign_verdict(flux.collect_job(self._saved(sid), wait=False)) for sid in ids}

    def cancel(self, id: SubmissionId) -> None:
        job = _campaign_verdict(flux.cancel_job(self._saved(id)))
        if job.active:
            raise RuntimeError("cancellation unconfirmed")

    def status_lines(self, ids: Sequence[SubmissionId]) -> list[str]:
        return [f"{sid} {job.state} {job.detail}".rstrip() for sid, job in self.poll(ids).items()]

    def _reason(self, lease):
        return "pq-" + DIRECT_ASCII_STRICT.sha256([str(self.records), asdict(lease)])

    def acquire_exclusive_lease(self, host_or_pool: str, owner: str, ttl_s: int) -> ExclusiveLease:
        check.sha256(owner, where="lease owner")
        check.integer(ttl_s, where="lease TTL", minimum=1)
        hosts = _SPARKS if host_or_pool == "gb10" else (host_or_pool,)
        self.leases.mkdir(parents=True, exist_ok=True)
        for host in hosts:
            check.require(host in _SPARKS, "unknown exclusive resource")
            path = self.leases / f"{host}.json"
            lease = ExclusiveLease(host, owner, self.clock() + ttl_s)
            try:
                publish_staged_json(path, asdict(lease))
            except FileExistsError:
                lease = ExclusiveLease(**decode_document(read_document(path, 4096)[0]))
                if lease.owner != owner:
                    continue
            reason = self._reason(lease)
            current = _fv1e(host, "resource", "drain", "-no", "{reason}")
            if not current:
                _fv1e(host, "resource", "drain", "0", reason)
                current = _fv1e(host, "resource", "drain", "-no", "{reason}")
            if current == reason and not _fv1e(host, "jobs", "-no", "{id}"):
                return lease
            break
        raise BlockingIOError("exclusive lease unavailable")

    def reclaim_expired_leases(self) -> None:
        for path in self.leases.glob("*.json"):
            lease = ExclusiveLease(**decode_document(read_document(path, 4096)[0]))
            host = lease.resource_id
            check.require(host in _SPARKS and path.stem == host, "invalid lease host")
            record = self.reconcile(lease.owner)
            if record:
                sid = record.submission_id
                if sid is None or self.poll([sid])[sid].active:
                    continue
            elif lease.expires_at > self.clock():
                continue
            if _fv1e(host, "resource", "drain", "-no", "{reason}") == self._reason(lease):
                _fv1e(host, "resource", "undrain", "0")
            path.unlink()
