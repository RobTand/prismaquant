"""Translate campaign jobs into saved native launches and owned Spark drains."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
import subprocess
import tempfile
import time

from . import flux_jobs as flux
from .dag_protocol import (
    ExclusiveLease, FailureClass, JobSpec, JobState, JobStatus, SubmissionId, SubmissionRecord, check,
)
from .digests import DIRECT_ASCII_STRICT
from .pact_campaign_io import SPARK_PLACEMENT, WIRE_PLACEMENT, X86_PLACEMENT
from .staged_manifest import decode_document, publish_staged_json, read_document, unlink_owned

_SPARKS = tuple(SPARK_PLACEMENT["allowed_hosts"])
_GPU = {host: platform for platform, pool in WIRE_PLACEMENT.items() for host in pool["allowed_hosts"]}
WORKER_ARCH = dict.fromkeys(flux._HOSTS, X86_PLACEMENT["placement"]) | {
    host: platform.partition("-")[0] for host, platform in _GPU.items()}
_RUNTIME = {"XDG_RUNTIME_DIR": "/run/user/1000"}


def _placement(req):
    placement = req.placement
    # Flux excludes host-only producers from its portable and architecture pools.
    for platform, pool in WIRE_PLACEMENT.items():
        arch, _, runtime = platform.partition("-")
        if placement in (platform, runtime) or req.gpus and placement == arch:
            return pool["placement"]
    return SPARK_PLACEMENT["placement"] if req.gpus and placement == "portable" else placement


def worker_hosts(req):
    check.require(req.gpus <= 1, "only one physical device per host is supported")
    placement = _placement(req)
    if placement == "portable":
        hosts = tuple(flux._HOSTS)
    elif placement.startswith("host:") and placement[5:] in WORKER_ARCH:
        hosts = (placement[5:],)
    else:
        arch = SPARK_PLACEMENT["placement"] if placement in {"gb10", "unified-memory"} else placement
        hosts = tuple(host for host in flux._HOSTS if WORKER_ARCH[host] == arch)
    if req.gpus:
        hosts = tuple(h for h in hosts if h in _GPU)
    if req.exclusive:
        hosts = tuple(h for h in hosts if h in _SPARKS and req.exclusive in ("gb10", h))
    check.require(hosts, f"no worker for placement {placement} and lease {req.exclusive}")
    return hosts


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
    if result.status == "running":
        return JobStatus(JobState.RUNNING)
    if result.status == "canceled":
        return JobStatus(JobState.FAILED, FailureClass.UNCLASSIFIED, "canceled")
    if result.status == "dependency-failed":
        return JobStatus(JobState.DEPENDENCY_FAILED)
    path = saved.record_dir / "failure.json"
    if result.status != "failed":
        if result.status == "succeeded" and code == 0 and not (path.exists() or path.is_symlink()):
            return JobStatus(JobState.SUCCEEDED)
        return unknown
    if code and code not in (137, 142, 143, -9, -14, -15):
        try:
            doc = decode_document(read_document(path, 4096)[0])
            failure = FailureClass(doc["failure"])
            operation = argv[argv.index("--worker") + 1]
            expected = failure_record(path.parent, saved.job_id, operation, code, failure)
            if DIRECT_ASCII_STRICT.encoded(doc) == DIRECT_ASCII_STRICT.encoded(expected):
                return JobStatus(JobState.FAILED, failure, f"exit {code}")
        except (OSError, KeyError, TypeError, IndexError, ValueError):
            pass
    return JobStatus(JobState.FAILED, FailureClass.UNCLASSIFIED, f"exit {code}")


class FluxBackend:
    def __init__(self, checkout: Path, records: Path, *, clock=time.time):
        self.checkout, self.records = Path(checkout).resolve(), Path(records).resolve()
        self.clock = clock
        self.leases = self.records / "leases"

    @cached_property
    def _source(self):
        return flux._source_identity(self.checkout)

    def check_worker(self, host, argv):
        self.records.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="preflight-", dir=self.records)) / host
        saved = flux.submit_job(argv, checkout=self.checkout, record_dir=directory, environment=_RUNTIME,
                                resources=flux.FluxResources(1, 2, 0, 120, f"host:{host}"))
        result = flux.collect_job(saved, wait=True)
        check.require(_campaign_verdict(result, saved, argv).state == JobState.SUCCEEDED,
                      f"worker import failed on {host}: {result.query_error or result.status}, "
                      f"exit {result.payload_exit}, see {directory}/stderr")
        return read_document(directory / "stdout", 4096)[0].decode().strip()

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
                for attempt in root.iterdir() if not self._unsubmitted(attempt)}

    @staticmethod
    def _unsubmitted(path):
        # Flux publishes submission.json before its first call to the broker.
        return not (path / "submission.json").exists() and all(
            item.name in {"launch.json", "launch.json.tmp", "submission.json.tmp"} for item in path.iterdir())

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
            directory = root / str(i)
            if i == len(entries) and self._unsubmitted(directory):
                break
            try:
                saved = flux.load_submission(directory)
            except (flux.SubmissionUnknown, FileNotFoundError):
                check.require(i == len(entries), "retry after an unknown attempt")
                return SubmissionRecord(node_key, None, tuple(ids), lease)
            if check_source:
                check.require(flux._saved_launch(saved)["source"] == self._source, "saved source differs from checkout")
            ids.append(SubmissionId(f"{node_key}/{i}/{saved.job_id}"))
        return SubmissionRecord(node_key, ids[-1], tuple(ids[:-1]), lease) if ids else None

    def _settings(self, spec, dependencies, host_override):
        req = spec.resource_req
        hosts = worker_hosts(req)
        argv, placement = spec.argv, _placement(req)
        if req.exclusive:
            check.require(host_override in hosts, "lease does not cover placement")
            placement = f"host:{host_override}"
        elif req.memory_gib > 36:
            check.require(set(hosts).isdisjoint(_SPARKS),
                          "large Spark jobs need an exclusive host or gb10 lease")
        shares = 4 * req.gpus if hosts[0] in _SPARKS else req.gpus
        resources = flux.FluxResources(req.cores, req.memory_gib, shares, req.walltime_s, placement)
        return dict(argv=argv, resources=resources, afterok=tuple(dep.job_id for dep in dependencies),
                    environment=_RUNTIME)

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
        directory = self.records / key / str(spec.attempt)
        if directory.exists() and self._unsubmitted(directory):
            # The owner holds the controller lock. Keep the interrupted launch for diagnosis.
            directory.rename(Path(tempfile.mkdtemp(dir=self.records, prefix="incomplete-")) / directory.name)
        try:
            saved = flux.submit_job(checkout=self.checkout, record_dir=directory, **settings)
        except (FileExistsError, flux.SubmissionUnknown):
            winner = self.reconcile(key)
            if not winner or winner.attempt != spec.attempt:
                raise
            if winner.submission_id is not None:
                flux.validate_launch(self._saved(winner.submission_id), source=self._source, **settings)
            return winner
        return SubmissionRecord(key, SubmissionId(f"{key}/{spec.attempt}/{saved.job_id}"), history, lease)

    def _job_status(self, sid):
        saved = self._saved(sid)
        result = flux.collect_job(saved, wait=False)
        return _campaign_verdict(result, saved, flux._saved_launch(saved)["argv"])

    def poll(self, ids: Sequence[SubmissionId]) -> dict[SubmissionId, JobStatus]:
        return {sid: self._job_status(sid) for sid in ids}

    def _reason(self, lease):
        return "pq-" + DIRECT_ASCII_STRICT.sha256([str(self.records), lease.resource_id, lease.owner, lease.prior_attempts])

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
            try:
                if held:
                    lease = replace(held, expires_at=max(held.expires_at, self.clock() + ttl_s))
                    if held != lease:
                        flux._publish_flux_json(path, asdict(lease))
                else:
                    if (path.exists() or _fv1e(host, "resource", "drain", "-no", "{reason}")
                            or _fv1e(host, "jobs", "--filter=running", "-no", "{id}")):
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
            except subprocess.SubprocessError:
                if not path.exists():
                    continue
            break
        raise BlockingIOError("exclusive lease unavailable")

    def reclaim_expired_leases(self, *, protected=frozenset(), terminal=frozenset()) -> None:
        for path, lease, identity in self._lease_files():
            if lease.owner in protected:
                continue
            host = lease.resource_id
            if (lease.owner, lease.prior_attempts + 1) not in terminal:
                record = self._load_record(lease.owner, check_source=False)
                if record and record.attempt > lease.prior_attempts:
                    sid = record.submission_id
                    if sid is None or self.poll([sid])[sid].active:
                        continue
                elif lease.expires_at > self.clock():
                    continue
            try:
                if _fv1e(host, "resource", "drain", "-no", "{reason}") == self._reason(lease):
                    _fv1e(host, "resource", "undrain", "0")
            except subprocess.SubprocessError:
                continue
            unlink_owned(path, identity)
