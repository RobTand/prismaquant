"""Translate campaign jobs into saved native launches and owned Spark drains."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import cached_property, partial
from pathlib import Path
import re
import subprocess
import tempfile
import time

from . import flux_jobs as flux
from .contract_checks import strict_json_loads
from .dag_protocol import (
    AdmissionHold, ExclusiveLease, FailureClass, HostCapacity, JobSpec, JobState, JobStatus, LeasePool, SubmissionId, SubmissionRecord,
    RETRYABLE, check, eligible_hosts_for, placement_hosts_for,
)
from .dag_telemetry import attempt_evidence
from .digests import DIRECT_ASCII_STRICT
from .fleet_defaults import BUILTIN_FLEET, SPARK_SHARED_GIB as _SPARK_SHARED_GIB
from .staged_manifest import decode_document, publish_staged_json, read_document, unlink_owned


def fleet_capacity(fleet):
    """The schedulable resources of a host generation. A role qualification is not a scheduler resource."""
    return {h.host: HostCapacity.from_dict(dict(
                host=h.host, platform=h.platform, arch=h.platform.partition("-")[0], gpus=h.gpus, cores=h.cores,
                memory_gib=h.memory_gib, shares_per_gpu=h.shares_per_gpu, exclusive_pools=h.exclusive_pools,
                host_only=h.host_only, shared_memory_gib=h.shared_memory_gib, uma=h.uma and h.gpus > 0, storage_tiers=h.storage_tiers))
            for h in fleet.hosts}


_CAPACITY = fleet_capacity(BUILTIN_FLEET)
_PLATFORM = {h: c.platform for h, c in _CAPACITY.items()}
_SPARKS = tuple(h for h, c in _CAPACITY.items() if "gb10" in c.exclusive_pools)
WORKER_ARCH = {h: c.arch for h, c in _CAPACITY.items()}
_RUNTIME = {"XDG_RUNTIME_DIR": "/run/user/1000"}
_HOST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")


def _placement(req, capacities):
    placement = req.placement
    for host, cap in capacities.items():
        arch, _, runtime = cap.platform.partition("-")
        if runtime and (placement in (cap.platform, runtime) or req.gpus and placement == arch):
            # The architecture pool excludes host-only producers.
            return arch if host in flux._HOSTS else f"host:{host}"
    return "aarch64" if req.gpus and placement == "portable" else placement


def _pool_hosts(capacities, pool):
    return tuple(h for h, c in capacities.items() if c.exclusive_pools and (pool == h or pool in c.exclusive_pools))


def worker_hosts(req, capacities=None, inventory=None):
    if capacities is None:
        check.require(req.nodes == 1 or req.exclusive or req.placement.startswith("host:"),
                      "multiple nodes require an exclusive pool or pinned hosts")
        # Standalone native launch translation has no controller admission budget.
        return placement_hosts_for(req, inventory or _CAPACITY)
    eligible = eligible_hosts_for(req, capacities)
    return tuple(h for h in capacities if h in eligible)


def largest_worker_cores(req, capacities=None, inventory=None):
    """The most cores of one host that can run ``req``: live capacity when given, else the static inventory."""
    table = (inventory or _CAPACITY) if capacities is None else capacities
    return max((table[h].cores for h in worker_hosts(req, capacities, inventory)), default=1)


@dataclass(frozen=True)
class _DrainLease:
    resource_id: str
    owner: str
    expires_at: float
    prior_attempts: int
    count: int = 1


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


@dataclass(frozen=True)
class GpuAdmission:
    io_gate: Path
    admission: Path
    max_age_s: int
    sparks: frozenset[str]

    @classmethod
    def from_execution(cls, execution, base, sparks=()):
        fields = {"io_gate_path", "admission_path", "gate_max_age_s", "gated_spark_hosts"}
        if not fields.intersection(execution):
            return None
        paths = [Path(base) / check.string(execution.get(k), where=k) for k in ("io_gate_path", "admission_path")]
        extra = execution.get("gated_spark_hosts", [])
        check.require(isinstance(extra, list), "gated_spark_hosts must be a list")
        hosts = {check.string(h, where="gated Spark", pattern=_HOST_NAME) for h in extra}
        age = check.integer(execution.get("gate_max_age_s", 60), where="gate_max_age_s", minimum=1)
        return cls(*paths, age, frozenset((*sparks, *hosts, *_SPARKS)))

    def verify(self, hosts, exclusive, clock, fleet_sparks=(), *, booked_gib=0, drained=()):
        """Check both files before reporting a temporary hold. A corrupt sample stops the controller."""
        holds = []
        try:
            line = read_document(self.io_gate, 4096)[0].decode()
            verdict = re.fullmatch(r"(GO|WAIT|HOLD)[ \t]+([0-9]+(?:\.[0-9]+)?)(?:[ \t]+[^\s=]+=[^\s]+)*[ \t]*\n?", line)
            check.require(verdict, "IO-GATE needs a verdict and an epoch")
            keys = [field.partition("=")[0] for field in line.split()[2:]]
            check.require(len(keys) == len(set(keys)), "duplicate IO-GATE field")
            if verdict[1] != "GO":
                holds.append(f"IO-GATE is {verdict[1]}")
            raw = read_document(self.admission, 1 << 20)[0]
            doc = check.mapping(strict_json_loads(raw, duplicate=lambda k: ValueError(f"duplicate field {k}"),
                                                  constant=lambda k: ValueError(f"invalid number {k}")), where="ADMISSION")
            now = clock()
            for name, epoch in (("IO-GATE", float(verdict[2])), ("ADMISSION", doc.get("epoch"))):
                check.require(type(epoch) in (int, float) and 0 <= epoch <= now + 1, f"{name} timestamp missing, invalid or in the future")
                if epoch < now - self.max_age_s:
                    holds.append(f"{name} is stale")
            gate = check.mapping(doc.get("io_gate"), where="ADMISSION.io_gate")
            check.require(type(gate.get("ok")) is bool and type(gate.get("fresh")) is bool
                          and gate.get("verdict") in ("GO", "WAIT", "HOLD", "MISSING"), "invalid ADMISSION.io_gate")
            if not (gate["ok"] and gate["fresh"] and gate["verdict"] == "GO"):
                holds.append("ADMISSION.io_gate must be fresh and GO")
            rows = check.mapping(doc.get("per_spark"), where="ADMISSION.per_spark")
            overflow = check.mapping(doc.get("cpu_overflow", {}), where="cpu_overflow")
            for host, sample in check.mapping(overflow.get("fv1e", {}), where="fv1e").items():
                check.mapping(sample, where=f"fv1e.{host}")
                for field in ("ecores_free", "ecores_gib_free"):
                    check.integer(sample.get(field), where=f"fv1e.{host}.{field}", minimum=0)
            for host in hosts:
                if host not in self.sparks and host not in fleet_sparks and host not in rows:
                    continue
                row = check.mapping(rows.get(host), where=f"ADMISSION.per_spark.{host}")
                flag = "admit_exclusive" if exclusive else "admit_shared"
                check.require(type(row.get("ok")) is bool, f"invalid telemetry status on {host}")
                if row["ok"]:  # The watcher emits null counts and throttling when telemetry is unavailable.
                    check.integer(row.get("external_gpu_count"), where=f"{host}.external_gpu_count", minimum=0)
                    check.require(type(row.get("throttled")) is bool and type(row.get(flag)) is bool
                                  and (exclusive or isinstance(row.get("gate_state"), str)), f"invalid GPU admission on {host}")
                if not (row["ok"] and row[flag] and (exclusive or row["gate_state"] == "OPEN")
                        and row["external_gpu_count"] == 0 and not row["throttled"]):
                    holds.append(f"GPU admission refused on {host}")
                # sched-now=free can report zero after a drain. The lease owner checked the drain and running jobs.
                if booked_gib > _SPARK_SHARED_GIB and host not in drained:
                    holds.append(f"fv1e on {host} must be drained and empty above {_SPARK_SHARED_GIB} GiB")
        except (OSError, ValueError) as exc:
            raise ValueError(f"GPU preflight failed: {exc}") from exc
        if holds:
            raise AdmissionHold("GPU preflight holds: " + ", ".join(holds))


class FluxBackend:
    def __init__(self, checkout: Path, records: Path, *, clock=time.time, host_capacities=None, fleet=BUILTIN_FLEET,
                 admission=None, ordered_map=map):
        self.checkout, self.records = Path(checkout).resolve(), Path(records).resolve()
        self.clock, self.admission = clock, admission
        self.map_checks = ordered_map
        self.leases = self.records / "leases"
        self._capacities = dict(fleet_capacity(fleet) if host_capacities is None else host_capacities)
        self._scratch = {h.host: h.scratch for h in fleet.hosts}
        self._added = {h.host: h for h in fleet.hosts if h.host not in BUILTIN_FLEET}
        self._quiet = False  # True after a wait without an event. Only then can one bulk read stand for running jobs.
        check.require(all(isinstance(c, HostCapacity) and c.host == h for h, c in self._capacities.items()),
                      "invalid host capacity inventory")
        for h, cap in self._capacities.items():
            if "gb10" in cap.exclusive_pools and (cap.shared_memory_gib or cap.memory_gib) > _SPARK_SHARED_GIB:
                self._capacities[h] = replace(cap, shared_memory_gib=_SPARK_SHARED_GIB)

    def host_capacity(self) -> dict[str, HostCapacity]:
        return self._capacities.copy()

    def lease_owners(self):
        return {lease.resource_id: lease.owner for _, lease, _ in self._lease_files()}

    @cached_property
    def _source(self):
        return flux._source_identity(self.checkout)

    def check_shares(self, host):
        """An exclusive lease reserves every declared share of an added host. The live scheduler must hold exactly these."""
        if added := self._added.get(host):
            held = flux.scheduled_gpu_shares(host)
            check.require(held == added.gpus * added.shares_per_gpu, f"{host} has {held} GPU shares in the scheduler, and its "
                          f"eligibility document states {added.gpus} x {added.shares_per_gpu}")

    def check_worker(self, host, argv):
        self.check_shares(host)
        self.records.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="preflight-", dir=self.records)) / host
        saved = flux.submit_job(argv, checkout=self.checkout, record_dir=directory, environment=_RUNTIME,
                                resources=flux.FluxResources(1, 2, 0, 120, f"host:{host}", scratch=self._scratch.get(host)))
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

    def _load_record(self, node_key: str, *, check_source: bool, with_lease=True) -> SubmissionRecord | None:
        root = self.records / check.sha256(node_key, where="node key")
        try:
            entries = {p.name for p in root.iterdir()}
        except FileNotFoundError:
            return None
        check.require(entries == {str(i + 1) for i in range(len(entries))}, "incomplete submission history")
        ids = []
        for i in range(1, len(entries) + 1):
            directory = root / str(i)
            if i == len(entries) and self._unsubmitted(directory):
                break
            try:
                saved = flux.load_submission(directory)
            except (flux.SubmissionUnknown, FileNotFoundError):
                check.require(i == len(entries), "retry after an unknown attempt")
                ids.append(None)
                break
            if check_source:
                check.require(flux._saved_launch(saved)["source"] == self._source, "saved source differs from checkout")
            ids.append(SubmissionId(f"{node_key}/{i}/{saved.job_id}"))
        if ids:
            lease = self._owned_lease(node_key, len(ids) - 1) if with_lease else None
            return SubmissionRecord(node_key, ids[-1], tuple(ids[:-1]), lease)

    def _settings(self, spec, dependencies, leased):
        req = spec.resource_req
        hosts = placement_hosts_for(req, self._capacities)
        argv, placement = spec.argv, _placement(req, self._capacities)
        if req.exclusive:
            check.require(leased and len(leased) == req.nodes and set(leased) <= set(hosts),
                          "lease does not cover placement")
            hosts = leased
            placement = "host:" + ",".join(hosts)
        elif req.nodes > 1:
            check.require(placement.startswith("host:") and len(hosts) == req.nodes, "multiple nodes require pinned hosts")
        elif req.eligible_hosts or placement == "gpu" or placement.startswith("host:") and len(hosts) > 1:
            hosts = sorted(worker_hosts(req, self._capacities))[:req.nodes]
            placement = "host:" + ",".join(hosts)
        if not req.exclusive:
            check.require(all(c.shared_memory_gib is None or req.memory_gib <= c.shared_memory_gib
                              for c in (self._capacities[h] for h in hosts)),
                          "large Spark jobs need an exclusive host or gb10 lease")
        shares, = {self._capacities[h].shares_per_gpu * req.gpus for h in hosts}
        host = placement.removeprefix("host:")
        # One schedulable share means one GPU owner, so the host lock also excludes work outside Flux. Concurrent shares
        # or GPUs of an added host must not wait for each other.
        lock = host in self._added and self._added[host].gpus * self._added[host].shares_per_gpu == 1
        resources = flux.FluxResources(req.cores, req.memory_gib, shares, req.walltime_s, placement, req.nodes,
                                       self._scratch.get(host), lock and req.gpus > 0)
        environment = _RUNTIME
        if spec.operation == "verify_queue":
            environment = _RUNTIME | {flux.VERIFIER_SEED_FILE: flux.verifier_seed_file()}
        return dict(argv=argv, resources=resources, afterok=tuple(dependencies), environment=environment)

    def validate_record(self, spec, record, after):
        saved = self._saved(record.submission_id)
        hosts = record.lease.leased_hosts if record.lease else tuple(
            flux._saved_launch(saved)["resources"]["placement"].removeprefix("host:").split(","))
        # The controller has already accepted these artifacts. Only standalone jobs need native edges.
        dependencies = [] if spec.operation else [self._saved(sid) for sid in after]
        flux.validate_launch(saved, source=self._source, **self._settings(spec, dependencies, hosts))

    def admit(self, spec, hosts, lease):
        """Check the selected hosts before intent publication. Bind the check to this launch."""
        req = spec.resource_req.on(hosts[0])
        if not req.gpus or not self.admission:
            return self.submit
        sparks = _pool_hosts(self._capacities, "gb10")
        exclusive = bool(req.exclusive) or any(self._capacities[h].shares_per_gpu * req.gpus >= 4 for h in hosts)
        try:
            self.admission.verify(hosts, exclusive, self.clock, sparks, booked_gib=req.memory_gib,
                                  drained=lease.leased_hosts if lease else ())
        except ValueError:
            if lease:
                self._release_drains(self._owned_entries(spec.node_key))
            raise
        return partial(self._submit, admitted=(spec.node_key, tuple(hosts), req.gpus, req.memory_gib, req.exclusive))

    def submit(self, spec: JobSpec, *, after: Sequence[SubmissionId]) -> SubmissionRecord:
        return self._submit(spec, after=after, admitted=None)

    def _submit(self, spec, *, after, admitted):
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
            check.require(sid and self.poll([sid])[sid].failure in RETRYABLE,
                          "only a confirmed infrastructure fault permits retry")
            history = (*prior.previous, sid)
        check.require(spec.attempt == len(history) + 1, "attempt sequence mismatch")
        for saved in dependencies:
            flux.validate_dependency(saved)
        lease = None
        if req.exclusive:
            hosts = worker_hosts(req, self._capacities)
            lease = self.acquire_exclusive_lease(LeasePool(str(req.exclusive), req.nodes, hosts), key, req.ttl_s)
        settings = self._settings(spec, dependencies, lease and lease.leased_hosts)
        if req.gpus and self.admission:
            placement = settings["resources"].placement
            targets = placement[5:].split(",") if placement.startswith("host:") else placement_hosts_for(req, self._capacities)
            if admitted != (key, tuple(targets), req.gpus, req.memory_gib, req.exclusive):
                self.admit(spec, targets, lease)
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

    @staticmethod
    def _job_status(saved):
        result = flux.collect_job(saved, wait=False)
        return _campaign_verdict(result, saved, flux._saved_launch(saved)["argv"])

    def poll(self, ids: Sequence[SubmissionId]) -> dict[SubmissionId, JobStatus]:
        """Settle each job on its full native evidence. After a quiet wait, one bulk read finds the jobs that still run.

        After an event every job is read in full, because the bulk list can lag behind the event.
        """
        saved = {sid: self._saved(sid) for sid in ids}
        live = flux.live_jobs(saved.values()) if self._quiet and len(saved) > 1 else ()
        self._quiet = False
        ended = [sid for sid, job in saved.items() if job not in live]
        settled = dict(zip(ended, self.map_checks(self._job_status, [saved[sid] for sid in ended]), strict=True))
        return {sid: settled.get(sid, JobStatus(JobState.RUNNING)) for sid in saved}

    def final_cgroup_peak(self, record, host):
        """Only the wrapper writes this field, after it reaps the payload and removes scratch."""
        saved = self._saved(record.submission_id)
        check.require(saved.record_dir == self.records / record.node_key / str(record.attempt), "foreign memory attempt")
        scratch = decode_document(read_document(saved.record_dir / "scratch.json", 1 << 20)[0])
        check.require(scratch["host"] == host and flux.job_id_number(scratch["job_id"]) == flux.job_id_number(saved.job_id),
                      "foreign memory observation")
        return check.integer(scratch.get("memory_peak_bytes"), where="final cgroup peak", minimum=1)

    def attempt_evidence(self, record):
        """The native times and the worker phases of an ended attempt, for the efficiency telemetry."""
        saved = self._saved(record.submission_id)
        return attempt_evidence(saved.record_dir, flux.job_timeline(saved))

    def wait(self, ids: Sequence[SubmissionId], timeout):
        """Return early when a job ends. The answer is a hint: the controller reconciles after every wait."""
        try:
            woken = flux.wait_any([self._saved(sid) for sid in ids], timeout)
        except (OSError, ValueError, RuntimeError):
            return False  # The next reconciliation reads the same records and reports a lasting fault.
        self._quiet = not woken
        return woken

    def _reason(self, lease):
        return "pq-" + DIRECT_ASCII_STRICT.sha256([str(self.records), lease.resource_id, lease.owner, lease.prior_attempts])

    def _lease_files(self):
        for path in sorted(self.leases.glob("*.json"), key=lambda path: path.stem):
            try:
                raw, identity = read_document(path, 4096)
            except FileNotFoundError:
                continue
            lease = _DrainLease(**decode_document(raw))
            check.integer(lease.prior_attempts, where="prior attempts", minimum=0)
            check.integer(lease.count, where="lease count", minimum=1)
            # The lease directory serves every recipe. A host outside this inventory is another recipe's added host: keep
            # its lease in the accounts. A host of this inventory must have an exclusive pool.
            check.sha256(lease.owner, where="lease owner")
            check.require(lease.resource_id == path.stem and _HOST_NAME.fullmatch(path.stem) and (
                path.stem not in self._capacities or path.stem in _pool_hosts(self._capacities, path.stem)), "invalid lease host")
            yield path, lease, identity

    def _owned_entries(self, owner):
        return [entry for entry in self._lease_files() if entry[1].owner == owner]

    def _owned_lease(self, owner, prior):
        held = [lease for _, lease, _ in self._owned_entries(owner) if lease.prior_attempts == prior]
        if held and all(m.count == len(held) for m in held):
            return ExclusiveLease(",".join(m.resource_id for m in held), owner, min(m.expires_at for m in held))

    def _active_attempt(self, record):
        sid = record.submission_id
        return sid is None or self.poll([sid])[sid].active

    def _release_drains(self, entries):
        for path, lease, identity in entries:
            try:
                host = lease.resource_id
                if _fv1e(host, "resource", "drain", "-no", "{reason}") == self._reason(lease):
                    _fv1e(host, "resource", "undrain", "0")
            except subprocess.SubprocessError:
                continue
            unlink_owned(path, identity)

    def acquire_exclusive_lease(self, host_or_pool: str, owner: str, ttl_s: int, *, count=1) -> ExclusiveLease:
        check.sha256(owner, where="lease owner")
        check.integer(ttl_s, where="lease TTL", minimum=1)
        hosts = _pool_hosts(self._capacities, host_or_pool)
        if isinstance(host_or_pool, LeasePool):
            if type(count) is int and count == 1:
                count = host_or_pool.nodes
            check.require(count == host_or_pool.nodes, "different exclusive lease width")
            if host_or_pool.hosts:
                hosts = tuple(h for h in hosts if h in host_or_pool.hosts)
        check.integer(count, where="lease count", minimum=1)
        check.require(len(hosts) >= count, "exclusive pool has too few hosts")
        self.leases.mkdir(parents=True, exist_ok=True)
        entries = self._owned_entries(owner)
        record = self._load_record(owner, check_source=False, with_lease=False)
        prior = record.attempt if record else 0
        held = [lease for _, lease, _ in entries]
        if held:
            conflict = "partial or conflicting exclusive leases"
            oldest = min(m.prior_attempts for m in held)
            check.require(len(held) <= count and all(m.prior_attempts <= prior for m in held), conflict)
            live = oldest < prior and self._active_attempt(record)
            expected = prior - 1 if live else prior
            complete = len(held) == count and all(m.count == count and m.resource_id in hosts
                                                  and m.prior_attempts == expected for m in held)
            if not complete:
                check.require(not live, conflict)
                self._release_drains(entries)
                if any(path.exists() for path, _, _ in entries):
                    raise BlockingIOError("releasing orphaned partial exclusive lease")
                held = []
        expires = self.clock() + ttl_s
        if held:
            hosts = tuple(m.resource_id for m in held)
            expires = max(expires, *(m.expires_at for m in held))
        elif count > 1:
            hosts = sorted(hosts)
        created, ready = [], []
        try:
            for index, host in enumerate(hosts):
                if not held and len(hosts) - index < count - len(ready):
                    break
                path = self.leases / f"{host}.json"
                try:
                    if held:
                        lease = held[len(ready)]
                    else:
                        if (path.exists() or _fv1e(host, "resource", "drain", "-no", "{reason}")
                                or _fv1e(host, "jobs", "--filter=running", "-no", "{id}")):
                            continue
                        lease = _DrainLease(host, owner, expires, prior, count)
                        try:
                            publish_staged_json(path, asdict(lease))
                        except FileExistsError:
                            continue
                        created.append((path, lease, read_document(path, 4096)[1]))
                    reason = self._reason(lease)
                    current = _fv1e(host, "resource", "drain", "-no", "{reason}")
                    if not current:
                        _fv1e(host, "resource", "drain", "0", reason)
                        current = _fv1e(host, "resource", "drain", "-no", "{reason}")
                    if current != reason or _fv1e(host, "jobs", "--filter=running", "-no", "{id}"):
                        break
                except subprocess.SubprocessError:
                    if not held and not path.exists():
                        continue
                    break
                ready.append(host)
                if len(ready) == count:
                    for old in held:
                        if old.expires_at != expires:
                            flux._publish_flux_json(self.leases / f"{old.resource_id}.json",
                                                    asdict(replace(old, expires_at=expires)))
                    return ExclusiveLease(",".join(ready), owner, expires)
            raise BlockingIOError("exclusive lease unavailable")
        except BaseException:
            self._release_drains(created)
            raise

    def reclaim_expired_leases(self, *, protected=frozenset(), terminal=frozenset()) -> None:
        groups = {}
        for entry in self._lease_files():
            lease = entry[1]
            groups.setdefault((lease.owner, lease.prior_attempts), []).append(entry)
        for (owner, prior), entries in groups.items():
            if owner in protected:
                continue
            if (owner, prior + 1) not in terminal:
                record = self._load_record(owner, check_source=False, with_lease=False)
                if record and record.attempt > prior:
                    if self._active_attempt(record):
                        continue
                elif max(m.expires_at for _, m, _ in entries) > self.clock():
                    continue
            self._release_drains(entries)
