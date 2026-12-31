"""Serialize admission locally. Durable attempt intents cover the whole admission domain."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import fcntl
from fractions import Fraction
import os
from pathlib import Path
import socket
import sqlite3
import time

from .dag_graph import CampaignGraph
from .dag_protocol import (
    HOST_YIELD_PAUSE_S, RETRYABLE, AdmissionHold, DiskUsage, ExclusiveLease, FailureClass, JobBackend, JobSpec, JobState, JobStatus, LeasePool,
    ResourceReq, SubmissionRecord, check, eligible_hosts_for, host_cohorts, placement_limits, rank_cache_tiers,
)
from .dag_telemetry import HOST_YIELD_THRESHOLD, DagTelemetryCollector
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .mount_facts import descriptor_mount_id, find_mount
from .staged_manifest import decode_document, publish_staged_json, read_document, unlink_owned


def require_share(path):
    shared = Path(path).resolve().is_relative_to("/mnt/shared")
    if shared and not os.path.ismount("/mnt/shared"):
        raise ValueError("shared filesystem is not mounted")


def filesystem_usage(path: str) -> DiskUsage:
    """Charge aliases together on this controller. Include space unavailable to this user."""
    require_share(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        stats, device = os.fstatvfs(fd), os.fstat(fd).st_dev
    finally:
        os.close(fd)
    total = stats.f_blocks * stats.f_frsize
    return DiskUsage(device_id=str(stats.f_fsid or device), used_bytes=total - stats.f_bavail * stats.f_frsize, total_bytes=total)


def available(usage, ceiling=Fraction(88, 100)):
    check.require(isinstance(usage, DiskUsage), "expected named disk usage")
    return int(usage.total_bytes * ceiling) - usage.used_bytes


def storage_claims(req, usage=filesystem_usage, ceiling=Fraction(88, 100)):
    claims, capacity = {}, {}
    for path, size in ((req.filesystem, req.output_bytes), *req.extra_bytes.items()):
        if not size:
            continue
        observed = usage(path)
        free = available(observed, ceiling)
        fs = observed.device_id
        claims[fs] = check.integer(claims.get(fs, 0) + size, where="pool bytes", minimum=1)
        capacity[fs] = min(free, capacity.get(fs, free))
    return claims, capacity


def _read_attempt(path):
    return decode_document(read_document(path, 16 << 20)[0])


def _publish_attempt(path, value):
    try:
        return publish_staged_json(path, value)
    except FileExistsError:
        raw = read_document(path, 16 << 20)[0]
        check.require(codec.encoded(decode_document(raw)) == codec.encoded(value), f"conflicting pin at {path}")
        return bytes_sha256hex(raw)


class _ColdVerification(Exception):
    """Return a read-only check to the controller without keeping its ledger lock."""

    def __init__(self, name, identity, verify):
        self.name, self.identity, self.verify = name, identity, verify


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
            resource TEXT, expires REAL, PRIMARY KEY(node, attempt))""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS claims(
            node TEXT, attempt INTEGER, fs TEXT, bytes INTEGER, PRIMARY KEY(node, attempt, fs))""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS claim_campaign(
            node TEXT, attempt INTEGER, campaign TEXT, PRIMARY KEY(node, attempt))""")

    def close(self):
        self.db.close()

    @contextmanager
    def controller(self):
        """Hold the one controller lock of this ledger. The body gets the seconds that it waited."""
        start = time.monotonic()
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield time.monotonic() - start

    @staticmethod
    def row(record, status):
        lease = record.lease
        return (record.node_key, record.attempt, record.submission_id, status.state, status.failure,
                lease and lease.resource_id, lease and lease.expires_at)

    def unclaimed(self):
        return set(self.db.execute("""SELECT node,attempt,id,state,failure,resource,expires FROM attempts AS a
            WHERE NOT EXISTS (SELECT 1 FROM claims WHERE node=a.node AND attempt=a.attempt)"""))

    def record(self, record, status, claims, *, campaign_id=None):
        row = self.row(record, status)
        key = row[:2]
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("""INSERT OR REPLACE INTO attempts(node,attempt,id,state,failure,resource,expires)
                               VALUES (?,?,?,?,?,?,?)""", row)
            self.db.execute("DELETE FROM claims WHERE node=? AND attempt=?", key)
            self.db.execute("DELETE FROM claim_campaign WHERE node=? AND attempt=?", key)
            if status.active:
                if campaign_id is not None:
                    self.db.execute("INSERT INTO claim_campaign VALUES (?,?,?)", (*key, campaign_id))
                self.db.executemany("INSERT INTO claims VALUES (?,?,?,?)",
                                    ((*key, fs, size) for fs, size in claims.items()))

    def reserved(self, fs, *, claiming_campaign=None):
        """Return committed bytes. A new claim can use the rest of its own reservation."""
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='campaign_disk'").fetchone():
            return sum(row[0] for row in self.db.execute("SELECT bytes FROM claims WHERE fs=?", (fs,)))
        return self.db.execute("""
            WITH active AS (SELECT * FROM campaign_reservations WHERE fs_key=:fs OR pool=:fs),
            tasks AS (
                SELECT campaign, SUM(bytes) AS used FROM claims LEFT JOIN claim_campaign USING(node,attempt)
                WHERE fs=:fs OR fs IN (SELECT fs_key FROM active) OR fs IN (SELECT pool FROM active)
                GROUP BY campaign
            )
            SELECT COALESCE((SELECT SUM(used) FROM tasks),0) +
                   COALESCE(SUM(MAX(reserved_bytes - COALESCE(used,0),0)),0)
            FROM active LEFT JOIN tasks USING(campaign) WHERE campaign IS NOT :claiming
        """, {"fs": fs, "claiming": claiming_campaign}).fetchone()[0]


@dataclass
class CampaignStatus:
    records: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    waiting: dict = field(default_factory=dict)
    bound: dict = field(default_factory=dict)
    accepted: dict = field(default_factory=dict)
    pins: dict = field(default_factory=dict)
    waiting_for_lease: bool = False
    coverage: dict = field(default_factory=dict)
    watched: tuple = ()  # Every live submission of this controller. Its end can change what may run next.
    hosts: dict = field(default_factory=dict)
    retry_after_s: float | None = None

    @property
    def replan_needed(self):
        return any(job.failure == FailureClass.RESOURCE_REFUSAL for job in self.jobs.values())

    @property
    def halted(self):
        return any(job.state == JobState.DEPENDENCY_FAILED or job.failure not in (None, *RETRYABLE)
                   for job in self.jobs.values())


_UNKNOWN = JobStatus(JobState.UNKNOWN)
_ABANDONED = JobStatus(JobState.FAILED, FailureClass.UNCLASSIFIED, "abandoned by operator")


def _terminal(record, job, intent):
    return dict(node_key=record.node_key, submission_id=record.submission_id, attempt=record.attempt,
                previous=record.previous, **asdict(job), intent=codec.sha256(intent))


def _failed(exc):
    return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, str(exc))


def _spec(doc):
    return JobSpec(**(doc | dict(argv=tuple(doc["argv"]), after_keys=tuple(doc["after_keys"]),
                                 resource_req=ResourceReq.from_dict(doc["resource_req"]))))


def _request_file(spec):
    path, digest, number = spec.argv[-3:]
    path = Path(path)
    check.require(number == str(spec.attempt) and path.parent.name == spec.node_key
                  and path.name in ("request.json", f"request-{number}.json"), "wrong attempt request path")
    raw, identity = read_document(path, 16 << 20)
    check.require(bytes_sha256hex(raw) == digest, "saved request digest differs")
    return path, identity, raw


def _chosen_hosts(spec, lease, intent):
    req = spec.resource_req
    hosts = intent.get("chosen_hosts", [])
    check.require(isinstance(hosts, list), "invalid chosen_hosts")
    for host in hosts:
        check.string(host, where="chosen_hosts")
    pins = tuple(req.placement[5:].split(",")) if req.placement.startswith("host:") else ()
    chosen = lease.leased_hosts if lease else tuple(hosts) or pins
    if "chosen_hosts" in intent and (hosts or req.eligible_hosts or lease):
        check.require(tuple(hosts) == chosen and len(set(hosts)) == len(hosts) == req.nodes
                      and (not pins or pins == chosen) and (not req.eligible_hosts or set(hosts) <= set(req.eligible_hosts)),
                      "conflicting chosen_hosts")
    return chosen


def _critical_path_weights(graph, durations):
    weights = durations.copy()
    for child in reversed(graph.nodes):
        for parent in graph.parents[child]:
            weights[parent] = max(weights[parent], durations[parent] + weights[child])
    return weights


class _Fleet:
    """One tick of physical resource accounting across the controller's campaigns."""

    def __init__(self, capacities, owners, saved):
        self.capacities = capacities
        self.owners = dict(owners)
        self.gpu_leases = set()
        self.preloads = Counter()
        self.shared_tier = {h: next((t for t in rank_cache_tiers(c) if t.shared), None) for h, c in capacities.items()}
        self.reserved = set()
        self.free = {h: (c.gpus, c.cores, c.memory_gib) for h, c in capacities.items()}
        # Another recipe on this ledger can hold a host that this inventory lacks. Its durable intent names the host, so
        # account for the attempt. ``capacities`` does not change, so this recipe still cannot schedule work there.
        for spec, record, job, intent in saved.values():
            if capacities and job.active:
                for h in _chosen_hosts(spec, record.lease, intent):
                    self.free.setdefault(h, (0, 0, 0))
        self.count = Counter()
        self.active = Counter()
        unpinned = []
        for spec, record, job, intent in saved.values():
            if not job.active:
                continue
            req = spec.resource_req
            self.active[intent.get("placement", req.placement)] += 1
            if not capacities:
                continue
            hosts = _chosen_hosts(spec, record.lease, intent)
            if hosts:
                self.charge(req, hosts, record.node_key)
            else:
                unpinned.append(spec)
        # Place legacy pool attempts after all known assignments. Count each attempt once.
        for spec in unpinned:
            req = spec.resource_req
            eligible = eligible_hosts_for(req, capacities)
            _, hosts = self.candidates(req, eligible, spec.node_key)
            self.charge(req, hosts[:req.nodes], spec.node_key)

    def charge(self, req, hosts, key):
        for h in hosts:
            check.require(h in self.free, f"unknown active host {h}")
            gpus, cores, memory = self.free[h]
            need = req.on(h)
            self.free[h] = gpus - req.gpus, cores - need.cores, memory - need.memory_gib
            self.count[h] += 1
            self.preloads[h] += need.io_preload
            if need.exclusive:
                check.require(self.owners.get(h, key) == key, f"conflicting lease on {h}")
                self.owners[h] = key
                if need.gpus:
                    self.gpu_leases.add(h)

    def fitting(self, req, eligible, key):
        def fits(h):
            need = req.on(h)
            beside_gpu = need.io_preload and h in self.gpu_leases
            if h in self.reserved or (not beside_gpu and h in self.owners and (not need.exclusive or self.owners[h] != key)):
                return False
            gpus, cores, memory = self.free[h]
            if need.exclusive and self.count[h] > (self.preloads[h] if need.gpus else 0):
                return False
            return need.gpus <= gpus and need.cores <= cores and need.memory_gib <= memory

        def score(h):
            cap = self.capacities[h]
            gpus, cores, memory = self.free[h]
            if not req.gpus:
                tier = self.shared_tier[h] if req.io_preload else None
                return cap.gpus > 0, -tier.bandwidth_gbps if tier else 0, cap.memory_gib, -cores, self.count[h], h
            return bool(cap.exclusive_pools), cap.memory_gib, -gpus, -memory, -cores, h

        return tuple(sorted(filter(fits, eligible), key=score))

    def candidates(self, req, eligible, key):
        fitting = self.fitting(req, eligible, key)
        ranked = fitting + tuple(h for h in eligible if h not in fitting)
        hosts = max(host_cohorts(req, self.capacities, ranked), default=(),
                    key=lambda group: min(req.nodes, sum(h in fitting for h in group)))
        return tuple(h for h in hosts if h in fitting), hosts

    def reserve(self, nodes, hosts, fitting):
        ranked = sorted(hosts, key=lambda h: (h not in fitting, h in self.owners or self.count[h] > 0, h))
        self.reserved.update(ranked[:nodes])

    def assign(self, spec, eligible, backend, prior):
        key, req = spec.node_key, spec.resource_req
        fitting, hosts = self.candidates(req, eligible, key)
        reserve = req.exclusive or req.nodes > 1 or any(req.on(h).exclusive for h in hosts)
        if self.capacities and len(fitting) < req.nodes:
            if reserve:
                self.reserve(req.nodes, hosts, fitting)
            return None
        if not prior:
            check.require(backend.reconcile(key) is None, "submission without durable intent")
        # Keep a multi-host lease atomic. A single GPU job can try each host with its own budget and gate.
        single = fitting and req.nodes == 1 and (req.gpus or req.per_host)
        candidates = ((h,) for h in fitting) if single else (fitting,)
        held = None
        for group in candidates:
            need = req.on(group[0]) if group else req
            chosen, lease = group[:req.nodes], None
            try:
                if need.exclusive:
                    pool = LeasePool(str(need.exclusive), req.nodes, group)
                    lease = backend.acquire_exclusive_lease(pool, key, need.ttl_s)
                    chosen = lease.leased_hosts
                    check.require(len(chosen) == req.nodes and (not self.capacities or set(chosen) <= set(group)),
                                  "lease outside eligible hosts")
                submit = backend.admit(spec, chosen, lease) if chosen and hasattr(backend, "admit") else None
                return chosen, lease, submit or backend.submit
            except AdmissionHold as exc:
                held = exc
            except BlockingIOError as exc:
                held = held or exc
        if reserve:
            self.reserve(req.nodes, hosts, fitting)
        raise held


class Reconciler:
    def __init__(self, graph: CampaignGraph, backend: JobBackend, ledger: ControllerLedger, pins: Path, *,
                 max_concurrent=None, max_concurrent_per_placement=None, max_retries=2, ceiling=0.88, usage=filesystem_usage, gate=None, out=None, host_yield_threshold=HOST_YIELD_THRESHOLD,
                 campaign_id=None):
        """``out`` is the campaign directory, which gets the efficiency telemetry of every run. A graph with a root knows it."""
        self.campaign_id = campaign_id
        self.gate = gate
        root = getattr(graph, "root", None)
        self.telemetry = DagTelemetryCollector(out or (root.parent if root else pins), graph=graph, host_yield_threshold=host_yield_threshold)
        self.paused = {}  # {host: the monotonic time when it may get work again}
        self.yields = Counter()  # Attempts that no failure ended, for each node key.
        self.graph, self.backend, self.ledger = graph, backend, ledger
        self.pins = Path(pins).resolve()
        self.intents = self.pins / "intents"
        self.max_concurrent = None if max_concurrent is None else check.integer(max_concurrent, where="max_concurrent", minimum=1)
        self.caps = placement_limits({} if max_concurrent_per_placement is None else max_concurrent_per_placement)
        self.max_retries = check.integer(max_retries, where="max_retries", minimum=0)
        self.ceiling = Fraction(str(ceiling))
        check.require(0 < self.ceiling <= Fraction(88, 100), "invalid filesystem ceiling")
        self.usage = usage
        self.verified = {}
        self.terminal = {}
        self.owner = None
        self.federated_cursor = None

    def _pin(self, record):
        return self.pins / f"{record.node_key}.{record.attempt}.json"

    def _pause(self, hosts, deadline):
        check.require(type(deadline) in (int, float) and 0 <= deadline < float("inf"), "invalid host yield deadline")
        remaining = min(HOST_YIELD_PAUSE_S, deadline - time.time())
        if remaining > 0:
            until = time.monotonic() + remaining
            for host in hosts:
                self.paused[host] = max(until, self.paused.get(host, until))

    def _ack(self, record):
        path = (self.intents / self._pin(record).name).with_suffix(".ack")
        if record.submission_id:
            _publish_attempt(path, {"id": record.submission_id})
        else:
            _publish_attempt(path.with_suffix(".unknown"), {"attempt": record.attempt})

    def _recover(self):
        """Restore every active claim, including attempts outside the selected graph."""
        active, history = {}, {}
        persisted = self.ledger.unclaimed()
        terminal = {}
        lookup = getattr(self.backend, "accounting_record", self.backend.reconcile)
        for path in sorted(self.intents.glob("*.json")):
            raw, identity = read_document(path, 16 << 20)
            intent = decode_document(raw)
            spec = _spec(intent["spec"])
            key = spec.node_key
            lease = ExclusiveLease(**intent["lease"]) if intent["lease"] else None
            chosen = _chosen_hosts(spec, lease, intent)
            previous = tuple(intent["previous"])
            record = SubmissionRecord(key, None, previous, lease)
            pin = self._pin(record)
            check.require(pin.name == path.name and spec.attempt == record.attempt, "wrong durable attempt")
            ack = path.with_suffix(".ack")
            submitted = _read_attempt(ack)["id"] if ack.exists() else None
            if pin.exists():
                raw = read_document(pin, 16 << 20)[0]
                saved = decode_document(raw)
                check.require(saved["node_key"] == key and saved["attempt"] == spec.attempt
                              and saved["intent"] == codec.sha256(intent), "conflicting terminal pin")
                job = JobStatus(JobState(saved["state"]), FailureClass(saved["failure"]) if saved["failure"] else None,
                                saved["detail"])
                record = replace(record, submission_id=saved["submission_id"])
                if job == _ABANDONED:
                    check.require(codec.encoded(saved) == codec.encoded(_terminal(record, job, intent)), "invalid abandonment")
                else:
                    check.require(not job.active and record.submission_id, "unconfirmed terminal pin")
                check.require(submitted == record.submission_id, "terminal pin differs from acknowledgement")
                attempt_key = key, spec.attempt
                digest = terminal[attempt_key] = bytes_sha256hex(raw)
                if job.failure == FailureClass.HOST_YIELD and "yield_until_utc" in saved and self.terminal.get(attempt_key) != digest:
                    self._pause(chosen, saved["yield_until_utc"])
                if self.terminal.get(attempt_key) != digest or self.ledger.row(record, job) not in persisted:
                    self.ledger.record(record, job, {})
            else:
                observed = lookup(key)
                if (observed is None or observed.attempt < spec.attempt) and (submitted or path.with_suffix(".unknown").exists()):
                    observed = record
                if observed is None or observed.attempt < spec.attempt:
                    # The backend certifies absence. Never drop a saved acknowledgement.
                    known = self.ledger.db.execute("SELECT id FROM attempts WHERE node=? AND attempt=?",
                                                   (key, spec.attempt)).fetchone()
                    check.require(not known or known == (None,), "lost saved submission")
                    check.require(((*observed.previous, observed.submission_id) if observed else ()) == previous,
                                  "lost submission history")
                    if spec.operation and Path(spec.argv[-3]).name != "request.json":
                        # Only a proven absent attempt can give up its private request name.
                        try:
                            request, signature, _ = _request_file(spec)
                        except FileNotFoundError:
                            pass
                        else:
                            unlink_owned(request, signature)
                    unlink_owned(path, identity)
                    self.ledger.db.execute("DELETE FROM claims WHERE node=? AND attempt=?", (key, spec.attempt))
                    self.ledger.db.execute("DELETE FROM claim_campaign WHERE node=? AND attempt=?", (key, spec.attempt))
                    self.ledger.db.execute("DELETE FROM attempts WHERE node=? AND attempt=?", (key, spec.attempt))
                    continue
                check.require((observed.node_key, observed.previous) == (key, previous), "wrong recovered attempt")
                if observed.lease:
                    check.require(lease and (lease.resource_id, lease.owner) ==
                                  (observed.lease.resource_id, observed.lease.owner), "conflicting lease")
                record = replace(record, submission_id=observed.submission_id)
                if submitted and record.submission_id:
                    check.require(submitted == record.submission_id, "changed submission ID")
                if not submitted:
                    self._ack(record)
                if record.submission_id:
                    active[key] = record
                elif submitted:
                    record = replace(record, submission_id=submitted)
                job = _UNKNOWN
                self.ledger.record(record, job, intent["claims"], campaign_id=intent.get("campaign_id"))
            if spec.operation:
                _request_file(spec)
            history[key, record.attempt] = (spec, record, job, intent)
        for row in self.ledger.db.execute("SELECT node,attempt FROM attempts"):
            check.require(row in history, "missing durable reservation")
        if hasattr(self.backend, "attempts"):
            check.require(self.backend.attempts() <= history.keys(), "native attempt without durable intent")
        ids = [r.submission_id for r in active.values()]
        check.require(len(ids) == len(set(ids)), "duplicate submission ID")
        polled = self.backend.poll(ids) if ids else {}
        latest = {}
        self.yields.clear()
        for (key, attempt), (spec, record, job, intent) in sorted(history.items()):
            prior = latest.get(key)
            if prior:
                _, old, status, _ = prior
                check.require(status.failure in RETRYABLE
                              and record.previous == (*old.previous, old.submission_id), "invalid retry history")
            else:
                check.require(attempt == 1, "incomplete retry history")
            if job.active and key in active:
                job = polled.get(record.submission_id, _UNKNOWN)
                self.ledger.record(record, job, intent["claims"], campaign_id=intent.get("campaign_id"))
            latest[key] = (spec, record, job, intent)
            self.yields[key] += job.failure == FailureClass.HOST_YIELD
        self.terminal = terminal
        return latest

    def _verify_bound_result(self, name, node, dispatch, record, digest, terminal, checked):
        def verify():
            with self.telemetry.verifying(name, record):
                return dispatch.verify(node, record, self.graph.accept, install=digest is None)

        if node.verify_inputs is None:
            return verify()
        # A new traversal must recover the same request, attempt and completion.
        completion = dispatch.root / str(record.attempt) / "completion.json"
        identity = (dispatch.digest, codec.sha256(terminal),
                    dispatch.final_cgroup_peak, bytes_sha256hex(read_document(completion, 4096)[0]))
        if name not in checked:
            raise _ColdVerification(name, (identity, digest), verify)
        (before, prior_pin), expected = checked[name]
        # A peer can publish the identical terminal pin while we verify. _outcome checks its full contents.
        check.require(before == identity and prior_pin in (None, digest), f"changed attempt during verification of {name}")
        if isinstance(expected, Exception):
            raise expected

        def recheck(stage, inputs, output):
            node.verify_inputs(inputs)
            return {k: v for k, v in expected.items() if k != "tree"}

        # The store checks the completion, limits, tree and every output SHA again.
        outputs = dispatch.verify(node, record, recheck, install=digest is None)
        check.require(outputs == expected, f"changed result during verification of {name}")
        return outputs

    def _outcome(self, name, bound, item, result, checked):
        spec, record, job, intent = item
        pin = self._pin(record)
        result.records[name] = record
        try:
            node = self.graph.nodes[name]
            chosen = result.hosts[name] = _chosen_hosts(spec, record.lease, intent)
            # A pinned attempt ran with the saved limits. New limits apply to new work.
            if (record.node_key, record.attempt) in self.terminal:
                node = replace(node, resource_req=spec.resource_req)
            check.require(not node.resource_req.eligible_hosts or chosen and set(chosen) <= set(node.resource_req.eligible_hosts),
                          "saved host outside eligible_hosts")
            dispatch = bound.on_hosts(node, record.attempt, chosen)
            expected = dispatch.attempt(record.attempt)
            # A terminal pin authenticates the original intent, including its exact launcher.
            sealed = pin.exists() and bound.request is not None
            check.require((spec.argv == expected.argv or sealed and spec.argv[-3:] == expected.argv[-3:])
                          and spec.operation == expected.operation
                          and spec.after_keys == expected.after_keys, "saved request differs")
            if not pin.exists() and record.submission_id and hasattr(self.backend, "validate_record"):
                adopted = self.backend.reconcile(record.node_key)
                if job.state == JobState.UNKNOWN and (not adopted or not adopted.submission_id):
                    return job
                check.require(adopted and adopted.submission_id == record.submission_id, "changed submission ID")
                self.backend.validate_record(spec, record, intent["after"])
            if job.active or job == _ABANDONED:
                return job
            raw = read_document(pin, 16 << 20)[0] if pin.exists() else None
            digest = bytes_sha256hex(raw) if raw is not None else None
            terminal = _terminal(record, job, intent)
            outputs, evidence = {}, {}
            if job.state == JobState.SUCCEEDED:
                if spec.resource_req.host_limit_bytes is not None:
                    peak = (decode_document(raw)["final_cgroup_peak"] if raw is not None
                            else self.backend.final_cgroup_peak(record, *chosen))
                    dispatch = replace(dispatch, final_cgroup_peak=peak)
                    evidence["final_cgroup_peak"] = peak
                outputs = self.verified.get(digest)
                if outputs is None:
                    outputs = self._verify_bound_result(name, node, dispatch, record, digest, terminal, checked)
            data = terminal | dict(request=bound.digest, inputs=bound.inputs, outputs=outputs, **evidence)
            if raw is not None:
                saved = decode_document(raw)
                if job.failure == FailureClass.HOST_YIELD and "yield_until_utc" in saved:
                    data["yield_until_utc"] = saved["yield_until_utc"]
                check.require(codec.encoded(saved) == codec.encoded(data), f"conflicting pin for {name}")
            else:
                if job.failure == FailureClass.HOST_YIELD:
                    data["yield_until_utc"] = time.time() + HOST_YIELD_PAUSE_S
                digest = _publish_attempt(pin, data)
                self.terminal[record.node_key, record.attempt] = digest
                if job.failure == FailureClass.HOST_YIELD:
                    self._pause(chosen, data["yield_until_utc"])
            if job.state == JobState.SUCCEEDED:
                self.verified[digest] = outputs
                result.accepted[name] = bound.accepted(outputs)
                result.pins[name] = dict(path=str(pin), sha256=digest)
            return job
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            return _failed(exc)

    def _owned_attempts(self):
        self.pins.mkdir(parents=True, exist_ok=True)
        path = self.pins / "controller.json"
        owner = dict(host=socket.gethostname(), ledger=str(self.ledger.path))
        if not path.exists():
            _publish_attempt(path, owner)
        raw, generation = read_document(path, 16 << 20)
        check.require(decode_document(raw) == owner, f"different controller owns {path}")
        if generation != self.owner:
            self.owner = generation
            self.terminal.clear()
            self.verified.clear()
        self.intents.mkdir(exist_ok=True)
        return self._recover()

    def _release(self, saved):
        self.backend.reclaim_expired_leases(
            protected=frozenset(key for key, (_, r, job, _) in saved.items() if r.lease and job.active),
            terminal=frozenset((key, r.attempt) for key, (_, r, job, _) in saved.items() if r.lease and not job.active))

    def abandon(self, name, attempt, root):
        """The operator confirms that this exact unknown attempt has stopped."""
        require_share(self.pins)
        with self.ledger.controller() as waited:
            saved = self._owned_attempts()
            key = check.sha256(attempt["key"], where="node key")
            spec, record, job, intent = saved[key]
            path, _, raw = _request_file(spec)
            check.require(path.parent == root / key and decode_document(raw)["name"] == name and record.attempt == attempt["attempt"]
                          and attempt["state"] == JobState.UNKNOWN and job.state == JobState.UNKNOWN
                          and record.submission_id == attempt["id"], "not the saved UNKNOWN attempt")
            _publish_attempt(self._pin(record), _terminal(record, _ABANDONED, intent))
            self.ledger.record(record, _ABANDONED, {})
            saved[key] = spec, record, _ABANDONED, intent
            self._release(saved)
            self.telemetry.ended(name, record, _ABANDONED, _chosen_hosts(spec, record.lease, intent), self._evidence)
        self.telemetry.reconciled(waited, 0.0)
        return _ABANDONED

    def _evidence(self, record):
        """The native times and the worker phases of an ended attempt. A backend without them gives none."""
        read = getattr(self.backend, "attempt_evidence", None)
        return read(record) if read and record.submission_id else {}

    def reconcile(self):
        require_share(self.pins)
        start, waited, result = time.monotonic(), 0.0, None
        try:
            checked = {}
            while True:
                try:
                    with self.ledger.controller() as delay:
                        waited += delay
                        result = self._reconcile(checked)
                    return result
                except _ColdVerification as pending:
                    try:
                        outputs = pending.verify()
                    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                        outputs = exc
                    checked[pending.name] = pending.identity, outputs
        finally:  # Without the lock: another controller of this ledger must not wait for our telemetry file.
            self.telemetry.reconciled(waited, time.monotonic() - start - waited, result.accepted if result else {})

    def _reconcile(self, checked):
        saved = self._owned_attempts()
        result = CampaignStatus()
        for name, node in self.graph.walk(result.accepted, self.telemetry.expanded):
            missing = next((p for p in node.after if p not in result.accepted), None)
            if missing:
                result.waiting[name] = f"waiting for {missing}"
                continue
            bound = self.graph.bind(name, result.bound, result.accepted)
            result.bound[name] = bound
            item = saved.get(bound.spec.node_key)
            if item:
                job = result.jobs[name] = self._outcome(name, bound, item, result, checked)
                if not job.active:
                    self.telemetry.ended(name, item[1], job, result.hosts.get(name, ()), self._evidence)
                if self.gate and name in result.accepted:
                    result.coverage = self.gate(name, result.accepted)
                    if result.coverage:
                        break
            else:
                result.waiting[name] = "not submitted"
        self._release(saved)
        if hasattr(self.backend, "federated_events"):
            events = self.backend.federated_events(after=self.federated_cursor)
            if events:
                self.telemetry.record_federated_events(events, {b.spec.node_key: n for n, b in result.bound.items()})
                self.federated_cursor = events[-1]["event_id"]
        if result.halted or result.coverage:
            return result
        capacities = getattr(self.backend, "host_capacity", dict)()
        owners = getattr(self.backend, "lease_owners", dict)()
        result.watched = tuple(r.submission_id for _, r, job, _ in saved.values()
                               if job.state in (JobState.PENDING, JobState.RUNNING))
        own_keys = {record.node_key for record in result.records.values()}
        external_active = any(job.state in (JobState.PENDING, JobState.RUNNING)
                              for key, (_, _, job, _) in saved.items() if key not in own_keys)
        unknown_owners = {key for key, (_, _, job, _) in saved.items() if job.state == JobState.UNKNOWN}
        leased = {host for host, owner in owners.items() if owner not in unknown_owners}
        fleet = _Fleet(capacities, owners, saved)
        limit = self.max_concurrent or (None if capacities else 8)
        slots = limit - fleet.active.total() if limit else len(result.bound)
        waves = defaultdict(set)
        for name, job in result.jobs.items():
            group = self.graph.nodes[name].cache_group
            if group and job.state in (JobState.PENDING, JobState.RUNNING):
                waves[group].update(result.hosts[name])
        for name, eligible in self._ready(result, capacities, waves):
            external_wait = external_active or not leased.isdisjoint(eligible if capacities else owners)
            bound = result.bound[name]
            key, req = bound.spec.node_key, bound.spec.resource_req
            self.telemetry.ready(name, bound, self.graph.parents[name], req, eligible, result.accepted)
            if slots <= 0:
                result.waiting[name] = "concurrency limit"
                result.waiting_for_lease |= external_wait
                continue
            if req.placement in self.caps and fleet.active[req.placement] >= self.caps[req.placement]:
                result.waiting[name] = f"concurrency limit on {req.placement}"
                result.waiting_for_lease |= external_wait
                continue
            claims = self._claims(req, result, name)
            if claims is None:
                continue
            prior = result.records.get(name)
            try:
                assignment = fleet.assign(bound.spec, eligible, self.backend, prior)
            except AdmissionHold as held:
                result.waiting[name], result.waiting_for_lease = str(held), True
                result.retry_after_s = min(5, result.retry_after_s or 5)
                continue
            except BlockingIOError:
                result.waiting[name] = "exclusive resource busy"
                result.waiting_for_lease = True
                continue
            if assignment is None:
                result.waiting[name] = "exclusive resource busy" if req.exclusive else "host capacity busy"
                result.waiting_for_lease |= external_wait
                continue
            chosen, lease, submit = assignment
            if capacities:
                fleet.charge(req, chosen, key)
            self._submit(result, name, prior, claims, lease, chosen, fleet, submit, waves)
            fleet.active[req.placement] += 1
            slots -= 1
        return result

    def _claims(self, req, result, name):
        claims, capacity = storage_claims(req, self.usage, self.ceiling)
        for fs, size in claims.items():
            reserved = (self.ledger.reserved(fs) if self.campaign_id is None else
                        self.ledger.reserved(fs, claiming_campaign=self.campaign_id))
            free = capacity[fs] - reserved
            if size > free:
                result.waiting[name] = f"byte ceiling on {fs}: need {size}, available {free}"
                return None
        return claims

    def _ready(self, result, capacities, waves=None):
        durations = {name: node.resource_req.estimated_duration_s or node.resource_req.walltime_s
                     for name, node in self.graph.nodes.items()}
        weights = _critical_path_weights(self.graph, durations)
        ready, now = [], time.monotonic()
        counts, leaders = Counter(), {}
        producers, busy_local = set(), set()
        for name, node in self.graph.nodes.items():
            if home := node.colocate:
                producers.add(home)
                if name not in result.accepted and (home in result.accepted or home in result.jobs and result.jobs[home].active):
                    busy_local.update(result.hosts[home])
        for index, (name, bound) in enumerate(result.bound.items()):
            prior = result.records.get(name)
            if prior and (result.jobs[name].failure not in RETRYABLE
                          or prior.attempt - self.yields[prior.node_key] > self.max_retries):
                continue
            node = self.graph.nodes[name]
            if node.any_after and result.accepted.keys().isdisjoint(node.any_after):
                result.waiting[name] = "waiting for one of " + ", ".join(node.any_after)
                continue
            req, home = bound.spec.resource_req, node.colocate
            check.require(capacities or not (req.eligible_hosts or home), "eligible_hosts requires host capacity")
            hosts = eligible_hosts_for(req, capacities) if capacities else ()
            if home:
                hosts = tuple(h for h in hosts if h in result.hosts[home])
                check.require(hosts, f"{name}: the host of {home} is not eligible")
            if held := [h for h in hosts if self.paused.get(h, now) > now]:
                hosts = tuple(h for h in hosts if h not in held)
                rest = min(self.paused[h] for h in held) - now
                result.retry_after_s = min(rest, result.retry_after_s or rest)
                if not hosts:
                    result.waiting[name] = f"{', '.join(held)} yielded to other work"
                    continue
            group = node.cache_group
            order = -weights[name], -durations[name], len(hosts), index
            if group:
                counts[group] += 1
                leaders[group] = min(order, leaders.get(group, order))
            ready.append((home is None, order, group, name, hosts))

        def priority(row):
            # Drain local state first. Group peers even when two equally large waves start in this tick.
            fresh, order, group, _, hosts = row
            peers = (waves or {}).get(group, ())
            active = len(peers) if len(hosts) > 1 else len(set(peers).difference(hosts))
            return fresh, -active, -counts.get(group, 1), leaders.get(group, order), order

        for fresh, _, _, name, hosts in sorted(ready, key=priority):
            if fresh and name in producers and capacities:
                hosts = tuple(h for h in hosts if h not in busy_local)
                if len(hosts) < self.graph.nodes[name].resource_req.nodes:
                    result.waiting[name] = "host has undrained local state"
                    continue
            yield name, hosts
            if name in producers and name in result.jobs and result.jobs[name].active:
                busy_local.update(result.hosts[name])

    def _submit(self, result, name, prior, claims, lease, chosen, fleet, submit, waves):
        bound = result.bound[name]
        key, req = bound.spec.node_key, bound.spec.resource_req
        history = (*prior.previous, prior.submission_id) if prior else ()
        intent = SubmissionRecord(key, None, history, lease)
        node = self.graph.nodes[name]
        if req.io_preload and chosen and (tier := fleet.shared_tier[chosen[0]]):
            req = replace(req, preload_tier=tier.name)
        dispatch = bound.on_hosts(node, intent.attempt, chosen)
        spec = dispatch.attempt(intent.attempt)
        if fleet.capacities:
            spec = replace(spec, resource_req=replace(req.on(chosen[0]), placement="host:" + ",".join(chosen)))
        after = tuple(result.records[p].submission_id for p in self.graph.parents[name])
        _publish_attempt(self.intents / self._pin(intent).name, dict(
            spec=spec.to_dict(), previous=history, lease=asdict(lease) if lease else None,
            claims=claims, after=after, chosen_hosts=list(chosen), placement=req.placement,
            **({"campaign_id": self.campaign_id} if self.campaign_id is not None else {})))
        dispatch.publish_request()
        self.ledger.record(intent, _UNKNOWN, claims, campaign_id=self.campaign_id)
        try:
            record = submit(spec, after=after)
        except (TimeoutError, ConnectionError):
            record = intent
        check.require((record.node_key, record.previous) == (key, history), "wrong submission")
        if record.lease:
            check.require(lease and record.lease.leased_hosts == chosen, "conflicting submitted lease")
        record = replace(record, lease=lease)
        job = JobStatus(JobState.PENDING) if record.submission_id else _UNKNOWN
        self._ack(record)
        self.ledger.record(record, job, claims, campaign_id=self.campaign_id)
        result.records[name], result.jobs[name], result.hosts[name] = record, job, chosen
        group = node.cache_group
        hit = bool(waves[group].difference(chosen)) if group else None
        self.telemetry.dispatched(name, record, chosen, req, cache_group=group, wave_hit=hit)
        if group and record.submission_id:
            waves[group].update(chosen)
        if record.submission_id:
            result.watched += (record.submission_id,)
        result.waiting.pop(name, None)
