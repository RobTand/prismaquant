"""One pull queue behind JobBackend. The reconciler owns DAG admission and retries."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from functools import wraps
import logging
import math
from pathlib import Path
import secrets
import sqlite3
from statistics import median
import sys
import tempfile
from threading import Lock, RLock
import time

from . import artifact_store, dag_federated_protocol as wire
from .dag_federated_contracts import (
    CampaignStatus, CandidateCellRecord, VolunteerCellState, VolunteerEventKind as Event, VolunteerRoute,
    commit_logical_cell_winner, fed_parse_urtq_name, handle_volunteer_event, release_logical_cell_winner_on_failure,
)
from .dag_federated_enrollment import CapabilityUpdateRequest, EnrollmentRequest
from .dag_federated_protocol import (
    HMAC, CanaryChallenge, CapabilityTier as Tier, LeaseGrant, WorkerProfile, WorkUnitSpec, check, codec, loads,
    WorkerRefused, check_ed25519_public_key, federated_number, worker_name,
)
from .dag_federated_r2_meter import R2MeterError, R2MeteredTokenMint
from .dag_federated_verify import AsymmetricVerifier, CanaryQualifier, VerificationVerdict, minimum_completion_bytes
from .dag_protocol import (
    ExclusiveLease, FailureClass, HostCapacity, JobBackend, JobState, JobStatus, LeasePool,
    ResourceReq, SubmissionId, SubmissionRecord, eligible_hosts_for,
)

from .artifact_store import artifact_tree_fingerprint, artifact_tree_sha256, publish_atomic
from .dag_graph import Node
from .digests import bytes_sha256hex
from .mount_facts import descriptor_mount_id, find_mount
from .staged_manifest import read_document
from .wire_producer_contract import validate_volunteer_encoder_isa

SCHEMA = "prismaquant.federated_batch.v1"
V2_SCHEMA = "prismaquant.federated_collection.v2"
CAMPAIGNS = Path("/storage_pool/pq-campaigns")
QUEUES = {wire.TrustClass.PUBLIC_VOLUNTEER: "pq-public", wire.TrustClass.TRUSTED_REMOTE_FLEET: "pq-remote"}
FALLBACK = VolunteerRoute.ROUTE_TRUSTED_FLUX_FALLBACK
POOL = "fed-pool"
POOLS = ("federated", "federated-routed", "federated-full")
LIFECYCLE = {"completed": "federated_unit_completed", "yield_count": "federated_yield",
             "lease_expired": "federated_lease_expired"}


def batch_resource_req(units, *, placement=None, walltime_s=600, ttl_s=600, exclusive=None,
                       eligible_hosts=(), estimated_duration_s=None, filesystem=None):
    units = tuple(units)
    if units and isinstance(units[0], wire.WorkManifestV2):
        return ResourceReq(placement=placement or "host:pq-public", walltime_s=walltime_s, ttl_s=ttl_s,
                           output_bytes=sum(m.output_bytes for m in units), filesystem=str(filesystem or CAMPAIGNS),
                           estimated_duration_s=estimated_duration_s)
    full = any(u.required_tier == Tier.TIER_A_FULL for u in units)
    # The controller rejects an architecture match on a host-only CPU. Use the explicit pool.
    if placement in (None, "federated"):
        placement = "federated-full" if full else "federated-routed"
    return ResourceReq(memory_gib=max(1, math.ceil(max(u.vram_estimate_gib for u in units))),
                       output_bytes=sum(map(minimum_completion_bytes, units)), filesystem=str(filesystem or tempfile.gettempdir()),
                       placement=placement, walltime_s=walltime_s, ttl_s=ttl_s, exclusive=exclusive,
                       eligible_hosts=eligible_hosts, estimated_duration_s=estimated_duration_s)


def batch_node(units, *, receipt=None, after=(), transferable=True, **resources):
    units = tuple(units)
    return Node(batch_argv(units, transferable=transferable, receipt_path=receipt), after,
                batch_resource_req(units, **resources), receipt=str(receipt) if receipt else None)


def _bounded(argv):
    check.require(len(codec.encoded(argv)) <= 256 << 10, "pull batch exceeds bound")
    return argv


def batch_argv(units, *, transferable=True, receipt_path=None):
    """Bind immutable templates into the node digest. The graph supplies the key and attempt."""
    units = tuple(units)
    check.require(units and len({u.unit_id for u in units}) == len(units) and type(transferable) is bool,
                  "invalid batch")
    rows = []
    for unit in units:
        doc = asdict(unit)
        del doc["node_key"], doc["attempt"]
        rows.append(doc)
    doc = dict(units=rows, transferable=transferable)
    if receipt_path is not None:
        doc["receipt_path"] = check.absolute_posix_path(str(receipt_path), where="receipt")
    return _bounded((SCHEMA, codec.encoded(doc).decode()))


def _batch_request(spec):
    argv = _bounded(spec.argv)
    check.require(len(argv) in (2, 5) and argv[0] in (SCHEMA, V2_SCHEMA), "expected pull batch")
    if len(argv) == 2:
        return None, None
    path, digest, attempt = argv[2:]
    check.absolute_posix_path(path, where="request")
    check.require(attempt == str(spec.attempt) and bytes_sha256hex(read_document(path, 16 << 20)[0]) == digest,
                  "wrong attempt or request digest")
    return path, digest


def transaction(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        with self.lock:
            if self.db.in_transaction:
                return fn(self, *args, **kwargs)
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                result = fn(self, *args, **kwargs)
            if self.dirty:
                self._flush()
            return result
    return call


def restart_transaction(fn):
    """Retry delivery before the outer transaction. Never send uncommitted records."""
    run = transaction(fn)

    @wraps(fn)
    def call(self, *args, **kwargs):
        controller = getattr(self, "v2", self)
        if controller and controller.pending_restart and controller.send:
            with self.lock:
                nested = self.db.in_transaction
            if not nested:
                controller.reconcile_outbound()
        return run(self, *args, **kwargs)
    return call


def _receipt_credentials(row):
    if row["receipt_pubkey"] is not None:
        return row["receipt_pubkey"], "ed25519"
    return row["secret"], row["algorithm"]


def pull_python(paths, host):
    from .campaign_container_spec import worker_python

    if isinstance(paths, dict):
        paths = {"default": sys.executable, **paths}
        paths.setdefault("federated", paths.get("federated-pull", paths["default"]))
    return worker_python(paths, host, "federated")


def local_state_dir(state_dir):
    root = Path(state_dir).resolve()
    mount = find_mount(root, read_mount_id=descriptor_mount_id)
    check.require(not root.is_relative_to("/mnt/shared") and mount is not None and
                  mount.filesystem in {"ext4", "xfs", "btrfs", "zfs", "overlay", "tmpfs"},
                  "pull state requires a known local filesystem, never NFS")
    check.require(not root.exists() or root.is_dir(), "pull state must be a directory")
    return root


def _worker_events(winners):
    """Anchor each unit's measured durations to the controller's commit time."""
    workers = defaultdict(list)
    for row in winners:
        host = row["host"]
        workers[host].append(row)
        read = dict(tier="ram" if row["cache_hit"] else "http", cache_hit=row["cache_hit"], locality=row["locality"])
        write = dict(tier="http", bytes=row["output_bytes"])
        at = row["utc"] - row["upload_s"] - row["compute_s"] - row["fetch_s"]
        for phase, seconds, facts in (("io_read", row["fetch_s"], read), ("compute", row["compute_s"], {}),
                                      ("io_write", row["upload_s"], write)):
            facts.update(host=host, clock=host, unit_id=row["unit_id"])
            yield dict(facts, event=phase + "_start", utc=at)
            at += seconds
            yield dict(facts, event=phase + "_end", utc=at, seconds=seconds)
    for host, rows in workers.items():
        seconds = sum(r["compute_s"] for r in rows)
        energy = sum(r["energy_joules"] for r in rows)
        mean = energy / seconds if seconds else 0.0
        envelope = rows[-1]["power_envelope_w"]
        yield dict(event="hardware", host=host, clock=host, utc=rows[-1]["utc"], seconds=seconds, joules=energy,
                   mean_power_w=mean, peak_power_w=max(r["mean_power_w"] for r in rows), power_envelope_w=envelope,
                   power_envelope_fraction=mean / envelope, units=len(rows), units_per_joule=len(rows) / energy if energy else None)


def collection_node(manifest, *, after, queue=wire.TrustClass.PUBLIC_VOLUNTEER, filesystem=CAMPAIGNS):
    """The parent request carries the manifest pin. Keep weight ranges out of argv."""
    return Node((V2_SCHEMA, manifest.sha256), tuple(after),
                batch_resource_req([manifest], placement="host:" + QUEUES[queue], filesystem=filesystem))


_POLICY_TABLE = """CREATE TABLE IF NOT EXISTS v2_software_policy(
    queue TEXT PRIMARY KEY, epoch INTEGER NOT NULL, doc TEXT NOT NULL)"""


def _relay_signer(queue, public):
    return f"{queue}:{public.hex()}" if queue == wire.TrustClass.TRUSTED_REMOTE_FLEET else public.hex()


def _software_policy(db, queue, public):
    row = db.execute("SELECT epoch,doc FROM v2_software_policy WHERE queue=?", (queue,)).fetchone()
    if row:
        policy = wire.SoftwarePolicy.parse(loads(row[1]))
        check.require(public and policy.policy_epoch == row[0] and policy.authentic(public), "invalid stored software policy")
        return policy


def _enqueue(db, queue, kind, message):
    return db.execute("INSERT INTO v2_outbound(queue,kind,message) VALUES(?,?,?)",
                      (queue, kind, codec.text(message))).lastrowid


def _store_lease(db, lease):
    db.execute("INSERT INTO v2_leases VALUES(?,?,?,?)",
               (lease.attempt_id, lease.transition_seq, lease.sha256, lease.canonical_bytes().decode()))


def _lease_head(db, attempt):
    row = db.execute("SELECT record FROM v2_leases WHERE attempt=? ORDER BY seq DESC LIMIT 1", (attempt,)).fetchone()
    check.require(row, "unknown attempt")
    return wire.LeaseTransitionRecord.parse(loads(row[0]))


def _next_lease(head, action, now, ttl, key):
    check.require(now >= head.issued_utc_s, "invalid lease predecessor")
    return replace(head, transition=action, transition_seq=head.transition_seq + 1,
                   prev_lease_sha256_or_none=head.sha256, issued_utc_s=now, expires_utc_s=now + ttl).signed(key)


def _offer_cancel(offer):
    return dict(kind="offer_cancel", offer_id=offer.offer_id, workunit_name=offer.boinc_wu_name)


def _revoke_cell(db, row, reason):
    db.execute("UPDATE v2_cells SET revoked_reason=?,attempt=NULL,route=? WHERE id=?",
               (reason, VolunteerRoute.REQUEUE, row["id"]))


def _clear_attempt(db, row):
    db.execute("UPDATE v2_cells SET attempt=NULL WHERE id=?", (row["id"],))


def invalidate_runtime_db(db, *, clock, queue, signing_key, ttl_s, min_client_version, reason,
                          allowed_worker_image_digests=None, revoked_worker_image_digests=(),
                          min_manifest_issued_utc_s=0, relay_origin=None, reoffer=None):
    """Commit the policy and all affected lease heads before any relay I/O."""
    check.require(queue in QUEUES, "unknown software policy queue")
    check.require(not db.in_transaction, "cannot invalidate within an open transaction")
    check.integer(ttl_s, where="lease TTL", minimum=1)
    public = wire.ed25519_public_key(signing_key)
    revoked_attempts, cancelled_offers, seqs = [], [], []

    def emit(kind, message):
        seqs.append(_enqueue(db, queue, kind, message))

    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(_POLICY_TABLE)
        owner = db.execute("SELECT relay,signer FROM v2_relay_owner").fetchone()
        if owner:
            check.require(owner[1] == _relay_signer(queue, public) and relay_origin in (None, owner[0]),
                          "controller state belongs to another relay or signer")
        previous = _software_policy(db, queue, public)
        epoch = previous.policy_epoch + 1 if previous else 1
        now = int(clock())
        targets = {} if allowed_worker_image_digests is None else allowed_worker_image_digests
        allowed = {target: tuple(sorted(set(values)))
                   for target, values in check.mapping(targets, where="allowed worker images").items()}
        revoked = tuple(sorted(set(revoked_worker_image_digests)))
        policy = wire.SoftwarePolicy(epoch, now, min_client_version, allowed, revoked,
                                     min_manifest_issued_utc_s, reason).signed(signing_key)
        db.execute("INSERT OR REPLACE INTO v2_software_policy VALUES(?,?,?)",
                   (queue, epoch, policy.canonical_bytes().decode()))
        emit("software", asdict(policy))
        cells = db.cursor()
        cells.row_factory = sqlite3.Row
        for row in cells.execute("""SELECT * FROM v2_cells WHERE queue=? AND winner IS NULL
                                    AND collected IS NULL ORDER BY id""", (queue,)):
            manifest = wire.WorkManifestV2.parse(loads(row["manifest"]))
            offer = wire.BoincWorkOfferRef.parse(loads(row["offer"]))
            check.require(manifest.authentic(public) and manifest.sha256 == row["id"], "wrong manifest signing key")
            wire._require_offer(offer, offer.offer_id, manifest, public)
            invalid = not policy.allows_manifest(manifest, offer_issued_utc_s=offer.offer_issued_utc_s)
            if row["attempt"]:
                head = _lease_head(db, row["attempt"])
                check.require(head.trust_class == queue and head.manifest_sha256 == row["id"]
                              and head.attempt_id == row["attempt"] and head.authentic(public), "invalid lease head")
                lease_invalid = invalid or head.issued_utc_s < min_manifest_issued_utc_s
                if lease_invalid and head.transition in FederatedControllerV2.live:
                    cancel = _next_lease(head, wire.LeaseTransition.REVOKE, now, ttl_s, signing_key)
                    _store_lease(db, cancel)
                    emit("cancel", asdict(cancel))
                    revoked_attempts.append(head.attempt_id)
                    _clear_attempt(db, row)
                    if not invalid and reoffer:
                        reoffer(row)
            if invalid and row["revoked_reason"] is None:
                _revoke_cell(db, row, f"software policy epoch {epoch}: {reason}")
                if queue == wire.TrustClass.PUBLIC_VOLUNTEER:
                    emit("offer_cancel", _offer_cancel(offer))
                cancelled_offers.append(offer.offer_id)
    return dict(policy=policy, policy_epoch=epoch, policy_sha256=policy.sha256, revoked_attempts=revoked_attempts,
                cancelled_offers=cancelled_offers, outbound_seqs=seqs)


class FederatedControllerV2:
    """Lease authority for jobs admitted by the fleet DAG. Share its pull backend transaction."""

    dirty = False
    live = (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW)

    def __init__(self, backend, *, keys, workers, project_url, object_root=CAMPAIGNS, send=None, verify_queue=None,
                 start_age_s=wire.START_MAX_AGE_S, offer_s=900, max_generations=3, verify_depth=64, verify_age_s=600,
                 campaign_registry=None, allow_public_enrollment: bool = False, mint_upload_tokens: bool = False,
                 staging_store=None):
        self.db, self.lock, self.sql, self.one = backend.db, backend.lock, backend.sql, backend._one
        self.state_dir = backend.root
        self.clock, self.max_failures, self.ttl = backend.clock, backend.max_failures, math.ceil(backend.lease_s)
        self.root = Path(object_root)
        check.require(self.root.is_dir() and self.root.resolve() == self.root
                      and self.root.parts[-2:] == CAMPAIGNS.parts[-2:], "invalid campaign object root")
        self.keys = {wire.TrustClass(k): v for k, v in keys.items()}
        check.require(type(allow_public_enrollment) is bool and type(mint_upload_tokens) is bool,
                      "invalid enrollment or token policy")
        check.require(not (allow_public_enrollment or mint_upload_tokens) or staging_store is not None,
                      "public enrollment and token minting require a staging store")
        self.allow_public_enrollment = allow_public_enrollment
        self.mint_upload_tokens = mint_upload_tokens
        self.mints = {q: R2MeteredTokenMint(key) for q, key in self.keys.items()} if mint_upload_tokens else {}
        check.require(wire.TrustClass.PUBLIC_VOLUNTEER not in self.keys or campaign_registry is not None,
                      "public queue needs a registry")
        self.public = {q: wire.ed25519_public_key(key) for q, key in self.keys.items()}
        self.staging_store = staging_store
        if staging_store is not None:
            staging_queue = (wire.TrustClass.PUBLIC_VOLUNTEER
                             if allow_public_enrollment or wire.TrustClass.PUBLIC_VOLUNTEER in self.public
                             else wire.TrustClass.TRUSTED_REMOTE_FLEET)
            check.require((allow_public_enrollment or mint_upload_tokens)
                          and staging_queue in self.public and staging_store.public_key == self.public[staging_queue],
                          "wrong staging key or disabled staging policy")
        check.require(self.keys and self.keys.keys() <= QUEUES.keys()
                      and len(set(self.public.values())) == len(self.keys), "distinct queue keys required")
        self.workers = {}
        for worker, public in workers:
            check.require(worker.trust_class in self.keys and worker.worker_key_id == wire.worker_key_id_from_public_key(public)
                          and worker.worker_key_id not in self.workers and public not in self.public.values(),
                          "invalid queue worker key")
            self.workers[worker.worker_key_id] = worker, public
        self.project_url, self.send, self.delivery = project_url, send, Lock()
        self.relay_campaign = self.relay_origin = self.relay_queue = None
        self.verify_queue = verify_queue
        self.registry = campaign_registry
        self.start_age = check.integer(start_age_s, where="start age", minimum=1)
        self.offer_s = check.integer(offer_s, where="offer duration", minimum=1)
        self.generations = check.integer(max_generations, where="offer generations", minimum=1)
        self.depth = check.integer(verify_depth, where="verify depth", minimum=1)
        self.age = check.integer(verify_age_s, where="verify age", minimum=1)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS v2_cells(
                id TEXT PRIMARY KEY, campaign TEXT, cell TEXT, queue TEXT, manifest TEXT, offer TEXT,
                attempt TEXT, collected INTEGER, winner TEXT, failures INTEGER DEFAULT 0, route TEXT,
                UNIQUE(campaign,cell));
            CREATE INDEX IF NOT EXISTS v2_verify ON v2_cells(queue,collected) WHERE winner IS NULL;
            CREATE TABLE IF NOT EXISTS v2_revoked(worker TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS v2_enrolled_workers(
                worker TEXT PRIMARY KEY, public TEXT NOT NULL, mode TEXT NOT NULL,
                account_digest TEXT, enrolled INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS worker_capabilities(
                worker_key_id TEXT, capability_sha256 TEXT, observed_utc_s INTEGER, doc TEXT,
                PRIMARY KEY(worker_key_id,capability_sha256));
            CREATE TABLE IF NOT EXISTS v2_consents(
                worker TEXT NOT NULL, campaign TEXT NOT NULL, accepted INTEGER NOT NULL, doc TEXT NOT NULL,
                PRIMARY KEY(worker,campaign));
            CREATE TABLE IF NOT EXISTS v2_revoked_accounts(digest TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS v2_nonces(worker TEXT, nonce TEXT, PRIMARY KEY(worker,nonce));
            CREATE TABLE IF NOT EXISTS v2_start_rejections(
                worker TEXT, offer TEXT, manifest TEXT, PRIMARY KEY(worker,offer,manifest));
            CREATE TABLE IF NOT EXISTS v2_leases(
                attempt TEXT, seq INTEGER, digest TEXT UNIQUE, record TEXT, PRIMARY KEY(attempt,seq));
            CREATE TABLE IF NOT EXISTS v2_uploads(
                token TEXT, rate TEXT, record_sha256 TEXT, path TEXT, PRIMARY KEY(token,rate));
            CREATE TABLE IF NOT EXISTS v2_staging_acks(queue TEXT, object_key TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS v2_relay_owner(
                id INTEGER PRIMARY KEY CHECK(id=1), campaign TEXT, relay TEXT, staging TEXT, signer TEXT, project TEXT);
            CREATE TABLE IF NOT EXISTS v2_outbound(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, queue TEXT, kind TEXT, message TEXT);
            CREATE INDEX IF NOT EXISTS v2_delivery ON v2_outbound(queue,seq);
            CREATE INDEX IF NOT EXISTS v2_control ON v2_outbound(queue,seq) WHERE kind<>'offer';
            CREATE TABLE IF NOT EXISTS v2_jobs(sid TEXT PRIMARY KEY, id TEXT);
        """)
        with self.db:
            self.sql("BEGIN IMMEDIATE")
            self.sql(_POLICY_TABLE)
            columns = {r["name"] for r in self.sql("PRAGMA table_info(v2_cells)")}
            for column in {"revoked_reason", "sidecar_keys", "publication", "gpu_isa"} - columns:
                self.sql(f"ALTER TABLE v2_cells ADD COLUMN {column} TEXT")
            columns = {r["name"] for r in self.sql("PRAGMA table_info(v2_staging_acks)")}
            for column in {"next_retry_utc_s", "retry_count"} - columns:
                self.sql(f"ALTER TABLE v2_staging_acks ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
            self.sql("CREATE INDEX IF NOT EXISTS v2_ack_due ON v2_staging_acks(queue,next_retry_utc_s)")
        for worker, public in self.sql("""
                SELECT worker,public FROM v2_enrolled_workers
                WHERE worker NOT IN (SELECT worker FROM v2_revoked)
                AND NOT EXISTS (SELECT 1 FROM v2_revoked_accounts WHERE digest=account_digest)"""):
            raw = bytes.fromhex(public) if isinstance(public, str) else bytes(public)
            self.workers[worker] = self._volunteer(worker, raw)
        self.pending_restart = dict(self.sql("SELECT queue,max(seq) FROM v2_outbound GROUP BY queue"))
        if send:
            self.reconcile_outbound()

    @transaction
    def bind_relay(self, campaign, origin, queue=wire.TrustClass.PUBLIC_VOLUNTEER):
        """Bind this database to one queue and destination. Keep the original public signer ID."""
        check.require(queue in self.public, "unknown relay queue")
        check.require(self.staging_store is not None and getattr(self.staging_store, "origin", None),
                      "missing staging store")
        signer = _relay_signer(queue, self.public[queue])
        destination = (campaign, origin, self.staging_store.origin, signer, self.project_url)
        owner = self.one("SELECT campaign,relay,staging,signer,project FROM v2_relay_owner")
        if owner:
            check.require(tuple(owner) == destination, "controller state belongs to another relay or campaign")
        else:
            check.require(not self.one("SELECT 1 FROM v2_cells WHERE queue<>? OR campaign<>?", queue, campaign)
                          and not self.one("SELECT 1 FROM v2_outbound")
                          and not self.one("SELECT 1 FROM v2_staging_acks"),
                          "cannot assign unbound deliveries to a relay")
            self.sql("INSERT INTO v2_relay_owner VALUES(1,?,?,?,?,?)", destination)
        self.relay_campaign, self.relay_origin, self.relay_queue = campaign, origin, queue

    def _check_delivery(self, queue):
        if queue in QUEUES:
            if self.relay_campaign is None:
                check.require(not self.one("SELECT 1 FROM v2_relay_owner"), "controller requires its bound relay")
            else:
                check.require(queue == self.relay_queue, "wrong relay queue")

    def _emit(self, queue, kind, message):
        self._check_delivery(queue)
        _enqueue(self.db, queue, kind, message)

    def reconcile_outbound(self, send=None, *, batch_acks=True, max_offers=None):
        """Keep control messages in order. A relay pass can defer bulk uploads."""
        send = send or self.send
        with self.delivery:
            with self.lock:
                check.require(not self.db.in_transaction, "cannot send uncommitted records")
                queues = [q for q, in self.sql("SELECT DISTINCT queue FROM v2_outbound")]
            while queues:
                queue = queues.pop(0)
                with self.lock:
                    self._check_delivery(queue)
                    row = None
                    if max_offers is not None:
                        row = self.one("""SELECT * FROM v2_outbound WHERE queue=? AND kind<>'offer'
                                          ORDER BY seq LIMIT 1""", queue)
                    if not row and max_offers != 0:
                        row = self.one("SELECT * FROM v2_outbound WHERE queue=? ORDER BY seq LIMIT 1", queue)
                    if not row:
                        continue
                    seqs, message = [row["seq"]], loads(row["message"])
                    if batch_acks and row["kind"] == "ack":
                        for seq, data in self.sql("""SELECT seq,message FROM v2_outbound
                                WHERE queue=? AND kind='ack' AND seq>? ORDER BY seq LIMIT 63""", (queue, row["seq"])):
                            message["ack"].extend(loads(data)["ack"])
                            seqs.append(seq)
                refused = False
                try:
                    if not send or send(queue, row["seq"], row["kind"], message) is not True:
                        continue
                except wire.RelayPermanentError as exc:
                    if exc.status_code not in (400, 413):
                        raise
                    refused = True
                    logging.warning("Relay refused %s row %s: %s", row["kind"], row["seq"], exc)
                except R2MeterError as exc:
                    if row["kind"] != "grant" or exc.status_code != 410:
                        raise
                except OSError:
                    continue
                if row["kind"] == "offer" and max_offers is not None:
                    max_offers -= 1
                with self.lock, self.db:
                    if refused and row["kind"] == "offer":
                        self.sql("""UPDATE v2_cells SET revoked_reason='Relay refused offer'
                                    WHERE id=? AND offer=? AND attempt IS NULL AND winner IS NULL
                                    AND revoked_reason IS NULL AND route=?""", (message["offer"]["manifest_sha256"],
                                    codec.text(message["offer"]), VolunteerRoute.REQUEUE))
                    self.db.executemany("DELETE FROM v2_outbound WHERE seq=?", ((seq,) for seq in seqs))
                    if queue in self.pending_restart and not self.one(
                            "SELECT 1 FROM v2_outbound WHERE queue=? AND seq<=?", queue, self.pending_restart[queue]):
                        del self.pending_restart[queue]
                queues.append(queue)
            with self.lock:
                return not self.one("SELECT 1 FROM v2_outbound LIMIT 1")

    def _ready(self, queue, *, start=None):
        if queue in self.pending_restart and (start is None or self.one("""
                SELECT 1 FROM v2_outbound WHERE queue=? AND seq<=?
                AND (kind<>'offer' OR json_extract(message,'$.offer.offer_id')=?)""",
                queue, self.pending_restart[queue], start.offer_id)):
            raise BlockingIOError("reconcile pending outbound records first")

    def _ack(self, queue, message):
        self._emit(queue, "ack", dict(ack=[message.sha256]))

    @transaction
    def _ack_id(self, queue, digest, start=None):
        if start is not None:
            known = self.workers.get(start.worker_key_id)
            if (known and known[0].trust_class == queue and start.authentic(known[1])
                    and self.sql("INSERT OR IGNORE INTO v2_start_rejections VALUES(?,?,?)",
                                 (start.worker_key_id, start.offer_id, start.manifest_sha256)).rowcount):
                rejection = wire.StartRejection(start.offer_id, start.manifest_sha256, start.worker_key_id,
                                                "START_REFUSED", int(self.clock())).signed(self.keys[queue])
                self._emit(queue, "start_reject", asdict(rejection))
        self._emit(queue, "ack", dict(ack=[check.sha256(digest, where="ack")]))

    def current_software_policy(self, queue=wire.TrustClass.PUBLIC_VOLUNTEER) -> wire.SoftwarePolicy | None:
        with self.lock:
            return _software_policy(self.db, queue, self.public.get(queue))

    def invalidate_runtime(self, queue=wire.TrustClass.PUBLIC_VOLUNTEER, **options):
        with self.lock:
            check.require(queue in self.keys, "invalid policy queue")
            self._check_delivery(queue)
            result = invalidate_runtime_db(self.db, clock=self.clock, queue=queue, signing_key=self.keys[queue],
                                           ttl_s=self.ttl, relay_origin=self.relay_origin, reoffer=self._reoffer, **options)
            self.pending_restart[queue] = result.pop("outbound_seqs")[-1]
            return result

    def _authorize(self, queue, manifest, *, capability=None, offer=None, lease=None):
        check.require(queue in self.keys and manifest.authentic(self.public[queue]), "wrong manifest signing key")
        check.require(self.relay_campaign in (None, manifest.binding.campaign_id), "wrong relay campaign")
        check.require(self.relay_queue in (None, queue), "wrong relay queue")
        policy = self.current_software_policy(queue)
        if policy and (capability and policy.check_image(capability) or not policy.allows_manifest(
                manifest, offer_issued_utc_s=offer.offer_issued_utc_s if offer else None,
                lease_issued_utc_s=lease.issued_utc_s if lease else None)):
            if capability:
                raise WorkerRefused(f"software policy epoch {policy.policy_epoch} invalidated runtime or offer")
            raise PermissionError(f"software policy epoch {policy.policy_epoch} disallowed runtime")
        if queue == wire.TrustClass.PUBLIC_VOLUNTEER:
            self.registry.authorize_work(manifest)

    def _cell(self, digest):
        row = self.one("SELECT * FROM v2_cells WHERE id=?", digest)
        check.require(row and row["queue"] in self.keys, "unknown campaign cell or queue")
        return row

    @staticmethod
    def _check_sidecar_keys(manifest, sidecar_keys):
        sidecar_keys = dict(check.mapping(sidecar_keys, where="sidecar keys"))
        prefix = f"sidecar/{manifest.binding.campaign_id}/"
        check.require({"GRAM_H13", "GRAM_H2"} <= sidecar_keys.keys() <= {"GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2"}
                      and all(check.string(key, where="sidecar key").startswith(prefix)
                              and key.isascii() and len(key) <= 512
                              for key in sidecar_keys.values()), "invalid campaign sidecar")
        return sidecar_keys

    @transaction
    def offer(self, manifest, queue=wire.TrustClass.PUBLIC_VOLUNTEER, *, previous=None, sidecar_keys=None, publication=None):
        if previous is None:
            self._ready(queue)
        self._authorize(queue, manifest)
        if self.staging_store is not None and queue in QUEUES and previous is None:
            from .dag_federated_sidecars import public_metadata

            check.require(publication is not None, "missing prepared inputs")
            _, expected, _ = public_metadata(manifest, publication, self.staging_store.config.max_single_upload_bytes)
            check.require(sidecar_keys == expected, "wrong prepared sidecars")
        if sidecar_keys is not None:
            sidecar_keys = self._check_sidecar_keys(manifest, sidecar_keys)
        offer = self._issue(manifest, queue, previous)
        if sidecar_keys is not None:
            self.sql("UPDATE v2_cells SET sidecar_keys=?,publication=? WHERE id=?",
                     (codec.text(sidecar_keys), codec.text(publication) if publication else None, manifest.sha256))
        return offer

    def publication(self, manifest):
        with self.lock:
            row = self._cell(manifest.sha256)
            self._authorize(row["queue"], manifest)
            check.require(row["publication"] and row["sidecar_keys"], "missing prepared inputs")
            return loads(row["publication"]), loads(row["sidecar_keys"])

    def public_status(self, campaign_id, total_cells):
        """Only the public queue contributes. Count each active device owner once per ISA."""
        now = int(self.clock())
        args = (campaign_id, wire.TrustClass.PUBLIC_VOLUNTEER)
        with self.lock:
            completed, verified = self.one("""
                SELECT count(*) FILTER (WHERE collected IS NOT NULL OR winner IS NOT NULL), count(winner)
                FROM v2_cells WHERE campaign=? AND queue=?""", *args)
            hardware = dict(self.sql("""
                SELECT gpu_isa,count(DISTINCT json_extract(record,'$.worker_key_id'))
                FROM v2_cells c JOIN v2_leases l ON l.attempt=c.attempt
                WHERE campaign=? AND queue=? AND collected IS NULL AND winner IS NULL AND gpu_isa IS NOT NULL
                  AND l.seq=(SELECT max(seq) FROM v2_leases WHERE attempt=c.attempt)
                  AND json_extract(record,'$.expires_utc_s')>?
                GROUP BY gpu_isa""", (*args, now)))
        return wire.PublicCampaignStatusSnapshot(campaign_id, now, 60, completed, verified, 0, total_cells, 0, 0, hardware)

    def _issue(self, manifest, queue, previous):
        now, name = int(self.clock()), wire.mint_boinc_offer_id()
        offer = wire.BoincWorkOfferRef(self.project_url, "pq_" + name, "pq_" + name + "_0", name,
            manifest.binding.campaign_id, manifest.cell_id, manifest.sha256, now, now + self.offer_s,
            previous.offer_generation + 1 if previous else 1, previous.offer_id if previous else None).signed(self.keys[queue])
        if previous:
            changed = self.sql("""UPDATE v2_cells SET offer=? WHERE id=? AND offer=? AND attempt IS NULL
                                AND winner IS NULL AND revoked_reason IS NULL AND route=?""", (offer.canonical_bytes().decode(), manifest.sha256,
                                previous.canonical_bytes().decode(), VolunteerRoute.REQUEUE))
            check.require(changed.rowcount, "offer already replaced")
        else:
            self.sql("""INSERT INTO v2_cells(id,campaign,cell,queue,manifest,offer,route) VALUES(?,?,?,?,?,?,?)""",
                     (manifest.sha256, offer.campaign_id, offer.cell_id, queue, manifest.canonical_bytes().decode(),
                      offer.canonical_bytes().decode(), VolunteerRoute.REQUEUE))
        self._emit(queue, "offer", dict(offer=asdict(offer), manifest=asdict(manifest)))
        return offer

    def _save(self, lease):
        _store_lease(self.db, lease)
        active, message = lease.transition in self.live, asdict(lease)
        if self.mint_upload_tokens and active:
            mint = self.mints[lease.trust_class]
            tokens = {label: mint.for_lease(lease, label) for label in lease.expected_rate_bytes_map}
            sidecars, offer, publication = self.one("SELECT sidecar_keys,offer,publication FROM v2_cells WHERE id=?",
                                                    lease.manifest_sha256)
            if sidecars:
                from .dag_federated_sidecars import sidecars_for_offer

                generation = loads(offer)["offer_generation"] if publication else 1
                for role, key in sidecars_for_offer(loads(sidecars), generation).items():
                    tokens[role] = mint.authorize("GET", lease.expires_utc_s, key)
            message = dict(lease=message, upload_tokens=tokens)
        self._emit(lease.trust_class, "grant" if active else "cancel", message)
        return lease

    def _head(self, attempt):
        return _lease_head(self.db, attempt)

    def _require_worker(self, worker):
        check.require(not self.one("SELECT 1 FROM v2_revoked WHERE worker=?", worker), "revoked worker")

    def _volunteer(self, worker, public):
        queue = wire.TrustClass.PUBLIC_VOLUNTEER
        known = self.workers.get(worker)
        check.require(worker == wire.worker_key_id_from_public_key(public) and public not in self.public.values()
                      and (not known or known[0].trust_class == queue and known[1] == public),
                      "conflicting volunteer key or queue")
        if known:
            return known
        return wire.WorkerIdentity(worker, queue, ("routed_moe_encode", "routed_expert_quantize")), public

    @transaction
    def record_capability(self, capability, *, observed_utc_s=None):
        """Store the hardware record only with its signed enrollment or update."""
        record = capability
        check.require(self.allow_public_enrollment and type(record) in (EnrollmentRequest, CapabilityUpdateRequest)
                      and record.capability is not None, "expected signed capability")
        worker, hardware = record.worker_key_id, record.capability
        self._require_worker(worker)
        row = self.one("SELECT public FROM v2_enrolled_workers WHERE worker=?", worker)
        public = bytes.fromhex(record.worker_public_key_hex)
        check.require(row and row[0] in (record.worker_public_key_hex, public)
                      and record.authentic(public), "invalid capability owner")
        now = int(self.clock())
        if type(record) is CapabilityUpdateRequest:
            check.require(record.updated_utc_s <= now, "future capability update")
        stamp = now if observed_utc_s is None else check.integer(observed_utc_s, where="observed", minimum=0)
        self.sql("""
            INSERT INTO worker_capabilities VALUES(?,?,?,?) ON CONFLICT(worker_key_id,capability_sha256)
            DO UPDATE SET observed_utc_s=max(observed_utc_s,excluded.observed_utc_s)
        """, (worker, hardware.sha256, stamp, hardware.canonical_bytes().decode()))

    def stored_capability(self, worker_key_id, capability_sha256) -> wire.HardwareCapabilityRecord | None:
        with self.lock:
            row = self.one("SELECT doc FROM worker_capabilities WHERE worker_key_id=? AND capability_sha256=?",
                           worker_key_id, capability_sha256)
        return wire.HardwareCapabilityRecord.parse(loads(row[0])) if row else None

    @transaction
    def ingest_enrollment(self, record, *, from_relay=False):
        queue = wire.TrustClass.PUBLIC_VOLUNTEER
        check.require(self.allow_public_enrollment and queue in self.keys, "public enrollment disabled")
        if type(record) is CapabilityUpdateRequest:
            self.record_capability(record)
            if from_relay:
                self._ack(queue, record)
            return record.worker_key_id
        check.require(type(record) in (EnrollmentRequest, wire.VolunteerCampaignConsent), "invalid enrollment record")
        worker, now = record.worker_key_id, int(self.clock())
        self._require_worker(worker)
        registering = type(record) is EnrollmentRequest
        if registering:
            public = bytes.fromhex(record.worker_public_key_hex)
            volunteer = self._volunteer(worker, public)
            check.require(record.authentic(public), "invalid enrollment signature")
            digest = record.account_key_digest_sha256
            check.require(not self.one("SELECT 1 FROM v2_revoked_accounts WHERE digest=?", digest), "revoked account")
            consent = record.consent
        else:
            known = self.workers.get(worker)
            check.require(known and known[0].trust_class == queue, "unknown volunteer")
            public, consent = known[1], record
        proposal = self.registry.get(consent.campaign_id)
        check.require(proposal.status == CampaignStatus.APPROVED and consent.accepted_utc_s <= now
                      and consent.covers(proposal.binding, worker, public), "invalid campaign consent")
        if registering:
            link = (public.hex(), record.enrollment_mode, digest)
            existing = self.one("SELECT public,mode,account_digest FROM v2_enrolled_workers WHERE worker=?", worker)
            if existing:
                stored = (existing["public"].hex() if isinstance(existing["public"], bytes) else existing["public"],
                          existing["mode"], existing["account_digest"])
                check.require(stored == link, "conflicting enrollment")
            else:
                self.sql("INSERT INTO v2_enrolled_workers VALUES(?,?,?,?,?)", (worker, *link, now))
            if record.capability is not None:
                self.record_capability(record, observed_utc_s=now)
        result = self.sql("""
            INSERT INTO v2_consents VALUES(?,?,?,?) ON CONFLICT(worker,campaign) DO UPDATE
            SET accepted=excluded.accepted,doc=excluded.doc
            WHERE excluded.accepted>accepted OR excluded.doc=doc
        """, (worker, consent.campaign_id, consent.accepted_utc_s, consent.canonical_bytes().decode()))
        check.require(result.rowcount, "stale or conflicting consent")
        if from_relay:
            self._ack(queue, record)
        if registering:
            self.workers[worker] = volunteer
        return worker

    @transaction
    def revoke_account(self, digest):
        check.sha256(digest, where="account digest")
        self.sql("INSERT OR IGNORE INTO v2_revoked_accounts VALUES(?)", (digest,))
        for worker, in self.sql("SELECT worker FROM v2_enrolled_workers WHERE account_digest=?", (digest,)):
            self.release_worker(worker)

    def stored_consent(self, worker_key_id, campaign_id) -> wire.VolunteerCampaignConsent | None:
        with self.lock:
            row = self.one("SELECT doc FROM v2_consents WHERE worker=? AND campaign=?", worker_key_id, campaign_id)
            return wire.VolunteerCampaignConsent.parse(loads(row[0])) if row else None

    def _consume_start(self, queue, request, capability_lookup):
        with self.lock:
            self._require_worker(request.worker_key_id)
            row = self._cell(request.manifest_sha256)
            check.require(row["queue"] == queue, "wrong worker queue")
            self._authorize(queue, wire.WorkManifestV2.parse(loads(row["manifest"])))
            now = int(self.clock())
            wire.require_fresh_start(request, now, self.start_age)
            offer = wire.BoincWorkOfferRef.parse(loads(row["offer"]))
            check.require(request.offer_id == offer.offer_id, "wrong offer id")
            check.require(offer.offer_issued_utc_s <= now < offer.offer_expires_utc_s, "outside offer interval")
            check.require(not row["attempt"] and not row["winner"] and row["revoked_reason"] is None
                          and row["route"] != FALLBACK, "cell unavailable")
            known = self.workers.get(request.worker_key_id)
            consent = self.stored_consent(request.worker_key_id, row["campaign"])
            if self.allow_public_enrollment and (known is None or consent is None):
                raise BlockingIOError("awaiting volunteer enrollment")
            check.require(known is not None, "unknown supervisor")
            check.require(consent is not None and consent.sha256 == request.consent_sha256, "wrong consent digest")
        capability = capability_lookup(request) if capability_lookup else None
        if capability is None:
            capability = self.stored_capability(request.worker_key_id, request.capability_sha256)
        if capability is None:
            raise BlockingIOError("awaiting signed capability")
        return self.start(request, consent, capability, from_relay=True)

    def claim_lease(self, claim, queue=wire.TrustClass.PUBLIC_VOLUNTEER):
        with self.lock:
            row = self.one("SELECT record FROM v2_leases WHERE digest=?", claim.lease_sha256)
            check.require(row, "unknown lease")
            lease = wire.LeaseTransitionRecord.parse(loads(row["record"]))
            check.require(lease.trust_class == queue and lease.sha256 == claim.lease_sha256
                          and lease.authentic(self.public[queue]), "invalid signed lease or wrong worker queue")
            self._check_upload(lease, claim)
        return lease

    def consume_relay_messages(self, messages, *, capability_lookup=None, queue=wire.TrustClass.PUBLIC_VOLUNTEER):
        """Apply enrollment before starts in the same poll. Only collect acknowledges a valid claim."""
        check.require(queue in self.keys, "unknown queue")
        with self.lock:
            self._check_delivery(queue)
        result = dict(enrolled=[], grants=[], reports=[], claims=[], refused=[])
        enrollments = {"register": EnrollmentRequest, "consent": wire.VolunteerCampaignConsent,
                       "capability_update": CapabilityUpdateRequest}
        reports = {"yield": wire.LeaseYieldReport, "fail": wire.LeaseFailureReportV2}
        order = {"register": 0, "consent": 1, "capability_update": 1}

        def priority(message):
            kind = message.get("kind") if isinstance(message, dict) else None
            return order.get(kind, 2) if isinstance(kind, str) else 2

        for message in sorted(messages, key=priority):
            if not isinstance(message, dict):
                result["refused"].append(dict(id=None, kind=None, error="invalid relay message"))
                continue
            kind, doc = message.get("kind"), message.get("record")
            if kind == "proposal":
                continue
            msg_id = message.get("id")
            try:
                if msg_id is None:
                    msg_id = codec.sha256(doc)
                check.sha256(msg_id, where="message id")
            except (ValueError, TypeError) as exc:
                result["refused"].append(dict(id=msg_id, kind=kind, error=str(exc)))
                continue
            start = None
            try:
                if kind in enrollments:
                    check.require(queue == wire.TrustClass.PUBLIC_VOLUNTEER, "wrong enrollment queue")
                    record = enrollments[kind].parse(doc)
                    check.require(msg_id == record.sha256, "mismatched message id")
                    result["enrolled"].append(self.ingest_enrollment(record, from_relay=True))
                elif kind == "start":
                    direct = queue == wire.TrustClass.TRUSTED_REMOTE_FLEET
                    request = wire.SupervisorStartRequest.parse(doc["request"] if direct else doc)
                    check.require(msg_id == request.sha256, "mismatched message id")
                    start = request
                    if direct:
                        check.require(self.workers[start.worker_key_id][0].trust_class == queue, "wrong worker queue")
                        grant = self.start(start, wire.VolunteerCampaignConsent.parse(doc["consent"]),
                                           wire.HardwareCapabilityRecord.parse(doc["capability"]), from_relay=True)
                    else:
                        grant = self._consume_start(queue, start, capability_lookup)
                    result["grants"].append(grant)
                elif kind in reports:
                    record = reports[kind].parse(doc)
                    check.require(msg_id == record.sha256, "mismatched message id")
                    with self.lock:
                        check.require(self._head(record.attempt_id).trust_class == queue, "wrong worker queue")
                        result["reports"].append(self.report(record))
                elif kind == "claim":
                    claim = wire.WorkerClaimEnvelope.parse(doc)
                    check.require(msg_id == claim.sha256, "mismatched message id")
                    self.claim_lease(claim, queue)
                    result["claims"].append(claim)
                else:
                    raise ValueError("unknown relay message")
            except BlockingIOError:
                continue
            except (ValueError, TypeError, KeyError, PermissionError, WorkerRefused) as exc:
                self._ack_id(queue, msg_id, None if isinstance(exc, wire.StaleStart) else start)
                result["refused"].append(dict(id=msg_id, kind=kind, error=str(exc)))
        return result

    @transaction
    def start(self, request, consent, capability, *, from_relay=False):
        """A direct worker signs the same offer challenge. Only BOINC leases retain the offer ID."""
        check.require(type(request) is wire.SupervisorStartRequest and request.worker_key_id in self.workers,
                      "unknown supervisor")
        self._require_worker(request.worker_key_id)
        row = self._cell(request.manifest_sha256)
        queue = row["queue"]
        worker, public = self.workers[request.worker_key_id]
        manifest, offer = wire.WorkManifestV2.parse(loads(row["manifest"])), wire.BoincWorkOfferRef.parse(loads(row["offer"]))
        request.require_valid_start(offer, manifest, consent, capability, public, self.public[queue])
        self._authorize(queue, manifest, capability=capability, offer=offer)
        self._ready(queue, start=request if from_relay else None)
        check.require(worker.trust_class == queue and manifest.operation in worker.qualified_ops, "wrong worker queue")
        if queue == wire.TrustClass.PUBLIC_VOLUNTEER:
            validate_volunteer_encoder_isa(capability.gpu_isa)
        check.require(capability.encoding and capability.image_or_wheel_sha256 == manifest.software.image_or_wheel_sha256
                      and manifest.k <= capability.shape_bounds[0] and manifest.n <= capability.shape_bounds[1]
                      and set(manifest.computation.candidate_rate_menu) <= set(capability.rate_menu), "unsupported capability")
        now = int(self.clock())
        wire.require_fresh_start(request, now, self.start_age)
        check.require(consent.accepted_utc_s <= now, "future consent")
        check.require(offer.offer_issued_utc_s <= now < offer.offer_expires_utc_s, "outside offer interval")
        check.require(self.sql("INSERT OR IGNORE INTO v2_nonces VALUES(?,?)",
                               (request.worker_key_id, request.nonce)).rowcount, "start nonce replay")
        check.require(not row["attempt"] and not row["winner"] and row["revoked_reason"] is None
                      and row["route"] != FALLBACK, "cell unavailable")
        depth, oldest = self.one("""SELECT count(*),min(collected) FROM v2_cells
                                  WHERE queue=? AND collected IS NOT NULL AND winner IS NULL""", queue)
        if (depth >= self.depth or oldest is not None and now - oldest >= self.age
                or self.verify_queue is not None and self.verify_queue.should_apply_lease_backpressure()):
            raise BlockingIOError("verify_queue full")
        direct = queue == wire.TrustClass.TRUSTED_REMOTE_FLEET
        grant = wire.ControllerSignedLeaseGrant(offer.campaign_id, offer.cell_id, secrets.token_hex(16),
            worker.worker_key_id, queue, manifest.sha256, None if direct else offer.offer_id, now, now + self.ttl,
            secrets.token_hex(32), manifest.expected_rate_bytes_map,
            binding_mode="DIRECT" if direct else "LATE_ON_SUPERVISOR_START").signed(self.keys[queue])
        self.sql("UPDATE v2_cells SET attempt=?,gpu_isa=? WHERE id=?", (grant.attempt_id, capability.gpu_isa, row["id"]))
        self._save(grant)
        if from_relay:
            self._ack(queue, request)
        return grant

    def _advance(self, previous, action):
        action = wire.LeaseTransition(action)
        head, now = self._head(previous.attempt_id), int(self.clock())
        check.require(head.sha256 == previous.sha256 and head.transition in self.live
                      and action != wire.LeaseTransition.GRANT, "invalid lease predecessor")
        if action in (wire.LeaseTransition.RENEW, wire.LeaseTransition.EXPIRE):
            check.require((now >= head.expires_utc_s) == (action == wire.LeaseTransition.EXPIRE), "invalid expiry")
        return self._save(_next_lease(head, action, now, self.ttl, self.keys[head.trust_class]))

    @transaction
    def transition(self, previous, action):
        row = self._cell(previous.manifest_sha256)
        if action == wire.LeaseTransition.RENEW:
            manifest = wire.WorkManifestV2.parse(loads(row["manifest"]))
            offer = wire.BoincWorkOfferRef.parse(loads(row["offer"]))
            self._authorize(row["queue"], manifest, offer=offer, lease=previous)
        check.require(row["attempt"] == previous.attempt_id and row["collected"] is None, "inactive attempt")
        if action == wire.LeaseTransition.RENEW:
            self._require_worker(previous.worker_key_id)
            self._ready(row["queue"])
        record = self._advance(previous, action)
        if record.transition == wire.LeaseTransition.EXPIRE:
            self._release(row, Event.POLL_FAILURE)
        elif record.transition != wire.LeaseTransition.RENEW:
            _clear_attempt(self.db, row)
            self._reoffer(row)
        return record

    def _reoffer(self, row, *, fallback=False):
        queue, manifest = row["queue"], wire.WorkManifestV2.parse(loads(row["manifest"]))
        previous = wire.BoincWorkOfferRef.parse(loads(row["offer"]))
        try:
            self._authorize(queue, manifest)
        except PermissionError as exc:
            _revoke_cell(self.db, row, str(exc))
        else:
            if not fallback and previous.offer_generation < self.generations:
                self._issue(manifest, queue, previous)
                return
            self.sql("UPDATE v2_cells SET route=? WHERE id=?", (FALLBACK, row["id"]))
        if queue == wire.TrustClass.PUBLIC_VOLUNTEER:
            self._emit(queue, "offer_cancel", _offer_cancel(previous))

    def _active(self, lease, *, upload=False):
        head = self._head(lease.attempt_id)
        row = self._cell(lease.manifest_sha256)
        valid = head.sha256 == lease.sha256 or (upload and self.one(
            "SELECT 1 FROM v2_leases WHERE attempt=? AND digest=?", lease.attempt_id, lease.sha256))
        check.require(valid and row["attempt"] == lease.attempt_id
                      and head.transition in self.live and head.issued_utc_s <= self.clock() < head.expires_utc_s
                      and row["collected"] is None, "stale lease")
        return row

    @transaction
    def report(self, report):
        check.require(type(report) in (wire.LeaseYieldReport, wire.LeaseFailureReportV2), "expected signed report")
        lease = self._head(report.attempt_id)
        self._active(lease)
        report.require_for(lease, self.workers[lease.worker_key_id][1])
        kind = Event.HOST_YIELD if type(report) is wire.LeaseYieldReport else Event.EXPLICIT_FAILURE
        state = self.event(lease, kind)
        self._ack(lease.trust_class, report)
        return state

    @staticmethod
    def boinc_result(result):
        return "ADVISORY_ONLY"

    @staticmethod
    def _state(row):
        return VolunteerCellState(row["failures"], row["route"])

    def _release(self, row, event):
        state, limit = self._state(row), self.max_failures
        if row["winner"]:
            def release(cell, attempt, updated):
                return self.sql("""UPDATE v2_cells SET winner=NULL,attempt=NULL,collected=NULL,failures=?,route=?
                                 WHERE id=? AND winner=?""", (updated.non_yield_failure_count, updated.route,
                                 cell, attempt)).rowcount
            changed, updated = release_logical_cell_winner_on_failure(
                row["id"], row["attempt"], state, event, max_non_yield_failures=limit, release_if_owner=release)
            if not changed:
                return state
        else:
            updated = handle_volunteer_event(state, event, max_non_yield_failures=limit)
            self.sql("""UPDATE v2_cells SET attempt=NULL,collected=NULL,failures=?,route=?
                      WHERE id=? AND attempt=? AND winner IS NULL""",
                     (updated.non_yield_failure_count, updated.route, row["id"], row["attempt"]))
        self._reoffer(row, fallback=updated.route == FALLBACK)
        return self._state(self._cell(row["id"]))

    @transaction
    def event(self, lease, event):
        """Only the controller calls this method. A stale attempt cannot release the next winner."""
        row = self._cell(lease.manifest_sha256)
        if row["attempt"] != lease.attempt_id:
            return self._state(row)
        self._advance(lease, wire.LeaseTransition.REVOKE)
        return self._release(row, Event(event))

    @transaction
    def release_worker(self, worker_key_id):
        """Reclaim only unfinished leases when the controller removes a worker."""
        self.sql("INSERT OR IGNORE INTO v2_revoked VALUES(?)", (worker_key_id,))
        for attempt, in self.sql("SELECT attempt FROM v2_cells WHERE attempt IS NOT NULL AND collected IS NULL").fetchall():
            lease = self._head(attempt)
            if lease.worker_key_id == worker_key_id:
                self.event(lease, Event.RELEASE_FAILURE)

    @transaction
    def verified(self, digest, attempt, passed):
        """Apply a scheduled verdict once. Reconciliation can read the same accepted pin again."""
        row = self._cell(digest)
        if row["attempt"] != attempt or row["winner"]:
            return row["revoked_reason"]
        if passed:
            self.commit(digest, attempt, trusted_verification_passed=passed)
        else:
            self.event(self._head(attempt), Event.VERIFICATION_REJECTED)
            return self._cell(digest)["revoked_reason"]

    @transaction
    def commit(self, digest, attempt_id, *, trusted_verification_passed, fallback=False):
        row = self._cell(digest)
        if row["winner"]:
            return False
        if fallback:
            check.require(row["route"] == FALLBACK and not self.one(
                "SELECT 1 FROM v2_leases WHERE attempt=?", attempt_id), "not a trusted fallback")
            self._authorize(row["queue"], wire.WorkManifestV2.parse(loads(row["manifest"])))
        else:
            check.require(row["attempt"] == attempt_id and row["collected"] is not None, "no collected candidate")
        return commit_logical_cell_winner(digest, attempt_id, trusted_verification_passed=trusted_verification_passed,
            claim_if_unset=lambda cell, attempt: self.sql(
                "UPDATE v2_cells SET winner=? WHERE id=? AND winner IS NULL", (attempt, cell)).rowcount)

    @transaction
    def _check_upload(self, lease, claim):
        self._check_delivery(lease.trust_class)
        row = self._active(lease, upload=True)
        check.require(type(claim) is wire.WorkerClaimEnvelope, "expected worker claim")
        claim.require_for(lease, wire.WorkManifestV2.parse(loads(row["manifest"])), self.workers[lease.worker_key_id][1])
        key = wire.upload_consumption_key(lease.upload_token_id, claim.upload.rate_label)
        check.require(not self.one("SELECT 1 FROM v2_uploads WHERE token=? AND rate=?", *key), "upload token replay")
        return key

    def collect(self, lease, claim, chunks, *, staging_key=None):
        """Stream a rate to the campaign store outside SQLite. Only the scheduled verifier decodes it."""
        self._check_upload(lease, claim)
        root = self.root / lease.campaign_id / "objects"
        check.require(root.resolve() == root, "linked campaign store")
        upload = claim.upload
        try:
            publish_atomic(root, chunks, sha256=upload.wire_sha256, byte_count=upload.byte_size)
        except ValueError as exc:
            if isinstance(exc, R2MeterError) and exc.retryable:
                raise ConnectionError("staging unavailable") from exc
            if isinstance(exc, (R2MeterError, wire.RelayPermanentError)) or str(exc) in (
                    "artifact exceeds declared size", "artifact differs from declared size or SHA-256"):
                self._reject_upload(lease, claim)
            raise
        records = [CandidateCellRecord(r.leaf_id, fed_parse_urtq_name(upload.rate_label), lease.worker_key_id,
                    r.wire_sha256, r.byte_size, str(root / upload.wire_sha256), r.guard_rejected) for r in upload.roles]
        data = codec.encoded(dict(claim=asdict(claim), lease=asdict(lease), cells=list(map(asdict, records)),
                                  worker_public_key=self.workers[lease.worker_key_id][1].hex()))
        pin = publish_atomic(root, data)
        self._consume(lease, claim, pin["sha256"], str(root / pin["path"]), staging_key)
        return records

    @transaction
    def _reject_upload(self, lease, claim):
        self._check_upload(lease, claim)
        self.event(self._head(lease.attempt_id), Event.COMMIT_FAILURE)
        self._ack(lease.trust_class, claim)

    @transaction
    def _consume(self, lease, claim, digest, path, staging_key):
        token, label = self._check_upload(lease, claim)
        if staging_key is not None:
            check.require(staging_key == "/".join(("candidate", lease.campaign_id, lease.cell_id, token, label)),
                          "wrong collected object")
            self.sql("INSERT INTO v2_staging_acks(queue,object_key,next_retry_utc_s) VALUES(?,?,?)",
                     (lease.trust_class, staging_key, int(self.clock())))
        self.sql("INSERT INTO v2_uploads VALUES(?,?,?,?)", (token, label, digest, path))
        self._ack(lease.trust_class, claim)
        if self.one("SELECT count(*) FROM v2_uploads WHERE token=?", token)[0] == len(lease.expected_rate_bytes_map):
            self.sql("UPDATE v2_cells SET collected=? WHERE id=?", (int(self.clock()), lease.manifest_sha256))

    def pending_staging_acks(self, queue, *, due_only=False):
        with self.lock:
            self._check_delivery(queue)
            cutoff, limit = (int(self.clock()), 1) if due_only else (wire.MAX_SAFE_INTEGER, 64)
            return [key for key, in self.sql("""
                SELECT object_key FROM v2_staging_acks WHERE queue=? AND next_retry_utc_s<=?
                ORDER BY next_retry_utc_s,rowid LIMIT ?""", (queue, cutoff, limit))]

    @transaction
    def retry_staging_ack(self, queue, key):
        self._check_delivery(queue)
        self.sql("""UPDATE v2_staging_acks SET retry_count=retry_count+1,
                    next_retry_utc_s=?+min(300, 2 << min(retry_count,8))
                    WHERE queue=? AND object_key=?""", (int(self.clock()), queue, key))

    @transaction
    def staging_acked(self, queue, key):
        self._check_delivery(queue)
        self.sql("DELETE FROM v2_staging_acks WHERE queue=? AND object_key=?", (queue, key))

    @transaction
    def sweep(self, digest, *, failed_offer_id=None):
        """Use controller time for both unstarted offers and abandoned attempts."""
        row, now = self._cell(digest), int(self.clock())
        if row["revoked_reason"] is not None or row["winner"] or row["route"] == FALLBACK or row["collected"] is not None:
            return
        if row["attempt"]:
            lease = self._head(row["attempt"])
            if now >= lease.expires_utc_s:
                self.transition(lease, wire.LeaseTransition.EXPIRE)
        else:
            offer = wire.BoincWorkOfferRef.parse(loads(row["offer"]))
            if now >= offer.offer_expires_utc_s or offer.offer_id == failed_offer_id:
                self._reoffer(row)

    @classmethod
    def _request(cls, path, digest):
        raw = read_document(path, 16 << 20)[0]
        check.require(bytes_sha256hex(raw) == digest, "changed collection request")
        request = loads(raw)["spec"]
        manifest = wire.WorkManifestV2.parse(request["manifest"])
        sidecar_keys = request.get("sidecar_keys")
        if sidecar_keys is not None:
            sidecar_keys = cls._check_sidecar_keys(manifest, sidecar_keys)
        return manifest, wire.TrustClass(request["queue"]), sidecar_keys, request.get("publication")

    def _admit(self, sid, manifest, queue, sidecar_keys=None, publication=None):
        if self.one("SELECT 1 FROM v2_cells WHERE id=?", manifest.sha256):
            row = self._cell(manifest.sha256)
            check.require(row["queue"] == queue, "wrong queue")
            check.require(row["sidecar_keys"] == (codec.text(sidecar_keys) if sidecar_keys else None)
                          and row["publication"] == (codec.text(publication) if publication else None),
                          "changed collection sidecars")
        elif queue in self.pending_restart:
            return JobStatus(JobState.PENDING)
        else:
            try:
                self.offer(manifest, queue, sidecar_keys=sidecar_keys, publication=publication)
            except PermissionError as exc:
                self.sql("UPDATE jobs SET failure=?,detail=?,finished_at=? WHERE sid=?",
                         (FailureClass.CONTRACT_FAILURE, str(exc), self.clock(), sid))
                return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, str(exc))

    @restart_transaction
    def submit(self, spec, after):
        path, digest = _batch_request(spec)
        check.require(path, "collection needs a DAG request")
        manifest, queue, sidecar_keys, publication = self._request(path, digest)
        req = spec.resource_req
        check.require(spec.argv[1] == manifest.sha256 and req.output_bytes == manifest.output_bytes
                      and req.filesystem == str(self.root) and req.placement == "host:" + QUEUES[queue],
                      "collection differs from admitted resource request")
        seq = self.sql("""INSERT INTO jobs(node,attempt,host,request,request_path,request_digest,submitted_at,movable)
                        VALUES(?,?,?,?,?,?,?,1)""", (spec.node_key, spec.attempt, QUEUES[queue],
                        codec.sha256([asdict(spec), after]), path, digest, self.clock())).lastrowid
        sid = f"{spec.node_key}/{spec.attempt}/fed-v2-{seq}"
        self.sql("UPDATE jobs SET sid=? WHERE seq=?", (sid, seq))
        self.sql("INSERT INTO v2_jobs(sid,id) VALUES(?,?)", (sid, manifest.sha256))
        self._admit(sid, manifest, queue, sidecar_keys, publication)

    @restart_transaction
    def poll(self, sid):
        job = self.one("""SELECT jobs.*,v2_jobs.id,v2_cells.queue,revoked_reason FROM jobs JOIN v2_jobs USING(sid)
                          LEFT JOIN v2_cells ON v2_jobs.id=v2_cells.id WHERE sid=?""", sid)
        if job["failure"]:
            return JobStatus(JobState.FAILED, FailureClass(job["failure"]), job["detail"])
        if job["revoked_reason"] is not None:
            return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, job["revoked_reason"])
        if job["published"]:
            return JobStatus(JobState.SUCCEEDED)
        if job["queue"] is None:
            status = self._admit(sid, *self._request(job["request_path"], job["request_digest"]))
            if status:
                return status
        self.sweep(job["id"])
        row = self._cell(job["id"])
        if row["revoked_reason"] is not None:
            return JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, row["revoked_reason"])
        if row["queue"] in self.pending_restart:
            return JobStatus(JobState.PENDING)
        if row["route"] == FALLBACK:
            result = dict(state=FALLBACK)
        elif row["collected"] is not None:
            lease = self._head(row["attempt"])
            refs = {r: dict(path=p, sha256=d) for r, d, p in self.sql(
                "SELECT rate,record_sha256,path FROM v2_uploads WHERE token=?", (lease.upload_token_id,))}
            result = dict(state="CANDIDATE_COLLECTED", attempt=lease.attempt_id, uploads=refs)
        else:
            return JobStatus(JobState.RUNNING if row["attempt"] else JobState.PENDING)
        directory = Path(job["request_path"]).parent / str(job["attempt"])
        try:
            data = codec.encoded(dict(result, manifest_sha256=row["id"]))
            publish_atomic(directory / "result", data, name="collection.json")
            receipt = dict(key=job["node"], request=job["request_digest"], attempt=job["attempt"],
                           tree=artifact_tree_fingerprint(directory / "result", sync=True))
            publish_atomic(directory, codec.encoded(receipt), name="completion.json")
        except (OSError, ValueError) as exc:
            # The collection is durable. Retry publication in a fresh DAG attempt directory.
            self.sql("UPDATE jobs SET failure=?,detail=?,finished_at=? WHERE sid=?",
                     (FailureClass.TRANSIENT_INFRA, str(exc), self.clock(), sid))
            return JobStatus(JobState.FAILED, FailureClass.TRANSIENT_INFRA, str(exc))
        self.sql("UPDATE jobs SET published=1,finished_at=? WHERE sid=?", (self.clock(), sid))
        return JobStatus(JobState.SUCCEEDED)


class FederatedPullBackend:
    def __init__(self, state_dir, *, clock=time.time, verifier=None, lease_s=120, yield_pause_s=60,
                 hedge_completion_ratio=.90, hedge_min_elapsed_s=30, hedge_slow_factor=2,
                 blob_root=None, qualifier=None, affinity_hold_s=30., max_unit_failures=3, fail_pinned_on_yield=False,
                 max_body_bytes=16 << 20, v2=None):
        self.root = local_state_dir(state_dir)
        self.max_failures = check.integer(max_unit_failures, where="failure limit", minimum=1)
        self.max_body_bytes = check.integer(max_body_bytes, where="body cap", minimum=1)
        self.hold = federated_number(affinity_hold_s)
        self.yield_failure = getattr(FailureClass, "HOST_YIELD", None) if fail_pinned_on_yield else None
        self.retryable = {FailureClass.TRANSIENT_INFRA}
        if self.yield_failure:
            self.retryable.add(self.yield_failure)
        self.telemetry_write_errors = 0
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.clock, self.lock = clock, RLock()
        self.verifier = verifier or AsymmetricVerifier(blob_root=blob_root or self.root / "blobs")
        self.qualifier = qualifier or CanaryQualifier(clock=clock)
        self.lease_s, self.pause = federated_number(lease_s, positive=True), federated_number(yield_pause_s)
        self.ratio = federated_number(hedge_completion_ratio, positive=True)
        check.require(self.ratio <= 1, "invalid hedge ratio")
        self.minimum, self.factor = federated_number(hedge_min_elapsed_s), federated_number(hedge_slow_factor, positive=True)
        self.db = sqlite3.connect(self.root / "federated.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.sql = self.db.execute
        check.require(self.sql("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete", "unsafe journal")
        self.sql("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS invites(token_sha256 TEXT PRIMARY KEY, worker_id TEXT, expires_at REAL, used INTEGER);
            CREATE TABLE IF NOT EXISTS workers(
                host TEXT PRIMARY KEY, profile BLOB, secret BLOB, algorithm TEXT, challenge BLOB,
                seen REAL, paused REAL, free REAL, affinity TEXT,
                busy INTEGER NOT NULL DEFAULT 0, yielded INTEGER NOT NULL DEFAULT 0, receipt_pubkey BLOB);
            CREATE TABLE IF NOT EXISTS unit_failures(sid TEXT, uid TEXT, host TEXT, PRIMARY KEY(sid,uid,host));
            CREATE TABLE IF NOT EXISTS jobs(
                seq INTEGER PRIMARY KEY, sid TEXT UNIQUE, node TEXT, attempt INTEGER, host TEXT,
                request BLOB, resources BLOB, movable INTEGER, failure TEXT, detail TEXT,
                request_path TEXT, request_digest TEXT, receipt_path TEXT, walltime_s INTEGER, operation TEXT,
                published INTEGER DEFAULT 0, submitted_at REAL, finished_at REAL, UNIQUE(node,attempt));
            CREATE TABLE IF NOT EXISTS units(
                sid TEXT, uid TEXT, spec BLOB, grp TEXT, layer TEXT, op TEXT, tier TEXT, peak REAL, sidecar TEXT,
                sidecar_bytes INTEGER, winner TEXT,
                score REAL, elapsed REAL, output TEXT, receipt BLOB, queued_at REAL, fail_count INTEGER DEFAULT 0,
                norm_score REAL, tentative TEXT, tentative_score REAL, candidate TEXT, PRIMARY KEY(sid,uid));
            CREATE TABLE IF NOT EXISTS pulls(
                lease TEXT, sid TEXT, uid TEXT, host TEXT, start REAL, expiry REAL, hedge INTEGER,
                state TEXT, PRIMARY KEY(lease,uid));
            CREATE INDEX IF NOT EXISTS by_unit ON pulls(sid,uid,state);
            CREATE INDEX IF NOT EXISTS by_host ON pulls(host,state);
            CREATE INDEX IF NOT EXISTS by_group ON units(grp);
            CREATE INDEX IF NOT EXISTS by_layer ON units(layer,op,winner);
            CREATE TABLE IF NOT EXISTS reservations(host TEXT PRIMARY KEY, owner TEXT, attempt INTEGER, expiry REAL);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, doc BLOB);
            CREATE INDEX IF NOT EXISTS by_submission ON events(json_extract(CAST(doc AS TEXT),'$.sid'));
            CREATE TABLE IF NOT EXISTS nonces(host TEXT, nonce TEXT, expiry REAL, PRIMARY KEY(host,nonce));
        """)
        with self.db:
            self.sql("BEGIN IMMEDIATE")
            flag = "INTEGER NOT NULL DEFAULT 0"
            for table, fields in (("workers", dict(busy=flag, yielded=flag, receipt_pubkey="BLOB")),
                                  ("jobs", dict(submitted_at="REAL", finished_at="REAL"))):
                columns = {row["name"] for row in self.sql(f"PRAGMA table_info({table})")}
                for name in fields.keys() - columns:
                    self.sql(f"ALTER TABLE {table} ADD COLUMN {name} {fields[name]}")
        self.published = 0
        self.stats = defaultdict(self._counters)
        self.dirty = True
        self._flush()
        try:
            self.v2 = FederatedControllerV2(self, **v2) if v2 is not None else None
        except Exception:
            self.close()
            raise

    def _flush(self):
        try:
            self._publish()
        except OSError:
            self.telemetry_write_errors += 1
            self.published = 0
            self.stats.clear()

    def close(self):
        self.db.close()

    def _one(self, sql, *args):
        return self.sql(sql, args).fetchone()

    def _event(self, host, event, **data):
        doc = dict(worker_id=host, event=event, time=self.clock(), **data)
        if "sid" in doc:
            key, attempt, _ = doc["sid"].split("/")
            doc.update(node_key=key, attempt=int(attempt))
        self.sql("INSERT INTO events(doc) VALUES(?)", (codec.encoded(doc),))
        self.dirty = True

    def _publish(self):
        path = self.root / "federated_telemetry.jsonl"
        with path.open("ab" if self.published else "wb") as stream:
            for row in self.sql("SELECT * FROM events WHERE id>? ORDER BY id", (self.published,)):
                stream.write(row["doc"] + b"\n")
                self._count(loads(row["doc"]))
                self.published = row["id"]
        path = self.root / "federated_efficiency_summary.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(codec.encoded(self.summary()))
        tmp.replace(path)
        self.dirty = False

    @staticmethod
    def _counters():
        return dict.fromkeys(("fetch_s", "compute_s", "upload_s", "energy_joules"), 0.0) | dict.fromkeys(
            ("completed", "cache_hits", "hedges", "hedge_wins", "superseded", "yield_count", "quarantine_count", "failure_count"), 0)

    def _count(self, doc):
        if doc["event"] == "lease_expired":
            return  # The public relay counters have a fixed schema.
        for stats in (self.stats[None], self.stats[doc["worker_id"]]):
            if doc["event"] == "completed":
                stats["completed"] += 1
                stats["cache_hits"] += doc["cache_hit"]
                stats["hedge_wins"] += doc["hedge"]
                for k in ("fetch_s", "compute_s", "upload_s", "energy_joules"):
                    stats[k] += doc[k]
            else:
                stats[doc["event"]] += 1

    def summary(self):
        with self.lock:
            workers = deepcopy(self.stats)
        fleet = workers.pop(None, self._counters())
        for stats in (fleet, *workers.values()):
            stats["work_per_joule"] = stats["completed"] / stats["energy_joules"] if stats["energy_joules"] else None
            stats["cache_hit_rate"] = stats["cache_hits"] / max(1, stats["completed"])
            stats["ranked_bottlenecks"] = sorted(("fetch_s", "compute_s", "upload_s"), key=stats.get, reverse=True)
        return dict(fleet=fleet, workers=dict(workers), telemetry_write_errors=self.telemetry_write_errors)

    def federated_events(self, *, after=None, sid=None):
        """Read committed events in journal order. A controller can resume at a row ID."""
        query = "SELECT id,doc FROM events WHERE id>?"
        args = [int(after.removeprefix("fed-ev-")) if after else 0]
        if sid is not None:
            query += " AND json_extract(CAST(doc AS TEXT),'$.sid')=?"
            args.append(sid)
        events = []
        with self.lock:
            for index, raw in self.sql(query + " ORDER BY id", args):
                doc = loads(raw)
                kind = LIFECYCLE.get(doc["event"])
                if not kind or "sid" not in doc:
                    continue
                key, attempt, _ = doc["sid"].split("/")
                row = dict(event=kind, event_id=f"fed-ev-{index}", utc=doc["time"], host=doc["worker_id"],
                           key=key, attempt=int(attempt), sid=doc["sid"], lease_id=doc["lease_id"], unit_id=doc["unit_id"])
                if kind == "federated_unit_completed":
                    if "power_envelope_w" not in doc:  # Receipts from before the controller saved the profile snapshot.
                        _, profile = self._worker(row["host"], pending=True)
                        doc.update(power_envelope_w=profile.power_envelope_w, locality=profile.locality)
                    row.update(mean_power_w=doc["power_watts_avg"],
                               work_per_joule=1 / doc["energy_joules"] if doc["energy_joules"] else None)
                for field in ("energy_joules", "power_envelope_w", "compute_s", "fetch_s", "upload_s", "output_bytes",
                              "cache_hit", "locality", "hedge", "reason", "vram_released"):
                    if field in doc:
                        row[field] = doc[field]
                events.append(row)
        return events

    def attempt_evidence(self, record):
        sid = record.submission_id
        with self.lock:
            job = self._one("""SELECT host,coalesce(submitted_at,(SELECT min(queued_at) FROM units WHERE sid=jobs.sid))
                               AS submitted_at,finished_at,published FROM jobs WHERE sid=?""", sid)
            start = self._one("SELECT min(start) FROM pulls WHERE sid=?", sid)[0]
            if not job or start is None and job["finished_at"] is None:
                return {}  # No attempt evidence before the first pull or a terminal failure.
            events = self.federated_events(sid=sid)
        winners = [e for e in events if e["event"] == "federated_unit_completed"]
        hosts = {e["host"] for e in winners}
        times = dict(submit=job["submitted_at"], start=start, finish=job["finished_at"])
        if times["finish"] is None and job["published"] and winners:
            times["finish"] = winners[-1]["utc"]
        return dict(native={k: v for k, v in times.items() if v is not None},
                    host=hosts.pop() if len(hosts) == 1 else job["host"],
                    worker=list(_worker_events(winners)), federated_events=events)

    def _worker(self, host, *, pending=False):
        row = self._one("SELECT * FROM workers WHERE host=?", host)
        if not row:
            raise WorkerRefused("unknown worker")
        profile = WorkerProfile.parse(loads(row["profile"]))
        if not pending and profile.capability_tier == Tier.QUARANTINED:
            raise WorkerRefused("unqualified worker")
        return row, profile

    @transaction
    def register(self, profile, key, algorithm=HMAC, *, challenge=None, receipt_public_key: bytes | None = None):
        """Trusted local registration. Only enroll() accepts ungraded network profiles."""
        worker_name(profile.worker_id)
        check.require(algorithm in (HMAC, "ed25519") and type(key) is bytes and key, "invalid key")
        if receipt_public_key is not None:
            check_ed25519_public_key(receipt_public_key)
        self.sql("INSERT INTO workers(host,secret,algorithm,paused,free,receipt_pubkey) VALUES(?,?,?,0,?,?)",
                 (profile.worker_id, key, algorithm, profile.vram_gib, receipt_public_key))
        self._set_profile(profile, challenge)

    @transaction
    def issue_invite(self, worker_id, *, ttl_s=3600):
        worker_name(worker_id)
        check.require(not self._one("SELECT 1 FROM workers WHERE host=?", worker_id), "worker already enrolled")
        return self._invite(worker_id, ttl_s)

    def _invite(self, host, ttl):
        token = secrets.token_urlsafe(32)
        self.sql("UPDATE invites SET used=1 WHERE worker_id=?", (host,))
        self.sql("INSERT INTO invites VALUES(?,?,?,0)",
                 (bytes_sha256hex(token.encode()), host, self.clock() + federated_number(ttl, positive=True)))
        return token

    @transaction
    def revoke_worker(self, worker_id):
        worker_name(worker_id)
        self.sql("UPDATE invites SET used=1 WHERE worker_id=?", (worker_id,))
        self._release(worker_id)
        self.sql("DELETE FROM reservations WHERE host=?", (worker_id,))
        if self._one("SELECT 1 FROM workers WHERE host=?", worker_id):
            _, p = self._worker(worker_id, pending=True)
            self._set_profile(replace(p, capability_tier=Tier.QUARANTINED))
            self.sql("UPDATE workers SET secret=NULL,receipt_pubkey=NULL WHERE host=?", (worker_id,))

    @transaction
    def allow_reenroll(self, worker_id, *, ttl_s=3600):
        self.revoke_worker(worker_id)
        return self._invite(worker_id, ttl_s)

    @transaction
    def enroll(self, profile, *, invite_token, ed25519_public_key: str | bytes | None = None):
        host = worker_name(profile.worker_id)
        if type(invite_token) is not str or not self.sql(
                "UPDATE invites SET used=1 WHERE token_sha256=? AND worker_id=? AND expires_at>? AND used=0",
                (bytes_sha256hex(invite_token.encode()), host, self.clock())).rowcount:
            raise WorkerRefused("invite refused")
        self.sql("DELETE FROM workers WHERE host=? AND secret IS NULL", (host,))
        key = secrets.token_bytes(32)
        profile = replace(profile, capability_tier=Tier.QUARANTINED)
        challenge = self.qualifier.issue(profile, secrets.token_hex(16))
        if isinstance(ed25519_public_key, str):
            check.require(len(ed25519_public_key) == 64, "expected a hex Ed25519 public key")
            ed25519_public_key = bytes.fromhex(ed25519_public_key)
        self.register(profile, key, challenge=challenge, receipt_public_key=ed25519_public_key)
        return dict(challenge=asdict(challenge), session_key=key.hex())

    @transaction
    def session_key(self, host, *, pending=False):
        row, _ = self._worker(host, pending=pending)
        if row["algorithm"] != HMAC or pending and not row["challenge"]:
            raise WorkerRefused("no session")
        return row["secret"]

    @transaction
    def use_nonce(self, host, nonce, expiry, limit):
        self.sql("DELETE FROM nonces WHERE expiry<?", (self.clock(),))
        if self._one("SELECT count(*) FROM nonces WHERE host=?", host)[0] >= limit or not self.sql(
                "INSERT OR IGNORE INTO nonces VALUES(?,?,?)", (host, nonce, expiry)).rowcount:
            raise WorkerRefused("nonce refused")

    @transaction
    def refresh_canary(self, host):
        self.session_key(host, pending=True)
        _, profile = self._worker(host, pending=True)
        challenge = self.qualifier.issue(profile, secrets.token_hex(16))
        self._set_profile(profile, challenge)
        return dict(challenge=asdict(challenge))

    @transaction
    def qualify(self, result):
        row, profile = self._worker(result.worker_id, pending=True)
        check.require(row["challenge"], "no pending challenge")
        challenge = CanaryChallenge.parse(loads(row["challenge"]))
        key, algorithm = _receipt_credentials(row)
        if result.challenge_id != challenge.challenge_id or not result.authentic(key, algorithm):
            raise WorkerRefused("invalid canary")
        if self.clock() >= challenge.expires_at:
            return dict(tier=Tier.QUARANTINED, status="challenge_expired", **self.refresh_canary(profile.worker_id))
        tier = self.qualifier.grade(challenge, result, key, algorithm)
        self._set_profile(replace(profile, capability_tier=tier))
        if tier == Tier.QUARANTINED:
            self._event(profile.worker_id, "quarantine_count")
        return tier

    def _set_profile(self, profile, challenge=None):
        seen = self.clock() if challenge or profile.capability_tier != Tier.QUARANTINED else None
        self.sql("UPDATE workers SET profile=?,seen=?,challenge=? WHERE host=?",
                 (codec.encoded(asdict(profile)), seen, challenge and codec.encoded(asdict(challenge)),
                  profile.worker_id))

    @transaction
    def heartbeat(self, host, *, profile=None, free_vram_gib=None, lease_ids=(), user_active=False):
        check.require(type(user_active) is bool, "invalid user activity")
        row, old = self._worker(host)
        self._expire()
        if profile is not None:
            check.require(profile.worker_id == host, "wrong profile")
            if self.qualifier.needs_regrade(old, profile):
                self._release(host)
                changed = replace(profile, capability_tier=Tier.QUARANTINED)
                challenge = self.qualifier.issue(changed, secrets.token_hex(16))
                self._set_profile(changed, challenge)
                return dict(challenge=asdict(challenge))
            old = replace(old, cached_sidecar_digests=profile.cached_sidecar_digests)
        self._set_profile(old)
        self.sql("UPDATE workers SET busy=?,yielded=yielded AND ? WHERE host=?", (user_active, user_active, host))
        if free_vram_gib is not None:
            self.sql("UPDATE workers SET free=? WHERE host=?", (min(federated_number(free_vram_gib), old.vram_gib), host))
        check.require(type(lease_ids) in (list, tuple), "invalid leases")
        for lease in lease_ids:
            check.string(lease, where="lease")
            self.sql("UPDATE pulls SET expiry=? WHERE lease=? AND host=? AND state='live'",
                     (self.clock() + self.lease_s, lease, host))
        return dict(tier=old.capability_tier, paused_until=row["paused"], lease_s=self.lease_s)

    def _online(self, row):
        return (row["secret"] is not None and row["challenge"] is None and row["seen"] is not None and not row["busy"]
                and row["paused"] <= self.clock() < row["seen"] + self.lease_s)

    def _active(self, host):
        return self._one("""SELECT 1 FROM jobs j WHERE host=? AND failure IS NULL AND EXISTS
                          (SELECT 1 FROM units u WHERE j.sid=u.sid AND winner IS NULL)""", host)

    @transaction
    def host_capacity(self):
        result = {POOL: HostCapacity(POOL, "federated-pull", "federated", 0, 1024, 1024,
                                     exclusive_pools=POOLS, host_only=True)}
        if self.v2:
            for queue in self.v2.keys:
                host = QUEUES[queue]
                result[host] = HostCapacity(host, "federated-pull", "federated", 0, 1024, 1024, host_only=True)
        for row in self.sql("SELECT profile FROM workers ORDER BY host"):
            p = WorkerProfile.parse(loads(row["profile"]))
            count = {Tier.TIER_A_FULL: 3, Tier.TIER_B_ROUTED_ONLY: 2, Tier.QUARANTINED: 1}[p.capability_tier]
            result[p.worker_id] = HostCapacity(p.worker_id, "federated-pull", "federated", 0, p.cores,
                                               max(1, math.floor(p.vram_gib)), exclusive_pools=POOLS[:count],
                                               host_only=True)
        return result

    @transaction
    def check_worker(self, host, argv):
        if "--check-worker" in argv:
            paths = loads(argv[argv.index("--python-map") + 1]) if "--python-map" in argv else (
                argv[0] if argv and argv[0].startswith("/") else sys.executable)
            return f"{host} {pull_python(paths, host)}"
        return "federated" if host in (POOL, *QUEUES.values()) else self._worker(host, pending=True)[1].arch

    @transaction
    def attempts(self):
        return {tuple(row) for row in self.sql("SELECT node,attempt FROM jobs")}

    @transaction
    def reconcile(self, node_key):
        ids = [r[0] for r in self.sql("SELECT sid FROM jobs WHERE node=? ORDER BY attempt", (node_key,))]
        if ids:
            row = self._one("SELECT * FROM reservations WHERE owner=? AND attempt=?", node_key, len(ids))
            lease = ExclusiveLease(row["host"], node_key, row["expiry"]) if row else None
            return SubmissionRecord(node_key, ids[-1], tuple(ids[:-1]), lease)

    accounting_record = reconcile

    @transaction
    def validate_record(self, spec, record, after):
        _batch_request(spec)
        row = self._one("SELECT request FROM jobs WHERE sid=?", record.submission_id)
        encode = codec.sha256 if spec.argv[0] == V2_SCHEMA else codec.encoded
        check.require(row and row[0] == encode([asdict(spec), after]), "changed federated request")

    @restart_transaction
    def submit(self, spec, *, after):
        key, req = spec.node_key, spec.resource_req
        check.require(tuple(s.split("/")[0] for s in after) == spec.after_keys, "wrong dependencies")
        prior = self.reconcile(key)
        if prior and prior.attempt == spec.attempt:
            self.validate_record(spec, prior, after)
            return prior
        check.require(spec.attempt == (prior.attempt + 1 if prior else 1) and
                      (not prior or self.poll([prior.submission_id])[prior.submission_id].failure in self.retryable),
                      "invalid retry")
        if spec.argv[0] == V2_SCHEMA:
            check.require(self.v2 is not None, "missing v2 controller")
            self.v2.submit(spec, after)
            return self.reconcile(key)
        pinned = req.placement.startswith("host:")
        check.require(req.nodes == 1 and req.gpus == 0 and (req.placement in POOLS or
                      pinned and "," not in req.placement and req.placement != "host:" + POOL), "invalid pull host")
        path, digest = _batch_request(spec)
        doc = loads(spec.argv[1])
        check.require(set(doc) - {"receipt_path"} == {"units", "transferable"} and type(doc["transferable"]) is bool
                      and type(doc["units"]) is list and doc["units"], "invalid pull batch")
        receipt = doc.get("receipt_path")
        if receipt is not None:
            check.absolute_posix_path(receipt, where="receipt")
        units = [WorkUnitSpec(node_key=key, attempt=spec.attempt, **row) for row in doc["units"]]
        check.require(len({unit.unit_id for unit in units}) == len(units), "duplicate unit")
        for unit in units:
            check.require(minimum_completion_bytes(unit) <= self.max_body_bytes, "unit leaf exceeds relay body limit")
        for candidate in req.eligible_hosts:
            worker_name(candidate)
        if req.placement == "federated":
            req = replace(req, placement=batch_resource_req(units).placement)
        movable = doc["transferable"] and not req.exclusive
        if not movable:
            check.require(req.memory_gib >= math.ceil(max(u.vram_estimate_gib for u in units)), "VRAM undercharged")
        self._expire()
        resources = asdict(req)
        if pinned:
            host = worker_name(req.placement.removeprefix("host:"))
            check.require(self._one("SELECT 1 FROM workers WHERE host=?", host)
                          and (not req.eligible_hosts or host in req.eligible_hosts), "invalid pull host")
        else:
            host = POOL
            for row in self.sql("SELECT * FROM workers ORDER BY host"):
                if not self._online(row):
                    continue
                p = WorkerProfile.parse(loads(row["profile"]))
                if self._capacity(p, resources) and all(
                        self._fits(p, u.required_tier, u.vram_estimate_gib, row["free"]) for u in units):
                    host = p.worker_id
                    break
        if req.exclusive:
            held = self._one("SELECT host FROM reservations WHERE owner=?", key)
            if held:
                check.require(not pinned or host == held[0], "conflicting reservation")
                host = held[0]
            elif host == POOL:
                raise BlockingIOError("no exclusive worker")
            elif not self._one("SELECT 1 FROM workers WHERE host=? AND (secret IS NULL OR seen IS NULL)", host):
                # Record an offline assignment so the controller can retry it on a peer.
                self.acquire_exclusive_lease(LeasePool(str(req.exclusive), 1, (host,)), key, req.ttl_s)
        seq = self.sql("""INSERT INTO jobs(node,attempt,host,request,resources,movable,request_path,
                       request_digest,receipt_path,walltime_s,operation,submitted_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (key, spec.attempt, host, codec.encoded([asdict(spec), after]), codec.encoded(resources),
                        movable, path, digest, receipt, req.walltime_s, spec.operation, self.clock())).lastrowid
        sid = SubmissionId(f"{key}/{spec.attempt}/fed-{seq}")
        self.sql("UPDATE jobs SET sid=? WHERE seq=?", (sid, seq))
        self.db.executemany("""INSERT INTO units(sid,uid,spec,grp,layer,op,tier,peak,sidecar,sidecar_bytes,queued_at)
                               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                            ((sid, u.unit_id, codec.encoded(asdict(u)), u.group_id, u.layer_id, u.operation,
                              u.required_tier, u.vram_estimate_gib, u.sidecar and u.sidecar.sidecar_sha256,
                              u.sidecar and u.sidecar.byte_length, self.clock()) for u in units))
        return self.reconcile(key)

    @restart_transaction
    def poll(self, ids):
        self._expire()
        result = {}
        for sid in ids:
            row = self._one("SELECT failure,detail FROM jobs WHERE sid=?", sid)
            if not row:
                status = JobStatus(JobState.UNKNOWN)
            elif row[0]:
                status = JobStatus(JobState.FAILED, FailureClass(row[0]), row[1])
            elif sid.split("/")[-1].startswith("fed-v2-"):
                status = self.v2.poll(sid) if self.v2 else JobStatus(JobState.UNKNOWN)
            elif not self._one("SELECT 1 FROM units WHERE sid=? AND winner IS NULL", sid):
                try:
                    self._publish_result(sid)
                    status = JobStatus(JobState.SUCCEEDED)
                except ValueError as exc:
                    self._fail_job(sid, FailureClass.CONTRACT_FAILURE, str(exc))
                    status = JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, str(exc))
                except OSError:
                    status = JobStatus(JobState.RUNNING)
            elif self._one("SELECT 1 FROM pulls WHERE sid=? AND state='live'", sid):
                status = JobStatus(JobState.RUNNING)
            else:
                status = JobStatus(JobState.PENDING)
            result[sid] = status
        return result

    @transaction
    def lease_owners(self):
        owners = {POOL: "__federated_pool_wait__"}
        for row in self.sql("SELECT * FROM workers"):
            if not self._online(row) or loads(row["profile"])["capability_tier"] == Tier.QUARANTINED:
                owners[row["host"]] = "__worker_unavailable__"
        owners.update(self.sql("SELECT host,owner FROM reservations"))
        return owners

    @transaction
    def acquire_exclusive_lease(self, host_or_pool, owner, ttl_s, *, count=1):
        check.sha256(owner, where="owner")
        check.integer(ttl_s, where="lease TTL", minimum=1)
        check.require(count == getattr(host_or_pool, "nodes", 1) == 1, "single-host pull lease required")
        allowed = getattr(host_or_pool, "hosts", ())
        check.require(host_or_pool != POOL and allowed != (POOL,), "reserved worker")
        held = self._one("SELECT * FROM reservations WHERE owner=?", owner)
        for h, cap in self.host_capacity().items():
            if h == POOL or allowed and h not in allowed or host_or_pool not in (h, *cap.exclusive_pools):
                continue
            if held:
                if h == held["host"]:
                    return ExclusiveLease(h, owner, held["expiry"])
                continue
            if h in self.lease_owners() or self._active(h) or self._one(
                    "SELECT 1 FROM pulls WHERE host=? AND state='live'", h):
                continue
            expires = self.clock() + ttl_s
            attempt = self._one("SELECT count(*) FROM jobs WHERE node=?", owner)[0] + 1
            self.sql("INSERT INTO reservations VALUES(?,?,?,?)", (h, owner, attempt, expires))
            return ExclusiveLease(h, owner, expires)
        raise BlockingIOError("no exclusive worker")

    @transaction
    def reclaim_expired_leases(self, *, protected=frozenset(), terminal=frozenset()):
        self._expire()
        for host, owner, attempt, expiry in self.sql("SELECT * FROM reservations").fetchall():
            if owner not in protected and ((owner, attempt) in terminal or expiry <= self.clock()) and not self._active(host):
                self.sql("DELETE FROM reservations WHERE host=?", (host,))

    @staticmethod
    def _capacity(p, req):
        return ((not req["eligible_hosts"] or p.worker_id in req["eligible_hosts"])
                and req["cores"] <= p.cores and req["memory_gib"] <= max(1, math.floor(p.vram_gib))
                and (req["placement"] != "federated-full" or p.capability_tier == Tier.TIER_A_FULL))

    @staticmethod
    def _fits(p, tier, peak, free):
        return free >= peak and p.capability_tier in (Tier.TIER_A_FULL, tier)

    def _fail_job(self, sid, failure, detail):
        self.sql("UPDATE jobs SET failure=?,detail=?,finished_at=? WHERE sid=? AND failure IS NULL",
                 (failure, detail, self.clock(), sid))
        self.sql("UPDATE pulls SET state='released' WHERE sid=? AND state='live'", (sid,))

    def _release(self, host, failure=FailureClass.TRANSIENT_INFRA):
        released = self.sql("""UPDATE pulls SET state='released' WHERE host=? AND state='live'
                               RETURNING sid,lease,uid""", (host,)).fetchall()
        if failure:
            fixed = self.sql("""UPDATE jobs SET failure=?,detail=?,finished_at=? WHERE host=? AND movable=0
                                AND failure IS NULL AND published=0 AND EXISTS(
                                    SELECT 1 FROM units WHERE units.sid=jobs.sid AND winner IS NULL)
                                RETURNING sid""",
                             (failure, "polite yield" if failure == self.yield_failure else "worker unavailable",
                              self.clock(), host)).fetchall()
            if failure == FailureClass.TRANSIENT_INFRA:
                for sid, lease, uid in released:
                    self._event(host, "lease_expired", sid=sid, lease_id=lease, unit_id=uid, reason="lease_expired")
                for sid in {row[0] for row in fixed} - {row[0] for row in released}:
                    self._event(host, "lease_expired", sid=sid, lease_id=None, unit_id=None, reason="worker_unavailable")

    def _failure(self, pull, reason, retryable, exit_code=None):
        sid, uid = pull["sid"], pull["uid"]
        self.sql("INSERT OR IGNORE INTO unit_failures VALUES(?,?,?)", (sid, uid, pull["host"]))
        count = self._one("""UPDATE units SET fail_count=fail_count+1 WHERE sid=? AND uid=?
                          RETURNING fail_count""", sid, uid)[0]
        self._event(pull["host"], "failure_count", unit_id=uid, reason=reason, exit_code=exit_code)
        self.sql("UPDATE pulls SET state='released' WHERE lease=? AND state='live'", (pull["lease"],))
        if not retryable or count >= self.max_failures:
            failure = FailureClass.TRANSIENT_INFRA if retryable else FailureClass.CONTRACT_FAILURE
            self._fail_job(sid, failure, reason)

    @transaction
    def _failed_pull(self, notice):
        self._worker(notice.worker_id)
        row = self._one("""SELECT p.*,u.op,u.spec FROM pulls p JOIN units u USING(sid,uid)
                        WHERE lease=? AND host=? AND uid=? AND state='live'""",
                        notice.lease_id, notice.worker_id, notice.unit_id)
        check.require(row, "stale failure")
        return row

    def fail_lease(self, notice):
        row = self._failed_pull(notice)
        mismatch = row["op"] == "parity_verify" and self.verifier.parity_mismatch(WorkUnitSpec.parse(loads(row["spec"])))
        self._record_failure(notice, mismatch)

    @transaction
    def _record_failure(self, notice, mismatch):
        self._failure(self._failed_pull(notice), "parity failed" if mismatch else notice.reason,
                      not mismatch, notice.exit_code)

    def _expire(self):
        now = self.clock()
        for row in self.sql("""SELECT p.* FROM pulls p JOIN jobs j USING(sid)
                             WHERE state='live' AND ?-start>=walltime_s""", (now,)).fetchall():
            if self.sql("UPDATE pulls SET state='timed_out' WHERE lease=? AND uid=? AND state='live'",
                        (row["lease"], row["uid"])).rowcount:
                self._event(row["host"], "lease_expired", sid=row["sid"], lease_id=row["lease"],
                            unit_id=row["uid"], reason="walltime_exceeded")
                self._failure(row, "walltime_exceeded", True)
        for host, in self.sql("""SELECT host FROM workers WHERE seen<=? AND paused<=?
                               UNION SELECT host FROM pulls WHERE state='live' AND expiry<=?
                               UNION SELECT host FROM workers w WHERE (secret IS NULL OR seen IS NULL OR
                                   (challenge IS NULL AND json_extract(CAST(profile AS TEXT),'$.capability_tier')=?))
                                   AND EXISTS(SELECT 1 FROM jobs WHERE host=w.host AND movable=0
                                              AND failure IS NULL AND published=0)""",
                              (now - self.lease_s, now, now, Tier.QUARANTINED)).fetchall():
            self._release(host)
            # A fixed submission can arrive after this tick cleared the last heartbeat.
            self.sql("UPDATE workers SET seen=NULL WHERE host=? AND seen<=?", (host, now - self.lease_s))

    def _speed(self, profile):
        rate = self._one("SELECT count(*)/sum(elapsed) FROM units WHERE winner=? AND elapsed>0", profile.worker_id)[0]
        return (rate is not None, rate or min(profile.storage_tier_gbps, 10))

    def _hedge(self, row, primary, profile, available):
        if primary["host"] == profile.worker_id or primary["hedge"]:
            return False
        _, other = self._worker(primary["host"])
        elapsed = self.clock() - primary["start"]
        speed = self._speed(other)
        if (elapsed < row["walltime_s"] / 2 and self._speed(profile) <= speed and
                any(self._speed(p) > speed and self._fits(p, row["tier"], row["peak"], w["free"])
                    for w, p in available)):
            return False
        times = [r[0] for r in self.sql("""SELECT elapsed FROM units JOIN jobs USING(sid)
                                         WHERE grp=? AND failure IS NULL""", (row["grp"],))]
        completed = [t for t in times if t is not None]
        return len(completed) >= len(times) * self.ratio and (
            self.clock() - primary["start"] >= max(self.minimum, median(completed) * self.factor))

    @transaction
    def lease(self, host, max_units=1):
        check.integer(max_units, where="max_units", minimum=1)
        worker, profile = self._worker(host)
        self._expire()
        if not self._online(worker) or self._one("SELECT 1 FROM pulls WHERE host=? AND state='live'", host):
            return None
        owners = self.lease_owners()
        owner = owners.get(host)
        available = []
        for peer in self.sql("""SELECT * FROM workers w WHERE host!=? AND NOT EXISTS
                              (SELECT 1 FROM pulls p WHERE p.host=w.host AND state='live')""", (host,)):
            if self._online(peer) and peer["host"] not in owners:
                available.append((peer, WorkerProfile.parse(loads(peer["profile"]))))
        choices = []
        for row in self.sql("""SELECT sid,uid,grp,layer,op,tier,peak,sidecar,sidecar_bytes,queued_at,tentative,walltime_s,fail_count,
                                    j.node,j.host,j.movable,j.resources FROM units u JOIN jobs j USING(sid)
                             WHERE u.winner IS NULL AND j.failure IS NULL AND (j.movable OR j.host IN (?,?) OR tentative IS NOT NULL)
                             ORDER BY j.seq,u.rowid""", (host, POOL)):
            if host == row["tentative"] or owner and owner != row["node"]:
                continue
            req = loads(row["resources"])
            def fits(w, p):
                return (self._capacity(p, req) and p.worker_id != row["tentative"]
                        and self._fits(p, row["tier"], row["peak"], w["free"]))
            if not fits(worker, profile):
                continue
            if not row["movable"] and row["host"] == POOL and self._one(
                    "SELECT 1 FROM units WHERE sid=? AND (peak>? OR (tier=? AND ?!=?))",
                    row["sid"], worker["free"], Tier.TIER_A_FULL, profile.capability_tier, Tier.TIER_A_FULL):
                continue
            live = self.sql("SELECT * FROM pulls WHERE sid=? AND uid=? AND state='live'",
                            (row["sid"], row["uid"])).fetchall()
            if live and (len(live) != 1 or not self._hedge(row, live[0], profile, available)):
                continue
            if row["fail_count"] and (row["movable"] or row["tentative"]):
                failed = {r[0] for r in self.sql("SELECT host FROM unit_failures WHERE sid=? AND uid=?",
                                                 (row["sid"], row["uid"]))}
                if host in failed and any(p.worker_id not in failed and fits(w, p) for w, p in available):
                    continue
            def preference(w, p):
                return (row["sidecar"] in p.cached_sidecar_digests, w["affinity"] == row["layer"], self._speed(p))
            hit, affinity, speed = preference(worker, profile)
            if (row["sidecar"] and row["movable"] and not row["fail_count"] and not live and not row["tentative"]
                    and self.clock() - row["queued_at"] < self.hold and any(
                    fits(w, p) and preference(w, p) > (hit, affinity, speed) for w, p in available)):
                continue
            cost = row["sidecar_bytes"] if row["sidecar"] and not hit else 0
            rank = (not hit, not affinity, cost, row["host"] != host)
            choices.append((rank, (row["sid"], bool(live), row["layer"], row["op"]), row["uid"]))
        if not choices:
            return None
        choices.sort(key=lambda x: x[0])
        group = choices[0][1]
        sid, hedge, layer, _ = group
        selected = []
        for _, candidate, uid in choices:
            if candidate == group:
                raw = self._one("SELECT spec FROM units WHERE sid=? AND uid=?", sid, uid)[0]
                selected.append(WorkUnitSpec.parse(loads(raw)))
            if len(selected) == min(max_units, profile.max_batch_units):
                break
        now = self.clock()
        grant = LeaseGrant(secrets.token_hex(16), host, tuple(selected), now + self.lease_s, hedge,
                           self._one("SELECT walltime_s FROM jobs WHERE sid=?", sid)[0])
        self.sql("UPDATE jobs SET host=? WHERE sid=? AND host=? AND movable=0", (host, sid, POOL))
        for unit in selected:
            self.sql("INSERT INTO pulls VALUES(?,?,?,?,?,?,?,'live')",
                     (grant.lease_id, sid, unit.unit_id, host, now, grant.expires_at, hedge))
            if hedge:
                self._event(host, "hedges", unit_id=unit.unit_id)
        self.sql("UPDATE workers SET affinity=? WHERE host=?", (layer, host))
        return grant

    @transaction
    def yield_lease(self, notice):
        host = notice.worker_id
        self._worker(host)
        pull = self._one("""SELECT p.sid,p.uid FROM pulls p JOIN jobs USING(sid)
                          WHERE lease=? AND p.host=? AND state='live' ORDER BY p.rowid""",
                         notice.lease_id, host)
        check.require(pull, "stale yield")
        self._release(host, self.yield_failure)
        self.sql("UPDATE workers SET paused=?,seen=?,busy=1,yielded=1 WHERE host=?",
                 (self.clock() + self.pause, self.clock(), host))
        self._event(host, "yield_count", sid=pull["sid"], unit_id=pull["uid"], vram_released=notice.vram_released,
                    reason=notice.reason, lease_id=notice.lease_id)

    def _pull(self, receipt):
        pull = self._one("""SELECT p.*,u.spec,u.winner,u.tentative,u.tentative_score FROM pulls p
                         JOIN units u USING(sid,uid) WHERE lease=? AND p.host=? AND uid=?""",
                         receipt.lease_id, receipt.worker_id, receipt.unit_id)
        check.require(pull and pull["state"] in ("live", "won", "lost"), "stale or foreign lease")
        return pull

    @transaction
    def _snapshot(self, receipt):
        self._expire()
        row, _ = self._worker(receipt.worker_id)
        pull = self._pull(receipt)
        unit = WorkUnitSpec.parse(loads(pull["spec"]))
        peers = defaultdict(list)
        if not pull["tentative"] and not pull["winner"]:
            for worker, score in self.sql("SELECT winner,norm_score FROM units WHERE layer=? AND op=? AND winner!=?",
                                          (unit.layer_id, unit.operation, receipt.worker_id)):
                peers[worker].append(score)
        return row, pull, unit, [median(scores) for scores in peers.values()]

    def complete(self, receipt, raw, *, upload_s=None):
        row, pull, unit, peers = self._snapshot(receipt)
        verdict = None
        if not pull["winner"]:
            key, algorithm = _receipt_credentials(row)
            verdict = self.verifier.verify(unit, receipt, raw, key, algorithm=algorithm, peers=peers)
        result = self._commit(receipt, raw, verdict, upload_s)
        if result.accepted:
            try:
                self._publish_result(pull["sid"])
            except (ValueError, OSError):
                pass  # poll owns publication retries and terminal status.
        return result

    def _quarantine(self, host, reason):
        _, profile = self._worker(host, pending=True)
        self._release(host)
        self._set_profile(replace(profile, capability_tier=Tier.QUARANTINED))
        self._event(host, "failure_count", reason=reason)
        self._event(host, "quarantine_count")

    @transaction
    def _commit(self, receipt, raw, verdict, upload_s):
        host, lease = receipt.worker_id, receipt.lease_id
        _, profile = self._worker(host)
        self._expire()
        pull = self._pull(receipt)
        if pull["winner"]:
            if pull["state"] == "lost":
                self._event(host, "superseded", lease_id=lease)
            return VerificationVerdict(False, False, "superseded")
        identity = pull["sid"], receipt.unit_id
        if verdict.quarantine_worker:
            self._quarantine(host, verdict.reason)
            return verdict
        if not verdict.accepted and not verdict.cross_check_required:
            self._fail_job(pull["sid"], FailureClass.CONTRACT_FAILURE, verdict.reason)
            return verdict
        if verdict.cross_check_required and not pull["tentative"]:
            self.sql("UPDATE units SET tentative=?,tentative_score=? WHERE sid=? AND uid=?",
                     (host, verdict.distortion, *identity))
            self.sql("UPDATE pulls SET state='crosscheck' WHERE lease=? AND state='live'", (lease,))
            return verdict
        now = self.clock()
        artifact_store.publish_atomic(self.root / "outputs", raw, sha256=receipt.output_sha256)
        check.require(self.sql("""UPDATE units SET winner=?,score=?,norm_score=?,elapsed=?,output=?,receipt=?,
                              candidate=NULL WHERE sid=? AND uid=? AND winner IS NULL""",
                              (host, verdict.distortion, verdict.norm_score, now - pull["start"], receipt.output_sha256,
                               codec.encoded(asdict(receipt)), *identity)).rowcount == 1, "winner conflict")
        self.sql("""UPDATE pulls SET state=CASE WHEN lease=? THEN 'won' ELSE 'lost' END
                    WHERE sid=? AND uid=? AND state='live'""", (lease, *identity))
        self.sql("UPDATE pulls SET start=?,expiry=? WHERE lease=? AND state='live'", (now, now + self.lease_s, lease))
        self.sql("UPDATE workers SET seen=? WHERE host=?", (now, host))
        if pull["tentative"] and pull["tentative_score"] > verdict.distortion * 1.006 + 1e-6:
            self._quarantine(pull["tentative"], "independent cross-check")
        data = receipt.payload()
        del data["worker_id"]
        if upload_s is not None:
            data["upload_s"] = federated_number(upload_s)
        self._event(host, "completed", hedge=bool(pull["hedge"]), sid=pull["sid"], locality=profile.locality,
                    power_envelope_w=profile.power_envelope_w, encoder_backend=profile.encoder_backend, **data)
        return replace(verdict, accepted=True, reason="verified", cross_check_required=False)

    @transaction
    def _publish_result(self, sid):
        job = self._one("SELECT * FROM jobs WHERE sid=? AND published=0 AND failure IS NULL", sid)
        if not job or self._one("SELECT 1 FROM units WHERE sid=? AND winner IS NULL", sid):
            return
        if job["request_path"] or job["receipt_path"]:
            units = {}
            for uid, raw, score in self.sql("SELECT uid,receipt,score FROM units WHERE sid=? ORDER BY uid", (sid,)):
                receipt = loads(raw)
                units[uid] = {k: receipt[k] for k in ("worker_id", "output_sha256", "output_bytes", "bpp")}
                units[uid]["distortion"] = score
            doc = dict(key=job["node"], attempt=job["attempt"], request=job["request_digest"], units=units)
            manifest = codec.encoded(doc)
            if job["request_path"]:
                directory = Path(job["request_path"]).parent / str(job["attempt"])
                directory.mkdir(exist_ok=True)
                result = directory / "result"
                if not result.exists():
                    with tempfile.TemporaryDirectory(dir=directory) as tmp:
                        stage = Path(tmp)
                        for uid, item in units.items():
                            publish_atomic(stage, self.output(sid, uid), name=uid + ".leaf", sha256=item["output_sha256"])
                        publish_atomic(stage, manifest, name="manifest.json")
                        stage.chmod(0o555)
                        stage.rename(result)
                else:
                    for uid, item in units.items():
                        raw = read_document(result / (uid + ".leaf"), item["output_bytes"])[0]
                        check.require(bytes_sha256hex(raw) == item["output_sha256"], "recovered leaf changed")
                check.require(read_document(result / "manifest.json", 16 << 20)[0] == manifest, "manifest changed")
                tree = artifact_tree_sha256 if job["operation"] in ("package", "verify") else artifact_tree_fingerprint
                doc["tree"] = tree(result, sync=True)
                if len(codec.encoded(doc)) > 4096:
                    doc["units"] = {"manifest_sha256": bytes_sha256hex(manifest)}
                publish_atomic(directory, codec.encoded(doc), name="completion.json")
            if job["receipt_path"]:
                path = Path(job["receipt_path"])
                publish_atomic(path.parent, manifest, name=path.name)
        self.sql("UPDATE jobs SET published=1,finished_at=? WHERE sid=?", (self.clock(), sid))

    @transaction
    def output(self, sid, unit_id):
        row = self._one("SELECT output FROM units WHERE sid=? AND uid=? AND winner IS NOT NULL", sid, unit_id)
        check.require(row, "no committed output")
        if isinstance(row[0], bytes):  # A v1 database from before object storage.
            return row[0]
        raw = read_document(self.root / "outputs" / row[0], self.max_body_bytes)[0]
        check.require(bytes_sha256hex(raw) == row[0], "committed output changed")
        return raw


def _fed(sid):
    parts = sid.split("/")
    return len(parts) == 3 and parts[2].startswith("fed-")


class CompositeFleetBackend:
    def __init__(self, local: JobBackend, federated: FederatedPullBackend):
        self.local, self.federated = local, federated

    def host_capacity(self):
        local, fed = self.local.host_capacity(), self.federated.host_capacity()
        check.require(local.keys().isdisjoint(fed), "host collision")
        return {**local, **fed}

    def _route(self, hosts):
        caps = self.host_capacity()
        check.require(hosts and set(hosts) <= caps.keys(), "unknown host")
        overlap = set(hosts) & self.local.host_capacity().keys()
        check.require(not overlap or overlap == set(hosts), "mixed backend placement")
        return self.local if overlap else self.federated

    def check_worker(self, host, argv):
        return self._route((host,)).check_worker(host, argv)

    def check_shares(self, host):
        if host in self.local.host_capacity() and hasattr(self.local, "check_shares"):
            return self.local.check_shares(host)

    def map_checks(self, fn, items):
        return getattr(self.local, "map_checks", map)(fn, items)

    def attempt_evidence(self, record):
        if _fed(record.submission_id):
            return self.federated.attempt_evidence(record)
        if hasattr(self.local, "attempt_evidence"):
            return self.local.attempt_evidence(record)
        return {}

    def federated_events(self, *, after=None):
        return self.federated.federated_events(after=after)

    def wait(self, ids, timeout):
        local = [s for s in ids if not _fed(s)]
        fed = [s for s in ids if _fed(s)]
        if fed and any(not job.active for job in self.federated.poll(fed).values()):
            return True
        if local and hasattr(self.local, "wait"):
            return self.local.wait(local, min(timeout, 1) if fed else timeout)
        return False

    def _lookup(self, key, method):
        local = getattr(self.local, method, self.local.reconcile)(key)
        fed = self.federated.reconcile(key)
        check.require(not (local and fed), "ambiguous submission")
        return local or fed

    def reconcile(self, node_key):
        return self._lookup(node_key, "reconcile")

    def accounting_record(self, node_key):
        return self._lookup(node_key, "accounting_record")

    def attempts(self):
        return getattr(self.local, "attempts", set)() | self.federated.attempts()

    def lease_owners(self):
        self.host_capacity()
        return {**getattr(self.local, "lease_owners", dict)(), **self.federated.lease_owners()}

    def _native(self, spec, after):
        # Standalone Flux jobs can only load native afterok records.
        parents = [s for s in after if _fed(s)]
        if parents:
            check.require(tuple(s.split("/")[0] for s in after) == spec.after_keys and
                          all(s.state == JobState.SUCCEEDED for s in self.federated.poll(parents).values()),
                          "unverified parent")
            if not spec.operation:
                after = tuple(s for s in after if not _fed(s))
                spec = replace(spec, after_keys=tuple(s.split("/")[0] for s in after))
        return spec, after

    def submit(self, spec, *, after):
        req = spec.resource_req
        if req.placement in POOLS:
            hosts = (POOL,)
        elif req.placement.startswith("host:"):
            hosts = req.placement[5:].split(",")
        else:
            hosts = eligible_hosts_for(req, self.host_capacity())
        backend = self._route(hosts)
        prior = self.reconcile(spec.node_key)
        check.require(not prior or _fed(prior.submission_id or "") == (backend is self.federated),
                      "attempt changed backend")
        if backend is self.local:
            check.require(spec.argv[0] not in (SCHEMA, V2_SCHEMA), "pull batch on local host")
            spec, after = self._native(spec, after)
        return backend.submit(spec, after=after)

    def validate_record(self, spec, record, after):
        if _fed(record.submission_id):
            self.federated.validate_record(spec, record, after)
        elif hasattr(self.local, "validate_record"):
            spec, after = self._native(spec, after)
            self.local.validate_record(spec, record, after)

    def poll(self, ids):
        result = {}
        for backend in (self.local, self.federated):
            part = [s for s in ids if _fed(s) == (backend is self.federated)]
            if part:
                result.update(backend.poll(part))
        return result

    def acquire_exclusive_lease(self, host_or_pool, owner, ttl_s, *, count=1):
        hosts = getattr(host_or_pool, "hosts", ()) or tuple(h for h, c in self.host_capacity().items()
                                                         if host_or_pool in (h, *c.exclusive_pools))
        backend = self._route(hosts)
        kwargs = {} if count == 1 else {"count": count}
        return backend.acquire_exclusive_lease(host_or_pool, owner, ttl_s, **kwargs)

    def reclaim_expired_leases(self, *, protected=frozenset(), terminal=frozenset()):
        for backend in (self.local, self.federated):
            backend.reclaim_expired_leases(protected=protected, terminal=terminal)
        if getattr(self.federated, "v2", None) and self.federated.v2.send:
            self.federated.v2.reconcile_outbound()
