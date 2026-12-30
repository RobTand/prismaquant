"""Public worker enrollment. Only the worker signs enrollment and campaign consent."""

from collections import OrderedDict
from dataclasses import asdict, dataclass
from ipaddress import ip_address, ip_network
from math import ceil
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Lock
import time

from . import dag_federated_protocol as wire
from .dag_federated_protocol import WorkerRefused, check, codec
from .digests import bytes_sha256digest, length_framed_bytes_sha256


_ACCOUNT_MODES = ("BOINC_WEAK_KEY", "SCIENCE_UNITED")


def account_key_digest(mode, salt, credential):
    """Run on the account bridge. Send only the digest to the relay."""
    check.require(mode in _ACCOUNT_MODES and type(salt) is bytes and len(salt) >= 16
                  and type(credential) is bytes and credential, "invalid account input")
    return length_framed_bytes_sha256((mode.encode(), salt, credential), prefix=b"pq.enrollment.account.v2")


@dataclass(frozen=True)
class PowChallenge(wire._V2):
    challenge_id: str
    difficulty_bits: int
    issued_utc_s: int
    expires_utc_s: int
    client_bucket_hash: str

    def __post_init__(self):
        super().__post_init__()
        check.sha256(self.challenge_id, where="challenge")
        check.sha256(self.client_bucket_hash, where="client bucket")
        check.require(1 <= self.difficulty_bits <= 256 and 0 < self.expires_utc_s - self.issued_utc_s <= 300,
                      "invalid challenge")


@dataclass(frozen=True)
class PowSolution(wire._V2):
    challenge_id: str
    worker_public_key_hex: str
    nonce: str

    def __post_init__(self):
        super().__post_init__()
        check.sha256(self.challenge_id, where="challenge")
        check.sha256(self.worker_public_key_hex, where="worker public key")

    def solves(self, challenge):
        digest = bytes_sha256digest(self.canonical_bytes())
        return (self.challenge_id == challenge.challenge_id
                and int.from_bytes(digest, "big") < 1 << (256 - challenge.difficulty_bits))


@dataclass(frozen=True)
class EnrollmentRequest(wire._WorkerSignedV2):
    worker_public_key_hex: str
    trust_class: wire.TrustClass
    enrollment_mode: str
    consent: wire.VolunteerCampaignConsent
    account_key_digest_sha256: str | None = None
    pow_solution: PowSolution | None = None
    payload_type: str = "application/vnd.prismaquant.enrollment.v2+json"
    capability: wire.HardwareCapabilityRecord | None = None

    def __post_init__(self):
        # The protocol has no generic decoder for optional nested records.
        check.require(self.protocol == wire.PROTOCOL_V2 and self.payload_type == type(self).payload_type
                      and self.trust_class == wire.TrustClass.PUBLIC_VOLUNTEER, "public enrollment only")
        check.sha256(self.worker_public_key_hex, where="worker public key")
        if type(self.consent) is not wire.VolunteerCampaignConsent:
            object.__setattr__(self, "consent", wire.VolunteerCampaignConsent.parse(self.consent))
        if self.capability is not None:
            if type(self.capability) is not wire.HardwareCapabilityRecord:
                object.__setattr__(self, "capability", wire.HardwareCapabilityRecord.parse(self.capability))
            check.require(self.consent.worker_key_id == self.worker_key_id, "wrong capability owner")
        if self.enrollment_mode == "ANONYMOUS_POW":
            if type(self.pow_solution) is not PowSolution:
                object.__setattr__(self, "pow_solution", PowSolution.parse(self.pow_solution))
            check.require(self.account_key_digest_sha256 is None
                          and self.pow_solution.worker_public_key_hex == self.worker_public_key_hex,
                          "invalid anonymous enrollment")
        else:
            check.require(self.enrollment_mode in _ACCOUNT_MODES and self.pow_solution is None, "invalid account mode")
            check.sha256(self.account_key_digest_sha256, where="account digest")

    @classmethod
    def parse(cls, doc):
        # A legacy enrollment signs and hashes the document without this field.
        if check.mapping(doc, where="enrollment").get("capability") is None:
            doc = {k: v for k, v in doc.items() if k != "capability"}
        return super().parse(doc)

    def payload(self):
        doc = super().payload()
        if self.capability is None:
            del doc["capability"]
        return doc

    def canonical_bytes(self):
        return codec.encoded(dict(self.payload(), payload_type=self.payload_type, signature=self.signature))

    @property
    def worker_key_id(self):
        return wire.worker_key_id_from_public_key(bytes.fromhex(self.worker_public_key_hex))


@dataclass(frozen=True)
class CapabilityUpdateRequest(wire._WorkerSignedV2):
    """The worker signature binds the complete hardware record to its public key."""

    worker_public_key_hex: str
    capability: wire.HardwareCapabilityRecord
    updated_utc_s: int
    payload_type: str = "application/vnd.prismaquant.capability_update.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.sha256(self.worker_public_key_hex, where="worker public key")
        check.require(self.updated_utc_s > 0, "missing capability time")

    @property
    def worker_key_id(self):
        return wire.worker_key_id_from_public_key(bytes.fromhex(self.worker_public_key_hex))


class EnrollmentConflict(WorkerRefused):
    """The authenticated worker already has a registration."""


class EnrollmentRegistry:
    """Pin campaign bindings and (mode, digest, worker key ID) links from the account bridge."""

    def __init__(self, db_path=":memory:", *, bindings=(), account_links=(), clock=time.time,
                 difficulty_bits=18, challenge_ttl_s=180, enrollments_per_minute=60, max_open_challenges=4096):
        self.clock = clock
        self.bindings = {}
        for binding in bindings:
            check.require(type(binding) is wire.PublicCampaignBinding and binding.campaign_id not in self.bindings,
                          "invalid or duplicate campaign binding")
            self.bindings[binding.campaign_id] = binding
        self.account_links = frozenset(account_links)
        self.bits = check.integer(difficulty_bits, where="difficulty", minimum=1, maximum=256)
        self.ttl = check.integer(challenge_ttl_s, where="challenge TTL", minimum=1, maximum=300)
        self.rate = check.integer(enrollments_per_minute, where="enrollment rate", minimum=1)
        self.max_open_challenges = check.integer(max_open_challenges, where="challenge cap", minimum=1)
        self.path = db_path if db_path == ":memory:" else Path(db_path).resolve()
        check.require("storage_pool" not in Path(self.path).parts, "registry state must be local")
        self._lock = Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS challenges(id TEXT PRIMARY KEY, bits, issued, expires, bucket);
            CREATE INDEX IF NOT EXISTS expiry ON challenges(expires);
            CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY, public TEXT, mode, digest, enrolled);
            CREATE TABLE IF NOT EXISTS registrations(worker TEXT PRIMARY KEY, request_hash TEXT);
            CREATE INDEX IF NOT EXISTS recent_workers ON workers(enrolled);
            CREATE TABLE IF NOT EXISTS consents(worker, campaign, accepted, doc TEXT, PRIMARY KEY(worker,campaign));
            CREATE TABLE IF NOT EXISTS revoked(id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS capabilities(
                worker TEXT, sha256 TEXT, updated INTEGER, doc TEXT, PRIMARY KEY(worker,sha256));
        """)

    def close(self):
        self.db.close()

    def challenge(self, client_bucket):
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = int(self.clock())
            self.db.execute("DELETE FROM challenges WHERE expires<=?", (now,))
            open_count, = self.db.execute("SELECT count(*) FROM challenges").fetchone()
            if open_count >= self.max_open_challenges:
                raise WorkerRefused("challenge limit reached")
            recent, = self.db.execute("SELECT count(*) FROM workers WHERE enrolled>?", (now - 60,)).fetchone()
            bits = min(256, self.bits + ((recent + open_count) // self.rate).bit_length())
            identifier = secrets.token_hex(32)
            challenge = PowChallenge(identifier, bits, now, now + self.ttl, codec.sha256([identifier, client_bucket]))
            self.db.execute("INSERT INTO challenges VALUES(?,?,?,?,?)", tuple(asdict(challenge).values()))
            return challenge

    def _check_proof(self, solution, client_bucket, now, *, consume=False):
        sql = "DELETE FROM challenges WHERE id=? RETURNING *" if consume else "SELECT * FROM challenges WHERE id=?"
        row = self.db.execute(sql, (solution.challenge_id,)).fetchone()
        if not row:
            raise WorkerRefused("unknown or consumed challenge")
        challenge = PowChallenge(*row)
        if (not challenge.issued_utc_s <= now < challenge.expires_utc_s
                or challenge.client_bucket_hash != codec.sha256([solution.challenge_id, client_bucket])
                or not solution.solves(challenge)):
            raise WorkerRefused("invalid proof of work")

    def revoke_worker(self, worker_key_id):
        self._revoke(check.string(worker_key_id, where="worker", pattern=re.compile("wk-[0-9a-f]{32}")))

    def revoke_account(self, digest):
        self._revoke(check.sha256(digest, where="account digest"))

    def _revoke(self, identifier):
        with self._lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO revoked VALUES(?)", (identifier,))

    def _public(self, worker, *, active=True):
        row = self.db.execute("SELECT public,digest FROM workers WHERE id=?", (worker,)).fetchone()
        if active and self.db.execute("SELECT 1 FROM revoked WHERE id IN (?,?)", (worker, row and row[1])).fetchone():
            raise WorkerRefused("revoked worker or account")
        return row and (bytes.fromhex(row[0]) if isinstance(row[0], str) else row[0])

    def public_key(self, worker, *, active=True):
        with self._lock:
            return self._public(worker, active=active)

    def _check_consent(self, consent, worker, public):
        binding = self.bindings.get(consent.campaign_id)
        if (not public or not binding or consent.accepted_utc_s > self.clock()
                or not consent.covers(binding, worker, public)):
            raise WorkerRefused("invalid campaign consent")

    def register(self, record, client_bucket=None, *, enqueue=None):
        """Accept a signed enrollment or a new signed consent. Roll back on inbox overflow."""
        if type(record) is EnrollmentRequest:
            request, consent = record, record.consent
            public = bytes.fromhex(request.worker_public_key_hex)
            worker, digest = request.worker_key_id, request.account_key_digest_sha256
            if request.pow_solution:
                check.require(client_bucket is not None, "missing client bucket")
                fingerprint = codec.sha256([request.sha256, client_bucket])
                with self._lock:
                    # A lost response can cause an exact retry after the challenge was consumed.
                    if not self.db.execute("SELECT 1 FROM registrations WHERE worker=? AND request_hash=?",
                                           (worker, fingerprint)).fetchone():
                        self._check_proof(request.pow_solution, client_bucket, int(self.clock()))
            if not request.authentic(public):
                raise WorkerRefused("invalid enrollment signature")
            if digest and (request.enrollment_mode, digest, worker) not in self.account_links:
                raise WorkerRefused("unverified account link")
        else:
            check.require(type(record) is wire.VolunteerCampaignConsent, "expected signed consent")
            request, consent, worker = None, record, record.worker_key_id
            public = self.public_key(worker)
        self._check_consent(consent, worker, public)
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            current = self._public(worker)
            if request:
                if self.db.execute("SELECT 1 FROM revoked WHERE id=?", (digest,)).fetchone():
                    raise WorkerRefused("revoked account")
                if current:
                    raise EnrollmentConflict("duplicate enrollment")
                now = int(self.clock())
                if request.pow_solution:
                    self._check_proof(request.pow_solution, client_bucket, now, consume=True)
                    self.db.execute("INSERT INTO registrations VALUES(?,?)", (worker, fingerprint))
                self.db.execute("INSERT INTO workers VALUES(?,?,?,?,?)",
                                (worker, public.hex(), request.enrollment_mode, digest, now))
                if request.capability is not None:
                    self._store_capability(worker, request.capability, now)
            result = self.db.execute("""
                INSERT INTO consents VALUES(?,?,?,?) ON CONFLICT(worker,campaign) DO UPDATE
                SET accepted=excluded.accepted,doc=excluded.doc
                WHERE excluded.accepted>accepted OR excluded.doc=CAST(doc AS TEXT)
            """, (worker, consent.campaign_id, consent.accepted_utc_s, consent.canonical_bytes().decode()))
            if not result.rowcount:
                raise WorkerRefused("stale or conflicting consent")
            if enqueue:
                enqueue(worker)
        return worker

    def _store_capability(self, worker, capability, updated):
        self.db.execute("""
            INSERT INTO capabilities VALUES(?,?,?,?) ON CONFLICT(worker,sha256) DO UPDATE
            SET updated=excluded.updated WHERE excluded.updated>updated
        """, (worker, capability.sha256, updated, capability.canonical_bytes().decode()))

    def update_capability(self, record, *, enqueue=None):
        check.require(type(record) is CapabilityUpdateRequest, "expected signed capability update")
        worker = record.worker_key_id
        public = bytes.fromhex(record.worker_public_key_hex)
        if not record.authentic(public) or record.updated_utc_s > self.clock():
            raise WorkerRefused("invalid capability update")
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self._public(worker) != public:
                raise WorkerRefused("unknown capability owner")
            self._store_capability(worker, record.capability, record.updated_utc_s)
            if enqueue:
                enqueue(worker)
        return worker

    def latest_capability(self, worker_key_id):
        return self.capability(worker_key_id, None)

    def capability(self, worker_key_id, sha256):
        with self._lock:
            row = self.db.execute("""
                SELECT doc FROM capabilities WHERE worker=? AND (? IS NULL OR sha256=?)
                ORDER BY updated DESC, rowid DESC LIMIT 1
            """, (worker_key_id, sha256, sha256)).fetchone()
        return wire.HardwareCapabilityRecord.parse(wire.loads(row[0])) if row else None

    def require_start(self, request, binding):
        with self._lock:
            public = self._public(request.worker_key_id)
            row = self.db.execute("SELECT doc FROM consents WHERE worker=? AND campaign=?",
                                  (request.worker_key_id, binding.campaign_id)).fetchone()
        if not row or self.bindings.get(binding.campaign_id) != binding:
            raise WorkerRefused("missing campaign consent")
        consent = wire.VolunteerCampaignConsent.parse(wire.loads(row[0]))
        self._check_consent(consent, request.worker_key_id, public)
        if request.consent_sha256 != consent.sha256:
            raise WorkerRefused("wrong consent digest")


def client_address(scope, trust_proxy_headers=False):
    """Only trust a proxy that replaces the address and ASN headers."""
    client = scope.get("client")
    address, asn = client[0] if client else None, None
    if trust_proxy_headers:
        headers = {}
        for key, value in scope.get("headers", ()):
            name = key.lower()
            if name in (b"cf-connecting-ip", b"x-asn"):
                check.require(name not in headers, "duplicate proxy header")
                headers[name] = value.decode("ascii")
        address = headers.get(b"cf-connecting-ip", address)
        if b"x-asn" in headers:
            value = check.string(headers[b"x-asn"], where="ASN", pattern=re.compile(r"(?:AS)?[0-9]{1,10}", re.I))
            asn = int(value.upper().removeprefix("AS"))
            check.require(0 < asn < 2**32, "invalid ASN")
    check.require(type(address) is str and "%" not in address, "missing or scoped client address")
    ip = ip_address(address)
    return getattr(ip, "ipv4_mapped", None) or ip, asn


class EdgeRateLimiter:
    """Charge exact IP, network prefix and optional ASN together. Return the wait in seconds."""

    def __init__(self, *, per_ip=120, per_prefix=600, per_asn=6000, window_s=60, max_buckets=16384,
                 trust_proxy_headers=False, clock=time.monotonic):
        self.limits = tuple(check.integer(n, where="request limit", minimum=1) for n in (per_ip, per_prefix, per_asn))
        self.window = check.integer(window_s, where="window", minimum=1)
        self.max_buckets = check.integer(max_buckets, where="bucket cap", minimum=3)
        check.require(type(trust_proxy_headers) is bool, "invalid proxy policy")
        self.trust_proxy_headers, self.clock = trust_proxy_headers, clock
        self._buckets, self._lock = OrderedDict(), Lock()

    def retry_after(self, ip, asn=None):
        network = ip_network((ip, 24 if ip.version == 4 else 48), strict=False)
        keys = (ip, network) if asn is None else (ip, network, asn)
        with self._lock:
            now, delay, charges = self.clock(), 0, {}
            for key, limit in zip(keys, self.limits):
                capacity = limit * self.window
                last, credit = self._buckets.get(key, (now, capacity))
                credit = min(capacity, credit + (now - last) * limit) - self.window
                if credit < 0:
                    delay = max(delay, ceil(-credit / limit))
                charges[key] = (now, credit)
            if not delay:
                for key, value in charges.items():
                    self._buckets[key] = value
                    self._buckets.move_to_end(key)
                while len(self._buckets) > self.max_buckets:
                    self._buckets.popitem(last=False)
            return delay
