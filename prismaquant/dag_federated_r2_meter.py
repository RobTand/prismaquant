"""Controller capabilities and the SQLite model of the global R2 Durable Object.

Send the capability as a Bearer token. PUT /v2/upload also requires Content-Length
and X-PQ-Wire-SHA256. Only the controller keeps the signing seed.
"""

import base64
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sqlite3
from threading import Lock
import time
from weakref import WeakValueDictionary

from . import dag_federated_protocol as wire
from .digests import IncrementalSha256

_CAPABILITY = "application/vnd.prismaquant.r2-capability.v2+json"
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_MAX_INT = 2**53 - 1
_DAY = 86400


class R2MeterError(ValueError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code

    @property
    def retryable(self):
        return self.status_code in (408, 410, 429) or self.status_code >= 500


@dataclass(frozen=True)
class R2SpendCeilingConfig:
    max_daily_upload_bytes: int = 1 << 40
    max_daily_class_a_ops: int = 250_000
    max_daily_class_b_ops: int = 1_000_000
    max_daily_spend_usd: Decimal = Decimal("5")
    max_single_upload_bytes: int = 100 * 1024 * 1024
    max_unreaped_staged_bytes: int = 256 << 30
    staging_ttl_s: int = _DAY
    max_upload_attempts: int = 3
    max_reads_per_object: int = 16
    max_campaign_daily_bytes: int = 64 << 30
    max_campaign_daily_class_a_ops: int = 50_000
    max_campaign_daily_spend_usd: Decimal = Decimal("1")

    # R2 Standard. Reserve the higher announced storage rate. DeleteObject is free.
    class_a_usd_per_million = Decimal("4.50")
    class_b_usd_per_million = Decimal("0.36")
    storage_usd_per_gb_month = Decimal("0.0185")

    def __post_init__(self):
        for name, value in vars(self).items():
            if not name.endswith("_spend_usd"):
                wire.check.integer(value, where=name, minimum=int(name in ("staging_ttl_s", "max_upload_attempts")),
                                   maximum=_MAX_INT)
                continue
            try:
                limit = Decimal(str(value))
            except InvalidOperation as exc:
                raise ValueError("invalid spend cap") from exc
            wire.check.require(limit.is_finite() and 0 <= limit <= _MAX_INT and limit.as_tuple().exponent >= -13,
                               "invalid spend cap")
            object.__setattr__(self, name, limit)

    def admit(self, uploaded, a, b, staged, peak, *, campaign=False):
        byte_cap = self.max_campaign_daily_bytes if campaign else self.max_daily_upload_bytes
        a_cap = self.max_campaign_daily_class_a_ops if campaign else self.max_daily_class_a_ops
        spend_cap = self.max_campaign_daily_spend_usd if campaign else self.max_daily_spend_usd
        # Multiply both sides by 30. Do not round the daily peak storage charge.
        ops = (a * self.class_a_usd_per_million + b * self.class_b_usd_per_million) / 10**6
        if (uploaded > byte_cap or a > a_cap
                or b > self.max_daily_class_b_ops or staged > self.max_unreaped_staged_bytes
                or 30 * ops + peak * self.storage_usd_per_gb_month / 10**9 > 30 * spend_cap):
            raise R2MeterError(429, "R2 ceiling exceeded")


def _upload_key(doc):
    wire.check.exact_mapping(doc, where="upload", keys=frozenset((
        "op", "kind", "upload_token_id", "rate_label", "campaign_id", "cell_id", "expected_byte_size", "expires_utc_s")))
    wire.check.require(doc["op"] == "PUT" and doc["kind"] in ("candidate", "sidecar"), "invalid upload")
    for name in ("campaign_id", "cell_id"):
        wire.check.string(doc[name], where=name, pattern=_ID)
    for name in ("expected_byte_size", "expires_utc_s"):
        wire.check.integer(doc[name], where=name, minimum=1, maximum=_MAX_INT)
    return wire.upload_consumption_key(doc["upload_token_id"], doc["rate_label"])


def _access_scope(op, expires_utc_s, object_key):
    wire.check.require(op in ("GET", "HEAD", "ACK", "LIST", "REAP") and type(object_key) is str
                       and object_key.isascii() and len(object_key) <= 512
                       and bool(object_key) == (op in ("GET", "HEAD", "ACK")), "invalid R2 operation")
    wire.check.integer(expires_utc_s, where="expiry", minimum=1, maximum=_MAX_INT)


def verify_r2_capability_token(token, public_key, op, *, now=None):
    """Verify the signed scope without opening the meter or reading a body."""
    try:
        if not isinstance(token, str) or not re.fullmatch(r"[\w-]{1,1919}\.[0-9a-f]{128}", token, re.ASCII):
            raise ValueError
        encoded, signature = token.split(".")
        raw = base64.urlsafe_b64decode(encoded + "===")
        if (base64.urlsafe_b64encode(raw).decode().rstrip("=") != encoded
                or not wire.verify_dsse_ed25519(_CAPABILITY, raw, signature, public_key)):
            raise ValueError
        doc = wire.loads(raw)
        if doc["op"] != op:
            raise ValueError
        if op == "PUT":
            _upload_key(doc)
        else:
            _access_scope(**doc)
    except (ValueError, TypeError, KeyError) as exc:
        raise R2MeterError(403, "invalid capability") from exc
    if (time.time() if now is None else now) >= doc["expires_utc_s"]:
        raise R2MeterError(410, "expired capability")
    return doc


class R2MeteredTokenMint:
    """Issue DSSE capabilities on the controller. Each rate gets a separate PUT."""

    def __init__(self, controller_seed):
        self.public_key = wire.ed25519_public_key(controller_seed)
        self._seed = controller_seed

    def _sign(self, doc):
        raw = wire.codec.encoded(doc)
        return (base64.urlsafe_b64encode(raw).decode().rstrip("=") + "."
                + wire.sign_dsse_ed25519(_CAPABILITY, raw, self._seed))

    def mint(self, *, upload_token_id, rate_label, campaign_id, cell_id, expected_byte_size, expires_utc_s,
             kind="candidate"):
        doc = dict(op="PUT", kind=kind, upload_token_id=upload_token_id, rate_label=rate_label,
                   campaign_id=campaign_id, cell_id=cell_id, expected_byte_size=expected_byte_size,
                   expires_utc_s=expires_utc_s)
        _upload_key(doc)
        return self._sign(doc)

    def for_lease(self, lease, rate_label):
        wire.check.require(lease.authentic(self.public_key) and lease.transition in ("GRANT", "RENEW"),
                           "invalid upload lease")
        return self.mint(upload_token_id=lease.upload_token_id, rate_label=rate_label, campaign_id=lease.campaign_id,
                         cell_id=lease.cell_id, expected_byte_size=lease.expected_rate_bytes_map[rate_label],
                         expires_utc_s=lease.expires_utc_s)

    def authorize(self, op, expires_utc_s, object_key=""):
        """Bind a read or controller operation to one key. LIST and REAP have no key."""
        _access_scope(op, expires_utc_s, object_key)
        return self._sign(dict(op=op, object_key=object_key, expires_utc_s=expires_utc_s))


class SQLiteReservationMeter:
    """Share reservation and accounting rules between staging backends."""

    # Connections to the same simulated authority share in-flight operations.
    _lock = Lock()
    _inflight = WeakValueDictionary()
    _busy_status = 409

    def __init__(self, config, controller_public_key, *, db_path=":memory:", clock=time.time, bucket=None):
        wire.check_ed25519_public_key(controller_public_key)
        self.config, self.public_key, self.clock = config, controller_public_key, clock
        self._bucket = {} if bucket is None else bucket
        self.r2_calls = Counter()
        self._readers = Counter()
        with self._lock:
            self._busy = set() if db_path == ":memory:" else self._inflight.setdefault(Path(db_path).resolve(), set())
        self.db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meter(id INTEGER PRIMARY KEY, day, uploaded, a, b, staged, peak);
            INSERT OR IGNORE INTO meter VALUES(1,-1,0,0,0,0,0);
            CREATE TABLE IF NOT EXISTS uploads(token TEXT, rate TEXT, key TEXT UNIQUE, size INTEGER,
                due INTEGER, state TEXT, PRIMARY KEY(token,rate));
            CREATE INDEX IF NOT EXISTS due_uploads ON uploads(due) WHERE due IS NOT NULL;
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='campaign_meter'").fetchone():
                self.db.execute("CREATE TABLE campaign_meter(id TEXT PRIMARY KEY, day, uploaded, a, b, staged, peak)")
                self.db.execute("""
                    INSERT INTO campaign_meter
                    SELECT substr(path,1,instr(path,'/')-1),-1,0,0,0,sum(size),sum(size)
                    FROM (SELECT substr(key,instr(key,'/')+1) AS path,size FROM uploads WHERE key IS NOT NULL)
                    GROUP BY 1
                """)
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(uploads)")}
            for name, spec in (("digest", "TEXT"), ("attempts", "INTEGER DEFAULT 1"),
                               ("receipt", "TEXT"), ("reads", "INTEGER DEFAULT 0")):
                if name not in columns:
                    self.db.execute(f"ALTER TABLE uploads ADD COLUMN {name} {spec}")

    @property
    def r2_put_calls(self):
        return self.r2_calls["PUT"]

    def close(self):
        self.db.close()

    def _charge(self, table, identifier, day, op, size, staged_delta):
        row = self.db.execute(f"SELECT day,uploaded,a,b,staged,peak FROM {table} WHERE id=?", (identifier,)).fetchone()
        old, uploaded, a, b, staged, peak = row or (-1, 0, 0, 0, 0, 0)
        if day < old:
            raise R2MeterError(503, "UTC clock moved backwards")
        if day > old:
            uploaded = a = b = 0
            peak = staged
        uploaded += size
        staged += staged_delta
        peak = max(peak, staged)
        a += op in ("PUT", "LIST")
        b += op in ("GET", "HEAD")
        self.config.admit(uploaded, a, b, staged, peak, campaign=table == "campaign_meter")
        self.db.execute(f"INSERT OR REPLACE INTO {table} VALUES(?,?,?,?,?,?,?)",
                        (identifier, day, uploaded, a, b, staged, peak))
        return a

    def _reserve(self, op, doc=None, *, key=None, digest=None, length=None):
        size = staged_delta = 0
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = int(self.clock())
            if op == "PUT":
                token, rate = _upload_key(doc)
                if now >= doc["expires_utc_s"]:
                    raise R2MeterError(410, "expired capability")
                size = doc["expected_byte_size"]
                if size > self.config.max_single_upload_bytes:
                    raise R2MeterError(413, "upload too large")
                key = "/".join((doc["kind"], doc["campaign_id"], doc["cell_id"], token, rate))
                row = self.db.execute("SELECT key,size,digest,state,attempts,receipt FROM uploads "
                                      "WHERE token=? AND rate=?", (token, rate)).fetchone()
                if row:
                    if key in self._busy:
                        raise R2MeterError(self._busy_status, "upload in progress")
                    if row[:3] != (key, size, digest) or length != size:
                        raise R2MeterError(409, "conflicting upload")
                    if row[3] in ("ready", "acked"):
                        return None, wire.loads(row[5])
                    if row[3] != "pending" or row[4] >= self.config.max_upload_attempts:
                        raise R2MeterError(409, "upload already consumed")
                else:
                    staged_delta = size
                if length != size:
                    raise R2MeterError(400, "Content-Length mismatch")
            elif op in ("GET", "HEAD"):
                if key in self._busy:
                    raise R2MeterError(self._busy_status, "object busy")
                row = self.db.execute("SELECT reads FROM uploads WHERE key=? AND state IN ('ready','acked')",
                                      (key,)).fetchone()
                if not row:
                    raise R2MeterError(404, "unknown object")
                if row[0] >= self.config.max_reads_per_object:
                    raise R2MeterError(429, "object read limit")
                self.db.execute("UPDATE uploads SET reads=reads+1 WHERE key=?", (key,))
            day = now // _DAY
            a = self._charge("meter", 1, day, op, size, staged_delta)
            if key is not None:
                self._charge("campaign_meter", key.split("/")[1], day, op, size, staged_delta)
            if op == "PUT":
                self.db.execute("INSERT INTO uploads(token,rate,key,size,due,state,digest) VALUES(?,?,?,?,?,'pending',?) "
                                "ON CONFLICT(token,rate) DO UPDATE SET attempts=attempts+1",
                                (token, rate, key, size, now + self.config.staging_ttl_s, digest))
                self._busy.add(key)
        self.r2_calls[op] += 1
        return key, dict(utc_day=day, class_a_ops=a)

    def _reclaim(self, key, size):
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            # A delete can finish after midnight. Carry the pre-delete peak into that day.
            day = int(self.clock()) // _DAY
            # Retain the consumption key after deletion and across UTC rollovers.
            removed = self.db.execute("UPDATE uploads SET state='gone',due=NULL,key=NULL WHERE key=? "
                                      "AND state IN ('pending','ready','acked')", (key,))
            if removed.rowcount > 0:
                for table, identifier in (("meter", 1), ("campaign_meter", key.split("/")[1])):
                    self.db.execute(f"UPDATE {table} SET day=?,uploaded=0,a=0,b=0,peak=staged WHERE id=? AND day<?",
                                    (day, identifier, day))
                    self.db.execute(f"UPDATE {table} SET staged=staged-? WHERE id=?", (size, identifier))


class DurableObjectMeterSimulator(SQLiteReservationMeter):
    """Model R2 with an in-memory bucket that can survive a simulated restart."""

    def access(self, op, token):
        """Simulate the authenticated read and reconciliation routes."""
        doc = verify_r2_capability_token(token, self.public_key, op, now=self.clock())
        if op == "LIST":
            return self.list()
        if op == "REAP":
            return R2StagingReaper(self).reap()
        if op not in ("GET", "HEAD", "ACK"):
            raise R2MeterError(403, "invalid operation")
        return {"GET": self.get, "HEAD": self.head, "ACK": R2StagingReaper(self).ack}[op](doc["object_key"])

    def put(self, token, body, *, content_length, wire_sha256):
        doc = verify_r2_capability_token(token, self.public_key, "PUT", now=self.clock())
        if type(content_length) is not int:
            raise R2MeterError(400, "Content-Length mismatch")
        wire.check.sha256(wire_sha256, where="wire_sha256")
        key, receipt = self._reserve("PUT", doc, digest=wire_sha256, length=content_length)
        if key is None:
            return receipt
        try:
            # Model R2's native PUT checksum. Keep the charge even for a failed stream.
            data, digest = bytearray(), IncrementalSha256()
            for chunk in (body,) if isinstance(body, bytes) else body:
                if len(data) + len(chunk) > content_length:
                    raise R2MeterError(400, "long upload")
                digest.update(chunk)
                data.extend(chunk)
            if len(data) != content_length or digest.hexdigest() != wire_sha256:
                raise R2MeterError(400, "upload integrity failure")
            self._bucket[key] = bytes(data)
            result = dict(object_key=key, byte_size=len(data), wire_sha256=wire_sha256, meter_receipt=receipt)
            with self._lock:
                self.db.execute("UPDATE uploads SET state='ready',receipt=? WHERE key=?", (wire.codec.text(result), key))
            return result
        finally:
            with self._lock:
                self._busy.remove(key)

    def _read(self, op, key):
        self._reserve(op, key=key)
        try:
            return self._bucket[key]
        except KeyError as exc:
            raise R2MeterError(404, "missing object") from exc

    def get(self, key):
        return self._read("GET", key)

    def head(self, key):
        return len(self._read("HEAD", key))

    def list(self):
        self._reserve("LIST")
        return sorted(self._bucket)

    def _delete(self, key, size):
        self.r2_calls["DELETE"] += 1
        self._bucket.pop(key, None)
        self._reclaim(key, size)


class R2StagingReaper:
    """Use the reservation index. Reclaim bytes only after a successful R2 delete."""

    def __init__(self, meter):
        self.meter = meter

    def ack(self, key):
        with self.meter._lock:
            updated = self.meter.db.execute("UPDATE uploads SET state='acked',due=0 WHERE key=? "
                                            "AND state IN ('ready','acked')", (key,))
            if not updated.rowcount:
                raise R2MeterError(409, "object is not ready")

    def reap(self, limit=100, *, object_key=None):
        meter = self.meter
        wire.check.integer(limit, where="reap limit", minimum=1, maximum=100)
        with meter._lock:
            keys = meter.db.execute("SELECT key,size FROM uploads WHERE due<=? AND (? IS NULL OR key=?) "
                                    "ORDER BY due,key LIMIT ?", (int(meter.clock()), object_key, object_key, limit)).fetchall()
        removed = []
        for key, size in keys:
            with meter._lock:
                if key in meter._busy or meter._readers[key] or not meter.db.execute("SELECT 1 FROM uploads WHERE key=?", (key,)).fetchone():
                    continue
                meter._busy.add(key)
            try:
                meter._delete(key, size)
                removed.append(key)
            finally:
                with meter._lock:
                    meter._busy.remove(key)
        return removed
