"""Issue and verify signed object capabilities independently of the storage meter."""
import base64
import re
import time

from . import dag_federated_protocol as wire

_CAPABILITY = "application/vnd.prismaquant.r2-capability.v2+json"
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_MAX_INT = 2**53 - 1


class R2MeterError(ValueError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code

    @property
    def retryable(self):
        return self.status_code in (408, 410, 429) or self.status_code >= 500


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

