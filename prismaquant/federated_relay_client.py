"""Deliver committed controller records to one HTTPS relay."""

from dataclasses import asdict
from itertools import islice
import secrets
import ssl
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from . import dag_federated_protocol as wire
from .dag_federated_r2_meter import R2MeterError, R2MeteredTokenMint
from .dag_federated_relay import ControllerInput, ControllerTime, RELAY_POLL_TYPE


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class RelayClient:
    """Use transport(method, url, headers, body) to supply a file-like HTTP response."""

    def __init__(self, origin, controller_seed, *, transport=None, clock=time.time,
                 queue=wire.TrustClass.PUBLIC_VOLUNTEER, timeout_s=15):
        url = urlsplit(origin)
        wire.check.require(url.scheme == "https" and url.hostname and url.username is None
                           and url.path in ("", "/") and not url.query and not url.fragment, "expected HTTPS origin")
        self.origin, self.clock, self.queue = origin.rstrip("/"), clock, wire.TrustClass(queue)
        self._seed, self.mint = controller_seed, R2MeteredTokenMint(controller_seed)
        if transport is None:
            opener = build_opener(_NoRedirect(), HTTPSHandler(context=ssl.create_default_context()))

            def transport(method, url, headers, body):
                return opener.open(Request(url, body, headers, method=method), timeout=timeout_s)

        self.transport = transport

    def _post(self, kind, message):
        body = wire.codec.encoded(message)
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        try:
            response = self.transport("POST", self.origin + "/v2/controller/" + kind, headers, body)
        except HTTPError as exc:
            response = exc
        with response:
            if response.status == 410 and kind == "grant":
                raise R2MeterError(410, "expired grant")
            if response.status != 200:
                raise ConnectionError(f"relay {kind} returned HTTP {response.status}")
            raw = response.read((2 << 20) + 1)
        wire.check.require(len(raw) <= 2 << 20, "oversized relay response")
        return wire.loads(raw)

    def send(self, queue, seq, kind, message):
        """The outbox holds signed publications. Only polls need a new signature on replay."""
        if queue != self.queue:
            return False
        if kind == "ack":
            self.poll(message["ack"])
        else:
            wire.check.require(kind in ("offer", "grant", "cancel", "status", "input", "time"),
                               "unknown relay publication")
            reply = self._post(kind, message)
            wire.check.require(isinstance(reply, dict) and reply.get("ref"), "missing publication reference")
        return True

    def poll(self, ack=()):
        payload = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=int(self.clock()), nonce=secrets.token_hex(16),
                       ack=list(islice(ack, 65)))
        wire.check.require(len(payload["ack"]) <= 64, "too many acknowledgments")
        signature = wire.sign_dsse_ed25519(RELAY_POLL_TYPE, wire.codec.encoded(payload), self._seed)
        messages = self._post("poll", dict(payload, signature=signature))
        wire.check.require(type(messages) is list and len(messages) <= 64, "invalid relay page")
        return messages

    def publish_status(self, snapshot):
        if not snapshot.signature:
            snapshot = snapshot.signed(self._seed)
        return self.send(self.queue, None, "status", asdict(snapshot))

    def publish_input(self, manifest_bytes):
        wire.check.require(len(manifest_bytes) <= 1 << 20, "input manifest too large")
        manifest = wire.ComputeInputManifestV2.parse(wire.loads(manifest_bytes))
        wire.check.require(manifest.canonical_bytes() == manifest_bytes, "noncanonical input manifest")
        return self.send(self.queue, None, "input", asdict(ControllerInput(manifest).signed(self._seed)))

    def publish_time(self, utc_s):
        return self.send(self.queue, None, "time", asdict(ControllerTime(utc_s).signed(self._seed)))

    def collect_claim(self, controller, claim, *, fetch_chunk):
        """fetch_chunk(object_key, get_token) returns bytes or an iterable of chunks."""
        lease = controller.claim_lease(claim, self.queue)
        key = "/".join(("candidate", lease.campaign_id, lease.cell_id, lease.upload_token_id, claim.upload.rate_label))
        token = self.mint.authorize("GET", int(self.clock()) + 60, key)
        return controller.collect(lease, claim, fetch_chunk(key, token))

    def tick(self, controller, *, fetch_chunk=None, capability_lookup=None):
        wire.check.require(self.mint.public_key == controller.public[self.queue], "wrong controller key")
        controller.reconcile_outbound(self.send, batch_acks=True)
        result = controller.consume_relay_messages(self.poll(), queue=self.queue, capability_lookup=capability_lookup)
        result["collected"] = []
        if fetch_chunk:
            for claim in result["claims"]:
                try:
                    result["collected"].extend(self.collect_claim(controller, claim, fetch_chunk=fetch_chunk))
                except ConnectionError:
                    continue
                except ValueError as exc:
                    result["refused"].append(dict(id=claim.sha256, kind="claim", error=str(exc)))
        result["flushed"] = controller.reconcile_outbound(self.send, batch_acks=True)
        return result
