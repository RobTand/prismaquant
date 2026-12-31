"""Verify HTTPS requests and responses for the controller and staging service."""

from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPException
from itertools import islice
import logging
import secrets
import ssl
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from . import dag_federated_protocol as wire
from .dag_federated_protocol import RelayPermanentError, check
from .dag_federated_protocol_v2 import retry_after
from .dag_federated_r2_meter import R2MeterError, R2MeteredTokenMint, R2SpendCeilingConfig
from .dag_federated_relay import (
    ControllerContract, ControllerInput, ControllerTime, MAX_RELAY_METADATA_BYTES, OfferCancellation, RELAY_POLL_TYPE,
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class _HTTPS:
    """Use transport(method, url, headers, body) to supply a file-like HTTP response."""

    def __init__(self, origin, *, transport=None, clock=time.time, timeout_s=15):
        wire.check.string(origin, where="HTTPS origin")
        url = urlsplit(origin)
        wire.check.require(origin.isascii() and url.scheme == "https" and url.hostname and url.username is None
                           and not set(" %\\") & set(origin) and url.port != 0 and not url.netloc.endswith(":")
                           and url.path in ("", "/") and not url.query and not url.fragment, "expected HTTPS origin")
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname.rstrip(".")
        self.origin = "https://" + host + (f":{url.port}" if url.port not in (None, 443) else "")
        self.clock = clock
        if transport is None:
            opener = build_opener(_NoRedirect(), HTTPSHandler(context=ssl.create_default_context()))

            def transport(method, url, headers, body):
                return opener.open(Request(url, body, headers, method=method), timeout=timeout_s)

        self.transport = transport

    @contextmanager
    def _request(self, method, path, headers, body=None, expected=200):
        try:
            response = self.transport(method, self.origin + path, headers, body)
        except HTTPError as exc:
            response = exc
        except (OSError, HTTPException) as exc:
            raise ConnectionError("HTTPS request failed") from exc
        with response:
            status = response.status
            if status != expected:
                message = f"{path} returned HTTP {status}"
                if status == 410:
                    raise R2MeterError(status, message)
                if 400 <= status < 500 and status not in (408, 429):
                    raise RelayPermanentError(message, status)
                error = ConnectionError(message)
                error.retry_after_s = retry_after(getattr(response, "headers", {}).get("Retry-After"), self.clock())
                raise error
            try:
                yield response
            except HTTPException as exc:
                raise ConnectionError("incomplete HTTPS response") from exc


class StagingClient(_HTTPS):
    """Keep all bulk I/O on the separate, authenticated staging origin."""

    def __init__(self, origin, public_key, *, config=R2SpendCeilingConfig(), **options):
        super().__init__(origin, **options)
        self.public_key, self.config = public_key, config

    def put(self, token, body, *, content_length, wire_sha256):
        headers = {"Authorization": "Bearer " + token, "Content-Length": str(content_length),
                   "X-PQ-Wire-SHA256": wire_sha256, "Content-Type": "application/octet-stream"}
        with self._request("PUT", "/v2/upload", headers, body) as response:
            raw = response.read(MAX_RELAY_METADATA_BYTES + 1)
            wire.check.require(len(raw) <= MAX_RELAY_METADATA_BYTES, "oversized staging receipt")
            return wire.loads(raw)

    def access(self, op, token):
        headers = {"Authorization": "Bearer " + token}
        if op == "ACK":
            with self._request("POST", "/v2/ack", headers, b"", expected=204):
                return
        wire.check.require(op == "GET", "invalid collection operation")

        def chunks():
            with self._request("GET", "/v2/object", headers) as response:
                length = response.headers.get("Content-Length")
                if length is not None and not (length.isascii() and length.isdecimal() and len(length) <= 20):
                    raise ConnectionError("invalid staging Content-Length")
                remaining = int(length) if length is not None else None
                while chunk := response.read(256 << 10):
                    if remaining is not None:
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ConnectionError("staging download exceeds Content-Length")
                    yield chunk
                if remaining:
                    raise ConnectionError("incomplete staging download")

        return chunks()


class RelayClient(_HTTPS):
    def __init__(self, origin, controller_seed, *, queue=wire.TrustClass.PUBLIC_VOLUNTEER, **options):
        super().__init__(origin, **options)
        self.queue = wire.TrustClass(queue)
        self._seed, self.mint = controller_seed, R2MeteredTokenMint(controller_seed)

    def _post(self, kind, message):
        body = wire.codec.encoded(message)
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        limit = 64 * (MAX_RELAY_METADATA_BYTES + 256) if kind == "poll" else MAX_RELAY_METADATA_BYTES
        with self._request("POST", "/v2/controller/" + kind, headers, body) as response:
            raw = response.read(limit + 1)
        wire.check.require(len(raw) <= limit, "oversized relay response")
        return wire.loads(raw)

    def send(self, queue, seq, kind, message):
        """Sign polls and BOINC cancellation records at the controller transport boundary."""
        if queue != self.queue:
            return False
        if kind == "ack":
            self.poll(message["ack"])
        else:
            if kind == "offer_cancel":
                wire.check.exact_mapping(message, keys=frozenset(("kind", "offer_id", "workunit_name")), where=kind)
                message = asdict(OfferCancellation(**message).signed(self._seed))
            wire.check.require(kind in ("offer", "offer_cancel", "start_reject", "grant", "cancel",
                                        "status", "input", "contract", "time", "software"),
                               "unknown relay publication")
            reply = self._post(kind, message)
            wire.check.require(isinstance(reply, dict) and reply.get("ref"), "missing publication reference")
            if kind == "software":
                check.require(reply["ref"] == "policy", "wrong software policy reference")
            if kind in ("input", "contract"):
                digest = wire.codec.sha256(message["manifest" if kind == "input" else "contract"])
                wire.check.require(reply["ref"] == digest, "wrong publication reference")
        return True

    def poll(self, ack=()):
        payload = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=int(self.clock()), nonce=secrets.token_hex(16),
                       ack=list(islice(ack, 65)))
        wire.check.require(len(payload["ack"]) <= 64, "too many acknowledgments")
        signature = wire.sign_dsse_ed25519(RELAY_POLL_TYPE, wire.codec.encoded(payload), self._seed)
        messages = self._post("poll", dict(payload, signature=signature))
        wire.check.require(type(messages) is list and len(messages) <= 64, "invalid relay page")
        return messages

    def publish_software_policy(self, policy: wire.SoftwarePolicy):
        if not policy.signature:
            policy = policy.signed(self._seed)
        return self.send(self.queue, None, "software", asdict(policy))

    def publish_status(self, snapshot):
        if not snapshot.signature:
            snapshot = snapshot.signed(self._seed)
        return self.send(self.queue, None, "status", asdict(snapshot))

    def publish_input(self, manifest_bytes):
        wire.check.require(len(manifest_bytes) <= 1 << 20, "input manifest too large")
        manifest = wire.ComputeInputManifestV2.parse(wire.loads(manifest_bytes))
        wire.check.require(manifest.canonical_bytes() == manifest_bytes, "noncanonical input manifest")
        return self.send(self.queue, None, "input", asdict(ControllerInput(manifest).signed(self._seed)))

    def publish_contract(self, contract_bytes):
        wire.check.require(type(contract_bytes) is bytes and len(contract_bytes) <= 1 << 20, "invalid contract size")
        record = ControllerContract(wire.loads(contract_bytes))
        wire.check.require(wire.codec.encoded(record.contract) == contract_bytes, "noncanonical numeric contract")
        return self.send(self.queue, None, "contract", asdict(record.signed(self._seed)))

    def publish_time(self, utc_s):
        return self.send(self.queue, None, "time", asdict(ControllerTime(utc_s).signed(self._seed)))

    def _check_controller(self, controller):
        wire.check.require(self.mint.public_key == controller.public[self.queue], "wrong controller key")
        wire.check.require(controller.relay_origin in (None, self.origin), "wrong relay destination")

    def flush_staging_ack(self, controller):
        """Run one due ACK outside the inbox sampler and outside the database lock."""
        self._check_controller(controller)
        pending = controller.pending_staging_acks(self.queue, due_only=True)
        if not pending:
            return
        key, = pending
        try:
            controller.staging_store.access("ACK", self.mint.authorize("ACK", int(self.clock()) + 60, key))
        except OSError:
            return controller.retry_staging_ack(self.queue, key)
        except (R2MeterError, RelayPermanentError) as exc:
            if isinstance(exc, R2MeterError) and exc.retryable:
                return controller.retry_staging_ack(self.queue, key)
            logging.warning("Staging refused collection ACK: %s", exc)
        controller.staging_acked(self.queue, key)

    def collect_claim(self, controller, claim, *, fetch_chunk):
        """fetch_chunk(object_key, get_token) returns bytes or an iterable of chunks."""
        try:
            lease = controller.claim_lease(claim, self.queue)
        except ValueError:
            controller._ack_id(self.queue, claim.sha256)
            raise
        key = "/".join(("candidate", lease.campaign_id, lease.cell_id, lease.upload_token_id, claim.upload.rate_label))
        token = self.mint.authorize("GET", int(self.clock()) + 60, key)

        def chunks():
            data = fetch_chunk(key, token)
            yield from (data,) if isinstance(data, bytes) else data

        return controller.collect(lease, claim, chunks(),
                                  staging_key=key if controller.staging_store is not None else None)

    def tick(self, controller, *, fetch_chunk=None, capability_lookup=None, send=None, refresh_time=True):
        self._check_controller(controller)
        if refresh_time:
            self.publish_time(int(self.clock()))

        def flush(max_offers=0):
            return controller.reconcile_outbound(send or self.send, max_offers=max_offers)

        flush()
        result = controller.consume_relay_messages(self.poll(), queue=self.queue, capability_lookup=capability_lookup)
        result["collected"] = []
        if fetch_chunk and result["claims"]:
            flush()
            for claim in result["claims"]:
                try:
                    result["collected"].extend(self.collect_claim(controller, claim, fetch_chunk=fetch_chunk))
                except OSError:
                    continue
                except ValueError as exc:
                    result["refused"].append(dict(id=claim.sha256, kind="claim", error=str(exc)))
        result["flushed"] = flush(max_offers=1)
        return result
