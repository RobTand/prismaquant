"""Deliver committed controller records to one HTTPS relay."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import fcntl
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
from .dag_federated_protocol import RelayPermanentError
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
                                        "status", "input", "contract", "time"),
                               "unknown relay publication")
            reply = self._post(kind, message)
            wire.check.require(isinstance(reply, dict) and reply.get("ref"), "missing publication reference")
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


class RelayPump:
    """Deliver one DAG campaign to a public volunteer or trusted remote fleet relay."""

    def __init__(self, controller, client, manifests, *, boinc_submitter=None):
        self.controller, self.client, self.store = controller, client, controller.staging_store
        self.manifests = {m.sha256: m for m in manifests}
        self.campaign_id, = {m.binding.campaign_id for m in self.manifests.values()}
        wire.check.require(client.queue in (wire.TrustClass.PUBLIC_VOLUNTEER, wire.TrustClass.TRUSTED_REMOTE_FLEET)
                           and self.store is not None
                           and client.mint.public_key == controller.public[client.queue] == self.store.public_key
                           and client.origin != getattr(self.store, "origin", None), "invalid relay binding")
        if client.queue == wire.TrustClass.PUBLIC_VOLUNTEER:
            controller.bind_relay(self.campaign_id, client.origin)
        else:
            wire.check.require(boinc_submitter is None, "BOINC requires the public volunteer queue")
        self.last_status = self.last_time = None
        self.failure = None
        self.boinc = None
        if boinc_submitter is not None:
            from .dag_boinc_adapter import outbound_sender

            self.boinc = outbound_sender(boinc_submitter, boinc_project_url=controller.project_url,
                controller_public_key=client.mint.public_key, clock=client.clock, relay_send=client.send)

    def _stage_inputs(self, manifest, generation):
        from .dag_federated_prep import public_metadata, sidecars_for_offer, stage_sidecars

        pins, expected = self.controller.publication(manifest)
        inputs, keys, contract = public_metadata(manifest, pins, self.store.config.max_single_upload_bytes)
        wire.check.require(keys == expected, "wrong staged sidecars")
        stage_sidecars(self.store, self.client.mint, inputs, sidecars_for_offer(keys, generation),
                       pins, int(self.client.clock()) + 300)
        return inputs, contract

    def send(self, queue, seq, kind, message):
        if queue != self.client.queue:
            return False
        if kind == "offer":
            manifest = wire.WorkManifestV2.parse(message["manifest"])
            wire.check.require(manifest.sha256 in self.manifests, "offer outside approved pilot")
            offer = message["offer"]
            if self.controller.clock() >= offer["offer_expires_utc_s"]:
                self.controller.sweep(manifest.sha256)
                return True
            try:
                inputs, contract = self._stage_inputs(manifest, offer["offer_generation"])
            except (R2MeterError, RelayPermanentError) as exc:
                if exc.status_code == 409:
                    self.controller.sweep(manifest.sha256, failed_offer_id=offer["offer_id"])
                    return True
                if isinstance(exc, R2MeterError) and exc.retryable:
                    raise ConnectionError("staging unavailable") from exc
                raise RelayPermanentError("staging refused sidecar", exc.status_code) from exc
            except (PermissionError, FileNotFoundError, NotADirectoryError) as exc:
                raise ValueError("invalid offer inputs") from exc
            self.client.publish_input(inputs.canonical_bytes())
            self.client.publish_contract(contract)
        if not self.client.send(queue, seq, kind, message):
            return False
        if self.boinc and kind in ("offer", "offer_cancel"):
            return self.boinc(queue, seq, kind, message)
        return True

    @staticmethod
    def _publish_latest(last, stamp, publish, record):
        if stamp <= (last or 0):
            return last
        try:
            publish(record)
        except RelayPermanentError as exc:
            if exc.status_code != 400:
                raise
            logging.warning("Relay skipped telemetry at %s: %s", stamp, exc)
        return stamp

    def publish_time(self):
        now = int(self.client.clock())
        self.last_time = self._publish_latest(self.last_time, now, self.client.publish_time, now)

    def publish_status(self):
        if self.client.queue != wire.TrustClass.PUBLIC_VOLUNTEER:
            return
        snapshot = self.controller.public_status(self.campaign_id, len(self.manifests))
        self.last_status = self._publish_latest(self.last_status, snapshot.as_of_utc_s,
                                                self.client.publish_status, snapshot)

    def tick(self, *, refresh_time=True):
        if refresh_time:
            self.publish_time()
        result = self.client.tick(self.controller, send=self.send, refresh_time=False,
                                  fetch_chunk=lambda key, token: self.store.access("GET", token))
        self.publish_status()
        return result

    def start(self, stack):
        from .io_spans import PeriodicSampler

        def schedule(action, interval, name):
            def run():
                try:
                    action()
                except OSError:
                    logging.warning("Retrying %s after a transport error", name)
                except Exception as exc:
                    self.failure = exc
                    return False

            services.enter_context(PeriodicSampler(run, interval_s=interval, name=name))

        with ExitStack() as services:
            queue = self.client.queue
            lock = ("relay-pump.lock" if queue == wire.TrustClass.PUBLIC_VOLUNTEER
                    else f"relay-pump-{queue.value.lower()}.lock")
            owner = services.enter_context((self.controller.state_dir / lock).open("a"))
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            schedule(self.publish_time, 15, "relay-time")
            schedule(lambda: self.client.flush_staging_ack(self.controller), 1, "staging-ack")
            schedule(lambda: self.tick(refresh_time=False), 2, "relay-pump")
            stack.enter_context(services.pop_all())
