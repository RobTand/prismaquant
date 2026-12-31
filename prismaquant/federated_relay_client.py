"""Deliver committed controller records to one HTTPS relay."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
import fcntl
from http.client import HTTPException
from itertools import islice
import logging
from pathlib import Path
import re
import secrets
import sqlite3
import ssl
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from . import dag_federated_protocol as wire
from .dag_federated_protocol import RelayPermanentError, check
from .staged_manifest import read_document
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


class RelayPump:
    """Deliver one DAG campaign to a public volunteer or trusted remote fleet relay."""

    def __init__(self, controller, client, manifests, *, boinc_submitter=None):
        self.controller, self.client, self.store = controller, client, controller.staging_store
        self.manifests = {m.sha256: m for m in manifests}
        self.campaign_id, = {m.binding.campaign_id for m in self.manifests.values()}
        wire.check.require(client.queue in (wire.TrustClass.PUBLIC_VOLUNTEER, wire.TrustClass.TRUSTED_REMOTE_FLEET)
                           and getattr(self.store, "origin", None)
                           and client.mint.public_key == controller.public[client.queue] == self.store.public_key
                           and client.origin != self.store.origin, "invalid relay binding")
        if client.queue != wire.TrustClass.PUBLIC_VOLUNTEER:
            wire.check.require(boinc_submitter is None, "BOINC requires the public volunteer queue")
        controller.bind_relay(self.campaign_id, client.origin, client.queue)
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


_CATALOG = "https://github.com/RobTand/prismaquant/releases/latest/download/deploy-catalog.json"


def _catalog_bytes(source, transport, timeout_s):
    limit = 1 << 20
    if not urlsplit(source).scheme:
        return read_document(Path(source).absolute(), limit)[0]
    if transport is None:
        opener = build_opener(_NoRedirect(), HTTPSHandler(context=ssl.create_default_context()))

        def transport(method, url, headers, body):
            try:
                return opener.open(Request(url, body, headers, method=method), timeout=timeout_s)
            except HTTPError as exc:
                return exc

    for _ in range(6):
        url = urlsplit(source)
        check.require(url.scheme == "https" and url.hostname and url.username is None and not url.fragment,
                      "expected HTTPS catalog URL")
        with closing(transport("GET", source, {"Accept-Encoding": "identity"}, None)) as response:
            if response.status in (301, 302, 303, 307, 308):
                location = {k.lower(): v for k, v in response.headers.items()}.get("location")
                source = urljoin(source, check.string(location, where="catalog redirect"))
                continue
            check.require(response.status == 200, f"catalog returned HTTP {response.status}")
            raw = response.read(limit + 1)
            check.require(len(raw) <= limit, "oversized deploy catalog")
            return raw
    raise ValueError("too many catalog redirects")


def load_deploy_catalog(source: str, *, transport=None, timeout_s=15) -> dict:
    doc = check.mapping(wire.loads(_catalog_bytes(str(source), transport, timeout_s)), where="deploy catalog")
    check.require(doc.get("schema") == "prismaquant.deploy.v1", "invalid deploy catalog schema")
    tag = check.string(doc.get("tag"), where="catalog tag")
    match = re.fullmatch(r"v([0-9]+\.[0-9]+\.[0-9]+)[a-zA-Z0-9.]*", tag)
    check.require(match, "invalid catalog tag")
    images = doc.get("images")
    check.require(type(images) is list and images, "missing catalog images")
    targets = {}
    for row in images:
        backend = check.mapping(row, where="catalog image").get("backend")
        if backend == "relay":
            continue
        platform = row.get("platform")
        check.require(backend in ("cuda", "rocm") and platform in ("linux/amd64", "linux/arm64"),
                      "invalid catalog worker target")
        target = f"{platform}:{backend}"
        digest = check.string(row.get("digest"), where="catalog digest", pattern=re.compile("sha256:[0-9a-f]{64}"))
        check.require(row.get("registry_ref") == f"ghcr.io/robtand/pq-worker-{backend}@{digest}",
                      "invalid or mutable catalog worker reference")
        check.require(target not in targets, "duplicate catalog target")
        targets[target] = digest.removeprefix("sha256:")
    check.require(targets, "no worker targets in catalog")
    return dict(tag=tag, version=match[1], targets=targets)


def verify_catalog_targets(catalog_info: dict, allowed: dict[str, tuple[str, ...]]):
    check.require(allowed, "specify --from-catalog or --allow-target for the live catalog")
    for target, digests in allowed.items():
        check.require(target in catalog_info["targets"], f"worker target {target} missing from live catalog")
        check.require(digests and all(d == catalog_info["targets"][target] for d in digests),
                      f"worker digest for {target} is not live in deploy catalog")


def _invalidate_args(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    command = parser.add_subparsers(required=True).add_parser("invalidate-runtime", allow_abbrev=False)
    command.add_argument("--state-dir", required=True, type=Path)
    command.add_argument("--relay-origin", required=True)
    command.add_argument("--controller-seed-file", required=True, type=Path)
    command.add_argument("--queue", choices=("PUBLIC_VOLUNTEER", "TRUSTED_REMOTE_FLEET"), default="PUBLIC_VOLUNTEER")
    command.add_argument("--catalog", default=_CATALOG)
    command.add_argument("--from-catalog", action="store_true")
    command.add_argument("--allow-target", action="append", default=[], metavar="TARGET=DIGEST")
    command.add_argument("--revoke-digest", action="append", default=[], metavar="DIGEST")
    command.add_argument("--min-client-version")
    command.add_argument("--min-manifest-issued-utc-s", type=int, default=0)
    command.add_argument("--invalidate-before-now", action="store_true")
    command.add_argument("--reason", required=True)
    command.add_argument("--allow-unlisted", action="store_true", help="Bypass live catalog checks in an emergency")
    return parser.parse_args(argv)


def run_invalidate_runtime(args, *, clock=time.time, transport=None, catalog_transport=None):
    from .dag_federated_backend import invalidate_runtime_db, local_state_dir

    if not isinstance(args, argparse.Namespace):
        args = _invalidate_args(args if args and args[0] == "invalidate-runtime" else ["invalidate-runtime", *args])
    cutoff = args.min_manifest_issued_utc_s
    check.require(not (args.invalidate_before_now and cutoff), "specify only one manifest cutoff")
    if args.allow_unlisted:
        check.require(args.allow_target or args.revoke_digest or cutoff > 0 or args.invalidate_before_now
                      or args.min_client_version, "missing emergency policy constraint")
    allowed, version = {}, args.min_client_version
    if args.from_catalog or not args.allow_unlisted:
        catalog = load_deploy_catalog(args.catalog, transport=catalog_transport)
        if args.from_catalog:
            allowed = {target: [digest] for target, digest in catalog["targets"].items()}
            version = catalog["version"] if version is None else version
    check.require(version is not None, "specify --min-client-version or --from-catalog")
    wire.parse_client_version(version)
    for entry in args.allow_target:
        target, _, digest = entry.partition("=")
        allowed.setdefault(target, []).append(check.sha256(digest.removeprefix("sha256:"), where="allowed digest"))
    if not args.allow_unlisted:
        verify_catalog_targets(catalog, allowed)
    revoked = [check.sha256(d.removeprefix("sha256:"), where="revoked digest") for d in args.revoke_digest]
    seed = read_document(Path(args.controller_seed_file).absolute(), 66)[0]
    if len(seed) != 32:
        check.require(re.fullmatch(rb"[0-9a-fA-F]{64}(?:\r?\n)?", seed), "invalid controller seed")
        seed = bytes.fromhex(seed.decode())
    client = RelayClient(args.relay_origin, seed, queue=args.queue, clock=clock, transport=transport)
    path = local_state_dir(args.state_dir) / "federated.db"
    check.require(path.is_file() and not path.is_symlink(), "expected existing federated.db")
    now = int(clock())
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
        result = invalidate_runtime_db(db, clock=lambda: now, queue=client.queue, signing_key=seed, ttl_s=120,
            min_client_version=version, allowed_worker_image_digests=allowed, revoked_worker_image_digests=revoked,
            min_manifest_issued_utc_s=now + 1 if args.invalidate_before_now else cutoff,
            reason=args.reason, relay_origin=client.origin)
        flushed = pending = 0
        for seq in result.pop("outbound_seqs"):
            row = db.execute("SELECT kind,message FROM v2_outbound WHERE seq=?", (seq,)).fetchone()
            if row:
                check.require(client.send(client.queue, seq, row[0], wire.loads(row[1])), "relay refused publication")
                if client.queue == wire.TrustClass.PUBLIC_VOLUNTEER and row[0] == "offer_cancel":
                    pending += 1
                    continue
                with db:
                    flushed += db.execute("DELETE FROM v2_outbound WHERE seq=?", (seq,)).rowcount
    del result["policy"]
    print(wire.codec.text(dict(result, queue=client.queue, flushed_outbound=flushed,
                               pending_boinc_cancellations=pending)))
    return 0


def main(argv=None):
    try:
        return run_invalidate_runtime(_invalidate_args(argv))
    except (ValueError, OSError, sqlite3.Error, HTTPException) as exc:
        print(f"Runtime invalidation failed. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
