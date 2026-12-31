"""Deliver committed controller records to one HTTPS relay."""

import argparse
from contextlib import ExitStack, closing
import fcntl
from http.client import HTTPException
import logging
from pathlib import Path
import re
import sqlite3
import ssl
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPSHandler, Request, build_opener

from . import dag_federated_protocol as wire
from .federated_relay_transport import RelayClient, StagingClient, _NoRedirect
from .dag_federated_protocol import RelayPermanentError, check
from .staged_manifest import read_document
from .dag_federated_r2_meter import R2MeterError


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
            from .dag_boinc_offers import outbound_sender

            self.boinc = outbound_sender(boinc_submitter, boinc_project_url=controller.project_url,
                controller_public_key=client.mint.public_key, clock=client.clock, relay_send=client.send)

    def _stage_inputs(self, manifest, generation):
        from .dag_federated_sidecars import public_metadata, sidecars_for_offer, stage_sidecars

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
