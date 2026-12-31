"""V2 volunteer supervisor and BOINC offer entrypoint."""

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
import fcntl
from functools import partial
import os
from pathlib import Path
import secrets
import shutil
import signal
import stat
import subprocess
import sys
from threading import Event, Lock
import time
import xml.etree.ElementTree as ET

from . import dag_federated_protocol as wire
from . import pq_worker_sandbox as sandbox
from .artifact_store import publish_atomic
from .dag_federated_contracts import fed_is_v11_quarter_rate
from .dag_federated_enrollment import CapabilityUpdateRequest, EnrollmentConflict, EnrollmentRequest, PowSolution
from .dag_federated_protocol_v2 import MAX_RELAY_METADATA_BYTES
from .dag_federated_r2_meter import R2MeterError, verify_r2_capability_token
from .dag_federated_protocol import (
    TrustClass, VolunteerCampaignConsent, check, codec, ed25519_public_key, federated_number, loads,
)
from .pq_worker_daemon import (
    GpuSample, NvidiaSmiProbe, NvmlProbe, RocmSmiProbe, _MAX_POWER_WATTS, _MAX_TEMP_C,
    main as _v1_main,
)
from .staged_manifest import open_directory, open_regular, read_document, replace_private_file


_READY = Path("/tmp/pq-worker-ready")
_REAL_SLEEP = time.sleep


def solve_pow_challenge(challenge, worker_public_key_hex, *, max_attempts=1 << 24):
    for nonce in range(max_attempts):
        solution = PowSolution(challenge.challenge_id, worker_public_key_hex, f"{nonce:032x}")
        if solution.solves(challenge):
            return solution
    raise RuntimeError("proof of work attempt limit reached")


class _LeaseEnded(Exception):
    pass


class _InvalidLease(ValueError):
    pass


class _IncompatibleAttempt(ValueError):
    pass


def _sync_directory(path):
    directory = open_directory(path)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _initial_lease(doc):
    if check.mapping(doc, where="lease").get("transition") == wire.LeaseTransition.GRANT:
        return wire.ControllerSignedLeaseGrant.parse(doc)
    return wire.LeaseTransitionRecord.parse(doc)


@dataclass
class _Attempt:
    offer: wire.BoincWorkOfferRef | None
    manifest: wire.WorkManifestV2
    consent: wire.VolunteerCampaignConsent
    capability: wire.HardwareCapabilityRecord
    start_request: wire.SupervisorStartRequest | None = None
    grant: wire.LeaseTransitionRecord | None = None
    latest_lease: wire.LeaseTransitionRecord | None = None
    upload_tokens: dict = field(default_factory=dict)

    def save(self, path):
        replace_private_file(path, codec.encoded(dict(asdict(self),
            input_manifest_sha256=self.manifest.input_manifest_sha256,
            numeric_contract_sha256=self.manifest.computation.numeric_contract_sha256)))

    def post_start(self, worker):
        attachments = {}
        if worker.launcher.trust_class == TrustClass.TRUSTED_REMOTE_FLEET:
            attachments = dict(capability=asdict(self.capability), consent=asdict(self.consent))
        return worker.network.post("start", self.start_request, **attachments)

    @classmethod
    def load(cls, path, launcher, campaign):
        doc = loads(read_document(path, 7 * MAX_RELAY_METADATA_BYTES)[0])
        manifest = wire.WorkManifestV2.parse(doc["manifest"])
        check.require(manifest.authentic(launcher.controller_key)
                      and doc["input_manifest_sha256"] == manifest.input_manifest_sha256
                      and doc["numeric_contract_sha256"] == manifest.computation.numeric_contract_sha256,
                      "invalid saved manifest or inputs")
        saved = cls(wire.BoincWorkOfferRef.parse(doc["offer"]) if doc["offer"] else None, manifest,
                    wire.VolunteerCampaignConsent.parse(doc["consent"]),
                    wire.HardwareCapabilityRecord.parse(doc["capability"]),
                    wire.SupervisorStartRequest.parse(doc["start_request"]) if doc["start_request"] else None,
                    _initial_lease(doc["grant"]) if doc["grant"] else None,
                    wire.LeaseTransitionRecord.parse(doc["latest_lease"]) if doc["latest_lease"] else None,
                    check.mapping(doc["upload_tokens"], where="upload capabilities"))
        check.require(saved.consent.covers(manifest.binding, launcher.worker_id, launcher.worker_key), "invalid consent")
        if saved.start_request is not None:
            saved.start_request.require_valid_start(saved.offer, manifest, saved.consent, saved.capability,
                                                    launcher.worker_key, launcher.controller_key)
        if saved.grant is None:
            check.require(saved.start_request and not saved.latest_lease and not saved.upload_tokens, "invalid pending start")
        else:
            launcher.authorize(manifest, saved.consent, saved.grant, saved.offer, saved.grant.issued_utc_s)
            saved.validate_head(saved.grant, saved.latest_lease, launcher.controller_key)
        try:
            check.require(manifest.binding.campaign_id == campaign, "saved attempt belongs to another campaign")
            launcher.require_runtime(manifest)
            check.require(launcher.capability.gpu_isa == saved.capability.gpu_isa, "GPU ISA changed")
        except ValueError as exc:
            raise _IncompatibleAttempt(str(exc)) from exc
        return saved

    @staticmethod
    def validate_head(previous, head, key):
        check.require(head.authentic(key) and head.attempt_id == previous.attempt_id
                      and head.worker_key_id == previous.worker_key_id and head.trust_class == previous.trust_class
                      and head.manifest_sha256 == previous.manifest_sha256 and head.cell_id == previous.cell_id
                      and head.campaign_id == previous.campaign_id and head.upload_token_id == previous.upload_token_id
                      and head.boinc_offer_id_or_none == previous.boinc_offer_id_or_none
                      and head.expected_rate_bytes_map == previous.expected_rate_bytes_map
                      and (head.sha256 == previous.sha256 or head.transition_seq > previous.transition_seq
                           and head.issued_utc_s >= previous.issued_utc_s
                           and (head.transition_seq != previous.transition_seq + 1
                                or head.prev_lease_sha256_or_none == previous.sha256)), "invalid lease head")

    def refresh(self, worker, now, *, reporting=False):
        launcher = worker.launcher
        previous = self.latest_lease
        head = worker.network.fetch_lease_status(launcher.worker_id, previous.attempt_id, worker.signing_key,
                                                 issued_utc_s=now)
        if head is None:
            if now >= previous.expires_utc_s:
                raise _LeaseEnded
            raise ConnectionError("lease unavailable")
        self.validate_head(previous, head, launcher.controller_key)
        if head.transition not in (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW) or now >= head.expires_utc_s:
            raise _LeaseEnded
        if head.sha256 != previous.sha256:
            launcher.authorize(self.manifest, self.consent, head, self.offer, max(now, head.issued_utc_s))
            tokens = {}
            if (not reporting and self.start_request and head.boinc_offer_id_or_none
                    and now < self.offer.offer_expires_utc_s
                    and 0 <= now - self.start_request.requested_utc_s < wire.START_MAX_AGE_S // 2):
                try:
                    reply = self.post_start(worker)
                except wire.WorkerRefused as exc:
                    raise _LeaseEnded from exc
                if reply.get("lease") != asdict(head):
                    raise ConnectionError("lease changed during token refresh")
                tokens = check.mapping(reply.get("upload_tokens", {}), where="renewed capabilities")
            self.latest_lease, self.upload_tokens = head, tokens
            self.save(worker.active_path)
        return head

    def ensure_tokens(self, worker, needed, now):
        head = self.latest_lease

        def expiry(tokens):
            if not tokens or not needed <= tokens.keys():
                return 0
            until = head.expires_utc_s
            for label in needed:
                token = tokens[label]
                if not isinstance(token, str) or not token:
                    return 0
                if "." in token:
                    op = "PUT" if label in head.expected_rate_bytes_map else "GET"
                    try:
                        cap = verify_r2_capability_token(token, worker.launcher.controller_key, op, now=now)
                    except R2MeterError:
                        return 0
                    until = min(until, cap["expires_utc_s"])
            return until

        if until := expiry(self.upload_tokens):
            return until
        reply = worker.network.fetch_lease_tokens(head, worker.signing_key, issued_utc_s=now)
        if reply is None:
            try:
                tokens = worker.tokens(head) if worker.tokens else None
            except FileNotFoundError as exc:
                raise ConnectionError("missing meter capabilities") from exc
        else:
            if reply.get("lease") != asdict(head):
                raise ConnectionError("lease changed during token refresh")
            tokens = check.mapping(reply.get("upload_tokens"), where="renewed capabilities")
        if not (until := expiry(tokens)):
            raise ConnectionError("incomplete meter capabilities")
        self.upload_tokens = tokens
        self.save(worker.active_path)
        return until


class VolunteerSupervisorV2:
    """Execute one authorized expert with controller UTC and per-lease staging capabilities."""

    def __init__(self, launcher, network, signing_key, *, progress_dir, meter_tokens=None, stop_event=None, cache=None,
                 max_gpu_temp_c=_MAX_TEMP_C, max_power_watts=_MAX_POWER_WATTS, lease_poll_s=15):
        check.require(ed25519_public_key(signing_key) == launcher.worker_key, "wrong supervisor signing key")
        self.launcher, self.network, self.signing_key = launcher, network, signing_key
        self.progress, self.tokens = Path(progress_dir).absolute(), meter_tokens
        self.active_path = self.progress / "active-attempt.json"
        self._policy_lock = Lock()
        self.policy_epoch_path = self.progress.parent / "software-policy-epoch.json"
        self.lease_poll_s = federated_number(lease_poll_s, positive=True)
        self.stop = stop_event or Event()
        self.cache = cache
        self.max_gpu_temp_c, self.max_power_watts = max_gpu_temp_c, max_power_watts

    def _read_policy_epoch(self) -> tuple[int, str | None]:
        try:
            raw, _ = read_document(self.policy_epoch_path, MAX_RELAY_METADATA_BYTES)
        except FileNotFoundError:
            return 0, None
        doc = loads(raw)
        check.exact_mapping(doc, keys={"controller_public_key", "policy_epoch", "policy_sha256"},
                            where="software policy state")
        check.require(doc["controller_public_key"] == self.launcher.controller_key.hex(),
                      "software policy belongs to a different controller")
        epoch = check.integer(doc["policy_epoch"], where="policy_epoch", minimum=1, maximum=wire.MAX_SAFE_INTEGER)
        return epoch, check.sha256(doc["policy_sha256"], where="policy_sha256")

    def _write_policy_epoch(self, policy: wire.SoftwarePolicy):
        replace_private_file(self.policy_epoch_path, codec.encoded(dict(
            controller_public_key=self.launcher.controller_key.hex(), policy_epoch=policy.policy_epoch,
            policy_sha256=policy.sha256)))

    def check_software_policy(self, *, offer_issued_utc_s: int | None = None,
                              lease_issued_utc_s: int | None = None) -> wire.SoftwarePolicy | None:
        policy = self.network.fetch_software_policy(self.launcher.controller_key)
        with self._policy_lock:
            # BOINC slots can share the same private state across processes.
            directory = open_directory(self.policy_epoch_path.parent, create=True)
            try:
                fcntl.flock(directory, fcntl.LOCK_EX)
                epoch, digest = self._read_policy_epoch()
                if policy is None:
                    check.require(not epoch, "software policy missing after persisted policy_epoch")
                    return None
                check.require(type(policy) is wire.SoftwarePolicy and policy.authentic(self.launcher.controller_key),
                              "invalid software policy signature")
                check.require(policy.policy_epoch >= epoch, "software policy epoch rollback")
                if policy.policy_epoch == epoch:
                    check.require(policy.sha256 == digest, "conflicting software policy at persisted epoch")
                else:
                    self._write_policy_epoch(policy)
            finally:
                os.close(directory)
        if reason := policy.check_runtime(self.launcher.version, self.launcher.capability):
            raise sandbox.UpgradeRequired(f"{reason} (epoch={policy.policy_epoch}: {policy.reason})")
        if reason := policy.check_work_freshness(offer_issued_utc_s=offer_issued_utc_s,
                                                  lease_issued_utc_s=lease_issued_utc_s):
            raise sandbox.StaleAttempt(f"{reason} (epoch={policy.policy_epoch}: {policy.reason})")
        return policy

    def _discard_attempt(self, attempt):
        self.active_path.unlink(missing_ok=True)
        if attempt and attempt.grant:
            for name in (attempt.grant.attempt_id, attempt.grant.sha256):
                shutil.rmtree(self.progress / name, ignore_errors=True)
        for directory in {self.active_path.parent, self.progress}:
            if directory.is_dir():
                _sync_directory(directory)

    def _consent(self, binding, controller_utc_s):
        return VolunteerCampaignConsent(self.launcher.worker_id, binding.campaign_id, binding.campaign_leader_id,
            binding.public_source_hf_repo, binding.public_target_hf_repo, binding.upstream_open_license,
            controller_utc_s, self.max_gpu_temp_c, self.max_power_watts).signed(self.signing_key)

    def enroll(self, binding, *, mode="ANONYMOUS_POW", account_key_digest_sha256=None, controller_utc_s,
               max_pow_attempts=1 << 24):
        check.require(self.launcher.trust_class == TrustClass.PUBLIC_VOLUNTEER, "public enrollment only")
        check.require(type(self.launcher.capability) is wire.HardwareCapabilityRecord, "missing worker capability")
        consent = self._consent(binding, controller_utc_s)
        public, solution = self.launcher.worker_key.hex(), None
        if mode == "ANONYMOUS_POW":
            solution = solve_pow_challenge(self.network.request_enrollment_challenge(), public,
                                           max_attempts=max_pow_attempts)
        request = EnrollmentRequest(public, self.launcher.trust_class, mode, consent, account_key_digest_sha256,
                                    solution, capability=self.launcher.capability).signed(self.signing_key)
        return request, consent, self.network.post_enrollment("register", request)

    def submit_consent(self, binding, *, controller_utc_s):
        consent = self._consent(binding, controller_utc_s)
        return consent, self.network.post_enrollment("consent", consent)

    def _sleep(self, seconds):
        if seconds <= 0 or self.stop.is_set():
            return
        if self.launcher.sleep is _REAL_SLEEP:
            self.stop.wait(seconds)
        else:
            self.launcher.sleep(seconds)

    def _start(self, attempt, now):
        launcher, offer, manifest = self.launcher, attempt.offer, attempt.manifest
        check.require(type(offer) is wire.BoincWorkOfferRef, "missing start challenge")

        def wait(seconds):
            self._sleep(seconds)
            if self.stop.is_set():
                raise ConnectionError("start interrupted")

        def ensure_fresh_start(*, allow_expired=False):
            stamp = now()
            current = attempt.start_request
            if current is not None and 0 <= stamp - current.requested_utc_s < wire.START_MAX_AGE_S // 2:
                return
            if stamp < offer.offer_issued_utc_s:
                raise ConnectionError("offer not yet valid")
            if not allow_expired and stamp >= offer.offer_expires_utc_s:
                raise _LeaseEnded
            request = wire.SupervisorStartRequest(offer.offer_id, manifest.sha256, launcher.worker_id,
                attempt.consent.sha256, attempt.capability.sha256, stamp, secrets.token_hex(16)).signed(self.signing_key)
            request.require_valid_start(offer, manifest, attempt.consent, attempt.capability,
                                        launcher.worker_key, launcher.controller_key)
            attempt.start_request = request
            attempt.save(self.active_path)

        need_probe = attempt.start_request is not None
        delay = .25
        while need_probe or now() < offer.offer_expires_utc_s:
            if self.stop.is_set():
                raise ConnectionError("start interrupted")
            with suppress(ConnectionError):
                self.check_software_policy(offer_issued_utc_s=offer.offer_issued_utc_s)
            ensure_fresh_start(allow_expired=need_probe)
            try:
                reply = attempt.post_start(self)
            except wire.WorkerRefused as exc:
                raise _LeaseEnded from exc
            except ConnectionError as exc:
                remaining = offer.offer_expires_utc_s - now()
                if remaining <= 0:
                    raise
                need_probe = True
                wait(min(getattr(exc, "retry_after_s", None) or delay, remaining))
                delay = min(2., delay * 2)
                continue
            need_probe = False
            if "rejected" in reply:
                rejection = wire.StartRejection.parse(reply["rejected"])
                check.require(rejection.authentic(launcher.controller_key)
                              and rejection.worker_key_id == launcher.worker_id and rejection.offer_id == offer.offer_id
                              and rejection.manifest_sha256 == manifest.sha256, "invalid start rejection")
                raise _LeaseEnded
            if "lease" in reply:
                grant = _initial_lease(reply["lease"])
                expected = offer.offer_id if launcher.trust_class == TrustClass.PUBLIC_VOLUNTEER else None
                check.require(grant.authentic(launcher.controller_key) and grant.worker_key_id == launcher.worker_id
                              and grant.trust_class == launcher.trust_class and grant.manifest_sha256 == manifest.sha256
                              and grant.boinc_offer_id_or_none == expected, "wrong signed grant")
                if grant.transition not in (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW) or now() >= grant.expires_utc_s:
                    raise _LeaseEnded
                attempt.grant = attempt.latest_lease = grant
                attempt.upload_tokens = check.mapping(reply.get("upload_tokens", {}), where="upload capabilities")
                return
            wait(min(1, offer.offer_expires_utc_s - now()))
        raise _LeaseEnded

    def execute(self, manifest, inputs, consent, *, controller_utc_s, numeric_contract, offer=None, grant=None,
                recovered=None):
        """Resume the same attempt and rate journal across renewals and process restarts."""
        launcher = self.launcher
        clock = launcher.clock
        anchor = clock()
        check.integer(controller_utc_s, where="controller UTC", minimum=1)
        attempt = recovered or _Attempt(offer, manifest, consent, launcher.capability)

        def now():
            nonlocal controller_utc_s, anchor
            stamp = controller_utc_s + int(clock() - anchor)
            if attempt.start_request and attempt.latest_lease and stamp < attempt.latest_lease.issued_utc_s:
                controller_utc_s, anchor = attempt.latest_lease.issued_utc_s, clock()
                return controller_utc_s
            return stamp

        launcher.preflight(manifest, inputs, consent, numeric_contract)
        try:
            if attempt.grant is None:
                if grant is None:
                    self._start(attempt, now)
                else:
                    if isinstance(grant, dict):
                        reply = dict(grant)
                        attempt.upload_tokens = check.mapping(reply.pop("upload_tokens", {}), where="upload capabilities")
                        grant = _initial_lease(reply.get("lease", reply))
                    attempt.grant = attempt.latest_lease = grant
                launcher.authorize(manifest, consent, attempt.grant, offer, now())
                attempt.save(self.active_path)
            with ThreadPoolExecutor(1, thread_name_prefix="lease") as poller:
                result = self._run_attempt(attempt, inputs, numeric_contract, now, poller)
        except (sandbox.UpgradeRequired, sandbox.StaleAttempt):
            self._discard_attempt(attempt)
            raise
        except _LeaseEnded:
            result = None
        self.active_path.unlink(missing_ok=True)
        return result

    def _run_attempt(self, attempt, inputs, numeric_contract, now, poller):
        from .urtq_names import format_urtq_name, parse_urtq_format_name

        launcher, network = self.launcher, self.network
        worker, clock = launcher.worker_id, launcher.clock
        manifest, grant, consent = attempt.manifest, attempt.grant, attempt.consent
        journal = self.progress / grant.attempt_id
        previous = self.progress / grant.sha256
        if previous.is_dir() and not journal.exists():
            previous.rename(journal)
        rates = manifest.computation.candidate_rate_menu
        completed, needed = {}, set()
        token_expiry = None
        poll_lock = Lock()
        next_poll = clock()
        pending = None
        invalidation = None

        def refresh():
            nonlocal token_expiry, invalidation
            required = needed
            # After a failed refresh, keep the old tokens out of the next lease check.
            snapshot = replace(attempt, upload_tokens={} if token_expiry == 0 else attempt.upload_tokens)
            try:
                with suppress(ConnectionError):
                    self.check_software_policy(
                        offer_issued_utc_s=attempt.offer.offer_issued_utc_s if attempt.offer else None,
                        lease_issued_utc_s=snapshot.latest_lease.issued_utc_s)
                head = snapshot.refresh(self, now(), reporting=required is None)
                attempt.latest_lease = head
                if required:
                    token_expiry = 0
                    token_expiry = snapshot.ensure_tokens(self, required, now())
                attempt.upload_tokens = snapshot.upload_tokens
                return head
            except (sandbox.UpgradeRequired, sandbox.StaleAttempt) as exc:
                # Both the child watchdog and a running upload must stop.
                with poll_lock:
                    invalidation = exc
                raise
            except ValueError as exc:
                raise _InvalidLease(str(exc)) from exc

        def active(*, force=False, background=False):
            nonlocal pending, next_poll
            head = attempt.latest_lease
            if background and now() >= head.expires_utc_s:
                raise _LeaseEnded

            def poll_backoff():
                remaining = attempt.latest_lease.expires_utc_s - now()
                return clock() + min(self.lease_poll_s, max(1, remaining / 2))

            def settle(future, *, ignore_transient):
                nonlocal next_poll
                try:
                    return future.result()
                except ConnectionError:
                    if ignore_transient:
                        with poll_lock:
                            next_poll = max(next_poll, poll_backoff())
                        return None
                    raise

            while True:
                with poll_lock:
                    if invalidation:
                        raise invalidation
                    settled = None
                    if pending is not None and pending.done():
                        settled, pending = pending, None
                    in_flight = pending
                if settled is not None:
                    settle(settled, ignore_transient=background or force)
                    head = attempt.latest_lease
                    if background and now() >= head.expires_utc_s:
                        raise _LeaseEnded
                if in_flight is not None:
                    if background:
                        return attempt.latest_lease
                    try:
                        result = settle(in_flight, ignore_transient=force)
                    finally:
                        with poll_lock:
                            if pending is in_flight:
                                pending = None
                    if not force:
                        return result
                    head = attempt.latest_lease
                    continue
                due = (force or clock() >= next_poll or now() >= head.expires_utc_s
                       or (not background and token_expiry is not None and now() >= token_expiry))
                if not due:
                    return attempt.latest_lease
                with poll_lock:
                    if pending is not None:
                        continue
                    next_poll = poll_backoff()
                    future = pending = poller.submit(refresh)
                if background:
                    return attempt.latest_lease
                try:
                    return future.result()
                finally:
                    with poll_lock:
                        if pending is future:
                            pending = None

        def lease_remaining():
            left = attempt.latest_lease.expires_utc_s - now()
            if left <= 0:
                with suppress(ConnectionError):
                    active(force=True)
                left = attempt.latest_lease.expires_utc_s - now()
                if left <= 0:
                    raise _LeaseEnded
            return left

        def retry(operation, *args, attempts=None, interruptible=True):
            delay = .25
            while attempts != 0:
                try:
                    active()
                    return operation(*args)
                except wire.WorkerRefused:
                    # Cancellation can reach the relay between a status read and submission.
                    active(force=True)
                    raise
                except ConnectionError as exc:
                    if interruptible and self.stop.is_set():
                        raise CancelledError from exc
                    left = lease_remaining()
                    if attempts == 1:
                        raise
                    if attempts is not None:
                        attempts -= 1
                    until = clock() + (getattr(exc, "retry_after_s", None) or delay)
                    while (remaining := until - clock()) > 0:
                        self._sleep(min(remaining, left, self.lease_poll_s))
                        if self.stop.is_set():
                            if interruptible:
                                raise CancelledError from exc
                            # Make one last report attempt without spinning on a set stop event.
                            attempts = 1
                            break
                        with suppress(ConnectionError):
                            active()
                        left = lease_remaining()
                    delay = min(2., delay * 2)
            raise ConnectionError("transfer attempt limit reached")

        def staging():
            if self.stop.is_set():
                raise CancelledError
            active()

        def mark(path, suffix):
            target = path.rename(path.with_suffix(suffix))
            _sync_directory(journal)
            return target

        def submit(claim, path):
            active(force=True)
            retry(network.post, "claim", claim, attempts=3)
            mark(path, ".done")

        def record(claim):
            completed[parse_urtq_format_name(claim.upload.rate_label, allow_v11=True)] = claim
            network.accounting.progress(len(completed) / len(rates))

        def fetch(entry):
            def read():
                headers = {}
                if entry.gram_packing != wire.GramPacking.NONE:
                    headers["Authorization"] = "Bearer " + attempt.upload_tokens[entry.role]
                return network.fetch(entry, manifest.binding, headers=headers, active=staging)

            download = partial(retry, read, attempts=3)
            staging()
            if self.cache is None:
                return download()
            return _cached(self.cache, entry.sha256, entry.byte_size, download)

        def publish(upload, data):
            label = upload.rate_label
            upload.require_budget(grant.expected_rate_bytes_map)
            claim = wire.WorkerClaimEnvelope(worker, grant.sha256, manifest.software, upload).signed(self.signing_key)
            paths = [journal / f"{label}.put{i}" for i in range(4)]
            count = next((i for i in (3, 2, 1) if paths[i].exists()), 0)
            with poll_lock:
                if invalidation:
                    raise invalidation
                publish_atomic(journal, claim.canonical_bytes(), name=paths[count].name)

            def put():
                nonlocal count
                mark(paths[count], paths[count + 1].suffix)
                count += 1
                network.upload(attempt.upload_tokens[label], grant, upload, data)

            retry(put, attempts=3 - count)
            path = paths[count]
            submit(claim, mark(path, ".pending"))
            record(claim)

        active(force=True)
        try:
            for rate in rates:
                label = format_urtq_name(rate, allow_v11=True)
                path = journal / (label + ".pending")
                if not path.exists():
                    path = path.with_suffix(".done")
                if path.exists():
                    claim = wire.WorkerClaimEnvelope.parse(loads(read_document(path, MAX_RELAY_METADATA_BYTES)[0]))
                    claim.require_for(grant, manifest, launcher.worker_key)
                    check.require(claim.upload.rate_label == label, "wrong saved rate")
                    if path.suffix == ".pending":
                        submit(claim, path)
                    record(claim)
            remaining = tuple(rate for rate in rates if rate not in completed)
            if not remaining:
                return tuple(completed.values())
            needed = {format_urtq_name(rate, allow_v11=True) for rate in remaining}
            if any((journal / f"{label}.put3").exists() for label in needed):
                raise CancelledError
            needed.update(e.role for e in inputs.entries if e.gram_packing != wire.GramPacking.NONE)
            token_expiry = attempt.ensure_tokens(self, needed, now())
            result = launcher.run(manifest, inputs, consent, active(), numeric_contract=numeric_contract,
                                  offer=attempt.offer, controller_utc_s=now, active_lease=active,
                                  max_gpu_temp_c=self.max_gpu_temp_c, max_power_watts=self.max_power_watts,
                                  rates=remaining, fetch=fetch, publish=publish, stop=self.stop)
            if result is None:
                return tuple(completed[rate] for rate in rates)
            details = result.reason, result.requested, result.exited, result.released, tuple(completed)
            action = "yield"
        except CancelledError:
            stamp = clock()
            details = "HOST_YIELD", stamp, stamp, stamp, tuple(completed)
            action = "yield"
        except (ConnectionError, wire.WorkerRefused, _InvalidLease, sandbox.UpgradeRequired, sandbox.StaleAttempt):
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
            code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1
            details = type(exc).__name__, code, clock()
            action = "fail"
        needed = token_expiry = None
        cls = wire.LeaseYieldReport if action == "yield" else wire.LeaseFailureReportV2

        def send_report():
            head = active(force=True)
            report = cls(worker, head.sha256, head.attempt_id, *details).signed(self.signing_key)
            try:
                network.post(action, report)
            except wire.WorkerRefused:
                latest = active(force=True)
                if latest.sha256 == head.sha256:
                    raise
                report = cls(worker, latest.sha256, latest.attempt_id, *details).signed(self.signing_key)
                network.post(action, report)
            return report

        return retry(send_report, interruptible=False)


def _resolve_gpu_device_num(slot_dir):
    try:
        raw, _ = read_document(Path(slot_dir).absolute() / "init_data.xml", 256 << 10)
    except FileNotFoundError:
        pass
    else:
        check.require(b"<!DOCTYPE" not in raw and b"\0" not in raw, "invalid BOINC XML")
        try:
            devices = list(ET.fromstring(raw).iter("gpu_device_num"))
        except ET.ParseError as exc:
            raise ValueError("invalid BOINC XML") from exc
        if devices:
            check.require(len(devices) == 1 and not len(devices[0]), "ambiguous GPU assignment")
            return sandbox.parse_gpu_device_num(devices[0].text)
    return sandbox.parse_gpu_device_num(os.environ.get("GPU_DEVICE_NUM", "0"))


def _write_boinc_slot_file(slot, name, raw):
    check.require(name in ("result.json", "boinc_finish_called", "boinc_temporary_exit"), "invalid BOINC slot file")
    check.require(len(raw) <= 128, "oversized BOINC status")
    directory = open_directory(slot)
    temporary = ".boinc-" + secrets.token_hex(16)
    try:
        with suppress(FileNotFoundError):
            check.require(stat.S_ISREG(os.lstat(name, dir_fd=directory).st_mode), "invalid BOINC result file")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as output:
            try:
                output.write(raw)
                output.flush()
                os.fsync(fd)
                check.require(os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=directory)),
                              "BOINC result changed")
                os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                with suppress(FileNotFoundError):
                    if os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=directory)):
                        os.unlink(temporary, dir_fd=directory)
        os.fsync(directory)
    finally:
        os.close(directory)


def _boinc_advisory(slot, fraction=None):
    doc = ({"status": "advisory_completed"} if fraction is None else
           {"status": "advisory_running", "fraction_done": fraction})
    _write_boinc_slot_file(slot, "result.json", codec.encoded(doc) + b"\n")


def run_boinc_offer(bundle, api, stop, *, state=Path("/var/lib/prismaquant/volunteer")):
    """The slot supplies the offer and GPU assignment. The installed client owns private state."""
    from .dag_boinc_adapter import validate_boinc_workunit_is_data_only

    def document(name):
        return loads(read_document(state / name, 1 << 20)[0])

    offer, manifest = validate_boinc_workunit_is_data_only({"offer_bundle.json": bundle})
    config = document("client.json")
    controller = bytes.fromhex(config["controller_public_key"])
    check.require(offer.authentic(controller) and manifest.authentic(controller), "unsigned BOINC work")
    seed = read_document(state / "worker.seed", 32)[0]
    slot = bundle.absolute().parent
    device = _resolve_gpu_device_num(slot)
    cap = wire.HardwareCapabilityRecord.parse(config["devices"][str(device)])
    check.require(cap.gpu_isa.startswith("gfx") == (config["probe"] == "rocm-smi"), "wrong GPU probe")
    probe = {"nvml": NvmlProbe, "nvidia-smi": NvidiaSmiProbe, "rocm-smi": RocmSmiProbe}[config["probe"]](device)
    launcher = sandbox.SandboxLauncher(controller, ed25519_public_key(seed), cap, probe, gpu_device_num=device,
                               client_version=config["client_version"])
    accounting = sandbox.BoincAccountingHook(api, transfer_limit_bytes=config["transfer_limit_bytes"],
                                     advisory=partial(_boinc_advisory, slot))
    network = sandbox.OriginRedirectPolicy(config["controller_origin"], config["meter_origin"],
                                   hf_origins=config.get("hf_origins", sandbox.HF_ORIGINS), accounting=accounting)
    inputs = wire.ComputeInputManifestV2.parse(document(f"inputs/{manifest.input_manifest_sha256}.json"))
    consent = wire.VolunteerCampaignConsent.parse(document(f"consent/{manifest.binding.sha256}.json"))
    worker = VolunteerSupervisorV2(launcher, network, seed, progress_dir=state / "progress", stop_event=stop,
        max_gpu_temp_c=min(config.get("max_gpu_temp_c", _MAX_TEMP_C), consent.max_gpu_temp_c),
        max_power_watts=min(config.get("max_power_watts", _MAX_POWER_WATTS), consent.max_power_watts),
        meter_tokens=lambda lease: document(f"tokens/{lease.sha256}.json"))
    worker.active_path = worker.progress / f"device-{device}" / offer.offer_id / worker.active_path.name
    numeric = read_document(state / "contracts" / manifest.computation.numeric_contract_sha256, 16 << 20)[0]
    sample = document("controller_clock.json")
    check.require(sample["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "controller clock needs a new sample")
    accounting.progress(0.)
    # Legacy samples exclude suspend time. Never subtract timestamps from different clocks.
    elapsed = federated_number(launcher.clock() - sample["boottime_s"] if "boottime_s" in sample
                               else time.monotonic() - sample["monotonic_s"])
    try:
        saved = None
        if worker.active_path.exists():
            saved = _Attempt.load(worker.active_path, launcher, manifest.binding.campaign_id)
            check.require(saved.offer == offer and saved.manifest == manifest, "wrong saved BOINC offer")
            consent = saved.consent
        with suppress(ConnectionError):
            worker.check_software_policy(
                offer_issued_utc_s=offer.offer_issued_utc_s,
                lease_issued_utc_s=saved.latest_lease.issued_utc_s if saved and saved.latest_lease else None)
        result = worker.execute(manifest, inputs, consent, controller_utc_s=sample["utc_s"] + int(elapsed),
                                numeric_contract=numeric, offer=offer, recovered=saved)
    except sandbox.UpgradeRequired:
        worker._discard_attempt(saved)
        return wire.EX_UPGRADE_REQUIRED
    except sandbox.StaleAttempt:
        worker._discard_attempt(saved)
        return 1
    except ConnectionError:
        return 75
    if isinstance(result, tuple):
        _boinc_advisory(slot)
        return 0
    return 1 if result is None else result.exit_code


def load_v2_config(path=None):
    config = loads(read_document(Path(path).absolute(), 1 << 20)[0]) if path else {}
    for key in ("controller_origin", "meter_origin", "input_origin", "contract_origin", "controller_public_key",
                "trust_class", "campaign", "state_dir", "probe"):
        if value := os.getenv("PQ_WORKER_" + key.upper()):
            config[key] = value
    if (private := os.getenv("PQ_WORKER_ALLOW_PRIVATE_FLEET_ORIGINS")) is not None:
        config["allow_private_fleet_origins"] = loads(private)
    if policy := os.getenv("PQ_WORKER_CONSENT"):
        config["consent"] = loads(policy)
    if (menu := os.getenv("PQ_WORKER_RATE_MENU")) is not None:
        config["rate_menu"] = loads(menu)
    config["device"] = sandbox.parse_gpu_device_num(os.getenv("GPU_DEVICE_NUM", str(config.get("device", 0))))
    _check_worker_policy(config)
    return config


def _check_worker_policy(config):
    check.require(type(config.get("allow_private_fleet_origins", False)) is bool, "expected boolean allow_private_fleet_origins")
    trust = TrustClass(config.get("trust_class", TrustClass.PUBLIC_VOLUNTEER))
    check.require(trust in (TrustClass.PUBLIC_VOLUNTEER, TrustClass.TRUSTED_REMOTE_FLEET), "unsupported worker trust class")
    return trust


def open_worker_state(root, device=0):
    """Publish the complete seed once. Concurrent starts must use the same identity."""
    state = Path(root).absolute() / f"device-{check.integer(device, where='GPU', minimum=0, maximum=63)}"
    directory = open_directory(state, create=True)
    try:
        info = os.fstat(directory)
        check.require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "unsafe worker state")
        if not (state / "worker.seed").exists():
            temporary = ".seed-" + secrets.token_hex(16)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(secrets.token_bytes(32))
                    stream.flush()
                    os.fsync(fd)
                with suppress(FileExistsError):
                    os.link(temporary, "worker.seed", src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                os.unlink(temporary, dir_fd=directory)
            os.fsync(directory)
    finally:
        os.close(directory)
    with os.fdopen(open_regular(state / "worker.seed"), "rb") as stream:
        info = os.fstat(stream.fileno())
        seed = stream.read(33)
        check.require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600 and len(seed) == 32,
                      "unsafe worker seed")
    return state, seed


# Probe in a short-lived interpreter. The supervisor must not retain a CUDA context after a yield.
_PROBE = """import json, sys, torch
from prismaquant.pq_worker_daemon import _encoder
from prismaquant.urtq_encode_fast import ENCODER_ABI_V2, DeviceEncoderContext
device = int(sys.argv[1])
torch.cuda.set_device(device)
domain = _encoder("prismaquant.wire_producer_contract:encoder_qualified_gpu_arch")(device)
ctx = DeviceEncoderContext(torch.device("cuda", device))
supports_v11_quarter_rates = all(callable(getattr(ctx.backend, name, None)) for name in ENCODER_ABI_V2)
print(json.dumps(dict(domain, runtime=torch.version.hip or torch.version.cuda,
                      supports_v11_quarter_rates=supports_v11_quarter_rates)))
"""


def detect_capability(config):
    device = config["device"]
    rates = wire.validate_rate_menu(config.get("rate_menu", (1, 1.5, 2, 2.5, 3, 3.5)))
    domain = loads(subprocess.check_output([sys.executable, "-I", "-B", "-c", _PROBE, str(device)], timeout=90))
    check.require(domain["device"] == device, "wrong GPU device")
    check.require(not any(map(fed_is_v11_quarter_rate, rates)) or domain.get("supports_v11_quarter_rates") is True,
                  "encoder does not support v1.1 quarter rates")
    isa = domain["gpu_isa"]
    amd = isa.startswith("gfx")
    kind = config.get("probe", "rocm-smi" if amd else "nvml")
    check.require(amd == (kind == "rocm-smi"), "wrong GPU probe")
    try:
        probe = {"nvml": NvmlProbe, "nvidia-smi": NvidiaSmiProbe, "rocm-smi": RocmSmiProbe}[kind](device)
        sample = probe.sample()
    except Exception:
        if kind != "nvml" or "probe" in config:
            raise
        probe = NvidiaSmiProbe(device)
        sample = probe.sample()
    image = os.getenv("PQ_WORKER_IMAGE_DIGEST") or Path("/etc/pq-worker-image-digest").read_text().strip()
    cap = wire.HardwareCapabilityRecord("linux", os.uname().machine, isa, domain["runtime"], sample.driver_version,
        image.removeprefix("sha256:"), config.get("numerical_class", isa), tuple(config.get("shape_bounds", (8192, 4096))),
        rates, domain["vram_total_bytes"] / 2**30,
        domain["is_uma"], True, False, False, domain["host_spill_bytes"] / 2**30)
    return cap, probe


def preflight_worker(config):
    if os.getenv("PQ_REQUIRE_HOST_PID"):
        check.require(os.readlink("/proc/self/ns/pid") == "pid:[4026531836]", "host PID namespace required")
    subprocess.run(["/usr/bin/bwrap", "--unshare-all", "--proc", "/proc", "--ro-bind", "/usr", "/usr",
                    "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64", "--", "/usr/bin/true"],
                   check=True, timeout=10)
    return detect_capability(config)


def bootstrap_worker(config, stop=None):
    trust = _check_worker_policy(config)
    campaign = check.string(config.get("campaign"), where="campaign", pattern=wire._ID)
    policy = check.mapping(config.get("consent"), where="local consent")
    allowed = policy.get("campaigns")
    check.require(type(allowed) is list and campaign in allowed, "campaign lacks local consent")
    temp, power, limit = (check.integer(policy.get(k), where=k, minimum=1)
                          for k in ("max_gpu_temp_c", "max_power_watts", "transfer_limit_bytes"))
    controller = bytes.fromhex(config["controller_public_key"])
    network = sandbox.OriginRedirectPolicy(
        config["controller_origin"], config["meter_origin"],
        input_origin=config.get("input_origin"), contract_origin=config.get("contract_origin"),
        allow_private_fleet_origins=config.get("allow_private_fleet_origins", False),
        accounting=sandbox.BoincAccountingHook(transfer_limit_bytes=limit))
    cap, probe = preflight_worker(config)
    state, seed = open_worker_state(config.get("state_dir", "/var/lib/prismaquant/volunteer"), config["device"])
    launcher = sandbox.SandboxLauncher(controller, ed25519_public_key(seed), cap, probe,
                                       gpu_device_num=config["device"], trust_class=trust,
                                       client_version=os.getenv("PQ_CLIENT_VERSION", "1.0.0"))
    return VolunteerSupervisorV2(launcher, network, seed, progress_dir=state / "progress", stop_event=stop,
                                 cache=state / "cache", max_gpu_temp_c=temp, max_power_watts=power,
                                 lease_poll_s=config.get("lease_poll_s", 15))


def _controller_utc(worker):
    doc = worker.network.fetch_controller_time()
    domain = "application/vnd.prismaquant.controller-time.v2+json"
    utc = check.integer(doc["utc_s"], where="controller UTC", minimum=1)
    payload = codec.encoded(dict(protocol=wire.PROTOCOL_V2, utc_s=utc))
    check.require(doc["protocol"] == wire.PROTOCOL_V2 and doc["payload_type"] == domain
                  and wire.verify_dsse_ed25519(domain, payload, doc["signature"], worker.launcher.controller_key)
                  and abs(time.time() - utc) <= 300, "invalid or stale controller clock")
    return utc


def _cached(directory, digest, limit, fetch):
    try:
        raw = read_document(directory / digest, limit)[0]
    except FileNotFoundError:
        raw = bytes(fetch())
        check.require(len(raw) <= limit, "oversized input")
        publish_atomic(directory, raw, sha256=digest)
    check.require(wire.bytes_sha256hex(raw) == digest, "cached input mismatch")
    return raw


def _enroll(worker, binding, now):
    launcher = worker.launcher
    if launcher.trust_class == TrustClass.TRUSTED_REMOTE_FLEET:
        return worker._consent(binding, now)
    check.require(launcher.trust_class == TrustClass.PUBLIC_VOLUNTEER, "public enrollment only")
    identity = codec.sha256([worker.network.controller, launcher.controller_key.hex(), launcher.worker_id])
    state = worker.progress.parent / "enrolled"
    accepted = state / "consent"
    name = codec.sha256([launcher.worker_id, binding.campaign_id])
    try:
        saved = loads(read_document(accepted / name, MAX_RELAY_METADATA_BYTES)[0])
    except FileNotFoundError:
        check.require(not (state / identity).exists() or accepted.is_dir(), "missing original campaign consent")
        # Pin before the first network write, even if the acknowledgment is lost.
        consent = worker._consent(binding, now)
        saved = dict(binding=loads(binding.canonical_bytes()), consent=loads(consent.canonical_bytes()),
                     digest=consent.sha256, controller=launcher.controller_key.hex())
        publish_atomic(accepted, codec.encoded(saved), name=name)
    original = wire.VolunteerCampaignConsent.parse(saved["consent"])
    check.require(saved["controller"] == launcher.controller_key.hex() and saved["digest"] == original.sha256
                  and wire.PublicCampaignBinding.parse(saved["binding"]) == binding
                  and original.covers(binding, launcher.worker_id, launcher.worker_key), "campaign consent changed")

    def update():
        record = CapabilityUpdateRequest(launcher.worker_key.hex(), launcher.capability, now)
        worker.network.post_enrollment("capability", record.signed(worker.signing_key))
        return worker.submit_consent(binding, controller_utc_s=now)[0]

    if (state / identity).exists():
        return update()
    try:
        _, consent, _ = worker.enroll(binding, controller_utc_s=now)
    except EnrollmentConflict:
        consent = update()
    publish_atomic(state, launcher.worker_key, name=identity)
    return consent


def serve_v2(config, stop):
    _READY.unlink(missing_ok=True)
    worker = bootstrap_worker(config, stop)
    network, launcher = worker.network, worker.launcher
    cache = worker.cache
    campaign, cursor, consent, binding = config["campaign"], 0, None, None
    skipped = {}
    ready = ran_in_cycle = False
    saw_digest_mismatch = None

    def skip(offer):
        if offer is None:
            return
        skipped[offer.offer_id] = None
        if len(skipped) > 1024:
            del skipped[next(iter(skipped))]

    def run(offer, manifest, consent, **options):
        sha = manifest.input_manifest_sha256
        inputs = wire.ComputeInputManifestV2.parse(loads(_cached(cache, sha, 1 << 20,
            lambda: network.fetch_input_manifest(sha).canonical_bytes())))
        sha = manifest.computation.numeric_contract_sha256
        contract = _cached(cache, sha, 16 << 20, lambda: network.fetch_contract(sha))
        worker.execute(manifest, inputs, consent, controller_utc_s=_controller_utc(worker),
                       numeric_contract=contract, offer=offer, **options)
        skip(offer)

    def load_saved():
        if not worker.active_path.exists():
            return None
        try:
            return _Attempt.load(worker.active_path, launcher, campaign)
        except _IncompatibleAttempt:
            worker.active_path.unlink(missing_ok=True)
            return None

    while not stop.is_set():
        delay = 5
        saved = offer = None
        try:
            now = _controller_utc(worker)
            saved = load_saved()
            policy = worker.check_software_policy(
                offer_issued_utc_s=saved.offer.offer_issued_utc_s if saved and saved.offer else None,
                lease_issued_utc_s=saved.latest_lease.issued_utc_s if saved and saved.latest_lease else None)
            if policy and policy.allowed_worker_image_digests:
                saw_digest_mismatch = None
            if not ready:
                _READY.touch()
                ready = True
            if saved is not None:
                run(saved.offer, saved.manifest, saved.consent, recovered=saved)
                continue
            page = network.fetch_offers(campaign, cursor)
            for item in page["offers"]:
                if stop.is_set():
                    return 0
                offer = wire.BoincWorkOfferRef.parse(item["offer"])
                manifest = wire.WorkManifestV2.parse(item["manifest"])
                check.require(manifest.binding.campaign_id == campaign and manifest.authentic(launcher.controller_key),
                              "wrong campaign or controller")
                wire._require_offer(offer, offer.offer_id, manifest, launcher.controller_key)
                if offer.offer_id in skipped:
                    continue
                if now is None:
                    now = _controller_utc(worker)
                if not offer.offer_issued_utc_s <= now < offer.offer_expires_utc_s:
                    continue
                if policy and offer.offer_issued_utc_s < policy.min_manifest_issued_utc_s:
                    continue
                mismatch = launcher.software_mismatch_reason(manifest)
                if mismatch == sandbox.MIN_VERSION_MISMATCH:
                    raise sandbox.UpgradeRequired(mismatch)
                if mismatch:
                    if not policy or not policy.allowed_worker_image_digests:
                        saw_digest_mismatch = mismatch
                    continue
                try:
                    launcher.require_runtime(manifest)
                except (ValueError, wire.WorkerRefused):
                    continue
                if consent is None:
                    binding = manifest.binding
                    consent = _enroll(worker, binding, now)
                check.require(binding == manifest.binding and consent.covers(binding, launcher.worker_id, launcher.worker_key),
                              "campaign consent changed")
                run(offer, manifest, consent)
                ran_in_cycle = True
                now = None
            prior, cursor = cursor, page["next_cursor"] or 0
            if cursor > prior and page["offers"]:
                continue
            if not cursor:
                if saw_digest_mismatch and not ran_in_cycle:
                    raise sandbox.UpgradeRequired(saw_digest_mismatch)
                saw_digest_mismatch, ran_in_cycle = None, False
        except sandbox.StaleAttempt as exc:
            worker._discard_attempt(saved)
            skip(saved.offer if saved else offer)
            print(f"Discarded stale attempt. {exc}", file=sys.stderr)
            cursor, saw_digest_mismatch, ran_in_cycle = 0, None, False
            continue
        except sandbox.UpgradeRequired as exc:
            _READY.unlink(missing_ok=True)
            worker._discard_attempt(saved)
            print(f"Worker upgrade required. {exc}", file=sys.stderr)
            return wire.EX_UPGRADE_REQUIRED
        except (ValueError, wire.WorkerRefused):
            _READY.unlink(missing_ok=True)
            raise
        except ConnectionError as exc:
            print(f"Relay unavailable. {exc}", file=sys.stderr)
            delay = getattr(exc, "retry_after_s", None) or delay
        stop.wait(delay)
    return 0


def main():
    if "--boinc-offer" not in sys.argv[1:]:
        mode = os.getenv("PQ_WORKER_MODE")
        flags = {a.split("=")[0] for a in sys.argv[1:]}
        if mode == "v1":
            sys.argv[1:] = [a.replace("--v2-config", "--config", 1) if a.split("=")[0] == "--v2-config" else a
                            for a in sys.argv[1:]]
            return _v1_main()
        if flags & {"--config", "--run-child-spec", "--parent-pid", "--encoder"} or (
                mode != "v2" and not flags & {"--v2-config", "--preflight-only"}):
            return _v1_main()
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--v2-config", default=os.getenv("PQ_WORKER_CONFIG"))
        parser.add_argument("--preflight-only", action="store_true")
        args = parser.parse_args()
        config = load_v2_config(args.v2_config)
        if args.preflight_only:
            print(preflight_worker(config)[0].canonical_bytes().decode())
            return 0
        stop = Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        return serve_v2(config, stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("--boinc-offer", type=Path, required=True)
    args = parser.parse_args()
    check.require(sys.flags.isolated and sys.argv[1:] == ["--boinc-offer", str(args.boinc_offer)],
                  "expected the fixed signed BOINC launcher")
    try:
        import boinc_api
    except ImportError:
        boinc_api = None
    else:
        check.require(boinc_api.boinc_init() in (0, None), "BOINC initialization failed")

    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    slot = args.boinc_offer.absolute().parent
    code = run_boinc_offer(args.boinc_offer, boinc_api, stop)
    if code == 75:
        delay, reason = 60, "temporary network or GPU preemption"
        if boinc_api is not None:
            boinc_api.boinc_temporary_exit(delay, reason)
        else:
            _write_boinc_slot_file(slot, "boinc_temporary_exit", f"{delay}\n{reason}\n".encode())
        return 0
    if boinc_api is not None:
        boinc_api.boinc_finish(code)
    else:
        _write_boinc_slot_file(slot, "boinc_finish_called", f"{code}\n".encode())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
