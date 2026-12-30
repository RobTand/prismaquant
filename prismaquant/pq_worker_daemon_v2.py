"""V2 volunteer supervisor and BOINC offer entrypoint."""

import argparse
from contextlib import suppress
from functools import partial
import os
from pathlib import Path
import secrets
import signal
import stat
import subprocess
import sys
from threading import Event
import time
import xml.etree.ElementTree as ET

from . import dag_federated_protocol as wire
from .dag_federated_enrollment import EnrollmentRequest, PowSolution
from .dag_federated_protocol import (
    TrustClass, VolunteerCampaignConsent, check, codec, ed25519_public_key, federated_number, loads,
)
from .pq_worker_daemon import (
    GpuSample, NvidiaSmiProbe, NvmlProbe, RocmSmiProbe, _MAX_POWER_WATTS, _MAX_TEMP_C,
    main as _v1_main,
)
from .staged_manifest import open_directory, open_regular, read_document


def solve_pow_challenge(challenge, worker_public_key_hex, *, max_attempts=1 << 24):
    for nonce in range(max_attempts):
        solution = PowSolution(challenge.challenge_id, worker_public_key_hex, f"{nonce:032x}")
        if solution.solves(challenge):
            return solution
    raise RuntimeError("proof of work attempt limit reached")


class VolunteerSupervisorV2:
    """Execute one authorized expert. The controller supplies UTC and per-lease R2 capabilities."""

    def __init__(self, launcher, network, signing_key, *, progress_dir, meter_tokens=None, stop_event=None,
                 max_gpu_temp_c=_MAX_TEMP_C, max_power_watts=_MAX_POWER_WATTS):
        check.require(ed25519_public_key(signing_key) == launcher.worker_key, "wrong supervisor signing key")
        self.launcher, self.network, self.signing_key = launcher, network, signing_key
        self.progress, self.tokens = Path(progress_dir).absolute(), meter_tokens
        self.stop = stop_event or Event()
        self.max_gpu_temp_c, self.max_power_watts = max_gpu_temp_c, max_power_watts

    def _consent(self, binding, controller_utc_s):
        return VolunteerCampaignConsent(self.launcher.worker_id, binding.campaign_id, binding.campaign_leader_id,
            binding.public_source_hf_repo, binding.public_target_hf_repo, binding.upstream_open_license,
            controller_utc_s, self.max_gpu_temp_c, self.max_power_watts).signed(self.signing_key)

    def enroll(self, binding, *, mode="ANONYMOUS_POW", account_key_digest_sha256=None, controller_utc_s,
               max_pow_attempts=1 << 24):
        consent = self._consent(binding, controller_utc_s)
        public, solution = self.launcher.worker_key.hex(), None
        if mode == "ANONYMOUS_POW":
            solution = solve_pow_challenge(self.network.request_enrollment_challenge(), public,
                                           max_attempts=max_pow_attempts)
        request = EnrollmentRequest(public, TrustClass.PUBLIC_VOLUNTEER, mode, consent,
                                    account_key_digest_sha256, solution).signed(self.signing_key)
        return request, consent, self.network.post_enrollment("register", request)

    def submit_consent(self, binding, *, controller_utc_s):
        consent = self._consent(binding, controller_utc_s)
        return consent, self.network.post_enrollment("consent", consent)

    def execute(self, manifest, inputs, consent, *, controller_utc_s, numeric_contract, offer=None, grant=None):
        """Use a fresh controller clock sample. Resume only with the same active signed grant."""
        from concurrent.futures import CancelledError

        from .artifact_store import publish_atomic
        from .urtq_names import format_urtq_name, parse_urtq_format_name

        launcher, network = self.launcher, self.network
        worker, clock = launcher.worker_id, launcher.clock
        anchor = clock()
        check.integer(controller_utc_s, where="controller UTC", minimum=1)

        def now():
            return controller_utc_s + int(clock() - anchor)

        def retry(deadline, operation, *args, attempts=None, **kwargs):
            delay = .25
            while attempts != 0 and now() < deadline:
                try:
                    return operation(*args, **kwargs)
                except ConnectionError:
                    remaining = deadline - now()
                    if attempts == 1 or remaining <= 0:
                        raise
                    if attempts is not None:
                        attempts -= 1
                    launcher.sleep(min(delay, remaining))
                    delay = min(2., delay * 2)
            raise ConnectionError("transfer deadline or attempt limit reached")

        launcher.preflight(manifest, inputs, consent, numeric_contract)
        tokens = {}
        if grant is None:
            check.require(type(offer) is wire.BoincWorkOfferRef, "missing start challenge")
            request = None

            def post_start():
                nonlocal request
                stamp = now()
                # Leave half of the relay window for transit and clock skew.
                if request is None or stamp - request.requested_utc_s >= wire.START_MAX_AGE_S // 2:
                    request = wire.SupervisorStartRequest(offer.offer_id, manifest.sha256, worker, consent.sha256,
                        launcher.capability.sha256, stamp, secrets.token_hex(16)).signed(self.signing_key)
                    request.require_valid_start(offer, manifest, consent, launcher.capability,
                                                launcher.worker_key, launcher.controller_key)
                return network.post("start", request)

            while True:
                check.require(offer.offer_issued_utc_s <= now() < offer.offer_expires_utc_s, "inactive offer")
                reply = retry(offer.offer_expires_utc_s, post_start)
                if "lease" in reply:
                    grant = reply
                    break
                if self.stop.is_set():
                    return None
                launcher.sleep(1)
        from_relay = isinstance(grant, dict)
        if from_relay:
            reply = dict(grant)
            tokens = check.mapping(reply.pop("upload_tokens", {}), where="upload capabilities")
            grant = wire.ControllerSignedLeaseGrant.parse(reply.get("lease", reply))
            check.require(grant.authentic(launcher.controller_key), "controller signature")
            controller_utc_s, anchor = max(now(), grant.issued_utc_s), clock()
        check.require(type(grant) is wire.ControllerSignedLeaseGrant, "expected signed grant")
        journal = self.progress / grant.sha256
        rates = manifest.computation.candidate_rate_menu
        completed = {}

        def staging():
            if self.stop.is_set():
                raise CancelledError
            check.require(now() < grant.expires_utc_s, "lease expired")

        def submit(claim, path):
            retry(grant.expires_utc_s, network.post, "claim", claim)
            path.rename(path.with_suffix(".done"))

        def record(claim):
            completed[parse_urtq_format_name(claim.upload.rate_label)] = claim
            network.accounting.progress(len(completed) / len(rates))

        def fetch(entry):
            headers = {}
            if entry.gram_packing != wire.GramPacking.NONE:
                headers["Authorization"] = "Bearer " + tokens[entry.role]
            return retry(grant.expires_utc_s, network.fetch, entry, manifest.binding,
                         headers=headers, active=staging, attempts=3)

        def publish(upload, data):
            label = upload.rate_label
            upload.require_budget(grant.expected_rate_bytes_map)
            claim = wire.WorkerClaimEnvelope(worker, grant.sha256, manifest.software, upload).signed(self.signing_key)
            # Keep the attempt count across restarts. Only a verified receipt permits a claim.
            paths = [journal / f"{label}.put{i}" for i in range(4)]
            attempt = next((i for i in (3, 2, 1) if paths[i].exists()), 0)
            publish_atomic(journal, claim.canonical_bytes(), name=paths[attempt].name)

            def put():
                nonlocal attempt
                paths[attempt].rename(paths[attempt + 1])
                attempt += 1
                network.upload(tokens[label], grant, upload, data)

            retry(grant.expires_utc_s, put, attempts=3 - attempt)
            path = paths[attempt]
            submit(claim, path.rename(path.with_suffix(".pending")))
            record(claim)

        identity = worker, grant.sha256, grant.attempt_id
        authorized = False
        try:
            launcher.authorize(manifest, consent, grant, offer, now())
            authorized = True
            for rate in rates:
                label = format_urtq_name(rate)
                path = journal / (label + ".pending")
                if not path.exists():
                    path = path.with_suffix(".done")
                if path.exists():
                    with os.fdopen(open_regular(path), "rb") as stream:
                        claim = wire.WorkerClaimEnvelope.parse(loads(stream.read(65536)))
                    claim.require_for(grant, manifest, launcher.worker_key)
                    check.require(claim.upload.rate_label == label, "wrong saved rate")
                    if path.suffix == ".pending":
                        submit(claim, path)
                    record(claim)
            remaining = tuple(rate for rate in rates if rate not in completed)
            if not remaining:
                return tuple(completed.values())
            needed = {format_urtq_name(rate) for rate in remaining}
            needed.update(e.role for e in inputs.entries if e.gram_packing != wire.GramPacking.NONE)
            if not needed <= tokens.keys():
                try:
                    tokens = {**self.tokens(grant), **tokens} if self.tokens else tokens
                except FileNotFoundError as exc:
                    raise ConnectionError("missing meter capabilities") from exc
                if not needed <= tokens.keys():
                    raise ConnectionError("incomplete meter capabilities")
            result = launcher.run(manifest, inputs, consent, grant, numeric_contract=numeric_contract,
                                  offer=offer, controller_utc_s=now,
                                  rates=remaining, fetch=fetch, publish=publish, stop=self.stop)
            if result is None:
                return tuple(completed[rate] for rate in rates)
            report = wire.LeaseYieldReport(*identity, result.reason, result.requested, result.exited,
                                           result.released, tuple(completed))
            action = "yield"
        except CancelledError:
            stamp = clock()
            report = wire.LeaseYieldReport(*identity, "HOST_YIELD", stamp, stamp, stamp, tuple(completed))
            action = "yield"
        except ConnectionError:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
            if (authorized or from_relay) and now() >= grant.expires_utc_s:
                return None
            if not authorized:
                raise
            code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1
            report = wire.LeaseFailureReportV2(*identity, type(exc).__name__, code, clock())
            action = "fail"
        report = report.signed(self.signing_key)
        retry(grant.expires_utc_s, network.post, action, report)
        return report


def _resolve_gpu_device_num(slot_dir):
    from .pq_worker_sandbox import parse_gpu_device_num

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
            return parse_gpu_device_num(devices[0].text)
    return parse_gpu_device_num(os.environ.get("GPU_DEVICE_NUM", "0"))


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
    from .pq_worker_sandbox import BoincAccountingHook, HF_ORIGINS, OriginRedirectPolicy, SandboxLauncher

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
    launcher = SandboxLauncher(controller, ed25519_public_key(seed), cap, probe, gpu_device_num=device,
                               client_version=config["client_version"])
    accounting = BoincAccountingHook(api, transfer_limit_bytes=config["transfer_limit_bytes"],
                                     advisory=partial(_boinc_advisory, slot))
    network = OriginRedirectPolicy(config["controller_origin"], config["meter_origin"],
                                   hf_origins=config.get("hf_origins", HF_ORIGINS), accounting=accounting)
    worker = VolunteerSupervisorV2(launcher, network, seed, progress_dir=state / "progress", stop_event=stop,
                                   meter_tokens=lambda lease: document(f"tokens/{lease.sha256}.json"))
    inputs = wire.ComputeInputManifestV2.parse(document(f"inputs/{manifest.input_manifest_sha256}.json"))
    consent = wire.VolunteerCampaignConsent.parse(document(f"consent/{manifest.binding.sha256}.json"))
    numeric = read_document(state / "contracts" / manifest.computation.numeric_contract_sha256, 16 << 20)[0]
    sample = document("controller_clock.json")
    check.require(sample["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "controller clock needs a new sample")
    accounting.progress(0.)
    # Legacy samples exclude suspend time. Never subtract timestamps from different clocks.
    elapsed = federated_number(launcher.clock() - sample["boottime_s"] if "boottime_s" in sample
                               else time.monotonic() - sample["monotonic_s"])
    try:
        result = worker.execute(manifest, inputs, consent, controller_utc_s=sample["utc_s"] + int(elapsed),
                                numeric_contract=numeric, offer=offer)
    except ConnectionError:
        return 75
    if isinstance(result, tuple):
        _boinc_advisory(slot)
        return 0
    return 75 if result is None else result.exit_code


def main():
    if "--boinc-offer" not in sys.argv[1:]:
        return _v1_main()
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
