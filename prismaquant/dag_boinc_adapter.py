"""Stateless BOINC transport. FederatedControllerV2 owns all offers and leases."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Protocol

from . import dag_federated_protocol as wire
from .contract_checks import Contract
from .digests import bytes_sha256hex, file_sha256hex
from .staged_manifest import open_regular


_check = Contract(prefix="BOINC: ")
_log = logging.getLogger(__name__)
_INPUT = "offer_bundle.json"
_MAX_INPUT = 1 << 20
_PLAN = "buda_app_manifest.json"
_PLAN_SHA256 = "8d82d9fed41ea8b642a0cec5e5aef4ff8f5197b092b028a2839fc288e92731fd"
_OFFER_ID = re.compile("[0-9a-f]{32}")
_BOINC_ACTIONS = ("offer", "offer_publish", "offer_replace", "offer_cancel")


class BoincServerSubmissionClient(Protocol):
    """Stage the bundle as argv[-1]. Run create_work with an argument list. Never set command_line.

    Use the fixed project templates. Deduplicate both operations by workunit name. Raise OSError on delivery failure.
    """

    def submit_workunit(self, argv: list[str], payload: bytes) -> None: ...
    def cancel_workunit(self, boinc_wu_name: str) -> None: ...


@dataclass(frozen=True)
class BoincWorkunitPayload:
    offer: wire.BoincWorkOfferRef
    bundle: bytes

    @property
    def argv(self) -> list[str]:
        name = self.offer.boinc_wu_name
        return ["create_work", "--appname", self.offer.boinc_app_name, "--wu_name", name, name + ".json"]


def _require_binding(offer, manifest):
    _check.require(type(offer) is wire.BoincWorkOfferRef and type(manifest) is wire.WorkManifestV2
                   and offer.signature and manifest.signature and offer.manifest_sha256 == manifest.sha256
                   and offer.campaign_id == manifest.binding.campaign_id and offer.cell_id == manifest.cell_id,
                   "offer and signed manifest differ")
    for token in (offer.offer_id, offer.supersedes_offer_id_or_none):
        if token is not None:
            _check.string(token, where="offer_id", pattern=_OFFER_ID)


def build_boinc_workunit_payload(offer_ref: wire.BoincWorkOfferRef, work_manifest: wire.WorkManifestV2, *,
                                 boinc_project_url: str, controller_public_key: bytes) -> BoincWorkunitPayload:
    _require_binding(offer_ref, work_manifest)
    _check.require(offer_ref.boinc_project_url == boinc_project_url and offer_ref.authentic(controller_public_key)
                   and work_manifest.authentic(controller_public_key), "wrong project or controller signature")
    bundle = wire.codec.encoded(dict(offer_ref=asdict(offer_ref), work_manifest=asdict(work_manifest)))
    _check.require(len(bundle) <= _MAX_INPUT, "offer exceeds the input limit")
    return BoincWorkunitPayload(offer_ref, bundle)


def validate_boinc_workunit_is_data_only(wu_files: Mapping[str, bytes | Path], command_line=None):
    """Accept one logical file. The supervisor must verify both signatures with its pinned controller key."""
    _check.require(command_line in (None, ""), "command line override")
    _check.exact_mapping(wu_files, keys=frozenset({_INPUT}), where="workunit")
    raw = wu_files[_INPUT]
    if isinstance(raw, Path):
        _check.require(raw.name == _INPUT, "wrong input name")
        with os.fdopen(open_regular(raw.absolute()), "rb") as stream:
            _check.require(not os.fstat(stream.fileno()).st_mode & 0o111, "executable input")
            raw = stream.read(_MAX_INPUT + 1)
    _check.require(type(raw) is bytes and len(raw) <= _MAX_INPUT, "expected bounded JSON bytes")
    doc = wire.loads(raw)
    _check.exact_mapping(doc, keys=frozenset({"offer_ref", "work_manifest"}), where="offer bundle")
    offer = wire.BoincWorkOfferRef.parse(doc["offer_ref"])
    manifest = wire.WorkManifestV2.parse(doc["work_manifest"])
    _require_binding(offer, manifest)
    return offer, manifest


def validate_signed_boinc_app_bundle(source: Path, release: Path, *, binary_sha256: str):
    """Check the reviewed inputs and the independent build digest before signing. BOINC checks the signature."""
    raw = (source / _PLAN).read_bytes()
    _check.require(bytes_sha256hex(raw) == _PLAN_SHA256, "unapproved signing plan")
    plan = wire.loads(raw)
    inputs = plan["build_inputs_sha256"]
    allowed = {*inputs, _PLAN, "project_config.xml", "docker-compose.boinc.yml"}
    _check.require(all(p.name in allowed for p in source.iterdir()), "unexpected application file")
    for name, digest in inputs.items():
        _check.require(file_sha256hex(source / name) == digest, f"unapproved {name}")
    binary = release / plan["native"]["main_program"]
    _check.require({p.name for p in release.iterdir()} == {binary.name, _PLAN}
                   and not binary.is_symlink() and binary.is_file() and os.access(binary, os.X_OK)
                   and file_sha256hex(binary) == binary_sha256, "invalid release binary")
    plan["native"]["sha256"] = binary_sha256
    _check.require(wire.codec.encoded(wire.loads((release / _PLAN).read_bytes())) == wire.codec.encoded(plan),
                   "invalid release manifest")
    elf = subprocess.run(["readelf", "-W", "-l", "-S", binary], env={"LC_ALL": "C"}, capture_output=True, timeout=30)
    _check.require(elf.returncode == 0 and b"LOAD" in elf.stdout
                   and b"INTERP" not in elf.stdout and b"DYNAMIC" not in elf.stdout, "expected a static ELF binary")


def outbound_sender(client: BoincServerSubmissionClient, *, boinc_project_url, controller_public_key, clock, relay_send):
    """Acknowledge the committed outbox row only after all BOINC operations succeed."""
    def send(queue, seq, kind, message):
        if queue != wire.TrustClass.PUBLIC_VOLUNTEER or kind not in _BOINC_ACTIONS:
            return relay_send(queue, seq, kind, message)
        try:
            if kind == "offer_cancel":
                _check.exact_mapping(message, keys=frozenset({"kind", "offer_id", "workunit_name"}), where=kind)
                token = _check.string(message["offer_id"], where="offer_id", pattern=_OFFER_ID)
                _check.require(message["kind"] == kind and message["workunit_name"] == "pq_" + token,
                               "wrong cancellation target")
                client.cancel_workunit(message["workunit_name"])
            else:
                _check.exact_mapping(message, keys=frozenset({"offer", "manifest"}), where=kind)
                ref = wire.BoincWorkOfferRef.parse(message["offer"])
                payload = build_boinc_workunit_payload(ref, wire.WorkManifestV2.parse(message["manifest"]),
                                                       boinc_project_url=boinc_project_url,
                                                       controller_public_key=controller_public_key)
                previous = ref.supersedes_offer_id_or_none
                _check.require(kind == "offer" or (kind == "offer_replace") == bool(previous), "wrong offer action")
                if previous:
                    client.cancel_workunit("pq_" + previous)
                if clock() < ref.offer_expires_utc_s:
                    client.submit_workunit(payload.argv, payload.bundle)
        except OSError:
            _log.exception("BOINC delivery pending for outbox row %s", seq)
            return False
        return True

    return send


@dataclass(frozen=True)
class BoincAdvisoryOutcome:
    boinc_wu_name: str
    boinc_result_name: str
    outcome_code: int
    authority: str = field(default="ADVISORY_ONLY", init=False)


def record_advisory_boinc_result(boinc_wu_name: str, boinc_result_name: str, outcome_code: int) -> BoincAdvisoryOutcome:
    outcome = BoincAdvisoryOutcome(boinc_wu_name, boinc_result_name, outcome_code)
    _log.info("BOINC advisory %r", outcome)
    return outcome
