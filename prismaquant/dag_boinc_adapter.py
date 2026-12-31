"""Stateless BOINC transport. FederatedControllerV2 owns all offers and leases."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess

from . import dag_federated_protocol as wire
from .digests import bytes_sha256hex, file_sha256hex
from .staged_manifest import open_regular

from .dag_boinc_offers import (
    BoincServerSubmissionClient, BoincWorkunitPayload, _MAX_INPUT, _check, _log, _require_binding,
    build_boinc_workunit_payload, outbound_sender,
)

_INPUT = "offer_bundle.json"
_PLAN = "buda_app_manifest.json"
_PLAN_SHA256 = "4fc11ed0b14cc0604830012d9bc4d62420b9f9856e19ac0acd30aadba7c1f5a1"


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
