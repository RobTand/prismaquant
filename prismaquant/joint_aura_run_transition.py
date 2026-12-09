"""Closed, explicit source transition for a sealed joint PREPARE whose run never started.

The GLM-5.3-Flash run stage of 2026-09-18 refused its own prepared record at
the pre-install render proof: that proof compared each prepared render
identity's dtype and byte count with the meta skeleton's parameter, not with
the installed tensor prepare had verified against. The fix moves the
comparison to install time and changes no prepared byte, no arithmetic and no
gate. ``_preflight_run_prepared`` binds the complete producer package by hash,
so the fixed package cannot admit the sealed prepare on its own. This module
admits it, closed:

* ``source_proof`` reverses the exact source snippets in the pinned JSON. It
  omits this module, the dispatcher and the rewrite JSON, then requires
  the reconstructed package to match the prepared ``implementation_sha256``.
* The receipt binds the plan, the prepared record, its production cache and
  the campaign identity by digest, and the actual new package by its complete
  content hash. It binds bytes, not a Git commit: the execution system seals a distinct
  snapshot commit for every submission (the closure file is in the
  sealed tree), so the executing commit is recorded as an observation. In the
  campaign image there is no git binary, so that observation is the sealed
  checkout's HEAD read as a file, and the checkpoint identity's commit
  (``PRISMAQUANT_IDENTITY_GIT_COMMIT``, supplied by the container launcher)
  must equal it.
* Unlike the 2026-09-07 resume transition (``joint_aura_source_transition``)
  there is no checkpoint manifest, no preserved unit and no predecessor
  chain: the run starts fresh, and every unit it writes carries this receipt.
  An interrupted run resumes under the same receipt as long as the package
  bytes are the same.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .dev_mode import dev_mode_enabled, dev_stamp, dev_warning
from .digests import LengthFramedSourceSha256, file_sha256hex
from .joint_aura_transition_base import (
    PREPARED_SCHEMA,
    VERIFIERS,
    _COMMIT,
    _bound,
    _bytes_identity,
    _committed_package,
    _require,
    actual_execution,
    issue_transition,
    load_prepared_record,
    load_source_rewrites,
    package_files,
    read_bound_receipt,
    reconstruct_source,
    require_issued_transition,
    unit_provenance,
    write_receipt,
)

VERSION = "meta_skeleton_render_proof_v1"
SCHEMA = "prismaquant.joint_aura.run_source_transition.v1"
_CONTRACT = {
    "source_sha256": "192e73f9d2388a80caa3a4b9da3a59fda74530bb1949fcf7b9aeadad86c52a8f",
    "git_commit": "208d340d27caa3f0e85b399893fca78a8cfebfa0",
    "plan_sha256": "0b2cc0066bb612e32af6d0c8c809912d325b2975583297eedeee97851ee545da",
    "prepared_sha256": "962207a3385e9531adaf951b823871a2fb7ff4684320e7a8e19a1d0aa85d8f16",
    "production_cache_sha256": "5bdd0f97849d1e9c6cd2ce126f582e551191b3684a48b7215471407ba13f0021",
    "campaign_identity_sha256": "beaa5ed9a00cfa1a8cf2cb8c0b4b1f838484b648581d064d6ea0ed8a1da7fd13",
    "measured_cells": 197990,
}
# Reconstruction omits only the files added to the sealed package.
_NEW_FILES = frozenset({"joint_aura_run_transition.py", "joint_aura_transitions.py",
                        "joint_aura_run_transition_rewrites.json"})
# Exact old/new snippets. Reverse these, omit the new files, and the entire
# old package must hash to the contract's source_sha256.
_SOURCE_REWRITES = load_source_rewrites(
    Path(__file__).with_name("joint_aura_run_transition_rewrites.json"),
    "207f4874f5335690d0a2232fded00b355fd66bd728bf06dab67930ef3730c5f3",
)


def source_proof(package_root=None):
    """Reconstruct the sealed package's bytes; any other source change fails closed.

    Under ``PRISMAQUANT_DEV_MODE=1`` (Rob, 2026-09-19: rapid iteration must not
    pay provenance tax) this check is a stamp, not a wall: any executing
    package is admitted, and the record carries the package's ACTUAL tree
    digest -- even a dev run records what ran, a record never a gate.
    """
    root = Path(package_root) if package_root is not None else Path(__file__).resolve().parent
    if dev_mode_enabled():
        # The executing package is what it is; the seal returns at the
        # artifact gate, not here. Nothing is reconstructed and nothing is
        # compared against the contract -- only recorded: the ACTUAL tree
        # digest, a record never a gate.
        current = LengthFramedSourceSha256()
        for name, payload in package_files(root):
            current.update(name, payload)
        digest = current.hexdigest()
        dev_warning(
            f"source_proof admits any executing package under dev mode; "
            f"actual tree digest {digest} (contract {_CONTRACT['source_sha256']})")
        return {"producer_source_sha256": digest, "reconstructed_source_sha256": digest,
                "transition_module_sha256": file_sha256hex(root / "joint_aura_run_transition.py"),
                "dev_uncertified": True}
    return reconstruct_source(root, new_files=_NEW_FILES, rewrites=_SOURCE_REWRITES, contract=_CONTRACT,
                              module="joint_aura_run_transition.py")


def _actual_execution():
    """The package that is executing: its bytes, and the commit it runs as."""
    return actual_execution(source_proof, Path(__file__).resolve().parents[1])


def _load_inputs(bindings):
    _require(isinstance(bindings, dict) and set(bindings) == {"plan", "prepared", "campaign_identity"},
             "unexpected input bindings")
    for label in ("plan", "prepared", "campaign_identity"):
        _require(isinstance(bindings[label], dict) and
                 bindings[label].get("sha256") == _CONTRACT[f"{label}_sha256"], f"unapproved {label}")
    plan = json.loads(_bound(bindings["plan"], "plan").read_bytes())
    prepared = load_prepared_record(bindings, plan_sha256=bindings["plan"]["sha256"], contract=_CONTRACT)
    return {"plan": plan, "prepared": prepared}


def create_transition(*, bindings, output):
    """Create once; the receipt is never rewritten."""
    root = Path(__file__).resolve().parents[1]
    execution = {**_actual_execution(), **_committed_package(root)}
    _load_inputs(bindings)
    return write_receipt({"schema": SCHEMA, "version": VERSION, "execution": execution,
                          "original": dict(_CONTRACT), "inputs": bindings}, output)


@dataclass(frozen=True, eq=False)
class VerifiedRunTransition:
    """Factory-issued immutable capability; arbitrary mappings are rejected."""
    _receipt_bytes: bytes
    _receipt_path: str
    _receipt_sha256: str
    _checkpoint_dir: str
    _observed_git_commit: str

    @property
    def measurement_source_sha256(self):
        return _CONTRACT["source_sha256"]

    @property
    def execution_provenance(self):
        receipt = json.loads(self._receipt_bytes)
        provenance = {"schema": SCHEMA, "version": VERSION, "receipt": {"sha256": self._receipt_sha256},
                      "execution": receipt["execution"], "measurement_source_sha256": _CONTRACT["source_sha256"]}
        if dev_mode_enabled():
            # Record what ran, not what the receipt sealed: the ACTUAL tree
            # digest beside the receipt's, under an unmistakable stamp. No
            # timestamp -- unit checkpoints compare this record across a
            # resume, so it must be equality-stable.
            actual = source_proof()
            provenance["execution"] = {**receipt["execution"], **actual}
            provenance.update(dev_stamp(actual["producer_source_sha256"], timestamped=False))
        return provenance

    def measurement_identity(self, actual):
        """Rewrite the checkpoint identity's source fields to the sealed prepare's.

        The package bytes must be the admitted ones and the commit must be the
        sealed checkout this run executes from; the receipt's own creation
        commit is not compared, because every PrismaBuild submission seals a
        different one over the same bytes.

        Under ``PRISMAQUANT_DEV_MODE=1`` the check is a stamp: the identity is
        returned UNREWRITTEN, carrying the executing package's actual fields,
        because even a dev run records what ran -- and the checkpoint lineage
        gate (``_prepare_aura_checkpoints``) archives, never silently reuses,
        a lineage whose recorded identity differs.
        """
        receipt = json.loads(self._receipt_bytes)
        if (actual.get("producer_source_sha256") != receipt["execution"]["producer_source_sha256"]
                or actual.get("git_commit") != self._observed_git_commit):
            if not dev_mode_enabled():
                _require(False, "actual checkpoint source does not match admitted execution")
            dev_warning(
                "actual checkpoint source differs from the admitted receipt; "
                f"recorded, not gated: checkpoint={actual.get('producer_source_sha256')} "
                f"receipt={receipt['execution']['producer_source_sha256']}")
            return dict(actual)
        return {**actual, "git_commit": _CONTRACT["git_commit"], "producer_source_sha256": _CONTRACT["source_sha256"]}

    def final_provenance(self):
        manifest = json.loads((Path(self._checkpoint_dir) / "manifest.json").read_bytes())
        if (manifest["identity"]["git_commit"] != _CONTRACT["git_commit"]
                or manifest["identity"]["producer_source_sha256"] != _CONTRACT["source_sha256"]):
            if not dev_mode_enabled():
                _require(False, "checkpoint manifest carries another measurement source")
            dev_warning(
                "checkpoint manifest carries another measurement source; "
                f"recorded, not gated: manifest={manifest['identity'].get('producer_source_sha256')} "
                f"contract={_CONTRACT['source_sha256']}")
        return unit_provenance(self._checkpoint_dir, manifest, self.execution_provenance, self._observed_git_commit)


def load_transition(bound_receipt, *, config, plan_sha256, prepared, checkpoint_dir):
    execution = _actual_execution()
    receipt, raw = read_bound_receipt(bound_receipt, fields={"schema", "version", "execution", "original", "inputs"},
                                      schema=SCHEMA, version=VERSION, contract=_CONTRACT)
    actual = receipt["execution"]
    if (_bytes_identity(actual) != _bytes_identity(execution) and dev_mode_enabled()):
        # Dev mode (Rob, 2026-09-19): any executing package is admitted under
        # the receipt; both identities are recorded, never gated.
        dev_warning(
            "receipt execution source differs from the executing package; "
            f"recorded, not gated: receipt={_bytes_identity(actual)} "
            f"current={_bytes_identity(execution)}")
    else:
        _require(isinstance(actual, dict) and re.fullmatch(_COMMIT, str(actual.get("git_commit", ""))) is not None
                 and _bytes_identity(actual) == _bytes_identity(execution),
                 "receipt execution source differs from current package")
    loaded = _load_inputs(receipt["inputs"])
    _require(config == loaded["plan"] and plan_sha256 == receipt["inputs"]["plan"]["sha256"], "runtime plan changed")
    _require(prepared == receipt["inputs"]["prepared"], "runtime prepared binding changed")
    root = Path(checkpoint_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_bytes())
        if manifest.get("identity", {}).get("git_commit") != _CONTRACT["git_commit"] or \
                manifest["identity"].get("producer_source_sha256") != _CONTRACT["source_sha256"]:
            if not dev_mode_enabled():
                _require(False, "existing checkpoint manifest carries another measurement source")
            dev_warning(
                "existing checkpoint manifest carries another measurement source; "
                f"recorded, not gated: manifest={manifest['identity'].get('producer_source_sha256')} "
                f"contract={_CONTRACT['source_sha256']}")
    else:
        _require(not any((root / "units").glob("*.pkl")) if (root / "units").is_dir() else True,
                 "checkpoint units exist without a manifest")
    return issue_transition(VerifiedRunTransition(raw, str(Path(bound_receipt["path"])), bound_receipt["sha256"],
                                                  str(root.resolve()), execution["git_commit"]))


def require_verified_transition(value, *, checkpoint_dir, resume, joint_activation):
    require_issued_transition(value, VerifiedRunTransition, checkpoint_dir=checkpoint_dir, resume=resume,
                              joint_activation=joint_activation)
    execution = _actual_execution()
    receipt = json.loads(value._receipt_bytes)
    if (_bytes_identity(receipt["execution"]) != _bytes_identity(execution)
            or execution["git_commit"] != value._observed_git_commit):
        if not dev_mode_enabled():
            _require(False, "producer source changed after admission")
        dev_warning(
            "producer source changed after admission; recorded, not gated: "
            f"receipt={_bytes_identity(receipt['execution'])} "
            f"current={_bytes_identity(execution)}")
    return value


VERIFIERS[VerifiedRunTransition] = require_verified_transition


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "prepared", "campaign-identity"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    bindings = {name: {"path": str(getattr(args, name).resolve()), "sha256": getattr(args, name + "_sha256")}
                for name in ("plan", "prepared", "campaign_identity")}
    print(json.dumps(create_transition(bindings=bindings, output=args.output)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
