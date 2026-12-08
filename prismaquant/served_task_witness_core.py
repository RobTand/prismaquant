"""Core offline witness reader and verifier shared by CLI and task quality replay."""
from __future__ import annotations

from importlib import resources
import json
import os
from pathlib import Path
import sys

from .contract_checks import strict_json_loads
from .digests import bytes_sha256hex
from .staged_manifest import open_regular

_PIN_SCHEMAS = frozenset({
    "prismaquant.tessera_serving_runtime_pin.v2",
    "prismaquant.tessera_serving_runtime_pin.v3",
})
_PENDING_SENTINELS = frozenset({
    "PENDING_TESSERA_RELEASE_COMMIT",
    "PENDING_TESSERA_RELEASE_VERSION",
    "PENDING_TESSERA_CONTRACT_SHA256",
})
_HEX_LOWER = frozenset("0123456789abcdef")


def read_witness_evidence_file(filename: Path | str) -> bytes:
    with os.fdopen(open_regular(Path.cwd() / filename), "rb") as stream:
        return stream.read()


def load_witness_evidence_json(raw: bytes, label: str):
    return strict_json_loads(
        raw,
        duplicate=lambda key: ValueError(f"{label} has a duplicate key: {key}"),
        constant=lambda value: ValueError(f"{label} has a nonfinite value: {value}"),
    )


def require_witness_integer_token_ids(evidence: object, label: str) -> None:
    if not isinstance(evidence, dict) or not isinstance(tokenizer := evidence.get("tokenizer"), dict):
        return
    for field in ("vocab", "special_ids"):
        ids = tokenizer.get(field)
        if isinstance(ids, dict) and any(
            type(value) is not int and (field != "special_ids" or value is not None)
            for value in ids.values()
        ):
            raise ValueError(f"{label} tokenizer {field} requires integer token IDs")


def require_tracked_tessera_contract_pin() -> None:
    """Verify the installed Tessera runtime_contract.json matches the tracked pin."""
    loaded_pin_module = sys.modules.get("prismaquant.tessera_serving_runtime_pin")
    if loaded_pin_module is not None and hasattr(loaded_pin_module, "require_pinned_tessera_runtime"):
        loaded_pin_module.require_pinned_tessera_runtime()
        return
    pin_path = (
        Path(__file__).resolve().parent
        / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    )
    pin = load_witness_evidence_json(pin_path.read_bytes(), "Tessera serving runtime pin")
    if not isinstance(pin, dict) or pin.get("schema") not in _PIN_SCHEMAS:
        raise ValueError("unsupported Tessera serving runtime pin schema")
    contract_sha256 = pin.get("contract_sha256")
    version = pin.get("version")
    commit = pin.get("commit") if pin["schema"].endswith(".v2") else pin.get("serving_commit")
    if (not isinstance(commit, str) or len(commit) != 40 or not set(commit) <= _HEX_LOWER
            or commit in _PENDING_SENTINELS
            or not isinstance(version, str) or not version or version in _PENDING_SENTINELS
            or not isinstance(contract_sha256, str) or len(contract_sha256) != 64
            or not set(contract_sha256) <= _HEX_LOWER or contract_sha256 in _PENDING_SENTINELS):
        raise ValueError("Tessera serving runtime pin is unresolved or malformed")
    try:
        raw = resources.files("tessera").joinpath("serving", "runtime_contract.json").read_bytes()
        json.loads(raw)
        installed_sha256 = bytes_sha256hex(raw)
    except Exception as exc:
        raise ValueError(f"cannot read installed Tessera runtime contract: {exc}") from exc
    if installed_sha256 != contract_sha256:
        raise ValueError(
            "installed Tessera runtime_contract.json digest differs from the tracked pin"
        )


def load_served_task_witness_expected(binding: dict[str, str]) -> dict[str, object]:
    """Read and authenticate an independently bound expected-facts document."""
    if (not isinstance(binding, dict) or set(binding) != {"path", "sha256"}
            or not isinstance(binding["path"], str) or not binding["path"]
            or not isinstance(binding["sha256"], str) or not binding["sha256"]):
        raise ValueError("serving witness expected facts require a bound path and SHA-256")
    raw = read_witness_evidence_file(binding["path"])
    if bytes_sha256hex(raw) != binding["sha256"]:
        raise ValueError("serving witness expected facts owned bytes identity mismatch")
    expected = load_witness_evidence_json(raw, "expected facts")
    if not isinstance(expected, dict):
        raise ValueError("expected facts must be a JSON object")
    require_witness_integer_token_ids(expected, "expected")
    return expected


def verify_witness_publication(
    publication: dict[str, str], *, expected: dict[str, object],
    served_dir: Path | str | None = None, tokenizer_dir: Path | str | None = None,
    prove_files: bool = True, require_runtime=None,
) -> dict[str, object]:
    """Verify the producer's witness and return its recorded binding summary.

    When ``prove_files`` is True (the default), verifies both recorded launch
    expectations and current artifact/tokenizer file bytes on disk. When False
    (dev-mode offline replay only), verifies owned witness bytes, full receipt
    join, fingerprint, and independent expectations without rehashing checkpoint
    files on disk. Neither mode verifies a currently loaded listener.
    """
    if (not isinstance(publication, dict) or set(publication) != {"path", "sha256"}
            or not isinstance(publication["path"], str) or not publication["path"]
            or not isinstance(publication["sha256"], str) or not publication["sha256"]):
        raise ValueError("serving witness requires a bound path and SHA-256")
    raw = read_witness_evidence_file(publication["path"])
    if bytes_sha256hex(raw) != publication["sha256"]:
        raise ValueError("serving witness owned bytes identity mismatch")
    receipt = load_witness_evidence_json(raw, "serving witness")
    require_witness_integer_token_ids(receipt, "serving witness")
    require_witness_integer_token_ids(expected, "expected")
    coverage = receipt.get("byte_coverage") if isinstance(receipt, dict) else None
    if (isinstance(coverage, dict) and "tensor_payload_bytes" in coverage
            and type(coverage["tensor_payload_bytes"]) is not int):
        raise ValueError("serving witness tensor_payload_bytes must be an integer")
    if require_runtime is not None:
        require_runtime()
    else:
        require_tracked_tessera_contract_pin()
    from tessera.endpoint_witness import check_expectations, verify_recorded_witness

    if prove_files:
        reason = verify_recorded_witness(receipt, expected=expected, served_dir=served_dir,
                                         tokenizer_dir=tokenizer_dir)
        if reason is not None:
            raise ValueError(reason)
    else:
        try:
            check_expectations(receipt, expected)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, IndexError) as exc:
            raise ValueError(f"REFUSED: {exc}") from exc
    return {
        "schema": receipt["schema"],
        "publication": {
            "path": str((Path.cwd() / publication["path"]).resolve()),
            "sha256": publication["sha256"],
        },
        "endpoint": receipt["listener"]["endpoint"],
        "served_alias": receipt["listener"]["served_alias"],
        "attempt_id": receipt["launch"]["attempt_id"],
        "ranks": list(receipt["launch"]["ranks"]),
        "fingerprint": receipt["fingerprint"],
        "artifact_files": {
            name: {"sha256": fact["sha256"], "bytes": fact["bytes"]}
            for name, fact in sorted(expected["artifacts"].items())
        },
        "tokenizer_files": {
            name: {"sha256": fact["sha256"], "bytes": fact["bytes"]}
            for name, fact in sorted(expected["tokenizer"]["files"].items())
        },
        "qualification_scope": receipt["qualification_scope"],
        "proof_scope": "recorded_runtime_byte_binding",
        "verification_mode": "offline",
        "current_endpoint_verified": False,
    }
