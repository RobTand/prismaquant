"""Verify a Tessera producer's published witness for a recorded serving launch."""
from __future__ import annotations

import argparse
from pathlib import Path

from .digests import DIRECT_ASCII_SPACED_STRICT
from .served_task_witness_core import (
    load_served_task_witness_expected,
    load_witness_evidence_json as _load_evidence_json,
    read_witness_evidence_file as _read_evidence_file,
    require_witness_integer_token_ids as _require_integer_token_ids,
    verify_witness_publication,
)
from .tessera_serving_runtime_pin import require_pinned_tessera_runtime


def inspect_served_task_witness(
    publication: dict[str, str], *, expected: dict[str, object],
    served_dir: Path | str | None = None, tokenizer_dir: Path | str | None = None,
    prove_files: bool = True,
) -> dict[str, object]:
    """Verify the producer's witness against the pinned runtime and return its summary."""
    return verify_witness_publication(
        publication, expected=expected, served_dir=served_dir,
        tokenizer_dir=tokenizer_dir, prove_files=prove_files,
        require_runtime=require_pinned_tessera_runtime,
    )


def verify_served_task_witness(
    publication: dict[str, str], *, expected: dict[str, object],
    served_dir: Path | str, tokenizer_dir: Path | str | None = None,
) -> None:
    """Refuse unless the producer's path/SHA-256 and all recorded facts agree.

    Obtain the SHA-256 from the trusted producer handoff and supply the
    expected launch and byte facts independently. Success covers a recorded
    launch only.
    """
    inspect_served_task_witness(
        publication, expected=expected, served_dir=served_dir,
        tokenizer_dir=tokenizer_dir, prove_files=True,
    )


class _VerdictParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None) -> int:
    parser = _VerdictParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("witness", help="Published Tessera witness JSON")
    parser.add_argument("--witness-sha256", required=True, help="Raw SHA-256 from the producer handoff")
    parser.add_argument("--expected", type=Path, required=True, help="Independent launch and byte facts JSON")
    parser.add_argument("--served-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path)
    verdict = {"schema": "tessera.endpoint_witness_verdict.v1", "mode": "offline",
               "verdict": "refused", "reason": None, "proof_scope": None,
               "current_endpoint_verified": False}
    try:
        args = parser.parse_args(argv)
        expected = _load_evidence_json(_read_evidence_file(args.expected), "expected facts")
        verify_served_task_witness({"path": args.witness, "sha256": args.witness_sha256},
                                   expected=expected, served_dir=args.served_dir,
                                   tokenizer_dir=args.tokenizer_dir)
    except (ImportError, OSError, ValueError) as error:
        verdict["reason"] = str(error)
        status = 4
    else:
        verdict.update(verdict="valid", proof_scope="recorded_runtime_byte_binding")
        status = 0
    print(DIRECT_ASCII_SPACED_STRICT.text(verdict))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
