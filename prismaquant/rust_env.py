"""Load pinned Rust engine environment variables from a published manifest.

Launchers (such as Stage 3 PACT ``price``/``solve``/``report`` on ``x86_64``)
call :func:`load_rust_env` or :func:`format_shell_exports` against a published
``manifest.json`` (schema ``prismaquant.rust_bins_manifest.v1``) so every Rust
bridge receives its exact artifact path, SHA-256 pin, and engine mode without
duplicating paths or hashes in shell scripts.

Imports only the Python standard library so it remains a leaf of the import
graph.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import hashlib
import json
from pathlib import Path
import shlex
import sys

MANIFEST_SCHEMA = "prismaquant.rust_bins_manifest.v1"


class RustEnvError(ValueError):
    """Raised when a Rust binary manifest or its referenced artifacts fail validation."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def load_rust_env(
    manifest_path: str | Path,
    *,
    verify_files: bool = True,
    verify_sha256: bool = False,
    crates: Iterable[str] | None = None,
) -> dict[str, str]:
    """Read ``manifest_path`` and return the pinned environment variable mapping.

    Raises :class:`RustEnvError` on schema mismatch, unknown crate names,
    missing/non-regular artifact files (when ``verify_files=True``), or SHA-256
    mismatch (when ``verify_sha256=True``).
    """
    path = Path(manifest_path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RustEnvError(f"cannot read rust manifest {path}: {exc}") from exc

    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise RustEnvError(
            f"unexpected rust manifest schema in {path}: {doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}"
        )

    crates_doc = doc.get("crates")
    if not isinstance(crates_doc, dict) or not crates_doc:
        raise RustEnvError(f"rust manifest {path} has no crates table")

    if crates is None:
        selected = sorted(crates_doc)
    else:
        selected = list(dict.fromkeys(crates))
        unknown = [name for name in selected if name not in crates_doc]
        if unknown:
            raise RustEnvError(f"unknown crate(s) in {path}: {', '.join(unknown)}")

    env: dict[str, str] = {}
    for name in selected:
        entry = crates_doc[name]
        if not isinstance(entry, dict):
            raise RustEnvError(f"crate {name!r} entry must be an object")
        art_path_raw = entry.get("path")
        path_env = entry.get("path_env")
        sha256 = entry.get("sha256")
        sha_env = entry.get("sha256_env")
        mode_env = entry.get("mode_env")
        mode_value = entry.get("mode_value")

        if not isinstance(art_path_raw, str) or not Path(art_path_raw).is_absolute():
            raise RustEnvError(f"crate {name!r} path must be an absolute string")
        if not isinstance(path_env, str) or not path_env:
            raise RustEnvError(f"crate {name!r} missing path_env")
        if not _is_sha256_hex(sha256):
            raise RustEnvError(f"crate {name!r} has invalid lowercase sha256")

        art_path = Path(art_path_raw)
        if verify_files or verify_sha256:
            if not art_path.is_file():
                raise RustEnvError(f"crate {name!r} artifact is not a regular file: {art_path}")
        if verify_sha256:
            actual = _sha256_file(art_path)
            if actual != sha256:
                raise RustEnvError(
                    f"crate {name!r} sha256 mismatch for {art_path}: expected {sha256}, got {actual}"
                )

        env[path_env] = art_path_raw
        if sha_env is not None:
            if not isinstance(sha_env, str) or not sha_env:
                raise RustEnvError(f"crate {name!r} has invalid sha256_env")
            env[sha_env] = sha256
        if mode_env is not None:
            if not isinstance(mode_env, str) or not mode_env or not isinstance(mode_value, str) or not mode_value:
                raise RustEnvError(f"crate {name!r} has invalid mode_env/mode_value")
            env[mode_env] = mode_value

    return dict(sorted(env.items()))


def format_shell_exports(env: Mapping[str, str]) -> str:
    """Format ``env`` as ``export KEY='VALUE'`` lines suitable for bash scripts."""
    return "\n".join(f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit pinned Rust env vars from a manifest.json.")
    parser.add_argument("manifest", help="Path to manifest.json")
    parser.add_argument("--shell", action="store_true", help="Emit bash export lines instead of JSON")
    parser.add_argument("--verify-sha256", action="store_true", help="Re-hash every referenced artifact")
    parser.add_argument("--no-verify-files", action="store_true", help="Skip filesystem existence checks")
    parser.add_argument("--crate", action="append", dest="crates", help="Restrict to specific crate name(s)")
    args = parser.parse_args(argv)

    env = load_rust_env(
        args.manifest,
        verify_files=not args.no_verify_files,
        verify_sha256=args.verify_sha256,
        crates=args.crates,
    )
    if args.shell:
        print(format_shell_exports(env))
    else:
        print(json.dumps(env, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
