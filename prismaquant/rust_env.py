"""Export pinned Rust engine environment variables from a manifest.

Launchers (such as Stage 3 PACT ``price``/``solve``/``report`` on ``x86_64``)
call :func:`load_rust_env` or :func:`format_shell_exports` against a published
``manifest.json`` (schema ``prismaquant.rust_bins_manifest.v1``) so every Rust
bridge receives its exact artifact path, SHA-256 pin, and engine mode without
duplicating paths or hashes in shell scripts. The crate contract and the
manifest checks are in :mod:`prismaquant.rust_engines`.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import shlex
import sys

from .rust_engines import (
    _ENV_KEY_RE,
    ALLOWED_ENV_KEYS,
    KNOWN_CRATES,
    MANIFEST_SCHEMA,
    MANIFESTS_INDEX_SCHEMA,
    RustEnvError,
    _load_rust_env_doc,
    _manifest_object_pairs,
)

__all__ = ["ALLOWED_ENV_KEYS", "KNOWN_CRATES", "MANIFEST_SCHEMA", "MANIFESTS_INDEX_SCHEMA", "RustEnvError",
           "format_shell_exports", "load_rust_env", "main"]


def load_rust_env(
    manifest_path: str | Path,
    *,
    verify_files: bool = True,
    verify_sha256: bool = True,
    crates: Iterable[str] | None = None,
    expected_arch: str | None = None,
) -> dict[str, str]:
    """Read ``manifest_path`` and return the pinned environment variable mapping.

    Raises :class:`RustEnvError` on schema mismatch, architecture mismatch,
    unknown or duplicate crate entries, mismatched env-var contracts,
    missing/symlink/non-regular artifact files, or SHA-256 mismatch.

    Unpinned consumers (``sha256_env is None``) always have their SHA-256
    verified on the open ``O_NOFOLLOW`` file descriptor whenever
    ``verify_files=True``.
    """
    path = Path(manifest_path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_manifest_object_pairs)
    except RustEnvError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise RustEnvError(f"cannot read rust manifest {path}: {exc}") from exc

    return _load_rust_env_doc(
        doc,
        source=str(path),
        verify_files=verify_files,
        verify_sha256=verify_sha256,
        crates=crates,
        expected_arch=expected_arch,
    )


def format_shell_exports(env: Mapping[str, str]) -> str:
    """Format ``env`` as ``export KEY='VALUE'`` lines suitable for bash scripts.

    Validates every key against :data:`ALLOWED_ENV_KEYS` and strict POSIX env
    syntax to prevent shell injection.
    """
    lines: list[str] = []
    for key, value in sorted(env.items()):
        if not isinstance(key, str) or key not in ALLOWED_ENV_KEYS or not _ENV_KEY_RE.fullmatch(key):
            raise RustEnvError(f"disallowed env key for shell export: {key!r}")
        if not isinstance(value, str) or "\x00" in value:
            raise RustEnvError(f"invalid env value for {key!r}")
        lines.append(f"export {key}={shlex.quote(value)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit pinned Rust env vars from a manifest.json.")
    parser.add_argument("manifest", help="Path to manifest.json")
    parser.add_argument("--shell", action="store_true", help="Emit bash export lines instead of JSON")
    parser.add_argument("--verify-sha256", action="store_true", help="Verify SHA-256 of every artifact (default)")
    parser.add_argument("--no-verify-files", action="store_true", help="Skip filesystem existence/hash checks")
    parser.add_argument("--arch", default=None, help="Expected architecture (defaults to platform.machine())")
    parser.add_argument("--crate", action="append", dest="crates", help="Restrict to specific crate name(s)")
    args = parser.parse_args(argv)

    verify = not args.no_verify_files
    env = load_rust_env(
        args.manifest,
        verify_files=verify,
        verify_sha256=verify,
        crates=args.crates,
        expected_arch=args.arch,
    )
    if args.shell:
        print(format_shell_exports(env))
    else:
        print(json.dumps(env, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
