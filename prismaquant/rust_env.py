"""Load pinned Rust engine environment variables from a published manifest.

Launchers (such as Stage 3 PACT ``price``/``solve``/``report`` on ``x86_64``)
call :func:`load_rust_env` or :func:`format_shell_exports` against a published
``manifest.json`` (schema ``prismaquant.rust_bins_manifest.v1``) so every Rust
bridge receives its exact artifact path, SHA-256 pin, and engine mode without
duplicating paths or hashes in shell scripts.

Imports only the Python standard library and ``prismaquant.digests`` (itself
stdlib-only) so it remains a leaf of the import graph.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
import platform
import posixpath
import re
import shlex
import stat
import sys

from .digests import file_digest_sha256hex, is_sha256hex

MANIFEST_SCHEMA = "prismaquant.rust_bins_manifest.v1"

# Exact hardcoded contract for every known Rust crate:
# crate_name -> (path_env, sha256_env_or_None, (mode_env, mode_value)_or_None)
KNOWN_CRATES: dict[str, tuple[str, str | None, tuple[str, str] | None]] = {
    "pact-solve-rs": ("PACT_SOLVE_RS", "PACT_SOLVE_RS_SHA256", None),
    "pq-alloc-candidates-rs": ("PQ_ALLOC_CANDIDATES_RS", "PQ_ALLOC_CANDIDATES_RS_SHA256", None),
    "pq-allocator-core-rs": (
        "PQ_ALLOCATOR_CORE_RS_LIB",
        "PQ_ALLOCATOR_CORE_RS_SHA256",
        ("PQ_ALLOCATOR_CORE_ENGINE", "rust"),
    ),
    "pq-anchored-cost-rs": (
        "PQ_ANCHORED_COST_RS_LIB",
        "PQ_ANCHORED_COST_RS_SHA256",
        ("PQ_ANCHORED_COST_ENGINE", "rust"),
    ),
    "pq-catalog-rs": ("PQ_CATALOG_RS", "PQ_CATALOG_RS_SHA256", None),
    "pq-frontier-trace-rs": ("PQ_FRONTIER_TRACE_RS", "PQ_FRONTIER_TRACE_RS_SHA256", None),
    "pq-graph-rs": ("PQ_GRAPH_RS_BIN", None, None),
    "pq-joint-quanta-rs": (
        "PQ_JOINT_QUANTA_RS",
        "PQ_JOINT_QUANTA_RS_SHA256",
        # The engine declines what the Python reference must answer, including its refusals.
        ("PQ_JOINT_QUANTA_RS_MODE", "auto"),
    ),
    "pq-measured-prices-rs": (
        "PRISMAQUANT_MEASURED_PRICES_RS",
        "PRISMAQUANT_MEASURED_PRICES_RS_SHA256",
        None,
    ),
    "pq-rate-surface-rs": ("PQ_RATE_SURFACE_RS", "PQ_RATE_SURFACE_RS_SHA256", None),
    "pq-resource-report-rs": ("PQ_RESOURCE_REPORT_RS", "PQ_RESOURCE_REPORT_RS_SHA256", None),
    "pq-shipcard-rs": ("PQ_SHIPCARD_RS", "PQ_SHIPCARD_RS_SHA256", None),
    "pq-tessera-allocator-rs": ("PQ_TESSERA_ALLOCATOR_RS", None, None),
}

_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
ALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    key
    for path_env, sha_env, mode_pair in KNOWN_CRATES.values()
    for key in (path_env, sha_env, mode_pair[0] if mode_pair is not None else None)
    if key is not None
)


class RustEnvError(ValueError):
    """Raised when a Rust binary manifest or its referenced artifacts fail validation."""


def _manifest_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise RustEnvError(f"duplicate JSON key in rust manifest: {key!r}")
        out[key] = value
    return out


def _validate_normalized_abs_path(raw: object, crate: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise RustEnvError(f"crate {crate!r} path must be a non-empty string")
    if "\x00" in raw or raw != raw.strip():
        raise RustEnvError(f"crate {crate!r} path contains NUL or surrounding whitespace: {raw!r}")
    if not raw.startswith("/") or posixpath.normpath(raw) != raw:
        raise RustEnvError(f"crate {crate!r} path must be a normalized absolute path: {raw!r}")
    return raw


def _open_artifact_nofollow(art_path: str, *, crate: str) -> int:
    parts = [part for part in art_path.split("/") if part]
    if not parts:
        raise RustEnvError(f"crate {crate!r} path must name a file: {art_path!r}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    leaf_flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_fd = os.open("/", dir_flags)
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        return os.open(parts[-1], leaf_flags, dir_fd=dir_fd)
    except OSError as exc:
        raise RustEnvError(
            f"crate {crate!r} artifact cannot be opened without following symlinks: {art_path} ({exc})"
        ) from exc
    finally:
        os.close(dir_fd)


def _verify_artifact_fd(art_path: str, expected_sha256: str, *, crate: str, verify_sha256: bool) -> None:
    fd = _open_artifact_nofollow(art_path, crate=crate)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RustEnvError(f"crate {crate!r} artifact is not a regular file: {art_path}")
        if verify_sha256:
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                actual = file_digest_sha256hex(handle)
            if actual != expected_sha256:
                raise RustEnvError(
                    f"crate {crate!r} sha256 mismatch for {art_path}: expected {expected_sha256}, got {actual}"
                )
    finally:
        if fd >= 0:
            os.close(fd)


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

    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise RustEnvError(
            f"unexpected rust manifest schema in {path}: {doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}"
        )

    target_arch = platform.machine() if expected_arch is None else expected_arch
    manifest_arch = doc.get("arch")
    if not isinstance(manifest_arch, str) or not manifest_arch or manifest_arch != target_arch:
        raise RustEnvError(
            f"rust manifest {path} arch {manifest_arch!r} does not match expected arch {target_arch!r}"
        )

    crates_doc = doc.get("crates")
    if not isinstance(crates_doc, dict) or not crates_doc:
        raise RustEnvError(f"rust manifest {path} has no crates table")

    unknown_in_manifest = sorted(set(crates_doc) - set(KNOWN_CRATES))
    if unknown_in_manifest:
        raise RustEnvError(f"unknown crate(s) in manifest {path}: {', '.join(unknown_in_manifest)}")

    if crates is None:
        selected = sorted(crates_doc)
    else:
        selected = list(dict.fromkeys(crates))
        unknown = [name for name in selected if name not in KNOWN_CRATES or name not in crates_doc]
        if unknown:
            raise RustEnvError(f"unknown crate(s) requested from {path}: {', '.join(unknown)}")

    env: dict[str, str] = {}

    def _set_env(key: str, value: str, crate: str) -> None:
        if key not in ALLOWED_ENV_KEYS or not _ENV_KEY_RE.fullmatch(key):
            raise RustEnvError(f"crate {crate!r} attempted to set disallowed env key {key!r}")
        if key in env:
            raise RustEnvError(f"conflicting env key {key!r} while loading crate {crate!r}")
        env[key] = value

    for name in selected:
        entry = crates_doc[name]
        if not isinstance(entry, dict):
            raise RustEnvError(f"crate {name!r} entry must be an object")

        exp_path_env, exp_sha_env, exp_mode_pair = KNOWN_CRATES[name]
        art_path = _validate_normalized_abs_path(entry.get("path"), name)
        path_env = entry.get("path_env")
        sha256 = entry.get("sha256")
        sha_env = entry.get("sha256_env")
        mode_env = entry.get("mode_env")
        mode_value = entry.get("mode_value")

        if path_env != exp_path_env:
            raise RustEnvError(f"crate {name!r} path_env must be {exp_path_env!r}, got {path_env!r}")
        if sha_env != exp_sha_env:
            raise RustEnvError(f"crate {name!r} sha256_env must be {exp_sha_env!r}, got {sha_env!r}")
        if not is_sha256hex(sha256):
            raise RustEnvError(f"crate {name!r} has invalid lowercase sha256")

        if exp_mode_pair is None:
            if mode_env is not None or mode_value is not None:
                raise RustEnvError(f"crate {name!r} does not accept mode_env/mode_value")
        else:
            exp_mode_env, exp_mode_val = exp_mode_pair
            if mode_env != exp_mode_env or mode_value != exp_mode_val:
                raise RustEnvError(
                    f"crate {name!r} requires {exp_mode_env}={exp_mode_val!r}, got {mode_env!r}={mode_value!r}"
                )

        if exp_sha_env is None and not verify_files:
            raise RustEnvError(
                f"crate {name!r} has no consumer sha256 pin and cannot be exported with verify_files=False"
            )
        if verify_files or verify_sha256:
            # Always verify SHA-256 for unpinned consumers (exp_sha_env is None).
            must_hash = verify_sha256 or (exp_sha_env is None)
            _verify_artifact_fd(art_path, sha256, crate=name, verify_sha256=must_hash)

        _set_env(exp_path_env, art_path, name)
        if exp_sha_env is not None:
            _set_env(exp_sha_env, sha256, name)
        if exp_mode_pair is not None:
            _set_env(exp_mode_pair[0], exp_mode_pair[1], name)

    return dict(sorted(env.items()))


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
