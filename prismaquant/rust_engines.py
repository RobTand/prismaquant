"""Resolve Rust engines from explicit settings, the checkout, then the fleet.

Only callers with a Python implementation use optional_engine. A configured
or mounted engine must pass the same checks in every installation.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import fcntl
import json
import os
from pathlib import Path
import platform
import posixpath
import re
import stat

from .digests import chunks_sha256hex, file_digest_sha256hex, is_sha256hex

MANIFEST_SCHEMA = "prismaquant.rust_bins_manifest.v1"
MANIFESTS_INDEX_SCHEMA = "prismaquant.rust_bins_manifests.v1"
DEFAULT_MANIFESTS_PATH = Path(__file__).resolve().with_name("rust_bins_manifests.json")

# Exact hardcoded contract for every known Rust crate:
# crate_name -> (path_env, sha256_env_or_None, (mode_env, accepted mode values)_or_None);
# the first mode value is the one the Bazel test runtime sets.
KNOWN_CRATES: dict[str, tuple[str, str | None, tuple[str, tuple[str, ...]] | None]] = {
    "pact-solve-rs": ("PACT_SOLVE_RS", "PACT_SOLVE_RS_SHA256", None),
    "pq-alloc-candidates-rs": ("PQ_ALLOC_CANDIDATES_RS", "PQ_ALLOC_CANDIDATES_RS_SHA256", None),
    "pq-allocator-core-rs": (
        "PQ_ALLOCATOR_CORE_RS_LIB",
        "PQ_ALLOCATOR_CORE_RS_SHA256",
        ("PQ_ALLOCATOR_CORE_ENGINE", ("rust",)),
    ),
    "pq-anchored-cost-rs": (
        "PQ_ANCHORED_COST_RS_LIB",
        "PQ_ANCHORED_COST_RS_SHA256",
        ("PQ_ANCHORED_COST_ENGINE", ("rust",)),
    ),
    "pq-catalog-rs": ("PQ_CATALOG_RS", "PQ_CATALOG_RS_SHA256", None),
    "pq-frontier-trace-rs": ("PQ_FRONTIER_TRACE_RS", "PQ_FRONTIER_TRACE_RS_SHA256", None),
    "pq-graph-rs": ("PQ_GRAPH_RS_BIN", None, None),
    "pq-io-rs": ("PQ_IO_RS", "PQ_IO_RS_SHA256", None),
    "pq-joint-quanta-rs": (
        "PQ_JOINT_QUANTA_RS",
        "PQ_JOINT_QUANTA_RS_SHA256",
        # The engine declines what the Python reference must answer, including its refusals:
        # Bazel tests run auto, and the published fleet manifests pin rust.
        ("PQ_JOINT_QUANTA_RS_MODE", ("auto", "rust")),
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
# A crate whose manifest contract names no pin variable still exports its manifest SHA-256 under
# this name, so a child process runs the verified bytes; an operator may name the binary alone.
PIN_EXPORTS: dict[str, str] = {"pq-tessera-allocator-rs": "PQ_TESSERA_ALLOCATOR_RS_SHA256"}
ALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    key
    for path_env, sha_env, mode_pair in KNOWN_CRATES.values()
    for key in (path_env, sha_env, mode_pair[0] if mode_pair is not None else None)
    if key is not None
) | frozenset(PIN_EXPORTS.values())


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


def _load_rust_env_doc(
    doc: object,
    *,
    source: str,
    verify_files: bool = True,
    verify_sha256: bool = True,
    crates: Iterable[str] | None = None,
    expected_arch: str | None = None,
) -> dict[str, str]:
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise RustEnvError(
            f"unexpected rust manifest schema in {source}: {doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}"
        )

    target_arch = platform.machine() if expected_arch is None else expected_arch
    manifest_arch = doc.get("arch")
    if not isinstance(manifest_arch, str) or not manifest_arch or manifest_arch != target_arch:
        raise RustEnvError(
            f"rust manifest {source} arch {manifest_arch!r} does not match expected arch {target_arch!r}"
        )

    crates_doc = doc.get("crates")
    if not isinstance(crates_doc, dict) or not crates_doc:
        raise RustEnvError(f"rust manifest {source} has no crates table")

    unknown_in_manifest = sorted(set(crates_doc) - set(KNOWN_CRATES))
    if unknown_in_manifest:
        raise RustEnvError(f"unknown crate(s) in manifest {source}: {', '.join(unknown_in_manifest)}")

    if crates is None:
        selected = sorted(crates_doc)
    else:
        selected = list(dict.fromkeys(crates))
        unknown = [name for name in selected if name not in KNOWN_CRATES or name not in crates_doc]
        if unknown:
            raise RustEnvError(f"unknown crate(s) requested from {source}: {', '.join(unknown)}")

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
            exp_mode_env, exp_mode_vals = exp_mode_pair
            if mode_env != exp_mode_env or mode_value not in exp_mode_vals:
                raise RustEnvError(
                    f"crate {name!r} requires {exp_mode_env}={' or '.join(map(repr, exp_mode_vals))}, "
                    f"got {mode_env!r}={mode_value!r}"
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
        if exp_sha_env is not None or name in PIN_EXPORTS:
            _set_env(exp_sha_env or PIN_EXPORTS[name], sha256, name)
        if exp_mode_pair is not None:
            _set_env(exp_mode_pair[0], mode_value, name)

    return dict(sorted(env.items()))


#: Written by BUILD_COMMAND: the engines built from this checkout, in MANIFEST_SCHEMA.
_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MANIFEST_PATH = _ROOT / "rust" / "target" / "engines.json"
CRATES_ROOT = _ROOT / "rust" / "crates"
BUILD_SCRIPT = Path(f"{_ROOT}/tools/build_rust_engines.py")
BUILD_COMMAND = f"python {BUILD_SCRIPT.relative_to(_ROOT)}"
_engines: dict[str, tuple[str, str | None]] = {}


def crate_source_sha256(crate: str) -> str:
    """SHA-256 over the build inputs of ``rust/crates/<crate>``: the ``rust/`` workspace Cargo files, its own
    Cargo files, ``build.rs`` and ``src/``."""
    root = CRATES_ROOT / crate
    files = [path for path in (CRATES_ROOT.parent / "Cargo.toml", CRATES_ROOT.parent / "Cargo.lock",
                               root / "Cargo.toml", root / "Cargo.lock", root / "build.rs") if path.is_file()]
    def frames():
        for path in files + sorted(p for p in (root / "src").rglob("*") if p.is_file()):
            name, data = path.relative_to(CRATES_ROOT.parent).as_posix().encode(), path.read_bytes()
            yield len(name).to_bytes(8, "little") + name + len(data).to_bytes(8, "little")
            yield data
    return chunks_sha256hex(frames())


def _absent(path: Path) -> bool:
    """Only ENOENT means absent. A symlink or an access error must not select Python."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _manifest_docs() -> Iterable[tuple[str, object]]:
    """This checkout's build, then the published fleet build."""
    if not _absent(LOCAL_MANIFEST_PATH):
        yield str(LOCAL_MANIFEST_PATH), json.loads(
            LOCAL_MANIFEST_PATH.read_text(encoding="utf-8"), object_pairs_hook=_manifest_object_pairs)
    if _absent(DEFAULT_MANIFESTS_PATH):
        return
    index = json.loads(DEFAULT_MANIFESTS_PATH.read_text(encoding="utf-8"), object_pairs_hook=_manifest_object_pairs)
    if (not isinstance(index, dict) or index.get("schema") != MANIFESTS_INDEX_SCHEMA
            or not isinstance(index.get("architectures"), dict)):
        raise RustEnvError(f"invalid rust manifest index in {DEFAULT_MANIFESTS_PATH}")
    arch = platform.machine()
    if arch in index["architectures"]:
        yield f"{DEFAULT_MANIFESTS_PATH}[{arch}]", index["architectures"][arch]


def fleet_root(arch: str) -> str:
    """The directory of the published ``arch`` engines, which a container mounts read-only."""
    doc = json.loads(DEFAULT_MANIFESTS_PATH.read_text(encoding="utf-8"), object_pairs_hook=_manifest_object_pairs)
    crates = (doc.get("architectures") or {}).get(arch, {}).get("crates") if doc.get("schema") == MANIFESTS_INDEX_SCHEMA else None
    if not isinstance(crates, dict) or not crates:
        raise RustEnvError(f"{DEFAULT_MANIFESTS_PATH.name} publishes no {arch} engines")
    return _fleet_root(crates, arch)


def _fleet_root(crates: dict, arch: str) -> str:
    root = posixpath.commonpath([posixpath.dirname(_validate_normalized_abs_path(
        entry.get("path") if isinstance(entry, dict) else None, crate)) for crate, entry in crates.items()])
    if root in ("/", "/mnt", "/mnt/shared"):
        raise RustEnvError(f"the published {arch} engines share no private directory: {root}")
    return root


def _missing_engine(crate: str) -> RustEnvError:
    path, pin, _ = KNOWN_CRATES[crate]
    message = f"no {crate} engine: set {path}"
    if CRATES_ROOT.is_dir() and BUILD_SCRIPT.is_file():
        message += f", or build the engines with {BUILD_COMMAND}"
    elif pin:
        message += f" and {pin} for a trusted build"
    return RustEnvError(message)


def locate_engine(crate: str, environ: Mapping[str, str] | None = None) -> tuple[str, str | None]:
    """Require an engine even in an installation without native libraries."""
    engine = optional_engine(crate, environ)
    if engine is None:
        raise _missing_engine(crate)
    return engine


def optional_engine(crate: str, environ: Mapping[str, str] | None = None) -> tuple[str, str | None] | None:
    """Return None only outside a checkout, without an override or a fleet mount."""
    path_env, pin, mode = KNOWN_CRATES[crate]
    sha_env = pin or PIN_EXPORTS.get(crate)
    environ = os.environ if environ is None else environ
    if path_env in environ:
        return environ[path_env], environ.get(sha_env) if sha_env is not None else None
    if sha_env is not None and sha_env in environ:
        raise RustEnvError(f"{sha_env} is set without {path_env}")
    if crate in _engines:
        return _engines[crate]
    required = (pin is None or (mode is not None and mode[0] in environ)
                or not _absent(CRATES_ROOT) or not _absent(CRATES_ROOT.parent / "Cargo.toml"))
    for source, doc in _manifest_docs():
        crates = doc.get("crates") if isinstance(doc, dict) else None
        entry = crates.get(crate) if isinstance(crates, dict) else None
        if source == str(LOCAL_MANIFEST_PATH):
            required = True
            if not isinstance(entry, dict) or entry.get("source_sha256") != crate_source_sha256(crate):
                continue
        elif isinstance(entry, dict):
            directory = Path(_validate_normalized_abs_path(entry.get("path"), crate)).parent
            if _absent(directory):
                required = required or not _absent(Path(_fleet_root(crates, platform.machine())))
                if not required:
                    # Check the published pin and environment contract even without a mount.
                    _load_rust_env_doc(doc, source=source, crates=[crate], verify_files=False, verify_sha256=False)
                continue
        env = _load_rust_env_doc(doc, source=source, crates=[crate])
        _engines[crate] = env[path_env], entry["sha256"]
        return _engines[crate]
    if required:
        raise _missing_engine(crate)
    return None


def _engine_memfd(name: str, flags: int) -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, flags)
    import ctypes  # a Python built without the wrapper: call libc, whose signature we state

    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    libc.memfd_create.restype = ctypes.c_int
    fd = libc.memfd_create(name.encode(), flags)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return fd


def seal_engine(data: bytes, name: str) -> int:
    """A read-only descriptor of a sealed in-memory copy of ``data``, so the executed bytes cannot change."""
    flags = 1 | 2  # MFD_CLOEXEC | MFD_ALLOW_SEALING (some builds of os lack the names)
    try:
        writable = _engine_memfd(name, flags | 0x10)  # MFD_EXEC, known to kernels since 6.3
    except OSError:
        writable = _engine_memfd(name, flags)
    try:
        with os.fdopen(writable, "wb", closefd=False) as out:
            out.write(data)
        fcntl.fcntl(writable, 1033, 1 | 2 | 4 | 8)  # F_ADD_SEALS: SEAL | SHRINK | GROW | WRITE
        # exec refuses a file that any descriptor holds open for writing, so run from a read-only reopen.
        return os.open(f"/proc/self/fd/{writable}", os.O_RDONLY | os.O_CLOEXEC)
    finally:
        os.close(writable)
