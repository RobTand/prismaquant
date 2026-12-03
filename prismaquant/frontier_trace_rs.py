"""Opt-in Rust engine for the Tessera route-trace analysis (#5662).

``rust/crates/pq-frontier-trace-rs`` parses one rank's route trace and derives its identity grade, served
histogram and exact served modules, the four values ``tessera_route_trace_gate._compare_route_traces`` takes from
``parse_route_trace_document``, ``trace_identity``, ``served_histogram`` and ``exact_served_modules``.
It answers only the success path: every condition on which Python raises is a decline, so Python words the refusal.

Python stays the reference and the default. This leaf module imports only the standard library and ``digests``,
which itself imports only the standard library. The bootstrap hot spot of ``point_dispersion`` is
``measured_runtime_prices.bootstrap_sum``, owned by ``pq-measured-prices-rs`` (#5646); it is not repeated here.

Configuration is checked before any input is looked at. With neither variable set, ``route_trace`` returns
``None`` and the caller runs its Python reference. If either is set, both must be valid:

* ``PQ_FRONTIER_TRACE_RS``: the absolute path of the binary, with no ``//`` prefix, no empty, ``.`` or ``..``
  component, and no symlink in any component. The leaf must be a regular file the caller may execute.
* ``PQ_FRONTIER_TRACE_RS_SHA256``: the binary's SHA-256, 64 lowercase hex digits.

The binary is read into a sealed ``memfd`` while it is hashed, the hash must equal the pin, and the sealed copy is
what runs, so the hash binds the bytes that execute. The file is read and hashed on every call. A sealed copy is kept for the
life of the process, keyed by its verified digest, and is never closed, so a descriptor is never closed under a thread
that uses it.

``None`` means "Python answers": the config is unset, the input is outside the domain the engine reproduces
exactly, or the engine declined it with exit status 2 and no output. Every other outcome (a crash, a non-zero
status, a timeout, a malformed or out-of-range reply) raises :class:`FrontierTraceRsError`.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import stat
import subprocess
import sys
import threading
from collections import Counter
from contextlib import ExitStack

from .digests import chunks_sha256hex, is_sha256hex

BINARY_ENV = "PQ_FRONTIER_TRACE_RS"
PIN_ENV = "PQ_FRONTIER_TRACE_RS_SHA256"
ALWAYS_ENV = "PQ_FRONTIER_TRACE_RS_ALWAYS"  # "1": ignore the size floor, for differential runs
TRACE_SCHEMA = "prismaquant.frontier_trace_rs.trace.v1"

#: Below this size the engine's process start costs more than Python's own pass
#: (docs/measurements/2026-12-03-pq-frontier-trace-rs-benchmark.md).
MIN_TRACE_BYTES = 3_000_000

_MAX_BINARY_BYTES = 256 << 20
_TIMEOUT_S = 3600
# Linux UAPI numbers: a portable CPython build can lack the os/fcntl names (io_buffers.py documents it).
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # SEAL, SHRINK, GROW, WRITE
_MFD_FLAGS = getattr(os, "MFD_CLOEXEC", 0x1) | getattr(os, "MFD_ALLOW_SEALING", 0x2)
_HEADER_FIELDS = ("rank", "world_size", "rank_source", "rank_conflict", "platform", "identity_version")

_lock = threading.Lock()  # guards _sealed
_libc_lock = threading.Lock()  # guards _libc_memfd_create
_sealed: dict[str, int] = {}  # append-only: verified SHA-256 -> sealed memfd, never closed
_libc_memfd_create = None


class FrontierTraceRsError(RuntimeError):
    """The configured engine is unusable or answered wrongly. This is never a Python fallback."""


def _ft_memfd_create(name: str) -> int:
    global _libc_memfd_create
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, _MFD_FLAGS)
    with _libc_lock:
        if _libc_memfd_create is None:
            call = ctypes.CDLL(None, use_errno=True).memfd_create
            call.argtypes = (ctypes.c_char_p, ctypes.c_uint)
            call.restype = ctypes.c_int
            _libc_memfd_create = call
    fd = _libc_memfd_create(name.encode(), _MFD_FLAGS)
    if fd == -1:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _write_all(fd: int, data) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _pinned_engine_config() -> tuple[str, str] | None:
    path, pin = os.environ.get(BINARY_ENV), os.environ.get(PIN_ENV)
    if path is None and pin is None:
        return None
    if not path or path != path.strip() or not path.startswith("/") or path.startswith("//"):
        raise FrontierTraceRsError(f"{BINARY_ENV} must be an absolute path with no surrounding space and no // prefix")
    if any(part in ("", ".", "..") for part in path[1:].split("/")):
        raise FrontierTraceRsError(f"{BINARY_ENV} must not name an empty, . or .. component")
    if not is_sha256hex(pin):
        raise FrontierTraceRsError(f"{PIN_ENV} must be the binary's SHA-256 as 64 lowercase hex digits")
    return path, pin


def _open_leaf(path: str) -> int:
    """The binary's descriptor, opened without following a symlink in any component.

    Every descriptor has an owner from the moment it exists: the directories close together when their scope
    ends, and the leaf closes unless this function returns it, even when a close raises ``BaseException``.
    """
    parts = path[1:].split("/")
    flags = os.O_RDONLY | os.O_CLOEXEC
    try:
        with ExitStack() as keep:
            with ExitStack() as directories:
                fd = os.open("/", flags | os.O_DIRECTORY)
                directories.callback(os.close, fd)
                for part in parts[:-1]:
                    fd = os.open(part, flags | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    directories.callback(os.close, fd)
                leaf = os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                keep.callback(os.close, leaf)
            keep.pop_all()
            return leaf
    except OSError as exc:
        raise FrontierTraceRsError(f"cannot open {path} without following a symlink: {exc}") from exc


def _ft_may_execute(info: os.stat_result) -> bool:
    """Whether the caller's effective identity may execute a file with this owner and mode."""
    euid = os.geteuid()
    if euid == 0:
        return bool(info.st_mode & 0o111)
    if info.st_uid == euid:
        return bool(info.st_mode & 0o100)
    if info.st_gid == os.getegid() or info.st_gid in os.getgroups():
        return bool(info.st_mode & 0o010)
    return bool(info.st_mode & 0o001)


def _read_binary(source: int, path: str) -> list[bytes]:
    chunks, size = [], 0
    while chunk := os.read(source, 1 << 20):
        size += len(chunk)
        if size > _MAX_BINARY_BYTES:
            raise FrontierTraceRsError(f"{path} is over {_MAX_BINARY_BYTES} bytes")
        chunks.append(chunk)
    return chunks


def _sealed_copy(chunks: list[bytes]) -> int:
    """A sealed ``memfd`` holding exactly these bytes."""
    memfd = -1
    try:
        memfd = _ft_memfd_create("pq-frontier-trace-rs")
        for chunk in chunks:
            _write_all(memfd, chunk)
        fcntl.fcntl(memfd, _F_ADD_SEALS, _SEALS)
        return memfd
    except BaseException:
        if memfd >= 0:
            os.close(memfd)
        raise


def _ft_engine(config: tuple[str, str]) -> int:
    """The sealed engine's descriptor, or an error.

    Every check runs on every call, before any input is judged, and the file's bytes are read and hashed every time:
    a stat that looks unchanged proves nothing about the bytes. The copy is keyed by the verified digest.
    """
    path, pin = config
    try:
        source = _open_leaf(path)
        try:
            info = os.fstat(source)
            if not stat.S_ISREG(info.st_mode):
                raise FrontierTraceRsError(f"{path} is not a regular file")
            if not _ft_may_execute(info):
                raise FrontierTraceRsError(f"{path} is not executable by this process")
            chunks = _read_binary(source, path)
        finally:
            os.close(source)
        digest = chunks_sha256hex(chunks)
        if digest != pin:
            raise FrontierTraceRsError(f"{path} does not hash to {PIN_ENV}")
        with _lock:
            memfd = _sealed.get(digest)
            if memfd is None:
                memfd = _sealed[digest] = _sealed_copy(chunks)
        return memfd
    except OSError as exc:
        raise FrontierTraceRsError(f"cannot check or read {path}: {exc}") from exc


def _ft_exchange(memfd: int, request: bytes) -> bytes | None:
    stdin = -1
    try:
        stdin = _ft_memfd_create("pq-frontier-trace-rs-request")  # one file, not a 4 KiB-at-a-time pipe
        _write_all(stdin, request)
        os.lseek(stdin, 0, os.SEEK_SET)
        done = subprocess.run([f"/proc/self/fd/{memfd}", "trace", str(sys.get_int_max_str_digits())], stdin=stdin, capture_output=True,
                              pass_fds=(memfd,), env={}, timeout=_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FrontierTraceRsError(f"pq-frontier-trace-rs did not run: {exc}") from exc
    finally:
        if stdin >= 0:
            os.close(stdin)
    if done.returncode == 2 and not done.stdout:
        return None
    if done.returncode != 0:
        raise FrontierTraceRsError(
            f"pq-frontier-trace-rs exited {done.returncode}: {done.stderr.decode(errors='replace')[:2000]}")
    return done.stdout


def route_trace(payload) -> tuple[dict, str, dict, dict | None] | None:
    """``(header, grade, served, exact modules or None)`` of one rank's trace document, or ``None``.

    The same four values ``tessera_route_trace_gate`` derives with ``parse_route_trace_document``,
    ``trace_identity``, ``served_histogram`` and ``exact_served_modules``.
    """
    config = _pinned_engine_config()
    if config is None:
        return None
    memfd = _ft_engine(config)
    if type(payload) not in (bytes, str):
        return None
    try:
        request = payload if type(payload) is bytes else payload.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(request) < (0 if os.environ.get(ALWAYS_ENV) == "1" else MIN_TRACE_BYTES):
        return None
    reply = _ft_exchange(memfd, request)
    return None if reply is None else _checked_trace(reply)


def _json_object(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _ft_reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def _require_plain(value) -> None:
    """Refuse what the engine never writes: a lone surrogate (it cannot encode) or a non-finite number."""
    if type(value) is str:
        value.encode("utf-8")
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite number")
    elif type(value) is list:
        for item in value:
            _require_plain(item)
    elif type(value) is dict:
        for key, item in value.items():
            _require_plain(key)
            _require_plain(item)


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _header_ok(header, exact: bool) -> bool:
    """The header ``parse_trace_header`` and ``trace_identity`` would have returned for this grade."""
    if type(header) is not dict or list(header) != [*_HEADER_FIELDS, "present"]:
        return False
    present = header["present"]
    rank, world, source, conflict, platform, version = (header[f] for f in _HEADER_FIELDS)
    ok = (_is_text_list(present) and set(present) <= set(_HEADER_FIELDS)
          and all(header[f] is None for f in _HEADER_FIELDS if f not in present)
          and all(v is None or _count(v) for v in (rank, world))
          and (rank is None or world is None or 0 <= rank < world)
          and (platform is None or type(platform) is str)
          and (version is None or type(version) is int))
    if not exact:
        return ok and version is None
    return (ok and rank is not None and world is not None and source == "torch.distributed"
            and "rank_conflict" in present and conflict is None and platform not in (None, "") and version == 1)


def _is_text_list(value) -> bool:
    return (type(value) is list and all(type(x) is str and x for x in value)
            and value == sorted(set(value)))


def _checked_trace(reply: bytes) -> tuple[dict, str, dict, dict | None]:
    try:
        doc = json.loads(reply.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=_ft_reject_constant)
        _require_plain(doc)
        histogram, modules, header = doc["histogram"], doc["modules"], doc["header"]
        grade, tokens = doc["grade"], doc["token_counts"]
        exact = grade == "exact"
        counts_ok = (type(histogram) is dict and histogram and list(histogram) == sorted(histogram)
                     and all(type(k) is str and k and type(v) is int and v > 0 for k, v in histogram.items()))
        modules_ok = (modules is None if not exact else type(modules) is dict and modules
                      and list(modules) == sorted(modules)
                      and all(type(k) is str and k and type(v) is str for k, v in modules.items())
                      and Counter(modules.values()) == histogram)
        header_ok = _header_ok(header, exact)
        if not (type(doc) is dict
                and doc.keys() == {"schema", "grade", "header", "histogram", "token_counts", "symbols",
                                   "decoders", "residencies", "modules"}
                and doc["schema"] == TRACE_SCHEMA and grade in ("exact", "histogram")
                and counts_ok and modules_ok and header_ok
                and type(tokens) is list and tokens and tokens == sorted(set(tokens))
                and all(type(t) is int and t >= 0 for t in tokens)
                and all(_is_text_list(doc[k]) and doc[k] for k in ("symbols", "decoders", "residencies"))):
            raise ValueError("fields do not satisfy the trace reply contract")
    except (ValueError, KeyError, TypeError, RecursionError) as exc:  # UnicodeError is a ValueError
        raise FrontierTraceRsError(f"malformed trace reply: {exc}") from exc
    served = {"histogram": histogram, "token_counts": tokens, "symbols": doc["symbols"],
              "decoders": doc["decoders"], "residencies": doc["residencies"]}
    return header, grade, served, modules
