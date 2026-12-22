"""Run the pinned Rust route trace reader for every rank and trace size.

Check the executable and its digest before each call. Run the sealed copy
and validate the reply before the gate compares it with the artifact.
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

from .contract_checks import strict_json_loads
from .digests import chunks_sha256hex, is_sha256hex
from .rust_engines import locate_engine

BINARY_ENV = "PQ_FRONTIER_TRACE_RS"
PIN_ENV = "PQ_FRONTIER_TRACE_RS_SHA256"
TRACE_SCHEMA = "prismaquant.frontier_trace_rs.trace.v1"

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
    """The engine is unusable or returned an invalid reply."""


class TraceDeclined(FrontierTraceRsError):
    """The engine could not produce an observation from the trace."""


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


def _pinned_engine_config() -> tuple[str, str]:
    path, pin = locate_engine("pq-frontier-trace-rs")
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


def _ft_exchange(memfd: int, request: bytes) -> bytes:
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
        raise TraceDeclined("pq-frontier-trace-rs declined the trace")
    if done.returncode != 0:
        raise FrontierTraceRsError(
            f"pq-frontier-trace-rs exited {done.returncode}: {done.stderr.decode(errors='replace')[:2000]}")
    return done.stdout


def route_trace(payload: bytes | str | dict) -> tuple[dict, str, dict, dict | None]:
    """Return the checked header, grade, histogram data and optional exact module map."""
    memfd = _ft_engine(_pinned_engine_config())
    try:
        if isinstance(payload, dict):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        if not isinstance(payload, bytes):
            raise TypeError("expected bytes, text or a JSON object")
    except (TypeError, ValueError, RecursionError) as exc:
        raise TraceDeclined(f"cannot encode route trace: {exc}") from exc
    return _checked_trace(_ft_exchange(memfd, payload))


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


def decode_trace_json(payload: bytes | str, duplicate=lambda key: ValueError(f"duplicate JSON key {key!r}")):
    """Read trace JSON with the engine's duplicate-key and Unicode checks."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    doc = strict_json_loads(payload, duplicate=duplicate,
                            constant=lambda name: ValueError(f"non-finite constant {name}"))
    _require_plain(doc)
    return doc


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _header_ok(header, exact: bool) -> bool:
    """Check the identity fields required for this grade."""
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
        doc = decode_trace_json(reply, lambda _: ValueError("duplicate key"))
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
