"""Optional native engine for shipcard hashing (PQ #5649).

``PQ_SHIPCARD_RS`` names a ``rust/crates/pq-shipcard-rs`` binary by an absolute
normalized path, and ``PQ_SHIPCARD_RS_SHA256`` pins its SHA-256. Unset, every
call runs the Python reference. Set, the engine answers or declines input it
cannot prove it answers identically; a decline runs the reference, which
answers or raises its own refusal. The engine never writes a refusal.

The configuration is checked before any input is looked at, and every fault
raises ``RuntimeError``, never the ``OSError``/``ValueError`` a caller reads
as a refusal: one variable without the other, a malformed pin, a relative or
symlinked path, a non-regular or non-executable file, a digest mismatch, an
unknown ``PQ_SHIPCARD_RS_MODE``, a failed run or any reply outside the
contract. The verified bytes are copied into a sealed memfd and that
descriptor is executed, so the program that runs is the program that was
hashed. ``PQ_SHIPCARD_RS_MODE=compare`` runs both and raises when their JSON
differs. ``PQ_SHIPCARD_RS_THREADS`` bounds the engine's workers (default: this
process's CPU affinity; the engine also caps them at its own affinity).
"""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from collections import deque
from contextlib import ExitStack
from itertools import compress
from typing import Any, Callable

from .contract_checks import strict_json_loads
from .digests import bytes_sha256hex, is_sha256hex
from .io_buffers import SealedBuffer, open_owned

ENGINE = "PQ_SHIPCARD_RS"
PIN = "PQ_SHIPCARD_RS_SHA256"
_SC_SEALED: dict[str, SealedBuffer] = {}  # by verified SHA-256; never closed, a call may hold a duplicate


def _sc_fault(message: str) -> RuntimeError:
    return RuntimeError(f"{ENGINE}: {message}")


def _sc_may_execute(info: os.stat_result) -> bool:
    """Execute permission for this process's effective IDs, from the opened file's mode."""
    euid = os.geteuid()
    if euid == 0:
        return bool(info.st_mode & 0o111)
    if info.st_uid == euid:
        return bool(info.st_mode & stat.S_IXUSR)
    if info.st_gid == os.getegid() or info.st_gid in os.getgroups():
        return bool(info.st_mode & stat.S_IXGRP)
    return bool(info.st_mode & stat.S_IXOTH)


def _sc_read_executable(path: str) -> bytes:
    """The bytes of a regular, executable file reached with no symlink on the way."""
    if (path != path.strip() or "\x00" in path or not path.startswith("/") or path.startswith("//")
            or os.path.normpath(path) != path):
        raise _sc_fault(f"needs an absolute normalized path, not {path!r}")
    parts = path.split("/")[1:]
    # Not `with`: CPython 3.12 emits a line event on a `with` exit outside its
    # handler, so an interrupt there skips the close. The body closes the stack
    # itself as its last line, and `finally` closes it again (a no-op then).
    stack = ExitStack()
    try:
        parent = open_owned(stack, os.open, "/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        for part in parts[:-1]:
            parent = open_owned(stack, os.open, part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                dir_fd=parent)
        leaf = open_owned(stack, os.open, parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                          dir_fd=parent)
        info = os.fstat(leaf)
        if not stat.S_ISREG(info.st_mode) or not _sc_may_execute(info):
            raise _sc_fault(f"{path!r} is not a regular file this process may execute")
        chunks = []
        while chunk := os.read(leaf, 1 << 20):
            chunks.append(chunk)
        stack.close()
    except OSError as exc:
        raise _sc_fault(f"cannot read {path!r} without following a symlink: {exc}") from None
    finally:
        stack.close()
    payload = b"".join(chunks)
    if len(payload) != info.st_size:
        raise _sc_fault(f"{path!r} changed while it was read")
    return payload


def shipcard_engine() -> SealedBuffer | None:
    """The configured engine, verified now, in a sealed memfd; ``None`` when none is configured.

    Every call checks the configuration and rereads and rehashes the file, so a
    public entry point calls this before it looks at its own input.
    """
    path, pin = os.environ.get(ENGINE), os.environ.get(PIN)
    if os.environ.get("PQ_SHIPCARD_RS_MODE", "") not in ("", "compare"):
        raise _sc_fault(f"unknown PQ_SHIPCARD_RS_MODE {os.environ['PQ_SHIPCARD_RS_MODE']!r}")
    if path is None and pin is None:
        return None
    if not path or pin is None or not is_sha256hex(pin):
        raise _sc_fault(f"needs both {ENGINE} and {PIN}, a 64-digit lowercase SHA-256")
    _sc_threads()
    payload = _sc_read_executable(path)
    if bytes_sha256hex(payload) != pin:
        raise _sc_fault(f"{path!r} does not match {PIN}")
    if pin not in _SC_SEALED:
        # No lock: a lock released by `with` or `finally` stays held when an
        # interrupt lands on that line. Two calls may both seal; setdefault
        # keeps one. The stack closes the buffer's C file unless the gate has
        # handed it to the cache: the gate flips before setdefault publishes,
        # on the same line, and flips back only when another call won.
        stack, gate, files = ExitStack(), [1, 0], []  # see _sc_read_executable for the stack
        try:
            stack.callback(deque, map(io.FileIO.close, compress(files, gate)), 0)
            files.append((buffer := SealedBuffer(len(payload)))._file)
            buffer.fill_bytes(payload)
            if buffer.seal() != pin:
                raise _sc_fault("sealed bytes differ from the pinned digest")
            buffer.require_sealed()
            if (None if gate.reverse() else _SC_SEALED.setdefault(pin, buffer)) is not buffer:
                gate.reverse()
        finally:
            stack.close()
    return _SC_SEALED[pin]


def _sc_threads() -> int:
    """The engine's worker budget; checked with the rest of the configuration."""
    try:
        threads = min(int(os.environ.get("PQ_SHIPCARD_RS_THREADS") or len(os.sched_getaffinity(0))), 256)
    except ValueError as exc:
        raise _sc_fault(f"invalid PQ_SHIPCARD_RS_THREADS: {exc}") from None
    if threads < 1:
        raise _sc_fault("PQ_SHIPCARD_RS_THREADS must be at least 1")
    return threads


def _sc_value_ok(value) -> bool:
    """Only what an engine reply holds: str (no lone surrogate), int, list, dict."""
    if type(value) is str:
        return not any(0xD800 <= ord(c) <= 0xDFFF for c in value)
    if type(value) is list:
        return all(map(_sc_value_ok, value))
    if type(value) is dict:
        return all(map(_sc_value_ok, value)) and all(map(_sc_value_ok, value.values()))
    return type(value) is int


def _sc_sha_ok(value) -> bool:
    return type(value) is str and is_sha256hex(value)


def _sc_ints(row, keys) -> bool:
    return type(row) is dict and list(row) == list(keys) and all(type(row[k]) is int for k in keys)


def _sc_manifest_ok(value) -> bool:
    return (type(value) is dict and list(value) == ["schema", "algorithm", "files"]
            and type(value["files"]) is dict and all(
                type(row) is dict and list(row) == ["bytes", "sha256"] and type(row["bytes"]) is int
                and _sc_sha_ok(row["sha256"]) for row in value["files"].values()))


def _sc_receipt_ok(value) -> bool:
    if type(value) is not list or len(value) != 4 or not _sc_ints(value[0], ("device", "inode")):
        return False
    files = value[1]
    return type(files) is dict and type(value[2]) is int and type(value[3]) is int and all(
        type(row) is dict and list(row) == ["stat", "sha256", "tensor_sha256"]
        and _sc_ints(row["stat"], ("device", "inode", "bytes", "mtime_ns", "ctime_ns"))
        and _sc_sha_ok(row["sha256"]) and type(row["tensor_sha256"]) is dict
        and all(map(_sc_sha_ok, row["tensor_sha256"].values())) for row in files.values())


def _sc_result_ok(op: str, request: dict, result) -> bool:
    if op == "identity":
        return type(result) is list and len(result) == len(request["scopes"]) and all(map(_sc_sha_ok, result))
    return _sc_value_ok(result) and (_sc_manifest_ok(result) if op == "weight_manifest" else _sc_receipt_ok(result))


def native_or_reference(sealed: SealedBuffer | None, op: str, reference: Callable[[], Any], *,
                        root: os.PathLike | str, exact: dict | None = None, **request: Any) -> Any:
    """Answer ``op`` with ``sealed`` (from :func:`shipcard_engine`) or with ``reference``.

    ``exact`` names result fields that must equal the given value and type.
    """
    if sealed is None:
        return reference()
    request = {"op": op, "root": os.fspath(root), "threads": _sc_threads(),
               "int_max_str_digits": sys.get_int_max_str_digits(), **request}
    try:
        body = json.dumps(request, ensure_ascii=False).encode()
    except UnicodeEncodeError:  # A surrogate-escaped name: the engine reads UTF-8 only.
        return reference()
    stack = ExitStack()  # see _sc_read_executable
    try:
        fd = open_owned(stack, sealed.dup_sealed_fd)
        child = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=body,
                               capture_output=True, check=False)
        stack.close()
        reply = strict_json_loads(
            child.stdout.decode("utf-8"), duplicate=lambda key: ValueError(f"duplicate key {key!r}"),
            constant=lambda name: ValueError(f"nonfinite constant {name}")) if child.returncode == 0 else None
    except (OSError, ValueError) as exc:
        raise _sc_fault(f"{op} failed: {exc!r}") from None
    finally:
        stack.close()
    if reply is None:
        raise _sc_fault(f"{op} exited {child.returncode}: {child.stderr.decode(errors='replace')[:2000]}")
    if os.environ.get("PQ_SHIPCARD_RS_PROFILE"):
        sys.stderr.write(child.stderr.decode(errors="replace"))
    if (type(reply) is dict and list(reply) == ["status", "reason"] and reply["status"] == "declined"
            and type(reply["reason"]) is str and reply["reason"] and _sc_value_ok(reply["reason"])):
        return reference()
    if not (type(reply) is dict and list(reply) == ["status", "result"] and reply["status"] == "ok"
            and _sc_result_ok(op, request, reply["result"])
            and (not exact or type(reply["result"]) is dict and all(
                type(reply["result"].get(k)) is type(v) and reply["result"][k] == v for k, v in exact.items()))):
        raise _sc_fault(f"{op} returned a reply outside the contract")
    result = reply["result"]
    if os.environ.get("PQ_SHIPCARD_RS_MODE") == "compare":
        try:
            expected = reference()
        except Exception as exc:
            raise _sc_fault(f"{op} accepted input the Python reference refuses") from exc
        if json.dumps(expected) != json.dumps(result):  # Exact: key order, and 1 is not 1.0 or True.
            raise _sc_fault(f"{op} differs from the Python reference: {result!r} != {expected!r}")
    return result
