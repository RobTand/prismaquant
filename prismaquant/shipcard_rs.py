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

import json
import os
import re
import stat
import subprocess
import sys
import threading
from typing import Any, Callable

from .digests import bytes_sha256hex
from .io_buffers import SealedBuffer

ENGINE = "PQ_SHIPCARD_RS"
PIN = "PQ_SHIPCARD_RS_SHA256"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LOCK = threading.Lock()
_SEALED: dict[tuple[str, str], SealedBuffer] = {}  # never closed: a call may hold a duplicate


def _fault(message: str) -> RuntimeError:
    return RuntimeError(f"{ENGINE}: {message}")


def _read_executable(path: str) -> bytes:
    """The bytes of a regular, caller-executable file reached with no symlink on the way."""
    if not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path:
        raise _fault(f"needs an absolute normalized path, not {path!r}")
    parts = path.split("/")[1:]
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                            dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=directory)
    except OSError as exc:
        raise _fault(f"cannot open {path!r} without following a symlink: {exc}") from None
    finally:
        os.close(directory)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not os.access(f"/proc/self/fd/{fd}", os.X_OK):
            raise _fault(f"{path!r} is not a regular file the caller may execute")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        payload = b"".join(chunks)
        if len(payload) != info.st_size:
            raise _fault(f"{path!r} changed while it was read")
        return payload
    finally:
        os.close(fd)


def _sealed_engine() -> SealedBuffer | None:
    """The pinned engine in a sealed memfd, or ``None`` when no engine is configured."""
    path, pin = os.environ.get(ENGINE), os.environ.get(PIN)
    mode = os.environ.get("PQ_SHIPCARD_RS_MODE", "")
    if mode not in ("", "compare"):
        raise _fault(f"unknown PQ_SHIPCARD_RS_MODE {mode!r}")
    if path is None and pin is None:
        return None
    if not path or pin is None or _HEX64.fullmatch(pin) is None:
        raise _fault(f"needs both {ENGINE} and {PIN}, a 64-digit lowercase SHA-256")
    with _LOCK:
        if (path, pin) not in _SEALED:
            payload = _read_executable(path)
            if bytes_sha256hex(payload) != pin:
                raise _fault(f"{path!r} does not match {PIN}")
            buffer = SealedBuffer(len(payload))
            try:
                buffer.fill_bytes(payload)
                if buffer.seal() != pin:
                    raise _fault("sealed bytes differ from the pinned digest")
                buffer.require_sealed()
            except BaseException:
                buffer.close()
                raise
            _SEALED[path, pin] = buffer
        return _SEALED[path, pin]


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _constant(name):
    raise ValueError(f"nonfinite constant {name}")


def _plain(value) -> bool:
    """Only what an engine reply holds: str (no lone surrogate), int, list, dict."""
    if type(value) is str:
        return not any(0xD800 <= ord(c) <= 0xDFFF for c in value)
    if type(value) is list:
        return all(map(_plain, value))
    if type(value) is dict:
        return all(map(_plain, value)) and all(map(_plain, value.values()))
    return type(value) is int


def _ints(row, keys) -> bool:
    return type(row) is dict and list(row) == list(keys) and all(type(row[k]) is int for k in keys)


def _digest(value) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _manifest(value) -> bool:
    return (type(value) is dict and list(value) == ["schema", "algorithm", "files"]
            and type(value["files"]) is dict and all(
                type(row) is dict and list(row) == ["bytes", "sha256"] and type(row["bytes"]) is int
                and _digest(row["sha256"]) for row in value["files"].values()))


def _receipt(value) -> bool:
    if type(value) is not list or len(value) != 4 or not _ints(value[0], ("device", "inode")):
        return False
    files = value[1]
    return type(files) is dict and type(value[2]) is int and type(value[3]) is int and all(
        type(row) is dict and list(row) == ["stat", "sha256", "tensor_sha256"]
        and _ints(row["stat"], ("device", "inode", "bytes", "mtime_ns", "ctime_ns"))
        and _digest(row["sha256"]) and type(row["tensor_sha256"]) is dict
        and all(map(_digest, row["tensor_sha256"].values())) for row in files.values())


def _result_ok(op: str, request: dict, result) -> bool:
    if op == "identity":
        return type(result) is list and len(result) == len(request["scopes"]) and all(map(_digest, result))
    return _plain(result) and (_manifest(result) if op == "weight_manifest" else _receipt(result))


def native_or_reference(op: str, reference: Callable[[], Any], *, root: os.PathLike | str, **request: Any) -> Any:
    engine = _sealed_engine()
    if engine is None:
        return reference()
    try:
        threads = min(int(os.environ.get("PQ_SHIPCARD_RS_THREADS") or len(os.sched_getaffinity(0))), 256)
    except ValueError as exc:
        raise _fault(f"invalid PQ_SHIPCARD_RS_THREADS: {exc}") from None
    if threads < 1:
        raise _fault("PQ_SHIPCARD_RS_THREADS must be at least 1")
    request = {"op": op, "root": os.fspath(root), "threads": threads,
               "int_max_str_digits": sys.get_int_max_str_digits(), **request}
    try:
        body = json.dumps(request, ensure_ascii=False).encode()
    except UnicodeEncodeError:  # A surrogate-escaped name: the engine reads UTF-8 only.
        return reference()
    fd = engine.dup_sealed_fd()
    try:
        child = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=body,
                               capture_output=True, check=False)
        reply = json.loads(child.stdout.decode("utf-8"), object_pairs_hook=_pairs,
                           parse_constant=_constant) if child.returncode == 0 else None
    except (OSError, ValueError) as exc:
        raise _fault(f"{op} failed: {exc!r}") from None
    finally:
        os.close(fd)
    if reply is None:
        raise _fault(f"{op} exited {child.returncode}: {child.stderr.decode(errors='replace')[:2000]}")
    if os.environ.get("PQ_SHIPCARD_RS_PROFILE"):
        sys.stderr.write(child.stderr.decode(errors="replace"))
    if (type(reply) is dict and list(reply) == ["status", "reason"] and reply["status"] == "declined"
            and type(reply["reason"]) is str and reply["reason"] and _plain(reply["reason"])):
        return reference()
    if not (type(reply) is dict and list(reply) == ["status", "result"] and reply["status"] == "ok"
            and _result_ok(op, request, reply["result"])):
        raise _fault(f"{op} returned a reply outside the contract")
    result = reply["result"]
    if os.environ.get("PQ_SHIPCARD_RS_MODE") == "compare":
        try:
            expected = reference()
        except Exception as exc:
            raise _fault(f"{op} accepted input the Python reference refuses") from exc
        if json.dumps(expected) != json.dumps(result):  # Exact: key order, and 1 is not 1.0 or True.
            raise _fault(f"{op} differs from the Python reference: {result!r} != {expected!r}")
    return result
