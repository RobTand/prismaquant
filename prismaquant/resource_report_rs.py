"""Optional Rust engine for the resource-report consumer.

``PQ_RESOURCE_REPORT_RS`` names the ``pq-resource-report-rs`` binary
(``rust/crates/pq-resource-report-rs``) by absolute path, and
``PQ_RESOURCE_REPORT_RS_SHA256`` pins its bytes. Both unset, Python decides everything and
this module does nothing; the pin alone raises. Set, the configuration is checked first and every fault
raises: a blank value, a relative path, a symlink, a non-regular file, a missing or
malformed pin, or bytes that do not hash to the pin. The bytes that hash correctly are
copied into a sealed memfd and that copy is the program that runs, so the file cannot
change between the check and the run.

The engine reads bytes whose digest Python already checked and answers with a verdict,
a refusal in Python's own words, or ``defer`` for anything it cannot decide exactly as
Python would. Only an unset variable, ``defer`` or an ``expected`` value the engine
cannot read exactly fall back to Python. A crash, a malformed reply, a reply of the
wrong kind for the mode or a reply with other fields raises.
"""
from __future__ import annotations

import ctypes
import fcntl
import hmac
import json
import math
import os
import re
import stat
import subprocess
import threading
from typing import Any, Mapping

from .digests import bytes_sha256hex

ENV = "PQ_RESOURCE_REPORT_RS"
PIN_ENV = "PQ_RESOURCE_REPORT_RS_SHA256"

_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
# Append-only: a cached descriptor is never closed while the process lives, because another
# thread may be about to launch it. A changed binary adds one entry.
_sealed: dict[tuple, int] = {}
_lock = threading.Lock()

_VERDICT_FIELDS = {"outcome", "schema", "fixture_provenance", "terms", "budget", "non_step", "obligation",
                   "open_domains", "unclassified", "disagreements", "blocking"}
_SHAPES = {"ok": ("read", {"outcome"}), "verdict": ("consume", _VERDICT_FIELDS),
           "refusal": ("read consume", {"outcome", "message"}), "defer": ("read consume", {"outcome", "why"})}


def _unusable(what: str) -> RuntimeError:
    return RuntimeError(f"{ENV}: {what}")


def _rr_memfd() -> int:
    """A sealable anonymous file; ``os.memfd_create`` is missing from some interpreter builds, libc has it."""
    flags = 0x1 | 0x2  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    if hasattr(os, "memfd_create"):
        return os.memfd_create("pq-resource-report-rs", flags)
    call = getattr(ctypes.CDLL(None, use_errno=True), "memfd_create", None)
    if call is None:
        raise _unusable("this platform has no memfd_create, so the verified bytes cannot be sealed")
    call.argtypes, call.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    fd = call(b"pq-resource-report-rs", flags)
    if fd < 0:
        raise _unusable(f"memfd_create failed: {os.strerror(ctypes.get_errno())}")
    return fd


def _rr_verified_copy(fd: int, path: str, pin: str) -> int:
    """The bytes behind ``fd``, if they hash to ``pin``, in a sealed memfd that nothing can change."""
    with os.fdopen(os.dup(fd), "rb") as handle:
        data = handle.read()
    if not hmac.compare_digest(bytes_sha256hex(data), pin):
        raise _unusable(f"{path} does not hash to {PIN_ENV}")
    memfd = _rr_memfd()
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(memfd, view):]
        fcntl.fcntl(memfd, _F_ADD_SEALS, _SEALS)
    except BaseException:
        os.close(memfd)
        raise
    return memfd


def _rr_engine() -> int | None:
    """The sealed memfd that holds the verified engine, ``None`` when no engine is configured."""
    if ENV not in os.environ:
        if PIN_ENV in os.environ:
            raise _unusable(f"{PIN_ENV} is set but {ENV} names no binary")
        return None
    path, pin = os.environ[ENV], os.environ.get(PIN_ENV, "")
    if not path.strip() or path != path.strip() or not os.path.isabs(path):
        raise _unusable(f"expected an absolute path, got {path!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise _unusable(f"{PIN_ENV} must pin the binary with 64 lowercase hex digits")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise _unusable(f"cannot open {path}: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _unusable(f"{path} is not a regular file")
        key = (path, pin, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        with _lock:
            if key not in _sealed:
                _sealed[key] = _rr_verified_copy(fd, path, pin)
            return _sealed[key]
    finally:
        os.close(fd)


def _native(value: Any, ancestors: tuple = ()) -> bool:
    """Whether ``value`` reads back as the same Python value after a JSON round trip.

    Surrogate code units would be joined into one character by a JSON reader, a
    container that holds itself has no JSON form, and ``tuple`` or ``Path`` would
    compare differently once turned into a list or a string.
    """
    kind = type(value)
    if kind is str:
        return not any("\ud800" <= char <= "\udfff" for char in value)
    if kind in (int, bool, type(None)):
        return True
    if kind is float:
        return math.isfinite(value)
    if id(value) in ancestors:
        return False
    inner = ancestors + (id(value),)
    if kind is list:
        return all(_native(item, inner) for item in value)
    return kind is dict and all(type(key) is str and _native(key, inner) and _native(item, inner) for key, item in value.items())


def _expected_line(expected: Mapping | None) -> bytes | None:
    if not expected:
        return b"null"
    try:
        if type(expected) is dict and _native(expected):
            return json.dumps(expected, allow_nan=False).encode()
    except (RecursionError, ValueError):
        pass
    return None


def _nonnegative(value: Any) -> bool:
    return type(value) is int and value >= 0


def _strict_object(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _rr_reply(mode: str, text: bytes) -> dict:
    def refuse(why: str) -> RuntimeError:
        return _unusable(f"{mode} reply {why}")

    def no_constant(name: str):
        raise ValueError(name)

    try:
        out = json.loads(text.decode("utf-8"), object_pairs_hook=_strict_object, parse_constant=no_constant)
    except (ValueError, UnicodeError) as exc:
        raise refuse(f"is not strict UTF-8 JSON: {exc}") from exc
    if not _native(out):
        raise refuse("holds a surrogate code point, which no UTF-8 reply can carry")
    kind = out.get("outcome") if type(out) is dict else None
    if type(kind) is not str or kind not in _SHAPES:
        raise refuse(f"names no known outcome: {kind!r}")
    modes, fields = _SHAPES[kind]
    if mode not in modes.split():
        raise refuse(f"answers {kind!r}, which is not an outcome of {mode}")
    if set(out) != fields:
        raise refuse(f"carries fields {sorted(out)} where {sorted(fields)} are required")
    for key in ("message", "why", "schema"):
        if key in out and type(out[key]) is not str:
            raise refuse(f"has a {key} that is not a string")
    if kind == "verdict":
        terms = out["terms"]
        if (type(terms) is not dict
                or not all(item is None or _nonnegative(item) or (type(item) is dict and all(
                    type(unit) is str and _nonnegative(charge) for unit, charge in item.items()))
                    for item in terms.values())
                or not (out["fixture_provenance"] is None or type(out["fixture_provenance"]) is str)
                or not all(out[key] is None or _nonnegative(out[key]) for key in ("budget", "non_step", "obligation"))
                or not all(type(out[key]) is list and all(type(item) is str for item in out[key])
                           for key in ("open_domains", "unclassified", "disagreements", "blocking"))):
            raise refuse("has a field of the wrong type")
    return out


def decide(mode: str, raw: bytes, expected: Mapping | None = None) -> dict | None:
    """The engine's outcome for ``mode`` (``read`` or ``consume``), or ``None`` when Python decides.

    The engine configuration is checked before the input is, so a bad
    configuration raises whatever ``expected`` holds.
    """
    memfd = _rr_engine()
    line = None if memfd is None else _expected_line(expected)
    if line is None:
        return None
    done = subprocess.run([f"/proc/self/fd/{memfd}", mode], input=line + b"\n" + raw, capture_output=True,
                          check=False, pass_fds=(memfd,))
    if done.returncode != 0:
        raise _unusable(f"{mode} exited {done.returncode}: {done.stderr.decode(errors='replace')}")
    out = _rr_reply(mode, done.stdout)
    return None if out["outcome"] == "defer" else out
