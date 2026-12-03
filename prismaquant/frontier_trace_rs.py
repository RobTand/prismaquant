"""Opt-in Rust engine for the bootstrap and route-trace analyses (#5662).

Two pure-CPU analyses have a standalone engine, ``rust/crates/pq-frontier-trace-rs``:

* ``bootstrap``: ``measured_runtime_prices.bootstrap_sum``, the dispersion every prefill-frontier
  point carries, for float samples. It reproduces CPython's Mersenne Twister, ``random.choices``,
  ``statistics.median`` and the Neumaier ``sum`` of Python 3.12 bit for bit.
* ``trace``: the parse, identity grade, served histogram and exact served modules of one rank's
  Tessera route trace (``tessera_route_trace_gate``), on the success path.

Python stays the reference and the default. This leaf module imports only the standard library and
``digests``, which itself imports only the standard library.

Configuration is checked before any input is looked at. With neither variable set, every function
returns ``None`` and the caller runs its Python reference. If either is set, both must be valid:

* ``PQ_FRONTIER_TRACE_RS``: absolute path of the binary (no ``PATH`` lookup, no symlink, a regular file);
* ``PQ_FRONTIER_TRACE_RS_SHA256``: the binary's SHA-256, lowercase hex.

The binary is read once into a sealed ``memfd`` while it is hashed, the hash must equal the pin, and
the sealed copy is what runs, so the hash binds the bytes that execute.

``None`` means "Python answers": the config is unset, the input is outside the domain the engine
reproduces exactly, or the engine declined it with exit status 2. Every other outcome (a crash, a
non-zero status, a malformed or out-of-range reply) raises :class:`FrontierTraceRsError`.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import stat
import struct
import subprocess
import sys
from array import array
from collections import Counter

from .digests import chunks_sha256hex, is_sha256hex

BINARY_ENV = "PQ_FRONTIER_TRACE_RS"
PIN_ENV = "PQ_FRONTIER_TRACE_RS_SHA256"
ALWAYS_ENV = "PQ_FRONTIER_TRACE_RS_ALWAYS"  # "1": ignore the size floors, for differential runs
TRACE_SCHEMA = "prismaquant.frontier_trace_rs.trace.v1"

#: Below these sizes the engine's process start and pin check cost more than Python's own pass
#: (docs/measurements/2026-12-03-pq-frontier-trace-rs-benchmark.md).
MIN_TRACE_BYTES = 1_500_000
MIN_BOOTSTRAP_WORK = 50_000

_MAX_DRAWS = 10_000_000
_MAX_BINARY_BYTES = 256 << 20
_TIMEOUT_S = 3600
# Linux UAPI numbers: a portable CPython build can lack the os/fcntl names (io_buffers.py documents it).
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_SEALS = 0x1 | 0x2 | 0x4 | 0x8  # SEAL, SHRINK, GROW, WRITE
_MFD_FLAGS = getattr(os, "MFD_CLOEXEC", 0x1) | getattr(os, "MFD_ALLOW_SEALING", 0x2)
_HEADER_FIELDS = ("rank", "world_size", "rank_source", "rank_conflict", "platform", "identity_version")


class FrontierTraceRsError(RuntimeError):
    """The configured engine is unusable or answered wrongly. This is never a Python fallback."""


def _pinned_engine() -> tuple[str, str] | None:
    path, pin = os.environ.get(BINARY_ENV), os.environ.get(PIN_ENV)
    if path is None and pin is None:
        return None
    if not path or not os.path.isabs(path):
        raise FrontierTraceRsError(f"{BINARY_ENV} must be the absolute path of the binary")
    if not is_sha256hex(pin):
        raise FrontierTraceRsError(f"{PIN_ENV} must be the binary's SHA-256 as 64 lowercase hex digits")
    return path, pin


def _floor(size: int) -> int:
    return 0 if os.environ.get(ALWAYS_ENV) == "1" else size


def _memfd_create(name: str) -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, _MFD_FLAGS)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), _MFD_FLAGS)
    if fd == -1:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _sealed_binary(path: str, pin: str) -> int:
    """A sealed, executable ``memfd`` holding exactly the bytes whose SHA-256 is ``pin``."""
    try:
        source = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise FrontierTraceRsError(f"cannot open {path} without following a symlink: {exc}") from exc
    memfd = -1
    try:
        if not stat.S_ISREG(os.fstat(source).st_mode):
            raise FrontierTraceRsError(f"{path} is not a regular file")
        memfd = _memfd_create("pq-frontier-trace-rs")
        size = 0

        def blocks():
            nonlocal size
            while chunk := os.read(source, 1 << 20):
                size += len(chunk)
                if size > _MAX_BINARY_BYTES:
                    raise FrontierTraceRsError(f"{path} is over {_MAX_BINARY_BYTES} bytes")
                view = memoryview(chunk)
                while view:
                    view = view[os.write(memfd, view):]
                yield chunk

        digest = chunks_sha256hex(blocks())
        if digest != pin:
            raise FrontierTraceRsError(f"{path} does not hash to {PIN_ENV}")
        fcntl.fcntl(memfd, _F_ADD_SEALS, _SEALS)
        return memfd
    except BaseException:
        if memfd >= 0:
            os.close(memfd)
        raise
    finally:
        os.close(source)


def _exchange(config: tuple[str, str], op: str, request: bytes) -> bytes | None:
    memfd, stdin = _sealed_binary(*config), _memfd_create("pq-frontier-trace-rs-request")
    try:
        view = memoryview(request)
        while view:  # one file, not a pipe: a pipe feeds a large trace to the engine in 4 KiB writes
            view = view[os.write(stdin, view):]
        os.lseek(stdin, 0, os.SEEK_SET)
        done = subprocess.run([f"/proc/self/fd/{memfd}", op], stdin=stdin, capture_output=True,
                              pass_fds=(memfd,), env={}, timeout=_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FrontierTraceRsError(f"pq-frontier-trace-rs {op} did not run: {exc}") from exc
    finally:
        os.close(memfd)
        os.close(stdin)
    if done.returncode == 2 and not done.stdout:
        return None
    if done.returncode != 0:
        raise FrontierTraceRsError(
            f"pq-frontier-trace-rs {op} exited {done.returncode}: {done.stderr.decode(errors='replace')[:2000]}")
    return done.stdout


def bootstrap(samples_per_row, *, draws, seed, offset_ms) -> tuple[float, float, float] | None:
    """``(p2.5, p50, p97.5)`` of ``bootstrap_sum``'s sorted draw totals, or ``None`` for Python."""
    config = _pinned_engine()
    if config is None:
        return None
    if not (sys.version_info >= (3, 12) and sys.byteorder == "little"
            and type(draws) is int and 0 < draws <= _MAX_DRAWS
            and type(seed) is int and 0 <= seed < 1 << 64
            and type(offset_ms) is float and math.isfinite(offset_ms)):
        return None
    rows = list(samples_per_row)
    if not all(type(row) in (list, tuple) and row and all(type(x) is float and math.isfinite(x) for x in row)
               for row in rows):
        return None
    if draws * sum(map(len, rows)) < _floor(MIN_BOOTSTRAP_WORK):
        return None
    request = b"".join([
        struct.pack("<4Q", draws, seed, struct.unpack("<Q", struct.pack("<d", offset_ms))[0], len(rows)),
        *(struct.pack("<Q", len(row)) + array("d", row).tobytes() for row in rows)])
    reply = _exchange(config, "bootstrap", request)
    if reply is None:
        return None
    if len(reply) != 24:
        raise FrontierTraceRsError(f"bootstrap reply is {len(reply)} bytes, not 24")
    tails = struct.unpack("<3d", reply)
    if any(math.isnan(t) for t in tails) or not tails[0] <= tails[1] <= tails[2]:
        raise FrontierTraceRsError(f"bootstrap reply is not an ordered percentile triple: {tails}")
    return tails


def _json_object(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def _is_text_list(value) -> bool:
    return (type(value) is list and all(type(x) is str and x for x in value)
            and value == sorted(set(value)))


def route_trace(payload) -> tuple[dict, str, dict, dict | None] | None:
    """``(header, grade, served, exact modules or None)`` of one rank's trace document, or ``None``.

    The same four values ``tessera_route_trace_gate`` derives with ``parse_route_trace_document``,
    ``trace_identity``, ``served_histogram`` and ``exact_served_modules``.
    """
    config = _pinned_engine()
    if config is None:
        return None
    if type(payload) not in (bytes, str):
        return None
    try:
        request = payload if type(payload) is bytes else payload.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(request) < _floor(MIN_TRACE_BYTES):
        return None
    reply = _exchange(config, "trace", request)
    if reply is None:
        return None
    return _checked_trace(reply)


def _checked_trace(reply: bytes) -> tuple[dict, str, dict, dict | None]:
    try:
        doc = json.loads(reply, object_pairs_hook=_json_object, parse_constant=_reject_constant)
        histogram, modules, header = doc["histogram"], doc["modules"], doc["header"]
        grade, tokens = doc["grade"], doc["token_counts"]
        exact = grade == "exact"
        counts_ok = (type(histogram) is dict and histogram and list(histogram) == sorted(histogram)
                     and all(type(k) is str and k and type(v) is int and v > 0 for k, v in histogram.items()))
        modules_ok = (modules is None if not exact else type(modules) is dict and modules
                      and list(modules) == sorted(modules)
                      and all(type(k) is str and k and type(v) is str for k, v in modules.items())
                      and Counter(modules.values()) == histogram)
        header_ok = (type(header) is dict and list(header) == [*_HEADER_FIELDS, "present"]
                     and _is_text_list(header["present"]) and set(header["present"]) <= set(_HEADER_FIELDS)
                     and all(header[f] is None for f in _HEADER_FIELDS if f not in header["present"]))
        if not (doc.keys() == {"schema", "grade", "header", "histogram", "token_counts", "symbols",
                               "decoders", "residencies", "modules"}
                and doc["schema"] == TRACE_SCHEMA and grade in ("exact", "histogram")
                and counts_ok and modules_ok and header_ok
                and type(tokens) is list and tokens and tokens == sorted(set(tokens))
                and all(type(t) is int and t >= 0 for t in tokens)
                and all(_is_text_list(doc[k]) and doc[k] for k in ("symbols", "decoders", "residencies"))):
            raise ValueError("fields do not satisfy the trace reply contract")
    except (ValueError, KeyError, TypeError) as exc:
        raise FrontierTraceRsError(f"malformed trace reply: {exc}") from exc
    served = {"histogram": histogram, "token_counts": tokens, "symbols": doc["symbols"],
              "decoders": doc["decoders"], "residencies": doc["residencies"]}
    return header, grade, served, modules
