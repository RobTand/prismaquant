"""Optional native kernels for ``tessera_campaign_table`` (PQ #5661).

``PQ_JOINT_QUANTA_RS`` names an absolute, normalized path to
``libpq_joint_quanta_rs.so`` (built from ``rust/crates/pq-joint-quanta-rs``) and
``PQ_JOINT_QUANTA_RS_SHA256`` pins its bytes; the two are set together.
``PQ_JOINT_QUANTA_RS_MODE`` is ``auto`` (the default) or ``rust``; the ``python`` mode
was removed (#6074).

The configuration is parsed and its syntax checked before any input is looked at, in
every mode: an unknown mode, one variable without the other, a path that is relative,
empty, padded, holds a NUL byte or is unnormalized (``//``, ``.``, ``..``, a trailing
``/``), and a malformed pin all raise. Both modes load the library on
the first call that names a ``(path, pin)`` pair, under a lock: the path is walked
through directory descriptors without following a symlink, the leaf must be a regular
file, the bytes are hashed once against the pin, written into a sealed ``memfd`` and
loaded from ``/proc/self/fd/<memfd>``, which stays open for as long as the mapping lives (glibc names
a loaded object by that path, so a reused number would hand back the wrong library). A symlink, a non-regular file, a digest
mismatch, a library that will not load or another ABI raises there. The loaded handle
is cached under ``(path, pin)`` for the life of the process (append-only, never
closed), so every later call with the same pair reads no disk; a different path or pin
misses the cache and is verified in full.

A loaded engine answers or declines. In ``auto`` a decline (input outside what the
engine proves it answers identically) returns ``None``/``False`` and the caller's
Python reference runs, raising its own refusals. In ``rust`` a decline raises. A fault
code or a malformed reply raises in both modes: a configured engine never falls back
in silence.

Imports only the standard library and ``rust_engines``, which finds the library and holds
the loader (``load_sealed_cdylib``).
"""
from __future__ import annotations

import ctypes
import math
import os
import threading
from array import array

from .rust_engines import load_sealed_cdylib, locate_engine

ENGINE = "PQ_JOINT_QUANTA_RS"
PIN = f"{ENGINE}_SHA256"
MODE = f"{ENGINE}_MODE"
_MODES = ("auto", "rust")
_ABI_VERSION = 2
_OK, _DECLINED = 0, 1
_HEX = frozenset("0123456789abcdef")
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_SIGNATURES = {"draw": [_P, _S, _S, _P, _S, _P, _P, _P, _P, _P]}
_WORDING = {"open": "{env} cannot be loaded: {detail}", "load": "{env} cannot be loaded: {detail}",
            "regular": "{env} is not a regular file", "large": "{env} is larger than {limit} bytes",
            "digest": f"{{env}} does not match {PIN}", "abi": "{env} reports ABI {detail}, not {abi}",
            "symbol": "{env} lacks an expected export: {detail}"}
_libraries: dict = {}
_parsed: dict = {}
_lock = threading.Lock()


def _jq_address(buffer: array) -> int:
    return buffer.buffer_info()[0]


def _jq_configuration():
    """``(mode, path, pin)``. Raises on any bad setting."""
    mode = os.environ.get(MODE, "auto")
    if mode not in _MODES:
        raise RuntimeError(f"{MODE} must be one of {', '.join(_MODES)}")
    raw = (mode, *locate_engine("pq-joint-quanta-rs"))
    if raw in _parsed:
        return _parsed[raw]
    path, pin = raw[1:]
    if path is None or pin is None:
        raise RuntimeError(f"{ENGINE} and {PIN} must be set together")
    parts = path.split("/")
    if (not path.startswith("/") or path != path.strip() or "\0" in path
            or any(part in ("", ".", "..") for part in parts[1:]) or len(parts) < 2):
        raise RuntimeError(f"{ENGINE} must be an absolute normalized path to the library")
    if len(pin) != 64 or not _HEX.issuperset(pin):
        raise RuntimeError(f"{PIN} must be 64 lowercase hex digits")
    _parsed[raw] = raw
    return raw


def _jq_load_library(path: str, pin: str) -> ctypes.CDLL:
    """Verify, seal and load the library (:func:`rust_engines.load_sealed_cdylib`)."""
    return load_sealed_cdylib("pq-joint-quanta-rs", path, pin, prefix="pq_", abi=_ABI_VERSION,
                              signatures=_SIGNATURES, error=RuntimeError, wording=_WORDING)


def _jq_only(values, kind) -> bool:
    """Every value is exactly ``kind``: compared by identity, so no metaclass can answer for a subclass."""
    return {*map(id, map(type, values))} <= {id(kind)}


def _jq_exactly(values, kind) -> bool:
    return (type(values) is list or type(values) is tuple) and _jq_only(values, kind)


class _Native:
    def __init__(self, lib: ctypes.CDLL, strict: bool = False):
        self._lib, self._strict = lib, strict

    def _decline(self, name: str):
        if self._strict:
            raise RuntimeError(f"{ENGINE} declined {name}: unsupported input in rust mode")

    def _answered(self, name: str, code: int) -> bool:
        if code == _OK:
            return True
        if code != _DECLINED:
            raise RuntimeError(f"{ENGINE} {name} faulted (code {code})")
        self._decline(name)
        return False

    def exact_draw_inputs(self, weights, n, seed, stack) -> bool:
        """True when every input the reference would convert, sort or format is an exact built-in.

        Checked on the caller's own values before any conversion, because a subclass can
        answer differently each time Python reads it.
        """
        exact = (type(weights) is dict and type(n) is int and type(seed) is int and type(stack) is str
                 and _jq_only(weights, str) and _jq_only(weights.values(), float))
        return exact or self._decline("draw inputs") or False

    def draw(self, sizes, want, seed, stack):
        """The PPS draw over non-census ``sizes`` (floats, finite, nonnegative, name order).

        Returns ``(pi, certainty, permutation, start, remaining, drawn)`` -- indices into
        ``sizes`` -- or ``None`` when the engine declines. Only exact ``float``, ``int`` and
        ``str`` values are eligible: a subclass can answer differently each time it is read.
        """
        n = len(sizes) if type(sizes) is list or type(sizes) is tuple else 0
        eligible = (type(want) is int and type(seed) is int and type(stack) is str
                    and 0 < want < n < 1 << 32 and _jq_exactly(sizes, float))
        try:
            prefix = f"{seed}:pps:{stack}:".encode() if eligible else None
        except UnicodeEncodeError:
            prefix = None
        if prefix is None:
            return self._decline("pq_draw")
        given, head = array("d", sizes), array("B", prefix)
        pi, flags = array("d", bytes(8 * n)), array("B", bytes(n))
        order, meta, start = array("I", bytes(4 * n)), array("q", bytes(24)), array("d", bytes(8))
        code = self._lib.pq_draw(_jq_address(given), n, want, _jq_address(head), len(head), _jq_address(pi),
                                 _jq_address(flags), _jq_address(order), _jq_address(meta), _jq_address(start))
        if not self._answered("pq_draw", code):
            return None
        length, remaining, has_start = meta
        certainty = [i for i, flag in enumerate(flags) if flag & 1]
        drawn = [i for i, flag in enumerate(flags) if flag & 2]
        permutation = list(order[:length]) if 0 <= length <= n else None
        frame = {i for i, size in enumerate(given) if size > 0.0}
        sound = (permutation is not None and has_start in (0, 1) and set(flags) <= {0, 2, 3}
                 and remaining == want - len(certainty) >= 0 and remaining != 1 and len(drawn) == want
                 and all(flags[i] & 2 for i in certainty) and has_start == (remaining > 0 and length > 0)
                 and all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in pi)
                 and all(pi[i] == 1.0 for i in certainty) and abs(sum(pi) - want) <= 1e-9
                 and all(pi[i] == 0.0 and not flags[i] for i in range(n) if i not in frame)
                 and len(permutation) == len(set(permutation)) == len(frame) - len(certainty)
                 and all(i in frame and not flags[i] & 1 for i in permutation)
                 and (0.0 <= start[0] < 1.0 if has_start else start[0] == 0.0 and not remaining))
        if not sound:
            raise RuntimeError(f"{ENGINE} pq_draw returned a malformed reply")
        return list(pi), certainty, permutation, (start[0] if has_start else None), remaining, drawn


def joint_quanta_engine() -> _Native:
    """The configured engine; raises when misconfigured."""
    mode, path, pin = _jq_configuration()
    with _lock:  # append-only: a loaded handle is never evicted or closed
        if (path, pin) not in _libraries:
            _libraries[path, pin] = _jq_load_library(path, pin)
        return _Native(_libraries[path, pin], strict=mode == "rust")
