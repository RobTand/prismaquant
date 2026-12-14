"""ctypes bridge to the ``pq-anchored-cost-rs`` cdylib (stdlib only; #5647).

The library is the engine that :func:`prismaquant.rust_engines.locate_engine` finds; with none it
refuses. ``PQ_ANCHORED_COST_ENGINE``, when set, must be ``rust`` (#6074).
The library is a trusted binary: ``PQ_ANCHORED_COST_RS_SHA256`` pins its digest. The loader opens an
explicit regular file without following a link, hashes the bytes it read, and ``dlopen``s a sealed
in-memory copy of exactly those bytes, so neither a swapped file nor a library already loaded under the
same name can stand in for the pinned one, and no directory needs to allow execution.
"""
from __future__ import annotations

from array import array
import ctypes
import os
import re

from .rust_engines import LOAD_WORDING, load_sealed_cdylib, locate_engine

ENGINE_ENV, LIB_ENV, SHA_ENV = "PQ_ANCHORED_COST_ENGINE", "PQ_ANCHORED_COST_RS_LIB", "PQ_ANCHORED_COST_RS_SHA256"
ABI_VERSION = 1
calls = {"fit": 0, "dex": 0}  # successful kernel calls: proof the engine ran
_loaded: dict[tuple[str, str], ctypes.CDLL] = {}
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_SIGNATURES = {"fit_shape": [_S, _P, _P, _P, _S, _S, _P, _S, _P, _P, _P], "dex": [_S, *[_P] * 4]}
_WORDING = LOAD_WORDING | {"open": "cannot open {path!r} as a plain file: {detail}",
                           "regular": "{env} is not a regular file: {path!r}",
                           "digest": "{crate} SHA-256 mismatch: {detail}"}


def _open_library(path: str, sha: str) -> ctypes.CDLL:
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise RuntimeError(f"{LIB_ENV} requires its SHA-256 in {SHA_ENV}")
    if os.sep not in path:
        raise RuntimeError(f"{LIB_ENV} must be an explicit path, not a bare file name: {path!r}")
    return load_sealed_cdylib("pq-anchored-cost-rs", path, sha, prefix="pqac_", abi=ABI_VERSION,
                              signatures=_SIGNATURES, error=RuntimeError, wording=_WORDING)


def engine() -> ctypes.CDLL:
    """The loaded library."""
    if os.environ.get(ENGINE_ENV, "rust") != "rust":
        raise RuntimeError(f"{ENGINE_ENV} must be rust")
    path, pin = locate_engine("pq-anchored-cost-rs")
    key = (path, pin or "")
    if key not in _loaded:
        _loaded[key] = _open_library(*key)
    return _loaded[key]


def _addr(values: array) -> int:
    return values.buffer_info()[0]


def _doubles(values) -> array:
    return array("d", values)


def fit_shape(lib, units, keys, values, features, reference):
    """``(coefficients, log_shape, rank, n_units)`` or a refusal.

    ``units``/``keys`` are per-observation labels; ``features`` maps key to its row.
    """
    if not len(units) == len(keys) == len(values):
        raise ValueError("fit_shape buffers differ in length")
    widths = {len(row) for row in features.values()}
    if len(widths) != 1 or not all(widths) or reference not in features:
        raise ValueError("invalid shape feature width or reference")
    width = widths.pop()
    unit_id = {name: i for i, name in enumerate(sorted(set(units)))}
    key_id = {name: i for i, name in enumerate(features)}
    flat = _doubles(v for row in features.values() for v in row)
    u, k = array("I", (unit_id[n] for n in units)), array("I", (key_id[n] for n in keys))
    x = _doubles(values)
    coefficients, log_shape, info = array("d", bytes(8 * width)), array("d", bytes(8 * len(key_id))), array("Q", bytes(16))
    status = lib.pqac_fit_shape(len(x), _addr(u), _addr(k), _addr(x), len(flat), width, _addr(flat),
                                key_id[reference], _addr(coefficients), _addr(log_shape), _addr(info))
    if status:
        reasons = {2: "panel unit has fewer than two rungs",
                   3: "panel design rank is 0 of 1" if width == 1 else f"panel design rank is below {width}",
                   4: "duplicate unit/key shape observation", 5: "shape design arithmetic is not representable",
                   6: "shape solve pivot reconstruction failed", 7: "log shape must be finite",
                   8: "shape coefficient must be finite"}
        raise ValueError(reasons.get(status, f"pq-anchored-cost-rs fit failed with status {status}"))
    calls["fit"] += 1
    return tuple(coefficients), dict(zip(features, log_shape)), info[0], info[1]


def dex(lib, aura, weight):
    """``(differences, rms, max_abs)`` or a refusal."""
    a, w = _doubles(aura), _doubles(weight)
    if len(a) != len(w):
        raise ValueError("dex buffers differ in length")
    diff, stats = array("d", bytes(8 * len(a))), array("d", bytes(16))
    status = lib.pqac_dex(len(a), _addr(a), _addr(w), _addr(diff), _addr(stats))
    if status:
        raise ValueError(f"pq-anchored-cost-rs weight-MSE diagnostic failed with status {status}")
    calls["dex"] += 1
    return list(diff), stats[0], stats[1]

