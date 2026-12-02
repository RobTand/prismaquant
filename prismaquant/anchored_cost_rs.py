"""ctypes bridge to the ``pq-anchored-cost-rs`` cdylib (stdlib only; #5647).

Every call returns ``None`` when the Rust kernel refuses.  The caller then re-runs
its Python reference, which raises the native error; Rust never words an error.
``PQ_ANCHORED_COST_ENGINE``: ``python`` never loads the library, ``rust`` refuses
when it is absent, ``auto`` (default) uses it when ``PQ_ANCHORED_COST_RS_LIB`` is set.
The library is a trusted binary: ``PQ_ANCHORED_COST_RS_SHA256`` pins its digest.
"""
from __future__ import annotations

from array import array
import ctypes
import hashlib
import os
import re

ENGINE_ENV, LIB_ENV, SHA_ENV = "PQ_ANCHORED_COST_ENGINE", "PQ_ANCHORED_COST_RS_LIB", "PQ_ANCHORED_COST_RS_SHA256"
ABI_VERSION = 1
calls = {"fit": 0, "dex": 0, "extrapolate": 0}  # successful kernel calls: proof the engine ran
_loaded: dict[tuple[str, str], ctypes.CDLL] = {}
_P, _S = ctypes.c_void_p, ctypes.c_size_t


def _load(path: str, sha: str) -> ctypes.CDLL:
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise RuntimeError(f"{LIB_ENV} requires its SHA-256 in {SHA_ENV}")
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != sha:
        raise RuntimeError(f"pq-anchored-cost-rs SHA-256 mismatch: {digest}")
    lib = ctypes.CDLL(path)
    lib.pqac_abi_version.restype = ctypes.c_uint32
    if lib.pqac_abi_version() != ABI_VERSION:
        raise RuntimeError("pq-anchored-cost-rs ABI version differs")
    signatures = {"fit_shape": [_S, _P, _P, _P, _S, _S, _P, _S, _P, _P, _P],
                  "dex": [_S, *[_P] * 4], "extrapolate": [_S, *[_P] * 5]}
    for name, argtypes in signatures.items():
        fn = getattr(lib, f"pqac_{name}")
        fn.restype, fn.argtypes = ctypes.c_int32, argtypes
    return lib


def engine() -> ctypes.CDLL | None:
    """The loaded library, or None when the Python reference is selected."""
    mode = os.environ.get(ENGINE_ENV, "auto")
    if mode not in {"auto", "python", "rust"}:
        raise RuntimeError(f"{ENGINE_ENV} must be auto, python or rust")
    path = os.environ.get(LIB_ENV)
    if mode == "python" or (mode == "auto" and not path):
        return None
    if not path:
        raise RuntimeError(f"{ENGINE_ENV}=rust requires {LIB_ENV}")
    key = (path, os.environ.get(SHA_ENV, ""))
    if key not in _loaded:
        _loaded[key] = _load(*key)
    return _loaded[key]


def _addr(values: array) -> int:
    return values.buffer_info()[0]


def _doubles(values) -> array:
    return array("d", values)


def fit_shape(lib, units, keys, values, features, reference):
    """``(coefficients, log_shape, rank, n_units)`` or None.

    ``units``/``keys`` are per-observation labels; ``features`` maps key to its row.
    """
    widths = {len(row) for row in features.values()}
    if len(widths) != 1 or reference not in features:
        return None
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
        return None
    calls["fit"] += 1
    return tuple(coefficients), dict(zip(features, log_shape)), info[0], info[1]


def dex(lib, aura, weight):
    """``(differences, rms, max_abs)`` or None."""
    a, w = _doubles(aura), _doubles(weight)
    diff, stats = array("d", bytes(8 * len(a))), array("d", bytes(16))
    if lib.pqac_dex(len(a), _addr(a), _addr(w), _addr(diff), _addr(stats)):
        return None
    calls["dex"] += 1
    return list(diff), stats[0], stats[1]


def extrapolate(lib, numerators, denominators, anchors):
    """``(ratios, values)`` or None for flat per-candidate arrays."""
    n, d, a = _doubles(numerators), _doubles(denominators), _doubles(anchors)
    ratios, values = array("d", bytes(8 * len(n))), array("d", bytes(8 * len(n)))
    if lib.pqac_extrapolate(len(n), _addr(n), _addr(d), _addr(a), _addr(ratios), _addr(values)):
        return None
    calls["extrapolate"] += 1
    return list(ratios), list(values)
