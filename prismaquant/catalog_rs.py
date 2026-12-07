"""ctypes bridge to the ``pq-catalog-rs`` cdylib (stdlib only).

Loaded on demand when ``PQ_CATALOG_RS`` is set, verified against
``PQ_CATALOG_RS_SHA256`` and mapped from a sealed ``memfd``. When
``PQ_CATALOG_RS`` is unset, every helper returns ``None`` so callers fall back
transparently to the Python reference implementation.
"""
from __future__ import annotations

from array import array
from collections.abc import Sequence
import ctypes
import fcntl
import os
import stat
import threading

from .allocator_core_rs import (
    AllocatorCoreError,
    _alloc_core_memfd,
    _check_path as _check_abs_path,
    _open_nofollow,
)
from .digests import bytes_sha256hex, is_sha256hex

LIB_ENV = "PQ_CATALOG_RS"
SHA_ENV = "PQ_CATALOG_RS_SHA256"
ABI_VERSION = 2

_F_ADD_SEALS, _SEALS = 1033, 0x1 | 0x2 | 0x4 | 0x8

_P, _S, _U8, _U32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint32
_SIGNATURES = {
    "bytes_sha256_hex": [_P, _S, _P],
    "strict_json_validate_and_hash": [_P, _S, _U8, _P, _P, _S, _P],
    "canonical_encode_and_hash": [_P, _S, _U8, _U8, _P, _P, _S, _P, _P, _S, _P],
    "encode_choices": [_P, _S, _U32, _P, _S, _P],
    "decode_choices": [_P, _S, _S, _U32, _P],
    "hash_files_parallel": [_P, _S, _S, _P, _P, _P, _P, _P, _S, _P],
}

_ERR_INVALID_UTF8 = 2
_ERR_DUPLICATE_KEY = 3
_ERR_NON_FINITE = 4
_ERR_SYNTAX = 5
_ERR_DEPTH = 6
_ERR_BUF_TOO_SMALL = 7
_ERR_INVALID_WIDTH = 8
_ERR_INDEX_OUT_OF_RANGE = 9
_ERR_INVALID_BASE64 = 10
_ERR_UNUSED_BITS = 11
_ERR_IO = 12
_ERR_IDENTITY_MISMATCH = 13

_loaded: dict[tuple[str, str], ctypes.CDLL | CatalogRsError] = {}
_load_lock = threading.Lock()


class CatalogRsError(RuntimeError):
    """Configuration or internal kernel error in pq-catalog-rs."""


class DuplicateJsonKeyError(ValueError):
    """Raised when strict JSON validation encounters a duplicate object key."""

    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate field {key}")
        self.key = key


class NonFiniteJsonError(ValueError):
    """Raised when strict JSON validation encounters NaN/Infinity/-Infinity."""

    def __init__(self, constant: str) -> None:
        super().__init__(f"invalid number {constant}")
        self.constant = constant


def _catalog_verified_bytes(path: str, pin: str) -> bytes:
    try:
        fd = _open_nofollow(path)
    except OSError as exc:
        raise CatalogRsError(f"cannot open {LIB_ENV} {path!r}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise CatalogRsError(f"{LIB_ENV} {path!r} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read()
    finally:
        os.close(fd)
    if bytes_sha256hex(data) != pin:
        raise CatalogRsError(f"pq-catalog-rs SHA-256 mismatch for {path}")
    return data


def _catalog_open_library(path: str, pin: str) -> ctypes.CDLL | CatalogRsError:
    data = _catalog_verified_bytes(path, pin)
    fd = _alloc_core_memfd()
    try:
        with os.fdopen(fd, "wb", closefd=False) as sink:
            sink.write(data)
        fcntl.fcntl(fd, _F_ADD_SEALS, _SEALS)
        lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            raise CatalogRsError(f"cannot load pq-catalog-rs {path!r}: {exc}") from exc
        raise
    def _close_rejected() -> None:
        try:
            dlclose = ctypes.CDLL(None).dlclose
            dlclose.argtypes, dlclose.restype = [ctypes.c_void_p], ctypes.c_int
            dlclose(lib._handle)
        finally:
            os.close(fd)

    try:
        lib.pqcat_abi_version.restype = ctypes.c_uint32
        if lib.pqcat_abi_version() != ABI_VERSION:
            _close_rejected()
            return CatalogRsError("pq-catalog-rs ABI version differs")
        for name, argtypes in _SIGNATURES.items():
            fn = getattr(lib, f"pqcat_{name}")
            fn.restype, fn.argtypes = ctypes.c_int32, argtypes
    except AttributeError as exc:
        _close_rejected()
        return CatalogRsError(f"pq-catalog-rs lacks a symbol: {exc}")
    return lib


def catalog_rs_engine() -> ctypes.CDLL | None:
    """Return the verified pq-catalog-rs CDLL, or None when unavailable."""
    path, pin = os.environ.get(LIB_ENV), os.environ.get(SHA_ENV)
    if path is None and pin is None:
        import json, platform
        from pathlib import Path
        manifests = Path(__file__).resolve().with_name("rust_bins_manifests.json")
        try:
            entry = json.loads(manifests.read_text(encoding="utf-8"))["architectures"][platform.machine()]["crates"]["pq-catalog-rs"]
            if isinstance(entry["path"], str) and isinstance(entry["sha256"], str) and Path(entry["path"]).parent.is_dir():
                path, pin = entry["path"], entry["sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if path is None:
            return None
    elif path is None:
        raise CatalogRsError(f"{SHA_ENV} is set without {LIB_ENV}")
    if not is_sha256hex(pin):
        raise CatalogRsError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
    try:
        _check_abs_path(path)
    except AllocatorCoreError as exc:
        raise CatalogRsError(f"{LIB_ENV} must be a normalized absolute path, not {path!r}") from exc
    with _load_lock:
        if (path, pin) not in _loaded:
            _loaded[path, pin] = _catalog_open_library(path, pin)
        lib = _loaded[path, pin]
    if isinstance(lib, CatalogRsError):
        raise lib
    return lib


def _exact_bytes(data: bytes | bytearray | memoryview) -> bytes:
    """Coerce bytes subclasses / buffer views to exact ``bytes`` without calling ``__bytes__``."""
    return data if type(data) is bytes else bytes(memoryview(data))


def rs_bytes_sha256hex(data: bytes | bytearray | memoryview) -> str | None:
    lib = catalog_rs_engine()
    if lib is None:
        return None
    raw = _exact_bytes(data)
    out = ctypes.create_string_buffer(64)
    rc = lib.pqcat_bytes_sha256_hex(raw, len(raw), out)
    if rc != 0:
        raise CatalogRsError(f"pqcat_bytes_sha256_hex failed with status {rc}")
    return out.raw.decode("ascii")


def _raise_json_error(rc: int, err_buf: ctypes.Array[ctypes.c_char], err_len: ctypes.c_size_t) -> None:
    msg = err_buf.raw[: err_len.value].decode("utf-8", errors="replace")
    if rc == _ERR_INVALID_UTF8:
        raise UnicodeDecodeError("utf-8", b"", 0, 1, "invalid utf-8")
    if rc == _ERR_DUPLICATE_KEY:
        raise DuplicateJsonKeyError(msg)
    if rc == _ERR_NON_FINITE:
        raise NonFiniteJsonError(msg)
    if rc in (_ERR_SYNTAX, _ERR_DEPTH):
        raise ValueError(f"invalid JSON: {msg}")
    raise CatalogRsError(f"pq-catalog-rs JSON kernel failed with status {rc}")


def rs_strict_json_validate_and_hash(raw: bytes, *, reject_constants: bool = True) -> str | None:
    lib = catalog_rs_engine()
    if lib is None:
        return None
    raw = _exact_bytes(raw)
    out_hex = ctypes.create_string_buffer(64)
    err_buf = ctypes.create_string_buffer(256)
    err_len = ctypes.c_size_t(0)
    rc = lib.pqcat_strict_json_validate_and_hash(
        raw, len(raw), 1 if reject_constants else 0,
        out_hex, err_buf, len(err_buf), ctypes.byref(err_len),
    )
    if rc != 0:
        _raise_json_error(rc, err_buf, err_len)
    return out_hex.raw.decode("ascii")


def rs_canonical_encode_and_hash(
    raw: bytes, *, ensure_ascii: bool = True, allow_nan: bool = False,
) -> tuple[bytes, str] | None:
    lib = catalog_rs_engine()
    if lib is None:
        return None
    raw = _exact_bytes(raw)
    out_hex = ctypes.create_string_buffer(64)
    out_cap = max(len(raw) * 2, 256)
    out_buf = ctypes.create_string_buffer(out_cap)
    out_len = ctypes.c_size_t(0)
    err_buf = ctypes.create_string_buffer(256)
    err_len = ctypes.c_size_t(0)
    rc = lib.pqcat_canonical_encode_and_hash(
        raw, len(raw), 1 if ensure_ascii else 0, 1 if allow_nan else 0,
        out_hex, out_buf, out_cap, ctypes.byref(out_len),
        err_buf, len(err_buf), ctypes.byref(err_len),
    )
    if rc == _ERR_BUF_TOO_SMALL:
        out_cap = out_len.value
        out_buf = ctypes.create_string_buffer(out_cap)
        rc = lib.pqcat_canonical_encode_and_hash(
            raw, len(raw), 1 if ensure_ascii else 0, 1 if allow_nan else 0,
            out_hex, out_buf, out_cap, ctypes.byref(out_len),
            err_buf, len(err_buf), ctypes.byref(err_len),
        )
    if rc != 0:
        _raise_json_error(rc, err_buf, err_len)
    return out_buf.raw[: out_len.value], out_hex.raw.decode("ascii")


def rs_encode_choices(indices: Sequence[int], width: int) -> str | None:
    lib = catalog_rs_engine()
    if lib is None:
        return None
    if type(width) is not int or not (1 <= width <= 16):
        raise ValueError("invalid frontier choice width")
    max_val = 1 << width
    items = []
    for idx in indices:
        if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < max_val):
            raise ValueError("invalid frontier choice index")
        items.append(idx)
    arr = array("I", items)
    n = len(arr)
    byte_len = (n * width + 7) // 8
    b64_cap = max(4 * ((byte_len + 2) // 3), 4)
    out_buf = ctypes.create_string_buffer(b64_cap)
    out_len = ctypes.c_size_t(0)
    addr = arr.buffer_info()[0] if n else 0
    rc = lib.pqcat_encode_choices(addr, n, width, out_buf, b64_cap, ctypes.byref(out_len))
    if rc == _ERR_BUF_TOO_SMALL:
        b64_cap = out_len.value
        out_buf = ctypes.create_string_buffer(b64_cap)
        rc = lib.pqcat_encode_choices(addr, n, width, out_buf, b64_cap, ctypes.byref(out_len))
    if rc in (_ERR_INVALID_WIDTH, _ERR_INDEX_OUT_OF_RANGE):
        raise ValueError("invalid frontier choice encoding")
    if rc != 0:
        raise CatalogRsError(f"pqcat_encode_choices failed with status {rc}")
    return out_buf.raw[: out_len.value].decode("ascii")


def rs_decode_choices(b64: str, count: int, width: int) -> list[int] | None:
    lib = catalog_rs_engine()
    if lib is None:
        return None
    if type(width) is not int or not (1 <= width <= 16):
        raise ValueError("invalid frontier choice width")
    raw_b64 = _exact_bytes(b64.encode("ascii"))
    out = array("I", [0]) * count
    addr = out.buffer_info()[0] if count else 0
    rc = lib.pqcat_decode_choices(raw_b64, len(raw_b64), count, width, addr)
    if rc == _ERR_UNUSED_BITS:
        raise ValueError("unused frontier choice bits are set")
    if rc == _ERR_INVALID_BASE64:
        raise ValueError("invalid base64 encoding")
    if rc == _ERR_INVALID_WIDTH:
        raise ValueError("invalid frontier choice width")
    if rc != 0:
        raise CatalogRsError(f"pqcat_decode_choices failed with status {rc}")
    return list(out)


def rs_hash_files_parallel(entries: Sequence[tuple[str, int, int, int]]) -> list[str] | None:
    """Hash ``(path, st_dev, st_ino, st_size)`` entries in parallel with O_NOFOLLOW + fstat."""
    lib = catalog_rs_engine()
    if lib is None:
        return None
    items = list(entries)
    if not items:
        return []
    paths = [e[0] for e in items]
    devs = array("Q", (e[1] for e in items))
    inos = array("Q", (e[2] for e in items))
    sizes = array("Q", (e[3] for e in items))
    joined = "\0".join(paths).encode("utf-8")
    count = len(items)
    out_hex = ctypes.create_string_buffer(count * 64)
    err_buf = ctypes.create_string_buffer(512)
    err_len = ctypes.c_size_t(0)
    rc = lib.pqcat_hash_files_parallel(
        joined, len(joined), count,
        devs.buffer_info()[0], inos.buffer_info()[0], sizes.buffer_info()[0],
        out_hex, err_buf, len(err_buf), ctypes.byref(err_len),
    )
    if rc == _ERR_IDENTITY_MISMATCH:
        msg = err_buf.raw[: err_len.value].decode("utf-8", errors="replace")
        raise ValueError(f"file identity differs for {msg}")
    if rc == _ERR_IO:
        msg = err_buf.raw[: err_len.value].decode("utf-8", errors="replace")
        raise OSError(msg)
    if rc != 0:
        raise CatalogRsError(f"pqcat_hash_files_parallel failed with status {rc}")
    raw = out_hex.raw.decode("ascii")
    return [raw[i * 64 : (i + 1) * 64] for i in range(count)]
