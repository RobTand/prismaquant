"""Rust anchored-cost engine (#5647); the kernel tests run the engine that ``locate_engine`` finds."""
from __future__ import annotations

from collections import defaultdict
import errno
import math
import os
import random
import struct
from pathlib import Path
from unittest.mock import MagicMock, mock_open

import pytest

from prismaquant import anchored_cost_rs as rs, rust_engines
from prismaquant.anchored_shape import AnchoredShapeError, LogShapeObservation, SharedLogShape, rank_and_solve
from prismaquant.digests import bytes_sha256hex

CASES = int(os.environ.get("PQ_ANCHORED_COST_PARITY_CASES", "4000"))
EXTREMES = (5e-324, 1e-300, 1e300, 1.7976931348623157e308, 0.0, -0.0, -1.0, math.inf, math.nan)


def _bits(*values) -> tuple[bytes, ...]:
    return tuple(struct.pack("<d", float(v)) for v in values)


def test_engine_selection_never_falls_back_silently(monkeypatch):
    monkeypatch.setattr(rust_engines, "_manifest_docs", lambda: ())
    monkeypatch.setattr(rust_engines, "_engines", {})
    monkeypatch.delenv(rs.LIB_ENV, raising=False)
    monkeypatch.delenv(rs.SHA_ENV, raising=False)
    for mode in (None, "rust"):
        monkeypatch.setenv(rs.ENGINE_ENV, mode) if mode else monkeypatch.delenv(rs.ENGINE_ENV, raising=False)
        with pytest.raises(rust_engines.RustEnvError, match=f"no pq-anchored-cost-rs engine: set {rs.LIB_ENV}"):
            rs.engine()
    monkeypatch.setenv(rs.ENGINE_ENV, "rust")
    monkeypatch.setenv(rs.LIB_ENV, "/nonexistent/libpq.so")
    with pytest.raises(RuntimeError, match=rs.SHA_ENV):
        rs.engine()
    for mode in ("fast", "auto", "python"):
        monkeypatch.setenv(rs.ENGINE_ENV, mode)
        with pytest.raises(RuntimeError, match=f"{rs.ENGINE_ENV} must be rust"):
            rs.engine()


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.setenv(rs.ENGINE_ENV, "rust")
    return rs.engine()


def _panel(rng: random.Random):
    width, n_keys = rng.randint(1, 3), rng.randint(2, 6)
    scale = rng.choice((1.0, 1.0, 1e-7, 1e3, 1e150, 1e-150, 1e308))
    pick = lambda: rng.choice((rng.uniform(-1, 1), float(rng.randint(-3, 3)), 0.0)) * scale  # noqa: E731
    features = {f"k{i}": tuple(pick() for _ in range(width)) for i in range(n_keys)}
    if rng.random() < 0.1:  # rank-deficient
        features = {k: (row[0],) + row[:1] * (width - 1) for k, row in features.items()}
    slope = [rng.uniform(-2, 2) for _ in range(width)]
    observations = []
    for u in range(rng.randint(1, 6)):
        level = rng.uniform(-5, 5)
        for key in rng.sample(sorted(features), 1 if rng.random() < 0.04 else rng.randint(2, n_keys)):
            value = 10.0 ** max(-300.0, min(300.0, level + sum(s * f for s, f in zip(slope, features[key]))))
            if rng.random() < 0.05:
                value = rng.choice(EXTREMES[:4])  # the positive finite extremes
            observations.append(LogShapeObservation(f"unit{u}", key, value))
    if rng.random() < 0.03:
        observations.append(observations[0])
    return observations, features


def _reference(observations, features, reference):
    if any(not math.isfinite(v) for row in features.values() for v in row):
        raise AnchoredShapeError("shape feature must be finite")
    width = len(features[reference])
    by_unit: dict[str, list[tuple[tuple[float, ...], float]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    duplicate = False
    for observation in observations:
        if not isinstance(observation, LogShapeObservation):
            raise AnchoredShapeError("shape observation type is invalid")
        pair = observation.unit, observation.key
        if pair in seen:
            duplicate = True
        seen.add(pair)
        if observation.key not in features:
            raise AnchoredShapeError("unknown shape observation key")
        by_unit[observation.unit].append((features[observation.key], math.log10(observation.value)))
    x_rows: list[tuple[float, ...]] = []
    y_rows: list[float] = []
    try:
        for unit, rows in sorted(by_unit.items()):
            if len(rows) < 2:
                raise AnchoredShapeError(f"panel unit {unit!r} has fewer than two rungs")
            feature_means = tuple(math.fsum(row[index] for row, _ in rows) / len(rows)
                                  for index in range(width))
            value_mean = math.fsum(value for _, value in rows) / len(rows)
            for row, value in rows:
                x_rows.append(tuple(row[index] - feature_means[index] for index in range(width)))
                y_rows.append(value - value_mean)
        rank, coefficients = rank_and_solve(x_rows, y_rows)
        if rank != width:
            raise AnchoredShapeError(f"panel design rank is {rank} of {width}")
        if duplicate:
            raise AnchoredShapeError("duplicate unit/key shape observation")
        log_shape = {
            key: math.fsum(coefficient * (feature - features[reference][index])
                           for index, (coefficient, feature) in enumerate(zip(coefficients, row)))
            for key, row in features.items()
        }
    except (OverflowError, ZeroDivisionError) as exc:
        raise AnchoredShapeError("shape design arithmetic is not representable") from exc
    return SharedLogShape(coefficients, reference, log_shape, rank, len(by_unit), len(observations))


def test_fit_kernel_matches_python_bit_for_bit_and_refuses_together(lib):
    rng, accepted, before = random.Random(5647), 0, rs.calls["fit"]
    for _ in range(CASES):
        observations, features = _panel(rng)
        reference = rng.choice(sorted(features))
        args = lib, [o.unit for o in observations], [o.key for o in observations], [o.value for o in observations], features, reference
        try:
            fit = _reference(observations, features, reference)
        except AnchoredShapeError:
            with pytest.raises(ValueError):
                rs.fit_shape(*args)
            continue
        fast = rs.fit_shape(*args)
        accepted += 1
        assert fast is not None
        coefficients, log_shape, rank, n_units = fast
        assert _bits(*coefficients) == _bits(*fit.coefficients)
        assert list(log_shape) == list(fit.log_shape_by_key)
        assert _bits(*log_shape.values()) == _bits(*fit.log_shape_by_key.values())
        assert (rank, n_units) == (fit.design_rank, fit.n_units)
    assert rs.calls["fit"] - before == accepted > CASES // 10
    print(f"fit parity: {CASES} cases, {accepted} bit-identical, {CASES - accepted} refused together")


def _floats(rng: random.Random, n: int) -> list[float]:
    return [rng.choice(EXTREMES) if rng.random() < 0.08 else 10.0 ** rng.uniform(-30, 30) for _ in range(n)]


def test_dex_kernel_matches_the_reference_diagnostic(lib):
    rng, accepted, before = random.Random(5648), 0, rs.calls["dex"]
    for _ in range(CASES):
        n = rng.randint(1, 6)
        aura, weight = _floats(rng, n), _floats(rng, n)
        try:
            diff = [math.log10(a / w) for a, w in zip(aura, weight)]
            rms = math.sqrt(math.fsum(d * d for d in diff) / len(diff))
            worst = max(abs(d) for d in diff)
        except (ZeroDivisionError, ValueError, OverflowError):
            with pytest.raises(ValueError):
                rs.dex(lib, aura, weight)
            continue
        fast = rs.dex(lib, aura, weight)
        accepted += 1
        assert fast is not None and _bits(*fast[0], fast[1], fast[2]) == _bits(*diff, rms, worst)
    assert rs.calls["dex"] - before == accepted > CASES // 10


@pytest.fixture
def load_library(monkeypatch):
    real = rs.ctypes.CDLL
    load = MagicMock(wraps=real)

    def cdll(path, **kwargs):
        # Python builds without os.memfd_create need the real CDLL(None) to call libc.
        return (real if path is None else load)(path, **kwargs)

    monkeypatch.setattr(rust_engines, "_SEALED", {})
    monkeypatch.setattr(rs.ctypes, "CDLL", cdll)
    yield load
    for fd in rust_engines.sealed_cdylib_fds():
        os.close(fd)  # Only the stub reserved these descriptors. It mapped no library.


@pytest.fixture
def stub_cdll(load_library):
    seen, lib = [], MagicMock()
    lib.pqac_abi_version.return_value = rs.ABI_VERSION

    def cdll(path):
        seen.append(Path(path))
        return lib

    load_library.side_effect = cdll
    return seen, lib


def test_library_loads_from_a_sealed_memory_copy_of_the_verified_bytes(tmp_path, stub_cdll):
    seen, _ = stub_cdll
    source = tmp_path / "lib.so"
    source.write_bytes(b"one")
    first = bytes_sha256hex(b"one")
    rs._open_library(str(source), first)
    loaded = seen[0]
    # R1: no file in a temporary directory, which a noexec mount refuses and the same user can change before dlopen.
    assert loaded.parent == Path("/proc/self/fd") and loaded.read_bytes() == b"one"
    with pytest.raises(OSError), open(loaded, "r+b", buffering=0) as sealed:
        sealed.write(b"x")
    assert loaded.read_bytes() == b"one"
    source.write_bytes(b"two")  # same pathname, new bytes: no reuse of the loaded library
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        rs._open_library(str(source), first)
    rs._open_library(str(source), bytes_sha256hex(b"two"))
    assert seen[1] != seen[0] and seen[1].read_bytes() == b"two"


@pytest.mark.parametrize("kind", ["bare", "symlink", "fifo"])
def test_library_path_must_be_an_explicit_regular_file(tmp_path, monkeypatch, kind, stub_cdll):
    seen, _ = stub_cdll
    (tmp_path / "real.so").write_bytes(b"x")
    os.symlink(tmp_path / "real.so", tmp_path / "link.so")
    os.mkfifo(tmp_path / "pipe.so")
    monkeypatch.chdir(tmp_path)
    path = {"bare": "real.so", "symlink": str(tmp_path / "link.so"), "fifo": str(tmp_path / "pipe.so")}[kind]
    with pytest.raises(RuntimeError, match="explicit path|plain file|regular file"):
        rs._open_library(path, bytes_sha256hex(b"x"))
    assert seen == []


def _assert_released(sealed):
    with pytest.raises(OSError) as closed:
        os.fstat(sealed)
    assert closed.value.errno == errno.EBADF and sealed not in rust_engines.sealed_cdylib_fds()
    assert not rust_engines._SEALED  # A released slot is invisible to sealed_cdylib_fds().


@pytest.mark.parametrize("failure", ["invalid ELF", "write", "seal", "dlopen"])
def test_a_library_that_does_not_load_gives_its_memfd_back(tmp_path, monkeypatch, failure, load_library):
    source, made, memfd = tmp_path / "lib.so", [], rust_engines._memfd
    source.write_bytes(b"not a library")
    monkeypatch.setattr(rust_engines, "_memfd", lambda *flags: made.append(memfd(*flags)) or made[-1])
    fault = OSError(errno.EIO, failure)
    if failure == "write":
        writer = mock_open()
        writer.return_value.write.side_effect = fault
        monkeypatch.setattr(os, "fdopen", writer)
    elif failure == "seal":
        monkeypatch.setattr(rust_engines, "_add_seals", MagicMock(side_effect=fault))
    elif failure == "dlopen":
        load_library.side_effect = fault
    with pytest.raises(RuntimeError, match="cannot load pq-anchored-cost-rs") as refused:
        rs._open_library(str(source), bytes_sha256hex(b"not a library"))
    if failure == "invalid ELF":
        assert isinstance(refused.value.__cause__, OSError)
    else:
        assert refused.value.__cause__ is fault
    (sealed,) = (fd for fd in made if fd >= 0)  # a kernel that refuses MFD_EXEC gives a negative number first
    if failure in ("invalid ELF", "dlopen"):
        load_library.assert_called_once_with(f"/proc/self/fd/{sealed}")
    else:
        load_library.assert_not_called()
    _assert_released(sealed)


@pytest.mark.parametrize("refusal", ["ABI version differs", "lacks a symbol"])
@pytest.mark.parametrize("status", [0, 1])
def test_bind_refusal_releases_the_memfd_only_after_dlclose(tmp_path, monkeypatch, stub_cdll, refusal, status):
    seen, lib = stub_cdll
    if refusal == "ABI version differs":
        lib.pqac_abi_version.return_value = rs.ABI_VERSION + 1
    else:
        del lib.pqac_dex
    close = MagicMock(return_value=status)
    monkeypatch.setattr(rust_engines, "_dlclose", close)
    source = tmp_path / "lib.so"
    source.write_bytes(b"pinned")
    with pytest.raises(RuntimeError, match=refusal):
        rs._open_library(str(source), bytes_sha256hex(b"pinned"))
    close.assert_called_once_with(lib)
    (loaded,) = seen
    sealed = int(loaded.name)
    if status == 0:
        _assert_released(sealed)
    else:
        assert sealed in rust_engines.sealed_cdylib_fds() and os.pread(sealed, 6, 0) == b"pinned"


def test_a_load_keeps_the_slot_of_a_load_in_flight_in_another_bridge(tmp_path, monkeypatch, stub_cdll):
    # #6312: each load pruned the slots that were not reserved. Before its flip, the slot of a load in flight is one.
    seen, _ = stub_cdll
    memfd = rust_engines._memfd
    for name in (b"one", b"two"):
        (tmp_path / name.decode()).write_bytes(name)

    def during_the_first_load(*flags):  # each bridge has its own lock, so a second load can run here
        monkeypatch.setattr(rust_engines, "_memfd", memfd)
        rs._open_library(str(tmp_path / "two"), bytes_sha256hex(b"two"))
        return memfd(*flags)

    monkeypatch.setattr(rust_engines, "_memfd", during_the_first_load)
    rs._open_library(str(tmp_path / "one"), bytes_sha256hex(b"one"))
    assert [path.read_bytes() for path in seen] == [b"two", b"one"]
    assert {int(path.name) for path in seen} == set(rust_engines.sealed_cdylib_fds())


def test_mismatched_buffer_lengths_refuse_before_any_pointer_exists():
    for call in (lambda: rs.fit_shape(None, ["u", "u"], ["k"], [1.0, 2.0], {"k": (0.0,)}, "k"),
                 lambda: rs.dex(None, [1.0], [1.0, 2.0])):
        with pytest.raises(ValueError, match="length"):
            call()
