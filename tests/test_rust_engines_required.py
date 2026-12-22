"""Check missing engines in source checkouts and sdist installs (#5975)."""
from __future__ import annotations

import errno
import fcntl
import os
import re

import pytest

from prismaquant import (
    alloc_candidates_rs, allocator_core_rs, anchored_cost_rs, catalog_rs, frontier_trace_rs, io_rs, joint_quanta_rs,
    measured_prices_rs, pact_solve_rs, resource_report_rs, rust_engines, shipcard_rs, tessera_allocator,
    tessera_rate_surface,
)

ENTRY_POINTS = {
    "pact-solve-rs": lambda: pact_solve_rs._pact_solve_exchange(None),
    "pq-alloc-candidates-rs": alloc_candidates_rs.program,
    "pq-allocator-core-rs": allocator_core_rs.allocator_core_engine,
    "pq-anchored-cost-rs": anchored_cost_rs.engine,
    "pq-catalog-rs": catalog_rs.catalog_rs_engine,
    "pq-frontier-trace-rs": frontier_trace_rs._pinned_engine_config,
    "pq-io-rs": io_rs.library,
    "pq-joint-quanta-rs": joint_quanta_rs._jq_configuration,
    "pq-measured-prices-rs": lambda: measured_prices_rs.kernel().__enter__(),
    "pq-rate-surface-rs": tessera_rate_surface._rs_read,
    "pq-resource-report-rs": resource_report_rs._rr_engine,
    "pq-shipcard-rs": shipcard_rs.shipcard_engine,
    "pq-tessera-allocator-rs": tessera_allocator._engine,
}


def test_every_python_bridge_is_listed():
    assert ENTRY_POINTS.keys() == rust_engines.KNOWN_CRATES.keys() - {"pq-graph-rs"}
    assert not hasattr(rust_engines, "optional_engine")


@pytest.mark.parametrize("crate,bridge,error", [
    ("pq-catalog-rs", catalog_rs, catalog_rs.CatalogRsError),
    ("pq-io-rs", io_rs, io_rs.IoRsError),
    ("pq-allocator-core-rs", allocator_core_rs, allocator_core_rs.AllocatorCoreError),
])
def test_incompatible_library_refuses_python_fallback(monkeypatch, crate, bridge, error):
    monkeypatch.setattr(bridge, "_cache" if bridge is io_rs else "_loaded", {})
    monkeypatch.setattr(bridge, "ABI_VERSION", -1)
    with pytest.raises(error, match="ABI version differs"):
        ENTRY_POINTS[crate]()


@pytest.mark.parametrize("crate", sorted(ENTRY_POINTS))
def test_a_missing_engine_is_refused(monkeypatch, tmp_path, crate):
    for name in rust_engines.ALLOWED_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rust_engines, "_manifest_docs", lambda: ())
    monkeypatch.setattr(rust_engines, "_engines", {})
    monkeypatch.setattr(rust_engines, "BUILD_SCRIPT", tmp_path / "builder.py")
    rust_engines.BUILD_SCRIPT.touch()
    monkeypatch.setattr(rust_engines, "CRATES_ROOT", tmp_path / "crates")
    rust_engines.CRATES_ROOT.mkdir()
    path_env = rust_engines.KNOWN_CRATES[crate][0]
    with pytest.raises(rust_engines.RustEnvError, match="^" + re.escape(
            f"no {crate} engine: set {path_env}, or build the engines with {rust_engines.BUILD_COMMAND}") + "$"):
        ENTRY_POINTS[crate]()
    rust_engines.CRATES_ROOT.rmdir()
    with pytest.raises(rust_engines.RustEnvError, match=f"no {crate} engine: set {path_env}.*platform wheel"):
        rust_engines.locate_engine(crate)


def test_add_seals_retries_transient_ebusy_and_fails_closed(monkeypatch):
    calls = []
    real_fcntl = fcntl.fcntl

    def flaky_fcntl(fd, cmd, arg=0):
        calls.append((fd, cmd, arg))
        if len(calls) < 3:
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(rust_engines.fcntl, "fcntl", flaky_fcntl)
    fd = rust_engines.seal_engine(b"sealed-payload", "pq-test-seal")
    try:
        assert len(calls) == 3
        assert os.pread(fd, 32, 0) == b"sealed-payload"
    finally:
        os.close(fd)

    non_ebusy_calls = []

    def eperm_fcntl(fd, cmd, arg=0):
        non_ebusy_calls.append(cmd)
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(rust_engines.fcntl, "fcntl", eperm_fcntl)
    with pytest.raises(OSError) as exc:
        rust_engines._add_seals(0, attempts=4)
    assert exc.value.errno == errno.EPERM and len(non_ebusy_calls) == 1

    busy_calls = []

    def always_busy(fd, cmd, arg=0):
        busy_calls.append(cmd)
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(rust_engines.fcntl, "fcntl", always_busy)
    with pytest.raises(OSError) as exc:
        rust_engines._add_seals(0, attempts=3)
    assert exc.value.errno == errno.EBUSY and len(busy_calls) == 3
