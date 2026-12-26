"""Verified, reserved reads before admit stay inside the existing window (#1743)."""

import threading

import torch

from prismaquant import calibration_capture_cache as cc
from capture_row_stream_fixtures import LOAD_POLICY, UNITS, stream_fixture


def test_selected_capture_overlaps_reads_and_preserves_the_serial_receipt(monkeypatch, tmp_path):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    _, _, state = stream_fixture(monkeypatch, tmp_path)
    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", "1")
    serial = {}
    values, receipt = cc.prefetch_capture(state["manifest"], expected_identity=state["canonical"],
        census=state["census"], names=UNITS, device="cpu",
        verified_load_policy=LOAD_POLICY, load_execution=serial)
    for name in UNITS:
        assert torch.equal(values[0][name], state["acts"][name])
        assert torch.equal(values[1][name], state["hessians"][name])

    second = threading.Event()
    reads = []
    original = cc._verified_capture_entry

    def verified(path, name, **kwargs):
        reads.append(name)
        if name == UNITS[0]:
            assert second.wait(10), "the second read waited for the first to finish"
        elif name == UNITS[1]:
            second.set()
        return original(path, name, **kwargs)

    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", "2")
    monkeypatch.setattr(cc, "_verified_capture_entry", verified)
    concurrent = {}
    actual, parallel_receipt = cc.prefetch_capture(
        state["manifest"], expected_identity=state["canonical"], census=state["census"],
        names=UNITS, device="cpu", verified_load_policy=LOAD_POLICY, load_execution=concurrent)
    assert sorted(reads) == UNITS
    assert parallel_receipt == receipt and concurrent == serial
    for name in UNITS:
        assert torch.equal(actual[0][name], values[0][name])
        assert torch.equal(actual[1][name], values[1][name])
    assert serial["loaded_entries"] == len(UNITS) and serial["live_buffer_bytes"] == 0
