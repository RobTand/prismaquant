"""Check exposed capture waits on success and failure."""
import json
from types import SimpleNamespace

import pytest

from capture_row_stream_fixtures import _consumer, stream_fixture
from stage_a_source_wait_fixtures import _Delivery
from prismaquant import calibration_capture_cache as cc, io_spans


@pytest.mark.parametrize("ready", [False, True])
def test_observe_only_pending_delivery(ready):
    entry = object()
    delivery = _Delivery(entry, ready=ready)
    ledger = io_spans.ExposedWaitLedger()
    clock = iter([] if ready else [10.0, 12.0]).__next__
    assert _consumer(delivery, ledger.sink, clock=clock) is entry
    assert delivery.calls == 1
    snapshot = ledger.snapshot()
    if ready:
        assert snapshot == {"intervals": [], "takes": []}
    else:
        assert snapshot["intervals"] == [
            dict(kind="row-stream-load", start_unix=10.0, end_unix=12.0)]
        assert snapshot["takes"][0]["unit"] == "unit"
        assert snapshot["takes"][0]["wait_s"] == 2.0
        assert "load_bytes_per_s" not in snapshot["takes"][0]


def test_observe_failed_delivery_without_admitting_it():
    failure = RuntimeError("verified entry refused")
    ledger = io_spans.ExposedWaitLedger()
    delivery = _Delivery(None, error=failure)
    with pytest.raises(RuntimeError) as refused:
        _consumer(delivery, ledger.sink, clock=iter([20.0, 23.0]).__next__)
    assert refused.value is failure
    assert delivery.calls == 1
    assert ledger.snapshot()["takes"][0]["wait_s"] == 3.0


@pytest.mark.parametrize("refused", [False, True])
def test_capture_publishes_scoped_waits_on_success_and_failure(tmp_path, monkeypatch, refused):
    campaign, argv, _ = stream_fixture(monkeypatch, tmp_path)
    if refused:
        failure = RuntimeError("verified entry refused")
        calls = []

        def fail(*args, **kwargs):
            calls.append(kwargs["names"])
            raise failure

        monkeypatch.setattr(cc, "prefetch_capture", fail)
        with pytest.raises(RuntimeError) as caught:
            campaign.main(argv)
        assert caught.value is failure and len(calls) == 1
    else:
        assert campaign.main(argv) == 0
    report = json.loads((tmp_path / "capture.waits.json").read_text())
    assert report["schema"] == "prismaquant.capture_waits.v1"
    assert report["passed"] is (not refused)
    assert report["returncode"] == (None if refused else 0)
    assert report["failure"] == ("RuntimeError: verified entry refused" if refused else None)
    assert report["capture_prefetch_wait"]["coverage"] == "capture-prefetch-only"
    assert report["capture_prefetch_wait"]["power_samples"] == 0
    assert report["capture_prefetch_wait"]["baseline"] is None
    assert report["exposed_wait"]["instrumented"] is False
    assert "publication" in report["exposed_wait"]["reason"]


@pytest.mark.parametrize("failed", [True, False])
def test_observer_failure_preserves_the_delivery_result_or_primary_error(failed):
    entry = object()
    failure = RuntimeError("load failed") if failed else None
    delivery = _Delivery(entry, error=failure)

    def refuse(*_args):
        raise ValueError("observation refused")

    with pytest.raises(RuntimeError) as caught:
        _consumer(delivery, refuse, clock=iter([10., 12.]).__next__)
    assert delivery.calls == 1
    if failed:
        assert caught.value is failure
        assert "load wait observer failed: ValueError: observation refused" in failure.__notes__
    else:
        assert str(caught.value) == "load wait observer failed"
        assert isinstance(caught.value.__cause__, ValueError)
        assert delivery.value is entry


def test_measured_idle_baseline_and_wait_bands_are_published(tmp_path, monkeypatch):
    class Power:
        interval_s = 1.0
        times = [10.0, 11.0, 21.5, 22.5]
        samples = [12.0, 13.0, 12.0, 80.0]

        def start(self):
            return self

        def stop(self):
            return {"sample_count": len(self.samples)}

    monkeypatch.setattr(io_spans, "GpuPowerSampler", Power)
    clock = iter([9.0, 20.0, 24.0])
    monkeypatch.setattr(io_spans, "time", SimpleNamespace(time=lambda: next(clock)))
    with io_spans.CaptureWaitTelemetry() as observed:
        observed.start(tmp_path / "cost.pkl", "cuda")
        observed.before_gpu_work()
        observed.ledger.add("capture_prefetch", 21.0, 23.0)
        observed.returncode = 0
    report = json.loads((tmp_path / "cost.waits.json").read_text())
    block = report["capture_prefetch_wait"]
    assert block["idle_ceiling_w"] == 13.0
    assert block["total"]["wait_s"] == 2.0
    assert block["total"]["idle_band_s"] == 1.0
    assert block["total"]["busy_band_s"] == 1.0
    assert block["total"]["unsampled_s"] == 0.0


def test_telemetry_write_failure_does_not_mask_workload_failure(tmp_path):
    observed = io_spans.CaptureWaitTelemetry()
    observed.start(tmp_path / "cost.pkl", "cpu")
    observed.path.mkdir()
    failure = RuntimeError("primary entry failure")
    observed.__exit__(type(failure), failure, None)
    assert "capture wait telemetry failed" in failure.__notes__[0]
