"""A power-reader exit before requested stop must invalidate retained samples."""
from __future__ import annotations

import io
import subprocess
import threading

import pytest

from prismaquant.io_spans import GpuPowerSampler


class _EndedProcess:
    def __init__(self, code):
        self.stdout = io.StringIO("70\n")
        self.returncode = code

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def wait(self, timeout):
        return self.returncode


class _LiveProcess:
    def __init__(self):
        self.stdout = self
        self.waiting = threading.Event()
        self.stopped = threading.Event()
        self._first = True
        self.returncode = None

    def readline(self):
        if self._first:
            self._first = False
            return "70\n"
        self.waiting.set()
        if not self.stopped.wait(5):
            raise OSError("fixture did not receive process termination")
        return ""

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self.stopped.set()

    def wait(self, timeout):
        assert self.stopped.wait(timeout)
        return self.returncode


@pytest.mark.parametrize("returncode", [0, 7], ids=["clean_early_eof", "failed_child"])
def test_public_sampler_marks_unexpected_eof_even_with_retained_samples(monkeypatch, returncode):
    process = _EndedProcess(returncode)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    try:
        sampler._sampler.join(timeout=5)
        assert not sampler._sampler.is_alive(), "real power-reader thread did not finish"
    finally:
        record = sampler.stop()
    assert record["sample_count"] == 1
    assert record.get("sampler_error"), (
        "power child ended before the row requested stop, but retained samples "
        f"remain indistinguishable from a complete reading: {record}"
    )


def test_public_sampler_requested_stop_preserves_successful_sample(monkeypatch):
    process = _LiveProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    try:
        assert process.waiting.wait(5), "real sampler did not consume its first sample"
    finally:
        record = sampler.stop()
    assert not sampler._sampler.is_alive()
    assert "sampler_error" not in record
    assert record["sample_count"] == 1
    assert record["gpu_power_w_p50"] == 70.0
    assert record["gpu_joules"] == 70.0


def test_public_stop_reports_known_child_death_before_reader_sees_eof(monkeypatch):
    process = _LiveProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    try:
        assert process.waiting.wait(5)
        process.returncode = 7
    finally:
        record = sampler.stop()
    assert not sampler._sampler.is_alive()
    assert record.get("sampler_error")


def test_public_stop_reports_a_reader_still_alive_after_join(monkeypatch):
    class StuckProcess(_LiveProcess):
        def terminate(self):
            self.returncode = -15

        def wait(self, timeout):
            return self.returncode

    process = StuckProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    try:
        assert process.waiting.wait(5)
        record = sampler.stop()
        assert "reader did not stop" in record.get("sampler_error", "")
    finally:
        process.stopped.set()
        sampler._sampler.join(timeout=5)
    assert not sampler._sampler.is_alive()


def test_sampler_teardown_failure_does_not_replace_workload_failure(monkeypatch):
    class FailedWait(_LiveProcess):
        def wait(self, timeout):
            raise OSError("controlled process wait failure")

    class WorkloadFailure(RuntimeError):
        pass

    process = FailedWait()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    with pytest.raises(WorkloadFailure, match="original workload failure"):
        try:
            assert process.waiting.wait(5)
            raise WorkloadFailure("original workload failure")
        finally:
            record = sampler.stop()
    assert not sampler._sampler.is_alive()
    assert "teardown failed" in record.get("sampler_error", "")


# Public sampler summaries keep percentile order on short valid windows.
class _PowerProcess:
    """Only the external process boundary is replaced; no GPU is launched."""

    def __init__(self, readings):
        self.stdout = self
        self._lines = iter(f"{value}\n" for value in readings)
        self.waiting = threading.Event()
        self.terminated = threading.Event()
        self.returncode = None

    def readline(self):
        try:
            return next(self._lines)
        except StopIteration:
            self.waiting.set()
            if not self.terminated.wait(5):
                raise OSError("fixture process was not terminated")
            return ""

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self.terminated.set()

    def wait(self, timeout):
        assert self.terminated.wait(timeout)
        return self.returncode


@pytest.mark.parametrize("readings", [
    [30.25, 12.5],
    [70.0],
    [130.0, 10.0, 70.0],
], ids=["two-sample-order", "singleton-control", "three-sample-control"])
def test_public_stop_preserves_power_percentile_order(monkeypatch, readings):
    process = _PowerProcess(readings)
    launches = []

    def launch(argv, **kwargs):
        launches.append(argv)
        assert kwargs["stdout"] is subprocess.PIPE
        assert kwargs["stderr"] is subprocess.DEVNULL
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    sampler = GpuPowerSampler().start()
    try:
        assert process.waiting.wait(5), "sampler did not consume the valid readings"
    finally:
        record = sampler.stop()
    assert len(launches) == 1
    assert not sampler._sampler.is_alive()
    assert "sampler_error" not in record
    assert sampler.samples == readings
    assert record["sample_count"] == len(readings)
    assert record["gpu_joules"] == sum(readings)
    assert min(readings) <= record["gpu_power_w_p50"]
    assert record["gpu_power_w_p50"] <= record["gpu_power_w_p95"], record
    assert record["gpu_power_w_p95"] <= record["gpu_power_w_max"] == max(readings)


@pytest.mark.parametrize(("readings", "p50", "p95"), [
    ([30.25, 12.5], 12.5, 30.25),
    ([130.0, 10.0, 70.0], 70.0, 130.0),
    ([40.0, 10.0, 30.0, 20.0], 20.0, 40.0),
    (list(range(20, 0, -1)), 10, 19),
], ids=["two-observations", "three-observations", "even-median", "exact-p95-rank"])
def test_public_stop_reports_nearest_rank_quantiles(monkeypatch, readings, p50, p95):
    process = _PowerProcess(readings)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    sampler = GpuPowerSampler().start()
    try:
        assert process.waiting.wait(5), "sampler did not consume all readings"
    finally:
        record = sampler.stop()
    assert not sampler._sampler.is_alive()
    assert "sampler_error" not in record
    assert record["sample_count"] == len(readings)
    assert record["gpu_power_w_p50"] == p50
    assert record["gpu_power_w_p95"] == p95
    assert record["gpu_power_w_max"] == max(readings)
    assert record["gpu_joules"] == sum(readings)
