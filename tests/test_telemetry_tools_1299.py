"""Surviving telemetry reader and tool import checks (PQ #1299)."""
from __future__ import annotations

import importlib
import io
import subprocess

import pytest

from prismaquant import io_spans
from prismaquant.io_spans import GpuPowerSampler, nfs_read_bytes

MOUNTSTATS = """\
device rootfs mounted on / with fstype rootfs
device proc mounted on /proc with fstype proc
device tmpfs mounted on /ram/staged with fstype tmpfs
device 192.168.1.10:/tank/shared mounted on /mnt/shared with fstype nfs4 statvers=1.1
\topts:\trw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,acregmin=3
\tbytes:\t812345678 2000 0 0 790000000 1800 193000 6
device 192.168.1.10:/stage mounted on /stage/staged with fstype nfs4 statvers=1.1
\topts:\trw,vers=4.2
\tbytes:\t7 8 9 10 11 12 13 14
"""


@pytest.fixture
def mountstats(tmp_path, monkeypatch):
    path = tmp_path / "mountstats"
    path.write_text(MOUNTSTATS)
    real = io_spans.read_mountstats
    monkeypatch.setattr(io_spans, "read_mountstats", lambda _path=None: real(path))
    return path


def test_nfs_read_bytes_is_the_old_mount_bytes(mountstats):
    assert nfs_read_bytes(mountstats) == {
        "/mnt/shared": (812345678, 790000000), "/stage/staged": (7, 11)}


class _FakeNvidiaSmi:
    def __init__(self, text):
        self.stdout = io.StringIO(text)

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


@pytest.mark.parametrize(("interval", "loop"), [
    (1.0, ["-l", "1"]), (2, ["-l", "2"]), (0.5, ["-lms", "500"]), (0.1, ["-lms", "100"])])
def test_gpu_power_sampler_loop_argument(monkeypatch, interval, loop):
    launched = []

    def popen(argv, **kwargs):
        launched.append(argv)
        return _FakeNvidiaSmi("")

    monkeypatch.setattr(subprocess, "Popen", popen)
    GpuPowerSampler(interval).start().stop()
    assert launched == [["nvidia-smi", "--query-gpu=power.draw",
                         "--format=csv,noheader,nounits", *loop]]


def test_power_windows_are_unchanged(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *_a, **_k: _FakeNvidiaSmi("30.25\n[N/A]\n12.5\n41.0\n"))
    sampler = GpuPowerSampler(0.1).start()
    sampler._sampler.join(timeout=5)
    sampler.stop()
    assert sampler.samples == [30.25, 12.5, 41.0] and len(sampler.times) == 3
    sampler.times = [100.0, 100.1, 100.2]
    for start, end, expected in (
        (100.0, 100.2, [30.25, 12.5, 41.0]),
        (100.05, 100.2, [12.5, 41.0]),
        (100.1, 100.1, [12.5]),
        (101.0, 102.0, []),
    ):
        assert sampler.watts_between(start, end) == expected


@pytest.mark.parametrize("name", ["nvfp4_served_qdq_bench", "staged_read_stream_ab"])
def test_migrated_tool_imports(name):
    importlib.import_module(f"tools.{name}")
