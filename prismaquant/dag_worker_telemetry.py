"""Worker-side efficiency telemetry and GPU power sampling for fleet DAG attempts."""
from contextlib import contextmanager, suppress
import os
from pathlib import Path
import socket
import subprocess
import time
from uuid import uuid4

from .dag_telemetry import (
    PHASES,
    TIERS,
    WORK,
    WORKER_EVENTS,
    WORKER_FILE,
    _append,
    _line,
)
from .io_spans import GB10_POWER_ENVELOPE_W, GpuPowerSampler, PeriodicSampler


class WorkerTelemetry:
    """The phases of one attempt, on its own host. ``span`` times one phase, and ``hardware`` watches the whole payload."""

    def __init__(self, directory=None, *, clock=time.time, mono=time.monotonic):
        self.path = Path(directory or os.environ["OUT"]) / WORKER_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock, self.mono, self.host = clock, mono, socket.gethostname().split(".")[0]
        self.facts = {}

    def event(self, name, **facts):
        if name not in WORKER_EVENTS:
            raise ValueError(f"unknown worker event {name}")
        _append(self.path, [_line(dict(facts, event=name, utc=self.clock(), mono_s=self.mono(), clock=self.host))])

    def work(self, **facts):
        """Add facts of the finished work to the hardware event: ``cells``, ``units`` or ``tokens``, and measured peaks or times."""
        self.facts |= facts

    @contextmanager
    def span(self, phase, **facts):
        """Time one phase. The body can add facts, such as ``bytes``, to the mapping that it gets. ``tier`` names a storage tier."""
        if facts.get("tier", "ram") not in TIERS:
            raise ValueError(f"unknown storage tier {facts['tier']}")
        span_id = uuid4().hex
        self.event(phase + "_start", **facts, span_id=span_id)
        start = self.mono()
        try:
            yield facts
        finally:
            self.event(phase + "_end", **facts, span_id=span_id, seconds=self.mono() - start)

    @contextmanager
    def hardware(self, *, host_budget_bytes=None, sampler=None):
        """Sample the GPU power of the body and record it with the peaks and the work that the body reported.

        A failed sensor is a recorded fault, never a zero and never a failure of the work.
        """
        sampler = sampler or power_sampler()
        sampler.start()
        start = self.mono()
        try:
            yield self
        finally:
            seconds = self.mono() - start
            sampler.stop()
            watts, doc = list(sampler.samples), dict(self.facts, seconds=seconds)
            self.facts.clear()
            if watts:
                mean, envelope = sum(watts) / len(watts), sampler.envelope_w
                doc |= dict(power_samples=len(watts), mean_power_w=mean, peak_power_w=max(watts), joules=mean * seconds,
                            power_envelope_w=envelope, power_envelope_fraction=envelope and mean / envelope)
                doc |= {f"{k}_per_joule": doc[k] / (mean * seconds) for k in WORK if doc.get(k) and mean * seconds > 0}
            if sampler.error:
                doc["power_error"] = str(sampler.error)
            doc["peak_rss_bytes"] = doc.get("rss_bytes")
            if "cgroup_peak_bytes" not in doc:
                doc["cgroup_peak_bytes"] = cgroup_peak_bytes()
            if host_budget_bytes:
                doc["host_budget_bytes"] = host_budget_bytes
            self.event("hardware", **{k: v for k, v in doc.items() if v is not None})


def cgroup_dir(root=Path("/sys/fs/cgroup"), proc=Path("/proc/self/cgroup")):
    unit = next((line[3:] for line in proc.read_text().splitlines() if line.startswith("0::/")), None)
    if not unit or ".." in Path(unit).parts:
        raise ValueError("missing cgroup v2 path")
    return root / unit.lstrip("/")


def cgroup_peak_bytes(root=Path("/sys/fs/cgroup"), proc=Path("/proc/self/cgroup")):
    """The memory peak of the job's cgroup, or ``None``. It has all child processes, but no GPU memory of a GB10."""
    with suppress(OSError, ValueError):
        return int((cgroup_dir(root, proc) / "memory.peak").read_text())


class _Hwmon:
    """The board power of an AMD GPU from its hwmon sensor, in the form of ``GpuPowerSampler``."""

    interval_s = 1.0

    def __init__(self, sensor):
        self.samples, self.error, self._sensor = [], None, sensor
        cap = sensor.with_name("power1_cap")
        self.envelope_w = int(cap.read_text()) / 1e6 if cap.exists() else None
        self._sampler = PeriodicSampler(self._tick, interval_s=self.interval_s, name="gpu-power")

    def _tick(self):
        try:
            self.samples.append(int(self._sensor.read_text()) / 1e6)
        except (OSError, ValueError) as exc:
            self.error = f"{self._sensor}: {exc}"
            return False

    def start(self):
        self._sampler.start()

    def stop(self):
        self._sampler.stop(timeout=5)


def power_sampler(drm=Path("/sys/class/drm"), query=subprocess.run):
    """The power sampler of this host's GPU, with ``envelope_w``: the limit that the board states, or the GB10 envelope."""
    for name in ("power1_average", "power1_input"):
        if found := sorted(drm.glob(f"card*/device/hwmon/hwmon*/{name}")):
            return _Hwmon(found[-1])  # A CPU with graphics comes first.
    sampler, sampler_limit = GpuPowerSampler(), None
    with suppress(OSError, ValueError, IndexError, subprocess.SubprocessError):
        reply = query(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        text = reply.stdout.strip().splitlines()[0].strip()
        # A GB10 has no limit register: ``nvidia-smi`` says [N/A], and the fleet measured its envelope.
        sampler_limit = GB10_POWER_ENVELOPE_W if "N/A" in text else float(text)
    sampler.envelope_w = sampler_limit
    return sampler
