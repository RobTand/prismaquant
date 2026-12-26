"""Efficiency telemetry of the fleet DAG. It is a part of each run, and no setting turns it off.

* The controller owns ``dag_telemetry.jsonl``. :class:`DagTelemetryCollector` writes one line for each lifecycle event of each
  attempt. The scheduling events come from the reconciler. The queue, start and end times come from the native event log.
* A worker writes its own phases to ``dag_worker_telemetry.jsonl`` in its record directory (:class:`WorkerTelemetry`). The
  controller copies them when the attempt ends, so no two hosts write one file.
* :func:`efficiency` makes ``dag_efficiency_summary.json`` from the events alone: GPU idle gaps with their cause, the phases of
  each stage, the critical path, stragglers, work per joule, tier rates and ranked alerts.

A line has ``utc`` and ``mono_s``. Monotonic clocks of two hosts do not compare, so ``clock`` names the host. The controller has
no monotonic reading of a native event. It derives one from its own clock pair and says so (``mono_basis: "utc"``).
``nvidia_smi.gpu_utilization`` is absent on purpose (``AGENTS.md`` principle 13): rank by power and by work per joule.
"""
from collections import defaultdict
from contextlib import contextmanager, suppress
from graphlib import TopologicalSorter
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import sys
import time
from uuid import uuid4

from .contract_checks import strict_json_loads
from .dag_protocol import HOST_YIELD_PAUSE_S, FailureClass, JobState
from .digests import DIRECT_ASCII_STRICT as codec
from .io_spans import GB10_POWER_ENVELOPE_W, GpuPowerSampler, PeriodicSampler
from .staged_manifest import read_document

SCHEMA, SUMMARY_SCHEMA = "prismaquant.dag_telemetry.v1", "prismaquant.dag_efficiency.v1"
EVENTS_FILE, SUMMARY_FILE, WORKER_FILE = "dag_telemetry.jsonl", "dag_efficiency_summary.json", "dag_worker_telemetry.jsonl"
TIERS = ("rdma", "nvme", "shared_fs", "ram")
PHASES = ("io_read", "io_write", "compute", "verify")
#: The events that a worker may report. The controller makes all others.
WORKER_EVENTS = {"container_ready", "hardware", *(f"{p}_{edge}" for p in PHASES for edge in ("start", "end"))}
CONTROLLER_EVENTS = {"run_meta", "node_ready", "dispatched", "flux_queued", "worker_started", "verify_start", "verify_end", "completed",
                     "failed", "host_lab_yield", "reconcile", "telemetry_invalid"}
#: An alert fires above the limit, except for the power fraction, which fires below it.
HOST_YIELD_THRESHOLD = 3
THRESHOLDS = dict(gpu_idle_gap_pct=5.0, io_wait_pct=15.0, power_envelope_fraction=0.60, straggler_imbalance_ratio=1.15,
                  reconcile_lock_wait_s=5.0)
CAUSES = ("queue_wait", "dispatch_lock_wait", "dependency_barrier_wait", "host_lab_yield")
#: The summed work of a unit, by the name that its rate gets.
WORK = ("cells", "units", "tokens")


def _line(doc):
    return codec.encoded(doc) + b"\n"


def _append(path, lines):
    """Append whole lines with one write, so that a killed writer leaves at most one partial last line."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
    try:
        size = os.fstat(fd).st_size
        torn = size and os.pread(fd, 1, size - 1) != b"\n"
        data = memoryview((b"\n" if torn else b"") + b"".join(lines))
        while data:
            data = data[os.write(fd, data):]
    finally:
        os.close(fd)


def read_events(path, limit=1 << 30):
    """``(events, bad lines)`` of one event file. A line that a killed writer cut is counted and dropped."""
    try:
        raw = read_document(path, limit)[0]
    except FileNotFoundError:
        return [], 0
    good, bad = [], 0
    for line in raw.splitlines():
        try:
            doc = strict_json_loads(line, duplicate=ValueError, constant=ValueError)
            if not isinstance(doc, dict) or not isinstance(doc.get("event"), str) or not _number(doc.get("utc")):
                raise ValueError("not an event")
            good.append(doc)
        except ValueError:
            bad += bool(line)
    return good, bad


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


# ---- the worker --------------------------------------------------------------------------------------------------------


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


# ---- the controller ----------------------------------------------------------------------------------------------------


class DagTelemetryCollector:
    """Record the lifecycle of each attempt, and write the summary when a stage or the campaign ends.

    ``emit`` only keeps a line in memory. ``flush`` writes all lines at once, so no submission waits for this file. A restarted
    controller reads the file and repeats no event of an attempt, except the verification that it does again.
    """

    def __init__(self, directory, *, graph=None, log=None, clock=time.time, mono=time.monotonic, host_yield_threshold=HOST_YIELD_THRESHOLD):
        self.directory = Path(directory)
        self.clock, self.mono = clock, mono
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self.pending = []
        self.events, bad = read_events(self.directory / EVENTS_FILE)
        self.seen = {_identity(e) for e in self.events}
        meta = _run_meta(self.events)
        self.parents = {n: list(graph.parents[n]) for n in sorted(graph.parents)} if graph is not None else meta.get("parents", {})
        self.host_yield_threshold = host_yield_threshold
        if self.parents != meta.get("parents") or host_yield_threshold != meta.get("host_yield_threshold"):
            self.emit("run_meta", parents=self.parents, host_yield_threshold=host_yield_threshold)
        self.roster = defaultdict(set)
        for name in self.parents:
            self.roster[_stage(name)].add(name)
        self.done = {e.get("node"): e["utc"] for e in self.events if e["event"] == "completed"}
        self.finished = {s for s, names in self.roster.items() if names <= self.done.keys()}  # An earlier controller logged these.
        if bad:
            self.emit("telemetry_invalid", file=EVENTS_FILE, lines=bad)

    def emit(self, event, *, at=None, once=False, **facts):
        """Keep one event. ``at`` is the UTC time of an event that another clock measured."""
        if event not in CONTROLLER_EVENTS | WORKER_EVENTS:
            raise ValueError(f"unknown telemetry event {event}")
        now, mono = self.clock(), self.mono()
        doc = {k: v for k, v in facts.items() if v is not None} | dict(schema=SCHEMA, event=event)
        doc |= dict(utc=now, mono_s=mono, mono_basis="read") if at is None else dict(utc=at, mono_s=mono - now + at, mono_basis="utc")
        if once and _identity(doc) in self.seen:
            return
        self.seen.add(_identity(doc))
        if event == "completed":
            self.done[doc["node"]] = doc["utc"]
        self.pending.append(doc)

    def ready(self, name, bound, parents, req, hosts):
        """All inputs of a node passed acceptance. The node waited for the controller since its last parent ended."""
        self.emit("node_ready", once=True, node=name, key=bound.spec.node_key, attempt=1, gpus=req.gpus, eligible=list(hosts),
                  deps_done_utc=max((self.done[p] for p in parents if p in self.done), default=None))

    def dispatched(self, name, record, hosts, req):
        self.emit("dispatched", once=True, node=name, key=record.node_key, attempt=record.attempt, hosts=list(hosts), gpus=req.gpus,
                  id=record.submission_id, estimated_duration_s=req.estimated_duration_s)

    def ended(self, name, record, job, hosts, evidence):
        """A terminal attempt: first its native times and worker phases, then its outcome. ``evidence(record)`` reads both once."""
        facts = dict(node=name, key=record.node_key, attempt=record.attempt)
        outcome = ("completed" if job.state == JobState.SUCCEEDED else
                   "host_lab_yield" if job.failure == FailureClass.HOST_YIELD else "failed")
        if _identity(facts | dict(event=outcome)) in self.seen:
            return
        try:
            evidence = evidence(record)
        except (OSError, ValueError, RuntimeError) as exc:  # The verdict is already settled. Say what is missing.
            evidence = {}
            self.emit("telemetry_invalid", detail=str(exc), **facts)
        times = evidence.get("native", {})
        host = evidence.get("host") or next(iter(hosts), None)
        for event, native in (("flux_queued", "submit"), ("worker_started", "start")):
            if native in times:
                self.emit(event, at=times[native], host=host, **facts)
        for doc in evidence.get("worker", ()):
            given = {k: v for k, v in doc.items() if k not in ("self", "event", "utc", "at", "once", "host", "worker_mono_s", "where", *facts)}
            if doc["event"] in WORKER_EVENTS:
                self.emit(doc["event"], at=doc["utc"], host=host, worker_mono_s=given.pop("mono_s", None), **given, **facts)
        if evidence.get("bad_lines"):
            self.emit("telemetry_invalid", file=WORKER_FILE, lines=evidence["bad_lines"], **facts)
        self.emit(outcome, at=times.get("finish"), host=host, hosts=list(hosts), state=job.state, failure=job.failure,
                  detail=job.detail or None, memory_peak_bytes=evidence.get("memory_peak_bytes"),
                  retry_after_s=HOST_YIELD_PAUSE_S if outcome == "host_lab_yield" else None, **facts)

    @contextmanager
    def verifying(self, name, record):
        facts = dict(node=name, key=record.node_key, attempt=record.attempt, where="controller", span_id=uuid4().hex)
        self.emit("verify_start", **facts)
        try:
            yield
        finally:
            self.emit("verify_end", **facts)

    def reconciled(self, lock_wait_s, tick_s, accepted=()):
        """End one tick. Write its events, and the summary of each stage that it finished."""
        if self.pending or lock_wait_s > 1:
            self.emit("reconcile", reconcile_lock_wait_s=lock_wait_s, tick_s=tick_s)
        self.flush()
        done = {stage for stage, names in self.roster.items() if names <= accepted.keys()} if accepted else set()
        if fresh := done - self.finished:
            self.finished |= fresh
            self.summarize(f"stage {', '.join(sorted(fresh))} ended")

    def flush(self):
        if self.pending:
            self.directory.mkdir(parents=True, exist_ok=True)
            _append(self.directory / EVENTS_FILE, [_line(e) for e in self.pending])
            self.events += self.pending
            self.pending = []

    def summarize(self, why="campaign ended"):
        """Write the summary file and log it in a few lines. A fault of the summary is a finding, and never the end of a campaign."""
        from .cost_stage_checkpoint import atomic_write_bytes

        self.flush()
        if not self.events:
            self.emit("reconcile", reconcile_lock_wait_s=0.0, tick_s=0.0)
            self.flush()
        try:
            doc = efficiency(self.events, self.parents, host_yield_threshold=self.host_yield_threshold) | dict(reason=why)
            raw = json.dumps(doc, indent=1, sort_keys=True, allow_nan=False).encode()
        except Exception as exc:  # noqa: BLE001 -- the events are on disk, and ``main`` can read them again
            doc = dict(schema=SUMMARY_SCHEMA, reason=why, error=f"{type(exc).__name__}: {exc}")
            raw = json.dumps(doc, indent=1).encode()
        atomic_write_bytes(self.directory / SUMMARY_FILE, raw + b"\n")
        if "error" in doc:
            self.log(f"[dag-efficiency] {why}: NO SUMMARY, {doc['error']}")
            return doc
        idle = ", ".join(f"{h} idle {v['gpu_idle_gap_pct']:.1f}%" for h, v in doc["hosts"].items()) or "no GPU work"
        path = doc["critical_path"]
        self.log(f"[dag-efficiency] {why}: {doc['attempts']} attempts, makespan {path['makespan_s']:.0f} s, critical path "
                 f"{path['critical_path_s']:.0f} s, work {path['aggregate_work_s']:.0f} s; {idle}; {len(doc['alerts'])} alerts")
        for alert in doc["alerts"][:5]:
            self.log(f"[dag-efficiency] #{alert['rank']} {alert['message']}")
        return doc


def _stage(name):
    return name.partition("[")[0]


def _run_meta(events):
    return next((e for e in reversed(events) if e["event"] == "run_meta"), {})


def _identity(event):
    """An attempt has each of these events once. A phase can repeat."""
    return event["event"], event.get("key"), event.get("attempt")


def attempt_evidence(directory, timeline):
    """The evidence that ``ended`` takes, from the record directory of one attempt. A damaged worker file is counted, not fatal."""
    try:
        worker, bad = read_events(Path(directory) / WORKER_FILE, 64 << 20)
    except (OSError, ValueError):
        worker, bad = [], 1
    return timeline | dict(worker=worker, bad_lines=bad)


# ---- the summary -------------------------------------------------------------------------------------------------------


def _union(spans):
    """Merged, sorted ``(start, end)`` spans."""
    out = []
    for a, b in sorted((a, b) for a, b in spans if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _length(spans):
    return sum(b - a for a, b in _union(spans))


def _overlap(left, right):
    return _length(left) + _length(right) - _length([*left, *right])


def _clip(spans, a, b):
    return [(max(a, x), min(b, y)) for x, y in spans if min(b, y) > max(a, x)]


class _Attempt:
    def __init__(self, key, number):
        self.key, self.number, self.node, self.hosts, self.gpus, self.outcome, self.pause = key, number, None, [], 0, None, 0
        self.at, self.spans, self.open, self.io, self.hardware = {}, defaultdict(list), {}, [], {}

    @property
    def start(self):
        return self.at.get("worker_started")

    @property
    def end(self):
        return self.at.get(self.outcome) if self.outcome else None

    @property
    def wall(self):
        return max(0.0, self.end - self.start) if self.start is not None and self.end is not None else 0.0


def _attempts(events):
    out, ready = {}, {}
    for e in events:
        name, key = e["event"], (e.get("key"), e.get("attempt"))
        if name == "node_ready":
            ready[key[0]] = e
        if key[0] is None or key[1] is None or name in ("telemetry_invalid", "node_ready"):
            continue
        a = out.setdefault(key, _Attempt(*key))
        a.node = e.get("node", a.node)
        phase, _, edge = name.rpartition("_")
        where = e.get("where", "worker")
        span = phase, where, e.get("span_id")
        if phase in PHASES and edge == "start":
            a.open[span] = e["utc"]
        elif phase in PHASES and edge == "end":
            begun = a.open.pop(span, e["utc"])
            a.spans[phase if where == "worker" else "accept"].append((begun, e["utc"]))
            if phase.startswith("io_") and e.get("bytes"):
                a.io.append((phase, e.get("tier", "shared_fs"), e["bytes"], e.get("seconds") or e["utc"] - begun))
        elif name == "hardware":
            a.hardware = e
        else:
            a.at.setdefault(name, e["utc"])
        if name == "dispatched":
            a.hosts, a.gpus = e.get("hosts", []), e.get("gpus", 0)
        if name in ("completed", "failed", "host_lab_yield"):
            a.outcome, a.hosts = name, [e["host"]] if e.get("host") and len(e.get("hosts", ())) < 2 else e.get("hosts", a.hosts)
            a.pause = e.get("retry_after_s", 0)
    for a in out.values():
        if a.end is not None:
            for (phase, where, _), begun in a.open.items():  # A killed worker never ended its phase.
                a.spans[phase if where == "worker" else "accept"].append((begun, max(begun, a.end)))
    return list(out.values()), ready


def _since(ready, a):
    """When the inputs of an attempt were complete. A retry is ready at once, and its history explains the gap."""
    e = ready.get(a.key, {})
    return e.get("deps_done_utc", e.get("utc", a.at.get("dispatched", 0.0)))


def _host_gaps(attempts, ready, yields):
    """The idle time of the GPU of each host between two jobs, with its cause.

    Work that is ready and may run on the host, but is not dispatched, waits for the controller. Without such work, the host waits
    for a dependency. After the dispatch it waits for the queue. Work of the lab comes before all of these.
    """
    hosts = {}
    work = [a for a in attempts if a.gpus and a.wall and a.outcome != "host_lab_yield"]
    for host in sorted({h for a in work for h in a.hosts}):
        mine = sorted((a for a in work if host in a.hosts), key=lambda a: a.start)
        lab = [span for h, span in yields if h == host]
        waiting = [(_since(ready, a), a.at.get("dispatched", a.start)) for a in attempts
                   if a.gpus and host in (ready.get(a.key, {}).get("eligible") or a.hosts)]
        gaps, busy_to = [], mine[0].end
        for a in mine[1:]:
            if a.start > busy_to:
                sent = min(a.start, max(busy_to, a.at.get("dispatched", a.start)))
                held = _union(_clip(lab, busy_to, a.start))
                free = _union([*held, *_clip(waiting, busy_to, sent)])
                cause = dict(host_lab_yield=_length(held), dispatch_lock_wait=_length(free) - _length(held),
                             queue_wait=a.start - sent - _length(_clip(held, sent, a.start)))
                cause["dependency_barrier_wait"] = max(0.0, a.start - busy_to - sum(cause.values()))
                gaps.append(dict(seconds=a.start - busy_to, start_utc=busy_to, next_node=a.node, causes=cause))
            busy_to = max(busy_to, a.end)
        span, idle = busy_to - mine[0].start, sum(g["seconds"] for g in gaps)
        hosts[host] = dict(jobs=len(mine), span_s=span, busy_s=span - idle, idle_total_s=idle, gaps=len(gaps),
                           idle_max_s=max((g["seconds"] for g in gaps), default=0.0), gpu_idle_gap_pct=100 * idle / span if span else 0.0,
                           idle_by_cause={c: sum(g["causes"][c] for g in gaps) for c in CAUSES},
                           longest_gap=max(gaps, key=lambda g: g["seconds"], default=None))
    return hosts


def _phases(attempts):
    """Seconds of each phase, summed over the attempts of one stage. The parts of one attempt never overlap."""
    total = dict.fromkeys(("queue", "setup", "io_wait", "compute", "verify", "other", "straggler_tail"), 0.0)
    last = defaultdict(float)
    for a in attempts:
        total["queue"] += max(0.0, (a.start or 0) - a.at.get("dispatched", a.start or 0))
        total["verify"] += _length(a.spans["accept"])
        if not a.wall:
            continue
        spans = {p: _clip(a.spans[p], a.start, a.end) for p in PHASES}
        first = min((s for p in PHASES for s, _ in spans[p]), default=a.end if a.outcome == "host_lab_yield" else a.start)
        io = [*spans["io_read"], *spans["io_write"]]
        compute = _length(spans["compute"])
        # Read-ahead that overlaps the compute costs nothing. The worker knows best how long the GPU waited.
        waited = min(compute, a.hardware.get("io_wait_s", 0.0))
        parts = dict(setup=first - a.start, compute=compute - waited, io_wait=waited + _length(io) - _overlap(io, spans["compute"]))
        parts["verify"] = _length(spans["verify"]) - _overlap(spans["verify"], [*io, *spans["compute"]])
        parts["other"] = max(0.0, a.wall - sum(parts.values()))
        for k, v in parts.items():
            total[k] += v
        for h in a.hosts:
            last[h] = max(last[h], a.end)
    end = max(last.values(), default=0.0)
    total["straggler_tail"] = sum(end - t for t in last.values())
    whole = sum(total.values())
    return dict(seconds=total, pct={k: 100 * v / whole if whole else 0.0 for k, v in total.items()})


def _stage_summary(attempts):
    done = [a for a in attempts if a.wall]
    busy, durations = defaultdict(float), [a.wall for a in done if a.outcome == "completed"]
    for a in done:
        for h in a.hosts:
            busy[h] += a.wall
    ratio = max(busy.values()) / (sum(busy.values()) / len(busy)) if len(busy) > 1 and len(done) > len(busy) else 1.0
    return dict(attempts=len(attempts), completed=len(durations), median_s=median(durations) if durations else None,
                busy_by_host=dict(sorted(busy.items())), load_balance_ratio=ratio, phases=_phases(attempts))


def _critical_path(attempts, parents):
    """The longest chain of node work, against all work and the real makespan. A node counts all its attempts."""
    work, begin, end = defaultdict(float), [], []
    for a in attempts:
        if a.wall:
            work[a.node] += a.wall
            begin.append(a.at.get("dispatched", a.start)), end.append(a.end)
    best, via = {}, {}
    order = TopologicalSorter({n: parents.get(n, ()) for n in (*parents, *work)}).static_order()
    for name in filter(work.__contains__, order):
        chain = _live_parents(name, parents, work)
        via[name] = max(chain, key=best.__getitem__, default=None)
        best[name] = work[name] + best.get(via[name], 0.0)
    path, node = [], max(best, key=best.__getitem__, default=None)
    while node is not None:
        path.append(node)
        node = via[node]
    span = max(end, default=0.0) - min(begin, default=0.0)
    return dict(critical_path_s=max(best.values(), default=0.0), aggregate_work_s=sum(work.values()), makespan_s=span,
                mean_parallelism=sum(work.values()) / span if span else 0.0, nodes=path[::-1])


def _live_parents(name, parents, work):
    """The nearest ancestors with work. A reused node ran in an earlier campaign and has none."""
    found, todo, seen = set(), list(parents.get(name, ())), set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        if p in work:
            found.add(p)
        else:
            todo += parents.get(p, ())
    return sorted(found)


def _energy(attempts):
    hosts, tiers = {}, defaultdict(lambda: [0, 0.0])
    for a in attempts:
        for phase, tier, size, seconds in a.io:
            key = f"{tier}/{'read' if phase == 'io_read' else 'write'}"
            tiers[key][0] += size
            tiers[key][1] += seconds
        h = a.hardware
        if not h:
            continue
        row = hosts.setdefault(a.hosts[0] if a.hosts else "?", dict(seconds=0.0, joules=0.0, peak_power_w=0.0, power_envelope_w=None))
        if _number(h.get("joules")):
            row["seconds"] += h["seconds"]
            row["joules"] += h["joules"]
            row["peak_power_w"] = max(row["peak_power_w"], h.get("peak_power_w", 0.0))
            row["power_envelope_w"] = h.get("power_envelope_w") or row["power_envelope_w"]
            for k in WORK:
                if _number(h.get(k)):
                    row[k] = row.get(k, 0) + h[k]
        for k in ("peak_vram_bytes", "vram_budget_bytes", "peak_rss_bytes", "host_budget_bytes", "cgroup_peak_bytes", "cgroup_file_bytes"):
            value = h.get("rss_bytes" if k == "peak_rss_bytes" else k)
            if _number(value):
                row[k] = max(row.get(k, 0), value)
    for row in hosts.values():
        for k in ("peak_rss_bytes", "cgroup_peak_bytes", "cgroup_file_bytes"):
            row.setdefault(k, None)
        row["mean_power_w"] = row["joules"] / row["seconds"] if row["seconds"] else None
        if row["mean_power_w"] and row["power_envelope_w"]:
            row["power_envelope_fraction"] = row["mean_power_w"] / row["power_envelope_w"]
        row |= {f"{k}_per_joule": row[k] / row["joules"] for k in WORK if k in row and row["joules"]}
    return dict(sorted(hosts.items())), {k: dict(bytes=b, seconds=s, gb_per_s=b / s / 1e9 if s else None) for k, (b, s) in sorted(tiers.items())}


def _alerts(hosts, stages, energy, attempts, ticks, thresholds, yields):
    """The findings above their limits, with the most lost seconds first. Each one names its stage, host, node and metric."""
    found = []

    def alert(metric, value, lost, message, stage=None, host=None, node=None):
        found.append(dict(metric=metric, value=value, threshold=thresholds[metric], lost_s=lost, stage=stage, host=host, node=node, message=message))

    yielded = defaultdict(list)
    for host, span in yields:
        yielded[host].append(span)
    for host, spans in yielded.items():
        if len(spans) >= thresholds["host_yield_count"]:
            alert("host_yield_count", len(spans), _length(spans), f"{host} reported HOST_YIELD {len(spans)} times", host=host)
    for host, h in hosts.items():
        if h["gpu_idle_gap_pct"] > THRESHOLDS["gpu_idle_gap_pct"]:
            cause, gap = max(h["idle_by_cause"], key=h["idle_by_cause"].get), h["longest_gap"]
            alert("gpu_idle_gap_pct", h["gpu_idle_gap_pct"], h["idle_total_s"],
                  f"{host}: the GPU was idle {h['gpu_idle_gap_pct']:.1f}% ({h['idle_total_s']:.0f} s), mostly {cause}; the longest gap "
                  f"was {gap['seconds']:.0f} s before {gap['next_node']}", _stage(gap["next_node"]), host, gap["next_node"])
    for stage, s in stages.items():
        mine = [a for a in attempts if _stage(a.node) == stage and a.wall]
        pct = s["phases"]["pct"]["io_wait"]
        if pct > THRESHOLDS["io_wait_pct"]:
            worst = max(mine, key=lambda a: _phases([a])["seconds"]["io_wait"])
            alert("io_wait_pct", pct, s["phases"]["seconds"]["io_wait"], f"{stage}: {pct:.1f}% of the time is I/O wait; the worst node is "
                  f"{worst.node} on {worst.hosts[0]}", stage, worst.hosts[0], worst.node)
        if s["load_balance_ratio"] > THRESHOLDS["straggler_imbalance_ratio"]:
            busy = s["busy_by_host"]
            host = max(busy, key=busy.get)
            worst = max((a for a in mine if host in a.hosts), key=lambda a: a.wall)
            alert("straggler_imbalance_ratio", s["load_balance_ratio"], busy[host] - sum(busy.values()) / len(busy),
                  f"{stage}: {host} was busy {s['load_balance_ratio']:.2f} times the mean host; its longest node is {worst.node} "
                  f"({worst.wall:.0f} s)", stage, host, worst.node)
    for host, row in energy.items():
        fraction = row.get("power_envelope_fraction")
        if fraction is not None and fraction < THRESHOLDS["power_envelope_fraction"]:
            low = min((a for a in attempts if host in a.hosts and _number(a.hardware.get("power_envelope_fraction"))),
                      key=lambda a: a.hardware["power_envelope_fraction"])
            alert("power_envelope_fraction", fraction, row["seconds"] * (1 - fraction),
                  f"{host}: mean GPU power is {row['mean_power_w']:.0f} W of {row['power_envelope_w']:.0f} W ({100 * fraction:.0f}%); the lowest "
                  f"node is {low.node}", _stage(low.node), host, low.node)
    waits = [t["reconcile_lock_wait_s"] for t in ticks]
    if max(waits, default=0) > THRESHOLDS["reconcile_lock_wait_s"]:
        alert("reconcile_lock_wait_s", max(waits), sum(waits), f"controller: one tick waited {max(waits):.1f} s for the ledger lock "
              f"({sum(waits):.0f} s in total)", host=ticks[0].get("clock"))
    found.sort(key=lambda a: (-a["lost_s"], a["metric"], str(a["host"])))
    return [dict(a, rank=i) for i, a in enumerate(found, 1)]


def efficiency(events, parents=None, *, host_yield_threshold=None):
    """The efficiency summary of a list of events. It reads nothing else, so an old event file gives the same answer again."""
    meta = _run_meta(events)
    if parents is None:
        parents = meta.get("parents", {})
    if host_yield_threshold is None:
        host_yield_threshold = meta.get("host_yield_threshold", HOST_YIELD_THRESHOLD)
    if type(host_yield_threshold) is not int or host_yield_threshold < 1:
        raise ValueError("host_yield_threshold must be a positive integer")
    thresholds = THRESHOLDS | dict(host_yield_count=host_yield_threshold)
    attempts, ready = _attempts(events)
    ticks = [e for e in events if e["event"] == "reconcile"]
    yields = [(h, (a.at.get("dispatched", a.end), a.end + a.pause)) for a in attempts if a.outcome == "host_lab_yield" for h in set(a.hosts)]
    stages = {stage: _stage_summary([a for a in attempts if _stage(a.node) == stage]) for stage in dict.fromkeys(_stage(a.node) for a in attempts)}
    hosts = _host_gaps(attempts, ready, yields)
    energy, tiers = _energy(attempts)
    slow = [dict(node=a.node, host=(a.hosts or [None])[0], seconds=a.wall, stage_median_s=m, ratio=a.wall / m, excess_s=a.wall - m)
            for a in attempts if a.outcome == "completed" and (m := stages[_stage(a.node)]["median_s"]) and a.wall > m]
    busy = [h["busy_s"] for h in hosts.values()]
    return dict(schema=SUMMARY_SCHEMA, run_meta_present=bool(meta), thresholds=thresholds, attempts=len(attempts), events=len(events),
                failed=sum(a.outcome == "failed" for a in attempts), host_lab_yields=len({(a.key, a.number) for a in attempts if a.outcome == "host_lab_yield"}),
                hosts=hosts, load_balance_ratio=max(busy) / (sum(busy) / len(busy)) if busy and sum(busy) else 1.0, stages=stages,
                critical_path=_critical_path(attempts, parents or {}), stragglers=sorted(slow, key=lambda s: -s["excess_s"])[:5],
                hardware=energy, storage_tiers=tiers,
                reconcile=dict(ticks=len(ticks), lock_wait_total_s=sum(t["reconcile_lock_wait_s"] for t in ticks),
                               lock_wait_max_s=max((t["reconcile_lock_wait_s"] for t in ticks), default=0.0),
                               tick_max_s=max((t["tick_s"] for t in ticks), default=0.0)),
                alerts=_alerts(hosts, stages, energy, attempts, ticks, thresholds, yields))


def main(argv):
    """Print the summary of an event file again: ``python -m prismaquant.dag_telemetry CAMPAIGN_DIRECTORY``."""
    path, = argv
    print(json.dumps(efficiency(read_events(Path(path) / EVENTS_FILE)[0]), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
