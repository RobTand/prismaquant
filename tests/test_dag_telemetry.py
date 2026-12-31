"""The efficiency telemetry of the fleet DAG: events, idle gaps and their cause, phases, stragglers, energy, alerts and its place in each run.

One CPU and under 64 MiB. Every time is a number that the test chose, so no test reads a clock."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from prismaquant import dag_reconciler as dag, dag_telemetry as tel, dag_worker_telemetry as wtel
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import HostCapacity, FailureClass, JobState, JobStatus, ResourceReq, SubmissionRecord
from tests.dag_fixtures.dag_reconciler import DONE, FakeJobBackend

KEY = "{:064x}".format


class Events:
    """Write the events of finished attempts as the controller does."""

    def __init__(self):
        self.list, self.count = [], 0

    def add(self, event, at, **facts):
        self.list.append(dict(facts, event=event, utc=float(at)))

    def job(self, node, host, *, ready, sent, start, end, phases=(), gpus=1, eligible=None, outcome="completed", hardware=None, attempt=1, key=None, **facts):
        """``phases`` = ``[(phase, start, end, facts)]``."""
        if key is None:
            self.count += 1
            key = KEY(self.count)
        at = dict(node=node, key=key, attempt=attempt)
        self.add("node_ready", ready, gpus=gpus, eligible=eligible or [host], deps_done_utc=ready, **at)
        self.add("dispatched", sent, hosts=[host], gpus=gpus, **at)
        self.add("flux_queued", sent, host=host, **at), self.add("worker_started", start, host=host, **at)
        for phase, a, b, more in phases:
            self.add(phase + "_start", a, **at), self.add(phase + "_end", b, **at, seconds=b - a, **more)
        if hardware:
            self.add("hardware", end, **at, **hardware)
        self.add(outcome, end, host=host, hosts=[host], **at, **facts)
        return key


def whole(a, b):
    return [("compute", a, b, {})]


def alerts(summary, metric=None):
    return [a for a in summary["alerts"] if metric in (None, a["metric"])]


def test_each_second_of_an_idle_gap_has_one_cause():
    """One GPU host with four gaps. Another host shows that a gap belongs to its own host."""
    e = Events()
    e.job("wire[a]", "sparky", ready=0, sent=0, start=0, end=100, phases=whole(0, 100))
    # 100..130: the parent ends at 120. The controller sends the job at 125, and Flux starts it at 130.
    e.job("wire[b]", "sparky", ready=120, sent=125, start=130, end=200, phases=whole(130, 200))
    # 200..240: ready since 50 and sent at 240, so all of it is the controller.
    e.job("wire[c]", "sparky", ready=50, sent=240, start=240, end=300, phases=whole(240, 300))
    e.job("wire[x]", "trixie", ready=0, sent=0, start=0, end=300, phases=whole(0, 300))
    got = tel.efficiency(e.list)["hosts"]
    assert got["sparky"]["idle_total_s"] == 70 and got["sparky"]["idle_max_s"] == 40 and got["sparky"]["gaps"] == 2
    # Job c was ready from 50 on, so in both gaps the controller held work that this host could run.
    assert got["sparky"]["idle_by_cause"] == dict(queue_wait=5, dispatch_lock_wait=25 + 40, dependency_barrier_wait=0, host_lab_yield=0)
    assert got["sparky"]["gpu_idle_gap_pct"] == pytest.approx(100 * 70 / 300) and got["sparky"]["busy_s"] == 230
    assert got["trixie"]["idle_total_s"] == 0 and got["sparky"]["longest_gap"]["next_node"] == "wire[c]"


def test_a_gap_before_the_last_parent_is_a_dependency_and_work_of_another_host_is_no_excuse():
    e = Events()
    e.job("stage1[a]", "sparky", ready=0, sent=0, start=0, end=10, phases=whole(0, 10))
    e.job("stage1[b]", "sparky", ready=60, sent=62, start=65, end=100, phases=whole(65, 100))
    e.job("stage1[c]", "celestia", ready=0, sent=50, start=50, end=90, eligible=["celestia"], phases=whole(50, 90))  # Waits, but not for sparky.
    e.job("price", "dl380g10", ready=0, sent=90, start=90, end=95, gpus=0, eligible=["dl380g10", "sparky"])  # A CPU job fills no GPU.
    gap = tel.efficiency(e.list)["hosts"]["sparky"]
    assert gap["idle_by_cause"] == dict(queue_wait=3, dispatch_lock_wait=2, dependency_barrier_wait=50, host_lab_yield=0)
    assert "dl380g10" not in tel.efficiency(e.list)["hosts"]


def test_a_lab_yield_explains_its_gap_and_is_no_work():
    e = Events()
    e.job("dsv41_encode[a]", "trixie", ready=0, sent=0, start=0, end=100, phases=whole(0, 100))
    key = e.job("dsv41_encode[b]", "trixie", ready=0, sent=100, start=101, end=103, outcome="host_lab_yield", retry_after_s=120)
    e.job("dsv41_encode[b]", "trixie", ready=0, sent=230, start=231, end=331, attempt=2, key=key, phases=whole(231, 331))
    got = tel.efficiency(e.list)
    assert got["hosts"]["trixie"]["jobs"] == 2 and got["host_lab_yields"] == 1 and got["failed"] == 0
    # 100..223 is the yield and its pause. The controller then took 7 s, and the queue 1 s.
    assert got["hosts"]["trixie"]["idle_by_cause"] == dict(queue_wait=1, dispatch_lock_wait=7, dependency_barrier_wait=0, host_lab_yield=123)
    assert "mostly host_lab_yield" in alerts(got, "gpu_idle_gap_pct")[0]["message"]


def test_overlapping_shares_leave_no_false_gap():
    e = Events()
    for i, (a, b) in enumerate(((0, 50), (10, 90), (60, 80), (95, 100))):
        e.job(f"measure[{i}]", "sparky", ready=0, sent=a, start=a, end=b, phases=whole(a, b))
    assert (h := tel.efficiency(e.list)["hosts"]["sparky"])["gaps"] == 1 and h["idle_total_s"] == 5


def test_the_phases_of_a_stage_add_up_and_read_ahead_is_no_wait():
    e = Events()
    e.job("wire[a]", "sparky", ready=0, sent=0, start=10, end=110, phases=[
        ("io_read", 20, 40, dict(bytes=20 << 30, tier="nvme")), ("compute", 40, 90, {}), ("io_read", 50, 70, dict(bytes=4 << 30, tier="shared_fs")),
        ("io_write", 90, 95, dict(bytes=5_000_000_000, tier="shared_fs")), ("verify", 95, 105, {})], hardware=dict(io_wait_s=5))
    e.job("wire[b]", "celestia", ready=0, sent=0, start=0, end=60, phases=whole(0, 60))
    got = tel.efficiency(e.list)
    phases = got["stages"]["wire"]["phases"]
    # The worker says that the GPU waited 5 s inside the compute phase. The second read overlaps the compute, so it costs nothing.
    assert phases["seconds"] == dict(queue=10, setup=10, io_wait=20 + 5 + 5, compute=45 + 60, verify=10, other=5, straggler_tail=50)
    assert sum(phases["pct"].values()) == pytest.approx(100) and phases["pct"]["queue"] == pytest.approx(100 * 10 / 220)
    assert got["storage_tiers"]["nvme/read"]["gb_per_s"] == pytest.approx((20 << 30) / 20 / 1e9) and got["storage_tiers"]["shared_fs/write"]["gb_per_s"] == 1.0
    assert got["storage_tiers"]["shared_fs/read"]["bytes"] == 4 << 30


def test_stragglers_critical_path_and_balance():
    # The map has no useful order, as that of a graph.
    e, parents = Events(), {"join": ("encode[fast]", "reused"), "encode[slow]": ("plan",), "reused": ("encode[slow]",), "plan": (), "encode[fast]": ("plan",)}
    e.job("plan", "dl380g10", ready=0, sent=0, start=0, end=10, gpus=0)
    for i in range(7):
        e.job(f"encode[{i}]", "sparky", ready=10, sent=10 + 10 * i, start=10 + 10 * i, end=20 + 10 * i, phases=whole(10 + 10 * i, 20 + 10 * i))
    e.job("encode[fast]", "sparky", ready=10, sent=80, start=80, end=90, phases=whole(80, 90))
    e.job("encode[slow]", "celestia", ready=10, sent=10, start=10, end=210, phases=whole(10, 210))
    e.job("join", "dl380g10", ready=210, sent=210, start=210, end=215, gpus=0)
    got = tel.efficiency(e.list, parents)
    path = got["critical_path"]
    assert path["nodes"] == ["plan", "encode[slow]", "join"] and path["critical_path_s"] == 215 == path["makespan_s"]  # Through the node that did not run.
    assert path["aggregate_work_s"] == 10 + 70 + 10 + 200 + 5
    top = got["stragglers"]
    assert top[0]["node"] == "encode[slow]" and (top[0]["host"], top[0]["ratio"], top[0]["excess_s"]) == ("celestia", 20, 190) and len(top) <= 5
    assert got["stages"]["encode"]["load_balance_ratio"] == pytest.approx(200 / 140)
    alert, = alerts(got, "straggler_imbalance_ratio")
    assert (alert["stage"], alert["host"], alert["node"]) == ("encode", "celestia", "encode[slow]")


def test_power_is_read_against_the_envelope_and_ranked_by_work_per_joule():
    e = Events()
    gb10 = dict(seconds=100.0, joules=4700.0, mean_power_w=47.0, peak_power_w=60.0, power_envelope_w=140.0, power_envelope_fraction=47 / 140, cells=94, peak_vram_bytes=30 << 30, vram_budget_bytes=36 << 30, peak_rss_bytes=5 << 30, host_budget_bytes=36 << 30)
    card = dict(seconds=100.0, joules=32900.0, mean_power_w=329.0, peak_power_w=371.0, power_envelope_w=370.0, power_envelope_fraction=329 / 370, cells=94)
    e.job("encode[a]", "sparky", ready=0, sent=0, start=0, end=100, phases=whole(0, 100), hardware=gb10)
    e.job("encode[b]", "trixie", ready=0, sent=0, start=0, end=100, phases=whole(0, 100), hardware=card)
    got = tel.efficiency(e.list)
    hw = got["hardware"]
    assert hw["sparky"]["cells_per_joule"] == pytest.approx(0.02) and hw["trixie"]["cells_per_joule"] == pytest.approx(94 / 32900)
    assert (hw["sparky"]["peak_vram_bytes"], hw["sparky"]["vram_budget_bytes"], hw["trixie"]["peak_power_w"]) == (30 << 30, 36 << 30, 371.0)
    low, = alerts(got, "power_envelope_fraction")  # The case of 28 August: 47 W of 140 W, with a full utilization counter.
    assert (low["host"], low["node"], low["stage"]) == ("sparky", "encode[a]", "encode") and low["value"] == pytest.approx(47 / 140)
    assert "utilization" not in json.dumps(got)


def test_alerts_fire_only_past_their_limits_and_name_the_place():
    e = Events()
    e.job("encode[ok]", "sparky", ready=0, sent=0, start=0, end=1000, phases=[("io_read", 0, 150, {}), ("compute", 150, 1000, {})])
    e.add("reconcile", 1000, reconcile_lock_wait_s=5.0, tick_s=0.1)
    assert tel.efficiency(e.list)["alerts"] == []  # Exactly at a limit is not past it.
    e.job("encode[slow]", "sparky", ready=0, sent=1000, start=1100, end=1200, phases=[("io_read", 1100, 1190, {}), ("compute", 1190, 1200, {})])
    e.add("reconcile", 1200, reconcile_lock_wait_s=7.5, tick_s=0.1)
    got = tel.efficiency(e.list)["alerts"]
    assert [a["rank"] for a in got] == [1, 2, 3] and [a["lost_s"] for a in got] == sorted((a["lost_s"] for a in got), reverse=True)
    by = {a["metric"]: a for a in got}
    assert by.keys() == {"io_wait_pct", "gpu_idle_gap_pct", "reconcile_lock_wait_s"}
    assert (by["io_wait_pct"]["node"], by["io_wait_pct"]["host"], by["reconcile_lock_wait_s"]["value"]) == ("encode[ok]", "sparky", 7.5)  # 150 s of wait against 90 s.
    assert by["gpu_idle_gap_pct"]["node"] == "encode[slow]" and "queue_wait" in by["gpu_idle_gap_pct"]["message"]


# ---- the worker ----------------------------------------------------------------------------------------------------------


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class Sampler:
    error, envelope_w = None, 140.0

    def __init__(self, *samples):
        self.samples = list(samples)

    def start(self):
        pass

    stop = start


def test_a_worker_times_its_phases_and_its_energy(tmp_path):
    clock = Clock()
    worker = wtel.WorkerTelemetry(tmp_path, clock=clock, mono=lambda: clock.now - 900)
    with worker.hardware(sampler=Sampler(60.0, 80.0), host_budget_bytes=7):
        with worker.span("io_read", tier="rdma", bytes=10):
            clock.now += 4
        with worker.span("compute"):
            clock.now += 6
        worker.work(cells=35, peak_vram_bytes=3)
    events, bad = tel.read_events(tmp_path / tel.WORKER_FILE)
    assert bad == 0 and [e["event"] for e in events] == ["io_read_start", "io_read_end", "compute_start", "compute_end", "hardware"]
    assert (events[1]["seconds"], events[1]["tier"], events[1]["bytes"], events[1]["mono_s"]) == (4, "rdma", 10, 104)
    hw = events[-1]
    assert (hw["mean_power_w"], hw["peak_power_w"], hw["joules"], hw["power_envelope_fraction"], hw["cells_per_joule"], hw["seconds"]) == (70, 80, 700, 0.5, 0.05, 10)
    assert (hw["peak_vram_bytes"], hw["host_budget_bytes"]) == (3, 7)
    for bad_call in (lambda: worker.event("gpu_utilization"), lambda: worker.span("io_read", tier="tape").__enter__()):
        with pytest.raises(ValueError, match="unknown"):
            bad_call()


def test_a_failed_payload_and_a_failed_sensor_are_recorded(tmp_path):
    clock, broken = Clock(), Sampler()
    broken.error = "no sensor"
    worker = wtel.WorkerTelemetry(tmp_path, clock=clock, mono=clock)
    with pytest.raises(RuntimeError, match="lost"), worker.hardware(sampler=broken), worker.span("compute"):
        clock.now += 5
        raise RuntimeError("lost")
    compute, hw = tel.read_events(tmp_path / tel.WORKER_FILE)[0][1:]
    assert compute["seconds"] == 5 and hw["power_error"] == "no sensor" and "mean_power_w" not in hw  # Never a zero.


def test_the_envelope_is_the_limit_that_the_board_states(tmp_path):
    reply = lambda text: lambda *_a, **_k: SimpleNamespace(stdout=text)
    assert wtel.power_sampler(tmp_path, reply("[N/A]\n")).envelope_w == 140.0  # A GB10 has no such register.
    assert wtel.power_sampler(tmp_path, reply("370.00\n")).envelope_w == 370.0
    assert wtel.power_sampler(tmp_path, reply("")).envelope_w is None
    sensor = tmp_path / "card1/device/hwmon/hwmon3"
    sensor.mkdir(parents=True)
    (sensor / "power1_average").write_text("286000000\n"), (sensor / "power1_cap").write_text("304000000\n")
    amd = wtel.power_sampler(tmp_path, None)
    amd._tick()
    assert (amd.envelope_w, amd.samples) == (304.0, [286.0])
    (sensor / "power1_average").unlink()
    assert amd._tick() is False and "power1_average" in amd.error


# ---- the controller ------------------------------------------------------------------------------------------------------


class Evident(FakeJobBackend):
    """A backend with one GPU host and native times. ``attempt_evidence`` counts its reads."""

    def __init__(self):
        super().__init__()
        self.capacities = {"sparky": HostCapacity("sparky", "aarch64-cuda", "aarch64", 1, 10, 100)}
        self.reads, self.fault = [], None

    def attempt_evidence(self, record):
        self.reads.append(record.submission_id)
        if self.fault:
            raise self.fault
        worker = [dict(event="compute_start", utc=12.0, mono_s=1.0, clock="sparky"), dict(event="compute_end", utc=18.0, mono_s=7.0, clock="sparky", seconds=6.0), dict(event="forged", utc=1.0)]
        return dict(native=dict(submit=10.0, start=11.0, finish=20.0, clean=21.0), host="sparky", memory_peak_bytes=99, worker=worker, bad_lines=0)


@pytest.fixture
def campaign(tmp_path):
    backend = Evident()
    req = ResourceReq(gpus=1, placement="gpu")
    graph = CampaignGraph({"wire[a]": Node(("t",), resource_req=req), "wire[b]": Node(("t",), resource_req=req), "stage1": Node(("t",), after=("wire[a]", "wire[b]"), resource_req=req)})
    with closing(dag.ControllerLedger(tmp_path / "db")) as ledger:
        yield SimpleNamespace(backend=backend, graph=graph, out=tmp_path / "out", start=lambda: dag.Reconciler(graph, backend, ledger, tmp_path / "pins", out=tmp_path / "out"))


def log(out):
    events, bad = tel.read_events(out / tel.EVENTS_FILE)
    assert bad == 0
    return events


def test_a_plain_reconciler_records_the_whole_life_of_each_attempt(campaign, capsys):
    run = campaign.start()
    run.reconcile()
    assert not (campaign.out / tel.SUMMARY_FILE).exists()
    campaign.backend.jobs["job-0"] = DONE
    run.reconcile()
    first = [e for e in log(campaign.out) if e.get("node") == "wire[a]"]
    assert [e["event"] for e in first] == ["node_ready", "dispatched", "verify_start", "verify_end", "flux_queued", "worker_started", "compute_start", "compute_end", "completed"]
    assert all(e["schema"] == tel.SCHEMA and isinstance(e["utc"], float) and isinstance(e["mono_s"], float) and e["attempt"] == 1 for e in first)
    native = {e["event"]: e for e in first if e["mono_basis"] == "utc"}
    assert (native["flux_queued"]["utc"], native["worker_started"]["utc"], native["completed"]["utc"], native["compute_end"]["worker_mono_s"], native["completed"]["memory_peak_bytes"]) == (10, 11, 20, 7, 99)
    tick = [e for e in log(campaign.out) if e["event"] == "reconcile"]
    assert len(tick) == 2 and all(t["reconcile_lock_wait_s"] >= 0 and t["tick_s"] >= 0 for t in tick)
    # The stage ends with its last node. Its summary is on disk, and it is logged on stderr, because stdout is the JSON of the CLI.
    campaign.backend.jobs["job-1"] = DONE
    run.reconcile()
    doc = json.loads((campaign.out / tel.SUMMARY_FILE).read_bytes())
    assert doc["schema"] == tel.SUMMARY_SCHEMA and doc["reason"] == "stage wire ended" and doc["stages"].keys() == {"wire", "stage1"}
    shown = capsys.readouterr()
    assert "[dag-efficiency] stage wire ended" in shown.err and shown.out == ""


def test_a_restart_repeats_no_event_and_a_cut_line_is_counted(campaign):
    campaign.start().reconcile()
    campaign.backend.jobs["job-0"] = DONE
    campaign.start().reconcile()
    path = campaign.out / tel.EVENTS_FILE
    life = lambda events: [(e["event"], e.get("key")) for e in events if e["event"] not in ("reconcile", "telemetry_invalid", "verify_start", "verify_end")]
    before = life(log(campaign.out))
    with path.open("ab") as f:
        f.write(b'{"event": "completed", "utc": 1')  # A controller that was killed inside its write.
    campaign.start().reconcile()
    events, bad = tel.read_events(path)
    assert bad == 1 and [e["lines"] for e in events if e["event"] == "telemetry_invalid"] == [1]
    assert life(events) == before
    assert [e["node"] for e in events if e["event"] == "verify_end"] == ["wire[a]"] * 2  # A new controller verifies each output again.
    assert campaign.backend.reads == ["job-0"]  # The evidence of an attempt is read once.


def test_lost_evidence_never_changes_a_verdict(campaign):
    run = campaign.start()
    run.reconcile()
    campaign.backend.fault = OSError("stale handle")
    campaign.backend.jobs["job-0"] = DONE
    assert "wire[a]" in run.reconcile().accepted
    assert [e["detail"] for e in log(campaign.out) if e["event"] == "telemetry_invalid"] == ["stale handle"]


def test_a_fault_of_the_summary_is_written_and_ends_no_campaign(campaign, monkeypatch, capsys):
    monkeypatch.setattr(tel, "efficiency", lambda *_, **kw: 1 / 0)
    run = campaign.start()
    run.reconcile()
    for job in ("job-0", "job-1"):  # One GPU, so one job in each tick.
        campaign.backend.jobs[job] = DONE
        status = run.reconcile()
    assert status.accepted.keys() == {"wire[a]", "wire[b]"}
    doc = json.loads((campaign.out / tel.SUMMARY_FILE).read_bytes())
    assert doc["error"].startswith("ZeroDivisionError") and "NO SUMMARY" in capsys.readouterr().err


def test_a_failure_is_recorded_with_its_class(campaign):
    run = campaign.start()
    run.reconcile()
    campaign.backend.jobs["job-0"] = JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, "exit 2")
    assert run.reconcile().halted
    end, = [e for e in log(campaign.out) if e["event"] == "failed"]
    assert (end["node"], end["failure"], end["detail"]) == ("wire[a]", "CONTRACT_FAILURE", "exit 2")


def test_the_ledger_lock_wait_is_measured(campaign, monkeypatch):
    clock = Clock(0.0)
    monkeypatch.setattr(dag, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(dag.fcntl, "flock", lambda *_: setattr(clock, "now", clock.now + 6.5))  # Another controller held it.
    run = campaign.start()
    run.reconcile()
    tick, = [e for e in log(campaign.out) if e["event"] == "reconcile"]
    assert tick["reconcile_lock_wait_s"] == 6.5 and tick["tick_s"] == 0
    assert [a["metric"] for a in run.telemetry.summarize()["alerts"]] == ["reconcile_lock_wait_s"]


def test_native_times_come_from_the_retained_event_log(tmp_path):
    from prismaquant import flux_jobs

    saved = SimpleNamespace(record_dir=tmp_path)
    assert flux_jobs.job_timeline(saved) == dict(native={})
    (tmp_path / "eventlog.json").write_text("".join(json.dumps(dict(name=n, timestamp=t)) + "\n" for n, t in (("submit", 1.5), ("start", 2.5), ("start", 9.0), ("finish", 4.0))))
    (tmp_path / "scratch.json").write_text(json.dumps(dict(host="trixie", memory_peak_bytes=5)))
    assert flux_jobs.job_timeline(saved) == dict(native=dict(submit=1.5, start=2.5, finish=4.0), host="trixie", memory_peak_bytes=5)
    (tmp_path / tel.WORKER_FILE).write_text("not json\n")
    assert tel.attempt_evidence(tmp_path, dict(native={})) == dict(native={}, worker=[], bad_lines=1)


def test_an_event_file_gives_the_same_summary_again(campaign, capsys):
    run = campaign.start()
    run.reconcile()
    campaign.backend.jobs.update({"job-0": DONE, "job-1": DONE})
    run.reconcile()
    made = run.telemetry.summarize()
    assert tel.main([str(campaign.out)]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["hosts"] == made["hosts"] and again["stages"] == json.loads(json.dumps(made["stages"]))
    assert SubmissionRecord(KEY(1), "x").attempt == 1


def test_repeated_yields_rank_by_host_including_hosts_with_no_completed_job(tmp_path):
    events = Events()
    for i, host in enumerate(["trixie", "sparky", "trixie", "sparky", "trixie"]):
        events.job("encode[a]", host, ready=0, sent=10*i, start=10*i + 1, end=10*i + 4, outcome="host_lab_yield",
                   retry_after_s=120, key=KEY(1), attempt=i + 1)
    events.list.append(events.list[-1])  # A repeated event is still one attempt.
    collector = tel.DagTelemetryCollector(tmp_path)
    collector.events = events.list
    collector.summarize()
    summary = json.loads((tmp_path / tel.SUMMARY_FILE).read_bytes())
    row, = alerts(summary, "host_yield_count")
    # [0,124], [20,144] and [40,164] cover 164 seconds including the overlapping pauses.
    assert (row["rank"], row["value"], row["threshold"], row["host"], row["lost_s"]) == (1, 3, 3, "trixie", 164)
    assert "HOST_YIELD" in row["message"] and summary["host_lab_yields"] == 5
    assert not alerts(tel.efficiency(events.list, host_yield_threshold=4), "host_yield_count")
    low = tel.efficiency(events.list, host_yield_threshold=2)
    assert [(a["host"], a["value"]) for a in alerts(low, "host_yield_count")] == [("trixie", 3), ("sparky", 2)]
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="host_yield_threshold"):
            tel.efficiency([], host_yield_threshold=bad)


@pytest.mark.parametrize("nested", [False, True])
def test_overlapping_read_spans_keep_their_endpoints(tmp_path, nested):
    clock = Clock(2)
    worker = wtel.WorkerTelemetry(tmp_path, clock=clock, mono=clock)
    first, second = worker.span("io_read", bytes=10), worker.span("io_read", bytes=20)
    first.__enter__()
    clock.now = 4
    second.__enter__()
    clock.now = 6
    (second if nested else first).__exit__(None, None, None)
    clock.now = 8
    (first if nested else second).__exit__(None, None, None)
    events, bad = tel.read_events(worker.path)
    ids = [e["span_id"] for e in events]
    assert not bad and ids[0] != ids[1] and ids[2:] == (ids[1::-1] if nested else ids[:2])
    run = tel.DagTelemetryCollector(tmp_path, clock=clock, mono=clock)
    record = SubmissionRecord(KEY(1), "job")
    run.dispatched("encode", record, ("spark",), ResourceReq(gpus=1))
    run.ended("encode", record, DONE, ("spark",), lambda _: dict(native=dict(start=1, finish=10), worker=events))
    summary = run.summarize()
    assert summary["stages"]["encode"]["phases"]["seconds"]["io_wait"] == 6
    assert summary["storage_tiers"]["shared_fs/read"]["bytes"] == 30


def test_process_rss_and_cgroup_evidence_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(wtel, "cgroup_peak_bytes", lambda: 500)
    clock = Clock()
    worker = wtel.WorkerTelemetry(tmp_path, clock=clock, mono=clock)
    with worker.hardware(sampler=Sampler()):
        worker.work(rss_bytes=11, cgroup_peak_bytes=90, cgroup_file_bytes=60)
    with worker.hardware(sampler=Sampler()):
        pass
    (measured, missing), bad = tel.read_events(worker.path)
    assert not bad and measured["peak_rss_bytes"] == 11 and measured["cgroup_peak_bytes"] == 90
    assert "peak_rss_bytes" not in missing and missing["cgroup_peak_bytes"] == 500
    e = Events()
    for name, host, h in (("a", "spark", measured), ("b", "spark", dict(rss_bytes=12, cgroup_peak_bytes=80, cgroup_file_bytes=70)),
                          ("c", "other", missing | dict(peak_rss_bytes=500))):
        e.job(name, host, ready=0, sent=0, start=1, end=3, hardware={k: v for k, v in h.items() if k.endswith("_bytes")})
    hw = tel.efficiency(e.list)["hardware"]
    assert (hw["spark"]["peak_rss_bytes"], hw["spark"]["cgroup_peak_bytes"], hw["spark"]["cgroup_file_bytes"]) == (12, 90, 70)
    assert hw["other"]["peak_rss_bytes"] is hw["other"]["cgroup_file_bytes"] is None
    assert hw["other"]["cgroup_peak_bytes"] == 500


def test_worker_cannot_override_controller_event_fields(tmp_path):
    run = tel.DagTelemetryCollector(tmp_path)
    worker = dict(event="compute_start", utc=7, at=100, host="foreign", once=True, worker_mono_s=99, mono_s=5,
                  self=None, node="forged", key="forged", attempt=8, where="controller")
    run.ended("wire", SubmissionRecord(KEY(1), "job"), DONE, ("sparky",), lambda _: dict(worker=[worker]))
    run.flush()
    event, = [e for e in log(tmp_path) if e["event"] == "compute_start"]
    assert (event["host"], event["utc"], event["worker_mono_s"], event["node"], event["key"], event["attempt"]) == ("sparky", 7, 5, "wire", KEY(1), 1)
    assert not {"self", "at", "once", "where"}.intersection(event)


def test_cli_replays_dependencies_and_yield_threshold_and_marks_legacy_logs(tmp_path, capsys):
    graph = CampaignGraph(dict(first=Node(("x",)), last=Node(("x",), after=("first",)), yielded=Node(("x",))))
    run = tel.DagTelemetryCollector(tmp_path, graph=graph, host_yield_threshold=1)
    e = Events()
    e.job("first", "a", ready=0, sent=0, start=0, end=4)
    e.job("last", "b", ready=4, sent=4, start=4, end=8)
    e.job("yielded", "c", ready=0, sent=0, start=0, end=1, outcome="host_lab_yield", retry_after_s=120)
    run.pending.extend(e.list)
    made = run.summarize()
    assert tel.main([str(tmp_path)]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["run_meta_present"] and again["critical_path"]["critical_path_s"] == 8
    assert again["alerts"][0]["threshold"] == 1 and again["alerts"][0]["lost_s"] == 121
    assert again == {k: v for k, v in made.items() if k != "reason"}
    (tmp_path / tel.EVENTS_FILE).write_text("".join(json.dumps(row) + "\n" for row in e.list))
    assert tel.main([str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["run_meta_present"] is False


def test_only_the_first_accepted_gate_contributes_to_critical_path(tmp_path):
    graph = CampaignGraph(dict(capture=Node(), depth=Node(any_after=("capture",)), other=Node(),
                               encode=Node(any_after=("other", "depth"))))
    run = tel.DagTelemetryCollector(tmp_path, graph=graph)
    e = Events()
    for start, end, name, gate in [(0, 3, "capture", None), (3, 7, "depth", "capture"),
                                   (0, 8, "other", None), (8, 13, "encode", "depth")]:
        at = len(e.list)
        e.job(name, name, ready=start, sent=start, start=start, end=end)
        if gate:
            e.list[at]["gate"] = gate
    run.pending.extend(e.list)
    summary = run.summarize()
    assert summary["any_after"] == dict(depth=["capture"], encode=["other", "depth"])
    assert summary["critical_path"]["nodes"] == ["capture", "depth", "encode"]
    assert summary["critical_path"]["critical_path_s"] == 12
