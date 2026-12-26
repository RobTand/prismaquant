"""Virtual Flux broker fixture for fleet DAG tests."""
import json
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

from prismaquant import dag_flux_backend as adapter, dag_reconciler, dag_telemetry as tel, dag_worker_telemetry as wtel
from prismaquant import flux_jobs as flux, pact_campaign_reconcile as controller

SPARKS = ("sparky", "sparklina")


class VirtualFluxBroker:
    """Flux on virtual time. A job computes its output at submission and ends on virtual time."""

    peak = gpu_peak = 1 << 30

    def __init__(self, tmp, monkeypatch, *, run_stage=None):
        self.now, self.jobs, self.tmp = 1_000_000.0, {}, tmp
        self.run_stage = run_stage
        self.lock = threading.RLock()
        self.source = dict(checkout=str(Path(controller.__file__).resolve().parents[1]), commit="c" * 40, tree="d" * 40)
        self.patch = monkeypatch
        clock = lambda: self.now
        for module in (dag_reconciler, controller):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock, sleep=self.sleep))
        real = tel.DagTelemetryCollector.__init__
        monkeypatch.setattr(tel.DagTelemetryCollector, "__init__", lambda s, *a, **k: real(s, *a, **k | dict(clock=clock, mono=clock)))
        monkeypatch.setattr(controller, "WorkerTelemetry", lambda directory: self.worker(directory))
        monkeypatch.setattr(flux, "_SHARED_ROOT", tmp)
        monkeypatch.setattr(flux, "_source_identity", lambda _root: self.source)
        monkeypatch.setattr(flux, "_source_git", lambda *_: self.source["commit"])
        monkeypatch.setattr(flux, "_profile_identity", lambda _resources=None: dict(profile=flux._PROFILE, uri="local:///t", broker_starttime="42"))
        monkeypatch.setattr(flux, "_instance_uri", lambda: "local:///t")
        monkeypatch.setattr(flux, "_flux_run", self.run)
        monkeypatch.setattr(flux, "wait_any", self.wait)
        self.drains = {}
        monkeypatch.setattr(adapter, "_fv1e", self.fv1e)
        monkeypatch.setattr(dag_reconciler, "available", lambda *_: 1 << 50)

    def fv1e(self, host, *args):
        if args[0] == "jobs":
            return ""
        if args[1] == "undrain":
            self.drains.pop(host)
        elif args[2] == "0":
            self.drains[host] = args[-1]
        return self.drains.get(host, "")

    def sleep(self, seconds):
        self.now += seconds

    def worker(self, directory):
        t = wtel.WorkerTelemetry(directory, clock=lambda: self.at, mono=lambda: self.at)
        sampler = SimpleNamespace(samples=[330.0 if self.host == "trixie" else 65.0],
                                  envelope_w=370.0 if self.host == "trixie" else 140.0,
                                  error=None, start=lambda: None, stop=lambda: None)
        real = t.hardware
        t.hardware = lambda **k: real(sampler=sampler, **k)
        return t

    def run(self, args, **_kwargs):
        with self.lock:
            return self.reply(args)

    def reply(self, args):
        done = lambda text="", rc=0: subprocess.CompletedProcess(args, rc, text, "")
        if args[0] == "submit":
            return done(self.submit(args))
        if args[:2] == ["getattr", "broker.starttime"]:
            return done("42")
        if args[0] == "jobs":
            return done("".join(f"{i} {'RUN' if self.jobs[int(i)]['end'] > self.now else 'INACTIVE'}\n" for i in args[3:]))
        if args[:2] == ["kvs", "get"]:
            hosts = ["dl380g10", *SPARKS, "celestia", "trixie"]
            return done(json.dumps(dict(version=1, execution=dict(nodelist=[",".join(hosts)], R_lite=[
                dict(rank=str(i), children=dict(core="0-9", **({"gpu": "0-3" if h in SPARKS else "0"} if i else {})))
                for i, h in enumerate(hosts)]))))
        if args[0] == "hostlist":
            return done(args[-1].replace(",", " "))
        job = self.jobs[int(args[2] if args[1] in ("info", "wait-event") else args[-1])]
        if args[1] == "wait-event":
            self.now = max(self.now, job["end"])
            return done()
        events = [e for e in job["events"] if e["timestamp"] <= self.now]
        if args[1] == "eventlog":
            return done("\n".join(map(json.dumps, events)))
        if args[1] == "info":
            return done(json.dumps(dict(version=1, execution=dict(R_lite=[dict(rank="1")]))))
        if args[1] == "status":
            code = job["code"]
            return done(json.dumps(dict(id=job["id"], exception_occurred=False, result=2 if code else 1, waitstatus=code << 8)), code)
        raise AssertionError(args)

    def submit(self, args):
        env = dict(a[6:].split("=", 1) for a in args if a.startswith("--env=") and "=" in a[6:])
        need = next(a for a in args if a.startswith("--requires="))
        self.host = need.partition("host:")[2].split(",")[0].split(" ")[0]
        number = 100 + len(self.jobs)
        self.id, gpu = str(number), "gpu=" in next(a for a in args if "shape" in a)
        start = self.now + 1
        self.at = start
        record = Path(env["OUT"])
        if "--check-worker" in args:
            (record / "stdout").write_text(f"{self.host} /usr/bin/python3")
            code = 0
        else:
            at = args.index("--worker")
            with self.patch.context() as m:
                for k, v in dict(env, FLUX_JOB_ID=self.id, CUDA_VISIBLE_DEVICES="0" if gpu else "-1").items():
                    m.setenv(k, v)
                code = controller.run_worker(self.run_stage, *args[at + 1:])
            self.at += 3
        for name, doc in (
            ("scratch", dict(host=self.host, job_id=self.id, path="/s", memory_peak_bytes=self.gpu_peak if gpu else self.peak)),
            ("cleanup", dict(job_id=self.id, path="/s", removed=True, process_group_empty=True)),
        ):
            (record / f"{name}.json").write_text(json.dumps(doc))
        ends = dict(submit=self.now, alloc=start, start=start, finish=self.at, clean=self.at)
        self.jobs[number] = dict(id=number, end=self.at, code=code, host=self.host, gpu=gpu, start=start, args=args,
                                 events=[dict(name=n, timestamp=t, **({"context": dict(status=code << 8)} if n == "finish" else {}))
                                         for n, t in ends.items()])
        return self.id

    def wait(self, submissions, timeout):
        ends = [self.jobs[int(s.job_id)]["end"] for s in submissions]
        self.now = min((e for e in ends if e > self.now), default=self.now)
        return True
