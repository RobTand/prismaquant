"""Fleet DAG concurrency: host roles, capture groups, bulk status, events, rows and joins.

One CPU and under 256 MiB per test, except the Stage 1 join (1 GiB). At most eight threads. Events, barriers and
injected clocks order the work. A timeout here only bounds a hang.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import subprocess
import threading
from types import SimpleNamespace

import pytest

from prismaquant import dag_flux_backend as adapter, flux_jobs as flux, pact_campaign_io as pio
from prismaquant import pact_campaign_jobs as jobs, pact_campaign_reconcile as controller, tessera_campaign_rows as rows
from prismaquant.dag_graph import CampaignGraph, Node, _pact_edges
from prismaquant.dag_protocol import DiskUsage, FailureClass, JobSpec, JobState, JobStatus, ResourceReq, SubmissionRecord
from prismaquant.dag_reconciler import ControllerLedger, Reconciler
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_shard_planner import BUILTIN_FLEET, HOST_ROLES, HostEnvelope, LayerCostProfile
from prismaquant.staged_manifest import publish_staged_json
from tests.pact_campaign_checkout import put  # noqa: F401
from tests.test_pact_campaign import stage1_bundle  # noqa: F401

HANG = 60
HELD_READS = jobs.held_reads
IMAGE = "registry/producer@sha256:" + "a" * 64
OTHER = "registry/producer@sha256:" + "b" * 64
SPARKS = ("sparky", "sparklina")


def pinned(root, name, doc):
    ref = pio.write(root, name, codec.encoded(doc))
    return dict(path=str(root / name), sha256=ref["sha256"])


def executor_map(workers):
    """A real pool with the contract of ``map``."""
    def mapped(fn, items):
        with ThreadPoolExecutor(workers) as pool:
            yield from pool.map(fn, items)
    return mapped


class Reversed:
    """Let task ``i`` of a batch end only after task ``i + 1`` ended. This needs the whole batch to run at once."""

    def __init__(self, count):
        self.done = [threading.Event() for _ in range(count + 1)]
        self.done[count].set()
        self.order = []

    def __call__(self, index):
        assert self.done[index + 1].wait(HANG), "the batch did not overlap"
        self.order.append(index)
        self.done[index].set()


# ---------------------------------------------------------------- host roles


def kernel():
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    return load_tessera_serving_runtime_pin().contract_sha256


def held(root, *, numeric_class="sm_86", rate=1.05, image=IMAGE, kernel_sha=None, name="evidence.json"):
    path = root / name
    if not path.exists():
        path.write_text("{}")
    return dict(numeric_class=numeric_class, rate=rate, image=image, kernel=kernel_sha or kernel(),
                evidence=dict(path=name, sha256=bytes_sha256hex(path.read_bytes())))


def trixie(root, **changes):
    """The shape of an encode-only sm_86 card. The numbers are a fixture, not an admission."""
    return dict(host="trixie", platform="x86_64-cuda", device="sm_86", gpus=1, cores=4, memory_gib=10,
                device_bytes=9 << 30, host_bytes=9 << 30, uma=False, scratch=["/var/tmp", "ext4"],
                qualifications=dict(encode=held(root))) | changes


def eligibility(root, *hosts, name="eligibility.json", **changes):
    return pinned(root, name, dict(schema="prismaquant.host_eligibility.v1", generation=2, hosts=list(hosts)) | changes)


def test_builtin_generation_keeps_every_existing_default():
    assert pio.SPARK_PLACEMENT["allowed_hosts"] == list(SPARKS)
    assert {p: v["allowed_hosts"] for p, v in pio.WIRE_PLACEMENT.items()} == {
        "aarch64-cuda": list(SPARKS), "x86_64-rocm": ["celestia"]}
    assert jobs.WIRE_HOSTS == {
        "aarch64-cuda": [HostEnvelope(h, 128_849_018_880, speed=1.0) for h in SPARKS],
        "x86_64-rocm": [HostEnvelope("celestia", 12_884_901_888, host_bytes=65_498_251_264, uma=False, speed=0.88)]}
    assert {role: BUILTIN_FLEET.names(role) for role in HOST_ROLES} == dict.fromkeys(HOST_ROLES, SPARKS) | dict(
        encode=("celestia", *SPARKS))
    # Saved launches hold these payload bytes.
    args = flux._native_arguments(["x"], dict(checkout="/c", commit="d"), flux.FluxResources(1, 1, 1, 60, "host:celestia"),
                                  Path("/r/1"), [], {}, None)
    payload = args[args.index("-c") + 1]
    assert payload == flux._payload("roots = {'celestia': ('/tmp', 'tmpfs')}")
    assert args[-4:] == ["/usr/bin/flock", "--no-fork", "/tmp/celestia_gpu.lock", "x"]
    assert flux.FluxResources(1, 2, 0, 60, "host:sparky").launch_fields().keys() == {
        "cores", "memory_gib", "gpus", "walltime_s", "placement"}


def test_encode_qualification_admits_no_other_role(tmp_path):
    fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path)))
    needs = dict(image=IMAGE, kernel=kernel())
    assert fleet.names("encode", platform="x86_64-cuda", **needs) == ("trixie",)
    for role in set(HOST_ROLES) - {"encode"}:
        assert fleet.names(role, **needs) == SPARKS
    card = fleet.hosts[-1]
    for role, change, error in (("serving", {}, "no serving qualification"), ("timing", {}, "no timing"),
                                ("encode", dict(image=OTHER), "another image"), ("encode", dict(image=None), "another image"),
                                ("encode", dict(kernel="0" * 64), "another kernel"),
                                ("encode", dict(device_bytes=(9 << 30) + 1), "too little measured memory")):
        assert error in card.refusal(role, **(needs | change))
    assert card.refusal("encode", device_bytes=9 << 30, **needs) is None
    # A name proves nothing: the same card without a document is unknown, and no built-in name can be redefined.
    assert "trixie" not in BUILTIN_FLEET
    with pytest.raises(ValueError, match="duplicate host"):
        pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path, host="sparky"), name="renamed.json"))


@pytest.mark.parametrize("change,error", [
    (dict(schema="prismaquant.host_eligibility.v0"), "invalid host eligibility"),
    (dict(generation=1), "generation"), (dict(generation=True), "generation"), (dict(hosts=[]), "invalid host eligibility"),
    (dict(extra=1), "invalid host eligibility"),
])
def test_eligibility_document_is_versioned_and_closed(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path), **change))


def test_eligibility_needs_complete_present_evidence(tmp_path):
    def refused(host, error, name=iter(range(99))):
        with pytest.raises((ValueError, OSError), match=error):
            pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"bad-{next(name)}.json"))

    good = trixie(tmp_path)
    encode = good["qualifications"]["encode"]
    refused({k: v for k, v in good.items() if k != "device_bytes"}, "incomplete or unknown")
    for claim in (dict(speed=9), dict(host_only=False)):
        refused(good | claim, "incomplete or unknown")
    refused(good | dict(qualifications={}), "unknown role")
    refused(good | dict(qualifications=dict(serve=encode)), "unknown role")
    refused(good | dict(qualifications=dict(encode={k: v for k, v in encode.items() if k != "rate"})), "needs numeric_class")
    for key in ("image", "kernel", "numeric_class"):
        refused(good | dict(qualifications=dict(encode=encode | {key: None})), key)
    for rate in (0, -1, True, "1"):
        refused(good | dict(qualifications=dict(encode=encode | dict(rate=rate))), "invalid speed")
    refused(good | dict(host_bytes=0), "host_bytes")  # A discrete card needs its own host memory.
    refused(good | dict(qualifications=dict(encode=encode | dict(evidence=dict(path="absent", sha256="0" * 64)))), "absent")
    # Another numeric class cannot join a population that must agree bit for bit.
    refused(good | dict(qualifications=dict(encode=encode, capture=encode)), "capture hosts have different numeric classes")
    ref = eligibility(tmp_path, good)
    assert "trixie" in pio.host_fleet(tmp_path, ref)
    (tmp_path / "evidence.json").write_text('{"changed": 1}')
    with pytest.raises(ValueError, match="SHA-256"):
        pio.host_fleet(tmp_path, ref)


def spark3(root, **roles):
    return dict(host="spark3", platform="aarch64-cuda", device="sm_121", gpus=1, cores=10, memory_gib=108,
                device_bytes=120 << 30, host_bytes=0, uma=True, shares_per_gpu=4, exclusive_pools=["gb10"],
                shared_memory_gib=36, scratch=["/tmp/flux-vanilla", "ext4"], qualifications=roles)


def test_stage_resources_admit_a_host_only_to_its_measured_role(tmp_path):
    profile = dict(resources=dict(output_bytes=1))
    encoder = held(tmp_path, numeric_class="sm_121")
    fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path), spark3(tmp_path, encode=encoder)))
    needs = dict(image=IMAGE, kernel=kernel())
    hosts = lambda name, **kw: set(adapter.eligible_hosts_for(
        controller._stage_resources(profile, name, fleet=fleet, needs=needs, **kw), adapter.fleet_capacity(fleet)))
    for name in ("capture-routes", "capture", "capture-mtp", "stage1[x]", "measure[a]", "stage4[a]"):
        assert hosts(name) == set(SPARKS), name
        # The default generation has the same request as before.
        assert controller._stage_resources(profile, name).eligible_hosts == ()
    assert hosts("wire-mtp") == {*SPARKS, "spark3"}
    # The encode-only GB10 is in the exclusive pool, but it cannot hold a serving or timing rank.
    for name in ("measure[a]", "stage4[a]"):
        req = controller._stage_resources(profile, name, ep=2, fleet=fleet, needs=needs)
        assert (req.exclusive, req.nodes, set(req.eligible_hosts)) == ("gb10", 2, set(SPARKS))
        with pytest.raises(ValueError, match="needs 3 eligible Spark hosts"):
            controller._stage_resources(profile, name, ep=3, fleet=fleet, needs=needs)
    # A host that is qualified for timing still takes no CPU job and no rank of a multi-node launch.
    timed = pio.host_fleet(tmp_path, eligibility(tmp_path, spark3(tmp_path, timing=encoder), name="timing.json"))
    options = dict(fleet=timed, needs=needs)
    assert "spark3" in controller._stage_resources(profile, "measure[a]", **options).eligible_hosts
    assert "spark3" not in controller._stage_resources(profile, "measure[a]", ep=2, **options).eligible_hosts
    for placement in ("portable", "aarch64"):
        assert "spark3" not in adapter.worker_hosts(ResourceReq(placement=placement), adapter.fleet_capacity(timed))
    pinned_profile = dict(resources=dict(output_bytes=1, placement="host:trixie"))
    for name in ("measure[a]", "stage4[a]", "capture", "stage1[x]"):
        with pytest.raises(ValueError, match="differs from eligible workers"):
            controller._stage_resources(pinned_profile, name, fleet=fleet, needs=needs)
    # A capture image that differs from the measured one withdraws the qualification.
    capture = pio.host_fleet(tmp_path, eligibility(tmp_path, spark3(tmp_path, capture=encoder), name="capture.json"))
    for image, admitted in ((IMAGE, {*SPARKS, "spark3"}), (OTHER, set(SPARKS))):
        req = controller._stage_resources(profile, "capture", fleet=capture, needs=dict(image=image, kernel=kernel()))
        assert set(req.eligible_hosts) == admitted


def wire_plan(rows=512, cols=2048):
    units = {f"e{i}": dict(expert=i, rows=rows, cols=cols) for i in range(4)}
    return dict(stacks={"moe": {}}, fixed_members={}, expert_units=units, topology_sha256="0" * 64,
                environment=dict(producers=dict.fromkeys(("aarch64-cuda", "x86_64-cuda"), IMAGE)))


def test_wire_rows_bind_a_discrete_encoder_by_memory_and_pin_its_document(tmp_path, monkeypatch):
    from prismaquant.wire_producer_contract import WIRE_GPU_ARCH

    monkeypatch.setitem(WIRE_GPU_ARCH, "x86_64-cuda", "sm_86")  # The integrator admits this platform in its own change.
    ref = eligibility(tmp_path, trixie(tmp_path))
    fleet = pio.host_fleet(tmp_path, ref)

    def plan_row(**size):
        plan = wire_plan(**size)
        topology = dict(blocks=[dict(module="moe", members=list(plan["expert_units"]), candidate_formats=[["f", "f"]])])
        spec = dict(stage="wire-shard", plan_inputs=dict(sha256="0" * 64), topology=dict(sha256="0" * 64),
                    measurement={}, experts_per_shard=4)
        row, = jobs.shard_rows(spec, tmp_path, plan, topology, scheduled=True, fleet=fleet)
        return plan, row

    plan, row = plan_row()
    assert row["eligible"] == {"aarch64-cuda": SPARKS, "x86_64-cuda": ("trixie",)}
    assert plan_row(rows=8192, cols=32768)[1]["eligible"] == {"aarch64-cuda": SPARKS}  # 26 GB do not fit the card.
    bind = controller._bind_eligibility(dict(trixie=ref), jobs.wire_dispatch(
        row.pop("eligible"), row.pop("moe_peak"), jobs.wire_hosts(fleet, ("aarch64-cuda", "x86_64-cuda"), plan)))
    request = dict(name="wire[x]", spec=dict(row=row))
    card, spark = (bind(deepcopy(request), (host,))["spec"] for host in ("trixie", "sparky"))
    assert card["host_eligibility"] == ref and card["row"]["platform"] == "x86_64-cuda"
    assert card["row"]["placement"]["allowed_hosts"] == ["trixie"] and card["row"]["inputs"]["moe_batch_cap"] >= 1
    assert "host_eligibility" not in spark and "moe_batch_cap" not in spark["row"]["inputs"]
    with pytest.raises(ValueError, match="needs a chosen host"):
        jobs._place_shard(dict(name="x", inputs={}), "x86_64-cuda")

    # The worker repeats the check on its own host, for its own role and the plan's own image.
    monkeypatch.setattr(controller.socket, "gethostname", lambda: "trixie.fleet")
    plan_ref = pinned(tmp_path, "plan.json", plan)
    good = dict(host_eligibility=ref, plan_inputs=plan_ref, row=dict(platform="x86_64-cuda"), measurement={})
    controller._check_worker_inputs("wire", dict(good))
    stale = deepcopy(plan)
    stale["environment"]["producers"]["x86_64-cuda"] = OTHER
    for stage, bad in (("stage4", {}), ("measure", {}), ("wire", dict(row=dict(platform="aarch64-cuda"))),
                       ("wire", dict(plan_inputs=pinned(tmp_path, "stale.json", stale)))):
        with pytest.raises(ValueError, match="trixie is not qualified"):
            controller._check_worker_inputs(stage, good | bad)


def test_a_host_that_adds_nothing_keeps_the_logical_attempt():
    """An accepted node stays valid when a later generation adds a host."""
    node = Node(("w",), resource_req=ResourceReq(gpus=1), bind_host=controller._bind_eligibility(dict(spark3=dict(path="/e", sha256="0" * 64)), None))
    graph = CampaignGraph({"capture": node}, root=Path("/x"), prepare=lambda *_: dict(measurement={}), accept=lambda *_: {}, store=object())
    bound = graph.bind("capture", {}, {})
    assert bound.on_hosts(node, 1, ("sparky",)) is bound
    other = bound.on_hosts(node, 1, ("spark3",))
    assert other.request["spec"]["host_eligibility"]["path"] == "/e" and other.spec.node_key == bound.spec.node_key
    # A bind that changes only a JSON type is still a change.
    typed = replace(node, bind_host=lambda request, _: request | dict(revision=True))
    request = bound.request | dict(revision=1)
    assert replace(bound, request=request).on_hosts(typed, 1, ("sparky",)).request["revision"] is True


def test_container_host_check_reads_only_the_admitted_role(tmp_path, monkeypatch):
    host = tmp_path / "flux-hostname"
    host.write_text("spark3\n")
    monkeypatch.setattr(pio, "SPARK_HOST_FILE", host)
    monkeypatch.setattr(pio.socket, "gethostname", lambda: "container")
    checked = []
    monkeypatch.setattr(pio, "readonly_files", checked.extend)
    with pytest.raises(ValueError, match="require a Spark"):
        pio.require_spark_host()
    ref = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121")))
    serving = pio.host_eligibility_file("serving")
    serving.write_bytes(Path(ref["path"]).read_bytes())
    with pytest.raises(ValueError, match="require a Spark"):
        pio.require_spark_host()  # The controller admitted a serving job, and the document has no such role.
    serving.rename(pio.host_eligibility_file("encode"))
    pio.require_worker_host(pio.WIRE_PLACEMENT["aarch64-cuda"])
    assert pio.host_eligibility_file("encode") in checked
    with pytest.raises(ValueError, match="gfx1201"):
        pio.require_worker_host(pio.WIRE_PLACEMENT["x86_64-rocm"])


def test_stage1_profile_cannot_exceed_the_measured_memory(tmp_path):
    fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, spark3(
        tmp_path, probe=held(tmp_path, numeric_class="sm_121", kernel_sha="eager"))))
    plan = dict(stacks={}, fixed_members={}, environment=dict(capture=dict(image=IMAGE)))
    layer = dict(forward_s=1, reverse_s=1, score_s=1)
    shard = dict(module="layers.0.x", layer_index=0), dict(block="layers.0.x")

    def bundles(fleet=fleet, plan=plan, **host):
        profile = pinned(tmp_path, f"profile-{len(list(tmp_path.iterdir()))}", dict(
            plan_inputs_sha256="0" * 64, boundary_slot_bytes=1, layers=[layer], hosts=[dict(name="spark3", **host)]))
        return list(jobs._planned_bundles(dict(stage1_planning=profile, plan_inputs=dict(sha256="0" * 64)), tmp_path,
                                          [shard], plan, fleet))

    (_, _, span), = bundles(device_bytes=120 << 30)
    assert span.host == "spark3"
    for bad in (dict(device_bytes=(120 << 30) + 1), dict(device_bytes=1 << 30, uma=False), dict(device_bytes=1, host_bytes=1)):
        with pytest.raises(ValueError, match="measured memory"):
            bundles(**bad)
    for kwargs in (dict(fleet=BUILTIN_FLEET), dict(plan=plan | dict(environment=dict(capture=dict(image=OTHER))))):
        with pytest.raises(ValueError, match="ineligible Stage 1 host"):
            bundles(device_bytes=1 << 30, **kwargs)


# ---------------------------------------------------------------- native launches


@pytest.fixture
def native(tmp_path, monkeypatch):
    """Real launch records without a broker. The lock makes the fake broker's ID counter safe."""
    source = dict(checkout=str(tmp_path / "source"), commit="c" * 40, tree="d" * 40)
    state = SimpleNamespace(calls=[], start="42", listed={}, lock=threading.Lock())

    def broker(args, **kwargs):
        if args == ["getattr", "broker.starttime"]:
            return subprocess.CompletedProcess(args, 0, state.start, "")
        if args[0] == "jobs":
            text = "".join(f"{i} {state.listed[int(i)]}\n" for i in args[3:] if int(i) in state.listed)
            return subprocess.CompletedProcess(args, 0, text, "")
        if args[0] == "job":
            raise subprocess.TimeoutExpired("job", 30)
        assert args[0] == "submit"
        with state.lock:
            state.calls.append(args)
            return subprocess.CompletedProcess(args, 0, str(100 + len(state.calls)), "")

    monkeypatch.setattr(flux, "_SHARED_ROOT", tmp_path)
    monkeypatch.setattr(flux, "_source_identity", lambda root: source)
    monkeypatch.setattr(flux, "_profile_identity", lambda resources: dict(
        profile=flux._PROFILE, uri="local:///test", broker_starttime="42"))
    monkeypatch.setattr(flux, "_instance_uri", lambda: "local:///test")
    monkeypatch.setattr(flux, "_flux_run", broker)
    state.backend = adapter.FluxBackend(tmp_path / "source", tmp_path / "records")
    return state


def submitted(native, count):
    return [native.backend.submit(JobSpec(codec.sha256(i), ("task", "--worker", "wire")), after=()).submission_id
            for i in range(count)]


def test_named_host_launch_is_self_contained(native, tmp_path):
    fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path)))
    backend = adapter.FluxBackend(tmp_path / "source", tmp_path / "records", fleet=fleet)
    task = JobSpec("a" * 64, ("encode",), ResourceReq(cores=4, memory_gib=10, gpus=1, placement="host:trixie"), operation="wire")
    record = backend.submit(task, after=())
    args, = native.calls
    assert "--requires=host:trixie" in args and "--resources-shape=slot/[core=4;memory=10;gpu=1]" in args
    assert args[args.index("-c") + 1] == flux._payload("roots = {'trixie': ('/var/tmp', 'ext4')}")
    assert args[-4:] == ["/usr/bin/flock", "--no-fork", "/tmp/trixie_gpu.lock", "encode"]
    backend.validate_record(task, record, ())
    saved = json.loads((backend.records / task.node_key / "1/launch.json").read_bytes())["resources"]
    assert flux.FluxResources(**saved).launch_fields() == saved and saved["scratch"] == ["/var/tmp", "ext4"]
    with pytest.raises(ValueError, match="no worker"):
        native.backend.submit(replace(task, node_key="b" * 64), after=())  # The default generation does not know it.
    for placement, nodes, scratch in (("portable", 1, ("/t", "xfs")), ("host:sparky", 1, ("/t", "xfs")), ("host:a,b", 2, ("/t", "xfs")),
                                      ("host:x", 1, ("t", "xfs")), ("host:x", 1, ("/t/..", "xfs")), ("host:x", 1, ("/t", "x f")),
                                      ("host:x;y", 1, ("/t", "xfs")), ("host:x", 1, None)):
        with pytest.raises(ValueError):
            flux.FluxResources(1, 1, 0, 60, placement, nodes, scratch)


# ---------------------------------------------------------------- ordered work


@pytest.mark.parametrize("workers", [1, 2, 3, 8])
def test_ordered_map_equals_the_serial_map(workers):
    items = list(range(23))
    assert list(flux.ordered_map(lambda x: x * x, items, workers=workers)) == [x * x for x in items]
    assert list(flux.ordered_map(str, [], workers=workers)) == []


def test_ordered_map_overlaps_reverses_and_stays_bounded():
    gate = Reversed(4)
    assert list(flux.ordered_map(lambda i: gate(i) or i, range(4), workers=4)) == [0, 1, 2, 3]
    assert gate.order == [3, 2, 1, 0]
    lock, running, peak = threading.Lock(), 0, 0
    barrier = threading.Barrier(3, timeout=HANG)

    def task(i):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        barrier.wait()  # Every wave must hold exactly three tasks at once.
        with lock:
            running -= 1
        barrier.wait()
        return i

    assert list(flux.ordered_map(task, range(12), workers=3)) == list(range(12)) and peak == 3


def test_ordered_map_raises_the_first_fault_in_input_order():
    gate = Reversed(3)

    def task(i):
        gate(i)
        if i:
            raise ValueError(f"task {i}")

    results = flux.ordered_map(task, range(3), workers=3)
    assert next(results) is None
    with pytest.raises(ValueError, match="task 1"):
        next(results)
    assert gate.order == [2, 1, 0]


# ---------------------------------------------------------------- status and events


def observe(monkeypatch, verdicts, hook=lambda job: None):
    """Collect the given native verdict of each job ID. Record every full collection."""
    seen, lock = [], threading.Lock()

    def collect(saved, *, wait):
        assert wait is False
        hook(saved.job_id)
        with lock:
            seen.append(saved.job_id)
        status, code, error = verdicts[saved.job_id]
        return flux.ExecutionResult(status, saved.job_id, saved.record_dir, code, error)

    monkeypatch.setattr(flux, "collect_job", collect)
    return seen


RUN, OK, KILLED = ("running", None, None), ("succeeded", 0, None), ("failed", 137, None)
LOST, CANCEL = ("unknown", None, "eventlog: TimeoutError"), ("canceled", None, None)


def test_bulk_status_equals_the_serial_poll(native, monkeypatch):
    ids = submitted(native, 12)
    draw = random.Random(8)
    for _ in range(20):
        verdicts = {str(101 + i): draw.choice([RUN, OK, KILLED, LOST, CANCEL]) for i in range(12)}
        native.listed = {int(job): "RUN" if v == RUN else "INACTIVE" for job, v in verdicts.items() if v != LOST}
        seen = observe(monkeypatch, verdicts)
        serial = {sid: native.backend._job_status(native.backend._saved(sid)) for sid in ids}
        seen.clear()
        assert native.backend.poll(ids) == serial and sorted(seen) == sorted(verdicts)  # Without a quiet wait: all in full.
        seen.clear()
        native.backend._quiet = True
        polled = native.backend.poll(ids)
        assert polled == serial and list(polled) == ids
        assert sorted(seen) == sorted(job for job, v in verdicts.items() if v != RUN)  # Each other job settles in full.
        assert native.backend._quiet is False


def test_status_reads_end_in_reverse_and_keep_their_owner(native, monkeypatch):
    ids = submitted(native, 4)
    gate = Reversed(4)
    observe(monkeypatch, {"101": OK, "102": KILLED, "103": LOST, "104": CANCEL}, lambda job: gate(int(job) - 101))
    states = [s.state for s in native.backend.poll(ids).values()]
    assert states == [JobState.SUCCEEDED, JobState.FAILED, JobState.UNKNOWN, JobState.FAILED] and gate.order == [3, 2, 1, 0]


@pytest.mark.parametrize("fault", ["absent", "restarted", "query", "malformed", "failed-before", "staged", "inactive", "foreign"])
def test_bulk_read_is_only_a_hint(native, monkeypatch, fault):
    """Anything but a fresh live state of the same instance leaves the job to its full evidence."""
    saved = [native.backend._saved(sid) for sid in submitted(native, 2)]
    native.listed = {101: "RUN", 102: "SCHED"}
    assert flux.live_jobs(saved) == set(saved)
    broker = flux._flux_run
    expected = {saved[1]}
    if fault == "absent":
        del native.listed[101]
    elif fault == "inactive":
        native.listed[101] = "INACTIVE"
    elif fault == "failed-before":
        flux._persist_execution(saved[0], flux.ExecutionResult("failed", "101", saved[0].record_dir, 2))
    elif fault == "staged":
        launch = flux._saved_launch
        monkeypatch.setattr(flux, "_saved_launch", lambda s: launch(s) | (dict(staged_input={}) if s == saved[0] else {}))
    elif fault == "foreign":
        saved[0] = replace(saved[0], launch_sha256="0" * 64)
    else:
        expected = set()

        def broken(args, **kwargs):
            if args[0] == "jobs":
                native.start = "43" if fault == "restarted" else native.start  # The instance changes during the read.
                if fault == "query":
                    raise subprocess.TimeoutExpired("jobs", 30)
                if fault == "malformed":
                    return subprocess.CompletedProcess(args, 0, "101 RUN\n102", "")
            return broker(args, **kwargs)

        monkeypatch.setattr(flux, "_flux_run", broken)
    assert flux.live_jobs(saved) == expected


@pytest.fixture
def watcher(native, tmp_path, monkeypatch):
    """A fake CLI whose watch of job 101 blocks on a FIFO. Job 102 has no such job. Job 103 never ends."""
    tool = tmp_path / "bin/flux"
    tool.parent.mkdir()
    for name in ("event", "never"):
        os.mkfifo(tmp_path / name)
    tool.write_text(f'''#!/bin/bash
[[ $1 == job && $2 == wait-event && $5 == clean && $FLUX_URI == local:///test ]] || exit 9
echo "$4 $$" >> {tmp_path}/started
case $4 in
  101) read -r line < {tmp_path}/event && echo "$line" ;;
  102) exit 1 ;;
  *) read -r line < {tmp_path}/never ;;
esac
''')
    tool.chmod(0o755)
    monkeypatch.setattr(flux, "_client_environment", lambda: dict(PATH=f"{tool.parent}:/usr/bin:/bin"))
    spawned, popen = [], subprocess.Popen

    def recorded(*args, **kwargs):
        spawned.append(popen(*args, **kwargs))
        return spawned[-1]

    monkeypatch.setattr(flux.subprocess, "Popen", recorded)
    return SimpleNamespace(event=tmp_path / "event", started=tmp_path / "started", spawned=spawned,
                           saved=[native.backend._saved(sid) for sid in submitted(native, 3)])




def reaped(watcher, count):
    """Every watcher that this call started has ended and was waited for."""
    codes = [process.returncode for process in watcher.spawned]
    watcher.spawned.clear()
    return len(codes) == count and None not in codes


def test_an_event_wakes_past_dead_watchers_and_leaves_no_process(native, watcher):
    publisher = threading.Thread(target=lambda: watcher.event.write_text("clean\n"))  # Opens only when job 101 is watched.
    publisher.start()
    assert flux.wait_any(watcher.saved, HANG) is True
    publisher.join(HANG)
    assert not publisher.is_alive()
    assert {line.split()[0] for line in watcher.started.read_text().splitlines()} >= {"101"}
    assert reaped(watcher, 3)


def test_a_quiet_or_dead_watch_returns_to_reconciliation(native, watcher):
    assert flux.wait_any(watcher.saved[2:], 0) is False  # The bound expires. The job never ends.
    assert reaped(watcher, 1)
    assert flux.wait_any(watcher.saved[1:2], HANG) is False  # Every watcher died, so there is nothing to wait for.
    assert reaped(watcher, 1)
    sid = submitted(native, 1)[0]
    assert native.backend.wait([sid.replace("/1/101", "/1/999")], HANG) is False  # A changed record is not watched.
    assert native.backend._quiet is False  # After a fault the next poll reads everything in full.


def test_watchers_are_bounded(native, watcher):
    assert flux.wait_any(watcher.saved[1:2] * 40, HANG, watchers=3) is False
    assert len(watcher.started.read_text().splitlines()) == 3


def test_controller_paces_itself_only_without_an_event(monkeypatch):
    slept, waits = [], []
    monkeypatch.setattr(controller, "time", SimpleNamespace(sleep=slept.append))
    answers = iter([True, False])
    backend = SimpleNamespace(wait=lambda ids, bound: waits.append((ids, bound)) or next(answers))
    controller._await_change(backend, ("a",))
    assert waits == [(("a",), controller.RECONCILE_FALLBACK_S)] and not slept
    controller._await_change(backend, ("a",))
    controller._await_change(backend, ())
    controller._await_change(SimpleNamespace(), ("a",))
    assert slept == [1, 1, 1] and len(waits) == 2


# ---------------------------------------------------------------- preflight


def preflight_graph(hosts):
    nodes = {"plan": Node(("launch", "--worker", "plan"), resource_req=ResourceReq(placement="host:" + hosts[0]))}
    nodes |= {f"n{i}": Node(("launch", "--worker", "n"), resource_req=ResourceReq(placement="host:" + h))
              for i, h in enumerate(hosts[1:])}
    return CampaignGraph(nodes)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_preflight_overlaps_and_reports_the_first_host_fault(workers):
    hosts = ["dl380g10", *SPARKS]
    docs = dict(execution=dict(python="/py"))
    gate = Reversed(3) if workers == 4 else lambda i: None
    broken = set()

    def check(host, argv):
        gate(hosts.index(host))
        if host in broken:
            raise OSError(f"{host} is down")
        return f"{host} /py"

    verified = {}
    backend = SimpleNamespace(check_worker=check)
    controller._preflight(preflight_graph(hosts), docs, backend, verified, map_fn=executor_map(workers))
    assert verified == {(h, "/py"): "host" for h in hosts}
    controller._preflight(preflight_graph(hosts), docs, SimpleNamespace(
        check_worker=lambda *_: pytest.fail("checked a host twice")), verified, map_fn=executor_map(workers))
    gate = lambda i: None
    broken.update(SPARKS)
    with pytest.raises(ValueError, match="worker import failed on sparky"):
        controller._preflight(preflight_graph(hosts), docs, backend, {}, map_fn=executor_map(workers))
    with pytest.raises(ValueError, match="worker import failed on dl380g10"):  # A worker that answers for another host.
        controller._preflight(preflight_graph(hosts), docs, SimpleNamespace(check_worker=lambda *_: "sparky /py"), {})


def test_backend_preflight_overlaps_native_jobs(native, monkeypatch):
    barrier = threading.Barrier(3, timeout=HANG)

    def collect(saved, *, wait):
        assert wait
        barrier.wait()  # All three jobs are in the queue before one of them is awaited to its end.
        (saved.record_dir / "stdout").write_text(f"{saved.record_dir.name} /py\n")
        return flux.ExecutionResult("succeeded", saved.job_id, saved.record_dir, 0)

    monkeypatch.setattr(flux, "collect_job", collect)
    verified = {}
    controller._preflight(preflight_graph(["dl380g10", *SPARKS]), dict(execution=dict(python="/py")), native.backend, verified)
    assert list(verified) == [(h, "/py") for h in ("dl380g10", *SPARKS)] and len(native.calls) == 3


# ---------------------------------------------------------------- rows


@pytest.fixture
def stage(native, tmp_path, monkeypatch):
    related = Path.is_relative_to
    monkeypatch.setattr(Path, "is_relative_to", lambda path, root: related(path, tmp_path if str(root) == "/mnt/shared" else root))
    row = dict(cwd=str(tmp_path / "source"), demand=dict(cpu=1, mem_gb=1, gpu=0), tags=["x86_64"], timeout_s=60, env={})
    return SimpleNamespace(rows=[row | dict(argv=["work", str(i)]) for i in range(6)], state=tmp_path / "state")


def test_rows_submit_independently_and_only_once(native, stage, monkeypatch):
    submit, lost, gate = flux.submit_job, {"2", "4"}, Reversed(6)

    def job(argv, **kwargs):
        assert (stage.state / "manifest.json").exists()  # The stage intent is durable before any submission.
        gate(int(argv[1]))
        if argv[1] in lost:
            native.calls.append(argv)
            kwargs["record_dir"].mkdir(parents=True)
            raise flux.SubmissionUnknown(f"row {argv[1]} is unknown")
        return submit(argv, **kwargs)

    monkeypatch.setattr(flux, "submit_job", job)
    with pytest.raises(flux.SubmissionUnknown, match="row 2"):
        rows.submit_rows(stage.rows, stage.state)
    assert gate.order == [5, 4, 3, 2, 1, 0] and len(native.calls) == 6
    results = rows.collect_rows(stage.state)
    assert [r["job_id"] is None for r in results] == [False, False, True, False, True, False]
    assert [r["status"] for r in results if r["job_id"] is None] == ["unknown"] * 2
    # A restart attaches the saved rows. It never submits a known or an unknown row again.
    monkeypatch.setattr(flux, "submit_job", lambda *a, **k: pytest.fail("submitted a row twice"))
    with pytest.raises((OSError, flux.SubmissionUnknown)):
        rows.submit_rows(stage.rows, stage.state)
    assert len(native.calls) == 6


def test_rows_equal_the_serial_result_and_preflight_the_whole_stage(native, stage, monkeypatch):
    saved = rows.submit_rows(stage.rows, stage.state)
    assert [s.record_dir.name for s in saved] == [f"{i:05d}" for i in range(6)]
    assert [flux._saved_launch(s)["argv"] for s in saved] == [r["argv"] for r in stage.rows]
    assert rows.submit_rows(stage.rows, stage.state) == saved and len(native.calls) == 6
    bad = [*stage.rows[:3], stage.rows[3] | dict(priority=1), stage.rows[4] | dict(pilot=1), stage.rows[5]]
    with pytest.raises(ValueError, match="queue priority"):
        rows.submit_rows(bad, stage.state.with_name("bad"))
    with pytest.raises(ValueError, match="intent differs"):
        rows.submit_rows(stage.rows[:5], stage.state)
    assert len(native.calls) == 6 and not stage.state.with_name("bad").exists()


def test_waiting_collection_follows_events_in_any_order(native, stage, monkeypatch):
    rows.submit_rows(stage.rows, stage.state)
    verdicts = {str(j): RUN for j in range(101, 107)}
    ids = {i: flux.load_submission(stage.state / "rows" / f"{i:05d}").job_id for i in range(6)}
    native.listed = dict.fromkeys(range(101, 107), "RUN")
    seen = observe(monkeypatch, verdicts)
    assert [r["status"] for r in rows.collect_rows(stage.state)] == ["running"] * 6  # One pass, with no wait.
    order, watched, slept = [5, 3, 4, 0, 2, 1], [], []

    def wait(jobs, bound):
        watched.append({j.job_id for j in jobs})
        if len(watched) == 2:
            verdicts[ids[1]] = LOST  # One failed query of a live job. It is not an ending.
            return False
        row = order.pop(0)
        verdicts[ids[row]] = KILLED if row == 3 else OK
        native.listed[int(ids[row])] = "INACTIVE"
        if row == 2:
            verdicts[ids[1]] = RUN
        return True

    import time
    monkeypatch.setattr(time, "sleep", slept.append)
    monkeypatch.setattr(flux, "wait_any", wait)
    seen.clear()
    table = rows.collect_rows(stage.state, wait=True)
    assert [r["status"] for r in table] == ["succeeded"] * 3 + ["failed"] + ["succeeded"] * 2
    assert [r["job_id"] for r in table] == [ids[i] for i in range(6)] and not order and slept == [1]
    assert watched[-1] == {ids[1]} and seen.count(ids[5]) == 2  # A settled row is not read again.
    # A row that is unknown and no longer runs ends the wait. The caller then refuses the merge.
    verdicts[ids[0]] = LOST
    monkeypatch.setattr(flux, "wait_any", lambda *_: pytest.fail("waited for a dead job"))
    assert rows.collect_rows(stage.state, wait=True)[0]["status"] == "unknown"
    with pytest.raises(RuntimeError, match="refusing downstream merge"):
        rows.require_native_success(stage.state, 6)


# ---------------------------------------------------------------- capture groups


def token_file(root, name, count, length=4):
    size = count * length * 8
    header = json.dumps(dict(input_ids=dict(dtype="I64", shape=[count, length], data_offsets=[0, size]))).encode()
    raw = len(header).to_bytes(8, "little") + header + bytes(size)
    (root / name).write_bytes(raw)
    return dict(path=str(root / name), sha256=bytes_sha256hex(raw))


@pytest.mark.parametrize("batch", [1, 8])
def test_capture_groups_cover_each_split_once_in_complete_batches(tmp_path, batch):
    plan = dict(experts=dict(implementation="prismaquant_grouped", sequence_batch=batch))
    measurement = dict(fit_ids=token_file(tmp_path, "fit", 45), gate_ids=token_file(tmp_path, "gate", 9))
    for count in (2, 3, 5):
        for operation in ("capture-routes", "capture-hessians", "capture-mtp-hessians"):
            groups = jobs.capture_groups(operation, count, plan, measurement, tmp_path)
            assert [g["index"] for g in groups] == list(range(count))
            assert groups[0]["rows"].keys() == ({"fit", "gate"} if operation == "capture-routes" else {"fit"})
            for split, total in (("fit", 45), ("gate", 9)):
                spans = [g["rows"][split] for g in groups if split in g["rows"]]
                assert [i for a, b in spans for i in range(a, b)] == (list(range(total)) if spans else [])
                assert all(a % batch == 0 or a == total for a, _ in spans)
            assert all(a < b for a, b in (g["rows"]["fit"] for g in groups))
    for bad in (1, 0, True, 2.0, "2", 46):
        with pytest.raises(ValueError, match="complete batches"):
            jobs.capture_groups("capture-hessians", bad, plan, measurement, tmp_path)


def test_group_edges_change_only_the_declared_captures():
    args = (("base", "mixed"), "base", True, True, True)
    plain = _pact_edges(*args)[0]
    for empty in (None, {}):
        assert list(_pact_edges(*args, capture_groups=empty)[0].items()) == list(plain.items())
    groups = {s: tuple(f"{s}[group-{i}]" for i in range(3)) for s in ("capture-routes", "capture", "capture-mtp")}
    edges = _pact_edges(*args, capture_groups=groups)[0]
    for name in plain.keys() - groups.keys():
        assert edges[name] == plain[name], name  # Each consumer, canary and placement keeps its whole-population gate.
    for stage, names in groups.items():
        assert edges[stage] == (*plain[stage], *names) and all(edges[n] == plain[stage] for n in names)
    for bad in (dict(wire=("wire[a]", "wire[b]")), dict(capture=("capture[a]",)), dict(capture=("capture[a]", "capture[a]")),
                dict(capture=("capture[a]", "wire[b]"))):
        with pytest.raises(ValueError, match="sequence groups"):
            _pact_edges(*args, capture_groups=bad)
    with pytest.raises(ValueError, match="planned capture"):
        _pact_edges(("base",), "base", False, capture_groups={"capture-routes": ("capture-routes[a]", "capture-routes[b]")})


@pytest.fixture
def capture(tmp_path, monkeypatch):
    """A two-block body capture in three groups, with a worker that honors ``sequence_group``."""
    topology = pinned(tmp_path, "topology.json", dict(blocks=[dict(module=f"layers.{i}.x", members=[f"u{i}"], layer_index=i,
                                                                   candidate_formats=[["f", "f"]]) for i in range(2)]))
    plan = dict(topology_sha256=topology["sha256"], stacks={}, fixed_members={}, tensor_parallel=1, expert_units={},
                experts=dict(implementation="prismaquant_grouped", sequence_batch=8))
    refs = dict(plan_inputs=pinned(tmp_path, "plan.json", plan), topology=topology)
    draw = dict(fit_ids=token_file(tmp_path, "fit", 45), source_files=pinned(tmp_path, "source.json", {}),
                capture=dict(sequence_groups=3), wire=dict(experts_per_shard=1))
    docs = dict(plan={}, draw=draw, execution=dict(resources=dict(output_bytes=1, filesystem=str(tmp_path)), python="/py"))
    from prismaquant import pact_campaign_plan
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (plan, pio.read_pin(tmp_path, topology)))
    monkeypatch.setattr(jobs, "SEQUENCE_GROUP_OPERATIONS", frozenset({"capture-hessians"}))
    accept = controller.accept

    def accepted(stage, request, output):
        """Stand in for the Hessian reader. The group and population checks stay real."""
        if stage == "plan":
            return refs
        if stage == "capture" and "groups" not in request and "sequence_group" not in request["measurement"]:
            return dict(hessian_reference=controller._file(output / "work/capture-hessians/reference.json"))
        return accept(stage, request, output)

    monkeypatch.setattr(controller, "accept", accepted)

    def worker(request, output, **changes):
        group = request["measurement"]["sequence_group"]
        root = output / "work/capture-hessians"
        owners = {}
        for name in ("layers.0.x", "layers.1.x"):
            partial = pio.write(root, f"{name}.bin", f"{name} {group['rows']['fit']}".encode())
            owners[name] = dict(rows=group["rows"], partial=dict(path=partial["path"], size=partial["byte_count"], sha256=partial["sha256"]))
        pio.write(root, "sequence_group.json", codec.encoded(dict(
            schema=jobs.CAPTURE_GROUP_SCHEMA, sequence_group=group, numeric_class="sm_121", owners=owners) | changes))

    def merge(argv):
        """Concatenate the partials in group order, as an ordered fold would."""
        operation, spec, output = argv
        assert operation == "join-capture-hessians"
        records = [controller._doc(ref) for ref in json.loads(Path(spec).read_bytes())["groups"]]
        pio.write(Path(output), "reference.json", codec.encoded([r["sequence_group"]["rows"]["fit"] for r in records]))

    return SimpleNamespace(root=tmp_path, docs=docs, refs=refs, worker=worker, merge=merge)


GROUPS = tuple(f"capture[group-{i}]" for i in range(3))


def grouped(capture, order=(0, 1, 2), until="wire", **changes):
    """Run every group in the given completion order. Return the graph, the join request and the accepted groups."""
    graph = controller._graph(capture.docs, capture.root / "out", until)
    accepted = dict(plan=capture.refs)
    for i in order:
        output = capture.root / f"run-{'-'.join(map(str, order))}-{i}"
        request = graph.prepare(GROUPS[i], dict(plan=capture.refs))
        capture.worker(request, output, **changes.get(str(i), {}))
        accepted[GROUPS[i]] = graph.accept("capture", request, output)
    return graph, graph.prepare("capture", {p: accepted[p] for p in graph.parents["capture"]}), accepted


def test_grouped_capture_joins_the_population_and_binds_each_shard(capture):
    graph, request, _ = grouped(capture)
    assert graph.parents["capture"] == ("plan", *GROUPS) and all(graph.parents[g] == ("plan",) for g in GROUPS)
    assert [graph.nodes[g].resource_req.gpus for g in GROUPS] == [1] * 3 and graph.nodes["capture"].resource_req.gpus == 0
    assert "sequence_groups" not in request and "sequence_group" not in request["measurement"]
    output = capture.root / "joined"
    controller._execute(capture.merge, "capture", request, output)
    outputs = graph.accept("capture", request, output)
    assert controller._doc(outputs["hessian_reference"]) == [[0, 16], [16, 32], [32, 45]]
    # Any completion order gives the same join request, apart from the run directories.
    ranges = lambda req: [controller._doc(ref)["sequence_group"] for ref in req["groups"]]
    assert ranges(grouped(capture, (2, 0, 1))[1]) == ranges(request)

    shard = "wire[wire-layers.1.x-0-1]"
    assert graph.parents[shard] == ("plan", "capture")
    wire = graph.prepare(shard, dict(plan=capture.refs, capture=outputs))
    assert wire["capture_ready"] == {"layers.1.x": outputs["ready/layers.1.x"]}
    ready = controller._doc(wire["capture_ready"]["layers.1.x"])
    assert ready["population"] == {"fit": 45} and ready["outputs"] == {"hessian_reference": outputs["hessian_reference"]}
    assert [Path(g["partial"]["path"]).name for g in ready["groups"]] == ["layers.1.x.bin"] * 3
    controller._check_worker_inputs("wire", deepcopy(wire))
    for stale in (wire | dict(measurement=wire["measurement"] | dict(hessian_reference=dict(path="/x", sha256="0" * 64))),
                  wire | dict(capture_ready={"layers.1.x": outputs["ready/layers.0.x"]})):
        with pytest.raises(ValueError, match="capture readiness record"):
            controller._check_worker_inputs("wire", deepcopy(stale))
    with pytest.raises(ValueError, match="no capture readiness record"):
        graph.prepare(shard, dict(plan=capture.refs, capture={k: v for k, v in outputs.items() if k != "ready/layers.1.x"}))
    # A damaged record refuses at the consumer and at a repeated acceptance.
    path = Path(outputs["ready/layers.1.x"]["path"])
    path.write_bytes(path.read_bytes().replace(b"45", b"44"))
    with pytest.raises(ValueError, match="SHA-256"):
        controller._check_worker_inputs("wire", deepcopy(wire))
    with pytest.raises(ValueError, match="readiness differs"):
        graph.accept("capture", request, output)


@pytest.mark.parametrize("fault,error", [
    ("absent", "sequence group"), ("duplicate", "sequence group"), ("reordered", "sequence group"),
    ("stale", "sequence group"), ("damaged", "SHA-256"), ("class", "numeric classes"), ("owner", "owner roster"),
    ("rows", "misses a part"), ("schema", "sequence group"),
])
def test_an_incomplete_population_refuses_before_the_merge(capture, fault, error):
    _, request, accepted = grouped(capture)
    groups = request["groups"]

    def forge(**changes):
        doc = controller._doc(groups[1])
        return [groups[0], pinned(capture.root, "forged.json", doc | changes), groups[2]]

    doc = controller._doc(groups[1])
    if fault == "absent":
        bad = groups[:2]
    elif fault == "duplicate":
        bad = [groups[0], groups[1], groups[1]]
    elif fault == "reordered":
        bad = groups[::-1]
    elif fault == "stale":  # A group of another draw has the same rows.
        bad = forge(sequence_group=doc["sequence_group"] | dict(draw="0" * 64))
    elif fault == "class":
        bad = forge(numeric_class="sm_86")
    elif fault == "owner":
        bad = forge(owners={"layers.0.x": doc["owners"]["layers.0.x"]})
    elif fault == "rows":
        bad = forge(owners=doc["owners"] | {"layers.0.x": doc["owners"]["layers.0.x"] | dict(rows=dict(fit=[16, 24]))})
    elif fault == "schema":
        bad = forge(schema="prismaquant.capture_group.v0")
    else:
        bad = groups
        Path(groups[1]["path"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match=error):
        controller._execute(lambda argv: pytest.fail("merged an incomplete population"), "capture",
                            request | dict(groups=bad), capture.root / f"bad-{fault}")


def test_group_acceptance_refuses_a_worker_that_ignored_its_group(capture):
    graph = controller._graph(capture.docs, capture.root / "out", "capture")
    request = graph.prepare(GROUPS[1], dict(plan=capture.refs))
    whole = request["measurement"]["sequence_group"] | dict(rows=dict(fit=[0, 45]))
    for i, bad in enumerate((dict(sequence_group=whole), dict(owners={}))):
        output = capture.root / f"ignored-{i}"
        capture.worker(request, output, **bad)
        with pytest.raises(ValueError, match="another sequence group"):
            graph.accept("capture", request, output)
    output = capture.root / "truncated"
    capture.worker(request, output)
    (output / "work/capture-hessians/layers.0.x.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="recorded size"):
        graph.accept("capture", request, output)


def test_groups_need_a_worker_that_supports_them(capture, monkeypatch):
    monkeypatch.undo()
    assert not jobs.SEQUENCE_GROUP_OPERATIONS  # Packages 09 and 10 add their operations with the worker support.
    from prismaquant import pact_campaign_plan
    plan = json.loads(Path(capture.refs["plan_inputs"]["path"]).read_bytes())
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (plan, controller._doc(capture.refs["topology"])))
    with pytest.raises(ValueError, match="does not support sequence_groups"):
        controller._graph(capture.docs, capture.root / "out", "capture")
    del capture.docs["draw"]["capture"]
    assert controller._graph(capture.docs, capture.root / "out", "capture").parents == {"plan": (), "capture": ("plan",)}


class Fleet:
    """An in-memory backend. A test decides when, and in which order, each job ends."""

    def __init__(self):
        self.records, self.status, self.specs = {}, {}, {}

    def submit(self, spec, *, after):
        assert spec.node_key not in self.records or self.records[spec.node_key].attempt < spec.attempt
        prior = self.records.get(spec.node_key)
        previous = (*prior.previous, prior.submission_id) if prior else ()
        sid = f"job-{len(self.status)}"
        self.status[sid], self.specs[spec.node_key] = JobStatus(JobState.PENDING), spec
        self.records[spec.node_key] = SubmissionRecord(spec.node_key, sid, previous)
        return self.records[spec.node_key]

    def reconcile(self, key):
        return self.records.get(key)

    def poll(self, ids):
        return {sid: self.status[sid] for sid in ids}

    def reclaim_expired_leases(self, **_):
        pass


DONE = JobStatus(JobState.SUCCEEDED)


def test_an_appended_host_keeps_attempts_and_a_replaced_document_refuses_them(tmp_path):
    """One GPU node ran on an added host. A later generation must not change that attempt."""
    first = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121")))
    second = eligibility(tmp_path, trixie(tmp_path), name="second.json", generation=3)
    backend = Fleet()
    backend.reconcile = lambda key: backend.records.get(key)

    def run(refs, ledger):
        documents = {}
        fleet = pio.host_fleet(tmp_path, refs, documents=documents)
        backend.host_capacity = lambda: adapter.fleet_capacity(fleet)
        node = Node(("w",), resource_req=ResourceReq(gpus=1, placement="host:spark3", output_bytes=1, filesystem="/pool"),
                    bind_host=controller._bind_eligibility(documents, None))
        graph = CampaignGraph({"wire-mtp": node}, root=tmp_path / "objects", prepare=lambda *_: dict(measurement={}),
                              accept=lambda stage, spec, root: dict(data=controller._file(root / "data")), store=controller.CampaignStore)
        return Reconciler(graph, backend, ledger, tmp_path / "pins",
                          usage=lambda _: DiskUsage(device_id="pool", total_bytes=1000, used_bytes=0)).reconcile()

    with closing(ControllerLedger(tmp_path / "ledger")) as ledger:
        record = run([first], ledger).records["wire-mtp"]
        path, digest = backend.specs[record.node_key].argv[-3:-1]
        assert controller._doc(dict(path=path, sha256=digest))["spec"]["host_eligibility"] == first
        directory = Path(path).parent / "1"
        pio.write(directory / "result", "data", b"wire")
        publish_staged_json(directory / "completion.json", dict(key=record.node_key, request=digest, attempt=1,
                            tree=controller._campaign_tree(directory / "result", "wire-mtp")))
        backend.status["job-0"] = DONE
        assert run([first], ledger).accepted.keys() == {"wire-mtp"}
        assert run([first, second], ledger).accepted.keys() == {"wire-mtp"} and len(backend.status) == 1
        changed = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121", rate=2)), name="changed.json")
        refused = run([changed], ledger)
        assert refused.halted and "saved request differs" in refused.jobs["wire-mtp"].detail and len(backend.status) == 1
    with pytest.raises(ValueError, match="generation"):
        pio.host_fleet(tmp_path, [second, first])


@pytest.mark.parametrize("limit", [1, 2, None])
def test_grouped_capture_accepts_the_same_nodes_for_any_queue_width(tmp_path, limit):
    groups = tuple(f"capture[group-{i}]" for i in range(5))
    graph = CampaignGraph.pact((), None, lambda name: Node((name,)), until="capture", capture_groups=dict(capture=groups))
    backend, finished = Fleet(), []
    with closing(ControllerLedger(tmp_path / "ledger")) as ledger:
        run = Reconciler(graph, backend, ledger, tmp_path / "pins", max_concurrent=limit)
        status = run.reconcile()
        while live := [sid for sid, job in backend.status.items() if job.active]:
            assert limit is None or len(live) <= limit
            assert set(status.watched) == set(live)
            backend.status[live[-1]] = DONE  # The newest job always ends first.
            finished.append(live[-1])
            status = run.reconcile()
        assert status.accepted.keys() == {"plan", "capture", *groups} and finished[0] == "job-0" and finished[-1] == "job-6"
        attempts = ledger.db.execute("SELECT node, attempt FROM attempts").fetchall()
        assert sorted(attempts) == sorted((status.bound[n].spec.node_key, 1) for n in graph.nodes)


def test_a_campaign_follows_events_without_a_pause(tmp_path, monkeypatch):
    """The controller loop itself: each wake leads to a reconciliation, and the last one ends the run."""
    from tests.test_pact_campaign_run_cli import recipe

    monkeypatch.setattr(flux, "_source_git", lambda *_: "1" * 40)
    spec, out = recipe(tmp_path)
    graph = CampaignGraph.pact((), None, lambda name: Node((name,)), until="capture",
                               capture_groups=dict(capture=("capture[a]", "capture[b]")))
    monkeypatch.setattr(controller, "_graph", lambda *_: graph)
    backend, waits = Fleet(), []

    def wait(ids, bound):
        waits.append(ids)
        backend.status[ids[-1]] = DONE
        return True

    backend.wait = wait
    monkeypatch.setattr(controller, "time", SimpleNamespace(time=lambda: 33, sleep=lambda _: pytest.fail("paused after an event")))
    result = controller.run_campaign(spec, out, until="capture", backend=backend, ledger=tmp_path / "db", records=tmp_path / "records")
    assert (result["exit_code"], result["reason"]) == (0, "VERIFIED")
    assert waits == [("job-0",), ("job-1", "job-2"), ("job-1",), ("job-3",)]


def test_join_waits_for_every_group_through_failure_and_late_completion(tmp_path):
    groups = tuple(f"capture[group-{i}]" for i in range(3))
    graph = CampaignGraph.pact((), None, lambda name: Node((name,), resource_req=ResourceReq(output_bytes=1, filesystem="/pool")),
                               until="capture", capture_groups=dict(capture=groups))
    backend = Fleet()
    usage = lambda _: DiskUsage(device_id="pool", total_bytes=1000, used_bytes=0)
    with closing(ControllerLedger(tmp_path / "ledger")) as ledger:
        run = Reconciler(graph, backend, ledger, tmp_path / "pins", usage=usage, max_retries=1)

        def tick(**ended):
            backend.status.update({f"job-{k[1:]}": v for k, v in ended.items()})
            return run.reconcile()

        assert tick().watched == ("job-0",)  # The new plan job is watched at once.
        first = tick(j0=DONE)
        assert set(first.watched) == {"job-1", "job-2", "job-3"} and ledger.reserved("pool") == 3
        # The groups end in reverse. One worker dies, and its retry ends last.
        lost = JobStatus(JobState.FAILED, FailureClass.TRANSIENT_INFRA)
        status = tick(j3=DONE, j1=lost)
        assert status.records[groups[0]].attempt == 2 and "capture" not in status.jobs
        status = tick(j2=DONE)
        assert status.waiting["capture"] == f"waiting for {groups[0]}" and set(status.watched) == {"job-4"}
        status = tick(j4=JobStatus(JobState.UNKNOWN))
        assert "capture" not in status.jobs and status.watched == () and ledger.reserved("pool") == 1
        status = tick(j4=DONE)
        assert status.jobs["capture"].state == JobState.PENDING and status.watched == ("job-5",)
        attempts = ledger.db.execute("SELECT node, attempt FROM attempts").fetchall()
        assert len(attempts) == len(set(attempts)) == 6 == len(backend.status)
        assert tick(j5=DONE).accepted.keys() == {"plan", "capture", *groups} and ledger.reserved("pool") == 0


# ---------------------------------------------------------------- joins


def test_block_index_refuses_a_duplicate():
    assert list(jobs._block_index([dict(module="a"), dict(module="b")])) == ["a", "b"]
    with pytest.raises(ValueError, match="duplicate block"):
        jobs._block_index([dict(module="a"), dict(module="a")])


@pytest.mark.parametrize("workers", [1, 2, 5])
def test_held_reads_keep_order_and_defer_each_refusal(workers):
    gate = Reversed(workers)

    def read(i):
        if i < workers:
            gate(i)
        if i % 3 == 1:
            raise KeyError(i)
        return i * i

    taken = []
    for i, take in jobs.held_reads(range(11), read, workers=workers):
        try:
            taken.append((i, take()))
        except KeyError as exc:
            taken.append((i, exc.args))
    assert taken == [(i, (i,) if i % 3 == 1 else i * i) for i in range(11)]
    assert gate.order == list(range(workers))[::-1]


def digest_checks(root, count, damaged=()):
    checks = []
    for i in range(count):
        path = root / f"blob-{i}"
        path.write_bytes(b"%d" % i)
        digest = bytes_sha256hex(b"%d" % i)
        if i in damaged:
            path.write_bytes(b"x")
        checks.append((path, digest, digest, len(b"%d" % i)))
    return checks


@pytest.mark.parametrize("batch", [1, 3, 256])
def test_digest_batches_keep_the_serial_refusal_order(tmp_path, monkeypatch, batch):
    from prismaquant import io_engine

    verify, verified = io_engine.DigestVerifyPool.verify, []
    monkeypatch.setattr(io_engine.DigestVerifyPool, "verify", lambda self, checks, **kw: (
        verified.append([c[0].name for c in checks]), verify(self, checks, **kw))[1])
    good, bad = digest_checks(tmp_path, 8), digest_checks(tmp_path / "", 8, damaged={5})
    with pytest.raises(ValueError, match="corrupt"):
        with jobs.digest_batches("corrupt", batch=batch) as add:
            for check in bad:
                add([check])
            raise KeyError("a later structural fault")
    with pytest.raises(KeyError, match="structural"):  # The fault comes before the damaged file.
        with jobs.digest_batches("corrupt", batch=batch) as add:
            for check in bad[:5]:
                add([check])
            raise KeyError("structural")
    good = digest_checks(tmp_path, 8)
    verified.clear()
    with jobs.digest_batches("corrupt", batch=batch) as add:
        for i in range(0, 8, 2):
            add(good[i:i + 2])
    assert [name for names in verified for name in names] == [f"blob-{i}" for i in range(8)]
    assert max(map(len, verified)) <= batch + 1


@pytest.fixture
def wires(tmp_path):
    count = 7
    topology = pinned(tmp_path, "topology.json", dict(blocks=[dict(
        module=f"m{i}", members=[f"u{i}"], candidate_formats=[["f", "f"], ["g", "g"]]) for i in range(count)]))
    plan = pinned(tmp_path, "plan.json", dict(stacks={}, fixed_members={}, topology_sha256=topology["sha256"]))
    refs = dict(plan_inputs=plan, topology=topology)
    inputs = dict(refs, source_files=pinned(tmp_path, "source", {}), hessian_reference=pinned(tmp_path, "fit", {}))
    shards = {}
    for i in range(count):
        root = tmp_path / f"shard-{i}"
        catalog = {}
        for fmt in "fg":
            blob = pio.write(root, f"{fmt}.wire", f"{fmt}{i}".encode())
            catalog[fmt] = {f"u{i}": dict(file=blob["path"], rel_path=blob["path"], blob_sha256=blob["sha256"],
                source_wire_sha256=blob["sha256"], blob_bytes=blob["byte_count"], weight_wire_key=codec.sha256([fmt, i]))}
        shards[f"m{i}-0-1"] = pinned(root, "wire-shard.json", dict(inputs=inputs | dict(block=f"m{i}", start=0, end=1), catalog=catalog))
    return SimpleNamespace(root=tmp_path, spec=refs | dict(shards=shards))


def with_workers(monkeypatch, workers):
    """One worker is the serial baseline: inline reads and inline digests, with no pool."""
    from functools import partial
    from prismaquant import io_engine
    for module in (jobs, controller):
        monkeypatch.setattr(module, "held_reads", partial(HELD_READS, workers=1) if workers == 1 else HELD_READS)
    monkeypatch.setattr(io_engine, "_digest_verify_workers", lambda: workers)
    monkeypatch.setattr(jobs, "_digest_verify_workers", lambda: workers)


def test_wire_join_has_the_same_bytes_for_any_worker_count_and_read_order(wires, monkeypatch):
    expected = {fmt: {f"u{i}": str(wires.root / f"shard-{i}/{fmt}.wire") for i in range(7)} for fmt in "fg"}
    raws = set()
    for workers in (1, 2, 7):
        with_workers(monkeypatch, workers)
        read, window = jobs.read_pin, workers
        gate = Reversed(window)
        names = [ref["path"] for ref in wires.spec["shards"].values()][:window]

        def reversed_read(base, ref, **kw):
            if ref["path"] in names:
                gate(names.index(ref["path"]))
            return read(base, ref, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "read_pin", reversed_read)
            jobs.join_wire_catalog(wires.spec, wires.root, wires.root / f"join-{workers}")
        assert gate.order == list(range(window))[::-1]
        raws.add((wires.root / f"join-{workers}/catalog.json").read_bytes())
    raw, = raws
    assert {f: {u: r["rel_path"] for u, r in g.items()} for f, g in json.loads(raw)["catalog"].items()} == expected


@pytest.mark.parametrize("fault,error", [("absent", "incomplete wire catalog"), ("duplicate", "suffix differs"),
                                         ("stale", "different draws"), ("damaged", "SHA-256"), ("corrupt", "corrupt physical wire")])
def test_wire_join_refuses_the_same_fault_for_any_worker_count(wires, monkeypatch, fault, error):
    shards = dict(wires.spec["shards"])
    if fault == "absent":
        del shards["m4-0-1"]
    elif fault == "duplicate":
        shards["m4-0-1"] = shards["m3-0-1"]
    elif fault == "stale":
        doc = controller._doc(shards["m4-0-1"])
        doc["inputs"]["hessian_reference"] = pinned(wires.root, "old-fit", {"old": 1})
        shards["m4-0-1"] = pinned(wires.root / "shard-4", "stale.json", doc)
    elif fault == "damaged":
        Path(shards["m4-0-1"]["path"]).write_bytes(b"{}")
    else:
        (wires.root / "shard-4/g.wire").write_bytes(b"g5")
    for workers in (1, 2, 7):
        with_workers(monkeypatch, workers)
        output = wires.root / f"{fault}-{workers}"
        with pytest.raises(ValueError, match=error):
            jobs.join_wire_catalog(wires.spec | dict(shards=shards), wires.root, output)
        assert not output.exists()  # Nothing is published before every check.


def test_stage1_join_equals_the_serial_join_under_reversed_reads(tmp_path, monkeypatch, stage1_bundle):  # noqa: F811
    run, out = stage1_bundle, tmp_path / "bundle"
    out.mkdir()
    run.stage(run.spec | {"shards": run.parts}, tmp_path, out, device="cpu")
    refs = pio.read_pin(out, json.loads((out / "bundle.pin.json").read_bytes()))["shards"]
    refs = [r | dict(path=str(out / r["path"])) for r in refs]
    assert len(refs) >= 2
    raws, read = [], jobs.read_pin
    for workers in (1, 2, 8):
        with_workers(monkeypatch, workers)
        second = threading.Event()
        first_cache = pio.read_pin(tmp_path, refs[0])["cache"]["path"]

        def reversed_read(base, ref, **kw):
            """Hold the documents of shard 0 until shard 1 was read. A serial reader cannot pass this gate."""
            if ref["path"] == refs[1]["path"]:
                second.set()
            elif workers > 1 and Path(base) / ref["path"] == Path(refs[0]["path"]).parent / first_cache:
                assert second.wait(HANG), "shard 1 was not read ahead"
            return read(base, ref, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "read_pin", reversed_read)
            jobs.join_stage1(run.spec | dict(shards=refs), tmp_path, tmp_path / f"joined-{workers}")
        raws.append([(tmp_path / f"joined-{workers}" / n).read_bytes() for n in ("catalog.json", "sensitivity.json")])
        assert second.is_set()
    assert raws[0] == raws[1] == raws[2]
    planned = [Path(r["path"]).parent for r in refs]
    joined = [planned.index(Path(r["path"]).parent) for r in json.loads(raws[0][1])]
    assert joined and joined == sorted(joined)  # The sensitivity index keeps the planned shard order.

    def refused(shards, error, name):
        for workers in (1, 8):
            with_workers(monkeypatch, workers)
            with pytest.raises((ValueError, OSError), match=error):
                jobs.join_stage1(run.spec | dict(shards=shards), tmp_path, tmp_path / f"{name}-{workers}")
            assert not (tmp_path / f"{name}-{workers}").exists()

    refused(refs[:-1], "incomplete Stage 1", "absent")
    refused([*refs, refs[-1]], "wrong B2 shard roster", "duplicate")
    refused([*refs[:-1], refs[-1] | dict(sha256="0" * 64)], "SHA-256", "stale")
    # Shard 0 has a damaged cache, and shard 1 a wrong pin. The refusal names the first one.
    cache = Path(refs[0]["path"]).parent / first_cache
    original = cache.read_bytes()
    cache.write_bytes(original + b" ")
    refused([refs[0], refs[1] | dict(path="/absent"), *refs[2:]], "SHA-256 mismatch for .*" + cache.name, "ordered")
    cache.write_bytes(original)


@pytest.fixture
def arm_join(tmp_path, monkeypatch):
    """Two arms with two ranks each. Only the receipt codec and the wire byte census are stand-ins."""
    from prismaquant import commingling_receipt, pact_checkpoint_files

    plan = pinned(tmp_path, "plan.json", dict(tensor_parallel=2))
    topology = pinned(tmp_path, "topology.json", dict(blocks=[dict(module="m")]))
    catalog = pinned(tmp_path, "catalog.json", {})
    evidence, arms = {}, {}
    for arm in ("a", "b"):
        row = dict(purpose="stage2", census=[], trials=[], **{
            k: pinned(tmp_path, f"{arm}-{k}.json", dict(of=arm, kind=k)) for k in ("manifest", "export_binding")})
        evidence |= {f"manifest/{arm}": row["manifest"], f"export/{arm}": row["export_binding"]}
        for rank in range(2):
            census = pinned(tmp_path, f"{arm}-census-{rank}.json", dict(
                arm=arm, rank=rank, operators=dict(k=dict(modules=["m"])), fixed_modules=[], resident_cuda_bytes=100 + rank))
            trials = pinned(tmp_path, f"{arm}-trials-{rank}.json", dict(rows=[dict(order=["m"])], census_sha256=census["sha256"]))
            for kind, ref in (("census", census), ("trials", trials)):
                row[kind].append(ref)
                evidence[f"{kind}/{arm}/rank-{rank}"] = ref
        arms[arm] = row
    output = tmp_path / "joined"
    protocol = pinned(output, "protocol.json", dict(arms=arms))
    pinned(output, "scope.json", {})
    pinned(output, "receipt.pin.json", dict(path="commingling_penalties.json", sha256=pinned(output, "commingling_penalties.json", {})["sha256"]))
    evidence |= dict(producer_catalog=catalog, protocol=protocol)
    receipt = SimpleNamespace(
        scope=SimpleNamespace(profile_sha256=plan["sha256"], tensor_parallel=2, rank_ownership=("rank0", "rank1"),
                              protocol_sha256=protocol["sha256"], phases=dict(decode=1)),
        inventory_basis="resident_tensors", evidence={k: SimpleNamespace(sha256=v["sha256"]) for k, v in evidence.items()},
        resident_bytes_by_rank=lambda *, phase, selected: [100, 101])
    bound = []
    monkeypatch.setattr(commingling_receipt, "load_commingling_penalties", lambda *a, **k: receipt)
    monkeypatch.setattr(jobs, "execution_order", lambda *a: ["m"])
    monkeypatch.setattr(pact_checkpoint_files, "reconcile_wire_bytes", lambda manifest, census: bound.append(
        (manifest["of"], census["arm"], census["rank"])))
    monkeypatch.setattr(controller, "_bind_rank_census", lambda plan, census, export, binding, rank: bound.append(
        (binding["of"], binding["kind"], census["arm"], rank)))
    return SimpleNamespace(request=dict(arms=arms, plan_inputs=plan, topology=topology, catalog=catalog), output=output,
                           bound=bound, receipt=receipt)


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_arm_rank_join_binds_each_document_under_reversed_reads(arm_join, monkeypatch, workers):
    with_workers(monkeypatch, workers)
    read, window = controller._doc, workers
    arms = arm_join.request["arms"]
    # The join reads twelve documents: a manifest, a binding, and a census and trials per rank, for each arm.
    pins = [ref["path"] for row in arms.values() for ref in (
        row["manifest"], row["export_binding"], *(row[k][r] for r in range(2) for k in ("census", "trials")))]
    assert len(pins) == 12
    gate = Reversed(window)

    def reversed_read(ref):
        if ref["path"] in pins[:window]:
            gate(pins.index(ref["path"]))
        return read(ref)

    monkeypatch.setattr(controller, "_doc", reversed_read)
    refs = controller.accept("stage2", arm_join.request, arm_join.output)
    assert refs.keys() == {"receipt", "scope"} and gate.order == list(range(window))[::-1]
    assert arm_join.bound == [entry for arm in "ab" for rank in range(2) for entry in (
        (arm, "export_binding", arm, rank), (arm, arm, rank))]


@pytest.mark.parametrize("fault,error", [("damaged", "SHA-256 mismatch for .*b-census-1"), ("absent", "b-trials-0"),
                                         ("swapped", "wrong measured order or rank"), ("roster", "incomplete rank roster")])
def test_arm_rank_join_refuses_the_same_fault_for_any_worker_count(arm_join, monkeypatch, fault, error):
    row = arm_join.request["arms"]["b"]
    if fault == "damaged":
        Path(row["census"][1]["path"]).write_bytes(b"{}")
    elif fault == "absent":
        Path(row["trials"][0]["path"]).unlink()
    else:
        if fault == "roster":
            row["trials"].pop()
        else:  # Both the request and the evidence name the trials of the other arm.
            row["trials"][1] = arm_join.request["arms"]["a"]["trials"][1]
            arm_join.receipt.evidence["trials/b/rank-1"].sha256 = row["trials"][1]["sha256"]
        (arm_join.output / "protocol.json").unlink()
        protocol = pinned(arm_join.output, "protocol.json", dict(arms=arm_join.request["arms"]))
        receipt = arm_join.receipt
        receipt.scope.protocol_sha256 = receipt.evidence["protocol"].sha256 = protocol["sha256"]
    for workers in (1, 8):
        with_workers(monkeypatch, workers)
        arm_join.bound.clear()
        with pytest.raises((ValueError, OSError), match=error):
            controller.accept("stage2", arm_join.request, arm_join.output)
        assert [e for e in arm_join.bound if e[0] == "a"] == [  # Arm a was bound in full before the refusal in arm b.
            entry for rank in range(2) for entry in (("a", "export_binding", "a", rank), ("a", "a", rank))]


def test_stage1_profiles_still_plan_the_default_hosts():
    layer = LayerCostProfile(1., 1., 1.)
    plan = jobs.plan_shards([layer] * 2, [h.envelope("probe") for h in BUILTIN_FLEET.admitted("probe")], boundary_slot_bytes=1)
    assert {s.host for s in plan.shards} == set(SPARKS)


def test_attempt_requests_publish_once(tmp_path):
    """Two controllers cannot both create one attempt record."""
    path, barrier = tmp_path / "attempt.json", threading.Barrier(2, timeout=HANG)

    def publish(owner):
        barrier.wait()
        try:
            return publish_staged_json(path, dict(owner=owner)) and owner
        except FileExistsError:
            return None

    winner, = filter(None, executor_map(2)(publish, ("a", "b")))
    assert json.loads(path.read_bytes()) == dict(owner=winner)
