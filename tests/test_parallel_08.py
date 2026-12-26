"""Fleet DAG concurrency: host roles, capture groups, bulk status, events, rows and joins.

One CPU and under 256 MiB per test, except the Stage 1 join (1 GiB). At most eight threads. Events, barriers and
injected clocks order the work. A timeout here only bounds a hang.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import functools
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
from prismaquant.dag_protocol import AdmissionHold, DiskUsage, FailureClass, JobSpec, JobState, JobStatus, ResourceReq, SubmissionRecord
from prismaquant.dag_reconciler import ControllerLedger, Reconciler
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_shard_planner import BUILTIN_FLEET, HOST_ROLES, HostEnvelope, LayerCostProfile
from prismaquant.staged_manifest import publish_staged_json
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.test_pact_campaign import GLM_IMAGE, QWEN4_ARCH, QWEN4_IMAGE, QWEN4_PLAN_IMAGE, stage1_bundle  # noqa: F401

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


def held(root, *, numeric_class="sm_86", rate=1.05, image=IMAGE, kernel_sha=None):
    """One role claim. ``eligibility`` writes the evidence file that attests it."""
    return dict(numeric_class=numeric_class, rate=rate, image=image, kernel=kernel_sha or kernel(), evidence=None)


def evidence(host, role, **changes):
    claim = host["qualifications"][role]
    doc = dict(schema="prismaquant.host_evidence.v1", role=role, **{k: host.get(k) for k in (
        "host", "platform", "device", "gpus", "shares_per_gpu", "uma", "device_bytes", "host_bytes")},
        **{k: claim[k] for k in ("numeric_class", "rate", "image", "kernel")})
    if claim["numeric_class"] != host["device"]:
        doc["parity"] = dict(device=claim["numeric_class"], compared=4096, different=0)
    return doc | changes


def trixie(root, **changes):
    """The shape of an encode-only sm_86 card. The numbers are a fixture, not an admission."""
    return dict(host="trixie", platform="x86_64-cuda", device="sm_86", gpus=1, shares_per_gpu=1, cores=4, memory_gib=10,
                device_bytes=9 << 30, host_bytes=9 << 30, uma=False, scratch=["/var/tmp", "ext4"],
                qualifications=dict(encode=held(root))) | changes


def eligibility(root, *hosts, name="eligibility.json", **changes):
    hosts = [host | dict(qualifications={role: claim | dict(evidence=claim["evidence"] or {
        k: v if k == "sha256" else Path(v).name for k, v in pinned(
            root, f"{name}-{host['host']}-{role}-evidence.json", evidence(host, role)).items()})
        if claim.keys() == {"numeric_class", "rate", "image", "kernel", "evidence"} else claim
        for role, claim in host["qualifications"].items()}) for host in hosts]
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
    (tmp_path / "eligibility.json-trixie-encode-evidence.json").write_text('{"changed": 1}')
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
    # Astra P2: an explicit pin cannot send CPU work to a host that holds only GPU roles.
    for name in ("solve", "price", "plan"):
        with pytest.raises(ValueError, match="no CPU job"):
            controller._stage_resources(pinned_profile, name, fleet=fleet)
    encoder_join = dict(resources=dict(output_bytes=1), stages=dict(wire=dict(placement="host:trixie")))
    assert controller._stage_resources(encoder_join, "wire", fleet=fleet).placement == "portable"  # The CPU join stays home.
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
    assert row["placement"] == dict(placement="gpu", allowed_hosts=list(SPARKS))  # The logical row holds generation 1 alone.
    assert plan_row(rows=8192, cols=32768)[1]["eligible"] == {"aarch64-cuda": SPARKS}  # 26 GB do not fit the card.
    bind = controller._bind_eligibility(dict(trixie=ref), jobs.wire_dispatch(
        row.pop("eligible"), row.pop("moe_peak"), jobs.wire_hosts(fleet, ("aarch64-cuda", "x86_64-cuda"), plan, {})))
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


def all_roles(root, **changes):
    capture = held(root, numeric_class="sm_121", kernel_sha="eager")
    return dict(capture=capture, probe=capture) | dict.fromkeys(("encode", "timing", "serving"), held(root, numeric_class="sm_121")) | changes


@pytest.fixture
def body(tmp_path, monkeypatch):
    """A dense and a routed block, through the real ``controller._graph``."""
    from prismaquant import pact_campaign_plan

    topology = pinned(tmp_path, "body-topology.json", dict(blocks=[
        dict(module="moe", members=[f"e{i}" for i in range(4)], layer_index=0, candidate_formats=[["f", "f"]])]))

    def graph(producers, refs=None, until="stage1", rows=512, cols=2048, **docs):
        units = {f"e{i}": dict(expert=i, rows=rows, cols=cols) for i in range(4)}
        environment = dict(capture=dict(image=IMAGE), serving=dict(image=IMAGE))
        if producers:
            environment["producers"] = dict.fromkeys(producers, IMAGE)
        plan = dict(topology_sha256=topology["sha256"], stacks={"moe": {}}, fixed_members={}, tensor_parallel=1,
                    expert_units=units, environment=environment, embedding=dict(formats=["f"], owner="embed", entries=[]))
        monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (deepcopy(plan), controller._doc(topology)))
        execution = dict(resources=dict(output_bytes=1), python="/py") | docs.pop("execution", {})
        if refs:
            execution["host_eligibility"] = refs
        draw = dict(wire=dict(experts_per_shard=4), stage1=dict(experts_per_shard=4)) | docs.pop("draw", {})
        run = controller._graph(dict(plan={}, draw=draw, execution=execution) | docs, tmp_path / "out", until)
        run.outputs = dict(plan=dict(plan_inputs=dict(path="/plan", sha256=codec.sha256(plan)), topology=topology),
                           capture=dict(hessian_reference=dict(path="/fit", sha256="2" * 64)))
        return run

    return graph


WIRE, STAGE1 = "wire[wire-moe-0-4]", "stage1[b2-moe-0-4]"


def test_a_wire_row_never_reaches_an_added_host_that_is_too_small(tmp_path, body):
    """Astra R2 P1-1: with one producer platform the planner's memory check was lost, and the role alone chose the host."""
    small = eligibility(tmp_path, spark3(tmp_path, **all_roles(tmp_path)) | dict(device_bytes=16 << 30), name="small.json")
    large = eligibility(tmp_path, spark3(tmp_path, **all_roles(tmp_path)), name="large.json")
    memory = {WIRE: dict(memory_gib=16)}
    for producers in (("aarch64-cuda",), ("aarch64-cuda", "x86_64-rocm")):
        hosts, keys = {}, set()
        for name, refs in (("none", None), ("small", small), ("large", large)):
            graph = body(producers, refs, execution=dict(stages=deepcopy(memory)), rows=8192, cols=32768)  # 25 GiB
            capacity = adapter.fleet_capacity(pio.host_fleet(tmp_path, refs))
            hosts[name] = set(adapter.eligible_hosts_for(graph.nodes[WIRE].resource_req, capacity))
            keys.add(bind_rows(graph)[0].spec.node_key)
        assert hosts == dict(none={*SPARKS}, small={*SPARKS}, large={*SPARKS, "spark3"}) and len(keys) == 1
        with pytest.raises(ValueError, match="no worker"):
            body(producers, small, execution=dict(stages={WIRE: memory[WIRE] | dict(placement="host:spark3")}), rows=8192, cols=32768)


def bind_rows(graph):
    bound = {}
    for name in ("plan", "capture", WIRE):
        bound[name] = graph.bind(name, bound, graph.outputs)
    accepted = graph.outputs | {WIRE: {"shard/moe-0-4": dict(path="/w", sha256="1" * 64)}}
    return bound[WIRE], graph.bind(STAGE1, bound, accepted)


@pytest.mark.parametrize("producers", [("aarch64-cuda", "x86_64-rocm"), ("aarch64-cuda",), ()])
def test_an_appended_host_changes_no_node_key_and_no_saved_attempt(tmp_path, body, producers):
    """Neon P0-1 and Astra P2, through the real graph: generation 1, then spark3, then spark4 and a second Radeon."""
    encoder = spark3(tmp_path, **all_roles(tmp_path))
    radeon = trixie(tmp_path, host="radeon", platform="x86_64-rocm", device="gfx1201", scratch=["/tmp", "tmpfs"],
                    qualifications=dict(encode=held(tmp_path, numeric_class="gfx1201")))
    second = eligibility(tmp_path, encoder, name="g2.json")
    third = eligibility(tmp_path, encoder | dict(host="spark4"), radeon, name="g3.json", generation=3)
    graphs = [body(producers, refs) for refs in (None, second, [second, third])]
    rows_ = [bind_rows(g) for g in graphs]
    for wire, stage1 in rows_[1:]:
        assert (wire.spec.node_key, wire.request) == (rows_[0][0].spec.node_key, rows_[0][0].request)
        assert (stage1.spec.node_key, stage1.request) == (rows_[0][1].spec.node_key, rows_[0][1].request)
    # The generation 1 bytes are those of the release before host documents, so its accepted wires stay valid too.
    row = rows_[0][0].request["spec"]["row"]
    assert row == dict(name="wire-moe-0-4", inputs=dict(block="moe", start=0, end=4)) | (
        dict(placement=dict(placement="gpu", allowed_hosts=[*SPARKS, "celestia"])) if len(producers) == 2 else
        dict(platform="aarch64-cuda", placement=pio.SPARK_PLACEMENT))
    # Only the scheduling data grows.
    capacity = adapter.fleet_capacity(pio.host_fleet(tmp_path, [second, third]))
    assert {"spark3", "spark4"} <= set(adapter.eligible_hosts_for(graphs[2].nodes[WIRE].resource_req, capacity))
    # An attempt on a built-in host repeats its bytes in every generation. One on an added host binds only that host.
    first, _, last = ((g.nodes[WIRE], w) for g, (w, _) in zip(graphs, rows_))
    assert last[1].on_hosts(last[0], 1, ("sparky",)).request == first[1].on_hosts(first[0], 1, ("sparky",)).request
    spec = last[1].on_hosts(last[0], 1, ("spark3",)).request["spec"]
    assert (spec["host_eligibility"], spec["qualified_host"], spec["row"]["placement"]["allowed_hosts"]) == (second, "spark3", ["spark3"])
    assert "spark4" not in codec.text(spec)


def test_an_added_host_joins_every_stage_of_its_roles_and_explicit_pins_hold(tmp_path, body):
    """Neon P1-2: the generation 1 list leaked into these stages, and an explicit pin was overwritten."""
    ref = eligibility(tmp_path, spark3(tmp_path, **all_roles(tmp_path)))
    capacity = adapter.fleet_capacity(pio.host_fleet(tmp_path, ref))
    docs = dict(measurement=dict(canary="base", arms={"base": {}}, export=dict(device="cuda")),
                draw={"wire-embedding": dict(measurement=dict(device="cuda"))})

    def nodes(**stages):
        return body((), ref, until="stage2", execution=dict(stages=stages), **deepcopy(docs)).nodes

    names = ("capture", WIRE, STAGE1, "wire-embedding", "export-arm[base]", "measure[base]")
    for name in names:
        assert set(adapter.eligible_hosts_for(nodes()[name].resource_req, capacity)) == {*SPARKS, "spark3"}, name
        for host in ("spark3", "sparky"):
            req = nodes(**{name: dict(placement=f"host:{host}")})[name].resource_req
            assert adapter.eligible_hosts_for(req, capacity) == (host,), name
        with pytest.raises(ValueError, match="differs from eligible workers|no worker"):
            nodes(**{name: dict(placement="host:celestia")})
    # A stage-wide pin to a CPU host places the join. The rows keep their own hosts.
    joined = nodes(wire=dict(placement="host:dl380g10"))
    assert joined["wire"].resource_req.placement == "host:dl380g10"
    assert set(adapter.eligible_hosts_for(joined[WIRE].resource_req, capacity)) == {*SPARKS, "spark3"}
    # Generation 1 honors an explicit pin also, and it still knows no added host.
    pin = dict(stages={STAGE1: dict(placement="host:sparky")})
    assert body((), execution=pin).nodes[STAGE1].resource_req.placement == "host:sparky"
    with pytest.raises(ValueError, match="no worker"):
        body((), execution=dict(stages={STAGE1: dict(placement="host:spark3")}))
    # A planned Stage 1 row keeps the host that its plan sized. A pool that holds the host agrees, another host refuses.
    profile = dict(resources=dict(output_bytes=1), stages=dict(stage1=dict(placement="aarch64")))
    planned = lambda: controller._stage_resources(profile, "stage1[x]", "host:sparky", ["sparky"])
    assert planned().placement == "host:sparky"
    profile["stages"]["stage1"]["placement"] = "host:sparklina"
    with pytest.raises(ValueError, match="excludes its planned host sparky"):
        planned()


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


@pytest.fixture
def container(tmp_path, monkeypatch):
    """A container on an added host. ``start`` sets its host, its launcher command and its one mounted document."""
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(pio, "SPARK_HOST_FILE", root / "flux-hostname")
    monkeypatch.setattr(pio.socket, "gethostname", lambda: "container")
    checked = []
    monkeypatch.setattr(pio, "readonly_files", checked.extend)

    def start(host, operation=None, role=None, ref=None, *, digest=None):
        for path in root.iterdir():
            path.unlink()
        pio.SPARK_HOST_FILE.write_text(host + "\n")
        monkeypatch.setattr(pio.sys, "orig_argv", ["python3", "-m", "prismaquant.pact_campaign", operation, "spec", "out"]
                            if operation else ["python3", "-m", "pytest"])
        if ref:
            pio.host_eligibility_file(role, digest or ref["sha256"]).write_bytes(Path(ref["path"]).read_bytes())

    return SimpleNamespace(start=start, checked=checked, root=root)


def test_container_admits_only_the_role_of_its_operation(tmp_path, container, monkeypatch):
    """Astra P1-3: an encode-only host with its own document must fail every Stage 2 and Stage 4 check."""
    refused = pytest.raises(ValueError, match="require a Spark")
    encode = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121")))
    container.start("spark3", "wire-mtp", "encode", encode)
    pio.require_spark_host()
    pio.require_worker_host(dict(pio.WIRE_PLACEMENT["aarch64-cuda"]))  # A copied placement decides like the original.
    assert pio.host_eligibility_file("encode", encode["sha256"]) in container.checked
    for operation in ("stage2", "stage4", "stage1", "capture-hessians", "capture-routes", "unknown", None):
        container.start("spark3", operation, "encode", encode)
        with refused:
            pio.require_spark_host()
    container.start("spark3", "stage4", "serving", encode)  # The document has no such role.
    with refused:
        pio.require_spark_host()
    container.start("spark3", "wire-mtp", "encode", encode, digest="0" * 64)  # Another document than the launcher bound.
    with refused:
        pio.require_spark_host()
    both = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121"),
                                        serving=held(tmp_path, numeric_class="sm_121")), name="both.json")
    container.start("spark3", "wire-mtp", "encode", both)
    pio.host_eligibility_file("serving", both["sha256"]).write_bytes(Path(both["path"]).read_bytes())
    with refused:  # Two mounted roles are ambiguous.
        pio.require_spark_host()
    container.start("spark3", "stage4", "serving", both)
    pio.require_spark_host()
    monkeypatch.setenv("PACT_IMAGE_DIGEST", IMAGE.partition("@")[2])
    pio.require_spark_host()
    monkeypatch.setenv("PACT_IMAGE_DIGEST", OTHER.partition("@")[2])
    with refused:  # The container runs another image than the qualified one.
        pio.require_spark_host()
    container.start("spark3")
    with refused:
        pio.require_spark_host()
    container.start("sparky")
    pio.require_spark_host()  # A built-in Spark needs no document.


@pytest.mark.parametrize("stage", ["capture-hessians", "stage1", "capture-routes", "stage2", "stage4"])
def test_each_real_command_of_a_gpu_stage_names_its_operation(tmp_path, container, monkeypatch, stage):
    """Neon R2-P1-1: the launcher's ``-B`` and the runtime child of three stages lost the operation, so no added host ran."""
    from tests.container_admission import ADMISSION
    from tools import pact_runtime_measure, tessera_campaign_container as runner

    ref = eligibility(tmp_path, spark3(tmp_path, **all_roles(tmp_path)))
    monkeypatch.setitem(runner._spec_contract, "validate_pact_mounts", lambda *_args, **_kwargs: None)
    launch = dict(container=dict(image=IMAGE, mounts=[]), env={}, pact_stage=stage, checkout_mount=dict(
        source=ADMISSION["source"]["checkout"], target="/workspace", readonly=True, commit=ADMISSION["source"]["commit"]))
    argv = runner.podman_command(launch, ["python3", "-m", "prismaquant.pact_campaign", stage, "spec", "out"], cwd=ADMISSION["source"]["checkout"],
                                 image_id="sha256:" + "a" * 64, admission=ADMISSION, cidfile=tmp_path / "cid", pact_kernel_cache_dir=tmp_path)
    commands = [argv[argv.index("sha256:" + "a" * 64) + 1:]]
    assert ("-B" in commands[0]) is (stage in ("stage1", "capture-hessians"))
    if stage in ("capture-routes", "stage2", "stage4"):
        def child(argv, **_kwargs):
            commands.append(argv)
            return subprocess.CompletedProcess(argv, 1)
        monkeypatch.setattr(subprocess, "run", child)
        with pytest.raises(ValueError, match="exited 1"):
            pio.runtime_command(["-m", pact_runtime_measure.__name__, stage], {})
    assert len(commands) == (2 if stage in ("capture-routes", "stage2", "stage4") else 1)
    for command in commands:
        container.start("spark3", None, pio.HOST_ROLE[stage], ref)
        monkeypatch.setattr(pio.sys, "orig_argv", command)
        assert pio.container_operation() == stage
        pio.require_spark_host()
    for other in (["python3", "-m", "tools.pact_runtime_measure", "wire-mtp"], ["python3", "-m", "tools.other", stage],
                  ["python3", "-B", "-B", "-m", "prismaquant.pact_campaign", stage, "s", "o"], ["python3", "-c", "x", stage]):
        monkeypatch.setattr(pio.sys, "orig_argv", other)
        assert pio.container_operation() is None


def test_an_x86_encoder_passes_the_wire_check_of_its_own_platform(tmp_path, container, monkeypatch):
    """Neon P1-1: no AArch64 rule and no object identity decides for an added x86_64-cuda encoder."""
    ref = eligibility(tmp_path, trixie(tmp_path))
    container.start("trixie", "wire-shard", "encode", ref)
    pio.require_wire_host("x86_64-cuda")
    from prismaquant import pact_campaign_wire as wire
    env = dict(producers={"x86_64-cuda": IMAGE}, serving=dict(image=IMAGE))
    def reached_environment(*args):
        raise RuntimeError("checking producer image")
    monkeypatch.setattr(wire, "measured_environment", reached_environment)
    with pytest.raises(RuntimeError, match="checking producer image"):
        wire._wire_provenance(dict(environment=env), dict(environment=env, producer_platform="x86_64-cuda"))
    for platform, reason in (("aarch64-cuda", "require a Spark"), ("x86_64-rocm", "gfx1201")):
        with pytest.raises(ValueError, match=reason):
            pio.require_wire_host(platform)
        with pytest.raises(ValueError, match=reason):
            pio.require_worker_host(pio.WIRE_PLACEMENT[platform])
    container.start("celestia")
    pio.require_wire_host("x86_64-rocm")
    with pytest.raises(ValueError, match="x86_64-cuda producer"):
        wire._wire_provenance(dict(environment=env), dict(environment=env, producer_platform="x86_64-cuda"))
    with pytest.raises(ValueError, match="x86_64-cuda producer"):
        pio.require_wire_host("x86_64-cuda")
    capture = eligibility(tmp_path, trixie(tmp_path, qualifications=dict(capture=held(tmp_path, numeric_class="sm_121"))), name="c.json")
    container.start("trixie", "capture-hessians", "capture", capture)
    pio.require_spark_host()


def test_a_document_must_state_its_shares_and_a_consistent_host(tmp_path):
    """Astra P1-4, Fable P2-4 and Neon P2-3."""
    good = spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121"))
    names = iter(range(99))

    def refused(change, error, drop=()):
        host = {k: v for k, v in (good | change).items() if k not in drop}
        with pytest.raises(ValueError, match=error):
            pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"bad-{next(names)}.json"))

    refused({}, "incomplete or unknown", drop=("shares_per_gpu",))  # A silent default reserved one of four shares.
    refused({}, "needs shared_memory_gib", drop=("shared_memory_gib",))
    for key in ("gpus", "cores", "memory_gib", "shares_per_gpu", "shared_memory_gib"):
        for bad in (0, -5, True, 1.5):
            refused({key: bad}, key)
    for bad in ("", "aarch64", "aarch64-metal"):
        refused(dict(platform=bad), "platform")
    refused(dict(device="gfx1201"), "device")
    refused(dict(exclusive_pools="gb10"), "exclusive_pools must be a list")
    for bad in ("ab", ["/tmp"], ["tmp", "ext4"], ["/tmp/..", "ext4"]):
        refused(dict(scratch=bad), "scratch")


def test_evidence_attests_every_claim(tmp_path):
    """Astra P1-5 and Fable P2-4: ``{}`` and an unrelated file admitted any claim."""
    host = spark3(tmp_path, timing=held(tmp_path, numeric_class="sm_121"))
    names = iter(range(99))

    def admit(doc, host=host, base=tmp_path):
        ref = pinned(base, f"evidence-{next(names)}.json", doc)
        claim = host["qualifications"]["timing"] | dict(evidence=dict(path=os.path.relpath(ref["path"], tmp_path), sha256=ref["sha256"]))
        return pio.host_fleet(tmp_path, eligibility(tmp_path, host | dict(qualifications=dict(timing=claim)), name=f"doc-{next(names)}.json"))

    whole = evidence(host, "timing")
    assert "spark3" in admit(whole | dict(raw_rates=[1.0, 1.1]))
    for bad in ({}, [], dict(schema="v0")):
        with pytest.raises(ValueError, match="timing evidence"):
            admit(bad)
    for key in whole:
        for doc in ({k: v for k, v in whole.items() if k != key}, whole | {key: "other"}):
            with pytest.raises(ValueError, match=f"does not attest {key}"):
                admit(doc)
    with pytest.raises(ValueError, match="does not attest shares_per_gpu"):
        admit(whole | dict(shares_per_gpu=4.0))
    # Another device joins a numeric class only with an exact parity count.
    other = host | dict(device="sm_86")
    attested = evidence(other, "timing")
    assert "spark3" in admit(attested, other)
    for parity in (None, {}, dict(device="sm_120", compared=1, different=0), dict(device="sm_121", compared=1, different=1),
                   dict(device="sm_121", compared=0, different=0), dict(device="sm_121", compared=1, different=False)):
        with pytest.raises(ValueError, match="parity|different|compared"):
            admit(attested | dict(parity=parity), other)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside the directory"):
        admit(whole, base=outside)


def test_a_request_must_fit_the_measured_memory(tmp_path):
    """Astra P1-5: one usable byte with 108 GiB of scheduler memory passed a 24 GiB request."""
    needs, names = dict(image=IMAGE, kernel=kernel()), iter(range(99))

    def hosts(host, **request):
        fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"memory-{next(names)}.json"))
        req = controller._stage_resources(dict(resources=dict(output_bytes=1) | request), "stage4[a]", fleet=fleet, needs=needs)
        return set(adapter.eligible_hosts_for(req, adapter.fleet_capacity(fleet)))

    claim = dict(serving=held(tmp_path, numeric_class="sm_121"))
    unified = spark3(tmp_path, **claim)
    for size, admitted in ((24 << 30, True), ((24 << 30) - 1, False), (1, False)):
        assert ("spark3" in hosts(unified | dict(device_bytes=size), memory_gib=24)) is admitted
    assert "spark3" not in hosts(unified | dict(device_bytes=100 << 30), memory_gib=24, device_memory_gib=101)
    with pytest.raises(ValueError, match="spark3 has too little measured memory"):
        hosts(unified | dict(device_bytes=1), memory_gib=24, placement="host:spark3")
    # Host memory and scheduler memory cannot stand for the memory of a discrete device.
    card = trixie(tmp_path, qualifications=claim)
    for request, admitted in ((dict(device_memory_gib=9), True), (dict(device_memory_gib=10), False), ({}, False),
                              (dict(device_memory_gib=9, memory_gib=10), False)):
        assert ("trixie" in hosts(card, **dict(memory_gib=9) | request)) is admitted, request


@pytest.fixture
def launch(tmp_path, campaign_checkout, put, monkeypatch):  # noqa: F811
    """Emit the one real job row of an operation with ``jobs.jobs``. Return its image and its mounts by target."""
    topology = put("jobs-topology", dict(blocks=[dict(module="q", members=["q"], layer_index=0, candidate_formats=[["f", "f"]])]))
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    names = iter(range(99))

    def run(stage, serving=QWEN4_PLAN_IMAGE, override=None, *, producers=None, row=None, **spec):
        environment = dict(capture=dict(image=GLM_IMAGE), serving=dict(image=serving, packages={}))
        if producers:
            environment["producers"] = producers
        plan = dict(model=str(tmp_path / "model"), config_sha256=config["sha256"], topology_sha256=topology["sha256"], tensor_parallel=1,
                    stacks={}, fixed_members={}, shared_files={}, architectures=[QWEN4_ARCH], environment=environment,
                    mtp_plan=dict(members={}, formats={}))
        number = next(names)
        spec = dict(stage=stage, work_dir=str(tmp_path / f"work-{number}"), measurement={}, topology=topology,
                    plan_inputs=pinned(tmp_path, f"jobs-plan-{number}.json", plan)) | spec
        if override:
            spec["environment"] = pinned(tmp_path, f"jobs-env-{number}.json", environment | dict(serving=dict(image=override, packages={})))
        if stage in ("stage2", "stage4"):
            spec["arms"] = dict(a=dict(checkpoint=str(tmp_path / "model")))
        monkeypatch.setattr(controller.socket, "gethostname", lambda: spec.get("qualified_host", "sparky"))
        controller._check_worker_inputs({"wire-shard": "wire"}.get(stage, stage), dict(spec) | (dict(row=row) if row else {}))
        out = tmp_path / f"jobs-{number}"
        jobs.jobs(spec, tmp_path, out, out, shard_row=row)
        job, = json.loads((out / "jobs.json").read_bytes())
        container = json.loads(job["argv"][job["argv"].index("--spec") + 1])["container"]
        return SimpleNamespace(image=container["image"], mounts={m["target"]: m for m in container["mounts"]}, plan=plan, spec=spec, job=job)

    return run


def test_a_host_qualifies_for_the_final_image_of_its_operation(tmp_path, launch):
    """Astra P1-2: Stage 4 launched an upgraded image on a host that was measured with the plan image."""
    @functools.cache
    def document(image, role):
        return dict(qualified_host="spark3", host_eligibility=eligibility(tmp_path, spark3(tmp_path, **{
            role: held(tmp_path, image=image, numeric_class="sm_121")}), name=f"{image[-8:]}-{role}.json"))

    old, new = (document(image, "serving") for image in (QWEN4_PLAN_IMAGE, QWEN4_IMAGE))
    assert launch("stage4", QWEN4_IMAGE, **new).image == QWEN4_IMAGE
    upgraded = launch("stage4", override=QWEN4_IMAGE, **new)
    assert upgraded.image == QWEN4_IMAGE
    target = str(pio.host_eligibility_file("serving", new["host_eligibility"]["sha256"]))
    assert upgraded.mounts[target] == dict(source=new["host_eligibility"]["path"], target=target, readonly=True)
    for spec in (dict(override=QWEN4_IMAGE, **old), new):
        with pytest.raises(ValueError, match="spark3 is not qualified for serving.*another image"):
            launch("stage4", **spec)
    # wire-mtp runs the serving image, although its platform also has a producer image. Only wire-shard runs the latter.
    producers = {"aarch64-cuda": GLM_IMAGE}
    row = dict(name="wire-q-0-1", inputs=dict(block="q", start=0, end=1), platform="aarch64-cuda", placement=pio.SPARK_PLACEMENT)
    assert launch("wire-mtp", QWEN4_IMAGE, producers=producers, **document(QWEN4_IMAGE, "encode")).image == QWEN4_IMAGE
    assert launch("wire-shard", QWEN4_IMAGE, producers=producers, row=row, experts_per_shard=1, **document(GLM_IMAGE, "encode")).image == GLM_IMAGE
    with pytest.raises(ValueError, match="another image"):
        launch("wire-mtp", QWEN4_IMAGE, producers=producers, **document(GLM_IMAGE, "encode"))
    with pytest.raises(ValueError, match="another image"):
        launch("wire-shard", QWEN4_IMAGE, producers=producers, row=row, experts_per_shard=1, **document(QWEN4_IMAGE, "encode"))
    # The controller resolves the same image from the recipe section of the stage.
    env = pinned(tmp_path, "controller-env.json", dict(serving=dict(image=QWEN4_IMAGE)))
    plan = upgraded.plan
    docs = dict(selection=dict(stage4=dict(environment=env)), measurement=dict(export=dict(environment=env), measure={}), draw={})
    for stage, image in (("stage4", QWEN4_IMAGE), ("export-arm", QWEN4_IMAGE), ("measure", QWEN4_PLAN_IMAGE),
                         ("wire-mtp", QWEN4_PLAN_IMAGE), ("capture", GLM_IMAGE), ("stage1", GLM_IMAGE)):
        assert pio.effective_image(plan, controller._launch_options(docs, stage), stage) == image, stage


def test_an_added_x86_host_gets_x86_engines(tmp_path, launch, monkeypatch):
    """Neon P1-1: an x86_64 container received the AArch64 engines, and a Stage 1 row the AArch64 platform."""
    claim = held(tmp_path, numeric_class="sm_121", image=GLM_IMAGE, kernel_sha="eager")
    ref = eligibility(tmp_path, trixie(tmp_path, qualifications=dict(capture=claim, probe=claim)))
    def engines(run):
        return {arch for arch in ("aarch64", "x86_64") if any(f"/rust-bins/{arch}/" in target for target in run.mounts)}

    draw = dict(measurement=dict(fit_ids=token_file(tmp_path, "fit", 16)))
    assert engines(launch("capture-hessians", **draw)) == {"aarch64"}
    added = launch("capture-hessians", host_eligibility=ref, qualified_host="trixie", **draw)
    assert engines(added) == {"x86_64"} and (added.job["placement"], added.job["allowed_hosts"]) == ("host:trixie", ["trixie"])
    # The binding gives an unplanned Stage 1 row the platform of its chosen host. A planned row has it from the start.
    row = dict(name="b2-q-0-1", inputs=dict(block="q", start=0, end=1), platform="aarch64-cuda", placement=pio.SPARK_PLACEMENT)
    bind = controller._bind_eligibility(dict(trixie=ref), None, dict(trixie="x86_64-cuda"))
    bound = bind(dict(spec=dict(row=deepcopy(row))), ("trixie",))["spec"]
    assert (bound["row"]["platform"], bound["row"]["placement"]["placement"], bound["qualified_host"]) == ("x86_64-cuda", "host:trixie", "trixie")
    assert bind(dict(spec=dict(row=deepcopy(row))), ("sparky",)) == dict(spec=dict(row=row))
    profile = pinned(tmp_path, "x86-profile.json", dict(plan_inputs_sha256="0" * 64, boundary_slot_bytes=1, layers=[
        dict(forward_s=1, reverse_s=1, score_s=1)], hosts=[dict(name="trixie", device_bytes=9 << 30, host_bytes=9 << 30, uma=False)]))
    plan = dict(stacks={}, fixed_members={}, expert_units={}, topology_sha256="0" * 64, environment=dict(capture=dict(image=GLM_IMAGE)))
    planned, = jobs.shard_rows(dict(stage="stage1", plan_inputs=dict(sha256="0" * 64), topology=dict(sha256="0" * 64), measurement={},
                                    stage1_planning=profile, experts_per_shard=1), tmp_path, plan, dict(blocks=[dict(
        module="layers.0.x", members=["u"], layer_index=0, candidate_formats=[["f", "f"]])]), scheduled=True, fleet=pio.host_fleet(tmp_path, ref))
    assert (planned["platform"], planned["placement"]["placement"]) == ("x86_64-cuda", "host:trixie")
    with pytest.raises(ValueError, match="not the qualified host"):
        monkeypatch.setattr(controller.socket, "gethostname", lambda: "sparky")
        controller._check_worker_inputs("capture", dict(host_eligibility=ref, qualified_host="trixie"))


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
    host = spark3(tmp_path, probe=held(tmp_path, numeric_class="sm_121", kernel_sha="eager")) | dict(host_bytes=50 << 30)
    limited = pio.host_fleet(tmp_path, eligibility(tmp_path, host, name="limited.json"))
    assert bundles(fleet=limited, device_bytes=100 << 30, host_bytes=50 << 30)[0][2].host == "spark3"
    for claim in ({}, dict(host_bytes=0), dict(host_bytes=(50 << 30) + 1)):
        with pytest.raises(ValueError, match="measured memory"):
            bundles(fleet=limited, device_bytes=100 << 30, **claim)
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
        if args == ["kvs", "get", "resource.R"]:
            return subprocess.CompletedProcess(args, 0, json.dumps(dict(version=1, execution=dict(
                nodelist=["dl380g10", "spark3", "trixie"], R_lite=[dict(rank="0", children=dict(core="0-39")), dict(
                    rank="1", children=dict(core="0-9", gpu="0-3")), dict(rank="2", children=dict(core="4-7", gpu="0"))]))), "")
        if args[0] == "hostlist":
            return subprocess.CompletedProcess(args, 0, args[-1].replace(",", " "), "")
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
    assert saved["gpu_lock"] is True and flux.scheduled_gpu_shares("trixie") == 1
    for bad in (dict(gpu_lock=True), dict(gpu_lock=1, scratch=("/t", "xfs"))):
        with pytest.raises(ValueError, match="gpu_lock"):
            flux.FluxResources(1, 1, 1, 60, "host:x", **bad)
    for placement, nodes, scratch in (("portable", 1, ("/t", "xfs")), ("host:sparky", 1, ("/t", "xfs")), ("host:a,b", 2, ("/t", "xfs")),
                                      ("host:x", 1, ("t", "xfs")), ("host:x", 1, ("/t/..", "xfs")), ("host:x", 1, ("/t", "x f")),
                                      ("host:x;y", 1, ("/t", "xfs")), ("host:x", 1, None)):
        with pytest.raises(ValueError):
            flux.FluxResources(1, 1, 0, 60, placement, nodes, scratch)


def test_concurrent_shares_of_an_added_host_hold_no_common_lock(native, tmp_path):
    """Neon P1-5: only a host with one GPU share needs the host lock."""
    for gpus, shares, locked in ((1, 1, True), (1, 4, False), (2, 1, False)):
        host = spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121")) | dict(gpus=gpus, shares_per_gpu=shares)
        fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"lock-{gpus}-{shares}.json"))
        backend = adapter.FluxBackend(tmp_path / "source", tmp_path / f"records-{gpus}-{shares}", fleet=fleet)
        task = JobSpec("a" * 64, ("encode",), ResourceReq(cores=2, memory_gib=16, gpus=1, placement="host:spark3"), operation="wire")
        record = backend.submit(task, after=())
        args = native.calls[-1]
        assert ("/tmp/spark3_gpu.lock" in args) is locked and f";gpu={shares}]" in next(a for a in args if "shape" in a)
        backend.validate_record(task, record, ())


def test_preflight_compares_the_declared_shares_with_the_scheduler(native, tmp_path, monkeypatch):
    """Astra P1-4: an exclusive lease must reserve every share that Flux can give to another job."""
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: (
        (saved.record_dir / "stdout").write_text("spark3 /py"), flux.ExecutionResult("succeeded", saved.job_id, saved.record_dir, 0))[1])
    for shares in (4, 1):
        host = spark3(tmp_path, serving=held(tmp_path, numeric_class="sm_121")) | dict(shares_per_gpu=shares)
        fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"shares-{shares}.json"))
        backend = adapter.FluxBackend(tmp_path / "source", tmp_path / "records", fleet=fleet)
        if shares == 4:
            assert backend.check_worker("spark3", ("x",)) == "spark3 /py"
            req = controller._stage_resources(dict(resources=dict(output_bytes=1, exclusive="gb10", placement="host:spark3")),
                                              "stage4[a]", fleet=fleet, needs=dict(image=IMAGE, kernel=kernel()))
            assert backend._settings(JobSpec("c" * 64, ("x",), req), (), ("spark3",))["resources"].gpus == 4
        else:
            with pytest.raises(ValueError, match="spark3 has 4 GPU shares in the scheduler.*states 1 x 1"):
                backend.check_worker("spark3", ("x",))
    assert len(native.calls) == 1
    with pytest.raises(ValueError, match="not in the live Flux R"):
        flux.scheduled_gpu_shares("absent")


def test_a_cached_import_does_not_hide_the_shares_of_the_next_campaign(native, tmp_path, monkeypatch):
    """Astra R2 P1-2: two campaigns of one process, and only the first one declares the shares of the scheduler."""
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: (
        (saved.record_dir / "stdout").write_text("spark3 /py"), flux.ExecutionResult("succeeded", saved.job_id, saved.record_dir, 0))[1])
    verified, graph = {}, preflight_graph(["spark3"])
    for shares in (4, 1):
        host = spark3(tmp_path, serving=held(tmp_path, numeric_class="sm_121")) | dict(shares_per_gpu=shares)
        fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, host, name=f"next-{shares}.json"))
        backend = adapter.FluxBackend(tmp_path / "source", tmp_path / "records", fleet=fleet)
        run = lambda: controller._preflight(graph, dict(execution=dict(python="/py")), backend, verified)
        if shares == 4:
            run(), run()
        else:
            with pytest.raises(ValueError, match="spark3 has 4 GPU shares in the scheduler.*states 1 x 1"):
                run()
    assert len(native.calls) == 1  # The import itself stays cached.


def test_shares_and_ranks_follow_the_joined_rows_of_the_scheduler(native, monkeypatch):
    """Neon R2-P1-2: ``flux R append`` joins equal ranks, so the rows are not in the order of the nodelist."""
    execution = dict(nodelist=["dl380g10,sparky,sparklina,celestia,trixie,spark3"], R_lite=[
        dict(rank="0", children=dict(core="0-39")), dict(rank="1-2,5", children=dict(core="0-9", gpu="0-3")),
        dict(rank="3-4", children=dict(core="0-5", gpu="0"))])
    model = dict(version=1, execution=execution)
    monkeypatch.setattr(flux, "_flux_run", lambda args, **_: subprocess.CompletedProcess(
        args, 0, args[-1].replace(",", " ") if args[0] == "hostlist" else json.dumps(model), ""))
    names = execution["nodelist"][0].split(",")
    assert [flux.scheduled_gpu_shares(h) for h in names] == [0, 4, 4, 1, 1, 4]
    for rank, host in enumerate(names):
        scratch = None if host in (*flux._HOSTS, *flux._NAMED_HOSTS) else ("/tmp", "ext4")
        assert flux._eligible_ranks(model, flux.FluxResources(1, 1, 0, 60, f"host:{host}", scratch=scratch), "local:///x") == {rank}


@pytest.mark.parametrize("make", [list, tuple, iter])
def test_a_dependency_survives_any_iterable(native, tmp_path, make):
    """Astra R2 P1-3: the first reader of an iterator took the only dependency."""
    resources = flux.FluxResources(1, 1, 0, 60)
    submit = lambda name, afterok: flux.submit_job(["x"], checkout=tmp_path / "source", record_dir=tmp_path / name, resources=resources, afterok=afterok)
    saved = submit("consumer", make(["101"]))
    assert "--dependency=afterok:101" in native.calls[-1]
    assert json.loads((saved.record_dir / "launch.json").read_bytes())["afterok"] == ["101"]
    flux.validate_launch(saved, argv=["x"], source=flux._source_identity(None), resources=resources, afterok=make(["101"]))
    producer = submit("producer", ())
    assert flux._producer_ids(make([producer, "101"])) == [producer.job_id, "101"]
    with pytest.raises(ValueError):
        submit("invalid", make(["101", "not an id"]))
    path = producer.record_dir / "launch.json"
    held_profile = flux._saved_launch
    try:
        flux._saved_launch = lambda s: held_profile(s) | dict(profile=held_profile(s)["profile"] | dict(broker_starttime="41"))
        with pytest.raises(RuntimeError, match="another instance than its consumer"):
            submit("foreign", make([producer]))
    finally:
        flux._saved_launch = held_profile
    assert path.exists() and len(native.calls) == 2


def test_unified_memory_is_a_property_of_the_host():
    """Integrator note 4: the ``gb10`` pool stood for unified memory."""
    from prismaquant.dag_protocol import HostCapacity, placement_hosts_for

    hosts = dict(new=HostCapacity("new", "aarch64-cuda", "aarch64", 1, 8, 64, uma=True), card=HostCapacity("card", "x86_64-cuda", "x86_64", 1, 8, 64))
    assert placement_hosts_for(ResourceReq(gpus=1, placement="unified-memory"), hosts) == ("new",)
    assert [h for h, c in adapter.fleet_capacity(BUILTIN_FLEET).items() if c.uma] == list(SPARKS)
    with pytest.raises(ValueError, match="uma"):
        HostCapacity("x", "x86_64", "x86_64", 0, 1, 1, uma=1)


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
[[ $1 == job && $2 == wait-event && $3 == --format=json && $6 == clean && $FLUX_URI == local:///test ]] || exit 9
echo "$5 $$" >> {tmp_path}/started
case $5 in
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
    publisher = threading.Thread(target=lambda: watcher.event.write_text('{"timestamp":1.5,"name":"clean"}\n'))  # Opens only when job 101 is watched.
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


def test_output_without_a_clean_event_is_no_wake(native, watcher):
    """Fable probe F2: a notice on stdout woke the controller at once, with no job ended."""
    def publish():
        with watcher.event.open("w") as stream:
            stream.write("flux: a notice\n")

    publisher = threading.Thread(target=publish)
    publisher.start()
    assert flux.wait_any(watcher.saved[:2], HANG) is False  # Both watchers ended, and neither printed the event.
    publisher.join(HANG)
    assert reaped(watcher, 2)


def test_a_stuck_watcher_is_killed_within_a_bound(monkeypatch):
    """Astra P2 and Neon P2-4: the clock is a stand-in, so no test waits."""
    clock, log = [0.0], []

    class Watch:
        def __init__(self, name, ends):
            self.name, self.ends = name, ends

        def terminate(self):
            log.append((self.name, "TERM"))

        def kill(self):
            log.append((self.name, "KILL"))

        def wait(self, timeout=None):
            assert timeout is not None and timeout <= 5
            if (self.name, self.ends) in log:
                return 0
            clock[0] += timeout
            raise subprocess.TimeoutExpired("flux", timeout)

    monkeypatch.setattr(flux, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    flux._reap([Watch("a", "TERM"), Watch("b", "KILL"), Watch("c", "KILL"), Watch("d", "never")])
    assert log == [(n, "TERM") for n in "abcd"] + [(n, "KILL") for n in "bcd"]
    assert clock[0] == 6  # Five seconds after TERM and one after KILL, for all of them together.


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
    # Fable P2-3: wakes that end no job. The first one costs no pause, and every later one does.
    seen, backend = None, SimpleNamespace(wait=lambda *_: True)
    slept.clear()
    for _ in range(5):
        seen = controller._await_change(backend, ("a",), seen)
    assert slept == [1] * 4
    assert controller._await_change(backend, ("b",), seen) == ("b",) and slept == [1] * 4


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


def lose_receipts(monkeypatch, lost, started):
    """The broker accepts these rows, and every receipt of their IDs then fails to publish. ``started`` lines rows up."""
    run, publish, write, faulty = flux._flux_run, flux._publish_flux_json, Path.write_text, set()

    def broker(args, **kwargs):
        if args[0] == "submit":
            started.wait()  # The whole window is in flight before any row knows its fate.
            result = run(args, **kwargs)
            if args[-1] in lost:
                faulty.add(next(a for a in args if a.startswith("--output="))[9:].rpartition("/")[0])
            return result
        return run(args, **kwargs)

    def full(path):
        return str(path.parent) in faulty and path.name in ("submitted-job.json", "submit.stdout")

    def published(path, value):
        if full(path):
            raise OSError("no space")
        return publish(path, value)

    def written(path, *args, **kwargs):
        if full(path):
            raise OSError("no space")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(flux, "_flux_run", broker)
    monkeypatch.setattr(flux, "_publish_flux_json", published)
    monkeypatch.setattr(Path, "write_text", written)


def test_a_lost_row_stops_later_rows_and_hides_no_native_id(native, stage, monkeypatch):
    """Neon P1-4, Fable P2-2 and Astra P2. Rows 2 and 4 lose their receipts in the first window of eight."""
    stage.rows = [stage.rows[0] | dict(argv=["work", str(i)]) for i in range(20)]
    lose_receipts(monkeypatch, {"2", "4"}, threading.Barrier(8, timeout=HANG))
    with pytest.raises(flux.SubmissionUnknown) as caught:
        rows.submit_rows(stage.rows, stage.state)
    assert len(native.calls) == 8 and not (stage.state / "rows/00008").exists()  # Twelve rows never started.
    ids = {args[-1]: str(101 + i) for i, args in enumerate(native.calls)}
    first, *notes = str(caught.value), *caught.value.__notes__
    assert f"submitted as {ids['2']} in {stage.state}/rows/00002" in first  # The first fault in row order.
    assert len(notes) == 7 and f"submitted as {ids['4']} in {stage.state}/rows/00004" in notes[0]
    assert notes[1:] == [f"{stage.state}/rows/{int(i):05d}: submitted as {ids[i]}" for i in "013567"]
    results = rows.collect_rows(stage.state)
    assert [i for i, r in enumerate(results) if r["job_id"] is None] == [2, 4, *range(8, 20)]
    # A restart refuses at the saved unknown record. It submits nothing, not even a row that never started.
    with pytest.raises(flux.SubmissionUnknown, match="reconcile, do not resubmit"):
        rows.submit_rows(stage.rows, stage.state)
    assert len(native.calls) == 8


def test_a_damaged_record_refuses_before_any_new_row(native, stage):
    """Neon probe 6a."""
    record = stage.state / "rows/00000"
    record.mkdir(parents=True)
    (record / "submission.json").write_text("{corrupt")
    with pytest.raises((OSError, ValueError)):
        rows.submit_rows(stage.rows, stage.state)
    assert not native.calls


def test_producers_and_consumers_share_one_flux_instance(native, stage, monkeypatch):
    """Astra P1-1: the broker restarts after the producer check. Its successor can hold another job 101."""
    producers = rows.submit_rows(stage.rows[:2], stage.state.with_name("producers"))
    consumers = rows.submit_rows(stage.rows, stage.state, afterok=iter(producers))
    assert rows.submit_rows(stage.rows, stage.state, afterok=producers) == consumers
    assert all(flux._saved_launch(c)["afterok"] == [p.job_id for p in producers] for c in consumers) and len(native.calls) == 8
    observe(monkeypatch, {str(j): OK for j in range(101, 109)})
    assert [r["status"] for r in rows.collect_rows(stage.state)] == ["succeeded"] * 6
    profile, check = flux._profile_identity, rows.validate_row
    for changed in (dict(broker_starttime="43"), dict(uri="local:///other")):
        later = stage.state.with_name("later-" + "-".join(changed))
        monkeypatch.setattr(flux, "_profile_identity", lambda resources: profile(resources) | changed)
        with pytest.raises(RuntimeError, match=f"producer {producers[0].job_id} .* another instance"):
            rows.submit_rows(stage.rows, later, afterok=producers)
        assert len(native.calls) == 8 and not (later / "rows").exists()  # Refused before the handoff.
        with pytest.raises(RuntimeError, match="another instance"):
            flux.submit_job(["x"], checkout=stage.state.parent / "source", resources=flux.FluxResources(1, 1, 0, 60),
                            record_dir=later / "x", afterok=producers)
    # Collection repeats the check on the saved launches.
    monkeypatch.setattr(flux, "_profile_identity", profile)
    path = producers[0].record_dir / "launch.json"
    launch = json.loads(path.read_bytes())
    launch["profile"]["broker_starttime"] = "41"
    path.write_bytes(flux._json_bytes(launch))
    digest = bytes_sha256hex(path.read_bytes())
    for name in ("submission.json", "submitted-job.json"):
        receipt = json.loads((path.parent / name).read_bytes()) | dict(launch_sha256=digest, profile=launch["profile"])
        (path.parent / name).write_bytes(flux._json_bytes(receipt))
    manifest = stage.state / "manifest.json"
    manifest.write_text(manifest.read_text().replace(producers[0].launch_sha256, digest))
    table = rows.collect_rows(stage.state)
    assert all(r["status"] == "unknown" and "another instance" in r["query_error"] for r in table)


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


def waiting(native, stage, monkeypatch, count, verdict):
    """Submit ``count`` rows of one verdict. Return their IDs, verdicts, full collections and pauses."""
    import time
    rows.submit_rows([stage.rows[0] | dict(argv=["work", str(i)]) for i in range(count)], stage.state)
    ids = [flux.load_submission(stage.state / f"rows/{i:05d}").job_id for i in range(count)]
    verdicts, slept = dict.fromkeys(ids, verdict), []
    native.listed = {int(job): "RUN" for job in ids}
    monkeypatch.setattr(time, "sleep", slept.append)
    return SimpleNamespace(ids=ids, verdicts=verdicts, seen=observe(monkeypatch, verdicts), slept=slept)


def test_a_waiting_collection_reads_each_row_twice_at_most(native, stage, monkeypatch):
    """Fable P2-1: 24 rows that end one at a time cost 324 full collections."""
    run = waiting(native, stage, monkeypatch, 24, RUN)
    order = list(run.ids)

    def wait(jobs, bound):
        job = order.pop(0)
        run.verdicts[job], native.listed[int(job)] = OK, "INACTIVE"
        return True

    monkeypatch.setattr(flux, "wait_any", wait)
    assert {r["status"] for r in rows.collect_rows(stage.state, wait=True)} == {"succeeded"}
    assert len(run.seen) == 48 and not run.slept


@pytest.mark.parametrize("staged", [False, True])
def test_a_failed_query_of_a_live_row_does_not_end_its_wait(native, stage, monkeypatch, staged):
    """Neon P1-3: a staged row with one failed query, and a plain row whose bulk read fails in the same pass."""
    run = waiting(native, stage, monkeypatch, 1, LOST)
    broker, launch, waits, blind = flux._flux_run, flux._saved_launch, [], [True]
    if staged:
        monkeypatch.setattr(flux, "_saved_launch", lambda s: launch(s) | dict(staged_input={}))
        monkeypatch.setattr(flux, "validate_launch", lambda *a, **k: None)
    else:
        def broken(args, **kwargs):
            if args[0] == "jobs" and blind[0]:
                raise subprocess.TimeoutExpired("jobs", 30)
            return broker(args, **kwargs)
        monkeypatch.setattr(flux, "_flux_run", broken)

    def wait(jobs, bound):
        waits.append(len(jobs))
        if len(waits) == 3:  # The broker answers again, and the job ends.
            run.verdicts[run.ids[0]], native.listed[int(run.ids[0])], blind[0] = OK, "INACTIVE", False
        return False

    monkeypatch.setattr(flux, "wait_any", wait)
    row, = rows.collect_rows(stage.state, wait=True)
    assert row["status"] == "succeeded" and waits == [1] * 3
    assert run.slept == ([1, 1, 1] if staged else [2, 4, 8])  # Without any evidence the pauses grow.


def test_a_row_without_any_evidence_ends_as_unknown(native, stage, monkeypatch):
    run = waiting(native, stage, monkeypatch, 1, LOST)
    native.listed, waits = {}, []
    monkeypatch.setattr(flux, "wait_any", lambda *_: bool(waits.append(1)))
    assert rows.collect_rows(stage.state, wait=True)[0]["status"] == "unknown"
    assert len(waits) == rows.COLLECT_MISSES and run.slept == [2, 4, 8, 15, 15, 15, 15]


def test_false_wakes_of_a_running_row_are_paced(native, stage, monkeypatch):
    run = waiting(native, stage, monkeypatch, 2, RUN)
    waits = []

    def wait(jobs, bound):
        waits.append(1)
        if len(waits) == 10:
            run.verdicts.update(dict.fromkeys(run.ids, OK))
            native.listed = dict.fromkeys(map(int, run.ids), "INACTIVE")
        return True

    monkeypatch.setattr(flux, "wait_any", wait)
    assert {r["status"] for r in rows.collect_rows(stage.state, wait=True)} == {"succeeded"}
    assert run.slept == [1] * 9 and len(run.seen) == 4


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
    for count, operation in ((c, o) for c in (2, 3, 5) for o in ("capture-routes", "capture-hessians", "capture-mtp-hessians")):
        if operation == "capture-routes" and count > -(-9 // batch):  # Neon P2-2: a group without gate rows.
            with pytest.raises(ValueError, match="complete batches"):
                jobs.capture_groups(operation, count, plan, measurement, tmp_path)
        else:
            groups = jobs.capture_groups(operation, count, plan, measurement, tmp_path)
            assert [g["index"] for g in groups] == list(range(count))
            assert groups[0]["rows"].keys() == ({"fit", "gate"} if operation == "capture-routes" else {"fit"})
            for split, total in (("fit", 45), ("gate", 9)):
                spans = [g["rows"][split] for g in groups if split in g["rows"]]
                assert [i for a, b in spans for i in range(a, b)] == (list(range(total)) if spans else [])
                assert all(a % batch == 0 or a == total for a, _ in spans)
            assert all(a < b for g in groups for a, b in g["rows"].values())
    for bad in (1, 0, True, 2.0, "2", 46):
        with pytest.raises(ValueError, match="complete batches"):
            jobs.capture_groups("capture-hessians", bad, plan, measurement, tmp_path)
    for raw in (b"", (1 << 60).to_bytes(8, "little") + b'{"input_ids":{"shape":[4,4]}}'):  # The header passes the end.
        (tmp_path / "bad").write_bytes(raw)
        with pytest.raises(ValueError, match="token file header"):
            jobs.sequence_rows(tmp_path, dict(path="bad", sha256=bytes_sha256hex(raw)))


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
    assert wire["capture_ready"] == {"capture": {"layers.1.x": outputs["ready/layers.1.x"]}}
    ready = controller._doc(wire["capture_ready"]["capture"]["layers.1.x"])
    assert ready["population"] == {"fit": 45} and ready["outputs"] == {"hessian_reference": outputs["hessian_reference"]}
    assert [Path(g["partial"]["path"]).name for g in ready["groups"]] == ["layers.1.x.bin"] * 3
    controller._check_worker_inputs("wire", deepcopy(wire))
    record = controller._doc(outputs["ready/layers.1.x"])
    forged = [dict(capture={"layers.1.x": pinned(capture.root, f"ready-{i}.json", record | bad)}) for i, bad in enumerate((
        dict(schema="v0"), dict(operation="capture-routes"), dict(outputs={})))]
    for stale in (wire | dict(measurement=wire["measurement"] | dict(hessian_reference=dict(path="/x", sha256="0" * 64))),
                  wire | dict(capture_ready=dict(capture={"layers.1.x": outputs["ready/layers.0.x"]})),
                  wire | dict(capture_ready=dict(capture={"layers.0.x": outputs["ready/layers.0.x"]})),
                  *(wire | dict(capture_ready=bad) for bad in forged)):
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


def test_a_group_draw_binds_the_effective_image(capture):
    request = controller._graph(capture.docs, capture.root / "out", "capture").prepare(GROUPS[0], dict(plan=capture.refs))
    draws = {jobs.capture_draw(request | dict(image=image), Path("/")) for image in (IMAGE, OTHER)}
    assert len(draws | {jobs.capture_draw(request, Path("/"))}) == 3


def test_group_acceptance_refuses_a_worker_that_ignored_its_group(capture):
    graph = controller._graph(capture.docs, capture.root / "out", "capture")
    request = graph.prepare(GROUPS[1], dict(plan=capture.refs))
    whole = request["measurement"]["sequence_group"] | dict(rows=dict(fit=[0, 45]))
    for i, bad in enumerate((dict(sequence_group=whole), dict(owners={}), dict(schema="v0"), dict(numeric_class=""),
                             dict(owners={"layers.0.x": {}}))):
        output = capture.root / f"ignored-{i}"
        capture.worker(request, output, **bad)
        with pytest.raises(ValueError, match="another sequence group"):
            graph.accept("capture", request, output)
    output = capture.root / "truncated"
    capture.worker(request, output)
    (output / "work/capture-hessians/layers.0.x.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="recorded size"):
        graph.accept("capture", request, output)


def test_consumers_bind_the_route_and_mtp_readiness_records(tmp_path):
    """Neon P2-2: these records had no reader."""
    ref = pinned(tmp_path, "r.json", dict(x=1))
    docs = dict(draw={"source_files": ref, "capture-routes": {}, "capture-mtp": {}, "wire-mtp": {}, "capture": {}, "wire": {}})
    routes = dict(route_capture=ref, routing_traces=ref)
    parents = {"plan": dict(plan_inputs=ref, topology=ref),
               "capture-routes": routes | {"ready/moe": pinned(tmp_path, "routes-ready.json", dict(
                   schema=jobs.CAPTURE_READY_SCHEMA, operation="capture-routes", owner="moe", outputs=routes))},
               "capture-mtp": {"mtp_hessian_reference": ref, "ready/mtp.0": pinned(tmp_path, "mtp-ready.json", dict(
                   schema=jobs.CAPTURE_READY_SCHEMA, operation="capture-mtp-hessians", owner="mtp.0", outputs=dict(mtp_hessian_reference=ref)))}}
    routed = {"capture-routes": {"moe": parents["capture-routes"]["ready/moe"]}}
    mtp = {"capture-mtp": {"mtp.0": parents["capture-mtp"]["ready/mtp.0"]}}
    without = lambda name: {k: v for k, v in parents.items() if k != name}
    for name, held_, expected in (("capture", without("capture-mtp"), routed), ("capture-mtp", without("capture-mtp"), routed), ("wire-mtp", parents, routed | mtp)):
        request = controller._prepare(docs, name, held_)
        assert request["capture_ready"] == expected
        controller._check_worker_inputs(name, deepcopy(request))
        request["measurement"]["route_capture"] = dict(path="/other", sha256="0" * 64)
        with pytest.raises(ValueError, match="capture readiness record"):
            controller._check_worker_inputs(name, request)
    body_capture = dict(hessian_reference=ref)
    for block, expected in (("moe", routed), ("dense", None)):  # A dense block has no route owner.
        row = dict(inputs=dict(block=block, start=0, end=1))
        request = controller._prepare(docs, "wire[x]", without("capture-mtp") | dict(capture=body_capture), row)
        assert request.get("capture_ready") == expected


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
    first = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121")) | dict(device_bytes=50 << 30))
    second = eligibility(tmp_path, trixie(tmp_path), name="second.json", generation=3)
    backend = Fleet()
    backend.reconcile = lambda key: backend.records.get(key)

    def run(refs, ledger, memory=None):
        documents = {}
        fleet = pio.host_fleet(tmp_path, refs, documents=documents)
        backend.host_capacity = lambda: adapter.fleet_capacity(fleet)
        req = controller._stage_resources(dict(resources=dict(output_bytes=1, filesystem="/pool", memory_gib=memory or 24),
                                          stages={} if memory else {"wire-mtp": dict(placement="host:spark3")}),
                                          "wire-mtp", fleet=fleet, needs=dict(image=IMAGE, kernel=kernel()))
        if memory:
            assert "spark3" not in req.eligible_hosts and "sparky" in req.eligible_hosts
        node = Node(("w",), resource_req=req, bind_host=controller._bind_eligibility(documents, None))
        graph = CampaignGraph({"wire-mtp": node}, root=tmp_path / "objects", prepare=lambda *_: dict(measurement={}),
                              accept=lambda stage, spec, root: dict(data=controller._file(root / "data")), store=controller.CampaignStore)
        return Reconciler(graph, backend, ledger, tmp_path / "pins",
                          usage=lambda _: DiskUsage(device_id="pool", total_bytes=1000, used_bytes=0)).reconcile()

    with closing(ControllerLedger(tmp_path / "ledger")) as ledger:
        record = run([first], ledger).records["wire-mtp"]
        assert "saved host outside" in run([first], ledger, 60).jobs["wire-mtp"].detail
        path, digest = backend.specs[record.node_key].argv[-3:-1]
        assert controller._doc(dict(path=path, sha256=digest))["spec"]["host_eligibility"] == first
        directory = Path(path).parent / "1"
        pio.write(directory / "result", "data", b"wire")
        publish_staged_json(directory / "completion.json", dict(key=record.node_key, request=digest, attempt=1,
                            tree=controller._campaign_tree(directory / "result", "wire-mtp")))
        backend.status["job-0"] = DONE
        assert run([first], ledger).accepted.keys() == {"wire-mtp"}
        assert run([first], ledger, 60).accepted.keys() == {"wire-mtp"}
        assert run([first, second], ledger).accepted.keys() == {"wire-mtp"} and len(backend.status) == 1
        changed = eligibility(tmp_path, spark3(tmp_path, encode=held(tmp_path, numeric_class="sm_121", rate=2)), name="changed.json")
        refused = run([changed], ledger)
        assert refused.halted and "saved request differs" in refused.jobs["wire-mtp"].detail and len(backend.status) == 1
    with pytest.raises(ValueError, match="generation"):
        pio.host_fleet(tmp_path, [second, first])


@pytest.fixture
def drains(monkeypatch):
    drains = {}

    def fxe(host, *args):
        if args[:2] == ("resource", "undrain"):
            drains.pop(host, None)
        elif args[:3] == ("resource", "drain", "0"):
            drains[host] = args[3]
        return drains.get(host, "") if args[0] == "resource" else ""

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    return drains


def test_recipes_share_one_ledger_and_one_lease_pool(native, tmp_path, monkeypatch, drains):
    """A recipe without the added host counts its jobs and leases, and never schedules on it."""
    usage = lambda _: DiskUsage(device_id="fs", total_bytes=1000, used_bytes=0)
    ref = eligibility(tmp_path, trixie(tmp_path), spark3(tmp_path, serving=held(tmp_path, numeric_class="sm_121")))
    records = tmp_path / "records"
    extended = adapter.FluxBackend(tmp_path / "source", records, fleet=pio.host_fleet(tmp_path, ref))
    plain = adapter.FluxBackend(tmp_path / "source", records)

    def reconciler(backend, db, out, **nodes):
        contract = dict(root=tmp_path / out / "objects", prepare=lambda *_: dict(measurement=dict(recipe=out)), accept=lambda *_: {}, store=controller.CampaignStore)
        graph = CampaignGraph({name: Node(("run", "--worker", name.partition("[")[0]), resource_req=ResourceReq(output_bytes=10, **req))
                               for name, req in nodes.items()}, **contract)
        return Reconciler(graph, backend, db, records / "pins", usage=usage)

    with closing(ControllerLedger(tmp_path / "db")) as db:
        first = reconciler(extended, db, "a", wire=dict(gpus=1, placement="host:trixie"),
                           stage4=dict(gpus=1, placement="host:spark3", exclusive="spark3"))
        first.reconcile()
        assert plain.lease_owners().keys() == {"spark3"} == drains.keys() and db.reserved("fs") == 20
        second = reconciler(plain, db, "b", solve=dict(placement="host:dl380g10"), stage4=dict(gpus=1, placement="aarch64", exclusive="gb10"))
        status = second.reconcile()
        assert {n: j.state for n, j in status.jobs.items()} == {"solve": JobState.PENDING, "stage4": JobState.PENDING}
        assert db.reserved("fs") == 40 and len(native.calls) == 4  # Both recipes keep their claims.
        assert status.records["stage4"].lease.leased_hosts[0] in SPARKS and "spark3" in drains
        assert second.reconcile().jobs["solve"].state == JobState.UNKNOWN  # The fake broker answers no job query.
        # A lease of this inventory's own host without a pool stays invalid, and so does a damaged one.
        lease = plain.leases / "spark3.json"
        original = lease.read_bytes()
        for name, doc in (("dl380g10", dict(resource_id="dl380g10")), ("spark9", {}), ("spark3", dict(owner="someone"))):
            path = plain.leases / f"{name}.json"
            path.write_text(json.dumps(json.loads(original) | doc))
            with pytest.raises(ValueError):
                plain.lease_owners()
            path.unlink()
        lease.write_bytes(original)
        # The operator can abandon the attempt on the added host. The recovery command knows no host document.
        outcome = first.reconcile()
        attempt = dict(state=outcome.jobs["stage4"].state, key=outcome.records["stage4"].node_key, attempt=1, id=outcome.records["stage4"].submission_id)
        assert attempt["state"] == JobState.UNKNOWN
    status = dict(schema="prismaquant.pact_status.v1", target="stage4", exit_code=4, attempts=dict(stage4=attempt), nodes={})
    (tmp_path / "a/status.json").write_bytes(codec.encoded(status))
    result = controller.resolve_campaign(tmp_path / "a", "stage4", ledger=tmp_path / "db", records=records)
    assert result["reason"] == "ABANDONED" and "spark3" not in drains and not lease.exists()
    assert plain.lease_owners().keys() == drains.keys() and len(drains) == 1  # The other recipe keeps its own lease.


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
    assert max(map(len, verified)) <= batch


def test_a_large_format_is_split_at_the_batch_ceiling(tmp_path, monkeypatch):
    """Astra P3: 255 checks and then 4,096 checks reached the verifier as one list."""
    sizes = []
    monkeypatch.setattr(jobs.DigestVerifyPool, "verify", lambda self, checks, **kw: sizes.append(len(checks)))
    with jobs.digest_batches("bad") as add:
        add([None] * 255)
        add([None] * 4096)
    assert sum(sizes) == 4351 and max(sizes) == 256
    monkeypatch.undo()
    checks = digest_checks(tmp_path, 9, damaged={1, 8})  # One call holds two damaged files. The first one is reported.
    with pytest.raises(ValueError, match="corrupt.*blob-1|blob-1.*corrupt|corrupt") as caught:
        with jobs.digest_batches("corrupt", batch=2) as add:
            add(checks)
    assert "blob-8" not in str(caught.value)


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


@pytest.fixture
def gpu_gate(tmp_path, native):
    config = dict(io_gate_path="IO-GATE", admission_path="ADMISSION.json")
    gate = adapter.GpuAdmission.from_execution(config, tmp_path)
    row = dict(ok=True, admit_shared=True, admit_exclusive=True, external_gpu_count=0, throttled=False, gate_state="OPEN")
    doc = dict(epoch=1000, io_gate=dict(ok=True, fresh=True, verdict="GO"), per_spark=dict(sparky=row, sparklina=dict(row)))
    gate.io_gate.write_text("GO 940 io_state=OK fluxjobs_io=0\n")
    gate.admission.write_text(json.dumps(doc))
    backend = adapter.FluxBackend(tmp_path / "source", tmp_path / "gated", admission=gate, clock=lambda: 1000)
    task = JobSpec("a" * 64, ("encode",), ResourceReq(gpus=1, placement="host:sparky"))
    return SimpleNamespace(gate=gate, config=config, doc=doc, row=row, backend=backend, task=task, calls=native.calls)


@pytest.mark.parametrize("file,raw", [
    ("io_gate", None), ("io_gate", "WAIT 1002"), ("io_gate", "GO nan"), ("io_gate", "GO 1000\nSTOP 1000"),
    ("io_gate", "STOP 1000"), ("io_gate", "GO 1001.01"), ("io_gate", "GO 1000 broken"), ("io_gate", "GO 1000 x=1 x=2"),
    ("admission", None), ("admission", "{"), ("admission", "[]"), ("admission", '{"epoch": 1000, "epoch": 1000}'),
])
def test_bad_gate_never_submits_a_gpu_job(gpu_gate, file, raw):
    g = gpu_gate
    path = getattr(g.gate, file)
    path.unlink() if raw is None else path.write_text(raw)
    with pytest.raises(ValueError, match="GPU preflight failed") as err:
        g.backend.submit(g.task, after=())
    assert not isinstance(err.value, AdmissionHold)
    assert not g.calls and g.backend.reconcile(g.task.node_key) is None
    assert g.backend.submit(JobSpec("b" * 64, ("cpu",)), after=()).submission_id and len(g.calls) == 1


@pytest.mark.parametrize("field,value", [
    ("epoch", 1002), ("epoch", True), ("epoch", "1000"), ("epoch", float("nan")),
    ("io_gate.ok", 1), ("io_gate.verdict", "STOP"), ("io_gate", None),
    ("per_spark", {}), ("per_spark.sparky", None), ("per_spark.sparky.external_gpu_count", -1),
    ("per_spark.sparky.external_gpu_count", False), ("per_spark.sparky.ok", 1),
    ("per_spark.sparky.throttled", 0), ("per_spark.sparky.admit_exclusive", 1),
])
def test_unadmitted_spark_never_reaches_the_broker(gpu_gate, field, value):
    g = gpu_gate
    entry, keys = g.doc, field.split(".")
    for k in keys[:-1]:
        entry = entry[k]
    entry[keys[-1]] = value
    g.gate.admission.write_text(json.dumps(g.doc))
    with pytest.raises(ValueError, match="GPU preflight failed") as err:
        g.backend.submit(g.task, after=())
    assert not isinstance(err.value, AdmissionHold)
    assert not g.calls


@pytest.mark.parametrize("line,doc,row", [
    ("HOLD 1000", {}, {}), ("WAIT 1000", {}, {}), ("GO 939.999", {}, {}), ("GO 1000", dict(epoch=939), {}),
    ("GO 1000", dict(io_gate=dict(ok=False, fresh=False, verdict="GO")), {}),
    ("GO 1000", dict(io_gate=dict(ok=False, fresh=True, verdict="WAIT")), {}),
    ("GO 1000", {}, dict(ok=False, external_gpu_count=None, throttled=None)),
    ("GO 1000", {}, dict(external_gpu_count=1)), ("GO 1000", {}, dict(throttled=True)),
    ("GO 1000", {}, dict(admit_exclusive=False, admit_shared=True)),
])
def test_four_share_wire_waits_before_intent_and_direct_submit(gpu_gate, tmp_path, line, doc, row):
    g = gpu_gate
    task = replace(g.task, operation="wire")
    g.gate.io_gate.write_text(line)
    g.row.update(row)
    g.gate.admission.write_text(json.dumps(g.doc | doc))
    with pytest.raises(AdmissionHold):
        g.backend.submit(task, after=())
    graph = CampaignGraph(dict(wire=Node(task.argv, resource_req=task.resource_req)))
    with closing(ControllerLedger(tmp_path / "db")) as ledger:
        run = Reconciler(graph, g.backend, ledger, g.backend.records / "pins")
        status = run.reconcile()
        assert status.waiting_for_lease and 0 < status.retry_after_s <= 15 and "GPU preflight" in status.waiting["wire"]
        assert not g.calls and not status.records and not list(run.intents.iterdir())
        assert not ledger.db.execute("SELECT * FROM attempts").fetchall()


def test_native_gpu_graph_requires_both_gate_paths(tmp_path, monkeypatch, native):
    from tests.test_pact_campaign_run_cli import recipe

    spec, out = recipe(tmp_path)
    graph = CampaignGraph(dict(wire=Node(("wire",), resource_req=ResourceReq(gpus=1))))
    monkeypatch.setattr(controller, "_graph", lambda *_: graph)
    with pytest.raises(ValueError, match="live GPU campaigns require io_gate_path and admission_path"):
        controller.run_campaign(spec, out, until="capture", records=tmp_path / "records")
    assert not native.calls


def test_gate_checks_every_target_and_only_the_requested_access(gpu_gate, tmp_path):
    g = gpu_gate
    g.doc["epoch"] = 1001
    g.row.update(admit_exclusive=False)
    g.gate.admission.write_text(json.dumps(g.doc))
    g.gate.verify(["sparky", "celestia"], False, lambda: 1000)
    with pytest.raises(AdmissionHold, match="refused on sparky"):
        g.gate.verify(["sparklina", "sparky"], True, lambda: 1000)
    for change in (dict(admit_exclusive=True, gate_state="BACKOFF"), dict(admit_shared=False, gate_state="OPEN")):
        g.row.update(change)
        g.gate.admission.write_text(json.dumps(g.doc))
        with pytest.raises(AdmissionHold, match="refused on sparky"):
            g.gate.verify(["sparklina", "sparky"], False, lambda: 1000)
        g.gate.verify(["sparklina", "sparky"], True, lambda: 1000)
    strict = adapter.GpuAdmission.from_execution(g.config | dict(gate_max_age_s=1, gated_spark_hosts=["spark3"]), tmp_path)
    with pytest.raises(AdmissionHold, match="stale"):
        strict.verify(["sparklina"], True, lambda: 1000)
    g.gate.io_gate.write_text("GO 999")
    with pytest.raises(ValueError, match="spark3"):
        strict.verify(["spark3"], True, lambda: 1000)
    strict.verify(["sparklina"], True, lambda: 1000)


def test_refused_exclusive_gate_releases_both_spark_leases(gpu_gate, drains):
    g = gpu_gate
    g.row["admit_exclusive"] = False
    g.gate.admission.write_text(json.dumps(g.doc))
    req = ResourceReq(gpus=1, nodes=2, placement="aarch64", exclusive="gb10")
    with pytest.raises(AdmissionHold, match="refused on sparky"):
        g.backend.submit(replace(g.task, resource_req=req), after=())
    assert not g.calls and not drains and not g.backend.lease_owners()
    g.row["admit_exclusive"] = True
    g.gate.admission.write_text(json.dumps(g.doc))
    record = g.backend.submit(replace(g.task, resource_req=req), after=())
    assert set(record.lease.leased_hosts) == set(drains) == {"sparky", "sparklina"}


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("block", ["fv1e", "throttled", "external"])
def test_spark_job_tries_the_other_host_before_waiting(gpu_gate, drains, tmp_path, monkeypatch, mixed, block):
    g, nodes = gpu_gate, {}
    if mixed:
        nodes["occupied"] = Node(("busy",), resource_req=ResourceReq(gpus=1, placement="host:celestia", walltime_s=900))
        req = ResourceReq(gpus=1, placement="gpu", memory_gib=24, per_host={h: dict(memory_gib=60, exclusive=h) for h in SPARKS})
    else:
        req = ResourceReq(gpus=1, placement="gpu", memory_gib=60, exclusive="gb10")
    nodes["large"] = Node(("large",), resource_req=req)
    tried, fxe = [], adapter._fv1e

    def overflow(host, *args):
        if args[0] == "jobs":
            tried.append(host)
            if host == "sparklina" and block == "fv1e":
                return "running"
        return fxe(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", overflow)
    g.doc["per_spark"]["sparklina"].update(throttled=block == "throttled", external_gpu_count=int(block == "external"))
    g.gate.admission.write_text(json.dumps(g.doc))
    with closing(ControllerLedger(tmp_path / "db")) as ledger:
        status = Reconciler(CampaignGraph(nodes), g.backend, ledger, g.backend.records / "pins").reconcile()
        assert not status.waiting and tried[0] == "sparklina"
        assert status.records["large"].lease.leased_hosts == ("sparky",)
        assert set(drains) == set(g.backend.lease_owners()) == {"sparky"}
        assert "--requires=host:sparky" in g.calls[-1] and "--resources-shape=slot/[core=1;memory=60;gpu=4]" in g.calls[-1]
        assert ledger.db.execute("SELECT state FROM attempts").fetchall() == [("PENDING",)] * len(nodes)


def test_single_spark_hold_backfills_and_releases_all_drains(gpu_gate, drains, tmp_path):
    g = gpu_gate
    req = ResourceReq(gpus=1, memory_gib=37, exclusive="gb10")
    graph = CampaignGraph(dict(large=Node(("large",), resource_req=req), cpu=Node(("cpu",), resource_req=ResourceReq(
        placement="host:dl380g10", walltime_s=30))))
    for row in g.doc["per_spark"].values():
        row["throttled"] = True
    g.gate.admission.write_text(json.dumps(g.doc))
    with closing(ControllerLedger(tmp_path / "db")) as ledger:
        run = Reconciler(graph, g.backend, ledger, g.backend.records / "pins")
        status = run.reconcile()
        assert set(status.records) == {"cpu"} and "refused" in status.waiting["large"] and status.waiting_for_lease
        assert not drains and not g.backend.lease_owners()
        g.row["throttled"] = False
        g.gate.admission.write_text(json.dumps(g.doc))
        assert run.reconcile().records["large"].lease.leased_hosts == ("sparky",)


def test_gate_is_read_again_only_for_new_submissions(gpu_gate):
    g = gpu_gate
    saved = g.backend.submit(g.task, after=())
    g.gate.io_gate.unlink()
    assert g.backend.submit(g.task, after=()) == saved
    with pytest.raises(ValueError, match="GPU preflight failed"):
        g.backend.submit(replace(g.task, node_key="c" * 64), after=())
    assert len(g.calls) == 1
