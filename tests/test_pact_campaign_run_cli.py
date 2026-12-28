"""One CPU worker. These campaign fixtures use less than 32 MiB of data."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from prismaquant import pact_campaign, dag_flux_backend


@pytest.fixture(autouse=True)
def checkout(monkeypatch):
    monkeypatch.setattr(dag_flux_backend.flux, "_source_git", lambda *_: "1" * 40)


def recipe(root, **execution):
    def pinned(name, doc):
        data = json.dumps(doc).encode()
        (root / name).write_bytes(data)
        return dict(path=name, sha256=sha256(data).hexdigest())

    (root / "model").mkdir()
    (root / "model/config.json").write_bytes(b"{}")
    sections = dict(plan=dict(model="model", tensor_parallel=1),
                    draw=dict(fit_ids=pinned("ids", [1, 2]), wire=dict(experts_per_shard=1), stage1=dict(experts_per_shard=1)),
                    measurement=dict(canary="uniform", arms=dict(
                        uniform=dict(layout="uniform", pattern=[0], run_length=1))),
                    cases=dict(cases=dict(mixed=dict(objective="workload_ms"))),
                    # Each student pins its checkpoint, so the graph has no export-stage4 rows.
                    selection=dict(stage4=dict(arms=dict(teacher=dict(kind="teacher"), uniform=dict(
                        kind="uniform", uniform_endpoint="uniform", checkpoint="c"), pact=dict(
                        kind="pact", case="mixed", point_id="p", checkpoint="c")))), package=dict(flagship="mixed"),
                    execution=dict(resources=dict(output_bytes=1, filesystem=str(root)), **execution))
    spec = root / "recipe.json"
    spec.write_text(json.dumps(dict(schema="prismaquant.pact_campaign.v1", **{
        name: pinned(name, doc) for name, doc in sections.items()})))
    return str(spec), str(root / "out")


def test_dry_run_closes_dependencies_without_side_effects(tmp_path, monkeypatch, capsys):
    from prismaquant import pact_campaign_plan
    from prismaquant.dag_protocol import ResourceReq
    args = recipe(tmp_path, max_concurrent_per_placement={"host:celestia": 3})
    topology = dict(blocks=[dict(module=x, members=[x]) for x in ("a", "b")])
    plan_inputs = dict(fixed_members={}, stacks={}, topology_sha256="a" * 64)
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (plan_inputs, topology))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(dag_flux_backend, "FluxBackend", lambda *a: pytest.fail("opened backend"))
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["target"] == "verify" and plan["deferred"]
    nodes = plan["nodes"]
    assert plan["limits"]["max_concurrent_per_placement"] == {"aarch64": 2, "host:celestia": 3}
    for stage in ("price", "solve", "select"):
        req = ResourceReq.from_dict(nodes[stage]["resources"])
        assert (req.placement, req.gpus, dag_flux_backend.worker_hosts(req)) == ("x86_64", 0, ("dl380g10",))
    assert set(nodes["wire"]["after"]) == {"plan", "wire[wire-a-0-1]", "wire[wire-b-0-1]"}
    assert set(nodes["stage1"]["after"]) == {"plan", "stage1[b2-a-0-1]", "stage1[b2-b-0-1]"}
    assert set(nodes["stage4"]["after"]) == {"plan", "stage4[teacher]", "stage4[uniform]", "stage4[pact]"}
    assert all("stage4[teacher]" in nodes[name]["after"] for name in ("stage4[uniform]", "stage4[pact]"))
    assert nodes["stage4[teacher]"]["resources"]["gpus"] == 1 and nodes["stage4"]["resources"]["gpus"] == 0
    assert pact_campaign.main(["run", *args, "--until", "report", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["targets"] == ["plan", "capture", "wire", "stage1", "canary", "stage2", "price", "solve", "report"]
    assert plan["missing"][0] == "plan"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    # A recipe cannot name a controller key, and a student cannot score against another reference mode.
    selection = json.loads((tmp_path / "selection").read_bytes())
    teacher = dict(kind="teacher", teacher_reference_mode="streamed_native")
    for changed, error in ((dict(select={"tier_sources": {}}), "controller key in selection.select"),
                           (dict(stage4=dict(arms=selection["stage4"]["arms"] | dict(teacher=teacher))),
                            "different teacher reference modes")):
        (tmp_path / "selection").write_text(json.dumps(selection | changed))
        configure(args[0], section="selection")
        assert pact_campaign.main(["run", *args, "--dry-run"]) == 2
        assert error in capsys.readouterr().out
    # An explicit resident teacher resolves to the mode that default students inherit.
    arms = selection["stage4"]["arms"]
    explicit = arms | dict(teacher=arms["teacher"] | dict(teacher_reference_mode="resident_vllm"))
    (tmp_path / "selection").write_text(json.dumps(selection | dict(stage4=selection["stage4"] | dict(arms=explicit))))
    configure(args[0], section="selection")
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 0, capsys.readouterr().out
    capsys.readouterr()
    (tmp_path / "selection").write_text(json.dumps(selection))
    configure(args[0], section="selection")
    (tmp_path / "ids").write_bytes(b"wrong")
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 2
    assert "SHA-256" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_row_time_limits_and_cpu_overrides():
    from prismaquant.pact_campaign_reconcile import _stage_resources

    profile = dict(resources=dict(output_bytes=1), stages={})
    for name in ("capture-routes", "capture", "wire[x]", "stage1[x]", "measure[x]", "stage4[x]"):
        req = _stage_resources(profile, name)
        assert req.ttl_s == req.walltime_s > 11582
    profile["stages"] = {"wire": dict(ttl_s=14400), "wire[x]": dict(ttl_s=22000),
                         "join-wire": dict(walltime_s=900)}
    for name, seconds in (("wire[x]", 22000), ("wire[y]", 14400), ("wire", 900)):
        req = _stage_resources(profile, name)
        assert req.ttl_s == req.walltime_s == seconds
    for value in (0, -1, False, 2.5, "900"):
        profile["stages"]["wire[x]"]["ttl_s"] = value
        with pytest.raises(ValueError, match="ttl_s|walltime_s"):
            _stage_resources(profile, "wire[x]")
    for stage in ("price", "solve", "select"):
        for placement in ("aarch64", "host:sparky"):
            profile["stages"][stage] = dict(placement=placement)
            req = _stage_resources(profile, stage)
            assert (req.placement, req.gpus) == (placement, 0)
            assert "sparky" in dag_flux_backend.worker_hosts(req)


@pytest.mark.parametrize("name", ["wire", "stage1", "stage2", "stage4"])
def test_cpu_join_has_its_own_placement_and_claims(name):
    from prismaquant.pact_campaign_reconcile import _stage_resources

    profile = dict(resources=dict(output_bytes=4096, memory_gib=2), stages={
        name: dict(placement="host:sparky", memory_gib=80, output_bytes=10**9, exclusive="gb10", gpus=1)})
    if name != "stage2":
        row = _stage_resources(profile, f"{name}[row]")
        assert (row.gpus, row.memory_gib, row.output_bytes) == (1, 80, 10**9)
        join = _stage_resources(profile, name)
        assert (join.placement, join.memory_gib, join.output_bytes) == ("host:sparky", 2, 4096)
    profile["stages"][f"join-{name}"] = dict(placement="host:dl380g10", output_bytes=8192, memory_gib=3)
    join = _stage_resources(profile, name)
    assert (join.placement, join.memory_gib, join.output_bytes) == ("host:dl380g10", 3, 8192)
    assert join.gpus == 0 and join.exclusive is None


@pytest.mark.parametrize("name,limits", [
    ("stage1[0]", (86400, 86400)),
    ("wire[0]", (28800, 28800)),
    ("wire[1]", (3600, 7200)),
    ("wire", (900, 900)),
    ("stage2", (1200, 1200)),
])
def test_time_limits_follow_the_most_specific_scope(name, limits):
    from prismaquant.pact_campaign_reconcile import _stage_resources

    profile = dict(resources=dict(output_bytes=1, walltime_s=1800), stages={
        "stage1": dict(ttl_s=86400), "wire": dict(ttl_s=14400),
        "wire[0]": dict(walltime_s=28800), "wire[1]": dict(walltime_s=3600, ttl_s=7200),
        "join-wire": dict(ttl_s=900), "stage2": dict(ttl_s=3600), "join-stage2": dict(walltime_s=1200)})
    req = _stage_resources(profile, name)
    assert (req.walltime_s, req.ttl_s) == limits


def configure(spec, *, section="execution", **settings):
    path = Path(spec)
    config = path.parent / section
    config.write_text(json.dumps(json.loads(config.read_bytes()) | settings))
    doc = json.loads(path.read_bytes())
    doc[section]["sha256"] = sha256(config.read_bytes()).hexdigest()
    path.write_text(json.dumps(doc))


@pytest.fixture
def dry_stage3(tmp_path, monkeypatch, capsys):
    from prismaquant import pact_campaign_plan

    topology = dict(blocks=[dict(module="a", members=["a"])])
    plan = dict(fixed_members={}, stacks={}, topology_sha256="a" * 64)
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (plan, topology))
    monkeypatch.setattr(dag_flux_backend, "FluxBackend", lambda *a: pytest.fail("opened backend"))
    args = recipe(tmp_path)

    def preview(stage, *, error=None, **overrides):
        configure(args[0], **overrides)
        assert pact_campaign.main(["run", *args, "--until", stage, "--dry-run"]) == (2 if error else 0)
        output = capsys.readouterr().out
        assert not Path(args[1]).exists()
        if error:
            assert error in output
        else:
            return json.loads(output)["nodes"][stage]["resources"]

    return args[0], preview


@pytest.mark.parametrize("common,override,expected", [
    ({}, {}, "aarch64"),
    (dict(placement="x86_64"), {}, "aarch64"),
    (dict(placement="portable"), dict(placement="host:sparky"), "host:sparky"),
    ({}, dict(placement="x86_64"), None),
])
def test_fill_control_select_requires_a_spark(dry_stage3, tmp_path, common, override, expected):
    spec, preview = dry_stage3
    configure(spec, section="selection", select=dict(fill_control={}))
    gpu_stages = {name: dict(placement="aarch64") for name in ("capture", "stage1", "measure", "stage4")}
    config = dict(resources=dict(output_bytes=1, filesystem=str(tmp_path), **common),
                  stages=gpu_stages | {"select": override})
    if expected is None:
        preview("select", error="select placement differs from eligible workers", **config)
    else:
        req = preview("select", **config)
        assert (req["placement"], req["gpus"]) == (expected, 0)


@pytest.mark.parametrize("placement,lease", [("aarch64", "gb10"), ("host:sparky", "sparky")])
def test_large_cpu_solve_keeps_its_lease(dry_stage3, placement, lease):
    _, preview = dry_stage3
    req = preview("solve", stages=dict(solve=dict(placement=placement, memory_gib=64, exclusive="gb10")))
    assert (req["placement"], req["memory_gib"], req["gpus"], req["exclusive"]) == (placement, 64, 0, lease)


@pytest.mark.parametrize("stage,override,error", [
    ("price", dict(gpus=1), "price does not use a GPU"),
    ("solve", dict(placement="x86_64", exclusive="gb10"), "no worker for placement x86_64 and lease gb10"),
])
def test_stage3_rejects_invalid_resources(dry_stage3, stage, override, error):
    _, preview = dry_stage3
    preview(stage, stages={stage: override}, error=error)


@pytest.mark.parametrize("python", ["python3", "non-executable", "/bin/true", {}, {"default": "python3"},
                                   {"sparky": "/bin/../python"}, {"sparkly": "/venv/python"}, {"default": None}])
def test_bad_worker_python_fails_before_first_intent(tmp_path, python):
    from prismaquant import pact_campaign_reconcile as controller

    spec, out = recipe(tmp_path)
    if python == "non-executable":
        python = spec
    configure(spec, python=python)
    records = tmp_path / "records"

    def probe(host, argv):
        return controller.subprocess.run(argv, text=True, capture_output=True, timeout=60,
                                         env=dag_flux_backend.flux._environment(records, {})).stdout.strip()

    with pytest.raises(ValueError, match="execution.python|worker import failed"):
        controller.run_campaign(spec, out, until="plan", ledger=tmp_path / "ledger", records=records,
                                backend=SimpleNamespace(check_worker=probe, host_capacity=dag_flux_backend._CAPACITY.copy))
    assert not records.exists() and not Path(out).exists()


@pytest.mark.parametrize("broken", ["sparky", "sparklina"])
@pytest.mark.parametrize("portable", [True, False])
def test_every_worker_is_checked_before_plan(tmp_path, monkeypatch, broken, portable):
    from prismaquant import pact_campaign_plan, pact_campaign_reconcile as controller

    stages = {} if portable else dict(plan=dict(placement="x86_64"), capture=dict(exclusive="gb10"),
                                     wire=dict(placement="host:dl380g10"))
    paths = dict(x86_64="/x/python", aarch64="/arm/python", sparky="/spark/python")
    spec, out = recipe(tmp_path, stages=stages, python=paths)
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: (
        dict(fixed_members={}, stacks={}, topology_sha256="a" * 64), dict(blocks=[dict(module="a", members=["a"])])))
    records, seen = tmp_path / "records", {}

    def probe(host, argv):
        assert host not in seen
        assert argv[5] == "--python-map" and json.loads(argv[6]) == paths
        seen[host] = argv[-2:]
        assert not (records / "pins/intents").exists()
        if host == broken:
            raise FileNotFoundError("missing python")
        return f"{host} " + {"dl380g10": "/x/python", "sparky": "/spark/python"}[host]

    with pytest.raises(ValueError, match=broken):
        controller.run_campaign(spec, out, until="wire", backend=SimpleNamespace(
            check_worker=probe, host_capacity=dag_flux_backend._CAPACITY.copy),
                                records=records, ledger=tmp_path / "ledger")
    assert seen["dl380g10"] == ("--check-worker", "host")
    assert seen[broken] == ("--check-worker", "host" if portable else "container")
    assert not Path(out).exists() and not records.exists()


def test_reject_unknown_revision_before_publication(tmp_path):
    from prismaquant import pact_campaign_reconcile as controller

    spec, out = recipe(tmp_path, revisions=dict(stag1=2))
    with pytest.raises(ValueError, match="execution.revisions.*stag1"):
        controller.run_campaign(spec, out, until="plan", backend=SimpleNamespace(host_capacity=dag_flux_backend._CAPACITY.copy),
                                records=tmp_path / "records", ledger=tmp_path / "ledger")
    assert not Path(out).exists()


def test_python_changes_only_the_launch_command(tmp_path):
    from prismaquant import pact_campaign_reconcile as controller

    spec, out = recipe(tmp_path)
    _, docs = controller._recipe(Path(spec), "capture")

    def bind(python):
        docs["execution"]["python"] = python
        graph = controller._graph(docs, Path(out), "capture")
        plan = graph.bind("plan", {}, {})
        refs = plan.accepted(dict(plan_inputs=dict(sha256="1" * 64), topology=dict(sha256="2" * 64)))
        child = graph.bind("capture", dict(plan=plan), dict(plan=refs))
        return [(job.spec.node_key, job.attempt(1).argv) for job in (plan, child)]

    alias = tmp_path / "python"
    alias.symlink_to(sys.executable)
    first = bind(sys.executable)
    for python in (str(alias), dict(x86_64="/x/python", aarch64="/arm/python")):
        changed = bind(python)
        for (key, argv), (other, launch) in zip(first, changed, strict=True):
            assert key == other and len(bytes.fromhex(key)) == 32
            assert argv != launch and argv[-5:] == launch[-5:]


def test_node_keys_ignore_the_source_commit_and_follow_revisions_and_inputs(tmp_path, monkeypatch):
    """A source or comment edit keeps completed nodes. A revision bump or another input pin invalidates them."""
    from prismaquant import pact_campaign_reconcile as controller

    spec, out = recipe(tmp_path)
    seen = []

    def preview(graph, plan, saved, gate):
        planned = graph.bind("plan", {}, {})
        refs = planned.accepted(dict(plan_inputs=dict(sha256="1" * 64), topology=dict(sha256="2" * 64)))
        other = planned.accepted(dict(plan_inputs=dict(sha256="3" * 64), topology=dict(sha256="2" * 64)))
        capture = [graph.bind("capture", dict(plan=planned), dict(plan=r)).spec.node_key for r in (refs, other)]
        seen.append((plan["source"], planned.spec.node_key, *capture))
        return plan | dict(exit_code=0)

    monkeypatch.setattr(controller, "_preview_campaign", preview)
    for commit in ("1" * 40, "2" * 40):
        monkeypatch.setattr(dag_flux_backend.flux, "_source_git", lambda *_, c=commit: c)
        controller.run_campaign(spec, out, until="capture", dry_run=True)
    configure(spec, revisions=dict(capture=2))
    controller.run_campaign(spec, out, until="capture", dry_run=True)
    (first, plan, capture, moved), (second, *same), (_, revised_plan, revised, _) = seen
    assert first != second and same == [plan, capture, moved]
    assert capture != moved and revised_plan == plan and revised != capture


def test_internal_pins_check_path_type_and_size_without_a_digest(tmp_path):
    import os
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.pact_campaign_jobs import job_pins
    pinned_bytes, read_pin, verify_pin = controller.pinned_bytes, controller.read_pin, controller.verify_pin

    raw, base = b'{"a": 1}', tmp_path.resolve()
    (base / "pins").mkdir()
    (base / "pins/doc.json").write_bytes(raw)
    digest = dict(path="pins/doc.json", sha256=sha256(raw).hexdigest())
    internal = (dict(path="pins/doc.json"), dict(path="pins/doc.json", size=len(raw)), dict(path=str(base / "pins/doc.json")))
    assert pinned_bytes(base, digest) == raw
    for record in internal:
        assert verify_pin(base, record) == base / "pins/doc.json"
        assert pinned_bytes(base, record, allow_size_only=True) == raw
        with pytest.raises(ValueError, match="names no SHA-256 digest"):  # the default of every other reader
            read_pin(base, record)
    assert read_pin(base, internal[1], allow_size_only=True) == {"a": 1}
    # Preflight and workers read both internal forms at one absolute path. A container mounts its directory.
    absolute = str(base / "pins/doc.json")
    assert controller._resolve_pins(dict(x=list(internal[:2]), y="pins/doc.json"), base) == dict(
        x=[dict(path=absolute), dict(path=absolute, size=len(raw))], y="pins/doc.json")
    mounts = set()
    assert job_pins(dict(a=internal[1], b=internal[0]), base, directories=mounts) == dict(
        a=dict(path=absolute, size=len(raw)), b=dict(path=absolute))
    assert mounts == {base / "pins"}
    (base / "link").symlink_to(base / "pins")
    (base / "pins/alias").symlink_to(base / "pins/doc.json")
    os.mkfifo(base / "pins/fifo")
    with pytest.raises(ValueError, match="invalid internal pin"):
        verify_pin(base, digest)
    for record in ("pins/doc.json", dict(path="pins/doc.json", size=len(raw) + 1), dict(path="pins/doc.json", size=True),
                   dict(path="pins/alias"), dict(path="link/doc.json"), dict(path=str(base / "link/doc.json")),
                   dict(path="pins/fifo"), dict(path=os.path.relpath(base / "pins/doc.json", base / "elsewhere")),
                   dict(path="pins/./doc.json"),
                   dict(path="pins/doc.json", bytes=len(raw))):
        for check in (lambda: verify_pin(base, record), lambda: pinned_bytes(base, record, allow_size_only=True)):
            with pytest.raises(ValueError, match="regular file|invalid internal pin"):
                check()
    with pytest.raises(ValueError, match="regular file"):
        controller._resolve_pins(dict(path="pins/doc.json", size=len(raw) + 1), base)


def test_release_refuses_a_size_mode_merged_export_and_a_writable_tree(tmp_path):
    from types import SimpleNamespace
    from prismaquant import pact_campaign_reconcile as controller

    codec, write = controller.codec, controller.write
    manifest = dict(export_identity=dict(options=dict(verify_digests=False)),
                    merged_from=[dict(index=0, path="part-0", output_sizes={"model.safetensors": 7})])
    ref = write(tmp_path / "arm", "serving_manifest.json", codec.encoded(manifest))
    binding = write(tmp_path, "binding.json", codec.encoded(dict(manifest_sha256=ref["sha256"], files={
        "part-00000-model.safetensors": 7})))
    package = write(tmp_path, "pinned.json", codec.encoded(dict(exports=[dict(checkpoint="arm", binding=binding)])))
    from prismaquant.pact_campaign_plan import require_merged_partition
    with pytest.raises(ValueError, match="digest-sealed"):
        require_merged_partition(manifest, require_digests=True)
    with pytest.raises(ValueError, match="legacy exported frames cannot be verified"):
        controller._verify_package(tmp_path / "revisions", dict(package, path=str(tmp_path / package["path"])))
    # A reused release tree must keep the seal that the controller installed.
    result = tmp_path / "1/result"
    (result / "revisions").mkdir(parents=True)
    (result / "revisions/file").write_bytes(b"release")
    bound = SimpleNamespace(root=tmp_path, spec=SimpleNamespace(operation="verify", node_key="a" * 64),
                            digest="b" * 64, request={"spec": {}})
    tree = controller.artifact_tree_sha256(result, seal=True)
    (tmp_path / "1/completion.json").write_text(json.dumps(dict(request="b" * 64, key="a" * 64, attempt=1, tree=tree)))
    try:
        for path in (None, result / "revisions/file", result / "revisions", result):
            if path is not None:
                path.chmod(path.stat().st_mode | 0o200)
            with pytest.raises(ValueError, match="release tree is writable" if path else "reserved output role"):
                controller.CampaignStore.verify(bound, SimpleNamespace(attempt=1), lambda *_: {"tree": {}}, install=False)
            if path is not None:
                path.chmod(path.stat().st_mode & ~0o222)
    finally:
        for path in (result, result / "revisions"):
            path.chmod(0o700)


def test_worker_checks_host_dependencies_only_for_host_stages(monkeypatch):
    from prismaquant import pact_campaign_reconcile as controller

    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    assert controller.main(["run", "--check-worker", "container"]) == 0
    with pytest.raises(ImportError, match="scipy.optimize"):
        controller.main(["run", "--check-worker", "host"])


def test_saved_status_and_replay_need_no_live_job_or_local_ledger(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from types import SimpleNamespace

    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_protocol import JobState, JobStatus
    from prismaquant.dag_protocol import SubmissionRecord

    spec, out = recipe(tmp_path)
    db = tmp_path / "ledger"
    backend = SimpleNamespace(jobs={}, records={}, host_capacity=dag_flux_backend._CAPACITY.copy,
                              reconcile=lambda key: backend.records.get(key),
                              poll=lambda ids: backend.jobs, reclaim_expired_leases=lambda **kw: None)
    records = tmp_path / "domain"

    def make_plan(spec, base, output):
        (output / "topology.json").write_bytes(b'{"blocks":["A"]}')
        (output / "plan_inputs.json").write_text(json.dumps(dict(
            model=spec["model"], tensor_parallel=1, config_sha256=sha256(b"{}").hexdigest(),
            topology_sha256=sha256(b'{"blocks":["A"]}').hexdigest())))

    def submit(job, *, after):
        assert not after and not backend.jobs
        record = SubmissionRecord(job.node_key, "plan-id")
        backend.records[job.node_key] = record
        monkeypatch.setenv("OUT", str(records / job.node_key / str(job.attempt)))
        assert pact_campaign.main(list(job.argv[4:])) == 0
        backend.jobs[record.submission_id] = JobStatus(JobState.SUCCEEDED)
        return record

    monkeypatch.setitem(vars(pact_campaign), "build_campaign_plan", make_plan)
    backend.submit = submit
    monkeypatch.setattr(controller, "time", SimpleNamespace(time=lambda: 33, sleep=lambda _: None))
    kwargs = dict(backend=backend, ledger=db, records=records, until="plan")
    first = controller.run_campaign(spec, out, **kwargs)
    assert first["exit_code"] == 0 and first["first_unmet"] is None
    attempt = first["attempts"]["plan"]
    assert attempt["logs"] == [str(records / attempt["key"] / "1" / stream) for stream in ("stdout", "stderr")]
    db.unlink()
    backend.records.clear()
    monkeypatch.setattr(backend, "poll", lambda ids: pytest.fail("queried prior attempt"))
    assert pact_campaign.main(["status", out]) == 0
    assert json.loads(capsys.readouterr().out)["observed_at"] == 33 and not db.exists()
    assert controller.run_campaign(spec, out, dry_run=True, until="plan")["missing"] == []
    assert not db.exists()
    assert controller.run_campaign(spec, out, **kwargs)["exit_code"] == 0
    assert len(backend.jobs) == 1
    intent = records / "pins/intents" / f"{attempt['key']}.1.json"
    original = intent.read_bytes()
    assert json.loads(original)["spec"]["argv"][0] == sys.executable
    configure(spec, python={"default": "/another/python"})
    assert controller.run_campaign(spec, out, **kwargs)["exit_code"] == 0
    assert intent.read_bytes() == original and len(backend.jobs) == 1
    changed = json.loads(original)
    changed["spec"]["argv"][0] = "/another/python"
    intent.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="conflicting terminal pin"):
        controller.run_campaign(spec, out, **kwargs)
    intent.write_bytes(original)
    root = Path(out) / "objects" / attempt["key"] / "1/result"
    with monkeypatch.context() as patch:  # The commit is not part of a node key, so another commit keeps the node.
        patch.setattr(dag_flux_backend.flux, "_source_git", lambda *_: "2" * 40)
        assert controller.run_campaign(spec, out, dry_run=True, until="plan")["missing"] == []
    # An internal stage tree is not sealed. A removed file still changes its path and size fingerprint.
    assert all(p.stat().st_mode & 0o200 for p in [root, *root.iterdir()])
    (root / "topology.json").unlink()
    assert pact_campaign.main(["run", spec, out, "--dry-run", "--until", "plan"]) == 2
    assert "output tree changed" in capsys.readouterr().out
    changed = controller.run_campaign(spec, out, **kwargs)
    assert changed["exit_code"] == 2 and changed["first_unmet"] == "plan"
    assert len(backend.jobs) == 1


def test_actual_per_case_binding_refuses_prefill_without_changing_decode(tmp_path):
    from dataclasses import asdict
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_reconciler import CampaignStatus
    from prismaquant.pact_campaign_mixed import pqx_block_options
    from prismaquant.pact_v2_binder import PQX_BYTE_SCOPE, decode_workload
    from tests.pact_v2_fixtures import BLEND, WIDE, pin

    units = {"x": dict(structure="dense", in_features=128, out_features=128)}
    costs = {"x": {"EXL3_K4": dict(b2=1, phase_ms={"1": 1})}}
    blocks = list(pqx_block_options(units, costs, gated=True, degree=1, phase_ms={}))
    fixed = dict(fixed_wire=0, fixed_resident=[0])
    schedule = dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, blocks=blocks, fixed=fixed, **fixed)
    decode = dict(workload=asdict(decode_workload()), objective="decode_ms", caps=asdict(WIDE))
    mix = dict(decode, objective="workload_ms", workload=asdict(BLEND))
    spec = dict(schedule=asdict(pin(tmp_path, "schedule", schedule)), goal="optimum", limits={},
                cases=dict(decode=decode, mix=mix))
    with pytest.raises(ValueError, match="without a commingling receipt"):
        controller.coverage(spec | {"receipt": {}})
    missing = controller.coverage(spec)
    assert missing.keys() == {"mix"} and missing["mix"]["objective"] == "workload_ms"
    why, = missing["mix"]["errors"]
    assert "PQX phases must match workload M values" in why
    result = controller.campaign_snapshot(dict(nodes=["solve"]), CampaignStatus(coverage=missing), tmp_path)
    assert result["exit_code"] == 5 and result["reason"] == "INSUFFICIENT_COVERAGE"
    assert controller.coverage(dict(spec, cases=dict(decode=decode))) == {}


def test_canary_cannot_substitute_for_full_receipt_even_with_the_same_roster(tmp_path):
    from prismaquant.pact_campaign_reconcile import accept

    arms = {"base": {"purpose": "canary"}}
    (tmp_path / "protocol.json").write_text(json.dumps(dict(arms=arms)))
    with pytest.raises(ValueError, match="purpose"):
        accept("stage2", dict(arms=arms), tmp_path)


def test_replay_retains_exact_decimal_and_never_enters_controller(tmp_path, monkeypatch):
    spec = tmp_path / "replay.json"
    decimal = "0.10000000000000000000001"
    spec.write_text('{"solve":{"cases":{"test":{"balanced_selection":{"p":' + decimal + '}}}}}')
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    monkeypatch.setattr(pact_campaign, "replay_campaign", lambda spec, base, output:
                        (output / "exact").write_text(spec["solve"]["cases"]["test"]["balanced_selection"]["p"]))
    out = tmp_path / "historical"
    pact_campaign.main(["replay", str(spec), str(out)])
    assert (out / "exact").read_text() == decimal


def test_tree_recovery_and_contested_install_never_replace_winner(tmp_path):
    from prismaquant.artifact_store import ArtifactStore, artifact_tree_sha256
    from prismaquant.io_buffers import rename_new_at
    store = ArtifactStore(tmp_path)
    stage = tmp_path / "stage"
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"first")
    expected = artifact_tree_sha256(stage)
    winner = store.install(stage, "result", expected, rename_new_at=rename_new_at)
    assert store.install(stage, "result", expected, rename_new_at=rename_new_at) == winner
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"other")
    with pytest.raises(ValueError, match="conflicting"):
        store.install(stage, "result", artifact_tree_sha256(stage), rename_new_at=rename_new_at)
    assert (winner / "inner/pin").read_bytes() == b"first"
    assert (stage / "inner/pin").read_bytes() == b"other"
    (winner / "inner").chmod(0o700)
    (winner / "inner/pin").unlink()
    winner.chmod(0o700)
    with pytest.raises(ValueError, match="conflicting"):
        store.install(tmp_path / "gone", "result", expected, rename_new_at=rename_new_at)
    (stage / "loop").symlink_to(stage)
    with pytest.raises(ValueError, match="regular"):
        artifact_tree_sha256(stage)


@pytest.mark.parametrize("degree", [1, 2])
def test_canary_proof_uses_only_joined_evidence(tmp_path, degree):
    from pathlib import Path
    from prismaquant import pact_campaign_reconcile as controller

    output = tmp_path / "result"
    row = dict(manifest={"sha256": "e" * 64}, census=[], trials=[])
    expected = {}
    for rank in range(degree):
        for kind in ("census", "trials"):
            raw = f"{kind}-{rank}".encode()
            row[kind].append(dict(path=f"/unmounted/measure/{kind}-{rank}.json", sha256=sha256(raw).hexdigest()))
            name = f"base/rank-{rank}.data" if degree == 2 else "base.data"
            expected[output / kind / name] = raw

    def join(argv):
        assert argv[0] == "join-stage2" and Path(argv[2]) == output
        for dest, raw in expected.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)

    controller._execute(join, "canary", dict(arms={"base": row}), output)
    proof = json.loads((output / "execution_order.json").read_bytes())
    assert proof["manifest_sha256"] == "e" * 64 and len(proof["ranks"]) == degree
    for rank, refs in enumerate(proof["ranks"]):
        for kind in ("census", "trials"):
            ref = refs[kind]
            assert not Path(ref["path"]).is_absolute()
            path = (output / ref["path"]).resolve(strict=True)
            assert path.is_relative_to(output) and path.read_bytes() == f"{kind}-{rank}".encode()
            assert sha256(path.read_bytes()).hexdigest() == ref["sha256"]


def test_relative_package_pin_resolves_once(tmp_path):
    from pathlib import Path
    from prismaquant import pact_campaign_reconcile as controller

    spec = Path(recipe(tmp_path)[0])
    document = json.loads(spec.read_bytes())
    package = tmp_path / "specs/package.json"
    package.parent.mkdir()
    (tmp_path / "package").rename(package)
    document["package"]["path"] = "specs/package.json"
    spec.write_text(json.dumps(document))
    _, docs = controller._recipe(spec, "verify")
    assert docs["package_pin"] == dict(path=str(package), sha256=sha256(package.read_bytes()).hexdigest())
    document["package_pin"] = document["package"]
    spec.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="exactly one"):
        controller._recipe(spec, "verify")
    del document["package"]
    spec.write_text(json.dumps(document))
    assert controller._recipe(spec, "verify")[1]["package_pin"] == docs["package_pin"]
    del document["package_pin"]
    spec.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="exactly one"):
        controller._recipe(spec, "package")
    package.write_text(json.dumps(dict(variant="blackwell", exports=[dict(checkpoint="../model")],
                                       mtp_source=dict(directory="mtp-checkpoint"))))
    document["package"] = dict(path="specs/package.json", sha256=sha256(package.read_bytes()).hexdigest())
    spec.write_text(json.dumps(document))
    template = controller._recipe(spec, "verify")[1]["package"]
    assert template["exports"] == [dict(checkpoint=str(tmp_path / "model"))]
    assert template["mtp_source"]["directory"] == str(package.parent / "mtp-checkpoint")


@pytest.mark.parametrize("failure", ["lost-ack", "broker-restart", "missing-record"])
def test_operator_resolves_only_unknown_attempt_and_can_revise(tmp_path, monkeypatch, capsys, failure):
    from types import SimpleNamespace
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_protocol import JobState, JobStatus, SubmissionRecord
    from prismaquant.dag_reconciler import ControllerLedger
    from contextlib import closing

    spec, out = recipe(tmp_path)
    records, ledger = tmp_path / "records", tmp_path / "db"
    state = JobState.UNKNOWN
    submitted, released = {}, set()

    def submit(job, *, after):
        assert not after and job.node_key not in submitted
        record = SubmissionRecord(job.node_key, None if failure == "lost-ack" else "saved-id")
        submitted[job.node_key] = record
        return record

    backend = SimpleNamespace(submit=submit, reconcile=submitted.get, host_capacity=dag_flux_backend._CAPACITY.copy,
        poll=lambda ids: {sid: JobStatus(state) for sid in ids},
        reclaim_expired_leases=lambda **kw: released.update(kw["terminal"]),
        acquire_exclusive_lease=lambda host, owner, ttl: dag_flux_backend.ExclusiveLease("sparky", owner, 123))
    monkeypatch.setattr(controller, "time", SimpleNamespace(time=lambda: 33, sleep=lambda _: None))
    opts = dict(backend=backend, records=records, ledger=ledger)
    configure(spec, resources=dict(output_bytes=1, filesystem=str(tmp_path), exclusive="gb10"))
    saved = controller.run_campaign(spec, out, until="plan", **opts)
    key, = submitted
    assert saved["exit_code"] == 4 and saved["attempts"]["plan"]["state"] == "UNKNOWN"
    with closing(ControllerLedger(ledger)) as db:
        assert db.db.execute("SELECT bytes FROM claims").fetchall() == [(1,)]
    if failure != "lost-ack":
        state = JobState.RUNNING
        with pytest.raises(ValueError, match="UNKNOWN"):
            controller.resolve_campaign(out, "plan", **opts)
        state = JobState.UNKNOWN
    if failure == "missing-record":
        backend.reconcile = lambda key: None
        backend.poll = lambda ids: pytest.fail("polled an ID without a native record")
    resolve = controller.resolve_campaign
    monkeypatch.setattr(controller, "resolve_campaign", lambda **args: resolve(**args, **opts))
    with pytest.raises(SystemExit):
        pact_campaign.main(["resolve", out, "plan"])
    assert not released
    assert pact_campaign.main(["resolve", out, "plan", "--abandon"]) == 0
    assert json.loads(capsys.readouterr().out)["reason"] == "ABANDONED"
    assert released == {(key, 1)}
    pin = json.loads((records / "pins" / f"{key}.1.json").read_bytes())
    assert pin["submission_id"] == saved["attempts"]["plan"]["id"]
    with closing(ControllerLedger(ledger)) as db:
        assert db.db.execute("SELECT * FROM claims").fetchall() == []
    assert controller.run_campaign(spec, out, until="plan", **opts)["reason"] == "UNCLASSIFIED"
    assert len(submitted) == 1
    backend.reconcile = submitted.get
    backend.poll = lambda ids: {sid: JobStatus(state) for sid in ids}
    configure(spec, revisions=dict(plan=2))
    new = controller.run_campaign(spec, out, until="plan", **opts)["attempts"]["plan"]["key"]
    assert new != key and len(submitted) == 2
    assert json.loads((Path(out) / "objects" / new / "request.json").read_bytes())["revision"] == 2


def test_worker_refuses_two_jobs_before_launch(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_jobs, pact_campaign_reconcile as controller

    def jobs(spec, base, output, published, **kwargs):
        output.mkdir(parents=True)
        (output / "jobs.json").write_text('[{},{}]')

    monkeypatch.setattr(pact_campaign_jobs, "jobs", jobs)
    monkeypatch.setattr(controller.subprocess, "run", lambda *_a, **_k: pytest.fail("started a container"))
    plan = controller.write(tmp_path, "plan.json", b'{"tensor_parallel":1}')
    request = dict(plan_inputs=dict(plan, path=str(tmp_path / "plan.json")), arms=dict(gold=dict(kind="teacher")), measurement={})
    with pytest.raises(ValueError, match="exactly one"):
        controller._measure(None, "stage4", request, tmp_path)


def test_guard_exit_reaches_worker_and_status(tmp_path, monkeypatch):
    import subprocess
    from prismaquant import pact_campaign_reconcile as controller
    import errno

    def refuse(*args):
        raise OSError(errno.ENOMEM, "device budget")

    spec, out = recipe(tmp_path)
    monkeypatch.setitem(vars(pact_campaign), "build_campaign_plan", refuse)
    with pytest.raises(SystemExit) as refused:
        pact_campaign.main(["plan", spec, out])
    assert refused.value.code == 3
    key = "a" * 64
    native = tmp_path / "records" / key / "1"
    native.mkdir(parents=True)
    monkeypatch.setenv("OUT", str(native))
    monkeypatch.setenv("FLUX_JOB_ID", "101")
    request = tmp_path / key / "request.json"
    request.parent.mkdir()
    request.write_text(json.dumps(dict(schema="prismaquant.pact_job.v1", name="wire[shard]", spec={})))

    def launch(*args):
        raise subprocess.CalledProcessError(refused.value.code, ["launcher"])

    monkeypatch.setattr(controller, "_measure", launch)
    assert controller.run_worker(None, "wire", request, sha256(request.read_bytes()).hexdigest(), "1") == 3
    failure = json.loads((native / "failure.json").read_bytes())
    assert (failure["failure"], failure["operation"], failure["payload_exit"]) == ("RESOURCE_REFUSAL", "wire", 3)


@pytest.mark.parametrize("role", ["tree", "@result"])
def test_private_result_fence_and_reserved_roles(tmp_path, role):
    from types import SimpleNamespace
    from prismaquant.pact_campaign_reconcile import CampaignStore, artifact_tree_fingerprint

    directory = tmp_path / "1"
    result = directory / "result"
    result.mkdir(parents=True)
    (result / "file").write_bytes(b"payload")
    bound = SimpleNamespace(root=tmp_path, spec=SimpleNamespace(operation="capture", node_key="a" * 64),
                            digest="b" * 64, request={"spec": {}})
    (directory / "completion.json").write_text(json.dumps(dict(
        request=bound.digest, key=bound.spec.node_key, attempt=1, tree=artifact_tree_fingerprint(result))))
    with pytest.raises(ValueError, match="reserved output role"):
        CampaignStore.verify(bound, SimpleNamespace(attempt=1), lambda *_: {role: {}}, install=True)
    # An internal stage tree is fingerprinted by path and size and is never sealed.
    assert all(p.stat().st_mode & 0o200 for p in (result, result / "file"))
    (result / "file").write_bytes(b"payload!")
    with pytest.raises(ValueError, match="output tree changed"):
        CampaignStore.verify(bound, SimpleNamespace(attempt=1), lambda *_: {role: {}}, install=True)


def test_stage4_binds_teacher_logits_and_joins_only_accepted_arms(tmp_path):
    from prismaquant import pact_campaign_reconcile as controller

    arms = dict(base=dict(kind="teacher"), control=dict(kind="uniform", uniform_endpoint="u"),
                candidate=dict(kind="pact", case="c", point_id="p"))
    docs = dict(draw={}, selection=dict(stage4=dict(arms=arms), select={}))
    plan = controller.write(tmp_path, "plan_inputs.json", b'{"tensor_parallel":1,"expert_parallel":1}')
    point = {k: dict(path=f"c/{k}.json", sha256=k[0] * 64) for k in ("frontier", "proposal", "assignment")}
    summary = controller.write(tmp_path, "summary.json", json.dumps(dict(cases=dict(c=dict(
        frontier=point["frontier"], points=dict(p=dict(proposal=point["proposal"], assignment=point["assignment"])))))).encode())
    parents = dict(plan=dict(plan_inputs=dict(plan, path=str(tmp_path / plan["path"])), topology={}),
                   price=dict(prices={}), stage2=dict(scope={}, receipt={}),
                   solve=dict(summary=dict(summary, path=str(tmp_path / summary["path"]))))
    accepted = {}
    for name, arm in arms.items():
        node = f"stage4[{name}]"
        request = controller._prepare(docs, node, parents | ({"stage4[base]": accepted["stage4[base]"]} if accepted else {}))
        assert list(request["arms"]) == [name]
        output = tmp_path / node
        path = output / "work" / f"stage4-{name}"
        # The DAG teacher binds its plan, not a Stage 2 scope.
        binding = dict(plan_inputs_sha256=plan["sha256"], model_sha256="m" * 64)
        if name == "base":
            logits = controller.write(path, "teacher_logits.json", json.dumps(dict(windows=[1, 2], **binding)).encode())
        else:
            logits = request["arms"][name]["teacher_logits"]
            assert controller._doc(logits)["windows"] == [1, 2]
            binding = {}
        assert name != "candidate" or request["arms"][name]["frontier"]["sha256"] == point["frontier"]["sha256"]
        controller.write(path, "arm.json", json.dumps(dict(
            arm_name=name, **arm, verdict="pass", runtime=dict(tp=1, ep=1), teacher_logits=logits, **binding)).encode())
        accepted[node] = controller.accept("stage4", request, output)
    request = controller._prepare(docs, "stage4", accepted)
    out = tmp_path / "joined"
    controller._execute(None, "stage4", request, out)
    parents["stage4"] = controller.accept("stage4", request, out)
    selection = controller._prepare(docs, "select", parents | dict(solve=dict(summary={})))
    assert controller._doc(selection["teacher"])["arm_name"] == "base"
    assert [controller._doc(ref)["arm_name"] for ref in selection["arms"]] == ["control", "candidate"]


@pytest.mark.parametrize("tp,ep,routed", [(1, 2, True), (2, 1, True), (2, 1, False)])
def test_preview_reserves_the_spark_pair_for_every_serving_row(tmp_path, monkeypatch, capsys, tp, ep, routed):
    from prismaquant import pact_campaign_plan

    spec, out = recipe(tmp_path)
    configure(spec, section="plan", tensor_parallel=tp, expert_parallel=ep)
    configure(spec, section="package", variant="blackwell", variants={"blackwell": {"case": "mixed"}})
    topology = dict(blocks=[dict(module="router", members=["left", "right"])])
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda plan, _: (
        dict(plan, stacks={"router": {"experts": 2}} if routed else {}, fixed_members={}, topology_sha256="a" * 64,
             expert_units=dict(left=dict(expert=0), right=dict(expert=1)) if routed else {}), topology))
    argv = ["run", spec, out, "--dry-run"]
    assert pact_campaign.main(argv) == 0
    nodes = json.loads(capsys.readouterr().out)["nodes"]
    assert set(nodes["package"]["after"]) == {"plan", "stage1", "price", "solve", "report", "select"}
    for name in ("measure[uniform]", "stage4[teacher]", "stage4[uniform]", "stage4[pact]"):
        req = nodes[name]["resources"]
        assert (req["nodes"], req["exclusive"], req["gpus"]) == (2, "gb10", 1)
    for name in ("stage2", "stage4"):
        assert (nodes[name]["resources"]["gpus"], nodes[name]["resources"]["nodes"]) == (0, 1)
    for name in ("measure", "stage4[teacher]"):
        configure(spec, stages={name: {"placement": "host:sparky"}})
        assert pact_campaign.main(argv) == 2
        assert "2 eligible Spark hosts" in capsys.readouterr().out
    configure(spec, stages={}, distributed=dict(master_port=31337))
    configure(spec, section="plan", teacher_reference_mode="streamed_native")
    assert pact_campaign.main(argv) == 0
    nodes = json.loads(capsys.readouterr().out)["nodes"]
    assert nodes["stage4[teacher]"]["resources"]["nodes"] == 1
    assert nodes["stage4[uniform]"]["resources"]["nodes"] == nodes["stage4[pact]"]["resources"]["nodes"] == 2
    for t, e, world in ([(1, 3, 3), (2, 2, 4)] if routed else [(3, 1, 3)]):
        configure(spec, section="plan", tensor_parallel=t, expert_parallel=e)
        assert pact_campaign.main(argv) == 2
        assert f"{world} eligible Spark hosts" in capsys.readouterr().out
    configure(spec, section="plan", tensor_parallel=1, expert_parallel=1)
    for args in (argv, [*argv, "--until", "plan"]):
        assert pact_campaign.main(args) == 2
        assert "distributed" in capsys.readouterr().out and not Path(out).exists()


def test_ep_workers_isolate_rank_outputs_and_publish_once(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_reconcile as controller

    key = "a" * 64
    native = tmp_path / "records" / key / "1"
    native.mkdir(parents=True)
    plan = tmp_path / "plan.json"
    plan.write_text('{"tensor_parallel":1,"expert_parallel":2}')
    request = tmp_path / key / "request.json"
    request.parent.mkdir()
    request.write_text(json.dumps(dict(schema="prismaquant.pact_job.v1", name="measure[uniform]",
                                       spec=dict(plan_inputs=controller._file(plan)))))
    digest = sha256(request.read_bytes()).hexdigest()
    for name, value in dict(OUT=native, FLUX_JOB_ID=101, FLUX_JOB_NNODES=2, FLUX_JOB_SIZE=2,
                            FLUX_TASK_LOCAL_ID=0).items():
        monkeypatch.setenv(name, str(value))
    def measure(run, stage, spec, output):
        controller.write(output, "evidence", b"measured")
    monkeypatch.setattr(controller, "_measure", measure)
    monkeypatch.setenv("FLUX_TASK_RANK", "1")
    monkeypatch.setenv("FLUX_TASK_LOCAL_ID", "1")
    assert controller.run_worker(None, "measure", request, digest, "1") == 2
    assert list(request.parent.iterdir()) == [request]
    monkeypatch.setenv("FLUX_TASK_LOCAL_ID", "0")
    assert controller.run_worker(None, "measure", request, digest, "1") == 0
    assert (request.parent / "1-rank-1/stage/evidence").read_bytes() == b"measured"
    assert not list(request.parent.glob("*/completion.json"))
    monkeypatch.setenv("FLUX_TASK_RANK", "0")
    assert controller.run_worker(None, "measure", request, digest, "1") == 0
    receipt = json.loads((request.parent / "1/completion.json").read_bytes())
    assert receipt == dict(key=key, attempt=1, request=digest, tree=controller.artifact_tree_fingerprint(request.parent / "1/stage"))


def test_ep_census_checks_world_and_expert_coordinates():
    from prismaquant import pact_campaign_reconcile as controller

    plan = dict(tensor_parallel=1, expert_parallel=2, stacks={"router": {"experts": 2}})
    runtime = dict(tp=1, ep=2, world_size=2)
    census = dict(rank=1, world_rank=1, ep_rank=1, tp_rank=0, runtime=runtime, measurement={}, export_binding_sha256="e" * 64)
    def bind(**change):
        controller._bind_rank_census(plan, census | change, {"sha256": "e" * 64}, {}, 1)
    bind()
    for change in (dict(rank=True), dict(world_rank=0), dict(ep_rank=0), dict(tp_rank=1),
                   dict(runtime=dict(tp=1, ep_size=2, world_size=2)), dict(runtime=dict(runtime, ep=1)),
                   dict(runtime=dict(runtime, world_size=1)), dict(measurement=dict(world_size=4))):
        with pytest.raises(ValueError):
            bind(**change)


def test_package_template_binds_accepted_pins_and_revision_tree(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_reconcile as controller

    def put(name, **data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())

    topo = put("topology", ep_size=2)
    plan = put("plan", topology_sha256=topo["sha256"], tensor_parallel=1, expert_parallel=2, file_backed_tables=["table"])
    catalog = put("catalog", plan_inputs=plan)
    prices = put("prices", inputs=dict(plan_inputs=plan, topology=topo, catalog=catalog))
    solved = put("solved", cases={"mixed": {}})
    report = put("summary", prices_sha256=prices["sha256"], solved=solved)
    selection = put("selection", selected={"label": "mixed"})
    parents = dict(plan=dict(plan_inputs=plan, topology=topo), stage1=dict(catalog=catalog), price=dict(prices=prices),
                   solve=dict(summary=solved), report=dict(summary=report), select=dict(selection=selection))
    docs = dict(package=dict(variant="blackwell", flagship="mixed", variants={"blackwell": {"case": "mixed"}}))
    for bad in ({}, dict(docs, package_pin=report)):
        with pytest.raises(ValueError, match="exactly one"):
            controller._prepare(bad, "package", parents)
    request = controller._prepare(docs, "package", parents)
    output = tmp_path / "result"
    catalog_api = controller.pact_checkpoint_catalog

    def package(argv):
        verb, path, dest = argv
        assert verb == "package" and Path(path) == output / "package.json" and not Path(path).stat().st_mode & 0o222
        raw = Path(path).read_bytes()
        spec = json.loads(raw)
        assert spec["variants"]["blackwell"] == dict(case="mixed", prices=prices, summary=report)
        assert spec["campaign"] == dict(plan_inputs=plan, topology=topo, catalog=catalog, prices=prices,
                                        report=report, solved=solved, selection=selection)
        index = json.dumps(dict(package_sha256=sha256(raw).hexdigest())).encode()
        files = {"catalog": {"manifests/index.json", "manifests/serving.json", "sensitivity.json"},
                 "main": {*catalog_api.LOADER_FILES, catalog_api.REVISION_README, "manifests/index.json", "sensitivity.json"}}
        revisions = {}
        for revision, names in files.items():
            revisions[revision] = {}
            for name in names:
                data = index if name == "manifests/index.json" else b"payload"
                controller.write(Path(dest) / revision, name, data)
                revisions[revision][name] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
        controller.write(Path(dest), "upload-plan.json", json.dumps(dict(
            schema="prismaquant.pact_checkpoint_catalog.upload.v1", revisions=revisions)).encode())

    # Exercise the real file roster and digest verifier with small stand-ins for model bytes.
    monkeypatch.setattr(catalog_api, "_verify_catalog_revisions", lambda *args: None)
    controller._execute(package, "package", request, output)
    refs = controller.accept("package", request, output)
    assert refs["package"] == dict(path=str(output / "package.json"), sha256=sha256((output / "package.json").read_bytes()).hexdigest())
    tree = dict(path=str(output), sha256=controller.artifact_tree_sha256(output))
    verify = controller._prepare(docs, "verify", dict(package=dict(refs, tree=tree)))
    controller._execute(None, "verify", verify, tmp_path / "verification")
    assert json.loads((tmp_path / "verification/verified.json").read_bytes()) == dict(package=refs["package"], revisions=tree)
    for role in ("plan_inputs", "topology", "catalog", "prices", "solved", "report", "selection"):
        with pytest.raises(ValueError, match="SHA-256"):
            controller.accept("package", dict(request, **{role: put("other", selected={"label": "other"})}), output)
        path = Path(request[role]["path"])
        original = path.read_bytes()
        path.write_bytes(b"{}")
        with pytest.raises(ValueError, match="SHA-256"):
            controller.accept("package", request, output)
        path.write_bytes(original)
    (output / "revisions/main/config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="file identity differs"):
        controller.accept("package", request, output)
    with pytest.raises(ValueError, match="revision tree changed"):
        controller._execute(None, "verify", verify, tmp_path / "replay")


def test_draw_options_propagates_and_checks_token_scope():
    from prismaquant.pact_campaign_reconcile import _draw_options
    draw = dict(capture=dict(measurement=dict(capture_hout_diag=True)),
                stage1=dict(measurement=dict(token_scope="all")))
    assert _draw_options(draw, "capture")["measurement"]["token_scope"] == "all"
    assert "token_scope" not in _draw_options(dict(capture=dict(measurement=dict()),
                                                   stage1=dict(measurement=dict(token_scope="all"))),
                                              "capture").get("measurement", {})
    with pytest.raises(ValueError, match="conflicting token_scope"):
        _draw_options(dict(token_scope="completion", stage1=dict(measurement=dict(token_scope="all"))), "capture")


def test_native_preflight_allows_planless_families_and_keeps_pqx_plan_guard(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_reconciler import CampaignStatus

    probes = []

    class FakeFluxBackend:
        def __init__(self, checkout, records, *, fleet=None, ordered_map=map):
            self._source = dict(commit="1" * 40)
            self.map_checks = ordered_map

        def host_capacity(self):
            return dag_flux_backend._CAPACITY.copy()

        def check_worker(self, host, argv):
            probes.append((host, argv[-2:]))
            return f"{host} {sys.executable}"

    class DoneReconciler:
        def __init__(self, graph, *_a, **_kw):
            self._nodes = tuple(graph.nodes)
            self.telemetry = SimpleNamespace(summarize=lambda: None)

        def reconcile(self):
            return CampaignStatus(accepted={n: {} for n in self._nodes})

    monkeypatch.setattr(dag_flux_backend, "FluxBackend", FakeFluxBackend)
    monkeypatch.setattr(controller, "require_share", lambda _path: None)
    monkeypatch.setattr(controller, "Reconciler", DoneReconciler)

    # Real planless G3 recipe enters _family -> g3_dag.g3_recipe (no docs["plan"]).
    arm = tmp_path / "arm.json"
    arm_bytes = json.dumps(dict(schema="prismaquant.g3_v2/1", device="cpu")).encode()
    arm.write_bytes(arm_bytes)
    g3 = tmp_path / "g3.json"

    def write_g3(**execution):
        g3.write_text(json.dumps(dict(
            schema="prismaquant.g3_campaign.v1",
            execution=dict(resources=dict(cores=1, memory_gib=1, walltime_s=60), **execution),
            arms=dict(base=dict(path=arm.name, sha256=sha256(arm_bytes).hexdigest())),
        )))

    controller._worker_checks.cache_clear()
    try:
        write_g3()
        opts = dict(until="g3_preflight", ledger=tmp_path / "ledger", records=tmp_path / "records")
        assert controller.run_campaign(g3, tmp_path / "g3-out", **opts)["exit_code"] == 0
        assert probes == [("dl380g10", ("--check-worker", "host"))]
        # Identical invocation hits _worker_checks cache; execution change misses it.
        assert controller.run_campaign(g3, tmp_path / "g3-out", **opts)["exit_code"] == 0
        assert len(probes) == 1
        write_g3(revisions=dict(g3_preflight=2))
        assert controller.run_campaign(g3, tmp_path / "g3-out", **opts)["exit_code"] == 0
        assert len(probes) == 2

        # Planless family with runtime section (e.g. dsv41_campaign.v1) invalidates cache on runtime change.
        real_family = controller._family
        runtime_doc = dict(wheel="v1")

        def planless_with_runtime(spec, until):
            raw, docs, build, target, targets = real_family(spec, until)
            return raw, docs | dict(runtime=dict(runtime_doc)), build, target, targets

        with monkeypatch.context() as patch:
            patch.setattr(controller, "_family", planless_with_runtime)
            assert controller.run_campaign(g3, tmp_path / "dsv-out", **opts)["exit_code"] == 0
            assert len(probes) == 3
            runtime_doc["wheel"] = "v2"
            assert controller.run_campaign(g3, tmp_path / "dsv-out", **opts)["exit_code"] == 0
            assert len(probes) == 4

        # pact_campaign.v1 keeps its PQX plan guard and fails closed on non-PQX lanes before probing.
        pact_dir = tmp_path / "pact"
        pact_dir.mkdir()
        spec, out = recipe(pact_dir)
        assert controller.run_campaign(spec, out, until="plan", ledger=tmp_path / "ledger2",
                                       records=tmp_path / "records2")["exit_code"] == 0
        assert len(probes) == 5
        configure(spec, section="plan", lane="legacy")
        with pytest.raises(ValueError, match="native preflight requires a PQX plan"):
            controller.run_campaign(spec, out, until="plan", ledger=tmp_path / "ledger2", records=tmp_path / "records2")
        assert len(probes) == 5
    finally:
        controller._worker_checks.cache_clear()
