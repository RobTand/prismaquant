"""Check the DAG against the launcher's actual job documents."""
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import read_pin, write
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE


def plan_graph(monkeypatch, docs, root, until, commit, refs):
    from prismaquant import pact_campaign_plan, pact_campaign_reconcile as controller

    documents = tuple(read_pin(root, refs[k]) for k in ("plan_inputs", "topology"))
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: documents)
    return controller._graph(docs, root, until, commit)


@pytest.mark.parametrize("platform,wide", [
    ("x86_64-rocm", True), ("x86_64-rocm", False), ("aarch64-cuda", True),
])
def test_wire_job_limits_experts_by_discrete_vram(tmp_path, campaign_checkout, put, platform, wide):
    """One CPU, under 1 MiB of metadata. Keep the 64 experts in one shard."""
    from prismaquant import pact_campaign

    model = tmp_path / "model"
    model.mkdir()
    units = {f"moe.{i}.w1": dict(expert=i, rows=512, cols=2048) for i in range(64)}
    if wide:
        units["moe.32.w1"].update(rows=2304, cols=5120)
    topology = put("topology", dict(blocks=[dict(module="moe", members=list(units))]))
    env = dict(capture=dict(image=QWEN4_IMAGE), serving=dict(image=QWEN4_IMAGE), producers={platform: QWEN4_IMAGE})
    plan = put("plan", dict(model=str(model), topology_sha256=topology["sha256"], stacks={"moe": {}},
        expert_units=units, fixed_members={}, environment=env, architectures=[QWEN4_ARCH], shared_files={}))
    put("request", dict(stage="wire-shard", plan_inputs=plan, topology=topology, measurement={},
                        experts_per_shard=64, work_dir=str(tmp_path / "work")))
    output = tmp_path / "jobs"
    pact_campaign.main(["jobs", str(tmp_path / "request"), str(output)])
    row, = json.loads((output / "jobs.json").read_bytes())
    job = read_pin(output, row["spec"])
    assert (job["producer_platform"], job["start"], job["end"]) == (platform, 0, 64)
    if platform == "aarch64-cuda":
        assert "moe_batch_cap" not in job
    elif wide:
        assert job["moe_batch_cap"] == 8
    else:
        assert job["moe_batch_cap"] >= 64


def test_saved_worker_boots_with_flux_environment(tmp_path, campaign_checkout, monkeypatch):
    """One CPU, 1 GiB. Run the real wire join with only the Flux environment."""
    import shutil
    import subprocess
    import tessera
    from prismaquant import campaign_container_spec, flux_jobs as flux, pact_campaign, pact_campaign_reconcile as controller
    from prismaquant.rust_engines import DEFAULT_MANIFESTS_PATH, locate_engine
    from prismaquant.tessera_producer_tree import write_source_manifest

    checkout, commit = campaign_checkout
    root = Path(pact_campaign.__file__).resolve().parents[1]
    launcher = "tools/pact_host_stage.py"
    (checkout / "tools").mkdir()
    shutil.copyfile(root / launcher, checkout / launcher)
    copy = dict(dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(root / "prismaquant", checkout / "prismaquant", **copy)
    # The isolated worker inherits no engine overrides. Give its checkout the
    # same pinned catalog and I/O libraries that Bazel supplied to the parent.
    index = checkout / "prismaquant" / DEFAULT_MANIFESTS_PATH.name
    manifest = json.loads(index.read_bytes())
    build = manifest["architectures"][platform.machine()]
    build["crates"] = {name: build["crates"][name] for name in ("pq-catalog-rs", "pq-io-rs")}
    for name, entry in build["crates"].items():
        entry["path"], entry["sha256"] = locate_engine(name)
    index.write_bytes(codec.encoded(manifest))
    pins = campaign_container_spec.TESSERA_PINS_ROOT
    producer, = pins.iterdir()
    shutil.copytree(Path(tessera.__file__).parent, producer / "src/tessera", **copy)
    marker = tmp_path / "imported"
    package = producer / "src/tessera/__init__.py"
    with package.open("a") as module:
        module.write(f"\nfrom pathlib import Path\nPath({str(marker)!r}).write_text(__file__)\n")
    write_source_manifest(producer, producer.name)
    spec = checkout / "prismaquant/campaign_container_spec.py"
    spec.write_text(spec.read_text().replace('Path("/mnt/shared/tessera-pins")', f"Path({str(pins)!r})"))
    monkeypatch.setattr(controller, "__file__", str(checkout / "prismaquant/pact_campaign_reconcile.py"))

    def pinned(name, doc):
        return dict(write(tmp_path, name, codec.encoded(doc)), path=str(tmp_path / name))

    topology = pinned("topology.json", dict(blocks=[dict(module="proj", members=["proj"])]))
    model = dict(model=str(tmp_path), tensor_parallel=1)
    preview = dict(model, stacks={}, fixed_members={}, topology_sha256=topology["sha256"],
                   config_sha256=pinned("config.json", {})["sha256"])
    plan = pinned("plan_inputs.json", preview)
    refs = dict(plan_inputs=plan, topology=topology)
    docs = dict(plan={}, execution=dict(python=sys.executable, resources=dict(output_bytes=4096)),
                draw=dict(wire=dict(experts_per_shard=1)))
    graph = plan_graph(monkeypatch, docs, tmp_path, "wire", commit, refs)
    assert graph.accept("plan", model, tmp_path)["plan_inputs"]["sha256"] == plan["sha256"]
    (tmp_path / "plan_inputs.json").write_bytes(codec.encoded(dict(preview, stacks={"other": {}})))
    with pytest.raises(ValueError, match="worker plan differs from preflight"):
        graph.accept("plan", model, tmp_path)
    (tmp_path / "plan_inputs.json").write_bytes(codec.encoded(preview))
    shard = pinned("shard", dict(block="proj"))
    parents = {"plan": refs, "wire[wire-proj-0-1]": {"shard/proj-0-1": shard}}
    bound = graph.bind("wire", {p: SimpleNamespace(spec=SimpleNamespace(node_key=codec.sha256(p))) for p in parents}, parents)
    job = bound.attempt(1, write=True)
    native = tmp_path / "records" / job.node_key / "1"
    monkeypatch.setattr(flux, "_SHARED_ROOT", tmp_path)
    monkeypatch.setattr(flux, "_source_identity", lambda path: dict(checkout=str(path), commit=commit))
    monkeypatch.setattr(flux, "_profile_identity", lambda _: dict(uri="local:///test"))
    monkeypatch.setattr(flux, "_flux_run", lambda args, **kw: subprocess.CompletedProcess(args, 0, "101", ""))
    flux.submit_job(job.argv, checkout=checkout, resources=flux.FluxResources(1, 1, 0, 60), record_dir=native)
    argv = json.loads((native / "launch.json").read_bytes())["argv"]

    def launch():
        return subprocess.run(argv, cwd=checkout, capture_output=True, text=True, timeout=90,
                              env={"PATH": "/usr/bin:/bin", "OUT": str(native), "FLUX_JOB_ID": "101"})

    result = launch()
    assert result.returncode == 0, result.stderr
    assert Path(marker.read_text()) == package
    assert argv[:3] == [sys.executable, "-I", "-B"]
    assert json.loads((bound.root / "1/result/roster.json").read_bytes()) == {"proj-0-1": shard}
    assert json.loads((bound.root / "1/completion.json").read_bytes())["request"] == bound.digest
    probe = subprocess.run([*argv[:5], "--check-worker"], cwd=checkout, capture_output=True, text=True,
                           timeout=90, env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    assert probe.returncode == 0 and probe.stdout.strip() == sys.executable, probe.stderr
    profile = dict(python={platform.machine(): sys.executable, "default": "/wrong/python"})
    mapped = controller._worker_launcher(profile)
    checked = subprocess.run([*mapped, "--check-worker", "host"], cwd=checkout, capture_output=True, text=True,
                             timeout=90, env=flux._environment(native, {}))
    assert checked.returncode == 0 and checked.stdout.split()[-1] == sys.executable, checked.stderr
    assert not list(checkout.rglob("*.pyc")) and not list(producer.rglob("*.pyc"))
    package.write_text("raise RuntimeError('unchecked import')")
    refused = launch()
    assert refused.returncode != 0 and "differs from its provisioned manifest" in refused.stderr
    assert "unchecked import" not in refused.stderr


def test_portable_launcher_resolves_on_the_worker(monkeypatch, tmp_path):
    import runpy
    import socket
    from prismaquant import pact_campaign_reconcile as controller

    tool = runpy.run_path(str(Path(controller.__file__).resolve().parents[1] / "tools/pact_host_stage.py"))
    monkeypatch.setitem(tool["_spec"], "pinned_tessera_mount", lambda *_: dict(source=str(tmp_path)))
    (tmp_path / "tessera").mkdir()
    (tmp_path / "tessera/__init__.py").touch()
    paths = {name: str(tmp_path / name) for name in ("sparky", "aarch64", "default")}
    for path in paths.values():
        Path(path).symlink_to(sys.executable)

    def worker(host, arch):
        monkeypatch.setattr(socket, "gethostname", lambda: host + ".fleet")
        monkeypatch.setattr(platform, "machine", lambda: arch)
        launcher = controller._worker_launcher(dict(python=paths))
        args = ["--worker", "plan", "request", "digest", "1"]
        argv, env = tool["host_stage_command"]("run", [*launcher[5:], *args], environ={}, executable=launcher[0])
        assert argv[-6:] == ["run", *args] and env["PYTHONNOUSERSITE"] == "1"
        return argv[0]

    assert worker("sparky", "aarch64") == paths["sparky"]
    assert worker("sparklina", "aarch64") == paths["aarch64"]
    assert worker("dl380g10", "x86_64") == paths["default"]
    del paths["default"]
    with pytest.raises(ValueError, match="dl380g10"):
        worker("dl380g10", "x86_64")
    paths["sparky"] = str(tmp_path / "absent")
    with pytest.raises(ValueError, match="sparky"):
        worker("sparky", "aarch64")


def test_dag_rows_preserve_platform_and_planned_bundle_host(tmp_path, campaign_checkout, put, monkeypatch):
    """One CPU, under 8 MiB of row data. Use the production planner and launcher arguments."""
    from prismaquant import pact_campaign_reconcile as controller

    def pinned(name, value):
        ref = put(name, value)
        return dict(ref, path=str(tmp_path / name))

    model = tmp_path / "model"
    model.mkdir()
    blocks = [dict(module=f"layers.{i}.dense", members=[f"proj{i}"], layer_index=i // 3) for i in range(6)]
    topo = pinned("topology", dict(blocks=blocks))
    images = {"aarch64-cuda": QWEN4_IMAGE, "x86_64-rocm": "registry/amd@sha256:" + "b" * 64}
    env = dict(capture=dict(image=QWEN4_IMAGE), serving=dict(image=QWEN4_IMAGE), producers=images)
    plan = pinned("plan", dict(model=str(model), topology_sha256=topo["sha256"], stacks={}, fixed_members={},
                               environment=env, architectures=[QWEN4_ARCH], shared_files={}, tensor_parallel=1))
    profile = pinned("profile", dict(plan_inputs_sha256=plan["sha256"], boundary_slot_bytes=1,
        layers=[dict(forward_s=1, reverse_s=2, score_s=3)] * 2,
        hosts=[dict(name=host, device_bytes=128_000_000_000) for host in ("sparklina", "sparky")]))
    draw = dict(wire=dict(experts_per_shard=1), stage1=dict(experts_per_shard=1, stage1_planning=profile))
    docs = dict(plan={}, draw=draw, execution=dict(resources=dict(output_bytes=10),
        stages={"wire[wire-layers.1.dense-0-1]": dict(walltime_s=912)}))
    planned = dict(plan_inputs=plan, topology=topo)
    graph = plan_graph(monkeypatch, docs, tmp_path, "stage1", "commit", planned)
    checked = []

    def probe(host, argv):
        checked.append((host, argv[-1]))
        return f"{host} {sys.executable}"

    backend = SimpleNamespace(check_worker=probe)
    for digest in ("tree-a", "tree-a", "tree-b"):
        controller._preflight(graph, docs, backend, controller._worker_checks(tmp_path, "commit", digest))
    assert checked == [("dl380g10", "host"), ("sparky", "host"), ("sparklina", "host"), ("celestia", "container")] * 2
    launched = {}

    def launch(argv, check):
        assert check and argv[:3] == [sys.executable, "-m", "tools.tessera_campaign_container"]
        assert argv[6:9] == ["python3", "-m", "prismaquant.pact_campaign"]
        dest = Path(argv[-1])
        assert dest.name not in launched
        payload = json.loads(Path(argv[-2]).read_bytes())
        launched[dest.name] = json.loads(argv[4]), payload
        if argv[-3] == "wire-shard":
            ref = write(dest, "wire-shard.json", codec.encoded(dict(inputs=payload)))
            write(dest, "wire-shard.pin.json", codec.encoded(ref))
        else:
            assert len(payload["shards"]) == 3
            for shard in payload["shards"]:
                wire = read_pin(dest, shard["wire_shard"])
                assert wire["inputs"]["block"] == shard["block"]

    monkeypatch.setattr(controller, "subprocess", SimpleNamespace(run=launch))
    accepted = dict(plan=planned, capture=dict(hessian_reference=pinned("hessian", {})))
    for name, node in graph.nodes.items():
        stage = name.partition("[")[0]
        if name in accepted or name == "stage1":
            continue
        request = graph.prepare(name, {p: accepted[p] for p in node.after})
        output = tmp_path / name / "result"
        controller._execute(None, stage, request, output)
        if stage == "wire":
            accepted[name] = controller.accept(stage, request, output)
        if name != "wire":
            generated, = json.loads((output / "jobs/jobs.json").read_bytes())
            assert generated["placement"] == node.resource_req.placement
    assert set(launched) == {*(f"wire-layers.{i}.dense-0-1" for i in range(6)), "b2-chunk-0-l0-0", "b2-chunk-1-l1-1"}
    for i, platform in enumerate(("aarch64-cuda", "x86_64-rocm", "aarch64-cuda") * 2):
        launch, payload = launched[f"wire-layers.{i}.dense-0-1"]
        assert launch["producer_platform"] == payload["producer_platform"] == platform
        assert launch["container"]["image"] == images[platform]
    assert graph.nodes["wire[wire-layers.1.dense-0-1]"].resource_req.walltime_s == 912
    assert graph.nodes["stage1[b2-chunk-0-l0-0]"].resource_req.placement == "host:sparklina"
    assert graph.nodes["stage1[b2-chunk-1-l1-1]"].resource_req.placement == "host:sparky"
