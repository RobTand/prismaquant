"""Check the DAG against the launcher's actual job documents."""
import json
from pathlib import Path
from types import SimpleNamespace

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import read_pin, write
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE


def test_dag_rows_preserve_platform_and_planned_bundle_host(tmp_path, campaign_checkout, put, monkeypatch):
    """One CPU, under 8 MiB of row data. Use the production planner and launcher arguments."""
    from prismaquant import pact_campaign_reconcile as controller

    def pinned(name, value):
        ref = put(name, value)
        return dict(ref, path=str(tmp_path / name))

    model = tmp_path / "model"
    model.mkdir()
    blocks = [dict(module=f"layers.{i}.dense", members=[f"proj{i}"], layer_index=i) for i in range(2)]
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
    graph = controller._graph(docs, tmp_path, "stage1", "commit", planned)
    launched = {}

    def launch(argv, check):
        assert check and argv[2] == "tools.tessera_campaign_container"
        dest = Path(argv[-1])
        assert dest.name not in launched
        payload = json.loads(Path(argv[-2]).read_bytes())
        launched[dest.name] = json.loads(argv[4]), payload
        if argv[-3] == "wire-shard":
            ref = write(dest, "wire-shard.json", codec.encoded(dict(inputs=payload)))
            write(dest, "wire-shard.pin.json", codec.encoded(ref))
        else:
            shard, = payload["shards"]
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
    assert set(launched) == {"wire-layers.0.dense-0-1", "wire-layers.1.dense-0-1", "b2-chunk-0-l0-0", "b2-chunk-1-l1-1"}
    for i, platform in enumerate(("aarch64-cuda", "x86_64-rocm")):
        launch, payload = launched[f"wire-layers.{i}.dense-0-1"]
        assert launch["producer_platform"] == payload["producer_platform"] == platform
        assert launch["container"]["image"] == images[platform]
    assert graph.nodes["wire[wire-layers.1.dense-0-1]"].resource_req.walltime_s == 912
    assert graph.nodes["stage1[b2-chunk-0-l0-0]"].resource_req.placement == "host:sparklina"
    assert graph.nodes["stage1[b2-chunk-1-l1-1]"].resource_req.placement == "host:sparky"
