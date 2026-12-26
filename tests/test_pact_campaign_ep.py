"""Cross-module PACT worker and offload tests. Use one CPU and up to 2 GiB of RAM."""
import pytest


def _ep_plan():
    return dict(tensor_parallel=1, expert_parallel=2, stacks={"router": dict(layer=0, experts=4, source="router")},
                runtime_modules={"router": "model.layers.0.mlp.experts"},
                engine_options=dict(enable_expert_parallel=True), shared_files={})


def _worker(rank):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    local = {"router": [[0, 1], [2, 3]][rank]}
    return dict(world_size=2, world_rank=rank, tp_size=1, tp_rank=0, ep_size=2, ep_rank=rank,
                host=f"worker-{rank}", global_expert_order={"router": [0, 1, 2, 3]},
                local_expert_ids=local, local_expert_map_sha256=codec.sha256(local))


def test_external_ep_executor_preserves_tensor_geometry():
    from tools.pact_runtime_measure import serving_options
    spec = dict(checkpoint="/weights")
    plan = _ep_plan()
    opts = serving_options(plan, spec)
    assert (opts["distributed_executor_backend"], opts["tensor_parallel_size"],
            opts["data_parallel_size"], opts["enable_expert_parallel"]) == ("external_launcher", 1, 2, True)
    for ep in (0, -1, True, 1, 2.0):
        with pytest.raises(ValueError):
            serving_options(dict(plan, expert_parallel=ep), spec)
    for extra in ({}, {"enable_expert_parallel": 1}, {"enable_expert_parallel": True, "data_parallel_size": 1},
                  {"distributed_executor_backend": "uni"}, {"trust_remote_code": True}):
        with pytest.raises(ValueError):
            serving_options(dict(plan, engine_options=extra), spec)
    for tp, backend in [(1, "uni"), (2, "mp")]:
        legacy = serving_options(dict(tensor_parallel=tp, shared_files={}), spec)
        assert legacy["distributed_executor_backend"] == backend and "data_parallel_size" not in legacy


@pytest.mark.parametrize("stacks", [{}, {"router": {}}])
def test_external_tp_workers_use_tensor_ranks_without_expert_maps(monkeypatch, stacks):
    import sys
    from types import SimpleNamespace
    import torch.distributed as dist
    from tools import pact_runtime_measure as measure

    plan = dict(tensor_parallel=2, stacks=stacks, shared_files={})
    spec = dict(checkpoint="/weights")
    monkeypatch.setenv("WORLD_SIZE", "2")
    options = measure.serving_options(plan, spec)
    assert (options["distributed_executor_backend"], options["tensor_parallel_size"]) == ("external_launcher", 2)
    assert not options.keys() & {"enable_expert_parallel", "data_parallel_size"}
    for backend in ("mp", "uni"):
        with pytest.raises(ValueError, match="external_launcher"):
            measure.serving_options(plan, dict(spec, engine_options=dict(distributed_executor_backend=backend)))
    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="world size"):
        measure.serving_options(plan, spec)
    monkeypatch.delenv("WORLD_SIZE")
    assert measure.serving_options(plan, spec)["distributed_executor_backend"] == "mp"
    external = dict(spec, engine_options=dict(distributed_executor_backend="external_launcher"))
    assert measure.serving_options(plan, external)["distributed_executor_backend"] == "external_launcher"

    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: rank))
    def probe():
        return SimpleNamespace(_prismaquant_pact_probe=SimpleNamespace(rank=rank, inventory=lambda label: (rank, label)))
    def apply(worker):
        nonlocal rank, peer
        rank = 1
        peer = worker(probe())
        rank = 0
        return [worker(probe())]
    def gather(out, local, group):
        out[:] = [peer, local] if swapped else [local, peer]
    monkeypatch.setattr(dist, "all_gather_object", gather)
    rank, peer = 0, None
    request = dict(action="inventory", sequence=2, args=dict(labels=["q", "rank1/q"]), campaign_sha256="a" * 64)
    llm = SimpleNamespace(apply_model=apply)
    swapped = False
    assert measure._worker_replies(llm, plan, request, group) == [(0, "q"), (1, "rank1/q")]
    swapped = True
    with pytest.raises(ValueError, match="different runtime request"):
        measure._worker_replies(llm, plan, request, group)


@pytest.mark.parametrize("rank, fault, expected", [
    (0, ValueError, ["open", "serve"]), (1, SystemExit, ["open", "serve"]),
    (1, None, ["open", "serve", "close"]), (None, ValueError, ["open", "serve", "close"]),
])
def test_measure_arm_closes_only_when_workers_can_join(tmp_path, monkeypatch, rank, fault, expected):
    import sys
    from importlib import metadata
    from types import SimpleNamespace
    import torch
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
    from prismaquant.pact_campaign_io import INDEX, runtime_reply, write
    from tools import pact_runtime_measure as measure

    model = tmp_path / "model"
    shard = _table_checkpoint(model, False)
    topology = write(tmp_path, "topology", b"{}")
    plan = dict(tensor_parallel=2, expert_parallel=1, shared_files={}, model=str(model),
                topology_sha256=topology["sha256"], config_sha256=file_sha256hex(model / "config.json"),
                index_sha256=file_sha256hex(model / INDEX))
    spec = dict(kind="teacher", image="test", checkpoint=str(model), topology=topology,
                plan_inputs=write(tmp_path, "plan", codec.encoded(plan)),
                source_files=write(tmp_path, "source", codec.encoded({shard.name: file_sha256hex(shard)})))
    monkeypatch.setattr(measure, "require_spark_host", lambda: None)
    monkeypatch.setattr(measure, "serving_identity", lambda *a: ({}, {"native_extensions": []}, b"{}"))
    monkeypatch.setattr(measure, "measured_environment", lambda *a, **kw: None)
    monkeypatch.setattr(measure, "_verify_built_extensions_in_container", lambda *a: (None, None))
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda paths: None)
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
    actions, replies = [], []

    def apply(worker):
        request = worker.keywords["request"]
        actions.append(request["action"])
        replies[:] = [runtime_reply(dict(request, rank=r), lambda: r) for r in range(2)]
        return replies if rank is None else [replies[rank]]

    def gather(rows, local, group):
        rows[:] = [local, local] if isinstance(local, tuple) else replies

    def engine(**options):
        assert options["distributed_executor_backend"] == ("mp" if rank is None else "external_launcher")
        return SimpleNamespace(apply_model=apply)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=engine, SamplingParams=dict))
    if rank is None:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    else:
        group = SimpleNamespace(rank=rank, world_size=2, cpu_group=object())
        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_world_group=lambda: group))
        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)

    error = fault("teacher failed") if fault else None

    def serve(*args, **kwargs):
        actions.append("serve")
        if error:
            raise error

    monkeypatch.setattr("prismaquant.pact_campaign_gold.served_arm", serve)
    if fault:
        with pytest.raises(fault) as caught:
            measure._measure_arm("stage4", spec, tmp_path, tmp_path)
        assert caught.value is error
    else:
        try:
            raise LookupError
        except LookupError:  # A caller's exception must not suppress a successful close.
            measure._measure_arm("stage4", spec, tmp_path, tmp_path)
    assert actions == expected


def test_collect_external_workers_and_reject_unattested_experts(monkeypatch):
    import torch.distributed as dist
    from types import SimpleNamespace
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import runtime_reply
    from tools.pact_runtime_measure import _worker_replies

    request = dict(action="open", sequence=1, campaign_sha256="a" * 64)
    def reply(rank, row):
        return runtime_reply(dict(request, rank=rank), lambda: row)
    llm = SimpleNamespace(apply_model=lambda fn: [reply(0, _worker(0))])
    group = SimpleNamespace(world_size=2, cpu_group=object())
    other = [reply(1, _worker(1))]
    def gather(out, local, group):
        out[:] = [local, *other]
    monkeypatch.setattr(dist, "all_gather_object", gather)
    ranks = _worker_replies(llm, _ep_plan(), request, group)
    assert [(r["tp_rank"], r["ep_rank"], r["host"]) for r in ranks] == [(0, 0, "worker-0"), (0, 1, "worker-1")]
    for update in (dict(ep_rank=0), dict(world_rank=0), dict(world_size=3), dict(ep_size=1), dict(tp_size=True),
                   dict(global_expert_order={"router": [1, 0, 2, 3]}), dict(local_expert_map_sha256="a" * 64),
                   *[dict(local_expert_ids=ids, local_expert_map_sha256=codec.sha256(ids))
                     for ids in ({"router": [1, 3]}, {"router": [2]}, {})]):
        other[:] = [reply(1, _worker(1) | update)]
        with pytest.raises(ValueError):
            _worker_replies(llm, _ep_plan(), request, group)
    other.clear()
    with pytest.raises(ValueError, match="incomplete"):
        _worker_replies(llm, _ep_plan(), request, group)


def test_live_tp_copies_have_the_same_round_robin_partition(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import torch
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import runtime_result
    from tools import pact_runtime_measure as measure
    from tools.pact_runtime_measure import _ep_worker, _expert_inventory, require_expert_ranks

    plan = dict(_ep_plan(), tensor_parallel=2)
    plan["engine_options"]["expert_placement_strategy"] = "round_robin"
    world = SimpleNamespace(world_size=4)
    tp, ep = (SimpleNamespace(world_size=2) for _ in range(2))
    groups = SimpleNamespace(get_world_group=lambda: world, get_tp_group=lambda: tp, get_dp_group=lambda: ep)
    monkeypatch.setitem(sys.modules, "vllm.distributed", groups)
    module = SimpleNamespace(global_num_experts=4)
    probe = SimpleNamespace(live={"router": module})
    rows = []
    for rank in range(4):
        world.rank = rank
        ep.rank_in_group, tp.rank_in_group = divmod(rank, 2)
        module.expert_map = torch.tensor([0, -1, 1, -1] if rank < 2 else [-1, 0, -1, 1])
        rows.append(_expert_inventory(probe, plan["stacks"]))
    require_expert_ranks(plan, rows)
    assert [r["local_expert_ids"]["router"] for r in rows] == [[0, 2], [0, 2], [1, 3], [1, 3]]
    module.expert_map = torch.tensor([-1, 0, 1, -1])
    rows[-1] = _expert_inventory(probe, plan["stacks"])
    with pytest.raises(ValueError, match="partition"):
        require_expert_ranks(plan, rows)
    module.expert_map = torch.tensor([0, 0, -1, -1])
    with pytest.raises(ValueError, match="slots"):
        _expert_inventory(probe, plan["stacks"])

    # A resident EP teacher dispatches no Tessera operator, so LiveProbe holds no stack. The model holds the maps.
    world.rank = ep.rank_in_group = tp.rank_in_group = 0
    module.expert_map = torch.tensor([0, -1, 1, -1])
    named = {plan["runtime_modules"]["router"] + ".routed_experts": module}
    teacher = SimpleNamespace(named_modules=lambda: named.items())
    monkeypatch.setattr(measure, "worker_action", lambda model, action, args: setattr(
        model, "_prismaquant_pact_probe", SimpleNamespace(live={}, model=model)))
    request = dict(action="open", args=dict(scratch=str(tmp_path)), sequence=1, campaign_sha256="a" * 64)
    stacks = {name: plan["runtime_modules"][name] for name in plan["stacks"]}
    row = runtime_result(codec.sha256(dict(request, rank=0)), _ep_worker(teacher, request, stacks))
    assert row["local_expert_ids"] == {"router": [0, 2]} and row["global_expert_order"] == {"router": [0, 1, 2, 3]}
    named.clear()
    with pytest.raises(ValueError, match="missing live expert map at router"):
        runtime_result(codec.sha256(dict(request, rank=0)), _ep_worker(teacher, request, stacks))


def test_tp2_ep2_worker_inventory_and_gather(monkeypatch):
    import sys
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from tools import pact_runtime_measure as measure

    plan = dict(_ep_plan(), tensor_parallel=2)
    world = SimpleNamespace(world_size=4, cpu_group=object())
    tp, ep = (SimpleNamespace(world_size=2) for _ in range(2))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(
        get_world_group=lambda: world, get_tp_group=lambda: tp, get_dp_group=lambda: ep))
    module = SimpleNamespace(global_num_experts=4)
    cuda = SimpleNamespace(max_memory_allocated=lambda: 4096)
    probe = SimpleNamespace(live={"router": module}, torch=SimpleNamespace(cuda=cuda))
    model = SimpleNamespace(_prismaquant_pact_probe=probe)
    monkeypatch.setattr(measure, "worker_action", lambda model, action, args: {})
    request = dict(action="inventory", args={}, sequence=2, campaign_sha256="a"*64)
    replies = []
    for r, (t, e, traffic) in enumerate([(0, 0, None), (1, 0, 0), (0, 1, 64), (1, 1, 128)]):
        world.rank, tp.rank_in_group, ep.rank_in_group = r, t, e
        module.expert_map = torch.tensor([0, 1, -1, -1] if e == 0 else [-1, -1, 0, 1])
        model.collective_bytes = traffic
        replies.append(measure._ep_worker(model, request, plan["runtime_modules"]))

    def gather(out, local, group):
        out[:] = [local, *replies[1:]]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    llm = SimpleNamespace(apply_model=lambda fn: replies[:1])
    rows = measure._worker_replies(llm, plan, request, world)
    assert [(r["tp_rank"], r["ep_rank"], r["world_rank"]) for r in rows] == [
        (0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 3)]
    assert [r["local_expert_ids"]["router"] for r in rows] == [[0, 1], [0, 1], [2, 3], [2, 3]]
    assert "collective_bytes" not in rows[0] and [r["collective_bytes"] for r in rows[1:]] == [0, 64, 128]
    measure.require_expert_ranks(plan, rows)
    with pytest.raises(ValueError, match="incomplete"):
        measure.require_expert_ranks(plan, rows[:-1])

    def reject_reply(change, error):
        replies[1]["result"] = rows[1] | change
        with pytest.raises(ValueError, match=error):
            measure.require_expert_ranks(plan, [reply["result"] for reply in replies])
        with pytest.raises(ValueError, match=error):
            measure._worker_replies(llm, plan, request, world)

    for value in (-1, True, False, 1.5, "64"):
        model.collective_bytes = value
        with pytest.raises(ValueError, match="collective_bytes"):
            measure._ep_worker(model, request, plan["runtime_modules"])
        reject_reply(dict(collective_bytes=value), "collective_bytes")
    for change in (dict(tp_rank=0, ep_rank=1), dict(tp_rank=0), dict(ep_rank=2), dict(world_rank=2),
                   dict(tp_rank=True), dict(ep_rank=False), dict(world_rank=True), dict(world_size=4.0)):
        reject_reply(change, "coordinates")

    for w, t, e in [(1, 0, 1), (3, 1, 0), (2, 2, 0), (1, -1, 1), (4, 0, 2), (-1, 1, -1),
                    (True, 1, 0), (1, True, 0), (1, 1, False), (1, 1.0, 0)]:
        world.rank, tp.rank_in_group, ep.rank_in_group = w, t, e
        with pytest.raises(ValueError, match="coordinates"):
            measure._expert_inventory(probe, plan["runtime_modules"])
    world.rank, tp.rank_in_group, ep.rank_in_group = 1, 1, 0
    for w, t, e in [(3, 2, 2), (0, 0, 2), (0, 2, 0), (2, True, 2), (2, 2, True), (4.0, 2, 2)]:
        world.world_size, tp.world_size, ep.world_size = w, t, e
        with pytest.raises(ValueError, match="positive integers|world_size"):
            measure._expert_inventory(probe, plan["runtime_modules"])


def _ep_stage2(root, change=None, *, fit_change=None, runtime_ep=2):
    import torch
    from safetensors.torch import save
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_v2_fixtures import BF, QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE, op_row

    def put(name, value):
        return write(root, name, codec.encoded(value))
    topo = put("topology", dict(blocks=[dict(module="router", group_name="router")], fixed_resident=[5, 5]))
    plan = dict(_ep_plan(), topology_sha256=topo["sha256"], architectures=[QWEN4_ARCH])
    inputs = dict(plan_inputs=put("plan", plan), topology=topo, source_files=put("files", {"model": "1"*64}),
                  fit_ids=write(root, "fit", save({"input_ids": torch.tensor([[1]])})),
                  gate_ids=write(root, "gate", save({"input_ids": torch.tensor([[2]])})), image=QWEN4_IMAGE)
    traces = write(root, "traces", save({"fit.layers.0.topk_ids": torch.tensor([[[0, 2]]])}))
    capture = put("capture", dict(inputs=inputs, routing_traces=traces))
    measurement = dict(source_files_sha256=inputs["source_files"]["sha256"], split="fit", ids_sha256=inputs["fit_ids"]["sha256"],
                       routing_sha256=traces["sha256"], route_capture_sha256=capture["sha256"],
                       plan_inputs_sha256=inputs["plan_inputs"]["sha256"], reps=8,
                       phases={"decode": dict(windows=[0], context_length=1)})
    runtime = dict(**QWEN4_CODE, tp=1, ep_size=2, world_size=2, flags={}, packages={}, execution_mode="eager",
                   decode_once="0", contract_sha256=installed_runtime_snapshot().sha256, image_digest=QWEN4_IMAGE.split("@")[1])
    if runtime_ep is not None:
        runtime["ep"] = runtime_ep
    roles = [dict(expert=i, wire=f"expert-{i}") for i in range(4)]
    fit = dict(tp_size=1, ep_size=2, ranks=[dict(rank=0), dict(rank=1)]) | (fit_change or {})
    manifest = put("manifest", dict(modules={"router": dict(roles=roles)}, totals=dict(per_rank=fit)))
    frames = [dict(router={f"expert-{i}": {"bytes": i + 4} for i in pair}) for pair in ([0, 1], [2, 3])]
    ranks = [dict(rank=r, tp_rank=0, ep_rank=r, local_expert_ids=_worker(r)["local_expert_ids"],
                  rank_frames_sha256=codec.sha256(frames[r])) for r in range(2)]
    export = put("export", dict(manifest_sha256=manifest["sha256"], plan_inputs_sha256=measurement["plan_inputs_sha256"],
        source_files_sha256=measurement["source_files_sha256"], rank_frames=frames,
        parallelism=dict(tp_size=1, ep_size=2, world_size=2, ranks=ranks)))
    arm = dict(manifest=manifest, export_binding=export, census=[], trials=[])
    for rank in range(2):
        prefix = "rank1/" if rank else ""
        label = prefix + BF + "_R1024/router"
        op = op_row(BF, "router", ["0.gate", "1.gate", "2.gate", "3.gate"], [1024]*4, rank=rank)
        op.update(structure="routed_moe", launches={"decode": ["kernel", "decoder"]})
        backings = [dict(rank=rank, backing=name, byte_count=size,
                         owners=[dict(operator=key, module=name, tensor="weight")])
                    for name, size, key in [("norm", 5, prefix + "stock"), ("router", 10 + rank, label)]]
        doc = dict(_worker(rank), rank=rank, runtime=runtime, graph_mode="none", peak_memory_bytes=20 + 4 * rank,
                   arm="fit", measurement=measurement, placement=dict(layout="uniform"), isolated_stream_prime_cycles=1000,
                   operators={label: op}, fixed_modules=["norm"], backings=backings, resident_cuda_bytes=15 + rank,
                   export_binding_sha256=export["sha256"], checkpoint_manifest_sha256=manifest["sha256"],
                   rank_frames_sha256=codec.sha256(frames[rank]), rank_wire_bytes={"router": [9, 13][rank]},
                   native_extensions={"fixture.so": "b"*64}, collective_bytes=64 * rank)
        if rank and change:
            doc.update(change)
        census = put(f"worker-{rank}", doc)
        arm["census"].append(census)
        rows = []
        for rep in range(8):
            ms = (7 if rank else 2) if rep % 2 else (3 if rank else 5)
            draw = dict(isolated={"router": ms}, whole=ms, left={}, right={}, joined={})
            rows.append(dict(phase="decode", rep=rep, order=["router"], A=draw, B=draw))
        arm["trials"].append(put(f"trial-{rank}", dict(census_sha256=census["sha256"], prime_cycles=1000,
                                                       measurement=measurement, rows=rows)))
    return plan, dict(inputs, routing_traces=traces, route_capture=capture, capture_image=QWEN4_IMAGE,
                      arms={"fit": arm}, scope=dict(checkpoint_kind="checkpoint", ep=2))


def test_ep_join_and_report_replay_each_rank(tmp_path):
    from prismaquant.pact_campaign_io import campaign_json, read_pin
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_report import _verify_ep_receipt, _catalog_parallelism

    plan, spec = _ep_stage2(tmp_path)
    out = tmp_path / "stage2"
    assemble_stage2(spec, tmp_path, out)
    receipt = read_pin(out, campaign_json((out / "receipt.pin.json").read_bytes()))
    assert receipt["scope"]["rank_ownership"] == ["rank0", "rank1"]
    runtime = read_pin(out, receipt["evidence"]["census/fit/rank-0"])["runtime"]
    assert runtime["ep"] == plan["expert_parallel"] == runtime["ep_size"] == 2
    summary = _verify_ep_receipt(plan, receipt, out)["arms"]["fit"]
    assert (summary["resident_by_rank"], summary["fixed_resident"], summary["max_resident_bytes"]) == ([15, 16], [5, 5], 16)
    assert summary["peak_memory_by_rank"] == [20, 24] and summary["peak_memory_bytes"] == 24
    second = summary["workers"][1]
    assert second["resident_module_bytes"] == {"norm": 5, "router": 11}
    assert (second["host"], second["collective_bytes"], second["rank_wire_bytes"]) == ("worker-1", 64, {"router": 13})
    assert [r["A"] for r in summary["paired_ms"]] == [5, 7] * 4
    assert read_pin(out, receipt["evidence"]["synchronous_isolated"]) == {"fit": {"decode": {"router": 6}}}
    fit = dict(tp_size=1, ep_size=2, ranks=[dict(rank=0), dict(rank=1)])
    _catalog_parallelism(plan, dict(fixed_resident=[5, 5]), fit)
    with pytest.raises(ValueError, match="fit ranks"):
        _catalog_parallelism(plan, {}, dict(fit, ranks=[dict(rank=0)]))
    with pytest.raises(ValueError, match="fit ranks"):
        _catalog_parallelism(plan, {}, dict(fit, ranks=[dict(rank=0), dict(rank=1, ep_rank=0)]))
    with pytest.raises(ValueError, match="world_size"):
        _catalog_parallelism(plan, {}, dict(fit, world_size=1))
    with pytest.raises(ValueError, match="rank count"):
        _catalog_parallelism(plan, dict(fixed_resident=[5]), fit)
    del receipt["evidence"]["census/fit/rank-1"]
    with pytest.raises(ValueError, match="EP evidence"):
        _verify_ep_receipt(plan, receipt, out)
    spec["arms"]["fit"]["trials"].pop()
    with pytest.raises(ValueError, match="rank roster"):
        assemble_stage2(spec, tmp_path, tmp_path / "missing")


def test_prices_bind_expert_parallel_world_ranks(tmp_path):
    from dataclasses import replace
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_io import campaign_json, read_pin
    from prismaquant.pact_campaign_prices import price_tp_degree
    from prismaquant.pact_campaign_receipt import assemble_stage2

    plan, spec = _ep_stage2(tmp_path)
    out = tmp_path / "stage2"
    assemble_stage2(spec, tmp_path, out)
    doc = read_pin(out, campaign_json((out / "receipt.pin.json").read_bytes()))
    scope = ComminglingReceipt.parse(doc, expected_scope=doc["scope"], directory=out).scope
    protocol = read_pin(out, doc["evidence"]["protocol"])
    parallel = protocol["parallelism"]
    assert (plan["tensor_parallel"], plan["expert_parallel"], scope.tensor_parallel) == (1, 2, 2)
    assert tuple(scope.rank_ownership) == ("rank0", "rank1") and parallel["arms"]["fit"]["resident_by_rank"] == [15, 16]
    assert price_tp_degree(plan, scope, protocol) == 1
    for change in (dict(tp_size=2), dict(ep_size=1), dict(world_size=1), dict(world_size=True), dict(tp_size=None)):
        with pytest.raises(ValueError, match="price parallelism differs"):
            price_tp_degree(plan, scope, protocol | {"parallelism": parallel | change})
    for refused, other in ((plan, {k: v for k, v in protocol.items() if k != "parallelism"}),
                           (plan, protocol | {"parallelism": None})):
        with pytest.raises(ValueError, match="price parallelism differs"):
            price_tp_degree(refused, scope, other)
    with pytest.raises(ValueError, match="price parallelism differs"):
        price_tp_degree(plan, replace(scope, rank_ownership=("rank1", "rank0")), protocol)
    for change in (dict(expert_parallel=1), dict(tensor_parallel=2), dict(expert_parallel=4)):
        with pytest.raises(ValueError, match="receipt rank count"):
            price_tp_degree(plan | change, scope, protocol)


def test_routed_ep2_prices_keep_world_rank_vectors(tmp_path):
    """One CPU, 64 MiB. TP=1, EP=2: one routed stack of 2 experts; each rank holds one expert."""
    import torch
    from safetensors.torch import save
    from prismaquant.commingling_receipt import ComminglingScope
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.model_profiles import profile_from_config
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from prismaquant.pact_campaign_plan import format_entry
    from prismaquant.pact_campaign_prices import assemble_prices
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_report import file_ref
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_v2_fixtures import BF, QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE

    def put(name, value):
        return write(tmp_path, name, codec.encoded(value))

    fmt, moe = BF + "_R1024", "model.layers.0.mlp.experts"
    roles = [dict(expert=e, role=f"{p}_proj", tensor=f"{moe}.{e}.{p}_proj.weight", rows=256, cols=256, q256=1024,
                  group="w2" if p == "down" else "w13", storage_expert=e, wire=f"{moe}.{e}.{p}_proj.wire",
                  cached_blob_sha256=f"{e}{i}" * 32, blob_bytes=40 + 3 * e + i)
             for e in range(2) for i, p in enumerate(("gate", "up", "down"))]
    units = [r["tensor"].removesuffix(".weight") for r in roles]
    block = dict(layer_index=0, module=moe, members=units, group_name=moe, operator_suffix=moe, input_alias="input",
                 candidate_formats=[[fmt, fmt]])
    topo = put("topology", dict(blocks=[block], edges=[], fixed_wire_manifest={}, fixed_resident=[5, 5]))
    plan = dict(_ep_plan(), stacks={moe: dict(layer=0, experts=2, source=moe)}, topology_sha256=topo["sha256"],
                architectures=[QWEN4_ARCH], fixed_members={}, source_keys={}, producer_modules={},
                expert_units={u: dict(tensor=u + ".weight") for u in units}, format_entries={fmt: format_entry(fmt)})
    plan["runtime_modules"] = {moe: profile_from_config(plan).to_vllm_internal_name(moe)}
    files = put("files", {"model": "1" * 64})
    inputs = dict(plan_inputs=put("plan", plan), topology=topo, source_files=files, image=QWEN4_IMAGE,
                  fit_ids=write(tmp_path, "fit", save({"input_ids": torch.tensor([[1]])})),
                  gate_ids=write(tmp_path, "gate", save({"input_ids": torch.tensor([[2]])})))
    traces = write(tmp_path, "traces", save({"fit.layers.0.topk_ids": torch.tensor([[[0, 1]]])}))
    capture = put("capture", dict(inputs=inputs, routing_traces=traces))
    measurement = dict(source_files_sha256=files["sha256"], split="fit", ids_sha256=inputs["fit_ids"]["sha256"],
                       routing_sha256=traces["sha256"], route_capture_sha256=capture["sha256"],
                       plan_inputs_sha256=inputs["plan_inputs"]["sha256"], reps=8,
                       phases={"decode": dict(windows=[0], context_length=1)})
    runtime = dict(**QWEN4_CODE, tp=1, ep=2, ep_size=2, world_size=2, flags={}, packages={}, execution_mode="eager",
                   decode_once="0", contract_sha256=installed_runtime_snapshot().sha256,
                   image_digest=QWEN4_IMAGE.split("@")[1])
    container = sum(r["blob_bytes"] for r in roles)
    fit = dict(tp_size=1, ep_size=2, ranks=[dict(rank=0), dict(rank=1)])
    manifest = put("manifest", dict(modules={moe: dict(family="TESSERA_BF16", roles=roles, container_bytes=container,
                                                       source_layout="unpacked_per_expert")},
                                    totals=dict(per_rank=fit, on_disk_bytes=container)))
    frames = [{moe: {r["wire"]: dict(bytes=r["blob_bytes"]) for r in roles if r["expert"] == e}} for e in range(2)]
    local = [{moe: [e]} for e in range(2)]
    ranks = [dict(rank=r, tp_rank=0, ep_rank=r, local_expert_ids=local[r], rank_frames_sha256=codec.sha256(frames[r]))
             for r in range(2)]
    export = put("export", dict(manifest_sha256=manifest["sha256"], plan_inputs_sha256=measurement["plan_inputs_sha256"],
                                source_files_sha256=files["sha256"], rank_frames=frames,
                                parallelism=dict(tp_size=1, ep_size=2, world_size=2, ranks=ranks)))
    arm = dict(manifest=manifest, export_binding=export, census=[], trials=[])
    launch = dict(symbol="kernel", decoder="decoder", platform="sm_121", contract="bf16_unquantized",
                  policy="TESSERA_BF16:resident", shape="M1:N512:K256", state="served", reason=None)
    wire_bytes = [sum(f["bytes"] for f in frame[moe].values()) for frame in frames]
    for rank in range(2):
        prefix = "rank1/" if rank else ""
        key = f"{prefix}{fmt}/{moe}"
        op = dict(rank=rank, modules=[moe], family=BF, structure="routed_moe", activation_contract="bf16_unquantized",
                  quantizer="bf16_unquantized", role_order=units, role_rows=[256] * 6, columns=256,
                  reference_rungs=[1024] * 6, alias="input", launches={"decode": ["kernel", "decoder"]})
        backings = [dict(rank=rank, backing=name, byte_count=size, owners=[dict(operator=owner, module=name, tensor="weight")])
                    for name, size, owner in [("norm", 5, prefix + "stock"), (moe, 10 + rank, key)]]
        backings[0]["owners"].append(dict(operator=prefix + "stock", module="norm", tensor="view"))
        worker = dict(world_size=2, world_rank=rank, tp_size=1, tp_rank=0, ep_size=2, ep_rank=rank, host=f"worker-{rank}",
                      global_expert_order={moe: [0, 1]}, local_expert_ids=local[rank],
                      local_expert_map_sha256=codec.sha256(local[rank]))
        census = put(f"census-{rank}", dict(
            worker, rank=rank, runtime=runtime, graph_mode="none", peak_memory_bytes=20 + rank, arm="fit",
            measurement=measurement, placement=dict(layout="uniform"), isolated_stream_prime_cycles=1000,
            operators={key: op}, fixed_modules=["norm"], backings=backings, resident_cuda_bytes=15 + rank,
            export_binding_sha256=export["sha256"], checkpoint_manifest_sha256=manifest["sha256"],
            rank_frames_sha256=codec.sha256(frames[rank]), rank_wire_bytes={moe: wire_bytes[rank]},
            wire_container_bytes={moe: container}, launch_records={"decode": {moe: launch}},
            native_extensions={"fixture.so": "b" * 64}, collective_bytes=0))
        arm["census"].append(census)
        draw = dict(isolated={moe: 4 + rank}, whole=4 + rank, left={}, right={}, joined={})
        rows = [dict(phase="decode", rep=i, order=[moe], A=draw, B=draw) for i in range(8)]
        arm["trials"].append(put(f"trial-{rank}", dict(census_sha256=census["sha256"], prime_cycles=1000,
                                                       measurement=measurement, rows=rows)))
    out = tmp_path / "stage2"
    assemble_stage2(dict(inputs, routing_traces=traces, route_capture=capture, capture_image=QWEN4_IMAGE,
                         arms={"fit": arm}, scope=dict(checkpoint_kind="checkpoint", ep=2)), tmp_path, out)
    receipt = campaign_json((out / "commingling_penalties.json").read_bytes())
    assert receipt["scope"]["tensor_parallel"] == 2
    catalog = put("catalog", {"catalog": {fmt: {u: dict(blob_sha256=r["cached_blob_sha256"], blob_bytes=r["blob_bytes"],
                                                        source_wire_sha256=r["cached_blob_sha256"])
                                                for u, r in zip(units, roles)}}})
    b2 = put("b2", dict(plan_inputs_sha256=inputs["plan_inputs"]["sha256"], weights_sha256="1" * 64,
                        routing_traces_sha256=traces["sha256"], fit_ids_sha256=inputs["fit_ids"]["sha256"], total_seqs=1,
                        k_probes=1, seed_base=42, seq_len=1, token_scope="fixture", gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture",
                        temperature=1, components=["W", "A", "WA"],
                        per_unit={u: {fmt: dict(b2=i, shape=[256, 256], wire_sha256=r["cached_blob_sha256"])}
                                  for i, (u, r) in enumerate(zip(units, roles))}))
    spec = dict(plan_inputs=inputs["plan_inputs"], topology=topo, receipt=file_ref(out / "commingling_penalties.json"),
                scope=put("scope", receipt["scope"]), catalog=catalog, sensitivity=[b2], image=QWEN4_IMAGE,
                runtime_contract=write(tmp_path, "contract", installed_runtime_snapshot().raw), trial_evidence="trace")

    def qualify(*args, **kwargs):
        return dict(agreement=dict(agrees=True), problems=[], platform="sm_121")
    assemble_prices(spec, tmp_path, tmp_path / "prices", qualify, lambda info: None)
    prices = campaign_json((tmp_path / "prices/prices.json").read_bytes())
    schedule = campaign_json((tmp_path / "prices/schedule.json").read_bytes())
    assert prices["uniform_endpoints"]["fit"]["resident_by_rank"] == [15, 16]
    assert prices["rank_wire_bytes"][f"{fmt}/{moe}"] == {"0": wire_bytes[0], "1": wire_bytes[1]}
    assert schedule["fixed_resident"] == [5, 5] and prices["quantizable_params"] == 6 * 256 * 256

    def refused(name, match, *, transfer=False, **pins):
        """Re-pin forged evidence in a copy of the receipt. Pricing must refuse it before it writes a schedule."""
        forged = campaign_json(codec.encoded(receipt))
        evidence = forged["evidence"]
        for key, value in pins.items():
            evidence[key] = write(out, f"{name}-{key}.json", codec.encoded(value))
        forged["scope"]["protocol_sha256"] = evidence["protocol"]["sha256"]
        backings = read_pin(out, evidence["resident_tensors"])
        if transfer:
            for rows in (backings["backings"], forged["resident_inventory"]):
                norm, router = [row for row in rows if row["rank"] == 1]
                norm["byte_count"] += 1
                router["byte_count"] -= 1
                assert (norm["byte_count"], router["byte_count"]) == (6, 10)
        backings["scope_sha256"] = ComminglingScope.parse(forged["scope"]).digest()
        evidence["resident_tensors"] = write(out, f"{name}-backings.json", codec.encoded(backings))
        write(out, f"{name}-receipt.json", codec.encoded(forged))
        with pytest.raises(ValueError, match=match):
            assemble_prices(spec | dict(receipt=file_ref(out / f"{name}-receipt.json"),
                                        scope=put(f"{name}-scope", forged["scope"])),
                            tmp_path, tmp_path / name, qualify, lambda info: None)
        assert not (tmp_path / name / "schedule.json").exists()

    protocol = read_pin(out, receipt["evidence"]["protocol"])
    parallel = protocol["parallelism"]
    assert read_pin(out, receipt["evidence"]["synchronous_isolated"]) == {"fit": {"decode": {moe: 5}}}
    refused("tp2", "price parallelism differs from Stage 2", protocol=protocol | {"parallelism": parallel | dict(tp_size=2)})
    # The sealed rank trials take 4 and 5 ms, so the slowest-rank price is 5 ms.
    refused("isolated", "synchronous isolated draws differ from the Stage 2 rank trials",
            synchronous_isolated={"fit": {"decode": {moe: 4}}})
    refused("arms", "price parallelism arms differ", protocol=protocol | {"parallelism": parallel | dict(arms={})})
    fit = parallel["arms"]["fit"]
    refused("resident", "price parallelism arms differ", protocol=protocol | {"parallelism": parallel | dict(
        arms={"fit": fit | dict(resident_by_rank=[15, 17])})})
    refused("transfer", "resident inventory", transfer=True)


def test_price_census_merges_only_connected_owners_and_replays_each_arm():
    from types import SimpleNamespace
    from prismaquant.commingling_receipt import ResidentInventoryRow, TensorOwner
    from prismaquant.pact_campaign_prices import _census_backings, _check_resident_inventory

    def backing(names, size=8):
        return dict(rank=0, byte_count=size, owners=[dict(operator=k, module=k, tensor="w") for k in names])

    stock = backing(["stock"], 1)
    def capture(names, *rows, total=9):
        return _census_backings(dict(operators=dict.fromkeys(names), resident_cuda_bytes=total,
                                     backings=[stock, *rows]), 0)

    def inventory(i, names, size):
        return ResidentInventoryRow(0, f"census-{i:05d}", size, tuple(TensorOwner(k, k, "w") for k in names),
                                    "resident_tensors")

    receipt = SimpleNamespace(scope=SimpleNamespace(operators=dict.fromkeys(["stock", *"abcd"])),
                              resident_inventory=[inventory(0, ["stock"], 1), inventory(1, "abcd", 8)])
    arms = {pair: capture(pair, backing(pair)) for pair in ("ab", "cd", "bc")}
    _check_resident_inventory(receipt, [arms])
    with pytest.raises(ValueError, match="inventory"):
        _check_resident_inventory(receipt, [dict(ab=arms["ab"], cd=arms["cd"])])
    with pytest.raises(ValueError, match="projection"):
        _check_resident_inventory(receipt, [dict(arms, split=capture("ad", backing("a"), backing("d"), total=17))])
    with pytest.raises(ValueError, match="size differs"):
        _check_resident_inventory(receipt, [dict(arms, resized=capture("a", backing("a", 9), total=10))])
    for rows in ([backing("")], [backing("aa")], [backing("a"), backing("a")], [backing("b")],
                 [backing("a", 8.0)], [backing("a", True)], [backing("a", 0)], [backing("a", 7)]):
        with pytest.raises(ValueError, match="census"):
            capture("a", *rows)
    with pytest.raises(ValueError, match="missing Stage 2 census backings"):
        _census_backings(dict(operators={}, resident_cuda_bytes=1), 0)


def test_report_accepts_profile_topology_with_tp_header_estimates(tmp_path):
    from types import SimpleNamespace
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_report import _catalog_parallelism, _realized_wire_formats
    from tests.pact_v2_fixtures import BF

    roles = [dict(expert=i, role=role, tensor=f"router.{i}.{role}.weight", rows=32, cols=256, q256=1024)
             for i in range(4) for role in ("gate_proj", "up_proj", "down_proj")]
    units = {r["tensor"].removesuffix(".weight"): dict(tensor=r["tensor"]) for r in roles}
    topology = dict(fixed_resident=[5], fixed_wire_manifest={}, blocks=[dict(module="router", members=list(units))])
    plan = dict(_ep_plan(), profile="fixture", fixed_members={}, source_keys={}, expert_units=units,
                runtime_modules={"router": "router"})
    fit = dict(tp_size=1, ep_size=2, ranks=[dict(rank=0), dict(rank=1)])
    assert _catalog_parallelism(plan, topology, fit) == {"tp_size": 1, "ep_size": 2, "world_size": 2}
    with pytest.raises(ValueError, match="fit ranks"):
        _catalog_parallelism(plan, topology, dict(fit, ranks=fit["ranks"][:1]))
    with pytest.raises(ValueError, match="rank count"):
        _catalog_parallelism(plan, dict(topology, world_size=2), fit)

    def put(name, value):
        return write(tmp_path, name, codec.encoded(value))

    fmt = BF + "_R1024"
    manifest = put("manifest", dict(modules=dict(router=dict(family="TESSERA_BF16", roles=roles, structure="routed_moe")),
                                   totals=dict(per_rank=fit)))
    export = put("export", dict(manifest_sha256=manifest["sha256"], rank_frames=[
        dict(router={"first": dict(bytes=9)}), dict(router={"second": dict(bytes=13)})]))
    scope = SimpleNamespace(operators={}, tensor_parallel=2)
    receipt = SimpleNamespace(scope=scope, evidence={"manifest/fit": SimpleNamespace(**manifest),
                                                     "export/fit": SimpleNamespace(**export)})
    prices = dict(inputs=dict(topology=put("topology", topology)), input_directory=str(tmp_path), stock=[], fixed_frames={},
                  rank_wire_bytes={f"{fmt}/router": {"0": 9, "1": 13}})
    schedule = SimpleNamespace(fixed_owners=(), fixed_wire=0, fixed_resident=[5, 5],
                               blocks=((SimpleNamespace(assignment=dict.fromkeys(units, fmt)),),))
    assert _realized_wire_formats(prices, schedule, receipt, plan, tmp_path) == {fmt}


@pytest.mark.parametrize("change", [dict(local_expert_ids={}), dict(ep_size=1), dict(peak_memory_bytes=None),
                                    dict(collective_bytes=-1), dict(fixed_modules=[]),
                                    dict(world_rank=0), dict(global_expert_order={"router": [0, 1, 2]})])
def test_ep_join_rejects_unattested_rank(tmp_path, change):
    from prismaquant.pact_campaign_receipt import assemble_stage2
    _, spec = _ep_stage2(tmp_path, change)
    with pytest.raises(ValueError, match="expert|EP|ep_size"):
        assemble_stage2(spec, tmp_path, tmp_path / "stage2")


@pytest.mark.parametrize("fit", [dict(ep_size=1), dict(tp_size=2), dict(ranks=[dict(rank=0)])])
def test_ep_join_rejects_inconsistent_export_fit(tmp_path, fit):
    from prismaquant.pact_campaign_receipt import assemble_stage2
    _, spec = _ep_stage2(tmp_path, fit_change=fit)
    with pytest.raises(ValueError, match="ep_size|tp_size|fit ranks"):
        assemble_stage2(spec, tmp_path, tmp_path / "stage2")


@pytest.mark.parametrize("ep", [None, 1, 2.0])
def test_ep_join_rejects_missing_or_invalid_runtime_ep(tmp_path, ep):
    from prismaquant.pact_campaign_receipt import assemble_stage2

    _, spec = _ep_stage2(tmp_path, runtime_ep=ep)
    with pytest.raises(ValueError, match="different EP runtime"):
        assemble_stage2(spec, tmp_path, tmp_path / "stage2")


@pytest.mark.parametrize("field", ["paired_ms", "peak_memory_bytes", "resident_by_rank"])
def test_report_rejects_resigned_admission_values(tmp_path, field):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_report import _verify_ep_receipt

    plan, spec = _ep_stage2(tmp_path)
    out = tmp_path / "stage2"
    assemble_stage2(spec, tmp_path, out)
    receipt = read_pin(out, campaign_json((out / "receipt.pin.json").read_bytes()))
    protocol = read_pin(out, receipt["evidence"]["protocol"])
    summary = protocol["parallelism"]["arms"]["fit"]
    if field == "paired_ms":
        summary[field][0]["A"] = 3
    elif field == "peak_memory_bytes":
        summary[field] = 20
    else:
        summary[field][1] = 15
    ref = write(out, "changed", codec.encoded(protocol))
    receipt["evidence"]["protocol"] = ref
    receipt["scope"]["protocol_sha256"] = ref["sha256"]
    with pytest.raises(ValueError, match="admission evidence"):
        _verify_ep_receipt(plan, receipt, out)


def test_ep_join_and_report_accept_c10_tp_only_fit_and_reject_forged_binding(tmp_path):
    """P1-6 regression: ep_arm_evidence admits a C10 TP-only per_rank fit via authenticated EP binding, and rejects forgery."""
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_report import _verify_ep_receipt

    plan, spec = _ep_stage2(tmp_path)
    arm = spec["arms"]["fit"]
    # Strip ep_size from manifest totals.per_rank to match C10's TP-only exporter fit (serving_parts.per_rank_fit_items).
    manifest = read_pin(tmp_path, arm["manifest"])
    manifest["totals"]["per_rank"] = dict(tp_size=1, ranks=[dict(rank=0)])
    new_manifest = write(tmp_path, "c10-manifest.json", codec.encoded(manifest))
    arm["manifest"] = new_manifest
    export = read_pin(tmp_path, arm["export_binding"])
    export["manifest_sha256"] = new_manifest["sha256"]
    new_export = write(tmp_path, "c10-export.json", codec.encoded(export))
    arm["export_binding"] = new_export
    for i, ref in enumerate(arm["census"]):
        census = read_pin(tmp_path, ref)
        census["checkpoint_manifest_sha256"] = new_manifest["sha256"]
        census["export_binding_sha256"] = new_export["sha256"]
        new_census = write(tmp_path, f"c10-census-{i}.json", codec.encoded(census))
        arm["census"][i] = new_census
        trial = read_pin(tmp_path, arm["trials"][i])
        trial["census_sha256"] = new_census["sha256"]
        arm["trials"][i] = write(tmp_path, f"c10-trial-{i}.json", codec.encoded(trial))
    out = tmp_path / "stage2-c10"
    assemble_stage2(spec, tmp_path, out)
    receipt = read_pin(out, campaign_json((out / "receipt.pin.json").read_bytes()))
    assert _verify_ep_receipt(plan, receipt, out)["ep_size"] == 2
    # Forging the producer binding's parallelism (without matching rank_frames) fails closed in both join and replay.
    forged_export = dict(export, parallelism=dict(export["parallelism"], ep_size=4))
    forged_ref = write(tmp_path, "forged-export.json", codec.encoded(forged_export))
    arm["export_binding"] = forged_ref
    for i, ref in enumerate(arm["census"]):
        census = read_pin(tmp_path, ref)
        census["export_binding_sha256"] = forged_ref["sha256"]
        new_census = write(tmp_path, f"forged-census-{i}.json", codec.encoded(census))
        arm["census"][i] = new_census
        trial = read_pin(tmp_path, arm["trials"][i])
        trial["census_sha256"] = new_census["sha256"]
        arm["trials"][i] = write(tmp_path, f"forged-trial-{i}.json", codec.encoded(trial))
    with pytest.raises(ValueError, match="unauthenticated EP producer fit"):
        assemble_stage2(spec, tmp_path, tmp_path / "stage2-forged")


def _table_checkpoint(root, mixed):
    from prismaquant.pact_campaign_io import INDEX, write
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    rows = {"lookup.weight": ("F8_E4M3", [2, 32], bytes(range(64))),
            "lookup.scale": ("F8_E8M0", [2, 1], b"\x7f\x80")}
    if mixed:
        rows["wkv"] = ("BF16", [2], b"\x00\x80\xff\x7f")
    header, body = {}, b""
    for key, (dtype, shape, payload) in rows.items():
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(body), len(body) + len(payload)])
        body += payload
    raw = codec.encoded(header)
    name = "raw.safetensors"
    write(root, name, len(raw).to_bytes(8, "little") + raw + body)
    write(root, INDEX, codec.encoded(dict(weight_map=dict.fromkeys(rows, name))))
    write(root, "config.json", codec.encoded(dict(file_backed_tables=["lookup"])))
    return root / name


def test_raw_table_split_and_shared_lease(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
    from prismaquant.ngram_source import open_replica, validate_table_headers
    from prismaquant.pact_campaign_io import INDEX, campaign_json, read_pin, write
    from prismaquant.pact_campaign_plan import shared_files
    from prismaquant.source_read_plan import read_tensor_header

    original = _table_checkpoint(tmp_path / "raw", True)
    root = tmp_path / "prepared"
    request = offload.prepare_table_shards(original.parent, root)
    with monkeypatch.context() as once:
        once.setattr(offload, "_split_planes", lambda *args: pytest.fail("split a sealed checkpoint again"))
        assert offload.prepare_table_shards(original.parent, root) == request
    mapping, proof = open_replica(root, root)
    assert set(mapping) == {"lookup.weight", "lookup.scale"}
    table = root / mapping["lookup.weight"]
    headers = read_tensor_header(table)
    validate_table_headers(headers, offload=True)
    names, refs = shared_files(request["disk_offload"], root, headers)
    body = root / campaign_json((root / INDEX).read_bytes())["weight_map"]["wkv"]
    assert set(read_tensor_header(body)) == {"wkv"} and set(headers) == set(names)
    assert body.stat().st_mode & 0o777 == table.stat().st_mode & 0o777 == 0o444
    split = proof["split_sources"][original.name]
    assert split["sha256"] == file_sha256hex(original)
    for k, payload in (("lookup.weight", bytes(range(64))), ("lookup.scale", b"\x7f\x80"), ("wkv", b"\x00\x80\xff\x7f")):
        plane = split["planes"][k]
        dest = root / plane["file"]
        assert dest.read_bytes()[slice(*plane["split_range"])] == original.read_bytes()[slice(*plane["source_range"])] == payload
        assert plane["source_sha256"] == plane["split_sha256"] == bytes_sha256hex(payload)
        assert split["files"][dest.name]["sha256"] == file_sha256hex(dest)
    plan = dict(model=str(root), shared_files=dict(files=refs, weight_map=names, payload_bytes=66),
                index_sha256=file_sha256hex(root / INDEX), config_sha256=file_sha256hex(root / "config.json"),
                fixed_source_bytes={"wkv": 4, "lookup.weight": 64, "lookup.scale": 2})
    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))
    inputs = dict(plan_inputs=put("plan", plan), source_files=put("files", {p.name: file_sha256hex(p) for p in (body, table)}))
    prepared = tmp_path / "body"
    offload.body_source(inputs, tmp_path, prepared)
    shared = put("proof", campaign_json((prepared / "shared_proof.json").read_bytes()))
    assert read_pin(tmp_path, shared)["files"] == {body.name: file_sha256hex(body)}
    import os
    os.link(body, prepared / body.name)
    view = dict(inputs, body=str(prepared), shared_proof=shared,
                body_index=dict(path=INDEX, sha256=file_sha256hex(prepared / INDEX)))
    def refuse_read(handle):
        pytest.fail("read an unchanged sealed table")
    monkeypatch.setattr(offload, "file_digest_sha256hex", refuse_read)
    for arm in ("one", "two"):
        offload.arm_view(view, tmp_path, tmp_path / arm)
        assert campaign_json((tmp_path / arm / "mounts.json").read_bytes())[table.name]["source"] == str(table)
    original.write_bytes(original.read_bytes() + b"x")
    with pytest.raises(ValueError, match="stale"):
        offload.prepare_table_shards(original.parent, root)


def test_dedicated_table_is_not_rewritten_and_mutation_cannot_publish(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import file_sha256hex
    from prismaquant.pact_campaign_io import read_pin
    dedicated = _table_checkpoint(tmp_path / "dedicated", False)
    dedicated.chmod(0o444)
    view = tmp_path / "view"
    request = offload.prepare_table_shards(dedicated.parent, view)
    assert dedicated.samefile(view / dedicated.name)
    assert read_pin(view, request["disk_offload"]["sha256sums"]) == {dedicated.name: file_sha256hex(dedicated)}
    source = _table_checkpoint(tmp_path / "raw", True)
    before = offload._generation
    def replace_source(path, stream, signature):
        source.rename(source.with_suffix(".original"))
        source.write_bytes(b"new")
        before(path, stream, signature)
    monkeypatch.setattr(offload, "_generation", replace_source)
    with pytest.raises(ValueError, match="changed during read"):
        offload.prepare_table_shards(source.parent, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("step", ["read_descriptor_header", "_ngram_layout"])
def test_dedicated_table_rejects_mutation_before_seal(tmp_path, monkeypatch, step):
    from prismaquant import pact_campaign_offload as offload

    source = _table_checkpoint(tmp_path / "raw", False)
    output = tmp_path / "rejected"
    original = getattr(offload, step)

    def change_shard(*args, **kwargs):
        result = original(*args, **kwargs)
        with source.open("ab") as shard:
            shard.write(b"changed")
        return result

    monkeypatch.setattr(offload, step, change_shard)
    with pytest.raises(ValueError, match="shard changed"):
        offload.prepare_table_shards(source.parent, output)
    assert not (output / "table-preparation.json").exists()
    assert not output.exists()


def test_table_preparation_rejects_dangling_output_before_split(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_offload as offload

    source = _table_checkpoint(tmp_path / "raw", True)
    output = tmp_path / "view"
    output.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(offload, "_split_planes", lambda *args: pytest.fail("split a shard for a dangling output"))
    with pytest.raises(ValueError, match="missing sealed table preparation"):
        offload.prepare_table_shards(source.parent, output)
    assert output.is_symlink()


@pytest.mark.parametrize("case", ["writable", "sealed_exdev", "cross_filesystem"])
def test_table_view_never_changes_the_source_and_keeps_profile_directories(tmp_path, monkeypatch, case):
    """One CPU, under 1 MiB. A DeepSeek-V4.1 layout: one dedicated table shard, one body shard, inference/ and encoding/."""
    import errno
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
    from prismaquant.ngram_source import open_replica
    from prismaquant.pact_campaign_io import INDEX, read_pin, write
    from prismaquant.pact_campaign_plan import shared_files

    model = tmp_path / "model"
    def shard(name, rows):
        header, body = {}, b""
        for key, (dtype, shape, payload) in rows.items():
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(body), len(body) + len(payload)])
            body += payload
        raw = codec.encoded(header)
        write(model, name, len(raw).to_bytes(8, "little") + raw + body)
    shard("table.safetensors", {"lookup.weight": ("F8_E4M3", [2, 32], bytes(range(64))),
                                "lookup.scale": ("F8_E8M0", [2, 1], b"\x7f\x80")})
    shard("body.safetensors", {"wkv": ("BF16", [2], b"\x00\x80\xff\x7f")})
    write(model, INDEX, codec.encoded(dict(weight_map={"lookup.weight": "table.safetensors",
                                                       "lookup.scale": "table.safetensors", "wkv": "body.safetensors"})))
    write(model, "config.json", codec.encoded(dict(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41",
                                                   file_backed_tables=["lookup"])))
    references = [f"inference/{m}.py" for m in ("model", "kernel", "convert", "engram", "generate")]  # deepseek_v41.json
    for name in (*references, "inference/examples/run.json", "encoding/encoding.py", "encoding/tests/input.json",
                 "assets/logo.txt", ".cache/lock"):
        write(model, name, name.encode())
    files = [p for p in model.rglob("*") if p.is_file()]
    if case != "writable":
        for path in files:
            path.chmod(0o444)
    def refuse(*args, **kwargs):
        raise OSError(errno.EXDEV, "cannot link or clone")
    if case == "sealed_exdev":
        monkeypatch.setattr(offload.os, "link", refuse)
    elif case == "cross_filesystem":
        monkeypatch.setattr(offload, "_same_filesystem", lambda *args: False)
        monkeypatch.setattr(offload.os, "copy_file_range", refuse, raising=False)
    else:
        monkeypatch.delattr(offload.os, "copy_file_range", raising=False)
    before = {p: (p.stat().st_nlink, p.stat().st_ctime_ns, p.read_bytes()) for p in files}
    # A body shard or a profile file that changes after its copy and before the seal publishes nothing (#6449 R1 P1-6).
    layout = offload._ngram_layout
    for name in ("body.safetensors", "inference/model.py"):
        def mutate(*args, name=name):
            (model / name).chmod(0o644)
            (model / name).write_bytes((model / name).read_bytes())
            return layout(*args)
        with monkeypatch.context() as patch:
            patch.setattr(offload, "_ngram_layout", mutate)
            with pytest.raises(ValueError, match="shard changed"):
                offload.prepare_table_shards(model, tmp_path / "stale")
        assert not (tmp_path / "stale").exists()
        (model / name).chmod(0o644 if case == "writable" else 0o444)
        before[model / name] = (*before[model / name][:1], (model / name).stat().st_ctime_ns, before[model / name][2])
    view = tmp_path / "view"
    request = offload.prepare_table_shards(model, view)
    assert {p: (p.stat().st_nlink, p.stat().st_ctime_ns, p.read_bytes()) for p in files} == before
    copied = sorted(str(p.relative_to(view)) for p in view.rglob("*") if p.is_file() and p.suffix in (".py", ".json")
                    and p.parent != view)
    assert copied == sorted(["encoding/encoding.py", "encoding/tests/input.json", "inference/examples/run.json", *references])
    assert not (view / "assets").exists() and not (view / ".cache").exists()
    for name in ("table.safetensors", "body.safetensors", "config.json", *copied):
        assert (view / name).read_bytes() == (model / name).read_bytes() and not (view / name).samefile(model / name)
        assert (view / name).stat().st_mode & 0o777 == 0o444
    assert read_pin(view, request["disk_offload"]["sha256sums"]) == {"table.safetensors": file_sha256hex(model / "table.safetensors")}
    # The next steps read the view: plan binding and the serving replica's own layout and binding check.
    headers = offload.read_tensor_header(view / "table.safetensors")
    names, refs = shared_files(request["disk_offload"], view, headers)
    assert set(names) == set(headers) and refs["table.safetensors"]["source"] == str(view / "table.safetensors")
    mapping, binding = open_replica(view, view)
    assert mapping == dict.fromkeys(headers, "table.safetensors") and binding == read_pin(view, request["disk_offload"]["row_binding"])
    assert binding["shard_sha256"] == {"table.safetensors": refs["table.safetensors"]["sha256"]}
    assert offload.prepare_table_shards(model, view) == request
    (model / "inference/model.py").chmod(0o644)
    (model / "inference/model.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale table preparation"):
        offload.prepare_table_shards(model, view)


@pytest.mark.parametrize("entry", ["directory", "symlink", "fifo"])
def test_table_preparation_reuse_rejects_nonregular_entries(tmp_path, entry):
    import os
    from prismaquant import pact_campaign_offload as offload

    source = _table_checkpoint(tmp_path / "raw", False)
    (source.parent / ".cache").mkdir()
    output = tmp_path / "view"
    request = offload.prepare_table_shards(source.parent, output)
    assert offload.prepare_table_shards(source.parent, output) == request
    extra = output / "unexpected"
    if entry == "directory":
        extra.mkdir()
    elif entry == "symlink":
        extra.symlink_to(tmp_path / "missing")
    else:
        os.mkfifo(extra)
    with pytest.raises(ValueError, match="invalid table preparation entry"):
        offload.prepare_table_shards(source.parent, output)


@pytest.mark.parametrize("change", ["mtime", "inode", "size", "mode", "ctime"])
def test_digest_lease_rehashes_changed_generations(tmp_path, change, monkeypatch):
    import os
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex
    path = tmp_path / "rows"
    path.write_bytes(b"rows")
    path.chmod(0o444)
    digest = bytes_sha256hex(b"rows")
    lease = offload._shared_digest(path, digest)
    if change == "mtime":
        os.utime(path, ns=(0, path.stat().st_mtime_ns - 10**9))
    elif change == "inode":
        path.rename(tmp_path / "old")
        path.write_bytes(b"rows")
        path.chmod(0o444)
    elif change == "ctime":
        lease["generation"][-1] -= 1
    else:
        path.chmod(0o644)
        if change == "size":
            path.write_bytes(b"other")
            path.chmod(0o444)
    reads = []
    original = offload.file_digest_sha256hex
    def observe(handle):
        reads.append(original(handle))
        return reads[-1]
    monkeypatch.setattr(offload, "file_digest_sha256hex", observe)
    if change == "size":
        with pytest.raises(ValueError, match="digest differs"):
            offload._shared_digest(path, digest, lease)
    else:
        result = offload._shared_digest(path, digest, lease)
        assert (result is None) == (change == "mode")
    assert reads == [bytes_sha256hex(b"other" if change == "size" else b"rows")]


def test_ep_export_binds_replicated_tp1_frames(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save
    from tessera.export import ActivationSource
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from prismaquant.pact_campaign_offload import export_arm
    from prismaquant.pact_campaign_plan import export_plan, format_entry
    from prismaquant.pact_campaign_wire import _encode_wire_shard
    from tests.pact_v2_fixtures import BF, QWEN4_ARCH, QWEN4_IMAGE

    def put(name, obj):
        return write(tmp_path, name, codec.encoded(obj))

    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda paths: all(p.is_file() for p in paths))
    fmt = BF + "_R1024"
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", vocab_size=64,
                 hidden_size=256, num_hidden_layers=1, tie_word_embeddings=False))
    weights = torch.arange(64 * 256).float().cos().reshape(64, 256).bfloat16()
    shard = write(tmp_path / "model", "model.safetensors", save({"lm_head.weight": weights}))
    block = dict(module="lm_head", members=["lm_head"], candidate_formats=[[fmt, fmt]])
    topology = put("topology", dict(blocks=[block], fixed_wire_manifest={}))
    plan = dict(model=str(tmp_path / "model"), architectures=[QWEN4_ARCH], tensor_parallel=1, expert_parallel=2,
                shared_files={}, fixed_members={}, fixed_entries={}, fixed_source_bytes={}, passthrough={},
                rank_shapes={}, stacks={}, expert_units={}, output_head_tensor="lm_head.weight",
                source_keys=dict(lm_head="lm_head.weight"), producer_modules=dict(lm_head="lm_head"),
                runtime_modules=dict(lm_head="language_model.lm_head"), format_entries={fmt: format_entry(fmt)},
                config_sha256=config["sha256"], topology_sha256=topology["sha256"], index_sha256=None)
    fit = tmp_path / "fit.pt"
    torch.save(dict(H=dict(lm_head=torch.eye(256)),
                    provenance=dict(text_sha256="a"*64, fit_tokens=256, fit_ids_sha256="b"*64)), fit)
    spec = dict(image=QWEN4_IMAGE, plan_inputs=put("plan", plan), topology=topology, input_scales=None,
                source_files=put("source", {shard["path"]: shard["sha256"]}), source_digest_cache=str(tmp_path / "cache"),
                hessian_reference=dict(path=fit.name, sha256=file_sha256hex(fit)))
    wires = tmp_path / "wires"
    ref = _encode_wire_shard(plan, spec, tmp_path, wires, "cpu", block, ["lm_head"], [fmt], ActivationSource.from_capture(fit))
    catalog = read_pin(wires, ref)["catalog"]
    unit = catalog[fmt]["lm_head"]
    unit["rel_path"] = str(wires / unit["file"])
    spec["catalog"] = put("catalog", dict(spec, catalog=catalog))
    spec["assignment"] = put("assignment", dict(lm_head=fmt))
    dest = tmp_path / "export"
    export_plan(spec, tmp_path, dest)
    export_arm(spec, tmp_path, dest)
    binding = campaign_json((dest / "export_binding.json").read_bytes())
    a, b = binding["rank_frames"]
    assert a == b and set(a) == {"lm_head"}
    assert [(r["tp_rank"], r["ep_rank"]) for r in binding["parallelism"]["ranks"]] == [(0, 0), (0, 1)]


def test_tp_slicer_frames_follow_each_ep_owner(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_io
    from prismaquant.pact_campaign_offload import read_rank_frame_receipt

    def slice_frames(argv, request):
        return [dict(router={f"w{i}": dict(bytes=10 * tp + i + 1) for i in range(4)},
                     dense={"d": dict(bytes=5 + tp)}) for tp in range(request["plan"]["tensor_parallel"])]

    monkeypatch.setattr(pact_campaign_io, "runtime_command", slice_frames)
    roles = [dict(expert=i, wire=f"w{i}") for i in range(4)]
    modules = dict(router=dict(roles=roles), dense={})
    plan = dict(_ep_plan(), tensor_parallel=2)
    frames = read_rank_frame_receipt(plan, modules, tmp_path, {})
    assert [sorted(r["router"]) for r in frames] == [["w0", "w1"], ["w0", "w1"], ["w2", "w3"], ["w2", "w3"]]
    assert [sum(f["bytes"] for table in r.values() for f in table.values()) for r in frames] == [8, 29, 12, 33]
    roles.append(dict(expert=0, wire="w2"))
    with pytest.raises(ValueError, match="ambiguous EP"):
        read_rank_frame_receipt(plan, modules, tmp_path, {})


@pytest.mark.parametrize("count", [1, 3])
def test_producer_parallelism_rejects_frame_count_mismatch(count):
    from prismaquant.pact_campaign_offload import producer_parallelism

    with pytest.raises(ValueError, match="producer frame count"):
        producer_parallelism(_ep_plan(), [{}] * count)


def test_rank_frame_receipt_rejects_missing_owned_expert(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_io
    from prismaquant.pact_campaign_offload import read_rank_frame_receipt

    roles = [dict(expert=i, wire=f"w{i}") for i in (0, 2, 3)]
    frames = [dict(router={r["wire"]: dict(bytes=1) for r in roles})]
    monkeypatch.setattr(pact_campaign_io, "runtime_command", lambda *args: frames)
    modules = dict(router=dict(roles=roles, member_order=[], source_roles=[]))
    with pytest.raises(ValueError, match="ambiguous EP"):
        read_rank_frame_receipt(_ep_plan(), modules, tmp_path, {})
