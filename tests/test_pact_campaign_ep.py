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

    # A resident EP teacher uses no quantized operator, so LiveProbe holds no stack. The model holds the maps.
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


def test_report_accepts_profile_topology_with_tp_header_estimates(tmp_path, monkeypatch):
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
    manifest = put("manifest", dict(modules=dict(router=dict(family="PQ_BF16", roles=roles, structure="routed_moe")),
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
    with pytest.raises(ValueError, match="deployed cannot use retired producer plans"):
        _realized_wire_formats(prices, schedule, receipt, plan, tmp_path)
    # Supply the resolved module map to exercise the report's independent check of both rank sizes.
    monkeypatch.setattr("prismaquant.pact_campaign_report.deployed",
                        lambda *a, **kw: ({"router": {"format": fmt}},))
    assert _realized_wire_formats(prices, schedule, receipt, plan, tmp_path) == {fmt}
    prices["rank_wire_bytes"][f"{fmt}/router"]["1"] = 9
    with pytest.raises(ValueError, match="captured rank bytes differ"):
        _realized_wire_formats(prices, schedule, receipt, plan, tmp_path)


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
