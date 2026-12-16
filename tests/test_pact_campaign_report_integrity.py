"""Replay small CPU campaigns with one test worker, at most two replay threads and 4 GiB of memory."""
from dataclasses import asdict
import os
from threading import Barrier, Event
from unittest.mock import Mock
from struct import pack

import numpy as np
import pytest
from safetensors.numpy import save_file
from tessera.fused_frame import pack_fused
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from prismaquant import pact_campaign, pact_campaign_package as package, pact_campaign_report as report
from prismaquant import pact_v2_binder as binder
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.pact_campaign_io import campaign_case_inputs, campaign_json, pin, read_pin, write
from prismaquant.pact_campaign_roles import block_format_key
from prismaquant.pact_checkpoint_catalog import INDEX, SENSITIVITY, SERVING, UPLOAD_PLAN, verify_revision_trees
from prismaquant.pact_checkpoint_files import tensor_parts, verify_catalog_shards
from prismaquant.pact_v2_binder import BlockOption, OperatorUse
from tests.pact_shared_fixtures import shared_unit
from tests.pact_v2_fixtures import BF, D, FP4, P, QWEN4_IMAGE, census_row, one_block, op_row, price, receipt_fixture

HEAD, EMB, NORM = "lm_head", "model.embed_tokens", "model.norm.weight"
LOW, HIGH = FP4 + "_R896", BF + "_R1024"
# A 512 by 256 E2M1x2 lookup at R896 retains the full L14 alphabet on each rank.
WHOLE, SHARD = 195_520, 164_800
TP1_MIN = WHOLE + 8 + 100


def test_realized_wire_formats_checks_tp1_shared_alphabets_without_topology(tmp_path):
    from types import SimpleNamespace
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from prismaquant.commingling_receipt import EvidenceRef
    from prismaquant.pact_checkpoint_files import alphabet_inventory, wire_census

    unit, native = "proj", "model.proj"
    tensor, wire = native + ".weight", native + ".wire_bytes"
    blob, stored, key, table = shared_unit(HIGH, tensor)
    frame = pack_fused([("weight", 32, stored)])
    save_file({wire: np.frombuffer(frame, np.uint8)}, tmp_path / "model.safetensors")
    data, record = checkpoint_sidecar({key: table})
    write(tmp_path, SIDECAR_NAME, data)
    info = dict(family="TESSERA_BF16", container_bytes=len(frame), roles=[dict(
        tensor=tensor, role="weight", rows=32, cols=256, q256=1024, blob_bytes=len(stored),
        cached_blob_sha256=bytes_sha256hex(blob))])
    manifest = dict(modules={native: info}, shared_alphabets=record,
                    totals=dict(on_disk_bytes=len(frame) + len(data), shared_alphabet_bytes=len(data)))
    census = wire_census(tmp_path, {unit: dict(info, source_module=native)}, manifest, dict(shared_alphabets=record))
    plan = dict(fixed_members={}, producer_modules={unit: native}, source_keys={unit: tensor}, expert_units={})
    prices = dict(inputs={}, stock=[], fixed_frames={}, **alphabet_inventory({key: table}, {f"{HIGH}/{unit}": [key]}))
    schedule = SimpleNamespace(fixed_owners=(), fixed_wire=0, blocks=((SimpleNamespace(assignment={unit: HIGH}),),))
    receipt = SimpleNamespace(scope=SimpleNamespace(operators={}, tensor_parallel=1), evidence={})
    for tag, data in (("manifest/shared", manifest), ("census/shared", census)):
        receipt.evidence[tag] = EvidenceRef(**write(tmp_path, tag, codec.encoded(data)))
    assert report._realized_wire_formats(prices, schedule, receipt, plan, tmp_path) == {HIGH}

    unstripped = pack_fused([("weight", 32, blob)])
    full = dict(info, container_bytes=len(unstripped), roles=[dict(info["roles"][0], blob_bytes=len(blob))])
    legacy = dict(modules={native: full}, totals=dict(on_disk_bytes=len(unstripped)))
    receipt.evidence["manifest/shared"] = EvidenceRef(**write(tmp_path, "legacy", codec.encoded(legacy)))
    with pytest.raises(ValueError, match="checkpoint shared alphabets differ from prices"):
        report._realized_wire_formats(prices, schedule, receipt, plan, tmp_path)
    assert report._realized_wire_formats(prices | {"alphabet_refs": {f"{LOW}/{unit}": [key]}},
                                         schedule, receipt, plan, tmp_path) == {HIGH}
    legacy["totals"]["per_rank"] = dict(tp_size=1, ep_size=2)
    receipt.evidence["manifest/shared"] = EvidenceRef(**write(tmp_path, "wrong-fit", codec.encoded(legacy)))
    with pytest.raises(ValueError, match="ep_size"):
        report._realized_wire_formats(prices, schedule, receipt, plan | dict(tensor_parallel=1), tmp_path)


def _campaign(root, monkeypatch, *, mtp=False, distributed=False, whole=WHOLE):
    def put(name, doc):
        return write(root, name, codec.encoded(doc))

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners", lambda: {"Qwen3ForCausalLM": EMB})
    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], tie_word_embeddings=False)
    conf = put("source/config.json", config)
    fixed, model = {NORM: np.ones(4, np.float16)}, "model.safetensors"
    save_file(fixed, root / "source" / model)
    files = {model: file_sha256hex(root / "source" / model)}
    sizes, shared, extra, index = {NORM: 8}, {}, {}, None
    degree = 2 if distributed else 1
    local = SHARD if distributed else WHOLE
    if distributed:
        extra = dict(expert_parallel=2, file_backed_tables=["layers.*.lookup"])
        shared = dict(files={}, weight_map={}, payload_bytes=132)
        for layer in (1, 14):
            weight, scale = (f"layers.{layer}.lookup.{leaf}" for leaf in ("weight", "scale"))
            shard = f"rows-{layer}.safetensors"
            header = codec.encoded({weight: dict(dtype="F8_E4M3", shape=[2, 32], data_offsets=[0, 64]),
                                    scale: dict(dtype="F8_E8M0", shape=[2, 1], data_offsets=[64, 66])})
            raw = pack("<Q", len(header)) + header + bytes([layer] * 64 + [127, 128])
            path = root / "source" / shard
            path.write_bytes(raw)
            path.chmod(0o444)
            files[shard] = bytes_sha256hex(raw)
            shared["files"][shard] = dict(source=str(path), sha256=files[shard])
            shared["weight_map"].update({weight: shard, scale: shard})
            sizes.update({weight: 64, scale: 2})
        index = put("source/model.safetensors.index.json", dict(weight_map={NORM: model} | shared["weight_map"]))["sha256"]
    source = put("source.json", files)
    block = dict(module=HEAD, members=[HEAD], candidate_formats=[[LOW, LOW], [HIGH, HIGH]])
    topology = put("topology.json", dict(blocks=[block], fixed_wire_manifest={}))
    embedding = dict(tensor=EMB + ".weight", owner=EMB, runtime_module=EMB, format=LOW, resident_bytes_by_rank=[local] * degree,
                     entry=dict(grid="E2M1x2", q256=896), shape=[512, 256])
    plan = put("plan.json", dict(model=str(root / "source"), config_sha256=conf["sha256"], index_sha256=index, **extra,
        topology_sha256=topology["sha256"], tensor_parallel=degree, engine_options=dict(language_model_only=True),
        architectures=config["architectures"], shared_files=shared, fixed_members={}, stacks={}, expert_units={},
        producer_modules={HEAD: HEAD}, runtime_modules={HEAD: HEAD}, source_keys={HEAD: HEAD + ".weight"},
        output_head_tensor=HEAD + ".weight", embedding=embedding, fixed_source_bytes=sizes,
        quantizable_params=65536, total_unique_params=196612, unquantizable_unique_params=131076,
        mtp_plan=dict(formats={"mtp.proj": HIGH}) if mtp else None))
    receipt = receipt_fixture(root, ranks=degree)
    scope, stock = receipt["scope"], [NORM, EMB + ".gather"]
    scope.update(profile_sha256=plan["sha256"], tessera_e4m3_decode_once="0")
    records, stock_owners, rank_bytes = [], [], {}
    for r in range(degree):
        key = f"rank{r}/stock"
        scope["operators"][key] = op_row("stock", NORM, stock, [1024, 1024], rank=r) | dict(modules=stock)
        records.extend(census_row(r, m, n, [(key, m, "weight")]) for m, n in zip(stock, [8, local]))
        stock_owners.extend([[key, m] for m in stock])
    frames = {HIGH + "/mtp.proj": dict(container_bytes=53)} if mtp else {}
    arms, wires, b2, options = [], {}, {}, []
    for i, fmt in enumerate((LOW, HIGH)):
        dest = root / fmt
        modules, groups, tensors = {}, {}, fixed.copy()
        for name, role, rows, blob in [(HEAD, "weight", 256, shared_unit(fmt)[0]), (EMB, "embed_tokens", 512, shared_unit(LOW)[0])]:
            emb = name == EMB
            wire = pack_fused([(role, rows, blob)])
            tensors[name + ".wire_bytes"] = np.frombuffer(wire, np.uint8)
            family, grid, q = ("TESSERA_BF16", "BF16", 1024) if i and not emb else ("TESSERA_NVFP4", "E2M1x2", 896)
            digest = bytes_sha256hex(blob)
            roles = [dict(tensor=name + ".weight", role=role, rows=rows, cols=256, q256=q,
                          **(dict(blob_bytes=len(blob)) if emb else dict(cached_blob_sha256=digest)))]
            fields = dict(family=family, structure="embedding_gather" if emb else "dense", grid=grid, q256=q,
                          rows=rows, wire_bytes=len(wire))
            scheme = dict(**fields, columns=256, body="WINDOW", plane="LUT" if q == 896 else "CHANNEL", roles=[[role, rows]])
            groups[name] = dict(format="TESSERA", targets=[name], scheme=scheme)
            modules[name] = dict(**fields, roles=roles, cols=256, container_bytes=len(wire),
                                 resident_bytes_resident_mode=whole if emb else 1000)
            frame = dict(container_bytes=len(wire), roles_sha256=codec.sha256(roles), operative_scales=None)
            frames[(LOW if emb else fmt) + "/" + name] = frame
            if emb:
                modules[name].update(resident_bytes_by_rank=[local] * degree)
                frame.update(wire_digests={name + ".wire_bytes": bytes_sha256hex(wire)})
                continue
            frame.update(projections={})
            if not i:
                modules[name].update(input_global_scale=0.5)
                tensors[name + ".trellis_input_global_scale"] = np.array([0.5], np.float32)
                frame.update(operative_scales=dict(dense=0.5))
            wires[fmt] = {HEAD: dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=len(blob))}
            b2[fmt] = dict(b2=1 - i, wire_sha256=digest)
            key = fmt + "/" + HEAD
            uses = []
            for r in range(degree):
                op = f"rank{r}/{key}" if distributed else key
                scope["operators"][op] = op_row((FP4, BF)[i], HEAD, [HEAD], [q], rank=r)
                records.append(census_row(r, op, 100 + i + r, [(op, HEAD, "weight")]))
                uses.append(OperatorUse(op, HEAD, (HEAD,)))
            options.append(BlockOption({HEAD: fmt}, 1 - i, len(wire), {D: 1, P: 1}, tuple(uses),
                                       tuple(100 + i + r for r in range(degree)), (0,) * degree, (0,) * degree))
        quant = dict(quant_method="tessera", format="mixed-precision", config_groups=groups, ignore=[])
        cfg = put(fmt + "/config.json", config | dict(quantization_config=quant))
        save_file(tensors, dest / model)
        gate = dict(allow_unserveable=False, allow_unrouted=False, unserveable_overrides=[], unrouted=[], research_selected_decoder_only=[])
        manifest = put(fmt + "/" + package.MANIFEST, dict(modules=modules, source="fixture", git="a" * 40, serving_gate=gate,
            requires_lanes=[], target_platform="sm_100", vllm_fp4_predicate=dict(attested={}), totals=dict(per_rank=dict(tp_size=2, ep_size=2)) if distributed else {},
            routed_moe=dict(reason="dense", modules=[], packed_source_tensors=0, unpacked_source_tensors=0)))
        if distributed:
            receipt["evidence"]["manifest/" + fmt] = manifest
            ranks = [{m: {m: dict(bytes=40 + r)} for m in modules} for r in range(degree)]
            receipt["evidence"]["export/" + fmt] = put(fmt + "/export", dict(manifest_sha256=manifest["sha256"], rank_frames=ranks))
            rank_bytes.update({f"{fmt}/{HEAD}": {"0": 40, "1": 41}, f"{LOW}/{EMB}": {"0": 40, "1": 41}})
        arms.append(dict(checkpoint=fmt, binding=put(fmt + "/binding", dict(config_sha256=cfg["sha256"],
            plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"], manifest_sha256=manifest["sha256"],
            tensors=dict.fromkeys(tensors, model), files={model: file_sha256hex(dest / model)}, body_index_sha256=None))))
    receipt.update(inventory_basis="resident_tensors", resident_inventory=[dict(r, evidence="resident_tensors") for r in records],
                   checkpoint_rows=[dict(phase=p, active_set=[f], price=price(0)) for p in (D, P) for f in (BF, FP4)])
    scope_id = ComminglingScope.parse(scope).digest()
    receipt["evidence"]["resident_tensors"] = put("census", dict(scope_sha256=scope_id,
        modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=[{k: v for k, v in r.items() if k != "evidence"} for r in records]))
    pins = {k: write(root, k, k.encode()) for k in ("fit_trace", "gate_trace")}
    receipt["evidence"].update(pins, gate_ids=write(root, "text", b"text"))
    traces = {k + "_sha256": ref["sha256"] for k, ref in pins.items()}
    inputs = dict(scope=put("scope", scope), receipt=put("receipt", receipt), topology=topology, plan_inputs=plan,
                  image=QWEN4_IMAGE, sensitivity=[put("b2", dict(per_unit={HEAD: b2}, **traces))],
                  catalog=put("wires", dict(catalog=wires, source_files=source, plan_inputs=plan, **traces)))
    case = dict(workload=dict(unit="step", denominator=1, phases=[[1, 1]], decode_only=True), objective="workload_ms",
                caps=dict(wire=None, resident=None, placement=None, latency_ms=None))
    variants = {}
    for edition in ("blackwell", "a16"):
        dest = root / edition
        schedule = one_block(root, receipt, options[1], fixed_resident=(local + 8,) * degree,
                             blocks=(tuple(options) if edition == "blackwell" else (options[1],),)).schedule
        ref = put(str(dest / "schedule"), asdict(schedule))
        prices = put(edition + "/prices", dict(inputs=inputs, input_directory=str(root), scope_digest=scope_id,
            schedule=ref, members={HEAD: [HEAD]}, quantizable_params=65536, fixed_frames={}, frames=frames,
            stock=stock_owners, rank_wire_bytes=rank_bytes, shared_bf16_bytes=0, uniform_endpoints={}, cell_launch_agreement={}, decode_once="0"))
        pact_campaign.solve_campaign(dict(scope=inputs["scope"], receipt=inputs["receipt"], schedule=ref,
                                          cases={"full": case}, goal="frontier", limits={}), root, dest)
        summary = "stage3_frontier_summary.json"
        report.report_campaign(dict(prices=prices, solved=report.file_ref(dest / summary), track=edition, summary_schema="fixture"),
                               root, dest / "report")
        variants[edition] = dict(prices=prices, summary=report.file_ref(dest / "report" / summary), case="full")
    assets = {"tokenizer.json": Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).to_str().encode(),
              "tokenizer_config.json": b'{"tokenizer_class":"TokenizersBackend"}', "processor_config.json": b'{}',
              "chat_template.jinja": b"{{ messages[0].content }}"}
    return dict(variants=variants | dict(fp8=variants["a16"]), exports=arms, flagship="blackwell-min",
                assets={k: write(root, k, v) for k, v in assets.items()}, optional_resident_bytes=dict(vision=None, mtp=None))


@pytest.mark.parametrize("change", ["flagship", "tokenizer.json", "chat_template.jinja", "processor_config.json",
                                    "extra", "size", "scale", "role", "embedding"])
def test_original_spec_refuses_a_different_publication(tmp_path, monkeypatch, change):
    spec, publish = _campaign(tmp_path, monkeypatch), package._publish_revisions

    def replace(path, data):
        path.chmod(0o644)
        path.write_bytes(data)
        return bytes_sha256hex(data)

    def republish(output, root, catalog, recipe, *args):
        recipe = campaign_json((root / SERVING).read_bytes())
        prefix = "embed-tokens-" if change == "embedding" else "lm-head-tessera_e2m1"
        name, = [s for s in catalog.shards if s.startswith(prefix)]
        (owner, module), = recipe["shards"][name]["modules"].items()
        tensor = owner + (".trellis_input_global_scale" if change == "scale" else ".wire_bytes")
        _, (_, begin, end) = tensor_parts(root, {tensor: name}, [tensor], {})[tensor]
        data = bytearray((root / name).read_bytes())
        if change == "scale":
            module["input_global_scale"] = 2.0
            data[begin:end] = pack("<f", 2.)
        else:
            blob = shared_unit(LOW, "swap")[0]
            assert blob != shared_unit(LOW)[0] and len(blob) == len(shared_unit(LOW)[0])
            data[end - len(blob):end] = blob
            if change == "role":
                module["roles"][0]["cached_blob_sha256"] = bytes_sha256hex(blob)
        catalog.shards[name]["sha256"] = replace(root / name, bytes(data))
        catalog.index.update(priced_frames_sha256=verify_catalog_shards(root, recipe, catalog),
                             sensitivity_sha256=replace(root / SENSITIVITY, codec.encoded(catalog.table)),
                             serving_sha256=replace(root / SERVING, codec.encoded(recipe)))
        replace(root / INDEX, codec.encoded(catalog.index))
        publish(output, root, catalog, recipe, *args)

    original, root, expected = tmp_path / "original", tmp_path / "hf", "asset"
    original.write_bytes(codec.encoded(spec))
    if change in ("scale", "role", "embedding"):
        expected = "sidecar" if change == "embedding" else "frame"
        monkeypatch.setattr(package, "_publish_revisions", republish)
    elif change == "flagship":
        spec["flagship"], expected = "blackwell-max", "flagship"
    elif change == "extra":
        spec["assets"]["extra.txt"] = write(tmp_path, "extra.txt", b"added")
    elif change == "size":
        other = campaign_json(original.read_bytes())
        other["assets"]["tokenizer.json"]["byte_count"] += 1
        original.write_bytes(codec.encoded(other))
    else:
        spec["assets"][change] = write(tmp_path, "replacement", (tmp_path / change).read_bytes() + b" ")
    write(tmp_path, "hf.json", codec.encoded(spec))
    pact_campaign.main(["package", str(tmp_path / "hf.json"), str(root)])
    verify_revision_trees(root, spec=tmp_path / "hf.json" if expected in ("asset", "flagship") else None)
    with pytest.raises(ValueError, match=expected):
        verify_revision_trees(root, spec=original)


def test_shared_replay_matches_serial_files_comparisons_and_catalog(tmp_path, monkeypatch):
    ref = _campaign(tmp_path, monkeypatch)["variants"]["blackwell"]
    summary = "stage3_frontier_summary.json"
    spec = campaign_json((tmp_path / "blackwell" / summary).read_bytes())["inputs"]
    case = spec["cases"]["full"]
    cases = {f"c{i}": case | dict(caps=case["caps"] | dict(resident=[TP1_MIN + i], latency_ms=latency))
             for i, latency in enumerate([None, None, None, None, "1.5", "4/3"])}
    pact_campaign.solve_campaign(spec | dict(goal="optimum", cases=cases), tmp_path, tmp_path / "solve")
    request = dict(track="blackwell", summary_schema="fixture", prices=ref["prices"],
                   solved=report.file_ref(tmp_path / "solve" / summary))

    def outputs(dest):
        refs = dict(prices=ref["prices"], summary=report.file_ref(dest / summary))
        comparison = report.compare_variant_frontiers(dict(left=refs, right=refs), tmp_path)
        catalog = report.catalog_frontier(tmp_path, refs | dict(cases=["c3", "c2", "c1", "c0"]))
        assert [p["resident_by_rank"] for p in catalog[2]["points"]] == [[TP1_MIN], [TP1_MIN + 1]]
        files = {path.relative_to(dest): path.read_bytes() for path in dest.rglob("*") if path.is_file()}
        assert {p.name for p in files} == {summary, "solved.json", "schedule.json", "frontier.json",
                                           "replay.json", "assignment.json", "replay_proposal.json"}
        return files, codec.encoded(comparison), codec.encoded(catalog)

    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    with monkeypatch.context() as patch:
        patch.setattr(os, "sched_getaffinity", lambda _: {0})

        def uncached(*args, replay_cache, **kwargs):
            return binder.replay_pareto_v2(*args, **kwargs)

        patch.setattr(report, "replay_pareto_v2", uncached)
        report.report_campaign(request, tmp_path, serial)
        expected = outputs(serial)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {2, 4})
    with monkeypatch.context() as patch:
        for owner, method in [(binder.ComminglingReceipt, "parse"), (binder.PhysicalSchedule, "read"),
                              (binder, "load_commingling_penalties"), (binder, "_bind_problem")]:
            patch.setattr(owner, method, Mock(wraps=getattr(owner, method)))
        bind = binder._bind_case
        pair = Barrier(2, timeout=30)
        plans = {}

        def observe(**inputs):
            case = bind(**inputs)
            problem = case.binding.problem
            assert "_index" in vars(problem.plan)
            plans[problem.caps.resident] = problem.plan
            pair.wait()
            return case

        def search(*args, **kwargs):
            raise AssertionError("the report checks recorded points without a search")

        patch.setattr(binder, "_bind_case", observe)
        patch.setattr(binder, "solve_pact_v2", search)
        patch.setattr(binder, "solve_pact_v2_batch", search)
        report.report_campaign(request, tmp_path, parallel)
        assert binder.ComminglingReceipt.parse.call_count == binder.PhysicalSchedule.read.call_count == 1
        assert binder.load_commingling_penalties.call_count == 0
        assert binder._bind_problem.call_count == 1
        assert all(plans[TP1_MIN + i,] is plans[TP1_MIN,] for i in range(1, 5))
        assert plans[TP1_MIN + 5,].blocks[0][0].block_ticks == (3_000_000,)
    assert outputs(parallel) == expected

    # Let the second failure arrive first. The caller still sees the first case in the summary.
    solved = read_pin(tmp_path, request["solved"])
    for name in ("c0", "c1"):
        solved["cases"][name]["points"].clear()
    write(tmp_path / "solve", "bad", codec.encoded(solved))
    bad = report.file_ref(tmp_path / "solve" / "bad")
    later = Event()
    replay = report._replay_campaign_frontier

    def fail_in_reverse(root, case, solve, name, sources, *check):
        if name == "c0":
            assert later.wait(30)
        try:
            return replay(root, case, solve, name, sources, *check)
        finally:
            if name == "c1":
                later.set()

    monkeypatch.setattr(report, "_replay_campaign_frontier", fail_in_reverse)
    with pytest.raises(ValueError, match="^c0: replay point roster differs$"):
        report.report_campaign(request | dict(solved=bad), tmp_path, tmp_path / "refused")


def _solve_cases(root, monkeypatch, latencies):
    refs = _campaign(root, monkeypatch)["variants"]["blackwell"]
    spec = campaign_json((root / "blackwell" / "stage3_frontier_summary.json").read_bytes())["inputs"]
    case = spec["cases"]["full"]
    return refs, spec | dict(goal="optimum", cases={
        f"c{i}": case | dict(caps=case["caps"] | dict(resident=[TP1_MIN + i], latency_ms=latency))
        for i, latency in enumerate(latencies)})


def _files(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_batch_solve_writes_the_files_of_serial_case_solves(tmp_path, monkeypatch):
    _, spec = _solve_cases(tmp_path, monkeypatch, [None, None, "1.5", "4/3"])
    pact_campaign.solve_campaign(spec, tmp_path, tmp_path / "batch")
    receipt, schedule, scope = pin(tmp_path, spec["receipt"]), pin(tmp_path, spec["schedule"]), read_pin(tmp_path, spec["scope"])
    results = dict(pact_campaign.solve_case(name, root=tmp_path / "serial", inputs=campaign_case_inputs(
        spec, case, receipt=receipt, schedule=schedule, scope=scope)) for name, case in spec["cases"].items())
    pact_campaign._write_frontier_summary(tmp_path / "serial", spec, results)
    assert _files(tmp_path / "batch") == _files(tmp_path / "serial")


@pytest.mark.parametrize("change", ["status", "loss", "assignment", "roster", "caps", "selected", "refusal", "counters",
                                    "peak_states", "transitions", "pruned", "infeasible", "resident"])
def test_report_reprices_recorded_points_and_refuses_any_change(tmp_path, monkeypatch, change):
    ref, spec = _solve_cases(tmp_path, monkeypatch, [None, None])
    solve = tmp_path / "solve"
    pact_campaign.solve_campaign(spec, tmp_path, solve)
    solved = campaign_json((solve / "stage3_frontier_summary.json").read_bytes())
    case = solved["cases"]["c1"]
    frontier = read_pin(solve, case["frontier"])
    point, *rest = frontier["points"]
    counters, limits = frontier["counters"], binder.Limits()
    edits = dict(status=dict(status="infeasible"), loss=dict(points=[point | dict(loss=point["loss"] + 1), *rest]),
                 assignment=dict(points=[point | dict(assignment={k: LOW if v == HIGH else HIGH
                                                                  for k, v in point["assignment"].items()}), *rest]),
                 roster=dict(points=[point, point, *rest]), caps=dict(caps=frontier["caps"] | dict(wire=1)),
                 selected=dict(selected_point_id="0" * 64), refusal=dict(first_refusal="max_states at block 0"),
                 counters=dict(counters=counters | dict(transitions=counters["transitions"] + 1)),
                 peak_states=dict(counters=counters | dict(peak_states=limits.max_states + 1)),
                 transitions=dict(counters=counters | dict(transitions=limits.max_transitions + 1)),
                 pruned=dict(counters=counters | dict(pruned_by_bound=counters["transitions"] + 1)),
                 infeasible=dict(status="infeasible", points=[], selected_point_id=None),
                 resident=dict(caps=frontier["caps"] | dict(resident=[])))
    assert frontier | edits[change] != frontier
    if change == "infeasible":  # Also empty the recorded roster, so only the frontier check can refuse.
        case["points"] = {}
    if change == "resident":  # The recorded inputs match the frontier. A short rank cap must not drop a rank.
        solved["inputs"]["cases"]["c1"]["caps"]["resident"] = []
    case["frontier"] = write(solve, "c1/changed.json", codec.encoded(frontier | edits[change]))
    write(solve, "changed-summary.json", codec.encoded(solved))
    request = dict(track="blackwell", summary_schema="fixture", prices=ref["prices"],
                   solved=report.file_ref(solve / "changed-summary.json"))
    # A changed engine record passes the repricing; the replay proposals still bind the frontier bytes.
    # Another format can leave the menu (a coverage refusal) or change the prices.
    reason = {"counters": "replay proposal", "assignment": None, "infeasible": "feasible point", "resident": "rank cap",
              **dict.fromkeys(("peak_states", "transitions", "pruned"), "budget")}.get(change, "frontier")
    with pytest.raises(ValueError, match=reason):
        report.report_campaign(request, tmp_path, tmp_path / "refused")


@pytest.mark.parametrize("key", ["receipt", "schedule", "scope"])
def test_report_refuses_stages_joined_by_null_digests(tmp_path, monkeypatch, key):
    refs = _campaign(tmp_path, monkeypatch)["variants"]["blackwell"]
    prices = read_pin(tmp_path, refs["prices"])
    solved = campaign_json((tmp_path / "blackwell/stage3_frontier_summary.json").read_bytes())
    for owner in (prices if key == "schedule" else prices["inputs"], solved["inputs"]):
        owner[key] = owner[key] | dict(sha256=None)
    write(tmp_path / "blackwell", "null-summary.json", codec.encoded(solved))
    with pytest.raises(ValueError, match="solve and price inputs differ"):
        report.report_campaign(dict(prices=write(tmp_path, "null-prices", codec.encoded(prices)),
                                    solved=report.file_ref(tmp_path / "blackwell/null-summary.json"),
                                    track="blackwell", summary_schema="fixture"), tmp_path, tmp_path / "null-report")


def test_disk_rate_counts_each_planned_frame_once(tmp_path, monkeypatch):
    refs = _campaign(tmp_path, monkeypatch, mtp=True)["variants"]
    summary = read_pin(tmp_path, refs["blackwell"]["summary"])["tracks"]["blackwell"]
    replay = report.compare_variant_frontiers(refs, tmp_path)["variants"]["blackwell"]
    head = len(pack_fused([("weight", 256, shared_unit(LOW)[0])]))
    disk = head + len(pack_fused([("embed_tokens", 512, shared_unit(LOW)[0])])) + 53 + 8
    for track in (summary, replay):
        row = track["cases"]["full"]["pareto_curve"][0]
        assert row["wire_bytes"] == head and row["payload_bpp"] == 8 * head / 65536
        assert row["total_disk_bytes"] == disk and row["whole_model_disk_bpp"] == 8 * disk / 196612
        assert row["whole_model_resident_bpp"] == 8 * TP1_MIN / 196612


def test_report_selects_mtp_only_from_pinned_measurements_and_replay(tmp_path, monkeypatch):
    ref = _campaign(tmp_path, monkeypatch, mtp=True)["variants"]["blackwell"]
    path = "stage3_frontier_summary.json"
    spec = campaign_json((tmp_path / "blackwell" / path).read_bytes())["inputs"]
    cap = TP1_MIN + 92
    spec["cases"]["full"]["caps"]["resident"] = [cap]
    pact_campaign.solve_campaign(spec, tmp_path, tmp_path / "solve")
    solved = report.file_ref(tmp_path / "solve" / path)
    assignment = codec.sha256({HEAD: HIGH})
    pair = dict(assignment_sha256=assignment, wire_sha256="a" * 64, formats={"mtp.proj": HIGH},
                body_resident_by_rank=[TP1_MIN + 1], resident_by_rank=[cap], positions=2, overlap_sum=1,
                target_ns=[90], draft_ns=[10], verify_ns=[95])
    body = dict(resident_by_rank=[TP1_MIN + 1], target_ns=[90], pairs=[pair])
    measured = dict(schema="prismaquant.pact_mtp_measurements.v1", tiers=["full"], bodies={assignment: body},
                    prices_sha256=ref["prices"]["sha256"], solved_sha256=solved["sha256"],
                    gate_trace_sha256=bytes_sha256hex(b"gate_trace"))
    request = dict(track="blackwell", summary_schema="fixture", prices=ref["prices"], solved=solved,
                   mtp_measurements=write(tmp_path, "pairs", codec.encoded(measured)))
    dest = tmp_path / "joint"
    report.report_campaign(request, tmp_path, dest)
    result = campaign_json((dest / path).read_bytes())["tracks"]["blackwell"]["mtp"]
    assert result["research_only"] and read_pin(dest, result["measurements"]) == measured
    pick = result["tiers"]["full"]
    assert pick["effective_ns"] == "70" and pick["mtp"]["resident_by_rank"] == [91]
    assert pick["assignment_sha256"] == assignment and pick["resident_by_rank"] == [cap]
    (tmp_path / "pairs").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        report.report_campaign(request, tmp_path, tmp_path / "changed")


@pytest.mark.parametrize("changed", ["b2", "wires"])
def test_replay_preserves_both_sampling_manifests_with_a_separate_text_gate(tmp_path, monkeypatch, changed):
    refs = _campaign(tmp_path, monkeypatch)["variants"]["blackwell"]
    prices = read_pin(tmp_path, refs["prices"])
    altered = campaign_json((tmp_path / changed).read_bytes()) | {"gate_trace_sha256": bytes_sha256hex(b"text")}
    ref = write(tmp_path, "changed", codec.encoded(altered))
    prices["inputs"].update(dict(sensitivity=[ref]) if changed == "b2" else dict(catalog=ref))
    with pytest.raises(ValueError, match="trace"):
        report.report_campaign(dict(prices=write(tmp_path, "other", codec.encoded(prices)),
                                    solved=report.file_ref(tmp_path / "blackwell/stage3_frontier_summary.json"),
                                    track="blackwell", summary_schema="fixture"), tmp_path, tmp_path / "other-report")


def test_adaptive_replay_keeps_fixed_formats_and_the_full_acquisition_domain():
    measured, fixed, pending = (BF + f"_R{q}" for q in (512, 768, 1024))
    inputs = dict(continuous=dict(adaptive={}), allowed_formats=[pending, fixed, measured])
    prices = dict(inputs=inputs, allowed_formats=[fixed, measured], adaptive_formats={"m": [measured]})
    realized = {measured, fixed}
    assert report._verified_variant_formats(prices, realized) == [fixed, measured]
    inputs.update(platform_tier="a16")
    assert report._verified_variant_formats(prices | dict(platform_tier="a16"), realized) == [fixed, measured]
    assert inputs["allowed_formats"] == [pending, fixed, measured]
    with pytest.raises(ValueError, match="tier"):
        report._verified_variant_formats(prices, realized)


@pytest.mark.parametrize("private", [80, 120])
def test_mixed_shard_owns_its_private_bytes_and_shares_the_lut(tmp_path, private):
    anchor, other = HIGH + "/m", HIGH + "/n"
    assignment = {"gate": HIGH, "up": BF + "_R1088"}
    tag = block_format_key(assignment)
    receipt = receipt_fixture(tmp_path)
    receipt["scope"]["operators"] = {anchor: op_row(BF, "m", list(assignment), [1024, 1024]),
                                     other: op_row(BF, "n", ["n"], [1024])}
    receipt["resident_inventory"] = [
        census_row(0, "floor", 10, [("stock", "fixed", "weight")]),
        census_row(0, "weights", 100, [(anchor, "m", "words")]),
        census_row(0, "lut", 7, [(anchor, "m", "lut"), (other, "n", "lut")]),
        census_row(0, "second", 40, [(other, "n", "words")])]
    option = BlockOption(assignment, 0, 1, {D: 1}, (OperatorUse(anchor, "m", tuple(assignment)),),
                         (private + 7,), (0,), (0,), time_source="lane_additive_fused_v1")
    prices = dict(input_directory=str(tmp_path), inputs=dict(receipt=write(tmp_path, "receipt", codec.encoded(receipt))),
                  stock=[["stock", "fixed"]], schedule=write(tmp_path, "schedule", codec.encoded(asdict(one_block(tmp_path, receipt, option).schedule))),
                  frames={tag + "/m": dict(reference_operators=[anchor], resident_by_rank=[private + 7]),
                          anchor: {}, other: {}})
    rows = report._resident_backings(prices, tmp_path / "prices", {("m", tag): "mixed", ("m", HIGH): "base",
                                                                   ("n", HIGH): "second"})
    for selected, expected in [({"base"}, 117), ({"mixed"}, private + 17), ({"mixed", "second"}, private + 57)]:
        assert sum(size for shards, size in rows if not shards or selected.intersection(shards)) == expected


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2), (4, 8)])
def test_catalog_parallel_fit_and_launch(tp, ep):
    from prismaquant.pact_checkpoint_catalog import serve_command

    plan = dict(tensor_parallel=tp, expert_parallel=ep)
    fit = dict(tp_size=tp, ep_size=ep)
    assert report._catalog_parallelism(plan, {}, fit) == fit
    command = serve_command("local", [], **fit)
    expected = f"TESSERA_SERVE_MODE=resident vllm serve local --dtype bfloat16 --tensor-parallel-size {tp}"
    assert command == expected + (" --enable-expert-parallel" if ep > 1 else "") + " --enforce-eager"
    if (tp, ep) == (1, 1):
        assert serve_command("local", []) == command
    for field in ("tp_size", "ep_size"):
        for invalid in (True, 0, -1, 1.0, "2", fit[field] + 1):
            with pytest.raises(ValueError, match=field):
                report._catalog_parallelism(plan, {}, fit | {field: invalid})
    with pytest.raises(ValueError, match="ep_size"):
        report._catalog_parallelism(plan, {"expert_parallel": ep + 1}, fit)
    with pytest.raises(ValueError, match="tp_size"):
        report._catalog_parallelism(plan, {}, {"ep_size": ep})
    with pytest.raises(ValueError, match="fit ranks"):
        report._catalog_parallelism(plan, {}, fit | {"ranks": [{"rank": 1}]})
    if ep > 1:
        with pytest.raises(ValueError, match="missing catalog ep_size"):
            report._catalog_parallelism(plan, {}, {"tp_size": tp})


@pytest.mark.parametrize("dimension", ["expert_parallel", "ep_size"])
def test_implicit_ep_one_rejects_distributed_topology_or_receipt(dimension):
    with pytest.raises(ValueError, match="ep_size"):
        report._catalog_parallelism({"tensor_parallel": 2}, {dimension: 2})


def test_asymmetric_rank_census_and_frontier_use_largest_rank(tmp_path):
    key = HIGH + "/m"
    receipt = receipt_fixture(tmp_path, ranks=2)
    receipt["scope"]["operators"] = {f"rank{r}/{key}": op_row(BF, "m", ["m"], [1024], rank=r) for r in range(2)}
    receipt["resident_inventory"] = [
        census_row(0, "floor", 15, [("stock", "fixed", "weight")]),
        census_row(1, "floor", 20, [("stock", "fixed", "weight")]),
        census_row(0, "body", 30, [("rank0/" + key, "m", "words")]),
        census_row(1, "body", 12, [("rank1/" + key, "m", "words")])]
    option = BlockOption({"m": HIGH}, 1, 123, {D: 1},
                         tuple(OperatorUse(f"rank{r}/{key}", "m", ("m",)) for r in range(2)), (30, 12), (0, 0), (0, 0))
    schedule = asdict(one_block(tmp_path, receipt, option, fixed_resident=(15, 20)).schedule)
    priced = dict(input_directory=str(tmp_path), inputs=dict(receipt=write(tmp_path, "receipt", codec.encoded(receipt))),
                  stock=[["stock", "fixed"]], schedule=write(tmp_path, "schedule", codec.encoded(schedule)),
                  frames={key: dict(container_bytes=123)}, members={"m": ["m"]}, fixed_frames={})
    rows = report._resident_backings(priced, tmp_path / "prices", {("m", HIGH): "body"})
    assert rows == [[[], [15, 20]], [["body"], [30, 12]]]
    menus = dict(blackwell=report._edition_prices(priced, schedule, "blackwell"))
    frontier = dict(loss_scale=1, points=[dict(assignment={"m": HIGH}, resident_by_rank=[45, 32], loss=1, wire_bytes=123)])
    variants = dict(blackwell=(priced, schedule, frontier, {}))
    scale, curves, vectors = report._catalog_curves(priced, variants, menus)
    assert (scale, curves) == (1, {"blackwell": [(45, 1, (HIGH,))]})
    assert list(vectors.values()) == [[45, 32]]


def test_scaled_tables_round_trip_through_distributed_catalog(tmp_path, monkeypatch):
    spec = _campaign(tmp_path, monkeypatch, distributed=True)
    path, root = tmp_path / "hf.json", tmp_path / "package"
    path.write_bytes(codec.encoded(spec))
    pact_campaign.main(["package", str(path), str(root)])
    verify_revision_trees(root, spec=path)
    sensitivity = campaign_json((root / "catalog" / SENSITIVITY).read_bytes())
    ple = sensitivity["components"]["ple"]
    assert (ple["resident_bytes"], ple["params"], ple["payload_bytes"]) == (0, 128, 132)
    for name in ("rows-1.safetensors", "rows-14.safetensors"):
        assert (root / "main" / name).read_bytes() == (tmp_path / "source" / name).read_bytes()
        assert sensitivity["shards"][name]["sha256"] == file_sha256hex(tmp_path / "source" / name)
    manifest = campaign_json((root / "main" / package.MANIFEST).read_bytes())
    fit = manifest["totals"]["per_rank"]
    assert (fit["tp_size"], fit["ep_size"]) == (2, 2)
    assert [(row["rank"], row["total_bytes"]) for row in fit["ranks"]] == [(0, 164908), (1, 164909)]
    assert sensitivity["frontiers"]["blackwell"][0][0] == 164909
    assert sorted(sensitivity["resident_by_rank"].values()) == [[164908, 164909], [164909, 164910]]


def test_embedding_rank_size_cannot_replace_whole_vocabulary_size(tmp_path, monkeypatch):
    spec = _campaign(tmp_path, monkeypatch, distributed=True, whole=SHARD)
    root = tmp_path / "bad"
    root.mkdir()
    with pytest.raises(ValueError, match="export embedding resident bytes differ"):
        package.package_campaign(spec, tmp_path, root)


def test_catalog_verifies_exact_rank_roster_without_spec(tmp_path, monkeypatch):
    spec = _campaign(tmp_path, monkeypatch, distributed=True)
    root = tmp_path / "package"
    root.mkdir()
    package.package_campaign(spec, tmp_path, root)
    catalog = root / "catalog"
    table, index, upload = (campaign_json(path.read_bytes()) for path in
                            (catalog / SENSITIVITY, catalog / INDEX, root / UPLOAD_PLAN))
    ranks = table.pop("resident_by_rank")
    for invalid in ({}, {"resident_by_rank": []}, {"resident_by_rank": ranks | {"0" * 64: [1, 2]}}):
        data = codec.encoded(table | invalid)
        index["sensitivity_sha256"] = bytes_sha256hex(data)
        for name, raw in ((SENSITIVITY, data), (INDEX, codec.encoded(index))):
            (catalog / name).unlink()
            (catalog / name).write_bytes(raw)
            upload["revisions"]["catalog"][name] = dict(bytes=len(raw), sha256=bytes_sha256hex(raw))
        (root / UPLOAD_PLAN).write_bytes(codec.encoded(upload))
        with pytest.raises(ValueError, match="resident_by_rank"):
            verify_revision_trees(root)


def test_table_staging_removes_only_its_own_failed_target(tmp_path, monkeypatch):
    import errno
    import fcntl

    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"rows")
    source.chmod(0o644)
    ref = dict(bytes=4, sha256=file_sha256hex(source))
    for error, refusal in ((errno.EOPNOTSUPP, ValueError), (errno.EXDEV, OSError)):
        monkeypatch.setattr(fcntl, "ioctl", Mock(side_effect=OSError(error, "no clone")))
        with pytest.raises(refusal, match="read-only" if refusal is ValueError else "no clone"):
            package._link_table(source, target, ref)
        assert not target.exists()
    target.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        package._link_table(source, target, ref)
    assert target.read_bytes() == b"other"


def test_tp_only_producer_fit_takes_the_authenticated_ep_placement():
    """Tessera fits the TP ranks only; the export binding authenticates the EP placement (TP2 x EP2)."""
    from prismaquant.pact_campaign_ranks import producer_fit, producer_parallelism

    plan = dict(tensor_parallel=2, expert_parallel=2, stacks={"m": dict(experts=4)}, engine_options={})
    frames = [{"frame": r} for r in range(4)]
    binding = dict(rank_frames=frames, parallelism=producer_parallelism(plan, frames))
    fit = dict(tp_size=2, mtp_draft_layers=0, ranks=[dict(rank=r) for r in range(2)])
    assert report._catalog_parallelism(plan, {}, producer_fit(fit, plan, binding)) == dict(tp_size=2, ep_size=2, world_size=4)
    with pytest.raises(ValueError, match="missing catalog ep_size"):
        report._catalog_parallelism(plan, {}, producer_fit(fit, plan))
    for forged in (dict(binding, rank_frames=frames[::-1]), dict(binding, parallelism=None)):
        with pytest.raises(ValueError, match="unauthenticated EP producer fit"):
            producer_fit(fit, plan, forged)
