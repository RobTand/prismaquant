"""Check PACT package publication with pinned CPU fixtures."""

from dataclasses import asdict, replace
from itertools import combinations, product

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_torch_file

from prismaquant import pact_campaign
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, write
from prismaquant.pact_campaign_report import catalog_frontier, report_campaign
from prismaquant.pact_checkpoint_catalog import (
    CONFIG, INDEX, MANIFEST, MTP_HEAD_ERROR, SCHEMA, SENSITIVITY, SERVING, UPLOAD_PLAN, WEIGHT_INDEX,
    CheckpointCatalog, gb_bytes, main, required_engine_args, tier_grid, verify_revision_trees,
)
from prismaquant.pact_v2_binder import BlockOption, OperatorUse, TraceEdge
from tests.pact_v2_fixtures import BF, D, FP4, FP8, P, census_row, one_block, op_row, price, receipt_fixture


FORMATS = (FP4 + "_R896", FP8 + "_R1024", BF + "_R1024")
BODY = "model.language_model.layers.0.mlp.experts"
HEAD = "language_model.lm_head"
EXPERTS = (BODY + ".0.gate_proj", BODY + ".0.up_proj")
FIXED = "model.language_model.embed_tokens.weight"
VISION = "model.visual.proj.weight"
MTP = "mtp.proj.weight"
PLE = "model.language_model.layers.0.ple.ngram_embedding.shard_0.weight"


def _json(path):
    return campaign_json(path.read_bytes())


def _replace(root, path, doc):
    raw = codec.encoded(doc)
    (root / path).write_bytes(raw)
    return dict(path=path, sha256=bytes_sha256hex(raw), byte_count=len(raw))


def _prices(module, fmt):
    i = FORMATS.index(fmt)
    increments = (0, 500_000_000, 1_200_000_000) if module == BODY else (0, 300_000_000, 1_500_000_000)
    return 2 + i, increments[i] + 500_000_000, (19, 8, 0)[i]


def _reports(root, put, plan, topology, source, members):
    receipt = receipt_fixture(root)
    scope = receipt["scope"]
    scope.update(profile_sha256=plan["sha256"], structure="routed_moe",
                 routing_trace_sha256="b" * 64, routing_histogram={"0": 1}, tessera_e4m3_decode_once="0")
    fixed = gb_bytes("17")
    stock = "stock/fixed"
    scope["operators"][stock] = op_row("stock", FIXED, (FIXED,), (1024,))
    records = [census_row(0, "fixed", fixed, [(stock, FIXED, "weight")])]
    wires, b2, frames, options = {}, {}, {}, {}
    for module, units in members.items():
        options[module] = {}
        for fmt, family, rung in zip(FORMATS, (FP4, FP8, BF), (896, 1024, 1024), strict=True):
            wire, resident, loss = _prices(module, fmt)
            key = f"{fmt}/{module}"
            scope["operators"][key] = op_row(family, module, units, (rung,) * len(units)) | {
                "structure": "routed_moe" if module == BODY else "dense"}
            records.append(census_row(0, key, resident, [(key, module, "weight")]))
            options[module][fmt] = BlockOption(dict.fromkeys(units, fmt), loss, wire, {D: 1, P: 1},
                                                (OperatorUse(key, module, units),), (resident,), (0,), (0,))
            frames[key] = dict(container_bytes=wire, projections={})
            for i, unit in enumerate(units):
                wires.setdefault(fmt, {})[unit] = dict(blob_sha256=codec.sha256([fmt, unit]))
                b2.setdefault(unit, {})[fmt] = dict(b2=loss if i == 0 else 0, wire_sha256="a" * 64)
    for phase, size in product(scope["phases"], (1, 2)):
        for families in combinations((BF, FP4, FP8), size):
            receipt["checkpoint_rows"].append(dict(phase=phase, active_set=sorted(families), price=price(0)))
    edges = ()
    if HEAD in members:
        edges = (TraceEdge("body-to-head", 0, 1),)
        for phase, left, right in product(scope["phases"], (BF, FP4, FP8), (BF, FP4, FP8)):
            receipt["boundary_rows"].append(dict(phase=phase, edge=edges[0].edge_id,
                                                 left=[f"{left}/kernel", f"{phase}/decoder"],
                                                 right=[f"{right}/kernel", f"{phase}/decoder"], price=price(0)))
    scope_digest = ComminglingScope.parse(scope).digest()
    receipt["inventory_basis"] = "resident_tensors"
    receipt["evidence"]["resident_tensors"] = put("census.json", dict(
        scope_sha256=scope_digest, modules={k: row["modules"] for k, row in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records]))
    receipt["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    shared = dict(scope=put("scope.json", scope), receipt=put("receipt.json", receipt),
                  sensitivity=[put("b2.json", {"per_unit": b2})], plan_inputs=plan, topology=topology,
                  catalog=put("wires.json", dict(catalog=wires, source_files=source, plan_inputs=plan)))
    editions, baseline = {}, None
    case = dict(workload=dict(unit="step", denominator=1, phases=[[1, 1]], decode_only=True),
                caps=dict(wire=None, resident=None, placement=None, latency_ms=None), objective="workload_ms")
    for edition, menu in (("blackwell", FORMATS), ("universal", FORMATS[1:])):
        dest = root / edition
        schedules = tuple(tuple(row[fmt] for fmt in menu) for row in options.values())
        schedule = asdict(one_block(root, receipt, schedules[0][0], blocks=schedules, fixed_resident=(fixed,),
                                    edges=dict.fromkeys(scope["phases"], edges)).schedule)
        schedule_ref = write(dest, "schedule.json", codec.encoded(schedule))
        allowed = {"allowed_formats": menu} if edition == "universal" else {}
        quant_params = sum(len(units) * 4 for units in members.values())
        prices = write(dest, "prices.json", codec.encoded(dict(
            inputs=shared | allowed, input_directory=str(root), scope_digest=scope_digest, schedule=schedule_ref,
            members=members, quantizable_params=quant_params, fixed_frames={}, frames=frames,
            stock=[[stock, FIXED]], shared_bf16_bytes=4, uniform_endpoints={}, cell_launch_agreement={},
            decode_once="0", **allowed)))
        pact_campaign.solve_campaign(dict(scope=shared["scope"], receipt=shared["receipt"], schedule=schedule_ref,
                                          cases={"full": case}, goal="frontier", limits={}), root, dest, schedule_base=dest)
        solved = "stage3_frontier_summary.json"
        report_campaign(dict(prices=prices, solved=dict(path=solved, sha256=file_sha256hex(dest / solved)),
                             track=edition, summary_schema="fixture"), dest, dest / "report")
        summary = dest / "report" / solved
        editions[edition] = dict(prices=prices | {"path": f"{edition}/prices.json"}, case="full",
                                 summary=dict(path=str(summary.relative_to(root)), sha256=file_sha256hex(summary)))
        if baseline is None:
            baseline = _json(dest / "full/frontier.json")["points"][0]
    return editions, wires, baseline, scope_digest


def _make_campaign(root, monkeypatch, *, passthrough=False, tied=False, missing_scale=False):
    def put(name, value):
        return write(root, name, codec.encoded(value))

    # This fixture uses the Python solver. Exercise the same receipt and publication code.
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    members = {BODY: EXPERTS} if passthrough or tied else {BODY: EXPERTS, HEAD: (HEAD,)}
    source = put("source.json", {"original.safetensors": "a" * 64})
    ple = root / "ngram-00001.safetensors"
    save_torch_file({PLE: torch.tensor([7, 8], dtype=torch.bfloat16)}, ple)
    topology = put("topology.json", dict(blocks=[dict(module=m, members=units) for m, units in members.items()],
                                         fixed_wire_manifest={}))
    architecture = "Qwen4MoeForConditionalGeneration"
    quant_params = sum(len(units) * 4 for units in members.values())
    first_fixed = 4 if not passthrough else 8
    plan = put("plan.json", dict(topology_sha256=topology["sha256"], total_unique_params=quant_params + first_fixed + 14,
                                 quantizable_params=quant_params, tensor_parallel=1, architectures=[architecture],
                                 engine_options=dict(language_model_only=True), output_head_tensor=None if tied else "lm_head.weight",
                                 shared_files=dict(files={ple.name: dict(source=str(ple), sha256=file_sha256hex(ple))},
                                                   weight_map={PLE: ple.name}), fixed_members={}, expert_units={},
                                 fixed_source_bytes={VISION: 10, MTP: 14}, source_keys={
                                     u: "lm_head.weight" if u == HEAD else u + ".weight"
                                     for units in members.values() for u in units}, stacks={}))
    editions, wires, baseline, scope_digest = _reports(root, put, plan, topology, source, members)
    arms = []
    for i, fmt in enumerate(FORMATS):
        dest = root / f"arm-{i}"
        dest.mkdir()
        modules, tensors, groups = {}, {}, {}
        for module, units in members.items():
            frame = _prices(module, fmt)[0]
            is_routed = module == BODY
            roles = []
            for j, unit in enumerate(units):
                role = dict(tensor="lm_head.weight" if unit == HEAD else unit + ".weight", rows=2, cols=2,
                            q256=int(fmt.split("_R")[1]), cached_blob_sha256=wires[fmt][unit]["blob_sha256"])
                wire = unit + ".wire" if is_routed else module + ".wire_bytes"
                if is_routed:
                    payload = 1 if j == 0 else frame - 1
                    role.update(wire=wire, source_tensor=BODY + ".gate_up_proj", group="w13")
                else:
                    payload = frame
                tensors[wire] = np.full(payload, i + 1, dtype=np.uint8)
                if i == 0:
                    scale_name = unit + (".input_global_scale" if is_routed else ".trellis_input_global_scale")
                    if not (missing_scale and unit == EXPERTS[1]):
                        tensors[scale_name] = np.array([0.5], dtype=np.float32)
                    if is_routed:
                        role["input_global_scale"] = 0.5
                roles.append(role)
            route = ("TESSERA_NVFP4", "TESSERA_FP8", "TESSERA_BF16")[i]
            structure = "routed_moe" if is_routed else "dense"
            modules[module] = dict(family=route, structure=structure, roles=roles, wire_bytes=frame,
                                   container_bytes=frame, resident_bytes_resident_mode=frame)
            if i == 0 and not is_routed:
                modules[module]["input_global_scale"] = 0.5
            groups[module] = dict(format="TESSERA", targets=[module], scheme=dict(family=route, structure=structure))
        tensors.update({FIXED: np.arange(4, dtype=np.float16).reshape(2, 2),
                        VISION: np.arange(5, dtype=np.float16), MTP: np.arange(7, dtype=np.float16)})
        if passthrough:
            tensors["lm_head.weight"] = np.zeros((2, 2), dtype=np.float16)
        save_file(tensors, dest / "model.safetensors")
        conf = put(f"arm-{i}/{CONFIG}", dict(architectures=[architecture], language_model_only=False,
                   vision_config=dict(model_type="qwen4_moe_vision"),
                   text_config=dict(tie_word_embeddings=tied, mtp_num_hidden_layers=1,
                                    mtp=dict(num_hidden_layers=1, layer_types=["full_attention"])),
                   quantization_config=dict(quant_method="tessera", format="mixed-precision", config_groups=groups, ignore=[])))
        gate = dict(contract="tessera/serving/runtime_contract.json", contract_version=81, construction_census={},
                    allow_unserveable=False, allow_unrouted=False, passthrough_unrouted=False,
                    unserveable_overrides=[], unrouted=[], research_selected_decoder_only=[],
                    geometry=dict(attested_modules=1, unattested_modules=[], row_sliced_modules=[]))
        manifest = put(f"arm-{i}/{MANIFEST}", dict(
            modules=modules, source="/scratch/body-src", git="47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea",
            export_identity=dict(options={"require_lane": []}), requires_lanes=[], serving_gate=gate,
            routed_moe=dict(reason="fixture routed stack", modules=[], packed_source_tensors=1, unpacked_source_tensors=0),
            vllm_fp4_predicate=dict(attested={"build": "fixture"}), totals=dict(per_rank={"tp_size": 1})))
        binding = put(f"arm-{i}/binding.json", dict(plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"],
                      config_sha256=conf["sha256"], manifest_sha256=manifest["sha256"], body_index_sha256=None,
                      tensors=dict.fromkeys(tensors, "model.safetensors"),
                      files={"model.safetensors": file_sha256hex(dest / "model.safetensors")}))
        arms.append(dict(checkpoint=dest.name, binding=binding))
    resident = baseline["resident_by_rank"][0]
    costs = {key: put(f"{key}-residency.json", dict(
        schema=f"{SCHEMA}.optional_residency.v1", component=key, basis="unique_cuda_resident_tensors",
        scope_digest=scope_digest, plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"],
        baseline_assignment_sha256=baseline["assignment_sha256"], baseline_resident_bytes=resident,
        enabled_resident_bytes=resident + size)) if size else None
             for key, size in (("vision", 10), ("mtp", 22 if passthrough or tied else 0))}
    assets = {name: put(name, {}) for name in ("tokenizer.json", "tokenizer_config.json")}
    return dict(variants=editions, exports=arms, flagship="blackwell-min-vl", assets=assets, optional_resident_bytes=costs)


def _package(root, spec, name="hf"):
    spec_path = root / write(root, name + ".json", codec.encoded(spec))["path"]
    result = root / name
    pact_campaign.main(["package", str(spec_path), str(result)])
    return result


def _open(root):
    return CheckpointCatalog((root / "catalog" / INDEX).read_bytes(), (root / "catalog" / SENSITIVITY).read_bytes())


def test_pinned_campaign_packages_native_revisions_and_frozen_checkpoint(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch)
    root = _package(tmp_path, spec)
    catalog = root / "catalog"
    opened = _open(root)
    choice = opened.select(gb_bytes("19"), "blackwell")
    assert choice.formats == (FORMATS[1], FORMATS[1])
    assert choice.resident_bytes == gb_bytes("18.8")
    assert choice.required_engine_args == ("--language-model-only",)
    assert "lm-head-tessera_e4m3_k1_r1024.safetensors" in choice.shards
    upload = verify_revision_trees(root)
    assert upload == _json(root / UPLOAD_PLAN)["revisions"]
    assert {INDEX, SENSITIVITY, "README.md"} <= upload["main"].keys()
    assert SERVING in upload["catalog"] and SERVING not in upload["main"]
    assert opened.index["tiers"]["blackwell-min-vl"]["required_engine_args"] == []
    assert opened.index["tiers"]["blackwell-min"]["required_engine_args"] == ["--language-model-only"]
    assert "--language-model-only" in (root / "main/README.md").read_text()
    assert set(opened.tier_diff("blackwell-min", "main")["added"]) == {"vision-00001.safetensors"}
    assert "mtp-00001.safetensors" in upload["catalog"]
    assert not any(name.endswith("-mtp") for name in upload)
    with pytest.raises(ValueError, match="passthrough lm_head"):
        opened.select(gb_bytes("23"), "blackwell", mtp=True)
    recipe = _json(catalog / SERVING)
    forged = replace(choice, mtp=True, shards=(*choice.shards, "mtp-00001.safetensors"))
    with pytest.raises(ValueError, match="passthrough lm_head"):
        opened.write_checkpoint(forged, recipe, tmp_path)

    for name in ("ngram-00001.safetensors", "tokenizer.json"):
        original = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(b"mutated after packaging")
        assert (catalog / name).read_bytes() == (root / "main" / name).read_bytes() == original
    dest = tmp_path / "selected"
    fetched = []

    def fetch(name):
        fetched.append(name)
        return catalog / name

    opened.materialize(choice, fetch, dest)
    assert set(fetched) == {SERVING, "tokenizer.json", "tokenizer_config.json", *choice.shards}
    config = _json(dest / CONFIG)
    assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"] and config["vision_config"]
    assert "language_model_only" not in config
    assert config["text_config"]["mtp"]["num_hidden_layers"] == 0
    weights = _json(dest / WEIGHT_INDEX)
    assert VISION not in weights["weight_map"] and MTP not in weights["weight_map"]
    assert set(weights["weight_map"].values()) == set(choice.shards)
    disk = sum((dest / filename).stat().st_size for filename in set(weights["weight_map"].values()))
    assert weights["metadata"]["total_size"] == disk
    manifest = _json(dest / MANIFEST)
    original = _json(tmp_path / "arm-1" / MANIFEST)
    assert manifest["required_engine_args"] == ["--language-model-only"]
    assert manifest["serving_gate"] == original["serving_gate"]
    assert manifest["source"] == original["source"] and manifest["git"] == original["git"]
    assert manifest["requires_lanes"] == original["requires_lanes"]
    assert manifest["routed_moe"] == dict(disposition="quantized", reason="fixture routed stack", modules=[],
                                          packed_source_tensors=1, unpacked_source_tensors=0, quantized_stacks=[BODY],
                                          quantized_source_tensors=1, quantized_logical_units=2)
    assert manifest["vllm_fp4_predicate"]["format"] == config["quantization_config"]["format"]
    assert manifest["vllm_fp4_predicate"]["quant_method"] == config["quantization_config"]["quant_method"]
    assert manifest["vllm_fp4_predicate"]["vllm_is_nvfp4_quantized"] is False
    assert manifest["totals"]["checkpoint_bytes"] == disk
    assert manifest["totals"]["per_rank"]["ranks"][0]["items"]["routed_moe_resident_mode_bytes"] == 3
    with safe_open(dest / weights["weight_map"][FIXED], framework="np") as handle:
        np.testing.assert_array_equal(handle.get_tensor(FIXED), [[0, 1], [2, 3]])
    info = opened.describe(choice)
    assert (info["payload_bpp"], info["whole_model_disk_bpp"], info["whole_model_resident_bpp"]) == (
        8 * 6 / 12, 8 * disk / 30, 8 * gb_bytes("18.8") / 16)
    for edition, menu in (("blackwell", FORMATS), ("universal", FORMATS[1:])):
        for budget in range(gb_bytes("18"), gb_bytes("21"), gb_bytes("0.1")):
            feasible = []
            for left, right in product(menu, repeat=2):
                _, body_resident, body_loss = _prices(BODY, left)
                _, head_resident, head_loss = _prices(HEAD, right)
                resident = gb_bytes("17") + body_resident + head_resident
                if resident <= budget:
                    feasible.append((body_loss + head_loss, resident))
            if feasible:
                picked = opened.select(budget, edition)
                assert (picked.loss_ticks, picked.resident_bytes) == min(feasible)
            else:
                with pytest.raises(ValueError, match="requires at least"):
                    opened.select(budget, edition)

    main([str(root), "verify"])
    assert "Verified" in capsys.readouterr().out
    stale = root / "main/stale.json"
    stale.touch()
    with pytest.raises(ValueError, match="file roster"):
        verify_revision_trees(root)
    stale.unlink()
    cfg = root / "main" / CONFIG
    original = cfg.read_bytes()
    cfg.write_bytes(original.replace(b"Qwen4Moe", b"Qwen4Foo"))
    with pytest.raises(ValueError, match="file identity"):
        verify_revision_trees(root)
    cfg.unlink()
    cfg.symlink_to(dest / CONFIG)
    with pytest.raises(ValueError, match="symlink"):
        verify_revision_trees(root)

    damaged = catalog / choice.shards[0]
    damaged.unlink()
    damaged.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="identity"):
        opened.materialize(choice, catalog.joinpath, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()
    assert (dest / choice.shards[0]).stat().st_size > 7


@pytest.mark.parametrize("tied", [False, True])
def test_mtp_accepts_passthrough_or_tied_head(tmp_path, monkeypatch, tied):
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch, passthrough=not tied, tied=tied))
    catalog = _open(root)
    for vision, mtp in product((False, True), repeat=2):
        choice = catalog.select(gb_bytes("21"), "blackwell", vision=vision, mtp=mtp)
        desc = catalog.describe(choice)
        assert desc["resident_params"] == (12 if tied else 16) + (5 if vision else 0) + (7 if mtp else 0)
        assert choice.resident_bytes == gb_bytes("18.7") + 10 * vision + 22 * mtp
        name = "blackwell-max" + "-vl" * vision + "-mtp" * mtp
        maps = _json(root / name / WEIGHT_INDEX)["weight_map"]
        assert (MTP in maps) == mtp and (VISION in maps) == vision
        assert ("lm_head.weight" in maps) is not tied
        assert _json(root / name / CONFIG)["text_config"]["mtp"]["num_hidden_layers"] == int(mtp)
    assert required_engine_args(dict(architectures=["Qwen3ForCausalLM"]), False) == ()


@pytest.mark.parametrize("case, error", [
    ("zero-flag", "zero engine arguments"), ("mtp", MTP_HEAD_ERROR.split(".")[0]),
    ("empty-assets", "required loader assets"), ("no-scale", "input_global_scale"),
    ("scope", "resident receipt scope differs"), ("under-floor", "below its passthrough payload"),
    ("changed-arm", "file identity"),
])
def test_package_refuses_bad_inputs(tmp_path, monkeypatch, capsys, case, error):
    spec = _make_campaign(tmp_path, monkeypatch, missing_scale=case == "no-scale")
    if case == "zero-flag":
        spec["flagship"] = "blackwell-min"
    elif case == "mtp":
        spec["flagship"] = "blackwell-min-vl-mtp"
    elif case == "empty-assets":
        spec["assets"] = {}
    elif case in ("scope", "under-floor"):
        ref = spec["optional_resident_bytes"]["vision"]
        receipt = _json(tmp_path / ref["path"])
        if case == "scope":
            receipt["scope_digest"] = "b" * 64
        else:
            receipt["enabled_resident_bytes"] = receipt["baseline_resident_bytes"] + 1
        spec["optional_resident_bytes"]["vision"] = _replace(tmp_path, ref["path"], receipt)
    elif case == "changed-arm":
        arm = tmp_path / "arm-0/model.safetensors"
        arm.write_bytes(arm.read_bytes()[:-1] + b"x")
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec)
    assert error in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("tamper", ["resident", "truncate", "census"])
def test_catalog_replays_frontier_and_reconstructs_census(tmp_path, monkeypatch, tamper):
    spec = _make_campaign(tmp_path, monkeypatch)
    refs = spec["variants"]["blackwell"]
    priced, schedule, frontier, _ = catalog_frontier(tmp_path, refs)
    assert "allowed_formats" not in priced
    assert schedule["fixed_resident"] == [gb_bytes("17")]
    universal, _, _, _ = catalog_frontier(tmp_path, spec["variants"]["universal"])
    assert universal["allowed_formats"] == list(FORMATS[1:])
    summary_path = tmp_path / refs["summary"]["path"]
    report = _json(summary_path)
    track = report["tracks"]["blackwell"]
    assert track["allowed_formats"] is None
    case = track["cases"]["full"]
    if tamper == "census":
        priced["stock"] = []
        refs["prices"] = _replace(tmp_path, refs["prices"]["path"], priced)
        report["prices_sha256"] = refs["prices"]["sha256"]
    else:
        point = frontier["points"][0]
        if tamper == "truncate":
            frontier["points"].remove(point)
            del case["points"][point["point_id"]]
        else:
            point["resident_by_rank"] = [1]
        case["frontier"] = _replace(summary_path.parent, case["frontier"]["path"], frontier)
        for row in frontier["points"]:
            ref = case["points"][row["point_id"]]
            proof = _json(summary_path.parent / ref["path"])
            proof["frontier_sha256"] = case["frontier"]["sha256"]
            proof["resident_by_rank"] = row["resident_by_rank"]
            case["points"][row["point_id"]] = _replace(summary_path.parent, ref["path"], proof)
    refs["summary"] = _replace(tmp_path, refs["summary"]["path"], report)
    with pytest.raises(ValueError, match="frontier replay differs|wire or resident proof differs"):
        catalog_frontier(tmp_path, refs)


def test_grid_clips_card_aliases_and_keeps_saturation(tmp_path, monkeypatch):
    root = _package(tmp_path, _make_campaign(tmp_path, monkeypatch))
    catalog = _open(root)
    grid = tier_grid(catalog, "blackwell", epsilon=100)
    assert set(name for name, (_, card) in grid.items() if card is None) == {"min", "max"}
    assert grid["min"][0].loss_ticks > grid["max"][0].loss_ticks == 0
    assert grid["24gb-max"][1] == gb_bytes("24")
    assert "12gb-balanced" not in grid
    assert "blackwell-max-vl" in catalog.index["tiers"]
    assert not any("20.70000001" in name for name in catalog.index["tiers"])
    index = (root / "catalog" / INDEX).read_bytes()
    data = (root / "catalog" / SENSITIVITY).read_bytes()
    with pytest.raises(ValueError, match="SHA-256"):
        CheckpointCatalog(index, data + b" ")
