"""Check catalog bytes, exact budget choices, and the local HF layout on one CPU."""

from itertools import product

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.pact_campaign import main as campaign_main
from prismaquant.pact_campaign_io import campaign_json, write
from prismaquant.pact_checkpoint_catalog import (
    CONFIG, INDEX, MANIFEST, SCHEMA, SENSITIVITY, SERVING, WEIGHT_INDEX, CheckpointCatalog, gb_bytes, main, tier_grid,
)


FORMATS = ("TESSERA_E2M1_K2_R896", "TESSERA_E4M3_K1_R1024", "TESSERA_BF16_K1_R1024")
MODULES = ("model.layers.0.attn", "lm_head")
ROUTES = ("TESSERA_NVFP4", "TESSERA_FP8", "TESSERA_BF16")
FIXED = "model.embed_tokens.weight"
VISION = "model.visual.proj.weight"
MTP = "mtp.proj.weight"
PLE = "model.layers.0.ple.ngram_embedding.shard_0.weight"


def _json(path):
    return campaign_json(path.read_bytes())


def _prices(module, fmt):
    i = FORMATS.index(fmt)
    # Different byte widths make the LD and head choices compete at the same budget.
    increments = (0, 500_000_000, 1_200_000_000) if module == MODULES[0] else (0, 300_000_000, 1_500_000_000)
    return 2 + i, increments[i] + 500_000_000, (19, 7, 0)[i]


def _make_campaign(root):
    def put(name, value):
        return write(root, name, codec.encoded(value))

    source = put("source.json", {"original.safetensors": "a" * 64})
    ple = root / "ngram-00001.safetensors"
    save_file({PLE: np.array([7, 8], dtype=np.uint16)}, ple)
    topology = put("topology.json", dict(blocks=[dict(module=m, members=[m]) for m in MODULES],
                                         fixed_wire_manifest={}))
    plan = put("plan.json", dict(topology_sha256=topology["sha256"], total_unique_params=16, tensor_parallel=1,
                                 engine_options=dict(language_model_only=True), output_head_tensor="lm_head.weight",
                                 shared_files=dict(files={ple.name: dict(source=str(ple), sha256=file_sha256hex(ple))},
                                                   weight_map={PLE: ple.name}), fixed_members={}, expert_units={},
                                 source_keys={m: m + ".weight" for m in MODULES}, stacks={}))
    receipt = put("receipt.json", {})
    base_inputs = dict(scope=receipt, receipt=receipt, sensitivity=[receipt], plan_inputs=plan, topology=topology)
    wires = {fmt: {m: dict(blob_sha256=codec.sha256([fmt, m])) for m in MODULES} for fmt in FORMATS}
    catalog = put("wires.json", dict(catalog=wires, source_files=source, plan_inputs=plan))
    shared_inputs = dict(base_inputs, catalog=catalog)
    fixed = gb_bytes("17")
    editions = {}
    for edition, menu in (("blackwell", FORMATS), ("universal", FORMATS[1:])):
        blocks = [[dict(assignment={m: f}, wire_bytes=w, resident_bytes=[r], loss=loss)
                   for f in menu for w, r, loss in [_prices(m, f)]] for m in MODULES]
        schedule = put(f"{edition}/schedule.json", dict(blocks=blocks, scope_digest="scope", fixed_resident=[fixed]))
        prices = put(f"{edition}/prices.json",
                     dict(inputs=shared_inputs, input_directory=str(root), scope_digest="scope", schedule=schedule | {"path": "schedule.json"},
                          allowed_formats=menu, members={m: [m] for m in MODULES}, quantizable_params=8,
                          fixed_frames={}, frames={f"{f}/{m}": dict(container_bytes=_prices(m, f)[0]) for m in MODULES for f in menu}))
        points = []
        for a, b in product(menu, repeat=2):
            assigned = dict(zip(MODULES, (a, b), strict=True))
            wire, resident, loss = map(sum, zip(_prices(MODULES[0], a), _prices(MODULES[1], b), strict=True))
            points.append(dict(point_id=f"p{len(points)}", loss=loss, wire_bytes=wire, resident_by_rank=[fixed + resident],
                               assignment=assigned, assignment_sha256=codec.sha256(assigned)))
        front = put(f"{edition}/frontier.json", dict(points=points, goal="frontier", complete=True, status="complete",
                                                     caps=dict(wire=None, placement=None, resident=None, latency_ms=None),
                                                     receipt_sha256=receipt["sha256"], schedule_sha256=schedule["sha256"],
                                                     scope_digest="scope", loss_scale=1))
        proofs = {p["point_id"]: put(f"{edition}/{p['point_id']}.json",
                                    dict(verdict="pass", point_id=p["point_id"], frontier_sha256=front["sha256"],
                                         replay_assignment_sha256=p["assignment_sha256"], wire_bytes=p["wire_bytes"],
                                         manifest_wire_delta_bytes=0, census_resident_delta_bytes=[0],
                                         resident_by_rank=p["resident_by_rank"])) | {"path": p["point_id"] + ".json"}
                  for p in points}
        summary = put(f"{edition}/summary.json", dict(prices_sha256=prices["sha256"], inputs=shared_inputs, scope_digest="scope",
                      tracks={edition: dict(schedule=schedule | {"path": "schedule.json"}, allowed_formats=menu,
                                            cases=dict(full=dict(frontier=front | {"path": "frontier.json"}, points=proofs)))}))
        editions[edition] = dict(prices=prices, summary=summary, case="full")
    arms = []
    for i, fmt in enumerate(FORMATS):
        dest = root / f"arm-{i}"
        dest.mkdir()
        modules = {}
        for module in MODULES:
            wire, _, _ = _prices(module, fmt)
            modules[module] = dict(family=ROUTES[i], roles=[dict(tensor=module + ".weight", rows=2, cols=2,
                                   q256=int(fmt.split("_R")[1]), cached_blob_sha256=wires[fmt][module]["blob_sha256"])],
                                   wire_bytes=wire, container_bytes=wire, resident_bytes_resident_mode=wire)
        groups = {m: dict(format="TESSERA", targets=[m], scheme=dict(family=row["family"], structure="dense"))
                  for m, row in modules.items()}
        tensors = {m + ".wire_bytes": np.full(row["container_bytes"], i + 1, dtype=np.uint8) for m, row in modules.items()}
        tensors.update({key: np.arange(n, dtype=np.uint8) for key, n in ((FIXED, 4), (VISION, 5), (MTP, 7))})
        save_file(tensors, dest / "model.safetensors")
        mapping = dict.fromkeys(tensors, "model.safetensors")
        conf = put(f"arm-{i}/{CONFIG}", dict(architectures=["Qwen4MoeForConditionalGeneration"], language_model_only=False,
                   vision_config=dict(model_type="qwen4_moe_vision"),
                   text_config=dict(mtp_num_hidden_layers=1, mtp=dict(num_hidden_layers=1, layer_types=["full_attention"])),
                   quantization_config=dict(quant_method="tessera", config_groups=groups, ignore=[])))
        manifest = put(f"arm-{i}/{MANIFEST}", dict(modules=modules, git="fixture", requires_lanes=[],
                       serving_gate=dict(contract_version=81, construction_census={}, allow_unserveable=False,
                                         allow_unrouted=False, unserveable_overrides=[], unrouted=[])))
        binding = put(f"arm-{i}/binding.json", dict(plan_inputs_sha256=plan["sha256"], source_files_sha256=source["sha256"],
                      config_sha256=conf["sha256"], manifest_sha256=manifest["sha256"], body_index_sha256=None,
                      tensors=mapping, files={"model.safetensors": file_sha256hex(dest / "model.safetensors")}))
        arms.append(dict(checkpoint=dest.name, binding=binding))
    return dict(variants=editions, exports=arms, flagship="blackwell-19.0gb",
                assets={"tokenizer.json": put("tokenizer.json", {})}, optional_resident_bytes=dict(vision=5, mtp=9))


def test_pinned_campaign_packages_native_revisions_and_custom_checkpoint(tmp_path, capsys):
    spec = _make_campaign(tmp_path)
    spec_path = tmp_path / write(tmp_path, "package.json", codec.encoded(spec))["path"]
    root = tmp_path / "hf"
    campaign_main(["package", str(spec_path), str(root)])
    catalog = root / "catalog"
    index_raw, sensitivity_raw = (catalog / INDEX).read_bytes(), (catalog / SENSITIVITY).read_bytes()
    opened = CheckpointCatalog(index_raw, sensitivity_raw)
    choice = opened.select(gb_bytes("19"), "blackwell")
    assert choice.formats == (FORMATS[1], FORMATS[1])
    assert choice.resident_bytes == gb_bytes("18.8")  # The smallest 14-loss point under 19 GB.
    assert "lm-head-tessera_e4m3_k1_r1024.safetensors" in choice.shards
    upload = _json(root / "upload-plan.json")["revisions"]
    assert CONFIG not in upload["catalog"] and MANIFEST not in upload["catalog"]
    assert len(set(upload["catalog"]) - set(upload["main"])) >= 4
    assert {INDEX, SENSITIVITY, "README.md"} <= set(upload["main"])
    assert (root / "main" / SENSITIVITY).read_bytes() == sensitivity_raw
    assert _json(root / "main" / CONFIG)["language_model_only"] is True
    adjacent = next(name for name in opened.index["tiers"] if name.startswith("blackwell-18.5gb") and name.endswith("gb"))
    delta = opened.tier_diff(adjacent, "main")
    assert set(delta["reused"]) >= {"base-fixed.safetensors", "ngram-00001.safetensors"}
    assert delta["added"] == ["block-model.layers.0.attn-tessera_e4m3_k1_r1024.safetensors"]
    assert delta["removed"] == ["block-model.layers.0.attn-tessera_e2m1_k2_r896.safetensors"]
    assert delta["byte_delta"] == 1
    assert (catalog / "ngram-00001.safetensors").read_bytes() == (tmp_path / "ngram-00001.safetensors").read_bytes()
    second_spec = spec | {"exports": list(reversed(spec["exports"])), "flagship": adjacent}
    other_input = write(tmp_path, "other-package.json", codec.encoded(second_spec))
    other = tmp_path / "other-hf"
    campaign_main(["package", str(tmp_path / other_input["path"]), str(other)])
    for name, record in opened.shards.items():
        assert file_sha256hex(other / "catalog" / name) == record["sha256"] == file_sha256hex(catalog / name)

    for vision, mtp in product((False, True), repeat=2):
        selected = opened.select(gb_bytes("19.4"), "blackwell", vision=vision, mtp=mtp)
        dest = tmp_path / f"selected-{vision}-{mtp}"
        fetched = []
        def fetch(name):
            fetched.append(name)
            return catalog / name

        opened.materialize(selected, fetch, dest)
        assert set(fetched) == {SERVING, "tokenizer.json", *selected.shards}
        assert all((dest / name).is_symlink() for name in selected.shards)
        config = _json(dest / CONFIG)
        assert config["language_model_only"] is (not vision)
        assert config["text_config"]["mtp"]["num_hidden_layers"] == int(mtp)
        mapping = _json(dest / WEIGHT_INDEX)["weight_map"]
        assert (VISION in mapping) is vision and (MTP in mapping) is mtp
        assert set(mapping.values()) == set(selected.shards)
        with safe_open(dest / mapping[FIXED], framework="np") as handle:
            np.testing.assert_array_equal(handle.get_tensor(FIXED), [0, 1, 2, 3])

    for edition, menu in (("blackwell", FORMATS), ("universal", FORMATS[1:])):
        for size in range(gb_bytes("18.0"), gb_bytes("21.0"), gb_bytes("0.1")):
            feasible = []
            for formats in product(menu, repeat=len(MODULES)):
                _, resident, loss = map(sum, zip(*(_prices(m, f) for m, f in zip(MODULES, formats, strict=True)), strict=True))
                resident += gb_bytes("17")
                if resident <= size:
                    feasible.append((loss, resident, tuple(reversed(formats))))
            if feasible:
                item = opened.select(size, edition)
                assert (item.loss_ticks, item.resident_bytes, item.formats) == min(feasible)
            else:
                with pytest.raises(ValueError, match="requires at least"):
                    opened.select(size, edition)
    main([str(root), "select", "--edition", "universal", "--budget", "21", "--kv-reserve", "1", "--no-vision"])
    assert _json_stdout(capsys)["budget_bytes"] == gb_bytes("20")
    with pytest.raises(ValueError, match="SHA-256"):
        CheckpointCatalog(index_raw, sensitivity_raw + b" ")
    (catalog / choice.shards[0]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="identity"):
        opened.materialize(choice, catalog.joinpath, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def _json_stdout(capsys):
    return campaign_json(capsys.readouterr().out)


def qwen_shaped_metadata():
    """Return an in-memory 232-block catalog for CPU timing."""
    blocks, shards = {}, {}
    for i in range(232):
        menu = {}
        for j, fmt in enumerate(FORMATS):
            name = f"block-{i:03d}-{j}.safetensors"
            menu[fmt] = [name, 71_000_000 + j * 5_000_000, 74_000_000 + j * 5_000_000, (2 - j) * (i + 1)]
            shards[name] = dict(sha256=codec.sha256(name), bytes=71_000_128 + j * 5_000_000)
        blocks[f"block-{i:03d}"] = menu
    rows = {}
    for edition, lo in (("blackwell", 0), ("universal", 1)):
        points = []
        for n in range(0, 233, 4):
            picks = [lo] * (232 - n) + [2] * n
            ticks = sum((2 - j) * (i + 1) for i, j in enumerate(picks))
            indices = bytes(sorted(FORMATS).index(FORMATS[j]) for j in picks)
            points.append([sum(74_000_000 + j * 5_000_000 for j in picks), ticks, indices.hex()])
        rows[edition] = points
    data = codec.encoded(dict(schema=f"{SCHEMA}.sensitivity.v1", blocks=blocks, shards=shards, assets={},
                              components={key: dict(shards=[], resident_bytes=0) for key in ("base", "ple", "vision", "mtp")},
                              total_unique_params=35_000_000_000, quantizable_params=34_000_000_000,
                              loss_scale=1_000_000, frontiers=rows))
    return codec.encoded(dict(schema=f"{SCHEMA}.index.v1", sensitivity_sha256=bytes_sha256hex(data))), data


def test_grid_clips_card_aliases_and_keeps_saturation():
    catalog = CheckpointCatalog(*qwen_shaped_metadata())
    grid = tier_grid(catalog, "blackwell", epsilon=1)
    exact = [choice for choice, card in grid.values() if card is None]
    assert [row.loss_ticks for row in exact] == [54_056, 0]
    assert grid["24gb-max"][1] == gb_bytes("24")
    assert "12gb-balanced" not in grid
