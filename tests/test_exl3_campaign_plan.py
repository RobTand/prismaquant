"""CPU only. One worker uses at most 1 GiB. Uses synthetic checkpoints only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import exl3_lane, exl3_spec, pact_campaign_plan as planner, source_read_plan
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import runtime_reply, write
from prismaquant.pact_campaign_prices import assemble_exl3_prices
from prismaquant.pact_v2_binder import WorkloadCaps, bind_exl3_problem, exl3_cohorts, validate_exl3_assignment
from prismaquant.pact_v2_schedule_builder import ModelTopology

DENSE = "model.layers.0.self_attn.o_proj"
STACK = "model.layers.0.mlp.experts"
GATE, DOWN = STACK + ".0.gate_proj", STACK + ".0.down_proj"
K2, HALF, K3, HEAD = "EXL3_K2", "EXL3_K2P5", "EXL3_K3", "EXL3_K6"
EXT45, EXT55, EXT65 = (f"EXL3_EXT_KA{k}_MAAAA" for k in (4, 5, 6))
MENU = [K2, HALF, K3, "EXL3_K3P5", "EXL3_K4", EXT45, "EXL3_K5", EXT55, HEAD, EXT65]
EXT = dict(compat_profile="extended", must_understand=["extended_half_rates"])


def checkpoint(root, *, packed=None, shards=None):
    moe = packed is not None
    config = dict(model_type="qwen3_moe" if moe else "qwen3",
                  architectures=["Qwen3MoeForCausalLM" if moe else "Qwen3ForCausalLM"],
                  num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)
    shapes = {DENSE + ".weight": (64, 256), "model.embed_tokens.weight": (64, 256), "lm_head.weight": (64, 256)}
    menus = dict(dense=[K2, HALF], lm_head=[HEAD])
    spec = dict(model=".", lane="exl3", tensor_parallel=1, candidate_formats=menus)
    if moe:
        config.update(num_experts=2, moe_intermediate_size=128)
        menus["routed_moe"] = [K2, K3]
        shapes["model.layers.0.mlp.gate.weight"] = (2, 256)
        if packed:
            spec["packed_source_layout"] = "out_first_chunked"
            shapes[STACK + ".gate_up_proj"] = (2, 256, 256)
            shapes[STACK + ".down_proj"] = (2, 256, 128)
        else:
            for e in (0, 1):
                for role in ("gate", "up", "down"):
                    shapes[f"{STACK}.{e}.{role}_proj.weight"] = (256, 128) if role == "down" else (128, 256)
    (root / "config.json").write_text(json.dumps(config))
    shards = shards or dict.fromkeys(shapes, "model.safetensors")
    for shard in set(shards.values()):
        save_file({k: torch.zeros(shape, dtype=torch.bfloat16) for k, shape in shapes.items() if shards[k] == shard},
                  root / shard)
    return spec


@pytest.mark.parametrize("packed", [True, False])
def test_strict_plan_pricing_and_serialization(tmp_path, monkeypatch, packed):
    spec = checkpoint(tmp_path, packed=packed)
    monkeypatch.setitem(sys.modules, "tessera", None)
    planner.build_campaign_plan(spec, tmp_path, tmp_path / "output")
    data = (tmp_path / "output/plan_inputs.json").read_bytes()
    plan = json.loads(data)
    raw = (tmp_path / "output/topology.json").read_bytes()
    # The strict fixture at bcff62ef19c0. Only the absolute model path varies.
    digest = ("88306a86f92df0432bc0a6442befc5563dc83ce1e16674ee8674127d633745fd" if packed else
              "9425753e9346931a889a1c154acb70b63b50fe2a2fc46b0f76c319c9621dd3f7")
    assert bytes_sha256hex(data.replace(codec.encoded(str(tmp_path.resolve())), b'"MODEL"')) == digest
    assert bytes_sha256hex(raw) == "b6216bae9a25e11f295361200b45d77343562fc83d39fef3e65e904ae72f9ad5"
    assert plan["topology_sha256"] == bytes_sha256hex(raw)
    assert plan["config_sha256"] == bytes_sha256hex((tmp_path / "config.json").read_bytes())
    assert plan["index_sha256"] is None
    topo = ModelTopology.from_json(json.loads(raw))
    assert len(topo.trace_edges()) == 2
    assert plan["lane"] == "exl3" and plan["compat_profile"] == exl3_spec.COMPAT_STRICT
    assert plan["must_understand"] == [] and plan["gated"] is True
    assert not {"runtime_modules", "engine_options"} & plan.keys()
    assert plan["format_entries"][HALF] == dict(grid="mul1", q256=640)
    assert plan["source_keys"] == {DENSE: DENSE + ".weight", "lm_head": "lm_head.weight"}
    assert plan["rank_shapes"][GATE] == [128, 256] and plan["rank_shapes"][DOWN] == [256, 128]
    assert plan["stacks"][STACK]["experts"] == 2
    assert plan["quantizable_params"] == 229376 and plan["total_unique_params"] == 246272
    assert plan["fixed_source_bytes"] == {"model.embed_tokens.weight": 32768, "model.layers.0.mlp.gate.weight": 1024}
    assert topo.fixed_wire == 33792 and list(topo.fixed_resident) == [33792]
    assert topo.blocks[-1].members == ["lm_head"] and topo.blocks[-1].candidate_formats == ((HEAD, HEAD),)
    routed, = (b for b in topo.blocks if b.module == STACK)
    assert routed.members == [f"{STACK}.{e}.{p}_proj" for e in range(2) for p in ("gate", "up", "down")]
    if packed:
        assert plan["expert_units"][GATE]["source_slice"] == dict(expert=0, selector="first_half", transpose=False)
        assert plan["expert_units"][STACK + ".1.up_proj"]["source_slice"]["selector"] == "second_half"
    else:
        assert plan["expert_units"][GATE]["tensor"] == GATE + ".weight"
        assert "source_slice" not in plan["expert_units"][GATE]
    groups, roles = exl3_cohorts(plan["units"], plan["gated"])
    assert sorted(map(len, groups)) == [1, 1, 2, 4]
    assignment = {n: K3 if n.endswith("down_proj") else K2 for n in plan["expert_units"]}
    assert validate_exl3_assignment(assignment, plan["units"], roles, True, 1) == (61976, (61952,))
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        validate_exl3_assignment(assignment | {GATE: K3}, plan["units"], roles, True, 1)
    with pytest.raises(ValueError, match="split_gate_up_k"):
        validate_exl3_assignment(assignment | {n: K3 for n in assignment if n.endswith("gate_proj")},
                                 plan["units"], roles, True, 1)
    assert not exl3_lane.format_admitted_in_contexts(K2, [object()])
    assert not planner.load_lane_spec("exl3").wired_architectures


def test_sharded_index_plan_and_refusals(tmp_path):
    first, second = "part-1.safetensors", "part-2.safetensors"
    shards = {DENSE + ".weight": first, "model.embed_tokens.weight": first, "lm_head.weight": second}
    spec = checkpoint(tmp_path, shards=shards)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map=shards)))
    plan, topo = planner.campaign_plan_documents(spec, tmp_path)
    assert plan["index_sha256"] == bytes_sha256hex(index.read_bytes())
    assert plan["source_keys"] == {DENSE: DENSE + ".weight", "lm_head": "lm_head.weight"}
    assert plan["quantizable_params"] == 32768 and topo["fixed_wire"] == 32768
    for change, pattern in (
        ({DENSE + ".weight": "../escape.safetensors"}, "invalid EXL3 source shard"),
        ({DENSE + ".weight": second}, "duplicate or misplaced tensor in part-1"),
        ({"missing.weight": first}, "incomplete EXL3 source index"),
    ):
        index.write_text(json.dumps(dict(weight_map=shards | change)))
        with pytest.raises(ValueError, match=pattern):
            planner.campaign_plan_documents(spec, tmp_path)
    index.write_text(json.dumps(dict(weight_map=shards)))
    save_file({k: torch.zeros(64, 256, dtype=torch.bfloat16) for k in ("lm_head.weight", DENSE + ".weight")},
              tmp_path / second)
    with pytest.raises(ValueError, match="duplicate or misplaced tensor in part-2"):
        planner.campaign_plan_documents(spec, tmp_path)


def test_fixed_and_head(tmp_path):
    spec = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="duplicate EXL3 head menu"):
        planner.campaign_plan_documents(spec | dict(output_head_formats=[HEAD]), tmp_path)
    plan, _ = planner.campaign_plan_documents(spec | dict(candidate_formats=dict(dense=[K2])), tmp_path)
    assert plan["output_head_tensor"] is None and plan["quantizable_params"] == 16384
    assert plan["fixed_source_bytes"]["lm_head.weight"] == 32768
    spec.update(candidate_formats=dict(dense=[HALF, K2]), q_half_bits=False, output_head_formats=[HEAD],
                fixed_bf16=["model.embed_tokens.weight"])
    plan, topo = planner.campaign_plan_documents(spec, tmp_path)
    assert plan["passthrough"] == {"model.embed_tokens.weight": "PASSTHROUGH"}
    assert [b["candidate_formats"] for b in topo["blocks"]] == [((K2, K2),), ((HEAD, HEAD),)]
    assert not plan["units"][DENSE]["allow_half_bits"]
    with pytest.raises(ValueError, match="invalid fixed_bf16$"):
        planner.campaign_plan_documents(spec | dict(fixed_bf16="model.*"), tmp_path)
    for patterns in (["lm_head.weight"], ["none"], ["model.*", "*tokens*"]):
        with pytest.raises(ValueError, match="invalid fixed_bf16 group"):
            planner.campaign_plan_documents(spec | dict(fixed_bf16=patterns), tmp_path)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(json.loads(cfg.read_bytes()) | dict(tie_word_embeddings=True)))
    with pytest.raises(ValueError, match="expected an untied head"):
        planner.campaign_plan_documents(spec, tmp_path)


def test_dsv4_integer_attention(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(model_type="deepseek_v4", num_hidden_layers=1,
                                   architectures=["DeepseekV4ForCausalLM"], hidden_size=128)))
    tensors = {"layers.0.attn.q_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16)}
    save_file(tensors, tmp_path / "model.safetensors")
    spec = dict(model=".", lane="exl3", tensor_parallel=1, candidate_formats=dict(dense=[K2, HALF]))
    with pytest.raises(ValueError, match="no declared PACT scope"):
        planner.campaign_plan_documents(spec, tmp_path)
    cfg.write_text(json.dumps(dict(model_type="deepseek_v41", num_hidden_layers=1, num_nextn_predict_layers=1,
                                   architectures=["DeepseekV41ForCausalLM"], hidden_size=128)))
    plan, topology = planner.campaign_plan_documents(spec, tmp_path)
    assert topology["blocks"][0]["candidate_formats"] == ((K2, K2),)
    assert not plan["units"]["layers.0.attn.q_proj"]["allow_half_bits"]
    _, mixed = planner.campaign_plan_documents(dict(spec, **EXT, candidate_formats=dict(dense=MENU)), tmp_path)
    assert mixed["blocks"][0]["candidate_formats"] == tuple((f, f) for f in MENU[::2])
    tensors["layers.0.attn.q_proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"invalid EXL3 linear layers\.0\.attn\.q_proj\.weight"):
        planner.campaign_plan_documents(spec, tmp_path)


@pytest.mark.parametrize("options,pattern", [
    (dict(compat_profile="extended-1.0"), "unsupported EXL3 compat_profile"),
    (dict(compat_profile="invalid"), "unsupported EXL3 compat_profile"),
    *((dict(must_understand=value), "strict EXL3 requires empty must_understand")
      for value in (["unknown"], ["split_gate_up_k"], ["per_expert_mixed_k"], ["extended_half_rates"], None)),
    *((dict(tensor_parallel=tp), "EXL3 requires tensor_parallel=1") for tp in (True, 0, 2)),
    *(({key: value}, rf"unsupported EXL3 options: \['{key}'\]") for key, value in dict(
        serving_profile="vllm", window_source="gaussian", scale_group_k=64, ldlq_sigma=0.01,
        fixed_wire_manifest={}, embedding_format="mcw1", mtp_formats={}, mixed_specs=True, platform_tier="blackwell",
    ).items()),
    (dict(q_half_bits="false"), "invalid q_half_bits"),
    (dict(candidate_formats=dict(dense=[K2], embedding=["mcw1"])), "unsupported EXL3 menu"),
    (dict(candidate_formats=dict(dense=[K2, K2])), "empty, invalid or duplicate EXL3 candidates"),
    (dict(candidate_formats=dict(dense=["BF16"])), "invalid EXL3 format 'BF16'"),
    (dict(candidate_formats={"dense": [K2], GATE: [K3]}), "unsupported EXL3 menu"),
    *((dict(candidate_formats=dict(dense=[f"EXL3_K{k}P5"])), rf"invalid EXL3 rate {k}\.5") for k in (4, 5, 6)),
])
def test_refused_options(tmp_path, options, pattern):
    spec = checkpoint(tmp_path)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec | options, tmp_path)


def test_exl3_unavailable_extensions(tmp_path):
    spec = checkpoint(tmp_path, packed=True)
    with pytest.raises(KeyError, match="unknown lane"):
        planner.campaign_plan_documents(spec | dict(lane="unknown_lane"), tmp_path)
    with pytest.raises(ValueError, match="unsupported packed layout"):
        planner.campaign_plan_documents(spec | dict(packed_source_layout="unknown"), tmp_path)
    with pytest.raises(ValueError, match="unbound packed source"):
        planner.campaign_plan_documents({k: v for k, v in spec.items() if k != "packed_source_layout"}, tmp_path)
    with pytest.raises(ValueError, match="no eligible EXL3 candidates at lm_head"):
        planner.campaign_plan_documents(spec | dict(q_half_bits=False, output_head_formats=[HALF],
                                                   candidate_formats=dict(dense=[K2], routed_moe=[K2])), tmp_path)
    save_file({STACK + ".gate_up_proj": torch.zeros(2, 256, 256, dtype=torch.bfloat16),
               "lm_head.weight": torch.zeros(64, 256, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="incomplete EXL3 stack"):
        planner.campaign_plan_documents(spec, tmp_path)


def test_incomplete_spec_still_names_exl3_stage0():
    with pytest.raises(ValueError, match="incomplete EXL3 Stage 0 spec"):
        planner.campaign_plan_documents({"lane": "exl3"}, None)


@pytest.mark.parametrize("fmt", [EXT45, EXT55, EXT65, "EXL3_EXT_KA2_M000F", "EXL3_EXT_KA7_MAAAA", "EXL3_EXT_KA3_M0000"])
def test_extensions_checked_before_source_io(tmp_path, monkeypatch, fmt):
    spec = dict(checkpoint(tmp_path), candidate_formats=dict(dense=[K2, fmt]))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text("{}")
    original = Path.open

    def no_index(path, *args, **kwargs):
        assert path != index, "read the index before checking capabilities"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_index)
    monkeypatch.setattr(source_read_plan, "read_tensor_header", lambda *_: pytest.fail("opened source shard"))
    with pytest.raises(ValueError, match=f"strict EXL3 forbids extended format {fmt}"):
        planner.campaign_plan_documents(spec, tmp_path)
    spec["compat_profile"] = "extended"
    with pytest.raises(ValueError, match="must_understand"):
        planner.campaign_plan_documents(spec, tmp_path)
    invalid = [None, (), ["unknown"], [1], ["native_fp8_fp4"], ["extended_half_rates"] * 2]
    if fmt != "EXL3_EXT_KA3_M0000":
        invalid += [[], ["period16_mask" if fmt in (EXT45, EXT55, EXT65) else "extended_half_rates"]]
    for tokens in invalid:
        with pytest.raises(ValueError, match="must_understand"):
            planner.campaign_plan_documents(dict(spec, must_understand=tokens), tmp_path)


def test_extended_menu_prices_and_binding(tmp_path):
    spec = dict(checkpoint(tmp_path), **EXT, candidate_formats=dict(dense=MENU))
    plan, topology = planner.campaign_plan_documents(spec, tmp_path)
    assert plan.items() >= EXT.items()
    assert topology["blocks"][0]["candidate_formats"] == tuple((f, f) for f in MENU)
    assert plan["format_entries"] == {f: planner.format_entry(f) for f in MENU}
    assert plan["format_entries"][EXT45] == dict(
        grid="mul1", q256=1152, quant_format="exl3_ext", ka=4, period16_mask=0xAAAA, tile_words=72,
        scale_dtype="fp16", rotation=dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16"))
    costs = {DENSE: {f: dict(b2=i) for i, f in enumerate(MENU)}}
    pin = write(tmp_path, "costs.json", codec.encoded(dict(per_unit=costs)))
    assemble_exl3_prices(dict(plan, sensitivity=[pin]), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    # A 256 by 128 padded matrix has 768 scale bytes and a four-byte disk marker.
    expected = dict(zip(MENU, [8960, 11008, 13056, 15104, 17152, 19200, 21248, 23296, 25344, 27392], strict=True))
    rows, = schedule["blocks"]
    assert {r["assignment"][DENSE]: (r["wire_bytes"], r["resident_bytes"]) for r in rows} == {
        f: (n + 4, [n]) for f, n in expected.items()}
    options, = bind_exl3_problem(schedule, WorkloadCaps(None, None, None, None)).plan.blocks
    assert {dict(o.assignment)[DENSE]: (o.wire, o.resident) for o in options} == {
        f: (n + 4, (n,)) for f, n in expected.items()}

    custom, last, whole = "EXL3_EXT_KA2_M000F", "EXL3_EXT_KA7_MAAAA", "EXL3_EXT_KA3_M0000"
    spec.update(candidate_formats=dict(dense=[*MENU, custom, last, whole]), must_understand=["period16_mask", "extended_half_rates"])
    plan, topology = planner.campaign_plan_documents(dict(spec, q_half_bits=False), tmp_path)
    assert [plan["format_entries"][f]["q256"] for f in (custom, last, whole)] == [576, 1920, 768]
    assert topology["blocks"][0]["candidate_formats"] == tuple((f, f) for f in [*MENU[::2], whole])


def test_tessera_lane_does_not_enter_exl3_plan(tmp_path, monkeypatch):
    spec = checkpoint(tmp_path)
    spec.update(lane="tessera", candidate_formats=dict(dense=["TESSERA_E4M3_K1_R1024"]),
                tensor_parallel=2, serving_profile="research")
    monkeypatch.setattr(planner, "_exl3_plan", lambda *a, **k: pytest.fail("Tessera entered EXL3 planning"))
    with pytest.raises(ValueError, match="serving profile and campaign world sizes differ"):
        planner.campaign_plan_documents(spec, tmp_path)
    planner.require_tessera_plan({}, "legacy")
    planner.require_tessera_plan({"lane": "tessera"}, "current")


def test_tessera_only_stages_refuse_exl3_plan(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tessera", None)
    monkeypatch.setitem(sys.modules, "tessera.export_serving", None)
    from prismaquant import pact_campaign_package, pact_campaign_report, pact_campaign_wire, plan_view
    from tools import pact_runtime_measure

    plan, topo = planner.campaign_plan_documents(checkpoint(tmp_path, packed=True), tmp_path)
    assert plan["stacks"]
    for topology in (topo, None):
        with pytest.raises(ValueError, match=r"block_owners requires a tessera plan, got lane='exl3'"):
            planner.block_owners(plan, topology)
        with pytest.raises(ValueError, match=r"deployed requires a tessera plan, got lane='exl3'"):
            planner.deployed(plan, topology, {})
    with pytest.raises(ValueError, match=r"plan_view requires a tessera plan, got lane='exl3'"):
        plan_view._frames(plan, None, None, topo, {}, {})
    inputs = dict(plan_inputs=write(tmp_path, "plan_inputs.json", codec.encoded(plan)))
    priced = dict(input_directory=str(tmp_path), inputs=inputs)
    with pytest.raises(ValueError, match=r"catalog packaging requires a tessera plan, got lane='exl3'"):
        pact_campaign_report._catalog_source({}, tmp_path, priced)
    with pytest.raises(ValueError, match=r"package_campaign requires a tessera plan, got lane='exl3'"):
        pact_campaign_package._arm_variants({}, tmp_path, tmp_path, {}, priced, plan, topo, expected={}, pruned={},
            fixed={}, extra_fixed=[], fixed_floor=0, residency={}, fixed_source={}, config={}, scratch=tmp_path,
            catalog={}, stored_blobs={})
    with pytest.raises(ValueError, match=r"wire_shard requires a tessera plan, got lane='exl3'"):
        pact_campaign_wire._encode_module(plan, {}, tmp_path, tmp_path, "cpu", DENSE, [DENSE], [K2], None, None)
    request = dict(action="open", args={})
    with pytest.raises(ValueError, match=r"runtime measurement requires a tessera plan, got lane='exl3'"):
        pact_runtime_measure._worker_replies(None, plan, request, group=SimpleNamespace(world_size=1))
    reply = runtime_reply(dict(request, rank=0), lambda: 0)
    llm = SimpleNamespace(apply_model=lambda worker: [reply])
    assert pact_runtime_measure._worker_replies(llm, plan, request) == [0]
    with pytest.raises(ValueError, match="reply belongs to a different runtime request"):
        pact_runtime_measure._worker_replies(llm, plan, dict(action="close", args={}))

    from prismaquant import pact_checkpoint_catalog as catalog

    for name in (catalog.INDEX, catalog.SENSITIVITY, catalog.SERVING):
        write(tmp_path, name, b"{}")
    prices = write(tmp_path, "prices.json", codec.encoded(priced))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(dict(assets={}, variants=dict(blackwell=dict(prices=prices)))))
    stub = SimpleNamespace(table=dict(assets={}), _serving_recipe=lambda raw: {})
    monkeypatch.setattr(catalog, "CheckpointCatalog", lambda *args: stub)
    monkeypatch.setattr(pact_campaign_report, "authenticate_catalog_recipe", lambda *args: {})
    with pytest.raises(ValueError, match=r"checkpoint catalog verification requires a tessera plan, got lane='exl3'"):
        catalog._verify_catalog_revisions(dict(catalog=tmp_path), {}, {}, spec, {}, None, {})
