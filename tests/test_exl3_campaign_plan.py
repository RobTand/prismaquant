"""CPU only. One worker uses at most 1 GiB. Uses synthetic checkpoints only."""
import json
from math import prod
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
from prismaquant.pact_v2_binder import (
    CoverageError, WorkloadCaps, bind_exl3_problem, pqx_cohorts, solve_exl3_schedule, validate_pqx_assignment,
)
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
    groups, roles = pqx_cohorts(plan["units"], plan["gated"])
    assert sorted(map(len, groups)) == [1, 1, 2, 4]
    assignment = {n: K3 if n.endswith("down_proj") else K2 for n in plan["expert_units"]}
    assert validate_pqx_assignment(assignment, plan["units"], roles, True, 1) == (61976, (61952,))
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        validate_pqx_assignment(assignment | {GATE: K3}, plan["units"], roles, True, 1)
    with pytest.raises(ValueError, match="split_gate_up_k"):
        validate_pqx_assignment(assignment | {n: K3 for n in assignment if n.endswith("gate_proj")},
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
    (dict(candidate_formats=dict(dense=["MXFP4"])), "invalid EXL3 format 'MXFP4'"),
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


ROUTED, SHARED = "layers.0.ffn.experts", "layers.0.ffn.shared_experts"
ATTN = dict(wq_a=(64, 128), wq_b=(128, 64), wkv=(40, 128), wo_a=(64, 128), wo_b=(128, 64))
WIDTH = dict(BF16=2, F32=4, F8_E4M3=1, F8_E8M0=1, I8=1, U8=1)


def fp8(name, rows, cols, dtype="F8_E4M3"):
    return {f"{name}.weight": (dtype, (rows, cols)), f"{name}.scale": ("F8_E8M0", (-(-rows // 32), -(-cols // 32)))}


def dsv41(root, *, edit=lambda rows: None, config_edit=lambda config: None, **text):
    """A header-only DeepSeek-V4.1 layout: MXFP4 routed pairs, 32x32 FP8 pairs, a 1x32 FP8 table and side modules."""
    text = dict(model_type="deepseek_v41_text", num_hidden_layers=1, num_nextn_predict_layers=1, hidden_size=128,
                moe_intermediate_size=64, n_routed_experts=2, vocab_size=64, tie_word_embeddings=False) | text
    config = dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], text_config=text,
                  quantization_config=dict(weight_block_size=[32, 32], scale_fmt="ue8m0", expert_dtype="fp4"))
    rows = {"embed.weight": ("BF16", (64, 128)), "head.weight": ("BF16", (64, 128)), "norm.weight": ("BF16", (128,)),
            "image_start": ("BF16", (128,)), "image_newline": ("BF16", (128,)), "aligner.w1.weight": ("BF16", (16, 16)),
            "aligner.w1.bias": ("BF16", (16,)), "vision.blocks.0.attn.wqkv.weight": ("BF16", (48, 16))}
    for layer in (*(f"layers.{n}" for n in range(text["num_hidden_layers"])), "mtp.0"):
        for leaf, shape in ATTN.items():
            rows |= fp8(f"{layer}.attn.{leaf}", *shape)
        for leaf, shape in dict(w1=(64, 128), w2=(128, 64), w3=(64, 128)).items():
            rows |= fp8(f"{layer}.ffn.shared_experts.{leaf}", *shape)
            for e, dtype in enumerate(("I8", "U8")):
                rows |= {f"{layer}.ffn.experts.{e}.{leaf}.weight": (dtype, (shape[0], shape[1] // 2)),
                         f"{layer}.ffn.experts.{e}.{leaf}.scale": ("F8_E8M0", (shape[0], shape[1] // 32))}
        rows |= {f"{layer}.{k}": (dtype, shape) for k, dtype, shape in (
            ("attn_norm.weight", "BF16", (128,)), ("attn.q_norm.weight", "BF16", (64,)), ("attn.attn_sink", "F32", (8,)),
            ("ffn.gate.weight", "BF16", (2, 128)), ("ffn.gate.bias", "F32", (2,)), ("ffn.gate.bias_vl", "F32", (2,)),
            ("hc_attn_fn", "F32", (4, 16)), ("hc_attn_scale", "F32", (3,)))}
    rows |= fp8("layers.0.engram.embed", 10, 64) | {"layers.0.engram.embed.scale": ("F8_E8M0", (10, 2))}
    rows |= fp8("layers.0.engram.wkv", 64, 128) | fp8("layers.0.attn.indexer.wq_b", 64, 64)
    rows |= {"layers.0.engram.k_weight": ("BF16", (8,)), "layers.0.attn.indexer.weights_proj.weight": ("BF16", (8, 128)),
             "layers.0.attn.compressor.wkv.weight": ("BF16", (32, 128))}
    edit(rows)
    config_edit(config)
    header, end = {}, 0
    for name, (dtype, shape) in rows.items():
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[end, end := end + WIDTH[dtype] * prod(shape)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    (root / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(end))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict.fromkeys(rows, "model.safetensors"))))
    (root / "config.json").write_text(json.dumps(config))
    return dict(model=".", lane="exl3", tensor_parallel=1, excluded_components=["vision", "mtp"],
                candidate_formats=dict(dense=[K2, HALF, K3], routed_moe=[K2, K3], lm_head=[HEAD])), header


def test_dsv41_text_plan_binds_paired_sources(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tessera", None)
    spec, header = dsv41(tmp_path)
    plan, topo = planner.campaign_plan_documents(spec, tmp_path)
    attention = [f"layers.0.attn.{leaf}" for leaf in ATTN]
    members = [f"{ROUTED}.{e}.{leaf}" for e in (0, 1) for leaf in ("w1", "w3", "w2")]
    assert sorted(plan["units"]) == sorted([*attention, *(f"{SHARED}.{w}" for w in ("w1", "w2", "w3")), *members, "head"])
    assert plan["output_head_tensor"] == "head.weight" and plan["source_keys"]["head"] == "head.weight"
    assert plan["rank_shapes"][f"{ROUTED}.1.w1"] == [64, 128] and plan["rank_shapes"][f"{ROUTED}.1.w2"] == [128, 64]
    assert plan["rank_shapes"]["layers.0.attn.wkv"] == [40, 128] and plan["quantizable_params"] == 119808
    assert plan["expert_units"][f"{ROUTED}.0.w2"] == dict(tensor=f"{ROUTED}.0.w2.weight", rows=128, cols=64, expert=0,
                                                          projection="w2", group="w2", source_layout="unpacked")
    assert plan["source_scales"] == {u: (plan["source_keys"].get(u) or plan["expert_units"][u]["tensor"]).removesuffix(
        "weight") + "scale" for u in plan["units"] if u != "head"}
    blocks = {b["module"]: b for b in topo["blocks"]}
    assert blocks[ROUTED]["members"] == tuple(members)
    assert all(blocks[m]["candidate_formats"] == ((K2, K2), (K3, K3)) for m in attention)
    assert blocks[f"{SHARED}.w1"]["candidate_formats"] == ((K2, K2), (HALF, HALF), (K3, K3))
    assert plan["units"][f"{ROUTED}.0.w1"]["allow_half_bits"] and not plan["units"]["layers.0.attn.wq_a"]["allow_half_bits"]
    weights = {*plan["source_keys"].values(), *(u["tensor"] for u in plan["expert_units"].values())}
    parts = [weights, set(plan["source_scales"].values()), set(plan["fixed_source_bytes"]), set(plan["excluded_source_bytes"])]
    assert sum(map(len, parts)) == len(header) and set().union(*parts) == header.keys()
    assert set(plan["excluded_source_bytes"]) == {k for k in header if k.startswith(("mtp.", "vision.", "aligner.", "image_"))}
    assert {"layers.0.engram.embed.scale", "layers.0.engram.wkv.scale", "layers.0.ffn.gate.weight"} <= plan["fixed_source_bytes"].keys()
    assert topo["fixed_wire"] == sum(plan["fixed_source_bytes"].values()) == sum(
        b - a for k, row in header.items() if k in plan["fixed_source_bytes"] for a, b in (row["data_offsets"],))
    assert plan["total_unique_params"] == 146711 and plan["unquantizable_unique_params"] == 26903
    groups, roles = pqx_cohorts(plan["units"], plan["gated"])
    assert sorted(map(len, groups)) == [1] * 9 + [2, 4]
    assignment = {n: K3 if n.endswith("w2") else K2 for n in plan["expert_units"]}
    validate_pqx_assignment(assignment, plan["units"], roles, True, 1)
    with pytest.raises(ValueError, match="split_gate_up_k"):
        validate_pqx_assignment(assignment | {f"{ROUTED}.{e}.w1": K3 for e in (0, 1)}, plan["units"], roles, True, 1)
    spec["candidate_formats"]["dense"] = MENU
    plan, topo = planner.campaign_plan_documents(dict(spec, **EXT), tmp_path)
    blocks = {b["module"]: b for b in topo["blocks"]}
    assert all(blocks[m]["candidate_formats"] == tuple((f, f) for f in MENU[::2]) for m in attention)
    assert blocks[f"{SHARED}.w2"]["candidate_formats"] == tuple((f, f) for f in MENU)
    spec.pop("excluded_components")
    plan, _ = planner.campaign_plan_documents(dict(spec, **EXT), tmp_path)
    assert "excluded_source_bytes" not in plan and "mtp.0.attn.wq_a.scale" in plan["fixed_source_bytes"]
    assert plan["total_unique_params"] == 260150 and plan["unquantizable_unique_params"] == 140342


@pytest.mark.parametrize("text,root,pattern", [
    (dict(tie_word_embeddings=None), {}, "expected an untied head"),
    (dict(tie_word_embeddings=True), {}, "expected an untied head"),
    ({}, dict(tie_word_embeddings=True), "expected an untied head"),
    (dict(tie_word_embeddings="false"), {}, "tie_word_embeddings must be a boolean"),
    (dict(num_experts=3), {}, "conflicting EXL3 expert counts"),
    ({}, dict(num_experts=3), "conflicting EXL3 expert counts"),
    *((dict(n_routed_experts=n), {}, "conflicting EXL3 expert counts") for n in (True, 0, "2")),
])
def test_dsv41_config_refusals(tmp_path, text, root, pattern):
    def config_edit(config):
        config.update(root)
        config["text_config"] = {k: v for k, v in (config["text_config"] | text).items() if v is not None}

    spec, _ = dsv41(tmp_path, config_edit=config_edit)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec, tmp_path)


def test_dsv41_accepts_agreeing_declarations(tmp_path):
    spec, _ = dsv41(tmp_path, num_experts=2, config_edit=lambda c: c.update(tie_word_embeddings=False, num_experts=2))
    plan, _ = planner.campaign_plan_documents(spec, tmp_path)
    assert plan["stacks"][ROUTED]["experts"] == 2


@pytest.mark.parametrize("edit,pattern", [
    (lambda r: r.pop("layers.0.attn.wq_a.scale"), r"missing checkpoint tensor layers\.0\.attn\.wq_a\.weight_scale_inv"),
    (lambda r: r.update({"layers.0.attn.ghost.scale": ("F8_E8M0", (1, 1))}), r"orphan source scales \['layers\.0\.attn\.ghost"),
    (lambda r: r.update({"layers.0.attn.q_norm.scale": ("F8_E8M0", (2,))}), "orphan source scales"),
    (lambda r: r.update({"layers.0.attn.wq_a.scale": ("F8_E8M0", (4, 2))}), "transposed scale grid"),
    (lambda r: r.update({f"{ROUTED}.0.w1.scale": ("F8_E8M0", (64, 2))}), "declared MXFP4 requires packed I8/U8"),
    (lambda r: r.update({"layers.0.engram.embed.scale": ("F8_E8M0", (1, 2))}), "transposed scale grid"),
    (lambda r: r.update({"layers.0.attn.mystery.weight": ("BF16", (8, 128))}), r"unrecognized EXL3 matrix layers\.0\.attn\.mystery"),
    (lambda r: r.update({"layers.0.attn.mystery": ("BF16", (8, 128))}), r"unrecognized EXL3 matrix layers\.0\.attn\.mystery"),
    (lambda r: r.update({"layers.0.attn.wo_b.bias": ("BF16", (128,))}), r"invalid EXL3 linear layers\.0\.attn\.wo_b\.weight"),
    (lambda r: r.update({"layers.0.attn.wo_b.weight": ("F32", (128, 64))}), "orphan source scales"),
    (lambda r: r.update({"layers.0.attn.wo_b.weight": ("F32", (128, 64))}) or r.pop("layers.0.attn.wo_b.scale"),
     r"invalid EXL3 linear layers\.0\.attn\.wo_b\.weight"),
    (lambda r: r.update({f"{ROUTED}.0.gate_proj.weight": r.pop(f"{ROUTED}.0.w1.weight"),
                         f"{ROUTED}.0.gate_proj.scale": r.pop(f"{ROUTED}.0.w1.scale")}), "unsupported expert layout"),
])
def test_dsv41_source_refusals(tmp_path, edit, pattern):
    spec, _ = dsv41(tmp_path, edit=edit)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec, tmp_path)


def test_dsv41_reused_scale_and_text_scope(tmp_path, monkeypatch):
    spec, _ = dsv41(tmp_path)
    for value in (["audio"], ["vision", "vision"], "vision"):
        with pytest.raises(ValueError, match="invalid EXL3 excluded_components"):
            planner.campaign_plan_documents(dict(spec, excluded_components=value), tmp_path)
    with pytest.raises(ValueError, match=r"invalid fixed_bf16 group aligner\.w1\.weight"):
        planner.campaign_plan_documents(dict(spec, fixed_bf16=["aligner.w1.weight"]), tmp_path)
    # Verify unbuffered header reads stop at the exact 8 + header_len kernel offset on small headers.
    shard = tmp_path / "small.safetensors"
    raw = json.dumps({"t": dict(dtype="BF16", shape=[64, 128], data_offsets=[0, 16384])}).encode()
    raw += b" " * (-len(raw) % 8)
    shard.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(16384))
    offsets, real_open = [], open

    class RawProbe:
        def __init__(self, fh):
            self._fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            offsets.append(self._fh.tell())
            self._fh.close()

        def read(self, n):
            return self._fh.read(n)

    def checked_open(path, mode="r", *args, **kwargs):
        assert mode == "rb" and kwargs.get("buffering") == 0
        return RawProbe(real_open(path, mode, *args, **kwargs))

    with monkeypatch.context() as mp:
        mp.setattr(source_read_plan, "open", checked_open, raising=False)
        header, base, _size = source_read_plan.read_safetensors_header(str(shard))
    assert base == 8 + len(raw) and "t" in header and offsets == [8 + len(raw)]
    pair = source_read_plan.source_scale_key
    monkeypatch.setattr(source_read_plan, "source_scale_key",
                        lambda key, inventory: pair("layers.0.attn.wq_a.weight" if key == "layers.0.attn.wo_a.weight" else key, inventory))
    with pytest.raises(ValueError, match=r"reused source scales \['layers\.0\.attn\.wq_a\.scale'\]"):
        planner.campaign_plan_documents(spec, tmp_path)
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    spec = checkpoint(qwen)
    (qwen / "config.json").write_text(json.dumps(json.loads((qwen / "config.json").read_bytes()) | dict(text_config=[1])))
    with pytest.raises(ValueError, match="invalid EXL3 text_config"):
        planner.campaign_plan_documents(spec, qwen)


STAGES = dict(stages=[dict(layers=[0]), dict(layers=[1], lm_head=True, fixed=["norm.weight"])])
TABLES = [dict(tensor="embed.weight", kind="raw", tier="resident", rank=0),
          dict(tensor="layers.0.engram.embed.weight", kind="ngram", tier="remote_rdma", bits=4)]


def test_stage_partition_prices_each_rank(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tessera", None)
    spec, header = dsv41(tmp_path, num_hidden_layers=2)
    plan, topo = planner.campaign_plan_documents(dict(spec, partition=STAGES, table_placements=TABLES,
                                                      unified_memory=True), tmp_path)
    assert {u: plan["units"][u]["rank"] for u in plan["units"]} == {
        u: int(u.startswith("layers.1.") or u == "head") for u in plan["units"]}
    fixed = plan["fixed_source_bytes"]
    spans = {k: b - a for k, row in header.items() for a, b in (row["data_offsets"],)}
    tabled = {"embed.weight", "layers.0.engram.embed.weight", "layers.0.engram.embed.scale"}
    assert not tabled & fixed.keys() and {"norm.weight", "layers.0.engram.wkv.scale"} <= fixed.keys()
    base = [sum(n for k, n in fixed.items() if k.startswith("layers.0.")), 0]
    base[1] = sum(fixed.values()) - base[0]
    assert sum(spans[k] for k in fixed if k.startswith("layers.1.")) + spans["norm.weight"] == base[1]
    assert plan["fixed_resident"] == base and plan["fixed_wire"] == sum(base) and plan["unified_memory"] is True
    # The raw table keeps 64 x 128 BF16 values; the K4 ring keeps 10 rows of 1 + 64 x 4 / 16 words.
    assert plan["tables"] == [TABLES[0] | dict(disk_bytes=16384), TABLES[1] | dict(rows=10, dim=64)]
    assert plan["partition"] == STAGES and plan["tensor_parallel"] == 1
    assert topo["fixed_wire"] == sum(base) + 16384 + 340 and topo["fixed_resident"] == (base[0] + 16384, base[1])
    costs = {u: {f: dict(b2=10 - int(f[-1])) for f in ((HEAD,) if u == "head" else (K2, K3))} for u in plan["units"]}
    pin = write(tmp_path, "costs.json", codec.encoded(dict(per_unit=costs)))
    assemble_exl3_prices(dict(plan, sensitivity=[pin]), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    assert not {"tables", "unified_memory"} & schedule.keys() and schedule["partition"] == STAGES
    assert schedule["fixed"]["tables"] == plan["tables"]
    assert (schedule["fixed_wire"], tuple(schedule["fixed_resident"])) == (topo["fixed_wire"], topo["fixed_resident"])
    best = solve_exl3_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0]
    assert set(dict(best.assignment).values()) == {K3, HEAD}
    top = best.totals.resident_by_rank
    for rank in (0, 1):
        caps = tuple(n - (r == rank) for r, n in enumerate(top))
        point = solve_exl3_schedule(schedule, WorkloadCaps(None, caps, None, None)).points[0]
        lowered = {u for u, f in dict(point.assignment).items() if f == K2}
        assert lowered and {plan["units"][u]["rank"] for u in lowered} == {rank}
        assert point.totals.resident_by_rank[1 - rank] == top[1 - rank] and point.totals.resident_by_rank[rank] < top[rank]
    floor = tuple(n - (r == 0) for r, n in enumerate(schedule["fixed_resident"]))
    assert solve_exl3_schedule(schedule, WorkloadCaps(None, floor, None, None)).status == "infeasible"
    # Each unit keeps the rank of its stage, a cohort keeps one owner, and tables and memory stay inside "fixed".
    caps, units, w1 = WorkloadCaps(None, None, None, None), plan["units"], f"{ROUTED}.0.w1"
    layer0 = {u: dict(n, rank=1) if u.startswith("layers.0.") else n for u, n in units.items()}
    with pytest.raises(ValueError, match="partition rank"):
        assemble_exl3_prices(dict(plan, units=layer0, sensitivity=[pin]), tmp_path, tmp_path / "unwritten")
    moved, bare = dict(units, **{w1: dict(units[w1], rank=1)}), {k: v for k, v in schedule.items() if k != "partition"}
    routed = {u: K3 for u in units if u.startswith(ROUTED + ".")}
    with pytest.raises(CoverageError, match="split EXL3 stage cohort"):
        validate_pqx_assignment(routed, moved, pqx_cohorts(units, True)[1], True, 2)
    one_stage = dict(stages=[dict(layers=[0, 1], lm_head=True)])
    for doc, pattern in ((dict(schedule, units=moved), "w1 partition rank"), (dict(bare, units=moved), "split EXL3 cohort"),
                         (dict(schedule, units=layer0), "partition rank"), (dict(schedule, partition=one_stage), "degree"),
                         *((dict(schedule, **{k: v}), "top-level EXL3") for k, v in (
                             ("unified_memory", True), ("tables", []), ("embedding", {}), ("ngram", {}))),
                         (dict(schedule, fixed_wire=True), "fixed bytes differ"), (dict(bare, fixed_resident=None), "differ")):
        with pytest.raises(CoverageError, match=pattern):
            bind_exl3_problem(doc, caps)
    digest = bind_exl3_problem(schedule, caps).plan.scope_digest
    for doc in (schedule["fixed"], schedule):
        doc["fixed_resident"][0] += 1
    assert bind_exl3_problem(schedule, caps).plan.scope_digest != digest
    schedule["fixed"]["tables"][1]["rows"] += 1
    with pytest.raises(CoverageError, match="fixed bytes"):
        bind_exl3_problem(schedule, caps)


@pytest.mark.parametrize("change,pattern", [
    *((dict(partition=p), "invalid EXL3 partition") for p in (dict(stages=[]), [], dict(STAGES, extra=1))),
    (dict(partition=dict(stages=[dict(layers=[0]), dict(layers=[0], lm_head=True)])), "partition stage layer 0"),
    (dict(partition=dict(stages=[dict(layers=[True, 1], lm_head=True)])), "stage layer True"),
    (dict(partition=dict(stages=[dict(layers=[0], lm_head=True)])), "a decoder layer has no stage"),
    *((dict(partition=dict(stages=[dict(layers=[0], lm_head=h), dict(layers=[1], lm_head=h)])), "output head")
      for h in (True, False)),
    (dict(partition=dict(stages=[dict(layers=[0, 1], lm_head=1)])), "partition stage 0"),
    *((dict(table_placements=[dict(TABLES[0], **o)]), "owner") for o in (dict(rank=1), dict(rank=True), dict(ranks=[0]))),
    (dict(table_placements=[{k: v for k, v in TABLES[0].items() if k != "rank"}]), "placement resident"),
    (dict(table_placements=[dict(TABLES[1], rank=0)]), "placement remote_rdma"),
    *((dict(table_placements=[dict(TABLES[1], tier="host_pinned")], **u), "placement host_pinned")
      for u in ({}, dict(unified_memory=True))),
    (dict(unified_memory="false"), "fixed bytes"),
    (dict(table_placements=[dict(TABLES[0], kind="blob")]), "kind or tier"),
    (dict(table_placements=[dict(TABLES[0], bits=4)]), "raw table fields"),
    (dict(table_placements=[{k: v for k, v in TABLES[1].items() if k != "bits"}]), "ngram table fields"),
    (dict(table_placements=[dict(tensor="embed.weight", kind="embedding", tier="remote_rdma", mode="resident")]), "mode"),
    *((dict(table_placements=t), "invalid EXL3 table_placements")
      for t in ([TABLES[0]] * 2, [dict(TABLES[0], disk_bytes=1)], [dict(TABLES[1], streamed=False)], TABLES[0],
                *([dict(TABLES[0], kind=k)] for k in ([], {})))),
])
def test_partition_and_table_refusals_before_source_reads(tmp_path, monkeypatch, change, pattern):
    spec, _ = dsv41(tmp_path, num_hidden_layers=2)
    monkeypatch.setattr(source_read_plan, "read_tensor_header", lambda *_: pytest.fail("opened source shard"))
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec | change, tmp_path)


@pytest.mark.parametrize("tensor,claims,pattern", [
    *((t, ["norm.weight"], "EXL3 table tensor is absent") for t in
      ("head.weight", "layers.0.engram.embed.scale", "mtp.0.attn.attn_sink", "missing.weight")),
    *((TABLES[0]["tensor"], c, "invalid EXL3 stage fixed tensor") for c in (
        ["norm.weight", "norm.weight"], ["layers.1.attn_norm.weight"], ["embed.weight"], ["head.weight"],
        ["layers.0.engram.wkv.scale"], ["unknown"])),
    (TABLES[0]["tensor"], [], "unowned EXL3 fixed tensor norm.weight"),
])
def test_partition_and_table_refusals_after_header_reads(tmp_path, tensor, claims, pattern):
    spec, _ = dsv41(tmp_path, num_hidden_layers=2)
    stages = dict(stages=[STAGES["stages"][0], dict(STAGES["stages"][1], fixed=claims)])
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(dict(spec, partition=stages, table_placements=[dict(TABLES[0], tensor=tensor)]),
                                        tmp_path)


def test_embedding_table_is_the_model_embedding(tmp_path):
    spec, _ = dsv41(tmp_path, num_hidden_layers=2)
    embed = dict(tensor="embed.weight", kind="embedding", tier="remote_rdma")
    plan, _ = planner.campaign_plan_documents(dict(spec, table_placements=[embed]), tmp_path)
    assert plan["tables"] == [embed | dict(vocab_size=64, hidden_size=128)] and "embed.weight" not in plan["fixed_source_bytes"]


@pytest.mark.parametrize("table,fixture,change,pattern", [
    (dict(tensor="norm.weight", kind="raw"), {}, {}, "raw table norm.weight is not"),
    (dict(tensor="layers.0.ffn.gate.weight", kind="ngram", bits=4), {}, {}, "ngram table layers.0.ffn.gate.weight is not"),
    (dict(tensor="layers.0.engram.embed.weight", kind="embedding"), {}, {}, "embedding table layers.0.engram"),
    *((dict(tensor="embed.weight", kind=k), dict(edit=edit), {}, f"{k} table embed.weight is not")
      for k in ("raw", "embedding") for edit in (
          lambda rows: rows.update({"embed.weight": ("BF16", (64, 64))}),
          lambda rows: rows.update({"embed.weight": ("F32", (64, 128))}),
          lambda rows: rows.update(fp8("embed", 64, 128)),
      )),
    (dict(tensor="embed.weight", kind="raw"), {}, dict(fixed_bf16=["embed.weight"]), "fixed or a scale"),
])
def test_only_lookup_tables_leave_fixed_bytes(tmp_path, table, fixture, change, pattern):
    spec, _ = dsv41(tmp_path, num_hidden_layers=2, **fixture)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec | change | dict(table_placements=[dict(table, tier="remote_rdma")]), tmp_path)


def test_a_mixed_utq1_and_native_menu_plans_on_the_pqx_lane(tmp_path):
    """R1 P1-02: the PQX plan admits UTQ1 beside the native leaves and gives each native leaf its native entry."""
    menu = ["UTQ1_KA4_M0000", "BF16", "FP8_E4M3", "FP8_E4M3_BLOCK"]
    plan, _ = planner.campaign_plan_documents(checkpoint(tmp_path) | EXT | dict(candidate_formats=dict(dense=menu)),
                                              tmp_path)
    entries = plan["format_entries"]
    assert set(menu) <= entries.keys() and entries["UTQ1_KA4_M0000"]["q256"] == 1024
    assert {f: (entries[f]["grid"], entries[f]["q256"]) for f in menu[1:]} == {
        "BF16": ("native", 4096), "FP8_E4M3": ("native", 2048), "FP8_E4M3_BLOCK": ("native", 2048)}
