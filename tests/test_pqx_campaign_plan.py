"""CPU only. One worker uses at most 1 GiB. Uses synthetic checkpoints only."""
import json
from math import prod
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import exl3_lane, pqx_spec, pact_campaign_plan as planner, source_read_plan
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.model_profiles.structure import ReleaseSpec
from prismaquant.pact_campaign_io import runtime_reply, write
from prismaquant.pact_campaign_prices import assemble_pqx_prices
from prismaquant.pact_v2_binder import (
    CoverageError, WorkloadCaps, bind_pqx_problem, pqx_cohorts, solve_pqx_schedule, validate_pqx_assignment,
)
from prismaquant.pact_v2_schedule_builder import ModelTopology
from prismaquant.urtq_names import format_urtq_name

DENSE = "model.layers.0.self_attn.o_proj"
STACK = "model.layers.0.mlp.experts"
GATE, DOWN = STACK + ".0.gate_proj", STACK + ".0.down_proj"
K2, HALF, K3, HEAD = "EXL3_K2", "EXL3_K2P5", "EXL3_K3", "EXL3_K6"
EXT45, EXT55, EXT65 = (f"EXL3_EXT_KA{k}_MAAAA" for k in (4, 5, 6))
MENU = [K2, HALF, K3, "EXL3_K3P5", "EXL3_K4", EXT45, "EXL3_K5", EXT55, HEAD, EXT65]
EXT = dict(compat_profile="extended", must_understand=["extended_half_rates"])


def checkpoint(root, *, packed=None, shards=None, linears=(DENSE,)):
    moe = packed is not None
    config = dict(model_type="qwen3_moe" if moe else "qwen3",
                  architectures=["Qwen3MoeForCausalLM" if moe else "Qwen3ForCausalLM"],
                  num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)
    shapes = {name + ".weight": (64, 256) for name in (*linears, "model.embed_tokens", "lm_head")}
    menus = dict(dense=[K2, HALF], lm_head=[HEAD])
    spec = dict(model=".", lane="pqx", tensor_parallel=1, candidate_formats=menus)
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


def test_qwen3_dense_linears_have_independent_blocks(tmp_path):
    names = [f"model.layers.0.{role}_proj" for role in (
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down")]
    spec = checkpoint(tmp_path, linears=names)
    del spec["candidate_formats"]["lm_head"]
    _, topology = planner.campaign_plan_documents(spec, tmp_path)
    assert sorted((b["module"], list(b["members"])) for b in topology["blocks"]) == [
        (name, [name]) for name in sorted(names)]


@pytest.mark.parametrize("packed", [True, False])
def test_strict_plan_pricing_and_serialization(tmp_path, monkeypatch, packed):
    spec = checkpoint(tmp_path, packed=packed)
    monkeypatch.setitem(sys.modules, "pqx", None)
    planner.build_campaign_plan(spec, tmp_path, tmp_path / "output")
    data = (tmp_path / "output/plan_inputs.json").read_bytes()
    plan = json.loads(data)
    raw = (tmp_path / "output/topology.json").read_bytes()
    # The strict fixture at bcff62ef19c0 with the lane ID pqx. Only the absolute model path varies.
    digest = ("5c6587dc71ebd9c6b8fdb5b33ff0d1fe05e9882fc541bc32ea87ed134e2e8441" if packed else
              "6997a8252046d1f8fdadc59bec230be202ac312ac35361b190c0e5f40974896b")
    assert bytes_sha256hex(data.replace(codec.encoded(str(tmp_path.resolve())), b'"MODEL"')) == digest
    assert bytes_sha256hex(raw) == "b6216bae9a25e11f295361200b45d77343562fc83d39fef3e65e904ae72f9ad5"
    assert plan["topology_sha256"] == bytes_sha256hex(raw)
    assert plan["config_sha256"] == bytes_sha256hex((tmp_path / "config.json").read_bytes())
    assert plan["index_sha256"] is None
    topo = ModelTopology.from_json(json.loads(raw))
    assert len(topo.trace_edges()) == 2
    assert plan["lane"] == "pqx" and plan["compat_profile"] == pqx_spec.COMPAT_STRICT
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
    assert not planner.load_lane_spec("pqx").wired_architectures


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
        ({DENSE + ".weight": "../escape.safetensors"}, "invalid PQX source shard"),
        ({DENSE + ".weight": second}, "duplicate or misplaced tensor in part-1"),
        ({"missing.weight": first}, "incomplete PQX source index"),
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
    with pytest.raises(ValueError, match="duplicate PQX head menu"):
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
    spec = dict(model=".", lane="pqx", tensor_parallel=1, candidate_formats=dict(dense=[K2, HALF]))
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
    with pytest.raises(ValueError, match=r"invalid PQX linear layers\.0\.attn\.q_proj\.weight"):
        planner.campaign_plan_documents(spec, tmp_path)


U1, U15, U3, U35, U4 = map(format_urtq_name, (1, 1.5, 3, 3.5, 4))


def test_deepseek_v41_attention_takes_native_half_rates_to_the_solver(tmp_path):
    """The integer-only attention rule covers packed mul1 half rates. URTQ1 half rates plan, price, bind and win."""
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="deepseek_v41", num_hidden_layers=1, num_nextn_predict_layers=1,
                                                          architectures=["DeepseekV41ForCausalLM"], hidden_size=128)))
    name, menu = "layers.0.attn.wq_b", [U1, U15, U3, U35, U4, HALF, K3]
    save_file({name + ".weight": torch.zeros(128, 128, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    spec = dict(model=".", lane="pqx", tensor_parallel=1, candidate_formats=dict(dense=menu), **EXT)
    plan, topology = planner.campaign_plan_documents(spec, tmp_path)
    assert topology["blocks"][0]["candidate_formats"] == tuple((f, f) for f in menu if f != HALF)
    clean = dict(guard=dict(reasons=[]))
    rows = {f: dict(b2=float(i != menu.index(U35)), **clean) for i, f in enumerate(menu)}
    pins = dict(sensitivity=[write(tmp_path, "costs.json", codec.encoded(dict(per_unit={name: rows})))],
                topology=write(tmp_path, "topology.json", codec.encoded(topology)))
    assemble_pqx_prices(plan | pins, tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    assert {o["assignment"][name] for o in schedule["blocks"][0]} == set(menu) - {HALF}
    assert dict(solve_pqx_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0].assignment) == {name: U35}
    with pytest.raises(ValueError, match=r"invalid PQX rate 2\.5"):
        validate_pqx_assignment({name: HALF}, plan["units"], {}, True, 1, **EXT)
    whole, topology = planner.campaign_plan_documents(spec | dict(q_half_bits=False), tmp_path)
    assert topology["blocks"][0]["candidate_formats"] == tuple((f, f) for f in (U1, U3, U4, K3))
    with pytest.raises(CoverageError, match="fractional URTQ1 rate disabled"):
        validate_pqx_assignment({name: U35}, whole["units"], {}, True, 1, **EXT)


def test_a_price_set_covers_the_planned_menu(tmp_path):
    spec = checkpoint(tmp_path) | EXT | dict(candidate_formats=dict(dense=[U1, U15, K3]))
    plan, topology = planner.campaign_plan_documents(spec, tmp_path)
    ok, escaped = dict(b2=1.0, guard=dict(reasons=[])), dict(guard=dict(reasons=["row"]))
    topo = write(tmp_path, "topology.json", codec.encoded(topology))
    for i, (menu, error) in enumerate(((  # An escaped cell needs no B2. A cell without a price or an escape is refused.
            {U1: escaped, U15: ok, K3: dict(b2=1.0)}, None), ({U1: escaped, U15: ok}, "differ from the planned menu"),
            ({U1: ok, U15: ok, K3: dict(b2=1.0), K2: dict(b2=1.0)}, "differ from the planned menu"))):
        pins = dict(sensitivity=[write(tmp_path, f"costs{i}.json", codec.encoded(dict(per_unit={DENSE: menu})))], topology=topo)
        (tmp_path / str(i)).mkdir()
        if error:
            with pytest.raises(ValueError, match=error):
                assemble_pqx_prices(plan | pins, tmp_path, tmp_path / str(i))
        else:
            assemble_pqx_prices(plan | pins, tmp_path, tmp_path / str(i))
            assert json.loads((tmp_path / "0/schedule.json").read_bytes())["row_collapse_escapes"] == {DENSE: {U1: escaped["guard"]}}
    with pytest.raises(ValueError, match="not that of the plan"):
        assemble_pqx_prices(plan | pins | dict(topology_sha256="0" * 64), tmp_path, tmp_path)


@pytest.mark.parametrize("options,pattern", [
    (dict(release_topology="tp2", tensor_parallel=2), "needs a profile release"),
    (dict(release_topology="tp2"), "PQX requires tensor_parallel=2"),
    (dict(release_topology="tp3"), "unknown topology 'tp3'"),
    (dict(candidate_formats=dict(dense=[K2], shared_experts=[K3])), "unmatched PQX shared expert menu"),
    (dict(compat_profile="extended-1.0"), "unsupported PQX compat_profile"),
    (dict(compat_profile="invalid"), "unsupported PQX compat_profile"),
    *((dict(must_understand=value), "strict PQX requires empty must_understand")
      for value in (["unknown"], ["split_gate_up_k"], ["per_expert_mixed_k"], ["extended_half_rates"], None)),
    *((dict(tensor_parallel=tp), "PQX requires tensor_parallel=1") for tp in (True, 0, 2)),
    *(({key: value}, rf"unsupported PQX options: \['{key}'\]") for key, value in dict(
        serving_profile="vllm", window_source="gaussian", scale_group_k=64, ldlq_sigma=0.01,
        fixed_wire_manifest={}, embedding_format="mcw1", mtp_formats={}, mixed_specs=True, platform_tier="blackwell",
    ).items()),
    (dict(q_half_bits="false"), "invalid q_half_bits"),
    (dict(candidate_formats=dict(dense=[K2], embedding=["mcw1"])), "unsupported PQX menu"),
    (dict(candidate_formats=dict(dense=[K2, K2])), "empty, invalid or duplicate PQX candidates"),
    (dict(candidate_formats=dict(dense=["MXFP4"])), "invalid PQX format 'MXFP4'"),
    (dict(candidate_formats={"dense": [K2], GATE: [K3]}), "unsupported PQX menu"),
    *((dict(candidate_formats=dict(dense=[f"EXL3_K{k}P5"])), rf"invalid PQX rate {k}\.5") for k in (4, 5, 6)),
])
def test_refused_options(tmp_path, options, pattern):
    spec = checkpoint(tmp_path)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec | options, tmp_path)


def test_pqx_unavailable_extensions(tmp_path):
    spec = checkpoint(tmp_path, packed=True)
    with pytest.raises(ValueError, match="unsupported PACT campaign lane"):
        planner.campaign_plan_documents(spec | dict(lane="unknown_lane"), tmp_path)
    with pytest.raises(ValueError, match="unsupported packed layout"):
        planner.campaign_plan_documents(spec | dict(packed_source_layout="unknown"), tmp_path)
    with pytest.raises(ValueError, match="unbound packed source"):
        planner.campaign_plan_documents({k: v for k, v in spec.items() if k != "packed_source_layout"}, tmp_path)
    with pytest.raises(ValueError, match="no eligible PQX candidates at lm_head"):
        planner.campaign_plan_documents(spec | dict(q_half_bits=False, output_head_formats=[HALF],
                                                   candidate_formats=dict(dense=[K2], routed_moe=[K2])), tmp_path)
    save_file({STACK + ".gate_up_proj": torch.zeros(2, 256, 256, dtype=torch.bfloat16),
               "lm_head.weight": torch.zeros(64, 256, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="incomplete PQX stack"):
        planner.campaign_plan_documents(spec, tmp_path)


def test_incomplete_spec_still_names_pqx_stage0():
    with pytest.raises(ValueError, match="incomplete PQX Stage 0 spec"):
        planner.campaign_plan_documents({"lane": "pqx"}, None)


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
    with pytest.raises(ValueError, match=f"strict PQX forbids extended format {fmt}"):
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
    assemble_pqx_prices(dict(plan, sensitivity=[pin]), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    # A 256 by 128 padded matrix has 768 scale bytes and a four-byte disk marker.
    expected = dict(zip(MENU, [8960, 11008, 13056, 15104, 17152, 19200, 21248, 23296, 25344, 27392], strict=True))
    rows, = schedule["blocks"]
    assert {r["assignment"][DENSE]: (r["wire_bytes"], r["resident_bytes"]) for r in rows} == {
        f: (n + 4, [n]) for f, n in expected.items()}
    options, = bind_pqx_problem(schedule, WorkloadCaps(None, None, None, None)).plan.blocks
    assert {dict(o.assignment)[DENSE]: (o.wire, o.resident) for o in options} == {
        f: (n + 4, (n,)) for f, n in expected.items()}

    custom, last, whole = "EXL3_EXT_KA2_M000F", "EXL3_EXT_KA7_MAAAA", "EXL3_EXT_KA3_M0000"
    spec.update(candidate_formats=dict(dense=[*MENU, custom, last, whole]), must_understand=["period16_mask", "extended_half_rates"])
    plan, topology = planner.campaign_plan_documents(dict(spec, q_half_bits=False), tmp_path)
    assert [plan["format_entries"][f]["q256"] for f in (custom, last, whole)] == [576, 1920, 768]
    assert topology["blocks"][0]["candidate_formats"] == tuple((f, f) for f in [*MENU[::2], whole])


def test_unsupported_lane_does_not_enter_pqx_plan(tmp_path, monkeypatch):
    spec = checkpoint(tmp_path)
    spec.update(lane="legacy", candidate_formats=dict(dense=["PQ_FP8_R1024"]),
                tensor_parallel=2, serving_profile="research")
    monkeypatch.setattr(planner, "_pqx_plan", lambda *a, **k: pytest.fail("An unsupported lane entered PQX planning"))
    with pytest.raises(ValueError, match="unsupported PACT campaign lane"):
        planner.campaign_plan_documents(spec, tmp_path)


def test_retired_stages_refuse_pqx_plan(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pqx", None)
    monkeypatch.setitem(sys.modules, "pqx.export_serving", None)
    from prismaquant import pact_campaign_report, plan_view
    from tools import pact_runtime_measure

    plan, topo = planner.campaign_plan_documents(checkpoint(tmp_path, packed=True), tmp_path)
    assert plan["stacks"]
    for topology in (topo, None):
        with pytest.raises(ValueError, match=r"block_owners cannot use retired producer plans"):
            planner.block_owners(plan, topology)
        with pytest.raises(ValueError, match=r"deployed cannot use retired producer plans"):
            planner.deployed(plan, topology, {})
    with pytest.raises(ValueError, match=r"plan_view requires a legacy plan, got lane='pqx'"):
        plan_view._frames(plan, None, None, topo, {}, {})
    inputs = dict(plan_inputs=write(tmp_path, "plan_inputs.json", codec.encoded(plan)))
    priced = dict(input_directory=str(tmp_path), inputs=inputs)
    with pytest.raises(ValueError, match=r"catalog packaging cannot use retired producer plans"):
        pact_campaign_report._catalog_source({}, tmp_path, priced)
    request = dict(action="open", args={})
    with pytest.raises(ValueError, match=r"different live world size"):
        pact_runtime_measure._worker_replies(None, plan, request, group=SimpleNamespace(world_size=2))
    reply = runtime_reply(dict(request, rank=0), lambda: 0)
    llm = SimpleNamespace(apply_model=lambda worker: [reply])
    assert pact_runtime_measure._worker_replies(llm, plan, request) == [0]
    with pytest.raises(ValueError, match="reply belongs to a different runtime request"):
        pact_runtime_measure._worker_replies(llm, plan, dict(action="close", args={}))

    from prismaquant import pact_checkpoint_catalog as catalog
    with pytest.raises(ValueError, match=r"retired frame catalogs"):
        catalog._verify_catalog_revisions(dict(catalog=tmp_path), {}, {}, None, {}, None, {})


ROUTED, SHARED = "layers.0.ffn.experts", "layers.0.ffn.shared_experts"
ATTN = dict(wq_a=(64, 128), wq_b=(128, 64), wkv=(40, 128), wo_a=(64, 128), wo_b=(128, 64))
WIDTH = dict(BF16=2, F32=4, F8_E4M3=1, F8_E8M0=1, I8=1, U8=1)


def fp8(name, rows, cols, dtype="F8_E4M3"):
    return {f"{name}.weight": (dtype, (rows, cols)), f"{name}.scale": ("F8_E8M0", (-(-rows // 32), -(-cols // 32)))}


def dsv41(root, *, edit=lambda rows: None, config_edit=lambda config: None, **text):
    """A header-only DeepSeek-V4.1 layout: MXFP4 routed pairs, 32x32 FP8 pairs, a 1x32 FP8 table and side modules."""
    text = dict(model_type="deepseek_v41_text", num_hidden_layers=1, num_nextn_predict_layers=1, hidden_size=128,
                moe_intermediate_size=64, n_routed_experts=2, vocab_size=64, tie_word_embeddings=False, o_groups=2,
                kv_source_layer_ids=[0, 1], compress_ratios=[2, 1], sliding_window=4) | text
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
    return dict(model=".", lane="pqx", tensor_parallel=1, excluded_components=["vision", "mtp"],
                candidate_formats=dict(dense=[K2, HALF, K3], routed_moe=[K2, K3], lm_head=[HEAD])), header


def test_dsv41_text_plan_binds_paired_sources(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pqx", None)
    spec, header = dsv41(tmp_path)
    plan, topo = planner.campaign_plan_documents(spec, tmp_path)
    attention = [f"layers.0.attn.{leaf}" for leaf in ("wq_a", "wq_b", "wkv", "wo_a.g0", "wo_a.g1", "wo_b")]
    members = [f"{ROUTED}.{e}.{leaf}" for e in (0, 1) for leaf in ("w1", "w3", "w2")]
    assert sorted(plan["units"]) == sorted([*attention, *(f"{SHARED}.{w}" for w in ("w1", "w2", "w3")), *members, "lm_head"])
    assert plan["output_head_tensor"] == "head.weight" and plan["source_keys"]["lm_head"] == "head.weight"
    assert plan["source_rows"] == {"layers.0.attn.wo_a.g0": [0, 32], "layers.0.attn.wo_a.g1": [32, 64]}
    assert {plan["source_keys"][u] for u in plan["source_rows"]} == {"layers.0.attn.wo_a.weight"}
    assert plan["rank_shapes"]["layers.0.attn.wo_a.g1"] == [32, 128]
    assert plan["rank_shapes"][f"{ROUTED}.1.w1"] == [64, 128] and plan["rank_shapes"][f"{ROUTED}.1.w2"] == [128, 64]
    assert plan["rank_shapes"]["layers.0.attn.wkv"] == [40, 128] and plan["quantizable_params"] == 119808
    assert plan["expert_units"][f"{ROUTED}.0.w2"] == dict(tensor=f"{ROUTED}.0.w2.weight", rows=128, cols=64, expert=0,
                                                          projection="w2", group="w2", source_layout="unpacked")
    assert plan["source_scales"] == {u: (plan["source_keys"].get(u) or plan["expert_units"][u]["tensor"]).removesuffix(
        "weight") + "scale" for u in plan["units"] if u != "lm_head"}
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
    assert sorted(map(len, groups)) == [1] * 10 + [2, 4]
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
    (dict(num_experts=3), {}, "conflicting PQX expert counts"),
    ({}, dict(num_experts=3), "conflicting PQX expert counts"),
    *((dict(n_routed_experts=n), {}, "conflicting PQX expert counts") for n in (True, 0, "2")),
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
    (lambda r: r.update({"layers.0.attn.mystery.weight": ("BF16", (8, 128))}), r"unrecognized PQX matrix layers\.0\.attn\.mystery"),
    (lambda r: r.update({"layers.0.attn.mystery": ("BF16", (8, 128))}), r"unrecognized PQX matrix layers\.0\.attn\.mystery"),
    (lambda r: r.update({"layers.0.attn.wo_b.bias": ("BF16", (128,))}), r"invalid PQX linear layers\.0\.attn\.wo_b\.weight"),
    (lambda r: r.update({"layers.0.attn.wo_b.weight": ("F32", (128, 64))}), "orphan source scales"),
    (lambda r: r.update({"layers.0.attn.wo_b.weight": ("F32", (128, 64))}) or r.pop("layers.0.attn.wo_b.scale"),
     r"invalid PQX linear layers\.0\.attn\.wo_b\.weight"),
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
        with pytest.raises(ValueError, match="invalid PQX excluded_components"):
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
    with pytest.raises(ValueError, match="invalid PQX text_config"):
        planner.campaign_plan_documents(spec, qwen)


STAGES = dict(stages=[dict(layers=[0]), dict(layers=[1], lm_head=True, fixed=["norm.weight"])])
TABLES = [dict(tensor="embed.weight", kind="raw", tier="resident", rank=0),
          dict(tensor="layers.0.engram.embed.weight", kind="ngram", tier="remote_rdma", bits=4)]


def test_stage_partition_prices_each_rank(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pqx", None)
    spec, header = dsv41(tmp_path, num_hidden_layers=2)
    plan, topo = planner.campaign_plan_documents(dict(spec, partition=STAGES, table_placements=TABLES,
                                                      unified_memory=True), tmp_path)
    assert {u: plan["units"][u]["rank"] for u in plan["units"]} == {
        u: int(u.startswith("layers.1.") or u == "lm_head") for u in plan["units"]}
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
    costs = {u: {f: dict(b2=10 - int(f[-1])) for f in ((HEAD,) if u == "lm_head" else (K2, K3))} for u in plan["units"]}
    pin = write(tmp_path, "costs.json", codec.encoded(dict(per_unit=costs)))
    assemble_pqx_prices(dict(plan, sensitivity=[pin]), tmp_path, tmp_path)
    schedule = json.loads((tmp_path / "schedule.json").read_bytes())
    assert not {"tables", "unified_memory"} & schedule.keys() and schedule["partition"] == STAGES
    assert schedule["fixed"]["tables"] == plan["tables"]
    assert (schedule["fixed_wire"], tuple(schedule["fixed_resident"])) == (topo["fixed_wire"], topo["fixed_resident"])
    best = solve_pqx_schedule(schedule, WorkloadCaps(None, None, None, None)).points[0]
    assert set(dict(best.assignment).values()) == {K3, HEAD}
    top = best.totals.resident_by_rank
    for rank in (0, 1):
        caps = tuple(n - (r == rank) for r, n in enumerate(top))
        point = solve_pqx_schedule(schedule, WorkloadCaps(None, caps, None, None)).points[0]
        lowered = {u for u, f in dict(point.assignment).items() if f == K2}
        assert lowered and {plan["units"][u]["rank"] for u in lowered} == {rank}
        assert point.totals.resident_by_rank[1 - rank] == top[1 - rank] and point.totals.resident_by_rank[rank] < top[rank]
    floor = tuple(n - (r == 0) for r, n in enumerate(schedule["fixed_resident"]))
    assert solve_pqx_schedule(schedule, WorkloadCaps(None, floor, None, None)).status == "infeasible"
    # Each unit keeps the rank of its stage, a cohort keeps one owner, and tables and memory stay inside "fixed".
    caps, units, w1 = WorkloadCaps(None, None, None, None), plan["units"], f"{ROUTED}.0.w1"
    layer0 = {u: dict(n, rank=1) if u.startswith("layers.0.") else n for u, n in units.items()}
    with pytest.raises(ValueError, match="partition rank"):
        assemble_pqx_prices(dict(plan, units=layer0, sensitivity=[pin]), tmp_path, tmp_path / "unwritten")
    moved, bare = dict(units, **{w1: dict(units[w1], rank=1)}), {k: v for k, v in schedule.items() if k != "partition"}
    routed = {u: K3 for u in units if u.startswith(ROUTED + ".")}
    with pytest.raises(CoverageError, match="split PQX stage cohort"):
        validate_pqx_assignment(routed, moved, pqx_cohorts(units, True)[1], True, 2)
    one_stage = dict(stages=[dict(layers=[0, 1], lm_head=True)])
    for doc, pattern in ((dict(schedule, units=moved), "w1 partition rank"), (dict(bare, units=moved), "split PQX cohort"),
                         (dict(schedule, units=layer0), "partition rank"), (dict(schedule, partition=one_stage), "degree"),
                         *((dict(schedule, **{k: v}), "top-level PQX") for k, v in (
                             ("unified_memory", True), ("tables", []), ("embedding", {}), ("ngram", {}))),
                         (dict(schedule, fixed_wire=True), "fixed bytes differ"), (dict(bare, fixed_resident=None), "differ")):
        with pytest.raises(CoverageError, match=pattern):
            bind_pqx_problem(doc, caps)
    digest = bind_pqx_problem(schedule, caps).plan.scope_digest
    for doc in (schedule["fixed"], schedule):
        doc["fixed_resident"][0] += 1
    assert bind_pqx_problem(schedule, caps).plan.scope_digest != digest
    schedule["fixed"]["tables"][1]["rows"] += 1
    with pytest.raises(CoverageError, match="fixed bytes"):
        bind_pqx_problem(schedule, caps)


@pytest.mark.parametrize("change,pattern", [
    *((dict(partition=p), "invalid PQX partition") for p in (dict(stages=[]), [], dict(STAGES, extra=1))),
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
    *((dict(table_placements=t), "invalid PQX table_placements")
      for t in ([TABLES[0]] * 2, [dict(TABLES[0], disk_bytes=1)], [dict(TABLES[1], streamed=False)], TABLES[0],
                *([dict(TABLES[0], kind=k)] for k in ([], {})))),
])
def test_partition_and_table_refusals_before_source_reads(tmp_path, monkeypatch, change, pattern):
    spec, _ = dsv41(tmp_path, num_hidden_layers=2)
    monkeypatch.setattr(source_read_plan, "read_tensor_header", lambda *_: pytest.fail("opened source shard"))
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec | change, tmp_path)


@pytest.mark.parametrize("tensor,claims,pattern", [
    *((t, ["norm.weight"], "PQX table tensor is absent") for t in
      ("head.weight", "layers.0.engram.embed.scale", "mtp.0.attn.attn_sink", "missing.weight")),
    *((TABLES[0]["tensor"], c, "invalid PQX stage fixed tensor") for c in (
        ["norm.weight", "norm.weight"], ["layers.1.attn_norm.weight"], ["embed.weight"], ["head.weight"],
        ["layers.0.engram.wkv.scale"], ["unknown"])),
    (TABLES[0]["tensor"], [], "unowned PQX fixed tensor norm.weight"),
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


def test_a_mixed_urtq1_and_native_menu_plans_on_the_pqx_lane(tmp_path):
    """R1 P1-02: the PQX plan admits URTQ1 beside the native leaves and gives each native leaf its native entry."""
    menu = ["URTQ1_KA4_M0000", "BF16", "FP8_E4M3", "FP8_E4M3_BLOCK"]
    plan, _ = planner.campaign_plan_documents(checkpoint(tmp_path) | EXT | dict(candidate_formats=dict(dense=menu)),
                                              tmp_path)
    entries = plan["format_entries"]
    assert set(menu) <= entries.keys() and entries["URTQ1_KA4_M0000"]["q256"] == 1024
    assert {f: (entries[f]["grid"], entries[f]["q256"]) for f in menu[1:]} == {
        "BF16": ("native", 4096), "FP8_E4M3": ("native", 2048), "FP8_E4M3_BLOCK": ("native", 2048)}


def dsv41_1214(root):
    """The headers of the text model of DeepSeek-V4.1-Flash-1214 at full size, in one sparse file. The config states the tie flag only
    in ``text_config``, as the source does."""
    H, I, E, layers, kv = 5120, 2304, 384, 40, [2, 8, 14, 20]
    index = [*kv, 24, 28, 32, 36]
    text = dict(model_type="deepseek_v41_text", num_hidden_layers=layers, num_nextn_predict_layers=3, hidden_size=H, moe_intermediate_size=I,
                n_routed_experts=E, vocab_size=129280, tie_word_embeddings=False, o_groups=8, sliding_window=128, kv_source_layer_ids=kv,
                compress_ratios=[0] * 2 + [2] * 18 + [1] * 20 + [0] * 3)
    config = dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], text_config=text,
                  quantization_config=dict(weight_block_size=[32, 32], scale_fmt="ue8m0", expert_dtype="fp4"))
    rows = {"embed.weight": ("BF16", (129280, H)), "head.weight": ("BF16", (129280, H)), "norm.weight": ("BF16", (H,)),
            "aligner.w1.bias": ("BF16", (16,)), "mtp.0.attn_norm.weight": ("BF16", (H,))}
    ffn = dict(w1=(I, H), w2=(H, I), w3=(I, H))
    for i in range(layers):
        p = f"layers.{i}."
        for leaf, shape in dict(wq_a=(1280, H), wkv=(512, H), wq_b=(32768, 1280), wo_a=(8192, 4096), wo_b=(H, 8192)).items():
            rows |= fp8(f"{p}attn.{leaf}", *shape)
        for leaf, (n, k) in ffn.items():
            rows |= fp8(f"{p}ffn.shared_experts.{leaf}", n, k)
            for e in range(E):
                rows[f"{p}ffn.experts.{e}.{leaf}.weight"], rows[f"{p}ffn.experts.{e}.{leaf}.scale"] = ("I8", (n, k // 2)), ("F8_E8M0", (n, k // 32))
        rows |= {p + k: v for k, v in {
            "attn_norm.weight": ("BF16", (H,)), "ffn_norm.weight": ("BF16", (H,)), "attn.q_norm.weight": ("BF16", (1280,)),
            "attn.kv_norm.weight": ("BF16", (512,)), "attn.attn_sink": ("F32", (64,)), "ffn.gate.weight": ("BF16", (E, H)),
            "ffn.gate.bias": ("F32", (E,)), "ffn.gate.bias_vl": ("F32", (E,))}.items()}
        for part in ("attn", "ffn"):
            rows |= {f"{p}hc_{part}_fn": ("F32", (24, 4 * H)), f"{p}hc_{part}_base": ("F32", (24,)), f"{p}hc_{part}_scale": ("F32", (3,))}
        if i in kv:
            rows |= {f"{p}attn.compressor.wkv.weight": ("BF16", (512, H)), f"{p}attn.compressor.norm.weight": ("BF16", (512,)),
                     f"{p}attn.indexer.wk.weight": ("BF16", (128, 512)), f"{p}attn.indexer.k_norm.weight": ("BF16", (128,))}
            if text["compress_ratios"][i] == 2:
                rows[f"{p}attn.compressor.wgate.weight"] = "BF16", (512, H)
        if i in index:
            rows |= fp8(f"{p}attn.indexer.wq_b", 4096, 1280) | {f"{p}attn.indexer.weights_proj.weight": ("BF16", (32, H))}
    for i, n in ((1, 384006168), (14, 384016682)):
        p = f"layers.{i}.engram."
        rows |= fp8(p + "embed", n, 256) | {p + "embed.scale": ("F8_E8M0", (n, 8))} | fp8(p + "wkv", 25600, 6144)
        rows |= {p + k: ("BF16", (4, H)) for k in ("q_weight", "k_weight")}
    header, end = {}, 0
    for name, (dtype, shape) in rows.items():
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[end, end := end + WIDTH[dtype] * prod(shape)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with (root / "model.safetensors").open("wb") as shard:
        shard.write(len(raw).to_bytes(8, "little") + raw)
        shard.truncate(8 + len(raw) + end)
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict.fromkeys(rows, "model.safetensors"))))
    (root / "config.json").write_text(json.dumps(config))


# Totals of integration/artifacts/rank_budget.json (vllm-pqx 0.3.1, checked there against the ledgers of the registered vLLM class) for
# (routed, attention, shared) bits and head 6. The workspace of one MoE pass is not a weight, so the plan does not hold it.
WORKSPACE = dict(tp1=421676800, tp2=336742144, ep2=421676032, pp2=421676800)
FIXED = dict(tp1=[1068672448], tp2=[754094528] * 2, ep2=[754094528] * 2, pp2=[851411936, 217260512])
RANK_BUDGET = {
    "tp1": {(1, 4, 4): [75195107008], (1.5, 4, 4): [109168969408], (2.5, 2.5, 2.5): [175901656768]},
    "tp2": {(1, 4, 4): [38273450432] * 2, (2.5, 4, 4): [89234244032] * 2, (2.5, 2.5, 2.5): [88592318912] * 2},
    "ep2": {(1, 4, 4): [38121318080] * 2, (2.5, 4, 4): [89082111680] * 2, (2.5, 2.5, 2.5): [88440186560] * 2},
    "pp2": {(1, 4, 4): [38539029216, 37077754592], (2.5, 4, 4): [89499822816, 88038548192], (2.5, 2.5, 2.5): [88892304096, 87431029472]},
}


@pytest.mark.parametrize("topology", RANK_BUDGET)
def test_dsv41_release_matches_the_audited_rank_budget(tmp_path, monkeypatch, topology):
    """46,681 leaves and 550,723,911,680 parameters. Each rank holds the bytes of the audited budget, byte for byte."""
    dsv41_1214(tmp_path)
    tables = [dict(tensor=f"layers.{i}.engram.embed.weight", kind="raw", tier="local_nvme") for i in (1, 14)]
    routed, shared = ([format_urtq_name(k) for k in rates] for rates in ((1, 1.5, 2, 2.5, 3, 3.5), (3, 3.5, 4, 4.5, 5)))
    attention, head = [*shared, format_urtq_name(6)], [format_urtq_name(k) for k in (5, 6)]
    spec = dict(model=".", lane="pqx", tensor_parallel=2 if topology in ("tp2", "ep2") else 1, release_topology=topology, unified_memory=True,
                excluded_components=["vision", "mtp"], table_placements=tables, compat_profile="extended", must_understand=["per_expert_mixed_k"],
                candidate_formats=dict(dense=attention, shared_experts=shared, routed_moe=routed, lm_head=head))
    plan, topo = planner.campaign_plan_documents(spec, tmp_path)
    units, blocks = plan["units"], {b["module"]: b["candidate_formats"] for b in topo["blocks"]}
    assert len(units) == 46681 and plan["quantizable_params"] == 550723911680 == sum(u["in_features"] * u["out_features"] for u in units.values())
    groups = [f"layers.7.attn.wo_a.g{g}" for g in range(8)]
    assert [plan["rank_shapes"][g] for g in groups] == [[1024, 4096]] * 8 and "layers.7.attn.wo_a" not in units
    assert [plan["source_rows"][g] for g in groups] == [[1024 * g, 1024 * g + 1024] for g in range(8)]
    # Attention and each group keep the half rates. The cell count is that of the WS-C audit for six routed rates.
    for module, menu in {"layers.7.attn.wq_b": attention, groups[5]: attention, "layers.7.ffn.shared_experts.w2": shared,
                         "layers.7.ffn.experts": routed, "lm_head": head}.items():
        assert blocks[module] == tuple((f, f) for f in menu)
    assert sum(len(b["candidate_formats"]) * len(b["members"]) for b in topo["blocks"]) == 279962
    ranks = 1 if topology == "tp1" else 2
    embed = [1323827200] if topology == "tp1" else [1323827200, 0] if topology == "pp2" else [661913600] * 2
    assert plan["fixed_resident"] == list(topo["fixed_resident"]) == [a + b for a, b in zip(FIXED[topology], embed)]
    # Widening to BF16 sets the stored bytes. They do not depend on the ranks. The two tables add their source planes.
    assert plan["fixed_wire"] == 1068672448 + 1323827200 and topo["fixed_wire"] == plan["fixed_wire"] + (384006168 + 384016682) * 264
    _, roles = pqx_cohorts(units, True, compat_profile="extended", must_understand=["per_expert_mixed_k"])
    for (experts, attn, both), want in RANK_BUDGET[topology].items():
        rate = lambda n: 6 if n == "lm_head" else attn if ".attn." in n else both if ".shared_experts." in n else experts
        _, held = validate_pqx_assignment({n: format_urtq_name(rate(n)) for n in units}, units, roles, True, ranks, compat_profile="extended",
                                          must_understand=["per_expert_mixed_k"], include_moe_tables=True)
        assert [a + b + WORKSPACE[topology] for a, b in zip(held, plan["fixed_resident"])] == want
    kv = dict(tp1=([1790], [2990080]), tp2=([1790] * 2, [2990080] * 2), ep2=([1790] * 2, [2990080] * 2), pp2=([1074, 716], [1495040] * 2))[topology]
    assert plan["kv"] == dict(zip(("bytes_per_context_token", "window_bytes_per_sequence"), kv))
    artifact = plan["artifact"]
    assert artifact["config"] == dict(architectures=["DeepseekV41ForCausalLM"], tie_word_embeddings=False, text_config=dict(tie_word_embeddings=False))
    assert artifact["moe_boundary"] == ("moe_tp_fp32_partial" if topology == "tp2" else "moe_reference_boundaries")
    assert artifact["fixed_tensors"]["layers.3.ffn.gate.bias"] == dict(name="layers.3.ffn.gate.e_score_correction_bias")
    assert {k for k, v in artifact["fixed_tensors"].items() if "dtype" in v} == {
        *(f"layers.{i}.engram.wkv.weight" for i in (1, 14)), *(f"layers.{i}.attn.indexer.wq_b.weight" for i in (2, 8, 14, 20, 24, 28, 32, 36))}
    assert "layers.0.ffn.gate.bias_vl" in plan["excluded_source_bytes"] and not any("bias_vl" in k for k in plan["fixed_source_bytes"])
    if topology == "pp2":
        first, last = plan["partition"]["stages"]
        assert (first["layers"], last["layers"]) == (list(range(20)), list(range(20, 40)))
        assert (first["fixed"], last["fixed"], last["lm_head"]) == (["embed.weight"], ["norm.weight"], True)


def served(root, topology, **change):
    spec, _ = dsv41(root, num_hidden_layers=2, **change.pop("text", {}))
    tables = [dict(tensor="layers.0.engram.embed.weight", kind="raw", tier="local_nvme")]
    return spec | dict(release_topology=topology, tensor_parallel=2 if topology in ("tp2", "ep2") else 1, table_placements=tables) | change


def test_release_topologies_place_units(tmp_path):
    units, rosters = {}, set()
    for topology in ("tp1", "tp2", "ep2", "pp2"):
        spec = served(tmp_path, topology)
        plan, _ = planner.campaign_plan_documents(spec, tmp_path)
        rosters.add(plan["roster_sha256"])
        units[topology] = {n: {k: v for k, v in u.items() if k in ("rank", "tp_axis")} for n, u in plan["units"].items()}
    assert len(rosters) == 1  # One render pool serves each topology. Another menu is another pool.
    spec["candidate_formats"]["routed_moe"] = [K3]
    assert planner.campaign_plan_documents(spec, tmp_path)[0]["roster_sha256"] not in rosters
    for topology in ("tp2", "ep2"):
        got = units[topology]
        assert got["layers.1.attn.wq_a"] == got["layers.1.attn.wkv"] == {} and got["layers.1.attn.wq_b"] == got["lm_head"] == dict(tp_axis="column")
        assert got["layers.1.attn.wo_b"] == got["layers.1.ffn.shared_experts.w2"] == dict(tp_axis="row")
        assert [got[f"layers.1.attn.wo_a.g{g}"] for g in (0, 1)] == [dict(rank=0), dict(rank=1)]
    assert [units["tp2"][f"layers.1.ffn.experts.1.{w}"]["tp_axis"] for w in ("w1", "w2", "w3")] == ["column", "row", "column"]
    assert [units["ep2"][f"layers.1.ffn.experts.{e}.w2"] for e in (0, 1)] == [dict(rank=0), dict(rank=1)]
    assert all(u == dict(rank=int(n.startswith("layers.1.") or n == "lm_head")) for n, u in units["pp2"].items())


@pytest.mark.parametrize("topology,change,pattern", [
    ("tp2", dict(table_placements=[]), "places each file-backed table"),
    ("tp1", dict(partition=STAGES), "no partition"),
    ("tp1", dict(table_placements=[dict(tensor="layers.0.engram.embed.weight", kind="raw", tier="host_pinned")], unified_memory=True), "placement host_pinned"),
    ("pp2", dict(text=dict(kv_source_layer_ids=[0])), "no KV source layer starts a stage at layer 1"),
    ("ep2", dict(text=dict(n_routed_experts=3)), "3 parts do not split over 2 ranks"),
    ("tp2", dict(text=dict(o_groups=1)), "1 parts do not split over 2 ranks"),
    ("tp2", dict(text=dict(o_groups=3)), "uneven PQX groups"),
])
def test_release_topology_refusals(tmp_path, topology, change, pattern):
    spec = served(tmp_path, topology, **change)
    with pytest.raises(ValueError, match=pattern):
        planner.campaign_plan_documents(spec, tmp_path)


def test_expert_parallel_stacks_have_equal_ranges_in_rank_order(tmp_path):
    plan, _ = planner.campaign_plan_documents(served(tmp_path, "ep2"), tmp_path)
    costs = {u: {f: dict(b2=10 - int(f[-1])) for f in ((HEAD,) if u == "lm_head" else (K2, K3))} for u in plan["units"]}
    assemble_pqx_prices(plan | dict(sensitivity=[write(tmp_path, "costs.json", codec.encoded(dict(per_unit=costs)))]), tmp_path, tmp_path)
    schedule, caps = json.loads((tmp_path / "schedule.json").read_bytes()), WorkloadCaps(None, None, None, None)
    # Strict PQX has one rate for a whole stack, so an expert-parallel plan needs a cohort for each expert.
    with pytest.raises(CoverageError, match="split PQX cohort"):
        bind_pqx_problem(schedule, caps)


def test_release_declaration_is_closed():
    spec = json.loads((Path(planner.__file__).parent / "model_profiles/specs/deepseek_v41.json").read_text())["release"]
    assert ReleaseSpec.from_dict(spec).kv_record_bytes == (584, 132)
    for bad in (spec | dict(extra=1), {k: v for k, v in spec.items() if k != "tp_axes"}, spec | dict(tp_axes=dict(w1="diagonal")),
                spec | dict(kv_record_bytes=[584, 0])):
        with pytest.raises(ValueError, match="release"):
            ReleaseSpec.from_dict(bad)


def test_engram_mxfp8_keeps_both_planes_only_for_an_admitted_role(monkeypatch):
    from prismaquant import pqx_runtime, pqx_topology
    from prismaquant.model_profiles.registry import resolve_profile

    release = resolve_profile("deepseek_v41", ["DeepseekV41ForCausalLM"]).release()
    header = {f"layers.{layer}.engram.wkv.{suffix}": dict(shape=shape, dtype=dtype)
              for layer in (1, 14) for suffix, shape, dtype in
              [("weight", [25600, 6144], "F8_E4M3"), ("scale", [800, 192], "F8_E8M0")]}
    sizes = {key: prod(row["shape"]) for key, row in header.items()}
    pairs, _ = source_read_plan.bind_source_scales(header, {"quantization_config": {"weight_block_size": [32, 32]}})
    widened, dropped = pqx_topology.fixed_conversions(sizes, pairs, [])
    assert sum(x for x, _ in pqx_topology.served_fixed_bytes(sizes, header, widened, dropped, release, "tp1").values()) == 629_145_600
    tokens = ["dsv41_native_mx_v1"]
    with pytest.raises(ValueError, match="must_understand"):
        pqx_spec.resolve_cohort_capabilities("extended", tokens)
    contract = SimpleNamespace()
    monkeypatch.setattr(pqx_runtime, "contract_v2", lambda: contract)
    with pytest.raises(ValueError, match="lacks mxfp8"):
        pqx_topology.fixed_conversions(sizes, pairs, tokens)
    contract.DSV41_NATIVE_CONTRACT = dict(schema="vllm_pqx.dsv41_native.v1", capability_token=tokens[0], targets=("sm_121a",),
         routes={"mxfp8_32x32": "native"}, planes={"mxfp8_32x32": ("F8_E4M3[N,K]", "F8_E8M0[N/32,K/32]")})
    conversions = pqx_topology.fixed_conversions(sizes, pairs, tokens)
    for topology, per_rank in [("tp1", 314_880_000), ("tp2", 157_440_000)]:
        held = pqx_topology.served_fixed_bytes(sizes, header, *conversions, release, topology)
        assert sum(n for _, n in held.values()) == per_rank
        assert held["layers.14.engram.wkv.scale"] == (153600, 153600 if topology == "tp1" else 76800)
        assert not pqx_topology.artifact_contract(sizes, *conversions, release, topology)["fixed_tensors"]
