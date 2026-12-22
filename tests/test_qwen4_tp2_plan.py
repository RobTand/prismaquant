"""Qwen4 at TP2: the plan states the TP axis of each unit (#5779, Option (c) of RobTand/tessera#2406)."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.lane_eligibility import ServingContext
from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign_io import campaign_json, write
from prismaquant.pact_campaign_plan import activation_k_verdicts, build_campaign_plan, rank_shape
from prismaquant.serving_profile_data import TensorParallelSpec, load_serving_profile_metadata
from prismaquant.tessera_menu import snapshot_rung_admission
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE

CONFIG = campaign_json((Path(__file__).resolve().parents[1] / "configs/pact/qwen4-35b-a3b-tp2.json").read_bytes())
PLACEMENT = load_serving_profile_metadata(CONFIG["serving_profile"]).tensor_parallel
PACT = profile_from_config(dict(architectures=[QWEN4_ARCH])).structure_spec().pact
PLAIN = "TESSERA_E4M3_K1_R1024"
# The TP axis of the vLLM class that Tessera's construction census records for each Qwen4 Linear, and the weight
# shape in Qwen4-35B-A3B. The census is docs/measurements/construction/qwen4-35b-a3b-593d0337.json at the pin.
CENSUS = {
    "self_attn.q_proj": ("column", (8192, 2048)), "self_attn.k_proj": ("column", (512, 2048)),
    "self_attn.v_proj": ("column", (512, 2048)), "self_attn.o_proj": ("row", (2048, 4096)),
    "linear_attn.in_proj_qkv": ("column", (8192, 2048)), "linear_attn.in_proj_z": ("column", (4096, 2048)),
    "linear_attn.in_proj_b": ("column", (32, 2048)), "linear_attn.in_proj_a": ("column", (32, 2048)),
    "linear_attn.out_proj": ("row", (2048, 4096)),
    "ple.key_proj": ("column", (8192, 2048)), "ple.value_proj": ("column", (2048, 2048)),
    "mlp.shared_expert.gate_proj": ("column", (512, 2048)), "mlp.shared_expert.up_proj": ("column", (512, 2048)),
    "mlp.shared_expert.down_proj": ("row", (2048, 512)),
    "mlp.experts.0.gate_proj": ("column", (512, 2048)), "mlp.experts.0.up_proj": ("column", (512, 2048)),
    "mlp.experts.0.down_proj": ("row", (2048, 512)),
}
OUTSIDE_LAYERS = {"lm_head": ("column", (248320, 2048)), "mtp.fc_embedding": ("column", (2048, 2048)),
                  "mtp.fc_hidden": ("column", (2048, 2048)), "mtp.layers.0.self_attn.o_proj": ("row", (2048, 4096))}
REPLICATED = ["model.hyper_connection_mixer.input_mix_weight_down", "model.hyper_connection_mixer.input_mix_weight_up",
              "model.layers.0.attn_hyper_connection.input_mix_weight_up",
              "model.layers.0.mlp_hyper_connection.input_mix_weight_up", "model.layers.0.mlp.shared_expert_gate",
              "model.layers.0.mlp.gate", "model.layers.3.self_attn.indexer.index_qk_proj"]


def halved(shape, axis):
    rows, cols = shape
    return {"column": (rows // 2, cols), "row": (rows, cols // 2), "none": (rows, cols)}[axis]


def declared(unit):
    return any(rule.when.matches(unit) for rule in PLACEMENT.rules)


def test_the_tp2_config_differs_from_the_tp1_config_in_the_world_size_only():
    tp1 = campaign_json((Path(__file__).resolve().parents[1] / "configs/pact/qwen4-35b-a3b.json").read_bytes())
    changed = {"tensor_parallel", "serving_profile", "candidate_formats"}
    assert {k: v for k, v in CONFIG.items() if k not in changed} == {k: v for k, v in tp1.items() if k not in changed}
    assert CONFIG["tensor_parallel"] == PLACEMENT.world_size == 2 and tp1["tensor_parallel"] == 1
    # Contract v89 serves only this family at world size 2.
    menus = CONFIG["candidate_formats"]
    assert {fmt.split("_R")[0] for formats in menus.values() for fmt in formats} == {"TESSERA_E4M3_K1"}
    # No Qwen4 cell attests TP2, so the head has no menu and stays at source precision.
    assert menus.keys() == {"dense", "routed_moe"} and menus["routed_moe"] == [PLAIN] and PLAIN in menus["dense"]
    # Each dense format has qualified Qwen4 cells at TP1 and none at TP2. The plan asks this of a selectable head only.
    # The census image 593d0337 has no routed E4M3 cell, so the routed menu is a serving gap at this pin.
    snapshot = installed_runtime_snapshot()
    for structure, formats in menus.items():
        context = ServingContext("sm_121", structure, "resident", QWEN4_IMAGE, "eager")
        for fmt in formats:
            tp1, tp2 = (snapshot_rung_admission(fmt, snapshot, serving_context=context, tp_degree=n) for n in (1, 2))
            assert tp1.admitted is (structure == "dense") and not tp2.admitted, (fmt, tp1.reason)
            assert not tp1.admitted or (tp2.kind == "world_size" and "do not attest TP2" in tp2.reason), fmt


def test_each_qwen4_linear_has_a_declared_axis_and_a_legal_tp2_candidate():
    units = {"model.layers.0." + role: fact for role, fact in CENSUS.items()} | OUTSIDE_LAYERS
    verdicts = activation_k_verdicts({f for menu in CONFIG["candidate_formats"].values() for f in menu}, {})
    for unit, (axis, shape) in units.items():
        assert declared(unit) and PLACEMENT.kind_for(unit) == axis, unit
        # A row unit takes a K split of the world size; no other unit takes a split.
        assert PACT.tp_splits_for_role(unit.rsplit(".", 1)[-1]) == (2 if axis == "row" else None), unit
        structure = "routed_moe" if ".experts." in unit else "dense"
        legal = []
        for fmt in CONFIG["candidate_formats"][structure]:
            try:
                assert rank_shape(fmt, shape, 2, axis, structure, verdicts=verdicts) == halved(shape, axis), unit
            except ValueError:
                continue
            legal.append(fmt)
        # The T2 operator needs the full logical K, so a row unit keeps the plain rung only.
        assert PLAIN in legal and (axis != "row" or legal == [PLAIN]), (unit, legal)
    assert all(declared(unit) and PLACEMENT.kind_for(unit) == "none" for unit in REPLICATED)
    assert not declared("model.layers.0.unknown_proj") and PLACEMENT.kind_for("model.layers.0.unknown_proj") == "none"


@pytest.fixture
def campaign(tmp_path):
    model = tmp_path / "qwen4"
    text = dict(model_type="qwen4_moe_text", num_hidden_layers=2, num_experts=2, hidden_size=256, vocab_size=512,
                moe_intermediate_size=256, tie_word_embeddings=False)
    write(model, "config.json", codec.encoded(dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe",
                                                 vision_config=dict(model_type="clip_vision_model"), text_config=text)))
    z = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)
    # Each census role at 1/8 of its Qwen4-35B-A3B size, 256 at least: layer 0 is linear, layer 1 is full attention.
    scaled = {role: (rows if rows == 32 else max(rows // 8, 256), max(cols // 8, 256))
              for role, (_, (rows, cols)) in CENSUS.items() if ".experts." not in role}
    tensors = {"model.language_model.embed_tokens.weight": z(512, 256), "model.language_model.norm.weight": z(256),
               "lm_head.weight": z(512, 256)}  # the head has no menu: it stays at source precision
    for layer, attention in enumerate(("linear_attn", "self_attn")):
        prefix = f"model.language_model.layers.{layer}."
        tensors |= {prefix + role + ".weight": z(*shape) for role, shape in scaled.items()
                    if role.startswith((attention, "mlp.") + ("ple.",) * (layer == 0))}
        tensors |= {prefix + "mlp.experts.gate_up_proj": z(2, 512, 256), prefix + "mlp.experts.down_proj": z(2, 256, 256),
                    prefix + "mlp.gate.weight": z(2, 256)}
    save_file(tensors, model / "model.safetensors")
    spec = {k: CONFIG[k] for k in ("lane", "tensor_parallel", "serving_profile", "experts", "engine_options",
                                   "packed_source_layout", "candidate_formats")}
    # No producer writes the rank-local fixed bytes yet: the GB10 phase of #5779 measures them.
    spec |= dict(model=str(model), environment=dict(serving=dict(image=QWEN4_IMAGE)),
                 fixed_resident_by_rank=write(tmp_path, "resident.json", b"[0,0]"))
    return spec, scaled


def planned(spec, tmp_path, name):
    build_campaign_plan(spec, tmp_path, tmp_path / name)
    return campaign_json((tmp_path / name / "plan_inputs.json").read_bytes())


def test_the_tp2_plan_states_the_axis_and_the_rank_shape_of_each_unit(tmp_path, campaign):
    spec, scaled = campaign
    plan = planned(spec, tmp_path, "tp2")
    axes, shapes = plan["tp_axes"], plan["rank_shapes"]
    assert axes.keys() == shapes.keys() == plan["source_keys"].keys() | plan["expert_units"].keys()
    roles = {re.sub(r"^model\.layers\.\d+\.", "", unit) for unit in plan["source_keys"]}
    assert roles == scaled.keys()
    for unit, axis in axes.items():
        role = re.sub(r"^model\.layers\.\d+\.", "", unit)
        if expert := plan["expert_units"].get(unit):
            role, source = re.sub(r"experts\.\d+", "experts.0", role), (expert["rows"], expert["cols"])
        else:
            source = scaled[role]
        assert declared(unit) and axis == CENSUS[role][0], unit
        assert tuple(shapes[unit]) == halved(source, axis), unit
        assert PACT.tp_splits_for_role(unit.rsplit(".", 1)[-1]) == (2 if axis == "row" else None), unit
    assert set(axes.values()) == {"column", "row"} and len(plan["expert_units"]) == 12
    assert plan["pact"]["tp_splits"] == [["o_proj", 2], ["out_proj", 2], ["down_proj", 2]]


def test_the_tp1_plan_states_no_axis_and_the_tp2_plan_refuses_a_different_world_or_split(tmp_path, monkeypatch, campaign):
    spec, _ = campaign
    tp1 = planned(spec | dict(tensor_parallel=1), tmp_path, "tp1")
    assert tp1["tensor_parallel"] == 1 and tp1["rank_shapes"] == {} and not tp1.keys() & {"tp_axes", "tp_activation_k"}
    with pytest.raises(ValueError, match="serving profile and campaign world sizes differ"):
        planned(spec | dict(serving_profile="tessera_research_sm121"), tmp_path, "world")
    # Contract v89 has Qwen4 cells for TP1 only, so a selectable head is refused at TP2.
    menus = spec["candidate_formats"]
    with pytest.raises(ValueError, match="no producer-supported head candidate.*do not attest TP2"):
        planned(spec | dict(candidate_formats=menus | dict(lm_head=menus["dense"])), tmp_path, "head")
    # A profile that cuts every unit on its rows disagrees with the K split of the Qwen4 row owners.
    columns = TensorParallelSpec.from_dict(dict(world_size=2, rules=[dict(kind="column", when={"regex": "."})]))
    monkeypatch.setattr("prismaquant.serving_profile_data.load_serving_profile_metadata",
                        lambda _: SimpleNamespace(tensor_parallel=columns))
    with pytest.raises(ValueError, match="PACT/serving K split differs"):
        planned(spec, tmp_path, "split")
