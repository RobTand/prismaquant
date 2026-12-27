"""Check Day-0 intake and PACT plans with sparse DeepSeek-V3 and Kimi-K2 checkpoints."""
import json
import struct

import pytest

from prismaquant.day0_model_intake import inspect_checkpoint
from prismaquant.pact_campaign_plan import build_campaign_plan


SIZE = 256 * 256
FP8_CONFIG = dict(quant_method="fp8", fmt="e4m3", weight_block_size=[128, 128])


def write_fp8_checkpoint(root, names, extra=None):
    """Pair each 256 x 256 weight with a 2 x 2 scale grid in a sparse shard."""
    rows = dict(extra or {})
    for name in names:
        rows[name] = ("F8_E4M3", [256, 256], 1)
        if name.removesuffix("weight") + "scale" not in rows:
            rows[name + "_scale_inv"] = ("F32", [2, 2], 4)
    header, offset = {}, 0
    for name, (dtype, shape, width) in rows.items():
        end = offset + shape[0] * shape[1] * width
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    with (root / "model.safetensors").open("wb") as shard:
        shard.write(struct.pack("<Q", len(raw)) + raw)
        shard.truncate(shard.tell() + offset)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(rows, "model.safetensors")}))


def _plan(tmp_path, names, extra=None):
    write_fp8_checkpoint(tmp_path, names, extra)
    menu = ["EXL3_K2"]
    build_campaign_plan(dict(model=".", lane="pqx", tensor_parallel=1,
                             candidate_formats=dict(dense=menu, routed_moe=menu)), tmp_path, tmp_path)


@pytest.mark.parametrize("model_type,dense,experts,units,depth", [
    ("deepseek_v3", 3, 256, 44544, 1), ("kimi_k2", 1, 384, 69120, 0),
])
def test_mla_campaign_topology(tmp_path, model_type, dense, experts, units, depth):
    """One CPU worker reads headers for at most 70,000 weights. The payload is sparse."""
    config = dict(model_type=model_type, architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=61,
                  num_nextn_predict_layers=depth, first_k_dense_replace=dense,
                  hidden_size=256, vocab_size=256, moe_intermediate_size=256,
                  n_routed_experts=experts, n_shared_experts=1, quantization_config=FP8_CONFIG)
    (tmp_path / "config.json").write_text(json.dumps(config))
    names = []
    mla = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
    for layer in range(61 + depth):
        prefix = f"model.layers.{layer}."
        names.extend(prefix + f"self_attn.{role}.weight" for role in mla)
        owners = [""]
        if layer >= dense:
            names.append(prefix + "mlp.gate.weight")
            owners = ["shared_experts.", *(f"experts.{i}." for i in range(experts))]
        names.extend(prefix + f"mlp.{owner}{role}_proj.weight" for owner in owners for role in ("gate", "up", "down"))
    if depth:
        names += ["model.layers.61.eh_proj.weight", "model.layers.61.shared_head.head.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(names, "model.safetensors")}))
    draft, report = inspect_checkpoint(tmp_path, metadata_only=True)
    assert report["profile_registered"] and report["profile"] == model_type
    assert report["dimensions"]["layers"] == 61 and draft["pact"]["dense_layer_end"] == dense
    assert report["layer_indices"]["body"] == {"model.layers": list(range(61))}
    assert report["layer_indices"]["draft"] == ({"model.layers": [61]} if depth else {})
    assert not report["native_serving_qualified"] and not draft["supported_lanes"]

    _plan(tmp_path, names)
    plan = json.loads((tmp_path / "plan_inputs.json").read_bytes())
    blocks = json.loads((tmp_path / "topology.json").read_bytes())["blocks"]
    assert plan["profile"] == model_type and plan["pact"]["dense_layer_end"] == dense
    assert {b["layer_index"] for b in blocks} == set(range(61))
    assert {k: row["experts"] for k, row in plan["stacks"].items()} == {
        f"model.layers.{i}.mlp.experts": experts for i in range(dense, 61)}
    assert len(plan["expert_units"]) == units
    assert plan["source_scales"] == {name: name + ".weight_scale_inv" for name in plan["units"]}
    members = {b["module"]: b["members"] for b in blocks}
    attn = "model.layers.60.self_attn."
    for role in mla:
        assert members[attn + role] == [attn + role]
    for mlp in ("model.layers.0.mlp.", "model.layers.60.mlp.shared_experts."):
        for role in ("gate_proj", "up_proj", "down_proj"):
            assert members[mlp + role] == [mlp + role]
    assert "model.layers.60.mlp.gate" not in members
    assert "model.layers.60.mlp.gate.weight" in plan["fixed_source_bytes"]
    assert "mtp_plan" not in plan
    assert plan["optional_params"]["mtp"] == (779 * SIZE if depth else 0)
    if depth:
        assert plan["passthrough"]["model.layers.61.eh_proj.weight"] == "PASSTHROUGH"
        assert plan["fixed_source_bytes"]["model.layers.61.mlp.experts.255.down_proj.weight"] == SIZE


def test_missing_appended_draft_refused(tmp_path):
    config = dict(model_type="deepseek_v3", architectures=["DeepseekV3ForCausalLM"],
                  num_hidden_layers=61, num_nextn_predict_layers=1, first_k_dense_replace=3, quantization_config=FP8_CONFIG)
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="missing appended MTP layer"):
        _plan(tmp_path, ["model.layers.0.self_attn.o_proj.weight"],
              {"model.layers.61.eh_proj.weight_scale_inv": ("F32", [2, 2], 4)})
