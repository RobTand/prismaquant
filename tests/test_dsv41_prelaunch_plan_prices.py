"""A14 (#6443): plans keep profile passthrough at source, prices bind expert-parallel world ranks.

One CPU worker, sparse safetensors headers, under 1 GiB of RAM.
"""
import json
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_campaign_plan import campaign_plan_documents
from prismaquant.pact_campaign_prices import price_tp_degree

LAYERS, EXPERTS = 3, 4
MENU = ["EXL3_K2"]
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
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(rows, "model.safetensors")}))


def _kimi(root, extra=None):
    """Layer 0 is dense; layers 1 and 2 are routed. Every Linear is 256 x 256."""
    config = dict(model_type="kimi_k2", architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=LAYERS,
                  num_nextn_predict_layers=0, first_k_dense_replace=1, hidden_size=256, vocab_size=256,
                  moe_intermediate_size=256, n_routed_experts=EXPERTS, n_shared_experts=1,
                  quantization_config=FP8_CONFIG)
    (root / "config.json").write_text(json.dumps(config))
    weights = []
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        names = [f"self_attn.{role}" for role in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")]
        owners = [""]
        if layer:
            names.append("mlp.gate")
            owners = ["shared_experts.", *(f"experts.{i}." for i in range(EXPERTS))]
        names += [f"mlp.{owner}{role}_proj" for owner in owners for role in ("gate", "up", "down")]
        weights.extend(prefix + name + ".weight" for name in names)
    write_fp8_checkpoint(root, weights, extra)
    return config


def _documents(root):
    return campaign_plan_documents(dict(model=".", lane="pqx", tensor_parallel=1,
                                        candidate_formats=dict(dense=MENU, routed_moe=MENU)), root)


def test_profile_passthrough_prefixes_keep_tensors_at_source(tmp_path, monkeypatch):
    from prismaquant.model_profiles import detect_profile

    kv_b = [f"model.layers.{i}.self_attn.kv_b_proj.weight" for i in range(LAYERS)]
    # Each kv_b weight has a source .scale sibling, as the DeepSeek-V4.1 FP8 checkpoint does.
    scales = {name.removesuffix("weight") + "scale": ("F32", [2, 2], 4) for name in kv_b}
    config = _kimi(tmp_path, scales)
    plan, _ = _documents(tmp_path)
    assert not set(kv_b) & plan["fixed_source_bytes"].keys()
    experts = {f"model.layers.2.mlp.experts.{e}.{r}_proj.weight" for e in range(EXPERTS) for r in ("gate", "up", "down")}
    assert set(kv_b) <= set(plan["source_keys"].values()) and "model.layers.2.mlp.experts" in plan["stacks"]

    # The profile expands {layer} with the layer count of the config that the plan detected it from.
    profile = type(detect_profile(str(tmp_path), config=config))
    spec = profile.structure_spec
    prefixes = ("model.layers.{layer}.self_attn.kv_b_proj.", "model.layers.2.mlp.experts.")
    monkeypatch.setattr(profile, "structure_spec", lambda self: replace(spec(self), passthrough_prefixes=prefixes))
    kept, topology = _documents(tmp_path)
    members = {m for block in topology["blocks"] for m in block["members"]}
    sources = set(kept["source_keys"].values()) | {unit["tensor"] for unit in kept["expert_units"].values()}
    assert {name: kept["passthrough"].get(name) for name in kv_b} == dict.fromkeys(kv_b, "PASSTHROUGH")
    assert not (set(kv_b) | experts) & sources and not any("kv_b_proj" in m for m in members)
    assert (set(kv_b) | experts) <= kept["fixed_source_bytes"].keys()
    assert {name: kept["fixed_source_bytes"][name] for name in scales} == dict.fromkeys(scales, 16)
    assert set(kept["stacks"]) == {"model.layers.1.mlp.experts"}
    assert plan["quantizable_params"] - kept["quantizable_params"] == (LAYERS + 3 * EXPERTS) * SIZE
    assert {block["layer_index"] for block in topology["blocks"]} == set(range(LAYERS))


def test_profile_passthrough_prefix_keeps_a_packed_stack_at_source(tmp_path, monkeypatch):
    """One CPU, 256 MiB. Qwen4 packs the experts of each layer into two stacked tensors."""
    import torch
    from safetensors.torch import save_file
    from prismaquant.model_profiles import detect_profile
    from tests.pact_v2_fixtures import QWEN4_ARCH

    config = dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", text_config=dict(
        model_type="qwen4_moe_text", num_hidden_layers=2, hidden_size=256, num_experts=2, moe_intermediate_size=768,
        mtp_num_hidden_layers=1, tie_word_embeddings=False))
    (tmp_path / "config.json").write_text(json.dumps(config))
    dense = "model.language_model.layers.0.self_attn.o_proj.weight"
    # Layer 1 keeps a quantizable dense Linear, so it keeps a block when its expert stack stays at source.
    tensors = {f"model.language_model.layers.{i}.self_attn.o_proj.weight": torch.zeros(256, 256, dtype=torch.bfloat16)
               for i in range(2)}
    for prefix in ("model.language_model.layers.0", "model.language_model.layers.1", "mtp.layers.0"):
        tensors[prefix + ".mlp.experts.gate_up_proj"] = torch.zeros(2, 1536, 256, dtype=torch.bfloat16)
        tensors[prefix + ".mlp.experts.down_proj"] = torch.zeros(2, 256, 768, dtype=torch.bfloat16)
    save_file(tensors, tmp_path / "model.safetensors")
    spec = dict(model=".", lane="pqx", tensor_parallel=1, packed_source_layout="out_first_chunked",
                candidate_formats=dict(dense=MENU, routed_moe=MENU))
    plan, _ = campaign_plan_documents(spec, tmp_path)
    assert plan["source_keys"]["model.layers.0.self_attn.o_proj"] == dense
    assert all(name in plan["fixed_source_bytes"] for name in tensors if name.startswith("mtp."))
    assert sorted(s["layer"] for s in plan["stacks"].values()) == [0, 1]

    profile = type(detect_profile(str(tmp_path), config=config))
    declared = profile.structure_spec
    stack = "model.language_model.layers.1.mlp.experts."
    monkeypatch.setattr(profile, "structure_spec", lambda self: replace(
        declared(self), passthrough_prefixes=(*declared(self).passthrough_prefixes, stack)))
    kept, _ = campaign_plan_documents(spec, tmp_path)
    packed = {stack + "gate_up_proj", stack + "down_proj"}
    assert [s["layer"] for s in kept["stacks"].values()] == [0]
    assert packed <= kept["fixed_source_bytes"].keys()
    assert not any(unit["tensor"].startswith(stack) for unit in kept["expert_units"].values())
    assert plan["quantizable_params"] - kept["quantizable_params"] == 2 * (1536 + 768) * 256
    del tensors[stack + "down_proj"]
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"incomplete PQX stack model\.layers\.1\.mlp\.experts"):
        campaign_plan_documents(spec, tmp_path)


def test_plan_reads_config_components_and_reference_digests(tmp_path, monkeypatch):
    from prismaquant import model_structure_metadata, pact_campaign_roles

    config = _kimi(tmp_path, {"vision.proj.weight": ("BF16", [16, 32], 2)})
    sources = {"inference/model.py": b"model\n", "inference/kernel.py": b"kernel\n"}
    (tmp_path / "inference").mkdir()
    for name, data in sources.items():
        (tmp_path / name).write_bytes(data)
    plan, _ = _documents(tmp_path)
    assert plan["optional_params"]["vision"] == 0 and "reference_impl_files" not in plan

    seen = []

    def declared(read, **fields):
        def capabilities(document):
            seen.append(document)
            return replace(read(document), **fields)
        return capabilities
    monkeypatch.setattr(pact_campaign_roles, "checkpoint_capabilities", declared(
        pact_campaign_roles.checkpoint_capabilities, optional_components=(("vision", ("vision.",)), ("mtp", ("mtp.",)))))
    monkeypatch.setattr(model_structure_metadata, "checkpoint_capabilities", declared(
        model_structure_metadata.checkpoint_capabilities, reference_impl_files=tuple(sources)))
    plan, _ = _documents(tmp_path)
    assert config in seen
    assert plan["optional_params"] == {"vision": 16 * 32, "mtp": 0}
    assert plan["reference_impl_files"] == {name: bytes_sha256hex(data) for name, data in sources.items()}
    (tmp_path / "inference/kernel.py").unlink()
    with pytest.raises(FileNotFoundError, match=r"kernel\.py"):
        _documents(tmp_path)


@pytest.mark.parametrize(("tp", "ep", "fixture", "world"), [(1, 1, False, 1), (2, 1, False, 2), (2, 2, False, 4),
                                                            (1, 2, True, 1)])
def test_price_tp_degree_slices_by_tensor_parallel_only(tp, ep, fixture, world):
    scope = SimpleNamespace(tensor_parallel=world, rank_ownership=tuple(f"rank{r}" for r in range(world)),
                            checkpoint_kind="operator_fixture" if fixture else "checkpoint",
                            structure="dense" if fixture else "routed_moe")
    plan = dict(tensor_parallel=tp, expert_parallel=ep, stacks={} if fixture else {"experts": {}})
    protocol = {"parallelism": dict(tp_size=tp, ep_size=ep, world_size=world)} if world > tp else {}
    assert price_tp_degree(plan, scope, protocol) == tp
    with pytest.raises(ValueError, match="receipt rank count"):
        price_tp_degree(plan, SimpleNamespace(**{**vars(scope), "tensor_parallel": world + 1}), protocol)
    # Supplied dimensions must agree with the plan, also when the world is TP only.
    with pytest.raises(ValueError, match="price parallelism differs"):
        price_tp_degree(plan, scope, {"parallelism": dict(tp_size=tp, ep_size=ep + 1, world_size=world)})


def test_tp_only_prices_refuse_contradictory_parallelism_and_rank_order():
    scope = SimpleNamespace(tensor_parallel=2, rank_ownership=("rank0", "rank1"), checkpoint_kind="checkpoint",
                            structure="routed_moe")
    plan = dict(tensor_parallel=2, expert_parallel=1, stacks={"experts": {}})
    for protocol in ({}, {"parallelism": dict(tp_size=2, ep_size=1, world_size=2)}):
        assert price_tp_degree(plan, scope, protocol) == 2
    with pytest.raises(ValueError, match="price parallelism differs"):
        price_tp_degree(plan, scope, {"parallelism": dict(tp_size=1, ep_size=2, world_size=2)})
    with pytest.raises(ValueError, match="price parallelism differs"):
        price_tp_degree(plan, SimpleNamespace(**{**vars(scope), "rank_ownership": ("rank1", "rank0")}), {})


def test_tp2_ep2_world_ranks_reuse_the_tp_shards():
    """World rank r prices the TP shard r % tp, as the producer assigns tp_rank."""
    from prismaquant.pact_embedding import world_shards
    from prismaquant.pact_campaign_ranks import producer_parallelism

    plan = dict(tensor_parallel=2, expert_parallel=2, stacks={"experts": dict(experts=4)})
    scope = SimpleNamespace(tensor_parallel=4, rank_ownership=tuple(f"rank{r}" for r in range(4)),
                            checkpoint_kind="checkpoint", structure="routed_moe")
    tp = price_tp_degree(plan, scope, {"parallelism": dict(tp_size=2, ep_size=2, world_size=4)})
    ranks = producer_parallelism(plan, [{}] * 4)["ranks"]
    assert world_shards(tuple(range(tp)), 4) == tuple(row["tp_rank"] for row in ranks) == (0, 1, 0, 1)
    assert world_shards((7, 9), 4) == (7, 9, 7, 9)
    assert [row["local_expert_ids"]["experts"] for row in ranks] == [[0, 1], [0, 1], [2, 3], [2, 3]]
