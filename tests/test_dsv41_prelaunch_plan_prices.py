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

SIZE = 256 * 256
LAYERS, EXPERTS = 3, 4
MENU = ["TESSERA_E2M1_K2_R896"]


def _kimi(root, extra=None):
    """Layer 0 is dense; layers 1 and 2 are routed. Every Linear is 256 x 256."""
    config = dict(model_type="kimi_k2", architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=LAYERS,
                  num_nextn_predict_layers=0, first_k_dense_replace=1, hidden_size=256, vocab_size=256,
                  moe_intermediate_size=256, n_routed_experts=EXPERTS, n_shared_experts=1)
    (root / "config.json").write_text(json.dumps(config))
    rows = {}
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        names = [f"self_attn.{role}" for role in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")]
        owners = [""]
        if layer:
            names.append("mlp.gate")
            owners = ["shared_experts.", *(f"experts.{i}." for i in range(EXPERTS))]
        names += [f"mlp.{owner}{role}_proj" for owner in owners for role in ("gate", "up", "down")]
        rows.update({prefix + name + ".weight": ("F8_E4M3", [256, 256], 1) for name in names})
    rows.update(extra or {})
    header, offset = {}, 0
    for name, (dtype, shape, width) in rows.items():
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + shape[0] * shape[1] * width])
        offset = header[name]["data_offsets"][1]
    raw = json.dumps(header).encode()
    with (root / "model.safetensors").open("wb") as shard:
        shard.write(struct.pack("<Q", len(raw)) + raw)
        shard.truncate(shard.tell() + offset)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(rows, "model.safetensors")}))
    return config


def _documents(root):
    return campaign_plan_documents(dict(model=".", lane="tessera", tensor_parallel=1,
                                        candidate_formats=dict(dense=MENU, routed_moe=MENU)), root)


def test_profile_passthrough_prefixes_keep_tensors_at_source(tmp_path, monkeypatch):
    from prismaquant.model_profiles import detect_profile

    config = _kimi(tmp_path)
    plan, _ = _documents(tmp_path)
    kv_b = [f"model.layers.{i}.self_attn.kv_b_proj.weight" for i in range(LAYERS)]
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
    assert set(kept["stacks"]) == {"model.layers.1.mlp.experts"}
    assert plan["quantizable_params"] - kept["quantizable_params"] == (LAYERS + 3 * EXPERTS) * SIZE
    assert {block["layer_index"] for block in topology["blocks"]} == set(range(LAYERS))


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
