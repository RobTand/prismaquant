"""#6443: packaging groups optional tensors by the config-declared prefixes. One CPU, no tensor data."""
from prismaquant import pact_campaign_package as package


def test_dsv41_vision_prefixes_package_as_the_vision_component(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "_put_shard",
                        lambda root, recipe, name, parts, **kw: recipe.setdefault(name, dict(payload_bytes=8)))
    config = dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], vision_config=dict(depth=1))
    row = (dict(dtype="BF16", shape=[2, 2]), ("model.safetensors", 0, 8))
    shared = dict.fromkeys(("vision.blocks.0.attn.weight", "aligner.proj.weight", "model.norm.weight"), row)
    plan = dict(shared_files={}, fixed_source_bytes={}, optional_params=dict(vision=8, mtp=0), total_unique_params=20)
    residency = dict(vision=dict(bytes=16, sha256="a" * 64))
    shards, components, _ = package._components(5, tmp_path, {}, plan, shared, {}, set(), set(), config, residency, {})
    assert shards.keys() == {"base-fixed.safetensors", "vision-00001.safetensors"}
    assert components["vision"]["shards"] == ["vision-00001.safetensors"] and components["vision"]["params"] == 8
    assert components["base"]["params"] == 12 and not components["mtp"]["shards"]
