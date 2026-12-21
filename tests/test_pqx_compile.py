"""Native pqx-1.0 emission, fail-closed validation and the provenance scan (T-WIRE-1..3, R1 P0-01, P1-11/12/14).

These tests need no serving stack. ``test_pqx_vllm_pqx_contract.py`` loads the same releases through the pinned
vllm-pqx reader and round-trips the frozen Zstd sidecar."""
import copy
import json
from dataclasses import asdict, replace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.atgq_spec import MARKER, leaf_descriptor, validate_pqx_1_0
from prismaquant.exl3_cache import Exl3Cache
from prismaquant.exl3_compile import (PqxLeaf, compile_pqx_checkpoint, compile_pqx_release, pqx_leaf,
                                      read_checkpoint_headers, scan_provenance, tensor_sha256)
from prismaquant.exl3_pool import CacheKey
from prismaquant.exl3_spec import MUL1_MULTIPLIER, read_exl3_sidecar, validate_strict_exllamav3_1_7

GEN = torch.Generator().manual_seed(17)
Q, K, V = (f"model.layers.0.self_attn.{p}_proj" for p in "qkv")
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32,
          "_name_or_path": "/srv/models/source"}
PRIVATE = dict(fit_ids_sha256="f1" * 32, theta_sha256="7e" * 32, b2_z="b2z-d41d8cd9", encoder_version="enc-0.9.7",
               calibration_path="/data/cal/wikitext-fit", hostname="worker-node-3")


def _pinned(descriptor, tensors, params):
    return PqxLeaf(descriptor, tensors, {k: tensor_sha256(t) for k, t in tensors.items()}, params)


def atgq(rate, k=32, n=16, dtype=torch.float16):
    tensors = {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (k // 16, n // 16, int(16 * rate)), generator=GEN,
                                            dtype=torch.int16),
               "atgq1": torch.tensor(MARKER, dtype=torch.int32),
               "su": (torch.rand(k, generator=GEN) + 0.5).to(dtype), "sv": (torch.rand(n, generator=GEN) + 0.5).to(dtype)}
    return _pinned(leaf_descriptor(rate, "bf16" if dtype == torch.bfloat16 else "fp16"), tensors, k * n)


def rtq1(k=32, n=16):
    key = CacheKey("v", 4.5, "mul1", "s", "c", "v1", 0.0, 0, "refit", "ieee_fp32", quant_format="exl3_ext")
    tensors = {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (8, 8, 72), generator=GEN, dtype=torch.int16),
               "suh": torch.ones(128, dtype=torch.float16), "svh": torch.ones(128, dtype=torch.float16),
               "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32, dtype=torch.int32)}
    return pqx_leaf(key, tensors, {s: tensor_sha256(t) for s, t in tensors.items()}, k * n)


def release(tmp_path, leaves, **kwargs):
    """The gate venv has no zstd codec, so these releases use the gzip sidecar; the vllm-pqx lane checks Zstd."""
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, private=PRIVATE,
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)},
                        **dict(dict(sidecar_compression="gzip"), **kwargs))
    cfg = json.loads((out / "config.json").read_text())
    shards, markers, starts, _ = read_checkpoint_headers(out)
    return out, cfg, read_exl3_sidecar(out), shards, markers, starts


def test_pure_atgq1_release_matches_the_wire_contract(tmp_path):
    """T-WIRE-1: summary, physical headers, marker bytes, the derived token union and an explicit plain owner."""
    out, cfg, sidecar, shards, markers, starts = release(tmp_path, {Q: atgq(4.5), K: atgq(2)})
    summary = cfg["quantization_config"]
    assert {k: summary[k] for k in ("quant_method", "format_version", "compat_profile", "codebook", "must_understand")} == dict(
        quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", codebook="atgq1_cubic",
        must_understand=["atgq1", "custom_rotation"])
    assert summary["bits"] == 8 * (2 * 1 * 72 * 2 + 96 + 2 * 1 * 32 * 2 + 96) / (2 * 512)
    assert sidecar["leaf_defaults"]["quant_format"] == "atgq1" and sidecar["leaf_overrides"]["model.norm"] == {
        "quant_format": "bf16"}
    assert "_name_or_path" not in cfg and (out / "quantization_config.json.gz").exists()
    tensors = shards["model.safetensors"]["tensors"]
    assert (tensors[f"{Q}.ext.trellis"]["dtype"], tensors[f"{Q}.ext.trellis"]["shape"]) == ("I16", [2, 1, 72])
    assert not {f"{Q}.mul1", f"{Q}.trellis", f"{Q}.suh", f"{Q}.svh"} & tensors.keys()
    raw = (out / "model.safetensors").read_bytes()
    begin = starts["model.safetensors"] + tensors[f"{Q}.atgq1"]["data_offsets"][0]
    assert raw[begin:begin + 4] == bytes([0x41, 0x54, 0x47, 0x31]) == markers[f"{Q}.atgq1"]
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["atgq1", "custom_rotation"]


def test_hybrid_bf16_scale_and_bf16_leaf_releases_derive_their_tokens(tmp_path):
    bf16_leaf = _pinned(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    leaves = {Q: atgq(4.5, dtype=torch.bfloat16), V: rtq1(), K: bf16_leaf}
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, leaves)
    summary = cfg["quantization_config"]
    assert summary["codebook"] == "mul1" and sidecar["leaf_overrides"][V]["mul1_multiplier"] == MUL1_MULTIPLIER
    assert summary["must_understand"] == sorted({"atgq1", "custom_rotation", "bf16_scales", "rtq1", "extended_half_rates"})
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == summary["must_understand"]


def test_passthrough_cannot_replace_a_selected_plane(tmp_path):
    """P0-01: a same-shaped passthrough ``.sv`` or ``.ext.trellis`` with other bytes is refused; nothing publishes."""
    leaf = atgq(4)
    for name, tensor in ((f"{Q}.sv", leaf.tensors["sv"] + 1), (f"{Q}.ext.trellis", leaf.tensors["ext.trellis"] ^ 1),
                         (f"{Q}.bias", torch.zeros(16, dtype=torch.float16))):
        with pytest.raises(ValueError, match="duplicate physical tensor"):
            compile_pqx_release(tmp_path / "out", {Q: leaf}, config=CONFIG, private=PRIVATE, passthrough={name: tensor},
                                sidecar_compression="gzip")
        assert not (tmp_path / "out").exists() and not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_a_plane_that_differs_from_its_pin_is_refused(tmp_path):
    leaf = atgq(4)
    swapped = replace(leaf, tensors=dict(leaf.tensors, sv=leaf.tensors["sv"] * 2))
    with pytest.raises(ValueError, match="differs from its selected pin"):
        compile_pqx_release(tmp_path / "out", {Q: swapped}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
    assert not (tmp_path / "out").exists()


def test_legacy_readers_relabels_and_extra_planes_fail_closed(tmp_path):
    """T-WIRE-2 and P1-12: strict reader, relabel, marker, extra plane, unknown descriptor field and token checks."""
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, {Q: atgq(4), V: rtq1()})
    with pytest.raises(ValueError, match="format or profile"):  # quant_method pqx, compat_profile pqx-1.0
        validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, dict(expected_leaves={}))
    relabeled = copy.deepcopy(sidecar)
    relabeled.setdefault("leaf_overrides", {})[Q] = dict(rtq1().descriptor)
    with pytest.raises(ValueError, match="legacy tensor set"):
        validate_pqx_1_0(cfg, relabeled, shards, markers)
    with pytest.raises(ValueError, match="marker"):
        validate_pqx_1_0(cfg, sidecar, shards, markers | {f"{Q}.atgq1": MUL1_MULTIPLIER.to_bytes(4, "little")})
    for extra_key, header in ((f"{V}.su", dict(dtype="F16", shape=[128])), (f"{Q}.svh", dict(dtype="F16", shape=[16])),
                              ("model.norm.scale", dict(dtype="F32", shape=[32]))):
        extra = copy.deepcopy(shards)
        extra["model.safetensors"]["tensors"][extra_key] = dict(header, data_offsets=[0, 2])
        with pytest.raises(ValueError):
            validate_pqx_1_0(cfg, sidecar, extra, markers)
    noisy = copy.deepcopy(sidecar)
    noisy["leaf_overrides"]["model.norm"] = dict(quant_format="bf16", note="x")
    with pytest.raises(ValueError, match="descriptor"):
        validate_pqx_1_0(cfg, noisy, shards, markers)
    for change in (dict(codebook="atgq1_cubic"), dict(must_understand=["rtq1", "extended_half_rates"]),
                   dict(must_understand=sorted(cfg["quantization_config"]["must_understand"] + ["made_up"]))):
        bad = copy.deepcopy(cfg)
        bad["quantization_config"].update(change)
        with pytest.raises(ValueError):
            validate_pqx_1_0(bad, {**sidecar, **change}, shards, markers)


def test_mixed_rate_legacy_cohort_requires_the_extended_suffix(tmp_path):
    def mul1(rate, suffix):
        key = CacheKey("e", rate, "mul1", "s", "c", "v1", 0.0, 0, "refit", "ieee_fp32")
        tensors = {suffix: torch.zeros(8, 8, 16 * rate, dtype=torch.int16), "suh": torch.ones(128, dtype=torch.float16),
                   "svh": torch.ones(128, dtype=torch.float16), "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32,
                                                                                    dtype=torch.int32)}
        return pqx_leaf(key, tensors, {s: tensor_sha256(t) for s, t in tensors.items()}, 128 * 128)

    experts = "model.layers.0.mlp.experts"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    good = {f"{experts}.0.down_proj": mul1(3, "ext.trellis"), f"{experts}.1.down_proj": mul1(4, "ext.trellis")}
    _, cfg, sidecar, shards, markers, _ = release(tmp_path / "a", good)
    assert "per_expert_mixed_k" in cfg["quantization_config"]["must_understand"]
    with pytest.raises(ValueError, match="mixed-rate cohort requires .ext.trellis"):
        release(tmp_path / "b", {f"{experts}.0.down_proj": mul1(3, "trellis"), f"{experts}.1.down_proj": mul1(4, "trellis")})


SURFACES = {
    "config value": dict(config=CONFIG | {"note": "trained on worker-node-3"}),
    "config key": dict(config=CONFIG | {"theta_sha256": "0" * 64}),
    "config digest value": dict(config=CONFIG | {"lineage": "7e" * 32}),
    "tensor name": dict(passthrough={"enc-0.9.7.weight": torch.ones(4, dtype=torch.bfloat16)}),
    "ipv4": dict(config=CONFIG | {"mirror": "10.0.0.7"}),
    "path": dict(config=CONFIG | {"cache": "/data/cal/wikitext-fit"}),
}


@pytest.mark.parametrize("surface", list(SURFACES))
def test_provenance_scan_refuses_private_identifiers_on_every_surface(tmp_path, surface):
    """T-WIRE-3 and P1-14: injected private values on each metadata surface; refusal publishes nothing."""
    kwargs = dict(config=CONFIG, passthrough={}) | SURFACES[surface]
    with pytest.raises(ValueError, match="provenance"):
        compile_pqx_release(tmp_path / "out", {Q: atgq(4)}, private=PRIVATE, sidecar_compression="gzip", **kwargs)
    assert not (tmp_path / "out").exists()


def test_descriptor_fields_outside_the_allowlist_never_reach_the_sidecar(tmp_path):
    leaf = atgq(4)
    with pytest.raises(ValueError, match="allowlist"):
        compile_pqx_release(tmp_path / "out", {Q: replace(leaf, descriptor=dict(leaf.descriptor, encoder="enc"))},
                            config=CONFIG, private=PRIVATE, sidecar_compression="gzip")
    with pytest.raises(ValueError, match="private identifiers"):
        compile_pqx_release(tmp_path / "out", {Q: leaf}, config=CONFIG, private={}, sidecar_compression="gzip")


def test_clean_release_passes_the_scan_and_refuses_an_existing_directory(tmp_path):
    out, *_ = release(tmp_path, {Q: atgq(4)})
    scan_provenance(out, PRIVATE)
    with pytest.raises(FileExistsError):
        compile_pqx_release(out, {Q: atgq(4)}, config=CONFIG, private=PRIVATE, sidecar_compression="gzip")


def test_sharded_release_writes_an_index_and_validates(tmp_path):
    leaves = {f"model.layers.{i}.mlp.down_proj": atgq(4, k=256, n=256) for i in range(3)}
    out, cfg, sidecar, shards, markers, _ = release(tmp_path, leaves, shard_size_mb=0)
    assert len(shards) >= 3 and (out / "model.safetensors.index.json").exists()
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {k for s in shards.values() for k in s["tensors"]}
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["atgq1", "custom_rotation"]


def test_source_checkpoint_compiles_a_pool_allocation_with_pinned_planes(tmp_path):
    """P1-11: the source-to-release path reads the winning pool entry, pins it, passes plain tensors and copies
    assets. A BF16 leaf counts in the quantizable population."""
    src = tmp_path / "src"
    src.mkdir()
    weights = {Q + ".weight": torch.randn(16, 32, generator=GEN).bfloat16(), K + ".weight": torch.randn(16, 32).bfloat16(),
               "model.norm.weight": torch.ones(32, dtype=torch.bfloat16)}
    save_file(weights, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    (src / "tokenizer.json").write_text("{}")
    leaf = atgq(4)
    key = CacheKey(Q, 4, "atgq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32",
                   quant_format="atgq1", scale_fit="kl_kfac_full")
    pool = tmp_path / "pool"
    cache = Exl3Cache(pool)
    cache.put_tensors(key, leaf.tensors)
    allocation = {Q: dict(format="ATGQ1_KA4_M0000", cache_key=asdict(key), size=cache.get(key)["size"]),
                  K: dict(format="BF16")}
    result = compile_pqx_checkpoint(src, pool, allocation, tmp_path / "out", private=PRIVATE, sidecar_compression="gzip")
    out = tmp_path / "out"
    shards, markers, starts, _ = read_checkpoint_headers(out)
    tensors = shards["model.safetensors"]["tensors"]
    raw = (out / "model.safetensors").read_bytes()
    for suffix in ("ext.trellis", "su", "sv"):
        begin, end = tensors[f"{Q}.{suffix}"]["data_offsets"]
        assert raw[starts["model.safetensors"] + begin:starts["model.safetensors"] + end] == leaf.tensors[suffix].numpy().tobytes()
    assert (out / "tokenizer.json").exists() and result["summary"]["bits"] == 8 * (2 * 64 * 2 + 96 + 16 * 32 * 2) / (2 * 512)
    cfg, sidecar = json.loads((out / "config.json").read_text()), read_exl3_sidecar(out)
    assert sidecar.get("leaf_overrides", {}).get(K, sidecar["leaf_defaults"]) == {"quant_format": "bf16"}
    assert validate_pqx_1_0(cfg, sidecar, shards, markers)
    with pytest.raises(ValueError, match="encoded producer"):
        compile_pqx_checkpoint(src, pool, {K: dict(format="FP8_E4M3")}, tmp_path / "native", private=PRIVATE,
                               sidecar_compression="gzip")


def test_strict_legacy_reader_accepts_its_control_and_refuses_a_pqx_release(tmp_path):
    """T-WIRE-2 control: the same strict reader accepts a known-good legacy case."""
    from tests.test_exl3_spec import checkpoint

    assert validate_strict_exllamav3_1_7(*checkpoint()) == []
    _, cfg, sidecar, shards, markers, _ = release(tmp_path, {Q: atgq(4)})
    with pytest.raises(ValueError, match="format or profile"):
        validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, dict(expected_leaves={}))


def test_malformed_native_leaf_is_refused_before_publication(tmp_path):
    bad = _pinned(dict(quant_format="fp8_e4m3", scale_strategy="channel"),
                  {"weight": torch.zeros(16, 32).to(torch.float8_e4m3fn)}, 512)
    with pytest.raises(ValueError, match="native planes"):
        release(tmp_path, {Q: atgq(4), K: bad})
    assert not (tmp_path / "release").exists()
