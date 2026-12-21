"""Native pqx-1.0 emission, fail-closed validation and the provenance deny list (T-WIRE-1..3)."""
import copy
import json

import pytest
import torch

from prismaquant.atgq_spec import MARKER, leaf_descriptor, validate_pqx_1_0
from prismaquant.exl3_compile import compile_pqx_release, pqx_leaf, read_checkpoint_headers, scan_provenance
from prismaquant.exl3_pool import CacheKey
from prismaquant.exl3_spec import MUL1_MULTIPLIER, read_exl3_sidecar, validate_strict_exllamav3_1_7

GEN = torch.Generator().manual_seed(17)
Q, K, V = (f"model.layers.0.self_attn.{p}_proj" for p in "qkv")
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32,
          "_name_or_path": "/srv/models/source"}


def _atgq(rate, k=32, n=16, dtype=torch.float16):
    return {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (k // 16, n // 16, int(16 * rate)), generator=GEN,
                                         dtype=torch.int16),
            "atgq1": torch.tensor(MARKER, dtype=torch.int32),
            "su": (torch.rand(k, generator=GEN) + 0.5).to(dtype), "sv": (torch.rand(n, generator=GEN) + 0.5).to(dtype)}


def _rtq1():
    key = CacheKey("v", 4.5, "mul1", "s", "c", "v1", 0.0, 0, "refit", "ieee_fp32", quant_format="exl3_ext")
    tensors = {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (8, 8, 72), generator=GEN, dtype=torch.int16),
               "suh": torch.ones(128, dtype=torch.float16), "svh": torch.ones(128, dtype=torch.float16),
               "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32, dtype=torch.int32)}
    return pqx_leaf(key, tensors)


def _release(tmp_path, leaves, **kwargs):
    """The gate venv has no zstd codec, so these releases use the gzip sidecar; ``test_zstd_sidecar`` covers zstd."""
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)},
                        **dict(dict(sidecar_compression="gzip"), **kwargs))
    cfg = json.loads((out / "config.json").read_text())
    shards, markers, starts, _ = read_checkpoint_headers(out)
    return out, cfg, read_exl3_sidecar(out), shards, markers, starts


def test_pure_atgq1_release_matches_the_wire_contract(tmp_path):
    """T-WIRE-1: summary, physical headers, marker bytes and the derived token union."""
    leaves = {Q: (leaf_descriptor(4.5), _atgq(4.5)), K: (leaf_descriptor(2), _atgq(2))}
    out, cfg, sidecar, shards, markers, starts = _release(tmp_path, leaves)
    summary = cfg["quantization_config"]
    assert {k: summary[k] for k in ("quant_method", "format_version", "compat_profile", "codebook", "must_understand")} == dict(
        quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", codebook="atgq1_cubic",
        must_understand=["atgq1", "custom_rotation"])
    assert "leaf_defaults" not in summary and sidecar["leaf_defaults"]["quant_format"] == "atgq1"
    assert "_name_or_path" not in cfg and (out / "quantization_config.json.gz").exists()
    tensors = shards["model.safetensors"]["tensors"]
    assert (tensors[f"{Q}.ext.trellis"]["dtype"], tensors[f"{Q}.ext.trellis"]["shape"]) == ("I16", [2, 1, 72])
    assert (tensors[f"{Q}.su"]["dtype"], tensors[f"{Q}.su"]["shape"], tensors[f"{Q}.sv"]["shape"]) == ("F16", [32], [16])
    assert (tensors[f"{K}.atgq1"]["dtype"], tensors[f"{K}.atgq1"]["shape"]) == ("I32", [])
    assert not {f"{Q}.mul1", f"{Q}.trellis", f"{Q}.suh", f"{Q}.svh"} & tensors.keys()
    raw = (out / "model.safetensors").read_bytes()
    begin = starts["model.safetensors"] + tensors[f"{Q}.atgq1"]["data_offsets"][0]
    assert raw[begin:begin + 4] == bytes([0x41, 0x54, 0x47, 0x31]) == markers[f"{Q}.atgq1"]
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == ["atgq1", "custom_rotation"]


def test_hybrid_and_bf16_releases_derive_their_tokens(tmp_path):
    leaves = {Q: (leaf_descriptor(4.5, "bf16"), _atgq(4.5, dtype=torch.bfloat16)), V: _rtq1()}
    _, cfg, sidecar, shards, markers, _ = _release(tmp_path, leaves)
    summary = cfg["quantization_config"]
    assert summary["codebook"] == "mul1"
    assert summary["must_understand"] == sorted({"atgq1", "custom_rotation", "bf16_scales", "rtq1", "extended_half_rates"})
    assert validate_pqx_1_0(cfg, sidecar, shards, markers) == summary["must_understand"]


def test_legacy_readers_and_relabels_fail_closed(tmp_path):
    """T-WIRE-2."""
    leaves = {Q: (leaf_descriptor(4), _atgq(4)), V: _rtq1()}
    _, cfg, sidecar, shards, markers, _ = _release(tmp_path, leaves)
    with pytest.raises(ValueError, match="format or profile"):  # quant_method pqx, compat_profile pqx-1.0
        validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, dict(expected_leaves={}))
    relabeled = copy.deepcopy(sidecar)
    relabeled.setdefault("leaf_overrides", {})[Q] = dict(_rtq1()[0])
    with pytest.raises(ValueError):
        validate_pqx_1_0(cfg, relabeled, shards, markers)
    with pytest.raises(ValueError, match="marker"):
        validate_pqx_1_0(cfg, sidecar, shards, markers | {f"{Q}.atgq1": MUL1_MULTIPLIER.to_bytes(4, "little")})
    extra = copy.deepcopy(shards)
    extra["model.safetensors"]["tensors"][f"{V}.su"] = dict(dtype="F16", shape=[128], data_offsets=[0, 256])
    with pytest.raises(ValueError, match="legacy tensor set"):
        validate_pqx_1_0(cfg, sidecar, extra, markers)
    for change in (dict(codebook="atgq1_cubic"), dict(must_understand=["rtq1", "extended_half_rates"])):
        bad = copy.deepcopy(cfg)
        bad["quantization_config"].update(change)
        with pytest.raises(ValueError):
            validate_pqx_1_0(bad, {**sidecar, **change}, shards, markers)


@pytest.mark.parametrize("leak", [dict(calibration_note="cal-7f3a9e"), dict(host="worker-3"),
                                  dict(note="pulled from 10.0.0.7"), dict(cache_key={"unit": "q"}),
                                  dict(source_path="/data/runs/solve")])
def test_provenance_deny_list_refuses_every_leak(tmp_path, leak):
    """T-WIRE-3."""
    leaves = {Q: (leaf_descriptor(4), _atgq(4))}
    with pytest.raises(ValueError, match="provenance"):
        compile_pqx_release(tmp_path / "out", leaves, config=CONFIG | leak, deny=["cal-7f3a9e"], sidecar_compression="gzip")
    assert not (tmp_path / "out").exists()


def test_clean_release_passes_the_scan(tmp_path):
    out, *_ = _release(tmp_path, {Q: (leaf_descriptor(4), _atgq(4))}, deny=["cal-7f3a9e", "solve-41c2"])
    scan_provenance(out, deny=["cal-7f3a9e", "solve-41c2", "/srv/models"])
    with pytest.raises(FileExistsError):
        compile_pqx_release(out, {Q: (leaf_descriptor(4), _atgq(4))}, config=CONFIG, sidecar_compression="gzip")


def test_zstd_sidecar_is_written_or_refused_before_any_write(tmp_path):
    """The frozen sidecar is ``quantization_config.json.zst``. Without a zstd codec the emitter refuses first."""
    try:
        import zstandard  # noqa: F401
        available = True
    except ImportError:
        try:
            from compression import zstd  # noqa: F401
            available = True
        except ImportError:
            available = False
    leaves = {Q: (leaf_descriptor(4), _atgq(4))}
    if not available:
        with pytest.raises(ImportError, match="zstd sidecar support"):
            compile_pqx_release(tmp_path / "out", leaves, config=CONFIG)
        assert not list(tmp_path.iterdir())
        return
    compile_pqx_release(tmp_path / "out", leaves, config=CONFIG)
    assert (tmp_path / "out" / "quantization_config.json.zst").exists()
