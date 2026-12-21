"""PrismaQuant releases against the pinned vllm-pqx reader, with the frozen Zstd sidecar (R1 P1-11, P1-12).

This module imports the pinned ``vllm_pqx`` source and ``zstandard``; it runs in the PQX contract lane, which puts
both on the path. A missing dependency is an error here, never a skip."""
import json

import torch
import zstandard  # noqa: F401  The frozen release sidecar is Zstd.
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant.exl3_compile import compile_pqx_release
from prismaquant.exl3_spec import read_exl3_sidecar
from tests.test_pqx_compile import CONFIG, PRIVATE, Q, K, V, _pinned, atgq, rtq1

EXPERTS = "model.layers.0.mlp.experts"


def _publish(tmp_path, leaves, **passthrough):
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, private=PRIVATE, sidecar_compression="zstd",
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)} | passthrough)
    return out


def _load(out):
    spec = load_and_validate_checkpoint(out)
    assert (out / "quantization_config.json.zst").exists() and read_exl3_sidecar(out)["compat_profile"] == "pqx-1.0"
    return spec


def _native_fp8():
    tensors = {"weight": torch.randn(16, 32).to(torch.float8_e4m3fn), "weight_scale": torch.rand(16, 1) + 0.5}
    return _pinned(dict(quant_format="fp8_e4m3", scale_strategy="channel"), tensors, 512)


def _native_nvfp4():
    tensors = {"weight_packed": torch.randint(0, 255, (16, 16), dtype=torch.uint8),
               "weight_scale": (torch.rand(16, 2) + 0.5).to(torch.float8_e4m3fn),
               "weight_global_scale": torch.ones(1)}
    return _pinned(dict(quant_format="nvfp4", scale_strategy="tensor_group", group_size=16), tensors, 512)


def test_pure_atgq1_release_loads_through_vllm_pqx(tmp_path):
    spec = _load(_publish(tmp_path, {Q: atgq(4.5), K: atgq(2)}))
    assert {leaf.quant_format for leaf in spec.leaves.values()} >= {"atgq1"}


def test_hybrid_atgq1_rtq1_and_bf16_scale_releases_load(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _load(_publish(tmp_path / "a", {Q: atgq(4.5), V: rtq1()}))
    _load(_publish(tmp_path / "b", {Q: atgq(4, dtype=torch.bfloat16)}))


def test_native_and_bf16_leaf_releases_load(tmp_path):
    bf16 = _pinned(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512)
    _load(_publish(tmp_path, {Q: atgq(4), K: _native_fp8(), V: _native_nvfp4(), "model.layers.0.mlp.down_proj": bf16}))


def test_moe_release_loads(tmp_path):
    leaves = {f"{EXPERTS}.{e}.{p}": atgq(4, k=32, n=16) if p != "down_proj" else atgq(4, k=16, n=32)
              for e in (0, 1) for p in ("gate_proj", "up_proj", "down_proj")}
    _load(_publish(tmp_path, leaves))


def test_zstd_sidecar_round_trips_byte_for_byte(tmp_path):
    out = _publish(tmp_path, {Q: atgq(4)})
    raw = zstandard.ZstdDecompressor().decompress((out / "quantization_config.json.zst").read_bytes())
    sidecar = json.loads(raw)
    assert sidecar == read_exl3_sidecar(out) and sidecar["quant_method"] == "pqx"
    assert json.loads((out / "config.json").read_text())["quantization_config"] == {
        k: v for k, v in sidecar.items() if k not in ("leaf_defaults", "leaf_overrides", "tensor_storage")}
