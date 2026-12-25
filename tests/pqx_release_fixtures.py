"""Shared pqx-1.0 release builders for the PQX compile, contract-lane and strict-reader tests."""
import json

import torch

from prismaquant.urtq_spec import URTQ1_MARKER, leaf_descriptor
from prismaquant.pqx_compile import PqxLeaf, compile_pqx_release, plane_sha256, pqx_leaf, read_checkpoint_headers
from prismaquant.pqx_pool import CacheKey
from prismaquant.pqx_spec import MUL1_MULTIPLIER, read_pqx_sidecar

GEN = torch.Generator().manual_seed(17)
Q, K, V = (f"model.layers.0.self_attn.{p}_proj" for p in "qkv")
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 32,
          "_name_or_path": "/srv/models/source"}
PRIVATE = dict(fit_ids_sha256="f1" * 32, theta_sha256="7e" * 32, b2_z="b2z-d41d8cd9", encoder_version="enc-0.9.7",
               calibration_path="/data/cal/wikitext-fit", hostname="worker-node-3")


def pinned_leaf(descriptor, tensors, params):
    return PqxLeaf(descriptor, tensors, {k: plane_sha256(t) for k, t in tensors.items()}, params)


def urtq(rate, k=32, n=16, dtype=torch.float16):
    tensors = {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (k // 16, n // 16, int(16 * rate)), generator=GEN,
                                            dtype=torch.int16),
               "urtq1": torch.tensor(URTQ1_MARKER, dtype=torch.int32),
               "su": (torch.rand(k, generator=GEN) + 0.5).to(dtype), "sv": (torch.rand(n, generator=GEN) + 0.5).to(dtype)}
    return pinned_leaf(leaf_descriptor(rate, "bf16" if dtype == torch.bfloat16 else "fp16"), tensors, k * n)


def rtq1(k=32, n=16):
    key = CacheKey("v", 4.5, "mul1", "s", "c", "v1", 0.0, 0, "refit", "ieee_fp32", quant_format="exl3_ext")
    tensors = {"ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (8, 8, 72), generator=GEN, dtype=torch.int16),
               "suh": torch.ones(128, dtype=torch.float16), "svh": torch.ones(128, dtype=torch.float16),
               "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32, dtype=torch.int32)}
    return pqx_leaf(key, tensors, {s: plane_sha256(t) for s, t in tensors.items()}, k * n)


def release(tmp_path, leaves, **kwargs):
    """A release with the gzip sidecar; tests/test_pqx_vllm_pqx_contract.py checks the frozen Zstd one."""
    out = tmp_path / "release"
    compile_pqx_release(out, leaves, config=CONFIG, private=PRIVATE,
                        passthrough={"model.norm.weight": torch.ones(32, dtype=torch.bfloat16)},
                        **dict(dict(sidecar_compression="gzip"), **kwargs))
    cfg = json.loads((out / "config.json").read_text())
    shards, markers, starts, _ = read_checkpoint_headers(out)
    return out, cfg, read_pqx_sidecar(out), shards, markers, starts
