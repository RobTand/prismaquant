"""Extracted fixtures from tests/test_pact_campaign_wire_fp8.py (auto-split to avoid test-to-test imports)."""

import torch
from safetensors.torch import save_file
from tessera.export import ActivationSource
from tessera.export_serving import MOE_SOURCE_UNPACKED, partition_members
from prismaquant import pact_campaign_wire as wire


FMT = "TESSERA_BF16_K1_R1024"


STACK = "model.layers.0.mlp.experts"


def expert_source(root, packed):
    from tessera.source_digest_cache import SourceDigestCache

    model = root / "model"
    config = dict(quantization_config=dict(expert_dtype="fp4")) if not packed else {}
    cfg = wire.write(model, "config.json", wire.codec.encoded(config))
    gen = torch.Generator().manual_seed(6389)
    weights, units, hessians, diags = {}, {}, {}, {}
    for role, group, rows, cols in (("w1", "in", 32, 64), ("w2", "out", 64, 32), ("w3", "in", 32, 64)):
        source = STACK + "." + role
        if packed:
            weights[source] = torch.randn(3, rows, cols, generator=gen).bfloat16()
        for expert in range(3):
            name = f"{STACK}.{expert}.{role}"
            key = name + ".weight"
            if not packed:
                weights[key] = torch.randint(-128, 128, (rows, cols // 2), generator=gen, dtype=torch.int8)
                weights[name + ".scale"] = torch.full((rows, cols // 32), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            units[name] = dict(tensor=key, source_tensor=source if packed else key, expert=expert,
                source_layout="packed" if packed else MOE_SOURCE_UNPACKED, projection=role, group=group,
                source_slice=dict(expert=expert, selector="whole", transpose=False) if packed else None,
                rows=rows, cols=cols)
            hessians[name] = torch.eye(cols) * (expert + 1)
            diags[name] = torch.rand(rows, generator=gen) + 0.5
    path = model / "weights.safetensors"
    save_file(weights, path)
    cache = root / "cache"
    cache.mkdir()
    digest = SourceDigestCache(cache, source=model, quiescent_seconds=0).sha256(path)
    spec = dict(source_digest_cache=str(cache), source_files=wire.write(root, "files", wire.codec.encoded({path.name: digest})))
    plan = dict(model=str(model), tensor_parallel=2, format_entries={}, stacks={STACK: {}}, expert_units=units,
                rank_shapes={name: [u["rows"] // 2, u["cols"]] for name, u in units.items()},
                config_sha256=cfg["sha256"], index_sha256=None)
    activation = ActivationSource(hessians, dict(text_sha256="a"*64, fit_tokens=2, fit_ids_sha256="b"*64), hout_diags=diags)

    def run(cap, output):
        checkpoint = config, wire.campaign_source(plan, spec, root, output)["tensors"]
        return wire._encode_module(plan, dict(moe_batch_cap=cap), root, output, "cpu", STACK,
                                   list(units), [FMT], activation, checkpoint)

    return run, units, diags
