"""Extracted fixtures from tests/test_pact_campaign_gold_streamed.py (auto-split to avoid test-to-test imports)."""

import os
from types import SimpleNamespace
import torch
from safetensors.torch import save_file
from prismaquant import pact_campaign_probe as probe
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import write


def _teacher_checkpoint(root, monkeypatch):
    from prismaquant.model_runtime import genuine_weight_initialization, initialize_model_runtime
    from prismaquant.ngram_source import verify_replica
    from prismaquant.pact_campaign_io import INDEX
    from tests.native_source_contract_fixtures import producer_cpu_guard

    initialize_model_runtime()
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = Qwen4ExpTextConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, hc_count=2, hc_lowrank=4,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        num_experts=2, num_experts_per_tok=1, layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2,
        ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
        attn_implementation="eager", experts_implementation="eager")
    config.architectures = ["Qwen4ExpForCausalLM"]
    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(6404)
        model = Qwen4ExpForCausalLM(config).eval().bfloat16()
    source, replica = root / "source", root / "replica"
    cfg = write(source, "config.json", codec.encoded(config.to_dict()))
    weights = model.state_dict()
    rows, = (name for name in weights if name.endswith("ngram_embedding.weight"))
    row_map = {rows: "rows.safetensors"}
    write(replica, "ngram.index.json", codec.encoded(dict(weight_map=row_map)))
    save_file({rows: weights.pop(rows)}, source / "rows.safetensors")
    save_file(weights, source / "body.safetensors")
    table = dict.fromkeys(weights, "body.safetensors") | row_map
    index = write(source, INDEX, codec.encoded(dict(weight_map=table)))
    shards = {name: file_sha256hex(source / name) for name in set(table.values())}
    row_pin = write(replica, "rows.safetensors", (source / "rows.safetensors").read_bytes())
    binding = verify_replica(source, replica)
    write(replica, "row-binding.json", codec.encoded(binding))
    shared = dict(files={row_pin["path"]: dict(source=str(replica / row_pin["path"]), sha256=row_pin["sha256"])},
                  weight_map=row_map, row_binding=binding)
    guard = producer_cpu_guard(root, monkeypatch)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: guard)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    plan = dict(model=str(source), index_sha256=index["sha256"], config_sha256=cfg["sha256"],
                tensor_parallel=1, shared_files=shared)
    spec = dict(source_digest_cache=str(root / "cache"), source_files=write(root, "files", codec.encoded(shards)))
    return source, plan, spec
