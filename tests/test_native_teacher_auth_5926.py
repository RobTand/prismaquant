"""Descriptor-bound CaptureSourceAuthentication tests for native_teacher and streamed_teacher (#5926)."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pact_campaign_wire as wire, streaming_model
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import INDEX, write
from prismaquant.pact_campaign_probe import native_teacher, streamed_teacher
from prismaquant.tessera_calibration_cache import CaptureSourceAuthentication
from tests.native_source_contract_fixtures import producer_cpu_guard, producer_source


def _two_shard_campaign(tmp_path, monkeypatch):
    """Build a real 2-shard checkpoint (head shard + layer shard) with pinned campaign inputs."""
    root, expected = producer_source(tmp_path, native=False)
    raw = load_file(str(root / "model.safetensors"))
    (root / "model.safetensors").unlink()
    head_shard, body_shard = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    head_tensors = {k: v for k, v in raw.items() if not k.startswith("model.layers.")}
    body_tensors = {k: v for k, v in raw.items() if k.startswith("model.layers.")}
    assert "model.norm.weight" in head_tensors and "model.layers.0.input_layernorm.weight" in body_tensors
    save_file(head_tensors, root / head_shard)
    save_file(body_tensors, root / body_shard)
    weight_map = {**dict.fromkeys(head_tensors, head_shard), **dict.fromkeys(body_tensors, body_shard)}
    (root / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    files = {name: file_sha256hex(root / name) for name in (head_shard, body_shard)}
    base = tmp_path / "base"
    plan = dict(model=str(root), config_sha256=file_sha256hex(root / "config.json"),
                index_sha256=file_sha256hex(root / INDEX), shared_files={})
    spec = dict(source_files=write(base, "source_files.json", codec.encoded(files)),
                source_digest_cache=str(tmp_path / "digest-cache"))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    return SimpleNamespace(root=root, base=base, plan=plan, spec=spec, expected=expected, guard=guard,
                           head_shard=root / head_shard, body_shard=root / body_shard)


def _mutate_tensor_in_place(shard: Path, tensor_name: str):
    tensors = load_file(str(shard))
    tensors[tensor_name] = tensors[tensor_name] + 1.0
    tmp = shard.with_suffix(".mutated")
    save_file(tensors, str(tmp))
    data = tmp.read_bytes()
    tmp.unlink()
    assert len(data) == shard.stat().st_size
    with shard.open("r+b") as handle:
        handle.write(data)
        handle.flush()


@pytest.mark.parametrize("reload_chunk", [False, True], ids=["chunk1", "chunk2-reload"])
def test_native_teacher_refuses_unpriced_mutation_after_digest_check(tmp_path, monkeypatch, reload_chunk):
    env = _two_shard_campaign(tmp_path, monkeypatch)
    out = tmp_path / "out"
    if reload_chunk:
        model, _, _ = native_teacher(env.plan, env.spec, env.base, out, device="cpu", resource_check=env.guard.check)
        assert torch.equal(model.model.norm.weight, env.expected["model.norm.weight"])
        del model
    real_source = wire.campaign_source

    def mutate_after_digest(*args, **kwargs):
        identity = real_source(*args, **kwargs)
        _mutate_tensor_in_place(env.head_shard, "model.norm.weight")
        return identity

    monkeypatch.setattr(wire, "campaign_source", mutate_after_digest)
    with pytest.raises(RuntimeError, match="differs from census producer|changed during consumption"):
        native_teacher(env.plan, env.spec, env.base, out, device="cpu",
                       resource_check=env.guard.check, reload=reload_chunk)


def test_native_teacher_reload_binds_auth_without_duplicate_receipt(tmp_path, monkeypatch):
    env = _two_shard_campaign(tmp_path, monkeypatch)
    out = tmp_path / "out"
    seen_owners, real_load = [], streaming_model.load_resident_source_model

    def spy_load(*args, **kwargs):
        seen_owners.append(kwargs.get("source_authentication"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(streaming_model, "load_resident_source_model", spy_load)
    first, _, files1 = native_teacher(env.plan, env.spec, env.base, out, device="cpu", resource_check=env.guard.check)
    receipt = out / "source_digest_receipt.json"
    first_receipt = receipt.read_bytes()
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["source_digest_receipt.json"]
    assert torch.equal(first.model.norm.weight, env.expected["model.norm.weight"])
    del first

    second, _, files2 = native_teacher(env.plan, env.spec, env.base, out, device="cpu",
                                       resource_check=env.guard.check, reload=True)
    assert files1 == files2 and receipt.read_bytes() == first_receipt
    assert torch.equal(second.model.norm.weight, env.expected["model.norm.weight"])
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["source_digest_receipt.json"]
    assert len(seen_owners) == 2
    assert all(isinstance(o, CaptureSourceAuthentication) and o.is_recording and o._closed for o in seen_owners)


def test_native_teacher_refuses_config_mutation_after_digest_check(tmp_path, monkeypatch):
    env = _two_shard_campaign(tmp_path, monkeypatch)
    real_source = wire.campaign_source

    def mutate_config(*args, **kwargs):
        identity = real_source(*args, **kwargs)
        cfg = json.loads((env.root / "config.json").read_text())
        cfg["bos_token_id"] = 999
        (env.root / "config.json").write_text(json.dumps(cfg))
        return identity

    monkeypatch.setattr(wire, "campaign_source", mutate_config)
    with pytest.raises(RuntimeError, match="differs from census producer|changed during consumption"):
        native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu", resource_check=env.guard.check)


@pytest.mark.parametrize("window", ["clean", "head-after-digest", "body-after-digest", "body-between-sweeps"])
def test_streamed_teacher_binds_source_authentication_across_sweeps(tmp_path, monkeypatch, window):
    env = _two_shard_campaign(tmp_path, monkeypatch)
    out, real_source = tmp_path / "out", wire.campaign_source
    if window in ("head-after-digest", "body-after-digest"):
        def mutate_after_digest(*args, **kwargs):
            identity = real_source(*args, **kwargs)
            if window == "head-after-digest":
                _mutate_tensor_in_place(env.head_shard, "model.norm.weight")
            else:
                _mutate_tensor_in_place(env.body_shard, "model.layers.0.input_layernorm.weight")
            return identity
        monkeypatch.setattr(wire, "campaign_source", mutate_after_digest)

    def run_streamed():
        with ExitStack() as scope:
            model, _, _, install, release, attest, _, _ = streamed_teacher(
                env.plan, env.spec, env.base, out, scope, device="cpu",
                resource_check=env.guard.check, resource_probe=env.guard.reservation_probe)
            if window == "body-after-digest":
                install(0)
                return
            num_layers = len(model.model.layers)
            for layer in range(num_layers):
                install(layer)
                assert torch.equal(model.model.layers[layer].input_layernorm.weight,
                                   env.expected[f"model.layers.{layer}.input_layernorm.weight"])
                release(layer)
            if window == "body-between-sweeps":
                _mutate_tensor_in_place(env.body_shard, "model.layers.0.input_layernorm.weight")
                install(0)
                return
            for layer in range(num_layers - 1, -1, -1):
                install(layer)
                assert torch.equal(model.model.layers[layer].input_layernorm.weight,
                                   env.expected[f"model.layers.{layer}.input_layernorm.weight"])
                release(layer)
            assert attest()["status"] == "completed"

    if window == "clean":
        run_streamed()
    else:
        pattern = ("changed during consumption" if window == "body-between-sweeps"
                   else "differs from census producer|changed during consumption")
        with pytest.raises(RuntimeError, match=pattern):
            run_streamed()
    assert "PRISMAQUANT_DEV_MODE" not in os.environ


def test_native_teacher_binds_replica_binding_with_recording_owner(tmp_path, monkeypatch):
    from prismaquant.model_runtime import genuine_weight_initialization, initialize_model_runtime
    from prismaquant.ngram_source import verify_replica
    from prismaquant.row_embedding import RowEmbedding

    initialize_model_runtime()
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(5926)
        cfg = Qwen4ExpTextConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=2, hc_count=2, hc_lowrank=4,
            moe_intermediate_size=12, shared_expert_intermediate_size=16, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            num_experts=2, num_experts_per_tok=1, layer_types=["linear_attention", "full_attention"],
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
            indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2,
            ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
            attn_implementation="eager", experts_implementation="eager")
        cfg.architectures = ["Qwen4ExpForCausalLM"]
        ref = Qwen4ExpForCausalLM(cfg).eval().to(torch.bfloat16)

    source, replica = tmp_path / "qwen4", tmp_path / "replica"
    source.mkdir()
    replica.mkdir()
    state = ref.state_dict()
    ple_key, = [k for k in state if k.endswith(".ple.ple_embedding.ngram_embedding.weight")]
    body_shard, ple_shard = "body.safetensors", "ple.safetensors"
    save_file({k: v for k, v in state.items() if k != ple_key}, source / body_shard)
    save_file({ple_key: state[ple_key]}, source / ple_shard)
    (source / "config.json").write_text(json.dumps(cfg.to_dict()))
    (source / INDEX).write_text(json.dumps({"weight_map": {**dict.fromkeys(state, body_shard), ple_key: ple_shard}}))
    save_file({ple_key: state[ple_key]}, replica / "rows.safetensors")
    (replica / "ngram.index.json").write_text(json.dumps({"weight_map": {ple_key: "rows.safetensors"}}))
    binding = verify_replica(source, replica)
    (replica / "row-binding.json").write_text(json.dumps(binding))

    base = tmp_path / "base"
    files = {name: file_sha256hex(source / name) for name in (body_shard, ple_shard)}
    shared = dict(files={"rows.safetensors": dict(source=str(replica / "rows.safetensors"),
                                                  sha256=file_sha256hex(replica / "rows.safetensors"))},
                  weight_map={ple_key: "rows.safetensors"}, row_binding=binding)
    plan = dict(model=str(source), config_sha256=file_sha256hex(source / "config.json"),
                index_sha256=file_sha256hex(source / INDEX), shared_files=shared)
    spec = dict(source_files=write(base, "source_files.json", codec.encoded(files)),
                source_digest_cache=str(tmp_path / "digest-cache"))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)

    observed, real_load = [], streaming_model.load_resident_source_model

    def spy_load(*args, **kwargs):
        observed.append((kwargs.get("source_authentication"), kwargs.get("replica_binding")))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(streaming_model, "load_resident_source_model", spy_load)
    model, _, _ = native_teacher(plan, spec, base, tmp_path / "out", device="cpu", resource_check=guard.check)
    owner, seen_binding = observed[0]
    assert isinstance(owner, CaptureSourceAuthentication) and owner.is_recording and owner._closed
    assert seen_binding == binding
    assert isinstance(model.model.layers[0].ple.ple_embedding.ngram_embedding, RowEmbedding)
