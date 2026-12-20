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


@pytest.mark.parametrize("source", ["config", "text_config", "resident", "streamed"])
def test_file_backed_tables_without_profile_declaration(tmp_path, monkeypatch, source):
    """Use one prefetch worker and the 4 GiB CPU guard."""
    from prismaquant.row_embedding import RowEmbedding

    env = _two_shard_campaign(tmp_path, monkeypatch)
    declaration = dict(file_backed_tables=["model.embed_tokens"])
    out = tmp_path / "out"
    with ExitStack() as scope:
        if source in ("config", "text_config"):
            path = env.root / "config.json"
            config = json.loads(path.read_bytes())
            if source == "config":
                config.update(declaration, text_config=dict(file_backed_tables=["wrong"]))
            else:
                config["text_config"] = declaration
            path.write_text(json.dumps(config))
            files = json.loads((env.base / "source_files.json").read_bytes())
            owner = scope.enter_context(CaptureSourceAuthentication.recording(env.root, dict(
                files=files, config_sha256=file_sha256hex(path), auxiliary_sha256={INDEX: env.plan["index_sha256"]}),
                resource_check=env.guard.check, closed_roster=True))
            context = streaming_model._build_streaming_context(
                str(env.root), device=torch.device("cpu"), dtype=torch.bfloat16, offload_folder=str(out),
                source_authentication=owner, layers_per_shard=1, max_cache_slots=2, prefetch_workers=1,
                cache_headroom_gb=0, prefetch_min_available_gb=0, attn_implementation="eager")
            scope.callback(context.shutdown)
            assert "model.embed_tokens.weight" not in context.weight_shard
            model = context.model
        else:
            args = env.plan | declaration, env.spec, env.base, out
            if source == "resident":
                model, *_ = native_teacher(*args, device="cpu", resource_check=env.guard.check)
            else:
                model, *_ = streamed_teacher(*args, scope, device="cpu", resource_check=env.guard.check,
                                             resource_probe=env.guard.reservation_probe)
        table = model.get_input_embeddings()
        assert isinstance(table, RowEmbedding) and table.weight.untyped_storage().nbytes() == 0
        scope.callback(table.close)
        ids = torch.tensor([2, 0, 2])
        assert torch.equal(table(ids), env.expected["model.embed_tokens.weight"][ids])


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


def _single_shard_campaign(tmp_path, monkeypatch):
    """Build a real unindexed single-shard checkpoint (index_sha256=None)."""
    root, expected = producer_source(tmp_path, native=False)
    (root / INDEX).unlink()
    assert not (root / INDEX).exists()
    files = {"model.safetensors": file_sha256hex(root / "model.safetensors")}
    base = tmp_path / "base"
    plan = dict(model=str(root), config_sha256=file_sha256hex(root / "config.json"),
                index_sha256=None, shared_files={})
    spec = dict(source_files=write(base, "source_files.json", codec.encoded(files)),
                source_digest_cache=str(tmp_path / "digest-cache"))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    return SimpleNamespace(root=root, base=base, plan=plan, spec=spec, expected=expected, guard=guard)


def _qwen4_campaign(tmp_path, monkeypatch, *, with_replica: bool):
    """Build a real Qwen4 checkpoint with PLE table, optionally backed by an offloaded replica."""
    from prismaquant.model_runtime import genuine_weight_initialization, initialize_model_runtime
    from prismaquant.ngram_source import verify_replica

    initialize_model_runtime()
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(5926)
        cfg = Qwen4ExpTextConfig(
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
        cfg.architectures = ["Qwen4ExpForCausalLM"]
        ref = Qwen4ExpForCausalLM(cfg).eval().to(torch.bfloat16)

    source = tmp_path / "qwen4"
    source.mkdir()
    state = ref.state_dict()
    ple_key, = [k for k in state if k.endswith(".ple.ple_embedding.ngram_embedding.weight")]
    body_shard, ple_shard = "body.safetensors", "ple.safetensors"
    save_file({k: v for k, v in state.items() if k != ple_key}, source / body_shard)
    save_file({ple_key: state[ple_key]}, source / ple_shard)
    (source / "config.json").write_text(json.dumps(cfg.to_dict()))
    (source / INDEX).write_text(json.dumps({"weight_map": {**dict.fromkeys(state, body_shard), ple_key: ple_shard}}))

    replica = binding = None
    shared = {}
    if with_replica:
        replica = tmp_path / "replica"
        replica.mkdir()
        save_file({ple_key: state[ple_key]}, replica / "rows.safetensors")
        (replica / "ngram.index.json").write_text(json.dumps({"weight_map": {ple_key: "rows.safetensors"}}))
        binding = verify_replica(source, replica)
        (replica / "row-binding.json").write_text(json.dumps(binding))
        shared = dict(files={"rows.safetensors": dict(source=str(replica / "rows.safetensors"),
                                                      sha256=file_sha256hex(replica / "rows.safetensors"))},
                      weight_map={ple_key: "rows.safetensors"}, row_binding=binding)

    base = tmp_path / "base"
    files = {name: file_sha256hex(source / name) for name in (body_shard, ple_shard)}
    plan = dict(model=str(source), config_sha256=file_sha256hex(source / "config.json"),
                index_sha256=file_sha256hex(source / INDEX), shared_files=shared)
    spec = dict(source_files=write(base, "source_files.json", codec.encoded(files)),
                source_digest_cache=str(tmp_path / "digest-cache"))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    return SimpleNamespace(source=source, replica=replica, base=base, plan=plan, spec=spec, guard=guard,
                           ref=ref, ple_key=ple_key, ple_weight=state[ple_key], binding=binding,
                           ple_shard=source / ple_shard)


def _bump_mtime(path: Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


def test_native_teacher_binds_replica_binding_with_recording_owner(tmp_path, monkeypatch):
    from prismaquant.row_embedding import RowEmbedding

    env = _qwen4_campaign(tmp_path, monkeypatch, with_replica=True)
    observed, real_load = [], streaming_model.load_resident_source_model

    def spy_load(*args, **kwargs):
        observed.append((kwargs.get("source_authentication"), kwargs.get("replica_binding")))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(streaming_model, "load_resident_source_model", spy_load)
    model, _, _ = native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu", resource_check=env.guard.check)
    owner, seen_binding = observed[0]
    assert isinstance(owner, CaptureSourceAuthentication) and owner.is_recording and owner.is_closed_roster and owner._closed
    assert seen_binding == env.binding
    assert isinstance(model.model.layers[0].ple.ple_embedding.ngram_embedding, RowEmbedding)


def test_cuda_campaign_teacher_reads_row_shards_on_the_shared_io_pool(tmp_path, monkeypatch):
    """Routes, Hessians and Stage 1 share this teacher: none of them reads its row shards one after the other."""
    from prismaquant.io_engine import ENGINE
    from prismaquant.row_embedding import RowEmbedding

    env = _qwen4_campaign(tmp_path, monkeypatch, with_replica=False)
    monkeypatch.setattr(ENGINE, "width", max(2, ENGINE.width))
    real_load = streaming_model.load_resident_source_model
    model, _, _ = native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cuda",
                                 resource_check=env.guard.check,
                                 load=lambda path, **load: real_load(path, **load | dict(device=torch.device("cpu"))))
    table = model.model.layers[0].ple.ple_embedding.ngram_embedding
    assert isinstance(table, RowEmbedding) and table.forward.keywords == {"submit_read": ENGINE.submit}
    ids = torch.tensor([[0, 5, 2]])
    assert torch.equal(table(ids), env.ple_weight[ids])
    table.close()


@pytest.mark.parametrize("stage", ["clean", "after-digest", "before-weight-map"])
def test_unindexed_campaign_refuses_newly_visible_index_and_extra_shard(tmp_path, monkeypatch, stage):
    env = _single_shard_campaign(tmp_path, monkeypatch)

    def inject_index_and_evil_shard():
        raw = load_file(str(env.root / "model.safetensors"))
        evil_name = "evil.safetensors"
        save_file({"model.norm.weight": raw["model.norm.weight"] + 5.0}, env.root / evil_name)
        weight_map = {**dict.fromkeys(raw, "model.safetensors"), "model.norm.weight": evil_name}
        (env.root / INDEX).write_text(json.dumps({"weight_map": weight_map}))

    if stage == "after-digest":
        real_source = wire.campaign_source

        def after_digest(*args, **kwargs):
            identity = real_source(*args, **kwargs)
            inject_index_and_evil_shard()
            return identity

        monkeypatch.setattr(wire, "campaign_source", after_digest)
    elif stage == "before-weight-map":
        real_load = streaming_model.load_resident_source_model

        def before_load(*args, **kwargs):
            inject_index_and_evil_shard()
            return real_load(*args, **kwargs)

        monkeypatch.setattr(streaming_model, "load_resident_source_model", before_load)

    if stage == "clean":
        model, _, _ = native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                                     resource_check=env.guard.check)
        assert torch.equal(model.model.norm.weight, env.expected["model.norm.weight"])
    else:
        with pytest.raises(RuntimeError, match="unexpected checkpoint index|absent from the sealed roster"):
            native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                           resource_check=env.guard.check)


def test_model_construction_refuses_versioned_config_and_post_auth_config_substitution(tmp_path, monkeypatch):
    from prismaquant import sensitivity_probe

    # 1. Versioned configuration via configuration_files is refused both in native_teacher and direct loader.
    ver_dir = tmp_path / "ver"
    ver_dir.mkdir()
    env = _two_shard_campaign(ver_dir, monkeypatch)
    cfg = json.loads((env.root / "config.json").read_text())
    version_name = "config.5.0.0.json"
    (env.root / version_name).write_text(json.dumps({**cfg, "rms_norm_eps": 0.5}))
    (env.root / "config.json").write_text(json.dumps({**cfg, "configuration_files": [version_name]}))
    env.plan["config_sha256"] = file_sha256hex(env.root / "config.json")
    with pytest.raises(RuntimeError, match="configuration_files"):
        native_teacher(env.plan, env.spec, env.base, tmp_path / "out-ver", device="cpu",
                       resource_check=env.guard.check)

    files = json.loads((env.base / env.spec["source_files"]["path"]).read_bytes())
    producer = dict(files=files, config_sha256=env.plan["config_sha256"],
                    auxiliary_sha256={INDEX: env.plan["index_sha256"]})
    with CaptureSourceAuthentication.recording(
            env.root, producer, resource_check=env.guard.check, closed_roster=True) as owner:
        with pytest.raises(RuntimeError, match="configuration_files"):
            streaming_model.load_resident_source_model(
                str(env.root), device=torch.device("cpu"), dtype=torch.bfloat16,
                offload_folder=str(tmp_path / "offload-ver"), resource_check=env.guard.check,
                source_authentication=owner, attn_implementation="eager")

    # 2. Clean authenticated load builds skeleton from authenticated config without disk staging rereads.
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    clean = _two_shard_campaign(clean_dir, monkeypatch)
    with monkeypatch.context() as mp:
        mp.setattr(sensitivity_probe, "stage_text_only",
                   lambda *_a, **_k: pytest.fail("authenticated loader must not stage/reread config off disk"))
        mp.setattr(sensitivity_probe, "stage_multimodal",
                   lambda *_a, **_k: pytest.fail("authenticated loader must not stage/reread config off disk"))
        model, _, _ = native_teacher(clean.plan, clean.spec, clean.base, tmp_path / "out-clean", device="cpu",
                                     resource_check=clean.guard.check)
    assert torch.equal(model.model.norm.weight, clean.expected["model.norm.weight"])
    del model

    # 3. Post-auth on-disk config substitution between native_teacher config read and model load is refused.
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    sub = _two_shard_campaign(sub_dir, monkeypatch)
    real_load = streaming_model.load_resident_source_model

    def substitute_before_load(*args, **kwargs):
        live = json.loads((sub.root / "config.json").read_text())
        live["rms_norm_eps"] = 0.25
        (sub.root / "config.json").write_text(json.dumps(live))
        _bump_mtime(sub.root / "config.json")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(streaming_model, "load_resident_source_model", substitute_before_load)
    with pytest.raises(RuntimeError, match="changed during consumption|differs from census producer"):
        native_teacher(sub.plan, sub.spec, sub.base, tmp_path / "out-sub", device="cpu",
                       resource_check=sub.guard.check)


@pytest.mark.parametrize("window", ["before-bind", "before-row-init", "between-sweeps"])
def test_qwen4_replica_mutation_refused_on_bound_descriptor_and_attest(tmp_path, monkeypatch, window):
    from prismaquant.row_embedding import RowEmbedding

    env = _qwen4_campaign(tmp_path, monkeypatch, with_replica=True)
    rows_path = env.replica / "rows.safetensors"

    if window == "before-bind":
        real_load = streaming_model.load_resident_source_model

        def mutate_after_shared_view(*args, **kwargs):
            _mutate_tensor_in_place(rows_path, env.ple_key)
            return real_load(*args, **kwargs)

        monkeypatch.setattr(streaming_model, "load_resident_source_model", mutate_after_shared_view)
        with pytest.raises(ValueError, match="binding differs|replica.*changed"):
            native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                           resource_check=env.guard.check)
        return

    if window == "before-row-init":
        real_init = RowEmbedding.__init__

        def mutate_before_init(self, *args, **kwargs):
            _mutate_tensor_in_place(rows_path, env.ple_key)
            _bump_mtime(rows_path)
            return real_init(self, *args, **kwargs)

        monkeypatch.setattr(RowEmbedding, "__init__", mutate_before_init)
        with pytest.raises(RuntimeError, match="embedding shard changed"):
            native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                           resource_check=env.guard.check)
        return

    # between-sweeps: mutate replica after clean streamed load and confirm both forward and attest refuse.
    with ExitStack() as scope:
        model, _, _, install, release, attest, _, _ = streamed_teacher(
            env.plan, env.spec, env.base, tmp_path / "out", scope, device="cpu",
            resource_check=env.guard.check, resource_probe=env.guard.reservation_probe)
        table = model.model.layers[0].ple.ple_embedding.ngram_embedding
        assert isinstance(table, RowEmbedding)
        ids = torch.tensor([[0, 3, 1]])
        assert torch.equal(table(ids), env.ple_weight[ids])
        for layer in range(len(model.model.layers)):
            install(layer)
            release(layer)
        _mutate_tensor_in_place(rows_path, env.ple_key)
        _bump_mtime(rows_path)
        with pytest.raises(RuntimeError, match="embedding shard changed"):
            table(ids)
        with pytest.raises(RuntimeError, match="changed between sweeps|embedding shard changed"):
            attest()


@pytest.mark.parametrize("mode", ["resident-clean", "streamed-clean", "resident-mutated", "streamed-mutated"])
def test_qwen4_checkpoint_backed_ple_with_empty_shared_files(tmp_path, monkeypatch, mode):
    from prismaquant.row_embedding import RowEmbedding

    env = _qwen4_campaign(tmp_path, monkeypatch, with_replica=False)
    assert env.plan["shared_files"] == {}
    tokens = torch.tensor([[1, 4, 2, 7]], dtype=torch.long)
    ids = torch.tensor([[0, 5, 2]])

    if mode.endswith("mutated"):
        real_source = wire.campaign_source

        def mutate_ple_after_digest(*args, **kwargs):
            identity = real_source(*args, **kwargs)
            _mutate_tensor_in_place(env.ple_shard, env.ple_key)
            return identity

        monkeypatch.setattr(wire, "campaign_source", mutate_ple_after_digest)

    if mode == "resident-clean":
        model, _, _ = native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                                     resource_check=env.guard.check)
        table = model.model.layers[0].ple.ple_embedding.ngram_embedding
        assert isinstance(table, RowEmbedding) and table.weight.untyped_storage().nbytes() == 0
        assert not hasattr(model, "_prismaquant_ngram_source")
        assert torch.equal(table(ids), env.ple_weight[ids])
        model.config._experts_implementation = "eager"
        with torch.no_grad():
            actual = model(input_ids=tokens, use_cache=False).logits
            expected = env.ref(input_ids=tokens, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _mutate_tensor_in_place(env.ple_shard, env.ple_key)
        _bump_mtime(env.ple_shard)
        with pytest.raises(RuntimeError, match="embedding shard changed"):
            table(ids)
        table.close()
    elif mode == "streamed-clean":
        with ExitStack() as scope:
            model, _, _, install, release, attest, _, _ = streamed_teacher(
                env.plan, env.spec, env.base, tmp_path / "out", scope, device="cpu",
                resource_check=env.guard.check, resource_probe=env.guard.reservation_probe)
            table = model.model.layers[0].ple.ple_embedding.ngram_embedding
            assert isinstance(table, RowEmbedding) and table.weight.untyped_storage().nbytes() == 0
            assert torch.equal(table(ids), env.ple_weight[ids])
            for layer in range(len(model.model.layers)):
                install(layer)
                release(layer)
            for layer in range(len(model.model.layers) - 1, -1, -1):
                install(layer)
                release(layer)
            assert attest()["status"] == "completed"
        assert "PRISMAQUANT_DEV_MODE" not in os.environ
    elif mode == "resident-mutated":
        with pytest.raises(RuntimeError, match="differs from census producer|changed during consumption"):
            native_teacher(env.plan, env.spec, env.base, tmp_path / "out", device="cpu",
                           resource_check=env.guard.check)
    else:
        with pytest.raises(RuntimeError, match="differs from census producer|changed during consumption"):
            with ExitStack() as scope:
                streamed_teacher(
                    env.plan, env.spec, env.base, tmp_path / "out", scope, device="cpu",
                    resource_check=env.guard.check, resource_probe=env.guard.reservation_probe)


@pytest.mark.parametrize("case", ["inspect", "replica", "direct", "second", "index", "shard"])
def test_row_store_binding(tmp_path, monkeypatch, case):
    """Two tables share one small shard. At most one lookup and 1 MiB of tensor data."""
    from unittest.mock import patch
    from prismaquant.ngram_source import inspect_row_stores, verify_replica
    from prismaquant.row_embedding import RowEmbedding, open_row_embeddings

    shard, index = tmp_path / "rows.safetensors", tmp_path / INDEX
    tensors = {"block.shard_lookup.weight": torch.zeros(2, 16), "y.weight": torch.ones(2, 16)}
    save_file(tensors, shard)
    (tmp_path / "config.json").write_text(json.dumps(dict(file_backed_tables=["block.shard_lookup", "y"])))
    index.write_text(json.dumps(dict(weight_map=dict.fromkeys(tensors, shard.name))))
    reads, pread, init, bound = [], os.pread, RowEmbedding.__init__, []

    def observe(fd, count, offset):
        if os.path.samestat(os.fstat(fd), shard.stat()):
            reads.append((offset, count))
        return pread(fd, count, offset)

    def bind(table, *args, **kwargs):
        bound.extend(kwargs["handles"].values())
        if case == "second" and len(bound) == 2:
            raise RuntimeError("second table")
        if case == "index":
            index.write_bytes(b"{}")
        if case == "shard":
            save_file({k: v + 1 for k, v in tensors.items()}, tmp_path / "new")
            (tmp_path / "new").replace(shard)
        init(table, *args, **kwargs)

    monkeypatch.setattr(RowEmbedding, "__init__", bind)
    with CaptureSourceAuthentication.recording(tmp_path, {}) as owner, patch.object(os, "open", wraps=os.open) as opened:
        if case in ("index", "shard", "second"):
            with pytest.raises(RuntimeError, match="changed|second table"):
                open_row_embeddings(tmp_path, source_authentication=owner if case == "second" else None)
            assert len(bound) == (2 if case == "second" else 1)
            for descriptor in bound:
                with pytest.raises(OSError):
                    os.fstat(descriptor.fd)
            return
        kwargs = {}
        if case == "replica":
            replica = tmp_path / "replica"
            replica.mkdir()
            (replica / shard.name).write_bytes(shard.read_bytes())
            (replica / "ngram.index.json").write_bytes(index.read_bytes())
            with pytest.raises(ValueError, match="sealed source"):
                open_row_embeddings(tmp_path, source_authentication=owner, replica_dir=replica)
            binding = verify_replica(tmp_path, replica)
            (replica / "row-binding.json").write_text(json.dumps(binding))
            kwargs = dict(replica_dir=replica, replica_binding=binding)
        monkeypatch.setattr(os, "pread", observe)
        if case == "inspect":
            assert len(inspect_row_stores(tmp_path, source_authentication=owner)) == 2
        else:
            tables = open_row_embeddings(tmp_path, source_authentication=owner, **kwargs)
            tables["block.shard_lookup"].close()
            assert torch.equal(tables["y"](torch.tensor([1])), torch.ones(1, 16, dtype=torch.bfloat16))
            tables["y"].close()
        assert sum(call.args[0] == shard for call in opened.call_args_list) == 1
        if case != "direct":
            assert reads == [(0, 8), (8, int.from_bytes(shard.read_bytes()[:8], "little"))]
            assert owner.receipt()["payload_bytes_hashed"] == 0
