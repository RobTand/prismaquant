"""Check that native export and KL use the same source owners."""
import json
from unittest.mock import patch

import pytest
import torch

from prismaquant import export_native_compressed as enc
from native_export_fixtures import lfm_source, untied_gemma4_source


def test_bound_shard_reads_survive_source_directory_rename(tmp_path, lfm_source):
    from prismaquant.bound_checkpoint import open_bound_checkpoint
    from prismaquant.streamed_model_identity import build_source_checkpoint_identity

    src, tensors = lfm_source
    checkpoint = build_source_checkpoint_identity(src, current_bytes=True)
    key = "model.embed_tokens.weight"
    with open_bound_checkpoint(src, checkpoint) as source:
        weights = source.state_dict({key: "model.safetensors"})
        src.rename(tmp_path / "moved")
        assert not src.exists()
        assert torch.equal(weights[key][...], tensors[key])
        source.require_unchanged()


def test_bound_checkpoint_refuses_versioned_config(lfm_source):
    from prismaquant.bound_checkpoint import open_bound_checkpoint
    from prismaquant.streamed_model_identity import build_source_checkpoint_identity

    src, _ = lfm_source
    path = src / "config.json"
    config = json.loads(path.read_bytes())
    version = "config.5.0.0.json"
    (src / version).write_text(json.dumps(config))
    path.write_text(json.dumps(dict(config, configuration_files=[version])))
    checkpoint = build_source_checkpoint_identity(src, current_bytes=True)
    with pytest.raises(RuntimeError, match="configuration_files"):
        with open_bound_checkpoint(src, checkpoint):
            pytest.fail("Admitted a versioned checkpoint config")


def test_bound_checkpoint_closes_directory_descriptor(lfm_source, monkeypatch):
    import errno
    import os

    from prismaquant.bound_checkpoint import open_bound_checkpoint
    from prismaquant.streamed_model_identity import build_source_checkpoint_identity

    src, _ = lfm_source
    checkpoint = build_source_checkpoint_identity(src, current_bytes=True)
    shard = src / "model.safetensors"
    shard.unlink()
    shard.mkdir()
    opened = []
    real_open = os.open

    def record_shard(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if path == shard:
            opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", record_shard)
    with pytest.raises(ValueError, match="not a regular file"):
        with open_bound_checkpoint(src, checkpoint):
            pytest.fail("Admitted a directory as a checkpoint shard")
    fd, = opened
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF


def test_lazy_activation_refuses_bytes_outside_export_fingerprint(tmp_path, monkeypatch):
    from prismaquant.activation_index import ActivationIndex

    name = "model.layers.0.self_attn.q_proj"
    path = tmp_path / "model__layers__0__self_attn__q_proj.pt"
    expected = torch.ones(4, 8)
    torch.save({"inputs": expected}, path)
    index = ActivationIndex(tmp_path, [name])
    observed = {}
    enc._activation_index_fingerprint(index, tmp_path, observed)
    index.bind_file_digests(observed)
    cache = enc._LazyActivationCache(index)
    assert torch.equal(cache.get(name), expected)
    torch.save({"inputs": torch.zeros_like(expected)}, path)
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("Unverified bytes reached the deserializer"))
    with pytest.raises(ValueError, match="Activation SHA-256"):
        cache.get(name)


def test_kl_refuses_unowned_indexed_tensor(tmp_path, lfm_source):
    import pickle
    from safetensors.torch import save_file
    from prismaquant import validate_assignments_kl as kl

    src, tensors = lfm_source
    norm, head = "model.embedding_norm.weight", "model.embed_tokens.weight"
    first, second = "a.safetensors", "z.safetensors"
    save_file({name: value for name, value in tensors.items() if name != norm}, src / first)
    save_file({norm: tensors[norm], head: torch.zeros_like(tensors[head])}, src / second)
    (src / "model.safetensors").unlink()
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: second if name == norm else first for name in tensors},
    }))
    probe, assignment, receipt = (tmp_path / name for name in ("probe", "assignment", "receipt"))
    probe.write_bytes(pickle.dumps({"stats": {}}))
    assignment.write_text("{}")
    with pytest.raises(ValueError, match=r"Unowned keys: .*model\.embed_tokens\.weight"):
        kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(assignment),
                 "--assignment", str(assignment), "--output", str(receipt)])
    assert not receipt.exists()


@pytest.mark.parametrize("rows", [None, 1])
def test_strict_kl_requires_mtp_source_projection(tmp_path, monkeypatch, rows):
    from safetensors.torch import save_file
    from transformers import Qwen3_5TextConfig
    from prismaquant import streaming_skeleton, validate_assignments_kl as kl
    from prismaquant.model_profiles import detect_profile

    config = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, layer_types=["full_attention"],
    )
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5", "text_config": {}}')
    profile = detect_profile(str(tmp_path))
    with torch.device("meta"):
        shapes = {name: value.shape for name, value in profile.build_mtp_module(config).state_dict().items()}
    shape = shapes.pop("fc.weight")
    source = {f"mtp.{name}": torch.full(size, 0.125) for name, size in shapes.items()}
    if rows is not None:
        source["mtp.fc.weight"] = torch.full((rows, shape[1]), 0.25)
    save_file(source, tmp_path / "model.safetensors")
    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1")
    monkeypatch.setattr(streaming_skeleton, "load_streaming_auto_config", lambda *a, **k: config)
    monkeypatch.setattr(streaming_skeleton, "build_streaming_skeleton", lambda *a, **k: torch.nn.Module())
    with pytest.raises(RuntimeError, match=r"(module_params_unset=.*fc\.weight|size mismatch for fc\.weight)"):
        kl._structural_bpp_exclusions(str(tmp_path), profile, {"mtp.fc"})


@pytest.mark.parametrize("envelope", [False, True])
def test_native_export_refuses_unbound_validated_recipe(tmp_path, lfm_source, envelope):
    src, _ = lfm_source
    assignment = {"model.layers.0.self_attn.out_proj": "FP8_E4M3"}
    recipe, output = tmp_path / "recipe", tmp_path / "export"
    meta = {"__prismaquant__": {"selected_by": "validated_frontier:best-kl"}}
    recipe.write_text(json.dumps(
        {"schema": "prismaquant.validated_frontier_assignment.v1", "assignment": assignment}
        if envelope else assignment | meta))
    with pytest.raises(ValueError, match="requires a measured source and render binding"):
        enc.main(["--model", str(src), "--output", str(output), "--layer-config", str(recipe)])
    assert not output.exists()


@pytest.mark.parametrize("changed", ["source", "render"])
def test_cached_export_loads_bound_bytes(tmp_path, lfm_source, monkeypatch, changed):
    import pickle
    import shutil
    from safetensors.torch import load_file, save_file
    from prismaquant.native_render_levers import NativeRenderLevers
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    src, tensors = lfm_source
    owner, fmt = "model.layers.0.self_attn.out_proj", "FP8_E4M3"
    key, norm = owner + ".weight", "model.embedding_norm.weight"
    render_dir, other_render = tmp_path / "render", tmp_path / "other-render"
    render_dir.mkdir()
    other_render.mkdir()
    torch.save(tensors[key], render_dir / "weight.pt")
    torch.save(torch.zeros_like(tensors[key]), other_render / "weight.pt")
    other_source = tmp_path / "other-source"
    shutil.copytree(src, other_source)
    save_file(tensors | {norm: torch.zeros_like(tensors[norm])}, other_source / "model.safetensors")
    model_parent, alternate_parent = tmp_path / "release", tmp_path / "other-release"
    model_parent.mkdir()
    alternate_parent.mkdir()
    src.rename(model_parent / "model")
    other_source.rename(alternate_parent / "model")
    source_link, render_link = tmp_path / "current-model", tmp_path / "current-render"
    source_link.symlink_to(model_parent, target_is_directory=True)
    render_link.symlink_to(render_dir, target_is_directory=True)
    model = source_link / "model"
    cache = ProductionWeightCache(
        {(owner, fmt): str(render_link / "weight.pt")}, NativeRenderLevers().record(),
        metadata={"source_binding": build_source_model_binding(model, dtype=torch.bfloat16)},
    )
    recipe, cache_path, output = (tmp_path / name for name in ("recipe", "cache", "output"))
    recipe.write_text(json.dumps({owner: fmt}))
    cache_path.write_bytes(pickle.dumps(cache))
    materialize = enc.materialize_tensors_streaming
    link, original, replacement = ((source_link, model_parent, alternate_parent) if changed == "source"
                                   else (render_link, render_dir, other_render))

    def replace_parent(target):
        pending = tmp_path / "next-parent"
        pending.symlink_to(target, target_is_directory=True)
        pending.replace(link)

    def materialize_during_change(*args, **kwargs):
        replace_parent(replacement)
        try:
            return materialize(*args, **kwargs)
        finally:
            replace_parent(original)

    monkeypatch.setattr(enc, "materialize_tensors_streaming", materialize_during_change)
    argv = ["--model", str(model), "--output", str(output), "--layer-config", str(recipe),
            "--production-weight-cache", str(cache_path)]
    if changed == "render":
        with pytest.raises(RuntimeError, match="checksum changed"):
            enc.main(argv)
        assert not output.exists()
    else:
        enc.main(argv)
        published = load_file(output / "model.safetensors")
        assert torch.equal(published[norm], tensors[norm])
        assert published[key].float().count_nonzero() > 0


def test_frontier_scan_checks_earlier_renders_after_last_row(tmp_path, lfm_source, monkeypatch):
    import pickle
    from prismaquant import pipeline
    from prismaquant.digests import DIRECT_UTF8_STRICT, file_sha256hex
    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    src, tensors = lfm_source
    fmt = "FP8_E4M3"
    owners = ["model.layers.0.self_attn.out_proj", "model.layers.0.self_attn.v_proj"]
    source = build_source_model_binding(src, dtype=torch.bfloat16)
    files = {owner: tmp_path / f"render-{i}.pt" for i, owner in enumerate(owners)}
    for owner, file in files.items():
        torch.save(tensors[owner + ".weight"], file)
    cache = ProductionWeightCache({(owner, fmt): str(file) for owner, file in files.items()}, {},
                                  metadata={"source_binding": source})
    cache_path = tmp_path / "cache"
    cache_path.write_bytes(pickle.dumps(cache))
    draw = "1" * 32
    parts = []
    for owner in owners:
        assignment = {owner: fmt}
        resolved = {
            "assignment": assignment, "effective_assignment_sha256": assignment_serialization_sha256(assignment),
            "measurement_inputs": {"draw_digest": draw, "kl_scope": "full_sequence",
                                   "cache_sha256": file_sha256hex(cache_path), "source_binding": source,
                                   "render_files": [[owner, fmt, file_sha256hex(files[owner])]]},
        }
        part = tmp_path / f"{len(parts)}.json"
        part.write_text(json.dumps({
            "model": str(src), "calibration": {"calib_hash": draw, "kl_scope": "full_sequence"},
            "results": [{"kl_scope": "full_sequence", "resolved_assignment_payload": resolved,
                         "resolved_assignment_payload_sha256": DIRECT_UTF8_STRICT.sha256(resolved)}],
        }))
        parts.append(part)
    args = (parts, src, cache_path, tmp_path, draw, "full_sequence")
    assert pipeline.stale_frontier_measurements(*args) == []
    digest = ProductionWeightCache.assignment_file_digests
    changed = False

    def read_after_update(self, assignment, observed):
        nonlocal changed
        if not changed and owners[1] in assignment and files[owners[0]] in observed:
            torch.save(torch.zeros_like(tensors[owners[0] + ".weight"]), files[owners[0]])
            changed = True
        return digest(self, assignment, observed)

    monkeypatch.setattr(ProductionWeightCache, "assignment_file_digests", read_after_update)
    assert pipeline.stale_frontier_measurements(*args) == [parts[0]]


def test_sparse_lfm_recipe_requires_final_norm(tmp_path, lfm_source):
    from safetensors.torch import save_file

    src, tensors = lfm_source
    del tensors["model.embedding_norm.weight"]
    save_file(tensors, src / "model.safetensors")
    recipe, out = tmp_path / "recipe", tmp_path / "out"
    recipe.write_text('{"model.layers.0.self_attn.out_proj":"FP8_E4M3"}')
    with pytest.raises(ValueError, match=r"missing source slots.*model\.embedding_norm\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("stamp_suffix", ["", ".weight"])
def test_native_budget_binds_producer_spelling(tmp_path, lfm_source, stamp_suffix):
    from prismaquant.footprint import whole_artifact_budget_stamp
    from safetensors.torch import load_file

    src, _ = lfm_source
    owner = "model.layers.0.self_attn.out_proj"
    key = owner + ".weight"
    recipe, out = tmp_path / "recipe", tmp_path / "out"
    recipe.write_text(json.dumps({
        "schema": "prismaquant.allocator.pareto_assignment.v2",
        "assignment": {key: "FP8_E4M3"},
        "whole_artifact_budget": whole_artifact_budget_stamp(
            budget_bytes=2_000_000, selection_tensor_payload_bytes=16_384,
            selection_non_tensor_reserve_bytes=500_000,
            selection_assignment={owner + stamp_suffix: "FP8_E4M3"},
        ),
    }))
    argv = ["--model", str(src), "--layer-config", str(recipe), "--output", str(out)]
    if stamp_suffix:
        enc.main(argv)
        assert load_file(out / "model.safetensors")[key].dtype == torch.float8_e4m3fn
    else:
        with pytest.raises(ValueError, match="budget was priced for assignment"):
            enc.main(argv)
        assert not out.exists()


@pytest.mark.parametrize("policy", ["default", "lift", "ignore"])
def test_lfm_export_and_strict_kl_share_pin_policy(tmp_path, lfm_source, monkeypatch, policy):
    import pickle

    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    from prismaquant import validate_assignments_kl as kl
    from prismaquant.fixed_head import remaining_profile_pins
    from prismaquant.model_profiles import detect_profile
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    src, source = lfm_source
    fmt, body = "FP8_E4M3", "model.layers.0.self_attn.out_proj"
    fixed, toggle = (f"model.layers.1.conv.{leaf}" for leaf in ("in_proj", "out_proj"))
    lift = policy != "default"
    allow = "conv.out_proj" if lift else ""
    pins = remaining_profile_pins(detect_profile(str(src)), allow_pinned=allow)
    if policy == "ignore":
        pins = (*pins, body + ".weight")
    embedding = source["model.embed_tokens.weight"].float() + 0.000123456
    source["model.embed_tokens.weight"] = embedding
    save_file(source, src / "model.safetensors")
    recipe, out, probe, cache_path, receipt = (tmp_path / name for name in ("recipe", "out", "probe", "cache", "kl"))
    recipe.write_text(json.dumps(dict.fromkeys((body, fixed, toggle), fmt)))
    enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out), "--ignore", *pins])
    written = load_file(out / "model.safetensors")
    selected = {"default": (body,), "lift": (body, toggle), "ignore": (toggle,)}[policy]
    weights = {(name + ".weight", fmt): (written[name + ".weight"].float() * written[name + ".weight_scale"]).bfloat16()
               for name in selected}
    cache = ProductionWeightCache(weights=weights, levers={}, metadata={
        "source_binding": build_source_model_binding(src, dtype=torch.bfloat16)})
    cache_path.write_bytes(pickle.dumps(cache))
    probe.write_bytes(pickle.dumps({"stats": {name: {"n_params": 16384, "in_features": 128, "out_features": 128}
                                              for name in selected}}))
    actual_loader = kl.load_bound_causal_lm
    loaded = []

    def load_model(*args, **kwargs):
        model, loading = actual_loader(*args, **kwargs)
        loaded.append(model)
        return model, loading

    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1")
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(kl, "load_bound_causal_lm", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *_: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2, 3]]),)))
    ignore = ["--ignore", *pins] if policy == "ignore" else []
    assert kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(recipe),
                    "--assignment", str(recipe), "--allow-pinned", allow, "--output", str(receipt),
                    *ignore,
                    "--production-weight-cache", str(cache_path), "--source-prefetch", "off",
                    "--production-cache-prefetch", "off", "--work-dir", str(tmp_path / "work")]) == 0
    row, = json.loads(receipt.read_text())["results"]
    assert row["profile_pins"] == sorted(pins)
    assert row["bpp_quantizable_params"] == 16384 * len(selected)
    assert row["production_cache_diagnostics"]["cache_hit_count"] == len(selected)
    torch.testing.assert_close(loaded[0].get_output_embeddings().weight, embedding, rtol=0, atol=0)
    if policy == "ignore":
        torch.testing.assert_close(loaded[0].get_submodule(body).weight, written[body + ".weight"], rtol=0, atol=0)
    for name in selected:
        replay = loaded[0].get_submodule(name).weight
        torch.testing.assert_close(replay, weights[name + ".weight", fmt].to(replay.dtype), rtol=0, atol=0)
    for name in (fixed,) if lift else (fixed, toggle):
        module = loaded[0].get_submodule(name)
        original = source[name + ".weight"]
        torch.testing.assert_close(module.weight, original, rtol=0, atol=0)
        x = torch.arange(128, dtype=torch.bfloat16).view(1, -1) / 128
        torch.testing.assert_close(module(x), torch.nn.functional.linear(x.float(), original).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("untied_gemma4_source", [128], indirect=True)
def test_gemma_probe_resolves_checkpoint_alias(tmp_path, untied_gemma4_source, monkeypatch):
    from transformers import AutoTokenizer

    from prismaquant import validate_assignments_kl as kl

    src, _ = untied_gemma4_source("lm_head")
    recipe = tmp_path / "recipe"
    body = "model.layers.0.self_attn.o_proj"
    owner = "model.per_layer_model_projection"
    disk = "model.language_model.per_layer_model_projection"
    recipe.write_text(json.dumps(dict.fromkeys((body, disk), "FP8_E4M3")))
    stats = {key: {"n_params": 4096, "in_features": 32, "out_features": 128}
             for key in (body, owner)}
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(kl, "_load_probe_stats", lambda *args, **kwargs: stats)
    argv = ["--model", str(src), "--probe", str(tmp_path / "probe"), "--base-assignment", str(recipe),
            "--assignment", str(recipe), "--output", str(tmp_path / "receipt"), "--work-dir", str(tmp_path / "work")]
    with patch.object(AutoTokenizer, "from_pretrained", side_effect=StopIteration("probe stats admitted")):
        with pytest.raises(StopIteration, match="probe stats admitted"):
            kl.main(argv)
        stats[disk + ".weight"] = stats[owner]
        with pytest.raises(ValueError, match="probe stats: ambiguous aliases"):
            kl.main(argv)


@pytest.mark.parametrize("head", [{}, {"lm_head": "BF16"}])
def test_untied_gemma_export_requires_head(tmp_path, untied_gemma4_source, head):
    src, _ = untied_gemma4_source()
    recipe = tmp_path / "recipe"
    recipe.write_text(json.dumps({"model.layers.0.self_attn.o_proj": "FP8_E4M3", **head}))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"missing source slots.*lm_head\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


def test_untied_export_requires_input_embedding(tmp_path, untied_gemma4_source):
    from safetensors.torch import load_file, save_file

    src, _ = untied_gemma4_source("lm_head")
    shard = src / "model.safetensors"
    tensors = load_file(shard)
    del tensors["model.language_model.embed_tokens.weight"]
    save_file(tensors, shard)
    recipe = tmp_path / "recipe"
    recipe.write_text('{"lm_head": "BF16"}')
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"missing source slots.*embed_tokens\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


def test_gemma_teacher_refuses_missing_text_weight(tmp_path, untied_gemma4_source, monkeypatch):
    import pickle

    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    from prismaquant import validate_assignments_kl as kl

    src, _ = untied_gemma4_source("lm_head")
    shard = src / "model.safetensors"
    tensors = load_file(shard)
    name = "model.layers.0.self_attn.o_proj"
    missing = "model.language_model.layers.0.mlp.down_proj.weight"
    del tensors[missing]
    save_file(tensors, shard)
    recipe, probe, out = (tmp_path / filename for filename in ("recipe", "probe", "kl"))
    recipe.write_text(json.dumps({name: "BF16"}))
    probe.write_bytes(pickle.dumps({"stats": {name: {"n_params": 1024}}}))
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *_: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2, 3]]),)))
    with pytest.raises(ValueError, match=r"KL teacher .*model\.layers\.0\.mlp\.down_proj\.weight"):
        kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(recipe),
                 "--assignment", str(recipe), "--output", str(out), "--source-prefetch", "off",
                 "--work-dir", str(tmp_path / "work")])
    assert not out.exists()
