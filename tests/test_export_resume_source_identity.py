"""The standalone export resume cache must bind the source checkpoint.

`materialize_tensors_streaming(..., export_cache_dir=...)` saves each
quantized layer to `layer_NNN.pt` and, on a restart, replays those payloads
instead of re-reading the source. Admission was decided by
`_render_lever_provenance()` alone, so a cache dir reused against a DIFFERENT
checkpoint replayed the first checkpoint's quantized bytes: the render levers
still matched and nothing in the manifest named the source (#340). The
`assignment_hash` beside them was no help either -- `hashlib` was in scope
nowhere inside that function, so the call raised NameError, the surrounding
`except Exception` stamped null, and the recipe was never compared.

These tests drive the real exporter on a tiny synthetic checkpoint. They
assert on the admission decision (was a `layer_*.pt` read at all?) and on the
emitted bytes, so a refusal that still replays, or a replay that silently
re-renders, both fail.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from prismaquant import export_native_compressed as export  # noqa: E402
from prismaquant import sensitivity_probe, streaming_model, streaming_skeleton  # noqa: E402
from prismaquant.streamed_model_identity import build_source_checkpoint_identity  # noqa: E402

# Two FP32 values inside one BF16 ulp at 0.5, as in test_export_buffer_*: a
# buffer edit the parameter dtype cannot represent, so a replayed payload is
# distinguishable from a re-rendered one.
_BIAS_A = torch.tensor([0.5, 0.5 + 2.0 ** -12], dtype=torch.float32)
_BIAS_B = torch.tensor([0.5, 0.5 + 3.0 * 2.0 ** -12], dtype=torch.float32)
_WEIGHT_A = torch.eye(2, dtype=torch.bfloat16)
_WEIGHT_B = torch.tensor([[1.0, 0.0], [0.0, 0.5]], dtype=torch.bfloat16)


def _write_source(source: Path, *, weight, bias) -> None:
    source.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "model.layers.0.expert_bias": bias.clone(),
            "model.layers.0.proj.weight": weight.clone(),
        },
        str(source / "model.safetensors"),
    )


@pytest.fixture(scope="module")
def unchanged_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("unchanged-source")
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    return source


def _exporter(tmp_path, monkeypatch, expert=None):
    """Use the real source reads, cache and emission with a small skeleton."""

    class Experts(nn.Module):
        pass

    class Skeleton:
        @staticmethod
        def _from_config(config):
            model = nn.Module()
            model.model = nn.Module()
            layer = nn.Module()
            if expert is not None:
                layer.experts = Experts()
                layer.experts.down_proj = nn.Parameter(torch.empty_like(expert, device="meta"))
            layer.proj = nn.Linear(2, 2, bias=False, device="meta")
            layer.register_buffer(
                "expert_bias",
                torch.empty(2, device="meta", dtype=torch.float32),
            )
            model.model.layers = nn.ModuleList([layer])
            return model

    profile = SimpleNamespace(
        requires_multimodal_skeleton=lambda: False,
        concat_merge_groups=lambda: (),
        live_to_recipe_name=lambda name: name,
        packed_expert_param_names=lambda: ("down_proj",),
        on_disk_expert_qname=lambda name: name,
        split_packed_experts_for_format=lambda fmt: fmt != "BF16",
        packed_expert_projection_names=lambda name: (name,),
    )
    from transformers import AutoConfig

    monkeypatch.setattr(
        AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(sensitivity_probe, "stage_text_only", lambda p: p)
    monkeypatch.setattr(
        streaming_skeleton, "_skeleton_config_and_class",
        lambda config, **kw: (config, Skeleton))
    monkeypatch.setattr(streaming_model, "_init_rotary_inplace", lambda *a: None)
    monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", None)
    # Collect cycles in the new objects from the one-layer CPU fixture.
    monkeypatch.setattr(export, "gc", SimpleNamespace(collect=lambda: gc.collect(0)))

    source = tmp_path / "source"

    def run(cache: Path | None, *, replay_log: list | None = None, assignment=None):
        emitted: dict = {}

        def sink(tensors):
            emitted.update(tensors)

        real_load = torch.load

        def spy(path, *args, **kwargs):
            if Path(str(path)).name.startswith("layer_"):
                replay_log.append(str(path))
            return real_load(path, *args, **kwargs)

        with monkeypatch.context() as patched:
            if replay_log is not None:
                patched.setattr(torch, "load", spy)
            export.materialize_tensors_streaming(
                str(source), assignment or {}, profile=profile, bf16_passthrough=set(),
                device=torch.device("cpu"), tensor_sink=sink,
                export_cache_dir=None if cache is None else str(cache))
        return emitted

    return run, source


def _fill_cache(run, source, cache, *, weight, bias):
    _write_source(source, weight=weight, bias=bias)
    emitted = run(cache)
    assert list(cache.glob("layer_*.pt")), "fixture wrote no layer cache"
    return emitted


@pytest.fixture
def warm_export(tmp_path, monkeypatch):
    run, source = _exporter(tmp_path, monkeypatch)
    cache = tmp_path / "resume"
    emitted = _fill_cache(run, source, cache, weight=_WEIGHT_A, bias=_BIAS_A)
    return run, source, cache, emitted


# --------------------------------------------------------------------------
# Admission: a changed source must refuse replay.
# --------------------------------------------------------------------------

def test_changed_source_parameter_refuses_replay(warm_export):
    """Same assignment, same levers, different weight bytes of the same size
    and shape. The cached layer must not be replayed, and the export must
    carry the NEW weight."""
    run, source, cache, _ = warm_export

    _write_source(source, weight=_WEIGHT_B, bias=_BIAS_A)
    replays: list = []
    emitted = run(cache, replay_log=replays)

    assert replays == [], f"replayed a payload from the previous source: {replays}"
    assert torch.equal(emitted["model.layers.0.proj.weight"], _WEIGHT_B)


def test_late_range_publish_cannot_replace_another_checkpoint(warm_export):
    run, source, cache, _ = warm_export
    path = cache / "layer_000.pt"
    late = path.rename(cache / "late.tmp")
    _write_source(source, weight=_WEIGHT_B, bias=_BIAS_B)
    run(cache)
    late.replace(path)
    emitted = run(cache)
    assert torch.equal(emitted["model.layers.0.proj.weight"], _WEIGHT_B)
    assert torch.equal(emitted["model.layers.0.expert_bias"], _BIAS_B)


@pytest.mark.parametrize("change", [{"layer": 1}, {"layer": False}, {"fingerprint_sha256": None}])
def test_record_needs_its_own_layer_and_fingerprint(warm_export, change):
    run, _, cache, _ = warm_export
    path = cache / "layer_000.pt"
    record = torch.load(path, weights_only=False)
    record["tensors"]["model.layers.0.proj.weight"].zero_()
    torch.save(record | change, path)
    assert torch.equal(run(cache)["model.layers.0.proj.weight"], _WEIGHT_A)


def test_packed_expert_render_modes_and_passthrough(tmp_path, monkeypatch):
    name = "model.layers.0.experts.down_proj"
    expert = torch.ones((2, 32, 32), dtype=torch.bfloat16)
    run, source = _exporter(tmp_path, monkeypatch, expert)
    source.mkdir()
    save_file({name: expert, "model.layers.0.proj.weight": _WEIGHT_A, "model.layers.0.expert_bias": _BIAS_A},
              str(source / "model.safetensors"))
    with monkeypatch.context() as patch:
        original = torch.Tensor.float
        def no_promotion(tensor):
            assert tensor.shape != expert.shape
            return original(tensor)
        patch.setattr(torch.Tensor, "float", no_promotion)
        intact = run(None, assignment={name: "BF16"})[name]
        assert intact.dtype == torch.bfloat16 and torch.equal(intact, expert)

    cache = tmp_path / "resume"
    fmt = "MXFP8_E4M3"
    weights = {(name, fmt): -expert}
    production = SimpleNamespace(weights=weights, levers=export.NativeRenderLevers.resolve({"gptq": True}).record(),
                                 get=lambda key, fmt, **kw: weights.get((key, fmt)))
    monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", production)
    monkeypatch.setattr(export, "_PRODUCTION_CACHE_FINGERPRINT", export._production_cache_fingerprint(production, weights))
    monkeypatch.setattr(export, "_INLINE_EXPERT_GPTQ", False)
    monkeypatch.setattr(export, "_ALLOW_PACKED_EXPERT_RTN", True)
    key = "model.layers.0.experts.0.down_proj.weight"
    rtn = run(cache, assignment={name: fmt})[key]
    monkeypatch.setattr(export, "_ALLOW_PACKED_EXPERT_RTN", False)
    cached = run(cache, assignment={name: fmt})[key]
    assert (rtn.float() > 0).all() and (cached.float() < 0).all()
    monkeypatch.setattr(export, "_INLINE_EXPERT_GPTQ", True)
    replays = []
    run(cache, assignment={name: fmt}, replay_log=replays)
    assert not replays
    assert json.loads((cache / "manifest.json").read_text())["packed_experts"]["mode"] == "production_cache"
    monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", None)
    assert export._render_lever_provenance()["packed_experts"]["mode"] == "inline_gptq"


def test_changed_persistent_buffer_refuses_replay(warm_export):
    """A persistent FP32 buffer edit is a source change too. Replay would
    ship the old buffer bytes verbatim."""
    run, source, cache, _ = warm_export

    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_B)
    replays: list = []
    emitted = run(cache, replay_log=replays)

    assert replays == [], f"replayed a payload from the previous source: {replays}"
    got = emitted["model.layers.0.expert_bias"]
    assert torch.equal(got.view(torch.uint8), _BIAS_B.view(torch.uint8))


def test_manifest_without_source_identity_is_refused(warm_export):
    """Fail closed on a pre-fix cache: a manifest that names no source cannot
    authorize replay even when nothing else changed."""
    run, _, cache, _ = warm_export

    manifest = cache / "manifest.json"
    legacy = json.loads(manifest.read_text())
    assert "source_identity" in legacy, (
        "the resume manifest binds no source identity")
    legacy.pop("source_identity")
    manifest.write_text(json.dumps(legacy))

    replays: list = []
    run(cache, replay_log=replays)
    assert replays == [], "a manifest with no source identity admitted replay"
    assert "source_identity" in json.loads(manifest.read_text())


@pytest.mark.parametrize("admission", [None, "render_witness_v1"])
def test_manifest_from_before_the_shard_bound_witness_gate_is_refused(
    warm_export, admission,
):
    """Layers packed before fused NVFP4 re-packs required the render's
    joint-global witness (no stamp), or required one that named no shard
    (v1), were never checked against the shard they read; replaying them
    would ship a legacy or overwritten cache's re-pack past the gate."""
    run, _, cache, _ = warm_export

    manifest = cache / "manifest.json"
    legacy = json.loads(manifest.read_text())
    assert legacy.pop("fused_nvfp4_global_admission") == "render_witness_v2"
    if admission is not None:
        legacy["fused_nvfp4_global_admission"] = admission
    manifest.write_text(json.dumps(legacy))

    replays: list = []
    run(cache, replay_log=replays)
    assert replays == [], f"a {admission or 'pre-witness'} manifest admitted replay"
    assert json.loads(manifest.read_text())["fused_nvfp4_global_admission"] == (
        "render_witness_v2")


# --------------------------------------------------------------------------
# The identical-source resume must keep working, byte for byte.
# --------------------------------------------------------------------------

def test_identical_source_still_replays_byte_identically(warm_export):
    run, _, cache, first = warm_export
    first = {k: v.clone() for k, v in first.items()}

    replays: list = []
    second = run(cache, replay_log=replays)

    assert replays, "an unchanged source stopped resuming"
    assert set(first) == set(second)
    for name, value in first.items():
        assert value.dtype == second[name].dtype, name
        assert torch.equal(
            value.view(torch.uint8), second[name].view(torch.uint8)), name


# --------------------------------------------------------------------------
# The fingerprint itself: dtype and the declared buffer-dtype map are bound.
# --------------------------------------------------------------------------

def _fingerprint(source: Path, **overrides):
    kwargs = dict(
        assignment={},
        model_path=str(source),
        dtype=torch.bfloat16,
        declared_buffer_dtypes={"model.layers.0.expert_bias": torch.float32},
    )
    kwargs.update(overrides)
    return export._export_resume_fingerprint(**kwargs)


def test_fingerprint_binds_requested_dtype(unchanged_source):
    assert (_fingerprint(unchanged_source)["requested_dtype"]
            != _fingerprint(unchanged_source, dtype=torch.float16)["requested_dtype"])


def test_changed_input_global_scale_refuses_replay(warm_export, monkeypatch):
    run, _, cache, _ = warm_export
    monkeypatch.setattr(export, "_INPUT_GLOBAL_SCALES", {"model.layers.0.proj": 3.0})
    replays = []
    run(cache, replay_log=replays)
    assert replays == []


def test_fingerprint_binds_declared_buffer_dtypes(unchanged_source):
    narrowed = _fingerprint(
        unchanged_source,
        declared_buffer_dtypes={"model.layers.0.expert_bias": torch.bfloat16},
    )
    assert (_fingerprint(unchanged_source)["declared_buffer_dtypes"]
            != narrowed["declared_buffer_dtypes"])


def test_fingerprint_source_identity_tracks_content_not_path(tmp_path):
    """Content identity: the same bytes under a different directory are the
    same source; a same-size value edit is a different source."""
    first = tmp_path / "a"
    second = tmp_path / "b"
    _write_source(first, weight=_WEIGHT_A, bias=_BIAS_A)
    _write_source(second, weight=_WEIGHT_A, bias=_BIAS_A)
    assert (_fingerprint(first)["source_identity"]["content_sha256"]
            == _fingerprint(second)["source_identity"]["content_sha256"])

    edited = tmp_path / "c"
    _write_source(edited, weight=_WEIGHT_A, bias=_BIAS_B)
    assert (_fingerprint(first)["source_identity"]["content_sha256"]
            != _fingerprint(edited)["source_identity"]["content_sha256"])


def test_source_identity_never_degrades_to_none(tmp_path):
    """`None == None` would admit. A source that cannot be identified must
    raise, not stamp a null the next run can match."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="no safetensors shards"):
        _fingerprint(empty)


# --------------------------------------------------------------------------
# The shared checkpoint-identity helper.
# --------------------------------------------------------------------------

def test_digest_cache_rehashes_a_same_size_rewrite(tmp_path):
    """The digest cache keys on the full stat fingerprint (ctime included),
    so restoring mtime after an in-place same-size rewrite still re-hashes."""
    import os

    source = tmp_path / "source"
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    shard = source / "model.safetensors"
    stat = shard.stat()
    cache = tmp_path / "identity_cache.json"

    before = build_source_checkpoint_identity(
        str(source), digest_cache_path=cache)
    assert cache.is_file()

    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_B)
    assert shard.stat().st_size == stat.st_size
    os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    after = build_source_checkpoint_identity(
        str(source), digest_cache_path=cache)
    assert before["content_sha256"] != after["content_sha256"]


def test_identity_cache_hit_returns_the_same_digest(tmp_path, unchanged_source):
    cache = tmp_path / "identity_cache.json"
    first = build_source_checkpoint_identity(str(unchanged_source), digest_cache_path=cache)
    second = build_source_checkpoint_identity(str(unchanged_source), digest_cache_path=cache)
    assert first == second


def test_a_symlink_snapshot_is_the_same_source_as_the_plain_directory(tmp_path):
    """A Hugging Face snapshot dir holds symlinks into `blobs/`, whose
    resolved names are LFS hashes. The same checkpoint reached either way is
    one source, so a resume across the two spellings is not refused."""
    import os

    plain = tmp_path / "plain"
    _write_source(plain, weight=_WEIGHT_A, bias=_BIAS_A)

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    os.symlink(plain / "model.safetensors", snapshot / "model.safetensors")

    assert (build_source_checkpoint_identity(str(plain))["content_sha256"]
            == build_source_checkpoint_identity(str(snapshot))["content_sha256"])


# --------------------------------------------------------------------------
# The recipe. On main `hashlib` was in scope nowhere inside
# `materialize_tensors_streaming`, so `hashlib.sha256(...)` raised NameError,
# the surrounding `except Exception` stamped `assignment_hash: null`, and two
# runs under DIFFERENT recipes compared equal. The swallow is gone; these keep
# it gone.
# --------------------------------------------------------------------------

def test_assignment_hash_is_a_real_digest(unchanged_source):
    empty = _fingerprint(unchanged_source)["assignment_hash"]
    assert isinstance(empty, str) and len(empty) == 64
    int(empty, 16)  # raises unless it is really a hex digest

    other = _fingerprint(
        unchanged_source, assignment={"model.layers.0.proj": "BF16"})["assignment_hash"]
    assert empty != other


def test_recipe_change_refuses_replay(tmp_path, unchanged_source):
    """Admission is the seam the exporter calls before reading any payload."""
    cache = tmp_path / "resume"
    cache.mkdir()

    first = _fingerprint(unchanged_source, assignment={"model.layers.0.proj": "BF16"})
    assert export._admit_export_resume_cache(cache, first) is True
    (cache / "layer_000.pt").write_bytes(b"payload")
    assert export._admit_export_resume_cache(cache, first) is True, (
        "an unchanged recipe stopped resuming")

    second = _fingerprint(unchanged_source, assignment={"model.layers.0.proj": "NVFP4"})
    assert export._admit_export_resume_cache(cache, second) is False
    assert not list(cache.glob("layer_*.pt")), (
        "a recipe change left the previous recipe's payloads replayable")
    assert json.loads((cache / "manifest.json").read_text()) == second


# --------------------------------------------------------------------------
# The source is not only its weight bytes. `config.json` decides the skeleton
# the payloads were quantized against; the index decides which shard each
# tensor comes from. Both can change while every shard byte stays identical.
# --------------------------------------------------------------------------

def _write_config(source: Path, **fields) -> None:
    payload = {
        "architectures": ["ToyForCausalLM"],
        "num_hidden_layers": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    payload.update(fields)
    (source / "config.json").write_text(json.dumps(payload, indent=2))


def test_changed_config_json_refuses_replay(tmp_path, monkeypatch):
    """Identical shards, one changed field in `config.json`. The cached
    layers were quantized against the other skeleton, so replay must refuse
    before any payload is read."""
    run, source = _exporter(tmp_path, monkeypatch)
    cache = tmp_path / "resume"
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    _write_config(source)
    run(cache)
    assert list(cache.glob("layer_*.pt")), "fixture wrote no layer cache"

    _write_config(source, tie_word_embeddings=True)
    replays: list = []
    run(cache, replay_log=replays)
    assert replays == [], (
        f"replayed payloads quantized against another config.json: {replays}")


def test_config_json_is_part_of_the_content_identity(tmp_path):
    source = tmp_path / "source"
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    _write_config(source)
    before = build_source_checkpoint_identity(str(source))

    _write_config(source, num_hidden_layers=2)
    after = build_source_checkpoint_identity(str(source))
    assert before["content_sha256"] != after["content_sha256"]
    assert [row["name"] for row in before["metadata"]] == ["config.json"]


def test_appearing_config_json_is_a_different_source(tmp_path):
    """An absent file contributes no row, so a config.json that appears
    later must not compare equal to the run that had none."""
    source = tmp_path / "source"
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    bare = build_source_checkpoint_identity(str(source))
    assert bare["metadata"] == []

    _write_config(source)
    assert (build_source_checkpoint_identity(str(source))["content_sha256"]
            != bare["content_sha256"])


def test_changed_index_json_is_a_different_source(tmp_path):
    """`model.safetensors.index.json` decides which shard a tensor is read
    from; the shards it names can be byte-identical either way."""
    source = tmp_path / "source"
    source.mkdir(parents=True, exist_ok=True)
    save_file({"model.layers.0.proj.weight": _WEIGHT_A.clone()},
              str(source / "model-00001-of-00001.safetensors"))
    index = source / "model.safetensors.index.json"

    def _write_index(**extra):
        payload = {
            "metadata": {"total_size": 8},
            "weight_map": {
                "model.layers.0.proj.weight":
                    "model-00001-of-00001.safetensors",
            },
        }
        payload["metadata"].update(extra)
        index.write_text(json.dumps(payload, indent=2))

    _write_index()
    before = build_source_checkpoint_identity(str(source))
    _write_index(total_size=16)
    after = build_source_checkpoint_identity(str(source))

    assert before["shards"] == after["shards"], "the shard bytes did not move"
    assert before["content_sha256"] != after["content_sha256"]


def test_changed_remote_code_module_is_a_different_source(tmp_path):
    """`trust_remote_code` checkpoints build their skeleton from `*.py` at
    the checkpoint root (MiniMax-M2, DeepSeek-V4). Editing one changes the
    module the payloads were quantized through while config.json and every
    shard stay identical."""
    source = tmp_path / "source"
    _write_source(source, weight=_WEIGHT_A, bias=_BIAS_A)
    _write_config(source, auto_map={"AutoConfig": "configuration_toy.ToyConfig"})
    module = source / "modeling_toy.py"
    module.write_text("HIDDEN = 2\n")
    before = build_source_checkpoint_identity(str(source))

    module.write_text("HIDDEN = 4\n")
    after = build_source_checkpoint_identity(str(source))
    assert before["shards"] == after["shards"], "the shard bytes did not move"
    assert before["content_sha256"] != after["content_sha256"]
    assert "modeling_toy.py" in [row["name"] for row in after["metadata"]]
