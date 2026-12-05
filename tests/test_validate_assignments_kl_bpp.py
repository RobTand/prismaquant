from __future__ import annotations

import json

import pytest

from prismaquant import format_registry as fr
from prismaquant.validate_assignments_kl import (
    _assignment_bpp_details,
    _kl_repeat_summary,
    _profile_excludes_bpp_name,
)


class _Profile:
    def is_pinned_name(self, qname: str) -> bool:
        return qname == "model.layers.0.mlp.router"

    def source_passthrough_prefixes(self) -> tuple[str, ...]:
        return ("mtp.", "model.visual.")


def _stats(n_params: int = 256) -> dict:
    return {
        "n_params": n_params,
        "in_features": 16,
        "out_features": 16,
    }


@pytest.mark.parametrize("visual_format", ["BF16", "NVFP4"])
def test_assignment_bpp_excludes_pinned_and_auxiliary_entries(visual_format):
    stats = {
        "model.layers.0.mlp.down_proj": _stats(),
        "mtp.layers.0.mlp.down_proj": _stats(),
        "model.visual.blocks.0.mlp.fc1": _stats(),
        "model.layers.0.mlp.router": _stats(),
    }
    assignment = {
        "model.layers.0.mlp.down_proj": "NVFP4",
        "mtp.layers.0.mlp.down_proj": "BF16",
        "model.visual.blocks.0.mlp.fc1": visual_format,
        "model.layers.0.mlp.router": "BF16",
    }
    specs = {name: fr.get_format(name) for name in ("NVFP4", "BF16")}

    details = _assignment_bpp_details(
        stats,
        assignment,
        specs,
        profile=_Profile(),
    )

    expected = (
        8.0
        * (
            fr.get_format("NVFP4").memory_bytes_for_shape((16, 16))
            + 8  # fp32 weight_global_scale + input_global_scale
        )
        / 256.0
    )
    assert details["bpp"] == expected
    assert details["quantizable_entries"] == 1
    assert details["excluded_entries"] == 3


def test_bpp_exclusion_is_profile_driven_not_bf16_default():
    profile = _Profile()
    for fmt in ("BF16", "NVFP4"):
        assert not _profile_excludes_bpp_name("model.layers.0.mlp.down_proj", fmt, profile)
        assert _profile_excludes_bpp_name("model.layers.0.mlp.router", fmt, profile)
        assert _profile_excludes_bpp_name("model.visual.blocks.0.mlp.fc1", fmt, profile)


def test_selectable_bf16_head_counts_once_in_validator_bpp():
    profile = _Profile()
    specs = {"BF16": fr.get_format("BF16")}
    assignment = {"model.layers.0.mlp.down_proj": "BF16", "lm_head": "BF16"}
    stats = {name: _stats() for name in assignment}
    params = stats["lm_head"]["n_params"]

    admitted = _assignment_bpp_details(
        stats, assignment, specs, profile=profile, head_formats=frozenset(("FP8_E4M3", "BF16")),
    )
    fixed = _assignment_bpp_details(stats, assignment, specs, profile=profile, head_formats=frozenset())

    assert admitted == {"bpp": 16.0, "quantizable_entries": 2, "quantizable_params": 2 * params,
                        "head_params": params, "excluded_entries": 0,
                        "scope": "body_and_head_assignment_tensor_payload"}
    assert fixed == {"bpp": 16.0, "quantizable_entries": 1, "quantizable_params": params,
                     "excluded_entries": 1, "scope": "body_assignment_tensor_payload"}


@pytest.mark.parametrize("has_immutable_stats", [False, True])
def test_lfm_bpp_and_cache_exclude_immutable_tensors(tmp_path, has_immutable_stats, monkeypatch):
    import torch
    from transformers import Lfm2MoeConfig

    from prismaquant import validate_assignments_kl as kl
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
    from prismaquant.model_profiles.structure import resolve_effective_assignment
    from prismaquant.production_weight_cache import ProductionWeightCache

    Lfm2MoeConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_dense_layers=1, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["full_attention", "conv"],
    ).save_pretrained(tmp_path)
    profile = Lfm2MoeProfile()
    structural = kl._structural_bpp_exclusions(str(tmp_path), profile)
    linear = "model.layers.0.self_attn.out_proj"
    immutable = (
        "model.embed_tokens", "model.embedding_norm", "model.layers.0.operator_norm",
        "model.layers.0.ffn_norm", "model.layers.0.self_attn.q_layernorm",
        "model.layers.0.self_attn.k_layernorm", "model.layers.1.conv.conv",
        "model.layers.1.feed_forward.expert_bias",
        "model.layers.1.conv.in_proj", "model.layers.1.conv.out_proj",
    )
    stats = {linear: {"n_params": 16384, "in_features": 128, "out_features": 128}}
    if has_immutable_stats:
        stats.update(dict.fromkeys(immutable, stats[linear]))
    assignment, excluded = resolve_effective_assignment(
        dict.fromkeys((*immutable, linear), "FP8_E4M3"), profile,
        structural_passthrough=structural, normalize_names=False)
    cache = ProductionWeightCache(weights={(linear, "FP8_E4M3"): torch.zeros(128, 128)}, levers={})
    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1")
    diagnostics = kl._production_cache_assignment_diagnostics(cache, assignment)
    assert (diagnostics["strict"], diagnostics["required_entries"], diagnostics["cache_miss_count"]) == (True, 1, 0)
    specs = {fmt: fr.get_format(fmt) for fmt in ("BF16", "FP8_E4M3")}
    details = _assignment_bpp_details(
        stats, assignment, specs, profile=profile, structural_passthrough=excluded)
    assert (details["bpp"], details["quantizable_entries"], details["quantizable_params"]) == (8.25, 1, 16384)
    assert details["excluded_entries"] == (len(immutable) if has_immutable_stats else 0)
    del stats[linear]
    with pytest.raises(ValueError, match=r"missing probe stats for 1 mutable.*self_attn.out_proj"):
        _assignment_bpp_details(stats, assignment, specs, profile=profile, structural_passthrough=excluded)


def test_kl_repeat_summary_reports_stderr_and_ucb():
    summary = _kl_repeat_summary([0.10, 0.20, 0.30], ucb_z=2.0)

    assert abs(summary["last_token_kl"] - 0.20) < 1e-12
    assert summary["kl_repeat_count"] == 3
    assert summary["kl_std"] > 0
    assert summary["kl_stderr"] > 0
    assert summary["kl_ucb"] > summary["last_token_kl"]

def test_kl_repeat_summary_emits_kl_mean_and_keeps_the_alias():
    """R28: kl_mean is canonical; last_token_kl stays an alias for one cycle."""
    summary = _kl_repeat_summary([0.10, 0.20, 0.30], ucb_z=2.0)

    assert abs(summary["kl_mean"] - 0.20) < 1e-12
    assert summary["last_token_kl"] == summary["kl_mean"]


def test_kl_repeat_summary_emits_gold_lane_tail_keys():
    """R9: per-sequence tail at zero extra forward cost, gold-lane key names."""
    summary = _kl_repeat_summary(
        [0.20],
        ucb_z=0.0,
        kl_per_sample=[0.10, 0.12, 0.14, 0.90],
        nll_per_sample=[2.0, 2.1, 2.2, 5.0],
    )

    assert summary["kl_per_sample"] == [0.10, 0.12, 0.14, 0.90]
    assert summary["kl_max"] == 0.90
    assert summary["kl_p99"] > summary["kl_p95"] > 0.14
    assert summary["kl_tail_domain"] == "sequence"
    assert abs(summary["nll_mean"] - 2.825) < 1e-12
    assert summary["nll_p99"] > 4.0
    # The repeat mean stays authoritative: pooling per-sequence values would
    # silently reweight repeats of unequal size.
    assert abs(summary["kl_mean"] - 0.20) < 1e-12


def test_kl_repeat_summary_without_per_sequence_data_omits_tail():
    summary = _kl_repeat_summary([0.10, 0.20], ucb_z=0.0)
    for key in ("kl_p95", "kl_p99", "kl_max", "kl_per_sample", "nll_p99"):
        assert key not in summary
    for key in ("kl_max_repeats", "kl_p99_repeats", "nll_p99_repeats"):
        assert key not in summary


def test_kl_repeat_summary_emits_per_repeat_tails_for_the_derived_slack():
    """The tail's between-seed spread is what `--tail-eta auto` derives from."""
    summary = _kl_repeat_summary(
        [0.20, 0.22],
        ucb_z=0.0,
        kl_per_sample_repeats=[[0.10, 0.12, 0.90], [0.11, 0.13, 0.95]],
        nll_per_sample_repeats=[[2.0, 2.1, 5.0], [2.0, 2.2, 5.2]],
    )

    assert summary["kl_max_repeats"] == [0.90, 0.95]
    assert len(summary["kl_p99_repeats"]) == 2
    assert len(summary["nll_p99_repeats"]) == 2
    # The pooled tail is still emitted, from the same values, flattened.
    assert summary["kl_max"] == 0.95
    assert summary["kl_per_sample"] == [0.10, 0.12, 0.90, 0.11, 0.13, 0.95]

    from prismaquant.select_validated_frontier import tail_eta_auto
    eta, source = tail_eta_auto(summary, "kl_max")
    assert source == "derived"
    assert eta > 0.0


def test_kl_repeat_summary_single_repeat_tail_list_is_one_element():
    """One repeat => a 1-element list, so the selector can say 'single seed'."""
    summary = _kl_repeat_summary(
        [0.20], ucb_z=0.0, kl_per_sample_repeats=[[0.10, 0.12, 0.90]])
    assert summary["kl_max_repeats"] == [0.90]

    from prismaquant.select_validated_frontier import tail_eta_auto
    assert tail_eta_auto(summary, "kl_max") == (0.0, "single_repeat")


@pytest.mark.parametrize("head_context", ["valid", "missing", "target", "structure", "activation"])
def test_kl_body_overlay_keeps_the_base_head_lane(tmp_path, head_context):
    import json

    import pytest
    import torch
    from safetensors.torch import save_file
    from prismaquant.model_profiles.glm5_next import Glm5NextProfile
    from prismaquant import validate_assignments_kl as kl

    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "vocab_size": 64, "hidden_size": 256, "tie_word_embeddings": False,
    }))
    save_file({"lm_head.weight": torch.zeros(64, 256)}, tmp_path / "model.safetensors")
    fmt, body = "TESSERA_E4M3_K1_R1024", "model.language_model.layers.0.mlp.down_proj"
    scope = {"tp_degree": 2, "target": {
        "platform": "sm_121", "execution_mode": "eager", "residency": "resident",
        "runtime_image": "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14",
    }, "by_unit": {}}
    if head_context != "missing":
        context = scope["target"] | {"structure": "dense"}
        context.update({
            "valid": {}, "target": {"platform": "sm_120"}, "structure": {"structure": "routed_moe"},
            "activation": {"activation_contract": "e4m3_per_row_unfloored_t2"},
        }[head_context])
        scope["by_unit"]["lm_head"] = context
    metadata = {"export_container": "tessera", "tessera_serving_scope": scope}
    base, overlay = tmp_path / "base.json", tmp_path / "overlay.json"
    base.write_text(json.dumps({"lm_head": fmt, body: "FP8_E4M3", "__prismaquant__": metadata}))
    overlay.write_text(json.dumps({"assignment": {body: "BF16"}}))
    _, [(assignment, row)] = kl._validation_assignments(base, [str(overlay)])
    head_admission = dict(export_container=row["export_container"],
                          tessera_scope=row["tessera_serving_scope"], assignment=assignment)
    stats = {name: {"n_params": 16384, "in_features": 256, "out_features": 64} for name in assignment}
    if head_context != "valid":
        import pickle

        probe, output = tmp_path / "probe.pkl", tmp_path / "kl.json"
        probe.write_bytes(pickle.dumps({"stats": stats}))
        argv = ["--model", str(tmp_path), "--probe", str(probe), "--base-assignment", str(base),
                "--assignment", str(overlay), "--output", str(output), "--local-files-only",
                "--formats", f"{fmt},BF16", "--production-weight-cache", str(tmp_path / "absent.pkl")]
        with pytest.raises(ValueError, match="missing per-unit serving context|context disagrees"):
            kl.main(argv)
        assert not output.exists()
        return
    formats = fr.output_head_formats(tmp_path, Glm5NextProfile(), **head_admission)
    assert fmt in fr.output_head_formats(tmp_path, Glm5NextProfile(), tessera_scope=scope, assignment=assignment)
    for container in ("compressed_tensors", None):
        with pytest.raises(ValueError, match="export_container.*tessera_serving_scope"):
            fr.output_head_formats(tmp_path, Glm5NextProfile(), **(head_admission | {"export_container": container}))
    assert row["resolved_assignment_payload"]["tessera_serving_scope"] == scope
    assert assignment == {"lm_head": fmt, body: "BF16"}
    details = kl._assignment_bpp_details(stats, assignment, {f: fr.get_format(f) for f in assignment.values()},
        profile=Glm5NextProfile(), head_formats=formats)
    assert details["quantizable_entries"] == 2 and details["quantizable_params"] == 32768
    for key, conflicting in (("export_container", "compressed-tensors"),
                             ("tessera_serving_scope", {**scope, "tp_degree": 1})):
        overlay.write_text(json.dumps({"assignment": {body: "BF16"}, key: conflicting}))
        with pytest.raises(ValueError, match="conflicting.*TP degree|export_container conflicts with the base"):
            kl._validation_assignments(base, [str(overlay)])


_SERVING_SCOPE = {"target": {
    "platform": "sm_121", "execution_mode": "eager", "residency": "resident",
    "runtime_image": "vllm@sha256:" + "a" * 64,
}, "by_unit": {}}


@pytest.mark.parametrize("misplaced", ["provenance", "meta"])
def test_wrapped_overlay_refuses_conflicting_or_misplaced_tp(tmp_path, misplaced):
    from prismaquant.validate_assignments_kl import _validation_assignments

    base, overlay = tmp_path / "base.json", tmp_path / "overlay.json"
    base.write_text(json.dumps({"body": "BF16"}))
    payload = {"assignment": {"body": "FP8_E4M3"}, "tp_degree": 2,
               "__prismaquant__": {"tp_degree": 1, "tessera_serving_scope": _SERVING_SCOPE}}
    overlay.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="conflicting.*TP degree"):
        _validation_assignments(base, [str(overlay)])
    payload["__prismaquant__"]["tp_degree"] = 2
    overlay.write_text(json.dumps(payload))
    _, [(_, row)] = _validation_assignments(base, [str(overlay)])
    assert row["resolved_assignment_payload"]["tessera_serving_scope"]["tp_degree"] == 2
    payload.pop("tp_degree")
    payload["__prismaquant__"] = {"tessera_serving_scope": _SERVING_SCOPE}
    payload[misplaced] = {"tp_degree": 2}
    overlay.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unsupported.*TP degree"):
        _validation_assignments(base, [str(overlay)])


def test_tied_embeddings_complete_body_only_kl_validation(tmp_path, monkeypatch):
    import pickle
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prismaquant import validate_assignments_kl as kl

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32)
            self.body = torch.nn.Linear(4, 4, bias=False)
            self.body.weight = torch.nn.Parameter(torch.eye(4))

        def get_input_embeddings(self):
            return self.emb

        get_output_embeddings = get_input_embeddings

        def forward(self, tokens):
            return SimpleNamespace(logits=self.body(self.emb(tokens)) @ self.emb.weight.T)

    (tmp_path / "config.json").write_text('{"model_type":"qwen3","tie_word_embeddings":true}')
    recipe, probe, output = (tmp_path / name for name in ("recipe.json", "probe.pkl", "kl.json"))
    recipe.write_text('{"body":"BF16","lm_head":"BF16"}')
    probe.write_bytes(pickle.dumps({"stats": {
        "body": {"n_params": 16, "in_features": 4, "out_features": 4},
        "lm_head": {"n_params": 32, "in_features": 4, "out_features": 8},
    }}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5827)
        model = TiedModel().bfloat16()
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(kl, "stage_multimodal", lambda *args, **kwargs: (str(tmp_path), None))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: (
        model, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *args: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2]]),)))
    with TemporaryDirectory(dir="/var/tmp") as work:
        kl.main(["--model", str(tmp_path), "--base-assignment", str(recipe), "--assignment", str(recipe),
                 "--probe", str(probe), "--output", str(output), "--work-dir", work,
                 "--formats", "BF16", "--local-files-only", "--source-prefetch", "off"])
    row, = json.loads(output.read_text())["results"]
    assert row["kl_mean"] == pytest.approx(0, abs=1e-7)
    assert (row["bpp"], row["bpp_quantizable_params"], row["bpp_scope"]) == (
        16, 16, "body_assignment_tensor_payload")


@pytest.mark.parametrize("key,base_value,other_value", [
    ("export_container", "tessera", "compressed-tensors"),
    ("tessera_serving_scope", _SERVING_SCOPE | {"tp_degree": 2}, _SERVING_SCOPE | {"tp_degree": 1}),
])
def test_overlay_resolves_both_serving_metadata_locations(tmp_path, key, base_value, other_value):
    from prismaquant.validate_assignments_kl import _validation_assignments

    base, overlay = tmp_path / "base.json", tmp_path / "overlay.json"
    base.write_text(json.dumps({"body": "BF16", "__prismaquant__": {key: base_value}}))
    for top, reserved, error in (
        (base_value, {"unrelated": 1}, None),
        (base_value, {key: base_value}, None),
        (other_value, {"unrelated": 1}, "conflicts with the base assignment"),
        (base_value, {key: other_value}, "conflicts between top-level and reserved"),
    ):
        overlay.write_text(json.dumps({
            "assignment": {"body": "FP8_E4M3"}, key: top, "__prismaquant__": reserved,
        }))
        if error:
            with pytest.raises(ValueError, match=f"{key} {error}|conflicting.*TP degree"):
                _validation_assignments(base, [str(overlay)])
        else:
            _, [(assignment, row)] = _validation_assignments(base, [str(overlay)])
            assert assignment == {"body": "FP8_E4M3"}
            assert row["resolved_assignment_payload"][key] == base_value
