"""The cost consumer routes every name mapping through name_projection.

R5 consumer-cost migration: `_scan_source_dtype_manifest` lost its private
checkpoint->live->recipe builders (`_strip_weight_suffix`,
`_to_recipe_name`, `_packed_to_recipe_name`,
`_per_expert_packed_recipe_name`) and `decision_units` lost `_recipe_name`.
These tests pin the migrated contract:

- values are UNCHANGED versus the private spellings (same manifest keys,
  same kinds, MTP rows retained verbatim, visual keys declined);
- a profile accessor failure REFUSES (`NameProjectionError`) instead of
  silently skipping rows — the fail-closed direction requirement 3 demands;
- the packed-parent fold goes through the layer's
  `packed_parent_of_expert_param` (footprint.packed_expert_alias + the
  profile's own mapping), and does not exist without a caller-supplied
  profile.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from prismaquant import format_registry as fr
from prismaquant.allocator_candidates import _scan_source_dtype_manifest
from prismaquant.decision_units import block_id_from_qname, discover_units
from prismaquant.model_profiles import DefaultProfile
from prismaquant.model_profiles.qwen3 import Qwen3Profile
from prismaquant.name_projection import CHECKPOINT, LIVE, NameProjection, NameProjectionError


def _write_checkpoint(tmp_path, tensors: dict[str, torch.Tensor]) -> str:
    from safetensors.torch import save_file

    save_file(tensors, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def test_manifest_with_real_profile_matches_the_old_hardcoded_fallbacks(
    tmp_path,
) -> None:
    # With a real profile the old code consulted
    # checkpoint_to_live_name/live_to_recipe_name; with profile=None it
    # inlined the SAME rules as string surgery. The migrated scan builds the
    # projection over the supplied profile (or DefaultProfile when none), so
    # both call conventions must agree value-for-value.
    model_path = _write_checkpoint(tmp_path, {
        "model.layers.0.self_attn.q_proj.weight":
            torch.randn(4, 4, dtype=torch.bfloat16),
        # Umbrella-infix spelling must land on the stripped recipe key.
        "model.language_model.layers.1.self_attn.o_proj.weight":
            torch.randn(4, 4, dtype=torch.float32),
        # Visual towers are DECLARED out-of-graph: no row, not identity.
        "model.visual.encoder.patch_embed.weight":
            torch.randn(2, 2, dtype=torch.bfloat16),
    })
    expected = {
        "model.layers.0.self_attn.q_proj": "bf16",
        "model.layers.1.self_attn.o_proj": "f32",
    }
    assert _scan_source_dtype_manifest(model_path, profile=None) == expected
    assert (
        _scan_source_dtype_manifest(model_path, profile=DefaultProfile())
        == expected
    )


def test_manifest_keeps_mtp_rows_verbatim_under_a_real_profile(
    tmp_path,
) -> None:
    # MTP tensors are REAL source tensors stored under the recipe namespace
    # itself; profiles DECLINE mtp.* in checkpoint_to_live_name (DSv4 drops
    # them from the body map), but the manifest must keep them or the BF16
    # passthrough disappears again (--mtp-format=BF16 hard-failed before).
    model_path = _write_checkpoint(tmp_path, {
        "mtp.fc.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight":
            torch.randn(4, 4, dtype=torch.bfloat16),
    })
    expected = {
        "mtp.fc": "bf16",
        "mtp.layers.0.self_attn.q_proj": "bf16",
    }
    assert _scan_source_dtype_manifest(model_path, profile=None) == expected
    assert (
        _scan_source_dtype_manifest(model_path, profile=DefaultProfile())
        == expected
    )


def test_packed_parent_fold_routes_through_the_layer(tmp_path) -> None:
    # Per-expert INDEXED source keys fold their kind onto the packed recipe
    # parent the probe/cost actually enumerate — via the layer's
    # packed_parent_of_expert_param (footprint.packed_expert_alias + the
    # profile's declared mapping), not a local structural re-parse.
    model_path = _write_checkpoint(tmp_path, {
        "model.layers.0.mlp.experts.0.gate_proj.weight":
            torch.randn(8, 4, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.0.up_proj.weight":
            torch.randn(8, 4, dtype=torch.float32),
    })
    manifest = _scan_source_dtype_manifest(
        model_path, profile=DefaultProfile())
    # Own rows keep their names...
    assert manifest["model.layers.0.mlp.experts.0.gate_proj"] == "bf16"
    assert manifest["model.layers.0.mlp.experts.0.up_proj"] == "f32"
    # ...and the mixed kinds fold onto the shared packed parent as
    # heterogeneous (no byte-copy format may be admitted for it).
    assert manifest["model.layers.0.mlp.experts.gate_up_proj"] == (
        "heterogeneous"
    )
    # Without a caller-supplied profile there is NO declared mapping and
    # nothing folds (historical behavior).
    unfolded = _scan_source_dtype_manifest(model_path, profile=None)
    assert "model.layers.0.mlp.experts.gate_up_proj" not in unfolded


def test_profile_accessor_failure_refuses_instead_of_silently_skipping(
    tmp_path,
) -> None:
    # The old private mapper swallowed every accessor exception into an
    # empty recipe name and dropped the row — the wo_a shape. The layer
    # refuses; the refusal must propagate out of the scan.
    class BrokenProfile(DefaultProfile):
        def checkpoint_to_live_name(self, ckpt_key: str, *,
                                    multimodal: bool = False):
            raise RuntimeError("boom")

    model_path = _write_checkpoint(tmp_path, {
        "model.layers.0.self_attn.q_proj.weight":
            torch.randn(4, 4, dtype=torch.bfloat16),
    })
    try:
        _scan_source_dtype_manifest(model_path, profile=BrokenProfile())
    except NameProjectionError as exc:
        assert exc.code == "profile_accessor_failed"
        assert exc.source_namespace == "checkpoint"
        assert exc.target_namespace == "live"
    else:
        raise AssertionError(
            "a failing profile accessor was swallowed into a skipped row")


def test_decision_units_uses_the_shared_leaf_function() -> None:
    # decision_units._recipe_name is gone; the leaf rule lives once, in
    # name_projection. Pin the migrated call sites' values.
    from prismaquant.decision_units import (
        _decision_unit_name_from_graph_unit,
    )

    assert _decision_unit_name_from_graph_unit(
        "fused:model.layers.0.self_attn.qkv_proj.weight"
    ) == "model.layers.0.self_attn.qkv_proj"
    assert _decision_unit_name_from_graph_unit(
        "tensor:model.layers.1.mlp.down_proj.weight"
    ) == "model.layers.1.mlp.down_proj"


def test_packed_expert_owner_excludes_shared_experts() -> None:
    from prismaquant.name_projection import is_packed_expert_qname

    assert is_packed_expert_qname("model.layers.0.mlp.experts.gate_up_proj.weight")
    assert not is_packed_expert_qname("model.layers.0.mlp.shared_experts.gate_up_proj.weight")


# --- moved from test_consumer_probe_name_projection.py --------------------------------
# The shared name-projection layer the probe's name derivation used.
#
# Pins the NameProjection rules (2026-08-22, ``walker/consumer-probe``):
#
# 1. :meth:`NameProjection.block_id` is the shared
#    ``name_projection.block_id_from_qname`` rule, not a positional ``[:3]``
#    slice of the qname. On every qname shape reachable in this repo today the
#    two agree exactly.
# 2. The layer refuses to run without a profile: the constructor rejects
#    ``None`` rather than degrading every mapping to identity.
# 3. Names are logical whole-tensor facts: nothing accepts a TP degree.
#
# No GPU, no checkpoint weights, no network.

# --------------------------------------------------------------- block id


def test_packed_block_filter_matches_the_legacy_slice_on_reachable_shapes():
    """Value preservation: for every packed-experts qname this repo can
    produce today, NameProjection.block_id returns exactly what the old
    private `".".join(qname.split(".")[:3])` returned, so no stats row
    can gain or lose inclusion."""
    proj = NameProjection(Qwen3Profile())
    # NOTE: every live tree the probe can be handed today starts
    # with a two-component layer prefix (`model.layers`, `mtp.layers`),
    # so the `layers.<int>` pair sits at component depth 1 and the two
    # derivations coincide exactly. Deeper wrappers diverge (pinned as a
    # divergence below); a relative `layers.N...` root is a CHECKPOINT
    # spelling that never reaches this filter.
    for qname in (
        "model.layers.7.mlp.experts",          # body MoE block
        "model.layers.0.mlp.experts",          # first block
        "mtp.layers.0.ffn.experts",            # MTP shard wrapper
    ):
        assert proj.block_id(qname) == ".".join(qname.split(".")[:3])


def test_block_id_is_the_shared_rule_not_a_private_slice():
    """The projection delegates to the one shared block-id
    rule, and diverges from the legacy slice exactly where the slice was
    only correct by accident (a layer prefix deeper than two components).
    The divergence is the layer's explicit rule winning over a heuristic;
    it is documented in the migration report, not smuggled in."""
    acc_proj = NameProjection(Qwen3Profile())
    assert acc_proj.block_id("model.layers.2.self_attn.q_proj") == (
        block_id_from_qname("model.layers.2.self_attn.q_proj"))
    deep = "model.language_model.layers.7.mlp.experts"
    assert acc_proj.block_id(deep) == "model.language_model.layers.7"
    assert ".".join(deep.split(".")[:3]) != acc_proj.block_id(deep)


# ------------------------------------------------- construction refusal


def test_projection_seam_refuses_a_none_profile():
    """Requirement: a refusal propagates instead of degrading. The probe
    builds its projection from a resolved profile; if it ever handed the
    layer a None profile, construction itself must fail loudly."""
    with pytest.raises(ValueError):
        NameProjection(None)


def test_projection_seam_carries_no_tp_degree():
    """TP invariant 1: names are logical whole-tensor facts; nothing in
    the seam accepts a rank/shard/degree."""
    assert not hasattr(NameProjection(Qwen3Profile()), "tp_degree")
    with pytest.raises(TypeError):
        NameProjection(Qwen3Profile(), tp_degree=8)  # type: ignore[call-arg]


def test_live_to_source_refuses_a_missing_profile_name(monkeypatch):
    profile = Qwen3Profile()
    monkeypatch.setattr(profile, "source_tensor_name", lambda name: None)
    projection = NameProjection(profile)
    name = "model.layers.0.mlp.down_proj.weight"
    with pytest.raises(NameProjectionError) as caught:
        projection.live_to_source(name)
    error = caught.value
    assert error.code == "malformed_profile_result"
    assert error.name == name
    assert error.source_namespace == LIVE
    assert error.target_namespace == CHECKPOINT
    assert error.tried == ("ModelProfile.source_tensor_name",)


# --- moved from test_decision_units.py ------------------------------------------------

class _QwenMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(64, 128, bias=False)
        self.up_proj = nn.Linear(64, 128, bias=False)
        self.down_proj = nn.Linear(128, 64, bias=False)


class _QwenLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _QwenMlp()


class _QwenToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_QwenLayer()])


class _PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(2, 128, 64))
        self.down_proj = nn.Parameter(torch.zeros(2, 64, 64))


class _QwenMoeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = _PackedExperts()


class _QwenMoeToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_QwenMoeLayer()])


def _units_by_name(blocks):
    return {
        unit.name: unit
        for units in blocks.values()
        for unit in units
    }


def test_discover_units_uses_model_graph_fused_groups():
    formats = [fr.get_format("NVFP4"), fr.get_format("BF16")]
    blocks, singletons, n_params = discover_units(
        _QwenToy(),
        Qwen3Profile(),
        formats,
    )
    units = _units_by_name(blocks)

    assert singletons == []
    fused = units["model.layers.0.mlp.gate_up_proj"]
    assert fused.member_qnames == (
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
    )
    assert {option.fmt for option in fused.options} == {"NVFP4", "BF16"}
    assert n_params["model.layers.0.mlp.gate_up_proj"] == 2 * 64 * 128

    down = units["model.layers.0.mlp.down_proj"]
    assert down.member_qnames == ("model.layers.0.mlp.down_proj",)


def test_discover_units_uses_configured_serving_profile_by_default():
    formats = [
        fr.get_format("MXFP4"),
        fr.get_format("NVFP4"),
        fr.get_format("BF16"),
    ]

    blocks, _singletons, _n_params = discover_units(
        _QwenToy(),
        Qwen3Profile(),
        formats,
    )
    fused = _units_by_name(blocks)["model.layers.0.mlp.gate_up_proj"]
    assert {option.fmt for option in fused.options} == {"NVFP4", "BF16"}

    research_blocks, _singletons, _n_params = discover_units(
        _QwenToy(),
        Qwen3Profile(),
        formats,
        target_profile="research",
    )
    research_fused = _units_by_name(research_blocks)[
        "model.layers.0.mlp.gate_up_proj"
    ]
    assert {option.fmt for option in research_fused.options} == {
        "MXFP4",
        "NVFP4",
        "BF16",
    }


def test_discover_units_groups_packed_experts_for_cooptimization():
    formats = [fr.get_format("NVFP4"), fr.get_format("BF16")]

    blocks, singletons, n_params = discover_units(
        _QwenMoeToy(),
        Qwen3Profile(),
        formats,
    )
    units = _units_by_name(blocks)

    assert singletons == []
    packed = units["model.layers.0.mlp.experts"]
    assert packed.member_qnames == (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
    )
    assert {option.fmt for option in packed.options} == {"NVFP4", "BF16"}
    assert n_params["model.layers.0.mlp.experts"] == (
        2 * 128 * 64 + 2 * 64 * 64
    )


def test_decision_pair_keys_canonicalize_formats_and_require_separator():
    from prismaquant.decision_units import SCHEMA, parse_payload

    pair = {"unit_a": "a", "unit_b": "b", "omega_ij": {"nvfp4__bf16": 0.25}}
    payload = {"schema": SCHEMA, "blocks": {"block": {"pairs": [pair]}}}
    blocks, singletons, pairs = parse_payload(payload)
    assert blocks == {"block": []} and singletons == []
    parsed, = pairs["block"]
    assert (parsed.unit_a, parsed.unit_b, parsed.block_id) == ("a", "b", "block")
    assert parsed.omega_ij == {("NVFP4", "BF16"): 0.25}
    pair["omega_ij"] = {"NVFP4": 0.25}
    try:
        parse_payload(payload)
    except ValueError as exc:
        assert "invalid pair key" in str(exc)
    else:
        raise AssertionError("pair key without a separator was accepted")
