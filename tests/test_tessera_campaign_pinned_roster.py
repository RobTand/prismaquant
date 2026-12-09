"""A Tessera census over a scoped roster of profile-pinned Linears (PQ #1843).

GLM-5.3 attention is pinned in ``glm5_next``, and a global unpin would change the roster of
every GLM re-run from main. ``--allow-pinned`` lifts named pins for one campaign (the
allocator's grammar), ``--pinned-roster-only`` keeps only what it lifts, and the census
records the lift so a run under another lift refuses it. Unset, nothing changes.
"""

import argparse
import json

import pytest

from prismaquant.nvfp4_activation_contract import ActivationScaleContractError
from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant import tessera_campaign_wire as campaign_wire
from prismaquant import tessera_calibration_forward as calibration_forward
from prismaquant import tessera_campaign as tc
from prismaquant.model_profiles.glm5_next import Glm5NextProfile
from types import ModuleType, SimpleNamespace
import sys
import importlib.metadata
import prismaquant

P = "model.language_model.layers."
KDA = ("q_proj", "k_proj", "v_proj", "b_proj", "forget_gate.f_a_proj", "forget_gate.f_b_proj",
       "g_a_proj", "g_b_proj", "o_proj")
MLA = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
INDEXER = ("indexer.wq_b", "indexer.wk", "indexer.weights_proj")
#: every attention Linear except the DSA indexer (no AURA cotangent: PQ #1842)
ATTENTION = ("self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.b_proj,f_a_proj,"
             "f_b_proj,self_attn.g_a_proj,self_attn.g_b_proj,self_attn.o_proj,self_attn.q_a_proj,"
             "self_attn.q_b_proj,self_attn.kv_a_proj_with_mqa,self_attn.kv_b_proj")


def _names():
    """A GLM-shaped Linear roster: dense KDA layer 0, MLA layer 3 with the indexer, KDA layer 4."""
    kda0 = [f"{P}0.self_attn.{leaf}" for leaf in KDA]
    dense0 = [f"{P}0.mlp.{r}" for r in ("gate_proj", "up_proj", "down_proj")]
    mla3 = [f"{P}3.self_attn.{leaf}" for leaf in MLA]
    idx3 = [f"{P}3.self_attn.{leaf}" for leaf in INDEXER]
    moe3 = [f"{P}3.mlp.gate", *(f"{P}3.mlp.shared_experts.{r}" for r in ("gate_proj", "up_proj", "down_proj"))]
    kda4 = [f"{P}4.self_attn.{leaf}" for leaf in KDA]
    head = ["lm_head", "model.language_model.embed_tokens"]
    return {"kda": kda0 + kda4, "mla": mla3, "indexer": idx3, "dense": dense0,
            "shared": moe3[1:], "router": moe3[:1], "head": head,
            "all": kda0 + dense0 + mla3 + idx3 + moe3 + kda4 + head}


@pytest.fixture(scope="module")
def profile():
    result = Glm5NextProfile()
    result._declare_config_document({"text_config": {"layer_types": ["linear_attention"] * 3
                                                   + ["deepseek_sparse_attention", "linear_attention"]}})
    return result


def test_unset_roster_is_the_body_campaign_roster(profile):
    n = _names()
    roster = tc.campaign_roster(n["all"], profile)
    assert set(roster.dense) == set(n["dense"] + n["shared"])
    assert set(roster.pinned) == set(n["kda"] + n["mla"] + n["indexer"] + n["router"])
    assert roster.lifted == ()


def test_pinned_roster_only_prices_attention_and_keeps_the_indexer_pinned(profile):
    n = _names()
    roster = tc.campaign_roster(n["all"], profile, allow_pinned=ATTENTION, pinned_roster_only=True)
    assert set(roster.dense) == set(roster.lifted) == set(n["kda"] + n["mla"])
    assert set(roster.pinned) == set(n["indexer"] + n["router"])
    # every member of a runtime-fused module is lifted with its siblings
    for layer, group in ((0, "in_proj_qkvbfg_a"), (3, "fused_qkv_a_proj")):
        members = [name for name in n["all"]
                   if profile.fused_sibling_group(name) == f"{P}{layer}.self_attn.{group}"]
        assert members and set(members) <= set(roster.lifted)


def test_allow_pinned_without_only_adds_attention_to_the_body(profile):
    n = _names()
    roster = tc.campaign_roster(n["all"], profile, allow_pinned=ATTENTION)
    assert set(roster.dense) == set(n["dense"] + n["shared"] + n["kda"] + n["mla"])
    assert set(roster.lifted) == set(n["kda"] + n["mla"])


def test_a_token_that_lifts_nothing_refuses(profile):
    with pytest.raises(ValueError, match="lift no profile-pinned Linear.*self_attn.qq_proj"):
        tc.campaign_roster(_names()["all"], profile, allow_pinned=ATTENTION + ",self_attn.qq_proj",
                           pinned_roster_only=True)
    # an unpinned name is not a lift either: the token must name a pin
    with pytest.raises(ValueError, match="shared_experts.down_proj"):
        tc.campaign_roster(_names()["all"], profile, allow_pinned="shared_experts.down_proj")


def test_pinned_roster_only_requires_a_lift(profile, tmp_path, capsys):
    with pytest.raises(ValueError, match="requires --allow-pinned"):
        tc.campaign_roster(_names()["all"], profile, pinned_roster_only=True)
    with pytest.raises(SystemExit) as exit_info:
        tc.main(["--pinned-roster-only", "--model", "m", "--out", str(tmp_path / "o.pkl"),
                 "--cache-dir", str(tmp_path)])
    assert exit_info.value.code == 2
    assert "--pinned-roster-only requires --allow-pinned" in capsys.readouterr().err


def _census(tmp_path, args, roster, name="census.json"):
    payload = tc.calibration_census(
        {"u": 3}, {"u": 1.0}, args=args, groups={"u": ["u"]}, dense_targets=["u"],
        expert_targets=[], shapes={"u": (2, 2)}, identity={"text_sha256": "t", "fit_ids_sha256": "f"},
        pinned_roster=tc.pinned_roster_block(args, roster))
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path, payload


def _args(**kw):
    unset = dict(allow_pinned=None, pinned_roster_only=False, calibration_input_receipt=None)
    return argparse.Namespace(model="m", nsamples=4, seqlen=8, seed=0, layer_stride=1,
                              **{**unset, **kw})


def test_census_records_the_lift_and_refuses_another(tmp_path, profile):
    roster = tc.campaign_roster(_names()["all"], profile, allow_pinned=ATTENTION, pinned_roster_only=True)
    lifted = _args(allow_pinned=ATTENTION, pinned_roster_only=True)
    path, payload = _census(tmp_path, lifted, roster)
    block = payload["pinned_roster"]
    assert block["schema"] == tc.PINNED_ROSTER_SCHEMA
    assert block["pinned_roster_only"] is True
    assert block["lifted"] == sorted(roster.lifted)
    assert tc.load_calibration_census(path, request=lifted)["counts"] == {"u": 3}
    for other in (_args(), _args(allow_pinned=ATTENTION, pinned_roster_only=False),
                  _args(allow_pinned="self_attn.o_proj", pinned_roster_only=True)):
        with pytest.raises(RuntimeError, match="must be the same scope"):
            tc.load_calibration_census(path, request=other)


def test_a_body_census_carries_no_block_and_refuses_a_lifted_run(tmp_path, profile):
    roster = tc.campaign_roster(_names()["all"], profile)
    path, payload = _census(tmp_path, _args(), roster)
    assert "pinned_roster" not in payload
    tc.load_calibration_census(path, request=_args())
    for missing in ("allow_pinned", "pinned_roster_only"):
        # A request that cannot state its roster fails loudly; it is never
        # read as an unlifted one.
        partial = _args()
        delattr(partial, missing)
        with pytest.raises(AttributeError, match=missing):
            tc.load_calibration_census(path, request=partial)
    with pytest.raises(RuntimeError, match="must be the same scope"):
        tc.load_calibration_census(path, request=_args(allow_pinned=ATTENTION, pinned_roster_only=True))


def test_unset_flags_leave_the_checkpoint_identity_unchanged(monkeypatch):
    class Api:
        @staticmethod
        def encoder_source_sha256():
            return "encoder"

        @staticmethod
        def tensor_identity(tensor):
            return {"id": tensor}

    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api', lambda: Api)
    monkeypatch.setattr(tc.th, "encoder_recipe", lambda: {"recipe": 1})
    monkeypatch.setattr("prismaquant.production_weight_cache._production_cache_source_sha256",
                        lambda: "package")
    base = dict(model="m", layer_stride=1, out="o", cache_dir="c", checkpoint="k",
                deadline_seconds=0.0, units=None, calibration_census=None, census_out=None,
                seed_checkpoint=None, seed_wire_dir=None)

    def identity(**extra):
        return tc.campaign_checkpoint_identity(
            weights={"a": "wa"}, acts={"a": None}, hessians={"a": None}, menus={"a": []},
            settings=dict(**base, **extra), calibration_identity={"text_sha256": "t"},
            serving_scope=None, static_scales={}, static_scale_policy="policy")

    before = identity()
    assert identity(allow_pinned=None, pinned_roster_only=False) == before
    lifted = identity(allow_pinned=ATTENTION, pinned_roster_only=True)
    assert lifted["settings"]["allow_pinned"] == ATTENTION
    assert lifted["settings"]["pinned_roster_only"] is True
    assert lifted != before


def test_sparse_query_does_not_share_a_kda_menu():
    profile = Glm5NextProfile()
    profile._declare_config_document({"text_config": {"layer_types": ["deepseek_sparse_attention"],
                                                    "q_lora_rank": None}})
    query = P + "0.self_attn.q_proj"
    assert profile.fused_sibling_group(query) is None
    assert tc.resolve_anchor_groups([query], profile=profile, expert_members={}) == {
        "u:" + query: [query]}


def test_explicit_roster_covers_every_commissioned_projection(profile):
    names = _names()
    visual = ["model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.attn.proj",
              "model.visual.blocks.0.mlp.gate_proj", "model.visual.blocks.0.mlp.up_proj",
              "model.visual.blocks.0.mlp.down_proj", "model.visual.merger.proj",
              "model.visual.merger.gate_proj", "model.visual.merger.up_proj",
              "model.visual.merger.down_proj"]
    selected = names["kda"] + names["mla"] + names["indexer"] + names["router"] + visual
    roster = tc.campaign_roster(names["all"] + visual, profile,
                               allow_pinned=','.join(selected), pinned_roster_only=True)
    assert set(roster.dense) == set(roster.lifted) == set(selected)


@pytest.mark.parametrize("with_images", [False, True])
def test_named_glm_vision_campaign_observes_image_rows(tmp_path, monkeypatch, profile, with_images):
    from hashlib import sha256

    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    from prismaquant import model_profiles

    name = "model.visual.blocks.0.attn.proj"
    model = torch.nn.Module()
    parent = model
    for part in name.split(".")[:-1]:
        parent.add_module(part, torch.nn.Module())
        parent = getattr(parent, part)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        parent.proj = torch.nn.Linear(4, 4, bias=False)
    pixels = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    grid = torch.tensor([[1, 1, 2]])

    def features(*, pixel_values, image_grid_thw):
        torch.testing.assert_close(image_grid_thw, grid)
        return parent.proj(pixel_values)

    model.get_image_features = features
    monkeypatch.setattr(model_profiles, "detect_profile", lambda _: profile)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(tc, "_start_encoder_source_seal_ahead", lambda *_: None)
    monkeypatch.setattr(tc, "_calibration_tokens",
                        lambda *_: pytest.fail("Vision scope entered the text sampler."))
    args = ["--model", "fixture", "--out", str(tmp_path / "cost.pkl"),
            "--cache-dir", str(tmp_path), "--allow-pinned", name, "--pinned-roster-only",
            "--hessian", "off", "--menu-mode", "research"]
    if not with_images:
        with pytest.raises(RuntimeError, match="require --vision-calibration"):
            tc.main(args)
        assert not (tmp_path / "cost.pkl").exists()
        return
    path = tmp_path / "images.safetensors"
    save_file({"pixel_values": pixels, "image_grid_thw": grid}, path)
    digest = sha256(path.read_bytes()).hexdigest()

    def price(_request, *, statistics, hessian_identity, **_):
        assert statistics.token_counts == {name: 2}
        torch.testing.assert_close(statistics.rows[name], pixels)
        assert hessian_identity["calibration_input"]["artifact_sha256"] == digest
        return 0

    monkeypatch.setattr(tc, "run_loaded_campaign", price)
    assert tc.main([*args, "--vision-calibration", str(path),
                    "--vision-calibration-sha256", digest]) == 0
    with pytest.raises(ValueError, match="vision calibration SHA256 mismatch"):
        tc.main([*args, "--vision-calibration", str(path),
                 "--vision-calibration-sha256", "0" * 64])


def test_real_router_uses_the_existing_dense_capture_without_a_model_change():
    from types import SimpleNamespace
    import torch
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextTopkRouter
    router = Glm5NextTextTopkRouter(SimpleNamespace(num_experts_per_tok=2, num_local_experts=4,
        hidden_size=4, routed_scaling_factor=1.0, n_group=1, topk_group=1, norm_topk_prob=True))
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.mlp = torch.nn.Module()
    model.model.mlp.gate = router
    name = "model.mlp.gate"
    profile = Glm5NextProfile()
    assert profile.campaign_dense_owner_names(model) == [name]
    from prismaquant.cost_streaming import StreamedCausalLM
    source = object.__new__(StreamedCausalLM)
    source.model, source.profile, source.dtype = model, profile, router.weight.dtype
    source.context = SimpleNamespace(buffer_dtypes={name + ".weight": router.weight.dtype})
    assert source.selected_weight_specs([name]) == {
        name: ((4, 4), router.weight.dtype, router.weight.numel() * router.weight.element_size())}
    x = torch.arange(8).reshape(2, 4).bfloat16()
    original_weight = router.weight.detach().clone()
    before = router(x)
    rows, hessian, counts, maxima = calibration_forward.capture_activation_statistics(
        model, [name], [x], 2, "cpu", want_hessian=True, forward_batch=router)
    assert torch.equal(rows[name], x.float())
    assert torch.equal(hessian[name], x.float().t() @ x.float())
    assert counts[name] == 2 and maxima[name] == 7.0
    after = router(x)
    assert before[0].dtype == after[0].dtype == torch.float32
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert torch.equal(router.weight, original_weight)


@pytest.mark.parametrize("selection", [None, "router", "all"])
def test_campaign_scope_records_and_selects_glm_projection_owners(profile, selection):
    from types import SimpleNamespace
    import torch
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextTopkRouter

    names = _names()
    body = names["dense"] + names["shared"]
    owners = (names["kda"] + names["mla"] + names["indexer"] + names["router"]
              + ["model.visual.blocks.0.attn.proj", "model.visual.merger.down_proj", P + "45.eh_proj"])
    router_name, = names["router"]
    model = torch.nn.Module()
    with torch.device("meta"):
        for name in body + owners + names["head"]:
            parent = model
            *parts, leaf = name.split(".")
            for part in parts:
                if not hasattr(parent, part):
                    parent.add_module(part, torch.nn.Module())
                parent = getattr(parent, part)
            owner = (Glm5NextTextTopkRouter(SimpleNamespace(
                num_experts_per_tok=2, num_local_experts=4, hidden_size=4,
                routed_scaling_factor=1.0, n_group=1, topk_group=1, norm_topk_prob=True))
                if name == router_name else torch.nn.Linear(4, 4, bias=False))
            parent.add_module(leaf, owner)
    selected = {None: [], "router": [router_name], "all": owners}[selection]
    request = tc.CampaignScopeRequest(
        model="m", nsamples=1, seqlen=4, seed=0, calibration_input_receipt=None,
        layer_stride=1, allow_pinned=",".join(selected) or None, pinned_roster_only=False,
        census_out=None, calibration_census=None, units=None, research_exact_member=None,
        rate_band=None, max_rounds=1, seed_checkpoint=None, seed_wire_dir=None,
        capture_calibration_out=None, calibration_cache=None, family_restriction=None)
    scope = tc.resolve_campaign_scope(request, model, profile, mode="research", device="cpu",
        serving_target=None, selected_capture_census=None, capture_unit_names=None, acquisition=None)
    assert set(scope.dense_targets) == set(body + selected)
    assert set(scope.roster.lifted) == set(selected)
    payload = tc.campaign_population_block(
        dense_targets=scope.dense_targets, expert_targets=[], dense_all=scope.roster.dense,
        pinned=scope.roster.pinned, population=scope.population, layer_stride=1, costs={}, menus={})
    assert set(payload["omitted"]["pinned"]) == set(owners) - set(selected)


@pytest.mark.parametrize("leaf,shape,extra_bytes", [
    ("indexer.weights_proj", (32, 64), 32 * 64 * 4),
    ("indexer.wk", (64, 64), 0),
    ("kv_b_proj", (128, 64), 128 * 64 * 2),
])
def test_direct_consumer_prices_charge_the_final_buffer_once(
        monkeypatch, tmp_path, profile, leaf, shape, extra_bytes):
    import torch
    from types import SimpleNamespace
    from prismaquant import tessera_render
    from prismaquant.format_registry import get_format
    from tessera import projection

    name = P + "3.self_attn." + leaf
    fmt = "TESSERA_E4M3_K1_R1024"
    source = torch.zeros(shape, dtype=torch.bfloat16)
    monkeypatch.setattr(tessera_render, "encode_tessera_unit",
                        lambda *_args, **_kwargs: (source, b"wire"))
    monkeypatch.setattr(projection, "direct_consumer_weight",
                        lambda *_args, **_kwargs: source)
    anchor = cell_measurement.measure_cell(qname=name, weight=source,
        activations=torch.ones(2, shape[1]), format_name=fmt,
        cache=SimpleNamespace(weights={}, cache_dir=None), wire_dir=tmp_path,
        hessian_required=False, structure="dense", profile=profile)
    assert anchor.memory_bytes == get_format(fmt).memory_bytes_for_shape(shape) + extra_bytes
    assert anchor.wire_bytes == len(b"wire")


def test_t8_head_screen_does_not_quantize_its_fp32_input(profile):
    import torch
    from prismaquant.production_weight_cache import _local_forward_render_score
    prefix = P + "3.self_attn.indexer."
    head = cell_measurement.CellRecipe.prepare(qname=prefix + "weights_proj", format_name="TESSERA_E4M3_K1_R1024",
        activation_kwargs_for=None, hessian_required=False, static_input_scale=None, structure="dense",
        profile=profile)
    key = cell_measurement.CellRecipe.prepare(qname=prefix + "wk", format_name="TESSERA_E4M3_K1_R1024",
        activation_kwargs_for=None, hessian_required=False, static_input_scale=None, structure="dense",
        profile=profile)
    x = torch.linspace(0.013, 1.073, 32).reshape(1, 32)
    weight = torch.eye(32)
    head_score = _local_forward_render_score(reference_weight=weight, rendered_weight=weight,
        activations=x, activation_quantize=head.activation_qdq, activation_max_abs=None)
    key_score = _local_forward_render_score(reference_weight=weight, rendered_weight=weight,
        activations=x, activation_quantize=key.activation_qdq, activation_max_abs=None)
    assert head_score == (0.0, "output_mse", False, False)
    assert key_score[0] > 0 and key_score[2] is True


def test_explicit_fp32_cache_keeps_the_direct_head_values():
    import torch
    from prismaquant.production_weight_cache import _store_rendered_weight_entry
    value = torch.tensor([[0.1234567, 1.0034567]], dtype=torch.float32)
    weights = {}
    kwargs = dict(weights=weights, cache_dir_path=None, qname=P + "3.self_attn.indexer.weights_proj",
                  fmt="TESSERA_E4M3_K1_R1024", tensor=value, weight_dtype=torch.float32)
    _store_rendered_weight_entry(**kwargs, preserve_fp32=True)
    retained = next(iter(weights.values()))
    assert retained.dtype == torch.float32 and torch.equal(retained, value)
    _store_rendered_weight_entry(**kwargs)
    retained = next(iter(weights.values()))
    assert retained.dtype == torch.bfloat16 and torch.equal(retained, value.bfloat16())


@pytest.mark.parametrize("format_name, route_family", [
    ("TESSERA_E4M3_K1_R1024", "TESSERA_FP8"),
    ("TESSERA_BF16_K1_R1792", "TESSERA_BF16")])
@pytest.mark.parametrize("leaf,module,role,contract,dtype_name", [
    ("indexer.weights_proj", "indexer.wk_weights_proj", "weights_proj", "a32", "float32"),
    ("kv_b_proj", "kv_b_proj", "kv_b_proj", "a16", "bfloat16"),
])
def test_direct_wire_decoder_cache_and_screen_agree(
        tmp_path, profile, format_name, route_family, leaf, module, role, contract, dtype_name):
    import torch
    from prismaquant.production_weight_cache import ProductionWeightCache, _local_forward_render_score
    from tessera.projection import direct_consumer_weight
    name = P + "3.self_attn." + leaf
    source = torch.randn(32, 32, generator=torch.Generator().manual_seed(17)).bfloat16()
    original = source.clone()
    inputs = torch.randn(2, 32, generator=torch.Generator().manual_seed(19)).bfloat16()
    cache_dir, wire_dir = tmp_path / "cache", tmp_path / "wire"
    cache_dir.mkdir()
    wire_dir.mkdir()
    cache = ProductionWeightCache(weights={}, levers={}, cache_dir=str(cache_dir), metadata={})
    anchor = cell_measurement.measure_cell(qname=name, weight=source, activations=inputs, format_name=format_name,
        cache=cache, wire_dir=wire_dir, hessian_required=False, structure="dense", profile=profile)
    blob = next(wire_dir.glob("*.tessera")).read_bytes()
    decoded = direct_consumer_weight(blob, P + "3.self_attn." + module, role, route_family)
    retained = torch.load(cache_dir / cache.weights[(name, format_name)], weights_only=True)
    assert decoded.dtype == retained.dtype == getattr(torch, dtype_name)
    assert torch.equal(decoded, retained)
    score = _local_forward_render_score(reference_weight=source, rendered_weight=retained,
        activations=inputs, activation_quantize=lambda x: x, activation_max_abs=None)
    assert anchor.dloss == score[0]
    assert anchor.activation_contract == contract and anchor.activation_quantized is False
    assert anchor.wire_bytes == len(blob)
    assert torch.equal(source, original)


def test_direct_consumer_contract_refuses_a_missing_profile():
    for leaf in ("kv_b_proj", "indexer.weights_proj"):
        name = P + "3.self_attn." + leaf
        with pytest.raises(ActivationScaleContractError, match="profile"):
            cell_measurement.CellRecipe.prepare(qname=name, format_name="TESSERA_E4M3_K1_R1024",
                activation_kwargs_for=None, hessian_required=False, static_input_scale=None)


@pytest.mark.parametrize("name", [P + "3.self_attn.q_proj", P + "3.self_attn.indexer.wk", "lm_head"])
def test_unrelated_names_keep_a_missing_profile_meaning_no_contract(name):
    recipe = cell_measurement.CellRecipe.prepare(qname=name, format_name="TESSERA_E4M3_K1_R1024",
        activation_kwargs_for=None, hessian_required=False, static_input_scale=None)
    assert recipe.direct_contract is None


def test_measure_anchor_direct_leaf_without_profile_refuses_before_encode(tmp_path):
    import torch
    from prismaquant.production_weight_cache import ProductionWeightCache
    name = P + "3.self_attn.indexer.weights_proj"
    weight = torch.randn(32, 32, dtype=torch.bfloat16)
    inputs = torch.randn(2, 32, dtype=torch.bfloat16)
    cache_dir, wire_dir = tmp_path / "cache", tmp_path / "wire"
    cache_dir.mkdir()
    wire_dir.mkdir()
    cache = ProductionWeightCache(weights={}, levers={}, cache_dir=str(cache_dir), metadata={})
    with pytest.raises(ActivationScaleContractError, match="profile"):
        cell_measurement.measure_cell(qname=name, weight=weight, activations=inputs,
            format_name="TESSERA_E4M3_K1_R1024", cache=cache, wire_dir=wire_dir,
            hessian_required=False, structure="dense")
    assert list(wire_dir.glob("*.tessera")) == []
    assert cache.weights == {}


# --- moved from test_tessera_campaign_pins.py -----------------------------------------------
# The campaign's priced population must obey the profile's immutable floor.

class _CaptureBoundaryReached(Exception):
    pass


@pytest.mark.parametrize("custom_pin", [False, True])
def test_main_excludes_exactly_the_existing_profile_pins(monkeypatch, tmp_path, custom_pin):
    torch = pytest.importorskip("torch")
    # ``tessera_campaign.main`` imports ``format_registry`` (compressed_tensors,
    # which needs the real ``transformers``) on first use.  Load it before the
    # fake ``transformers`` below replaces the real module, so this file does
    # not depend on an earlier test having imported it.
    from prismaquant import format_registry  # noqa: F401
    from prismaquant import model_profiles, tessera_campaign, tessera_render
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([layer])
    layer.conv = torch.nn.Module()
    layer.conv.in_proj = torch.nn.Linear(4, 4)
    layer.conv.out_proj = torch.nn.Linear(4, 4)
    layer.feed_forward = torch.nn.Module()
    layer.feed_forward.gate = torch.nn.Linear(4, 4)
    layer.feed_forward.w1 = torch.nn.Linear(4, 4)
    layer.self_attn = torch.nn.Module()
    layer.self_attn.q_proj = torch.nn.Linear(4, 4)
    profile = Lfm2MoeProfile()
    if custom_pin:
        monkeypatch.setattr(profile, "pinned_names", lambda: ("self_attn.q_proj.weight",))
    expected = {name for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear) and not profile.is_pinned_name(name)}
    assert len(expected) == (4 if custom_pin else 2)

    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: model)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(model_profiles, "detect_profile", lambda _path: profile)
    monkeypatch.setattr(tessera_render, "tessera_encoder_hessian_status",
                        lambda: {"accepted": True})
    monkeypatch.setattr(tessera_campaign, "_calibration_tokens",
                        lambda *_args: ([], "synthetic calibration"))

    def capture(_model, targets, *_args, **_kwargs):
        assert set(targets) == expected, "campaign attempted to price profile-pinned Linears"
        raise _CaptureBoundaryReached

    monkeypatch.setattr(calibration_forward, "capture_activation_statistics", capture)
    with pytest.raises(_CaptureBoundaryReached):
        tessera_campaign.main([
            "--model", "synthetic-profile", "--out", str(tmp_path / "cost.pkl"),
            "--cache-dir", str(tmp_path / "cache"), "--hessian", "off",
            "--menu-mode", "research",
        ])


# --- moved from test_tessera_canonical_census.py --------------------------------------------
# Canonical census provenance comes from the loaded model, not CLI labels.

def _census_fixture(monkeypatch,tmp_path):
    import torch
    from transformers import AutoModelForCausalLM
    from prismaquant import model_profiles, tessera_calibration_forward, tessera_campaign as tc, tessera_render

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = torch.nn.Linear(256, 32, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.model.layers[0].proj.weight.copy_(
            torch.randn(32, 256, generator=torch.Generator().manual_seed(186)))
    model.config = SimpleNamespace(_attn_implementation='eager')
    unit = 'model.layers.0.proj'
    tokens = [torch.ones(1, 256, dtype=torch.long)]
    rows = torch.randn(4, 256, generator=torch.Generator().manual_seed(183))
    hessian = torch.eye(256)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: model)
    monkeypatch.delenv('PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE', raising=False)
    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: model_profiles.DefaultProfile())
    monkeypatch.setattr(tessera_render, 'tessera_encoder_hessian_status',
                        lambda: dict(accepted=True, reason='CPU test fixture', kwargs=[], recipe={}))
    monkeypatch.setattr(tc, '_calibration_tokens', lambda *a: (tokens, 'one draw'))
    monkeypatch.setattr(tessera_calibration_forward, 'capture_activation_statistics',
                        lambda *a, want_hessian, **kw: (
                            {unit: rows}, {unit: hessian} if want_hessian else {},
                            {unit: len(rows) if want_hessian else 0}, {unit: 3.0}))
    monkeypatch.setattr(tc, 'expand_menus_for_targets',
                        lambda weights, targets, **kw: {name: [] for name in targets})

    def cost_payload(anchors, *args, provenance, **kwargs):
        assert not anchors, "unverified checkpoint anchors reached the current cost payload"
        return {**provenance, 'costs': {}, 'formats': []}

    monkeypatch.setattr(tc, 'campaign_cost_payload', cost_payload)
    contract = dict(schema='prismaquant.pretrained_initialization.v1',
        scope='checkpoint_missing_state',status='completed',
        transformers_version=importlib.metadata.version('transformers'))
    calls = []
    def getter(actual):
        assert actual is model
        calls.append(actual)
        return dict(contract)
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',getter)
    path = tmp_path/'census.json'
    argv = ['--model', 'synthetic-current-model', '--out', str(tmp_path / 'cost.pkl'),
            '--cache-dir', str(tmp_path / 'cache'), '--checkpoint', str(tmp_path / 'campaign.anchors.json'),
            '--hessian', 'off', '--menu-mode', 'research', '--max-rounds', '1', '--census-out', str(path)]
    return tc, argv, model, contract, calls, path


def test_census_binds_actual_model_initialization_and_backend(monkeypatch,tmp_path):
    import torch
    tc,argv,model,contract,calls,path = _census_fixture(monkeypatch,tmp_path)
    assert tc.main([*argv,'--attention-implementation','eager']) == 0
    census = json.loads(path.read_text())
    assert calls == [model]
    assert census['model_load_contract'] == contract
    assert census['attention_implementation'] == 'eager'
    assert census['capture_runtime'] == dict(torch=torch.__version__,cuda=torch.version.cuda,
        transformers=importlib.metadata.version('transformers'))


def test_census_refuses_unrequested_backend(monkeypatch,tmp_path):
    tc,argv,model,contract,calls,path = _census_fixture(monkeypatch,tmp_path)
    with pytest.raises(SystemExit,match='2'):
        tc.main(argv)
    assert not calls and not path.exists()
    model.config._attn_implementation = 'sdpa'
    with pytest.raises(RuntimeError,match='backend differs'):
        tc.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()


def test_census_refuses_model_without_initialization_evidence(monkeypatch,tmp_path):
    tc,argv,model,contract,calls,path = _census_fixture(monkeypatch,tmp_path)
    def refuse(model):
        raise ValueError('Missing or invalid pretrained initialization contract')
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',refuse)
    with pytest.raises(ValueError,match='initialization contract'):
        tc.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()


# --- moved from test_tessera_campaign_head_roster.py ----------------------------------------
# The campaign includes an output head only when the pinned lane admits it.

def _linears(layer, group, leaves):
    return tuple(f"model.language_model.layers.{layer}.{group}.{leaf}" for leaf in leaves.split())


_KDA = "q_proj k_proj v_proj b_proj forget_gate.f_a_proj forget_gate.f_b_proj g_a_proj g_b_proj o_proj"
_MLP = "gate_proj up_proj down_proj"
_DENSE = _linears(0, "mlp", _MLP)
_SHARED = _linears(3, "mlp.shared_experts", _MLP)
_GLM_LINEARS = (
    *_linears(0, "self_attn", _KDA), *_DENSE,
    *_linears(3, "self_attn", "q_a_proj q_b_proj kv_a_proj_with_mqa kv_b_proj o_proj"),
    *_linears(3, "self_attn.indexer", "wq_b wk weights_proj"),
    *_linears(3, "mlp", "gate"), *_SHARED, *_linears(4, "self_attn", _KDA),
    "lm_head", "model.language_model.embed_tokens",
)


@pytest.mark.parametrize("admitted", [False, True])
def test_glm_head_roster_uses_lane_admission(admitted):
    profile = Glm5NextProfile()
    roster = tc.campaign_roster(_GLM_LINEARS, profile, head_admitted=admitted)
    assert roster.lifted == ()
    assert set(roster.dense) == set((*_DENSE, *_SHARED)) | ({"lm_head"} if admitted else set())
    assert not profile.is_pinned_name("lm_head")


def test_non_head_lift_keeps_its_census_scope(tmp_path):
    profile = Glm5NextProfile()
    name, = _linears(0, "self_attn", "q_proj")
    roster = tc.campaign_roster(_GLM_LINEARS, profile, allow_pinned=name,
                                pinned_roster_only=True, head_admitted=True)
    assert roster.dense == roster.lifted == (name,)
    body = SimpleNamespace(model="m", nsamples=4, seqlen=8, seed=0, layer_stride=1,
                           allow_pinned=None, pinned_roster_only=False, calibration_input_receipt=None)
    args = SimpleNamespace(**dict(vars(body), allow_pinned=name, pinned_roster_only=True))
    payload = tc.calibration_census(
        {name: 3}, {name: 1.0}, args=args, groups={name: [name]}, dense_targets=[name],
        expert_targets=[], shapes={name: (2, 2)}, identity={"text_sha256": "t", "fit_ids_sha256": "f"},
        pinned_roster=tc.pinned_roster_block(args, roster))
    path = tmp_path / "census.json"
    path.write_text(json.dumps(payload))
    assert payload["pinned_roster"]["lifted"] == [name]
    tc.load_calibration_census(path, request=args)
    with pytest.raises(RuntimeError, match="must be the same scope"):
        tc.load_calibration_census(path, request=body)


def test_a_head_token_cannot_lift_any_unit():
    with pytest.raises(ValueError, match="lift no profile-pinned Linear"):
        tc.campaign_roster(_GLM_LINEARS, Glm5NextProfile(), allow_pinned="lm_head")


def test_current_producer_body_plan_still_refuses_a_quantized_head(tmp_path):
    import torch
    from safetensors.torch import save_file
    from prismaquant import tessera_plan_writer as writer

    # Run the pinned producer's source-header census.
    (tmp_path / 'config.json').write_text(json.dumps({
        'architectures': ['Glm5NextForConditionalGeneration'], 'model_type': 'glm5_next'}))
    save_file({'lm_head.weight': torch.ones(32, 32),
               'model.language_model.layers.0.mlp.down_proj.weight': torch.ones(32, 32)},
              tmp_path / 'model.safetensors')
    surface = writer.tessera_surface()
    _, shapes, _, _ = surface.quantizable(tmp_path)
    assert 'lm_head.weight' not in shapes
    with pytest.raises(writer.PlanError, match='absent from the producer.*body projection'):
        writer.plan_from_assignment(
            {'lm_head': {'tessera_format': 'TESSERA_E4M3_K1_R1024'}},
            shapes, {}, {}, model=tmp_path, cover='as-allocated',
            allow_disagreement=False, surface=surface, with_control=False)
