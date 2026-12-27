"""Check pinned projections, capture scopes and model initialization evidence."""
import argparse
import importlib.metadata
import json
from types import SimpleNamespace

import pytest
import torch

import prismaquant
from calibration_capture_fixtures import _main_fixture
from prismaquant import calibration_capture, calibration_census as tc, calibration_forward
from prismaquant.calibration_census import calibration_census
from prismaquant.calibration_requests import CaptureScopeRequest
from prismaquant.model_profiles.glm5_next import Glm5NextProfile
from prismaquant.source_load_contract import record_pretrained_initialization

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
    roster = tc.capture_roster(n["all"], profile)
    assert set(roster.dense) == set(n["dense"] + n["shared"])
    assert set(roster.pinned) == set(n["kda"] + n["mla"] + n["indexer"] + n["router"])
    assert roster.lifted == ()


def test_pinned_roster_only_captures_attention_and_keeps_the_indexer_pinned(profile):
    n = _names()
    roster = tc.capture_roster(n["all"], profile, allow_pinned=ATTENTION, pinned_roster_only=True)
    assert set(roster.dense) == set(roster.lifted) == set(n["kda"] + n["mla"])
    assert set(roster.pinned) == set(n["indexer"] + n["router"])
    # every member of a runtime-fused module is lifted with its siblings
    for layer, group in ((0, "in_proj_qkvbfg_a"), (3, "fused_qkv_a_proj")):
        members = [name for name in n["all"]
                   if profile.fused_sibling_group(name) == f"{P}{layer}.self_attn.{group}"]
        assert members and set(members) <= set(roster.lifted)


def test_allow_pinned_without_only_adds_attention_to_the_body(profile):
    n = _names()
    roster = tc.capture_roster(n["all"], profile, allow_pinned=ATTENTION)
    assert set(roster.dense) == set(n["dense"] + n["shared"] + n["kda"] + n["mla"])
    assert set(roster.lifted) == set(n["kda"] + n["mla"])


def test_a_token_that_lifts_nothing_refuses(profile):
    with pytest.raises(ValueError, match="lift no profile-pinned Linear.*self_attn.qq_proj"):
        tc.capture_roster(_names()["all"], profile, allow_pinned=ATTENTION + ",self_attn.qq_proj",
                           pinned_roster_only=True)
    # an unpinned name is not a lift either: the token must name a pin
    with pytest.raises(ValueError, match="shared_experts.down_proj"):
        tc.capture_roster(_names()["all"], profile, allow_pinned="shared_experts.down_proj")


def test_pinned_roster_only_requires_a_lift(profile, tmp_path, capsys):
    with pytest.raises(ValueError, match="requires --allow-pinned"):
        tc.capture_roster(_names()["all"], profile, pinned_roster_only=True)
    with pytest.raises(SystemExit) as exit_info:
        calibration_capture.main(["--pinned-roster-only", "--model", "m", "--census-out", str(tmp_path / "census.json"),
                 "--cache-dir", str(tmp_path)])
    assert exit_info.value.code == 2
    assert "--pinned-roster-only requires --allow-pinned" in capsys.readouterr().err


def _census(tmp_path, args, roster, name="census.json"):
    payload = calibration_census(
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
    roster = tc.capture_roster(_names()["all"], profile, allow_pinned=ATTENTION, pinned_roster_only=True)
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
    roster = tc.capture_roster(_names()["all"], profile)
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


def test_sparse_query_does_not_share_a_kda_group():
    profile = Glm5NextProfile()
    profile._declare_config_document({"text_config": {"layer_types": ["deepseek_sparse_attention"],
                                                    "q_lora_rank": None}})
    query = P + "0.self_attn.q_proj"
    assert profile.fused_sibling_group(query) is None
    assert tc.resolve_capture_groups([query], profile=profile, expert_members={}) == {
        "u:" + query: [query]}


def test_explicit_roster_covers_every_commissioned_projection(profile):
    names = _names()
    visual = ["model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.attn.proj",
              "model.visual.blocks.0.mlp.gate_proj", "model.visual.blocks.0.mlp.up_proj",
              "model.visual.blocks.0.mlp.down_proj", "model.visual.merger.proj",
              "model.visual.merger.gate_proj", "model.visual.merger.up_proj",
              "model.visual.merger.down_proj"]
    selected = names["kda"] + names["mla"] + names["indexer"] + names["router"] + visual
    roster = tc.capture_roster(names["all"] + visual, profile,
                               allow_pinned=','.join(selected), pinned_roster_only=True)
    assert set(roster.dense) == set(roster.lifted) == set(selected)


@pytest.mark.parametrize("with_images", [False, True])
def test_named_glm_vision_campaign_observes_image_rows(tmp_path, monkeypatch, profile, with_images):
    from hashlib import sha256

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
    model.config = SimpleNamespace(_attn_implementation="eager")
    record_pretrained_initialization(model, transformers_version=importlib.metadata.version("transformers"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    census = tmp_path / "census.json"
    monkeypatch.setattr(calibration_capture, "_calibration_tokens",
                        lambda *_: pytest.fail("Vision scope entered the text sampler."))
    args = ["--model", "fixture", "--out", str(tmp_path / "capture.json"),
            "--cache-dir", str(tmp_path), "--allow-pinned", name, "--pinned-roster-only",
            "--attention-implementation", "eager", "--census-out", str(census)]
    if not with_images:
        with pytest.raises(RuntimeError, match="require --vision-calibration"):
            calibration_capture.main(args)
        assert not census.exists()
        return
    path = tmp_path / "images.safetensors"
    save_file({"pixel_values": pixels, "image_grid_thw": grid}, path)
    digest = sha256(path.read_bytes()).hexdigest()

    assert calibration_capture.main([*args, "--vision-calibration", str(path),
                                     "--vision-calibration-sha256", digest]) == 0
    result = json.loads(census.read_text())
    assert result["counts"] == {name: 2}
    assert result["max_abs"] == {name: 7.0}
    assert result["calibration_input"]["artifact_sha256"] == digest
    with pytest.raises(ValueError, match="vision calibration SHA256 mismatch"):
        calibration_capture.main([*args, "--vision-calibration", str(path),
                 "--vision-calibration-sha256", "0" * 64])


def test_real_router_uses_the_existing_dense_capture_without_a_model_change():
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextTopkRouter
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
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
    request = CaptureScopeRequest(
        model="m", nsamples=1, seqlen=4, seed=0, calibration_input_receipt=None,
        layer_stride=1, allow_pinned=",".join(selected) or None, pinned_roster_only=False,
        census_out=None, calibration_census=None, units=None, capture_calibration_out=None)
    scope = calibration_capture.resolve_capture_scope(request, model, profile)
    assert set(scope.dense_targets) == set(body + selected)
    assert set(scope.roster.lifted) == set(selected)
    assert {name for group in scope.scope_groups.values() for name in group} == set(body + selected)


def test_explicit_fp32_cache_keeps_the_direct_head_values():
    from prismaquant.production_weight_cache import _store_rendered_weight_entry
    value = torch.tensor([[0.1234567, 1.0034567]], dtype=torch.float32)
    weights = {}
    kwargs = dict(weights=weights, cache_dir_path=None, qname=P + "3.self_attn.indexer.weights_proj",
                  fmt="PQ_FP8_R1024", tensor=value, weight_dtype=torch.float32)
    _store_rendered_weight_entry(**kwargs, preserve_fp32=True)
    retained = next(iter(weights.values()))
    assert retained.dtype == torch.float32 and torch.equal(retained, value)
    _store_rendered_weight_entry(**kwargs)
    retained = next(iter(weights.values()))
    assert retained.dtype == torch.bfloat16 and torch.equal(retained, value.bfloat16())


class _CaptureBoundaryReached(Exception):
    pass


@pytest.mark.parametrize("custom_pin", [False, True])
def test_main_excludes_exactly_the_existing_profile_pins(monkeypatch, tmp_path, custom_pin):
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile

    with torch.device("meta"):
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

    campaign, path, argv, loaded, _ = _main_fixture(monkeypatch, tmp_path, profile=profile)
    loaded.model = model.model

    def capture(_model, targets, *_args, **_kwargs):
        assert set(targets) == expected
        raise _CaptureBoundaryReached

    monkeypatch.setattr(calibration_forward, "capture_activation_statistics", capture)
    with pytest.raises(_CaptureBoundaryReached):
        campaign.main([*argv, "--census-out", str(path), "--attention-implementation", "eager"])
    assert not path.exists()


def _census_fixture(monkeypatch, tmp_path):
    campaign, path, argv, model, _ = _main_fixture(monkeypatch, tmp_path)
    getter = prismaquant.pretrained_initialization_contract
    contract = getter(model)
    calls = []

    def observe(actual):
        calls.append(actual)
        return getter(actual)

    monkeypatch.setattr(prismaquant, "pretrained_initialization_contract", observe)
    return campaign, [*argv, "--census-out", str(path)], model, contract, calls, path


def test_census_binds_actual_model_initialization_and_backend(monkeypatch,tmp_path):
    campaign, argv, model, contract, calls, path = _census_fixture(monkeypatch,tmp_path)
    assert campaign.main([*argv,'--attention-implementation','eager']) == 0
    census = json.loads(path.read_text())
    assert calls == [model]
    assert census['model_load_contract'] == contract
    assert census['attention_implementation'] == 'eager'
    assert census['capture_runtime'] == dict(torch=torch.__version__,cuda=torch.version.cuda,
        transformers=importlib.metadata.version('transformers'))


def test_census_refuses_unrequested_backend(monkeypatch,tmp_path):
    campaign, argv, model, contract, calls, path = _census_fixture(monkeypatch,tmp_path)
    with pytest.raises(SystemExit,match='2'):
        campaign.main(argv)
    assert not calls and not path.exists()
    model.config._attn_implementation = 'sdpa'
    with pytest.raises(RuntimeError,match='backend differs'):
        campaign.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()


def test_census_refuses_model_without_initialization_evidence(monkeypatch,tmp_path):
    campaign, argv, model, contract, calls, path = _census_fixture(monkeypatch,tmp_path)
    def refuse(model):
        raise ValueError('Missing or invalid pretrained initialization contract')
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',refuse)
    with pytest.raises(ValueError,match='initialization contract'):
        campaign.main([*argv,'--attention-implementation','eager'])
    assert not path.exists()
