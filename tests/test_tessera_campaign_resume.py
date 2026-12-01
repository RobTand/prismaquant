"""A resumed cost must belong to this run's actual encoding inputs."""

from prismaquant.nvfp4_activation_contract import ActivationScaleContractError
from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant import tessera_campaign_wire as campaign_wire

from prismaquant import tessera_calibration_forward as calibration_forward
from prismaquant import tessera_campaign_table as campaign_table
import hashlib
import json
import pickle
import shutil
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

UNIT = "model.layers.0.proj"


def _main_fixture(monkeypatch, tmp_path, *, priced=False, unit=UNIT,
                  format_name="TESSERA_E4M3_K1_R1024", profile=None, out_features=8):
    from prismaquant import model_profiles, tessera_campaign, tessera_render
    from prismaquant.model_profiles import DefaultProfile
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    owner = model.model.layers[0]
    path = unit.removeprefix("model.layers.0.").split(".")
    for component in path[:-1]:
        setattr(owner, component, torch.nn.Module())
        owner = getattr(owner, component)
    linear = torch.nn.Linear(256, out_features, bias=False, dtype=torch.bfloat16)
    setattr(owner, path[-1], linear)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn(linear.weight.shape, generator=torch.Generator().manual_seed(186)))
    inputs = {
        "tokens": [torch.ones(1, 256, dtype=torch.long)],
        "text": "one draw",
        "rows": torch.randn(4, 256, generator=torch.Generator().manual_seed(183)),
        "hessian": torch.eye(256),
        # The calibration maximum behind the unit's static input_global_scale;
        # a scoring input of every W4A4 row, bound like the rows themselves.
        "max_abs": 3.0,
        "menu": ([SimpleNamespace(
            format_name=format_name, family=format_name.rsplit("_R", 1)[0],
            body_rate_q256=int(format_name.rsplit("_R", 1)[1]), bpp=4.0)] if priced else []),
    }
    from transformers import AutoModelForCausalLM
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *_args, **_kwargs: model)
    # The fresh run prices under the default static-scale policy so a test
    # can change the policy afterwards and see the identity refuse it.
    monkeypatch.delenv("PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE", raising=False)
    monkeypatch.setattr(model_profiles, "detect_profile",
                        lambda _path: profile if profile is not None else DefaultProfile())
    monkeypatch.setattr(tessera_render, "tessera_encoder_hessian_status", lambda: {
        "accepted": True, "reason": "CPU test fixture", "kwargs": [], "recipe": {},
    })
    monkeypatch.setattr(tessera_campaign, "_calibration_tokens",
                        lambda *_args: (inputs["tokens"], inputs["text"]))
    monkeypatch.setattr(calibration_forward, "capture_activation_statistics", lambda *_args, **kwargs: (
        {unit: inputs["rows"]},
        {unit: inputs["hessian"]} if kwargs["want_hessian"] else {},
        {unit: len(inputs["rows"]) if kwargs["want_hessian"] else 0},
        {unit: float(inputs["max_abs"])},
    ))
    monkeypatch.setattr(tessera_campaign, "expand_menus_for_targets",
                        lambda _weights, targets, **_kwargs: {
                            name: inputs["menu"] for name in targets})

    def unverified_anchors_reached_payload(anchors, *_args, **_kwargs):
        assert not anchors, "unverified checkpoint anchors reached the current cost payload"
        return {**_kwargs["provenance"], "costs": {}, "formats": []}

    if not priced:
        monkeypatch.setattr(tessera_campaign, "campaign_cost_payload",
                            unverified_anchors_reached_payload)
    checkpoint = tmp_path / "campaign.anchors.json"
    argv = ["--model", "synthetic-current-model", "--out", str(tmp_path / "cost.pkl"),
            "--cache-dir", str(tmp_path / "cache"), "--checkpoint", str(checkpoint),
            "--hessian", "off", "--menu-mode", "research", "--max-rounds", "1"]
    return tessera_campaign, checkpoint, argv, model, inputs


@pytest.mark.parametrize("checkpoint_unit", [UNIT, "model.layers.8.other_model"])
def test_main_refuses_unbound_checkpoint_before_accepting_anchors(
    monkeypatch, tmp_path, checkpoint_unit,
):
    campaign, checkpoint, argv, _model, _inputs = _main_fixture(monkeypatch, tmp_path)
    anchor = campaign_table.CampaignAnchor(
        qname=checkpoint_unit, family="TESSERA_E4M3_K1",
        format_name="TESSERA_E4M3_K1_R1024", body_rate_q256=1024,
        dloss=0.25, dloss_stderr=0.0, memory_bytes=8, bits_per_param=4.0,
        activation_contract="a8", activation_quantized=True, wire_bytes=8,
        seconds=1.0, hessian_applied=False,
    )
    checkpoint.write_text(json.dumps({"schema": campaign_table.SCHEMA, "anchors": [vars(anchor)]}))
    with pytest.raises(RuntimeError, match="checkpoint.*identity|resume.*identity"):
        campaign.main(argv)


def _fresh_priced_campaign(monkeypatch, tmp_path, *, hessian=False):
    fixture = _main_fixture(monkeypatch, tmp_path, priced=True)
    campaign, checkpoint, argv, _model, _inputs = fixture
    if hessian:
        argv[argv.index("--hessian") + 1] = "require"
    assert campaign.main(argv) == 0
    return fixture, _priced_cost_payload(tmp_path)


def _priced_cost_payload(tmp_path):
    """Check the actual measured table before a consumer receives it."""
    with (tmp_path / "cost.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    assert payload["costs"][UNIT]["TESSERA_E4M3_K1_R1024"]["output_mse_measured"]
    return payload


def _priced_file_digests(root):
    """The completed producer's exact file bytes, without path relocation."""
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def _completed_priced_campaigns(tmp_path_factory):
    """Two real baselines, invalidated with this pytest module's lifetime.

    Build lazily inside a consumer's normal CPU/provenance fixture context.
    Retain only completed files and their byte digests; model/input tensors,
    monkeypatches and open owners never survive setup. Refinement cases still
    call the real campaign independently.
    """
    completed = {}

    def baseline(hessian):
        if hessian not in completed:
            root = tmp_path_factory.mktemp(f"priced-campaign-{int(hessian)}")
            with pytest.MonkeyPatch.context() as patch:
                _fresh_priced_campaign(patch, root, hessian=hessian)
            completed[hessian] = root, _priced_file_digests(root)
        return completed[hessian]

    return baseline


@pytest.fixture
def priced_campaign(monkeypatch, tmp_path, _completed_priced_campaigns):
    """Each mutation owns fresh inputs and private copies of actual bytes.

    Run identities omit cache/output locations; unit receipts name files by
    basename. Copy the whole completed tree unchanged, including journal unit
    envelopes and export inputs, so every original resume/seed/byte gate still
    verifies the same real producer output under the consumer's own paths.
    """
    used = []

    def prepare(*, hessian=False):
        root, digests = _completed_priced_campaigns(hessian)
        assert _priced_file_digests(root) == digests, "the priced baseline was mutated"
        shutil.copytree(root, tmp_path, dirs_exist_ok=True)
        assert _priced_file_digests(tmp_path) == digests
        for relative in digests:
            original = (root / relative).stat()
            private = (tmp_path / relative).stat()
            assert (original.st_dev, original.st_ino) != (private.st_dev, private.st_ino), (
                "resume mutations must own private file inodes", relative)
        used.append((root, digests))
        # _main_fixture creates every model/input tensor anew with the same
        # explicit seeds. Mutating W, X, H or tokens cannot reach another case.
        fixture = _main_fixture(monkeypatch, tmp_path, priced=True)
        if hessian:
            fixture[2][fixture[2].index("--hessian") + 1] = "require"
        return fixture, _priced_cost_payload(tmp_path)

    yield prepare
    for root, digests in used:
        assert _priced_file_digests(root) == digests, "a resume consumer mutated the baseline"


@pytest.mark.parametrize("initial,rounds,budget,rates,expected", [
    (1, 2, 3, [1024, 1280, 1536], [1024, 1280, 1536]),
    (2, 2, 3, [1024, 1280, 1536], [1024, 1280, 1536]),
    (2, 1, 3, [1024, 1280, 1536], [1024, 1536]),
    (2, 2, 2, [1024, 1280, 1536], [1024, 1536]),
    (2, 2, 3, [1024, 1536], [1024, 1536]),
    (2, 2, 3, [1024], [1024]),
])
def test_main_bootstraps_loo_from_two_endpoints(
    monkeypatch, tmp_path, initial, rounds, budget, rates, expected,
):
    """One/two requested initial anchors still refine when there is room."""
    campaign, _checkpoint, argv, _model, inputs = _main_fixture(
        monkeypatch, tmp_path, priced=True)
    family = "TESSERA_E4M3_K1"
    inputs["menu"] = [SimpleNamespace(
        format_name=f"{family}_R{rate}", family=family,
        body_rate_q256=rate, bpp=rate / 256,
        admission=SimpleNamespace(activation_contract="a8"),
    ) for rate in rates]
    argv[argv.index("--max-rounds") + 1] = str(rounds)
    assert campaign.main([
        *argv, "--anchors", str(initial), "--anchor-budget", str(budget),
        "--max-artifact-bpp", "0",
    ]) == 0
    with (tmp_path / "cost.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    surface = payload["provenance"]["surfaces"][UNIT][family]
    assert surface["rungs"] == expected
    assert surface["anchors"] == len(expected)
    for rate in expected:
        assert payload["costs"][UNIT][f"{family}_R{rate}"]["output_mse_measured"]
    if len(expected) < 3:
        assert surface["loo_max_abs_log2_error"] is None
        assert surface["gate_closed"] is False


def _forbid_reencode(monkeypatch, campaign):
    def forbidden(**_kwargs):
        pytest.fail("resume attempted another encode instead of validating the priced bytes")
    monkeypatch.setattr(cell_measurement, "measure_cell", forbidden)


def test_main_resumes_identical_cost_and_wire_without_reencoding(
        monkeypatch, tmp_path, priced_campaign):
    from prismaquant.cost_stage_checkpoint import MANIFEST_SCHEMA

    (campaign, checkpoint, argv, _model, _inputs), initial = priced_campaign()
    manifest = json.loads(checkpoint.read_text())
    assert manifest["schema"] == MANIFEST_SCHEMA
    original_manifest = checkpoint.read_bytes()
    wire = next((tmp_path / "cache" / "wire").glob("*.tessera"))
    original_wire = wire.read_bytes()
    _forbid_reencode(monkeypatch, campaign)
    # Output location and interruption limit are not encoding/scoring inputs.
    argv[argv.index("--out") + 1] = str(tmp_path / "resumed.pkl")
    assert campaign.main([*argv, "--deadline-seconds", "1"]) == 0
    with (tmp_path / "resumed.pkl").open("rb") as handle:
        resumed = pickle.load(handle)
    assert resumed["costs"] == initial["costs"]
    assert checkpoint.read_bytes() == original_manifest
    assert wire.read_bytes() == original_wire


def test_main_registers_resumed_wire_before_receipt_read(
        monkeypatch, tmp_path, priced_campaign):
    from prismaquant import production_weight_cache as pwc

    (campaign, _checkpoint, argv, _model, inputs), _payload = priced_campaign()
    caches = []
    cache_type = pwc.ProductionWeightCache
    verify = campaign_wire.checkpoint_wire_record
    expected = {(UNIT, inputs["menu"][0].format_name)}

    def capture_cache(**kwargs):
        cache = cache_type(**kwargs)
        caches.append(cache)
        return cache

    reads = []

    def read_wire(*args, **kwargs):
        assert caches[-1].weights == {}
        assert getattr(caches[-1], "_campaign_wire_coordinates", set()) == expected, (
            "resume did not register its wire before the receipt read")
        reads.append(args)
        return verify(*args, **kwargs)

    monkeypatch.setattr(pwc, "ProductionWeightCache", capture_cache)
    monkeypatch.setattr(campaign_wire, 'checkpoint_wire_record', read_wire)
    _forbid_reencode(monkeypatch, campaign)
    assert campaign.main(argv) == 0
    assert len(reads) == 1
    assert caches[-1]._campaign_wire_coordinates == expected


def test_main_refuses_changed_hessian_values_under_same_draw(
        monkeypatch, tmp_path, priced_campaign):
    (campaign, checkpoint, argv, _model, inputs), _payload = priced_campaign(hessian=True)
    original_manifest = checkpoint.read_bytes()
    _forbid_reencode(monkeypatch, campaign)
    inputs["hessian"][0, 0] += 1
    with pytest.raises(RuntimeError, match="checkpoint identity mismatch"):
        campaign.main(argv)
    assert checkpoint.read_bytes() == original_manifest


@pytest.mark.parametrize("changed", [
    "weight", "scoring_rows", "input_scale", "scale_policy", "corpus", "tokens",
    "hessian_mode", "menu", "recipe", "encoder_source", "prismaquant_source", "scope",
])
def test_main_refuses_changed_encoding_or_scoring_inputs(
        monkeypatch, tmp_path, changed, priced_campaign):
    (campaign, checkpoint, argv, model, inputs), _payload = priced_campaign()
    original_manifest = checkpoint.read_bytes()
    _forbid_reencode(monkeypatch, campaign)
    if changed == "weight":
        with torch.no_grad():
            model.model.layers[0].proj.weight[0, 0] += 1
    elif changed == "scoring_rows":
        inputs["rows"][0, 0] += 1
    elif changed == "input_scale":
        # The served A-side contract is a scoring input: another calibration
        # maximum is another static input_global_scale for the unit.
        inputs["max_abs"] *= 2
    elif changed == "scale_policy":
        # ...and so is the env-resolved policy that turns the maximum into it.
        monkeypatch.setenv("PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE", "1")
    elif changed == "corpus":
        inputs["text"] = "different corpus, same selected tokens"
    elif changed == "tokens":
        inputs["tokens"][0][0, 0] += 1
    elif changed == "hessian_mode":
        argv[argv.index("--hessian") + 1] = "require"
    elif changed == "menu":
        inputs["menu"] = []
    elif changed == "recipe":
        recipe = campaign.th.encoder_recipe()
        monkeypatch.setattr(campaign.th, "encoder_recipe", lambda: {**recipe, "changed": True})
    elif changed == "encoder_source":
        from tessera import cached_unit
        monkeypatch.setattr(cached_unit, "encoder_source_sha256", lambda: "0" * 64)
    elif changed == "prismaquant_source":
        from prismaquant import production_weight_cache
        monkeypatch.setattr(production_weight_cache, "_production_cache_source_sha256",
                            lambda: "0" * 64)
    elif changed == "scope":
        argv.extend(["--tp-degree", "2"])
    with pytest.raises(RuntimeError, match="checkpoint identity mismatch"):
        campaign.main(argv)
    assert checkpoint.read_bytes() == original_manifest


def _export_inputs_state(cache_dir):
    """What the export leg would be handed, read back from the cache."""
    from safetensors.torch import load_file

    capture = torch.load(cache_dir / "hessian_capture.pt", weights_only=False)
    sidecar = json.loads(
        (cache_dir / "hessian_capture.pt.provenance.json").read_text())
    scales = load_file(str(cache_dir / "input_scales.safetensors"))
    return {
        "hessian": float(capture["H"][UNIT][0, 0]),
        "capture_provenance": capture["provenance"],
        "capture_sha256": sidecar["capture_sha256"],
        "input_global_scale": float(scales[f"{UNIT}.input_global_scale"]),
    }


def test_refused_resume_leaves_the_surviving_tables_export_inputs(monkeypatch, tmp_path):
    """A refused resume must not have rewritten the export leg's inputs first.

    The checkpoint and the previous cost file already survive a refusal, but
    ``hessian_capture.pt``, its sidecar and ``input_scales.safetensors`` are
    the export leg's half of the same surviving table: destroy them and the
    table that survived cannot be exported at all (#211).  The pytest form of
    ``pq-audit-caches/pq-204/proofs/rejected_resume_postfix.py``; it needs
    Tessera's ``cached_unit`` receipt API to reach ``main()``'s resume.
    The menu is left empty (the ``priced=False`` fixture) so the refusal
    exercises run-level identity independently of route admission.  Since
    PrismaQuant #291 that empty menu is itself a refusal
    (``EXIT_EMPTY_MENU``), which sharpens rather than weakens what is being
    pinned here: the capture and the scales are facts about the CALIBRATION,
    so a run that refuses on its menu still leaves them behind for the next
    run, while a run that refuses on its identity must not overwrite them.
    """
    pytest.importorskip("tessera.cached_unit")
    campaign, checkpoint, argv, _model, inputs = _main_fixture(monkeypatch, tmp_path)
    argv[argv.index("--hessian") + 1] = "require"
    # Refused on the menu -- and no cost table written, which is #291 itself.
    assert campaign.main(argv) == campaign.EXIT_EMPTY_MENU
    assert not (tmp_path / "cost.pkl").exists()
    cache_dir = tmp_path / "cache"
    before = _export_inputs_state(cache_dir)
    original_manifest = checkpoint.read_bytes()
    # Another draw's Hessian and another static A-side scale: exactly the run
    # the run-level checkpoint identity refuses.  It must refuse THERE, before
    # it reaches the menu, and without having rewritten the export inputs on
    # the way.
    inputs["hessian"] = 2 * torch.eye(256)
    inputs["max_abs"] *= 2
    with pytest.raises(RuntimeError, match="checkpoint identity mismatch"):
        campaign.main(argv)
    assert checkpoint.read_bytes() == original_manifest
    assert not (tmp_path / "cost.pkl").exists()
    assert _export_inputs_state(cache_dir) == before


@pytest.mark.parametrize("damage", ["missing", "bytes", "symlink"])
def test_main_refuses_missing_or_changed_priced_wire(
        monkeypatch, tmp_path, damage, priced_campaign):
    (campaign, checkpoint, argv, _model, _inputs), _payload = priced_campaign()
    _forbid_reencode(monkeypatch, campaign)
    original_manifest = checkpoint.read_bytes()
    wire = next((tmp_path / "cache" / "wire").glob("*.tessera"))
    if damage == "missing":
        wire.unlink()
    elif damage == "bytes":
        blob = bytearray(wire.read_bytes())
        blob[-1] ^= 1
        wire.write_bytes(blob)
    else:
        moved = wire.with_suffix(".elsewhere")
        wire.rename(moved)
        wire.symlink_to(moved.name)
    with pytest.raises(RuntimeError, match="checkpoint cached wire"):
        campaign.main(argv)
    assert checkpoint.read_bytes() == original_manifest


@pytest.mark.parametrize('changed', [False, True])
def test_seed_refuses_changed_scoring_rows_before_linking_wire(
        monkeypatch, tmp_path, changed, priced_campaign):
    (campaign, checkpoint, argv, _model, inputs), _payload = priced_campaign(hessian=True)
    original_manifest = checkpoint.read_bytes()
    _forbid_reencode(monkeypatch, campaign)
    # The encoder still sees identical W, H, draw and static scale. Only the
    # bounded rows used to score its decoded weight have changed.
    if changed:
        inputs['rows'][0, 0] += 1
    new_cache = tmp_path/'new-cache'
    argv[argv.index('--checkpoint')+1] = str(tmp_path/'new.anchors.json')
    argv[argv.index('--cache-dir')+1] = str(new_cache)
    argv[argv.index('--out')+1] = str(tmp_path/'new-cost.pkl')
    if changed:
        with pytest.raises(RuntimeError, match='seed.*scoring_rows'):
            campaign.main([*argv, '--seed-checkpoint', str(checkpoint)])
        assert list((new_cache/'wire').glob('*.tessera')) == []
    else:
        assert campaign.main([*argv, '--seed-checkpoint', str(checkpoint)]) == 0
        with (tmp_path/'new-cost.pkl').open('rb') as handle:
            assert pickle.load(handle)['costs'] == _payload['costs']
        assert list((new_cache/'wire').glob('*.tessera'))
    assert checkpoint.read_bytes() == original_manifest


def test_tiered_seed_requires_matching_draw_with_same_schedule(monkeypatch, tmp_path):
    from prismaquant import production_weight_cache as pwc
    from prismaquant.cost_stage_checkpoint import prepare_journal, write_unit
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile

    monkeypatch.setattr(pwc, "_production_cache_source_sha256", lambda: "a" * 64)
    (campaign, legacy, argv, _model, inputs), initial = _fresh_priced_campaign(monkeypatch, tmp_path)
    _forbid_reencode(monkeypatch, campaign)
    legacy_parts = legacy.with_suffix(".json.parts")
    legacy_identity = json.loads(legacy.read_text())["identity"]
    assert "reference_law_anchors" not in legacy_identity["settings"]
    assert "reference_law_schedule" not in legacy_identity["settings"]
    assert "stack_sampling_identity" not in legacy_identity
    stage = campaign.STAGE
    _, legacy_digest, states = prepare_journal(legacy_parts, manifest_path=legacy,
        stage=stage, qnames=[UNIT], identity=legacy_identity, resume=True)
    legacy_bytes = legacy.read_bytes(), _priced_file_digests(legacy_parts)
    menu = inputs["menu"][0]
    source_wire = tmp_path / "cache" / "wire"

    module = "model.layers.0.feed_forward.experts"
    packed = f"{module}.down_proj"
    key = f"s:{module}"
    members = [f"{module}.{i}.w2" for i in range(3)]
    sizes = dict.fromkeys(map(str, range(3)), 1.0)
    groups = {key: members, f"u:{UNIT}": [UNIT]}
    grids = {key: {menu.family: [896, 1024, 1152]}, f"u:{UNIT}": {menu.family: [1024]}}
    identities = []
    for seed in (3, 4):
        draw = campaign_table.draw_stack_sample(sizes, 3, seed=seed, stack=packed)
        records = {packed: dict(
            probe_row=dict(_packed_experts_module=module, _packed_param="down_proj",
                           num_experts=3, h_trace=3.0, h_trace_per_expert=[1.0] * 3),
            sampled_experts=draw["units"], inclusion_prob=draw["inclusion_probability"],
            seed=seed, design=draw["method"] + campaign_table.STACK_SAMPLE_COUNTS_SUFFIX,
            transfer_law_experts=[0, 1], reference_q256=1024, draw=draw,
            sizes=dict(source="counts", values=sizes, sha256=draw["size_sha256"]))}
        selection = {"groups": [dict(key=key, members=members, stack_samples=records,
                                     inclusion_probability=dict.fromkeys(members, 1.0))]}
        samples = campaign_table.selection_stack_samples(selection, Lfm2MoeProfile())
        placement = SimpleNamespace(reference_law_samples=samples, rate_band=None,
                                    exhaustive_rate_grid=False, anchors=3)
        schedule = campaign._campaign_round_one_schedule(groups, grids, placement=placement,
            audit_units=set(), snap=lambda rate, allowed: min(allowed, key=lambda q: abs(q - rate)))
        identities.append(dict(legacy_identity, stack_sampling_identity=records,
                               settings=dict(legacy_identity["settings"], reference_law_schedule=schedule)))
    same, different = identities
    assert same["settings"] == different["settings"]
    assert same["stack_sampling_identity"] != different["stack_sampling_identity"]
    missing = {k: v for k, v in same.items() if k != "stack_sampling_identity"}

    for label, stored, expected, refuse in (
        ("untiered", different, legacy_identity, False),
        ("different", different, same, True),
        ("missing", missing, same, True),
        ("both-missing", missing, missing, True),
        ("same", same, same, False),
    ):
        manifest = tmp_path / f"{label}.json"
        parts = manifest.with_suffix(".json.parts")
        _, digest, _ = prepare_journal(parts, manifest_path=manifest, stage=stage,
            qnames=[UNIT, *members], identity=stored, resume=False)
        write_unit(parts, stage=stage, qname=UNIT, identity_sha256=digest, state=states[UNIT])
        if label == "untiered":
            destination = tmp_path / label
            for flag, path in (("--checkpoint", destination / legacy.name),
                               ("--cache-dir", destination / "cache"),
                               ("--out", destination / "cost.pkl")):
                argv[argv.index(flag) + 1] = str(path)
            assert campaign.main([*argv, "--seed-checkpoint", str(manifest)]) == 0
            assert _priced_cost_payload(destination)["costs"] == initial["costs"]
            assert (destination / legacy.name).read_bytes() == legacy_bytes[0]
            assert (legacy.read_bytes(), _priced_file_digests(legacy_parts)) == legacy_bytes
            continue
        wire_dir = tmp_path / label
        wire_dir.mkdir()
        adopted = {}
        refusal = None
        try:
            result = campaign._adopt_seed_checkpoint(manifest, source_wire,
                targets=[UNIT, *members], wire_dir=wire_dir, expected_identity=expected,
                identity_sha256=legacy_digest,
                adopt=lambda name, state, **_: adopted.update({name: state}), admits=lambda *_: True)
        except RuntimeError as exc:
            refusal = exc
        if refuse:
            assert refusal is not None, f"The campaign accepted the {label} draw."
            assert "stack_sampling_identity" in str(refusal)
            assert not adopted
            assert not list(wire_dir.iterdir())
        else:
            assert refusal is None
            assert result["units"] == [UNIT]
            assert adopted == states
            assert _priced_file_digests(wire_dir) == _priced_file_digests(source_wire)


@pytest.mark.parametrize("changed", ["producer", "encoder", "mixed", "certified",
                                     "tampered_wire", "other_wire_identity"])
def test_main_producer_identity_resume_policy(monkeypatch, tmp_path, priced_campaign, capsys, changed):
    from prismaquant import production_weight_cache as pwc
    from prismaquant.cost_stage_checkpoint import prepare_journal, unit_path, write_unit
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    (campaign, checkpoint, argv, _model, inputs), initial = priced_campaign()
    original_manifest = checkpoint.read_bytes()
    root = checkpoint.with_name(checkpoint.name + ".parts")
    stored_manifest = json.loads(original_manifest)
    stored = stored_manifest["identity"]
    if changed == "other_wire_identity":
        state = prepare_journal(root, stage="Tessera campaign", resume=True,
            identity=stored, qnames=[UNIT], manifest_path=checkpoint)[2][UNIT]
        state["wire_records"]["TESSERA_E4M3_K1_R1024"]["identity"]["encoder_fixture_id"] = "other fixture"
        write_unit(root, stage="Tessera campaign", qname=UNIT,
                   identity_sha256=stored_manifest["identity_sha256"], state=state)
    original_shard = unit_path(root, UNIT).read_bytes()
    if changed == "tampered_wire":
        wire = next((tmp_path / "cache" / "wire").glob("*.tessera"))
        blob = bytearray(wire.read_bytes())
        blob[-1] ^= 1
        wire.write_bytes(blob)
    api = campaign_wire.require_checkpoint_identity_api()
    verifications = []
    original_verify = api.verify_cached_unit

    def verify(blob, record, expected):
        verifications.append((record["identity"], expected))
        return original_verify(blob, record, expected)

    monkeypatch.setattr(api, "verify_cached_unit", verify)
    if changed != "encoder":
        monkeypatch.setattr(pwc, "_production_cache_source_sha256", lambda: "a" * 64)
    monkeypatch.setattr(api, "encoder_source_sha256", lambda: "b" * 64)
    _forbid_reencode(monkeypatch, campaign)
    capsys.readouterr()
    if changed == "mixed":
        inputs["rows"][0, 0] += 1
    elif changed == "certified":
        monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    if changed in ("producer", "encoder"):
        assert campaign.main(argv) == 0
        assert _priced_cost_payload(tmp_path)["costs"] == initial["costs"]
        assert verifications and all(observed["encoder_source_sha256"] == expected["encoder_source_sha256"]
                                     for observed, expected in verifications)
        lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[DEV-MODE]")]
        journal_lines = [line for line in lines if "Tessera campaign checkpoint" in line]
        assert len(journal_lines) == 1
        fields = [("encoder_source_sha256", "b" * 64)]
        if changed == "producer":
            fields.append(("prismaquant_source_sha256", "a" * 64))
        for field, current in fields:
            assert field in journal_lines[0] and stored[field] in journal_lines[0] and current in journal_lines[0]
        wire_lines = [line for line in lines if "campaign wire" in line]
        assert len(wire_lines) == 1
        assert all(text in wire_lines[0] for text in ("encoder_source_sha256", stored["encoder_source_sha256"], "b" * 64))
    else:
        message = {"tampered_wire": "blob size/sha256 mismatch",
                   "other_wire_identity": "encoder_fixture_id identity mismatch"}.get(changed, "checkpoint identity mismatch")
        with pytest.raises(RuntimeError, match=message):
            campaign.main(argv)
        if changed in ("tampered_wire", "other_wire_identity"):
            assert verifications, "wire verifier was skipped"
        else:
            assert "[DEV-MODE]" not in capsys.readouterr().out
    assert checkpoint.read_bytes() == original_manifest
    assert unit_path(root, UNIT).read_bytes() == original_shard


@pytest.mark.parametrize("suffix,contract", [("indexer.weights_proj", "a32"), ("kv_b_proj", "a16")])
@pytest.mark.parametrize("format_name,profile_kind", [
    ("TESSERA_E4M3_K1_R1024", "synthetic"),
    ("TESSERA_BF16_K1_R1792", "synthetic"),
    ("TESSERA_BF16_K1_R1792", "production"),
])
@pytest.mark.parametrize("dev_mode", ["0", "1"])
def test_direct_campaign_publishes_resumes_and_seeds_the_measured_price(
        monkeypatch, tmp_path, suffix, contract, format_name, profile_kind, dev_mode):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", dev_mode)
    from prismaquant.model_profiles.glm5_next import Glm5NextProfile

    name = "model.layers.0.self_attn." + suffix
    # The synthetic menu tests direct ownership, not production menu admission.
    profile = (Glm5NextProfile() if profile_kind == "production" else
               _architecture_profile("glm_test_architecture", "Glm5NextForConditionalGeneration"))
    campaign, checkpoint, argv, _model, _inputs = _main_fixture(
        monkeypatch, tmp_path, priced=True, unit=name, format_name=format_name,
        profile=profile)
    if profile_kind == "production":
        argv.extend(["--allow-pinned", name, "--pinned-roster-only"])
    assert campaign.main(argv) == 0
    with (tmp_path / "cost.pkl").open("rb") as handle:
        original_costs = pickle.load(handle)["costs"]
    price = original_costs[name][format_name]
    assert price["output_mse_measured"] is True
    assert price["activation_contract"] == contract
    assert price["activation_quantized"] is False
    _forbid_reencode(monkeypatch, campaign)
    assert campaign.main(argv) == 0
    with (tmp_path / "cost.pkl").open("rb") as handle:
        assert pickle.load(handle)["costs"] == original_costs
    seeded = list(argv)
    seeded[seeded.index("--checkpoint") + 1] = str(tmp_path / "seeded.anchors.json")
    seeded[seeded.index("--cache-dir") + 1] = str(tmp_path / "seeded-cache")
    seeded[seeded.index("--out") + 1] = str(tmp_path / "seeded-cost.pkl")
    assert campaign.main([*seeded, "--seed-checkpoint", str(checkpoint)]) == 0
    with (tmp_path / "seeded-cost.pkl").open("rb") as handle:
        assert pickle.load(handle)["costs"] == original_costs
    from copy import deepcopy
    from prismaquant.cost_stage_checkpoint import prepare_journal, write_unit

    root = checkpoint.with_name(checkpoint.name + ".parts")
    manifest = json.loads(checkpoint.read_text())
    identity = manifest["identity"]
    state = prepare_journal(root, stage="Tessera campaign", resume=True,
        identity=identity, qnames=[name], manifest_path=checkpoint)[2][name]
    for damage, value in [("activation_contract", "wrong"),
                          ("activation_quantized", True),
                          ("activation_quantized", "false")]:
        invalid = deepcopy(state)
        invalid["anchors"][0][damage] = value
        write_unit(root, stage="Tessera campaign", qname=name,
            identity_sha256=manifest["identity_sha256"], state=invalid)
        with pytest.raises(ActivationScaleContractError,
                           match="activation (contract|observation)"):
            campaign.main(argv)
        rejected = list(argv)
        label = damage + "-" + str(value)
        rejected[rejected.index("--checkpoint") + 1] = str(tmp_path / (label + ".anchors.json"))
        rejected[rejected.index("--cache-dir") + 1] = str(tmp_path / (label + "-cache"))
        rejected[rejected.index("--out") + 1] = str(tmp_path / (label + "-cost.pkl"))
        with pytest.raises(ActivationScaleContractError,
                           match="activation (contract|observation)"):
            campaign.main([*rejected, "--seed-checkpoint", str(checkpoint)])
        assert not (tmp_path / (label + "-cost.pkl")).exists()


def _architecture_profile(profile_name, architecture):
    from prismaquant.model_profiles import DefaultProfile

    class StubProfile(DefaultProfile):
        @property
        def name(self):
            return profile_name

    profile = StubProfile()
    profile.declare_config(None, [architecture])
    return profile


@pytest.mark.parametrize("suffix,contract,element_bytes", [
    ("kv_b_proj", "a16", 2), ("indexer.weights_proj", "a32", 4),
])
@pytest.mark.parametrize("profile_name,architecture,is_glm", [
    ("future_mla", "FutureMLAForCausalLM", False),
    ("glm5_next", "FutureMLAForCausalLM", False),
    ("glm_alias", "Glm5NextForConditionalGeneration", True),
])
def test_declared_architecture_controls_direct_contract_and_memory(
        suffix, contract, element_bytes, profile_name, architecture, is_glm):

    profile = _architecture_profile(profile_name, architecture)
    name = "model.layers.0.self_attn." + suffix
    recipe = cell_measurement.CellRecipe.prepare(qname=name,
        format_name="TESSERA_E4M3_K1_R1024", activation_kwargs_for=None,
        hessian_required=False, static_input_scale=None, profile=profile)
    assert recipe.direct_contract == (contract if is_glm else None)
    shape = (128, 64)
    assert recipe.memory_bytes_for_shape(shape) == (
        recipe.spec.memory_bytes_for_shape(shape) +
        (128 * 64 * element_bytes if is_glm else 0))


def test_non_glm_campaign_with_kv_b_proj_leaf_has_no_direct_cache_charge(
        monkeypatch, tmp_path):
    from prismaquant import format_registry

    name = "model.layers.0.self_attn.kv_b_proj"
    profile = _architecture_profile("future_mla", "FutureMLAForCausalLM")
    campaign, checkpoint, argv, model, _inputs = _main_fixture(
        monkeypatch, tmp_path, priced=True, unit=name, profile=profile)
    recipe = cell_measurement.CellRecipe.prepare(qname=name, format_name="TESSERA_E4M3_K1_R1024",
        activation_kwargs_for=None, hessian_required=False, static_input_scale=None, profile=profile)
    assert recipe.direct_contract is None
    assert campaign.main(argv) == 0
    with (tmp_path / "cost.pkl").open("rb") as handle:
        price = pickle.load(handle)["costs"][name]["TESSERA_E4M3_K1_R1024"]
    spec = format_registry.get_format("TESSERA_E4M3_K1_R1024")
    shape = tuple(model.model.layers[0].self_attn.kv_b_proj.weight.shape)
    from prismaquant.cost_stage_checkpoint import prepare_journal

    manifest = json.loads(checkpoint.read_text())
    state = prepare_journal(checkpoint.with_name(checkpoint.name + ".parts"),
        stage="Tessera campaign", resume=True, identity=manifest["identity"],
        qnames=[name], manifest_path=checkpoint)[2][name]
    assert state["anchors"][0]["memory_bytes"] == spec.memory_bytes_for_shape(shape)
    assert price["activation_contract"] == spec.act_dtype_name
    assert price["activation_quantized"] is True


def test_resume_refuses_wire_receipt_with_wrong_filename(
        monkeypatch, tmp_path, priced_campaign):
    from prismaquant.cost_stage_checkpoint import prepare_journal, unit_path, write_unit

    (campaign, checkpoint, argv, _model, _inputs), _payload = priced_campaign()
    format_name = "TESSERA_E4M3_K1_R1024"
    wire = campaign_wire.wire_path(tmp_path / "cache" / "wire", UNIT, format_name)
    original_wire = wire.read_bytes()
    root = checkpoint.with_name(checkpoint.name + ".parts")
    manifest = json.loads(checkpoint.read_text())
    _, _, states = prepare_journal(
        root, stage="Tessera campaign", resume=True,
        identity=manifest["identity"], qnames=[UNIT], manifest_path=checkpoint,
    )
    state = states[UNIT]
    state["wire_records"][format_name]["file"] = "other.tessera"
    write_unit(root, stage="Tessera campaign", qname=UNIT,
               identity_sha256=manifest["identity_sha256"], state=state)
    shard = unit_path(root, UNIT)
    modified_shard = shard.read_bytes()

    resumed = tmp_path / "resumed.pkl"
    argv[argv.index("--out") + 1] = str(resumed)
    _forbid_reencode(monkeypatch, campaign)
    with pytest.raises(RuntimeError) as exc:
        campaign.main(argv)
    assert str(exc.value) == (
        f"checkpoint cached wire identity refused for {UNIT} {format_name}: "
        "cached wire filename differs from the priced unit/rung"
    )
    assert wire.read_bytes() == original_wire
    assert shard.read_bytes() == modified_shard
    assert not resumed.exists()
