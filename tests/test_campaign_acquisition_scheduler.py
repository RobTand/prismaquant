"""Exact authenticated acquisition work on the existing campaign renderer seam."""

import errno
from copy import deepcopy
from functools import cache
from types import SimpleNamespace

import pytest

from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant.tessera_campaign_requests import anchor_placement
from prismaquant import tessera_campaign_wire as campaign_wire
from prismaquant import tessera_campaign_selection as campaign_selection
from prismaquant import tessera_campaign_table as campaign_table

torch = pytest.importorskip("torch")

from prismaquant import tessera_campaign as campaign
from prismaquant import tessera_campaign_identity as campaign_identity
from prismaquant.model_profiles import DefaultProfile
from prismaquant.production_weight_cache import _cb_cache_tensor_identity

FAMILY = "TESSERA_E4M3_K1"
DEFERRED = "TESSERA_BF16_K1"


def test_seed_wire_copies_bytes_when_hard_link_crosses_filesystems(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    destination = tmp_path / "destination"
    seed.mkdir()
    destination.mkdir()
    filename = "layer__weight__FMT.tessera"
    data = b"\x00\x80\xff"
    (seed / filename).write_bytes(data)

    def fail_link(link_source, link_target):
        assert link_source == seed / filename
        assert link_target == destination / filename
        raise OSError(errno.EXDEV, "The link crosses filesystems.")

    with monkeypatch.context() as patch:
        patch.setattr(campaign_wire.os, "link", fail_link)
        campaign_wire.link_seed_wire(seed, destination, filename, qname="layer.weight", format_name="FMT")

    assert (destination / filename).read_bytes() == data
    assert (seed / filename).read_bytes() == data


def arguments(**changes):
    values = dict(menu_mode="research", max_rounds=1, rate_band=None,
        exhaustive_rate_grid=False, anchors=3, max_artifact_bpp=0,
        anchor_batch_size=2, seed_checkpoint=[], finalize_checkpoint=False,
        acquisition_request="request.json", acquisition_request_sha256="a" * 64,
        census_out=None, capture_calibration_out=None, capture_chain=None,
        research_exact_member=None, units=None)
    values.update(changes)
    return SimpleNamespace(**values)


@cache
def _research_menu():
    pytest.importorskip("tessera")
    from prismaquant.tessera_menu import expand_tessera_menu
    return tuple(expand_tessera_menu((32, 256), mode="research"))


@pytest.fixture
def domain():
    research_menu = _research_menu()
    names = [f"model.layers.0.self_attn.{leaf}" for leaf in ("q_proj", "k_proj", "v_proj")]
    names += ["model.layers.1.mlp.down_proj"]
    profile = DefaultProfile()
    groups = campaign.resolve_anchor_groups(names, profile=profile, expert_members={})
    weights = {name: torch.arange(32 * 256, dtype=torch.float32).reshape(32, 256).to(torch.bfloat16)
               for name in names}
    menus = {name: list(research_menu) for name in names}
    rates = {name: {} for name in names}
    for name in names:
        for rung in research_menu:
            rates[name].setdefault(rung.family, set()).add(rung.body_rate_q256)
    grids, _ = campaign.anchor_group_rate_grids(groups, rates,
        encode_structure=None, projected_units={})
    legal = sorted(rates[names[0]][FAMILY])
    assert len(legal) >= 5
    qs = [legal[1], legal[len(legal) // 2], legal[-2]]
    requests = {names[0]: {FAMILY: [qs[0]], DEFERRED: []},
                names[1]: {FAMILY: [qs[1]], DEFERRED: []},
                names[2]: {FAMILY: [], DEFERRED: []},
                names[3]: {FAMILY: [qs[2]], DEFERRED: []}}
    return SimpleNamespace(names=names, profile=profile, groups=groups, weights=weights,
        menus=menus, rates=rates, grids=grids, requests=requests, qs=qs)


def schedule(domain, **kwargs):
    return campaign._campaign_round_one_schedule(domain.groups, domain.grids,
        placement=anchor_placement(kwargs.pop("args", arguments())), audit_units=kwargs.pop("audit_units", set()),
        snap=lambda *_: pytest.fail("acquisition must not snap"),
        requests=kwargs.pop("requests", domain.requests), rates_by_unit=domain.rates, **kwargs)


def packet(domain):
    return dict(requests=domain.requests,
        source_weights={name: _cb_cache_tensor_identity(weight) for name, weight in domain.weights.items()},
        identity={key: str(i) * 64 for i, key in enumerate(("request_sha256", "cost_sha256",
            "joint_aura_identity_sha256", "probe_identity_sha256", "request_control_sha256"), 1)})


def test_nonuniform_requests_union_only_inside_actual_atomic_group(domain):
    actual = schedule(domain)
    assert len(domain.groups) == 2
    for name in domain.names[:3]:
        assert actual[name][FAMILY] == domain.qs[:2]
        assert actual[name][DEFERRED] == []
    assert actual[domain.names[3]][FAMILY] == [domain.qs[2]]
    reordered = {name: dict(reversed(list(domain.requests[name].items()))) for name in reversed(domain.names)}
    assert schedule(domain, requests=reordered) == actual
    keys, scope = campaign_table.campaign_acquisition_scope(packet(domain), domain.groups)
    assert keys == sorted(domain.groups)
    assert scope == set(domain.names)
    origin = campaign_table.campaign_acquisition_origin(packet(domain), actual, domain.menus)
    assert origin["expanded_actual_work_count"] == 7
    assert all(DEFERRED in families for families in origin["deferred_domain"].values())
    assert origin["currency"] == campaign_table.CURRENCY
    assert "path" not in origin


def test_projected_experts_expand_by_actual_stack_group():
    names = ["expert.0.gate_proj", "expert.0.up_proj", "expert.1.gate_proj"]
    members = {name: SimpleNamespace(module_qname="model.layers.0.mlp.experts") for name in names}
    groups = campaign.resolve_anchor_groups(names, profile=DefaultProfile(), expert_members=members)
    assert groups == {"s:model.layers.0.mlp.experts": sorted(names)}
    acquisition = dict(requests={name: {FAMILY: [896] if i == 0 else []}
                                for i, name in enumerate(names)}, source_weights=dict.fromkeys(names, {}))
    keys, scope = campaign_table.campaign_acquisition_scope(acquisition, groups)
    assert scope == set(names)
    expanded = campaign._campaign_round_one_schedule(groups, {keys[0]: {FAMILY: [896, 1024]}},
        placement=anchor_placement(arguments()), audit_units=set(), snap=None, requests=acquisition["requests"],
        rates_by_unit={name: {FAMILY: {896, 1024}} for name in names})
    assert all(families[FAMILY] == [896] for families in expanded.values())


@pytest.mark.parametrize("change", ["unknown", "missing_request", "missing_source", "extra_selected", "partial_selected"])
def test_scope_refuses_unknown_missing_atomic_member_and_extra_work(domain, change):
    acquisition = packet(domain)
    selected = set(domain.names)
    if change == "unknown":
        acquisition["requests"] = {**acquisition["requests"], "unknown.unit": {FAMILY: [896]}}
    elif change == "missing_request":
        acquisition["requests"] = {name: r for name, r in domain.requests.items() if name != domain.names[1]}
    elif change == "missing_source":
        acquisition["source_weights"].pop(domain.names[1])
    elif change == "extra_selected":
        selected.add("other.unit")
    else:
        selected.remove(domain.names[1])
    with pytest.raises(ValueError, match="scope|member"):
        campaign_table.campaign_acquisition_scope(acquisition, domain.groups, selected=selected)


def remove_deferred_grid(domain, absent):
    removed = domain.names if absent == "all" else domain.names[:1]
    for name in removed:
        domain.rates[name].pop(DEFERRED, None)
        domain.menus[name] = [r for r in domain.menus[name] if r.family != DEFERRED]
    domain.grids, _ = campaign.anchor_group_rate_grids(domain.groups, domain.rates,
        encode_structure=None, projected_units={})
    return removed


@pytest.mark.parametrize("absent", ["all", "member"])
def test_absent_empty_family_is_retained_deferred_without_extra_prime_work(domain, tmp_path, absent):
    before = schedule(domain)
    removed = remove_deferred_grid(domain, absent)
    actual = schedule(domain)
    assert actual == before
    origin = campaign_table.campaign_acquisition_origin(packet(domain), actual, domain.menus)
    assert origin["expanded_actual_work_count"] == 7
    assert all(DEFERRED in origin["deferred_domain"][name] for name in removed)
    assert all(actual[name][DEFERRED] == [] for name in domain.names)
    primed = []
    campaign._prime_first_anchor_batch(SimpleNamespace(prime=primed.append), placement=anchor_placement(arguments()), seed_checkpoint=None,
            batch_size=2, max_artifact_bpp=0,
        checkpoint=tmp_path / "anchors.json", targets=domain.names, menus=domain.menus,
        weights=domain.weights, profile=domain.profile, expert_members={},
        encode_structure=None, projected_units={}, audit_units=set(), route_cache={},
        acquisition_requests=domain.requests)
    pending = [(name, family, rate) for key, members in sorted(domain.groups.items())
               for family in sorted({f for name in members for f in actual[name]})
               for name in members for rate in actual[name][family]]
    assert len(pending) == 7
    assert {family for _name, family, _rate in pending} == {FAMILY}
    batches = cell_measurement.compatible_batches(pending, weights=domain.weights, batch_size=2)
    assert primed == [[item[0] for item in batches[0]]]


@pytest.mark.parametrize("absent", ["all", "member"])
def test_absent_family_with_one_positive_request_refuses_before_prime(domain, tmp_path, absent):
    remove_deferred_grid(domain, absent)
    requests = deepcopy(domain.requests)
    requests[domain.names[0]][DEFERRED] = [domain.qs[0]]
    with pytest.raises(ValueError, match="family.*atomic-member grid"):
        schedule(domain, requests=requests)
    with pytest.raises(ValueError, match="family.*atomic-member grid"):
        campaign._prime_first_anchor_batch(
            SimpleNamespace(prime=lambda _: pytest.fail("unsupported positive work primed")),
            placement=anchor_placement(arguments()), seed_checkpoint=None,
            batch_size=2, max_artifact_bpp=0, checkpoint=tmp_path / "anchors.json", targets=domain.names,
            menus=domain.menus, weights=domain.weights, profile=domain.profile, expert_members={},
            encode_structure=None, projected_units={}, audit_units=set(), route_cache={},
            acquisition_requests=requests)


@pytest.mark.parametrize("change", ["family", "q", "bool", "missing_grid_member", "route_refused"])
def test_entire_grid_refuses_without_snap_drop_or_substitution(domain, change):
    requests = deepcopy(domain.requests)
    name = domain.names[-1]  # Invalid tail must refuse before any prefix prime.
    if change == "family":
        requests[name]["TESSERA_UNKNOWN_K1"] = [domain.qs[0]]
    elif change == "q":
        requests[name][FAMILY] = [-1]
    elif change == "bool":
        requests[name][FAMILY] = [True]
    elif change == "missing_grid_member":
        domain.rates[domain.names[1]].pop(FAMILY)
    else:
        key = next(key for key, members in domain.groups.items() if name in members)
        domain.grids[key][FAMILY] = [q for q in domain.grids[key][FAMILY] if q != domain.qs[2]]
    with pytest.raises(ValueError, match="family|q256"):
        schedule(domain, requests=requests)


@pytest.mark.parametrize("args,audit", [(arguments(rate_band="896,1024"), set()),
    (arguments(exhaustive_rate_grid=True), set()), (arguments(max_rounds=2), set()),
    (arguments(), {"audited.unit"})])
def test_schedule_refuses_band_audit_exhaustive_and_refinement(domain, args, audit):
    with pytest.raises(ValueError, match="refuses"):
        schedule(domain, args=args, audit_units=audit)


def test_prime_and_round_one_use_the_same_exact_schedule(domain, tmp_path, monkeypatch):
    observed, primed = [], []
    real = campaign._campaign_round_one_schedule
    def record(*args, **kwargs):
        value = real(*args, **kwargs)
        observed.append(value)
        return value
    monkeypatch.setattr(campaign, "_campaign_round_one_schedule", record)
    campaign._prime_first_anchor_batch(SimpleNamespace(prime=primed.append), placement=anchor_placement(arguments()), seed_checkpoint=None,
            batch_size=2, max_artifact_bpp=0,
        checkpoint=tmp_path / "anchors.json", targets=domain.names, menus=domain.menus,
        weights=domain.weights, profile=domain.profile, expert_members={},
        encode_structure=None, projected_units={}, audit_units=set(), route_cache={},
        acquisition_requests=domain.requests)
    round_one = schedule(domain)
    assert observed == [round_one, round_one]
    pending = [(name, family, rate) for key, members in sorted(domain.groups.items())
               for family in sorted({f for name in members for f in round_one[name]})
               for name in members for rate in round_one[name][family]]
    batches = cell_measurement.compatible_batches(pending, weights=domain.weights, batch_size=2)
    assert primed == [[item[0] for item in batches[0]]]
    assert len(pending) == 7


def test_prime_validates_bad_tail_before_first_read(domain, tmp_path):
    requests = deepcopy(domain.requests)
    requests[domain.names[-1]][FAMILY] = [-1]
    with pytest.raises(ValueError, match="q256"):
        campaign._prime_first_anchor_batch(SimpleNamespace(prime=lambda _: pytest.fail("partial prefix primed")),
            placement=anchor_placement(arguments()), seed_checkpoint=None,
            batch_size=2, max_artifact_bpp=0, checkpoint=tmp_path / "anchors.json", targets=domain.names,
            menus=domain.menus, weights=domain.weights, profile=domain.profile, expert_members={},
            encode_structure=None, projected_units={}, audit_units=set(), route_cache={},
            acquisition_requests=requests)


@pytest.mark.parametrize("flags", [[], ["--menu-mode", "research"],
    ["--menu-mode", "research", "--max-rounds", "2"],
    ["--menu-mode", "research", "--max-rounds", "1", "--rate-band", "896,1024"],
    ["--menu-mode", "research", "--max-rounds", "1", "--exhaustive-rate-grid"],
    ["--menu-mode", "research", "--max-rounds", "1", "--census-out", "census.json"],
    ["--menu-mode", "research", "--max-rounds", "1", "--capture-calibration-out", "capture"],
    ["--menu-mode", "research", "--max-rounds", "1", "--research-exact-member", "q"]])
def test_negative_cli_before_calibration_profile_model_pool_or_outputs(tmp_path, monkeypatch, flags):
    from prismaquant import calibration_data, model_profiles
    from prismaquant import tessera_full_domain_acquisition as intake
    def forbidden(*_args, **_kwargs):
        pytest.fail("invalid acquisition passed early CLI gates")
    monkeypatch.setattr(calibration_data, "load_calibration_input", forbidden)
    monkeypatch.setattr(model_profiles, "detect_profile", forbidden)
    monkeypatch.setattr(campaign, "_start_encoder_source_seal_ahead", forbidden)
    monkeypatch.setattr(intake, "load_joint_campaign_acquisition", forbidden)
    with pytest.raises(SystemExit) as refusal:
        campaign.main(["--model", "unread-model", "--out", str(tmp_path / "out.pkl"),
            "--cache-dir", str(tmp_path / "cache"), "--acquisition-request", "request.json",
            "--acquisition-request-sha256", "a" * 64, *flags])
    assert refusal.value.code == 2
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "out.pkl").exists()


@pytest.mark.parametrize("kind", ["sample", "audit", "partition"])
def test_partial_and_audit_selections_refuse_before_model(tmp_path, monkeypatch, kind):
    import json
    from prismaquant import tessera_full_domain_acquisition as intake, model_profiles
    entry = {"key": "s:experts", "members": ["q", "k"]}
    schema = campaign_selection.UNITS_SCHEMA_V2
    if kind == "partition":
        schema = campaign_selection.UNITS_SCHEMA_V3
        entry["partition"] = dict(schema=campaign_selection.EXPERT_PARTITION_SCHEMA,
            experts_per_row=1, index=0, count=2, rate_q256=896, members=["q"])
    else:
        entry.update(sampled=["q"], inclusion_probability={"q": 0.5})
        if kind == "audit":
            entry["audit"] = ["q"]
    path = tmp_path / "selection.json"
    path.write_text(json.dumps({"schema": schema, "groups": [entry]}))
    def forbidden(*_a, **_kw):
        pytest.fail("partial/audit selection passed early gate")
    monkeypatch.setattr(model_profiles, "detect_profile", forbidden)
    monkeypatch.setattr(intake, "load_joint_campaign_acquisition", forbidden)
    with pytest.raises(SystemExit) as refusal:
        campaign.main(["--model", "unread-model", "--out", str(tmp_path / "out.pkl"),
            "--cache-dir", str(tmp_path / "cache"), "--menu-mode", "research", "--max-rounds", "1",
            "--acquisition-request", "request.json", "--acquisition-request-sha256", "a" * 64,
            "--units", str(path)])
    assert refusal.value.code == 2
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("missing", ["acquisition_request", "acquisition_request_sha256"])
def test_request_flags_are_paired(missing):
    import argparse
    args = arguments(**{missing: None})
    with pytest.raises(SystemExit):
        campaign._load_campaign_acquisition(args, argparse.ArgumentParser())


def test_authenticated_loader_runs_before_any_calibration_preparation(tmp_path, monkeypatch):
    from prismaquant import tessera_full_domain_acquisition as intake
    from prismaquant import calibration_data
    calls = []
    def refuse(*, binding):
        calls.append(binding)
        raise ValueError("root request SHA mismatch")
    monkeypatch.setattr(intake, "load_joint_campaign_acquisition", refuse)
    monkeypatch.setattr(calibration_data, "load_calibration_input",
        lambda *_a, **_k: pytest.fail("calibration read before acquisition authentication"))
    with pytest.raises(ValueError, match="SHA mismatch"):
        campaign.main(["--model", "unread-model", "--out", str(tmp_path / "out.pkl"),
            "--cache-dir", str(tmp_path / "cache"), "--menu-mode", "research", "--max-rounds", "1",
            "--acquisition-request", "request.json", "--acquisition-request-sha256", "a" * 64,
            "--calibration-input", "unread-calibration"])
    assert calls == [{"path": "request.json", "sha256": "a" * 64}]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("field", ["shape", "dtype", "logical_bytes", "content_sha256"])
def test_source_identity_refuses_every_joint_field(field):
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    expected = _cb_cache_tensor_identity(weight)
    expected[field] = {"shape": [4, 16], "dtype": "torch.bfloat16", "logical_bytes": 128,
                       "content_sha256": "0" * 64}[field]
    with pytest.raises(ValueError, match="source weight identity"):
        campaign._require_campaign_acquisition_source("q", weight, expected)


def test_raw_owned_receipt_avoids_redundant_hash(monkeypatch):
    from prismaquant import production_weight_cache as pwc
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    receipt = _cb_cache_tensor_identity(weight)
    monkeypatch.setattr(pwc, "_cb_cache_tensor_identity",
        lambda _: pytest.fail("raw owned receipt already supplies the joint identity"))
    campaign._require_campaign_acquisition_source("q", weight, receipt, receipt=receipt)


def test_producer_header_digest_is_not_misrepresented_as_raw_digest(monkeypatch):
    from prismaquant import production_weight_cache as pwc
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    expected = _cb_cache_tensor_identity(weight)
    real, reads = pwc._cb_cache_tensor_identity, []
    def observe(value):
        reads.append(value)
        return real(value)
    monkeypatch.setattr(pwc, "_cb_cache_tensor_identity", observe)
    campaign._require_campaign_acquisition_source("q", weight, expected,
        receipt=dict(algorithm="sha256.dtype_shape_contiguous.v1", dtype=str(weight.dtype),
                     shape=list(weight.shape), sha256="f" * 64))
    assert len(reads) == 1


def test_checkpoint_seed_extra_rungs_are_refused(domain):
    actual = schedule(domain)
    allowed = SimpleNamespace(qname=domain.names[0], family=FAMILY, body_rate_q256=domain.qs[1])
    campaign_table.require_campaign_acquisition_anchor(allowed, actual)
    for bad in [SimpleNamespace(qname="extra", family=FAMILY, body_rate_q256=domain.qs[0]),
                SimpleNamespace(qname=domain.names[0], family=DEFERRED, body_rate_q256=domain.qs[0]),
                SimpleNamespace(qname=domain.names[0], family=FAMILY, body_rate_q256=-1)]:
        with pytest.raises(ValueError, match="extra"):
            campaign_table.require_campaign_acquisition_anchor(bad, actual)


def test_unset_flags_leave_checkpoint_identity_settings_byte_identical(monkeypatch):
    from prismaquant.cost_stage_checkpoint import canonical_json
    from prismaquant import production_weight_cache as pwc
    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api',
        lambda: SimpleNamespace(encoder_source_sha256=lambda: "a" * 64))
    monkeypatch.setattr(campaign.th, "encoder_recipe", lambda: {})
    monkeypatch.setattr(pwc, "_production_cache_source_sha256", lambda: "b" * 64)
    common = dict(weights={}, acts={}, hessians={}, menus={}, calibration_identity={},
                  serving_scope=None, static_scales={}, static_scale_policy=None)
    old = campaign.campaign_checkpoint_identity(settings=dict(), **common)
    new = campaign.campaign_checkpoint_identity(settings=dict(
        acquisition_request=None, acquisition_request_sha256=None), **common)
    assert canonical_json(old, where="old") == canonical_json(new, where="new")
    schedule_value = {"q": {FAMILY: [896]}}
    origin = {"request_sha256": "a" * 64, "expanded_actual_work_count": 1}
    bound = [campaign.campaign_checkpoint_identity(settings=dict(
        acquisition_request=path, acquisition_request_sha256="a" * 64,
        acquisition_schedule=schedule_value, acquisition_origin=origin), **common)
        for path in ("first/request.json", "second/request.json")]
    assert bound[0] == bound[1]
    assert bound[0]["settings"]["acquisition_schedule"] == schedule_value


def test_new_campaign_plans_exact_reference_and_law_draw_encodes(tmp_path, monkeypatch):
    from prismaquant.cost_stage_checkpoint import prepare_journal
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
    from prismaquant.tessera_campaign_cli import campaign_argument_parser

    module = "model.layers.0.feed_forward.experts"
    packed = f"{module}.gate_up_proj"
    profile = Lfm2MoeProfile()
    sample = campaign_table.stack_sample_from_probe(packed, {
        "_packed_experts_module": module, "_packed_param": "gate_up_proj",
        "num_experts": 3, "h_trace": 7.0, "h_trace_per_expert": [1.0, 2.0, 4.0],
    }, profile, sampled_experts=range(3), inclusion_prob=dict.fromkeys(range(3), 1.0),
        seed=11, design="census", transfer_law_experts=(0, 2), reference_q256=896)
    experts = {f"{module}.{expert}.{role}": SimpleNamespace(module_qname=module)
               for expert in range(3) for role in ("w1", "w3")}
    dense = "model.layers.1.mlp.down_proj"
    names = [*experts, dense]
    groups = campaign.resolve_anchor_groups(names, profile=profile, expert_members=experts)
    legal = [832, 896, 960, 1024, 1088]
    rates = {name: {FAMILY: set(legal)} for name in names}
    grids, _ = campaign.anchor_group_rate_grids(groups, rates,
        encode_structure=None, projected_units={})
    weights = dict.fromkeys(names, torch.zeros((32, 256), dtype=torch.bfloat16))
    menus = dict.fromkeys(names, [SimpleNamespace(family=FAMILY, body_rate_q256=q) for q in legal])
    default = vars(arguments(acquisition_request=None, acquisition_request_sha256=None))
    placement = SimpleNamespace(**default, reference_law_samples={packed: sample})
    snap = lambda rate, allowed: min(allowed, key=lambda q: (abs(q - rate), q))
    actual = campaign._campaign_round_one_schedule(groups, grids, placement=placement,
        audit_units=set(), snap=snap, rates_by_unit=rates)
    expected = {(name, FAMILY, 896) for name in experts}
    expected |= {(f"{module}.{expert}.{role}", FAMILY, q)
                 for expert in (0, 2) for role in ("w1", "w3") for q in (832, 1088)}
    expected |= {(dense, FAMILY, q) for q in (832, 960, 1088)}
    assert {(name, family, q) for name, families in actual.items()
            for family, rungs in families.items() for q in rungs} == expected

    parser = campaign_argument_parser(description="Plan the first encodes.")
    argv = ["--model", "model", "--out", "out.pkl", "--cache-dir", "cache"]
    assert not parser.parse_args(argv).reference_law_anchors
    assert parser.parse_args([*argv, "--reference-law-anchors"]).reference_law_anchors
    untiered = campaign._campaign_round_one_schedule(groups, grids, placement=anchor_placement(arguments()),
        audit_units=set(), snap=snap, rates_by_unit=rates)
    assert all(families == {FAMILY: [832, 960, 1088]} for families in untiered.values())

    primed = []
    compatible_batches = cell_measurement.compatible_batches

    def batch(pending, **kwargs):
        assert len(pending) == len(expected)
        assert set(pending) == expected
        return compatible_batches(pending, **kwargs)

    monkeypatch.setattr(cell_measurement, "compatible_batches", batch)
    checkpoint = tmp_path / "anchors.json"
    prime_args = dict(placement=placement, seed_checkpoint=None, batch_size=2, max_artifact_bpp=0,
        checkpoint=checkpoint, targets=names, menus=menus, weights=weights, profile=profile,
        expert_members=experts, encode_structure=None, projected_units={}, audit_units=set(), route_cache={},
        schedule=actual)
    campaign._prime_first_anchor_batch(SimpleNamespace(prime=primed.append), **prime_args)
    pending = sorted(expected, key=lambda cell: (cell[0] == dense, cell))
    batches = compatible_batches(pending, weights=weights, batch_size=2)
    assert primed == [[name for name, _, _ in batches[0]]]

    common = dict(weights={}, acts={}, hessians={}, menus={}, calibration_identity={},
                  serving_scope=None, static_scales={}, static_scale_policy=None)
    old = campaign.campaign_checkpoint_identity(settings={}, **common)
    assert campaign.campaign_checkpoint_identity(settings={"reference_law_anchors": False}, **common) == old
    new = campaign.campaign_checkpoint_identity(settings={"reference_law_anchors": True,
        "reference_law_schedule": actual}, **common)
    assert new["settings"]["reference_law_schedule"] == actual
    parts = checkpoint.with_name(checkpoint.name + ".parts")
    stream = checkpoint.with_name(checkpoint.name + campaign.STREAM_JOURNAL_SUFFIX)
    for journal_args in (dict(checkpoint_dir=parts, manifest_path=checkpoint, stage=campaign.STAGE),
                         dict(checkpoint_dir=stream, stage=campaign.STREAM_JOURNAL_STAGE)):
        _, old_sha, _ = prepare_journal(**journal_args, resume=True, qnames=names, identity=old)
        with pytest.raises(RuntimeError, match="identity mismatch.*reference_law_schedule"):
            prepare_journal(**journal_args, resume=True, qnames=names, identity=new,
                            seal_fields=campaign_wire.CAMPAIGN_CHECKPOINT_SEAL_FIELDS)
    with pytest.raises(RuntimeError, match="seed checkpoint.*reference_law_schedule"):
        campaign._adopt_seed_checkpoint(checkpoint, None, targets=names, wire_dir=tmp_path,
            adopt=lambda *a, **k: pytest.fail("The campaign accepted a seed row."), admits=lambda *_: True,
            identity_sha256=old_sha, expected_identity=new)
    primed.clear()
    campaign._prime_first_anchor_batch(SimpleNamespace(prime=primed.append), **prime_args)
    assert not primed


def test_tiered_campaign_encodes_only_uncovered_requested_cells(tmp_path, monkeypatch):
    import json
    import pickle
    from contextlib import ExitStack

    from prismaquant.cost_stage_checkpoint import stored_manifest_identity
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.tessera_campaign_cli import parse_campaign_arguments
    from prismaquant.tessera_campaign_requests import campaign_scope_request, loaded_campaign_request

    module = "model.layers.0.feed_forward.experts"
    dense = "model.layers.1.mlp.down_proj"
    profile = Lfm2MoeProfile()
    monkeypatch.setattr(profile, "campaign_dense_unit_names", lambda *a, **k: [dense])
    records, expert_shapes, packed_shapes = {}, {}, {}
    expected = {(dense, FAMILY, q) for q in (768, 960, 1152)}
    for param, roles in [("gate_up_proj", ("w1", "w3")), ("down_proj", ("w2",))]:
        packed = f"{module}.{param}"
        counts = dict.fromkeys(map(str, range(4)), 8)
        draw = campaign_table.draw_stack_sample(counts, 2, seed=11, stack=packed)
        law_experts = list(map(int, draw["units"]))
        records[packed] = dict(probe_row=dict(_packed_experts_module=module,
            _packed_param=param, num_experts=4, h_trace=10.0, h_trace_per_expert=[1, 2, 3, 4]),
            sampled_experts=list(range(4)), inclusion_prob=dict.fromkeys(counts, 1.0),
            seed=0, design="census", transfer_law_experts=law_experts, reference_q256=960,
            law_draw=dict(draw=draw, audit_experts=law_experts[:1],
                sizes=dict(source="counts", values=counts, sha256=draw["size_sha256"])))
        packed_shapes[packed] = (4, 32 * len(roles), 256)
        for e in range(4):
            for role in roles:
                name = f"{module}.{e}.{role}"
                expert_shapes[name] = (32, 256)
                expected.add((name, FAMILY, 960))
                if e in law_experts:
                    expected.update((name, FAMILY, q) for q in (832, 1088))
    members = tuple(SimpleNamespace(qname=name, module_qname=module) for name in expert_shapes)
    selection = tmp_path / "units.json"
    selection.write_text(json.dumps(dict(schema=campaign_selection.UNITS_SCHEMA_V2, groups=[
        dict(key=f"s:{module}", members=list(expert_shapes), stack_samples=records,
             sampled=sorted(name for name, _, q in expected if name != dense and q == 832),
             inclusion_probability=dict.fromkeys(expert_shapes, 1.0)),
        dict(key=f"u:{dense}", members=[dense]),
    ])))
    weight = (torch.arange(32 * 256).reshape(32, 256) % 23 - 11).to(torch.bfloat16) / 32
    rows = torch.linspace(-1, 1, 8 * 256).reshape(8, 256)
    identity = campaign.th.calibration_identity("campaign fixture",
        [torch.arange(8).reshape(1, 8)], fit_tokens=8)

    def run(root, *, tiered, output="cost.pkl"):
        wire = root / "wire"
        wire.mkdir(parents=True, exist_ok=True)
        args = parse_campaign_arguments(["--model", "model", "--out", str(root / output),
            "--cache-dir", str(root), "--hessian", "off", "--max-artifact-bpp", "0",
            "--max-rounds", "2", "--anchor-budget", "3", "--anchor-batch-size", "1",
            *(["--reference-law-anchors", "--units", str(selection)] if tiered else [])])
        args.calibration_input_receipt = None
        population = (campaign_table.ExpertPopulation(members, {module: expert_shapes}, packed_shapes, {})
                      if tiered else campaign_table.ExpertPopulation((), {}, {}, {}))
        monkeypatch.setattr(campaign, "_require_campaign_population", lambda *_: population)
        scope = campaign.resolve_campaign_scope(campaign_scope_request(args), None, profile,
            mode="research", device="cpu", serving_target=None, selected_capture_census=None,
            capture_unit_names=None, acquisition=None)
        names = [*scope.dense_targets, *scope.expert_targets]
        legal = [768, 832, 896, 960, 1024, 1088, 1152] if tiered else [1024, 1280, 1536]
        menu = [SimpleNamespace(family=FAMILY, body_rate_q256=q, format_name=f"{FAMILY}_R{q}",
            bpp=q / 256, admission=SimpleNamespace(activation_contract="fp8_e4m3")) for q in legal]
        monkeypatch.setattr(campaign, "resolve_campaign_menu", lambda *a, **k: SimpleNamespace(
            menus=dict.fromkeys(names, menu), context_by_unit=None, structure_by_unit=None,
            encode_structure=None, no_admitted_rung=[], expert_projection=None,
            projected_units={}, partition=None))
        request = loaded_campaign_request(args, mode="research", selected_source=False,
            streaming_head=False, wire_dir=wire, checkpoint=root / "anchors.json", identity_threads=1)
        with ExitStack() as stack:
            return campaign.run_loaded_campaign(request, weights=dict.fromkeys(names, weight),
                statistics=(dict.fromkeys(names, rows), {}, {}, {}), hessian_identity=identity,
                hessian_token_count=8, hessian_token_min=8, scope=scope, profile=profile,
                static_scales={}, static_scale_policy=None, device="cpu", cache_dir=root,
                calibration_cache=None, capture_identity=None, hessian_status=dict(reason="off", kwargs=[], recipe={}),
                model_load_contract=None, attention_implementation=None, capture_runtime=None,
                serving_target=None, source_scope=stack, waits=None, encoder_seal_ahead=None,
                source_authentication=None, selected_source_preparation=None, selected_resources=None,
                selected_guard=None, checkpoint_settings=vars(args).copy())

    covered = (f"{module}.0.w1", FAMILY, 960)
    calls, caches = [], []
    interrupted = True

    def encode(*, qnames, format_name, cache, wire_dir, **_):
        name, = qnames
        family, rate = format_name.rsplit("_R", 1)
        q = int(rate)
        cell = (name, family, q)
        if interrupted and cell != covered:
            raise RuntimeError("Stop after the covered cell.")
        calls.append(cell)
        caches.append(cache)
        data = f"{name}:{format_name}".encode()
        campaign_wire.wire_path(wire_dir, name, format_name).write_bytes(data)
        return [campaign_table.CampaignAnchor(qname=name, family=family, format_name=format_name,
            body_rate_q256=q, dloss=960 / q, dloss_stderr=0, memory_bytes=4096,
            bits_per_param=q / 256, activation_contract="fp8_e4m3", activation_quantized=True,
            wire_bytes=len(data), seconds=0, hessian_applied=False)]

    def wire_record(anchor, root, identity, *, existing=None):
        path = campaign_wire.wire_path(root, anchor.qname, anchor.format_name)
        data = path.read_bytes()
        assert len(data) == anchor.wire_bytes
        record = {"identity": identity, "file": path.name, "data": data.hex()}
        if existing is not None:
            assert existing == record
        return record

    monkeypatch.setattr(cell_measurement, "measure_cells", encode)
    for owner in (campaign, campaign_identity):  # the campaign and its identity holders
        monkeypatch.setattr(owner, "_checkpoint_anchor_identity", lambda *a, **k: {})
    monkeypatch.setattr(campaign_wire, "checkpoint_wire_record", wire_record)
    monkeypatch.setattr(campaign, "next_anchor_rate", lambda *_: None if interrupted else 1024)
    tier = tmp_path / "tier"
    try:
        with pytest.raises(RuntimeError, match="failed to price"):
            run(tier, tiered=True)
    except campaign_table.StackSampleError as exc:
        assert False, str(exc)
    assert calls == [covered]
    interrupted = False
    calls.clear()
    caches.clear()
    assert run(tier, tiered=True) == 0
    assert sorted(calls) == sorted(expected - {covered})
    assert isinstance(caches[0], ProductionWeightCache)
    assert all(cache is caches[0] for cache in caches)
    bound = stored_manifest_identity(tier / "anchors.json")
    assert {(name, family, q) for name, families in bound["settings"]["reference_law_schedule"].items()
            for family, rates in families.items() for q in rates} == expected
    assert bound["stack_sampling_identity"] == records

    legacy = tmp_path / "legacy"
    assert run(legacy, tiered=False) == 0
    settings = stored_manifest_identity(legacy / "anchors.json")["settings"]
    assert not {"reference_q256", "lower_target_q256", "upper_target_q256",
                "reference_law_schedule"} & settings.keys()
    before = pickle.loads((legacy / "cost.pkl").read_bytes())
    assert before["provenance"]["surfaces"][dense][FAMILY]["rungs"] == [1024, 1280, 1536]
    files = [legacy / "anchors.json", *sorted((legacy / "wire").glob("*.tessera"))]
    assert len(files) == 4
    original = [path.read_bytes() for path in files]
    monkeypatch.setattr(cell_measurement, "measure_cells",
        lambda **_: pytest.fail("Dense resume must not encode a cell."))
    assert run(legacy, tiered=False, output="resumed.pkl") == 0
    after = pickle.loads((legacy / "resumed.pkl").read_bytes())
    assert after["costs"] == before["costs"]
    assert [path.read_bytes() for path in files] == original


def test_real_cpu_scalar_renderer_publishes_exact_requested_wire(tmp_path):
    pytest.importorskip("tessera.export")
    from tessera.unit_artifact import read_unit_artifact
    from prismaquant import tessera_hessian as th
    name, fmt, q = "model.layers.0.proj", "TESSERA_E4M3_K1_R1024", 1024
    weight = (torch.arange(32 * 256, dtype=torch.float32).reshape(32, 256) % 23 - 11).to(torch.bfloat16) / 32
    rows = torch.linspace(-1, 1, 8 * 256).reshape(8, 256)
    source = th.activation_source({name: th.hessian_from_rows(rows)},
        th.calibration_identity("cpu acquisition fixture", [torch.arange(8).reshape(1, 8)], fit_tokens=8))
    requests = {name: {FAMILY: [q], DEFERRED: []}}
    actual = campaign._campaign_round_one_schedule({"u:" + name: [name]},
        {"u:" + name: {FAMILY: [q], DEFERRED: [q]}}, placement=anchor_placement(arguments()), audit_units=set(),
        snap=None, requests=requests, rates_by_unit={name: {FAMILY: {q}, DEFERRED: {q}}})
    campaign._require_campaign_acquisition_source(name, weight, _cb_cache_tensor_identity(weight))
    cache = SimpleNamespace(weights={}, cache_dir=None)
    anchor = cell_measurement.measure_cell(qname=name, weight=weight, activations=rows,
        format_name=fmt, cache=cache, wire_dir=tmp_path, hessian_required=True,
        activation_kwargs_for=cell_measurement.encoder_kwargs_memo(source, {name: weight}, "cpu"))
    campaign_table.require_campaign_acquisition_anchor(anchor, actual)
    wire = campaign_wire.wire_path(tmp_path, name, fmt)
    assert wire.is_file() and anchor.wire_bytes == wire.stat().st_size
    decoded = read_unit_artifact(wire.read_bytes(), device="cpu")
    assert torch.equal(decoded.to(torch.bfloat16), cache.weights[name, fmt])
    assert anchor.hessian_applied and anchor.body_rate_q256 == q
    assert actual[name][DEFERRED] == []
    identity = campaign._checkpoint_anchor_identity(anchor, weights={name: weight},
        menus={name: [SimpleNamespace(format_name=fmt)]}, calibration_source=source,
        static_scales={}, projected_units={})
    record = campaign_wire.checkpoint_wire_record(anchor, tmp_path, identity)
    assert campaign_wire.checkpoint_wire_record(anchor, tmp_path, identity, existing=record) == record
