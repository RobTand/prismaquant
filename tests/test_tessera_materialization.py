"""Selection is non-exportable; materialization preserves chosen prices and bytes."""

import copy
import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import prismaquant
import pytest
import torch

from prismaquant import tessera_campaign_rows as campaign_rows
from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant import tessera_render
from prismaquant import tessera_campaign_wire as campaign_wire
from prismaquant import tessera_calibration_forward as calibration_forward
from prismaquant import tessera_campaign_table as campaign_table
from prismaquant.tessera_campaign_scope import CENSUS_SCHEMA
from prismaquant import tessera_materialization as tm
from prismaquant import tessera_lane
from prismaquant import tessera_campaign as tc
from prismaquant import tessera_expert_projection as tep
from prismaquant.layer_config import canonicalize_assignment, load_assignment
from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
from test_tessera_packed_export_scope import _pack, _pack_payload
from test_tessera_export_projection import case, _cli, _isolate_other_gates, _units, FMT, STACK, N, DENSE, ROUTER
from test_tessera_stack_sample_cost import _packed_probe_row


EXPECTED_DIGESTS = {
    "dense": "7f9943c40416c736971db8f18b247bba6cb3418d4c2b69730657bddafc8ec17a",
    "solo": "076406db7e7941289c5811e489938521078cc24d495dc195f3dce1e5f296a6f0",
    "peers": "7cbc9dc4cca161f42d14b685d10d7acc620f7289424c6e36db69b932c3e187f7",
    "lfm-TESSERA_BF16_K1_R256": "ad24604f470e2689ec7383ea2357a25f315fc32f96c4a7df014f3de3854b9dad",
    "lfm-TESSERA_BF16_K1_R1142": "5996dc3b744c375dc24b77352bdcef82f820d766564649676c3c8fe1e5a84503",
    "lfm-TESSERA_BF16_K1_R2027": "4a326a64b02fe1abd04946b64db504028cfaebec23ec4fb0837175c778084a5e",
    "lfm-TESSERA_E2M1_K1_R256": "0ecf58fddbc49644870893c8fe79f91ab79ad07c0d45ab5e55d0e65e3b7ac53c",
    "lfm-TESSERA_E2M1_K1_R512": "8823e9d1f492d2ce25b3073bab8b8cb43963cd70388396ba86658f6ede0d03ef",
}
FAMILY = "TESSERA_E2M1_K1"
LAW_EXPERTS = (0, 1, 2)


def _cost_anchor(name, rate, loss):
    return campaign_table.CampaignAnchor(name, FAMILY, f"{FAMILY}_R{rate}", rate, loss, 0.0,
                                         1024, 4.0, "bfloat16", False, 1100, 1.0)


def _census_sample(packed, probe, profile, *, seed, **plan):
    experts = range(probe["num_experts"])
    return campaign_table.stack_sample_from_probe(
        packed, probe, profile, sampled_experts=experts,
        inclusion_prob=dict.fromkeys(experts, 1.0), seed=seed, design="census", **plan)


def _two_tier_cost_inputs(stack_count, profile):
    anchors, samples, probes = {}, {}, {}
    for layer in range(stack_count):
        module = f"model.layers.{layer}.feed_forward.experts"
        packed = f"{module}.down_proj"
        probes[packed] = dict(_packed_probe_row(4, [1.0] * 4, packed_param="down_proj"),
                              _packed_experts_module=module)
        samples[packed] = _census_sample(packed, probes[packed], profile, seed=3,
                                         transfer_law_experts=LAW_EXPERTS)
        for expert, (name,) in samples[packed].members.items():
            reference = 2.0 ** (expert - 8)
            rows = [_cost_anchor(name, 960, reference)]
            if expert in LAW_EXPERTS:
                rows += [_cost_anchor(name, 832, 2 * reference),
                         _cost_anchor(name, 1088, 0.5 * reference)]
            anchors[name] = {FAMILY: rows}
    return anchors, samples, probes


def _price_cost_table(anchors, samples):
    return campaign_table.campaign_cost_payload(
        anchors, {}, loo={}, provenance={}, stack_samples=samples)


@pytest.mark.parametrize("case_id", EXPECTED_DIGESTS)
def test_one_census_rung_matches_main_cost_pickle(case_id):
    profile = Lfm2MoeProfile()
    anchors, samples = {}, {}
    if case_id == "dense":
        points = ((832, 0.25), (960, 0.125), (1088, 0.0625))
        anchors[DENSE] = {FAMILY: [_cost_anchor(DENSE, rate, loss) for rate, loss in points]}
    elif case_id.startswith("lfm-"):
        fmt = case_id.removeprefix("lfm-")
        fixture = Path(__file__).parent / "fixtures" / "tessera_stack_lfm_layer18.json"
        data = json.loads(fixture.read_text())
        samples = {packed: _census_sample(packed, probe, profile, seed=1)
                   for packed, probe in data["packed_probe_rows"].items()}
        for name, rows in data["member_anchors"].items():
            row = next(row for row in rows if row["format_name"] == fmt)
            anchors[name] = {row["family"]: [campaign_table.CampaignAnchor(qname=name, **row)]}
    else:
        anchors, samples, _ = _two_tier_cost_inputs(1 if case_id == "solo" else 2, profile)
    payload = prismaquant.digests.canonical_pickle_bytes(_price_cost_table(anchors, samples))
    assert hashlib.sha256(payload).hexdigest() == EXPECTED_DIGESTS[case_id]


@pytest.mark.parametrize("pinned", [False, True], ids=["old-record", "resume"])
def test_census_plan_survives_anchor_reappend(tmp_path, pinned):
    profile = Lfm2MoeProfile()
    anchors, original_samples, probes = _two_tier_cost_inputs(2, profile)
    groups, records = [], {}
    sizes = dict.fromkeys(map(str, range(4)), 1.0)
    for packed, sample in original_samples.items():
        draw = campaign_table.draw_stack_sample(sizes, 4, seed=3, stack=packed)
        record = dict(probe_row=probes[packed], sampled_experts=draw["units"],
                      inclusion_prob=draw["inclusion_probability"], seed=3,
                      design=draw["method"] + campaign_table.STACK_SAMPLE_COUNTS_SUFFIX,
                      transfer_law_experts=list(LAW_EXPERTS), draw=draw,
                      sizes=dict(source="counts", values=sizes, sha256=draw["size_sha256"]))
        if pinned:
            record["reference_q256"] = 960
        records[packed] = record
        members = [name for (name,) in sample.members.values()]
        groups.append(dict(key=f"s:{sample.packed_experts_module}", members=members,
                           inclusion_probability=dict.fromkeys(members, 1.0),
                           stack_samples={packed: record}))
    samples = campaign_table.selection_stack_samples(json.loads(json.dumps({"groups": groups})), profile)
    packed, target = next(iter(samples)), f"{FAMILY}_R1088"
    initial = _price_cost_table(anchors, samples)["costs"][packed][target]
    assert initial["transfer_law"]["reference_q256"] == 960
    (name,) = samples[packed].members[3]
    anchors[name][FAMILY].append(_cost_anchor(name, 832, 0.25))
    states = {name: {"anchors": [vars(row) for row in families[FAMILY]]}
              for name, families in anchors.items()}
    journal = prismaquant.cost_stage_checkpoint
    manifest = tmp_path / "cost.anchors.json"
    root = manifest.with_suffix(".json.parts")
    args = dict(stage=campaign_table.STAGE, qnames=sorted(states), manifest_path=manifest,
                identity=dict(units=dict.fromkeys(states, {}), stack_sampling_identity=records))
    _, digest, _ = journal.prepare_journal(root, resume=False, **args)
    assert journal.stored_manifest_identity(manifest)["stack_sampling_identity"] == records

    def write(name):
        journal.write_unit(root, stage=campaign_table.STAGE, qname=name,
                           identity_sha256=digest, state=states[name])

    def resume():
        _, _, loaded = journal.prepare_journal(root, resume=True, **args)
        evidence = {name: {FAMILY: [campaign_table.CampaignAnchor(**row) for row in state["anchors"]]}
                    for name, state in loaded.items()}
        return _price_cost_table(evidence, samples)

    for name in states:
        write(name)
    before = resume()
    if not pinned:
        assert set(before["costs"][packed]) == {f"{FAMILY}_R832", f"{FAMILY}_R960"}
        refusal, = [row for row in before["non_interpolable"]
                    if row["reason"] == "stack_transfer_law_reference_missing"]
        assert refusal["qname"] == packed
        assert refusal["census_rungs"] == [832, 960]
        return

    assert before["costs"][packed][target]["transfer_law"]["reference_q256"] == 960
    for (name,) in samples[packed].members.values():
        rows = states[name]["anchors"]
        rows.append(rows.pop(0))
        assert rows[0]["body_rate_q256"] == 832
        write(name)
    serialize = prismaquant.digests.canonical_pickle_bytes
    assert serialize(resume()) == serialize(before)


@pytest.fixture
def selection(case, tmp_path):
    _pack_payload(case.payload, wire_dir=case.wire_dir)
    # This materialization fixture checks actual source bytes as well as headers.
    source = case.payload['__prismaquant__'][tep.PROJECTION_KEY]['producer']['source']
    source['files'] = {name:tm._sha(case.model/name) for name in source['files']}
    source['config_sha256'] = tm._sha(case.model/'config.json')
    config = copy.deepcopy(case.payload)
    assignment = canonicalize_assignment(config)
    meta = config['__prismaquant__']
    for record in case.receipts.values():
        record['identity']['encoder_source_sha256'] = 'producer-source'
    census_identity = dict(text_sha256='a'*64, fit_ids_sha256='b'*64, fit_tokens=8,
        model=str(case.model), seed=0, nsamples=2, seqlen=4, fit_tokens_min=8,
        source='wikitext-2-raw-v1/train', split_role='calibration')
    costs = {name: {FMT: {'output_mse': 0.123}} for name in meta[tep.POPULATION_KEY]['priced']['dense']
             + meta[tep.POPULATION_KEY]['priced']['routed_experts']}
    provenance = dict(model=str(case.model), nsamples=2, seqlen=4, layer_stride=1, max_act_rows=4,
        wire_dir=str(case.wire_dir),
        hessian=dict(supplied=False, calibration_identity=census_identity, recipe={'fixture': True}),
        activation_static_scales=dict(policy='legacy_6_over_calibration_amax.v1', units={n: float(i+1) for i,n in enumerate(_units())}))
    provenance.update({key: meta[key] for key in (tep.POPULATION_KEY, tep.PROJECTION_KEY)})
    cost = dict(costs=costs, provenance=provenance,
                tessera_expert_wires={n: {FMT: r} for n,r in case.receipts.items()})
    # One missing unsampled expert demonstrates the actual selection/finalization gap.
    missing = f'{STACK}.1.w2'
    del cost[tep.EXPERT_WIRES_KEY][missing]
    packed = f'{STACK}.down_proj'
    cost['provenance'][tep.POPULATION_KEY]['stack_decisions'][packed]['sampled_members'] = [f'{STACK}.0.w2']
    cost_path = tmp_path / 'cost.pkl'
    cost_path.write_bytes(pickle.dumps(cost))
    request_path = tmp_path / 'request.json'
    output = tmp_path / 'final-layer-config.json'
    tessera_lane.write_allocation_selection_request(request_path, layer_config=config, assignment=assignment,
        cost_path=cost_path, cost_payload=cost, output_path=output)
    census = dict(schema=CENSUS_SCHEMA, model=str(case.model), nsamples=2, seqlen=4, seed=0,
        layer_stride=1, text_sha256='a'*64, fit_ids_sha256='b'*64,
        counts={n:8 for n in _units()}, max_abs={n:1.0 for n in _units()},
        anchor_groups={'s:'+STACK: _units()}, unit_shapes={n:[N,N] for n in _units()},
        expert_projection=cost['provenance'][tep.PROJECTION_KEY])
    census_path = tmp_path / 'census.json'
    census_path.write_text(json.dumps(census))
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps(dict(model=str(case.model), campaign_argv=[], cwd=str(tmp_path),
        python='python', env={}, cpus=1, headroom_gb=3)))
    return SimpleNamespace(case=case, config=config, assignment=assignment, cost=cost,
        cost_path=cost_path, request=request_path, output=output, missing=missing,
        census=census_path, spec=spec, workspace=tmp_path/'materialization')


def test_selection_does_not_publish_allocation_or_invent_missing_receipts(selection):
    s = selection
    assert not s.output.exists()
    request, cost, _source, _units, expanded = tm._request(s.request)
    assert request['status'] == 'selection_only_nonexportable'
    assert s.missing not in request['layer_config']['__prismaquant__'][tep.EXPERT_WIRES_KEY]
    assert expanded[s.missing] == FMT
    with pytest.raises(tep.ExpertProjectionError, match='no priced wire receipt'):
        tep.allocation_expert_projection_block(cost, s.assignment)
    with pytest.raises(ValueError):
        load_assignment(s.request)


@pytest.mark.parametrize('defect', ['cost', 'assignment', 'projection'])
def test_request_refuses_input_drift(selection, defect):
    s = selection
    if defect == 'cost':
        s.cost_path.write_bytes(s.cost_path.read_bytes() + b'changed')
    else:
        request = json.loads(s.request.read_text())
        if defect == 'assignment':
            request['assignment'][DENSE] = 'BF16'
        else:
            request['layer_config']['__prismaquant__'][tep.PROJECTION_KEY]['tool'] = 'changed'
        s.request.write_text(json.dumps(request))
    with pytest.raises(RuntimeError, match='changed'):
        tm._request(s.request)


def _plan(selection, monkeypatch):
    calls = []
    def row(spec, argv, **kwargs):
        calls.append((argv, kwargs))
        return dict(argv=argv, **kwargs)
    monkeypatch.setattr(campaign_rows, 'campaign_row', row)
    result = tm.plan(selection.request, selection.census, selection.workspace, selection.spec)
    return selection.workspace / 'plan.json', result, calls


def test_plan_uses_census_quanta_and_pb_row_sizing(selection):
    s = selection
    result = tm.plan(s.request, s.census, s.workspace, s.spec, anchor_batch_size=2)
    rows = json.loads((s.workspace / 'manifest.json').read_text())
    assert len(result['groups']) == len(rows) == 1
    assert result['groups'][0]['assignment'] == {n:FMT for n in _units()}
    assert rows[0]['argv'] == [
        'python', '-u', '-m', 'prismaquant.tessera_materialization', 'run',
        '--plan', str(s.workspace / 'plan.json'), '--group', '0',
        '--anchor-batch-size', '2']
    assert rows[0]['demand']['gpu'] == rows[0]['demand']['cpu'] == 1
    assert rows[0]['demand']['mem_gb'] >= 3
    assert not s.output.exists()


@pytest.mark.parametrize('campaign_argv', [[], ['--max-act-rows', '1024'],
                                        ['--streaming', '--max-act-rows', '1024']])
def test_plan_sizes_resident_materialization_from_the_priced_cap(
        selection, monkeypatch, campaign_argv):
    s = selection
    spec = json.loads(s.spec.read_text())
    spec.update(campaign_argv=campaign_argv, max_act_rows=1024)
    s.spec.write_text(json.dumps(spec))
    observed = []
    real_demand = campaign_rows.row_memory_demand

    def demand(*args, **kwargs):
        result = real_demand(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(campaign_rows, 'row_memory_demand', demand)
    result = tm.plan(s.request, s.census, s.workspace, s.spec)
    census = json.loads(s.census.read_text())
    cap = s.cost['provenance']['max_act_rows']
    assert cap != spec['max_act_rows']
    assert len(observed) == len(result['groups']) == 1
    columns = [census['unit_shapes'][name][1]
               for name in result['groups'][0]['assignment']]
    expected = (campaign_rows._model_bytes(spec['model'])
                + sum(width ** 2 * 4 + width * cap * 4 for width in columns))
    assert observed[0]['plan_bytes'] == expected
    row = json.loads((s.workspace / 'manifest.json').read_text())[0]
    assert row['demand']['mem_gb'] == observed[0]['mem_gb']


def test_plan_refuses_different_calibration(selection, monkeypatch):
    census = json.loads(selection.census.read_text())
    census['fit_ids_sha256'] = 'different'
    selection.census.write_text(json.dumps(census))
    with pytest.raises(RuntimeError, match='different draws'):
        _plan(selection, monkeypatch)


def test_plan_refuses_exportable_request_before_workspace_creation(selection):
    s = selection
    request = json.loads(s.request.read_text())
    request['status'] = 'exportable'
    s.request.write_text(json.dumps(request))
    paths = (s.request, s.cost_path, s.census, s.spec)
    before = [p.read_bytes() for p in paths]
    with pytest.raises(RuntimeError, match=r'^not a non-exportable selected-wire request$'):
        tm.plan(s.request, s.census, s.workspace, s.spec)
    assert [p.read_bytes() for p in paths] == before
    assert not s.workspace.exists() and not s.output.exists()


class ReceiptAPI:
    def encoder_source_sha256(self):
        return 'producer-source'

    def unit_input_identity(self, weight, unit, grid, rung, activation=None, *, structure=None):
        return dict(schema='tessera.cached_unit_inputs.v1', unit=unit['tensor'][:-7],
            encoder_source_sha256=self.encoder_source_sha256(),
            recipe=dict(grid=grid.name, q256=rung),
            projection={key:unit[key] for key in tep.UNIT_IDENTITY_KEYS})

    def verify_cached_unit(self, blob, record, identity):
        assert record['identity'] == identity
        assert hashlib.sha256(blob).hexdigest() == record['blob_sha256']
        assert len(blob) == record['blob_bytes']


def _completed(selection, monkeypatch, *, hessian=False):
    from prismaquant.cost_stage_checkpoint import write_unit
    from prismaquant import tessera_hessian as th
    if hessian:
        s = selection
        calibration = s.cost['provenance']['hessian']['calibration_identity']
        original = s.workspace / 'original'
        original.mkdir(parents=True)
        capture, _scales, digest = tc.write_export_inputs(original,
            hessians={s.missing:torch.eye(N)}, hessian_rows={s.missing:8},
            hessian_identity=calibration, static_scales={}, static_scale_policy='fixture')
        s.cost['provenance']['hessian'].update(supplied=True, capture_path=str(capture), capture_sha256=digest)
        s.config['__prismaquant__']['tessera_hessian'].update(supplied=True,
            **calibration, capture_sha256=digest)
        s.cost_path.write_bytes(pickle.dumps(s.cost))
        tessera_lane.write_allocation_selection_request(s.request, layer_config=s.config, assignment=s.assignment,
            cost_path=s.cost_path, cost_payload=s.cost, output_path=s.output)
    path, data, _calls = _plan(selection, monkeypatch)
    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api', lambda:ReceiptAPI())
    monkeypatch.setattr(th, 'encoder_recipe', lambda:{'fixture':True})
    monkeypatch.setattr(tm, '_verify_source', lambda *args:None)
    monkeypatch.setattr(tep, 'source_unit_weight', lambda *args:torch.ones(N,N))
    monkeypatch.setattr(th, 'activation_source', lambda *args:None)
    from prismaquant import tessera_render
    monkeypatch.setattr(tessera_render, 'rung_accepts_hessian', lambda *args:True)
    *_, identity, group = tm._inputs(path, 0)
    root, (journal, digest, _completed) = tm._journal(data, identity, 0, sorted(_units()))
    wires = root/'wire'
    wires.mkdir()
    for name, record in selection.case.receipts.items():
        (wires/record['file']).write_bytes((selection.case.wire_dir/record['file']).read_bytes())
        write_unit(journal, stage=tm.STAGE, qname=name, identity_sha256=digest,
                   state=dict(format=FMT, record=record, anchor=None))
    calibration = selection.cost['provenance']['hessian']['calibration_identity']
    capture_digest = None
    if hessian:
        _capture, _scales, capture_digest = tc.write_export_inputs(root,
            hessians={n:torch.eye(N) for n in _units()}, hessian_rows={n:8 for n in _units()},
            hessian_identity=calibration, static_scales={}, static_scale_policy='fixture')
    tm.atomic_write_json(root/'complete.json', dict(identity=identity, group=0, units=sorted(_units()),
        calibration_identity=calibration, capture_sha256=capture_digest))
    return path, root


def test_finalize_preserves_packed_decisions_and_reuses_selected_wire_bytes(selection, monkeypatch):
    path, root = _completed(selection, monkeypatch)
    report = tm.finalize(path)
    assert report['verified_source_units'] == len(_units())
    assert load_assignment(selection.output) == selection.assignment
    meta = json.loads(selection.output.read_text())['__prismaquant__']
    assert set(meta[tep.EXPERT_WIRES_KEY]) == set(_units())
    assert meta['tessera_selected_wire_materialization']['selection_prices'] == 'unchanged_sampled_stack_estimates'
    assert pickle.loads(selection.cost_path.read_bytes()) == selection.cost
    for name, record in selection.case.receipts.items():
        assert (selection.workspace/'final'/'wire'/record['file']).read_bytes() == (
            selection.case.wire_dir/record['file']).read_bytes()
    assert tm.finalize(path) == report


@pytest.mark.parametrize('defect', ['wire', 'completion', 'producer', 'recipe', 'missing_unit'])
def test_finalize_refuses_incomplete_or_contradictory_evidence(selection, monkeypatch, defect):
    from prismaquant.cost_stage_checkpoint import unit_path
    path, root = _completed(selection, monkeypatch)
    if defect == 'wire':
        record = selection.case.receipts[selection.missing]
        (root/'wire'/record['file']).write_bytes(b'corrupt')
    elif defect == 'completion':
        data = json.loads((root/'complete.json').read_text())
        data['units'].remove(selection.missing)
        tm.atomic_write_json(root/'complete.json', data)
    elif defect == 'producer':
        monkeypatch.setattr(ReceiptAPI, 'encoder_source_sha256', lambda self:'changed')
    elif defect == 'recipe':
        monkeypatch.setattr(tc.th, 'encoder_recipe', lambda:{'fixture':False})
    else:
        unit_path(root/'journal', selection.missing).unlink()
    with pytest.raises((RuntimeError, AssertionError), match='changed|incomplete|match|recipe'):
        tm.finalize(path)
    assert not selection.output.exists()


def test_finalize_unions_hessians_and_requires_exact_priced_overlap(selection, monkeypatch):
    path, root = _completed(selection, monkeypatch, hessian=True)
    result = tm.finalize(path)
    capture = torch.load(result['hessian'], map_location='cpu', weights_only=False)
    assert set(capture['H']) == set(_units())
    assert set(capture['counts']) == set(_units())
    selection.output.unlink()
    group_capture = root/'hessian_capture.pt'
    payload = torch.load(group_capture, weights_only=False)
    payload['H'][selection.missing] += 1
    _capture, _scales, digest = tc.write_export_inputs(root, hessians=payload['H'],
        hessian_rows=payload['counts'], hessian_identity=payload['provenance'],
        static_scales={}, static_scale_policy='fixture')
    complete = json.loads((root/'complete.json').read_text())
    complete['capture_sha256'] = digest
    tm.atomic_write_json(root/'complete.json', complete)
    with pytest.raises(RuntimeError, match='disagrees with priced overlap'):
        tm.finalize(path)
    assert not selection.output.exists()


def test_complete_selected_stack_needs_no_materialization_quantum(selection, monkeypatch):
    s = selection
    s.cost[tep.EXPERT_WIRES_KEY][s.missing] = {FMT:s.case.receipts[s.missing]}
    s.cost_path.write_bytes(pickle.dumps(s.cost))
    tessera_lane.write_allocation_selection_request(s.request, layer_config=s.config, assignment=s.assignment,
        cost_path=s.cost_path, cost_payload=s.cost, output_path=s.output)
    _path, result, calls = _plan(s, monkeypatch)
    assert result['groups'] == calls == []


@pytest.mark.parametrize('batch_size', [1, 2])
@pytest.mark.parametrize('reuse', [False, True])
def test_run_encodes_only_missing_selection_and_resume_verifies_existing_bytes(selection, monkeypatch, batch_size, reuse):
    from transformers import AutoModelForCausalLM
    from prismaquant import tessera_hessian as th
    s = selection
    expected_missing = [s.missing]
    if batch_size == 2:
        expected_missing.append(f'{STACK}.1.w3')
        del s.cost[tep.EXPERT_WIRES_KEY][expected_missing[-1]]
        s.cost_path.write_bytes(pickle.dumps(s.cost))
        tessera_lane.write_allocation_selection_request(s.request, layer_config=s.config, assignment=s.assignment,
            cost_path=s.cost_path, cost_payload=s.cost, output_path=s.output)
    if reuse:
        from prismaquant import tessera_calibration_cache as cc
        census = json.loads(s.census.read_text())
        from test_tessera_calibration_cache import canonical_fields
        census.update(canonical_fields())
        s.census.write_text(json.dumps(census))
        monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',lambda model:canonical_fields()['model_load_contract'])
        cache_identity = cc.capture_identity(s.census,
            calibration=s.cost['provenance']['hessian']['calibration_identity'],max_act_rows=4,
            model_load_contract=canonical_fields()['model_load_contract'],attention_implementation='eager')
        record = cc.publish_capture(s.workspace/'capture',census_path=s.census,
            identity=cache_identity,acts={n:torch.ones(4,N) for n in _units()},
            hessians={n:torch.eye(N) for n in _units()},counts=census['counts'],maxima=census['max_abs'])
        s.cost['provenance']['calibration_cache'] = record
        s.cost_path.write_bytes(pickle.dumps(s.cost))
        tessera_lane.write_allocation_selection_request(s.request,layer_config=s.config,assignment=s.assignment,
            cost_path=s.cost_path,cost_payload=s.cost,output_path=s.output)
    path, _data, _calls = _plan(s, monkeypatch)
    api = ReceiptAPI()
    identity_structures = []
    original_identity = api.unit_input_identity
    def unit_identity(*args, structure=None, **kwargs):
        identity_structures.append(structure)
        return original_identity(*args, **kwargs)
    api.unit_input_identity = unit_identity
    api.make_unit_record = lambda blob, identity, filename: dict(file=filename,
        blob_bytes=len(blob), blob_sha256=hashlib.sha256(blob).hexdigest(), identity=identity)
    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api', lambda:api)
    monkeypatch.setattr(th, 'encoder_recipe', lambda:{'fixture':True})
    monkeypatch.setattr(tm, '_verify_source', lambda *args:None)
    weight = torch.ones(N,N)
    monkeypatch.setattr(tep, 'source_unit_weight', lambda *args:weight)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained',
                        lambda *args, **kwargs:SimpleNamespace(eval=lambda:None,config=SimpleNamespace(_attn_implementation="eager")))
    monkeypatch.setattr(tc, '_require_campaign_population', lambda *args:SimpleNamespace(
        members=[SimpleNamespace(qname=n, weight=weight) for n in _units()]))
    monkeypatch.setattr(tc, '_calibration_tokens', lambda *args:(torch.ones(2,4), 'fixture'))
    calibration = s.cost['provenance']['hessian']['calibration_identity']
    monkeypatch.setattr(th, 'calibration_identity', lambda *args, **kwargs:calibration)
    captures = []
    def collect(model, targets, tokens, max_rows, device, **kwargs):
        assert not reuse, 'materialization repeated the calibration forward'
        captures.append((list(targets), max_rows))
        return ({n:torch.ones(4,N) for n in targets}, {}, {n:8 for n in targets}, {n:1.0 for n in targets})
    monkeypatch.setattr(calibration_forward, 'capture_activation_statistics', collect)
    monkeypatch.setattr(tc, '_static_input_scales', lambda *args, **kwargs:(
        s.cost['provenance']['activation_static_scales']['units'],
        s.cost['provenance']['activation_static_scales']['policy']))
    measured = []
    def measure(**kwargs):
        name = kwargs['qname']
        assert kwargs.get('structure') == 'routed_moe'
        assert kwargs['unit_id'] == name + '.weight'
        measured.append((name, kwargs['format_name']))
        record = s.case.receipts[name]
        (kwargs['wire_dir']/record['file']).write_bytes((s.case.wire_dir/record['file']).read_bytes())
        return campaign_table.CampaignAnchor(qname=name, family='TESSERA_E4M3_K1', format_name=FMT,
            body_rate_q256=1024, dloss=0.1, dloss_stderr=0.0, memory_bytes=128,
            bits_per_param=4, activation_contract='fixture', activation_quantized=True,
            wire_bytes=record['blob_bytes'], seconds=0.0)
    monkeypatch.setattr(cell_measurement, "measure_cell", measure)
    batches = []
    real_batch = cell_measurement.measure_cells
    def batch(**kwargs):
        if len(kwargs['qnames']) == 1:
            return real_batch(**kwargs)
        assert kwargs.get('structures') == {name: 'routed_moe' for name in kwargs['qnames']}
        batches.append(kwargs['qnames'])
        return [measure(qname=n, format_name=kwargs['format_name'], wire_dir=kwargs['wire_dir'],
                        structure=kwargs['structures'][n], unit_id=kwargs['projected_units'][n]['tensor'])
                for n in kwargs['qnames']]
    monkeypatch.setattr(cell_measurement, "measure_cells", batch)
    from prismaquant import tessera_render
    monkeypatch.setattr(tessera_render, 'require_tessera_batch_encoder', lambda:None)
    tm.run(path, 0, anchor_batch_size=batch_size)
    assert identity_structures == ['routed_moe'] * len(_units())
    assert measured == [(n,FMT) for n in expected_missing]
    assert batches == ([] if batch_size == 1 else [expected_missing])
    assert captures == ([] if reuse else [(sorted(_units()),4)])
    assert not s.output.exists()
    tm.run(path, 0, anchor_batch_size=1)
    assert identity_structures == ['routed_moe'] * (2 * len(_units()))
    assert measured == [(n,FMT) for n in expected_missing]
    report = tm.finalize(path)
    assert report['verified_source_units'] == len(_units())


    if reuse:
        with open(record['path'],'a') as handle:
            handle.write(' ')
        with pytest.raises(RuntimeError,match='priced calibration capture manifest changed'):
            tm.run(path,0)

@pytest.mark.parametrize('rung', [640, 768])
def test_selected_subcap_identity_verifies_real_served_wire_and_refuses_research_recipe(selection, rung):
    from prismaquant.tessera_formats import parse_tessera_format_name, tessera_served_wire_recipe, tessera_wire_recipe
    from prismaquant.tessera_render import encode_tessera_unit

    api = campaign_wire.require_checkpoint_identity_api()
    _, _, _, units, _ = tm._request(selection.request)
    unit = units[selection.missing]
    weight = torch.ones(unit['rows'], unit['cols'], dtype=torch.bfloat16)
    fmt = f'TESSERA_E2M1_K2_R{rung}'
    family, _ = parse_tessera_format_name(fmt)
    served = tessera_served_wire_recipe(family, rung, structure='routed_moe')
    expected = campaign_wire.expert_input_identity(api, weight, unit, fmt, None)
    assert expected['recipe'] == {'grid': family.payload_grid().name, 'q256': rung,
                                  **served.to_config()}
    _, blob = encode_tessera_unit(weight, fmt, hessian_required=False, recipe=served,
                                  unit_id=unit['tensor'])
    record = api.make_unit_record(blob, expected, filename='selected.tessera')
    api.verify_cached_unit(blob, record, expected)
    assert api.unit_input_identity(weight, unit, family.payload_grid(), rung) == expected
    research = {**expected, 'recipe': {**expected['recipe'],
                                     **tessera_wire_recipe(family, rung).to_config()}}
    assert research['recipe'] != expected['recipe']
    with pytest.raises(ValueError, match='identity|inputs'):
        api.verify_cached_unit(blob, record, research)


def test_real_producer_wire_materialization_and_translator_handoff(tmp_path, monkeypatch):
    """Real source/capture/encoder/receipt/translator; no served-route scoring."""
    import test_tessera_campaign_packed as packed_fixture
    from test_tessera_campaign_packed import _bridge_main_fixture, RUNG, STACK as REAL_STACK
    monkeypatch.setattr(packed_fixture, 'EXPERTS', 3)
    monkeypatch.setattr(packed_fixture._Router, 'forward', lambda self, hidden:
        torch.nn.functional.one_hot(torch.arange(len(hidden)) % 3, 3).to(hidden.dtype))
    from prismaquant import tessera_export_lane as export
    from prismaquant import tessera_hessian as th
    campaign, argv, model, encoded = _bridge_main_fixture(monkeypatch, tmp_path)
    measured_anchors = {}
    real_measure = cell_measurement.measure_cell
    def remember(**kwargs):
        anchor = real_measure(**kwargs)
        measured_anchors.setdefault(anchor.qname, {}).setdefault(anchor.family, []).append(anchor)
        return anchor
    monkeypatch.setattr(cell_measurement, "measure_cell", remember)
    assert campaign.main(argv) == 0
    census_path = tmp_path/'census.json'
    assert campaign.main([*argv, '--census-out', str(census_path)]) == 0
    cost_path = tmp_path/'cost.pkl'
    cost = pickle.loads(cost_path.read_bytes())
    # The existing CPU bridge fixture replaces only the hessian-status report.
    cost['provenance']['hessian']['recipe'] = th.encoder_recipe()
    profile = Lfm2MoeProfile()
    population = campaign._require_campaign_population(model, profile, 1)
    samples = {}
    for packed, shape in population.packed_in_scope.items():
        stats = _packed_probe_row(shape[0], [1.0]*shape[0],
            packed_param=packed.rsplit('.',1)[-1], out_features=shape[1], in_features=shape[2])
        stats['_packed_experts_module'] = REAL_STACK
        samples[packed] = campaign_table.stack_sample_from_probe(packed, stats, profile,
            sampled_experts=[0,1], inclusion_prob={0:2/3, 1:2/3, 2:2/3}, seed=0)
    retained = {n for sample in samples.values() for members in sample.members.values() for n in members}
    dense = 'model.layers.0.attention'
    measured = {n:rows for n,rows in measured_anchors.items() if n == dense or n in retained}
    prices = campaign_table.campaign_cost_payload(measured, {}, loo={},
        provenance={'provenance':cost['provenance']}, stack_samples=samples)
    prices['provenance'][tep.POPULATION_KEY] = campaign_table.campaign_population_block(
        dense_targets=[dense], expert_targets=population.qnames, dense_all=[dense], pinned=[],
        population=population, layer_stride=1, costs=prices['costs'],
        menus={n:[RUNG] for n in prices['costs']}, stack_samples=samples, profile=profile)
    missing = f'{REAL_STACK}.2.w2'
    original_record = cost[tep.EXPERT_WIRES_KEY][missing][RUNG]
    missing_names = set(cost[tep.EXPERT_WIRES_KEY]) - retained
    prices[tep.EXPERT_WIRES_KEY] = {n:rows for n,rows in cost[tep.EXPERT_WIRES_KEY].items() if n in retained}
    cost = prices
    cost_path.write_bytes(pickle.dumps(cost))
    assignment = {name:RUNG for name in cost['costs']}
    config = {name:dict(data_type='tessera', bits=4, tessera_format=fmt)
              for name,fmt in assignment.items()}
    config['__prismaquant__'] = {'tessera_hessian':{'supplied':False}}
    request = tmp_path/'request.json'
    output = tmp_path/'allocation.json'
    tessera_lane.write_allocation_selection_request(request, layer_config=config, assignment=assignment,
        cost_path=cost_path, cost_payload=cost, output_path=output)
    spec = tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(model=argv[1], campaign_argv=[], cwd=str(tmp_path),
        python='python', env={}, cpus=1, headroom_gb=3)))
    workspace = tmp_path/'materialization'
    tm.plan(request, census_path, workspace, spec)
    before = len(encoded)
    tm.run(workspace/'plan.json', 0)
    assert len(encoded) == before+len(missing_names)
    assert {row[0] for row in encoded[before:]} == missing_names
    tm.finalize(workspace/'plan.json')
    metadata = json.loads(output.read_text())['__prismaquant__']
    assert metadata[tep.EXPERT_WIRES_KEY][missing] == original_record
    assert load_assignment(output) == assignment
    from safetensors import safe_open
    shapes = {}
    for shard in Path(argv[1]).glob('*.safetensors'):
        with safe_open(str(shard), framework='pt', device='cpu') as handle:
            shapes.update({name:tuple(handle.get_slice(name).get_shape()) for name in handle.keys()})
    derived = export._write_plan_assignment(output, expected_sha256=tm._sha(output),
                                            profile=profile)
    assert load_assignment(output) == assignment
    producer_config = json.loads(Path(derived['plan_assignment']).read_text())
    from prismaquant.tessera_plan_writer import build_serving_plan, tessera_surface
    translated, _provenance = build_serving_plan(producer_config, shapes,
        cover='as-allocated', allow_disagreement=False, surface=tessera_surface(), with_control=False)
    assert translated[missing + '.weight'] == {'grid':'E4M3', 'q256':1024}


@pytest.mark.parametrize('field', ['model.safetensors', 'config.json', 'tokenizer.json'])
def test_source_verification_refuses_changed_checkpoint_files(tmp_path, field):
    source = {'files':{}, 'config_sha256':'', 'auxiliary_sha256':{}}
    for name in ('model.safetensors', 'config.json', 'tokenizer.json'):
        (tmp_path/name).write_bytes(name.encode())
    source['files']['model.safetensors'] = tm._sha(tmp_path/'model.safetensors')
    source['config_sha256'] = tm._sha(tmp_path/'config.json')
    source['auxiliary_sha256']['tokenizer.json'] = tm._sha(tmp_path/'tokenizer.json')
    tm._verify_source(tmp_path, source)
    (tmp_path/field).write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='changed'):
        tm._verify_source(tmp_path, source)


def test_plan_refuses_missing_geometry_before_pb_memory_sizing(selection, monkeypatch):
    census = json.loads(selection.census.read_text())
    del census['unit_shapes'][selection.missing]
    selection.census.write_text(json.dumps(census))
    with pytest.raises(RuntimeError, match='shape does not match'):
        _plan(selection, monkeypatch)


def test_finalize_refuses_original_capture_count_drift(selection, monkeypatch):
    path, _root = _completed(selection, monkeypatch, hessian=True)
    original = selection.cost['provenance']['hessian']['capture_path']
    capture = torch.load(original, weights_only=False)
    capture['counts'][selection.missing] += 1
    torch.save(capture, original)
    with pytest.raises(RuntimeError, match='census disagrees'):
        tm.finalize(path)
    assert not selection.output.exists()


def test_finalize_refuses_a_misnamed_seed_wire_before_reading_or_linking_it(selection, monkeypatch):
    """#2310: the filename refusal precedes the source read, not just the link."""
    from prismaquant.cost_stage_checkpoint import unit_path, write_unit
    path, root = _completed(selection, monkeypatch)
    data = tm._inputs(path)[0]
    *_, identity, _group = tm._inputs(path, 0)
    _root, (journal, digest, _done) = tm._journal(data, identity, 0, sorted(_units()))
    record = copy.deepcopy(selection.case.receipts[selection.missing])
    (root / 'wire' / 'misnamed.tessera').write_bytes(
        (root / 'wire' / record['file']).read_bytes())
    record['file'] = 'misnamed.tessera'
    unit_path(journal, selection.missing).unlink()
    write_unit(journal, stage=tm.STAGE, qname=selection.missing, identity_sha256=digest,
               state=dict(format=FMT, record=record, anchor=None))
    reads = []
    verify = ReceiptAPI.verify_cached_unit

    def spy(self, blob, record, identity):
        reads.append(record['file'])
        return verify(self, blob, record, identity)

    monkeypatch.setattr(ReceiptAPI, 'verify_cached_unit', spy)
    with pytest.raises(RuntimeError, match='seed wire filename differs'):
        tm.finalize(path)
    assert 'misnamed.tessera' not in reads
    assert not (selection.workspace / 'final' / 'wire' / 'misnamed.tessera').exists()
    assert not selection.output.exists()


def test_materialization_refuses_unbound_producer_source(selection, monkeypatch):
    s = selection
    s.cost[tep.EXPERT_WIRES_KEY] = {}
    s.cost_path.write_bytes(pickle.dumps(s.cost))
    tessera_lane.write_allocation_selection_request(s.request, layer_config=s.config, assignment=s.assignment,
        cost_path=s.cost_path, cost_payload=s.cost, output_path=s.output)
    path, _data, _calls = _plan(s, monkeypatch)
    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api', lambda:ReceiptAPI())
    with pytest.raises(RuntimeError, match='no priced producer receipt'):
        tm._inputs(path)


@pytest.mark.parametrize("colliding,malformed", [(True, False), (False, False), (False, True)])
def test_run_registers_2231_wire_coordinates_before_seed_or_fresh_publication(
        selection, tmp_path, monkeypatch, colliding, malformed):
    from transformers import AutoModelForCausalLM
    from prismaquant import production_weight_cache as pwc
    from prismaquant import model_profiles, tessera_hessian as th
    from prismaquant.tessera_formats import parse_tessera_format_name

    s = selection
    first = "model.layers.0.mlp.a.experts.0.gate_proj"
    second = ("model.layers.0.mlp__a.experts.0.gate_proj" if colliding
              else "model.layers.0.mlp.z.experts.0.gate_proj")
    names = [first, second]
    assert sorted(names) == names  # The missing coordinate is visited first.
    _request, _cost, source, original_units, _expanded = tm._request(s.request)
    units = {name: {**original_units[s.missing], "tensor": name + ".weight",
                    "wire": name + ".wire"} for name in names}
    weight = torch.ones(N, N)
    api = ReceiptAPI()
    api.make_unit_record = lambda blob, identity, filename: dict(
        file=filename, blob_bytes=len(blob),
        blob_sha256=hashlib.sha256(blob).hexdigest(), identity=identity)
    monkeypatch.setattr(campaign_wire, 'require_checkpoint_identity_api', lambda: api)
    family, rung = parse_tessera_format_name(FMT)
    seed_blob = b"priced seed wire"
    seed_record = copy.deepcopy(s.case.receipts[s.missing])
    seed_record.update(api.make_unit_record(seed_blob,
        campaign_wire.expert_input_identity(api, weight, units[second], FMT, None),
        campaign_wire.wire_path(s.case.wire_dir, second, FMT).name))
    if malformed:
        seed_record["file"] = "other-coordinate.tessera"
    seed_path = s.case.wire_dir / seed_record["file"]
    seed_path.write_bytes(seed_blob)
    provenance = copy.deepcopy(s.cost["provenance"])
    provenance["activation_static_scales"]["units"] = {name: 1.0 for name in names}
    cost = {"provenance": provenance, tep.EXPERT_WIRES_KEY: {second: {FMT: seed_record}}}
    census = json.loads(s.census.read_text())
    census.update(counts={name: 8 for name in names}, max_abs={name: 1.0 for name in names})
    data = {"workspace": str(s.workspace)}
    group = {"assignment": dict.fromkeys(names, FMT)}
    monkeypatch.setattr(tm, "_inputs", lambda *_args: (
        data, {}, cost, source, units, group["assignment"], census, {"fixture": True}, group))
    monkeypatch.setattr(tm, "_verify_source", lambda *_args: None)
    monkeypatch.setattr(model_profiles, "detect_profile", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(tep, "source_unit_weight", lambda *_args: weight)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *_args, **_kwargs: SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(tc, "_require_campaign_population", lambda *_args: SimpleNamespace(
        members=[SimpleNamespace(qname=name, weight=weight) for name in names]))
    monkeypatch.setattr(tc, "_calibration_tokens",
                        lambda *_args: (torch.ones(2, 4), "fixture"))
    calibration = provenance["hessian"]["calibration_identity"]
    monkeypatch.setattr(th, "calibration_identity", lambda *_args, **_kwargs: calibration)
    monkeypatch.setattr(calibration_forward, "capture_activation_statistics", lambda *_args, **_kwargs: (
        {name: torch.ones(4, N) for name in names}, {}, census["counts"], census["max_abs"]))
    monkeypatch.setattr(tc, "_static_input_scales", lambda *_args, **_kwargs: (
        provenance["activation_static_scales"]["units"],
        provenance["activation_static_scales"]["policy"]))
    spec = SimpleNamespace(bits_for_shape=lambda shape: 8 * shape[0] * shape[1],
                           memory_bytes_for_shape=lambda shape: shape[0] * shape[1],
                           act_dtype_name="a16")
    monkeypatch.setattr(cell_measurement.CellRecipe, "prepare", lambda **_kwargs: cell_measurement.CellRecipe(
        spec=spec, family=family, rung=rung, wire="fixture", structure="routed_moe",
        activation_contract="a16", direct_consumer=None, activation_qdq=lambda value: value, input_scale=None,
        activation_kwargs=None, hessian_required=False))
    monkeypatch.setattr(tessera_render, "encode_tessera_unit",
                        lambda tensor, *_args, **_kwargs: (tensor * 0.75, b"fresh wire"))
    publications, links, reads = [], [], []
    store, link, verify = pwc._store_rendered_weight_entry, campaign_wire.link_seed_wire, api.verify_cached_unit

    def publish(**kwargs):
        publications.append(kwargs["qname"])
        if colliding:
            pytest.fail("missing-first alias reached fresh publication")
        assert seen_cache[0]._campaign_wire_coordinates == set(group["assignment"].items())
        return store(**kwargs)

    def seed_link(*args, **kwargs):
        result = link(*args, **kwargs)
        links.append(args)
        return result

    def read_wire(*args):
        reads.append(args)
        return verify(*args)

    seen_cache = []
    cache_type = pwc.ProductionWeightCache

    def capture_cache(**kwargs):
        cache = cache_type(**kwargs)
        seen_cache.append(cache)
        return cache

    monkeypatch.setattr(pwc, "ProductionWeightCache", capture_cache)
    monkeypatch.setattr(pwc, "_store_rendered_weight_entry", publish)
    monkeypatch.setattr(campaign_wire, 'link_seed_wire', seed_link)
    monkeypatch.setattr(api, "verify_cached_unit", read_wire)
    if malformed:
        with pytest.raises(RuntimeError, match="wire filename differs"):
            tm.run(tmp_path / "plan.json", 0)
        assert publications == links == reads == []
        group_wire = s.workspace / "groups" / "0" / "wire"
        assert list(group_wire.iterdir()) == []
    elif colliding:
        with pytest.raises(ValueError) as error:
            tm.run(tmp_path / "plan.json", 0)
        assert first in str(error.value) and second in str(error.value)
        assert seed_record["file"] in str(error.value)
        assert publications == links == reads == []
        assert not list((s.workspace / "groups" / "0" / "wire").iterdir())
    else:
        tm.run(tmp_path / "plan.json", 0)
        assert publications == [first]
        assert len(links) == len(reads) == 1
        group_wire = s.workspace / "groups" / "0" / "wire"
        assert campaign_wire.wire_path(group_wire, first, FMT).read_bytes() == b"fresh wire"
        assert campaign_wire.wire_path(group_wire, second, FMT).read_bytes() == seed_blob
        # A real resume re-registers completed coordinates without injection.
        tm.run(tmp_path / "plan.json", 0)
        assert publications == [first]
        assert len(links) == 1 and len(reads) == 3
        assert seen_cache[-1]._campaign_wire_coordinates == set(group["assignment"].items())
    assert seed_path.read_bytes() == seed_blob


# --- moved from test_tessera_packed_plan_handoff.py -----------------------------------------
# Packed decisions reach the pinned producer translator as source units.

def test_preflight_packed_census_reaches_real_producer_translator(case, tmp_path, monkeypatch):
    _isolate_other_gates(monkeypatch)
    parameters = _pack(case)
    original = case.assignment.read_bytes()
    assert _cli(case, tmp_path) == 0
    build = json.loads((tmp_path / 'build.json').read_text())
    translated = Path(build.get('plan_assignment', str(case.assignment)))
    from prismaquant.tessera_plan_writer import build_serving_plan, tessera_surface
    config = json.loads(translated.read_text())
    plan, provenance = build_serving_plan(config,
        {**{n + '.weight': (N, N) for n in (DENSE, *_units())},
         ROUTER + '.weight': (2, N)},
        cover='as-allocated', allow_disagreement=False, surface=tessera_surface(), with_control=False)
    assert all(plan[n + '.weight'] == {'grid': 'E4M3', 'q256': 1024} for n in _units())
    assert not any(name in config for name in parameters)
    assert case.assignment.read_bytes() == original
    assert build['layer_config'] == str(case.assignment)
    assert build['layer_config_sha'] == hashlib.sha256(original).hexdigest()
    assert translated != case.assignment
    assert build['plan_assignment_sha256'] == hashlib.sha256(translated.read_bytes()).hexdigest()
    assert config['__prismaquant__']['tessera_export_assignment']['source_sha256'] == build['layer_config_sha']
