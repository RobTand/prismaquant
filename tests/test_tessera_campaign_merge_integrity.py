"""A campaign merge must preserve the journal's existing trust boundary."""
from __future__ import annotations

from copy import deepcopy
import json
import pickle

import pytest

from prismaquant import tessera_campaign_table as campaign_table


def _journal(tmp_path, row_id="row", states=None, *, qname="a", **identity_fields):
    from prismaquant.cost_stage_checkpoint import prepare_journal, write_unit, unit_path

    row = tmp_path / row_id
    manifest = row / "cost.anchors.json"
    states = {qname: {"measured": {"rung": 1.0}}} if states is None else states
    identity = dict(units={name: {"weight": "w" + name} for name in states}, **identity_fields)
    parts, digest, _ = prepare_journal(
        row / "cost.anchors.json.parts", stage=campaign_table.STAGE, resume=True,
        identity=identity, qnames=sorted(states), manifest_path=manifest)
    for name, state in states.items():
        write_unit(parts, stage=campaign_table.STAGE, qname=name, identity_sha256=digest, state=state)
    return row, manifest, unit_path(parts, next(iter(states)))


@pytest.fixture(scope="module")
def journal_files(tmp_path_factory):
    row, manifest, shard = _journal(tmp_path_factory.mktemp("journal"))
    return tuple((path.relative_to(row), path.read_bytes()) for path in (manifest, shard))


@pytest.fixture
def journal(tmp_path, journal_files):
    row = tmp_path / "row"
    manifest, shard = (row / name for name, _ in journal_files)
    shard.parent.mkdir(parents=True)
    for name, data in journal_files:
        (row / name).write_bytes(data)
    return row, manifest, shard


POLICY = {"schema": "prismaquant.tessera_campaign_family_restriction.v1",
          "dense": ["TESSERA_BF16_K1", "TESSERA_E4M3_K1"],
          "routed_moe": ["TESSERA_E4M3_K1"]}


def _restricted_row(tmp_path, row_id, qname, structure, policy=POLICY):
    """One row's journal, restricted to its own unit the way a campaign row is."""
    fields = {} if policy is None else dict(
        family_restriction=dict(policy=policy, structure_by_unit={qname: structure}))
    row, _, _ = _journal(tmp_path, row_id, qname=qname, **fields)
    return row


def test_merge_checkpoint_unions_a_dense_row_and_a_routed_row(tmp_path):
    """Rows of one campaign carry different structure maps (PQ #487)."""
    rows = {"row-0000": str(_restricted_row(tmp_path, "row-0000", "a", "dense")),
            "row-0001": str(_restricted_row(tmp_path, "row-0001", "b", "routed_moe"))}
    merged = campaign_table.merge_checkpoint(rows, tmp_path / "merged" / "cost.anchors.json")
    assert merged["identity"]["family_restriction"] == {
        "policy": POLICY, "structure_by_unit": {"a": "dense", "b": "routed_moe"}}
    assert sorted(merged["identity"]["units"]) == ["a", "b"]
    assert [entry["qname"] for entry in merged["units"]] == ["a", "b"]


def test_merge_checkpoint_refuses_a_conflicting_restricted_structure(tmp_path):
    first = _restricted_row(tmp_path, "row-0000", "a", "dense")
    second = _restricted_row(tmp_path, "row-0001", "b", "routed_moe")
    manifest = second / "cost.anchors.json"
    value = json.loads(manifest.read_text())
    value["identity"]["family_restriction"]["structure_by_unit"]["a"] = "routed_moe"
    manifest.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="a"):
        campaign_table.merge_checkpoint({"row-0000": str(first), "row-0001": str(second)},
                                  tmp_path / "merged.json")


def test_merge_checkpoint_refuses_a_restricted_row_beside_an_unrestricted_one(tmp_path):
    rows = {"row-0000": str(_restricted_row(tmp_path, "row-0000", "a", "dense")),
            "row-0001": str(_restricted_row(tmp_path, "row-0001", "b", None,
                                            policy=None))}
    with pytest.raises(RuntimeError, match="restrict"):
        campaign_table.merge_checkpoint(rows, tmp_path / "merged.json")


def test_merge_checkpoint_refuses_two_policies(tmp_path):
    other = {**POLICY, "dense": ["TESSERA_E4M3_K1"]}
    rows = {"row-0000": str(_restricted_row(tmp_path, "row-0000", "a", "dense")),
            "row-0001": str(_restricted_row(tmp_path, "row-0001", "b", "routed_moe",
                                            policy=other))}
    with pytest.raises(RuntimeError, match="policy"):
        campaign_table.merge_checkpoint(rows, tmp_path / "merged.json")


@pytest.mark.parametrize("field,value", [
    ("payload_sha256", "0" * 64),
    ("identity_sha256", "0" * 64),
    ("qname", "another-unit"),
    ("stage", "another-stage"),
    ("schema", "another-schema"),
])
def test_merge_refuses_a_shard_the_journal_itself_refuses(tmp_path, journal, field, value):
    row, _, shard = journal
    envelope = pickle.loads(shard.read_bytes())
    envelope[field] = value
    shard.write_bytes(pickle.dumps(envelope))
    out = tmp_path / "merged" / "cost.anchors.json"
    with pytest.raises(RuntimeError, match=field):
        campaign_table.merge_checkpoint({"row-0000": str(row)}, out)
    assert not out.exists()


def test_merge_refuses_a_manifest_with_a_wrong_identity_digest(tmp_path, journal):
    row, manifest, _ = journal
    value = json.loads(manifest.read_text())
    value["identity_sha256"] = "0" * 64
    manifest.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="identity_sha256"):
        campaign_table.merge_checkpoint({"row-0000": str(row)}, tmp_path / "merged.json")


def test_merge_refuses_a_manifest_that_drops_an_identity_unit(tmp_path, journal):
    row, manifest, _ = journal
    value = json.loads(manifest.read_text())
    value["units"] = []
    manifest.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="units"):
        campaign_table.merge_checkpoint({"row-0000": str(row)}, tmp_path / "merged.json")


def _resume_merged(out, merged):
    from prismaquant.cost_stage_checkpoint import prepare_journal

    _, _, states = prepare_journal(
        out.with_name(out.name + ".parts"), stage=campaign_table.STAGE, resume=True,
        identity=merged["identity"], qnames=sorted(merged["identity"]["units"]),
        manifest_path=out)
    return states


def test_valid_merged_journal_resumes_through_the_owned_reader(tmp_path, journal):
    row, _, _ = journal
    out = tmp_path / "merged" / "cost.anchors.json"
    merged = campaign_table.merge_checkpoint({"row-0000": str(row)}, out)
    assert _resume_merged(out, merged) == {"a": {"measured": {"rung": 1.0}}}


def _anchor_rows(name, family, points):
    return [campaign_table.CampaignAnchor(
        qname=name, family=family, format_name=f"{family}_R{rate}", body_rate_q256=rate,
        dloss=float(loss), dloss_stderr=0.0, memory_bytes=1024, bits_per_param=4.0,
        activation_contract="bfloat16", activation_quantized=False,
        wire_bytes=1100, seconds=1.0, hessian_applied=True) for rate, loss in points]


def test_authenticated_row_journal_union_prices_like_one_campaign(tmp_path):
    family = "TESSERA_E2M1_K1"
    rows, states, samples = {}, {}, {}
    experts, law_experts = (0, 1, 2, 3), (0, 1, 2)
    for layer in (7, 8):
        module = f"model.layers.{layer}.feed_forward.experts"
        packed = f"{module}.down_proj"
        samples[packed] = campaign_table.StackExpertSample(
            packed_qname=packed, packed_experts_module=module, packed_param="down_proj",
            num_experts=4, stack_h_trace=4.0, h_trace_per_expert=(1.0,) * 4,
            sampled_experts=experts, inclusion_prob=dict.fromkeys(experts, 1.0),
            members={e: (f"{module}.{e}.w2",) for e in experts}, seed=3,
            design="census", transfer_law_experts=law_experts)
        row_states = {}
        for expert, (name,) in samples[packed].members.items():
            loss = expert + 1.0
            points = [(960, loss), (832, 2.0 * loss)] if expert in law_experts else [(960, loss)]
            anchors = _anchor_rows(name, family, points)
            wires = {a.format_name: dict(file=f"{name}.{a.format_name}", blob_bytes=a.wire_bytes)
                     for a in anchors}
            row_states[name] = dict(anchors=[vars(a) for a in anchors], wire_records=wires)
        row_id = f"row-{layer}"
        plan = {packed: {"transfer_law_experts": list(law_experts)}}
        rows[row_id], _, _ = _journal(tmp_path, row_id, row_states, stack_sampling_identity=plan)
        states.update(row_states)

    def price(evidence):
        anchors = {name: {family: [campaign_table.CampaignAnchor(**a) for a in state["anchors"]]}
                   for name, state in evidence.items()}
        return campaign_table.campaign_cost_payload(
            anchors, {}, loo={}, provenance={}, stack_samples=samples)

    whole = price(states)
    assert set(whole["costs"]) == set(samples)
    for packed, formats in whole["costs"].items():
        target = formats[f"{family}_R832"]
        assert target["output_mse"] == pytest.approx(5.0)
        assert target["transfer_law"]["held_out"] == packed
        assert target["transfer_law"]["pooled_stacks"] == sorted(samples.keys() - {packed})

    for index, row_order in enumerate((rows, dict(reversed(rows.items())))):
        out = tmp_path / f"merged-{index}" / "cost.anchors.json"
        merged = campaign_table.merge_checkpoint(row_order, out)
        assert set(merged["identity"]["stack_sampling_identity"]) == set(samples)
        resumed = _resume_merged(out, merged)
        assert resumed == states
        assert price(resumed) == whole


def test_refusal_order_does_not_depend_on_anchor_insertion_order():
    def payload(names):
        family = "TESSERA_BF16_K1"
        return campaign_table.campaign_cost_payload(
            {name: {family: _anchor_rows(name, family, [(1792, 1.0)])}
             for name in names}, {}, loo={}, provenance={})

    assert payload(["b", "a"])["non_interpolable"] == payload(["a", "b"])["non_interpolable"]


def _payloads():
    groups = {"u:a": ["a"], "u:b": ["b"]}
    scope = dict(dense_targets=["a", "b"], expert_targets=[], dense_all=["a", "b"],
                 pinned=[], declared_stacks={}, packed_in_scope={}, packed_outside_layer_stride={},
                 anchor_groups=groups, calibration_census=dict(
                     counts={"a": 16384, "b": 16384}, token_count=16384, token_count_min=16384))
    return {f"row-{index:04d}": {
        "schema": "prismaquant.tessera_campaign_cost.v1",
        "currency": "output_mse_under_route_activation_contract",
        "costs": {unit: {"E4M3_R512": {"output_mse": 1.5, "output_mse_measured": True,
            "hessian_identity": dict(supplied=True, text_sha="ids", token_count=16384,
                text_sha256="corpus", fit_ids_sha256="ids", fit_tokens=16384,
                capture_sha256="shard-digest", kwarg=["hessian"], applied=True)}}},
        "formats": ["E4M3_R512"], "non_interpolable": [],
        "leave_one_anchor_out": {unit: {"e4m3": {"max_abs_log2_error": 0.1}}},
        "menu_sizes": {unit: 4}, "anchor_counts": {unit: {"e4m3": 3}},
        "provenance": dict(
            menu_mode="research", tp_degree=1, model="m", nsamples=32,
            seqlen=512, max_act_rows=512, layer_stride=1000, anchors_round_one=3,
            max_rounds=0, anchor_budget=12, loo_gate=0.25, max_artifact_bpp=8.0,
            cost_mode="render-score", rounds_run=2, stopped_early=False, wall_seconds=10.0,
            surfaces={unit: {"e4m3": {"anchors": 3}}}, anchor_groups={f"u:{unit}": [unit]},
            seed_checkpoint=None, unit_selection=dict(schema="prismaquant.tessera_campaign_units.v1",
                selected=True, groups=[dict(key=f"u:{unit}", members=[unit])]),
            campaign_scope=deepcopy(scope),
            activation_static_scales=dict(policy="p", path=None, units={"a": 1.0, "b": 2.0}),
            hessian=dict(supplied=True, calibration_identity={"text_sha256": "corpus"},
                         capture_sha256="shard-digest")),
    } for index, unit in enumerate(("a", "b"))}


def test_merge_accepts_stack_incomplete_rung_refusal_without_family():
    payloads = _payloads()
    refusal = {"qname": "a", "format_name": "TESSERA_BF16_K1_R1792",
               "reason": "stack_rung_incomplete_over_sample", "missing_experts": [2]}
    payloads["row-0000"]["non_interpolable"] = [refusal]
    merged = campaign_table.merge_payloads(payloads, census={"counts": {}}, capture_sha256="merged")
    assert merged["non_interpolable"] == [refusal]


def test_merge_carries_the_union_of_identity_migration_records(tmp_path, journal):
    record = {"schema": "prismaquant.identity_migration.v1", "proof_bundle_sha256": "p" * 64,
              "old_pins": {"prismaquant_source_sha256": "a" * 64}, "new_pins": {"prismaquant_source_sha256": "b" * 64},
              "old_identity_sha256": "row-specific", "shards": 3}
    row, manifest, _ = journal
    data = json.loads(manifest.read_text())
    data["identity_migration"] = [record]
    manifest.write_text(json.dumps(data))
    out = tmp_path / "merged" / "cost.anchors.json"
    merged = campaign_table.merge_checkpoint({"row-0000": str(row)}, out)
    carried = json.loads(out.read_text())["identity_migration"]
    assert merged["identity_migration"] == carried
    assert carried[0]["proof_bundle_sha256"] == "p" * 64 and "old_identity_sha256" not in carried[0]

    payloads = _payloads()
    for row_id, payload in payloads.items():
        payload["provenance"]["identity_migration"] = [dict(record, old_identity_sha256=row_id)]
    merged_payload = campaign_table.merge_payloads(payloads, census={"counts": {}}, capture_sha256="merged")
    assert merged_payload["provenance"]["identity_migration"] == carried
    del payloads[sorted(payloads)[0]]["provenance"]["identity_migration"]
    merged_payload = campaign_table.merge_payloads(payloads, census={"counts": {}}, capture_sha256="merged")
    assert merged_payload["provenance"]["identity_migration"] == carried


def test_the_uncalled_table_names_stay_deleted():
    assert not {"_bound_pickle", "REFERENCES_NAME", "SCALES_NAME"} & set(vars(campaign_table))
