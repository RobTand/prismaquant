"""A merge expects the scope, or exactly what the plan declares instead.

The rows stamp the whole census scope into ``campaign_scope`` whether or not
the plan ran every row, so a plan that deliberately dropped rows must say so
under ``dense_rows_excluded`` for the merge to expect less than the scope.
The expectation is read from the plan alone -- the union of its remaining
rows' groups -- never from which rows happen to exist, and the merged table
records what it left unpriced and why.
"""
import copy
import sys
from pathlib import Path

import pytest

from prismaquant import tessera_campaign_table as campaign_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_tessera_campaign_fanout import SCOPE, _payloads, _shard

REASON = "the dense cells already exist in another table"


def _three_group_rows():
    """Two priced rows under a scope of three anchor groups (``u:c`` unpriced)."""
    scope = copy.deepcopy(SCOPE)
    scope["anchor_groups"]["u:c"] = ["c"]
    scope["dense_targets"] = scope["dense_all"] = ["a", "b", "c"]
    rows = {"row-0000": _shard("u:a", "a"), "row-0001": _shard("u:b", "b")}
    for payload in rows.values():
        payload["provenance"]["campaign_scope"] = copy.deepcopy(scope)
    return rows


def _coverage(rows, excluded=None):
    if excluded is None:
        return None
    return {"expected_groups": sorted({group for _, groups in rows for group in groups}),
            "excluded_rows": excluded["rows"], "reason": excluded["reason"]}


def _merge(rows, coverage):
    return campaign_table.merge_payloads(rows, census={"counts": {}}, capture_sha256="merged",
                                   plan_coverage=coverage)


def test_a_plan_without_the_declaration_keeps_the_scope_refusal():
    coverage = _coverage([("row-0000", ["u:a"]), ("row-0001", ["u:b"])])
    assert coverage is None
    with pytest.raises(campaign_table.MergeRefused, match=r"do not cover 1 anchor group\(s\) of the scope: u:c"):
        _merge(_three_group_rows(), coverage)


def test_a_declared_exclusion_merges_the_declared_groups_and_stamps_the_rest():
    coverage = _coverage([("row-0000", ["u:a"]), ("row-0001", ["u:b"])],
                 excluded={"rows": ["row-0002"], "reason": REASON})
    assert coverage == {"expected_groups": ["u:a", "u:b"], "excluded_rows": ["row-0002"],
                        "reason": REASON}

    merged = _merge(_three_group_rows(), coverage)
    selection = merged["provenance"]["unit_selection"]
    # True is what a selection writes; False is the monolith's whole-scope claim.
    assert selection["selected"] is True
    assert [entry["key"] for entry in selection["groups"]] == ["u:a", "u:b"]
    assert merged["provenance"]["coverage"] == {
        "schema": campaign_table.COVERAGE_SCHEMA,
        "scope_groups": 3, "priced_groups": 2, "unpriced_groups": ["u:c"],
        "excluded_rows": ["row-0002"], "reason": REASON,
    }
    assert sorted(merged["costs"]) == ["a", "b"]
    # The population block is still rebuilt over the scope, so the unpriced
    # dense unit is counted there too.
    from prismaquant.tessera_expert_projection import POPULATION_KEY
    population = merged["provenance"][POPULATION_KEY]
    assert population["priced"]["dense"] == ["a", "b"]
    assert "c" in population["unpriced"]["dense"]


def test_the_expectation_is_the_plan_and_not_the_rows_that_exist():
    # The plan declares three priced rows and excludes a fourth; only two rows
    # were merged.  The missing declared row is still missing.
    coverage = _coverage([("row-0000", ["u:a"]), ("row-0001", ["u:b"]), ("row-0002", ["u:c"])],
                 excluded={"rows": ["row-0003"], "reason": REASON})
    with pytest.raises(campaign_table.MergeRefused, match=r"do not cover 1 anchor group\(s\) of the plan: u:c"):
        _merge(_three_group_rows(), coverage)


def test_rows_pricing_a_group_the_plan_does_not_declare_refuse():
    coverage = _coverage([("row-0000", ["u:a"])], excluded={"rows": ["row-0002"], "reason": REASON})
    with pytest.raises(campaign_table.MergeRefused, match="the plan does not declare: u:b"):
        _merge(_three_group_rows(), coverage)


def test_a_declaration_that_still_covers_the_scope_is_a_whole_scope_table():
    rows = {"row-0000": _shard("u:a", "a"), "row-0001": _shard("u:b", "b")}
    coverage = _coverage([("row-0000", ["u:a"]), ("row-0001", ["u:b"])],
                 excluded={"rows": ["row-0009"], "reason": REASON})
    merged = _merge(rows, coverage)
    assert merged["provenance"]["unit_selection"]["selected"] is False
    assert merged["provenance"]["coverage"]["unpriced_groups"] == []
    assert merged["provenance"]["coverage"]["priced_groups"] == 2


def test_a_declared_group_outside_the_scope_refuses():
    coverage = _coverage([("row-0000", ["u:a"]), ("row-0001", ["u:b", "u:z"])],
                 excluded={"rows": ["row-0002"], "reason": REASON})
    with pytest.raises(campaign_table.MergeRefused, match="outside the campaign scope: u:z"):
        _merge(_three_group_rows(), coverage)




def test_a_whole_scope_merge_carries_no_coverage_block():
    rows = {"row-0000": _shard("u:a", "a"), "row-0001": _shard("u:b", "b")}
    merged = _merge(rows, None)
    assert "coverage" not in merged["provenance"]
    assert merged["provenance"]["unit_selection"]["selected"] is False


# --- moved from test_tessera_merge_sampling.py ----------------------------------------------
# Fanout retains the draw and every row's refusal/identity evidence.

def test_merge_unions_row_sampling_and_empty_menu_evidence():
    rows = _payloads()
    for name, payload in zip(('a', 'b'), rows.values()):
        payload['provenance'].update(no_admitted_rung=[name], unit_selection_sample={
            'audit_units': [name], 'inclusion_probability': {name: .5}})
    merged = campaign_table.merge_payloads(rows, census={'counts': {}}, capture_sha256='merged')
    prov = merged['provenance']
    assert prov['no_admitted_rung'] == ['a', 'b']
    assert prov['unit_selection_sample'] == {
        'audit_units': ['a', 'b'], 'inclusion_probability': {'a': .5, 'b': .5}}


def test_merge_refuses_different_rate_bands():
    rows = _payloads()
    rows['row-0000']['provenance']['rate_band'] = [512, 896]
    rows['row-0001']['provenance']['rate_band'] = [896, 1792]
    with pytest.raises(campaign_table.MergeRefused, match='rate_band'):
        campaign_table.merge_payloads(rows, census={'counts': {}}, capture_sha256='merged')


def _rows(tmp_path, extras):
    from prismaquant.cost_stage_checkpoint import prepare_journal, write_unit
    result = {}
    for name, extra in zip(('a', 'b'), extras):
        directory = tmp_path / name
        parts, digest, _ = prepare_journal(directory / 'cost.anchors.json.parts',
            stage='Tessera campaign', resume=True,
            identity={'units': {name: {'weight': name}}, **extra}, qnames=[name],
            manifest_path=directory / 'cost.anchors.json')
        write_unit(parts, stage='Tessera campaign', qname=name,
                   identity_sha256=digest, state={'measured': {}})
        result[name] = directory
    return result


def test_checkpoint_unions_stack_sampling_identity(tmp_path):
    rows = _rows(tmp_path, [
        {'stack_sampling_identity': {'packed-a': {'seed': 3}}},
        {'stack_sampling_identity': {'packed-b': {'seed': 7}}}])
    merged = campaign_table.merge_checkpoint(rows, tmp_path / 'merged.json')
    assert merged['identity']['stack_sampling_identity'] == {
        'packed-a': {'seed': 3}, 'packed-b': {'seed': 7}}


def test_checkpoint_refuses_a_shared_field_missing_from_second_row(tmp_path):
    rows = _rows(tmp_path, [{'calibration': 'a'}, {}])
    with pytest.raises(campaign_table.MergeRefused, match='calibration'):
        campaign_table.merge_checkpoint(rows, tmp_path / 'merged.json')


@pytest.mark.parametrize('field,left,right', [
    ('serving_scope', {'target': 'target', 'by_unit': {'owner': {'lane': 'dense'}}},
     {'target': 'target', 'by_unit': {'owner': {'lane': 'routed'}}}),
    ('expert_projection', {'source': 'source', 'stacks': {'stack': {'slice': 1}}},
     {'source': 'source', 'stacks': {'stack': {'slice': 2}}}),
])
def test_checkpoint_refuses_conflicting_overlapping_scope_records(tmp_path, field, left, right):
    rows = _rows(tmp_path, [{field: left}, {field: right}])
    with pytest.raises(campaign_table.MergeRefused, match='(owner|stack)'):
        campaign_table.merge_checkpoint(rows, tmp_path / 'merged.json')
