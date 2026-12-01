"""Allocator metadata reuse must preserve mutation and digest rejection."""
from prismaquant import joint_aura_rows
import copy
from unittest.mock import patch

import pytest

from prismaquant import joint_aura as joint
from test_joint_aura_assignment_diagnostics import _row, UNIT_A, UNIT_B


def _prepare(row):
    joint_aura_rows.prepare_joint_aura_identities({"costs": {UNIT_A: {"FP8_E4M3": row}}})
    return row


def _source_validations():
    from prismaquant import streamed_model_identity as source
    return patch.object(source, "validate_streamed_model_identity", wraps=source.validate_streamed_model_identity)


@pytest.mark.parametrize("shared", [True, False])
def test_assignment_checks_equal_probes_once_and_keeps_caller_dicts(shared):
    a, b = _row(UNIT_A, [1, 2, 3]), _row(UNIT_B, [3, 2, 1])
    if shared:
        b["probe_identity"] = a["probe_identity"]
    probe = b["probe_identity"]
    rows = {UNIT_A: a, UNIT_B: b}
    with _source_validations() as validate:
        assert joint.assignment_probe_summary(rows)["per_probe"] == [5, 4, 5]
        validate.assert_called_once_with(probe["source_model"], where="joint AURA row")
    assert b["probe_identity"] is probe and type(probe) is dict
    validating = joint_aura_rows.validated_assignment_rows(rows)
    assert next(validating) == (UNIT_A, a)
    probe["source_model"]["shards"] = tuple(probe["source_model"]["shards"])
    with pytest.raises(ValueError, match="source shard|probe identity"):
        list(validating)
    with pytest.raises(ValueError, match="source shard"):
        joint.assignment_probe_summary(rows)


def test_shared_identity_validated_once_and_detached():
    row = _row(UNIT_A, [1, 2, 3])
    original = row["probe_identity"]
    other = dict(row)
    with _source_validations() as validate:
        joint_aura_rows.prepare_joint_aura_identities({"costs": {UNIT_A: {"a": row, "b": other}}})
        for entry in (row, other, row):
            assert joint_aura_rows.validate_joint_aura_entry(entry)
        validate.assert_called_once_with(original["source_model"], where="joint AURA row")
    assert row["probe_identity"] is other["probe_identity"]
    original["source_model"]["shards"][0]["sha256"] = "f" * 64
    assert joint_aura_rows.validate_joint_aura_entry(row)
    detached = row["probe_identity"]["source_model"]
    detached["shards"][0]["sha256"] = "e" * 64
    assert joint_aura_rows.validate_joint_aura_entry(row)
    with pytest.raises(TypeError):
        row["probe_identity"]["temperature"] = 2


@pytest.mark.parametrize("field", ["predicted_dloss", "probe_identity_sha256", "joint_operator_identity_sha256"])
def test_row_mutation_still_rejected(field):
    row = _prepare(_row(UNIT_A, [1, 2, 3]))
    row[field] = 999 if field == "predicted_dloss" else "e" * 64
    with pytest.raises(ValueError):
        joint_aura_rows.validate_joint_aura_entry(row)


def test_replaced_probe_is_validated():
    row = _row(UNIT_A, [1, 2, 3])
    replacement = copy.deepcopy(row["probe_identity"])
    _prepare(row)
    replacement["source_model"]["config"]["fixture"] = "changed"
    row["probe_identity"] = replacement
    row["probe_identity_sha256"] = joint_aura_rows.joint_identity_sha256(replacement)
    row["joint_operator_identity"]["probe_identity_sha256"] = row["probe_identity_sha256"]
    row["joint_operator_identity_sha256"] = joint_aura_rows.joint_identity_sha256(row["joint_operator_identity"])
    with pytest.raises(ValueError, match="content_sha256"):
        joint_aura_rows.validate_joint_aura_entry(row)


def test_corrupt_source_cannot_be_prepared():
    row = _row(UNIT_A, [1, 2, 3])
    row["probe_identity"]["source_model"]["shards"][0]["sha256"] = "f" * 64
    with pytest.raises((RuntimeError, ValueError), match="content_sha256"):
        _prepare(row)


def test_serialization_does_not_preserve_validation_trust():
    import pickle
    row = _prepare(_row(UNIT_A, [1, 2, 3]))
    restored = pickle.loads(pickle.dumps(row))
    assert type(restored["probe_identity"]) is dict
    assert joint_aura_rows.validate_joint_aura_entry(restored)
    restored["probe_identity"]["n_probes"] = True
    with pytest.raises(ValueError, match="at least two probes"):
        joint_aura_rows.validate_joint_aura_entry(restored)


def test_distinct_probe_objects_do_not_share_digest_trust():
    good = _row(UNIT_A, [1, 2, 3])
    bad = copy.deepcopy(good)
    bad["probe_identity"]["temperature"] = 2.0
    joint_aura_rows.prepare_joint_aura_identities({"costs": {UNIT_A: {"a": good, "b": bad}}})
    assert joint_aura_rows.validate_joint_aura_entry(good)
    with pytest.raises(ValueError, match="probe identity mismatch"):
        joint_aura_rows.validate_joint_aura_entry(bad)


def test_preparation_keeps_original_source_type_rejection():
    row = _row(UNIT_A, [1, 2, 3])
    source = row["probe_identity"]["source_model"]
    source["shards"] = tuple(source["shards"])
    # JSON hashes are unchanged by list -> tuple; source admission is stricter.
    with pytest.raises(ValueError, match="source shard"):
        joint_aura_rows.validate_joint_aura_entry(row)
    with pytest.raises((RuntimeError, ValueError), match="source shard"):
        _prepare(row)


@pytest.mark.parametrize("shape", [[1, 2], [2, 1]])
def test_joint_quality_refuses_a_divisible_axis_rank_render(shape):
    """A quality identity is taken on ONE geometry, and only on one.

    A render that is the source restricted by a whole factor on exactly one
    axis is a tensor-parallel CUT, not the module's render. Admitting it here
    would let a wrong render geometry pass the joint quality gate for every
    entry in the table, so the shapes must simply be equal.
    """
    row = _row(UNIT_A, [1, 2, 3])
    operator = row["joint_operator_identity"]
    operator["source_weight"]["shape"] = [2, 2]
    operator["rendered_weight"]["shape"] = shape
    row["joint_operator_identity_sha256"] = joint_aura_rows.joint_identity_sha256(operator)
    with pytest.raises(ValueError, match="render/source geometry differs"):
        joint_aura_rows.validate_joint_aura_entry(row)


def test_joint_row_refuses_signed_samples_that_disagree_with_their_squares():
    row = _row(UNIT_A, [1, 2, 3])
    row["signed_per_probe"][0] = row["signed_components_per_probe"][0]["weight"] = row["signed_components_per_probe"][0]["total"] = 2
    before = copy.deepcopy(row)
    with pytest.raises(ValueError) as error:
        joint_aura_rows.validate_joint_aura_entry(row)
    assert str(error.value) == "joint AURA signed/squared sample mismatch"
    assert row == before
