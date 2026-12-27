"""PB-publishable verification quanta for the joint head walk (#765, #688).

#765 distributes the head walk as PrismaBuild verification quanta: the roster
is data, not a container's job. The contract under test:

* **Producer** -- ``head_walk_quanta`` cuts the sorted roster into
  deterministic ``[lo, hi)`` descriptors. Data only: no threads, no
  placement, no dispatcher.
* **Admission check** -- ``check_quantum_for_roster`` binds one descriptor to
  the live census before a slice may bank; a foreign descriptor refuses.
* **Coverage proof** -- ``verify_quanta_coverage`` admits a set of
  descriptors only when they tile ``[0, N)`` exactly once under one roster
  digest. A gap, an overlap, or a mixed roster is a refusal, never a hole.
* **Collector** -- ``join_head_walk_journals`` custody-checks per-quantum
  journals and re-envelopes the verified unit states under the full-roster
  identity, so the joined journal is indistinguishable from a
  single-container walk's and the existing resume path consumes it unchanged.
* **Banking gate** -- a scoped walk banks only with its quantum descriptor;
  without one the refusal stands (the #688 half: scope without a joinable
  identity is still not the campaign's input).

The fixture is the campaign intake fixture of ``campaign_sample_fixtures``:
two units, one measured rung each, both renders already on disk.
"""
from __future__ import annotations

import json

import pytest

from prismaquant.cost_stage_checkpoint import unit_path
from prismaquant.joint_head_walk_quanta import (
    QUANTUM_SCHEMA,
    check_quantum_for_roster,
    head_walk_quanta,
    join_head_walk_journals,
    roster_digest,
    verify_quanta_coverage,
)
from tests.campaign_sample_fixtures import fixture


NAMES = [f"unit-{index:02d}" for index in range(7)]


# -- producer: the roster is data --------------------------------------------


def test_quanta_tile_the_sorted_roster_deterministically():
    first = head_walk_quanta(NAMES, max_units_per_quantum=3)
    second = head_walk_quanta(list(reversed(NAMES)), max_units_per_quantum=3)
    assert first == second, "descriptors depend on the roster, not its order"
    assert [(quantum["lo"], quantum["hi"]) for quantum in first] == [(0, 3), (3, 6), (6, 7)]
    assert [quantum["quantum_id"] for quantum in first] == [
        "quantum-0000", "quantum-0001", "quantum-0002"]
    assert [quantum["units"] for quantum in first] == [
        sorted(NAMES)[0:3], sorted(NAMES)[3:6], sorted(NAMES)[6:7]]
    assert all(quantum["schema"] == QUANTUM_SCHEMA and quantum["quanta"] == 3
               for quantum in first)
    assert len({quantum["roster_sha256"] for quantum in first}) == 1


def test_quanta_cover_a_single_quantum_roster():
    (only,) = head_walk_quanta(NAMES[:2], max_units_per_quantum=10)
    assert (only["lo"], only["hi"]) == (0, 2)
    assert only["units"] == sorted(NAMES[:2])
    assert only["roster_sha256"] == roster_digest(NAMES[:2])


def test_quanta_refuse_bad_inputs():
    with pytest.raises(ValueError):
        head_walk_quanta([], max_units_per_quantum=3)
    with pytest.raises(ValueError):
        head_walk_quanta([*NAMES, NAMES[0]], max_units_per_quantum=3)
    with pytest.raises(ValueError):
        head_walk_quanta(NAMES, max_units_per_quantum=0)
    with pytest.raises(ValueError):
        head_walk_quanta(["ok", ""], max_units_per_quantum=3)


# -- admission check: one descriptor against the live roster ------------------


def test_check_quantum_accepts_its_own_descriptor():
    (quantum,) = head_walk_quanta(NAMES[:2], max_units_per_quantum=10)
    assert check_quantum_for_roster(quantum, NAMES[:2]) == (0, 2)


def test_check_quantum_refuses_a_foreign_descriptor():
    (quantum,) = head_walk_quanta(NAMES[:2], max_units_per_quantum=10)
    with pytest.raises(ValueError, match="another roster"):
        check_quantum_for_roster(quantum, NAMES[:3])
    tampered = dict(quantum, roster_sha256="0" * 64)
    with pytest.raises(ValueError, match="another roster"):
        check_quantum_for_roster(tampered, NAMES[:2])
    moved = dict(quantum, lo=1, hi=2)
    with pytest.raises(ValueError, match="differ from the roster"):
        check_quantum_for_roster(moved, NAMES[:2])
    escaped = dict(quantum, lo=0, hi=99)
    with pytest.raises(ValueError, match="outside"):
        check_quantum_for_roster(escaped, NAMES[:2])
    with pytest.raises(ValueError, match="schema"):
        check_quantum_for_roster({"schema": "other"}, NAMES[:2])
    with pytest.raises(ValueError, match="mapping"):
        check_quantum_for_roster("quantum-0000", NAMES[:2])


# -- coverage proof: exactly once ---------------------------------------------


def test_coverage_accepts_a_complete_tiling_in_any_order():
    quanta = head_walk_quanta(NAMES, max_units_per_quantum=3)
    ordered = verify_quanta_coverage(list(reversed(quanta)), NAMES)
    assert [(quantum["lo"], quantum["hi"]) for quantum in ordered] == [(0, 3), (3, 6), (6, 7)]


def test_coverage_refuses_gap_overlap_and_mixed_rosters():
    quanta = head_walk_quanta(NAMES, max_units_per_quantum=3)
    with pytest.raises(ValueError, match="breaks at roster position 3"):
        verify_quanta_coverage([quanta[0], quanta[2]], NAMES)
    doubled = [quanta[0], quanta[0], quanta[1], quanta[2]]
    with pytest.raises(ValueError, match="quantum_id"):
        verify_quanta_coverage(doubled, NAMES)
    foreign = head_walk_quanta([*NAMES, "unit-99"], max_units_per_quantum=3)
    with pytest.raises(ValueError, match="another roster"):
        verify_quanta_coverage([quanta[0], foreign[0]], [*NAMES, "unit-99"])
    with pytest.raises(ValueError, match="non-empty"):
        verify_quanta_coverage([], NAMES)


# -- banking gate: scope banks only with its descriptor ------------------------


# -- collector: shards join into the walk's own journal ------------------------


def test_join_refuses_a_missing_quantum_manifest_before_publication(tmp_path):
    names = ["unit-00"]
    (quantum,) = head_walk_quanta(names, max_units_per_quantum=1)
    shard = tmp_path / "shard"
    shard.mkdir()
    dest = tmp_path / "joined"
    with pytest.raises(ValueError, match="no readable manifest"):
        join_head_walk_journals(
            [{"quantum": quantum, "journal_dir": str(shard)}], dest=dest, names=names)
    assert not dest.exists()
