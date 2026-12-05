"""The reviewed answer's cell roster IS the pinned document's, row for row.

``TESSERA_DEV_PIN_ANSWER`` is reviewed data, a transcription that
can be edited without the thing it transcribes moving.  Every other test in
this repository reads one side or the other: the drift check inside
``load_tessera_contract`` compares them only when the development pin is
REQUESTED, and the tests that assert the packaged file never look at the
reviewed data. So a row could be dropped from the answer, or invented in it, and the
suite would stay green while the pin admitted a roster nobody published.

This file closes that.  It reads the packaged contract at the serving pin's
digest and asserts the answer's ``(id, platform)`` set equals the document's,
which is the pair the v24 bump made load-bearing: the document now has two
platforms, and a row that could not show its platform would publish two rows a
reader cannot tell apart.

It also asserts the shape the answer is a projection OF, so that a contract
that quietly stopped publishing a field is caught here rather than by a
``KeyError`` inside the parser:

* every cell id follows Tessera's derived grammar,
  ``family_structure_platform_regime[_residency][_runtime_<scope-sha256>]``
  (its #111), spelled off the row's own fields rather than typed;
* every cell carries a ``platform`` that the table declares;
* every cell carries a ``runtime`` scope with its own ``vllm`` and ``torch``
  versions -- the answer's columns 14 and 15, which scope the claim the same
  way the image does;
* every cell's ``evidence`` is CLOSED: exactly ``artifact``, ``grade``, ``kl``
  and ``smoke``, no more and no fewer.  ``cell_evidence_admits`` decides on
  that block, so a fifth key is a fact a gate would not read and a missing one
  is a fact it would read as absent.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import tessera_render as tr
from prismaquant import tessera_runtime_contract as contract
from prismaquant.tessera_serving_runtime_pin import (
    TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256,
)

#: The smallest roster this pin is allowed to carry. A floor rather than an
#: equality so that a contract which ADDS a cell fails the identity assertion
#: below -- which names what moved -- instead of failing a count that does not.
#: Lowered 14 -> 6 with the 2026-09-19 re-pin: Tessera master's #538 and the
#: A4 retirement withdrew all eight non-E2M1_K2 dense cells, so the six rows
#: this pin carries are the whole published roster.
MINIMUM_CELLS = 6

EVIDENCE_KEYS = {"artifact", "grade", "kl", "smoke"}


@pytest.fixture(scope="module")
def packaged_bytes() -> bytes:
    raw = tr.tessera_serving_contract_path().read_bytes()
    assert (hashlib.sha256(raw).hexdigest()
            == TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256), (
        "the installed Tessera is not the pinned one; install the pinned "
        "commit rather than relaxing this check")
    return raw


@pytest.fixture
def lane_table(packaged_bytes) -> dict:
    return json.loads(packaged_bytes)["lane_eligibility"]


def test_the_answers_cells_are_the_documents_cells(lane_table):
    """The identity this file exists for, and the only assertion that names it."""
    document = {(str(row["id"]), str(row["platform"]))
                for row in lane_table["cells"]}
    answer = {(str(row[0]), str(row[1]))
              for row in contract.TESSERA_DEV_PIN_ANSWER["cells"]}
    assert answer == document, {
        "in the answer, not the document": sorted(answer - document),
        "in the document, not the answer": sorted(document - answer),
    }
    assert len(answer) >= MINIMUM_CELLS, sorted(answer)


def test_the_answer_names_the_platform_every_cell_was_measured_on(lane_table):
    """Why the platform column is load-bearing rather than decorative.

    Before contract v24 every cell was ``sm_121`` and the column could have
    been dropped without any row becoming ambiguous. It could not between
    v24 and v31, when the document published cells on two platforms. The
    v31 withdrawals (Tessera #538 and the A4 retirement, absorbed by the
    2026-09-19 pin) emptied ``gfx1201`` again, so today the roster is
    ``sm_121``-only -- and the column stays because a roster keyed on the
    id alone is a roster whose reader cannot say WHERE a row was measured,
    which is exactly the ambiguity that returns the day a second platform
    ships a cell. The assert is therefore the honest one for a
    single-platform roster: the answer's platform set is non-empty and is
    the document's own, no more and no less.
    """
    platforms = {str(row[1]) for row in contract.TESSERA_DEV_PIN_ANSWER["cells"]}
    assert platforms, sorted(platforms)
    declared = set(lane_table["platforms"])
    assert platforms <= declared, sorted(platforms - declared)
    documents = {str(row["platform"]) for row in lane_table["cells"]}
    assert platforms == documents, sorted(platforms ^ documents)


def test_every_cell_id_follows_the_derived_grammar(lane_table):
    """Tessera #111: ids are DERIVED, so they are re-derivable here.

    Spelled off each row's own ``family``/``structure``/``platform``/``regime``
    rather than matched against a pattern, because a pattern would also accept
    a row whose id names a different cell than its fields do -- which is the
    failure an id grammar exists to prevent.
    """
    from prismaquant.activation_operators import resolve_activation_contract

    for row in lane_table["cells"]:
        stem = "_".join((
            str(row["family"]).lower(),
            str(row["structure"]),
            str(row["platform"]).replace("_", ""),
            str(row["regime"]),
        ))
        residency_flags = [flag for flag in row["requires_serve_flags"]
                           if flag.startswith("TESSERA_SERVE_MODE=")]
        assert len(residency_flags) == 1, row["id"]
        residencies = sorted(residency_flags[0].split("=", 1)[1].split("|"))
        assert set(residencies) <= {"resident", "streamed"}, row["id"]
        base = stem if len(residencies) == 2 else f"{stem}_{residencies[0]}"
        if row["activation_contract"] != resolve_activation_contract(row["family"]):
            base += "_" + row["activation_contract"]
        if row["runtime"].get("graph_mode", "none") != "none":
            base += "_" + row["runtime"]["graph_mode"]
        encoded = json.dumps({
            "image": row["runtime"]["image"],
            "execution_modes": sorted(row["runtime"]["execution_modes"]),
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
        allowed = {base, base + "_runtime_" + hashlib.sha256(encoded).hexdigest()}
        assert str(row["id"]) in allowed, (row["id"], sorted(allowed))


def test_every_cell_publishes_its_runtime_scope(lane_table):
    for row in lane_table["cells"]:
        runtime = row["runtime"]
        assert isinstance(runtime.get("image"), str) and runtime["image"]
        assert isinstance(runtime.get("vllm"), str) and runtime["vllm"]
        assert isinstance(runtime.get("torch"), str) and runtime["torch"]
        assert runtime.get("execution_modes"), row["id"]


def test_every_cells_evidence_block_is_closed(lane_table):
    for row in lane_table["cells"]:
        evidence = row["evidence"]
        assert set(evidence) == EVIDENCE_KEYS, (row["id"], sorted(evidence))
        assert evidence["grade"] in lane.EVIDENCE_GRADES, evidence["grade"]
        assert set(evidence["smoke"]) == {
            "status", "receipt", "attribution", "control", "record"}, row["id"]


def test_the_projection_keeps_positional_columns_and_optional_launch_scopes(monkeypatch):
    """V12 inserts launch scopes before runtime fields when the cell has them."""
    rows = contract.TESSERA_DEV_PIN_ANSWER["cells"]
    assert {len(row) for row in rows} == {18, 19}
    monkeypatch.setenv(contract.TESSERA_DEV_PIN_ENV, contract.TESSERA_DEV_PIN_COMMIT)
    parsed = {cell.id: cell for cell in contract.load_tessera_contract().cells}
    for row in rows:
        offset = int("launch_scopes" in row[13])
        assert len(row) == 18 + offset
        cell = parsed[row[0]]
        fields = {"image", "execution_modes", "kernel_build"}
        if cell.runtime_exact_image_only:
            fields |= {"exact_image_only", "must_understand"}
        assert isinstance(row[13 + offset], dict) and set(row[13 + offset]) == fields
        assert len(row[16 + offset]) == 7, row[0]
        assert row[17 + offset] == {
            "run_tables": [list(table) for table in sorted(cell.run_tables)],
            "covered_rungs_q256": sorted(cell.covered_rungs_q256),
        }, row[0]
