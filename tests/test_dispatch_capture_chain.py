"""The capture chain dispatcher (PQ #1885).

The rows a sealed chain submits are real ``tessera_campaign`` rows, which
need a model and a GPU; here a fake submitter prints the detach line,
the test writes each row's PrismaBuild ending, and the chain fixture of
``test_capture_layer_chain`` does what the row would have done. So every
output the dispatcher checks before submitting a successor is one the
chain module itself wrote.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import dispatch_capture_chain as dispatch  # noqa: E402
from dispatch_capture_chain import ChainDispatchRefused  # noqa: E402

from prismaquant import capture_layer_chain as chain  # noqa: E402
from test_capture_layer_chain import _boundary_policy, _Chain  # noqa: E402

TIMEOUT = 3600
BOOKEND = 900
REFUSED = (ChainDispatchRefused, chain.CaptureChainRefused, ValueError)


from native_dispatch_fixture import FakeNative


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, root=tmp_path / "calibration-cache", prepare=False)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"model": str(fixture.source), "campaign_argv": ["--streaming"],
                                "cwd": str(tmp_path), "python": "python3", "env": {}}))
    # The quantum's demand is the monolithic capture row's, from the existing
    # planner; what this test checks is that every row carries one.
    monkeypatch.setattr(dispatch, "row_memory_gb", lambda spec, members, census: 7)
    document = dispatch.seal(spec, tmp_path, ranges="0:1,1:2",
                             boundary_storage=_boundary_policy(fixture.boundaries),
                             timeout_s=TIMEOUT, bookend_timeout_s=BOOKEND)
    return fixture, spec, document, dispatch.round_directory(tmp_path), FakeNative(monkeypatch)


def test_the_sealed_rows_run_in_chain_order_without_scheduler_metadata(sealed):
    fixture, _spec, document, round_dir, _fleet = sealed
    assert [entry["name"] for entry in document["rows"]] == [
        "prep", "capture-000-001", "capture-001-002", "join"]
    assert document["capture_root"] == str(fixture.root)
    for entry in document["rows"]:
        row = entry["row"]
        argv = row["argv"]
        assert "priority" not in row
        assert "container_images" not in row
        assert "progress_phases" not in row
        assert argv[argv.index("--capture-chain") + 1] == entry["kind"]
        assert argv[argv.index("--capture-calibration-out") + 1] == str(fixture.root)
        if entry["kind"] == "quantum":
            assert row["timeout_s"] == TIMEOUT and row["demand"]["gpu"] == 1
            assert argv[argv.index("--capture-layer-range") + 1] == "{}:{}".format(*entry["layers"])
        else:
            assert row["timeout_s"] == BOOKEND and row["demand"]["gpu"] == 0
    prep_argv = document["rows"][0]["row"]["argv"]
    assert prep_argv[prep_argv.index("--capture-chain-ranges") + 1] == "0:1,1:2"
    assert json.loads((round_dir / "round.json").read_text()) == document


def test_a_gate_critical_chain_accepts_the_native_default_priority(tmp_path, monkeypatch):
    """The native default emits no unqualified priority requirement."""
    fixture = _Chain(tmp_path, root=tmp_path / "calibration-cache", prepare=False)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"model": str(fixture.source), "campaign_argv": ["--streaming"],
                                "cwd": str(tmp_path), "python": "python3", "env": {}}))
    monkeypatch.setattr(dispatch, "row_memory_gb", lambda spec, members, census: 7)
    assert dispatch.main(["seal", "--spec", str(spec), "--workspace", str(tmp_path),
                          "--ranges", "0:1,1:2", "--boundary-storage",
                          json.dumps(_boundary_policy(fixture.boundaries)),
                          "--timeout-s", str(TIMEOUT), "--bookend-timeout-s", str(BOOKEND),
                          "--priority", "0"]) == 0
    document = dispatch.load_round(dispatch.round_directory(tmp_path))
    assert all("priority" not in entry["row"] for entry in document["rows"])


def test_native_chain_builder_omits_retired_progress_even_when_requested(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, root=tmp_path / "calibration-cache", prepare=False)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"model": str(fixture.source), "campaign_argv": ["--streaming"],
                                "cwd": str(tmp_path), "python": "python3", "env": {}}))
    monkeypatch.setattr(dispatch, "row_memory_gb", lambda spec, members, census: 7)
    document = dispatch.seal(spec, tmp_path, ranges="0:1,1:2",
                             boundary_storage=_boundary_policy(fixture.boundaries),
                             timeout_s=TIMEOUT, bookend_timeout_s=BOOKEND,
                             progress_phases=((dispatch.QUANTUM_PROGRESS_PHASE, 600),))
    phases = {entry["name"]: entry["row"].get("progress_phases") for entry in document["rows"]}
    assert phases == {"prep": None, "capture-000-001": None,
                      "capture-001-002": None, "join": None}


@pytest.mark.parametrize("change, message", [
    (dict(priority=-10), "queue priority mapping is unqualified"),
    (dict(ranges="0:1,2:3"), "uncovered"),
    (dict(ranges="0:2,1:3"), "overlaps"),
    (dict(timeout_s=None), "--timeout-s"),
    (dict(bookend_timeout_s=0), "--bookend-timeout-s"),
    (dict(argv=[]), "--streaming"),
])
def test_seal_refuses(tmp_path, monkeypatch, change, message):
    fixture = _Chain(tmp_path, root=tmp_path / "calibration-cache", prepare=False)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"model": str(fixture.source),
                                "campaign_argv": change.pop("argv", ["--streaming"]),
                                "cwd": str(tmp_path), "python": "python3", "env": {}}))
    monkeypatch.setattr(dispatch, "row_memory_gb", lambda spec, members, census: 7)
    options = dict(ranges="0:1,1:2", boundary_storage=_boundary_policy(fixture.boundaries),
                   timeout_s=TIMEOUT, bookend_timeout_s=BOOKEND)
    options.update(change)
    with pytest.raises(REFUSED, match=message):
        dispatch.seal(spec, tmp_path, **options)
    assert not (dispatch.round_directory(tmp_path) / "round.json").exists()



def test_a_chain_is_sealed_once(sealed):
    fixture, spec, _document, _round_dir, _fleet = sealed
    with pytest.raises(ChainDispatchRefused, match="sealed once"):
        dispatch.seal(spec, spec.parent, ranges="0:1,1:2",
                      boundary_storage=_boundary_policy(fixture.boundaries),
                      timeout_s=TIMEOUT, bookend_timeout_s=BOOKEND)


def test_capture_requires_completion_and_scientific_outputs(sealed):
    fixture, _, doc, root, fleet = sealed
    for index, entry in enumerate(doc["rows"]):
        dispatch.require_ready(root, doc, index)
        fleet.seed(root, entry)
        if index == 3:
            break
        with pytest.raises(ChainDispatchRefused, match="running"):
            dispatch.require_ready(root, doc, index + 1)
        fleet.end(root, entry["name"])
        with pytest.raises(ChainDispatchRefused, match="no readable capture chain prep|capture layers"):
            dispatch.require_ready(root, doc, index + 1)
        if index:
            fixture.quantum((index - 1, index))
        else:
            fixture.prepare()
    with pytest.raises(ChainDispatchRefused, match="no readable receipt"):
        dispatch.require_outputs(doc, entry)
    chain.join(fixture.root, census_path=fixture.census)
    dispatch.require_outputs(doc, entry)


def test_capture_round_refuses_wrong_schema_without_changing_files(tmp_path):
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps({"schema": "unsealed", "census": {}}))
    original = round_file.read_bytes()
    with pytest.raises(dispatch.ChainDispatchRefused) as refused:
        dispatch.load_capture_round(tmp_path)
    assert str(refused.value) == f"{tmp_path} holds no sealed capture chain"
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {"round.json": original}


def test_a_round_refuses_a_changed_census(sealed):
    fixture, _spec, _document, round_dir, fleet = sealed
    fixture.census.write_text(fixture.census.read_text() + " ")
    with pytest.raises(ChainDispatchRefused, match="census changed"):
        dispatch.load_round(round_dir)
