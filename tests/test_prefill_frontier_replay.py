"""Research replay exercises the real allocator writer; no GPU evidence."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil

import pytest
from test_prefill_frontier_shape_only_scope import (
    _stand_in_for_the_gates,
    _sweep,
    _v2_sweep_fixture,
)

from prismaquant import prefill_frontier, shipcard
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, load_assignment
from prismaquant.measured_runtime_prices import identity_sha256


def _case(tmp_path, monkeypatch):
    argv = _v2_sweep_fixture(tmp_path, monkeypatch)
    code, doc = _sweep(tmp_path, argv)
    assert code == 0
    point = next(p for p in doc["points"] if p["feasible"])
    output = tmp_path / "replayed.json"
    return doc, point, output


def _replay(tmp_path, point, output):
    assert prefill_frontier.main([
        "replay", "--frontier", str(tmp_path / "frontier.json"),
        "--assignment-sha256", point["assignment_sha256"],
        "--layer-config", str(output),
    ]) == 0
    return json.loads(output.read_text())


@pytest.fixture(scope="module")
def _replay_storage(tmp_path_factory):
    return tmp_path_factory.mktemp("prefill-frontier-replay")


def _build_snapshot(storage, name, monkeypatch):
    """Build and cache a frontier sweep or replay tree at ``storage / 'run'``.

    ``frontier.json`` records absolute input and assignment paths, so snapshots
    are built at ``storage / 'run'``, moved aside into ``storage / name``, and
    copied back to ``storage / 'run'`` for each test.
    """
    snapshot = storage / name
    if snapshot.exists():
        return snapshot
    root = storage / "run"
    assert not root.exists(), f"stale {root} before building snapshot {name}"
    if name == "case":
        root.mkdir()
        try:
            with monkeypatch.context() as mp:
                mp.setenv("PRISMAQUANT_DEV_MODE", "0")
                _case(root, mp)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
    else:
        assert name == "replayed", name
        parent = _build_snapshot(storage, "case", monkeypatch)
        shutil.copytree(parent, root, symlinks=True)
        try:
            with monkeypatch.context() as mp:
                mp.setenv("PRISMAQUANT_DEV_MODE", "0")
                _stand_in_for_the_gates(mp)
                doc = json.loads((root / "frontier.json").read_text())
                point = next(p for p in doc["points"] if p["feasible"])
                _replay(root, point, root / "replayed.json")
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
    root.rename(snapshot)
    return snapshot


@contextmanager
def _checkout_snapshot(storage, name, monkeypatch, tmp_path):
    snapshot = _build_snapshot(storage, name, monkeypatch)
    root = storage / "run"
    assert not root.exists(), f"stale {root} before checkout of {name}"
    shutil.copytree(snapshot, root, symlinks=True)
    _stand_in_for_the_gates(monkeypatch)
    try:
        yield root
    finally:
        if root.exists():
            root.rename(tmp_path / "run")


@pytest.fixture
def case_state(_replay_storage, monkeypatch, tmp_path):
    with _checkout_snapshot(_replay_storage, "case", monkeypatch, tmp_path) as root:
        doc = json.loads((root / "frontier.json").read_text())
        point = next(p for p in doc["points"] if p["feasible"])
        yield root, doc, point, root / "replayed.json"


@pytest.fixture
def replayed_state(_replay_storage, monkeypatch, tmp_path):
    with _checkout_snapshot(_replay_storage, "replayed", monkeypatch, tmp_path) as root:
        output = root / "replayed.json"
        yield root, json.loads(output.read_text()), output


def test_exact_assignment_and_full_metadata_through_the_only_writer(case_state):
    root, doc, point, output = case_state
    result = _replay(root, point, output)
    expected = load_assignment(point["assignment_path"])
    actual = load_assignment(output)
    # Canonical assignment bytes, not JSON whitespace or AutoRound entry spelling.
    assert json.dumps(actual, sort_keys=True).encode() == json.dumps(expected, sort_keys=True).encode()
    assert identity_sha256(actual) == point["assignment_sha256"]
    meta = result[LAYER_CONFIG_META_KEY]
    assert meta["schema"] == "prismaquant.layer_config_meta.v1"
    assert meta["research_only"] is True and meta["certifies_placement"] is False
    assert meta["fixed_resource_scope"] == doc["fixed_resource_scope"]
    assert meta["serve_constraints"]["predicted"]["device_memory_bytes"] is None
    assert meta["prefill_frontier_replay"]["probe_bound_by_sweep"] is True
    assert meta["target_profile"] == "research"
    assert "assignment_payload_bits_total" in meta
    assert not (root / "layer.json").exists()
    assert not (root / "pareto.csv").exists()
    for lane, extra in (("pqx", ()), ("compressed-tensors", ("route.sweep",))):
        card = shipcard.build_shipcard(root, build={"layer_config": str(output)}, lane=lane)
        assert card["build"]["research_only"] is True
        assert card["build"]["certifies_placement"] is False
        assert card["slots"] == dict.fromkeys((*shipcard.REQUIRED_SLOTS, *extra))
        assert shipcard.unfilled_slots(card, model_dir=root) == list(card["slots"])
        assert shipcard._verify_build_block(card) == []


def test_replay_metadata_matches_normal_writer_for_an_admitted_fixed_charge(tmp_path, monkeypatch):
    from test_allocator_measured_runtime_cli import admit_synthetic_table
    from test_prefill_frontier import _curve_fixture, _run

    from prismaquant import allocator

    admit_synthetic_table(monkeypatch)
    _, argv = _curve_fixture(tmp_path)
    _, doc = _run(tmp_path, ["--slo-grid", "auto"], argv)
    point = doc["points"][2]  # A mixed-format point rather than either endpoint.
    replayed = _replay(tmp_path, point, tmp_path / "replayed.json")
    ordinary = tmp_path / "ordinary.json"
    allocator.main([*argv, "--slo-prefill-p95-ttft-ms", str(point["slo_ms"]),
                    "--layer-config", str(ordinary)])
    expected = json.loads(ordinary.read_text())
    for key in ("research_only", "certifies_placement", "prefill_frontier_replay", "fixed_resource_scope"):
        replayed[LAYER_CONFIG_META_KEY].pop(key)
    # The sweep replay attaches its PACT selection record (PQ #1659); the
    # ordinary single-solve writer has no selection to attach.
    replayed[LAYER_CONFIG_META_KEY].pop("pact_selection", None)
    assert replayed == expected


@pytest.mark.parametrize("key,bad", [("research_only", None), ("research_only", False),
                                     ("certifies_placement", None), ("certifies_placement", True)])
def test_missing_or_false_research_stamps_refused_at_shipcard(replayed_state, key, bad):
    root, result, output = replayed_state
    card = shipcard.build_shipcard(root, build={"layer_config": str(output)}, lane="pqx")
    if bad is None:
        del result[LAYER_CONFIG_META_KEY][key]
        del card["build"][key]
    else:
        result[LAYER_CONFIG_META_KEY][key] = bad
        card["build"][key] = bad
    output.write_text(json.dumps(result))
    with pytest.raises(ValueError, match=key):
        shipcard.build_shipcard(root, build={"layer_config": str(output)}, lane="pqx")
    assert any(key in p for p in shipcard._verify_build_block(card))


@pytest.mark.parametrize("mutation,match", [
    ("probe", "probe_sha256 mismatch"), ("cost", "cost_sha256 mismatch"),
    ("digest", "no feasible sweep point"), ("assignment", "does not hash"),
    ("scope", "fixed_resource_scope differs"), ("context", "runtime_context differs"),
    ("resolve", "re-solved assignment differs"), ("exists", "refuses to overwrite"),
])
def test_replay_refuses_drift_before_emission(case_state, mutation, match):
    root, doc, point, output = case_state
    if mutation in ("probe", "cost"):
        with Path(doc["provenance"][f"{mutation}_path"]).open("ab") as stream:
            stream.write(b"changed")
    elif mutation == "digest":
        point = {**point, "assignment_sha256": "f" * 64}
    elif mutation == "assignment":
        path = Path(point["assignment_path"])
        payload = json.loads(path.read_text())
        name = next(k for k in payload if k != LAYER_CONFIG_META_KEY)
        payload[name] = "BF16"
        path.write_text(json.dumps(payload))
    elif mutation == "scope":
        doc["fixed_resource_scope"]["scope"] = "changed"
    elif mutation == "context":
        doc["provenance"]["runtime_context"]["prompt_tokens"] += 1
    elif mutation == "resolve":
        # Valid, self-consistent assignment file but NOT the solution at this SLO.
        path = Path(point["assignment_path"])
        payload = json.loads(path.read_text())
        expected = {k: v for k, v in payload.items() if k != LAYER_CONFIG_META_KEY}
        expected[next(iter(expected))] = "BF16"
        digest = identity_sha256(expected)
        payload = {**expected, LAYER_CONFIG_META_KEY: {**payload[LAYER_CONFIG_META_KEY],
                                                     "assignment_sha256": digest}}
        path.write_text(json.dumps(payload))
        old = point["assignment_sha256"]
        for p in doc["points"]:
            if p["assignment_sha256"] == old:
                p["assignment_sha256"] = digest
    elif mutation == "exists":
        output.write_text("do not replace")
    (root / "frontier.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit):
        _replay(root, point, output)
    # Direct API gives the concrete diagnostic rather than argparse's exit(2).
    with pytest.raises((ValueError, OSError), match=match):
        prefill_frontier.replay(root / "frontier.json", point["assignment_sha256"], output)
    assert not output.exists() or output.read_text() == "do not replace"


def test_replay_allows_a_new_pb_checkout_cwd_for_bound_absolute_inputs(case_state, tmp_path, monkeypatch):
    root, _, point, output = case_state
    other = tmp_path / "next-pb-checkout"
    other.mkdir()
    monkeypatch.chdir(other)
    assert _replay(root, point, output)[LAYER_CONFIG_META_KEY]["research_only"] is True
    assert identity_sha256(load_assignment(output)) == point["assignment_sha256"]


def test_legacy_sweep_replay_records_probe_was_not_bound(case_state):
    root, doc, point, output = case_state
    del doc["provenance"]["probe_sha256"]
    del doc["provenance"]["allocator_cwd"]
    (root / "frontier.json").write_text(json.dumps(doc))
    assert _replay(root, point, output)[LAYER_CONFIG_META_KEY]["prefill_frontier_replay"]["probe_bound_by_sweep"] is False
