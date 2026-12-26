"""MTP selections preserve measured byte counts and the source of each rate."""
import hashlib
import pickle
from pathlib import Path

import pytest

from prismaquant.expert_projection import carried_units
from prismaquant.glm_mtp_selection import load_mtp_cost, merge_mtp_costs, select_mtp_rungs
from canonical_quality_fixtures import CONSTANTS, _probe, _row
from expert_projection_fixtures import _carried

STACK = "model.layers.45.feed_forward.experts"
DENSE = "model.layers.45.feed_forward.shared_experts.w1"
FMT = "PQ_FP8_R1024"
FMT_LOW = "PQ_FP8_R896"


def _write(path, payload):
    raw = pickle.dumps(payload)
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def bound_parts(tmp_path):
    return _bound_parts_for_rates(tmp_path, (1024, 896))


def _bound_parts_for_rates(tmp_path, rates, *, probe=None):
    _, units, _ = carried_units(_carried((0,), stacks=(STACK,), n=64, k=128))
    probe = probe or _probe()
    parts = []
    for index, rate in enumerate(rates):
        fmt = f"PQ_FP8_R{rate}"
        costs = {name: {fmt: _row(name, fmt, [0.01 + index * 0.01] * 4, probe)}
                 for name in (*units, DENSE)}
        payload = {
            "schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45, "costs": costs,
            "wire_bytes": {name: {fmt: 96 - 12 * index} for name in costs},
            "params": dict.fromkeys(costs, 8192), "source_dtype": dict.fromkeys(costs, "bfloat16"),
            "groups": {STACK: sorted(units), "shared": [DENSE]},
            "provenance": {"probe_identity_sha256": costs[DENSE][fmt]["probe_identity_sha256"]},
        }
        parts.append((payload, _write(tmp_path / f"m4-{index}.pkl", payload)))
    return parts, units


def _merge(parts):
    sources = [source for _, source in parts]
    payloads = [load_mtp_cost(s["path"], expected_sha256=s["sha256"]).payload for s in sources]
    return merge_mtp_costs(payloads, sources=sources)


def test_bound_parts_keep_their_prices_and_selected_byte_counts(bound_parts):
    parts, units = bound_parts
    merged = _merge(parts)
    for index, fmt in enumerate((FMT, FMT_LOW)):
        price, binding = parts[index]
        recorded = merged["provenance"]["parts"][index]
        assert recorded["source"] == binding
        assert recorded["wire_rungs"] == recorded["rungs"] == [fmt]
        for name in (*units, DENSE):
            assert merged["costs"][name][fmt] == price["costs"][name][fmt]
            assert merged["wire_bytes"][name] == {FMT: 96, FMT_LOW: 84}
    selected = select_mtp_rungs(merged, byte_budget=17000, constants=CONSTANTS)
    assert selected["assignment"] == {**dict.fromkeys(units, FMT), DENSE: "BF16"}
    assert selected["resident_bytes"] == 16384 + 3 * 96
    assert selected["probe_identity_sha256"] == parts[0][0]["provenance"]["probe_identity_sha256"]
    assert "mtp_expert_wires" not in selected


def test_completed_selection_keeps_the_authenticated_cost_snapshot(bound_parts, tmp_path):
    parts, units = bound_parts
    merged = _merge(parts)
    path = tmp_path / "merged.pkl"
    binding = _write(path, merged)
    cost = load_mtp_cost(path, expected_sha256=binding["sha256"])
    _write(path, dict(merged, wire_bytes={}))
    selected = select_mtp_rungs(cost.payload, byte_budget=16384 + 3 * 84,
                                fixed_formats={"shared": "BF16"}, constants=CONSTANTS)
    assert selected["assignment"] == {**dict.fromkeys(units, FMT_LOW), DENSE: "BF16"}
    assert selected["resident_bytes"] == 16384 + 3 * 84
    assert cost.sha256 == binding["sha256"]
    with pytest.raises(ValueError, match="MTP cost differs from expected bytes"):
        load_mtp_cost(path, expected_sha256=cost.sha256)


@pytest.mark.parametrize("unit", [DENSE, f"{STACK}.0.w1"])
def test_selection_refuses_a_measured_rung_without_bytes(bound_parts, unit):
    parts, _ = bound_parts
    merged = _merge(parts)
    del merged["wire_bytes"][unit][FMT]
    with pytest.raises(ValueError, match="wire bytes and costs name different rungs"):
        select_mtp_rungs(merged, byte_budget=17000, constants=CONSTANTS)


@pytest.mark.parametrize("problem", ["missing", "changed", "missing_unit", "duplicate_rung", "zero_bytes"])
def test_merge_refuses_unbound_or_inconsistent_prices(bound_parts, problem):
    parts, units = bound_parts
    payload, binding = parts[0]
    path = Path(binding["path"])
    name = min(units)
    if problem == "missing":
        path.unlink()
        with pytest.raises(FileNotFoundError):
            _merge(parts)
        return
    if problem == "changed":
        path.write_bytes(path.read_bytes() + b"changed")
        with pytest.raises(ValueError, match="MTP cost differs from expected bytes"):
            _merge(parts)
        return
    if problem == "missing_unit":
        del payload["wire_bytes"][name]
        message = "serializes a different unit set"
    elif problem == "duplicate_rung":
        payload["wire_bytes"][name][FMT_LOW] = 84
        message = "serialized by more than one part"
    else:
        payload["wire_bytes"][name][FMT] = 0
        message = "wire_bytes"
    binding.update(_write(path, payload))
    with pytest.raises(ValueError, match=message):
        _merge(parts)


def test_unpriced_wire_refuses_selection(bound_parts):
    parts, units = bound_parts
    merged = _merge(parts)
    name = next(iter(units))
    del merged["costs"][name][FMT_LOW]
    with pytest.raises(ValueError, match="wire bytes and costs name different rungs"):
        select_mtp_rungs(merged, byte_budget=10**6, constants=CONSTANTS)
