"""Legacy rows retain diagnostic identity and require remeasurement for selection."""
from __future__ import annotations

import json

import pytest

from prismaquant import select_validated_frontier as selector
from prismaquant.footprint import assignment_serialization_sha256

QNAME = "model.layers.0.self_attn.q_proj"
MEASURED_ASSIGNMENT = {QNAME: "NVFP4"}
MEASURED_SHA256 = assignment_serialization_sha256(MEASURED_ASSIGNMENT)


def _legacy_selection(tmp_path, replacement, identity, *, artifact_bytes=None):
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"assignment": {QNAME: replacement}}))
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({
        "calibration": {"kl_scope": "last_token", "calib_hash": "a" * 32},
        "results": [{
            "label": "legacy",
            "path": str(candidate),
            "bpp": 4.0, "bpp_scope": "body_assignment_tensor_payload",
            "last_token_kl": 0.01, "kl_scope": "last_token",
            **identity,
            **({"whole_artifact_upper_bound_bytes": artifact_bytes}
               if artifact_bytes is not None else {}),
        }],
    }))
    output_assignment = tmp_path / "selected_assignment.json"
    argv = [
        "--validation-json", str(validation),
        "--mode", "best-kl",
        "--output-layer-config", str(tmp_path / "layer_config.json"),
        "--output-assignment", str(output_assignment),
        "--output-summary", str(tmp_path / "summary.json"),
    ]
    return output_assignment, argv


@pytest.mark.parametrize("replacement", ["NVFP4", "BF16"])
def test_legacy_frontier_binds_output_to_measured_assignment(tmp_path, replacement):
    output_assignment, argv = _legacy_selection(
        tmp_path, replacement, {"assignment_sha256": MEASURED_SHA256})

    if replacement != "NVFP4":
        with pytest.raises(ValueError, match="assignment"):
            selector.main(argv)
        assert not output_assignment.exists()
    else:
        with pytest.raises(ValueError, match="lacks a source and render binding"):
            selector.main(argv)
        assert not output_assignment.exists()


@pytest.mark.parametrize("replacement", ["NVFP4", "BF16"])
def test_legacy_frontier_accepts_only_matching_pair_list_identity(tmp_path, replacement):
    output_assignment, argv = _legacy_selection(tmp_path, replacement, {
        "assignment_hash": [list(item) for item in sorted(MEASURED_ASSIGNMENT.items())],
    })
    if replacement != "NVFP4":
        with pytest.raises(ValueError, match="assignment"):
            selector.main(argv)
        assert not output_assignment.exists()
    else:
        with pytest.raises(ValueError, match="lacks a source and render binding"):
            selector.main(argv)
        assert not output_assignment.exists()


def test_legacy_frontier_refuses_missing_measurement_identity(tmp_path):
    output_assignment, argv = _legacy_selection(tmp_path, "NVFP4", {})
    with pytest.raises(ValueError, match="assignment"):
        selector.main(argv)
    assert not output_assignment.exists()


def test_legacy_frontier_full_sha_is_authoritative_over_pair_list(tmp_path):
    output_assignment, argv = _legacy_selection(tmp_path, "NVFP4", {
        "assignment_sha256": MEASURED_SHA256, "assignment_hash": [[QNAME, "BF16"]],
    })
    rows = json.loads((tmp_path / "validation.json").read_text())["results"]
    assert selector.select_frontier_point(rows)[0]["assignment_sha256"] == MEASURED_SHA256
    with pytest.raises(ValueError, match="lacks a source and render binding"):
        selector.main(argv)
    assert not output_assignment.exists()


def test_legacy_frontier_matching_pair_list_cannot_override_wrong_full_sha(tmp_path):
    output_assignment, argv = _legacy_selection(tmp_path, "NVFP4", {
        "assignment_sha256": assignment_serialization_sha256({QNAME: "BF16"}),
        "assignment_hash": [[QNAME, "NVFP4"]],
    })
    with pytest.raises(ValueError, match="assignment"):
        selector.main(argv)
    assert not output_assignment.exists()


def test_legacy_frontier_selected_intake_reads_one_payload(tmp_path, monkeypatch):
    output_assignment, argv = _legacy_selection(
        tmp_path, "NVFP4", {"assignment_sha256": MEASURED_SHA256}, artifact_bytes=4096)
    candidate = tmp_path / "candidate.json"
    original_load = selector._load_json
    reads = []

    def load_json(path):
        if str(path) == str(candidate):
            reads.append(path)
        return original_load(path)

    monkeypatch.setattr(selector, "_load_json", load_json)
    with pytest.raises(ValueError, match="lacks a source and render binding"):
        selector.main(argv)
    assert reads == [str(candidate)]
    assert not output_assignment.exists()
