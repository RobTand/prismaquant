"""Verify selected streamed capture reuse and its content-addressed receipt."""
import hashlib
import json

import pytest
import torch

from calibration_capture_fixtures import POLICY as REFERENCE_POLICY, handoff
from capture_row_stream_fixtures import LOAD_POLICY, UNITS, stream_fixture
from prismaquant import calibration_capture_cache as cc, digests


@pytest.mark.parametrize("selected", [UNITS, UNITS[1:]])
def test_selected_prefetch_verifies_the_requested_entries_once(monkeypatch, tmp_path, selected):
    campaign, argv, state = stream_fixture(monkeypatch, tmp_path)
    selection = tmp_path / "selection.json"
    groups = json.loads(selection.read_bytes())
    groups["groups"] = [g for g in groups["groups"] if set(g["members"]) <= set(selected)]
    selection.write_text(json.dumps(groups))
    calls, profiles = [], []
    prefetch = cc.prefetch_capture
    text = digests.JsonProfile.text

    def observe(*args, **kwargs):
        values, capture = prefetch(*args, **kwargs)
        calls.append((values, capture))
        return values, capture

    def record(profile, value):
        if isinstance(value, dict) and value.get("schema") == "prismaquant.capture_load_run.v1":
            profiles.append(profile)
        return text(profile, value)

    monkeypatch.setattr(cc, "prefetch_capture", observe)
    monkeypatch.setattr(digests.JsonProfile, "text", record)
    assert campaign.main(argv) == 0
    ((acts, hessians, counts, maxima), capture), = calls
    assert set(acts) == set(hessians) == set(counts) == set(maxima) == set(selected)
    for name in selected:
        torch.testing.assert_close(acts[name], state["acts"][name], rtol=0, atol=0)
        torch.testing.assert_close(hessians[name], state["hessians"][name], rtol=0, atol=0)
        assert counts[name] == state["census"]["counts"][name]
        assert maxima[name] == state["census"]["max_abs"][name]
    assert profiles == [digests.DIRECT_ASCII_INDENT2_STRICT]
    path, = (tmp_path / "cache").glob("capture-load-execution-*.json")
    raw = path.read_bytes()
    assert path.name == f"capture-load-execution-{hashlib.sha256(raw).hexdigest()}.json"
    body = json.loads(raw)
    assert raw == (json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    assert body["schema"] == "prismaquant.capture_load_run.v1"
    assert body["capture"] == capture == state["record"]
    assert body["memory_guard"] is None
    assert body["resources"]["schema"] == "prismaquant.selected_capture_resources.v1"
    load = body["prefetch"]
    entries = json.loads(state["manifest"].read_bytes())["entries"]
    assert load["schema"] == "prismaquant.capture_load_execution.v1"
    assert load["policy"] == LOAD_POLICY and load["live_buffer_bytes"] == 0
    assert load["loaded_entries"] == len(selected)
    assert load["source_read_bytes"] == sum(
        (state["capture"] / entries[name]["path"]).stat().st_size for name in selected)


@pytest.mark.parametrize("change,error", [("manifest", "manifest changed"), ("last", "checksum")])
def test_changed_capture_cannot_publish_a_load_receipt(monkeypatch, tmp_path, change, error):
    campaign, argv, state = stream_fixture(monkeypatch, tmp_path)
    path = state["manifest"]
    if change == "manifest":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        entry = json.loads(path.read_bytes())["entries"][UNITS[-1]]
        artifact = state["capture"] / entry["path"]
        raw = artifact.read_bytes()
        artifact.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(RuntimeError, match=error):
        campaign.main(argv)
    assert not list((tmp_path / "cache").glob("capture-load-execution-*.json"))


def test_reuse_without_a_load_policy_emits_no_verified_load_receipt(monkeypatch, tmp_path):
    campaign, argv, _ = stream_fixture(monkeypatch, tmp_path)
    index = argv.index("--capture-load-policy")
    del argv[index:index + 2]
    assert campaign.main(argv) == 0
    assert not list((tmp_path / "cache").glob("capture-load-execution-*.json"))


def test_a_reference_stand_in_without_a_receipt_refuses(handoff):  # noqa: F811
    f = handoff
    with pytest.raises(RuntimeError, match="neither a sealed receipt"):
        cc.canonical_hessian_reference_descriptor(
            hessians={"a": torch.empty(2, 2, device="meta")}, counts=f["census"]["counts"],
            provenance={**f["calibration"], "hessian_role": "fit"},
            canonical_capture=f["record"], census_path=f["census_path"],
            load_policy=REFERENCE_POLICY)
