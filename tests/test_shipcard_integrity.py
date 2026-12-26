"""Artifact byte and lane obligations cannot disappear from old records."""
import json
import os

import pytest
import torch
from safetensors.torch import save

from prismaquant import validate_quantized_model as validator
from prismaquant.shipcard import (
    build_shipcard, compute_model_sha, load_shipcard, open_shipcard, required_slots,
    snapshot_checkpoint_identity, verify, write_shipcard,
)
from prismaquant.shipcard_slots import _snapshot_digests, ship_slot_registry
from tests.graph_receipt_fixtures import graph_fixture
from tools.publish_artifact import check_shipcard
from graph_lane_fixtures import synthetic_graph_lane


pytestmark = pytest.mark.usefixtures("synthetic_graph_lane")


@pytest.fixture(scope="module")
def weight_bytes():
    return save({"linear.weight": torch.ones((2, 4)),
                 "linear.input_global_scale": torch.tensor([1.0])})


@pytest.fixture
def artifact(tmp_path, weight_bytes):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "fixture"}))
    (root / "model.safetensors").write_bytes(weight_bytes)
    return root


def _validation_report():
    answer = "The fixture generates a complete sentence."
    response = {"choices": [{"text": answer, "message": {"content": f"Reasoning</think>{answer}"},
                             "logprobs": {"token_logprobs": [None, -2.12, -2.12]}}]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validator, "_health_ok", lambda _: True)
        patch.setattr(validator, "_get_text", lambda _: "")
        patch.setattr(validator, "_post_json", lambda _url, _payload: response)
        return validator.run_validation("http://fixture.invalid", "probe-artifact")


def complete_card(root, *, historical=False):
    old_sha = compute_model_sha(root) if historical else None
    card = open_shipcard(root)
    model_sha = card["model_sha"]
    slots = card["slots"]
    registry = ship_slot_registry()

    def record(slot, tool, metrics, **fields):
        slots[slot] = registry[slot].make(
            tool=tool, metrics=metrics, model_sha=model_sha, passed=True, git_commit="a" * 40, **fields)

    slots["native_export.graph"], _ = graph_fixture(root, model_sha=model_sha)
    record("native_export.eager", "validate_native_export.py", {
        "arm": "eager", "enforce_eager": True, "generated_chars": 128, "max_new_tokens": 16,
    })
    report = _validation_report()
    assert report.passed
    ledger = {check.name: {"passed": check.passed, **check.metrics} for check in report.checks}
    record("ship_gate", "validate_quantized_model.py", ledger, spec_decode_detected=False, extra={
        "base_url": report.base_url, "served_model_name": report.model_name,
        "model_sha_source": str(root), "thresholds": report.thresholds,
    })
    for slot, metrics in (
        ("gold.kl", {"kl_mean": 0.0151, "kl_confident_mean": 0.0143, "n_positions": 4088,
                     "n_samples": 8, "seqlen": 512, "score_positions": "all"}),
        ("gold.ppl", {"ppl": 8.33, "mean_nll": 2.12, "n_tokens_scored": 8192}),
    ):
        record(slot, "test", metrics, spec_decode_detected=False, serve_fingerprint="f" * 64)
    digests = _snapshot_digests(snapshot_checkpoint_identity(root, card=card))
    for row in slots.values():
        row.update(digests)
    if historical:
        (root / "weight_content_manifest.json").unlink()
        card.pop("weight_stat_attestation")
        card["model_sha"] = old_sha
        for row in slots.values():
            row["model_sha"] = old_sha
    path = write_shipcard(root / "shipcard.json", card)
    return path, load_shipcard(path)


def test_same_size_native_weight_edit_refuses_verification_and_publication(artifact):
    path, card = complete_card(artifact)
    assert verify(card, model_dir=artifact) == []
    weight = artifact / "model.safetensors"
    before = weight.stat()
    raw = bytearray(weight.read_bytes())
    raw[-1] ^= 1
    weight.write_bytes(raw)
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert weight.stat().st_size == before.st_size
    assert any("artifact changed" in problem for problem in verify(card, model_dir=artifact))
    _, problems = check_shipcard(artifact, path)
    assert problems


@pytest.mark.parametrize("method,expected", [
    ("compressed-tensors", {"route.sweep"}),
    ("pqx", {"uniform_control"}),
])
def test_artifact_rederives_lane_slots_after_card_lane_and_build_erasure(artifact, method, expected, monkeypatch):
    from dataclasses import replace
    from prismaquant import lane_declarations as lanes

    if method == "pqx":
        profile = replace(lanes.load_lane_spec(method), wired_architectures=frozenset({"fixture"}))
        monkeypatch.setattr(lanes, "declared_lane_specs", lambda: (profile,))
    config = {"model_type": "fixture", "quantization_config": {"quant_method": method}}
    (artifact / "config.json").write_text(json.dumps(config))
    card = open_shipcard(artifact, lane=method, build={"export_container": method})
    card.pop("lane", None)
    card["build"] = {}
    assert expected <= set(required_slots(card, model_dir=artifact))


def test_format_only_pqx_has_no_export_control_slot(artifact):
    card = open_shipcard(artifact, lane="pqx", build={"export_container": "pqx"})
    assert "uniform_control" not in card["slots"]
    assert "uniform_control" not in required_slots(card, model_dir=artifact)


def test_conflicting_card_and_artifact_lane_facts_refuse(artifact):
    (artifact / "config.json").write_text(json.dumps({
        "model_type": "fixture", "quantization_config": {"quant_method": "pqx"}}))
    card = {"lane": "compressed-tensors", "build": {}, "slots": {}}
    assert any("lane" in problem and "conflict" in problem
               for problem in verify(card, model_dir=artifact, required=[]))


def test_size_only_historical_card_does_not_preserve_unproved_measurements(artifact):
    _, card = complete_card(artifact, historical=True)
    assert any("content manifest" in problem for problem in verify(card, model_dir=artifact))


def test_native_export_persists_the_exact_weight_digest(artifact):
    card = open_shipcard(artifact)
    manifest_path = artifact / "weight_content_manifest.json"
    assert manifest_path.is_file()
    from prismaquant.digests import file_sha256hex
    manifest = json.loads(manifest_path.read_text())
    assert manifest["files"]["model.safetensors"]["sha256"] == file_sha256hex(artifact / "model.safetensors")
    assert "weight_stat_attestation" in card


def test_read_only_constructor_does_not_open_an_artifact(artifact):
    before = {path.name: path.read_bytes() for path in artifact.iterdir()}
    build_shipcard(artifact)
    assert {path.name: path.read_bytes() for path in artifact.iterdir()} == before


def test_explicit_historical_reattest_leaves_old_measurements_stale(artifact):
    from prismaquant.shipcard import reattest_weight_stats
    path, card = complete_card(artifact, historical=True)
    old_sha = card["model_sha"]
    upgraded = reattest_weight_stats(path, artifact)
    assert upgraded["model_sha"] != old_sha
    assert upgraded["weight_identity_upgrade"]["measurements_require_replay"] is True
    assert {row["model_sha"] for row in upgraded["slots"].values()} == {old_sha}
    problems = verify(load_shipcard(path), model_dir=artifact)
    assert problems
    assert all("model_sha" in problem for problem in problems)


def test_lane_plugin_cannot_replace_a_base_slot_owner(monkeypatch):
    from prismaquant import lane_spec
    monkeypatch.setattr(lane_spec, "lane_hooks", lambda name: (
        ("fixture", lambda: {"gold.kl": lambda *args, **kwargs: []}),))
    with pytest.raises(KeyError, match="gold.kl.*two"):
        ship_slot_registry()


def test_weight_container_open_refuses_symlinks_and_directories(tmp_path):
    from prismaquant.shipcard import _open_regular_nofollow

    weight = tmp_path / "weight"
    weight.write_bytes(b"known-weight")
    (tmp_path / "alias").symlink_to(weight)
    (tmp_path / "directory").mkdir()
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name, message in (("alias", "cannot safely open weight container"),
                              ("directory", "weight container is not a regular file")):
            with pytest.raises(ValueError, match=message):
                _open_regular_nofollow(directory_fd, name)
        fd, info = _open_regular_nofollow(directory_fd, "weight")
        with os.fdopen(fd, "rb") as stream:
            assert stream.read() == b"known-weight"
        assert info.st_ino == weight.stat().st_ino
    finally:
        os.close(directory_fd)
