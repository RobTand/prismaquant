"""Verify the canonical Hessian digest and bounded reference reader."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from prismaquant import calibration_capture_cache as cc, hessian_capture as capture
from calibration_capture_fixtures import TRIPLE, handoff, write_row

DENSE_E4M3 = "model.layers.0.self_attn.o_proj"
HESSIANS = {DENSE_E4M3: torch.eye(4)}


def test_the_digest_rule_covers_content_and_capture_context():
    base = {**TRIPLE, "hessian_role": "fit", "model": "m", "seqlen": 2048,
            "source": "wikitext", "seed": 0, "nsamples": 8}
    ours = capture.hessian_capture_sha256(HESSIANS, base)
    assert ours == capture.hessian_capture_sha256(
        {DENSE_E4M3: torch.eye(4).clone()}, {**base, "seed": 1, "nsamples": 9,
                                             "path": "/elsewhere"})
    assert ours != capture.hessian_capture_sha256(
        {DENSE_E4M3: 2 * torch.eye(4)}, base)
    assert ours != capture.hessian_capture_sha256(
        {DENSE_E4M3: torch.eye(4, dtype=torch.float64)}, base)
    assert ours != capture.hessian_capture_sha256(
        {DENSE_E4M3: torch.eye(4), "other": torch.eye(2)}, base)
    for field, value in (("model", "n"), ("seqlen", 4096), ("source", "c4"),
                         ("fit_tokens", 4097)):
        assert ours != capture.hessian_capture_sha256(
            HESSIANS, {**base, field: value}), field


def test_digest_uses_exact_identity_fields_and_contiguous_bytes():
    assert capture.HESSIAN_IDENTITY_FIELDS == ("text_sha256", "fit_tokens", "fit_ids_sha256")
    assert capture.CAPTURE_CONTEXT_FIELDS == ("model", "seqlen", "source")
    assert capture.CANONICAL_CAPTURE_SCHEMA == "prismaquant.calibration_cache.v2"
    header = json.dumps({"schema": "prismaquant.hessian_capture.v1",
        "identity": dict(TRIPLE, model=None, seqlen=None, source=None)}, sort_keys=True).encode()
    data = torch.arange(4, dtype=torch.float32).reshape(2, 2).T
    raw = b'{"dtype": "torch.float32", "shape": [2, 2]}\0' + data.contiguous().numpy().tobytes()
    expected = hashlib.sha256(header + b"\0unit\0" + hashlib.sha256(raw).hexdigest().encode())
    assert capture.hessian_capture_sha256({"unit": data}, TRIPLE) == expected.hexdigest()


@pytest.mark.parametrize("field", ["capture_sha256", "census", "canonical_capture", "hessians"])
def test_reference_refuses_an_unbound_commitment(handoff, field):
    path, _, _ = write_row(handoff, "a")
    doc = json.loads(path.read_text())
    if field == "capture_sha256":
        doc[field] = "0" * 64
    elif field == "hessians":
        doc[field]["a"]["sha256"] = "0" * 64
    else:
        doc[field]["sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    with pytest.raises(capture.CaptureValidationError):
        cc.open_hessian_reference(path)


def test_metadata_admission_defers_tensor_verification_until_access(handoff):
    path, _, _ = write_row(handoff, "a")
    with cc.open_hessian_reference(path) as reader:
        assert reader.binding() == cc.hessian_reference_binding(
            handoff["record"]["sha256"], cc.sha256(handoff["census_path"]))
        assert reader.receipt()["verified_units"] == []
        assert torch.equal(reader["a"], handoff["H"]["a"])
        assert reader.receipt()["verified_units"] == ["a"]


@pytest.mark.parametrize("change", ["data", "count", "source", "max_abs"])
def test_metadata_alone_cannot_admit_changed_payloads(handoff, change):
    path, _, _ = write_row(handoff, "a")
    manifest = json.loads(Path(handoff["record"]["path"]).read_bytes())
    artifact = Path(handoff["record"]["path"]).parent / manifest["entries"]["a"]["path"]
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    if change == "data":
        payload["hessian"][0, 0] += 1
    else:
        payload[change] = {"count": 6, "source": "other", "max_abs": 7.}[change]
    torch.save(payload, artifact)
    with cc.open_hessian_reference(path) as reader:
        with pytest.raises(capture.CaptureValidationError, match="a:"):
            reader["a"]
        assert reader.receipt()["verified_units"] == []
        assert reader.receipt()["live_payloads"] == 0


@pytest.mark.parametrize("change", [None, "overlap", "checksum", "roster", "seal"])
def test_collection_binds_each_reference_and_the_whole_census(handoff, change):
    children = [write_row(handoff, name)[0] for name in ("a", "b")]
    refs = [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in children]
    seal = capture.hessian_capture_sha256(handoff["H"], dict(handoff["calibration"], hessian_role="fit"))
    doc = dict(schema="prismaquant.hessian_capture.collection.v1", references=refs,
               units=["a", "b"], capture_sha256=seal)
    if change == "overlap":
        refs[1] = refs[0]
    elif change == "checksum":
        refs[1]["sha256"] = "0" * 64
    elif change == "roster":
        doc["units"] = ["a"]
    elif change == "seal":
        doc["capture_sha256"] = "0" * 64
    path = handoff["tmp"] / "capture.collection.references.json"
    path.write_text(json.dumps(doc))
    if change:
        with pytest.raises(capture.CaptureValidationError, match=change):
            cc.open_hessian_reference(path)
        return
    with cc.open_hessian_reference(path) as reader:
        assert set(reader) == {"a", "b"}
        assert capture.hessian_capture_sha256(reader, reader.provenance) == seal
        assert reader.receipt()["verified_units"] == []
        assert torch.equal(reader["b"], handoff["H"]["b"])
        assert reader.receipt()["verified_units"] == ["b"]
    assert reader.receipt()["closed"]
    assert all(child["closed"] for child in reader.receipt()["references"])
