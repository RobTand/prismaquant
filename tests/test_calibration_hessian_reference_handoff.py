"""Keep Hessian commitments bound to their canonical capture."""
import json

import pytest
import torch

from prismaquant import calibration_capture_cache as cc, hessian_capture as capture
from prismaquant.tensor_digests import capture_tensor_identity
from calibration_capture_fixtures import POLICY, handoff, write_row
from selected_source_auth_fixtures import check_selected_source


def test_row_handoff_has_exact_old_seal_and_no_h_sidecar(handoff,monkeypatch):
    f=handoff
    monkeypatch.setattr(torch,'save',lambda *a,**kw:pytest.fail('H sidecar materialization'))
    path,_,digest=write_row(f,'a')
    assert path.name=='hessian_capture.references.json'
    assert not list(path.parent.glob('*.pt*'))
    assert digest==capture.hessian_capture_sha256({'a':f['H']['a']},{**f['calibration'],'hessian_role':'fit'})
    with cc.open_hessian_reference(path) as owner:
        assert owner.receipt()['verified_units']==[]
        torch.testing.assert_close(owner['a'],f['H']['a'],rtol=0,atol=0)


def test_selected_source_publishes_reference_without_changing_capture(monkeypatch, tmp_path):
    source = check_selected_source(monkeypatch, tmp_path, reference_policy=POLICY)
    path = tmp_path / "cache/hessian_capture.references.json"
    assert path.is_file() and not (path.parent / "hessian_capture.pt").exists()
    with cc.open_hessian_reference(path) as owner:
        assert owner.receipt()["loaded_entries"] == 0
        assert owner.binding() == cc.hessian_reference_binding(
            source.capture["sha256"], cc.sha256(source.kwargs["census_path"]))


@pytest.mark.parametrize("abort", [False, True])
def test_published_commitments_require_no_tensor_reread(handoff, monkeypatch, abort):
    path, _, digest = write_row(handoff, "a")
    descriptor = json.loads(path.read_text())
    assert descriptor["capture_sha256"] == digest

    def consume():
        with owner:
            owner.bind_resident({"a": handoff["H"]["a"]})
            monkeypatch.setattr(capture, "capture_tensor_identity",
                                lambda *_: pytest.fail("rehashed a published commitment"))
            assert capture.hessian_capture_sha256(owner, descriptor["provenance"]) == digest
            assert owner.receipt()["loaded_entries"] == 0
            if abort:
                raise RuntimeError("injected failure")

    owner = cc.open_hessian_reference(path)
    if abort:
        with pytest.raises(RuntimeError, match="injected failure"):
            consume()
    else:
        consume()
    assert owner.receipt()["closed"] and owner.resident_mapping() is None


def test_resident_reference_preserves_tensor_identity_and_rejects_rebinding(handoff, monkeypatch):
    path, _, digest = write_row(handoff, "a")
    resident = {"a": handoff["H"]["a"]}
    with cc.open_hessian_reference(path) as owner:
        owner.bind_resident(resident)
        monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("resident H payload reload"))
        assert owner["a"] is resident["a"]
        assert owner.verified_identity("a") == owner.commitment("a") == capture_tensor_identity(resident["a"])
        assert owner.receipt()["loaded_entries"] == 0
        assert capture.hessian_capture_sha256(owner, owner.provenance) == digest
        with pytest.raises(capture.CaptureValidationError, match="already bound"):
            owner.bind_resident(resident)
    assert owner.receipt()["closed"]


def test_resident_reference_refuses_a_different_caller_identity(handoff):
    path, _, _ = write_row(handoff, "a")
    with cc.open_hessian_reference(path) as owner:
        with pytest.raises(capture.CaptureValidationError, match="provenance"):
            capture.hessian_capture_sha256(owner, dict(owner.provenance, seqlen=99))


@pytest.mark.parametrize("invalid", ["roster", "dtype", "view", "layout", "device"])
def test_resident_binding_requires_exact_ownership_and_geometry(handoff, invalid):
    path, _, _ = write_row(handoff, "a")
    h = handoff["H"]["a"]
    offers = {"roster": {"b": h}, "dtype": {"a": h.bfloat16()},
              "view": {"a": torch.ones(3, 2)[1:]}, "layout": {"a": h.T},
              "device": {"a": torch.empty_like(h, device="meta")}}
    with cc.open_hessian_reference(path) as owner:
        with pytest.raises(capture.CaptureValidationError, match="resident Hessian"):
            owner.bind_resident(offers[invalid])
        assert owner.resident_mapping() is None
        assert torch.equal(owner["a"], h)
