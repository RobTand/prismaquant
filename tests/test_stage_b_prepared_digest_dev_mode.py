"""Stage B checks prepared digests in certified and development modes (#771)."""
from __future__ import annotations

import pytest

from prismaquant import joint_projection_contract
from prismaquant import dev_mode
from prismaquant.joint_stage_b_head import verify_stage_preparation
from prismaquant.joint_head_walk_quanta import PREPARED_SCHEMA

DEV_ENV = dev_mode.DEV_MODE_ENV


def _completion(*, plan_sha256="a" * 64, implementation_sha256="b" * 64):
    return {"schema": PREPARED_SCHEMA, "status": "complete",
            "plan_sha256": plan_sha256,
            "implementation_sha256": implementation_sha256}


def test_certified_mode_refuses_a_digest_mismatch(monkeypatch):
    monkeypatch.setenv(DEV_ENV, "0")
    with pytest.raises(ValueError, match="prepared implementation_sha256"):
        verify_stage_preparation(_completion(), reader_identity=None, projection_backend=None, plan_sha256="a" * 64,
                                        implementation_sha256="d" * 64)
    with pytest.raises(ValueError, match="prepared plan_sha256"):
        verify_stage_preparation(_completion(), reader_identity=None, projection_backend=None, plan_sha256="c" * 64,
                                        implementation_sha256="b" * 64)


def test_certified_mode_admits_matching_digests(monkeypatch):
    monkeypatch.setenv(DEV_ENV, "0")
    verify_stage_preparation(_completion(), reader_identity=None, projection_backend=None, plan_sha256="a" * 64,
                                    implementation_sha256="b" * 64)


def test_dev_mode_records_both_digests(monkeypatch, capsys):
    monkeypatch.setenv(DEV_ENV, "1")
    verify_stage_preparation(_completion(), reader_identity=None, projection_backend=None, plan_sha256="c" * 64,
                                    implementation_sha256="d" * 64)
    out = capsys.readouterr().out
    assert "DEV-MODE" in out
    for stored, running in (("a" * 64, "c" * 64), ("b" * 64, "d" * 64)):
        assert stored in out and running in out


@pytest.mark.parametrize("certified", [False, True])
def test_prepared_backend_change_is_one_seal_at_completion(
        monkeypatch, capsys, certified):
    from copy import deepcopy

    qualification, digest = joint_projection_contract.projection_qualification()
    stored = dict(schema=joint_projection_contract.SCHEMA, name=joint_projection_contract.FUSED_NAME,
                  qualification_sha256=digest, build=qualification['build'],
                  runtime=qualification['runtime'],
                  qualified_shapes=qualification['qualified_shapes'],
                  ineligible_layout='torch_reference')
    running = deepcopy(joint_projection_contract.REFERENCE_IDENTITY)
    completion = {**_completion(), 'reader_identity': {'reader': 'same'},
                  'projection_backend': deepcopy(stored)}
    before = deepcopy(completion)
    monkeypatch.setenv(DEV_ENV, "0" if certified else "1")

    def intake():
        verify_stage_preparation(completion,
            plan_sha256="a" * 64, implementation_sha256="b" * 64,
            reader_identity={'reader': 'same'}, projection_backend=running)

    if certified:
        with pytest.raises(ValueError, match='prepared (projection_backend|backend identity)'):
            intake()
        assert 'DEV-MODE' not in capsys.readouterr().out
    else:
        intake()
        out = capsys.readouterr().out
        assert 'DEV-MODE' in out and 'prepared projection_backend' in out
        # The shared seal reports its first differing field, not a full dump
        # of both identities. The fused build is absent from the reference.
        assert 'build' in out and 'None' in out
        assert qualification['build']['binary_sha256'][:16] in out
    assert completion == before


def test_dev_mode_does_not_relax_reader_identity(monkeypatch):
    monkeypatch.setenv(DEV_ENV, "1")
    with pytest.raises(ValueError, match="prepared reader_identity"):
        verify_stage_preparation(_completion(), plan_sha256="a" * 64, implementation_sha256="b" * 64,
                                 reader_identity={"reader": "other"}, projection_backend=None)
