"""Shared synthetic rung publication and its CLI arguments."""
import json
from pathlib import Path
import shutil

import pytest

from _rung_allowability_producer import ExternalProducer
from prismaquant import rung_allowability

FIXTURE = Path(__file__).parent / "fixtures" / "rung_allowability"
FAMILY = "TESSERA_E4M3_K1"
BUILD = json.loads((FIXTURE / FAMILY / "fixture-t8" / "v0001.json").read_text())["kernel_build"]


@pytest.fixture
def publication(tmp_path, monkeypatch):
    root = tmp_path / "publication"
    shutil.copytree(FIXTURE, root)
    producer = ExternalProducer(reuse_worker=True)
    monkeypatch.setattr(rung_allowability, "_producer_api", lambda: producer)
    return root


def allowability_cli_args(publication):
    builds = publication / "observed-builds.json"
    builds.write_text(json.dumps({FAMILY: BUILD}))
    return ["--tessera-rung-allowability-root", str(publication),
            "--tessera-rung-kernel-builds", str(builds)]


def _formats():
    from prismaquant.lane_eligibility import load_published_formats
    from prismaquant.tessera_runtime_contract import contract_path
    return load_published_formats(contract_path=contract_path())


def _load(root, **kwargs):
    return rung_allowability.load_rung_allowability(
        root, format_entry=_formats()[FAMILY],
        expected_kernel_build=kwargs.pop("build", BUILD), **kwargs)
