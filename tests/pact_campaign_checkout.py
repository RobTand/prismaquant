"""A detached campaign checkout and its pinned producer files."""
import subprocess

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import write
from prismaquant.rust_engines import DEFAULT_MANIFESTS_PATH


@pytest.fixture
def campaign_checkout(tmp_path, monkeypatch):
    from prismaquant import campaign_container_spec, pact_campaign_jobs
    from prismaquant.tessera_contract_resource import contract_resource_path
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, tessera_serving_runtime_pin_path
    from prismaquant.tessera_producer_tree import write_source_manifest
    from tools.tessera_campaign_container import _spec_contract

    checkout = tmp_path/"checkout"
    checkout.mkdir()
    pin = load_tessera_serving_runtime_pin()
    pins = tmp_path / "pins"
    monkeypatch.setattr(campaign_container_spec, "TESSERA_PINS_ROOT", pins)
    monkeypatch.setitem(_spec_contract["pact_tessera_mount"].__globals__, "TESSERA_PINS_ROOT", pins)
    write(pins/pin.producer_commit/"src/tessera/serving", "runtime_contract.json", contract_resource_path().read_bytes())
    write(pins/pin.producer_commit/"src/tessera", "export.py", b"def encode():\n    return 1\n")
    write_source_manifest(pins/pin.producer_commit, pin.producer_commit)
    pin_path = tessera_serving_runtime_pin_path()
    write(checkout/"prismaquant/tessera_runtime", pin_path.name, pin_path.read_bytes())
    write(checkout/"prismaquant", DEFAULT_MANIFESTS_PATH.name, DEFAULT_MANIFESTS_PATH.read_bytes())
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()
    git("init", "-q")
    git("add", "prismaquant")
    git("-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "campaign checkout")
    git("checkout", "--detach", "-q")
    monkeypatch.setattr(pact_campaign_jobs, "__file__", str(checkout/"prismaquant"/"pact_campaign_jobs.py"))
    return checkout, git("rev-parse", "HEAD")


@pytest.fixture
def put(tmp_path):
    return lambda name, value: write(tmp_path, name, codec.encoded(value))
