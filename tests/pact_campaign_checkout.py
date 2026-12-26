"""A detached campaign checkout with its engine manifest."""
import subprocess

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import write
from prismaquant.rust_engines import DEFAULT_MANIFESTS_PATH


@pytest.fixture
def campaign_checkout(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_jobs

    checkout = tmp_path/"checkout"
    checkout.mkdir()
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
