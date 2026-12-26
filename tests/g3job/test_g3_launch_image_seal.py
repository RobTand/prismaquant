"""Exercise the G3 image seal with the checkout's PACT container launcher."""
import ast
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from prismaquant import pact_campaign_container as runner
from tests.container_admission import stub_launch

LAUNCHER = Path(__file__).resolve().parents[2] / "tools" / "g3job" / "g3_launch.py"


def launcher_constant(name):
    """A module-level literal of the launcher. The launcher cannot be imported."""
    for node in ast.parse(LAUNCHER.read_text()).body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == [name]:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{LAUNCHER.name} has no literal {name}")


IMAGE = launcher_constant("IMAGE")
IMAGE_CONTENT = launcher_constant("IMAGE_CONTENT")

# One image inspection row. Its content digest differs from IMAGE_CONTENT.
INSPECTION = {
    "Id": "sha256:" + "a1" * 32,
    "Os": "linux",
    "Architecture": "arm64",
    "RootFS": {"Type": "layers", "Layers": ["sha256:" + "b2" * 32, "sha256:" + "c3" * 32]},
    "Config": {"Env": ["PATH=/usr/local/bin:/usr/bin"], "Cmd": ["/bin/bash"]},
}


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """Run the real adapter through image verification and Podman argument construction."""
    executed = []
    stub_launch(monkeypatch, runner, executed)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(LAUNCHER.parent))
    monkeypatch.setattr(sys, "argv", [str(LAUNCHER), "--arm", "null", "--manifest-sha256", "0" * 64,
                                       "--manifest-root", str(tmp_path), "--census-root", str(tmp_path),
                                       "--run-tag", "seal", "--output-root", str(tmp_path / "runs")])
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(runner, "inspect_or_load", lambda container: [INSPECTION])
    digest = Mock(wraps=runner.image_content_sha256)
    monkeypatch.setattr(runner, "image_content_sha256", digest)
    return executed, digest


def test_checkout_adapter_uses_the_digest_function_the_launcher_wraps(launch):
    executed, digest = launch
    with pytest.raises(SystemExit) as child:
        runpy.run_path(str(LAUNCHER))
    assert child.value.code == 0
    digest.assert_called_once_with(INSPECTION)
    assert len(executed) == 1


def test_default_dev_mode_stamps_a_differing_image_and_starts_the_container(launch, capsys):
    observed = runner.image_content_sha256(INSPECTION)
    assert observed != IMAGE_CONTENT
    with pytest.raises(SystemExit) as child:
        runpy.run_path(str(LAUNCHER))
    assert child.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    stamps = [line for line in lines if line.startswith("[DEV-MODE]") and "producer image content" in line]
    assert len(stamps) == 1
    assert IMAGE_CONTENT in stamps[0] and observed in stamps[0]
    published = [json.loads(line) for line in lines if line.startswith("{")]
    adapter, = [row for row in published if row.get("schema") == "prismaquant.pact_campaign_container.v1"]
    assert adapter["image_content_sha256"] == observed
    assert adapter["declared_content_sha256"] is None
    (argv,), _ = launch
    assert f"PRISMAQUANT_CONTAINER_CONTENT_SHA256={observed}" in argv
    assert INSPECTION["Id"] in argv


def test_certified_mode_refuses_a_differing_image_before_any_container_starts(launch, monkeypatch, capsys):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    observed = runner.image_content_sha256(INSPECTION)
    with pytest.raises(RuntimeError) as refused:
        runpy.run_path(str(LAUNCHER))
    assert str(refused.value) == (f"container image content differs for {IMAGE!r}: "
                                  f"expected {IMAGE_CONTENT}, observed {observed}")
    executed, _ = launch
    assert executed == []
    output = capsys.readouterr().out
    assert "[DEV-MODE]" not in output
    assert "prismaquant.pact_campaign_container.v1" not in output
