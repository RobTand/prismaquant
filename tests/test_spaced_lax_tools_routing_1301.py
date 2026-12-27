"""Tool standalone/package launch contracts and campaign row serialization (#1301/#2320)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_CONTRACTS = json.loads((Path(__file__).parent / "fixtures" /
    "spaced_lax_tools_launch_contracts_2320.json").read_text())["rows"]


def test_campaign_row_embeds_the_resolved_container_spec():
    from prismaquant.campaign_rows import campaign_row

    spec = {"cwd": "/work", "python": "python3", "cpus": 2, "tags": ["gb10"],
            "env": {"LABEL": "é"}, "container": {"image": "sha256:" + "a" * 64}}
    expected = json.loads((ROOT / "tests/fixtures/native_campaign_row_2320.txt").read_text())
    expected["argv"][2] = "prismaquant.pact_campaign_container"
    expected["argv"][9] = "prismaquant.calibration_capture"
    assert campaign_row(spec, ["--model", "é"], mem_gb=16, timeout_s=30) == expected


def _standalone(name, args, tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script = Path(__file__).resolve().parents[1] / "tools" / name
    return subprocess.run(["/usr/bin/python3", "-S", str(script), *args],
                          cwd=tmp_path, env=env, capture_output=True, check=False)


@pytest.mark.parametrize("name", [row["file"].removeprefix("tools/")
    for row in LAUNCH_CONTRACTS if row["kind"] == "Standard-library argument/help entry"])
def test_lightweight_cli_help_works_without_scientific_dependencies(name, tmp_path):
    result = _standalone(name, ["--help"], tmp_path)
    assert result.returncode == 0, result.stderr.decode()


def _scientific_environment():
    env = dict(os.environ)
    dependencies = env.pop("PQ_TEST_DEPENDENCY_PATH", None)
    if dependencies:
        env["PYTHONPATH"] = dependencies
    else:
        env.pop("PYTHONPATH", None)
    return env


@pytest.mark.parametrize("row", [row for row in LAUNCH_CONTRACTS
    if row["kind"] == "Package-dependent argument/help entry"], ids=lambda row: row["file"])
def test_package_dependent_entrypoint_help_uses_its_supported_context(row):
    env = _scientific_environment()
    result = subprocess.run([sys.executable, *row["supported_probe"][1:]],
        cwd=ROOT, env=env, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode()
