"""Check the pytest process exit code for collection skips (PQ #915)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

CONFTEST = Path(__file__).resolve().parent / "conftest.py"
REPO = CONFTEST.parent.parent


def _run(directory: Path, *args: str) -> subprocess.CompletedProcess:
    shutil.copyfile(CONFTEST, directory / "conftest.py")
    # Remove the parent pytest settings before the child loads the local hook.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("PYTEST_")}
    env.update(PYTHONPATH=str(REPO), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", str(directory), *args],
        cwd=str(directory), capture_output=True, text=True, env=env,
        timeout=600,
    )


def test_collection_time_skip_alone_is_green(tmp_path) -> None:
    """One module, skipped at collection: ``1 skipped`` and exit 0."""

    (tmp_path / "test_only_skips.py").write_text(
        "import pytest\n"
        "pytest.importorskip('a_module_that_does_not_exist_pq915')\n"
        "\n"
        "def test_never_runs():\n"
        "    raise AssertionError('collection should have skipped this')\n")
    done = _run(tmp_path)
    assert "1 skipped" in done.stdout, done.stdout + done.stderr
    assert done.returncode == 0, done.stdout + done.stderr


def test_an_empty_collection_with_no_skip_still_exits_5(tmp_path) -> None:
    """Nothing collected and nothing skipped stays a defect, not a pass."""

    (tmp_path / "test_has_no_tests.py").write_text(
        "def helper():\n    return 1\n")
    done = _run(tmp_path)
    assert done.returncode == 5, done.stdout + done.stderr


def test_a_failure_beside_a_collection_skip_still_fails(tmp_path) -> None:
    """The conversion never reaches a run that collected and failed."""

    (tmp_path / "test_only_skips.py").write_text(
        "import pytest\n"
        "pytest.importorskip('a_module_that_does_not_exist_pq915')\n")
    (tmp_path / "test_fails.py").write_text(
        "def test_fails():\n    assert False\n")
    done = _run(tmp_path)
    assert done.returncode == 1, done.stdout + done.stderr
