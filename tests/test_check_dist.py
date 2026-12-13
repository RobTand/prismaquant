"""The release gate requires every Git-tracked package file in each archive."""
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("missing_from", [None, "wheel", "sdist"])
def test_release_archives_require_every_tracked_package_file(tmp_path, missing_from):
    source = tmp_path / "source"
    module = Path("prismaquant/some_module.py")
    data = Path("prismaquant/some_patches/some_set/MANIFEST.json")
    not_shipped = Path("prismaquant/README.md")
    with ZipFile(tmp_path / "pq-1-py3-none-any.whl", "w") as wheel, tarfile.open(tmp_path / "pq.tar.gz", "w:gz") as sdist:
        for asset in (module, data, not_shipped):
            path = source / asset
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            if asset != not_shipped and (asset != data or missing_from != "wheel"):
                wheel.write(path, asset)
            if asset != not_shipped and (asset != data or missing_from != "sdist"):
                sdist.add(path, arcname=f"pq/{asset}")
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "add", "prismaquant"], check=True)
    (source / "prismaquant/untracked.json").write_text("{}")

    checker = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
    result = subprocess.run([sys.executable, checker, tmp_path, source], capture_output=True, text=True)
    if missing_from is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stdout
        assert result.stderr.startswith(f"{missing_from} ")
        assert str(data) in result.stderr and str(module) not in result.stderr


def test_release_gate_refuses_a_source_tree_with_no_tracked_package_file(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    checker = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
    result = subprocess.run([sys.executable, checker, tmp_path, tmp_path], capture_output=True, text=True)
    assert result.returncode == 1 and "refusing to pass vacuously" in result.stderr
