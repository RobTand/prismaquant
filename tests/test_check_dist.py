"""The release gate checks each archive for declared GLM ownership data."""
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("missing_from", [None, "wheel", "sdist"])
def test_release_archives_require_glm_ownership(tmp_path, missing_from):
    source = tmp_path / "source"
    lane = Path("prismaquant/lane_specs/tessera.json")
    provider = lane.parent / "glm_fused_ownership/prismaquant.tessera_lane.json"
    with ZipFile(tmp_path / "pq.whl", "w") as wheel, tarfile.open(tmp_path / "pq.tar.gz", "w:gz") as sdist:
        for asset in (lane, provider):
            path = source / asset
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            if asset != provider or missing_from != "wheel":
                wheel.write(path, asset)
            if asset != provider or missing_from != "sdist":
                sdist.add(path, arcname=f"pq/{asset}")

    checker = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
    result = subprocess.run([sys.executable, checker, tmp_path, source], capture_output=True, text=True)
    if missing_from is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stdout
        assert result.stderr.startswith(f"{missing_from} ")
        assert str(provider) in result.stderr
