import json
from pathlib import Path


def test_glm5_next_is_outside_import_cycles():
    root = Path(__file__).resolve().parents[1]
    profile = "prismaquant/model_profiles/glm5_next.py"
    assert (root / profile).is_file()
    members = json.loads((root / "tools/ci/cycle_members.json").read_text())["members"]
    assert profile not in members, f"{profile} belongs to {members[profile]['target']}"
