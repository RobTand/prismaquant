import json
from collections import Counter
from pathlib import Path


def test_glm5_next_is_outside_import_cycles():
    path = Path(__file__).resolve().parents[1] / "tools/ci/cycle_members.json"
    members = json.loads(path.read_text())["members"]
    profile = "prismaquant/model_profiles/glm5_next.py"
    assert profile not in members, f"{profile} belongs to {members[profile]['target']}"
    sizes = Counter(row["target"] for row in members.values())
    assert max(sizes.values(), default=1) <= 64
