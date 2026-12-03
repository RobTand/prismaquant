import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("modules", [
    ("aura_cost", "cost_streaming", "joint_adjoint_checkpoints", "joint_forward_campaign",
     "joint_forward_resume", "joint_incoming_plane", "joint_statistics_replay",
     "streamed_boundary_artifacts"),
    ("joint_adjoint_band", "source_generation", "stage_a_chain_resume", "stage_a_chain_seed",
     "stage_a_retirement", "stage_a_selected_row_diagnostic", "tessera_joint_eval_panel"),
], ids=["aura_cost", "joint_adjoint_band"])
def test_modules_have_no_import_cycle(modules):
    root = Path(__file__).resolve().parents[1]
    members = json.loads((root / "tools/ci/cycle_members.json").read_bytes())["members"]
    package = root / "prismaquant"
    cycles = set()
    for module in modules:
        source = package / f"{module}.py"
        assert source.is_file(), f"Missing guarded module: {source}"
        path = source.relative_to(root).as_posix()
        if path in members:
            cycles.add(members[path]["target"])
    assert not cycles, f"Modules still belong to import cycles: {sorted(cycles)}"
