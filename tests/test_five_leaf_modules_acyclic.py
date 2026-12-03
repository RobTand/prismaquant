"""Keep five production modules outside the pricing cycle (#5761)."""
import json
from pathlib import Path

import pytest
import torch

from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
INCOMING = (
    (ROOT / "prismaquant/production_weight_cache.py", ROOT / "prismaquant/measure_quant_cost.py"),
    (ROOT / "prismaquant/production_weight_cache.py", ROOT / "prismaquant/decision_units.py"),
    (ROOT / "prismaquant/perturbed_x_cache.py", ROOT / "prismaquant/joint_replay_spill.py"),
    (ROOT / "prismaquant/tessera_formats.py", ROOT / "prismaquant/tessera_legal_domain.py"),
)
OUTGOING = (ROOT / "prismaquant/joint_aura_rows.py", ROOT / "prismaquant/rung_allowability.py")


def test_five_modules_are_singletons():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    leaves = [target for _, target in INCOMING] + [OUTGOING[0]]
    for path in leaves:
        source = path.relative_to(ROOT).as_posix()
        assert path.is_file()
        assert source not in members, f"{source} belongs to {members[source]['target']}"


@pytest.mark.parametrize("source,target", (*INCOMING, OUTGOING))
def test_cut_import(source, target):
    imports, _ = dependencies(source.read_text(), source.relative_to(ROOT).as_posix(), production=True)
    assert f"prismaquant.{target.stem}" not in imports


def test_column_weights_and_fused_group():
    from prismaquant.name_projection import fused_group_key
    from prismaquant.routed_experts import _item_col_weights

    stack = torch.tensor([[[1, 2]], [[3, 4]]])
    assert _item_col_weights(stack, 1, 2).tolist() == [3, 4]
    assert _item_col_weights(stack[:1], 1, 2).tolist() == [1, 2]
    assert _item_col_weights(None, 0, 2) is None

    class Profile:
        fused_sibling_group = {"q_proj": "qkv_proj"}.get

    assert fused_group_key(Profile(), "q_proj") == "qkv_proj"
    assert fused_group_key(Profile(), "o_proj") == "o_proj"


def test_aligned_buffer():
    from prismaquant.activation_cache_io import _aligned_buffer

    buf = _aligned_buffer(19, 4096, False)
    assert (buf.dtype, buf.shape, buf.data_ptr() % 4096) == (torch.uint8, (19,), 0)


def test_packaged_contract_uses_resolved_path(tmp_path, monkeypatch):
    from prismaquant import tessera_runtime_contract as contract

    path = tmp_path / "contract.json"
    path.write_text('{"version": 17}')
    monkeypatch.setattr(contract, "contract_path", lambda: path)
    assert contract.packaged_contract_payload() == {"version": 17}


def test_joint_claim_validation():
    from prismaquant.rung_allowability import cost_entry_is_joint_aura, joint_row_binds_cell

    assert not cost_entry_is_joint_aura({"predicted_dloss": 2.5})
    assert not joint_row_binds_cell({}, "q_proj", "BF16", where="test")
    with pytest.raises(ValueError, match="actual member quantities"):
        cost_entry_is_joint_aura({"canonical_members": []})
    with pytest.raises(ValueError, match="at least two probes"):
        joint_row_binds_cell({"cost_source": "joint_aura"}, "q_proj", "BF16", where="test")
