"""Check per-unit choices on the carried expert roster."""
import pytest

from prismaquant.activation_operators import FP8_T2, candidate_format, weight_format
from prismaquant.expert_projection import carried_units, PROJECTION_KEY
from prismaquant.quality_prefill_population import audit_joint_allocation_regret
from expert_projection_fixtures import (
    BASE_FMT, UP_FMT, STACK, WRITER_STACK, STACK_TENSORS, _context, _stack_surface, _world,
)


def test_stack_surface_preserves_whole_tensor_membership():
    shapes, members, layouts = _context(_stack_surface())
    assert shapes == STACK_TENSORS
    assert set(members) == {WRITER_STACK}
    assert set(members[WRITER_STACK]) == set(STACK_TENSORS)
    assert layouts == {WRITER_STACK: "unpacked_per_expert"}


def test_per_unit_rates_preserve_distinct_expert_choices(tmp_path):
    names, experts, records, cost, roster, shapes = _world(tmp_path)
    _, units, stacks = carried_units(cost["provenance"][PROJECTION_KEY])
    assert stacks == {f"{STACK}.0.w{i}": STACK for i in (1, 2, 3)}
    assert units == experts
    assert set(names) == set(cost["costs"]) == set(roster["units"]) == set(shapes)
    choices = {name: UP_FMT if name.endswith(".w3") else BASE_FMT for name in names}
    for name, fmt in choices.items():
        assert weight_format(candidate_format(fmt, FP8_T2)) == fmt
        assert cost["costs"][name][fmt]["wire_bytes"] == (128 if fmt == UP_FMT else 96)
        assert records[name]["identity"]["projection"] == units.get(name, {})


def test_paired_regret_charges_only_feasible_complete_assignments():
    def measured(size, losses):
        return dict(wire_payloads=[bytes(96), bytes(size)], total_bytes=96 + size, loss_samples=losses)

    roster = {"base": measured(96, [5., 4.]), "mixed": measured(128, [2., 3.]),
              "over": measured(160, [0., 0.])}
    result = audit_joint_allocation_regret("base", 224, roster, roster_limit=3)
    assert result["feasible_count"] == 2
    assert result["measured_winner"] == dict(assignment_id="mixed", actual_bytes=224, mean_loss=2.5)
    assert result["paired_differences"] == (3., 1.)
    assert result["mean_regret"] == 2. and result["standard_error"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="exceeds the byte budget"):
        audit_joint_allocation_regret("mixed", 223, roster, roster_limit=3)
    roster["over"]["total_bytes"] = 1
    with pytest.raises(ValueError, match="byte stamp"):
        audit_joint_allocation_regret("base", 224, roster, roster_limit=3)
