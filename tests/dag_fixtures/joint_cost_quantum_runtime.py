"""Extracted fixtures from tests/test_joint_cost_quantum_runtime.py (auto-split to avoid test-to-test imports)."""

from tests.dag_fixtures.joint_operator_windows import policy as operator_policy


def _boundary_policy(path, *, window=2):
    """The retained lane's tiny layer-major policy (the budget undercharges
    any larger resident cap, exactly as the production plan pins it)."""
    from tests.dag_fixtures.streamed_boundary_artifacts import _policy

    return {**_policy(path, window=window, cap=(2 * window + 1) * 256),
            "schema": "prismaquant.aura.boundary_storage.v2",
            "capture_order": "layer_major"}


def _budget():
    from prismaquant.joint_retained_window_plan import RetainedWindowBudget

    return RetainedWindowBudget(
        50 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
        1 << 20, 1 << 20, 1 << 20, 1 << 20, 1024,
        2048, 4 << 20, 4)


def _retained_execution():
    from prismaquant.joint_retained_window_plan import EXECUTION_SCHEMA

    return {"schema": EXECUTION_SCHEMA, "budget": _budget().as_dict(),
            "source_reserve_bytes": 1 << 20,
            "source_loading_reserve_bytes": 2 << 20}


def _execution(tmp_path, *, n_probes=4, seed_base=7000):
    return {
        "n_probes": n_probes,
        "seed_base": seed_base,
        "probe_microbatch": 1,
        "token_scope": "all",
        "temperature": 1.0,
        "production_act_scales": "0",
        "boundary_storage": _boundary_policy(tmp_path / "boundaries"),
        "operator_windows": operator_policy(),
        "retained_operator_windows": _retained_execution(),
        "min_free_gib": 0,
        "device_envelope_bytes": None,
    }
