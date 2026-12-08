"""Real DSv4 CPU contracts survive the unsupported-config import predecessor."""

from typing import TYPE_CHECKING

import pytest
from test_layer_streaming_mxfp4_isolation import CONTROLS, native_dsv4_session

if TYPE_CHECKING:  # The session runs these files by path; this declares them as inputs.
    import test_deepseek_v4_profile, test_dsv4_layer_streaming_rename, test_dsv4_nested_rotary_init
    import test_grouped_linear_fisher, test_model_walk_export_gate, test_probe_shard_reuse  # both import test_model_walk

_SESSIONS = {}


@pytest.mark.parametrize("targets", [
    pytest.param((
        "../test_deepseek_v4_profile.py::"
        "test_rope_axis_mapping_matches_the_vendored_definition",
    ), id="rope-axis-1990-1992"),
    pytest.param((
        "../test_model_walk.py::test_dsv4_real_cpu_walk_discovers_and_decides_wo_a",
        "../test_model_walk.py::test_dsv4_walk_fails_without_the_profile_rules",
    ), id="model-walk-1957-1958"),
    pytest.param((
        "../test_model_walk.py::test_dsv4_fake_trace_block_is_still_real",
    ), id="model-walk-fake-trace-2594"),
    pytest.param((
        "../test_model_walk_export_gate.py::"
        "test_dsv4_real_topology_passes_the_gate_end_to_end",
    ), id="model-walk-export-gate-2276"),
    pytest.param((
        "../test_dsv4_nested_rotary_init.py::"
        "test_meta_skeleton_materializes_all_rotary_buffers",
    ), id="nested-rotary-2279"),
    pytest.param((
        "../test_grouped_linear_fisher.py::test_real_dsv4_wo_a_gets_a_priced_probe_row",
    ), id="grouped-fisher-1959"),
    pytest.param((
        "../test_probe_shard_reuse.py::test_shard_schedule_uses_profile_body_and_head_names",
    ), id="probe-shard-reuse-5878"),
    pytest.param((
        "../test_dsv4_layer_streaming_rename.py::"
        "test_indexer_pooling_carries_the_coff_overlap_widening",
        "../test_dsv4_layer_streaming_rename.py::"
        "test_csa_compressor_returns_indices_not_a_gather",
    ), id="compressor-layout-1984-1985"),
])
def test_real_dsv4_contracts_after_native_import(request, tmp_path_factory, targets):
    # A Bazel shard selects its tests before they run, so they share one session. An xdist worker does not.
    items = [request.node] if hasattr(request.config, "workerinput") else [
        item for item in request.session.items if item.path == request.node.path]
    key = tuple(target for item in items for target in item.callspec.params["targets"])
    if key not in _SESSIONS:
        _SESSIONS[key] = native_dsv4_session(tmp_path_factory.mktemp("native-dsv4"), *key)
    proc, output, outcomes, _out = _SESSIONS[key]
    assert set(outcomes) == {target.split("::")[-1] for target in key} | CONTROLS, output
    assert proc.returncode == 0, output
    assert all(outcome == "passed" for outcome, _ in outcomes.values()), output
