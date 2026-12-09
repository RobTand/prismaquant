"""MXFP4 CPU fixtures must not inherit a native DSv4 import (PQ #1977-1981)."""
from test_own_process_isolation import _session
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import test_layer_streaming_mxfp4, test_streaming_text_only_wrapper_config

_WRAPPER_REFUSAL = (
    "../test_streaming_text_only_wrapper_config.py::"
    "test_vl_wrapper_config_reproduces_issue_12")
_NATIVE_GUARD = "sample_dsv4_native_guard.py"
_MXFP4 = "../test_layer_streaming_mxfp4.py"
CONTROLS = {"test_vl_wrapper_config_reproduces_issue_12",
            "test_native_dsv4_import_still_refuses_the_vendored_override"}
NAMED_CASES = {"test_non_expert_tensor_still_flows_through_check_fp8_scale_grid",
               "test_shared_expert_is_not_covered_by_the_declaration",
               "test_undeclared_checkpoint_has_no_mxfp4_names",
               "test_undeclared_int8_group16_is_not_decoded_as_nibbles"}


def native_dsv4_session(tmp_path, *targets):
    """Run real targets after the lazy-mapping refusal, retaining native guards."""
    return _session(tmp_path, _WRAPPER_REFUSAL, *targets, _NATIVE_GUARD)


def test_full_mxfp4_file_after_native_dsv4_import(tmp_path):
    """Use the real lazy-mapping import trigger, not a fake module or profile, for the full file once."""
    proc, output, outcomes, _out = native_dsv4_session(tmp_path, _MXFP4)
    # All 20 original cases, including both resident-byte dtype variants.
    assert CONTROLS | NAMED_CASES <= set(outcomes) and len(outcomes) == 22, output
    assert proc.returncode == 0, output
    assert all(outcome == "passed" for outcome, _ in outcomes.values()), output
