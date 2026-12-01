"""MXFP4 CPU fixtures must not inherit a native DSv4 import (PQ #1977-1981)."""
from test_own_process_isolation import _session
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import test_layer_streaming_mxfp4, test_streaming_text_only_wrapper_config

_WRAPPER_REFUSAL = (
    "../test_streaming_text_only_wrapper_config.py::"
    "test_vl_wrapper_config_reproduces_issue_12")
_NATIVE_GUARD = "sample_dsv4_native_guard.py"
_MXFP4 = "../test_layer_streaming_mxfp4.py"
CONTROLS = {"test_vl_wrapper_config_reproduces_issue_12",
            "test_native_dsv4_import_still_refuses_the_vendored_override"}


def native_dsv4_session(tmp_path, *targets):
    """Run real targets after the lazy-mapping refusal, retaining native guards."""
    return _session(tmp_path, _WRAPPER_REFUSAL, *targets, _NATIVE_GUARD)


@pytest.fixture(scope="module")
def mixed_session(tmp_path_factory):
    """Use the real lazy-mapping import trigger, not a fake module or profile. All tests here share one full-file session."""
    return native_dsv4_session(tmp_path_factory.mktemp("mixed"), _MXFP4)


def _assert_mixed_session_passes(mixed_session, *cases):
    proc, output, outcomes, _out = mixed_session
    # All 20 original cases, including both resident-byte dtype variants.
    assert CONTROLS | set(cases) <= set(outcomes) and len(outcomes) == 22, output
    assert proc.returncode == 0, output
    assert all(outcome == "passed" for outcome, _ in outcomes.values()), output


def test_non_expert_fp8_grid_after_native_dsv4_import(mixed_session):
    _assert_mixed_session_passes(mixed_session, "test_non_expert_tensor_still_flows_through_check_fp8_scale_grid")


def test_full_mxfp4_file_after_native_dsv4_import(mixed_session):
    _assert_mixed_session_passes(mixed_session)


def test_shared_expert_scope_after_native_dsv4_import(mixed_session):
    _assert_mixed_session_passes(mixed_session, "test_shared_expert_is_not_covered_by_the_declaration")


def test_undeclared_checkpoint_after_native_dsv4_import(mixed_session):
    _assert_mixed_session_passes(mixed_session, "test_undeclared_checkpoint_has_no_mxfp4_names")


def test_undeclared_int8_group16_after_native_dsv4_import(mixed_session):
    _assert_mixed_session_passes(mixed_session, "test_undeclared_int8_group16_is_not_decoded_as_nibbles")
