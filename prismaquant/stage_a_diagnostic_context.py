"""Read the bound Stage A diagnostic plan and its issued session."""
from __future__ import annotations

from pathlib import Path

from . import original_diagnostic_inputs as inputs
from .cost_stage_checkpoint import canonical_json_sha256
from .joint_adjoint_checkpoints import adjoint_space, boundary_entry_directory
from .original_source_coordinates import (
    _contract as source_contract, _control, _exact, _require, _same, _snapshot,
)
from .schemas import Contract
from .streamed_boundary_artifacts import StreamedBoundaryArtifacts

SPEC_SCHEMA = "prismaquant.stage_a.selected_row_diagnostic.v1"
SESSION_PREPARATION_SCHEMA = "prismaquant.original_diagnostic_session_preparation.v1"
SESSION_PREPARATION_OWNER = "original-diagnostic-prep"
_FIELDS = frozenset({"schema", "calibration_shape", "calibration_dtype",
                     "calibration_tensor_sha256", "selected_global_row", "probe_seed",
                     "global_token_count", "vocab_size", "through"})


class SelectedRowDiagnosticRefused(ValueError):
    """The diagnostic's explicit coordinates or full draw do not agree."""


_contract = Contract(SelectedRowDiagnosticRefused, "selected-row diagnostic: ")


ORIGINAL_BASE_PLAN_KEYS = frozenset({
    'schema', 'model', 'output_root', 'static_authority_sha256', 'prepared',
    'read_manifest', 'execution', 'calibration_input', 'selected_row_diagnostic',
})


def normalize_original_diagnostic_base_plan(document):
    """The independently sealed acyclic base; it contains no final authority."""
    _exact(document, ORIGINAL_BASE_PLAN_KEYS, 'original diagnostic base plan')
    _same(document['schema'], 'prismaquant.original_diagnostic_base_plan.v1', 'original base plan schema')
    for key in ('model', 'output_root'):
        source_contract.absolute_posix_path(document[key], where=f'original base plan {key}')
    source_contract.sha256(document['static_authority_sha256'], where='base static authority')
    for key in ('prepared', 'read_manifest', 'execution', 'calibration_input'):
        inputs._binding(document[key], f'original base plan {key}')
    diagnostic = _exact(document['selected_row_diagnostic'], _FIELDS, 'original diagnostic geometry')
    _same(diagnostic['schema'], SPEC_SCHEMA, 'original diagnostic schema')
    source_contract.sha256(diagnostic['calibration_tensor_sha256'], where='diagnostic full tensor')
    for key, expected in (('calibration_shape', [512, 512]), ('calibration_dtype', 'torch.int64'),
                          ('selected_global_row', 0), ('probe_seed', 7000),
                          ('global_token_count', 262144), ('vocab_size', 154880), ('through', 6)):
        _same(diagnostic[key], expected, f'original diagnostic {key}')
        if type(expected) is int:
            _require(type(diagnostic[key]) is int, f'original diagnostic {key} must be an integer')
    return _snapshot(document)


def original_diagnostic_session_identity(*, base_plan, base_plan_sha256, prepared, execution_sha256):
    """Identity the existing artifact owner hashes before it mints a generation."""
    base = normalize_original_diagnostic_base_plan(base_plan)
    preparation = inputs.normalize_original_diagnostic_preparation(prepared)
    source_contract.sha256(base_plan_sha256, where='original base plan bytes')
    source_contract.sha256(execution_sha256, where='original execution spec bytes')
    _same(base['execution']['sha256'], execution_sha256, 'original execution spec binding')
    _same(base['static_authority_sha256'], preparation['static_authority_sha256'], 'prepared/base static authority')
    _same(base['calibration_input']['sha256'], preparation['calibration']['artifact_sha256'],
          'prepared/base full calibration artifact')
    diagnostic = base['selected_row_diagnostic']
    _same(diagnostic['calibration_tensor_sha256'], preparation['calibration']['calibration_sha256'],
          'prepared/base full calibration tensor')
    # The tensor digest alone cannot distinguish [128, 2048] from [512, 512]
    # (both 262144 tokens): compare the shapes the records declare.
    _same(preparation['calibration']['shape'], diagnostic['calibration_shape'],
          'prepared/base full calibration shape')
    return {
        'schema': 'prismaquant.original_diagnostic_session_identity.v1',
        'static_authority_sha256': base['static_authority_sha256'],
        'base_plan_sha256': base_plan_sha256, 'prepared_sha256': base['prepared']['sha256'],
        'read_manifest_sha256': base['read_manifest']['sha256'],
        'implementation_sha256': preparation['implementation_sha256'],
        'execution_sha256': execution_sha256,
        'source_model': preparation['source_model_identity'],
        'calibration_sha256': preparation['calibration']['calibration_sha256'],
        'calibration_shape': preparation['calibration']['shape'],
        'calibration_dtype': preparation['calibration']['dtype'],
        'selected_row_diagnostic': diagnostic,
    }


def load_original_diagnostic_context(base_plan_input, static_authority_input):
    """Bind the render-free controls; this grants no source or CUDA admission."""
    _, static = _control(static_authority_input, "original diagnostic static authority")
    static = inputs.normalize_original_source_static_authority(static)
    _, base = _control(base_plan_input, "original diagnostic base plan")
    base = normalize_original_diagnostic_base_plan(base)
    _, prepared = _control(base["prepared"], "original diagnostic preparation")
    prepared = inputs.normalize_original_diagnostic_preparation(prepared)
    static_sha256 = canonical_json_sha256(static, where="original static authority")
    _contract.require(base["static_authority_sha256"] == static_sha256,
                      "diagnostic base static authority differs")
    _contract.require(base["read_manifest"] == static["readset"],
                      "diagnostic static source manifest differs")
    _contract.require(prepared["resources"] == static["resources"],
                      "diagnostic prepared resource binding differs")
    for key in ("source_model_identity", "source_execution", "calibration"):
        _contract.require(prepared[key] == static[key], f"diagnostic prepared {key} differs")
    _contract.require(prepared["source_model_identity"]["source"] == base["model"],
                      "diagnostic source root differs")
    _, document = _control(base["execution"], "original diagnostic execution")
    document = inputs.normalize_original_diagnostic_execution(document)
    policy = document["boundary_storage"]
    _contract.require(policy["directory"] == str(boundary_entry_directory(adjoint_space(base["output_root"]))),
                      "original diagnostic boundary directory differs from its issued root")
    _, resources = _control(static["resources"], "original diagnostic resources")
    resources = inputs._resources(resources)
    _contract.require(policy["max_artifact_bytes"] <= resources["artifact_bytes"],
                      "diagnostic artifact policy exceeds its bound envelope")
    _contract.require(policy["max_resident_bytes"] + policy["max_auxiliary_bytes"]
                      <= resources["cpu_bytes"],
                      "diagnostic resident and auxiliary policy exceeds CPU envelope")
    identity = original_diagnostic_session_identity(
        base_plan=base, base_plan_sha256=base_plan_input["sha256"], prepared=prepared,
        execution_sha256=base["execution"]["sha256"])
    return {"base_plan": base, "prepared": prepared, "static_authority": static,
            "execution": document, "resources": resources, "session_identity": identity,
            "base_plan_input": dict(base_plan_input),
            "static_authority_input": dict(static_authority_input)}


def load_original_diagnostic_issued_context(binding, *, base_plan_input, authority):
    """Join the issuer's bound static input to this independently selected authority."""
    _, issued = _control(binding, "original diagnostic issued context")
    _contract.require(isinstance(issued, dict) and isinstance(issued.get("static_authority"), dict),
                      "diagnostic preparation lacks its independently bound static input")
    context = load_original_diagnostic_context(base_plan_input, issued["static_authority"])
    expected = inputs.normalize_original_source_static_authority(
        {key: authority[key] for key in inputs.ORIGINAL_STATIC_AUTHORITY_KEYS})
    _contract.require(context["static_authority"] == expected,
                      "issued diagnostic static tuple differs from selected full authority")
    receipt = read_original_diagnostic_session_preparation(
        binding, context=context, expected_session=authority["session"])
    return {**context, "session_preparation_input": dict(binding), "session_preparation": receipt}


def read_original_diagnostic_session_preparation(binding, *, context, expected_session):
    """Check this issued pending generation, never a foreign or resumed capture."""
    _, receipt = _control(binding, "original diagnostic session preparation")
    _contract.exact_mapping(receipt, keys={
        "schema", "status", "source_computation", "cuda_computation", "capture_complete",
        "source_admitted", "base_plan", "static_authority", "prepared", "execution",
        "session_identity", "session", "boundary_policy", "owner"},
        where="original diagnostic session preparation")
    _contract.require(receipt["schema"] == SESSION_PREPARATION_SCHEMA
                      and receipt["status"] == "session_prepared",
                      "diagnostic requires its actual control-preparation receipt")
    for key in ("source_computation", "cuda_computation", "capture_complete", "source_admitted"):
        _contract.require(receipt[key] is False, f"session preparation cannot claim {key}")
    base = context["base_plan"]
    for key, expected in (("base_plan", context["base_plan_input"]),
                          ("static_authority", context["static_authority_input"]),
                          ("prepared", base["prepared"]), ("execution", base["execution"]),
                          ("session_identity", context["session_identity"])):
        _contract.require(receipt[key] == expected, f"issued diagnostic {key} differs")
    session = inputs._session(receipt["session"])
    _contract.require(session == inputs._session(expected_session), "issued diagnostic session differs")
    _contract.require(session["run_identity_sha256"] == canonical_json_sha256(
        context["session_identity"], where="exact boundary source"),
        "issued diagnostic session identity differs")
    policy = context["execution"]["boundary_storage"]
    expected_policy = {key: value for key, value in policy.items() if key != "directory"}
    _contract.require(receipt["boundary_policy"] == expected_policy,
                      "issued diagnostic policy differs")
    directory = Path(policy["directory"]) / session["generation"]
    expected_owner = {"label": SESSION_PREPARATION_OWNER,
                      "path": str(directory / "owners" / (SESSION_PREPARATION_OWNER + ".json"))}
    _contract.require(receipt["owner"] == expected_owner, "issued diagnostic owner differs")
    owner_fields = {
        "phase": "original_diagnostic_session_preparation",
        "source_computation": False, "cuda_computation": False,
        "capture_complete": False, "source_admitted": False,
        "session_identity": context["session_identity"],
        "base_plan": context["base_plan_input"],
        "static_authority": context["static_authority_input"],
    }
    StreamedBoundaryArtifacts(policy).inspect_published_session(
        session, identity=context["session_identity"], pending=True,
        owner_label=SESSION_PREPARATION_OWNER, owner_fields=owner_fields)
    return receipt
