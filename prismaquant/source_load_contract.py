"""Checkpoint initialization evidence shared by model loaders and validators."""

_INITIALIZATION_CONTRACT_ATTRIBUTE = "_prismaquant_pretrained_initialization_contract"
MTP_LAYER_INITIALIZATION_SCHEMA = "prismaquant.mtp_layer_initialization.v1"


def require_complete_pretrained_load(loading, *, where):
    incomplete = {key: sorted(loading[key], key=str)[:8]
                  for key in ("missing_keys", "mismatched_keys", "error_msgs") if loading[key]}
    if incomplete:
        raise ValueError(f"{where} did not load the source model weights: {incomplete}")


def clear_pretrained_initialization_contract(model):
    """Retire an earlier completion before checkpoint finalization starts."""
    model.__dict__.pop(_INITIALIZATION_CONTRACT_ATTRIBUTE, None)


def record_pretrained_initialization(model, *, transformers_version):
    """Record successful missing-state initialization on the loaded model."""
    setattr(model, _INITIALIZATION_CONTRACT_ATTRIBUTE, {
        "schema": "prismaquant.pretrained_initialization.v1",
        "scope": "checkpoint_missing_state",
        "status": "completed",
        "transformers_version": transformers_version,
    })


def validate_pretrained_initialization_contract(value):
    """Validate and copy a checkpoint initialization provenance descriptor."""
    if not isinstance(value, dict) or set(value) != {
        "schema", "scope", "status", "transformers_version"
    } or value.get("schema") != "prismaquant.pretrained_initialization.v1" \
            or value.get("scope") != "checkpoint_missing_state" \
            or value.get("status") != "completed" \
            or not isinstance(value.get("transformers_version"), str) \
            or not value["transformers_version"].strip():
        raise ValueError("Missing or invalid pretrained initialization contract")
    return dict(value)


def pretrained_initialization_contract(model):
    """Require evidence that this model completed checkpoint initialization.

    From-config skeletons have no such descriptor. This records the load
    phase, not a general certification of subsequent model mutations.
    """
    return validate_pretrained_initialization_contract(
        getattr(model, _INITIALIZATION_CONTRACT_ATTRIBUTE, None))
