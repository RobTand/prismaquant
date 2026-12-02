"""Share load metadata between source loaders and validators."""

PRETRAINED_INITIALIZATION_CONTRACT_ATTRIBUTE = "_prismaquant_pretrained_initialization_contract"
MTP_LAYER_INITIALIZATION_SCHEMA = "prismaquant.mtp_layer_initialization.v1"


def clear_pretrained_initialization_contract(model):
    """Retire an earlier completion before checkpoint finalization starts."""
    model.__dict__.pop(PRETRAINED_INITIALIZATION_CONTRACT_ATTRIBUTE, None)


def record_pretrained_initialization(model, *, transformers_version):
    """Record successful missing-state initialization on the loaded model."""
    setattr(model, PRETRAINED_INITIALIZATION_CONTRACT_ATTRIBUTE, {
        "schema": "prismaquant.pretrained_initialization.v1",
        "scope": "checkpoint_missing_state",
        "status": "completed",
        "transformers_version": transformers_version,
    })
