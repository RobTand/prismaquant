"""Stdlib-only offline and remote-code policy helpers for model loaders."""
from __future__ import annotations

import os


def required_offline_env() -> dict[str, str]:
    return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def resolve_trust_remote_code(policy=None, *, allow_legacy_operator_override: bool = False) -> bool:
    if policy is not None:
        return policy.allow_trust_remote_code
    return (allow_legacy_operator_override is True
            and os.environ.get("PQ_TRUST_REMOTE_CODE_OVERRIDE") == "1")


def apply_offline_hf_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Set the child environment, or the current job environment before HF imports."""
    target = os.environ if env is None else env
    target.pop("PQ_TRUST_REMOTE_CODE_OVERRIDE", None)
    target.update(required_offline_env())
    return dict(target)
