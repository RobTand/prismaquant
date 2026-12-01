"""Read a PACT comparison assignment and verify its declared context."""
import json
from pathlib import Path

from .digests import INSERTION_ASCII_SPACED_LAX, bytes_sha256hex
from .layer_config import LAYER_CONFIG_META_KEY, PACT_V2_ASSIGNMENT_SCHEMA
from .measured_runtime_prices import identity_sha256

ASSIGNMENT_SCHEMA = "prismaquant.prefill_frontier.assignment.v1"


class PrefillFrontierError(ValueError):
    """A sweep request this module refuses to run."""


def _as_json(value):
    """``value`` as the document stores it, so a tuple compares equal to its list."""
    return json.loads(INSERTION_ASCII_SPACED_LAX.text(value))


def load_pact_baseline(path: Path, expected_sha256: str, *, table_identity: dict,
                       scope: dict, regime_m: int, tensor_parallel: int,
                       serving_scope: dict) -> tuple[dict, dict]:
    """Consume one bound existing assignment using the layer-config reader core.

    A plain shorthand is a comparison assignment under this run's explicit
    context, never a served/native timing claim. Any context declared by a
    richer existing config must agree. Time is derived later from the same
    admitted resources as the candidates, not from this file's numbers.
    """
    from .layer_config import canonicalize_assignment, layer_config_metadata
    from .runtime_provenance import _equal
    from .schemas import validate_layer_config_payload

    raw = path.read_bytes()
    actual_sha256 = bytes_sha256hex(raw)
    if actual_sha256 != expected_sha256:
        raise PrefillFrontierError("PACT baseline file SHA-256 mismatch")
    payload = json.loads(raw)
    validate_layer_config_payload(payload, str(path))
    assignment = canonicalize_assignment(payload)
    names = [str(name).removesuffix(".weight") for name in payload if name != LAYER_CONFIG_META_KEY]
    if len(names) != len(set(names)):
        raise PrefillFrontierError("PACT baseline has duplicate canonical assignment names")
    meta = layer_config_metadata(payload)
    declared_serving = meta.get("tessera_serving_scope")
    if "tessera_serving_scope" in meta:
        _equal(declared_serving, _as_json(serving_scope), "PACT baseline declared serving scope")
    replay = meta.get("prefill_frontier_replay")
    if "prefill_frontier_replay" in meta:
        if not isinstance(replay, dict):
            raise PrefillFrontierError("PACT baseline replay must be an object")
        for key, value in (("table_identity", table_identity), ("scope", scope), ("regime_m", regime_m),
                           ("tensor_parallel", tensor_parallel)):
            if key in replay:
                _equal(replay[key], _as_json(value), f"PACT baseline declared replay {key}")
    if meta.get("schema") == PACT_V2_ASSIGNMENT_SCHEMA:
        raise PrefillFrontierError("a PACT v2 assignment does not bind a v1 baseline shape table")
    if meta.get("schema") == ASSIGNMENT_SCHEMA:
        for key, value in (("table_id", table_identity["table_id"]),
                           ("table_sha256", table_identity["sha256"])):
            if meta.get(key) != value:
                raise PrefillFrontierError(f"PACT baseline declared {key} differs")
        if meta.get("assignment_sha256") != identity_sha256(assignment):
            raise PrefillFrontierError("PACT baseline declared assignment digest differs")
    return assignment, {
        "assignment_path": str(path), "file_sha256": actual_sha256,
        "assignment_sha256": identity_sha256(assignment),
        "table_identity": _as_json(table_identity), "scope": _as_json(scope),
        "regime_m": int(regime_m), "tensor_parallel": int(tensor_parallel),
        "standing": "comparison_assignment_input; no served or native baseline timing claim",
    }
