"""Shared layer-config parsing helpers.

PrismaQuant writes allocator assignments in a few shapes: shorthand strings,
integer bit widths, and AutoRound-style dictionaries. Keep the production
parser in one place so export, recache, KL validation, and small tools cannot
silently disagree about the same recipe.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from .contract_checks import strict_json_loads
from .digests import DIRECT_UTF8_STRICT, is_sha256hex, text_sha256hex
from .recipe_names import recipe_owner_entries, strip_weight_leaf as strip_weight
from prismaquant.schemas import (
    LAYER_CONFIG_META_KEY, RECIPE_SERVING_FIELDS,
    refuse_retired_codebook_format,
    validate_assignment_metadata_location,
    validate_layer_config_payload,
)


BODY_ASSIGNMENT_BPP_SCOPE = "body_assignment_tensor_payload"
HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE = "body_and_head_assignment_tensor_payload"
RESOLVED_ASSIGNMENT_SCHEMA = "prismaquant.validated_resolved_assignment.v2"
VALIDATED_FRONTIER_ASSIGNMENT_SCHEMA = "prismaquant.validated_frontier_assignment.v1"
PACT_V2_ASSIGNMENT_SCHEMA = "prismaquant.pact_v2_assignment.v1"
PACT_V2_SERVED_VALIDATION_SCHEMA = "prismaquant.pact_v2_served_validation.v1"
SERVED_VALIDATION_KEY = "pact_v2_served_validation"
PACT_V2_RECEIPT_PIN = "served_validation_receipt_sha256"
_KL_SCOPE_FIELDS = ("kl_scope", "token_scope", "eval_protocol", "evaluation_protocol",
                    "measurement_protocol", "measurement_purpose")


def is_layer_config_meta_key(name: str) -> bool:
    return str(name) == LAYER_CONFIG_META_KEY


def layer_config_metadata(payload: Mapping) -> dict:
    """Return the reserved metadata block of a layer_config payload."""
    meta = payload.get(LAYER_CONFIG_META_KEY) if isinstance(payload, Mapping) else None
    return dict(meta) if isinstance(meta, Mapping) else {}


def require_bound_assignment_policy(row, resolved) -> None:
    for field in ("profile_pins", "ignore", "explicit_ignore", "allow_pinned", "measurement_inputs"):
        if field in row and row[field] != resolved.get(field):
            raise ValueError(f"Measured {field} is outside the verified assignment payload. Remeasure KL.")


def verified_resolved_assignment_payload(row: Mapping) -> Mapping:
    payload = row.get("resolved_assignment_payload")
    if not isinstance(payload, Mapping):
        raise ValueError("resolved measured assignment payload must be an object")
    if row.get("resolved_assignment_payload_sha256") != text_sha256hex(DIRECT_UTF8_STRICT.text(payload)):
        raise ValueError(
            "resolved measured assignment payload does not match the identity bound to its KL result"
        )
    require_bound_assignment_policy(row, payload)
    return payload


def kl_measurement_scope(receipt):
    calibration = receipt.get("calibration", {})
    if not isinstance(calibration, Mapping):
        raise ValueError("Invalid KL calibration header")
    scope = {key: calibration.get(key, receipt.get(key)) for key in _KL_SCOPE_FIELDS}
    if any(key in receipt and receipt[key] != value for key, value in scope.items()):
        raise ValueError("Conflicting KL measurement scope in receipt header")
    return scope


def row_matches_kl_scope(row, scope, evidence=None):
    if not isinstance(row, Mapping) or scope["kl_scope"] not in ("full_sequence", "last_token"):
        return False
    if evidence is None:
        evidence = row.get("measurement_inputs", {})
    return (isinstance(evidence, Mapping)
            and all(row.get(key) == value and evidence.get(key, value) == value
                    for key, value in scope.items()))


def require_common_kl_input_binding(rows, *, expected_draw=None, expected_scope=None):
    common = None
    digests = {}
    for inputs in rows:
        if expected_draw is not None and not (isinstance(expected_draw, str) and expected_draw):
            raise ValueError("Frontier row lacks a source and render binding for its calibration draw. Remeasure KL.")
        if (not isinstance(inputs, Mapping) or not isinstance(inputs.get("source_binding"), Mapping)
                or not is_sha256hex(inputs.get("cache_sha256"))
                or not isinstance(inputs.get("render_files"), list)):
            raise ValueError("Frontier row lacks a source and render binding. Remeasure KL.")
        draw = inputs.get("draw_digest")
        scope = inputs.get("kl_scope")
        if not isinstance(draw, str) or not draw or scope not in ("full_sequence", "last_token"):
            raise ValueError("Frontier row lacks a calibration draw and KL scope binding. Remeasure KL.")
        if expected_draw is not None and draw != expected_draw:
            raise ValueError("Frontier row lacks a source and render binding for its calibration draw. Remeasure KL.")
        if expected_scope is not None and any(inputs.get(key, value) != value for key, value in expected_scope.items()):
            raise ValueError("Frontier row differs from its measurement scope. Remeasure KL.")
        binding = (inputs["source_binding"], inputs["cache_sha256"], draw, scope, inputs.get("measurement_purpose"))
        if common is None:
            common = binding
        elif binding != common:
            raise ValueError(
                "Frontier comparison requires a common checkpoint binding, calibration draw, KL scope, "
                "and production cache digest. Remeasure KL.")
        for render in inputs["render_files"]:
            if (not isinstance(render, list) or len(render) != 3
                    or not all(isinstance(value, str) and value for value in render[:2])
                    or not is_sha256hex(render[2])):
                raise ValueError("Invalid frontier render binding. Remeasure KL.")
            unit, fmt, digest = render
            if digests.setdefault((unit, fmt), digest) != digest:
                raise ValueError(f"Conflicting disk render digests for {unit} at {fmt}. Remeasure KL.")


def quantizable_population_counts(population: Mapping) -> tuple[int, int]:
    blocks = (population.get(key) for key in ("body", "head")) if isinstance(population, Mapping) else (None, None)
    body, head = blocks
    body_count = body.get("params") if isinstance(body, Mapping) else None
    if type(body_count) is not int or body_count <= 0 or not isinstance(head, Mapping):
        raise ValueError("invalid quantizable population counts")
    if head.get("mode") == "fixed" and "params" not in head:
        head_count = 0
    else:
        head_count = head.get("params")
        if type(head_count) is not int or head_count <= 0 or head.get("mode") == "fixed":
            raise ValueError("invalid quantizable population counts")
    if "selectable" in population:
        selectable = population["selectable"]
        total = selectable.get("params") if isinstance(selectable, Mapping) else None
        if type(total) is not int or total != body_count + head_count:
            raise ValueError("inconsistent quantizable population counts")
    return body_count, head_count


def assignment_standing_fields(payload: Mapping) -> dict:
    fields = {k: payload[k] for k in ("research_only", "certifies_placement", "selection_status") if k in payload}
    if "prefill_frontier_replay" in payload:
        fields["prefill_frontier_replay"] = True
    schema = PACT_V2_SERVED_VALIDATION_SCHEMA if SERVED_VALIDATION_KEY in payload else payload.get("schema")
    if schema in (
        "prismaquant.pact_frontier.v2", PACT_V2_ASSIGNMENT_SCHEMA, PACT_V2_SERVED_VALIDATION_SCHEMA,
    ):
        fields["schema"] = schema
    if schema == PACT_V2_SERVED_VALIDATION_SCHEMA:
        receipt = payload.get(SERVED_VALIDATION_KEY)
        if isinstance(receipt, Mapping):
            fields[PACT_V2_RECEIPT_PIN] = receipt.get("receipt_sha256")
            fields["assignment_sha256"] = receipt.get("assignment_sha256")
        else:
            fields.update((k, payload[k]) for k in (PACT_V2_RECEIPT_PIN, "assignment_sha256") if k in payload)
    return fields


def assignment_standing(payload):
    """Yield each source's standing separately so a later input cannot override a refusal."""
    if not isinstance(payload, Mapping):
        return
    if fields := assignment_standing_fields(payload):
        yield fields
    for key in (LAYER_CONFIG_META_KEY, "assignment", "resolved_assignment_payload"):
        if key in payload:
            yield from assignment_standing(payload[key])
    if isinstance(payload.get("source_standing"), list):
        for source in payload["source_standing"]:
            yield from assignment_standing(source)


def read_layer_config_metadata(path: str | Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text())
    except Exception:
        return {}
    return layer_config_metadata(payload) if isinstance(payload, Mapping) else {}


def prefill_frontier_replay_claim(metadata: Mapping) -> dict:
    """Validate and carry an allocation's research standing into the build record.

    The marker survives on the shipcard, whose verifier cannot read the
    build-machine recipe. Missing/false stamps are errors, never defaults.
    A sweep's shorthand stub is not an exportable allocator config. Three
    allocations are research standing: a prefill-frontier or PACT-hull replay
    (its replay.v1 block, which a PACT vertex's also names the candidate
    generator and time claim inside), and a measured-runtime single solve (its
    own ``measured_runtime_search.research_only``). A PACT stamp with no replay
    block is refused: a hull vertex reaches a layer config only by replay.
    """
    if metadata.get("schema") in ("prismaquant.prefill_frontier.assignment.v1", PACT_V2_ASSIGNMENT_SCHEMA):
        raise ValueError("prefill frontier assignment stub requires replay before export")
    scope = metadata.get("fixed_resource_scope")
    replay = metadata.get("prefill_frontier_replay")
    selection = metadata.get("pact_selection")
    if selection is not None and "prefill_frontier_replay" not in metadata:
        raise ValueError("pact_selection requires the prefill_frontier_replay it selected")
    if "prefill_frontier_replay" not in metadata:
        if isinstance(scope, Mapping) and scope.get("scope") == "shape-only":
            raise ValueError("shape-only config requires prefill_frontier_replay provenance")
        if metadata.get("candidate_generator") is not None:
            # A PACT hull vertex (PQ #1584) reaches a layer config only by replay.
            raise ValueError("PACT hull config requires prefill_frontier_replay provenance")
        search = metadata.get("measured_runtime_search")
        if isinstance(search, Mapping) and search.get("research_only") is True:
            # A measured-runtime single solve stamps its research standing in
            # its own block; carry it, or the card would read as promotable.
            return {"research_only": True}
        return {}
    if not isinstance(replay, Mapping) or replay.get("schema") != "prismaquant.prefill_frontier.replay.v1":
        raise ValueError("prefill_frontier_replay requires replay.v1 provenance")
    for key, required in (("research_only", True), ("certifies_placement", False)):
        if metadata.get(key) is not required:
            raise ValueError(f"prefill frontier replay requires {key}={required}")
    claim = {"prefill_frontier_replay": dict(replay), "research_only": True,
             "certifies_placement": False}
    if selection is not None:
        claim["pact_selection"] = _pact_selection_claim(selection, replay)
    elif replay.get("pact_selection_sha256") is not None:
        raise ValueError("replay names a pact_selection_sha256 but no pact_selection is carried")
    return claim


def _pact_selection_claim(selection, replay: Mapping) -> dict:
    """Validate a PACT selection record against the replay it selected (PQ #1585).

    The record is valid on its own terms (identity hash, picks on the roster,
    the materiality verdict reproduced), belongs to the replay's regime and
    table, names the replay's vertex on its roster, and is the record the
    replay's ``pact_selection_sha256`` names. Anything else is refused: a card
    that carries a different roster than the one its allocation came from
    would present a pick nobody made.
    """
    from .pact_selection import PactSelectionError, validate_pact_selection

    if not isinstance(selection, Mapping):
        raise ValueError("pact_selection must be a mapping")
    try:
        validate_pact_selection(selection)
    except PactSelectionError as exc:
        raise ValueError(f"pact_selection is not a valid selection record: {exc}") from exc
    if selection.get("identity_sha256") != replay.get("pact_selection_sha256"):
        raise ValueError("pact_selection identity differs from the replay's pact_selection_sha256")
    for key in ("regime_m", "table_identity"):
        if selection.get(key) != replay.get(key):
            raise ValueError(f"pact_selection {key} differs from the replay's {key}")
    roster = {p.get("assignment_sha256") for p in selection.get("roster", ())}
    if replay.get("assignment_sha256") not in roster:
        raise ValueError("replay assignment_sha256 is not on the pact_selection roster")
    return dict(selection)


# GGUF k-quant + IQ lane (llama.cpp / vLLM-GGUF serving). Kept as an explicit
# literal so this module stays torch-free; pinned to gguf_formats.GGUF_BLOCK_BYTES
# by test_gguf_formats.test_layer_config_gguf_names_stay_in_sync.
_GGUF_FORMAT_NAMES = frozenset(
    {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
     "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"}
)

#: Recipe ``data_type`` spellings of the retired codebook lane (archived
#: 2026-09-25, #1304); ``schemas.refuse_retired_codebook_format`` refuses them.
_RETIRED_CODEBOOK_DATA_TYPES = {"nvfp4_cb": "NVFP4_CB_K", "fp8_cb": "FP8_CB_K"}

# Checkpoint ``quantization_config.scale_fmt`` spellings that mean a one-byte
# UE8M0 block exponent. See ``source_read_plan.check_mxfp4_scale_fmt`` for decode.
_UE8M0_SCALE_FMTS = frozenset({"ue8m0", "e8m0"})

#: Shape of a Tessera rung name. The authority for a rung's *legality* is
#: ``tessera_formats.parse_tessera_format_name``; this is only the shape test
#: that keeps a malformed recipe out of a torch-free parser, and it is
#: deliberately the same anchored family/arity/rung grammar.
_TESSERA_FORMAT_NAME = re.compile(r"^TESSERA_[A-Z0-9]+_K\d+_R\d+$")


def canonicalize_format(entry: dict | str | int) -> str:
    """Map a layer-config entry to an export/runtime format name.

    This parser is runtime-neutral: research formats such as E5M2 are
    canonicalized here, then serving/export profiles decide whether they are
    legal for a concrete backend.
    """
    if isinstance(entry, dict):
        dt = entry.get("data_type")
        bits = int(entry.get("bits", 0))
        if dt == "gguf":
            gguf_type = str(entry.get("gguf_type", "")).upper()
            if gguf_type not in _GGUF_FORMAT_NAMES:
                raise ValueError(f"unsupported gguf scheme: {entry!r}")
            return gguf_type
        if dt in _RETIRED_CODEBOOK_DATA_TYPES:
            refuse_retired_codebook_format(
                f"{_RETIRED_CODEBOOK_DATA_TYPES[dt]}{int(entry.get('cb_k', 0))}"
            )
        if dt == "tessera":
            # A Tessera rung is a point on a continuous rate axis, not a
            # scheme: thousands of rungs per shape across four families, and
            # family plus the 1/256-bpp rung is the whole identity. So the
            # entry records the NAME rather than fields this module would have
            # to recompose -- recomposing it would put a second copy of
            # ``tessera_formats``'s grammar in a deliberately torch-free
            # parser, and a second copy of a grammar is a drift bug waiting
            # for a family to be added. The name is validated for shape here
            # and for legality by ``get_format`` (which parses the rung and
            # refuses an illegal one); this module stays a mapper.
            name = str(entry.get("tessera_format", ""))
            from .activation_operators import base_rate_format, is_mcw1_format
            if not _TESSERA_FORMAT_NAME.fullmatch(base_rate_format(name)) or is_mcw1_format(name):
                raise ValueError(f"unsupported tessera scheme: {entry!r}")
            if "activation_contract" in entry and not isinstance(entry["activation_contract"], str):
                raise ValueError(f"invalid activation_contract for {name}")
            if "@" in name or "activation_contract" in entry:
                from .activation_operators import candidate_format

                return candidate_format(name, entry.get("activation_contract"))
            return name
        if dt == "nv_fp" and bits == 4:
            return "NVFP4"
        if dt == "mx_fp" and bits == 4:
            return "MXFP4"
        if dt == "fp4_e2m1" and bits == 4:
            # MXFP4_SOURCE — the byte-verbatim OCP-MX passthrough, named by
            # its ELEMENT dtype rather than by ``mx_fp`` precisely so it does
            # not collide with MXFP4 (the rung this pipeline would re-encode
            # itself). The distinction is not cosmetic: MXFP4 is a format the
            # exporter produces, MXFP4_SOURCE is a claim that the checkpoint
            # already ships these exact bytes and the exporter must copy them.
            # group_size is part of the claim (OCP-MX blocks are 32), so a
            # different one is a different contract, not a variant.
            group_size = int(entry.get("group_size", 0))
            if group_size != 32:
                raise ValueError(
                    "MXFP4_SOURCE is the OCP-MX group-of-32 passthrough; "
                    f"got group_size={group_size} in {entry!r}"
                )
            return "MXFP4_SOURCE"
        if dt == "mx_fp" and bits == 8:
            elt = str(entry.get("weight_element_dtype", "fp8_e4m3")).lower()
            if elt == "fp8_e5m2":
                return "MXFP8_E5M2"
            return "MXFP8_E4M3"
        if dt in ("float", "bfloat16") and bits in (16, 0):
            return "BF16"
        if dt == "fp8_e4m3" and bits == 8:
            group_size = int(entry.get("group_size", 0))
            if group_size == 128:
                # Same E4M3 element grid and same 128x128 block, but the SCALE
                # PLANE differs and that is the whole on-disk contract: a
                # one-byte UE8M0 exponent (DeepSeek-V3.1/V4) is not the FP32
                # weight_scale_inv plane FP8_SOURCE names, and the exporter
                # widens the latter to FP32 on write. Reading them as one
                # format would ship 4x the scale bytes in a layout the
                # checkpoint's own loader does not expect.
                if str(entry.get("scale_fmt", "")).lower() in _UE8M0_SCALE_FMTS:
                    return "FP8_BLOCK_UE8M0_SOURCE"
                return "FP8_SOURCE"
            if group_size == 32:
                # Same split as the group-128 case immediately above, one
                # granularity down: an explicit UE8M0 scale_fmt names the
                # Gridbook-native rung whose scale plane is float8_e8m0fnu and
                # whose encoder is the saturating-ceil rule, NOT the stock
                # compressed-tensors MXFP8 scheme (uint8 scales, OCP rule).
                # Absent scale_fmt keeps the historical reading.
                if str(entry.get("scale_fmt", "")).lower() in _UE8M0_SCALE_FMTS:
                    return "MXFP8_UE8M0_G32"
                return "MXFP8_E4M3"
            if group_size in (0, -1):
                return "FP8_E4M3"
            return "MXFP8_E4M3"
        if dt == "fp8_e5m2" and bits == 8:
            return "FP8_E5M2"
        raise ValueError(f"unsupported scheme: {entry!r}")
    if isinstance(entry, str):
        value = entry.lower()
        base, separator, operator = entry.partition("@")
        from .activation_operators import base_rate_format, is_mcw1_format, parse_mcw1_format
        if is_mcw1_format(entry.upper()):  # an E8 lookup body: the strict MCW1 grammar, never a scheme
            parse_mcw1_format(entry.upper())
            return entry.upper()
        if _TESSERA_FORMAT_NAME.fullmatch(base_rate_format(base.upper())):
            if separator:
                return canonicalize_format({"data_type": "tessera", "tessera_format": base.upper(),
                                            "activation_contract": operator})
            return base.upper()
        if value.upper() in _GGUF_FORMAT_NAMES:
            return value.upper()
        refuse_retired_codebook_format(value)
        if value in ("nvfp4", "fp4", "4"):
            return "NVFP4"
        if value in ("mxfp4_source", "mx_fp4_source"):
            # Checked BEFORE the plain MXFP4 spellings: a substring-free
            # equality test would still pass either way, but keeping the
            # narrower claim first documents that the two are different
            # contracts rather than aliases.
            return "MXFP4_SOURCE"
        if value in ("mxfp4", "mx_fp4"):
            return "MXFP4"
        if value in ("mxfp8_ue8m0_g32", "mxfp8_ue8m0"):
            # Checked BEFORE the plain MXFP8 spellings, same reason as
            # MXFP4_SOURCE above: two different on-disk contracts, and the
            # narrower claim reads first so the pair is obviously deliberate.
            return "MXFP8_UE8M0_G32"
        if value in ("mxfp8", "mxfp8_e4m3"):
            return "MXFP8_E4M3"
        if value in ("fp8_block_ue8m0_source", "fp8_block_ue8m0"):
            return "FP8_BLOCK_UE8M0_SOURCE"
        if value in ("fp8_source", "fp8_block_source"):
            return "FP8_SOURCE"
        if value in ("fp8", "fp8_dynamic", "fp8_e4m3", "fp8_e4m3fn", "8"):
            return "FP8_E4M3"
        if value in ("mxfp8_e5m2", "mx_fp8_e5m2"):
            return "MXFP8_E5M2"
        if value in ("fp8_e5m2", "fp8_e5m2fn"):
            return "FP8_E5M2"
        if value in ("bf16", "bfloat16", "16"):
            return "BF16"
        if value == "bf16_host":  # the raw input embedding in pinned host RAM (activation_operators.HOST_BF16_FORMAT)
            return "BF16_HOST"
        if value == "passthrough":
            return "PASSTHROUGH"
        raise ValueError(f"unsupported format string: {entry!r}")
    if isinstance(entry, int):
        if entry <= 4:
            return "NVFP4"
        if entry <= 8:
            return "FP8_E4M3"
        return "BF16"
    raise ValueError(f"unsupported scheme: {entry!r}")


# pact_embedding.EMBEDDING_OWNERS, restated here so layer_config keeps its import surface; test_pact_campaign pins them equal.
EMBEDDING_LOOKUP_OWNERS = ("model.embed_tokens", "model.language_model.embed_tokens", "embed")


def require_embedding_owner_for_host_format(name: str, fmt: str) -> str:
    """A host lookup and an MCW1 body are input embedding formats only (Tessera WIRE.md D6)."""
    from .activation_operators import is_mcw1_format

    if (fmt == "BF16_HOST" or is_mcw1_format(fmt)) and name not in EMBEDDING_LOOKUP_OWNERS:
        raise ValueError(f"{fmt} is not an input embedding at {name}")
    return fmt


def canonicalize_assignment(raw: Mapping, profile=None) -> dict[str, str]:
    return recipe_owner_entries({
        name: require_embedding_owner_for_host_format(name, canonicalize_format(entry))
        for name, entry in raw.items()
        if not is_layer_config_meta_key(name)
    }, profile, where="layer config")


def load_assignment(path: str | Path) -> dict[str, str]:
    """Read a flat layer config or a Pareto v2 assignment envelope."""
    return canonicalize_assignment(layer_config_entries(read_layer_config_json(path), where=str(path)))


def read_layer_config_json(path: str | Path):
    return strict_json_loads(Path(path).read_text(), duplicate=lambda key: ValueError(f"duplicate JSON key {key!r}"))


def layer_config_entries(payload, *, where: str) -> Mapping:
    if isinstance(payload, Mapping):
        validate_assignment_metadata_location(payload, where)
        if payload.get("schema") in ("prismaquant.allocator.pareto_assignment.v2",
                                     VALIDATED_FRONTIER_ASSIGNMENT_SCHEMA):
            payload = payload.get("assignment")
        else:
            payload = {key: value for key, value in payload.items() if key not in RECIPE_SERVING_FIELDS}
    return validate_layer_config_payload(payload, where)
