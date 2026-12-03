"""Seal collection envelopes and verify their references and payloads."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

from .cost_stage_checkpoint import canonical_json, canonical_json_sha256
from .digests import is_sha256hex
from .schemas import SchemaValidationError, strict_json_loads

REFERENCE_SCHEMA = "prismaquant.artifact_collection.reference.v1"
LEGACY_AUDIT_SCHEMA = "prismaquant.artifact_collection.legacy_export_audit.v1"


class ArtifactCollectionError(SchemaValidationError):
    """Raised when an artifact-collection object is not exact and self-bound."""

    __module__ = "prismaquant.artifact_collection"  # Public exception name in receipts and pickles.


def reject_record(where: str, message: str) -> None:
    raise ArtifactCollectionError(f"{where}: {message}")


def record_mapping(value: object, *, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        reject_record(where, "expected a JSON object")
    return value


def _exact_keys(
    value: Mapping[str, object],
    expected: set[str] | frozenset[str],
    *,
    where: str,
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        reject_record(where, f"field set differs (missing={missing}, extra={extra})")


def _text(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        reject_record(where, "expected a nonempty string")
    return value


def record_sha256(value: object, *, where: str) -> str:
    if not is_sha256hex(value):
        reject_record(where, "expected a lowercase SHA-256 digest")
    return value


def _nonnegative_int(value: object, *, where: str, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        reject_record(where, "expected an integer")
    if value < (1 if positive else 0):
        qualifier = "positive" if positive else "non-negative"
        reject_record(where, f"expected a {qualifier} integer")
    return value


def _canonical_object(value: object, *, where: str, nonempty: bool = True) -> dict[str, object]:
    value = record_mapping(value, where=where)
    try:
        canonical = canonical_json(value, where=where)
    except ValueError as exc:
        raise ArtifactCollectionError(f"{where}: not finite canonical JSON data") from exc
    if not isinstance(canonical, dict):  # Mapping canonicalizes to a dict.
        reject_record(where, "expected an object after canonicalization")
    if nonempty and not canonical:
        reject_record(where, "object must not be empty")
    return canonical


def _validate_locators(value: object, *, where: str) -> dict[str, list[str]]:
    mapping = record_mapping(value, where=where)
    result: dict[str, list[str]] = {}
    for subject_id, raw_locations in mapping.items():
        record_sha256(subject_id, where=f"{where} key")
        if isinstance(raw_locations, (str, bytes)) or not isinstance(raw_locations, Sequence):
            reject_record(f"{where}.{subject_id}", "expected an array of locator strings")
        locations = [
            _text(item, where=f"{where}.{subject_id}[{index}]")
            for index, item in enumerate(raw_locations)
        ]
        if locations != sorted(set(locations)):
            reject_record(f"{where}.{subject_id}", "must be sorted and contain no duplicates")
        result[subject_id] = locations
    return dict(sorted(result.items()))


def seal_collection_envelope(
    schema: str,
    payload: Mapping[str, object],
    *,
    locators: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, object]:
    """Return a canonical semantic envelope.

    Locators are deliberately advisory: they are validated and serialized but
    excluded from ``payload_sha256``.  The referenced bytes remain protected by
    each reference's content digest.
    """
    schema = _text(schema, where="schema")
    canonical_payload = _canonical_object(payload, where=f"{schema}.payload")
    record: dict[str, object] = {
        "schema": schema,
        "payload": canonical_payload,
        "payload_sha256": canonical_json_sha256(
            canonical_payload, where=f"{schema}.payload"
        ),
    }
    if locators is not None:
        record["locators"] = _validate_locators(locators, where=f"{schema}.locators")
    return record


def _reject_reference_equivocation(
    value: object,
    *,
    where: str,
    subjects: dict[tuple[str, str], tuple[str, int]] | None = None,
) -> None:
    """Reject one semantic subject resolving to multiple portable contents."""
    if subjects is None:
        subjects = {}
    if isinstance(value, Mapping):
        if value.get("schema") == REFERENCE_SCHEMA:
            reference = _validate_reference(value, where=where)
            subject = (
                str(reference["subject_schema"]),
                str(reference["subject_id"]),
            )
            content = record_mapping(reference["content"], where=f"{where}.content")
            physical = (str(content["sha256"]), int(content["size_bytes"]))
            prior = subjects.get(subject)
            if prior is not None and prior != physical:
                reject_record(where, f"semantic reference equivocation for {subject}")
            subjects[subject] = physical
            return
        for key, child in value.items():
            _reject_reference_equivocation(
                child, where=f"{where}.{key}", subjects=subjects
            )
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            _reject_reference_equivocation(
                child, where=f"{where}[{index}]", subjects=subjects
            )


def verify_envelope(
    record: Mapping[str, object], validators: Mapping[str, Callable[[Mapping[str, object]], None]],
) -> dict[str, object]:
    """Verify the strict envelope and any recognized payload schema."""
    value = record_mapping(record, where="record")
    allowed = {"schema", "payload", "payload_sha256"}
    if "locators" in value:
        allowed.add("locators")
    _exact_keys(value, allowed, where="record")
    schema = _text(value["schema"], where="record.schema")
    payload = _canonical_object(value["payload"], where="record.payload")
    observed = record_sha256(value["payload_sha256"], where="record.payload_sha256")
    expected = canonical_json_sha256(payload, where="record.payload")
    if observed != expected:
        reject_record("record.payload_sha256", f"differs (stored={observed}, computed={expected})")
    canonical_record: dict[str, object] = {"schema": schema, "payload": payload, "payload_sha256": observed}
    if "locators" in value:
        canonical_record["locators"] = _validate_locators(value["locators"], where="record.locators")
    _reject_reference_equivocation(payload, where="record.payload")
    validator = validators.get(schema)
    if validator is not None:
        validator(payload)
    return canonical_record


_strict_json = partial(
    strict_json_loads,
    duplicate=lambda key: ArtifactCollectionError(f"JSON: duplicate member {key!r}"),
    constant=lambda item: ArtifactCollectionError(f"JSON: non-finite value {item}"),
)


def make_reference(
    *,
    subject_schema: str,
    subject_id: str,
    content_sha256: str,
    size_bytes: int,
) -> dict[str, object]:
    reference: dict[str, object] = {
        "schema": REFERENCE_SCHEMA,
        "subject_schema": _text(subject_schema, where="reference.subject_schema"),
        "subject_id": record_sha256(subject_id, where="reference.subject_id"),
        "content": {
            "sha256": record_sha256(content_sha256, where="reference.content.sha256"),
            "size_bytes": _nonnegative_int(
                size_bytes, where="reference.content.size_bytes"
            ),
        },
    }
    _validate_reference(reference, where="reference")
    return reference


def _validate_reference(value: object, *, where: str) -> dict[str, object]:
    reference = record_mapping(value, where=where)
    _exact_keys(
        reference,
        {"schema", "subject_schema", "subject_id", "content"},
        where=where,
    )
    if reference["schema"] != REFERENCE_SCHEMA:
        reject_record(f"{where}.schema", f"expected {REFERENCE_SCHEMA!r}")
    _text(reference["subject_schema"], where=f"{where}.subject_schema")
    record_sha256(reference["subject_id"], where=f"{where}.subject_id")
    content = record_mapping(reference["content"], where=f"{where}.content")
    _exact_keys(content, {"sha256", "size_bytes"}, where=f"{where}.content")
    record_sha256(content["sha256"], where=f"{where}.content.sha256")
    _nonnegative_int(content["size_bytes"], where=f"{where}.content.size_bytes")
    canonical = canonical_json(reference, where=where)
    assert isinstance(canonical, dict)
    return canonical
