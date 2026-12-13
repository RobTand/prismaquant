"""Strict, torch-free reader for PrismaQuant's Tessera serving-runtime pin.

Tessera serves ITSELF.  Since 2026-09-02 the Tessera repository ships its own
vLLM plugin -- package ``tessera.serving``, entry point
``tessera = "tessera.serving:register"`` under
``[project.entry-points."vllm.general_plugins"]``, registering
``quant_method = "tessera"`` -- so the runtime that reads Tessera bytes is
Tessera's, not Gridbook's.  This module re-exports the authoritative pin
constants, parser, and fail-closed gate from :mod:`.tessera_serving_pin_core`
and binds installed contract reads through :mod:`.tessera_contract_resource`.

Moving the pin is ONE reviewed change: edit
``prismaquant/tessera_runtime/tessera_serving_runtime_pin.json`` and the
constants in ``prismaquant/tessera_serving_pin_core.py`` together in one
commit.  :func:`require_pinned_tessera_runtime` refuses unless the pin is
resolved, equals the reviewed constants (including v3 split fields), and
matches the installed ``tessera/serving/runtime_contract.json`` SHA-256.
"""
from __future__ import annotations

from . import tessera_contract_resource
from . import tessera_serving_pin_core as _pin_core
from .tessera_serving_pin_core import (
    MATCH_BASENAME_FNMATCH,
    TESSERA_SERVING_PLUGIN_NAME,
    TESSERA_SERVING_QUANT_METHOD,
    TESSERA_SERVING_RESIDENCY_ENV,
    TESSERA_SERVING_RUNTIME_COMMIT_PENDING,
    TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA,
    TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING,
    TESSERA_SERVING_RUNTIME_PINNED_COMMIT,
    TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256,
    TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
    TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256,
    TESSERA_SERVING_RUNTIME_PINNED_VERSION,
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA,
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3,
    TESSERA_SERVING_RUNTIME_REPOSITORY,
    TESSERA_SERVING_RUNTIME_VERSION_PENDING,
    TesseraServingNativeExtension,
    TesseraServingNativeLibrary,
    TesseraServingOverrideLibrary,
    TesseraServingRuntimePin,
    TesseraServingRuntimePinError,
    _EXTENSION_PREFIX_RE,
    _FULL_COMMIT_RE,
    _MEMBERS_BY_SCHEMA,
    _NATIVE_EXTENSION_MEMBERS,
    _NATIVE_LIBRARY_MEMBERS,
    _NATIVE_LIBRARY_NAME_RE,
    _OPTIONAL_MEMBERS,
    _OVERRIDE_LIBRARY_MEMBERS,
    _REQUIRED_MEMBERS,
    _REQUIRED_MEMBERS_V3,
    _SHA256_RE,
    _VERSION_RE,
    _load_tracked_pin,
    library_matchers_overlap,
    load_tessera_serving_runtime_pin,
    native_extension_contract_row,
    native_library_identity_problem,
    parse_tessera_serving_runtime_pin,
    tessera_serving_runtime_pin_path,
)


def installed_tessera_contract_sha256() -> str:
    """SHA-256 of the ``runtime_contract.json`` the INSTALLED Tessera packages."""
    return _pin_core.installed_contract_sha256_for_pin(
        contract_path_fn=tessera_contract_resource.contract_resource_path
    )


def require_exact_tessera_runtime_pin(
    pin: TesseraServingRuntimePin,
    *,
    installed_contract_sha256: str,
) -> None:
    """Refuse anything that is not the exact pinned Tessera runtime."""
    _pin_core.require_exact_pin(
        pin,
        installed_contract_sha256=installed_contract_sha256,
        pinned_commit=TESSERA_SERVING_RUNTIME_PINNED_COMMIT,
        pinned_version=TESSERA_SERVING_RUNTIME_PINNED_VERSION,
        pinned_contract_sha256=TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256,
        pinned_producer_commit=TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
        pinned_serving_source_sha256=TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256,
    )


def require_pinned_tessera_runtime(
    pin: TesseraServingRuntimePin | None = None,
) -> None:
    """The live gate: the tracked pin against the installed contract's bytes."""
    if pin is None:
        pin = load_tessera_serving_runtime_pin()
    require_exact_tessera_runtime_pin(
        pin, installed_contract_sha256=installed_tessera_contract_sha256()
    )


_DEFAULT_LOAD_PIN = load_tessera_serving_runtime_pin


def pinned_serving_source_sha256() -> str | None:
    """The serving code digest the tracked pin names, or ``None`` (#1561)."""
    if load_tessera_serving_runtime_pin is _DEFAULT_LOAD_PIN:
        return _load_tracked_pin().serving_source_sha256
    return load_tessera_serving_runtime_pin().serving_source_sha256


__all__ = [
    "MATCH_BASENAME_FNMATCH",
    "TESSERA_SERVING_PLUGIN_NAME",
    "TESSERA_SERVING_QUANT_METHOD",
    "TESSERA_SERVING_RESIDENCY_ENV",
    "TESSERA_SERVING_RUNTIME_COMMIT_PENDING",
    "TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA",
    "TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING",
    "TESSERA_SERVING_RUNTIME_PINNED_COMMIT",
    "TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256",
    "TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT",
    "TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256",
    "TESSERA_SERVING_RUNTIME_PINNED_VERSION",
    "TESSERA_SERVING_RUNTIME_PIN_SCHEMA",
    "TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3",
    "TESSERA_SERVING_RUNTIME_REPOSITORY",
    "TESSERA_SERVING_RUNTIME_VERSION_PENDING",
    "TesseraServingNativeExtension",
    "TesseraServingRuntimePin",
    "TesseraServingRuntimePinError",
    "load_tessera_serving_runtime_pin",
    "parse_tessera_serving_runtime_pin",
    "pinned_serving_source_sha256",
    "installed_tessera_contract_sha256",
    "require_exact_tessera_runtime_pin",
    "require_pinned_tessera_runtime",
    "tessera_serving_runtime_pin_path",
]
