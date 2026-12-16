"""Authoritative Tessera serving-runtime pin constants, parser, and fail-closed gate.

``prismaquant.tessera_serving_runtime_pin`` re-exports this module's public
surface alongside its ``tessera_contract_resource`` adapter. Keeping the pin
constants and exact three-conjunct gate in this ``contract_checks`` and
``digests`` leaf lets standalone witness consumers (``served_task_witness_core``
-> ``task_suite`` / ``quality_replay``) enforce the identical reviewed constants
and contract digest check without growing existing module fanout.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import fnmatch
from functools import lru_cache
from importlib import resources
import json
from pathlib import Path
import re
from typing import Any

from .contract_checks import unique_json_object
from .digests import bytes_sha256hex


TESSERA_SERVING_RUNTIME_PIN_SCHEMA = (
    "prismaquant.tessera_serving_runtime_pin.v2"
)
TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3 = (
    "prismaquant.tessera_serving_runtime_pin.v3"
)
TESSERA_SERVING_RUNTIME_REPOSITORY = (
    "https://github.com/RobTand/tessera.git"
)
TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA = "tessera.runtime-contract.v1"

TESSERA_SERVING_RUNTIME_COMMIT_PENDING = "PENDING_TESSERA_RELEASE_COMMIT"
TESSERA_SERVING_RUNTIME_VERSION_PENDING = "PENDING_TESSERA_RELEASE_VERSION"
TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING = "PENDING_TESSERA_CONTRACT_SHA256"

# The one reviewed copy of the pinned Tessera serving runtime constants.
# Re-exported by prismaquant.tessera_serving_runtime_pin; moving the pin edits
# prismaquant/tessera_runtime/tessera_serving_runtime_pin.json and these
# constants together in one reviewed commit.
# Contract v89 at fd7b0af2d198 adds 8 eager Qwen4 cells for the v91 RC image with Tessera 83b282dd4abb.
TESSERA_SERVING_RUNTIME_PINNED_COMMIT = (
    "fd7b0af2d198846d243c71414a763b6dd2ebd17e"
)
TESSERA_SERVING_RUNTIME_PINNED_VERSION = "1.89.0"
TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256 = (
    "30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef"
)
TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT = (
    "fd7b0af2d198846d243c71414a763b6dd2ebd17e"
)
TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256: str | None = None

TESSERA_SERVING_PLUGIN_NAME = "tessera"
TESSERA_SERVING_QUANT_METHOD = "tessera"
MATCH_BASENAME_FNMATCH = "basename_fnmatch"
TESSERA_SERVING_RESIDENCY_ENV = "TESSERA_SERVE_MODE"

_REQUIRED_MEMBERS = {
    "schema",
    "repository",
    "commit",
    "version",
    "version_is_release",
    "contract_sha256",
    "runtime_contract_schema",
    "plugin_entry_point",
    "serving_residency_env",
    "serving_native_extensions",
}
_REQUIRED_MEMBERS_V3 = (_REQUIRED_MEMBERS - {"commit"}) | {
    "producer_commit",
    "serving_commit",
    "serving_source_sha256",
}
_MEMBERS_BY_SCHEMA = {
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA: _REQUIRED_MEMBERS,
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3: _REQUIRED_MEMBERS_V3,
}
_OPTIONAL_MEMBERS = frozenset({
    "serving_stock_override_libraries",
    "serving_native_libraries",
})
_OVERRIDE_LIBRARY_MEMBERS = frozenset({
    "module_name_prefix",
    "filename_glob",
    "match",
})
_NATIVE_LIBRARY_MEMBERS = frozenset({
    "name",
    "filename_glob",
    "match",
    "abi_version",
    "sha256",
    "when_unavailable",
})
_ARCHITECTURE_RE = re.compile(r"[a-z0-9_]+")
_NATIVE_LIBRARY_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_FULL_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_VERSION_RE = re.compile(r"[0-9]+(?:[.][0-9]+)*(?:[A-Za-z0-9.+-]*)?")
_NATIVE_EXTENSION_MEMBERS = {
    "module_name_prefix",
    "filename_glob",
    "match",
    "when_unavailable",
}
_EXTENSION_PREFIX_RE = re.compile(r"[a-z][a-z0-9_]*")


class TesseraServingRuntimePinError(ValueError):
    """The Tessera serving pin is missing, pending, or malformed."""


def _split_fnmatch_atoms(pattern: str) -> tuple[str, ...]:
    """Split an fnmatch pattern into '*' or single-character fnmatch atoms."""
    atoms: list[str] = []
    idx, limit = 0, len(pattern)
    while idx < limit:
        char = pattern[idx]
        if char == "*":
            if not atoms or atoms[-1] != "*":
                atoms.append("*")
            idx += 1
        elif char == "[":
            end = idx + 1
            if end < limit and pattern[end] == "!":
                end += 1
            if end < limit and pattern[end] == "]":
                end += 1
            while end < limit and pattern[end] != "]":
                end += 1
            if end >= limit:
                atoms.append("[")
                idx += 1
            else:
                atoms.append(pattern[idx:end + 1])
                idx = end + 1
        else:
            atoms.append(char)
            idx += 1
    return tuple(atoms)


@lru_cache(maxsize=4096)
def _globs_overlap(glob_a: str, glob_b: str) -> bool:
    atoms_a = _split_fnmatch_atoms(glob_a)
    atoms_b = _split_fnmatch_atoms(glob_b)
    # Endpoint-closure alphabet over Linux basename codepoints U = [1..0x10FFFF] \ {'/'}:
    # every non-empty equivalence class of any Boolean combination of intervals whose
    # endpoints appear in glob_a or glob_b contains at least one point in `codes`.
    codes = {1, 46, 48, 0x10FFFF}
    for char in glob_a + glob_b:
        cp = ord(char)
        for pt in (cp - 1, cp, cp + 1):
            if 1 <= pt <= 0x10FFFF and pt != 47:
                codes.add(pt)
    alphabet = tuple(chr(pt) for pt in sorted(codes))

    def _mask(atom: str) -> int | None:
        if atom == "*":
            return None
        bits = 0
        for bit_idx, ch in enumerate(alphabet):
            if fnmatch.fnmatchcase(ch, atom):
                bits |= 1 << bit_idx
        return bits

    masks_a = tuple(_mask(atom) for atom in atoms_a)
    masks_b = tuple(_mask(atom) for atom in atoms_b)
    len_a, len_b = len(masks_a), len(masks_b)
    visited = {(0, 0)}
    frontier = [(0, 0)]
    while frontier:
        pos_a, pos_b = frontier.pop()
        if pos_a == len_a and pos_b == len_b:
            return True
        star_a = pos_a < len_a and masks_a[pos_a] is None
        star_b = pos_b < len_b and masks_b[pos_b] is None
        candidates: list[tuple[int, int]] = []
        if star_a:
            candidates.append((pos_a + 1, pos_b))
            if pos_b < len_b and (star_b or masks_b[pos_b]):
                candidates.append((pos_a, pos_b + 1))
        if star_b:
            candidates.append((pos_a, pos_b + 1))
            if pos_a < len_a and (star_a or masks_a[pos_a]):
                candidates.append((pos_a + 1, pos_b))
        if (pos_a < len_a and pos_b < len_b and not star_a and not star_b
                and (masks_a[pos_a] & masks_b[pos_b])):
            candidates.append((pos_a + 1, pos_b + 1))
        for nxt in candidates:
            if nxt not in visited:
                visited.add(nxt)
                frontier.append(nxt)
    return False


def library_matchers_overlap(
    prefix_a: str, glob_a: str, prefix_b: str, glob_b: str,
) -> bool:
    """Exact decidable check: True iff any basename matches both fnmatch globs."""
    del prefix_a, prefix_b
    return (
        _globs_overlap(glob_a, glob_b)
        if glob_a <= glob_b
        else _globs_overlap(glob_b, glob_a)
    )


def native_extension_contract_row(row) -> dict:
    """One native-extension row as the contract spells it (PQ #1302)."""
    return {
        "module_name_prefix": row.module_name_prefix,
        "filename_glob": row.filename_glob,
        "match": row.match,
        "when_unavailable": {
            mode: {"status": behaviour["status"],
                   "decoder": behaviour["decoder"]}
            for mode, behaviour in sorted(row.when_unavailable.items())
        },
    }


@dataclass(frozen=True)
class TesseraServingNativeExtension:
    """One row of the runtime's ``native_extensions`` table, transcribed."""

    module_name_prefix: str
    filename_glob: str
    match: str
    when_unavailable: Mapping[str, Mapping[str, str | None]]

    as_contract_row = native_extension_contract_row


@dataclass(frozen=True)
class TesseraServingOverrideLibrary:
    """One stock activation override library matcher transcribed from the contract."""

    module_name_prefix: str
    filename_glob: str
    match: str

    def as_contract_row(self) -> dict[str, str]:
        return {
            "module_name_prefix": self.module_name_prefix,
            "filename_glob": self.filename_glob,
            "match": self.match,
        }


def native_library_identity_problem(abi_version: Any, sha256: Any) -> str | None:
    """Why a native library's published ABI version or per-architecture digests are malformed."""
    if type(abi_version) is not int or abi_version < 1:
        return f"abi_version must be a positive integer, got {abi_version!r}"
    if not (isinstance(sha256, Mapping) and sha256 and all(
            isinstance(arch, str) and _ARCHITECTURE_RE.fullmatch(arch)
            and isinstance(digest, str) and _SHA256_RE.fullmatch(digest)
            for arch, digest in sha256.items())):
        return f"sha256 must map each architecture to a lowercase SHA-256, got {sha256!r}"
    return None


@dataclass(frozen=True)
class TesseraServingNativeLibrary:
    """One pinned native shared-library matcher transcribed from contract ``native_libraries`` (v84)."""

    name: str
    filename_glob: str
    match: str
    #: The contract's published library ABI and per-architecture digests (#6050).
    #: They are what the runtime says it ships, not a digest of a mapped library.
    abi_version: int
    sha256: Mapping[str, str]
    when_unavailable: Mapping[str, str | None]

    def as_contract_row(self) -> dict:
        return {
            "name": self.name,
            "filename_glob": self.filename_glob,
            "match": self.match,
            "abi_version": self.abi_version,
            "sha256": dict(self.sha256),
            "when_unavailable": {
                "status": self.when_unavailable["status"],
                "decoder": self.when_unavailable["decoder"],
            },
        }


@dataclass(frozen=True)
class TesseraServingRuntimePin:
    schema: str
    repository: str
    commit: str
    version: str
    version_is_release: bool
    contract_sha256: str
    runtime_contract_schema: str
    plugin_entry_point: str
    serving_residency_env: str
    serving_native_extensions: tuple[TesseraServingNativeExtension, ...]
    producer_commit: str = ""
    serving_source_sha256: str | None = None
    serving_stock_override_libraries: tuple[
        TesseraServingOverrideLibrary, ...
    ] = ()

    #: Pinned native cdylibs published under ``native_libraries[]`` (contract v84,
    #: e.g. ``tessera-wire-rs.so`` mapped via sealed memfd) so ``serve_fingerprint``
    #: distinguishes Rust-backed serves from Python-reference serves.
    serving_native_libraries: tuple[TesseraServingNativeLibrary, ...] = ()

    @property
    def serving_commit(self) -> str:
        """The Tessera the serve installs: v2's ``commit``, v3's ``serving_commit``."""
        return self.commit

    def native_extension_rows(self) -> list[dict]:
        """Every row as the contract spells it, in the pin's order."""
        return [ext.as_contract_row() for ext in self.serving_native_extensions]

    def stock_override_library_rows(self) -> list[dict[str, str]]:
        """Every stock kernel/activation override library matcher, in pin order."""
        return [lib.as_contract_row()
                for lib in self.serving_stock_override_libraries]

    def native_library_rows(self) -> list[dict]:
        """Every pinned native library matcher, in pin order."""
        return [lib.as_contract_row() for lib in self.serving_native_libraries]

    @property
    def commit_is_resolved(self) -> bool:
        return _FULL_COMMIT_RE.fullmatch(self.commit) is not None

    @property
    def version_is_resolved(self) -> bool:
        return (self.version != TESSERA_SERVING_RUNTIME_VERSION_PENDING
                and _VERSION_RE.fullmatch(self.version) is not None)

    @property
    def contract_sha256_is_resolved(self) -> bool:
        return _SHA256_RE.fullmatch(self.contract_sha256) is not None


def parse_tessera_serving_runtime_pin(
    payload: Mapping[str, Any],
    *,
    where: str = "tessera_serving_runtime_pin.json",
) -> TesseraServingRuntimePin:
    """Structural read of a pin payload. Accepts the PENDING sentinels."""
    schema = payload.get("schema") if isinstance(payload, Mapping) else None
    members = (_MEMBERS_BY_SCHEMA.get(schema, _REQUIRED_MEMBERS)
               if isinstance(schema, str) else _REQUIRED_MEMBERS)
    if (not isinstance(payload, Mapping)
            or not (members <= set(payload) <= (members | _OPTIONAL_MEMBERS))):
        observed = sorted(payload) if isinstance(payload, Mapping) else []
        raise TesseraServingRuntimePinError(
            f"{where}: expected exactly {sorted(members)}, "
            f"got {observed}"
        )
    if not isinstance(schema, str) or schema not in _MEMBERS_BY_SCHEMA:
        raise TesseraServingRuntimePinError(
            f"{where}: unsupported schema {payload['schema']!r}"
        )
    if payload["repository"] != TESSERA_SERVING_RUNTIME_REPOSITORY:
        raise TesseraServingRuntimePinError(
            f"{where}: repository differs from the reviewed Tessera origin"
        )
    serving_source_sha256: str | None = None
    if schema == TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        for member in ("producer_commit", "serving_commit"):
            value = payload[member]
            if not isinstance(value, str) or _FULL_COMMIT_RE.fullmatch(value) is None:
                raise TesseraServingRuntimePinError(
                    f"{where}: {member} must be a full lowercase Git SHA, "
                    f"got {value!r}"
                )
        serving_source_sha256 = payload["serving_source_sha256"]
        if (not isinstance(serving_source_sha256, str)
                or _SHA256_RE.fullmatch(serving_source_sha256) is None):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_source_sha256 must be 64 lowercase hex "
                "digits (tessera.serving.source_identity.serving_source_sha256 "
                f"of serving_commit), got {serving_source_sha256!r}"
            )
        if _SHA256_RE.fullmatch(str(payload["contract_sha256"])) is None:
            raise TesseraServingRuntimePinError(
                f"{where}: a v3 pin names exact code, so contract_sha256 must "
                "be 64 lowercase hex digits and not a pending sentinel"
            )
        if _VERSION_RE.fullmatch(str(payload["version"])) is None:
            raise TesseraServingRuntimePinError(
                f"{where}: a v3 pin names exact code, so version must be a "
                "release version and not a pending sentinel"
            )
        commit = payload["serving_commit"]
        producer_commit = payload["producer_commit"]
    else:
        commit = payload["commit"]
        producer_commit = commit
    if not isinstance(commit, str) or (
        _FULL_COMMIT_RE.fullmatch(commit) is None
        and commit != TESSERA_SERVING_RUNTIME_COMMIT_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: commit must be a full lowercase SHA or the exact "
            f"pending sentinel {TESSERA_SERVING_RUNTIME_COMMIT_PENDING!r}"
        )
    version = payload["version"]
    if not isinstance(version, str) or (
        _VERSION_RE.fullmatch(version) is None
        and version != TESSERA_SERVING_RUNTIME_VERSION_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: version must be a release version or the exact "
            f"pending sentinel {TESSERA_SERVING_RUNTIME_VERSION_PENDING!r}"
        )
    contract_sha256 = payload["contract_sha256"]
    if not isinstance(contract_sha256, str) or (
        _SHA256_RE.fullmatch(contract_sha256) is None
        and contract_sha256 != TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: contract_sha256 must be 64 lowercase hex digits (the "
            "SHA-256 of the runtime_contract.json the pinned commit packages) "
            f"or the exact pending sentinel "
            f"{TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING!r}"
        )
    released = payload["version_is_release"]
    if not isinstance(released, bool):
        raise TesseraServingRuntimePinError(
            f"{where}: version_is_release must be a JSON boolean"
        )
    if released and (commit == TESSERA_SERVING_RUNTIME_COMMIT_PENDING
                     or version == TESSERA_SERVING_RUNTIME_VERSION_PENDING):
        raise TesseraServingRuntimePinError(
            f"{where}: a pending commit/version cannot be marked released"
        )
    if payload["runtime_contract_schema"] != (
        TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: serving runtime contract must be "
            f"{TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA}"
        )
    entry_point = payload["plugin_entry_point"]
    if not isinstance(entry_point, str) or not entry_point.startswith(
        f"{TESSERA_SERVING_PLUGIN_NAME} = "
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: plugin_entry_point must name the "
            f"{TESSERA_SERVING_PLUGIN_NAME!r} vllm.general_plugins entry "
            "point the released runtime registers"
        )
    residency_env = payload["serving_residency_env"]
    if (not isinstance(residency_env, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", residency_env) is None):
        raise TesseraServingRuntimePinError(
            f"{where}: serving_residency_env must be an environment-variable "
            f"name, got {residency_env!r}"
        )
    if residency_env != TESSERA_SERVING_RESIDENCY_ENV:
        raise TesseraServingRuntimePinError(
            f"{where}: serving_residency_env is {residency_env!r}; it must name "
            f"the {TESSERA_SERVING_RESIDENCY_ENV!r} operator knob the released "
            "runtime declares. A serving-lane env belongs to another runtime, "
            "so the fingerprint projects this name rather than a typed one -- "
            "and renaming it is a reviewed change to the JSON and the reader's "
            "constant in one commit."
        )
    rows = payload["serving_native_extensions"]
    if not isinstance(rows, (list, tuple)) or not rows:
        raise TesseraServingRuntimePinError(
            f"{where}: serving_native_extensions must be a non-empty list of "
            "rows transcribing the runtime contract's native_extensions "
            "table; an empty table is a fingerprint that reports every serve "
            "identical"
        )
    extensions: list[TesseraServingNativeExtension] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        at = f"{where}.serving_native_extensions[{i}]"
        if not isinstance(row, Mapping) or set(row) != _NATIVE_EXTENSION_MEMBERS:
            observed = sorted(row) if isinstance(row, Mapping) else []
            raise TesseraServingRuntimePinError(
                f"{at}: expected exactly {sorted(_NATIVE_EXTENSION_MEMBERS)}, "
                f"got {observed}. The keys are the runtime contract's own "
                "spelling so the two tables compare field for field."
            )
        prefix = row["module_name_prefix"]
        if (not isinstance(prefix, str)
                or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None):
            raise TesseraServingRuntimePinError(
                f"{at}.module_name_prefix must be a lowercase module-name "
                f"prefix, got {prefix!r}"
            )
        if prefix in seen:
            raise TesseraServingRuntimePinError(
                f"{at}.module_name_prefix {prefix!r} is declared twice"
            )
        seen.add(prefix)
        glob = row["filename_glob"]
        if not isinstance(glob, str) or not glob:
            raise TesseraServingRuntimePinError(
                f"{at}.filename_glob must be a non-empty string"
            )
        if not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob):
            raise TesseraServingRuntimePinError(
                f"{at}.filename_glob {glob!r} matches no library name the "
                f"load path can produce ({prefix}<build identity>.so)"
            )
        rule = row["match"]
        if rule != MATCH_BASENAME_FNMATCH:
            raise TesseraServingRuntimePinError(
                f"{at}.match is {rule!r}; this reader knows only "
                f"{MATCH_BASENAME_FNMATCH!r} and will not guess at another "
                "rule's predicate. The rule is a value because a consumer "
                "cannot otherwise tell a stem from a prefix from a pattern."
            )
        when = row["when_unavailable"]
        if not isinstance(when, Mapping) or not when:
            raise TesseraServingRuntimePinError(
                f"{at}.when_unavailable must be a non-empty object keyed by "
                "residency mode, transcribing the runtime contract's "
                "native_extensions table: it says what a serve does when "
                "this library is absent, which is what makes an absent .so "
                "readable"
            )
        behaviours: dict[str, dict[str, str | None]] = {}
        for mode, behaviour in when.items():
            bat = f"{at}.when_unavailable[{mode!r}]"
            if not isinstance(mode, str) or not mode:
                raise TesseraServingRuntimePinError(
                    f"{at}.when_unavailable keys must be non-empty residency "
                    f"mode names, got {mode!r}")
            if not isinstance(behaviour, Mapping):
                raise TesseraServingRuntimePinError(
                    f"{bat} must be an object with 'status' and 'decoder'")
            for member in ("status", "decoder"):
                if member not in behaviour:
                    raise TesseraServingRuntimePinError(
                        f"{bat} publishes no {member!r}")
            status = behaviour["status"]
            decoder = behaviour["decoder"]
            if not isinstance(status, str) or not status:
                raise TesseraServingRuntimePinError(
                    f"{bat}.status must be a non-empty string, "
                    f"got {status!r}")
            if decoder is not None and (
                    not isinstance(decoder, str) or not decoder):
                raise TesseraServingRuntimePinError(
                    f"{bat}.decoder must be a decoder name or null, "
                    f"got {decoder!r}")
            behaviours[str(mode)] = {"status": str(status),
                                     "decoder": (None if decoder is None
                                                 else str(decoder))}
        extensions.append(TesseraServingNativeExtension(
            module_name_prefix=prefix,
            filename_glob=glob,
            match=rule,
            when_unavailable=behaviours,
        ))
    override_libraries: list[TesseraServingOverrideLibrary] = []
    if "serving_stock_override_libraries" in payload:
        ov_rows = payload["serving_stock_override_libraries"]
        if not isinstance(ov_rows, (list, tuple)):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_stock_override_libraries must be a list"
            )
        for i, row in enumerate(ov_rows):
            at = f"{where}.serving_stock_override_libraries[{i}]"
            if not isinstance(row, Mapping) or set(row) != _OVERRIDE_LIBRARY_MEMBERS:
                observed = sorted(row) if isinstance(row, Mapping) else []
                raise TesseraServingRuntimePinError(
                    f"{at}: expected exactly {sorted(_OVERRIDE_LIBRARY_MEMBERS)}, got {observed}"
                )
            prefix = row["module_name_prefix"]
            if not isinstance(prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None:
                raise TesseraServingRuntimePinError(
                    f"{at}.module_name_prefix must be a lowercase module-name prefix, got {prefix!r}"
                )
            if prefix in seen:
                raise TesseraServingRuntimePinError(
                    f"{at}.module_name_prefix {prefix!r} is declared twice"
                )
            seen.add(prefix)
            glob = row["filename_glob"]
            if not isinstance(glob, str) or not glob:
                raise TesseraServingRuntimePinError(f"{at}.filename_glob must be a non-empty string")
            if (not fnmatch.fnmatch(f"{prefix}.so", glob)
                    or not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob)):
                raise TesseraServingRuntimePinError(
                    f"{at}.filename_glob {glob!r} must match both {prefix}.so and {prefix}<suffix>.so"
                )
            rule = row["match"]
            if rule != MATCH_BASENAME_FNMATCH:
                raise TesseraServingRuntimePinError(
                    f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}"
                )
            override_libraries.append(TesseraServingOverrideLibrary(
                module_name_prefix=prefix,
                filename_glob=glob,
                match=rule,
            ))
    native_libraries: list[TesseraServingNativeLibrary] = []
    if "serving_native_libraries" in payload:
        lib_rows = payload["serving_native_libraries"]
        if not isinstance(lib_rows, (list, tuple)):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_native_libraries must be a list"
            )
        for i, row in enumerate(lib_rows):
            at = f"{where}.serving_native_libraries[{i}]"
            if not isinstance(row, Mapping) or set(row) != _NATIVE_LIBRARY_MEMBERS:
                observed = sorted(row) if isinstance(row, Mapping) else []
                raise TesseraServingRuntimePinError(
                    f"{at}: expected exactly {sorted(_NATIVE_LIBRARY_MEMBERS)}, got {observed}"
                )
            name = row["name"]
            if not isinstance(name, str) or _NATIVE_LIBRARY_NAME_RE.fullmatch(name) is None:
                raise TesseraServingRuntimePinError(
                    f"{at}.name must be a lowercase library basename, got {name!r}"
                )
            if name in seen:
                raise TesseraServingRuntimePinError(f"{at}.name {name!r} is declared twice")
            seen.add(name)
            glob = row["filename_glob"]
            if not isinstance(glob, str) or not glob:
                raise TesseraServingRuntimePinError(f"{at}.filename_glob must be a non-empty string")
            if not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(f"memfd:{name}", glob)):
                raise TesseraServingRuntimePinError(
                    f"{at}.filename_glob {glob!r} must match {name!r} or 'memfd:{name}'"
                )
            rule = row["match"]
            if rule != MATCH_BASENAME_FNMATCH:
                raise TesseraServingRuntimePinError(
                    f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}"
                )
            when = row["when_unavailable"]
            if not isinstance(when, Mapping) or set(when) != {"status", "decoder"}:
                raise TesseraServingRuntimePinError(
                    f"{at}.when_unavailable must have exact keys ['decoder', 'status']"
                )
            status, decoder = when["status"], when["decoder"]
            if not isinstance(status, str) or not status:
                raise TesseraServingRuntimePinError(f"{at}.when_unavailable.status must be non-empty")
            if decoder is not None and (not isinstance(decoder, str) or not decoder):
                raise TesseraServingRuntimePinError(f"{at}.when_unavailable.decoder must be a non-empty string or null")
            problem = native_library_identity_problem(row["abi_version"], row["sha256"])
            if problem:
                raise TesseraServingRuntimePinError(f"{at}.{problem}")
            native_libraries.append(TesseraServingNativeLibrary(
                name=name,
                filename_glob=glob,
                match=rule,
                abi_version=row["abi_version"],
                sha256=dict(row["sha256"]),
                when_unavailable={"status": status, "decoder": decoder},
            ))
    combined = [
        *((item.module_name_prefix, item.filename_glob)
          for item in (*extensions, *override_libraries)),
        *((item.name, item.filename_glob) for item in native_libraries),
    ]
    for i, (pa, ga) in enumerate(combined):
        for pb, gb in combined[i + 1:]:
            if library_matchers_overlap(pa, ga, pb, gb):
                raise TesseraServingRuntimePinError(
                    f"{where}: library matchers {pa!r} ({ga!r}) and {pb!r} ({gb!r}) "
                    "overlap on loadable basenames"
                )
    return TesseraServingRuntimePin(
        schema=str(payload["schema"]),
        repository=str(payload["repository"]),
        commit=commit,
        version=version,
        version_is_release=released,
        contract_sha256=contract_sha256,
        runtime_contract_schema=str(payload["runtime_contract_schema"]),
        plugin_entry_point=entry_point,
        serving_residency_env=residency_env,
        serving_native_extensions=tuple(extensions),
        producer_commit=producer_commit,
        serving_source_sha256=serving_source_sha256,
        serving_stock_override_libraries=tuple(override_libraries),
        serving_native_libraries=tuple(native_libraries),
    )


def tessera_serving_runtime_pin_path() -> Path:
    return (
        Path(__file__).resolve().parent
        / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    )


def _read_pin(location: Path) -> TesseraServingRuntimePin:
    try:
        payload = json.loads(
            location.read_text(encoding="utf-8"),
            object_pairs_hook=unique_json_object(lambda key: TesseraServingRuntimePinError(
                f"tessera_serving_runtime_pin.json: duplicate member {key!r}")),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TesseraServingRuntimePinError(
            f"{location}: cannot read serving pin: {exc}"
        ) from exc
    return parse_tessera_serving_runtime_pin(payload, where=str(location))


@lru_cache(maxsize=1)
def _load_tracked_pin() -> TesseraServingRuntimePin:
    return _read_pin(tessera_serving_runtime_pin_path())


def _clone_pin(pin: TesseraServingRuntimePin) -> TesseraServingRuntimePin:
    """Return a caller-owned copy isolating the nested ``when_unavailable`` and ``sha256`` dicts."""
    return replace(
        pin,
        serving_native_extensions=tuple(
            replace(
                ext,
                when_unavailable={
                    mode: dict(behaviour)
                    for mode, behaviour in ext.when_unavailable.items()
                },
            )
            for ext in pin.serving_native_extensions
        ),
        serving_native_libraries=tuple(
            replace(lib, sha256=dict(lib.sha256), when_unavailable=dict(lib.when_unavailable))
            for lib in pin.serving_native_libraries
        ),
    )


def load_tessera_serving_runtime_pin(
    path: Path | str | None = None,
) -> TesseraServingRuntimePin:
    """The tracked pin, or an explicit one."""
    if path is None:
        return _clone_pin(_load_tracked_pin())
    return _read_pin(Path(path))


def tessera_install_command(pin: TesseraServingRuntimePin | None = None) -> str:
    pin = pin or load_tessera_serving_runtime_pin()
    source = f"=={pin.version}" if pin.version_is_release else f" @ git+{pin.repository.removesuffix('.git')}@{pin.commit}"
    return f'pip install "tessera-quant[serve]{source}"'


def installed_contract_sha256_for_pin(contract_path_fn=None) -> str:
    """SHA-256 of the ``runtime_contract.json`` the installed Tessera packages."""
    try:
        resource = (
            contract_path_fn() if contract_path_fn is not None
            else resources.files("tessera").joinpath("serving", "runtime_contract.json")
        )
        raw = resource.read_bytes()
        json.loads(raw)
        return bytes_sha256hex(raw)
    except TesseraServingRuntimePinError:
        raise
    except Exception as exc:
        raise TesseraServingRuntimePinError(
            "cannot read the installed Tessera runtime contract, so the pin "
            f"cannot be verified: {exc}"
        ) from exc


def _split_disagrees(
    pin: TesseraServingRuntimePin,
    *,
    pinned_producer_commit: str,
    pinned_serving_source_sha256: str | None,
) -> bool:
    if pin.schema != TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        return pinned_serving_source_sha256 is not None
    return (
        pin.producer_commit != pinned_producer_commit
        or pin.serving_source_sha256 != pinned_serving_source_sha256
    )


def _split_suffix(producer_commit: str, digest: str | None,
                  pin: TesseraServingRuntimePin) -> str:
    if pin.schema != TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        return ""
    return f" / producer {producer_commit} / code {digest}"


def require_exact_pin(
    pin: TesseraServingRuntimePin,
    *,
    installed_contract_sha256: str,
    pinned_commit: str = TESSERA_SERVING_RUNTIME_PINNED_COMMIT,
    pinned_version: str = TESSERA_SERVING_RUNTIME_PINNED_VERSION,
    pinned_contract_sha256: str = TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256,
    pinned_producer_commit: str = TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
    pinned_serving_source_sha256: str | None = TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256,
) -> None:
    """Refuse anything that is not the exact pinned Tessera runtime."""
    if not (pin.commit_is_resolved and pin.version_is_resolved
            and pin.contract_sha256_is_resolved):
        raise TesseraServingRuntimePinError(
            "the Tessera serving runtime pin is still PENDING, so no Tessera "
            "route may be admitted. "
            f"pin.version={pin.version!r} pin.commit={pin.commit!r} "
            f"pin.contract_sha256={pin.contract_sha256!r}"
        )
    if (
        pin.commit != pinned_commit
        or pin.version != pinned_version
        or pin.contract_sha256 != pinned_contract_sha256
        or _split_disagrees(
            pin,
            pinned_producer_commit=pinned_producer_commit,
            pinned_serving_source_sha256=pinned_serving_source_sha256,
        )
    ):
        raise TesseraServingRuntimePinError(
            "the tracked Tessera pin file and this module's constants "
            "disagree; they are ONE reviewed change and neither half admits "
            "anything alone.\n"
            f"  constants: {pinned_version!r} / "
            f"{pinned_commit} / "
            f"{pinned_contract_sha256}"
            + _split_suffix(pinned_producer_commit,
                            pinned_serving_source_sha256,
                            pin)
            + "\n"
            f"  pin file:  {pin.version!r} / {pin.commit} / "
            f"{pin.contract_sha256}"
            + _split_suffix(pin.producer_commit, pin.serving_source_sha256, pin)
        )
    if installed_contract_sha256 != pin.contract_sha256:
        raise TesseraServingRuntimePinError(
            "the installed Tessera is not the pinned Tessera. Its "
            "runtime_contract.json hashes to\n"
            f"  {installed_contract_sha256}\n"
            "and the pin binds\n"
            f"  {pin.contract_sha256}\n"
            f"  (Tessera commit {pinned_commit}, "
            f"version {pinned_version}).\n"
            f"Run {tessera_install_command(pin)}"
        )


def require_pinned_runtime(
    pin: TesseraServingRuntimePin | None = None,
    *,
    contract_path_fn=None,
) -> None:
    """The live gate: the tracked pin against the reviewed constants and installed contract."""
    if pin is None:
        pin = load_tessera_serving_runtime_pin()
    require_exact_pin(
        pin,
        installed_contract_sha256=installed_contract_sha256_for_pin(
            contract_path_fn=contract_path_fn
        ),
    )
