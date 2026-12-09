"""The ship record (`exported/shipcard.json`) — a refusal contract.

R13 (`docs/audits/architecture_re-vet_2026-07-30.md`). The build lane and the
serve lane are separated by a physical boundary: `vllm` is not importable in the
build venv, so `run-pipeline.sh` cannot run a ship gate and never should. What it
*can* do is **open a record with required, empty slots** that only the serve lane
can close. `python -m prismaquant.shipcard_cli verify` then exits non-zero until every slot holds a
record whose `model_sha` matches the artifact on disk — which turns "we never ran
the gate" from a silent omission into an explicit refusal.

Lane-scoped slots (``shipcard.lane_scoped_slots()``, read as
:data:`LANE_SCOPED_SLOTS`) are opened by the lane's own
``lane_specs/<lane>.json`` ``gates[]`` and are required of cards stamped with
that ``lane``.  The vocabulary is derived from every lane spec, and each
derived slot names its adapter in ``shipcard_slots.ship_slot_registry()`` (#162):
core's own slots plus the replays a lane's plugin registers
(``shipcard_slot_verifiers``, PQ #1553).  This module imports no lane module.

Base slots (required for every artifact):

| Slot | Filled by |
|---|---|
| `native_export.eager` | `validate_native_export.py --shipcard` (eager arm) |
| `native_export.graph` | `validate_native_export.py --shipcard --no-enforce-eager` |
| `ship_gate` | `python -m tools.serve_fingerprint validate ... --shipcard` |
| `gold.kl` | `python -m prismaquant.shipcard_cli fill --slot gold.kl --record <full_kl json>` |
| `gold.ppl` | `python -m prismaquant.shipcard_cli fill --slot gold.ppl --record <ppl json>` |

One lane-scoped slot, required only where it is definable — a **rate-axis**
artifact (today: the Tessera container), whose allocation is a claim that
choosing a rung per Linear beats spending the same bytes everywhere:

| Slot | Filled by |
|---|---|
| `uniform_control` | `python -m prismaquant.shipcard_cli fill-control` |

And three lane-declared evidence slots, each required of cards stamped with
the lane that declares it. `route.census` is principle 12's second leg, the
priced-vs-served route comparison (#136, Tessera #126): the exact
price/artifact/runtime-bound census, or historical unscoped rows with their
known substitute set. `route.trace` and `route.sweep` are principle 14's
serve-side leg on their own lanes (#575, #631) — the same question asked of
two runtimes that answer it differently, which is why they are two slots:

| Slot | Lane | Filled by |
|---|---|---|
| `route.census` | tessera | `python -m prismaquant.shipcard_cli fill-route-census`, replayed from the carried records by `verify` |
| `route.trace` | tessera | `python -m prismaquant.shipcard_cli fill-route-trace`, from the plugin's own `TESSERA_ROUTE_TRACE` counters |
| `route.sweep` | compressed-tensors | `python -m prismaquant.shipcard_cli fill-route-sweep`, from `validate_native_export --route-sweep-out` reading the live engine through vLLM's own `LLM.apply_model` |

That claim was measured false on 2026-09-02 (2.00x worse served KL than the
byte-matched uniform arm at 4.0 bpp) while every other check passed, so it is
a refusal here rather than a note. `shipcard_cli override-control` is the
deliberate, basename-confirmed, stamped escape hatch.

Until 2026-09-02 the retired Gridbook codebook lane opened three further
slots of its own (``perf.matched_budget_parity``, ``rtx4090.fp8_cb`` and the
DSv4 Gridbook gold contract).  They went into
``archive/gridbook_lane_2026-09-02/`` with the lane: a slot no live lane can
open is a gate that only teaches operators to reach for
``--force-unverified``.  A previously shipped Gridbook artifact therefore no
longer re-verifies here; its card and the verifiers that read it are in the
archive.

The two `gold.*` slots additionally require `spec_decode_detected: false` on the
record that produced the number — vLLM routes echo+logprobs through the draft
model under `--speculative-config`, so a spec-decode-on gold number is the MTP
head's NLL, not the artifact's (§7.5).

Stdlib only, no torch: the CLI must run anywhere the artifact is reachable.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import stat
import re
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, gettempdir
from typing import Any, Callable, Iterable, Mapping

from .source_read_plan import safetensors_prefix_length
from .checkpoint_identity import check_checkpoint_load_config
from .digests import DIRECT_UTF8_LAX, IncrementalSha256, bytes_sha256hex, canonical_json_sha256, file_sha256hex
from .mount_facts import MOUNTINFO_PATH, descriptor_mount_id, find_mount
from . import shipcard_rs
from .shipcard_evidence import is_route_census_evidence_file, route_census_evidence_name
from .shipcard_slots import (
    GOLD_SLOTS,
    OPTIONAL_SLOTS,
    REQUIRED_SLOTS,
    TESSERA_SERVING_MANIFEST_FILENAME,
    UNIFORM_CONTROL_OVERRIDE_SCHEMA,
    UNIFORM_CONTROL_SLOT,
    compute_kl_ratio,
    extract_receipt_checkpoint_binding,
    gold_arm_kls,
    lane_slot_verifiers,
    parse_uniform_control_block,
    read_serving_manifest_from_dir_fd,
    replay_uniform_control_for_override,
    ship_slot_registry,
    stat_signature,
    uniform_control_detail,
    verify_gold_record,
)

SCHEMA = "prismaquant.shipcard/1"

#: Claims that can be attached to an already exported artifact.  Missing/null
#: claims remain non-blocking for target-only artifacts, but every non-null
#: recognized claim is verified automatically.  The only member until
#: 2026-09-02 was ``mtp.dspark``, written by the retired Gridbook lane's DSpark
#: sidecar validator; it went into the archive with that lane.
#:
#: ``uniform_control`` is optional only in the sense that a format-menu
#: artifact has no rate axis for it to be about; on a rate-axis artifact
#: :func:`required_slots` makes it mandatory and its absence is UNFILLED.

#: Slots a LANE opens beyond the base set, because its own declaration names a
#: gate the base set has nowhere to put.  Precedent: the retired Gridbook
#: codebook lane opened three of these off the artifact's own config.
#:
#: ``route.census`` is principle 12's second leg -- the per-module route
#: histogram the serve actually emitted, against the histogram the artifact was
#: PRICED on.  The Tessera lane declared that gate from the day the lane
#: existed and gave it ``shipcard_slot: null``, so the check was named and
#: recorded nowhere; a gate nothing can record is a gate nothing can refuse on
#: (RobTand/prismaquant#119).
#:
#: There is deliberately NO enumerated roster of these here
#: (RobTand/prismaquant#162).  The vocabulary is derived -- every
#: ``shipcard_slot`` any ``lane_specs/<lane>.json`` declares, union the base
#: set (:func:`all_slots`, served to attribute readers as ``ALL_SLOTS``).
#: WHICH lanes open which slot is read from that lane's own ``gates[]``
#: (:func:`lane_gate_slots`); WHETHER a derived slot is admittable is read
#: from :func:`lane_slot_verifiers` -- the verifier :func:`verify` replays for
#: it, registered by the lane's plugin (``route.census``'s is the #136
#: priced-vs-served replay, in ``tessera_shipcard``) or, for a data-only lane,
#: in ``shipcard_slots.ship_slot_registry``. A lane that declares a slot with no
#: verifier is REFUSED at parse time -- a slot with no verifier is a slot any
#: record closes -- so adding a fourth lane with a novel gate is one spec
#: file plus one verifier entry, and there is no second list to forget.


def _base_slots() -> tuple[str, ...]:
    """Slots no lane declaration is needed for: required plus optional."""
    return tuple(dict.fromkeys(tuple(REQUIRED_SLOTS) + tuple(OPTIONAL_SLOTS)))


def lane_scoped_slots() -> tuple[str, ...]:
    """Slots lanes open beyond the base set, derived from every lane spec.

    Every ``shipcard_slot`` any ``lane_specs/<lane>.json`` declares, minus the
    base set.  A derived slot with no entry in :func:`lane_slot_verifiers`
    RAISES: admitting it would give it the generic record checks and no
    replay, which is the "written into the receipt and replayed by nothing"
    shape (RobTand/prismaquant#162).
    """
    from prismaquant.lane_declarations import all_lane_specs

    base = set(_base_slots())
    seen: list[str] = []
    for spec in all_lane_specs():
        for slot in spec.shipcard_slots():
            if slot not in base and slot not in seen:
                seen.append(slot)
    verifiers = lane_slot_verifiers()
    missing = [slot for slot in seen if slot not in verifiers]
    if missing:
        raise KeyError(
            f"lane spec(s) declare shipcard slot(s) {missing} with no "
            "verifier in shipcard.lane_slot_verifiers(); a slot with no "
            "verifier is a slot any record closes "
            "(RobTand/prismaquant#162)"
        )
    return tuple(sorted(seen))


def all_slots() -> tuple[str, ...]:
    """The vocabulary :func:`make_record` accepts: base set plus derived lane slots."""
    base = _base_slots()
    return tuple(
        list(base) + [slot for slot in lane_scoped_slots() if slot not in base]
    )


def __getattr__(name: str) -> Any:
    # PEP 562: LANE_SCOPED_SLOTS and ALL_SLOTS read as derived attributes so
    # no enumerated roster exists to be forgotten (#162), while existing
    # `from prismaquant.shipcard import ALL_SLOTS` readers keep working.
    if name == "LANE_SCOPED_SLOTS":
        return lane_scoped_slots()
    if name == "ALL_SLOTS":
        return all_slots()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"LANE_SCOPED_SLOTS", "ALL_SLOTS"})

#: Slots whose number is invalid if it was produced against a spec-decode serve.

SHIPCARD_FILENAME = "shipcard.json"


def card_route_census_evidence(card: Mapping[str, Any]) -> str | None:
    from .digests import is_sha256hex

    slots = card.get("slots")
    record = slots.get("route.census") if isinstance(slots, Mapping) else None
    digest = record.get("census_evidence_sha256") if isinstance(record, Mapping) else None
    return route_census_evidence_name(digest) if is_sha256hex(digest) else None


SHIPCARD_RESERVED_BYTES = 256 * 1024
WEIGHT_CONTENT_MANIFEST_SCHEMA = "prismaquant.weight_content_manifest/1"
WEIGHT_CONTENT_MANIFEST_FILENAME = "weight_content_manifest.json"
WEIGHT_STAT_ATTESTATION_SCHEMA = "prismaquant.weight_stat_attestation/1"
# Orphaned 2026-09-02, kept deliberately. `SAFETENSORS_CONTENT_RECEIPT_SCHEMA`,
# `validate_safetensors_content_receipt` and
# `safetensors_content_receipt_manifest` have no live caller since the strict
# RTX4090 FP8-CB publication gate -- their only consumer -- retired with the
# Gridbook lane (archive/gridbook_lane_2026-09-02/). They are a lane-neutral
# mechanism (span-hash a safetensors file's *content*, not just its header) and
# the schema string is stamped into receipts that exist on disk, so deleting
# them would strand those receipts unreadable rather than merely unused.
# Recorded as debt D34.
SAFETENSORS_CONTENT_RECEIPT_SCHEMA = (
    "prismaquant.safetensors_content_receipt/1"
)
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E4M3FN": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "F4": 4,
    "F4_E2M1": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U16": 16,
    "I16": 16,
    "F16": 16,
    "BF16": 16,
    "U32": 32,
    "I32": 32,
    "F32": 32,
    "U64": 64,
    "I64": 64,
    "F64": 64,
}
SERVED_ARTIFACT_BINDING_SCHEMA = "prismaquant.served_artifact_binding/1"
SERVE_MANIFEST_SCHEMA = "prismaquant.serve_manifest/1"
# The filename reserved for legacy manifests inside an artifact.
SERVE_MANIFEST_FILENAME = "serve_manifest.json"

# Card figures: rendered FROM the artifact's own attested metadata (the
# allocation map is drawn from quant_config.json), referenced only by the
# model card, decoded by no runtime. They share README.md's exclusion from
# `compute_model_sha` for the same three reasons documented there. Exact
# filenames, not a category -- anything else in the dir stays attested.
CARD_FIGURE_FILENAMES = ("allocation-map.png", "byte-budget.png")
FULL_KL_TEACHER_EVIDENCE_SCHEMA = "prismaquant.full_kl_teacher_evidence/1"
WIKITEXT_GOLD_CALIBRATION_SCHEMA = "prismaquant.wikitext_gold_calibration/1"
WIKITEXT_PPL_CALIBRATION_SCHEMA = "prismaquant.wikitext_ppl_calibration/1"
GOLD_PRODUCER_IDENTITY_SCHEMA = "prismaquant.gold_producer_identity/1"
GOLD_PRODUCER_RECORD_SCHEMA = "prismaquant.gold_record/1"
# Keep the live producer interchange. Its measurement path does not change.
GOLD_PRODUCER_RECORD_SCHEMAS = frozenset({
    GOLD_PRODUCER_RECORD_SCHEMA, "prismaquant.glm_tr3_gold_record.v1",
})
TOPK_COVERAGE_POLICY_SCHEMA = "prismaquant.topk_tail_coverage_policy/1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
def _is_shipcard_stage_name(name: str) -> bool:
    suffix = name.removeprefix(SHIPCARD_FILENAME + ".tmp")
    return suffix != name and suffix.isalnum() and suffix[-1:].isdigit()


def _require_not_shipcard_stage(path: Path, root: Path) -> None:
    if path.parent != root:
        return
    if _is_shipcard_stage_name(path.name):
        raise ValueError(
            f"shipcard publication incomplete at {path}; publication may be ongoing "
            "or interrupted. Retry after the writer finishes; interrupted residue "
            "needs explicit removal after confirming no writer is active"
        )


def _list_checkpoint_directory(dir_fd: int) -> list[str]:
    # Btrfs limits directory iteration to the entries visible on the first scan.
    scan_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC, dir_fd=dir_fd)
    try:
        return os.listdir(scan_fd)
    finally:
        os.close(scan_fd)


def _require_no_shipcard_stages(
    root: Path,
    *,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    if frozen_files is not None:
        for rel in sorted(frozen_files):
            if "/" not in rel and _is_shipcard_stage_name(rel):
                _require_not_shipcard_stage(root / rel, root)
        return
    if dir_fd is not None:
        for name in sorted(_list_checkpoint_directory(dir_fd)):
            if isinstance(name, str) and _is_shipcard_stage_name(name):
                _require_not_shipcard_stage(root / name, root)
        return
    for path in root.glob(SHIPCARD_FILENAME + ".tmp*"):
        _require_not_shipcard_stage(path, root)


def _read_top_file_bytes(
    root: Path,
    filename: str,
    *,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
    max_bytes: int | None = None,
) -> tuple[bytes, tuple[int, int, int, int, int] | None] | None:
    if frozen_files is not None:
        entry = frozen_files.get(filename)
        if entry is None:
            return None
        return bytes(entry["read_bytes"](max_bytes=max_bytes)), entry.get("stat")
    if dir_fd is not None:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | (0 if allow_symlinks else getattr(os, "O_NOFOLLOW", 0))
        )
        try:
            fd = os.open(filename, flags, dir_fd=dir_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ValueError(f"{root}: cannot open {filename}: {exc}") from exc
        try:
            st1 = os.fstat(fd)
            if not stat.S_ISREG(st1.st_mode):
                raise ValueError(f"{root}: {filename} is not a regular file")
            chunks: list[bytes] = []
            total = 0
            while max_bytes is None or total <= max_bytes:
                to_read = (1 << 20) if max_bytes is None else min(1 << 20, max_bytes + 1 - total)
                chunk = os.read(fd, to_read)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            st2 = os.fstat(fd)
        finally:
            os.close(fd)
        if max_bytes is not None and total > max_bytes:
            raise ValueError(f"{root}: {filename} exceeds {max_bytes // (1024 * 1024)} MiB")
        sig = stat_signature(st1)
        if stat_signature(st2) != sig or total != int(st1.st_size):
            raise ValueError(f"{root}: {filename} changed while reading")
        cur = os.stat(filename, dir_fd=dir_fd, follow_symlinks=allow_symlinks)
        if not stat.S_ISREG(cur.st_mode) or stat_signature(cur) != sig:
            raise ValueError(f"{root}: {filename} replaced while reading")
        return b"".join(chunks), sig
    path = root / filename
    if not path.is_file():
        return None
    return path.read_bytes(), None


def _top_file_sizes(
    root: Path,
    suffix: str,
    *,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
) -> dict[str, int]:
    if frozen_files is not None:
        return {
            rel: int(info["size"])
            for rel, info in sorted(frozen_files.items())
            if "/" not in rel and rel.endswith(suffix)
        }
    if dir_fd is not None:
        out: dict[str, int] = {}
        for name in sorted(_list_checkpoint_directory(dir_fd)):
            if not isinstance(name, str) or not name.endswith(suffix):
                continue
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=allow_symlinks)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"{root}: {name!r} is not a regular file")
            out[name] = int(st.st_size)
        return out
    return {p.name: p.stat().st_size for p in sorted(root.glob("*" + suffix))}


def _hash_regular_in_dir_fd(
    dir_fd: int,
    name: str,
    *,
    where: str,
    allow_symlinks: bool = False,
) -> tuple[int, str, tuple[int, int, int, int, int]]:
    fd, opened = _open_regular_nofollow(dir_fd, name, allow_symlinks=allow_symlinks)
    sig = stat_signature(opened)
    digest = IncrementalSha256()
    total = 0
    try:
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        final_st = os.fstat(fd)
    finally:
        os.close(fd)
    if stat_signature(final_st) != sig or total != int(opened.st_size):
        raise ValueError(f"{where}: file {name!r} changed while hashing")
    try:
        cur_st = os.stat(name, dir_fd=dir_fd, follow_symlinks=allow_symlinks)
    except OSError as exc:
        raise ValueError(f"{where}: file {name!r} disappeared: {exc}") from exc
    if not stat.S_ISREG(cur_st.st_mode) or stat_signature(cur_st) != sig:
        raise ValueError(f"{where}: file {name!r} replaced while hashing")
    return int(opened.st_size), digest.hexdigest(), sig


_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pqcb")


def _is_load_evidence(name, rel):
    return rel == name and (
        name == SHIPCARD_FILENAME or _is_shipcard_stage_name(name) or is_route_census_evidence_file(name)
    )


def _artifact_entries(dir_fd: int, *, allow_symlinks: bool = False, prefix: str = ""):
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | (0 if allow_symlinks else getattr(os, "O_NOFOLLOW", 0))
    )
    for name in sorted(_list_checkpoint_directory(dir_fd)):
        rel = f"{prefix}/{name}" if prefix else name
        try:
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=allow_symlinks)
        except FileNotFoundError:
            if _is_load_evidence(name, rel):
                continue
            raise
        if stat.S_ISDIR(st.st_mode):
            yield dir_fd, name, rel, st
            child_fd = os.open(name, dir_flags, dir_fd=dir_fd)
            try:
                yield from _artifact_entries(child_fd, allow_symlinks=allow_symlinks, prefix=rel)
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(st.st_mode):
            if not allow_symlinks and prefix and name.endswith(_WEIGHT_SUFFIXES):
                raise ValueError(f"nested weight container is unsupported: {rel}")
            yield dir_fd, name, rel, st
        elif not allow_symlinks:
            raise ValueError(f"checkpoint entry must be a regular file or real directory: {rel}")


def _aux_entries(dir_fd: int, root: Path, excluded: set[str], *, allow_symlinks: bool = False):
    for parent, name, rel, st in _artifact_entries(dir_fd, allow_symlinks=allow_symlinks):
        _require_not_shipcard_stage(root / rel, root)
        if (stat.S_ISREG(st.st_mode) and name not in excluded
                and not is_route_census_evidence_file(rel)
                and not name.endswith((".safetensors", ".pqcb"))):
            yield parent, name, rel, st


def _load_entries(dir_fd: int):
    for parent, name, rel, st in _artifact_entries(dir_fd):
        if _is_load_evidence(name, rel):
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"excluded checkpoint entry must be a regular file: {rel}")
            continue
        yield parent, name, rel, st


def _load_signatures(dir_fd: int, *, directories=None):
    signatures = {}
    for _, _, rel, info in _load_entries(dir_fd):
        signature = stat_signature(info)
        signatures[rel] = signature
        if directories is not None and stat.S_ISDIR(info.st_mode):
            directories.add(signature[:2])
    return signatures


def _walk_dir_fd_auxiliary(
    dir_fd: int,
    root: Path,
    excluded: set[str],
    *,
    allow_symlinks: bool = False,
    prehashed_auxiliary: Mapping[str, tuple[int, str]] | None = None,
    absent_auxiliary: frozenset[str] = frozenset(),
    signatures: dict[str, tuple[int, int, int, int, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    auxiliary: dict[str, dict[str, Any]] = {}
    for parent_fd, name, rel, st in _aux_entries(
            dir_fd, root, excluded, allow_symlinks=allow_symlinks):
        if rel in absent_auxiliary:
            raise ValueError(f"{rel} appeared during checkpoint snapshot")
        if prehashed_auxiliary and rel in prehashed_auxiliary:
            size_b, digest_hex = prehashed_auxiliary[rel]
            sig = stat_signature(st)
        else:
            size_b, digest_hex, sig = _hash_regular_in_dir_fd(
                parent_fd, name, where=str(root), allow_symlinks=allow_symlinks
            )
        auxiliary[rel] = {"bytes": int(size_b), "sha256": digest_hex}
        _keep_first_signature(signatures, rel, sig)
    return auxiliary


def _keep_first_signature(signatures, rel, sig) -> None:
    """Record a file's first observation; two identity scopes that saw it differ refuse."""
    if signatures is not None and signatures.setdefault(rel, sig) != sig:
        raise ValueError(f"{rel} changed between identity scope reads")


def _identity_file_signatures(dir_fd: int, root: Path, excluded: set[str], *,
                              allow_symlinks: bool = False) -> dict[str, tuple[int, ...]]:
    """Stat every file an identity scope with ``excluded`` hashes, without hashing it."""
    sigs = {rel: stat_signature(st) for _fd, _name, rel, st in _aux_entries(
        dir_fd, root, excluded, allow_symlinks=allow_symlinks)}
    for name in _list_checkpoint_directory(dir_fd):
        if isinstance(name, str) and (name.endswith(".pqcb") or name == "quant_config.json"):
            sigs[name] = stat_signature(os.stat(name, dir_fd=dir_fd, follow_symlinks=allow_symlinks))
    return sigs


def _identity_excluded(legacy_readme_hashed: bool, legacy_figures_hashed: bool) -> set[str]:
    excluded = {
        SHIPCARD_FILENAME,
        "quant_config.json",
        SERVE_MANIFEST_FILENAME,
    }
    if not legacy_readme_hashed:
        excluded.add("README.md")
    if not legacy_figures_hashed:
        excluded.update(CARD_FIGURE_FILENAMES)
    return excluded


def _auxiliary_files(root: Path, excluded: set[str]):
    for path in sorted(root.rglob("*")):
        _require_not_shipcard_stage(path, root)
        if path.parent != root and path.name.endswith(_WEIGHT_SUFFIXES) and path.is_file():
            raise ValueError(f"nested weight container is unsupported: {path.relative_to(root)}")
        if (not (path.parent == root and is_route_census_evidence_file(path.name))
                and path.is_file() and path.name not in excluded
                and path.suffix not in {".safetensors", ".pqcb"}):
            yield path


def compute_model_sha(
    model_dir: str | os.PathLike,
    *,
    legacy_native_scope: bool = False,
    legacy_readme_hashed: bool = False,
    legacy_figures_hashed: bool = False,
) -> str:
    """Cheap, stable identity for an exported checkpoint.

    CB artifacts bind canonical ``quant_config.json`` (excluding only its
    self-referential inventory), the exporter-produced exact SHA-256 manifest
    of every large safetensors container, every ``.pqcb`` sidecar content hash,
    and the content of every remaining file. Routine verification validates the
    manifest shape/sizes and uses the shipcard's stat attestation instead of
    rereading ~100 GB.

    Native artifacts once bound only ``config.json`` plus per-container SIZES,
    so the auxiliary files were unattested: swapping ``chat_template.jinja`` or
    ``tokenizer.json`` left the sha bit-identical. That is not cosmetic on a
    tool-calling model -- the chat template decides where a tool call is
    emitted, and a served artifact with the wrong one is broken in a way no
    weight check sees. Demonstrated 2026-08-15 on the published Qwen3.8-27B
    native artifact: tampering with its chat template moved nothing.

    Both lanes hash auxiliary content. Native exports persist an exact weight
    content manifest before opening the card. Verification checks its stat
    attestation, or rehashes an exact historical claim when no stat cache exists.
    ``legacy_native_scope=True`` reproduces the old size-only scope for diagnosis;
    publication no longer accepts that scope. Re-attestation gives such an
    artifact a fresh content identity and leaves its old measurements stale.
    ``legacy_readme_hashed=True`` is the same tolerance for the one other
    scope change: cards stamped while ``README.md`` was still hashed.
    ``legacy_figures_hashed=True`` likewise reproduces identities stamped
    before the card figures (``CARD_FIGURE_FILENAMES``) joined the exclusion.

    Canonical shipcard publication stages cause an explicit incomplete-publication
    refusal. Interrupted residue requires explicit repair after the writer stops;
    it is never omitted from identity or automatically deleted.
    """
    scope = (legacy_native_scope, legacy_readme_hashed, legacy_figures_hashed)
    return _model_shas(model_dir, (scope,))[0]


def _model_shas(model_dir, scopes) -> list[str]:
    """Every scope's identity: one native pass, else the Python reference per scope."""
    return shipcard_rs.native_or_reference(
        shipcard_rs.shipcard_engine(), "identity", lambda: [_reference_model_sha(model_dir, *s) for s in scopes],
        root=model_dir, scopes=[[bool(flag) for flag in s] for s in scopes])


def _reference_model_sha(
    model_dir,
    legacy_native_scope,
    legacy_readme_hashed,
    legacy_figures_hashed,
    *,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
    prehashed_auxiliary: Mapping[str, tuple[int, str]] | None = None,
    absent_auxiliary: frozenset[str] = frozenset(),
    signatures: dict[str, tuple[int, int, int, int, int]] | None = None,
) -> str:
    from .digests import text_sha256hex

    root = Path(model_dir)
    if dir_fd is None and frozen_files is None and not root.is_dir():
        raise FileNotFoundError(f"model dir does not exist: {root}")
    _require_no_shipcard_stages(root, dir_fd=dir_fd, frozen_files=frozen_files)
    payload: dict[str, Any] = {}
    if frozen_files is not None:
        if "config.json" in frozen_files:
            payload["config_sha"] = str(frozen_files["config.json"]["sha256"])
    elif prehashed_auxiliary and "config.json" in prehashed_auxiliary:
        payload["config_sha"] = str(prehashed_auxiliary["config.json"][1])
    else:
        cfg_read = _read_top_file_bytes(
            root, "config.json", dir_fd=dir_fd, allow_symlinks=allow_symlinks
        )
        if cfg_read is not None:
            payload["config_sha"] = bytes_sha256hex(cfg_read[0])
    quant_read = _read_top_file_bytes(
        root,
        "quant_config.json",
        dir_fd=dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
    )
    if quant_read is not None and quant_read[1] is not None:
        _keep_first_signature(signatures, "quant_config.json", quant_read[1])
    raw_quant_cfg: dict[str, Any] | None = None
    canonical_quant_cfg: dict[str, Any] | None = None
    if quant_read is not None:
        raw_quant_cfg = json.loads(quant_read[0].decode("utf-8"))
        if not isinstance(raw_quant_cfg, dict):
            raise ValueError(
                f"CB quant config must be a JSON object: {root / 'quant_config.json'}"
            )
        canonical_quant_cfg = dict(raw_quant_cfg)
        provenance = raw_quant_cfg.get("provenance")
        if isinstance(provenance, dict):
            canonical_provenance = dict(provenance)
            canonical_provenance.pop("artifact_inventory", None)
            canonical_quant_cfg["provenance"] = canonical_provenance
    weights = _top_file_sizes(
        root,
        ".safetensors",
        dir_fd=dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
    )
    if not weights:
        weights = _top_file_sizes(
            root,
            ".gguf",
            dir_fd=dir_fd,
            frozen_files=frozen_files,
            allow_symlinks=allow_symlinks,
        )
    payload["weights"] = weights
    manifest = read_weight_content_manifest(
        root,
        dir_fd=dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
    )
    embedded_manifest = ((raw_quant_cfg.get("provenance") or {}).get("weight_content_manifest")
                         if raw_quant_cfg is not None and isinstance(raw_quant_cfg.get("provenance"), Mapping)
                         else None)
    if manifest is not None and embedded_manifest is None:
        payload["weight_content_manifest"] = manifest
    if raw_quant_cfg is not None and canonical_quant_cfg is not None:
        manifest = (raw_quant_cfg.get("provenance") or {}).get(
            "weight_content_manifest"
        ) if isinstance(raw_quant_cfg.get("provenance"), dict) else None
        if manifest is not None:
            _validate_weight_content_manifest(manifest, weights, where=root / "quant_config.json")
        payload["quant_config_sha"] = text_sha256hex(
            _canonical_json(canonical_quant_cfg)
        )
    if frozen_files is not None:
        codebooks = {
            rel: {"bytes": int(info["size"]), "sha256": str(info["sha256"])}
            for rel, info in sorted(frozen_files.items())
            if "/" not in rel and rel.endswith(".pqcb")
        }
    elif dir_fd is not None:
        codebooks = {}
        for name in sorted(_list_checkpoint_directory(dir_fd)):
            if isinstance(name, str) and name.endswith(".pqcb"):
                cb_size, cb_sha, cb_sig = _hash_regular_in_dir_fd(
                    dir_fd, name, where=str(root), allow_symlinks=allow_symlinks
                )
                codebooks[name] = {"bytes": cb_size, "sha256": cb_sha}
                _keep_first_signature(signatures, name, cb_sig)
    else:
        codebooks = {
            p.name: {
                "bytes": p.stat().st_size,
                "sha256": file_sha256hex(p),
            }
            for p in sorted(root.glob("*.pqcb"))
        }
    if codebooks:
        payload["codebooks"] = codebooks
    if raw_quant_cfg is not None or not legacy_native_scope:
        excluded = _identity_excluded(legacy_readme_hashed, legacy_figures_hashed)
        auxiliary: dict[str, dict[str, Any]] = {}
        if frozen_files is not None:
            for rel, info in sorted(frozen_files.items()):
                name = PurePosixPath(rel).name
                if (name in excluded or is_route_census_evidence_file(rel)
                        or PurePosixPath(name).suffix in {".safetensors", ".pqcb"}):
                    continue
                if rel in absent_auxiliary:
                    raise ValueError(f"{rel} appeared during checkpoint snapshot")
                if prehashed_auxiliary and rel in prehashed_auxiliary:
                    size_b, digest_hex = prehashed_auxiliary[rel]
                    auxiliary[rel] = {"bytes": int(size_b), "sha256": digest_hex}
                else:
                    auxiliary[rel] = {
                        "bytes": int(info["size"]),
                        "sha256": str(info["sha256"]),
                    }
        elif dir_fd is not None:
            auxiliary = _walk_dir_fd_auxiliary(
                dir_fd,
                root,
                excluded,
                allow_symlinks=allow_symlinks,
                prehashed_auxiliary=prehashed_auxiliary,
                absent_auxiliary=absent_auxiliary,
                signatures=signatures,
            )
        else:
            for path in _auxiliary_files(root, excluded):
                rel = path.relative_to(root).as_posix()
                if rel in absent_auxiliary:
                    raise ValueError(f"{rel} appeared during checkpoint snapshot")
                if prehashed_auxiliary and rel in prehashed_auxiliary:
                    size_b, digest_hex = prehashed_auxiliary[rel]
                    auxiliary[rel] = {"bytes": int(size_b), "sha256": digest_hex}
                else:
                    auxiliary[rel] = {
                        "bytes": int(path.stat().st_size),
                        "sha256": file_sha256hex(path),
                    }
        if prehashed_auxiliary:
            missing_pre = [name for name in prehashed_auxiliary if name not in auxiliary]
            if missing_pre:
                raise ValueError(
                    f"prehashed checkpoint files disappeared during snapshot: {missing_pre}"
                )
        if auxiliary:
            payload["auxiliary_files"] = auxiliary
    return text_sha256hex(_canonical_json(payload))


def _weight_filenames_in_dir_fd(
    directory_fd: int,
    *,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    if frozen_files is not None:
        for rel in frozen_files:
            if "/" in rel and rel.endswith(_WEIGHT_SUFFIXES):
                raise ValueError(f"nested weight container is unsupported: {rel}")
        entries = sorted(rel for rel in frozen_files if "/" not in rel)
    else:
        entries = sorted(name for name in _list_checkpoint_directory(directory_fd) if isinstance(name, str))
    safetensors = [name for name in entries if name.endswith(".safetensors")]
    if safetensors:
        return "safetensors", safetensors
    gguf = [name for name in entries if name.endswith(".gguf")]
    if gguf:
        return "gguf", gguf
    return "none", []


def _hash_weight_files_from_dir_fd(
    directory_fd: int,
    names: list[str],
    *,
    where: str,
    allow_symlinks: bool = False,
) -> tuple[dict[str, Any], dict[str, tuple[int, int, int, int, int]]]:
    files: dict[str, dict[str, Any]] = {}
    stats: dict[str, tuple[int, int, int, int, int]] = {}
    for name in names:
        size_b, digest_hex, sig = _hash_regular_in_dir_fd(
            directory_fd, name, where=where, allow_symlinks=allow_symlinks
        )
        files[name] = {"bytes": size_b, "sha256": digest_hex}
        stats[name] = sig
    return (
        {
            "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
            "algorithm": "sha256",
            "files": files,
        },
        stats,
    )


def _weight_content_sha256_from_dir_fd(
    directory_fd: int,
    root: Path,
    *,
    where: str,
    card: Mapping[str, Any] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
    require_weight_manifest: bool = False,
    verify_weight_content: bool = False,
) -> tuple[str | None, dict[str, tuple[Any, ...]]]:
    kind, names = _weight_filenames_in_dir_fd(directory_fd, frozen_files=frozen_files)
    if not names:
        return None, {}
    raw_stats: dict[str, tuple[int, int, int, int, int]] = {}
    if frozen_files is not None:
        frozen_manifest = {
            "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
            "algorithm": "sha256",
            "files": {
                name: {
                    "bytes": int(frozen_files[name]["size"]),
                    "sha256": str(frozen_files[name]["sha256"]),
                }
                for name in names
            },
        }
        if kind == "safetensors":
            existing = read_weight_content_manifest(
                root, dir_fd=directory_fd, frozen_files=frozen_files, allow_symlinks=allow_symlinks
            )
            if existing is None and require_weight_manifest:
                raise ValueError(
                    "artifact carries no exact weight content manifest; re-attest and replay measurements"
                )
            if existing is not None:
                if observed_weight_content is not None and observed_weight_content != existing:
                    raise ValueError(
                        "observed weight content differs from the immutable export manifest"
                    )
                if frozen_manifest != existing:
                    raise ValueError(
                        "frozen weight content differs from the immutable export manifest"
                    )
        verified_manifest = frozen_manifest
        weight_stats: dict[str, tuple[Any, ...]] = {
            name: ("frozen", frozen_files[name].get("stat"))
            for name in names
        }
    else:
        existing = None
        if kind == "safetensors" or verify_weight_content:
            existing = read_weight_content_manifest(
                root, dir_fd=directory_fd, allow_symlinks=allow_symlinks
            )
            if existing is None and require_weight_manifest:
                raise ValueError(
                    "artifact carries no exact weight content manifest; re-attest and replay measurements"
                )
        if verify_weight_content or existing is None or (observed_weight_content is None and card is None):
            verified_manifest, raw_stats = _hash_weight_files_from_dir_fd(
                directory_fd, names, where=where, allow_symlinks=allow_symlinks
            )
            if existing is not None and verified_manifest != existing:
                raise ValueError("weight content differs from the immutable export manifest")
        elif observed_weight_content is not None:
            if observed_weight_content != existing:
                raise ValueError("observed weight content differs from the immutable export manifest")
            verified_manifest = existing
        else:
            raw_stats = assert_weight_stat_attestation(
                card, root, _dir_fd=directory_fd, allow_symlinks=allow_symlinks, _return_signatures=True,
            ) or {}
            verified_manifest = existing
        if not raw_stats:
            for name in names:
                try:
                    st = os.stat(name, dir_fd=directory_fd, follow_symlinks=allow_symlinks)
                except OSError as exc:
                    raise ValueError(f"{where}: weight container {name!r} unreadable: {exc}") from exc
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"{where}: weight container {name!r} is not a regular file")
                raw_stats[name] = stat_signature(st)
        weight_stats = {name: ("reg", sig) for name, sig in raw_stats.items()}
    canonical_manifest = {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {
            name: {
                "bytes": int(row["bytes"]),
                "sha256": str(row["sha256"]),
            }
            for name, row in sorted(verified_manifest["files"].items())
        },
    }
    return canonical_json_sha256(canonical_manifest, where=where), weight_stats


@contextmanager
def open_checkpoint_snapshot(
    model_dir: str | os.PathLike,
    *,
    card: Mapping[str, Any] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    require_serving_manifest: bool = False,
    require_weight_manifest: bool = False,
    compute_legacy_scopes: bool = False,
    allow_symlinks: bool = False,
    allow_identity_error: bool = False,
    verify_weight_content: bool = False,
):
    """Hold one open directory descriptor across verification with zero ``/proc/self/fd`` reads."""
    root = Path(model_dir)
    opened_root = root.resolve(strict=True) if allow_symlinks else root
    directory_fd, root_identity = _open_artifact_directory(opened_root)
    try:
        if verify_weight_content and (frozen_files is not None or allow_symlinks):
            raise ValueError("direct weight verification requires a real checkpoint directory")
        load_files = _load_signatures(directory_fd) if verify_weight_content else None
        cfg_entry = _read_top_file_bytes(
            opened_root,
            "config.json",
            dir_fd=directory_fd,
            frozen_files=frozen_files,
            allow_symlinks=allow_symlinks,
            max_bytes=16 * 1024 * 1024,
        )
        config_bytes = cfg_entry[0] if cfg_entry is not None else None
        config_stat = cfg_entry[1] if cfg_entry is not None else None

        manifest_frozen = (
            frozen_files.get(TESSERA_SERVING_MANIFEST_FILENAME)
            if frozen_files is not None
            else None
        )
        manifest_entry = (
            None
            if (frozen_files is not None and manifest_frozen is None and not require_serving_manifest)
            else read_serving_manifest_from_dir_fd(
                directory_fd,
                where=str(root),
                missing_ok=not require_serving_manifest,
                allow_unparsed=not require_serving_manifest,
                allow_symlinks=allow_symlinks,
                frozen_file=manifest_frozen,
            )
        )
        manifest_summary = (
            manifest_entry
            if isinstance(manifest_entry, Mapping) and manifest_entry.get("parsed", True)
            else None
        )
        manifest_sha256 = (
            manifest_entry["manifest_sha256"]
            if isinstance(manifest_entry, Mapping)
            else None
        )
        manifest_parse_error = (
            manifest_entry.get("parse_error")
            if isinstance(manifest_entry, Mapping)
            else None
        )
        manifest_stat = manifest_entry["manifest_stat"] if manifest_entry is not None else None

        identity_error: Exception | None = None
        weight_content_sha256: str | None = None
        weight_stats: dict[str, tuple[Any, ...]] = {}
        identity_signatures: dict[str, tuple[int, int, int, int, int]] = {}
        accepted: tuple[str, ...] = ()
        load_content_sha256 = None
        try:
            weight_content_sha256, weight_stats = _weight_content_sha256_from_dir_fd(
                directory_fd,
                opened_root,
                where=str(root),
                card=card,
                observed_weight_content=observed_weight_content,
                frozen_files=frozen_files,
                allow_symlinks=allow_symlinks,
                require_weight_manifest=require_weight_manifest,
                verify_weight_content=verify_weight_content,
            )
            prehashed: dict[str, tuple[int, str]] = {}
            absent_set: set[str] = set()
            if config_bytes is not None:
                prehashed["config.json"] = (len(config_bytes), bytes_sha256hex(config_bytes))
            else:
                absent_set.add("config.json")
            if manifest_entry is not None:
                prehashed[TESSERA_SERVING_MANIFEST_FILENAME] = (
                    manifest_entry["manifest_bytes"],
                    manifest_entry["manifest_sha256"],
                )
            else:
                absent_set.add(TESSERA_SERVING_MANIFEST_FILENAME)
            scopes = (
                ((False, False, False), (False, True, False), (False, False, True))
                if compute_legacy_scopes
                else ((False, False, False),)
            )
            accepted = tuple(
                _reference_model_sha(
                    opened_root,
                    *scope,
                    dir_fd=directory_fd,
                    frozen_files=frozen_files,
                    allow_symlinks=allow_symlinks,
                    prehashed_auxiliary=prehashed or None,
                    absent_auxiliary=frozenset(absent_set),
                    signatures=identity_signatures,
                )
                for scope in scopes
            )
            if load_files is not None:
                supplemental = {}
                for parent, name, rel, st in _load_entries(directory_fd):
                    if stat.S_ISREG(st.st_mode) and rel not in weight_stats and (
                        rel not in identity_signatures or rel == "quant_config.json"
                    ):
                        size, digest, sig = _hash_regular_in_dir_fd(parent, name, where=str(root))
                        if load_files.get(rel) != sig:
                            raise ValueError(f"{rel} changed while hashing the load files")
                        supplemental[rel] = (size, digest)
                load_content_sha256 = canonical_json_sha256(
                    [accepted[0], weight_content_sha256, supplemental], where="checkpoint load content"
                )
        except Exception as exc:
            if not allow_identity_error:
                raise
            identity_error = exc
        expected_weight_names = sorted(weight_stats) if identity_error is None else None

        def _check_single_file_unchanged(
            filename: str,
            present: bool,
            expected_sig: tuple[int, int, int, int, int] | None,
        ) -> list[str]:
            if frozen_files is not None:
                finfo = frozen_files.get(filename)
                if present and finfo is not None and callable(finfo.get("check_unchanged")):
                    if not finfo["check_unchanged"]():
                        return [f"{root}: frozen {filename} changed during snapshot"]
                return []
            if present:
                try:
                    cur = os.stat(filename, dir_fd=directory_fd, follow_symlinks=allow_symlinks)
                except OSError as exc:
                    return [f"{root}: {filename} disappeared during snapshot: {exc}"]
                if not stat.S_ISREG(cur.st_mode) or stat_signature(cur) != expected_sig:
                    return [f"{root}: {filename} changed during snapshot"]
                return []
            try:
                os.stat(filename, dir_fd=directory_fd, follow_symlinks=allow_symlinks)
            except FileNotFoundError:
                return []
            return [f"{root}: {filename} appeared during snapshot"]

        def check_unchanged() -> list[str]:
            drift: list[str] = []
            try:
                current_root = (
                    root.resolve(strict=True).lstat() if allow_symlinks else root.lstat()
                )
            except OSError as exc:
                drift.append(f"checkpoint directory disappeared during snapshot: {exc}")
            else:
                if (
                    not stat.S_ISDIR(current_root.st_mode)
                    or int(current_root.st_dev) != root_identity["device"]
                    or int(current_root.st_ino) != root_identity["inode"]
                ):
                    drift.append(f"checkpoint directory changed during snapshot: {root}")
            if load_files is not None and identity_error is None:
                if not drift and _load_signatures(directory_fd) != load_files:
                    drift.append(f"{root}: load files changed during snapshot")
                return drift
            drift.extend(
                _check_single_file_unchanged(
                    "config.json", config_bytes is not None, config_stat
                )
            )
            drift.extend(
                _check_single_file_unchanged(
                    TESSERA_SERVING_MANIFEST_FILENAME,
                    manifest_entry is not None,
                    manifest_stat,
                )
            )
            if frozen_files is None and identity_error is None:
                try:
                    # Every accepted scope's inputs: a legacy scope also hashes README/figures.
                    current = _identity_file_signatures(
                        directory_fd, opened_root,
                        _identity_excluded(compute_legacy_scopes, compute_legacy_scopes),
                        allow_symlinks=allow_symlinks)
                except (OSError, ValueError) as exc:
                    current = {"": (exc,)}
                drift.extend(
                    f"{root}: identity file {rel!r} changed during snapshot"
                    for rel in sorted(set(current) | set(identity_signatures))
                    if current.get(rel) != identity_signatures.get(rel)
                )
            if expected_weight_names is not None:
                _kind, current_weight_names = _weight_filenames_in_dir_fd(
                    directory_fd, frozen_files=frozen_files
                )
                if current_weight_names != expected_weight_names:
                    drift.append(f"{root}: weight file set changed during snapshot")
                else:
                    for wname, expected_sig in weight_stats.items():
                        if expected_sig[0] == "frozen":
                            assert frozen_files is not None
                            finfo = frozen_files.get(wname)
                            if finfo is None or (
                                callable(finfo.get("check_unchanged"))
                                and not finfo["check_unchanged"]()
                            ):
                                drift.append(
                                    f"{root}: frozen weight container {wname!r} changed during snapshot"
                                )
                            continue
                        try:
                            wst = os.stat(wname, dir_fd=directory_fd, follow_symlinks=allow_symlinks)
                        except OSError as exc:
                            drift.append(f"{root}: weight container {wname!r} disappeared: {exc}")
                        else:
                            if not stat.S_ISREG(wst.st_mode) or stat_signature(wst) != expected_sig[1]:
                                drift.append(
                                    f"{root}: weight container {wname!r} changed during snapshot"
                                )
            return drift

        def read_artifact_file(name: str, *, max_bytes: int | None = None) -> bytes:
            read = _read_top_file_bytes(
                root, name, dir_fd=directory_fd, frozen_files=frozen_files,
                allow_symlinks=allow_symlinks, max_bytes=max_bytes,
            )
            if read is None:
                raise FileNotFoundError(root / name)
            return read[0]

        yield {
            "read_artifact_file": read_artifact_file,
            "model_sha": accepted[0] if accepted else None,
            "accepted_model_shas": accepted,
            "weight_content_sha256": weight_content_sha256,
            "manifest_sha256": manifest_sha256,
            "manifest_summary": manifest_summary,
            "manifest_parse_error": manifest_parse_error,
            "config_bytes": config_bytes,
            "root_identity": root_identity,
            "dir_fd": directory_fd,
            "identity_error": identity_error,
            "load_content_sha256": load_content_sha256,
            "load_signatures": load_files,
            "check_unchanged": check_unchanged,
            "load_stat_sha256": lambda: _load_stat_sha256(
                root_identity,
                load_files if load_files is not None else [identity_signatures, weight_stats, manifest_stat],
                check_unchanged,
            ),
        }
    finally:
        os.close(directory_fd)


def _load_stat_sha256(root_identity, load_files, check_unchanged):
    """Bind the file identities seen before a load and refuse later changes."""
    drift = check_unchanged()
    if drift:
        raise ValueError(drift[0])
    return _load_signatures_sha256(root_identity, load_files)


def _load_signatures_sha256(root_identity, load_files):
    return canonical_json_sha256([root_identity, load_files], where="checkpoint load stats")


def _check_load_directory(path: Path, identity):
    current = path.lstat()
    if not stat.S_ISDIR(current.st_mode) or identity != {
        "device": current.st_dev, "inode": current.st_ino,
    }:
        raise ValueError(f"checkpoint directory changed during snapshot: {path}")


_LOAD_VIEW_LOCATION = "use a private 0700 PQ_LOAD_VIEW_DIR"


def _require_protected_path_chain(path: Path, *, outside=None) -> os.stat_result:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"load view requires an absolute path through real directories: {path}")
    trusted = {0, os.geteuid()}
    sticky_parent = False
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"load view path must use real directories at {component}. {_LOAD_VIEW_LOCATION}")
        if outside is not None and (info.st_dev, info.st_ino) in outside:
            raise ValueError(f"load view parent must be outside the checkpoint. {_LOAD_VIEW_LOCATION}")
        writable = bool(info.st_mode & 0o022)
        if (sticky_parent and info.st_uid not in trusted) or (
            (component != path or outside is not None)
            and (info.st_uid not in trusted or (writable and not info.st_mode & stat.S_ISVTX))
        ):
            raise ValueError(f"load view path permits an unsafe rename at {component}. {_LOAD_VIEW_LOCATION}")
        sticky_parent = writable
    return info


IMMUTABLE_RO_FS_TYPES = frozenset({"squashfs", "erofs", "iso9660", "cramfs"})


def _is_immutable_load_mount(path: Path, fd: int) -> bool:
    try:
        mount_id = descriptor_mount_id(fd)
    except (OSError, ValueError):
        return False
    mount = find_mount(path, table=MOUNTINFO_PATH, mount_id=mount_id, read_mount_id=descriptor_mount_id)
    return (mount is not None and mount.filesystem in IMMUTABLE_RO_FS_TYPES
            and mount.mount_read_only and mount.superblock_read_only and not mount.has_nested_mounts)


def _require_load_view_root(path: Path, fd: int, identity) -> None:
    info = _require_protected_path_chain(path)
    _check_load_directory(path, identity)
    if os.fstatvfs(fd).f_flag & os.ST_RDONLY:
        protected = _is_immutable_load_mount(path, fd)
    else:
        protected = info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o500
    if not protected:
        raise ValueError(f"load view directory must be private or on a read-only filesystem. {_LOAD_VIEW_LOCATION}")


def load_view_stat_sha256(path: Path, identity) -> str:
    """Verify the live directory identity and return its current file stat digest."""
    fd, opened = _open_artifact_directory(path)
    try:
        if opened != identity:
            raise ValueError(f"load view directory identity differs: {path}")
        _require_load_view_root(path, fd, identity)
        root_stat = stat_signature(os.fstat(fd))
        signatures = _load_signatures(fd)
        _require_load_view_root(path, fd, identity)
        if stat_signature(os.fstat(fd)) != root_stat:
            raise ValueError(f"load view directory changed during snapshot: {path}")
        return _load_signatures_sha256(identity, [root_stat, signatures])
    finally:
        os.close(fd)


_COPY_FALLBACK_ERRORS = {errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOSYS}


def _materialize_load_file(parent_fd, name, rel, expected, dest_fd, dest_device):
    with ExitStack() as stack:
        src, opened = _open_regular_nofollow(parent_fd, name)
        stack.callback(os.close, src)
        if stat_signature(opened) != expected:
            raise ValueError(f"{rel}: source load file changed before copying")
        dst = os.open(rel, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                      0o600, dir_fd=dest_fd)
        stack.callback(os.close, dst)
        cloned = False
        if opened.st_dev == dest_device:
            try:
                fcntl.ioctl(dst, 0x40049409, src)  # FICLONE
                cloned = True
            except OSError as exc:
                if exc.errno not in _COPY_FALLBACK_ERRORS:
                    raise
        if not cloned:
            remaining = opened.st_size
            copy_range = getattr(os, "copy_file_range", None)
            if copy_range is not None:
                try:
                    while remaining:
                        copied = copy_range(src, dst, min(remaining, 16 << 20))
                        if not copied:
                            break
                        remaining -= copied
                except OSError as exc:
                    if exc.errno not in _COPY_FALLBACK_ERRORS:
                        raise
            if remaining:
                with os.fdopen(os.dup(src), "rb") as reader, os.fdopen(os.dup(dst), "wb") as writer:
                    while remaining:
                        chunk = reader.read(min(remaining, 1 << 20))
                        if not chunk:
                            break
                        writer.write(chunk)
                        remaining -= len(chunk)
        if os.fstat(dst).st_size != opened.st_size or stat_signature(os.fstat(src)) != expected:
            raise ValueError(f"{rel}: source load file changed while copying")
        os.fchmod(dst, 0o400)


@contextmanager
def _private_load_view(source_fd, source_files, parent):
    with TemporaryDirectory(prefix=".pq-load-view-", dir=parent) as guard:
        path = Path(guard) / "view"
        path.mkdir(mode=0o700)
        directories = [path]
        try:
            dest_fd, dest_identity = _open_artifact_directory(path)
            try:
                for parent_fd, name, rel, st in _load_entries(source_fd):
                    if stat.S_ISDIR(st.st_mode):
                        os.mkdir(rel, 0o700, dir_fd=dest_fd)
                        directories.append(path / rel)
                    else:
                        _materialize_load_file(parent_fd, name, rel, source_files.get(rel),
                                               dest_fd, dest_identity["device"])
            finally:
                os.close(dest_fd)
            for directory in reversed(directories):
                directory.chmod(0o500)
            yield path
        finally:
            for directory in directories:
                with suppress(FileNotFoundError, NotImplementedError):
                    os.chmod(directory, 0o700, follow_symlinks=False)


@dataclass(frozen=True)
class VerifiedLoadView:
    path: Path
    snapshot: Mapping[str, Any]
    stat_sha256: str
    source_stat_sha256: str
    check_unchanged: Callable[[], None]


@contextmanager
def open_verified_load_view(model_dir: str | os.PathLike, *, require_weight_manifest: bool = False):
    """Verify a read-only load view and hold it until the engine finishes."""
    source = Path(model_dir).absolute()
    source_fd, source_identity = _open_artifact_directory(source)
    try:
        _check_load_directory(source, source_identity)
        _require_no_shipcard_stages(source, dir_fd=source_fd)
        source_directories = {(source_identity["device"], source_identity["inode"])}
        source_files = _load_signatures(source_fd, directories=source_directories)
        with ExitStack() as stack:
            path = source
            read_only = bool(os.fstatvfs(source_fd).f_flag & os.ST_RDONLY)
            if not (read_only and _is_immutable_load_mount(source, source_fd)):
                parent = os.environ.get("PQ_LOAD_VIEW_DIR")
                if not parent:
                    parent = gettempdir() if read_only else source.parent
                parent = Path(parent).absolute()
                _require_protected_path_chain(parent, outside=source_directories)
                path = stack.enter_context(_private_load_view(source_fd, source_files, parent))

            root_stat = stat_signature(path.lstat())
            snapshot = stack.enter_context(open_checkpoint_snapshot(
                path, require_weight_manifest=require_weight_manifest, verify_weight_content=True,
            ))
            check_checkpoint_load_config(snapshot)
            source_stat_sha256 = _load_signatures_sha256(source_identity, source_files)
            view_id = snapshot["root_identity"]
            stat_sha256 = load_view_stat_sha256(path, view_id)
            snapshot["load_stat_sha256"]()
            if stat_signature(path.lstat()) != root_stat:
                raise ValueError(f"load view directory changed while hashing: {path}")

            def check_unchanged():
                if load_view_stat_sha256(path, view_id) != stat_sha256:
                    raise ValueError(f"{path}: load files changed during snapshot")
                _check_load_directory(source, source_identity)
                _require_no_shipcard_stages(source, dir_fd=source_fd)
                if _load_signatures(source_fd) != source_files:
                    raise ValueError(f"{source}: load files changed during snapshot")

            check_unchanged()
            yield VerifiedLoadView(path, snapshot, stat_sha256, source_stat_sha256, check_unchanged)
            check_unchanged()
    finally:
        os.close(source_fd)


def snapshot_checkpoint_identity(
    model_dir: str | os.PathLike,
    *,
    card: Mapping[str, Any] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    require_serving_manifest: bool = False,
    allow_symlinks: bool = False,
) -> dict[str, Any]:
    """Bind ``model_sha``, ``weight_content_sha256``, and serving manifest from one open directory."""
    with open_checkpoint_snapshot(
        model_dir,
        card=card,
        observed_weight_content=observed_weight_content,
        frozen_files=frozen_files,
        require_serving_manifest=require_serving_manifest,
        compute_legacy_scopes=False,
        allow_symlinks=allow_symlinks,
    ) as snap:
        drift = snap["check_unchanged"]()
        if drift:
            raise ValueError(drift[0])
        return {
            "model_sha": snap["model_sha"],
            "weight_content_sha256": snap["weight_content_sha256"],
            "manifest_sha256": snap["manifest_sha256"],
            "manifest_summary": snap["manifest_summary"],
            "manifest_parse_error": snap["manifest_parse_error"],
            "config_bytes": snap["config_bytes"],
            "root_identity": snap["root_identity"],
        }


def accepted_model_shas(model_dir: str | os.PathLike) -> tuple[str, ...]:
    """Current identity and historical scopes that bind at least as much.

    The old native size-only scope cannot demonstrate weight or auxiliary
    integrity. README and figure scopes retain their stronger content claims.
    """
    # Current; cards stamped while `README.md` was hashed; while the figures were hashed.
    return tuple(_model_shas(model_dir, ((False, False, False), (False, True, False), (False, False, True))))


def artifact_bytes(model_dir: str | os.PathLike) -> int:
    """Exact weight + codebook payload footprint (what the box must hold)."""
    root = Path(model_dir)
    total = 0
    for pattern in ("*.safetensors", "*.gguf", "*.pqcb"):
        for p in root.glob(pattern):
            total += p.stat().st_size
    return int(total)


def build_weight_content_manifest(model_dir: str | os.PathLike) -> dict[str, Any]:
    """Hash each finished safetensors container once at the export boundary."""
    engine = shipcard_rs.shipcard_engine()
    root = Path(model_dir)
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors weights to attest under {root}")
    return shipcard_rs.native_or_reference(
        engine, "weight_manifest", lambda: _reference_weight_content_manifest(root, files), root=root,
        exact={"schema": WEIGHT_CONTENT_MANIFEST_SCHEMA, "algorithm": "sha256"})


def _reference_weight_content_manifest(root: Path, files: list[Path]) -> dict[str, Any]:
    before = weight_stat_attestation(root)
    manifest = {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {
            path.name: {
                "bytes": int(path.stat().st_size),
                "sha256": file_sha256hex(path),
            }
            for path in files
        },
    }
    if weight_stat_attestation(root) != before:
        raise ValueError("weight files changed while building their content manifest")
    return manifest


def read_weight_content_manifest(
    model_dir: str | os.PathLike,
    *,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
    weight_sizes: Mapping[str, int] | None = None,
) -> Mapping[str, Any] | None:
    """Read an exact claim from the native sidecar or existing export metadata."""
    root = Path(model_dir)
    embedded = None
    quant_read = _read_top_file_bytes(
        root,
        "quant_config.json",
        dir_fd=dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
    )
    if quant_read is not None:
        quant = _strict_json_object(quant_read[0], where=str(root / "quant_config.json"))
        provenance = quant.get("provenance")
        if isinstance(provenance, Mapping):
            embedded = provenance.get("weight_content_manifest")
    sidecar_read = _read_top_file_bytes(
        root,
        WEIGHT_CONTENT_MANIFEST_FILENAME,
        dir_fd=dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
    )
    manifest = (
        _strict_json_object(sidecar_read[0], where=str(root / WEIGHT_CONTENT_MANIFEST_FILENAME))
        if sidecar_read is not None
        else embedded
    )
    if sidecar_read is not None and embedded is not None and manifest != embedded:
        raise ValueError("native and embedded weight content manifests conflict")
    if manifest is not None:
        _validate_weight_content_manifest(
            manifest,
            weight_sizes if weight_sizes is not None else _top_file_sizes(
                root,
                ".safetensors",
                dir_fd=dir_fd,
                frozen_files=frozen_files,
                allow_symlinks=allow_symlinks,
            ),
            where=root,
        )
    return manifest


def _validate_weight_content_manifest(
    manifest: object,
    weights: Mapping[str, int],
    *,
    where: str | os.PathLike,
) -> None:
    if not isinstance(manifest, Mapping) or manifest.get(
        "schema"
    ) != WEIGHT_CONTENT_MANIFEST_SCHEMA or manifest.get("algorithm") != "sha256":
        raise ValueError(f"invalid weight content manifest in {where}")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or set(files) != set(weights):
        raise ValueError(
            f"weight content manifest file set differs from weights in {where}"
        )
    for name, expected_bytes in weights.items():
        row = files.get(name)
        if not isinstance(row, Mapping) or row.get("bytes") != expected_bytes or not (
            isinstance(row.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256")))
        ):
            raise ValueError(
                f"invalid weight content manifest entry for {name!r} in {where}"
            )


def _content_stat(st: os.stat_result) -> dict[str, int]:
    return {
        "device": int(st.st_dev),
        "inode": int(st.st_ino),
        "bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }


def _closed_weight_content_manifest(
    manifest: object,
    *,
    where: str | os.PathLike,
) -> dict[str, dict[str, object]]:
    if (
        not isinstance(manifest, Mapping)
        or set(manifest) != {"schema", "algorithm", "files"}
        or manifest.get("schema") != WEIGHT_CONTENT_MANIFEST_SCHEMA
        or manifest.get("algorithm") != "sha256"
    ):
        raise ValueError(f"invalid closed weight content manifest in {where}")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"empty weight content manifest in {where}")
    normalized: dict[str, dict[str, object]] = {}
    for name, row in files.items():
        if (
            not isinstance(name, str)
            or not name.endswith(".safetensors")
            or Path(name).name != name
            or not isinstance(row, Mapping)
            or set(row) != {"bytes", "sha256"}
            or type(row.get("bytes")) is not int
            or row.get("bytes") < 0
            or not isinstance(row.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
        ):
            raise ValueError(
                f"invalid closed weight content manifest entry {name!r} in {where}"
            )
        normalized[name] = {
            "bytes": int(row["bytes"]),
            "sha256": str(row["sha256"]),
        }
    return dict(sorted(normalized.items()))


def _closed_tensor_digest_ledger(
    ledger: object,
    *,
    where: str | os.PathLike,
) -> dict[str, str]:
    if not isinstance(ledger, Mapping) or not ledger:
        raise ValueError(f"empty tensor digest ledger in {where}")
    normalized = {str(name): str(digest) for name, digest in ledger.items()}
    if (
        len(normalized) != len(ledger)
        or any(not name for name in normalized)
        or any(
            re.fullmatch(r"[0-9a-f]{64}", digest) is None
            for digest in normalized.values()
        )
    ):
        raise ValueError(f"invalid tensor digest ledger in {where}")
    return dict(sorted(normalized.items()))


def _strict_json_object(raw: bytes, *, where: str, parse_float=float) -> Mapping[str, Any]:
    def _pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"{where}: duplicate JSON key {key!r}")
            out[key] = value
        return out

    def _constant(value: str) -> None:
        raise ValueError(f"{where}: nonfinite JSON constant {value!r}")

    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=parse_float,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{where}: invalid safetensors header JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{where}: safetensors header must be an object")
    return payload


def safetensors_header_spans(
    raw_header: bytes,
    *,
    data_bytes: int,
    where: str,
) -> tuple[tuple[int, int, str], ...]:
    """Validate one header and return its exact contiguous payload geometry."""

    header = _strict_json_object(raw_header, where=where)
    spans: list[tuple[int, int, str]] = []
    for tensor_name, descriptor in header.items():
        if tensor_name == "__metadata__":
            if not isinstance(descriptor, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in descriptor.items()
            ):
                raise ValueError(
                    f"{where}: __metadata__ must be a string-to-string object"
                )
            continue
        offsets = descriptor.get("data_offsets") if isinstance(
            descriptor, Mapping
        ) else None
        dtype = descriptor.get("dtype") if isinstance(
            descriptor, Mapping
        ) else None
        shape = descriptor.get("shape") if isinstance(
            descriptor, Mapping
        ) else None
        if (
            not isinstance(tensor_name, str)
            or not tensor_name
            or not isinstance(descriptor, Mapping)
            or set(descriptor) != {"dtype", "shape", "data_offsets"}
            or dtype not in _SAFETENSORS_DTYPE_BITS
            or not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
        ):
            raise ValueError(f"{where}: invalid tensor header {tensor_name!r}")
        start, end = offsets
        if not 0 <= start <= end <= data_bytes:
            raise ValueError(f"{where}: invalid data span for {tensor_name!r}")
        expected_bytes = (
            int(math.prod(shape)) * _SAFETENSORS_DTYPE_BITS[str(dtype)] + 7
        ) // 8
        if end - start != expected_bytes:
            raise ValueError(
                f"{where}: tensor {tensor_name!r} span is {end - start}B but "
                f"{dtype}{tuple(shape)} requires {expected_bytes}B"
            )
        spans.append((start, end, tensor_name))
    spans.sort()
    if not spans:
        raise ValueError(f"{where}: safetensors container has no tensors")
    cursor = 0
    for start, end, tensor_name in spans:
        if start != cursor:
            relation = "overlaps" if start < cursor else "leaves a gap after"
            raise ValueError(
                f"{where}: tensor {tensor_name!r} {relation} the preceding "
                f"data span (expected offset {cursor}, got {start})"
            )
        cursor = end
    if cursor != data_bytes:
        raise ValueError(
            f"{where}: tensor spans end at {cursor}B but data area is "
            f"{data_bytes}B"
        )
    return tuple(spans)


def _read_exact_fd(
    fd: int,
    length: int,
    *,
    digest: Any,
    tensor_digest: Any | None = None,
    capture: bool = False,
) -> tuple[bytes, int]:
    chunks: list[bytes] = []
    remaining = int(length)
    calls = 0
    while remaining:
        chunk = os.read(fd, min(1024 * 1024, remaining))
        calls += 1
        if not chunk:
            raise ValueError("truncated safetensors content during verification")
        digest.update(chunk)
        if tensor_digest is not None:
            tensor_digest.update(chunk)
        if capture:
            chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks), calls


def _verify_open_safetensors_fd(
    fd: int,
    *,
    name: str,
    initial_stat: os.stat_result,
) -> tuple[dict[str, object], int, int]:
    """Hash one container and all tensor spans in one forward traversal."""

    full_digest = hashlib.sha256()
    raw_length, read_calls = _read_exact_fd(
        fd, 8, digest=full_digest, capture=True
    )
    header_length = safetensors_prefix_length(
        raw_length, int(initial_stat.st_size), max_bytes=_MAX_SAFETENSORS_HEADER_BYTES,
        short_error="truncated safetensors content during verification",
        range_error=lambda length: f"{name}: invalid safetensors header length {length}")
    raw_header, calls = _read_exact_fd(
        fd, header_length, digest=full_digest, capture=True
    )
    read_calls += calls
    data_bytes = int(initial_stat.st_size) - 8 - header_length
    spans = safetensors_header_spans(
        raw_header,
        data_bytes=data_bytes,
        where=name,
    )
    tensor_digests: dict[str, str] = {}
    bytes_read = 8 + header_length
    for start, end, tensor_name in spans:
        tensor_digest = hashlib.sha256()
        _ignored, calls = _read_exact_fd(
            fd,
            end - start,
            digest=full_digest,
            tensor_digest=tensor_digest,
        )
        read_calls += calls
        bytes_read += end - start
        tensor_digests[tensor_name] = tensor_digest.hexdigest()
    final_stat = os.fstat(fd)
    if _content_stat(final_stat) != _content_stat(initial_stat):
        raise ValueError(f"{name}: file stat changed during content verification")
    return {
        "stat": _content_stat(final_stat),
        "sha256": full_digest.hexdigest(),
        "tensor_sha256": dict(sorted(tensor_digests.items())),
    }, bytes_read, read_calls


def _open_artifact_directory(root: Path) -> tuple[int, dict[str, int]]:
    before = root.lstat()
    if not stat.S_ISDIR(before.st_mode) or root.is_symlink():
        raise ValueError(f"artifact root must be a real directory: {root}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    directory_fd = os.open(root, flags)
    opened = os.fstat(directory_fd)
    if _content_stat(opened) != _content_stat(before):
        os.close(directory_fd)
        raise ValueError(f"artifact root changed while opening: {root}")
    return directory_fd, {
        "device": int(opened.st_dev),
        "inode": int(opened.st_ino),
    }


def _current_safetensors_names(directory_fd: int) -> list[str]:
    return sorted(
        name for name in _list_checkpoint_directory(directory_fd)
        if isinstance(name, str) and name.endswith(".safetensors")
    )


def _open_regular_nofollow(
    directory_fd: int | None,
    name: str | os.PathLike,
    *,
    allow_symlinks: bool = False,
    kind: str = "weight container",
) -> tuple[int, os.stat_result]:
    # O_NONBLOCK: opening a FIFO must not wait for a writer; fstat then refuses it.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | (0 if allow_symlinks else getattr(os, "O_NOFOLLOW", 0))
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(name, flags, dir_fd=directory_fd)
    except OSError as exc:
        if directory_fd is None:
            raise
        raise ValueError(f"cannot safely open {kind} {name!r}: {exc}") from exc
    opened = os.fstat(fd)
    if not stat.S_ISREG(opened.st_mode):
        os.close(fd)
        raise ValueError(f"{kind} is not a regular file: {name!r}")
    return fd, opened


def _read_safetensors_containers(root: Path, expected_names: list[str]) -> list[Any]:
    """Hash each named container once; ``[root identity, files, bytes, calls]``."""
    directory_fd, root_identity = _open_artifact_directory(root)
    files: dict[str, dict[str, object]] = {}
    content_bytes_read = 0
    read_calls = 0
    try:
        names = _current_safetensors_names(directory_fd)
        if names != expected_names:
            raise ValueError(
                f"safetensors set differs from weight manifest in {root}"
            )
        for name in names:
            fd, opened = _open_regular_nofollow(directory_fd, name)
            try:
                record, bytes_read, calls = _verify_open_safetensors_fd(
                    fd, name=name, initial_stat=opened
                )
            finally:
                os.close(fd)
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(current.st_mode) or (
                _content_stat(current) != record["stat"]
            ):
                raise ValueError(
                    f"{name}: path changed during content verification"
                )
            files[name] = record
            content_bytes_read += bytes_read
            read_calls += calls
        if _current_safetensors_names(directory_fd) != names:
            raise ValueError(
                f"safetensors namespace changed during verification: {root}"
            )
        current_root = root.lstat()
        if (
            not stat.S_ISDIR(current_root.st_mode)
            or int(current_root.st_dev) != root_identity["device"]
            or int(current_root.st_ino) != root_identity["inode"]
        ):
            raise ValueError(f"artifact root changed during verification: {root}")
    finally:
        os.close(directory_fd)
    return [root_identity, files, content_bytes_read, read_calls]


def verify_safetensors_content_once(
    model_dir: str | os.PathLike,
    *,
    expected_weight_manifest: Mapping[str, Any] | None,
    expected_tensor_sha256: Mapping[str, str],
    expected_tensor_to_file: Mapping[str, str] | None = None,
    expected_files: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Verify container and tensor hashes in one sequential pass per shard.

    The returned receipt is process-local no-clobber evidence.  It is never an
    artifact wire field: inode and timestamp bindings deliberately become
    invalid after a copy, at which point an independent validator performs one
    fresh pass over the copied containers.
    """

    engine = shipcard_rs.shipcard_engine()
    root = Path(model_dir)
    manifest_files = (
        _closed_weight_content_manifest(expected_weight_manifest, where=root)
        if expected_weight_manifest is not None
        else None
    )
    expected_names = (
        sorted(str(name) for name in expected_files)
        if expected_files is not None
        else (sorted(manifest_files) if manifest_files is not None else None)
    )
    if expected_names is None or not expected_names or (
        len(set(expected_names)) != len(expected_names)
        or any(Path(name).name != name for name in expected_names)
    ):
        raise ValueError(
            f"one-pass verification requires exact container names in {root}"
        )
    if manifest_files is not None and expected_names != sorted(manifest_files):
        raise ValueError(
            f"expected container names differ from weight manifest in {root}"
        )
    expected_tensors = _closed_tensor_digest_ledger(
        expected_tensor_sha256, where=root
    )
    root_identity, files, content_bytes_read, read_calls = shipcard_rs.native_or_reference(
        engine,
        "verify_safetensors", lambda: _read_safetensors_containers(root, expected_names),
        root=root, names=expected_names)

    observed_manifest = {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {
            name: {
                "bytes": row["stat"]["bytes"],
                "sha256": row["sha256"],
            }
            for name, row in sorted(files.items())
        },
    }
    if expected_weight_manifest is not None and (
        observed_manifest != dict(expected_weight_manifest)
    ):
        raise ValueError(
            f"weight content manifest differs from finalized bytes in {root}"
        )
    observed_tensors = {
        tensor_name: digest
        for row in files.values()
        for tensor_name, digest in row["tensor_sha256"].items()
    }
    if dict(sorted(observed_tensors.items())) != expected_tensors:
        raise ValueError(
            f"tensor digest ledger differs from finalized bytes in {root}"
        )
    if expected_tensor_to_file is not None:
        normalized_map = {
            str(name): str(filename)
            for name, filename in expected_tensor_to_file.items()
        }
        observed_map = {
            tensor_name: filename
            for filename, row in files.items()
            for tensor_name in row["tensor_sha256"]
        }
        if normalized_map != dict(sorted(observed_map.items())):
            raise ValueError(
                f"tensor-to-shard map differs from finalized headers in {root}"
            )
    return {
        "schema": SAFETENSORS_CONTENT_RECEIPT_SCHEMA,
        "source": "verified_read",
        "content_read_passes": 1,
        "content_bytes_read": int(content_bytes_read),
        "read_calls": int(read_calls),
        "root": root_identity,
        "files": files,
    }


def capture_attested_safetensors_write_receipt(
    model_dir: str | os.PathLike,
    *,
    weight_manifest: Mapping[str, Any],
    tensor_sha256: Mapping[str, str],
    tensor_to_file: Mapping[str, str],
) -> dict[str, Any]:
    """Capture no-clobber stats for bytes hashed by an atomic writer.

    This function does not infer or hash content.  Its digest arguments must
    come from the writer that fed the same bytes to the just-published files.
    The receipt's inode/stat binding is rechecked before strict finalization,
    so any intervening path swap or mutation invalidates the zero-reread path.
    """

    root = Path(model_dir)
    manifest_files = _closed_weight_content_manifest(weight_manifest, where=root)
    tensor_ledger = _closed_tensor_digest_ledger(tensor_sha256, where=root)
    normalized_map = {
        str(name): str(filename) for name, filename in tensor_to_file.items()
    }
    if (
        len(normalized_map) != len(tensor_to_file)
        or set(normalized_map) != set(tensor_ledger)
        or set(normalized_map.values()) != set(manifest_files)
        or any(
            Path(filename).name != filename
            for filename in normalized_map.values()
        )
    ):
        raise ValueError(
            f"attested writer tensor-to-file map is incomplete in {root}"
        )
    directory_fd, root_identity = _open_artifact_directory(root)
    files: dict[str, dict[str, object]] = {}
    try:
        names = _current_safetensors_names(directory_fd)
        if names != sorted(manifest_files):
            raise ValueError(
                f"safetensors set differs from attested writer output in {root}"
            )
        for name in names:
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(current.st_mode):
                raise ValueError(
                    f"attested weight container is not regular: {name!r}"
                )
            expected_file = manifest_files[name]
            if int(current.st_size) != expected_file["bytes"]:
                raise ValueError(
                    f"attested weight size changed before receipt: {name!r}"
                )
            files[name] = {
                "stat": _content_stat(current),
                "sha256": expected_file["sha256"],
                "tensor_sha256": {
                    tensor_name: tensor_ledger[tensor_name]
                    for tensor_name, filename in sorted(normalized_map.items())
                    if filename == name
                },
            }
        if _current_safetensors_names(directory_fd) != names:
            raise ValueError(
                f"safetensors namespace changed while capturing receipt: {root}"
            )
        current_root = root.lstat()
        if (
            not stat.S_ISDIR(current_root.st_mode)
            or int(current_root.st_dev) != root_identity["device"]
            or int(current_root.st_ino) != root_identity["inode"]
        ):
            raise ValueError(f"artifact root changed while capturing receipt: {root}")
    finally:
        os.close(directory_fd)
    return {
        "schema": SAFETENSORS_CONTENT_RECEIPT_SCHEMA,
        "source": "attested_write",
        "content_read_passes": 0,
        "content_bytes_read": 0,
        "read_calls": 0,
        "root": root_identity,
        "files": files,
    }


def validate_safetensors_content_receipt(
    model_dir: str | os.PathLike,
    receipt: Mapping[str, Any],
    *,
    expected_weight_manifest: Mapping[str, Any],
    expected_tensor_sha256: Mapping[str, str],
    expected_tensor_to_file: Mapping[str, str],
) -> None:
    """Reuse a content receipt only while every bound path stat is unchanged."""

    root = Path(model_dir)
    if (
        not isinstance(receipt, Mapping)
        or set(receipt) != {
            "schema",
            "source",
            "content_read_passes",
            "content_bytes_read",
            "read_calls",
            "root",
            "files",
        }
        or receipt.get("schema") != SAFETENSORS_CONTENT_RECEIPT_SCHEMA
        or receipt.get("source") not in {"attested_write", "verified_read"}
        or type(receipt.get("content_read_passes")) is not int
        or receipt.get("content_read_passes") not in {0, 1}
        or type(receipt.get("content_bytes_read")) is not int
        or receipt.get("content_bytes_read") < 0
        or type(receipt.get("read_calls")) is not int
        or receipt.get("read_calls") < 0
    ):
        raise ValueError(f"invalid safetensors content receipt in {root}")
    if receipt.get("source") == "attested_write" and (
        receipt.get("content_read_passes") != 0
        or receipt.get("content_bytes_read") != 0
        or receipt.get("read_calls") != 0
    ):
        raise ValueError(f"invalid attested-write pass accounting in {root}")
    if receipt.get("source") == "verified_read" and (
        receipt.get("content_read_passes") != 1
        or receipt.get("content_bytes_read") <= 0
        or receipt.get("read_calls") <= 0
    ):
        raise ValueError(f"invalid verified-read pass accounting in {root}")
    root_record = receipt.get("root")
    files = receipt.get("files")
    if (
        not isinstance(root_record, Mapping)
        or set(root_record) != {"device", "inode"}
        or any(type(root_record.get(key)) is not int for key in root_record)
        or not isinstance(files, Mapping)
        or not files
    ):
        raise ValueError(f"invalid safetensors content receipt scope in {root}")
    manifest_files = _closed_weight_content_manifest(
        expected_weight_manifest, where=root
    )
    tensor_ledger = _closed_tensor_digest_ledger(
        expected_tensor_sha256, where=root
    )
    normalized_map = {
        str(name): str(filename)
        for name, filename in expected_tensor_to_file.items()
    }
    if set(normalized_map) != set(tensor_ledger):
        raise ValueError(f"expected tensor-to-file map is incomplete in {root}")
    directory_fd, current_root_record = _open_artifact_directory(root)
    try:
        if current_root_record != dict(root_record):
            raise ValueError(f"artifact root differs from content receipt: {root}")
        names = _current_safetensors_names(directory_fd)
        if names != sorted(files) or names != sorted(manifest_files):
            raise ValueError(
                f"safetensors set differs from content receipt in {root}"
            )
        observed_tensors: dict[str, str] = {}
        observed_map: dict[str, str] = {}
        for name in names:
            row = files.get(name)
            row_stat = row.get("stat") if isinstance(row, Mapping) else None
            row_tensors = row.get("tensor_sha256") if isinstance(
                row, Mapping
            ) else None
            if (
                not isinstance(row, Mapping)
                or set(row) != {"stat", "sha256", "tensor_sha256"}
                or not isinstance(row_stat, Mapping)
                or set(row_stat) != {
                    "device", "inode", "bytes", "mtime_ns", "ctime_ns"
                }
                or any(type(row_stat.get(key)) is not int for key in row_stat)
                or not isinstance(row.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
                or not isinstance(row_tensors, Mapping)
            ):
                raise ValueError(
                    f"invalid safetensors content receipt row {name!r} in {root}"
                )
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(current.st_mode) or (
                _content_stat(current) != dict(row_stat)
            ):
                raise ValueError(
                    f"weight container changed after content receipt: {name!r}"
                )
            expected_file = manifest_files[name]
            if (
                row["sha256"] != expected_file["sha256"]
                or row_stat["bytes"] != expected_file["bytes"]
            ):
                raise ValueError(
                    f"weight manifest differs from content receipt: {name!r}"
                )
            normalized_row = _closed_tensor_digest_ledger(
                row_tensors, where=f"{root}/{name}"
            )
            for tensor_name, digest in normalized_row.items():
                if tensor_name in observed_tensors:
                    raise ValueError(
                        f"tensor appears in multiple receipt shards: {tensor_name!r}"
                    )
                observed_tensors[tensor_name] = digest
                observed_map[tensor_name] = name
        if _current_safetensors_names(directory_fd) != names:
            raise ValueError(
                f"safetensors namespace changed while checking receipt: {root}"
            )
        if dict(sorted(observed_tensors.items())) != tensor_ledger:
            raise ValueError(f"tensor ledger differs from content receipt in {root}")
        if dict(sorted(observed_map.items())) != dict(sorted(normalized_map.items())):
            raise ValueError(
                f"tensor-to-file map differs from content receipt in {root}"
            )
    finally:
        os.close(directory_fd)


def safetensors_content_receipt_manifest(
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the portable content manifest from a validated-style receipt."""

    files = receipt.get("files") if isinstance(receipt, Mapping) else None
    if not isinstance(files, Mapping) or not files:
        raise ValueError("safetensors content receipt has no file rows")
    return {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {
            str(name): {
                "bytes": int(row["stat"]["bytes"]),
                "sha256": str(row["sha256"]),
            }
            for name, row in sorted(files.items())
        },
    }


def weight_stat_attestation(
    model_dir: str | os.PathLike,
    *,
    _dir_fd: int | None = None,
    allow_symlinks: bool = False,
    _return_signatures: bool = False,
) -> Any:
    """Cheap post-hash mutation detector for the large weight containers."""
    root = Path(model_dir)
    files_map: dict[str, dict[str, int]] = {}
    signatures: dict[str, tuple[int, int, int, int, int]] = {}
    if _dir_fd is not None:
        for name in _current_safetensors_names(_dir_fd):
            info = os.stat(name, dir_fd=_dir_fd, follow_symlinks=allow_symlinks)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"{root}: weight container {name!r} is not a regular file")
            files_map[name] = {
                "bytes": int(info.st_size),
                "mtime_ns": int(info.st_mtime_ns),
                "ctime_ns": int(info.st_ctime_ns),
            }
            signatures[name] = stat_signature(info)
    else:
        for path in sorted(root.glob("*.safetensors")):
            info = path.stat()
            files_map[path.name] = {
                "bytes": int(info.st_size),
                "mtime_ns": int(info.st_mtime_ns),
                "ctime_ns": int(info.st_ctime_ns),
            }
            signatures[path.name] = stat_signature(info)
    attestation = {
        "schema": WEIGHT_STAT_ATTESTATION_SCHEMA,
        "files": files_map,
    }
    if _return_signatures:
        return attestation, signatures
    return attestation


def assert_weight_stat_attestation(
    card: Mapping[str, Any],
    model_dir: str | os.PathLike,
    *,
    observed_weight_content: Mapping[str, Any] | None = None,
    _dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
    allow_symlinks: bool = False,
    _return_signatures: bool = False,
) -> dict[str, tuple[int, int, int, int, int]] | None:
    """Fail if a weight changed after the card bound its exact content claim."""
    root = Path(model_dir)
    # One stat per shard: the attestation's own stats also size the manifest check.
    observed = sigs = None
    if frozen_files is None:
        observed, sigs = weight_stat_attestation(
            model_dir, _dir_fd=_dir_fd, allow_symlinks=allow_symlinks, _return_signatures=True)
        sizes = {name: row["bytes"] for name, row in observed["files"].items()}
    else:
        sizes = _top_file_sizes(root, ".safetensors", frozen_files=frozen_files)
    manifest = read_weight_content_manifest(
        root,
        dir_fd=_dir_fd,
        frozen_files=frozen_files,
        allow_symlinks=allow_symlinks,
        weight_sizes=sizes,
    )
    if manifest is None and sizes:
        raise ValueError("artifact carries no exact weight content manifest; re-attest and replay measurements")
    if observed_weight_content is not None:
        if observed_weight_content != manifest:
            raise ValueError("observed weight content differs from the immutable export manifest")
        return None

    def _rehash() -> tuple[dict[str, Any], dict[str, tuple[int, int, int, int, int]]]:
        if _dir_fd is not None:
            names = _current_safetensors_names(_dir_fd)
            return _hash_weight_files_from_dir_fd(
                _dir_fd, names, where=str(root), allow_symlinks=allow_symlinks
            )
        return build_weight_content_manifest(root), {}

    expected = card.get("weight_stat_attestation")
    if expected is None:
        if manifest is not None:
            hashed, sigs = _rehash()
            if hashed != manifest:
                raise ValueError("weight content differs from the immutable export manifest")
            return sigs if _return_signatures else None
        return {} if _return_signatures else None
    if not isinstance(expected, Mapping) or expected.get(
        "schema"
    ) != WEIGHT_STAT_ATTESTATION_SCHEMA:
        raise ValueError("shipcard carries an invalid weight stat attestation")
    if observed is None:
        observed, sigs = weight_stat_attestation(
            model_dir,
            _dir_fd=_dir_fd,
            allow_symlinks=allow_symlinks,
            _return_signatures=True,
        )
    if observed != expected:
        if manifest is None:
            raise ValueError("weight file stats changed and content differs from the immutable export manifest")
        hashed, rehashed_sigs = _rehash()
        if hashed != manifest:
            raise ValueError("weight file stats changed and content differs from the immutable export manifest")
        return rehashed_sigs if _return_signatures else None
    return sigs if _return_signatures else None


def reattest_weight_stats(
    shipcard_path: str | os.PathLike,
    model_dir: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Rehash a copy, or give an unproved historical artifact a fresh identity.

    An identity upgrade leaves historical slot records intact but stale. Their
    old model_sha cannot close the fresh card until measurements are replayed.
    """
    path = Path(shipcard_path)
    root = Path(model_dir) if model_dir is not None else path.resolve().parent

    def reattest(card):
        before = weight_stat_attestation(root)
        expected = read_weight_content_manifest(root)
        observed = build_weight_content_manifest(root)
        if expected is not None and observed != expected:
            raise ValueError(
                "weight content differs from the immutable export manifest; "
                "refusing to refresh the stat attestation"
            )
        expected_model_sha = card.get("model_sha")
        accepted = set(accepted_model_shas(root))
        if expected is None:
            accepted.add(compute_model_sha(root, legacy_native_scope=True))
        if expected_model_sha not in accepted:
            raise ValueError("copied artifact model_sha differs from the shipcard")
        if expected is None:
            _write_weight_content_manifest(root, observed)
            card["model_sha"] = compute_model_sha(root)
            card["weight_identity_upgrade"] = {
                "previous_model_sha": expected_model_sha,
                "model_sha": card["model_sha"], "measurements_require_replay": True,
            }
        if weight_stat_attestation(root) != before:
            raise ValueError("weight files changed during re-attestation")
        card["weight_stat_attestation"] = before
        card["updated"] = _now()

    return update_shipcard(path, reattest, artifact_dir=root)


def _write_weight_content_manifest(root: Path, manifest: Mapping[str, Any]) -> None:
    from .cost_stage_checkpoint import atomic_write_bytes
    from .digests import indent2_json_file_bytes
    atomic_write_bytes(root / WEIGHT_CONTENT_MANIFEST_FILENAME, indent2_json_file_bytes(manifest))


def file_sha256(path: str | os.PathLike) -> str | None:
    try:
        return file_sha256hex(path)
    except Exception:
        return None


def git_provenance(repo: str | os.PathLike | None = None) -> dict[str, Any]:
    """``{commit, dirty}`` for the tree that produced this record.

    Read-only Docker exports may have the source mounted without usable
    worktree metadata.  In that case the launch boundary can pass the same
    exact commit override used by producer identities plus an independently
    preflighted dirty bit.  When git is available, both overrides are checked
    against it rather than silently replacing contradictory observations.
    """
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]

    def _run(cmd: list[str]) -> str | None:
        try:
            return subprocess.run(
                cmd, cwd=root, check=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            ).stdout.strip()
        except Exception:
            return None

    commit_override = str(os.environ.get(
        "PRISMAQUANT_IDENTITY_GIT_COMMIT", ""
    )).strip().lower()
    if commit_override and re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit_override
    ) is None:
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_COMMIT must be a full 40- or "
            "64-character hexadecimal commit id"
        )
    dirty_override_raw = str(os.environ.get(
        "PRISMAQUANT_IDENTITY_GIT_DIRTY", ""
    )).strip().lower()
    dirty_values = {
        "0": False, "false": False, "no": False,
        "1": True, "true": True, "yes": True,
    }
    if dirty_override_raw and dirty_override_raw not in dirty_values:
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_DIRTY must be one of "
            "0/1/false/true/no/yes"
        )

    observed_commit = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--short"])
    observed_dirty = None if status is None else bool(status)
    if (
        commit_override
        and observed_commit is not None
        and observed_commit.lower() != commit_override
    ):
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_COMMIT contradicts the mounted "
            f"worktree HEAD {observed_commit}"
        )
    dirty_override = (
        dirty_values[dirty_override_raw] if dirty_override_raw else None
    )
    if (
        dirty_override is not None
        and observed_dirty is not None
        and observed_dirty != dirty_override
    ):
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_DIRTY contradicts the mounted "
            f"worktree dirty={observed_dirty}"
        )
    return {
        "commit": commit_override or observed_commit,
        "dirty": (
            dirty_override if dirty_override is not None else observed_dirty
        ),
    }


def _canonical_json(obj: Any) -> str:
    from .digests import DIRECT_ASCII_LAX_DEFAULT_STR

    return DIRECT_ASCII_LAX_DEFAULT_STR.text(obj)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def artifact_lane(
    card: Mapping[str, Any],
    *,
    model_dir=None,
    config_bytes: bytes | None = None,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """Resolve one lane from independently retained card, build and config facts."""
    from .lane_declarations import all_lane_specs, lane_spec_for_container, load_lane_spec

    facts = [("card.lane", card.get("lane"))]
    build = card.get("build")
    if isinstance(build, Mapping):
        facts.extend((f"build.{key}", build.get(key)) for key in ("export_container", "quant_method"))
    raw_cfg: bytes | None = config_bytes
    cfg_where = "config.json"
    if raw_cfg is None and (model_dir is not None or dir_fd is not None or frozen_files is not None):
        root = Path(model_dir) if model_dir is not None else Path(".")
        cfg_where = str(root / "config.json")
        cfg_read = _read_top_file_bytes(
            root, "config.json", dir_fd=dir_fd, frozen_files=frozen_files
        )
        if cfg_read is not None:
            raw_cfg = cfg_read[0]
    if raw_cfg is not None:
        config = _strict_json_object(raw_cfg, where=cfg_where)
        quant = config.get("quantization_config")
        if quant is not None:
            if not isinstance(quant, Mapping):
                raise ValueError("artifact quantization_config is not an object")
            facts.append(("config.quantization_config.quant_method", quant.get("quant_method")))
    found: dict[str, list[str]] = {}
    for source, raw in facts:
        if raw is None:
            continue
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{source} declares an invalid lane {raw!r}")
        name = raw.strip().lower()
        try:
            spec = lane_spec_for_container(name)
        except KeyError:
            try:
                spec = load_lane_spec(name)
            except KeyError:
                matches = [item for item in all_lane_specs()
                           if name in item.quant_methods]
                if len(matches) != 1:
                    raise ValueError(f"{source} declares an unknown or ambiguous lane {raw!r}") from None
                spec = matches[0]
        found.setdefault(spec.export_container, []).append(source)
    if len(found) > 1:
        raise ValueError(f"artifact lane facts conflict: {found}")
    return next(iter(found), None)


# ---------------------------------------------------------------------------
# Build lane
# ---------------------------------------------------------------------------
def lane_gate_slots(lane: str | None) -> tuple[str, ...]:
    """The shipcard slots ``lane``'s own declaration says its gates close.

    Read from ``lane_specs/<lane>.json``, so a lane that declares a gate opens
    that gate's slot without an edit here. An absent lane resolves to ``()``;
    an unknown declaration refuses. :func:`required_slots` derives the lane
    from the artifact, build block and card, then UNIONS its obligations with
    :data:`REQUIRED_SLOTS` and never replaces it, so no lane can subtract a
    base requirement by under-declaring (the GGUF lane declares no
    ``native_export.graph`` gate and is still required to close that slot).

    A declared slot with no verifier in :func:`lane_slot_verifiers` RAISES.
    Filtering it away would mean the lane declared a gate, the card never
    opened it and ``verify`` passed an artifact that closed nothing -- the
    same silence one link earlier that RobTand/prismaquant#119 reported.
    Admitting a new one is registering the verifier ``verify`` replays for it
    (RobTand/prismaquant#162): the vocabulary itself is derived, so there is
    no roster edit.
    """
    if not lane:
        return ()
    from prismaquant.lane_declarations import lane_spec_for_container, load_lane_spec

    # The card names the EXPORT_CONTAINER (`compressed-tensors`, hyphen); the
    # spec FILE is named for the lane id (`compressed_tensors`, underscore).
    # Resolve by container first so the card can carry the operator-facing
    # spelling, and fall back to the id so a caller holding a spec id is not
    # silently answered with "no slots".
    try:
        spec = lane_spec_for_container(str(lane))
    except KeyError:
        spec = load_lane_spec(str(lane))
    declared = spec.shipcard_slots()
    # FAIL CLOSED, not filter. A lane that declares a slot with no verifier
    # is a repository defect, and the two ways of meeting it are not
    # equivalent: dropping the slot means the lane declared a gate, the card
    # never opened it, and `verify` passed an artifact that closed nothing --
    # silently, which is the exact shape #119 reported one link earlier.
    # Raising says which lane and which slot, so the fix is registering the
    # verifier beside the slot. Base slots need no entry: their replay is the
    # generic checks (plus the gold/uniform branches in `verify`).
    base = set(REQUIRED_SLOTS) | set(OPTIONAL_SLOTS)
    verifiers = lane_slot_verifiers()
    unknown = [
        slot for slot in declared
        if slot not in base and slot not in verifiers
    ]
    if unknown:
        raise KeyError(
            f"lane {lane!r} declares shipcard slot(s) {unknown} with no "
            f"verifier in shipcard.lane_slot_verifiers(); known: "
            f"{sorted(base | set(verifiers))}. Register the "
            "verifier `verify` must replay for the slot -- a slot with no "
            "verifier is a slot any record closes "
            "(RobTand/prismaquant#162)"
        )
    return declared


def build_shipcard(
    model_dir: str | os.PathLike,
    *,
    build: Mapping[str, Any] | None = None,
    lane: str | None = None,
    attested_weight_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Open a fresh record: build-lane facts filled, every slot empty.

    The artifact, build block and optional ``lane`` must agree on one container.
    This constructor reads metadata without writing the artifact. Exporters use
    ``open_shipcard`` to persist the content claim and canonical card together.
    """
    root = Path(model_dir)
    build_payload, resolved_lane = _resolved_build(root, build, lane)
    return _assemble_shipcard(root, build_payload, resolved_lane, attested_weight_stats)


def _claimed_bpp(value: Any, *, where: str) -> float | None:
    if value is None:
        return None
    error = f"{where} bpp must be a finite, positive, non-boolean number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(error)
    try:
        rate = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(error)
    return rate


def _validate_build_bpp(build: Mapping[str, Any]) -> None:
    from .layer_config import (
        BODY_ASSIGNMENT_BPP_SCOPE, HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE, quantizable_population_counts,
    )

    population = (quantizable_population_counts(build["quantizable_population"])
                  if "quantizable_population" in build else None)
    claim = build.get("achieved_bpp")
    if claim is None:
        return
    if not isinstance(claim, Mapping):
        raise ValueError("build.achieved_bpp must be a mapping")
    _claimed_bpp(claim.get("value"), where="build.achieved_bpp.value")
    count = claim.get("quantizable_params")
    if "quantizable_params" in claim and (type(count) is not int or count <= 0):
        raise ValueError("build.achieved_bpp.quantizable_params must be a positive integer")
    scope = claim.get("scope")
    if scope in (BODY_ASSIGNMENT_BPP_SCOPE, HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE) and population is not None:
        body, head = population
        includes_head = scope == HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE
        if ((includes_head and not head)
                or (count is None and bool(head) != includes_head)
                or (count is not None and count != body + (head if includes_head else 0))):
            raise ValueError("build.achieved_bpp.scope differs from the quantizable population")


def _resolved_build(
    root: Path, build: Mapping[str, Any] | None, lane: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Return the build block with its recipe claims and lane."""
    build_payload = dict(build or {})
    from .layer_config import (
        canonicalize_assignment, layer_config_entries, layer_config_metadata, prefill_frontier_replay_claim,
    )

    prefill_frontier_replay_claim(build_payload)
    recipe = build_payload.get("layer_config")
    if recipe and Path(recipe).is_file():
        payload = json.loads(Path(recipe).read_bytes())
        metadata = layer_config_metadata(payload)
        claim = prefill_frontier_replay_claim(metadata)
        if "quantizable_population" in metadata:
            assignment = canonicalize_assignment(layer_config_entries(payload, where=str(recipe)))
            if metadata.get("assignment_sha256") != DIRECT_UTF8_LAX.sha256(assignment):
                raise ValueError("recipe quantizable population differs from the assignment identity")
            population = metadata["quantizable_population"]
            if build_payload.setdefault("quantizable_population", population) != population:
                raise ValueError("build quantizable population differs from the recipe")
        if claim:
            for key, value in claim.items():
                if key in build_payload and build_payload[key] != value:
                    raise ValueError(f"prefill frontier replay build.{key} differs from recipe")
            build_payload.update(claim)
    _validate_build_bpp(build_payload)
    return build_payload, artifact_lane({"lane": lane, "build": build_payload}, model_dir=root)


def _assemble_shipcard(
    root: Path,
    build_payload: dict[str, Any],
    resolved_lane: str | None,
    attested_weight_stats: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from prismaquant.export_output_safety import directory_publication_target

    slots = list(REQUIRED_SLOTS) + [
        slot for slot in lane_gate_slots(resolved_lane) if slot not in REQUIRED_SLOTS
    ]
    # A rate-axis artifact owes the byte-matched uniform control's verdict, so
    # open the slot at export time.  `required_slots` re-derives the
    # obligation from the artifact itself either way; opening the key here is
    # what keeps the refusal a FORCEABLE evidence failure rather than the
    # publisher's non-forceable "omits required slot key(s)" structural one.
    if _is_rate_axis_artifact({"build": build_payload}, model_dir=root):
        slots.append(UNIFORM_CONTROL_SLOT)
    card = {
        "schema": SCHEMA,
        "created": _now(),
        "model_dir": str(directory_publication_target(root)),
        "model_sha": compute_model_sha(root),
        "artifact_bytes": artifact_bytes(root),
        "reserved_file_bytes": SHIPCARD_RESERVED_BYTES,
        "build": build_payload,
        "slots": {slot: None for slot in slots},
    }
    if resolved_lane:
        card["lane"] = resolved_lane
    quant_path = root / "quant_config.json"
    if quant_path.is_file():
        try:
            quant_config = json.loads(quant_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            quant_config = None
        provenance = quant_config.get("provenance") if isinstance(
            quant_config, Mapping
        ) else None
        # Principle 9 requires the artifact's route disposition -- a declared
        # non-native target or an explicit override -- to be stamped on the
        # card, and principle 12 requires the route census to travel with the
        # bpp claim rather than only inside quant_config.  The exporters that
        # stamped ``provenance.cb_route_status`` were the retired Gridbook
        # lane's, and both the field and its two summarisers went into
        # ``archive/gridbook_lane_2026-09-02/`` with them.  The live stamp is
        # ``build.route_histogram`` (``route_histogram_claim``, #1377), which
        # the exporter writes into the build block beside ``achieved_bpp``.
    if attested_weight_stats is not None:
        if read_weight_content_manifest(root) is None:
            raise ValueError("a stat attestation requires an exact weight content manifest")
        if weight_stat_attestation(root) != attested_weight_stats:
            raise ValueError("weight files changed while opening the shipcard")
        card["weight_stat_attestation"] = dict(attested_weight_stats)
    return card


def open_shipcard(model_dir, *, build=None, lane=None, shipcard_path=None, overwrite=False,
                  check_completed=None):
    """Seal finished weight content and write a fresh canonical shipcard.

    The build claims and lane resolve before anything is written. Conflicting
    build or lane claims therefore leave the artifact directory untouched.
    Artifact-manifest and card publication hold the artifact root and card parent
    directories in canonical order, including when the card is external.
    """
    root = Path(model_dir)
    path = Path(shipcard_path) if shipcard_path is not None else root / SHIPCARD_FILENAME
    build_payload, resolved_lane = _resolved_build(root, build, lane)
    with _shipcard_directory_lock(path, artifact_dir=root):
        if (path.exists() or path.is_symlink()) and not overwrite:
            raise ValueError("a ship record already exists; reopening would discard its measurements")
        attestation = None
        if tuple(root.glob("*.safetensors")):
            attestation = weight_stat_attestation(root)
            expected = read_weight_content_manifest(root)
            observed = build_weight_content_manifest(root)
            if expected is not None and observed != expected:
                raise ValueError("weight content differs from the immutable export manifest")
            if expected is None:
                _write_weight_content_manifest(root, observed)
        card = _assemble_shipcard(root, build_payload, resolved_lane, attestation)
        if path.parent.resolve() != root.resolve():
            card["external_artifact"] = True
        if check_completed is None:
            _publish_shipcard(path, card)
        else:
            _publish_shipcard(path, card, artifact_dir=root, check_completed=check_completed)
        return card


@contextmanager
def _shipcard_directory_lock(path: Path, *, artifact_dir: Path | None = None):
    """Keep stable lock inodes without adding files to the artifact identity."""
    directories = {path.parent.resolve()}
    if artifact_dir is not None:
        directories.add(artifact_dir.resolve())
    with ExitStack() as locks:
        for directory in sorted(directories):
            directory.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            locks.callback(os.close, descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            locks.callback(fcntl.flock, descriptor, fcntl.LOCK_UN)
        if path.name == SHIPCARD_FILENAME:
            _require_no_shipcard_stages(path.parent)
        if artifact_dir is not None:
            _require_no_shipcard_stages(artifact_dir)
        yield


def write_shipcard(path: str | os.PathLike, card: Mapping[str, Any]) -> Path:
    """Deliberately replace the complete card; use update_shipcard for mutations."""
    out = Path(path)
    with _shipcard_directory_lock(out):
        return _publish_shipcard(out, card)


def update_shipcard(
    path: str | os.PathLike,
    mutate: Callable[[dict[str, Any]], bool | None],
    *,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Reload and publish under one lock; a mutation returning False skips writing."""
    out = Path(path)
    with _shipcard_directory_lock(out, artifact_dir=artifact_dir):
        card = load_shipcard(out)
        if mutate(card) is not False:
            _publish_shipcard(out, card)
        return card


def _publish_shipcard(out: Path, card: Mapping[str, Any], *,
                      artifact_dir: Path | None = None, check_completed=None) -> Path:
    encoded = (json.dumps(card, indent=2, default=str) + "\n").encode("utf-8")
    reserved = card.get("reserved_file_bytes")
    if reserved is not None:
        if isinstance(reserved, bool) or not isinstance(reserved, int) or reserved <= 0:
            raise ValueError("shipcard reserved_file_bytes must be a positive integer")
        if len(encoded) > reserved:
            # A full card outgrows pretty-printing long before it outgrows its
            # reservation: indent=2 inflates this schema ~1.5x, and a six-slot
            # DSv4 card crossed the line on the LAST slot fill -- dropping a
            # record every gate had already passed.  The reservation is a byte
            # contract (the file's size is part of the frozen artifact
            # inventory), not a formatting contract; fall back to compact JSON
            # before refusing.
            encoded = (
                json.dumps(card, separators=(",", ":"), default=str) + "\n"
            ).encode("utf-8")
        if len(encoded) > reserved:
            raise ValueError(
                f"shipcard needs {len(encoded)} bytes but its fixed reservation "
                f"is {reserved} bytes; refusing to invalidate the artifact inventory"
            )
        encoded += b" " * (reserved - len(encoded))
    from .cost_stage_checkpoint import atomic_write_bytes, unique_temp_suffix

    # Count the staged card before it gets its final name.
    stage = out
    if check_completed is not None:
        if out.parent.resolve().is_relative_to(artifact_dir.resolve()):
            if not out.exists():
                stage = out.with_name(out.name + unique_temp_suffix())
            elif not out.is_file() or out.stat().st_size != len(encoded):
                raise ValueError("The replacement card must have the same file size.")
        if stage == out:
            check_completed(artifact_dir)
    temporary = stage.with_name(stage.name + unique_temp_suffix())
    try:
        atomic_write_bytes(stage, encoded)
        if stage != out:
            check_completed(artifact_dir)
            os.replace(stage, out)
            directory_fd = os.open(out.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
        if stage != out:
            stage.unlink(missing_ok=True)
    return out


def load_shipcard(path: str | os.PathLike) -> dict[str, Any]:
    fd, _ = _open_regular_nofollow(None, path, allow_symlinks=True, kind="shipcard")
    with os.fdopen(fd, encoding="utf-8") as handle:
        card = json.load(handle)
    if not isinstance(card, dict) or "slots" not in card:
        raise ValueError(f"not a shipcard: {path}")
    return card


#: A route-evidence fill's exit status when no usable observation exists
#: (`fill-route-sweep`, and the lane commands that fill `route.trace`).
#: Distinct from a refusal (1) and a usage error (2), so a wrapper cannot read
#: "not verified" as either a pass or a disagreement.
EXIT_NOT_VERIFIED = 3


def fill_rank_slot(args, slot, lane, paths, make, not_verified, refused) -> int:
    """Fill a route slot from one observation file per rank.

    `make(rows, card=, checkpoint_snapshot=)` builds the record.
    Return 2 for refused input, 3 for not verified, 1 for a refused record
    and 0 for a filled slot.
    """
    model_dir = args.model_dir or str(Path(args.shipcard).resolve().parent)
    card = load_shipcard(args.shipcard)
    if slot not in (card.get("slots") or {}):
        print(f"[shipcard] REFUSED: {args.shipcard} has no {slot} slot; "
              f"open a {lane} lane card first (python -m "
              f"prismaquant.lane_shipcard open --lane {lane} --artifact "
              f"{model_dir})", file=sys.stderr)
        return 2
    rows = []
    for rank, path in enumerate(paths):
        label = f"rank{rank}:{Path(path).name}"
        try:
            rows.append((label, Path(path).read_bytes().decode("utf-8")))
        except FileNotFoundError:
            rows.append((label, None))
        except (OSError, ValueError) as exc:
            print(f"[shipcard] NOT VERIFIED: cannot read {path}: {exc}",
                  file=sys.stderr)
            return EXIT_NOT_VERIFIED
    try:
        with open_checkpoint_snapshot(
            model_dir, card=card, verify_weight_content=slot in ("route.sweep", "route.trace"),
        ) as snapshot:
            record = make(rows, card=card, checkpoint_snapshot=snapshot)
            drift = snapshot["check_unchanged"]()
            if drift:
                raise ValueError(drift[0])
    except not_verified as exc:
        print(f"[shipcard] NOT VERIFIED -- {slot} stays unfilled and the "
              f"card stays unpublishable: {exc}", file=sys.stderr)
        return EXIT_NOT_VERIFIED
    except refused as exc:
        print(f"[shipcard] REFUSED -- {slot}: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED -- {slot}: {exc}", file=sys.stderr)
        return 2
    fill_slot(args.shipcard, slot, record)
    print(f"[shipcard] filled {slot} from {len(rows)} rank "
          f"{slot.rpartition('.')[2]}(s) (passed={record['passed']})")
    print(f"[shipcard]   {record['detail']}")
    return 0


# ---------------------------------------------------------------------------
# Serve lane
# ---------------------------------------------------------------------------


def _slot_artifact_dir(path: Path, card: Mapping[str, Any]) -> Path:
    parent = path.resolve().parent
    if card.get("external_artifact") is True or (
        card.get("model_dir") and not (parent / "config.json").is_file()
        and not (parent / WEIGHT_CONTENT_MANIFEST_FILENAME).is_file()
    ):
        return Path(card["model_dir"]).resolve()
    return parent


def _check_slot_target(target: Path, root: Path, card: Mapping[str, Any]) -> None:
    if _slot_artifact_dir(target, card) != root:
        raise ValueError("shipcard artifact location changed during slot update")
    if card.get("weight_stat_attestation") is not None:
        assert_weight_stat_attestation(card, root)
    if root != target.resolve().parent and card.get("model_sha") not in accepted_model_shas(root):
        raise ValueError("external artifact model_sha differs from the shipcard")


def fill_slot(
    path: str | os.PathLike,
    slot: str,
    record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Write a verdict or clear the slot when the run has no trustworthy evidence."""
    target = Path(path)
    root = _slot_artifact_dir(target, load_shipcard(target)) if record is not None else None

    def fill(card):
        if root is not None:
            _check_slot_target(target, root, card)
        if slot not in card["slots"]:
            raise KeyError(
                f"shipcard {path} has no slot {slot!r}; known: "
                f"{sorted(card['slots'])}")
        if record is None and card["slots"][slot] is None:
            return False
        card["slots"][slot] = dict(record) if record is not None else None
        card["updated"] = _now()

    return update_shipcard(target, fill, artifact_dir=root)


def fill_uniform_control_slot(
    path: str | os.PathLike,
    *,
    build_record: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and write ``uniform_control`` under the card and artifact locks."""
    target = Path(path)
    root = _slot_artifact_dir(target, load_shipcard(target))
    written: list[dict[str, Any]] = []

    def fill(card):
        _check_slot_target(target, root, card)
        written.append(dict(build_record(card)))
        card["slots"][UNIFORM_CONTROL_SLOT] = written[0]
        card["updated"] = _now()

    return update_shipcard(target, fill, artifact_dir=root), written[0]


def ensure_optional_slot(
    path: str | os.PathLike,
    slot: str,
) -> dict[str, Any]:
    """Add one recognized optional claim slot to an existing shipcard."""

    if slot not in OPTIONAL_SLOTS:
        raise KeyError(
            f"{slot!r} is not an optional shipcard slot; "
            f"known={list(OPTIONAL_SLOTS)}"
        )

    def ensure(card):
        if slot in card["slots"]:
            return False
        card["slots"][slot] = None
        card["updated"] = _now()

    return update_shipcard(path, ensure)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def verify_with_resolved_slots(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    required: Iterable[str] | None = None,
    extra_required: Iterable[str] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[str], tuple[str, ...]]:
    """Verify inside one open snapshot and return ``(problems, resolved_required_slots)``."""
    problems: list[str] = []
    expected_sha = card.get("model_sha")
    with ExitStack() as stack:
        snap: dict[str, Any] | None = None
        if model_dir is not None:
            try:
                snap = stack.enter_context(
                    open_checkpoint_snapshot(
                        model_dir,
                        card=card,
                        observed_weight_content=observed_weight_content,
                        frozen_files=frozen_files,
                        require_serving_manifest=False,
                        require_weight_manifest=True,
                        compute_legacy_scopes=True,
                        allow_identity_error=True,
                    )
                )
            except Exception as exc:
                problems.append(
                    "artifact changed since the shipcard was opened or its "
                    f"model_sha is not computable: {exc!r}"
                )
            else:
                if snap.get("identity_error") is not None:
                    problems.append(
                        "artifact changed since the shipcard was opened or its "
                        f"model_sha is not computable: {snap['identity_error']!r}"
                    )

        snap_cfg = snap["config_bytes"] if snap is not None else None
        snap_fd = snap["dir_fd"] if snap is not None else None
        effective_dir = model_dir if (snap is not None or model_dir is None) else None

        try:
            artifact_lane(
                card,
                model_dir=effective_dir,
                config_bytes=snap_cfg,
                dir_fd=snap_fd,
                frozen_files=frozen_files,
            )
        except (KeyError, ValueError, OSError) as exc:
            problems.append(f"artifact lane is not resolvable: {exc}")

        if snap is not None and snap["accepted_model_shas"]:
            accepted = snap["accepted_model_shas"]
            on_disk = accepted[0]
            if expected_sha and on_disk != expected_sha:
                if expected_sha in accepted[1:]:
                    on_disk = expected_sha
            if on_disk is not None and expected_sha and on_disk != expected_sha:
                problems.append(
                    f"artifact changed since the shipcard was opened: "
                    f"on-disk model_sha {on_disk[:12]} != shipcard "
                    f"{str(expected_sha)[:12]} — re-run the serve lane")
                expected_sha = on_disk

        slots = card.get("slots") or {}
        achieved = ((card.get("build") or {}).get("achieved_bpp") or {})
        cross = achieved.get("cross_check") if isinstance(achieved, Mapping) else None
        if isinstance(cross, Mapping) and cross.get("verdict") == "DISAGREE":
            problems.append(
                "build.achieved_bpp contradicts the recipe's own serialized "
                f"bytes: {cross.get('detail')}"
            )
        problems.extend(_verify_build_block(card))
        problems.extend(
            _verify_route_histogram(
                card,
                model_dir=effective_dir,
                config_bytes=snap_cfg,
                dir_fd=snap_fd,
                frozen_files=frozen_files,
            )
        )
        problems.extend(_verify_research_route_override(card))

        if required is None:
            try:
                resolved_required = required_slots(
                    card,
                    model_dir=effective_dir,
                    config_bytes=snap_cfg,
                    dir_fd=snap_fd,
                    frozen_files=frozen_files,
                )
            except (KeyError, ValueError, OSError) as exc:
                problems.append(f"required slots are not resolvable: {exc}")
                resolved_required = tuple(REQUIRED_SLOTS)
        else:
            resolved_required = tuple(required)
        if extra_required:
            resolved_required = tuple(
                dict.fromkeys((*resolved_required, *extra_required))
            )

        registry = ship_slot_registry()
        for slot in resolved_required:
            record = slots.get(slot)
            if not record:
                problems.append(f"{slot}: UNFILLED")
                continue
            if not isinstance(record, dict):
                problems.append(f"{slot}: malformed record ({type(record).__name__})")
                continue
            if record.get("slot") != slot:
                problems.append(
                    f"{slot}: record declares slot {record.get('slot')!r}"
                )
            got = record.get("model_sha")
            if not got:
                problems.append(f"{slot}: record carries no model_sha")
            elif expected_sha and got != expected_sha:
                problems.append(
                    f"{slot}: record model_sha {str(got)[:12]} != artifact "
                    f"{str(expected_sha)[:12]} (record belongs to another build)")
            adapter = registry.get(slot)
            if adapter is None:
                problems.append(f"{slot}: no registered replay")
            else:
                problems.extend(
                    adapter.replay(
                        record,
                        card=card,
                        model_dir=effective_dir,
                        checkpoint_snapshot=snap,
                    )
                )

        if snap is not None:
            problems.extend(snap["check_unchanged"]())
        return problems, resolved_required


def verify(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    required: Iterable[str] | None = None,
    extra_required: Iterable[str] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Return the list of reasons this artifact is not shippable (empty = OK)."""
    problems, _resolved = verify_with_resolved_slots(
        card,
        model_dir=model_dir,
        required=required,
        extra_required=extra_required,
        observed_weight_content=observed_weight_content,
        frozen_files=frozen_files,
    )
    return problems


def verify_gold_producer_record(
    record: Mapping[str, Any],
    *,
    slot: str,
    model_dir: str | os.PathLike,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay a supported producer record before attaching it to a card."""
    problems = []
    if record.get("measurement_schema") not in GOLD_PRODUCER_RECORD_SCHEMAS:
        problems.append("unsupported gold producer record schema")
    if slot not in GOLD_SLOTS or record.get("slot") != slot:
        problems.append("gold producer record slot differs")
    if record.get("passed") is not True or record.get("spec_decode_detected") is not False:
        problems.append("gold producer record did not observe a passing no-spec serve")
    snap = (
        checkpoint_snapshot
        if checkpoint_snapshot is not None
        else snapshot_checkpoint_identity(model_dir, require_serving_manifest=False)
    )
    rec_sha, rec_weight_sha, rec_manifest_sha, bind_err = extract_receipt_checkpoint_binding(record)
    if bind_err is not None:
        problems.append(f"gold producer record: {bind_err}")
    if record.get("model_sha") != snap["model_sha"]:
        problems.append("gold producer record artifact identity differs")
    snap_weight_sha = snap.get("weight_content_sha256")
    if rec_weight_sha is not None and rec_weight_sha != snap_weight_sha:
        problems.append("gold producer record weight_content_sha256 differs")
    snap_manifest = snap.get("manifest_summary")
    snap_manifest_sha = snap.get("manifest_sha256") or (
        snap_manifest.get("manifest_sha256")
        if isinstance(snap_manifest, Mapping)
        else None
    )
    if rec_manifest_sha is not None and rec_manifest_sha != snap_manifest_sha:
        problems.append("gold producer record tessera_serving_manifest_sha256 differs")
    measured = record.get("measured_model")
    if not isinstance(measured, str) or not measured.strip():
        problems.append("gold producer record measured_model differs from the control path")
    elif Path(measured).resolve() != Path(model_dir).resolve():
        crypto_bound = (
            bind_err is None
            and rec_sha == snap["model_sha"]
            and (snap_weight_sha is None or rec_weight_sha == snap_weight_sha)
            and (snap_manifest_sha is None or rec_manifest_sha == snap_manifest_sha)
        )
        points_elsewhere = False
        measured_path = Path(measured)
        if measured_path.exists():
            if not measured_path.is_dir():
                points_elsewhere = True
            else:
                try:
                    other_snap = snapshot_checkpoint_identity(
                        measured_path, require_serving_manifest=False
                    )
                except (OSError, ValueError):
                    points_elsewhere = True
                else:
                    if other_snap["model_sha"] != snap["model_sha"] or (
                        other_snap.get("weight_content_sha256") != snap_weight_sha
                    ):
                        points_elsewhere = True
        if not crypto_bound or points_elsewhere:
            problems.append("gold producer record measured_model differs from the control path")
    problems.extend(verify_gold_record(slot, record))
    return problems


# ---------------------------------------------------------------------------
# The uniform-control obligation (#121). The slot's record contract -- its
# constructor and replay -- lives with the other slots in ``shipcard_slots``.
# ---------------------------------------------------------------------------
def _is_rate_axis_artifact(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    config_bytes: bytes | None = None,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Does this artifact's menu have a rate axis a uniform control is about?"""
    from prismaquant.lane_declarations import rate_axis_lanes

    lanes = rate_axis_lanes()
    methods = {method for spec in lanes for method in spec.quant_methods}
    containers = {spec.export_container.strip().lower() for spec in lanes}
    build = card.get("build")
    if isinstance(build, Mapping):
        for key, names in (("quant_method", methods),
                           ("export_container", containers)):
            if str(build.get(key) or "").strip().lower() in names:
                return True
    raw_cfg: bytes | None = config_bytes
    if raw_cfg is None and (model_dir is not None or dir_fd is not None or frozen_files is not None):
        try:
            root = Path(model_dir) if model_dir is not None else Path(".")
            cfg_read = _read_top_file_bytes(
                root, "config.json", dir_fd=dir_fd, frozen_files=frozen_files
            )
            raw_cfg = cfg_read[0] if cfg_read is not None else None
        except (OSError, ValueError):
            return False
    if raw_cfg is None:
        return False
    try:
        config = json.loads(raw_cfg.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, ValueError):
        return False
    quant = config.get("quantization_config") if isinstance(
        config, Mapping) else None
    if isinstance(quant, Mapping):
        return str(quant.get("quant_method") or "").strip().lower() in methods
    return False


def uniform_control_summary(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """The control verdict as data, to print beside a published bpp claim.

    Principle 12: every published size or quality claim carries the honesty
    that qualifies it.  A bpp on a rate-axis artifact is a claim that those
    bytes were spent well, so the verdict of the arm that tests it travels
    with the number.  ``applicable: False`` is a stated scope, not silence:
    a format-menu artifact has no rung axis, `tessera.control.uniform_control`
    refuses to build a control for it, and requiring one would be a gate no
    correct artifact can pass.
    """
    record = (card.get("slots") or {}).get(UNIFORM_CONTROL_SLOT)
    rate_axis = _is_rate_axis_artifact(card, model_dir=model_dir)
    summary: dict[str, Any] = {
        "applicable": bool(rate_axis or isinstance(record, Mapping)),
        "rate_axis_artifact": bool(rate_axis),
        "filled": isinstance(record, Mapping),
        "measured": None,
        "beat_control": None,
        "candidate_over_control": None,
        "control": None,
        "overridden": False,
        "detail": "",
    }
    if not summary["applicable"]:
        summary["detail"] = (
            "not applicable: this artifact's menu has no rate axis, so there "
            "is no single uniform rung to spend the same bytes at"
        )
        return summary
    if not isinstance(record, Mapping):
        summary["detail"] = (
            "NOT MEASURED: this is a rate-axis artifact and no byte-matched "
            "uniform control has been served against it"
        )
        return summary
    block = record.get("uniform_control")
    block = block if isinstance(block, Mapping) else {}
    control, match, layout_error = parse_uniform_control_block(block)
    summary["overridden"] = isinstance(record.get("override"), Mapping)
    if layout_error is not None:
        summary["detail"] = f"INVALID: {layout_error}"
        return summary
    match_map = match if isinstance(match, Mapping) else {}
    binding = record.get("manifest_binding")
    binding_map = binding if isinstance(binding, Mapping) else {}
    verdict = block.get("verdict")
    verdict = verdict if isinstance(verdict, Mapping) else {}
    raw_measured = verdict.get("measured")
    summary["measured"] = raw_measured if type(raw_measured) is bool else None
    summary["control"] = {
        "grid": control.get("grid") if "grid" in control else binding_map.get("control_grid"),
        "q256": control.get("q256") if "q256" in control else binding_map.get("control_q256"),
        "candidate_bpp": match_map.get("candidate_bpp"),
        "control_bpp": match_map.get("control_bpp"),
        "relative_slack_ppm": match_map.get("relative_slack_ppm"),
        "byte_matched": match_map.get("byte_matched"),
    }
    if summary["measured"] is not True:
        summary["detail"] = (
            "NOT MEASURED: the control was built and priced; neither arm was "
            "served"
            if summary["measured"] is False
            else f"INVALID: verdict.measured={raw_measured!r} is not a JSON boolean"
        )
        return summary
    gold_value, arm_value = gold_arm_kls(record, card)
    if (
        gold_value is not None
        and gold_value >= 0
        and arm_value is not None
        and arm_value >= 0
    ):
        gold_ratio, _gold_status, gold_beat = compute_kl_ratio(gold_value, arm_value)
        summary["beat_control"] = gold_beat
        summary["candidate_over_control"] = gold_ratio
        summary["detail"] = uniform_control_detail(
            block, candidate_kl=gold_value, control_kl=arm_value
        )
    else:
        summary["beat_control"] = verdict.get("beat_control")
        summary["candidate_over_control"] = verdict.get("candidate_over_control")
        summary["detail"] = uniform_control_detail(block)
    return summary


def record_uniform_control_override(
    card: dict[str, Any],
    *,
    reason: str,
    authorized_by: str,
    confirmed_artifact_name: str,
    model_dir: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Stamp a deliberate, bound override onto an already-filled record.

    The confirmation itself (re-typing the artifact directory's basename) is
    the CLI's job, exactly as it is ``publish_artifact.py``'s; what is typed
    is recorded here so ``verify`` can check it against the directory.
    """
    record = (card.get("slots") or {}).get(UNIFORM_CONTROL_SLOT)
    if not isinstance(record, Mapping):
        raise KeyError(
            "this card carries no uniform_control record to override; fill "
            "the slot first"
        )
    for name, value in (
        ("reason", reason),
        ("authorized_by", authorized_by),
        ("confirmed_artifact_name", confirmed_artifact_name),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"override {name} must be a non-empty string")
    with ExitStack() as stack:
        snap = None
        if model_dir is not None:
            snap = stack.enter_context(
                open_checkpoint_snapshot(
                    model_dir,
                    card=card,
                    require_serving_manifest=False,
                    require_weight_manifest=True,
                )
            )
        state = replay_uniform_control_for_override(
            record, card=card, model_dir=model_dir, checkpoint_snapshot=snap
        )
        if snap is not None:
            drift = snap["check_unchanged"]()
            if drift:
                raise ValueError(drift[0])
    if not state["measured"]:
        raise ValueError(
            "this control was never SERVED. An override forgives a measured loss; "
            "it is not a way to skip the measurement."
        )
    if state["fatal"] or state["problems"] or not state["byte_matched"] or not state["authoritative"]:
        detail = "; ".join(state["problems"]) or "unresolved uniform_control validity problems"
        raise ValueError(
            f"cannot override uniform_control with unresolved validity problems: {detail}"
        )
    if state["beat"]:
        raise ValueError(
            "this allocation BEAT its uniform control "
            f"({state['ratio']!r}x); there is nothing to override."
        )
    override: dict[str, Any] = {
        "schema": UNIFORM_CONTROL_OVERRIDE_SCHEMA,
        "reason": reason,
        "authorized_by": authorized_by,
        "confirmed_artifact_name": confirmed_artifact_name,
        "model_sha": card.get("model_sha"),
        "candidate_over_control": state["ratio"],
        "stamped_at": _now(),
    }
    if state["ratio"] is None:
        override["candidate_over_control_status"] = state["ratio_status"]
    record = dict(record)
    record["override"] = override
    card["slots"][UNIFORM_CONTROL_SLOT] = record
    card["uniform_control_override"] = True
    history = list(card.get("uniform_control_override_history") or [])
    history.append(dict(override))
    card["uniform_control_override_history"] = history
    card["updated"] = _now()
    return card




def unfilled_slots(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
) -> list[str]:
    slots = card.get("slots") or {}
    return [
        slot
        for slot in required_slots(card, model_dir=model_dir)
        if not slots.get(slot)
    ]


def required_slots(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    config_bytes: bytes | None = None,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    """Return every slot default verification must replay."""
    required: list[str] = list(REQUIRED_SLOTS)
    required.extend(
        lane_gate_slots(
            artifact_lane(
                card,
                model_dir=model_dir,
                config_bytes=config_bytes,
                dir_fd=dir_fd,
                frozen_files=frozen_files,
            )
        )
    )
    if _is_rate_axis_artifact(
        card,
        model_dir=model_dir,
        config_bytes=config_bytes,
        dir_fd=dir_fd,
        frozen_files=frozen_files,
    ):
        required.append(UNIFORM_CONTROL_SLOT)
    slots = card.get("slots")
    if isinstance(slots, Mapping):
        required.extend(
            slot for slot in OPTIONAL_SLOTS if slots.get(slot) is not None
        )
    return tuple(dict.fromkeys(required))


# ---------------------------------------------------------------------------
# Build-lane fact collection (used by export_native_compressed)
# ---------------------------------------------------------------------------
#: ``build.route_histogram``: the recipe's route-status and activation-contract
#: counts, copied onto the card beside ``achieved_bpp`` (principle 12, #1377).
ROUTE_HISTOGRAM_SCHEMA = "prismaquant.route_histogram.v1"

#: The explicit per-run admission of a research export route (#1275): the
#: Tessera lane's route gate refuses a unit whose route is not backed and
#: device_qualified, and this record is the ONLY way past it.  It names the
#: emulation-only serving profile, the operator's reason, the target platform
#: and exactly the units the override admitted, so a card can never claim a
#: route the gate did not see (principle 9: an unbacked route is a serving
#: gap, reported on the card, never silently served).
RESEARCH_ROUTE_OVERRIDE_SCHEMA = "prismaquant.research_route_override/1"


def research_route_override_claim(
    *, profile: str, reason: str, target_platform: str | None,
    admitted_units: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """The build anchor's record of one research-route override."""
    return {
        "schema": RESEARCH_ROUTE_OVERRIDE_SCHEMA,
        "profile": profile,
        "reason": reason,
        "target_platform": target_platform,
        "admitted_units": {name: dict(row) for name, row in sorted(admitted_units.items())},
    }


def verify_research_route_override(build: Any) -> list[str]:
    """Problems with ``build.research_route_override``; [] when absent or sound.

    Sound means: the schema matches, the reason is non-empty, the profile
    loads and is ``emulation_only`` (an override is only ever legitimate for
    a research profile; a shipping profile's route gate stays strict), and
    every admitted unit row carries a route status and the qualifications the
    gate saw.
    """
    if not isinstance(build, Mapping) or "research_route_override" not in build:
        return []
    override = build["research_route_override"]
    if not isinstance(override, Mapping):
        return ["build.research_route_override is not an object"]
    if override.get("schema") != RESEARCH_ROUTE_OVERRIDE_SCHEMA:
        return [f"build.research_route_override schema {override.get('schema')!r} "
                f"!= {RESEARCH_ROUTE_OVERRIDE_SCHEMA!r}"]
    problems: list[str] = []
    reason = override.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        problems.append("build.research_route_override.reason is empty")
    profile_id = override.get("profile")
    try:
        from .serving_profile_data import load_serving_profile_metadata

        profile = load_serving_profile_metadata(profile_id)
    except Exception as exc:  # unknown or unreadable profile
        problems.append(f"build.research_route_override.profile {profile_id!r} "
                        f"does not load: {exc}")
    else:
        if not getattr(profile, "emulation_only", False):
            problems.append(
                f"build.research_route_override.profile {profile_id!r} is not "
                "emulation_only: only a research profile may carry a route override")
    admitted = override.get("admitted_units")
    if not isinstance(admitted, Mapping):
        problems.append("build.research_route_override.admitted_units is not an object")
    else:
        for name, row in admitted.items():
            if (not isinstance(row, Mapping) or not isinstance(row.get("route_status"), str)
                    or not isinstance(row.get("qualifications"), list)):
                problems.append(f"build.research_route_override.admitted_units[{name!r}] "
                                "lacks route_status/qualifications")
                break
    return problems


def _verify_research_route_override(card: Mapping[str, Any]) -> list[str]:
    """Card-level: a sound override, and the route histogram beside it."""
    build = card.get("build")
    if not isinstance(build, Mapping) or "research_route_override" not in build:
        return []
    problems = verify_research_route_override(build)
    if build.get("route_histogram") is None:
        problems.append("build.research_route_override without build.route_histogram: "
                        "an admitted research route carries its route histogram on the "
                        "same card (principle 12)")
    return problems


def route_histogram_claim(provenance: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The card's copy of an allocation's route histogram, or None.

    ``provenance`` is the ``serving_lane_provenance`` the allocator writes
    into the recipe's metadata (``allocator_candidates.
    selection_serving_lane_provenance``). Only its counts travel: the per-unit
    rows would not fit the card's byte reservation, and the recipe keeps them.
    A recipe without provenance has no claim; the card's ``verify`` decides
    whether that artifact owed one.
    """
    if not isinstance(provenance, Mapping) or "route_status_counts" not in provenance:
        return None
    return {
        "schema": ROUTE_HISTOGRAM_SCHEMA,
        "units_total": provenance.get("units_total"),
        "route_status_counts": dict(provenance.get("route_status_counts") or {}),
        "activation_contracts": dict(provenance.get("activation_contracts") or {}),
    }


def _count_table(value: Any) -> dict[str, int] | None:
    if not isinstance(value, Mapping):
        return None
    if not all(isinstance(key, str) and key and type(count) is int and count > 0
               for key, count in value.items()):
        return None
    return dict(value)


def _lane_owes_route_histogram(lane: Any) -> bool:
    """Does the card's lane declare ``route_histogram_required``?

    The card carries the lane's ``export_container``; a spec id is accepted
    too, as :func:`lane_gate_slots` accepts it.  An unknown lane owes nothing
    here -- the rate-axis read beside it still applies.
    """
    name = str(lane or "").strip().lower()
    if not name:
        return False
    from prismaquant.lane_declarations import lane_spec_for_container, load_lane_spec

    try:
        spec = lane_spec_for_container(name)
    except KeyError:
        try:
            spec = load_lane_spec(name)
        except KeyError:
            return False
    return bool(spec.route_histogram_required)


def _verify_route_histogram(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    config_bytes: bytes | None = None,
    dir_fd: int | None = None,
    frozen_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Replay ``build.route_histogram``, and require it where the lane owes it."""
    build = card.get("build")
    histogram = build.get("route_histogram") if isinstance(build, Mapping) else None
    if histogram is None:
        owed = (_lane_owes_route_histogram(card.get("lane"))
                or _is_rate_axis_artifact(
                    card,
                    model_dir=model_dir,
                    config_bytes=config_bytes,
                    dir_fd=dir_fd,
                    frozen_files=frozen_files,
                )
                or (isinstance(build, Mapping)
                    and bool(build.get("route_histogram_owed"))))
        if owed:
            return ["build.route_histogram is missing: this lane's card carries the "
                    "recipe's route-status and activation-contract counts beside "
                    "its bpp (principle 12); re-open the card from the exporter's "
                    "build anchor"]
        return []
    if not isinstance(histogram, Mapping) or histogram.get("schema") != ROUTE_HISTOGRAM_SCHEMA:
        return [f"build.route_histogram is not a {ROUTE_HISTOGRAM_SCHEMA} record"]
    total = histogram.get("units_total")
    statuses = _count_table(histogram.get("route_status_counts"))
    contracts = _count_table(histogram.get("activation_contracts"))
    if type(total) is not int or total <= 0 or statuses is None or contracts is None:
        return ["build.route_histogram carries no positive units_total or a "
                "count table that is not positive integers under names"]
    if sum(statuses.values()) != total:
        return [f"build.route_histogram route_status_counts sum to "
                f"{sum(statuses.values())}, not units_total {total}"]
    if sum(contracts.values()) > total:
        return [f"build.route_histogram activation_contracts count "
                f"{sum(contracts.values())} units, more than units_total {total}"]
    return []


def _verify_build_block(card: Mapping[str, Any]) -> list[str]:
    """Replay the build-lane forensic block the exporter stamps on the card.

    `export_native_compressed._write_shipcard` stamps ten keys and `verify`
    read one (`achieved_bpp`, refused above on DISAGREE) — the rest was
    provenance theater inside the 256 KiB byte reservation (#158). So a card
    could name any `source_model`, point at a missing recipe, mismatch its
    own histogram, or carry an unvalidated Fisher correction, and still
    verify.

    What is replayed here, and why each half is shaped this way:

    * The forensic hashes and counters are shape-replayed against what the
      producer can stamp (`file_sha256` emits 64 hex chars or None; the
      assignment digests are 16 hex chars or None; the histogram is a
      `Counter` rendering with positive counts), so a fabricated value is
      refused. Their preimages are build-machine-local (the recipe file is
      not shipped), so no offline cross-check exists for them — and none is
      pretended.
    * `source_model` / `layer_config` path strings are audit trail, not gate
      input: they name build-machine paths no verifier can resolve, and the
      same strings already travel in `mixed_native_manifest.json`. They are
      kept, labeled here as unread-by-design, rather than dropped.

    Every check fires only on a key the producer stamps, so a card written
    before a key existed is left alone — the same tolerance the
    `achieved_bpp` cross-check practices.
    """
    problems: list[str] = []
    build = card.get("build")
    if not isinstance(build, Mapping):
        return problems
    from .layer_config import prefill_frontier_replay_claim

    try:
        _validate_build_bpp(build)
    except ValueError as exc:
        problems.append(str(exc))
    try:
        prefill_frontier_replay_claim(build)
    except ValueError as exc:
        problems.append(str(exc))
    for key, width in (
        ("layer_config_sha", 64),
        ("assignment_hash", 16),
        ("config_assignment_hash", 16),
    ):
        value = build.get(key)
        if value is not None and (
            not isinstance(value, str)
            or re.fullmatch(r"[0-9a-f]{%d}" % width, value) is None
        ):
            problems.append(
                f"build.{key}={value!r} is not a {width}-char hex digest — "
                "the producer stamps a file hash or None, nothing else"
            )
    entries = build.get("n_assignment_entries")
    if entries is not None and (
        isinstance(entries, bool)
        or not isinstance(entries, int)
        or entries < 0
    ):
        problems.append(
            f"build.n_assignment_entries={entries!r} is not a non-negative "
            "integer"
        )
    histogram = build.get("format_histogram")
    if histogram is not None:
        if not isinstance(histogram, Mapping):
            problems.append(
                "build.format_histogram is not an object "
                f"({type(histogram).__name__})"
            )
        else:
            for name, count in histogram.items():
                if (
                    not isinstance(name, str)
                    or isinstance(count, bool)
                    or not isinstance(count, int)
                    or count <= 0
                ):
                    problems.append(
                        "build.format_histogram carries a non-positive "
                        f"render count: {name!r}={count!r}"
                    )
                    break
    traffic = build.get("read_gb_per_token")
    if traffic is not None:
        value = traffic.get("value") if isinstance(traffic, Mapping) else None
        if not isinstance(traffic, Mapping) or (
            value is not None
            and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
            )
        ):
            problems.append(
                "build.read_gb_per_token carries no finite non-negative "
                f"value: {traffic!r}"
            )
    for key in ("render_levers", "git"):
        value = build.get(key)
        if value is not None and not isinstance(value, Mapping):
            problems.append(
                f"build.{key} is not an object ({type(value).__name__})"
            )
    return problems


# Retained CB recipe cross-check tolerance. The priced subset omits both bytes
# and parameters of unpriced units, so it does not bound the complete rate.
RECIPE_BPP_CROSS_CHECK_TOLERANCE = 0.10

# The comparison is used only when it covers most recipe units. Only CB
# units declare a per-unit serialized price, so a recipe that mixes CB with
# plain NVFP4 / FP8 / passthrough prices only part of itself and its true rate
# can sit far from the covered blend in EITHER direction. Measured on the real
# DSv4 recipes: allocation-112p69-ldlq prices 99.4% of units and lands 1.5%
# from its claim, while allocation-112p69-raw prices 70% and lands 30.6% away
# while still being truthful. Below this coverage a mismatch is reported as
# inconclusive rather than as a defect: refusing on a bound you know is loose
# is a worse failure than not refusing, because it teaches the operator to
# reach for --force-unverified.
RECIPE_BPP_CROSS_CHECK_MIN_COVERAGE = 0.95


def recipe_priced_bpp(
    layer_config_path: str | os.PathLike | None,
) -> dict[str, Any]:
    """Price the recipe from the per-unit bytes the recipe itself declares.

    This is deliberately NOT a second opinion about accounting convention. It
    sums ``cb_serialized_identity.tensor_payload_bytes`` and ``.params`` over
    the units that carry them, so numerator and denominator come from the same
    entries and the result is scope-matched *by construction* — no probe, no
    source manifest, no sidecar or header estimate.

    The result is the priced subset's blend. Units without a per-unit price
    are excluded from both sums, so the complete rate can be above or below
    it. ``coverage_units`` measures unit coverage, not parameter coverage.

    Returns ``value=None`` with a ``reason`` when nothing is priceable, which
    is the normal case for a non-CB recipe. That is a "not applicable", not a
    failure.
    """
    out: dict[str, Any] = {"value": None, "reason": None}
    if not layer_config_path:
        out["reason"] = "no recipe path"
        return out
    try:
        from prismaquant.layer_config import is_layer_config_meta_key
        payload = json.loads(Path(layer_config_path).read_text())
    except Exception as exc:
        out["reason"] = f"recipe unreadable: {exc!r}"
        return out
    if not isinstance(payload, Mapping):
        out["reason"] = "recipe is not a mapping"
        return out

    # Two historical CB recipe layouts carried these prices. The body
    # allocator wrote per-unit mappings with `cb_serialized_identity` inside
    # each record; the DSpark CB sidecar builder wrote a flat
    # `name -> "FORMAT"` map with the identities collected under
    # `__prismaquant__.cb_serialized_identities`. Reading only the first shape
    # silently downgraded the whole sidecar lane to "not applicable", which
    # turns the gate off on an artifact that is fully priceable.
    meta_identities: Mapping[str, Any] = {}
    try:
        from prismaquant.layer_config import read_layer_config_metadata
        raw = (read_layer_config_metadata(layer_config_path) or {}).get(
            "cb_serialized_identities"
        )
        if isinstance(raw, Mapping):
            meta_identities = raw
    except Exception:
        meta_identities = {}

    total = priced = 0
    total_bytes = total_params = 0
    for name, record in payload.items():
        if is_layer_config_meta_key(name):
            continue
        total += 1
        identity = None
        if isinstance(record, Mapping):
            identity = record.get("cb_serialized_identity")
        if not identity:
            identity = meta_identities.get(name)
        if not identity:
            continue
        try:
            if isinstance(identity, str):
                identity = json.loads(identity)
            nbytes = int(identity["tensor_payload_bytes"])
            nparams = int(identity["params"])
        except Exception:
            continue
        if nparams <= 0:
            continue
        priced += 1
        total_bytes += nbytes
        total_params += nparams

    if not priced or total_params <= 0:
        out["reason"] = (
            "no unit carries a per-unit serialized price "
            f"(0 of {total} recipe entries)"
        )
        return out
    out.update(
        value=8.0 * total_bytes / total_params,
        reason=None,
        priced_units=priced,
        total_units=total,
        coverage_units=priced / total if total else None,
        tensor_payload_bytes=total_bytes,
        params=total_params,
        note=(
            "priced-subset blend: summed over units that declare a per-unit "
            "serialized price; unpriced bytes and parameters are excluded"
        ),
    )
    return out


def _allocator_achieved_bpp_claim(
    layer_config_path: str | os.PathLike | None,
) -> dict[str, Any]:
    """Best-effort achieved bpp, with its provenance named.

    The exporter is handed a recipe, not a bpp, so this reports someone else's
    number and *says whose* rather than recomputing an
    accounting-convention-sensitive one (CLAUDE.md principle 12: bpp labels are
    not comparable across eras).

    Prefer the recipe's OWN metadata over `pareto.knees.json`. The knee file is
    a different file describing the *surrogate* frontier, and under
    `SELECTION_MODE=validated-surrogate` it does not describe the recipe beside
    it: `select_validated_frontier` overwrites `layer_config.json` with the
    measured pick and stamps `selected_achieved_bits` into it. On Qwen3.8-27B
    arm B those disagreed by 1.25 bpp — the card claimed the surrogate knee's
    5.9994 for bytes that were the validated 4.7496 — which is a false public
    claim and would silently break any matched-bpp comparison built on it.

    Note that the same metadata's plain `achieved_bits` is *stale* on a
    validated recipe: the frontier carries the allocator's block forward
    verbatim (it owns the serving profile the exporter needs), so that field
    still describes the allocator's pre-selection run. Hence `selected_by`
    wins, and a recipe that announces a validated selection without a number
    reports nothing rather than falling through to a knee file that is
    describing some other point.
    """
    if not layer_config_path:
        return {"value": None, "source": None}
    try:
        from prismaquant.layer_config import read_layer_config_metadata
        meta = dict(read_layer_config_metadata(layer_config_path) or {})
    except Exception:
        meta = {}
    selected_by = meta.get("selected_by")
    if selected_by:
        value = meta.get("selected_achieved_bits")
        if value is None:
            return {
                "value": None,
                "source": f"layer_config.json:{selected_by} (no bpp stamped)",
            }
        return {
            "value": _claimed_bpp(value, where="layer_config.json:selected_achieved_bits"),
            "source": f"layer_config.json:{selected_by}",
            "selected_label": meta.get("selected_label"),
            "scope": meta.get("selected_achieved_bits_scope", meta.get("achieved_bits_scope")),
            **({"quantizable_params": meta["selected_bpp_quantizable_params"]}
               if "selected_bpp_quantizable_params" in meta else {}),
            "note": (
                "the bpp of the assignment this recipe actually holds, stamped "
                "by the stage that selected it; it describes the recipe, not "
                "the exported bytes"
            ),
        }
    if meta.get("achieved_bits") is not None:
        return {
            "value": _claimed_bpp(meta["achieved_bits"], where="layer_config.json:achieved_bits"),
            "source": "layer_config.json:achieved_bits",
            "target_bits": meta.get("target_bits"),
            "scope": meta.get("achieved_bits_scope"),
            "note": (
                "the allocator's achieved bpp for this recipe; it describes "
                "the recipe, not the exported bytes"
            ),
        }
    knees = Path(layer_config_path).parent / "pareto.knees.json"
    if not knees.is_file():
        return {"value": None, "source": None}
    try:
        payload = json.loads(knees.read_text())
        mode = payload.get("primary") or "log_error"
        entry = payload.get(mode) or {}
        value = entry.get("achieved_bits")
    except Exception:
        return {"value": None, "source": None}
    if value is None:
        return {"value": None, "source": None}
    return {
        "value": _claimed_bpp(value, where=f"pareto.knees.json:{mode}:achieved_bits"),
        "source": f"pareto.knees.json:{mode}",
        "target_bits": entry.get("target_bits"),
        "note": (
            "the allocator's achieved bpp for the knee it selected; it "
            "describes the recipe, not the exported bytes"
        ),
    }


def allocator_achieved_bpp(
    layer_config_path: str | os.PathLike | None,
) -> dict[str, Any]:
    """The claimed achieved bpp, cross-checked against the recipe's own bytes.

    The claim is whatever upstream stamped (see
    :func:`_allocator_achieved_bpp_claim`), and it is reported unchanged. What
    is added here is a ``cross_check`` block, because this exact class of
    defect has now shipped twice:

    * **Qwen3.8-27B arm B** — the card claimed the surrogate knee's 5.9994 for
      bytes that were the validated 4.7496 (1.25 bpp wide), which is what the
      ``selected_by`` precedence above was written to fix.
    * **DSv4-Flash `artifact-aura-cb-112p69`** — the card claimed 4.3065, read
      from a Pareto point (``allocator_target_4p5000_achieved_4p3065``) that
      was internally consistent but described an assignment that was **never
      exported**. The recipe it shipped prices to 2.7385. That is 57% wide and
      no precedence rule catches it, because the stale number is not the wrong
      *field* — it is the right field describing the wrong *point*.

    Both are the same failure: the label describes a different assignment than
    the recipe holds. A false public bpp silently breaks every matched-bpp
    comparison built on it, so it is worth a gate rather than a convention.

    The retained check compares the claim with the priced-subset blend within
    a fixed tolerance. That blend is not an arithmetic bound on the full
    recipe. This function records the comparison; :func:`verify` applies the
    existing refusal policy.

    The existing policy requires nearly complete unit coverage, so
    a mismatch under ``RECIPE_BPP_CROSS_CHECK_MIN_COVERAGE`` is reported as
    ``inconclusive_low_coverage`` and does **not** refuse. This is not
    timidity: the real ``allocation-112p69-raw`` recipe prices 70% of its units
    at 2.109 bpp and truthfully claims 2.755, because its unpriced units are
    plain NVFP4 at 4.25 bpp. A bare 10% test would have refused that correct
    artifact at publication — and a gate that false-refuses teaches the
    operator to reach for ``--force-unverified``, which is the worse outcome.

    Both directions are gated, including undershoot. See the comment in the
    body: "below the priced blend is impossible" holds only when every unpriced
    unit is higher-rate than the blend, the sound bound needs *parameter*
    coverage, and a non-CB unit records no shape in the recipe to compute it
    from.
    """
    claim = _allocator_achieved_bpp_claim(layer_config_path)
    priced = recipe_priced_bpp(layer_config_path)
    claimed = claim.get("value")
    floor = priced.get("value")

    if floor is None:
        cross: dict[str, Any] = {
            "verdict": "not_applicable",
            "detail": priced.get("reason"),
        }
    elif claimed is None:
        cross = {
            "verdict": "no_claim",
            "recipe_priced_bpp": floor,
            "detail": "nothing to cross-check; the recipe declares no bpp",
        }
    else:
        rel = abs(float(claimed) - floor) / floor
        agree = rel <= RECIPE_BPP_CROSS_CHECK_TOLERANCE
        coverage = priced.get("coverage_units")
        # Both directions are gated on coverage, and the undershoot side is the
        # non-obvious half. It is tempting to call a claim below the priced
        # blend arithmetically impossible -- that holds only when every unpriced
        # unit is HIGHER-rate than the blend. On the real DSv4 recipes the
        # unpriced units are plain NVFP4 (4.25 bpp), so it does hold there; but
        # a recipe whose priced subset is FP8_CB-heavy (~8 bpp) with NVFP4
        # unpriced would have a true rate legitimately BELOW its own priced
        # blend. The sound bound would be blend x parameter-coverage, and
        # parameter coverage is not computable here: a non-CB unit records no
        # shape in the recipe, so only UNIT coverage is observable. Rather than
        # assert a mathematical bound, retain the existing unit-coverage
        # heuristic for this historical CB comparison.
        below = float(claimed) < floor
        loose = (
            coverage is None
            or coverage < RECIPE_BPP_CROSS_CHECK_MIN_COVERAGE
        )
        if agree:
            verdict = "agree"
        elif loose:
            verdict = "inconclusive_low_coverage"
        else:
            verdict = "DISAGREE"
        cross = {
            "verdict": verdict,
            "claimed_bpp": float(claimed),
            "claimed_source": claim.get("source"),
            "recipe_priced_bpp": floor,
            "relative_difference": rel,
            "claim_is_below_floor": below,
            "tolerance": RECIPE_BPP_CROSS_CHECK_TOLERANCE,
            "min_coverage_units": RECIPE_BPP_CROSS_CHECK_MIN_COVERAGE,
            "priced_units": priced.get("priced_units"),
            "total_units": priced.get("total_units"),
            "coverage_units": coverage,
            "tensor_payload_bytes": priced.get("tensor_payload_bytes"),
            "params": priced.get("params"),
        }
        if verdict == "inconclusive_low_coverage":
            cross["detail"] = (
                f"claimed {float(claimed):.4f} bpp from "
                f"{claim.get('source')!r} sits {rel:.1%} "
                f"{'below' if below else 'above'} the {floor:.4f} bpp priced "
                f"blend, but only {priced.get('priced_units')} of "
                f"{priced.get('total_units')} units carry a per-unit price "
                f"(coverage {coverage:.1%} < "
                f"{RECIPE_BPP_CROSS_CHECK_MIN_COVERAGE:.0%}), so the blend is "
                "too loose to indict the claim: the unpriced units are a large "
                "enough share to explain the gap on their own. Not refused."
            )
        elif not agree:
            cross["detail"] = (
                ("claim is BELOW the priced-subset blend: " if below else "")
                + (
                f"claimed {float(claimed):.4f} bpp from "
                f"{claim.get('source')!r}, but the recipe's own per-unit "
                f"serialized bytes price {priced.get('priced_units')} of "
                f"{priced.get('total_units')} units at "
                f"{priced.get('tensor_payload_bytes')} bytes over "
                f"{priced.get('params')} params = {floor:.4f} bpp "
                f"({rel:.1%} apart, tolerance "
                f"{RECIPE_BPP_CROSS_CHECK_TOLERANCE:.0%}). The priced value is "
                "a subset blend, not an arithmetic bound. Check the assignment "
                "and unpriced parameter coverage before interpreting the gap."
                )
            )
    return {**claim, "cross_check": cross}
