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
| `ship_gate` | `validate_quantized_model.py --shipcard` |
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
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .source_read_plan import safetensors_prefix_length
from .digests import IncrementalSha256, canonical_json_sha256, file_sha256hex
from . import shipcard_rs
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
# The name `scripts/lib/serve_manifest.sh` writes beside the artifact.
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
def _require_not_shipcard_stage(path: Path, root: Path) -> None:
    if path.parent != root:
        return
    suffix = path.name.removeprefix(SHIPCARD_FILENAME + ".tmp")
    if (suffix != path.name and suffix.isalnum() and suffix[-1:].isdigit()):
        raise ValueError(
            f"shipcard publication incomplete at {path}; publication may be ongoing "
            "or interrupted. Retry after the writer finishes; interrupted residue "
            "needs explicit removal after confirming no writer is active"
        )


def _require_no_shipcard_stages(root: Path) -> None:
    for path in root.glob(SHIPCARD_FILENAME + ".tmp*"):
        _require_not_shipcard_stage(path, root)


def _auxiliary_files(root: Path, excluded: set[str]):
    for path in sorted(root.rglob("*")):
        _require_not_shipcard_stage(path, root)
        if (path.is_file() and path.name not in excluded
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
    prehashed_auxiliary: Mapping[str, tuple[int, str]] | None = None,
    absent_auxiliary: frozenset[str] = frozenset(),
) -> str:
    from .digests import bytes_sha256hex, text_sha256hex

    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"model dir does not exist: {root}")
    _require_no_shipcard_stages(root)
    payload: dict[str, Any] = {}
    cfg = root / "config.json"
    if cfg.is_file():
        payload["config_sha"] = bytes_sha256hex(cfg.read_bytes())
    quant_cfg = root / "quant_config.json"
    raw_quant_cfg: dict[str, Any] | None = None
    canonical_quant_cfg: dict[str, Any] | None = None
    if quant_cfg.is_file():
        raw_quant_cfg = json.loads(quant_cfg.read_text())
        if not isinstance(raw_quant_cfg, dict):
            raise ValueError(
                f"CB quant config must be a JSON object: {quant_cfg}"
            )
        canonical_quant_cfg = dict(raw_quant_cfg)
        provenance = raw_quant_cfg.get("provenance")
        if isinstance(provenance, dict):
            canonical_provenance = dict(provenance)
            canonical_provenance.pop("artifact_inventory", None)
            canonical_quant_cfg["provenance"] = canonical_provenance
    weights = {
        p.name: p.stat().st_size
        for p in sorted(root.glob("*.safetensors"))
    }
    if not weights:
        weights = {
            p.name: p.stat().st_size
            for p in sorted(root.glob("*.gguf"))
        }
    payload["weights"] = weights
    manifest = read_weight_content_manifest(root)
    embedded_manifest = ((raw_quant_cfg.get("provenance") or {}).get("weight_content_manifest")
                         if raw_quant_cfg is not None and isinstance(raw_quant_cfg.get("provenance"), Mapping)
                         else None)
    if manifest is not None and embedded_manifest is None:
        # Every identity scope binds the exact weight claim, including the
        # historical auxiliary scopes. Size-only historical cards cannot use
        # those fallbacks to preserve unproved measurements.
        payload["weight_content_manifest"] = manifest
    if raw_quant_cfg is not None and canonical_quant_cfg is not None:
        manifest = (raw_quant_cfg.get("provenance") or {}).get(
            "weight_content_manifest"
        ) if isinstance(raw_quant_cfg.get("provenance"), dict) else None
        if manifest is not None:
            _validate_weight_content_manifest(manifest, weights, where=quant_cfg)
        payload["quant_config_sha"] = text_sha256hex(
            _canonical_json(canonical_quant_cfg)
        )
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
        # `serve_manifest.json` is not artifact content: it is the R15 serve
        # fingerprint, written INTO the model dir by `scripts/lib/
        # serve_manifest.sh` after a server comes up, and it records the
        # serving stack (image, argv, loaded .so set, hostname, boot id,
        # timestamp).  Hashing it would make the act of VALIDATING an artifact
        # invalidate its own card, and would make the identity differ between
        # two serves of byte-identical weights.  Nothing is unbound by the
        # exclusion: every slot that cites a manifest binds it by its own
        # `*serve_manifest_sha256`, which is where its integrity belongs.
        #
        # `README.md` is not artifact content either.  On the Hub it IS the
        # model card, and `tools/publish_artifact.py` has no --model-card
        # argument -- it uploads the complete local file set with no filters --
        # so the card reaches the Hub only by sitting in the model dir under
        # that name.  Hashing it made the act of DOCUMENTING an artifact
        # invalidate its own card: the same failure as the serve fingerprint,
        # one step earlier in the release.  Observed 2026-08-15 on
        # qwen38-27b-arm-b/exported, where a README dropped in at 18:33 moved
        # the identity off the 17:55 card (e7ac09f8 -> 3c4a83a1) and locked the
        # artifact out of publication.
        #
        # It also made an artifact unable to quote its own measured numbers:
        # every gate record binds `model_sha`, the gold KL/PPL numbers only
        # exist after the gates, and writing them into the card would
        # invalidate the records that produced them.  Re-running the gates does
        # not escape it -- KL drifts across docker sessions, so the second
        # round would ship records disagreeing with the printed numbers.
        #
        # Nothing behavioural goes unbound: a README is decoded by no runtime
        # and cannot change what the model computes, and upload integrity comes
        # from `publish_artifact.py` freezing the complete local file set, not
        # from `model_sha`.  Exact filenames, not a category.  The card
        # figures (2026-08-18) earn the same exclusion by the same argument:
        # they are rendered FROM the attested quant_config after the gates by
        # construction -- the allocation being drawn only exists once the
        # export finalized -- so hashing them made ILLUSTRATING an artifact
        # invalidate the records that measured it, exactly the README failure.
        excluded = {SHIPCARD_FILENAME, "quant_config.json",
                    SERVE_MANIFEST_FILENAME}
        if not legacy_readme_hashed:
            excluded.add("README.md")
        if not legacy_figures_hashed:
            excluded.update(CARD_FIGURE_FILENAMES)
        auxiliary: dict[str, dict[str, Any]] = {}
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


def _weight_filenames_in_dir_fd(directory_fd: int) -> tuple[str, list[str]]:
    entries = sorted(name for name in os.listdir(directory_fd) if isinstance(name, str))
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
) -> tuple[dict[str, Any], dict[str, tuple[int, int, int, int, int]]]:
    files: dict[str, dict[str, Any]] = {}
    stats: dict[str, tuple[int, int, int, int, int]] = {}
    for name in names:
        fd, opened = _open_regular_nofollow(directory_fd, name)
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
            raise ValueError(f"{where}: weight container {name!r} changed while hashing")
        try:
            cur_st = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"{where}: weight container {name!r} disappeared: {exc}") from exc
        if not stat.S_ISREG(cur_st.st_mode) or stat_signature(cur_st) != sig:
            raise ValueError(f"{where}: weight container {name!r} replaced while hashing")
        files[name] = {"bytes": int(opened.st_size), "sha256": digest.hexdigest()}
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
    snapshot_root: Path,
    *,
    where: str,
    card: Mapping[str, Any] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
) -> tuple[str | None, dict[str, tuple[int, int, int, int, int]]]:
    kind, names = _weight_filenames_in_dir_fd(directory_fd)
    if not names:
        return None, {}
    verified_manifest: Mapping[str, Any] | None = None
    weight_stats: dict[str, tuple[int, int, int, int, int]] = {}
    if kind == "safetensors":
        existing = read_weight_content_manifest(snapshot_root)
        if existing is not None:
            if observed_weight_content is not None:
                if observed_weight_content != existing:
                    raise ValueError(
                        "observed weight content differs from the immutable export manifest"
                    )
                verified_manifest = existing
            elif card is not None and card.get("weight_stat_attestation") is not None:
                assert_weight_stat_attestation(
                    card, snapshot_root, _dir_fd=directory_fd
                )
                verified_manifest = existing
            else:
                hashed, weight_stats = _hash_weight_files_from_dir_fd(
                    directory_fd, names, where=where
                )
                if hashed != existing:
                    raise ValueError(
                        "weight content differs from the immutable export manifest"
                    )
                verified_manifest = hashed
    if verified_manifest is None:
        hashed, weight_stats = _hash_weight_files_from_dir_fd(
            directory_fd, names, where=where
        )
        verified_manifest = hashed
    if not weight_stats:
        for name in names:
            try:
                st = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as exc:
                raise ValueError(f"{where}: weight container {name!r} unreadable: {exc}") from exc
            if stat.S_ISREG(st.st_mode):
                weight_stats[name] = ("reg", stat_signature(st))
            elif observed_weight_content is not None and stat.S_ISLNK(st.st_mode):
                try:
                    target = os.readlink(name, dir_fd=directory_fd)
                    followed = os.stat(name, dir_fd=directory_fd, follow_symlinks=True)
                except OSError as exc:
                    raise ValueError(
                        f"{where}: frozen weight link {name!r} unreadable: {exc}"
                    ) from exc
                if (
                    not target.startswith("/proc/self/fd/")
                    or not target.removeprefix("/proc/self/fd/").isdigit()
                    or not stat.S_ISREG(followed.st_mode)
                ):
                    raise ValueError(
                        f"{where}: weight container {name!r} is not a regular file"
                    )
                weight_stats[name] = ("proc_fd", target, stat_signature(followed))
            else:
                raise ValueError(f"{where}: weight container {name!r} is not a regular file")
    else:
        weight_stats = {
            name: (sig if isinstance(sig, tuple) and sig and sig[0] in {"reg", "proc_fd"} else ("reg", sig))
            for name, sig in weight_stats.items()
        }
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
    require_serving_manifest: bool = False,
    compute_legacy_scopes: bool = False,
):
    """Hold one ``O_DIRECTORY | O_NOFOLLOW`` checkpoint snapshot across verification."""
    root = Path(model_dir)
    directory_fd, root_identity = _open_artifact_directory(root)
    try:
        manifest_entry = read_serving_manifest_from_dir_fd(
            directory_fd,
            where=str(root),
            missing_ok=not require_serving_manifest,
            allow_unparsed=not require_serving_manifest,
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
        proc_dir = Path(f"/proc/self/fd/{directory_fd}")
        snapshot_root = proc_dir if proc_dir.is_dir() else root
        weight_content_sha256, weight_stats = _weight_content_sha256_from_dir_fd(
            directory_fd,
            snapshot_root,
            where=str(root),
            card=card,
            observed_weight_content=observed_weight_content,
        )
        if manifest_entry is not None:
            prehashed: dict[str, tuple[int, str]] | None = {
                TESSERA_SERVING_MANIFEST_FILENAME: (
                    manifest_entry["manifest_bytes"],
                    manifest_entry["manifest_sha256"],
                )
            }
            absent: frozenset[str] = frozenset()
        else:
            prehashed = None
            absent = frozenset({TESSERA_SERVING_MANIFEST_FILENAME})
        scopes = (
            ((False, False, False), (False, True, False), (False, False, True))
            if compute_legacy_scopes
            else ((False, False, False),)
        )
        accepted = tuple(
            _reference_model_sha(
                snapshot_root,
                *scope,
                prehashed_auxiliary=prehashed,
                absent_auxiliary=absent,
            )
            for scope in scopes
        )
        expected_weight_names = sorted(weight_stats)

        def check_unchanged() -> list[str]:
            drift: list[str] = []
            try:
                current_root = root.lstat()
            except OSError as exc:
                drift.append(f"checkpoint directory disappeared during snapshot: {exc}")
            else:
                if (
                    not stat.S_ISDIR(current_root.st_mode)
                    or int(current_root.st_dev) != root_identity["device"]
                    or int(current_root.st_ino) != root_identity["inode"]
                ):
                    drift.append(f"checkpoint directory changed during snapshot: {root}")
            if manifest_entry is not None:
                try:
                    cur = os.stat(
                        TESSERA_SERVING_MANIFEST_FILENAME,
                        dir_fd=directory_fd,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    drift.append(
                        f"{root}: {TESSERA_SERVING_MANIFEST_FILENAME} disappeared during snapshot: {exc}"
                    )
                else:
                    if not stat.S_ISREG(cur.st_mode) or stat_signature(cur) != manifest_entry["manifest_stat"]:
                        drift.append(
                            f"{root}: {TESSERA_SERVING_MANIFEST_FILENAME} changed during snapshot"
                        )
            else:
                try:
                    os.stat(
                        TESSERA_SERVING_MANIFEST_FILENAME,
                        dir_fd=directory_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    pass
                else:
                    drift.append(
                        f"{root}: {TESSERA_SERVING_MANIFEST_FILENAME} appeared during snapshot"
                    )
            _kind, current_weight_names = _weight_filenames_in_dir_fd(directory_fd)
            if current_weight_names != expected_weight_names:
                drift.append(f"{root}: weight file set changed during snapshot")
            else:
                for wname, expected_sig in weight_stats.items():
                    try:
                        wst = os.stat(wname, dir_fd=directory_fd, follow_symlinks=False)
                    except OSError as exc:
                        drift.append(f"{root}: weight container {wname!r} disappeared: {exc}")
                    else:
                        if expected_sig[0] == "proc_fd":
                            try:
                                cur_target = os.readlink(wname, dir_fd=directory_fd)
                                cur_followed = os.stat(wname, dir_fd=directory_fd, follow_symlinks=True)
                            except OSError as exc:
                                drift.append(f"{root}: frozen weight link {wname!r} unreadable: {exc}")
                            else:
                                if (
                                    not stat.S_ISLNK(wst.st_mode)
                                    or cur_target != expected_sig[1]
                                    or not stat.S_ISREG(cur_followed.st_mode)
                                    or stat_signature(cur_followed) != expected_sig[2]
                                ):
                                    drift.append(
                                        f"{root}: weight container {wname!r} changed during snapshot"
                                    )
                        elif not stat.S_ISREG(wst.st_mode) or stat_signature(wst) != expected_sig[1]:
                            drift.append(
                                f"{root}: weight container {wname!r} changed during snapshot"
                            )
            return drift

        yield {
            "model_sha": accepted[0],
            "accepted_model_shas": accepted,
            "weight_content_sha256": weight_content_sha256,
            "manifest_sha256": manifest_sha256,
            "manifest_summary": manifest_summary,
            "manifest_parse_error": manifest_parse_error,
            "root_identity": root_identity,
            "snapshot_root": snapshot_root,
            "dir_fd": directory_fd,
            "check_unchanged": check_unchanged,
        }
    finally:
        os.close(directory_fd)


def snapshot_checkpoint_identity(
    model_dir: str | os.PathLike,
    *,
    card: Mapping[str, Any] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
    require_serving_manifest: bool = False,
) -> dict[str, Any]:
    """Bind ``model_sha``, ``weight_content_sha256``, and serving manifest from one open directory."""
    with open_checkpoint_snapshot(
        model_dir,
        card=card,
        observed_weight_content=observed_weight_content,
        require_serving_manifest=require_serving_manifest,
        compute_legacy_scopes=False,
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


def read_weight_content_manifest(model_dir: str | os.PathLike) -> Mapping[str, Any] | None:
    """Read an exact claim from the native sidecar or existing export metadata."""
    root = Path(model_dir)
    embedded = None
    quant_path = root / "quant_config.json"
    if quant_path.is_file():
        quant = _strict_json_object(quant_path.read_bytes(), where=str(quant_path))
        provenance = quant.get("provenance")
        if isinstance(provenance, Mapping):
            embedded = provenance.get("weight_content_manifest")
    sidecar = root / WEIGHT_CONTENT_MANIFEST_FILENAME
    manifest = _strict_json_object(sidecar.read_bytes(), where=str(sidecar)) if sidecar.is_file() else embedded
    if sidecar.is_file() and embedded is not None and manifest != embedded:
        raise ValueError("native and embedded weight content manifests conflict")
    if manifest is not None:
        _validate_weight_content_manifest(
            manifest, {path.name: path.stat().st_size for path in sorted(root.glob("*.safetensors"))},
            where=root)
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


def _strict_json_object(raw: bytes, *, where: str) -> Mapping[str, Any]:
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
        name for name in os.listdir(directory_fd)
        if isinstance(name, str) and name.endswith(".safetensors")
    )


def _open_regular_nofollow(
    directory_fd: int,
    name: str,
) -> tuple[int, os.stat_result]:
    # O_NONBLOCK: opening a FIFO must not wait for a writer; fstat then refuses it.
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK
    try:
        fd = os.open(name, flags, dir_fd=directory_fd)
    except OSError as exc:
        raise ValueError(f"cannot safely open weight container {name!r}: {exc}") from exc
    opened = os.fstat(fd)
    if not stat.S_ISREG(opened.st_mode):
        os.close(fd)
        raise ValueError(f"weight container is not a regular file: {name!r}")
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


def weight_stat_attestation(model_dir: str | os.PathLike) -> dict[str, Any]:
    """Cheap post-hash mutation detector for the large weight containers."""
    root = Path(model_dir)
    files = sorted(root.glob("*.safetensors"))
    return {
        "schema": WEIGHT_STAT_ATTESTATION_SCHEMA,
        "files": {
            path.name: {
                "bytes": int((info := path.stat()).st_size),
                "mtime_ns": int(info.st_mtime_ns),
                "ctime_ns": int(info.st_ctime_ns),
            }
            for path in files
        },
    }


def assert_weight_stat_attestation(
    card: Mapping[str, Any],
    model_dir: str | os.PathLike,
    *,
    observed_weight_content: Mapping[str, Any] | None = None,
    _dir_fd: int | None = None,
) -> None:
    """Fail if a weight changed after the card bound its exact content claim."""
    root = Path(model_dir)
    manifest = read_weight_content_manifest(root)
    if manifest is None and tuple(root.glob("*.safetensors")):
        raise ValueError("artifact carries no exact weight content manifest; re-attest and replay measurements")
    if observed_weight_content is not None:
        if observed_weight_content != manifest:
            raise ValueError("observed weight content differs from the immutable export manifest")
        return

    def _rehash() -> dict[str, Any]:
        if _dir_fd is not None:
            names = _current_safetensors_names(_dir_fd)
            hashed, _stats = _hash_weight_files_from_dir_fd(_dir_fd, names, where=str(root))
            return hashed
        return build_weight_content_manifest(root)

    expected = card.get("weight_stat_attestation")
    if expected is None:
        if manifest is not None and _rehash() != manifest:
            raise ValueError("weight content differs from the immutable export manifest")
        return
    if not isinstance(expected, Mapping) or expected.get(
        "schema"
    ) != WEIGHT_STAT_ATTESTATION_SCHEMA:
        raise ValueError("shipcard carries an invalid weight stat attestation")
    observed = weight_stat_attestation(model_dir)
    if observed != expected:
        if manifest is None or _rehash() != manifest:
            raise ValueError("weight file stats changed and content differs from the immutable export manifest")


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


def artifact_lane(card: Mapping[str, Any], *, model_dir=None) -> str | None:
    """Resolve one lane from independently retained card, build and config facts."""
    from .lane_declarations import all_lane_specs, lane_spec_for_container, load_lane_spec

    facts = [("card.lane", card.get("lane"))]
    build = card.get("build")
    if isinstance(build, Mapping):
        facts.extend((f"build.{key}", build.get(key)) for key in ("export_container", "quant_method"))
    if model_dir is not None:
        path = Path(model_dir) / "config.json"
        if path.is_file():
            config = _strict_json_object(path.read_bytes(), where=str(path))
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
    claim = build.get("achieved_bpp")
    if claim is None:
        return
    if not isinstance(claim, Mapping):
        raise ValueError("build.achieved_bpp must be a mapping")
    _claimed_bpp(claim.get("value"), where="build.achieved_bpp.value")


def _resolved_build(
    root: Path, build: Mapping[str, Any] | None, lane: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Return the build block with its recipe claims and lane."""
    build_payload = dict(build or {})
    _validate_build_bpp(build_payload)
    from .layer_config import prefill_frontier_replay_claim, read_layer_config_metadata

    # Validate a supplied marker before adding claims; do not silently repair
    # a build anchor whose research stamps were stripped.
    prefill_frontier_replay_claim(build_payload)
    recipe = build_payload.get("layer_config")
    if recipe and Path(recipe).is_file():
        metadata = read_layer_config_metadata(recipe)
        claim = prefill_frontier_replay_claim(metadata)
        if "quantizable_population" in metadata:
            build_payload["quantizable_population"] = metadata["quantizable_population"]
        if claim:
            for key, value in claim.items():
                if key in build_payload and build_payload[key] != value:
                    raise ValueError(f"prefill frontier replay build.{key} differs from recipe")
            build_payload.update(claim)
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
    card = json.loads(Path(path).read_text())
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

    `make(rows, card=, config_json=, model_sha=)` builds the record.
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
    try:
        config_json = (Path(model_dir) / "config.json").read_bytes().decode("utf-8")
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: cannot read the artifact's config.json: "
              f"{exc}", file=sys.stderr)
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
        record = make(rows, card=card, config_json=config_json,
                      model_sha=compute_model_sha(model_dir))
    except not_verified as exc:
        print(f"[shipcard] NOT VERIFIED -- {slot} stays unfilled and the "
              f"card stays unpublishable: {exc}", file=sys.stderr)
        return EXIT_NOT_VERIFIED
    except refused as exc:
        print(f"[shipcard] REFUSED -- {slot}: {exc}", file=sys.stderr)
        return 1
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


def fill_slot(
    path: str | os.PathLike,
    slot: str,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Append a verdict under the card and bound artifact directory locks."""
    target = Path(path)
    root = _slot_artifact_dir(target, load_shipcard(target))

    def fill(card):
        if _slot_artifact_dir(target, card) != root:
            raise ValueError("shipcard artifact location changed during slot update")
        if card.get("weight_stat_attestation") is not None:
            assert_weight_stat_attestation(card, root)
        if root != target.resolve().parent and card.get("model_sha") not in accepted_model_shas(root):
            raise ValueError("external artifact model_sha differs from the shipcard")
        if slot not in card["slots"]:
            raise KeyError(
                f"shipcard {path} has no slot {slot!r}; known: "
                f"{sorted(card['slots'])}")
        card["slots"][slot] = dict(record)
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
        if _slot_artifact_dir(target, card) != root:
            raise ValueError("shipcard artifact location changed during slot update")
        if card.get("weight_stat_attestation") is not None:
            assert_weight_stat_attestation(card, root)
        if root != target.resolve().parent and card.get("model_sha") not in accepted_model_shas(root):
            raise ValueError("external artifact model_sha differs from the shipcard")
        record = dict(build_record(card))
        card["slots"][UNIFORM_CONTROL_SLOT] = record
        card["updated"] = _now()
        written.append(record)

    updated = update_shipcard(target, fill, artifact_dir=root)
    return updated, written[0]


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


def fill_if_requested(
    path: str | os.PathLike | None,
    slot: str,
    record: Mapping[str, Any],
) -> None:
    """`fill_slot` when a `--shipcard` path was supplied; loud no-op otherwise.

    Serve-lane tools must never fail because of the record — the measurement is
    the point and the refusal lives in `verify`. Failures print and are ignored.
    """
    if not path:
        return
    try:
        fill_slot(path, slot, record)
        print(f"[shipcard] filled {slot} in {path}", flush=True)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[shipcard] WARN could not fill {slot} in {path}: {exc!r}",
              flush=True)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def verify(
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    required: Iterable[str] | None = None,
    observed_weight_content: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return the list of reasons this artifact is not shippable (empty = OK)."""
    problems: list[str] = []
    expected_sha = card.get("model_sha")
    with ExitStack() as stack:
        snap: dict[str, Any] | None = None
        effective_dir: str | os.PathLike | None = model_dir
        if model_dir is not None:
            try:
                snap = stack.enter_context(
                    open_checkpoint_snapshot(
                        model_dir,
                        card=card,
                        observed_weight_content=observed_weight_content,
                        require_serving_manifest=False,
                        compute_legacy_scopes=True,
                    )
                )
            except Exception as exc:
                problems.append(
                    "artifact changed since the shipcard was opened or its "
                    f"model_sha is not computable: {exc!r}"
                )
                effective_dir = None
            else:
                effective_dir = snap["snapshot_root"]

        try:
            artifact_lane(card, model_dir=effective_dir)
        except (KeyError, ValueError, OSError) as exc:
            problems.append(f"artifact lane is not resolvable: {exc}")

        if snap is not None and effective_dir is not None:
            try:
                assert_weight_stat_attestation(
                    card,
                    effective_dir,
                    observed_weight_content=observed_weight_content,
                    _dir_fd=snap["dir_fd"],
                )
                accepted = snap["accepted_model_shas"]
                on_disk = accepted[0]
                if expected_sha and on_disk != expected_sha:
                    # A card written under a superseded scope still describes its
                    # artifact faithfully under the identity it was computed with.
                    # Accept that identity rather than declaring every published
                    # artifact changed -- but only as a fallback, so a
                    # current-scope card is never checked the weak way (no legacy
                    # scope can produce a current-scope sha).
                    if expected_sha in accepted[1:]:
                        on_disk = expected_sha
            except Exception as exc:
                problems.append(
                    "artifact changed since the shipcard was opened or its "
                    f"model_sha is not computable: {exc!r}"
                )
                on_disk = None
            if on_disk is not None and expected_sha and on_disk != expected_sha:
                problems.append(
                    f"artifact changed since the shipcard was opened: "
                    f"on-disk model_sha {on_disk[:12]} != shipcard "
                    f"{str(expected_sha)[:12]} — re-run the serve lane")
                expected_sha = on_disk

        slots = card.get("slots") or {}
        # The published bpp is a load-bearing public claim: every matched-bpp
        # comparison against this artifact inherits it. A card whose claim
        # contradicts the bytes its own recipe declares has shipped twice (see
        # allocator_achieved_bpp), so refuse here rather than at card-writing time
        # — an export that already cost GPU hours should fail at PUBLICATION, the
        # blocking point, not lose its artifact to a gate. A card written before
        # this check existed carries no verdict and is left alone.
        achieved = ((card.get("build") or {}).get("achieved_bpp") or {})
        cross = achieved.get("cross_check") if isinstance(achieved, Mapping) else None
        if isinstance(cross, Mapping) and cross.get("verdict") == "DISAGREE":
            problems.append(
                "build.achieved_bpp contradicts the recipe's own serialized "
                f"bytes: {cross.get('detail')}"
            )
        # The exporter stamps ten build-lane keys; the cross-check above read one.
        # The rest of the forensic block is replayed here (#158).
        problems.extend(_verify_build_block(card))
        problems.extend(_verify_route_histogram(card, model_dir=effective_dir))
        problems.extend(_verify_research_route_override(card))

        if required is None:
            try:
                required = required_slots(card, model_dir=effective_dir)
            except (KeyError, ValueError, OSError):
                required = REQUIRED_SLOTS
        registry = ship_slot_registry()
        for slot in required:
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
) -> bool:
    """Does this artifact's menu have a rate axis a uniform control is about?

    Read from the artifact's own ``config.json`` OR from the card's build
    block, OR-ed rather than either alone: `required_slots` runs both with and
    without the artifact (the CLI's ``verify`` takes ``--model-dir`` and
    defaults to none), and an obligation that a single erasure removes is not
    an obligation.  The archived Gridbook lane pinned exactly this shape
    (``test_required_slots_rederives_strict_obligation_after_card_erasure``).

    Which containers have a rate axis is lane data: a lane whose spec
    declares a rate-axis format family, matched by its ``export_container``
    or by the ``quantization_config.quant_method`` its checkpoints declare
    (``lane_declarations.rate_axis_lanes``).  Today that is the Tessera lane.  A
    future container with a continuous rung axis declares its family in its
    lane spec; nothing here changes (decoupling step 6, PQ #1553).
    """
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
    if model_dir is None:
        return False
    try:
        config = json.loads(
            (Path(model_dir) / "config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, ValueError):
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
        effective_dir: str | os.PathLike | None = model_dir
        if model_dir is not None:
            snap = stack.enter_context(
                open_checkpoint_snapshot(
                    model_dir, card=card, require_serving_manifest=False
                )
            )
            effective_dir = snap["snapshot_root"]
        state = replay_uniform_control_for_override(
            record, card=card, model_dir=effective_dir, checkpoint_snapshot=snap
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
) -> tuple[str, ...]:
    """Return every slot default verification must replay.

    Container-required slots, then the artifact-derived lane's declared slots,
    then recognized optional claims that are present and non-null.

    Until 2026-09-02 the retired Gridbook codebook lane added three lane-scoped
    slots here, keyed off the artifact's own ``config.json``/``quant_config.json``;
    they are in ``archive/gridbook_lane_2026-09-02/`` with the lane.  The lane
    hook came back on 2026-09-03 in a form that reads the lane's OWN
    declaration instead of branching per lane here: the Tessera lane declares
    ``route.census`` and that slot is now required of a Tessera card.

    One live obligation is derived from the artifact rather than from a lane: a
    **rate-axis** artifact must carry the byte-matched uniform control's
    verdict.  It is re-derived from the artifact's own ``config.json`` as well
    as from the card, so nulling the claim or emptying the build block cannot
    erase the obligation -- and "no control was ever served" therefore reads as
    ``UNFILLED`` rather than as silence (#121).
    """
    required: list[str] = list(REQUIRED_SLOTS)
    # UNION, never replacement. A lane adds what its own gates[] declares and
    # can subtract nothing: the GGUF lane declares no `native_export.graph`
    # gate and is still required to close that slot, so lane-derivation cannot
    # be used to shrink a bar.
    required.extend(lane_gate_slots(artifact_lane(card, model_dir=model_dir)))
    if _is_rate_axis_artifact(card, model_dir=model_dir):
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
    card: Mapping[str, Any], *, model_dir: str | os.PathLike | None = None,
) -> list[str]:
    """Replay ``build.route_histogram``, and require it where the lane owes it.

    A lane whose spec sets ``route_histogram_required`` (the Tessera lane)
    writes ``serving_lane_provenance`` into every allocation's recipe, so its
    card that carries no histogram lost it between the recipe and the card.
    The obligation is read the way the uniform-control obligation is
    (``_is_rate_axis_artifact``): from the card's lane, its build block or the
    artifact's own config, OR-ed, so one erasure does not remove it. A native
    compressed-tensors card owes one only when the native exporter marked it
    (``build.route_histogram_owed``, stamped with the histogram, #1387), so a
    historical card that predates the marker keeps verifying. A histogram, wherever present, must be
    self-consistent: positive integer counts under string keys, route statuses
    summing to ``units_total``, and no more contracted units than units.
    """
    build = card.get("build")
    histogram = build.get("route_histogram") if isinstance(build, Mapping) else None
    if histogram is None:
        owed = (_lane_owes_route_histogram(card.get("lane"))
                or _is_rate_axis_artifact(card, model_dir=model_dir)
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
