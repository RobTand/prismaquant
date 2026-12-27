"""An additive candidate catalog over an unchanged BF16 adjoint capture.

The capture is never rewritten. A new record binds both the new candidate
catalog and this independently checked bridge back to the original capture.
No render is created, qualified, relabelled or priced here.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import stat as stat_module
from contextlib import contextmanager
from functools import partial as _partial
from pathlib import Path

from . import joint_catalog_schema as _catalog
from .activation_operators import format_family
from .contract_checks import exact_json_equals, strict_json_loads
from .cost_stage_checkpoint import canonical_json_sha256, publish_new_bytes
from .dev_mode import dev_mode_enabled, dev_warning, seal_check
from .digests import (
    DIRECT_ASCII_SPACED_LAX,
    bytes_sha256hex,
    file_digest_sha256hex,
    indent2_json_file_bytes,
    is_sha256hex,
)
from .file_identity import file_stat_signature
from .joint_catalog_schema import (
    CATALOG_SCHEMAS, CATALOG_SCHEMA_V1, CATALOG_SCHEMA_V2, _require,
    catalog_sources, catalog_view, extended_roster, hessian_references,
    read_catalog_json as _json, require_catalog_match as _same,
)
from .stage_inputs import bound_stat_fence as _bound_stat_fence, read_bound as _read_bound

SCHEMA = "prismaquant.joint_catalog_extension.v2"
#: v1 bound one whole completed receipt; v2 (PQ #993) binds the Stage A run
#: header, which every band and the complete receipt of one run share, so an
#: extension can be created from the first sealed band. v1 documents still
#: verify: their receipt's header must equal the header a slice carries.
SCHEMA_V1 = "prismaquant.joint_catalog_extension.v1"
SCHEMA_V4 = "prismaquant.joint_catalog_extension.v4"
HEADER_SCHEMAS = (SCHEMA, SCHEMA_V4)
INPUTS = ("original_plan", "original_prepared", "extended_plan", "extended_prepared")
# These select candidate artifacts or their output namespace; every other
# plan field, including the entire execution/derivative policy, stays exact.
CANDIDATE_PLAN_FIELDS = frozenset(("inputs", "output_root", "historical_encoder_reuse", "served_activation_policy",
                                  "stage_b_resource_policy", "execution", "max_gpu_bytes"))
PREPARED_SCIENCE = ("source_model_identity", "source_execution", "calibration_input",
                    "projection_backend", "reader_identity")
QUALIFIED_CELL_FIELDS = ("source_weight", "rendered_weight", "activation",
                         "encoding_identity_sha256", "wire_sha256", "render_file_sha256",
                         "render_origin", "render_comparison")
_VERIFIED_PAIR = {}
_VERIFIED_ENCODER_PROOFS = {}
_SELECTED_CATALOG = {}
ADOPTION_SCHEMA = "prismaquant.joint_catalog_source_adoption.v1"
EXPERT_WIRES_KEY = "expert_wires"
#: The one added format of every catalog before PQ #1432 (the R13 A4 build).
R13_ADDED_FORMAT = "PQ_FP4_R896"


#: Files whose stat fence drifted but whose content re-hashed to the recorded
#: digest, by fence message. Read it for the run's report; it never admits
#: anything by itself.
FENCE_REHASHED = {}


def catalog_stat_fence(stat):
    """The four stat keys a sealed catalog persists, projected from the one
    file identity (``file_identity.file_stat_signature``, PQ #1531). The
    dict is part of the sealed wire format: its keys and values are unchanged."""
    _device, inode, size, mtime_ns, ctime_ns = file_stat_signature(stat)
    return {"inode": inode, "bytes": size, "mtime_ns": mtime_ns, "ctime_ns": ctime_ns}


def _fence_drift(stat, recorded, content_sha256, message):
    """Return ``None`` when the stat fence holds, else the stat a content re-hash must hold.

    The stat fence (inode, bytes, mtime_ns, ctime_ns) is the cheap proof that
    the bytes did not change since the catalog was sealed. It is not the
    identity: ctime moves under metadata-only operations that no
    unprivileged tool can undo. A hard link added to or dropped from the
    same inode is the measured case (PQ #1495: 4,320 of 36,288 overlay
    wires, every one ctime-only, every one byte-identical to its recorded
    blob_sha256; PQ #1519: the links were producer stub and prep wire
    directories built from the same union campaign). So a stat mismatch is
    "unproven", not "changed". A size change is a content change and
    refuses here, without hashing, and so does an artifact with no recorded
    digest: it keeps the strict fence.
    """
    current = catalog_stat_fence(stat)
    if current == recorded:
        return None
    _require(content_sha256 is not None and current["bytes"] == recorded.get("bytes"), message + " differs")
    return current


def _rehash_drifted(path, before, content_sha256, message):
    """Admit a stat-drifted artifact only by its recorded digest, hashed while its stat held still."""
    with open(path, "rb") as handle:
        digest = file_digest_sha256hex(handle)
    _same(catalog_stat_fence(Path(path).stat()), before, f"{message} of {path} (stat while re-hashing)")
    _same(digest, content_sha256, f"{message} (content re-hash after stat drift) of {path}")
    return digest


def _artifact_fence(path, stat, recorded, content_sha256, message):
    """Admit a catalog artifact by its stat fence, or by its content when only metadata moved.

    The serial form of the overlay intake's pooled fence: ``_fence_drift``
    decides, ``_rehash_drifted`` proves.
    """
    drift = _fence_drift(stat, recorded, content_sha256, message)
    if drift is None:
        return
    _rehash_drifted(path, drift, content_sha256, message)
    FENCE_REHASHED[message] = FENCE_REHASHED.get(message, 0) + 1


def _captured(job, *args, **kwargs):
    """Run one fence hash job, returning its outcome rather than raising it.

    A stream entry that fails while it is only read ahead is read again when
    the consumer asks for it (``io_engine`` module docstring). A fence
    refusal is final, and a file is hashed once for every check it answers,
    so the job's own exception travels as the value and the admitting thread
    raises it, the same object the job raised.
    """
    try:
        return (job(*args, **kwargs), None), None
    except Exception as exc:  # noqa: BLE001 -- raised by the admitting thread
        return (None, exc), None


@contextmanager
def _fence_hashes(jobs):
    """Run fence hash ``jobs`` through the process's IO engine; yield their results in order.

    ``jobs`` is ``[(bytes read, job, args, kwargs)]``. Each job is one range
    entry of one ``io_engine.read_stream`` (PQ #1531), so how many run at once
    is the engine's to decide from its measured rates, and the pool is the
    engine's one pool (PQ #1294). The results iterator yields each job's
    return value in ``jobs`` order and raises the first failed job's own
    exception, in order. Leaving the block closes the stream: a job not yet
    started never starts, and one in flight is waited for.

    A hash job holds nothing once it returns but its digest, so each entry
    is charged no held bytes and the stream reads as far ahead as the
    engine's workers allow.
    """
    from .io_engine import FixedBudget, ReadEntry, read_stream
    if not jobs:
        yield iter(())
        return
    entries = [ReadEntry(key=index, path=None, size=int(size), limit=int(size), held_bytes=0,
                         expected_sha256=None, decoder=None, group=index,
                         reader=_partial(_captured, job, *args, **kwargs))
               for index, (size, job, args, kwargs) in enumerate(jobs)]

    def results(stream):
        for index in range(len(entries)):
            (delivered,) = stream.take(index)
            stream.release()
            value, error = delivered.value
            if error is not None:
                raise error
            yield value

    with read_stream(entries, budget=FixedBudget(buffer_bytes=1)) as stream:
        yield results(stream)


class _StreamedFences:
    """Stat fences checked inline, drifted re-hashes proven on the IO engine (PQ #1522, #1531).

    ``check`` is ``_artifact_fence`` with the proof deferred: ``_fence_drift``
    decides on the calling thread, so a size change and an undigested drift
    refuse before anything is hashed, and a drifted artifact's
    ``_rehash_drifted`` is queued. ``streamed_fences`` proves every queued
    re-hash, in the order it was queued, before its block exits, so a caller
    that returns after the block never returns an unproven artifact.
    """

    def __init__(self):
        self._queued = []

    def check(self, path, stat, recorded, content_sha256, message):
        drift = _fence_drift(stat, recorded, content_sha256, message)
        if drift is None:
            return
        self._queued.append((message, (drift["bytes"], _rehash_drifted,
                                       (path, drift, content_sha256, message), {})))

    def drain(self):
        queued, self._queued = self._queued, []
        with _fence_hashes([job for _, job in queued]) as results:
            for (message, _), _digest in zip(queued, results):
                FENCE_REHASHED[message] = FENCE_REHASHED.get(message, 0) + 1


@contextmanager
def streamed_fences():
    """A ``_StreamedFences`` whose queued re-hashes are all proven on exit."""
    fences = _StreamedFences()
    yield fences
    fences.drain()


def _verify_overlay_payload(observed, blob_sha256, *, rehash, hash_render):
    """One overlay cell's hash job; returns the render digest when it hashed the render.

    ``observed`` maps ``wire``/``render`` to ``(path, drift, stat)``, where
    ``stat`` is the fence the intake saw: the recorded one when it held, the
    drifted one otherwise. A digest is accepted only while that stat still
    holds after the read. The wire is read once, whether it is here for its
    drifted fence, for ``verify_payloads`` or for both, because both compare
    the same digest with the same recorded blob_sha256.
    """
    wire, drift, _ = observed["wire"]
    if rehash:
        _rehash_drifted(wire, drift, blob_sha256, "overlay current wire fence")
    else:
        with open(wire, "rb") as handle:
            digest = file_digest_sha256hex(handle)
        _same(catalog_stat_fence(wire.stat()), observed["wire"][2], f"overlay wire {wire} (stat while hashing)")
        _same(digest, blob_sha256, f"overlay wire bytes of {wire}")
    if not hash_render:
        return None
    render, _, before = observed["render"]
    with open(render, "rb") as handle:
        digest = file_digest_sha256hex(handle)
    _same(catalog_stat_fence(render.stat()), before, f"overlay render {render} (stat while hashing)")
    return digest


def _seal(expected, actual, message, *, same=None):
    """A run-gate seal (PQ #1147): certified mode refuses exactly as ``_same``
    or ``_require`` would; dev mode prints both values and continues."""
    return seal_check(message, expected, actual, where="joint catalog extension",
                      same=same, refusal=lambda: ValueError(
                          "joint catalog extension: " + message + (" differs" if same is None else "")))


def _read_catalog_wire_contract():
    raise ValueError("a catalog extension requires an explicit format contract")


added_format_recipe = _partial(_catalog.added_format_recipe, _read_catalog_wire_contract)


def added_format_recipes(contract=None):
    """A memoized ``fmt -> recipe`` lookup over one read of the pinned contract.

    A catalog pair or overlay names a few formats over many cells; the table
    is read once and each format's recipe derived once.
    """
    if contract is None:
        contract = _read_catalog_wire_contract()
    memo = {}

    def recipe(fmt):
        if fmt not in memo:
            memo[fmt] = added_format_recipe(fmt, contract=contract)
        return memo[fmt]
    return recipe


def catalog_control_bindings(catalog):
    """Every file a catalog binds for intake: original prepared and PWC, each cost, each proof.

    Proofs are deduplicated by digest; a source with no proof names none.
    """
    bindings = [catalog[key] for key in ("old_prepared", "old_pwc") if catalog.get(key) is not None]
    proofs = {}
    for source in catalog_sources(catalog):
        if source.get("cost") is not None:
            bindings.append(source["cost"])
        if source.get("reseal_proof") is not None:
            proofs.setdefault(source["reseal_proof"]["sha256"], source["reseal_proof"])
    return bindings + [proofs[key] for key in sorted(proofs)]


class EncoderAdoptionValidation:
    """One operation's retained proof bytes, fenced on entry and completion.

    Results are borrowed read-only metadata. Repeating a cell does no file
    metadata work; every distinct dependency is rechecked before successful
    completion, so a changed proof invalidates the whole operation.
    """
    def __init__(self):
        self._proofs, self._catalogs, self._fences = {}, {}, {}
        self._active = False

    def __enter__(self):
        _require(not self._active, "adoption validation cannot nest")
        self._active = True
        return self

    def verify(self, adoption, *, fmt):
        _require(self._active, "adoption validation is outside its operation")
        key = (dev_mode_enabled(), *_adoption_coordinates(adoption, fmt))
        if key not in self._proofs:
            result = validated_encoder_adoption(adoption, fmt=fmt)
            for path, digest, fence in result["fences"]:
                _same(self._fences.setdefault((path, digest), fence), fence,
                      "encoder proof dependency changed during operation")
            self._proofs[key] = result
        return self._proofs[key]

    def catalog(self, bound):
        _require(self._active, "adoption validation is outside its operation")
        key = (bound["path"], bound["sha256"])
        if key not in self._catalogs:
            self._fences[key] = _bound_stat_fence(Path(bound["path"]))
            self._catalogs[key] = _json(bound, "selected candidate catalog")
        return self._catalogs[key]

    def __exit__(self, kind, error, traceback):
        _require(self._active, "adoption validation has already ended")
        self._active = False
        if kind is None:
            for (path, digest), fence in self._fences.items():
                _same(_bound_stat_fence(Path(path)), fence, "encoder proof dependency changed during operation")
        return False


def unit_kind(name):
    _require(isinstance(name, str) and name, "encoder proof requires a unit name")
    return "routed" if ".experts." in name else "dense"


def _adoption_coordinates(adoption, fmt):
    _require(isinstance(adoption, dict) and adoption.get("schema") == ADOPTION_SCHEMA,
             "encoder adoption schema differs or uses a retired proof format")
    reference, candidate = adoption.get("reference_encoding_identity"), adoption.get("candidate_encoding_identity")
    _require(isinstance(reference, dict) and isinstance(candidate, dict), "encoder adoption identities are missing")
    old, new = reference.get("encoder_source_sha256"), candidate.get("encoder_source_sha256")
    _require(is_sha256hex(old) and is_sha256hex(new), "encoder adoption needs exact source seals")
    fixture = reference.get("encoder_fixture_id")
    _require(is_sha256hex(fixture), "encoder adoption needs an exact fixture identity")
    _same(fixture, candidate.get("encoder_fixture_id"), "adopted encoder fixture")
    proof = adoption.get("encoder_source_proof")
    if proof is not None:
        _require(isinstance(proof, dict) and set(proof) == {"path", "sha256"}
                 and isinstance(proof["path"], str) and is_sha256hex(proof["sha256"]),
                 "encoder proof needs a bound path and SHA256")
    family = format_family(fmt)
    _require(fmt.startswith(family + "_R") and fmt.rpartition("_R")[2].isdigit(),
             "encoder proof requires a rate format")
    return old, new, fixture, (unit_kind(candidate.get("unit")), family), (
        None if proof is None else (proof["path"], proof["sha256"]))


def _reseal_arm_cells(arm, result, pins, fixture):
    """Bind the measured comparison to its encoder transition and fused stages."""
    comparison = result.get("comparison", result)
    _require(comparison["kind"] == "comparison" and comparison["ok"] is True
             and comparison["identity_matches_with_pins_substituted"] is True,
             "encoder proof comparison did not pass")
    pq, encoder = "prismaquant_source_sha256", "encoder_source_sha256"
    old, new = comparison["old_pins"], comparison["new_pins"]
    for side, block in (("old", old), ("new", new)):
        _require(set(block) == {pq, encoder} and is_sha256hex(block[pq]), "encoder proof arm pins invalid")
        _same(block[encoder], pins[side][encoder], "encoder proof arm source")
    same_tree = old == pins["old"] and new == pins["new"]
    if not same_tree:
        _require(pins["old"][pq] == pins["new"][pq] and old[pq] == new[pq] and old[encoder] != new[encoder],
                 "encoder proof cross-tree arm must change only the encoder")
    _require(arm.get("pin_scope") in (None, "same-tree" if same_tree else "cross-tree"),
             "encoder proof arm pin scope differs")
    _same(sorted(comparison.get("dropped_settings") or ()), sorted(pins.get("drop_settings", ())),
          "encoder proof dropped settings")
    cells = comparison["cells"]
    _require(isinstance(cells, list) and cells, "encoder proof arm has no measured cells")
    if old[encoder] != new[encoder]:
        counts = result["fused_engagement"]["summary"]
        _require(type(counts["encode_windows"]) is int and counts["encode_windows"] > 0,
                 "encoder proof has no encode window")
        for stage, field, value in (("stage1", "recipe_body", "tcq"), ("stage2", "recipe_plane", "lut16")):
            admitted, fused = counts[stage + "_admitted"], counts[stage + "_fused"]
            _require(type(admitted) is int and type(fused) is int and min(admitted, fused) >= 0
                     and counts.get(stage + "_counts_agree", True) is True and (stage != "stage1" or admitted == fused),
                     f"encoder proof {stage} counts disagree")
            _require(all(cell.get(field) for cell in cells), f"encoder proof arm lacks {field}")
            if any(cell[field] == value for cell in cells):
                _require(min(admitted, fused) > 0, f"encoder proof never ran fused {stage}")
        for key in ("stage1_refused", "stage2_refused", "stage2_tripped", "stage2_nonfinite"):
            _require(type(counts[key]) is int and counts[key] == 0, "encoder proof failed " + key)
    for cell in cells:
        _require(cell["ok"] is True and cell["byte_identical"] is True and cell["encoder_fixture_id"] == fixture
                 and is_sha256hex(cell["blob_sha256"]) and type(cell["blob_bytes"]) is int and cell["blob_bytes"] > 0,
                 "encoder proof cell is not byte-identical under the fixture")
        family = format_family(cell["format_name"])
        _same(cell["family"], family, "encoder proof cell family")
        _require(type(cell["body_rate_q256"]) is int, "encoder proof cell rate must be an integer")
        _same(cell["format_name"], f'{family}_R{cell["body_rate_q256"]}', "encoder proof cell rate")
        yield dict(cell, kind=unit_kind(cell["qname"]))


def _verified_reseal_bundle(proof):
    """Authenticate the bundle and read its fixture and each arm under the same stat fences."""
    key = proof["path"], proof["sha256"]
    cached = _VERIFIED_ENCODER_PROOFS.get(key)
    if cached and all(_bound_stat_fence(Path(path)) == fence for path, _, fence in cached["fences"]):
        return cached
    dependencies, fences = [], []

    def read_dependency(bound):
        path, digest = bound["path"], bound["sha256"]
        _require(isinstance(path, str) and Path(path).is_absolute() and is_sha256hex(digest),
                 "encoder proof dependency requires an absolute path and SHA256")
        dependencies.append(dict(bound))
        fences.append((path, digest, _bound_stat_fence(Path(path))))
        return strict_json_loads(_read_bound(bound, "encoder proof dependency"),
                                 duplicate=lambda k: ValueError(f"encoder proof repeats {k}"),
                                 constant=lambda k: ValueError(f"encoder proof has nonfinite {k}"))

    document = read_dependency(proof)
    _same(document.get("schema"), "prismaquant.reseal_proof_bundle.v1", "encoder proof schema")
    _require(document.get("ok") is True and document.get("encoder_fixture_id_equal") is True,
             "encoder proof does not certify the migration")
    pins = document["pins"]
    for side in ("old", "new"):
        block = pins[side]
        _require(set(block) == {"prismaquant_source_sha256", "encoder_source_sha256"}
                 and all(map(is_sha256hex, block.values())), "encoder proof source pins invalid")
    sources = {side: pins[side]["encoder_source_sha256"] for side in ("old", "new")}
    fixture_record = document["fixture_id"]
    fixture = fixture_record["ids"]["old"]
    _require(is_sha256hex(fixture), "encoder proof fixture identity invalid")
    _same(fixture_record["ids"], {"old": fixture, "new": fixture}, "bundled fixture identity")
    observed = read_dependency({"path": fixture_record["result"], "sha256": fixture_record["result_sha256"]})
    _require(observed["kind"] == "fixture_id" and observed["ok"] is True and observed["fixture_id_equal"] is True,
             "encoder fixture proof did not pass")
    _same(observed["encoder_source_sha256"], sources, "fixture proof source pair")
    _same(observed["encoder_fixture_ids"], fixture_record["ids"], "fixture proof identity")
    arms = document["arms"]
    _require(isinstance(arms, list) and arms, "encoder proof has no measured comparison arms")
    cells = []
    for arm in arms:
        result = read_dependency({"path": arm["result"], "sha256": arm["result_sha256"]})
        cells.extend(_reseal_arm_cells(arm, result, pins, fixture))
    _require(type(document["min_cells"]) is int and type(document["cell_count"]) is int
             and 0 < document["min_cells"] <= len(cells) == document["cell_count"]
             and exact_json_equals(document["cells"], cells), "encoder proof cells differ from measured arms")
    strata = {}
    for cell in cells:
        strata.setdefault(cell["kind"], {}).setdefault(cell["family"], []).append(cell["body_rate_q256"])
    _require(exact_json_equals(document["strata"], strata), "encoder proof strata differ from measured cells")
    source = document["source_checks"]["encoder"]
    _same(source["sha256"], sources["new"], "declared candidate producer source")
    _require(isinstance(source["tree"], str) and Path(source["tree"]).is_absolute(),
             "encoder proof has no bound candidate producer package")
    for path, _, fence in fences:
        _same(_bound_stat_fence(Path(path)), fence, "encoder proof dependency changed during verification")
    result = dict(sources=sources, fixture=fixture, covered={(k, f) for k in strata for f in strata[k]},
                  producer_package={"path": source["tree"], "sha256": sources["new"]},
                  dependencies=dependencies, fences=tuple(fences))
    _VERIFIED_ENCODER_PROOFS.clear()
    _VERIFIED_ENCODER_PROOFS[key] = result
    return result


def validated_encoder_adoption(adoption, *, fmt):
    """A dev waiver can admit an uncovered source pair or stratum, but cannot certify it."""
    old, new, fixture, stratum, _ = _adoption_coordinates(adoption, fmt)
    proof = adoption.get("encoder_source_proof")
    unproven = dict(proof=None, producer_package=None, dependencies=[], fences=(),
                    encoder_source_proof_covered=False, stratum=list(stratum))
    if proof is None:
        migration = f"{stratum[0]}:{stratum[1]} encoder source {old} -> {new}"
        _seal("a reseal proof covering " + migration, None,
              "added candidate names no encoder source proof for " + migration, same=False)
        return unproven
    try:
        bundle = _verified_reseal_bundle(proof)
    except (KeyError, AttributeError, TypeError, OSError) as error:
        raise ValueError(f"joint catalog extension: invalid encoder proof: {error}") from error
    _same(bundle["fixture"], fixture, "fixture proof identity")
    covered = bundle["covered"]
    if not (_seal(old, bundle["sources"]["old"], "encoder proof old source")
            and _seal(new, bundle["sources"]["new"], "encoder proof new source")
            and _seal(list(stratum), sorted(map(list, covered)),
                      "encoder proof does not cover the added candidate stratum", same=stratum in covered)):
        return dict(unproven, fences=bundle["fences"])
    return dict(proof=dict(proof), producer_package=dict(bundle["producer_package"]),
                dependencies=copy.deepcopy(bundle["dependencies"]), fences=bundle["fences"],
                encoder_source_proof_covered=True, stratum=list(stratum))


def require_selected_catalog_cell(data, name, fmt, *, validation=None, fences=None):
    """Rebind an added selected cell to its exact catalog row and current files.

    ``fences`` is the caller's ``streamed_fences``: a drifted wire's re-hash
    then runs on its pool and is proven when that block exits (PQ #1522).
    Without it the fence is checked, and re-hashed, here.
    """
    bound = data.inputs.get("candidate_overlay")
    _same(data.payload.get("provenance", {}).get("candidate_overlay"), bound, "selected overlay provenance")
    _require(isinstance(bound, dict), "selected candidate has no explicit catalog overlay")
    if validation is not None:
        catalog = validation.catalog(bound)
        key = (bound["path"], bound["sha256"], id(catalog))
    else:
        key = (bound["path"], bound["sha256"], _bound_stat_fence(Path(bound["path"])))
        catalog = None
    if key not in _SELECTED_CATALOG:
        catalog = catalog if catalog is not None else _json(bound, "selected candidate catalog")
        _require(catalog.get("schema") in CATALOG_SCHEMAS, "selected candidate catalog schema differs")
        rows = {(row["qname"], row["format"]): row for row in catalog["cells"]}
        _same(len(rows), len(catalog["cells"]), "selected catalog unique cells")
        _SELECTED_CATALOG.clear()
        _SELECTED_CATALOG[key] = rows
    row = _SELECTED_CATALOG[key].get((name, fmt))
    _require(row is not None, "selected cell absent from bound overlay")
    cell = data.cells[name, fmt]
    for field in ("record", "wire", "render", "catalog_source_adoption"):
        _same(cell.get(field), row.get(field), "selected catalog " + field)
    adoption = row["catalog_source_adoption"]
    proof = (validation.verify(adoption, fmt=fmt) if validation is not None
             else validated_encoder_adoption(adoption, fmt=fmt))
    _same(adoption["candidate_encoding_identity"], cell["record"]["identity"], "selected candidate identity")
    reference_pair = tuple(adoption["reference_pair"])
    _require(reference_pair in data.cells and reference_pair[0] == name, "selected adoption reference absent")
    reference = data.cells[reference_pair]["record"]["identity"]
    for field in ("unit", "source", "projection", "calibration", "encoder_fixture_id"):
        _same(reference.get(field), adoption["reference_encoding_identity"].get(field), "selected reference " + field)
        _same(reference.get(field), cell["record"]["identity"].get(field), "selected candidate " + field)
    fence = _artifact_fence if fences is None else fences.check
    for field in ("wire", "render"):
        path = Path(row[field])
        _require(path.is_absolute() and not path.is_symlink() and path.is_file(), "selected artifact is not regular")
        fence(path, path.stat(), row[field + "_stat"],
                        cell["record"]["blob_sha256"] if field == "wire" else None,
                        "selected current " + field + " fence")
    return {"qualification_activation": copy.deepcopy(row["activation"]),
            "adoption": copy.deepcopy(adoption), "wire_root": str(Path(row["wire"]).resolve().parent),
            "catalog": dict(bound), **proof}


def _pairs(prepared):
    formats = prepared.get("formats_by_qname")
    _require(isinstance(formats, dict) and formats, "prepared candidate roster is missing")
    pairs = set()
    for name, values in formats.items():
        _require(isinstance(name, str) and isinstance(values, (list, dict)) and values,
                 "malformed prepared candidate roster")
        for fmt in values:
            _require(isinstance(fmt, str), "candidate format is not a string")
            if fmt != "BF16":
                pairs.add((name, fmt))
    return pairs


def verify_catalog_pair(inputs):
    """Check a proposed overlay without issuing any capture-reuse authority."""
    from .joint_campaign_ledger import roster_digest
    from .qname_layers import qname_layer
    from .production_weight_cache import ProductionWeightCache
    from .joint_head_walk_quanta import PREPARED_SCHEMA, RENDER_COMPARISON_BY_ORIGIN

    _require(isinstance(inputs, dict) and set(inputs) == set(INPUTS), "four exact input bindings required")
    documents = {name: _json(inputs[name], name) for name in INPUTS}
    old_plan, new_plan = documents["original_plan"], documents["extended_plan"]
    old, new = documents["original_prepared"], documents["extended_prepared"]
    bindings = list(inputs.values()) + [old["production_cache"], new["production_cache"]]
    # The catalog declares the added coverage (PQ #1432): every added cell of
    # the extended PWC is exactly one of its cells, whatever its format.
    overlay = (new_plan.get("inputs") or {}).get("candidate_overlay")
    _require(isinstance(overlay, dict) and set(overlay) == {"path", "sha256"},
             "extended plan binds no candidate overlay catalog")
    bindings.append(overlay)
    from .joint_stageb_resources import require_plan_resources
    resources = require_plan_resources(old_plan, new_plan, inputs["original_plan"], inputs["original_prepared"])
    _same(new.get("stage_b_resource_policy"), new_plan.get("stage_b_resource_policy"), "extended resource policy")
    if resources is not None:
        bindings += [new_plan["stage_b_resource_policy"], *resources["inputs"].values()]
    _same(old_plan.get("served_activation_policy"), old.get("served_activation_policy"), "original served policy")
    _same(new_plan.get("served_activation_policy"), new.get("served_activation_policy"), "extended served policy")
    if new_plan.get("served_activation_policy") is not None:
        from .joint_served_activation import verify_policy
        _require(old_plan.get("served_activation_policy") is None, "cannot replace an original served policy")
        policy = verify_policy(new_plan["served_activation_policy"], original_prepared=inputs["original_prepared"])
        _same(policy["calibration_input"], old["calibration_input"], "served-group calibration")
        bindings += [new_plan["served_activation_policy"], policy["census"]]
    fences = tuple((b["path"], b["sha256"], _bound_stat_fence(Path(b["path"]))) for b in bindings)
    pair_key = (dev_mode_enabled(), fences)
    if pair_key in _VERIFIED_PAIR:
        cached = _VERIFIED_PAIR[pair_key]
        if cached["proof_fences"] == tuple((path, digest, _bound_stat_fence(Path(path)))
                                            for path, digest, _fence in cached["proof_fences"]):
            return dict(cached["evidence"])
    _same({k: v for k, v in old_plan.items() if k not in CANDIDATE_PLAN_FIELDS},
          {k: v for k, v in new_plan.items() if k not in CANDIDATE_PLAN_FIELDS},
          "BF16 source/calibration/derivative/execution plan")
    for name, prepared, plan in (("original", old, old_plan), ("extended", new, new_plan)):
        _same(prepared.get("schema"), PREPARED_SCHEMA, name + " prepared schema")
        _same(prepared.get("status"), "complete", name + " preparation completion")
        _same(prepared.get("plan_sha256"), inputs[name + "_plan"]["sha256"], name + " prepared plan")
        _same(prepared.get("calibration_input", {}).get("artifact_sha256"),
              plan.get("calibration_input", {}).get("sha256"), name + " calibration artifact")
    for key in PREPARED_SCIENCE:
        _require(key in old and key in new, "missing prepared scientific identity " + key)
        _same(old[key], new[key], "prepared " + key)
    old_pairs, new_pairs = _pairs(old), _pairs(new)
    old_names, new_names = set(old["formats_by_qname"]), set(new["formats_by_qname"])
    fresh = new_names - old_names
    # The original cache keeps all source cells. Compare the copies for units that both caches price.
    retained = {pair for pair in old_pairs if pair[0] in new_names}
    if not fresh:
        _same(old_names, new_names, "source qname roster")
    _require(retained <= new_pairs and bool(new_pairs - old_pairs),
             "catalog must strictly add candidates without removing any from retained units")
    catalog = _json(overlay, "candidate overlay catalog")
    catalog_view(catalog)
    declared = [(cell.get("qname"), cell.get("format")) for cell in catalog["cells"]]
    _same(len(set(declared)), len(declared), "unique catalog-declared added cells")
    _same(sorted(new_pairs - old_pairs), sorted(declared), "catalog-declared added cells")
    for name, extended in new["formats_by_qname"].items():
        formats = old["formats_by_qname"].get(name, ["BF16"])
        _require(set(formats) <= set(extended), "original candidate removed for " + name)
        added = [fmt for fmt in extended if fmt not in formats]
        _require(name not in fresh or added, "fresh unit has no added candidate: " + name)
        expected = tuple(formats) if not added else extended_roster(formats, added)
        _same(tuple(extended), expected,
              "extended candidate order (added formats, sorted, before terminal BF16) for " + name)

    caches = {}
    for name, prepared, plan, pairs in (("original", old, old_plan, old_pairs),
                                        ("extended", new, new_plan, new_pairs)):
        cache = pickle.loads(_read_bound(prepared["production_cache"], name + " production cache"))
        _require(isinstance(cache, ProductionWeightCache), name + " cache owner is not ProductionWeightCache")
        metadata = cache.metadata or {}
        _same(metadata.get("inputs"), plan["inputs"], name + " cache input catalog")
        _same(metadata.get("schema"), PREPARED_SCHEMA, name + " cache schema")
        _same(set(cache.weights), pairs, name + " render roster")
        _same(set(metadata.get("verified_cells", {})), pairs, name + " verified cell roster")
        _same(prepared.get("measured_cells"), len(pairs), name + " measured cell count")
        for field in ("source_model_identity", "reader_identity", "projection_backend"):
            _same(metadata.get(field), prepared[field], name + " cache " + field)
        caches[name] = cache
    previous, extended = caches["original"], caches["extended"]
    if resources is not None:
        _same({pair: str(Path(extended._path_for_value(path)).absolute()) for pair, path in extended.weights.items()},
              {tuple(row["member"]): row["path"] for row in resources["candidate_files"]},
              "resource-policy actual candidate file roster")
    _same(previous.levers, extended.levers, "original render levers")
    if fresh:
        shared = old_names & new_names
        _same({name: value for name, value in (previous.activation_max_abs or {}).items() if name in shared},
              {name: value for name, value in (extended.activation_max_abs or {}).items() if name in shared},
              "retained activation maxima mapping")
    else:
        _same(previous.activation_max_abs, extended.activation_max_abs, "original activation maxima mapping")
    old_verified, new_verified = previous.metadata["verified_cells"], extended.metadata["verified_cells"]
    for pair in sorted(retained):
        _same(previous.weights[pair], extended.weights[pair], "original render path " + repr(pair))
        _same(old_verified[pair], new_verified[pair], "original qualified identity " + repr(pair))
    source_by_name = {}
    for (name, _fmt), cell in old_verified.items():
        source = cell["source_weight"]
        if name in source_by_name:
            _same(source_by_name[name], source, "original source identity " + name)
        source_by_name[name] = source
    additions = sorted(new_pairs - old_pairs)
    proof_fences = set()
    recipe = added_format_recipes()
    with EncoderAdoptionValidation() as proof_checks:
        for pair in additions:
            is_fresh = pair[0] in fresh
            cell = new_verified[pair]
            _require(isinstance(cell, dict) and all(k in cell for k in QUALIFIED_CELL_FIELDS),
                     "added candidate lacks actual render qualification " + repr(pair))
            _same(cell["render_origin"], "encoded", "historical candidate render origin")
            _same(cell["render_comparison"], RENDER_COMPARISON_BY_ORIGIN["encoded"],
                  "actual render/wire comparison")
            if is_fresh:
                source_by_name.setdefault(pair[0], cell["source_weight"])
            _same(cell["source_weight"], source_by_name.get(pair[0]), "added candidate source " + repr(pair))
            for key in ("encoding_identity_sha256", "wire_sha256", "render_file_sha256"):
                value = cell[key]
                _require(is_sha256hex(value), "added candidate lacks " + key)
            _require(isinstance(extended.weights[pair], str), "added render must name its existing file")
            rendered = cell["rendered_weight"]
            digest = rendered.get("content_sha256") if isinstance(rendered, dict) else None
            _require(is_sha256hex(digest), "added candidate lacks measured rendered tensor identity")
            _same(rendered.get("shape"), cell["source_weight"].get("shape"), "added render shape")
            adoption = cell.get("catalog_source_adoption")
            _require(isinstance(adoption, dict) and adoption.get("schema") == ADOPTION_SCHEMA,
                     "added candidate lacks explicit source/H adoption evidence")
            reference_pair = tuple(adoption.get("reference_pair", []))
            if is_fresh:
                layer = qname_layer(pair[0])
                _require(reference_pair in old_pairs and layer is not None and qname_layer(reference_pair[0]) == layer,
                         "The fresh unit reference must name an original candidate in the same layer.")
            else:
                _require(reference_pair in old_pairs and reference_pair[0] == pair[0],
                         "adoption reference is not an original candidate of the same unit")
            reference = adoption.get("reference_encoding_identity")
            candidate = adoption.get("candidate_encoding_identity")
            _require(isinstance(reference, dict) and isinstance(candidate, dict), "adoption identities are missing")
            _same(canonical_json_sha256(reference, where="adopted reference encoding"),
                  old_verified[reference_pair]["encoding_identity_sha256"], "authenticated original encoding identity")
            _same(canonical_json_sha256(candidate, where="adopted candidate encoding"),
                  cell["encoding_identity_sha256"], "authenticated added encoding identity")
            for field in ("unit", "source", "projection", "calibration", "encoder_fixture_id"):
                _require(field in reference and field in candidate, "adoption identity lacks " + field)
                if not is_fresh:
                    _same(reference[field], candidate[field], "adopted source/H " + field)
            if is_fresh:
                _same(reference["unit"], reference_pair[0], "reference unit")
            _same(candidate["unit"], pair[0], "adopted unit")
            _same(candidate.get("recipe"), recipe(pair[1]), "added candidate recipe for " + pair[1])
            # Hash the existing source-migration proof once; do not manufacture a
            # new proof or silently normalize another encoding field here.
            verified_proof = proof_checks.verify(adoption, fmt=pair[1])
            proof_fences.update(verified_proof["fences"])
    science = {"plan": {k: v for k, v in old_plan.items() if k not in CANDIDATE_PLAN_FIELDS},
               "original_execution": old_plan["execution"], "original_max_gpu_bytes": old_plan.get("max_gpu_bytes"),
               "prepared": {key: old[key] for key in PREPARED_SCIENCE},
               "qnames": sorted(old["formats_by_qname"])}
    evidence = {"original_cells": len(old_pairs), "extended_cells": len(new_pairs),
            "added_cells": len(additions),
            "added_pairs_sha256": canonical_json_sha256(additions, where="added candidate pairs"),
            "scientific_identity_sha256": canonical_json_sha256(science, where="adjoint science"),
            "source_qnames": len(old["formats_by_qname"])}
    if fresh:
        evidence["extended_unit_roster_sha256"] = roster_digest(sorted(new_names))
    _same(fences, tuple((b["path"], b["sha256"], _bound_stat_fence(Path(b["path"])))
                        for b in bindings), "catalog metadata changed during verification")
    # One validated pair under its admission policy. Rebinding 45 records does
    # not deserialize both large PWCs 45 times. Every dependency keeps the bound
    # reader's inode/size/mtime/ctime fence; drift revalidates from bytes.
    _VERIFIED_PAIR.clear()
    _VERIFIED_PAIR[pair_key] = {"evidence": evidence, "proof_fences": tuple(sorted(proof_fences))}
    return dict(evidence)


def _run_header(capture):
    """The Stage A run header of a completed receipt or a sealed band."""
    from .joint_adjoint_slices import AdjointSliceRefused, stage_a_run_header
    try:
        return stage_a_run_header(capture)
    except AdjointSliceRefused as exc:
        raise ValueError("joint catalog extension: actual completed Stage A capture "
                         f"or sealed checkpoint band required ({exc})") from exc


def _check_capture(header, inputs, original):
    """Check a Stage A run header answers for the original campaign."""
    _require(isinstance(header, dict) and isinstance(header.get("run_identity"), dict),
             "a Stage A run header is required")
    identity = header["run_identity"]
    _same(identity.get("plan_sha256"), inputs["original_plan"]["sha256"], "capture original plan")
    _same(identity.get("prepared_sha256"), inputs["original_prepared"]["sha256"], "capture original prepared")
    calibration = original["calibration_input"]
    _same(identity.get("calibration_sha256"), calibration["calibration_sha256"], "capture calibration")
    _same(identity.get("calibration_shape"), calibration["shape"], "capture calibration shape")
    from .joint_campaign_ledger import capture_roster_digest
    expected = capture_roster_digest(header, original["formats_by_qname"])
    _same(identity.get("unit_roster_sha256"), expected, "capture qname roster")
    plan = _json(inputs["original_plan"], "original plan")
    for key in ("n_probes", "seed_base"):
        _same(identity.get(key), plan["execution"][key], "capture " + key)
    return plan


def count_render_origins(origins):
    """Report every origin and comparison, including zero counts."""
    from collections import Counter
    from .joint_head_walk_quanta import RENDER_COMPARISON_BY_ORIGIN as comparisons

    counts = Counter(origins)
    _require(counts.keys() <= comparisons.keys(), "unknown prepared render origin")
    return {"render_origins": {origin: counts[origin] for origin in comparisons},
            "render_comparisons": {kind: counts[origin] for origin, kind in comparisons.items()}}


def _sealed_catalog_identity(document, header):
    """Use only the scope sealed by Stage A."""
    identity = header["run_identity"]
    _require(document.get("original_campaign_scope") is None,
             "a derived campaign scope cannot replace the Stage A scope")
    _seal(None, identity.get("campaign_scope"), "the original run sealed no campaign scope",
          same=identity.get("campaign_scope") is not None)
    return identity


def create_extension(*, inputs, adjoint_capture, output, publish=None, campaign_identity=None):
    """Publish an extension binding the original Stage A run header.

    ``adjoint_capture`` names the completed receipt or any sealed checkpoint
    band of the original run; only its run header enters the document, so
    the extension is the same bytes whichever of them created it.
    ``publish(path, raw)`` writes the file and returns whether it created it;
    the default is ``publish_new_bytes``. The Stage B preparation passes its
    produced-output writer (PQ #1070).

    Extensions that add fresh units use v4. Other extensions use v2.
    """
    _require(campaign_identity is None, "the Stage A header must seal its own campaign scope")
    evidence = verify_catalog_pair(inputs)
    header = _run_header(_json(adjoint_capture, "original adjoint capture"))
    _check_capture(header, inputs, _json(inputs["original_prepared"], "original prepared"))
    document = {"schema": SCHEMA, "inputs": inputs, "adjoint_run_header": header,
        "adjoint_run_header_sha256": canonical_json_sha256(header, where="original Stage A run header"),
        "evidence": evidence}
    _sealed_catalog_identity(document, header)
    if "extended_unit_roster_sha256" in evidence:
        document["schema"] = SCHEMA_V4
    raw = indent2_json_file_bytes(document)
    writer = publish_new_bytes if publish is None else publish
    _require(writer(Path(output), raw), "extension output already exists; refusing overwrite")
    return {"path": str(Path(output).resolve()), "sha256": bytes_sha256hex(raw)}


def extension_run_header(bound):
    """The Stage A run header an extension binds (embedded in v2, derived in v1).

    For callers that check an extension against itself, such as export and
    allocation, where no slice is in hand; :func:`require_extension` still
    verifies it independently.
    """
    document = _json(bound, "catalog extension")
    if document.get("schema") in HEADER_SCHEMAS:
        return document["adjoint_run_header"]
    _same(document.get("schema"), SCHEMA_V1, "extension schema")
    return _run_header(_json(document["adjoint_capture"], "original adjoint capture"))


def require_extension(bound, *, run_header, plan_sha256, prepared_sha256, unit_roster=None):
    """Independently check the pair and return the effective original run identity.

    The extension must bind the exact ``run_header`` from the slice, band
    or receipt. The result keeps the capture roster and sealed scope.
    If the caller supplies ``unit_roster``,
    compare it with the roster of the extended preparation.
    """
    document = _json(bound, "catalog extension")
    schema = document.get("schema")
    _require(schema in (*HEADER_SCHEMAS, SCHEMA_V1), "extension schema differs")
    inputs = document["inputs"]
    _seal(plan_sha256, inputs["extended_plan"]["sha256"], "extended plan binding")
    _seal(prepared_sha256, inputs["extended_prepared"]["sha256"], "extended prepared binding")
    if schema in HEADER_SCHEMAS:
        header = document["adjoint_run_header"]
        _same(document["adjoint_run_header_sha256"],
              canonical_json_sha256(header, where="original Stage A run header"),
              "original Stage A run header digest")
    else:
        capture = _json(document["adjoint_capture"], "original adjoint capture")
        _same(document["adjoint_receipt_sha256"], canonical_json_sha256(capture, where="original capture"),
              "original capture digest")
        header = _run_header(capture)
    _same(canonical_json_sha256(header, where="original Stage A run header"),
          canonical_json_sha256(run_header, where="Stage A run header"),
          "original Stage A run header")
    original = _json(inputs["original_prepared"], "original prepared")
    _check_capture(header, inputs, original)
    identity = _sealed_catalog_identity(document, header)
    extended_roster_digest = None
    if schema == SCHEMA_V4 or not dev_mode_enabled():
        evidence = verify_catalog_pair(inputs)
        extended_roster_digest = evidence.get("extended_unit_roster_sha256")
        _same(schema == SCHEMA_V4, extended_roster_digest is not None, "fresh unit extension schema")
        _same(document["evidence"], evidence, "independently recomputed extension evidence")
    else:
        # Recomputing the evidence opens both production caches only to
        # re-seal what the creator recorded: seal-only work (PQ #1147).
        dev_warning("catalog extension evidence is not recomputed (sealing is off, "
                    "PQ #1147); the recorded evidence is used")
    if unit_roster is not None:
        from .joint_campaign_ledger import roster_digest
        _seal(roster_digest(unit_roster),
              extended_roster_digest or roster_digest(original["formats_by_qname"]), "extended unit roster")
    return identity


def extension_campaign_identity(document):
    """Only original Stage A scopes are supported."""
    _require(document.get("original_campaign_scope") is None, "derived campaign scope is retired")
    return None


def _open_hessian_reference(path):
    from .calibration_capture_cache import open_hessian_reference
    return open_hessian_reference(path)


_overlay_hessian_commitments = _partial(_catalog._overlay_hessian_commitments, _open_hessian_reference)


def admitted_hessian_capture_seals(costs, *, references=None) -> frozenset:
    """Only the primary capture can establish the identity of a measured row."""
    identities = {tuple((row.get("hessian_identity") or {}).get(key) for key in
                        ("supplied", "capture_sha256", "text_sha256", "fit_ids_sha256", "fit_tokens"))
                  for by_format in costs.values() for row in by_format.values()}
    _require(len(identities) <= 1, "mixed Hessian identities")
    return frozenset()


def attach_candidate_overlay(data, bound, *, verify_payloads=False, defer_render_hashes=False,
                             progress=None):
    """Attach an authenticated historical catalog without rewriting its base.

    This is intake, not qualification. The new PWC must separately carry the
    actual per-cell decoder comparison and render digests checked above.
    Historical scalar scores remain scalar scores; Stage B measures every
    added joint cost using the unchanged source adjoints.

    Every byte this intake reads is hashed through the process's IO engine
    (``_fence_hashes``, PQ #1519, #1531): a wire whose stat fence drifted,
    and with ``verify_payloads`` every wire and, unless
    ``defer_render_hashes``, every render. A file is hashed once, for every
    check it answers; the engine decides how many are read at once. The rows
    are walked and checked first, and every file they name is fenced by
    stat on the way, so a refusal the walk can find is found before any byte
    is hashed. Cells are then admitted in catalog order, each only after its
    digests are verified, so a refusal leaves no unverified cell behind and
    names the file that failed. The refusal rules are ``_fence_drift``'s: a
    size change and an undigested drift refuse before anything is hashed.

    ``progress`` is called as ``progress(admitted, unit)`` after each
    admission, with the cumulative count of overlay cells admitted. The
    loader uses it to keep this phase's progress on its cadence (#1518).
    """

    catalog = _json(bound, "candidate overlay")
    view = catalog_view(catalog)
    original = _json(catalog["old_prepared"], "overlay original prepared")
    _same(catalog.get("old_pwc"), original["production_cache"], "overlay original PWC")
    for key in PREPARED_SCIENCE:
        _same(catalog.get(key), original.get(key), "overlay scientific identity " + key)
    base_inputs = {key: value for key, value in data.inputs.items() if key != "candidate_overlay"}
    # The base catalog is authenticated by its own complete loader. Matching
    # the prepared PWC's input identities ties the overlay's reference cells
    # to those exact base artifacts, rather than merely to matching names.
    old_cache = pickle.loads(_read_bound(original["production_cache"], "overlay original PWC"))
    _same(old_cache.metadata.get("inputs"), base_inputs, "overlay base catalog")
    sources = view["sources"]
    for source in sources:
        if source.get("reseal_proof") is not None:
            _read_bound(source["reseal_proof"], "overlay encoder source proof")
    # The cells declare the coverage (PQ #1432): each names an original unit
    # and a format that unit does not already offer, once.
    rows = catalog["cells"]
    pairs = [(row.get("qname"), row.get("format")) for row in rows]
    _same(len(set(pairs)), len(pairs), "unique added candidate roster")
    for name, fmt in pairs:
        _require(name in original["formats_by_qname"], "overlay unit is not in the original roster")
        _require(fmt not in original["formats_by_qname"][name], "overlay re-adds an original candidate of " + name)
    if catalog["schema"] == CATALOG_SCHEMA_V1:
        # A v1 catalog's one format covers every original unit that lacks it.
        (fmt,) = view["formats"]
        _same(set(pairs), {(name, fmt) for name, formats in original["formats_by_qname"].items()
                           if fmt not in formats}, "complete added candidate roster")
    selected_names = set(data.formats_by_qname)
    panel_hessian = data.payload["provenance"]["hessian"]
    recipe = added_format_recipes()
    # Each source's measured costs are read once, when its first selected
    # cell is met, and only for sources that answer a selected unit.
    source_costs, reference_units, added = {}, {}, {}
    pending, jobs, admitted = [], [], 0

    def admit(entry, results):
        # The one place a cell enters ``data``: in catalog order, on this
        # thread, and only after its hash job (if any) has proven it.
        nonlocal admitted
        name, fmt, cell, scalar, job, rehashed = entry
        if job is not None:
            render_digest = next(results)
            if render_digest is not None:
                cell["render_file_sha256"] = render_digest
        if rehashed:
            FENCE_REHASHED["overlay current wire fence"] = FENCE_REHASHED.get("overlay current wire fence", 0) + 1
        data.cells[name, fmt] = cell
        added.setdefault(name, []).append(fmt)
        data.payload["costs"][name][fmt] = copy.deepcopy(scalar)
        if name in data.payload.get(EXPERT_WIRES_KEY, {}):
            data.payload[EXPERT_WIRES_KEY][name][fmt] = copy.deepcopy(cell["record"])

        admitted += 1
        if progress is not None:
            progress(admitted, f"{name}@{fmt}")

    with EncoderAdoptionValidation() as proof_checks:
        for row, index in zip(rows, view["cell_sources"]):
            name, fmt = row["qname"], row["format"]
            if name not in selected_names:
                continue
            _require((name, fmt) not in data.cells, "overlay attempts to replace an original cell")
            source = sources[index]
            if index not in source_costs:
                source_costs[index] = pickle.loads(_read_bound(source["cost"], "overlay measured scalar costs"))
            costs = source_costs[index]
            overlay_hessian = (costs.get("provenance") or {}).get("hessian")
            adoption = row["catalog_source_adoption"]
            _same(adoption.get("schema"), ADOPTION_SCHEMA, "overlay adoption schema")
            _same(adoption.get("encoder_source_proof"), source.get("reseal_proof"), "overlay encoder source proof")
            proof_checks.verify(adoption, fmt=fmt)
            reference_pair = tuple(adoption["reference_pair"])
            _require(reference_pair in data.cells and reference_pair[0] == name,
                     "overlay reference candidate is absent from the base catalog")
            reference = data.cells[reference_pair]["record"]["identity"]
            candidate = row["record"]["identity"]
            _same(candidate, adoption["candidate_encoding_identity"], "overlay recorded candidate identity")
            _same(canonical_json_sha256(adoption["reference_encoding_identity"], where="overlay original encoding"),
                  old_cache.metadata["verified_cells"][reference_pair]["encoding_identity_sha256"],
                  "overlay authenticated original encoding")
            _same(row["source_weight"], old_cache.metadata["verified_cells"][reference_pair]["source_weight"],
                  "overlay authenticated original source")
            for key in ("unit", "source", "projection", "calibration", "encoder_fixture_id"):
                _require(key in candidate and key in reference, "overlay source/H identity lacks " + key)
                _same(candidate.get(key), reference.get(key), "overlay source/H " + key)
                _same(candidate.get(key), adoption["reference_encoding_identity"].get(key),
                      "overlay adopted source/H " + key)
            _same(candidate.get("unit"), name, "overlay candidate unit")
            _same(candidate.get("recipe"), recipe(fmt), "overlay candidate recipe")
            _same(canonical_json_sha256(candidate, where="overlay candidate encoding"),
                  row["encoding_identity_sha256"], "overlay candidate encoding digest")
            anchor = row["anchor"]
            scalar = costs["costs"][name][fmt]
            _require(scalar.get("output_mse_measured") is True
                     and scalar.get("cost_source") == "campaign_measured"
                     and scalar.get("cost_provenance") == "measured"
                     and scalar.get("currency") == "output_mse_under_route_activation_contract",
                     "overlay candidate is not a measured historical row")
            for target, source in (("output_mse", "dloss"), ("rate_family", "family"),
                                   ("body_rate_q256", "body_rate_q256"),
                                   ("activation_contract", "activation_contract"),
                                   ("activation_quantized", "activation_quantized"),
                                   ("input_global_scale", "input_global_scale"), ("wire_bytes", "wire_bytes")):
                _same(scalar.get(target), anchor.get(source), "overlay measured " + target)
            row_hessian = scalar.get("hessian_identity", {})
            for key in ("supplied", "text_sha256", "fit_ids_sha256", "fit_tokens"):
                _same(row_hessian.get(key), panel_hessian.get(key), "overlay measured H " + key)
            if row_hessian.get("capture_sha256") != panel_hessian.get("capture_sha256"):
                if index not in reference_units:
                    reference_units[index] = _overlay_hessian_commitments(overlay_hessian, panel_hessian)
                overlay_units, panel_units = reference_units[index]
                _same(row_hessian.get("capture_sha256"), overlay_hessian.get("capture_sha256"),
                      "overlay measured H capture seal")
                _same(row_hessian.get("reference_binding"), overlay_hessian.get("reference_binding"),
                      "overlay measured H reference binding")
                _require(name in overlay_units, "overlay measured H commits no Hessian for " + name)
                _require(name in panel_units, "overlay unit has no Hessian in the panel capture: " + name)
                _same(overlay_units[name], panel_units[name], "overlay measured unit Hessian " + name)
            _same(row["activation"].get("input_global_scale"), anchor.get("input_global_scale"),
                  "overlay activation scale")
            observed = {}
            for field in ("wire", "render"):
                path = Path(row[field])
                _require(path.is_absolute() and not path.is_symlink(), "overlay path must be an existing regular artifact")
                stat = path.stat()
                _require(stat_module.S_ISREG(stat.st_mode), "overlay artifact is not a regular file")
                drift = _fence_drift(stat, row[field + "_stat"],
                                     row["record"]["blob_sha256"] if field == "wire" else None,
                                     "overlay current " + field + " fence")
                observed[field] = (path, drift, row[field + "_stat"] if drift is None else drift)
            cell = {key: copy.deepcopy(row[key]) for key in
                    ("anchor", "record", "wire", "render", "render_origin", "render_comparison",
                     "catalog_source_adoption", "adopted_source_hessian")}
            rehash = observed["wire"][1] is not None
            hash_render = verify_payloads and not defer_render_hashes
            job = None
            if rehash or verify_payloads:
                job = (observed["wire"][2]["bytes"]
                       + (observed["render"][2]["bytes"] if hash_render else 0),
                       _verify_overlay_payload, (observed, cell["record"]["blob_sha256"]),
                       {"rehash": rehash, "hash_render": hash_render})
                jobs.append(job)
            pending.append((name, fmt, cell, scalar, job, rehash))
        with _fence_hashes(jobs) as results:
            for entry in pending:
                admit(entry, results)
    # One insertion per unit, so several added formats land in the one
    # deterministic order the assembler and the pair check use.
    for name, formats in added.items():
        data.formats_by_qname[name] = extended_roster(data.formats_by_qname[name], formats)
    data.payload["provenance"]["candidate_overlay"] = dict(bound)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="JSON with four path/sha256 input bindings")
    parser.add_argument("--check-catalog-only", action="store_true",
                        help="validate proposed metadata, without creating capture-reuse authority")
    parser.add_argument("--adjoint-capture")
    parser.add_argument("--adjoint-capture-sha256")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    inputs = json.loads(Path(args.inputs).read_bytes())
    if args.check_catalog_only:
        if args.adjoint_capture or args.adjoint_capture_sha256 or args.out:
            parser.error("catalog-only validation takes no capture or publication path")
        print(DIRECT_ASCII_SPACED_LAX.text(
            {"status": "proposed_catalog_validated", "capture_reuse_authority": False,
             "evidence": verify_catalog_pair(inputs)}))
        return 0
    if not args.adjoint_capture or not args.adjoint_capture_sha256 or not args.out:
        parser.error("capture path, SHA256 and fresh output path are required to create an extension")
    result = create_extension(inputs=inputs,
        adjoint_capture={"path": args.adjoint_capture, "sha256": args.adjoint_capture_sha256},
        output=args.out)
    print(DIRECT_ASCII_SPACED_LAX.text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
