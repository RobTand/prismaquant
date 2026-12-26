"""Read-only preflight for an explicitly supplied pipeline cost table.

This is an intake gate, not a new cost producer or an acceptance override.
The existing schema, currency, research-provenance and Hessian owners
decide their own contracts. Model references match exactly. Native FP8 cells
also require their measured source binding or a validated independent joint
or sparse-anchor source contract. Allocator and export gates still own
per-unit coverage, renderer identity and serving eligibility.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import json
import os
from pathlib import Path
import pickle
import re
import tempfile
from typing import Any

from .digests import DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_SPACED_LAX, is_sha256hex


REPORT_SCHEMA = "prismaquant.prepriced_cost_input.v1"


def _input_path(path: str | os.PathLike) -> Path:
    supplied = Path(path)
    try:
        resolved = supplied.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError("not a regular file")
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"prepriced cost input {supplied}: {exc}") from exc
    return resolved


def _sha256(path: Path) -> str:
    from .shipcard import file_sha256

    digest = file_sha256(path)
    if digest is None:
        raise ValueError(f"prepriced cost input {path}: cannot read sha256")
    return digest


def _require_sha256(value: Any, *, where: str) -> str:
    if not is_sha256hex(value):
        raise ValueError(f"{where}: sha256 must be a full lowercase SHA-256 digest")
    return value


def _model_binding(payload: Mapping, model: str) -> dict[str, Any]:
    """Follow the metadata edges written by existing cost producers only.

    Monolithic/incremental cost writes ``meta.model``; AURA and
    empirical expert cost write ``provenance.model``. Incremental
    merge retains each shard's metadata in ``meta.shards`` (including its
    ``incremental_shard`` stamp). Production render wraps its baseline metadata
    in ``meta.baseline_meta``. No model-name or source-path heuristic is used.
    """
    if not isinstance(model, str) or not model:
        raise ValueError("requested model must be an explicit nonempty model reference")
    fields: dict[str, str] = {}
    active: set[int] = set()

    def visit(meta: Any, where: str) -> None:
        if not isinstance(meta, Mapping):
            raise ValueError(f"{where}: model metadata must be a mapping")
        if id(meta) in active:
            raise ValueError(f"{where}: model metadata contains a cycle")
        active.add(id(meta))
        try:
            if "model" in meta:
                reference = meta["model"]
                if not isinstance(reference, str) or not reference:
                    raise ValueError(f"{where}.model must be a nonempty model reference")
                if reference != model:
                    raise ValueError(
                        f"{where}.model={reference!r} does not match requested "
                        f"model={model!r}; model references must match exactly")
                fields[f"{where}.model"] = reference
            for key in ("baseline_meta", "incremental_shard"):
                if meta.get(key) is not None:
                    visit(meta[key], f"{where}.{key}")
            if "shards" in meta:
                shards = meta["shards"]
                if not isinstance(shards, Sequence) or isinstance(shards, (str, bytes)):
                    raise ValueError(f"{where}.shards: model metadata must be a sequence")
                for index, shard in enumerate(shards):
                    visit(shard, f"{where}.shards[{index}]")
        finally:
            active.remove(id(meta))

    for key in ("meta", "provenance"):
        if key in payload:
            visit(payload[key], key)
    if not fields:
        raise ValueError(
            "model reference is unstamped: require the producer's meta.model "
            "or provenance.model (including retained baseline/shard metadata); "
            "no checkpoint identity is inferred from the cost file path")
    return {
        "kind": "exact_model_reference",
        "model": model,
        "fields": fields,
        "checkpoint_content_attested": False,
    }



def checkpoint_only_cost_qnames(model_root: str | Path, qnames: Iterable[str]) -> frozenset[str]:
    """Find MTP and visual cells through the producer's profile schedule."""
    from .incremental_probe import build_shard_schedule

    schedule = build_shard_schedule(
        model_path=str(model_root), num_body_layers=0, body_layers_per_shard=1,
        body_layer_range=(0, 0), include_mtp=True, include_visual=True,
        include_lm_head=False, unified_body_sweep=False,
    )
    patterns = [re.compile(entry.linear_include) for entry in schedule
                if entry.kind in ("mtp", "visual")]
    return frozenset(qname for qname in qnames
                     if any(pattern.search(qname) for pattern in patterns))


def cost_source_binding_for_region(binding: Mapping, *, checkpoint_only: bool) -> Mapping:
    """Keep text decode evidence; project sidecars to checkpoint and dtype only.

    Callers supply producer evidence or the current observation after boundary
    validation. This projection never replaces a producer's checkpoint bytes.
    """
    from .streamed_model_identity import SOURCE_MODEL_BINDING_SCHEMA

    if not checkpoint_only:
        return binding
    return {
        "schema": SOURCE_MODEL_BINDING_SCHEMA,
        "checkpoint": binding["checkpoint"],
        "effective_dtype": binding["effective_dtype"],
    }

def _native_cost_cells(payload: Mapping, *, where: str, independent: bool):
    from .joint_aura_rows import validate_joint_aura_entry

    anchor = None
    provenance = payload.get("provenance") or {}
    costs = payload.get("costs")
    if not isinstance(costs, Mapping):
        raise ValueError(f"{where}: native cost input has no cost map")
    for qname, rows in costs.items():
        if not isinstance(rows, Mapping):
            raise ValueError(f"{where}: native cost rows for {qname} are malformed")
        for fmt, entry in rows.items():
            cell = f"{where} {qname}/{fmt}"
            if not isinstance(entry, Mapping):
                raise ValueError(f"{cell}: native cost cell is malformed")
            if "error" in entry:
                continue
            if independent and validate_joint_aura_entry(entry):
                operator = entry["joint_operator_identity"]
                if operator["qname"] != qname or operator["format"] != fmt:
                    raise ValueError(f"{cell}: joint source identity names another cell")
                yield cell, entry.get("source_binding"), False
                continue
            if independent and entry.get("production_anchor_measured") is True:
                from .streaming_production_cache import validate_completed_production_anchor_identity

                if anchor is None:
                    anchor = validate_completed_production_anchor_identity(
                        provenance.get("production_anchor_renderer"), where=cell)
                if (fmt not in anchor["formats_by_qname"].get(qname, ())
                        or entry.get("dw_source") != "production_render"
                        or entry.get("cost_source") != "aura"):
                    raise ValueError(f"{cell}: production-anchor source identity does not cover the cell")
                yield cell, entry.get("source_binding"), False
                continue
            yield cell, entry.get("source_binding"), True


def _native_cost_bindings(cells, *, checkpoint_only_cells=frozenset()):
    from .streamed_model_identity import (
        NATIVE_SOURCE_MODEL_BINDING_SCHEMA, SOURCE_MODEL_BINDING_SCHEMA,
        validate_source_model_binding,
    )

    validated = {}
    for cell, raw in cells:
        key = id(raw)
        if key not in validated:
            try:
                binding = validate_source_model_binding(raw, where=cell)
            except ValueError as exc:
                raise ValueError(
                    f"{cell}: native source binding is unqualified: {exc}; "
                    "recompute/reprice this cell with the current source decoder; "
                    "do not restamp retained costs") from exc
            validated[key] = (raw, binding)
        binding = validated[key][1]
        if cell in checkpoint_only_cells:
            if binding["schema"] != SOURCE_MODEL_BINDING_SCHEMA:
                raise ValueError(f"{cell}: sidecar binding must exclude the text decoder claim; rebuild/reprice")
        elif binding["schema"] != NATIVE_SOURCE_MODEL_BINDING_SCHEMA:
            raise ValueError(f"{cell}: native source binding is unqualified: legacy decoder identity cannot qualify native costs; rebuild/reprice")
        yield cell, binding


def require_native_cost_source_binding(
    payload: Mapping, expected_binding: object, *, where: str,
) -> dict[str, object]:
    """Require exact per-cell evidence against an offline producer binding."""
    from .streamed_model_identity import (
        NATIVE_SOURCE_MODEL_BINDING_SCHEMA, validate_source_model_binding,
    )

    try:
        expected = validate_source_model_binding(expected_binding, where=where)
        if expected["schema"] != NATIVE_SOURCE_MODEL_BINDING_SCHEMA:
            raise ValueError("native source requires a complete v2 decoder binding")
    except ValueError as exc:
        raise ValueError(f"{where}: unqualified native harvest source binding: {exc}; run a fresh harvest and reprice") from exc
    cells = _native_cost_cells(payload, where=where, independent=False)
    for cell, binding in _native_cost_bindings((cell, raw) for cell, raw, _ in cells):
        if binding != expected:
            raise ValueError(f"{cell}: native source binding differs from the harvest; rebuild/reprice for this source")
    return expected


def validate_native_cost_source_for_model(payload: Mapping, *, model: str, where: str) -> None:
    """Observe current native source once; retain each priced cell's dtype.

    Profile-declared MTP and visual cells bind checkpoint bytes and dtype only.
    These cells do not claim native text decode. Offline stock admission remains
    limited to exact v2 evidence.
    Validated joint and sparse-anchor products retain their own source regime.
    That admission is not an exact current-metadata v2 equality claim.
    """
    from .streamed_model_identity import (
        build_source_model_binding, resolve_source_checkpoint_path,
        source_model_decode_contract,
    )

    cells = list(_native_cost_cells(payload, where=where, independent=True))
    if not cells:
        return
    root = resolve_source_checkpoint_path(model, local_files_only=True)
    if source_model_decode_contract(root) is None:
        from .streamed_model_identity import NATIVE_SOURCE_MODEL_BINDING_SCHEMA

        for cell, raw, _ in cells:
            if isinstance(raw, Mapping) and raw.get("schema") == NATIVE_SOURCE_MODEL_BINDING_SCHEMA:
                raise ValueError(f"{cell}: native source binding cannot qualify costs when the current source is not native; rebuild/reprice")
        return
    sidecar_qnames = checkpoint_only_cost_qnames(root, payload["costs"])
    checkpoint_only_cells = {
        f"{where} {qname}/{fmt}"
        for qname, rows in payload["costs"].items()
        if qname in sidecar_qnames
        for fmt in rows
    }
    bindings = list(_native_cost_bindings(
        ((cell, raw) for cell, raw, required in cells if required),
        checkpoint_only_cells=checkpoint_only_cells))
    if not bindings:
        return
    expected = build_source_model_binding(
        root, dtype=bindings[0][1]["effective_dtype"], local_files_only=True)
    for cell, binding in bindings:
        wanted = cost_source_binding_for_region(
            {**expected, "effective_dtype": binding["effective_dtype"]},
            checkpoint_only=cell in checkpoint_only_cells,
        )
        if binding != wanted:
            raise ValueError(f"{cell}: native source binding differs from the current checkpoint/decoder; rebuild/reprice")


def validate_prepriced_cost(
    path: str | os.PathLike, *, cost_mode: str, model: str,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an external pickle without changing its bytes or run defaults.

    This accepts the project's trusted cost-pickle input, not untrusted pickle
    data. The exact requested mode must match its existing producer stamp,
    including legacy spelling: currency equivalence does not rewrite identity.
    """
    from .cost_currency import COST_MODE_OBJECTIVE_CURRENCY, require_run_currency
    from .research_cost_acceptance import accepted_cost_provenance
    from .schemas import validate_cost_payload
    from .lane_spec import single_lane_hook
    from .serving_scope_metadata import cost_input_tp_degree

    input_path = Path(path).absolute()
    source = _input_path(input_path)
    before = _sha256(source)
    if expected_sha256 is not None:
        expected = _require_sha256(expected_sha256, where=f"prepriced cost input {source}")
        if before != expected:
            raise ValueError(
                f"prepriced cost input {source}: sha256 mismatch: expected "
                f"{expected}, read {before}")
    try:
        with source.open("rb") as handle:
            payload = pickle.load(handle)
        validate_cost_payload(payload, str(source))
        provenance = payload.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("provenance.cost_mode is unstamped; an explicit override requires its producer's mode")
        tp_degree = cost_input_tp_degree(payload)
        stamped = provenance.get("cost_mode")
        if not isinstance(stamped, str) or stamped not in COST_MODE_OBJECTIVE_CURRENCY:
            raise ValueError(
                f"provenance.cost_mode={stamped!r} is missing or unknown; "
                f"expected a producer stamp from {sorted(COST_MODE_OBJECTIVE_CURRENCY)}")
        if not isinstance(cost_mode, str) or cost_mode not in COST_MODE_OBJECTIVE_CURRENCY:
            raise ValueError(f"requested COST_MODE={cost_mode!r} names no owned objective")
        if stamped != cost_mode:
            raise ValueError(
                f"provenance.cost_mode={stamped!r} does not match requested "
                f"COST_MODE={cost_mode!r}; reprice for the requested mode or "
                "explicitly select the matching mode, not a rewritten stamp")
        currency = require_run_currency(payload)
        if accepted_cost_provenance(payload) is not None:
            raise ValueError(
                "research-stamped cost input requires the allocator's explicit "
                "research acknowledgement; the pipeline override cannot accept it")
        # A content-equal second reference seal is one identity (#1270); the
        # report keeps the per-seal row counts, not the whole row map.
        from .joint_catalog_extension import hessian_references
        # The lane whose rungs consume a per-unit Hessian owns the identity
        # rule; with no such lane a table has no Hessian claim to check.
        hessian_identity = single_lane_hook("hessian_identity")
        hessian = ({} if hessian_identity is None else hessian_identity(
            payload["costs"], references=lambda: hessian_references(payload)))
        hessian.pop("row_capture_sha256", None)
        binding = _model_binding(payload, model)
        validate_native_cost_source_for_model(payload, model=model, where=str(source))
        usable = 0
        for name, rows in payload["costs"].items():
            for fmt, row in rows.items():
                if "error" in row:
                    continue
                if "currency" in row and row["currency"] != currency["expected_currency"]:
                    raise ValueError(f"{name}/{fmt}: currency {row['currency']!r} conflicts with {cost_mode}")
                usable += 1
        if not usable:
            raise ValueError("costs contains no usable cost rows; an external override cannot supply measurements")
        formats = sorted({fmt for rows in payload["costs"].values() for fmt in rows})
        declared = sorted(set(payload.get("formats") or []))
    except Exception as exc:
        raise ValueError(f"prepriced cost input {source}: {exc}") from exc
    after = _sha256(source)
    if _input_path(input_path) != source:
        raise ValueError(f"prepriced cost input {input_path}: resolved path changed during validation")
    if after != before:
        raise ValueError(
            f"prepriced cost input {source}: sha256 changed during validation: "
            f"before {before}, after {after}")
    return {
        "schema": REPORT_SCHEMA,
        "input_path": str(input_path),
        "path": str(source),
        "sha256": before,
        "cost_mode": stamped,
        "tp_degree": tp_degree,
        "formats": formats,
        "declared_formats": declared,
        "units": len(payload["costs"]),
        "usable_rows": usable,
        "currency": currency,
        "hessian_identity": hessian,
        "model_binding": binding,
    }


def verify_prepriced_cost_report(report_path: str | os.PathLike) -> dict[str, Any]:
    """Recheck the original file immediately before allocator consumption.

    The receipt records preflight, and this step verifies byte stability. It
    does not promote the table to a serving or checkpoint-content attestation.
    """
    path = Path(report_path)
    try:
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA:
            raise ValueError("missing or unsupported report schema")
        reference = report.get("path")
        if not isinstance(reference, str) or not Path(reference).is_absolute():
            raise ValueError("report path must name the original absolute input path")
        original = report.get("input_path")
        if not isinstance(original, str) or not Path(original).is_absolute():
            raise ValueError("report input_path must retain the original absolute argument path")
        expected = _require_sha256(report.get("sha256"), where="report")
        source = _input_path(original)
        if str(source) != reference:
            raise ValueError(
                f"input path {original} resolves to {source}, not the preflight "
                f"path {reference}; the original argument changed after preflight")
        observed = _sha256(source)
        if _input_path(original) != source:
            raise ValueError(f"input path {original} changed during sha256 verification")
        if observed != expected:
            raise ValueError(
                f"input {source}: sha256 mismatch: expected {expected}, read {observed}; "
                "input changed after preflight")
    except Exception as exc:
        raise ValueError(f"prepriced cost report {path}: {exc}") from exc
    return report


def _write_report(path: Path, report: Mapping) -> None:
    source = Path(report["path"])
    # Reject both path aliases and hardlinks before touching the receipt.
    if path.resolve() == source or (path.exists() and path.samefile(source)):
        raise ValueError(f"report {path} aliases the supplied cost input {source}; refusing to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(DIRECT_ASCII_INDENT2_LAX.text(report) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", help="existing trusted prepriced cost pickle; never rewritten")
    parser.add_argument("--cost-mode", help="explicit run COST_MODE, matched to the producer stamp")
    parser.add_argument("--model", help="exact source model reference recorded by the cost producer")
    parser.add_argument("--report", help="write a separate local JSON receipt")
    parser.add_argument("--expected-sha256", help="optionally require a previously measured input digest")
    parser.add_argument("--verify-report", help="verify the receipt's input sha256 immediately before allocation")
    args = parser.parse_args(argv)
    if args.verify_report:
        if any(value is not None for value in (args.path, args.cost_mode, args.model, args.report, args.expected_sha256)):
            parser.error("--verify-report cannot be combined with validation or report-writing arguments")
    elif any(value is None for value in (args.path, args.cost_mode, args.model)):
        parser.error("validation requires --path, --cost-mode and --model")
    try:
        if args.verify_report:
            report = verify_prepriced_cost_report(args.verify_report)
        else:
            report = validate_prepriced_cost(
                args.path, cost_mode=args.cost_mode, model=args.model,
                expected_sha256=args.expected_sha256)
            if args.report:
                _write_report(Path(args.report), report)
        print(DIRECT_ASCII_SPACED_LAX.text(report))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"[prepriced-cost] ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
