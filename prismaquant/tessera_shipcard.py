"""The Tessera lane's ship-record evidence: ``route.census`` and ``route.trace``.

Decoupling step 6, part 3 (PQ #1553). The lane declares both slots in
``lane_specs/tessera.json`` ``gates[]``. This module holds the code that fills
them and the code that replays them, and ``tessera_lane`` registers both with
core:

- ``shipcard_slot_verifiers`` gives ``shipcard.verify`` the two replays.
- ``shipcard_cli_commands`` adds ``fill-route-census`` and
  ``fill-route-trace`` to ``python -m prismaquant.shipcard_cli``.

Each replay takes
``(slot, record, *, card, model_dir)`` and owns its slot's whole verdict, so
``verify`` routes these slots past its generic ``passed`` check.

Callers supply the registered record constructor. The CLI also supplies
the card operations. The census, trace and contract modules load on demand.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from prismaquant.checkpoint_identity import (
    CHECKPOINT_IDENTITY_FIELDS, ENGINE_LOAD_BINDING, checkpoint_identity_from_snapshot, parse_checkpoint_identity,
)
from prismaquant.digests import (
    bytes_sha256hex,
    canonical_json_bytes,
    canonical_json_sha256_normalized,
    is_sha256hex,
)
from .shipcard_evidence import replay_with_checkpoint_snapshot, route_census_evidence_name

#: The priced-vs-served route census verdict (PrismaQuant #136).  Tessera's
#: plugin stamps which decoder ran on every route record, and a serve whose
#: extension did not build keeps serving on a named substitute -- so a KL
#: priced as TESSERA_NVFP4 but measured on torch_materialize_stock is a
#: different number wearing the right name.  The slot carries the priced
#: routes, the served records and the known substitute set, and `verify`
#: replays the comparison from those carried values rather than trusting the
#: carried boolean.
ROUTE_CENSUS_SLOT = "route.census"


_EMBEDDED_SCOPE_REFUSAL = "embedded Tessera serving scope requires a new scoped shipcard"
#: Principle 14's serve-side leg (RobTand/prismaquant#575): the activation
#: contracts a live serve dispatched, read from every rank's
#: ``TESSERA_ROUTE_TRACE`` file, against the contracts the artifact's own
#: ``config.json`` prices on its platform.  A separate slot from
#: `route.census`: the census is a dedicated offline run judged per cell; the
#: trace is what the served process itself counted.  The record carries the
#: traces and the config text, and `verify` replays the comparison against the
#: current packaged contract (`tessera_route_trace_gate`).
ROUTE_TRACE_SLOT = "route.trace"


# ---------------------------------------------------------------------------
# The priced-vs-served route census receipt (#136)
# ---------------------------------------------------------------------------
def make_route_census_record(
    *,
    make_record,
    tool: str,
    model_sha: str | None = None,
    priced_routes: Sequence[str] = (),
    route_records: Any,
    substitute_decoders: Sequence[str] = (),
    serve_fingerprint: str | None = None,
    git_commit: str | None = None,
    layer_config_json: str | None = None,
    build: Mapping[str, Any] | None = None,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Close `route.census` from the priced routes and the served records.

    The comparison runs HERE, at fill time, and its verdict is what the
    record carries -- but `verify` replays it from the carried values
    (`verify_route_census_record`), so filling a `passed=true` over
    substitute-decoder records still refuses at publication.
    """
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError, check_route_receipt, check_scoped_route_receipt,
        current_table_refuses_flat_census,
    )

    if "tessera_serving_scope" in (build or {}):
        raise TesseraRouteReceiptError(_EMBEDDED_SCOPE_REFUSAL)
    if isinstance(route_records, Mapping):
        from .cost_stage_checkpoint import publish_new_bytes

        if model_dir is None or checkpoint_snapshot is None:
            raise TesseraRouteReceiptError("scoped census requires an open checkpoint snapshot and model_dir")
        root = Path(model_dir).resolve()
        verdict = check_scoped_route_receipt(
            route_records, layer_config_json, build=build, checkpoint_snapshot=checkpoint_snapshot,
        )
        drift = checkpoint_snapshot["check_unchanged"]()
        if drift:
            raise TesseraRouteReceiptError(drift[0])
        identity = verdict["checkpoint_identity"]
        if model_sha is not None and model_sha != identity["model_sha"]:
            raise TesseraRouteReceiptError("census checkpoint model_sha differs from the card")
        if priced_routes and sorted(set(priced_routes)) != verdict["served_routes"]:
            raise TesseraRouteReceiptError("caller priced routes differ from independently bound price projections")
        try:
            raw = canonical_json_bytes(
                {"census": route_records, "layer_config_json": layer_config_json}, where="route census evidence")
            digest = bytes_sha256hex(raw)
            path = root / route_census_evidence_name(digest)
            if not publish_new_bytes(path, raw, nofollow=True) and (
                path.is_symlink() or not path.is_file() or path.read_bytes() != raw
            ):
                raise ValueError(f"{path}: existing route census evidence differs")
        except (ValueError, OSError) as exc:
            raise TesseraRouteReceiptError(f"cannot store route census evidence: {exc}") from exc
        return make_record(slot=ROUTE_CENSUS_SLOT, tool=tool, passed=True, model_sha=identity["model_sha"],
            metrics={"n_records": verdict["n_records"], "n_served_routes": len(verdict["served_routes"])},
            detail=verdict["detail"], serve_fingerprint=serve_fingerprint, git_commit=git_commit,
            extra={**identity, "census_evidence_sha256": digest,
                   "scoped_verdict_sha256": canonical_json_sha256_normalized(verdict, where="scoped verdict"),
                   "served_routes": verdict["served_routes"],
                   "served_decoders": verdict["served_decoders"]})
    if layer_config_json is not None or "tessera_serving_scope_sha256" in (build or {}):
        raise TesseraRouteReceiptError("scoped artifact cannot fill route.census from an unbound legacy flat list")
    # The rule `verify` replays, applied here first (#214): a producer that
    # says passed=True where the verifier on the same box then refuses is two
    # homes for one decision.
    try:
        refusal = current_table_refuses_flat_census()
    except (ValueError, OSError) as exc:
        raise TesseraRouteReceiptError(f"cannot inspect current census contract: {exc}") from exc
    if refusal is not None:
        raise TesseraRouteReceiptError(refusal)

    verdict = check_route_receipt(
        priced_routes=list(priced_routes),
        route_records=[dict(row) for row in route_records],
        substitute_decoders=list(substitute_decoders),
    )
    return make_record(
        slot=ROUTE_CENSUS_SLOT,
        tool=tool,
        passed=bool(verdict["passed"]),
        model_sha=model_sha,
        metrics={
            "n_records": verdict["n_records"],
            "n_served_routes": len(verdict["served_routes"]),
            "n_substitute_hits": len(verdict["substitute_hits"]),
        },
        detail=verdict["detail"],
        serve_fingerprint=serve_fingerprint,
        git_commit=git_commit,
        extra={
            "priced_routes": verdict["priced_routes"],
            "route_records": [
                {"route": row["route"], "decoder": row["decoder"],
                 "count": row["count"]}
                for row in parse_route_records_for_card(route_records)
            ],
            "served_routes": verdict["served_routes"],
            "served_decoders": verdict["served_decoders"],
            "substitute_decoders": sorted(set(substitute_decoders)),
        },
    )


def parse_route_records_for_card(
    route_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The carried rows in canonical form (parse once, replay forever)."""
    from prismaquant.tessera_route_receipt import parse_route_records

    return parse_route_records(list(route_records),
                               where="route.census route_records")


@replay_with_checkpoint_snapshot
def verify_route_census_record(
    slot: str,
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any] | None = None,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay the priced-vs-served comparison from the carried values."""
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError,
        check_route_receipt,
        check_scoped_route_receipt,
        parse_census_json,
    )

    problems: list[str] = []
    build = (card or {}).get("build") or {}
    if "tessera_serving_scope" in build:
        return [f"{slot}: {_EMBEDDED_SCOPE_REFUSAL}"]
    if "census_evidence_sha256" in record or "tessera_serving_scope_sha256" in build:
        digest = record.get("census_evidence_sha256")
        if not is_sha256hex(digest) or checkpoint_snapshot is None:
            return [f"{slot}: scoped census requires an open checkpoint snapshot and a valid evidence digest"]
        try:
            raw = checkpoint_snapshot["read_artifact_file"](route_census_evidence_name(digest))
            if bytes_sha256hex(raw) != digest:
                raise TesseraRouteReceiptError("route census evidence digest differs")
            evidence = parse_census_json(raw.decode("utf-8"), where="route census evidence")
            if not isinstance(evidence, dict) or set(evidence) != {"census", "layer_config_json"}:
                raise TesseraRouteReceiptError("invalid route census evidence fields")
            replay = check_scoped_route_receipt(
                evidence["census"], evidence["layer_config_json"], build=build,
                checkpoint_snapshot=checkpoint_snapshot,
            )
        except (ValueError, OSError) as exc:
            return [f"{slot}: scoped census REFUSED: {exc}"]
        problems.extend(f"{slot}: record {key} differs from the census checkpoint identity"
                        for key in CHECKPOINT_IDENTITY_FIELDS
                        if record.get(key) != replay["checkpoint_identity"].get(key))
        if record.get("passed") is not True or record.get("scoped_verdict_sha256") != (
            canonical_json_sha256_normalized(replay, where="scoped verdict")
        ):
            problems.append(f"{slot}: carried scoped verdict differs from current-contract replay")
        for key in ("served_routes", "served_decoders"):
            if record.get(key) != replay[key]:
                problems.append(f"{slot}: carried {key} differs from scoped replay")
        return problems
    # The same rule fill applies (`make_route_census_record`, #214), from its
    # one home; live since the pin moved to a table of the scoped schema (v8,
    # first packaged at b8b1cb38), dead before it when the pinned table was
    # v4.  With no
    # runtime installed there is no current table to refuse on and the flat
    # rows keep their historical v4 comparison.
    from prismaquant.tessera_route_receipt import current_table_refuses_flat_census
    try:
        refusal = current_table_refuses_flat_census()
    except (ValueError, OSError) as exc:
        return [f"{slot}: cannot inspect current census contract: {exc}"]
    if refusal is not None:
        return [f"{slot}: {refusal}"]
    priced = record.get("priced_routes")
    rows = record.get("route_records")
    substitutes = record.get("substitute_decoders")
    if not isinstance(priced, list) or not priced:
        problems.append(
            f"{slot}: record carries no priced_routes; the receipt must say "
            "which routes the artifact priced")
    if not isinstance(rows, list) or not rows:
        problems.append(
            f"{slot}: record carries no route_records; an absent census is "
            "not a clean bill")
    if not isinstance(substitutes, list) or not substitutes:
        problems.append(
            f"{slot}: record carries no substitute_decoders; a gate that "
            "knows no substitute detects nothing")
    if problems:
        return problems
    try:
        verdict = check_route_receipt(
            priced_routes=priced,
            route_records=rows,
            substitute_decoders=substitutes,
        )
    except TesseraRouteReceiptError as exc:
        return [f"{slot}: carried census is malformed: {exc}"]
    if not verdict["passed"]:
        problems.append(f"{slot}: FAILED — {verdict['detail']}")
    if record.get("passed") is not True and verdict["passed"]:
        problems.append(
            f"{slot}: record carries passed={record.get('passed')!r} but "
            "its own records replay to agreement; re-fill the slot")
    if record.get("passed") is True and not verdict["passed"]:
        problems.append(
            f"{slot}: record claims passed=true but its own records replay "
            f"to refusal: {verdict['detail']}")
    for key, carried_key in (("served_routes", "served_routes"),
                             ("served_decoders", "served_decoders")):
        if record.get(carried_key) != verdict[key]:
            problems.append(
                f"{slot}: carried {carried_key} "
                f"{record.get(carried_key)!r} disagrees with the replay "
                f"{verdict[key]!r}")
    return problems


# ---------------------------------------------------------------------------
# The served route trace (#575)
# ---------------------------------------------------------------------------
def make_route_trace_record(
    *,
    make_record,
    tool: str,
    checkpoint_identity: Mapping[str, str],
    serve_pids: Sequence[int],
    traces: Sequence[tuple[str, Any]],
    expected_ranks: int,
    config_json: str,
    build: Mapping[str, Any] | None = None,
    platform: str | None = None,
    serve_fingerprint: str | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Close `route.trace` from every rank's served trace (#575).

    Raises ``RouteTraceNotVerified`` when no usable observation exists and
    ``TesseraRouteTraceError`` when the observation disagrees with the price:
    neither produces a record, so the slot stays unfilled and publication
    refuses.  Only an agreeing verdict is written, and `verify` replays it.

    ``checkpoint_identity`` is the engine-load binding the serve manifest
    recorded from the live serve, never a hash of the artifact taken at fill
    time, and every trace must come from one of that serve's processes
    (``serve_pids``), so a trace from another serve cannot be carried under
    this identity (#5826).
    """
    from copy import deepcopy

    from prismaquant import tessera_route_trace_gate as gate

    executes, formats = gate.load_trace_contract()
    resolved = gate.resolve_platform(build, platform)
    try:
        config = json.loads(config_json)
    except ValueError as exc:
        raise gate.TesseraRouteTraceError(f"config.json is not JSON: {exc}") from exc
    verdict = gate.compare_route_traces(
        list(traces), expected_ranks=expected_ranks, config=config,
        platform=resolved, executes_by_platform=executes, formats=formats)
    if verdict["status"] == gate.NOT_VERIFIED:
        raise gate.RouteTraceNotVerified(verdict["detail"])
    if verdict["status"] != gate.AGREE:
        raise gate.TesseraRouteTraceError(verdict["detail"])
    identity = parse_checkpoint_identity(checkpoint_identity)
    pids = set(serve_pids)
    if not pids or not all(type(pid) is int and pid > 0 for pid in pids):
        raise gate.TesseraRouteTraceError("the verified serve names no positive integer process ids")
    carried = []
    for label, payload in traces:
        if isinstance(payload, (str, bytes)):
            payload = json.loads(payload)
        pid = payload.get("pid")
        if type(pid) is not int or pid not in pids:
            raise gate.TesseraRouteTraceError(
                f"{label}: trace pid {pid!r} is not a process of the verified serve")
        carried.append({"rank": label, "trace": deepcopy(payload)})
    return make_record(
        slot=ROUTE_TRACE_SLOT,
        tool=tool,
        passed=True,
        model_sha=identity["model_sha"],
        metrics={
            "n_ranks": len(carried),
            "n_priced_modules": sum(verdict["priced"].values()),
            "n_served_modules": sum((verdict["served"] or {}).values()),
        },
        detail=verdict["detail"],
        serve_fingerprint=serve_fingerprint,
        git_commit=git_commit,
        extra={
            **identity,
            "route_traces": carried,
            "expected_ranks": expected_ranks,
            "platform": resolved,
            "config_json": config_json,
            "trace_verdict": verdict,
        },
    )


@replay_with_checkpoint_snapshot
def verify_route_trace_record(
    slot: str,
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any] | None = None,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay the served-vs-priced contract histogram from the carried traces.

    The record's engine-load checkpoint identity must equal the open
    artifact's: a trace filled before #5826 carries none and is refused.
    """
    from prismaquant import tessera_route_trace_gate as gate

    if checkpoint_snapshot is None:
        return [f"{slot}: route.trace requires an open checkpoint snapshot to bind its weights"]
    try:
        identity = parse_checkpoint_identity({
            key: record[key] for key in CHECKPOINT_IDENTITY_FIELDS if key in record})
        artifact = checkpoint_identity_from_snapshot(checkpoint_snapshot)
    except ValueError as exc:
        return [f"{slot}: no engine-load checkpoint identity: {exc}"]
    if identity != artifact:
        return [f"{slot}: engine-load checkpoint identity differs from the artifact in "
                + ", ".join(key for key in CHECKPOINT_IDENTITY_FIELDS if identity.get(key) != artifact.get(key))]
    traces = record.get("route_traces")
    config_json = record.get("config_json")
    expected = record.get("expected_ranks")
    problems: list[str] = []
    if not isinstance(traces, list) or not traces or not all(
            isinstance(row, Mapping) and isinstance(row.get("rank"), str)
            for row in traces):
        problems.append(
            f"{slot}: record carries no route_traces; an absent observation is "
            "not a clean bill")
    if not isinstance(config_json, str) or not config_json:
        problems.append(f"{slot}: record carries no config_json to price against")
    if type(expected) is not int:
        problems.append(f"{slot}: record carries no expected_ranks")
    if problems:
        return problems
    if model_dir is not None:
        try:
            on_disk = (Path(model_dir) / "config.json").read_bytes().decode("utf-8")
        except (OSError, ValueError) as exc:
            return [f"{slot}: cannot read the artifact's config.json: {exc}"]
        if on_disk != config_json:
            problems.append(
                f"{slot}: carried config_json differs from the artifact's "
                "config.json; the traces were compared against another price")
    try:
        executes, formats = gate.load_trace_contract()
        platform = gate.resolve_platform((card or {}).get("build"), record.get("platform"))
        verdict = gate.compare_route_traces(
            [(row["rank"], row.get("trace")) for row in traces],
            expected_ranks=expected, config=json.loads(config_json),
            platform=platform, executes_by_platform=executes, formats=formats)
    except (gate.TesseraRouteTraceError, ValueError) as exc:
        return problems + [f"{slot}: REFUSED on replay: {exc}"]
    if verdict["status"] != gate.AGREE:
        problems.append(f"{slot}: {verdict['detail']}")
    if record.get("passed") is not True:
        problems.append(f"{slot}: record carries passed={record.get('passed')!r}")
    if record.get("trace_verdict") != verdict:
        problems.append(
            f"{slot}: carried trace_verdict differs from the replay against "
            "the current packaged contract")
    return problems


# ---------------------------------------------------------------------------
# The commands that fill both slots (python -m prismaquant.shipcard_cli)
# ---------------------------------------------------------------------------
def _cmd_fill_route_census(args: argparse.Namespace, *, shipcard, make_record) -> int:
    """Close `route.census` from the priced routes and the served records."""
    from prismaquant.tessera_route_receipt import (
        TesseraRouteReceiptError,
        parse_census_json,
        substitute_decoders_from_contract_answer,
    )

    model_dir = args.model_dir or str(Path(args.shipcard).parent)
    try:
        records = parse_census_json(Path(args.census).read_bytes().decode("utf-8"), where=str(args.census))
    except (OSError, ValueError) as exc:
        print(f"[shipcard] ERROR: cannot read census rows from "
              f"{args.census}: {exc}", file=sys.stderr)
        return 2
    card = shipcard.load_shipcard(args.shipcard)
    if ROUTE_CENSUS_SLOT not in (card.get("slots") or {}):
        print(f"[shipcard] REFUSED: {args.shipcard} has no {ROUTE_CENSUS_SLOT} slot. "
              "Open a Tessera lane card first.", file=sys.stderr)
        return 2
    scoped = isinstance(records, dict)
    layer_config_json = None
    if scoped:
        try:
            if not args.layer_config:
                raise TesseraRouteReceiptError("v2 census requires --layer-config exact allocation input")
            layer_config_json = Path(args.layer_config).read_bytes().decode("utf-8")
        except (OSError, ValueError) as exc:
            print(f"[shipcard] REFUSED: cannot bind scoped census: {exc}", file=sys.stderr)
            return 2
    substitutes = list(args.substitute_decoder or ())
    if not substitutes and not scoped:
        try:
            from prismaquant import tessera_runtime_contract as trc

            contract = trc.load_tessera_contract()
            if contract is not None:
                substitutes = list(
                    substitute_decoders_from_contract_answer(
                        trc.contract_answer(contract)))
        except trc.TesseraContractError as exc:
            print(f"[shipcard] ERROR: {exc}", file=sys.stderr)
            return 2
    if not substitutes and not scoped:
        print("[shipcard] ERROR: no substitute decoder is known -- pass "
              "--substitute-decoder explicitly (repeatable) or set "
              "PRISMAQUANT_TESSERA_DEV_PIN so the pinned contract answer "
              "can be read. A gate that knows no substitute detects "
              "nothing.", file=sys.stderr)
        return 2
    try:
        with shipcard.open_checkpoint_snapshot(model_dir, verify_weight_content=scoped) as snapshot:
            record = make_route_census_record(
                make_record=make_record,
                tool=args.tool or f"route-census:{Path(args.census).name}",
                model_sha=card.get("model_sha") if scoped else snapshot["model_sha"],
                priced_routes=list(args.priced_route),
                route_records=records,
                substitute_decoders=substitutes,
                layer_config_json=layer_config_json,
                build=card.get("build"),
                model_dir=model_dir,
                checkpoint_snapshot=snapshot if scoped else None,
            )
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: {args.census} cannot be a census "
              f"receipt: {exc}", file=sys.stderr)
        return 2
    shipcard.fill_slot(args.shipcard, ROUTE_CENSUS_SLOT, record)
    print(f"[shipcard] filled {ROUTE_CENSUS_SLOT} from {args.census} "
          f"(passed={record['passed']})")
    print(f"[shipcard]   {record['detail']}")
    return 0


#: A serve manifest is a few kilobytes; a larger file is not one.
_MAX_SERVE_MANIFEST_BYTES = 16 * 1024 * 1024


def _engine_load_manifest(path, shipcard) -> Mapping[str, Any]:
    """The serve manifest, read without following a link, of a live serve with its engine-load binding.

    Only ``serve_fingerprint write --source-checkpoint`` stamps
    ``checkpoint_identity_source``; the other write paths hash the artifact
    from disk and are refused here (#5826).
    """
    fd, _ = shipcard._open_regular_nofollow(None, path, kind="serve manifest")
    with os.fdopen(fd, "rb") as handle:
        raw = handle.read(_MAX_SERVE_MANIFEST_BYTES + 1)
    if len(raw) > _MAX_SERVE_MANIFEST_BYTES:
        raise ValueError(f"serve manifest exceeds {_MAX_SERVE_MANIFEST_BYTES} bytes")
    manifest = shipcard._strict_json_object(raw, where=str(path))
    processes = manifest.get("processes")
    if (manifest.get("schema") != shipcard.SERVE_MANIFEST_SCHEMA or manifest.get("source") != "server"
            or manifest.get("checkpoint_identity_source") != ENGINE_LOAD_BINDING
            or not manifest.get("listener_binding") or not manifest.get("models_endpoint_binding")
            or not is_sha256hex(manifest.get("serve_session_id"))):
        raise ValueError("serve manifest was not written from a live serve with its engine-load binding "
                         "(tools.serve_fingerprint write --source-checkpoint)")
    if not isinstance(processes, list) or not processes or not all(
            isinstance(row, Mapping) and type(row.get("pid")) is int and row["pid"] > 0 for row in processes):
        raise ValueError("serve manifest processes carry malformed PID entries")
    return manifest


def _cmd_fill_route_trace(args: argparse.Namespace, *, shipcard, make_record) -> int:
    """Close `route.trace` from every rank's served route trace (#575)."""
    from prismaquant.tessera_route_trace_gate import (
        RouteTraceNotVerified,
        TesseraRouteTraceError,
    )

    try:
        manifest = _engine_load_manifest(args.serve_manifest, shipcard)
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: cannot read serve manifest {args.serve_manifest}: {exc}", file=sys.stderr)
        return 2

    def make(rows, *, card, checkpoint_snapshot):
        # The serve manifest's identity was read from the live engine-load binding when it was written
        # (serve_fingerprint write --source-checkpoint); fill only compares it with the artifact.
        identity = parse_checkpoint_identity(manifest.get("checkpoint_identity"))
        if identity != checkpoint_identity_from_snapshot(checkpoint_snapshot):
            raise ValueError("serve manifest engine-load checkpoint identity differs from the artifact")
        return make_route_trace_record(
            make_record=make_record,
            tool=args.tool or "fill-route-trace",
            checkpoint_identity=identity,
            serve_pids=[row["pid"] for row in manifest["processes"]],  # validated by _engine_load_manifest
            traces=rows,
            expected_ranks=args.expected_ranks,
            config_json=checkpoint_snapshot["read_artifact_file"]("config.json").decode("utf-8"),
            build=card.get("build"),
            platform=args.platform,
        )

    return shipcard.fill_rank_slot(args, ROUTE_TRACE_SLOT, "tessera", args.trace,
                          make, RouteTraceNotVerified, TesseraRouteTraceError)


def check_uniform_control_dominance(
    grid: str,
    q256: int,
    shape_multiset: Sequence[Sequence[int]],
    *,
    expected_control_bits: int | None = None,
) -> int | None:
    """Return a dominating higher rung for ``(grid, q256)`` on ``shape_multiset``, or ``None``.

    Mirrors ``tessera.control.uniform_control``'s dominance rule (tessera#43):
    prices every legal rung ``q >= q256`` up to ``rung_ceiling(payload)`` via
    ``tessera.control.unit_wire_bits``, verifies ``(grid, q256)`` prices legally
    (and matches ``expected_control_bits`` when supplied), and returns the
    cheapest higher rung whose wire bits are ``<= control_bits`` (highest rung
    on tie), or ``None``.
    """
    from fractions import Fraction
    from tessera.alphabet import grid_for_name
    from tessera.control import unit_wire_bits
    from tessera.errors import GrammarError
    from tessera.manifest import BodyKind
    from tessera.wire_recipes import rung_ceiling, served_recipe

    payload = grid_for_name(grid)
    multiset = [(int(rows), int(cols), int(count)) for rows, cols, count in shape_multiset]
    if not multiset:
        raise ValueError("shape_multiset is empty")
    target_q = int(q256)
    ceiling = int(rung_ceiling(payload))
    try:
        control_bits = sum(
            (unit_wire_bits(payload, target_q, rows, cols) * count
             for rows, cols, count in multiset),
            Fraction(0),
        )
    except (GrammarError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"rung R{target_q} does not price legally on grid {grid!r} "
            f"for this shape multiset: {exc}"
        ) from exc
    if expected_control_bits is not None and int(control_bits) != int(expected_control_bits):
        raise ValueError(
            f"control manifest bits {expected_control_bits} disagree with "
            f"priced {grid} R{target_q} wire bits {int(control_bits)}"
        )
    dominating: list[tuple[int, Fraction]] = []
    # Within a WINDOW(span=1) regime with fixed scale_plane and window_bits >=
    # a strictly heavier witness rung's window_bits, wire bits are provably
    # non-decreasing in q (Bresenham sum(rates) = q*arity*cols/256; scale planes
    # are independent of q; alphabet_bytes = code_bytes << window_bits). Every
    # non-WINDOW (e.g. TCQ) rung and every recipe transition is priced explicitly.
    witness_regime: tuple[object, int] | None = None
    for q in range(target_q + 1, ceiling + 1):
        recipe = served_recipe(payload, q)
        is_window = recipe.body is BodyKind.WINDOW and recipe.span == 1
        if is_window and witness_regime is not None:
            if (
                recipe.scale_plane == witness_regime[0]
                and recipe.window_bits >= witness_regime[1]
            ):
                continue
            witness_regime = None
        elif not is_window:
            witness_regime = None
        try:
            total = sum(
                (unit_wire_bits(payload, q, rows, cols) * count
                 for rows, cols, count in multiset),
                Fraction(0),
            )
        except (GrammarError, ValueError, ZeroDivisionError):
            continue
        if total <= control_bits:
            dominating.append((q, total))
        elif is_window:
            witness_regime = (recipe.scale_plane, recipe.window_bits)
    if not dominating:
        return None
    return min(dominating, key=lambda row: (row[1], -row[0]))[0]


def register_cli(sub: argparse._SubParsersAction, *, shipcard, make_record) -> None:
    """Add ``fill-route-census`` and ``fill-route-trace`` to the shipcard CLI."""
    p_census = sub.add_parser(
        "fill-route-census",
        help="close route.census from the priced routes and the serve's "
             "route records (Tessera lane: priced-vs-served decoder gate)",
    )
    p_census.add_argument("shipcard")
    p_census.add_argument(
        "--census", required=True,
        help="Complete Tessera route_census/2 JSON (scoped), or historical unscoped row array")
    p_census.add_argument("--layer-config", default=None,
                         help="Exact allocation JSON bound by card.build.layer_config_sha; required for v2")
    p_census.add_argument(
        "--priced-route", action="append", default=[],
        help="legacy priced route (repeatable, required for flat rows); optional cross-check for v2")
    p_census.add_argument(
        "--substitute-decoder", action="append", default=[],
        help="a decoder a serve falls back to (repeatable; default: derived "
             "from the pinned Tessera contract answer, which needs "
             "PRISMAQUANT_TESSERA_DEV_PIN)")
    p_census.add_argument("--model-dir", default=None)
    p_census.add_argument("--tool", default=None)
    p_census.set_defaults(func=partial(_cmd_fill_route_census, shipcard=shipcard, make_record=make_record))

    p_trace = sub.add_parser(
        "fill-route-trace",
        help="close route.trace from every rank's TESSERA_ROUTE_TRACE file "
             "(Tessera lane: priced-vs-served activation-contract gate). "
             "Exit 0 agree, 1 refused, 2 usage, 3 not verified",
    )
    p_trace.add_argument("shipcard")
    p_trace.add_argument(
        "--trace", action="append", required=True,
        help="one rank's tessera.route_trace/1 JSON, in rank order "
             "(repeatable; a path that does not exist is a missing rank)")
    p_trace.add_argument(
        "--expected-ranks", type=int, required=True,
        help="the serve's world size; fewer traces than this is NOT VERIFIED")
    p_trace.add_argument(
        "--platform", default=None,
        help="serving platform to price on (default: the card's "
             "tessera_serving_target; both, when present, must agree)")
    p_trace.add_argument(
        "--serve-manifest", required=True,
        help="the traced serve's manifest, written while it serves by tools.serve_fingerprint write "
             "--source-checkpoint <artifact>, which reads its engine-load checkpoint identity live; "
             "every trace must come from one of its processes")
    p_trace.add_argument("--model-dir", default=None)
    p_trace.add_argument("--tool", default=None)
    p_trace.set_defaults(func=partial(_cmd_fill_route_trace, shipcard=shipcard, make_record=make_record))
