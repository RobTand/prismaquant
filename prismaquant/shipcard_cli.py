#!/usr/bin/env python3
"""Open, fill and verify the ship record (`exported/shipcard.json`).

R13. `export_native_compressed` opens the card with the build-lane facts and
five empty, required serve-lane slots; this tool closes them and refuses.

    # after the serve lane has run
    python3 -m prismaquant.shipcard_cli show   exported/shipcard.json
    python3 -m prismaquant.shipcard_cli fill   exported/shipcard.json \
        --slot gold.kl --record /home/rob/dq-runs/<run>/kl_student.json
    python3 -m prismaquant.shipcard_cli verify exported/shipcard.json --model-dir exported

`verify` exits 0 only when every slot holds a passing record whose `model_sha`
matches the artifact on disk, and the two `gold.*` records report
`spec_decode_detected: false`. Anything else exits 1 and prints why.

`native_export.*` and `ship_gate` are filled by the validators themselves
(`--shipcard`); `fill` is for the gold lane, whose tools write a result JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prismaquant.shipcard import (
    _strict_json_object,
    assert_weight_stat_attestation,
    compute_model_sha,
    ensure_optional_slot,
    fill_rank_slot,
    fill_slot,
    fill_uniform_control_slot,
    load_shipcard,
    open_checkpoint_snapshot,
    record_uniform_control_override,
    required_slots,
    reattest_weight_stats,
    snapshot_checkpoint_identity,
    uniform_control_summary,
    verify,
    verify_with_resolved_slots,
    update_shipcard,
    verify_gold_producer_record,
)
from prismaquant.shipcard_slots import (
    CARRIED_METRIC_KEYS,
    GOLD_SLOTS,
    GoldSpecDecodeRefusal,
    OPTIONAL_SLOTS,
    ROUTE_SWEEP_SLOT,
    UNIFORM_CONTROL_METRIC_KEYS,
    UNIFORM_CONTROL_SLOT,
    build_uniform_control_manifest_binding,
    extract_receipt_checkpoint_binding,
    infer_gold_tool,
    make_gold_record,
    make_route_sweep_record,
    make_uniform_control_record,
    parse_uniform_control_block,
)


def _cmd_show(args: argparse.Namespace) -> int:
    card = load_shipcard(args.shipcard)
    blocking_slots = required_slots(
        card, model_dir=Path(args.shipcard).resolve().parent
    )
    optional_present = tuple(
        slot for slot in OPTIONAL_SLOTS
        if slot in (card.get("slots") or {})
    )
    slots_shown = tuple(dict.fromkeys(blocking_slots + optional_present))
    print(f"shipcard: {args.shipcard}")
    print(f"  model_dir:      {card.get('model_dir')}")
    print(f"  model_sha:      {str(card.get('model_sha'))[:16]}")
    build = card.get("build") or {}
    print(f"  git_commit:     {(build.get('git') or {}).get('commit')}")
    print(f"  achieved_bpp:   {(build.get('achieved_bpp') or {}).get('value')}"
          f"  ({(build.get('achieved_bpp') or {}).get('source')})")
    # Principle 12: the bpp claim and the verdict of the arm that tests
    # whether those bytes were spent well are printed together, always.
    summary = uniform_control_summary(
        card, model_dir=Path(args.shipcard).resolve().parent)
    print(f"  uniform control: {summary['detail']}"
          + ("  [OVERRIDDEN]" if summary["overridden"] else ""))
    print(f"  artifact_bytes: {card.get('artifact_bytes')}")
    print("  slots:")
    for slot in slots_shown:
        record = (card.get("slots") or {}).get(slot)
        if not record:
            print(f"    [ ] {slot}  UNFILLED")
            continue
        state = "PASS" if record.get("passed") else "FAIL"
        print(f"    [x] {slot}  {state}  {record.get('tool')}  "
              f"{record.get('filled_at')}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    card = load_shipcard(args.shipcard)
    # The card lives inside the artifact.  Its parent is authoritative when
    # --model-dir is omitted, so moving an intact artifact does not weaken or
    # break verification and a stale path embedded before publication cannot
    # suppress the on-disk identity check.
    model_dir = args.model_dir or str(Path(args.shipcard).resolve().parent)
    claimed_slots = tuple(args.require_slot or ())
    problems, slots_required = verify_with_resolved_slots(
        card, model_dir=model_dir, extra_required=claimed_slots
    )
    if not problems:
        print(f"[shipcard] OK — {len(slots_required)}/{len(slots_required)} "
              f"slots filled and matching for {card.get('model_dir')}")
        return 0
    print(f"[shipcard] REFUSED — {len(problems)} problem(s) with "
          f"{args.shipcard}:")
    for problem in problems:
        print(f"  - {problem}")
    return 1


def _cmd_reattest(args: argparse.Namespace) -> int:
    model_dir = args.model_dir or str(Path(args.shipcard).resolve().parent)
    card = reattest_weight_stats(args.shipcard, model_dir)
    if card.get("weight_identity_upgrade"):
        print("[shipcard] fresh content identity recorded; historical measurements require replay")
    print(
        f"[shipcard] exact weight content matches; refreshed stat attestation "
        f"for {model_dir}"
    )
    return 0


def _cmd_fill(args: argparse.Namespace) -> int:
    card = load_shipcard(args.shipcard)
    payload = json.loads(Path(args.record).read_text())

    model_dir = args.model_dir
    if model_dir is None:
        candidate = payload.get("model")
        if candidate and Path(str(candidate)).is_dir():
            model_dir = str(candidate)
    if model_dir is None:
        print("[shipcard] ERROR: cannot resolve the measured artifact "
              "directory — the record JSON has no local 'model' path; pass "
              "--model-dir", file=sys.stderr)
        return 2
    try:
        cand_snap = snapshot_checkpoint_identity(
            model_dir, card=card, require_serving_manifest=False
        )
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2
    model_sha = cand_snap["model_sha"]

    try:
        draft = make_gold_record(
            payload, slot=args.slot, model_sha=model_sha, record_path=args.record,
            model_dir=model_dir, checkpoint_snapshot=cand_snap,
            tool=args.tool, detail=args.detail, passed=args.passed,
            allow_spec_decode=args.allow_spec_decode)
    except GoldSpecDecodeRefusal as refusal:
        print(f"[shipcard] REFUSED: {refusal} Pass --allow-spec-decode to record "
              "it anyway (verify will still refuse).", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2
    if payload.get("spec_decode_detected") is not False:
        print("[shipcard] WARN recording a spec-decode-tainted gold number on "
              "the card; verify will refuse it", file=sys.stderr)
    structurally_valid = draft.structurally_valid
    slot_primary = draft.primary
    if args.passed is True and not structurally_valid:
        print(
            f"[shipcard] REFUSED: --passed cannot override missing or malformed "
            f"{args.slot} metric/count/fingerprint/git identity",
            file=sys.stderr,
        )
        return 2
    if not structurally_valid:
        print(
            f"[shipcard] WARN {args.record} lacks complete {args.slot} "
            "metric/count/fingerprint/git evidence; recording passed=false",
            file=sys.stderr,
        )

    record = draft.record
    replay_problems = draft.problems
    if replay_problems:
        if args.passed is True:
            print(
                "[shipcard] REFUSED: --passed cannot override invalid gold "
                "evidence: " + "; ".join(replay_problems),
                file=sys.stderr,
            )
            return 2
        record["passed"] = False
        print(
            "[shipcard] WARN gold evidence did not replay; "
            "recording passed=false: " + "; ".join(replay_problems),
            file=sys.stderr,
        )
    fill_slot(args.shipcard, args.slot, record)
    print(f"[shipcard] filled {args.slot} from {args.record} "
          f"(passed={record['passed']}, primary={slot_primary})")
    updated_card = load_shipcard(args.shipcard)
    unfilled = [s for s in required_slots(updated_card, model_dir=model_dir)
                if not updated_card["slots"].get(s)]
    print(f"[shipcard] remaining unfilled: {unfilled or 'none'}")
    return 0


def _cmd_fill_control(args: argparse.Namespace) -> int:
    """Close `uniform_control` from Tessera's block plus the control's own KL."""
    card = load_shipcard(args.shipcard)
    model_dir = args.model_dir or str(Path(args.shipcard).resolve().parent)
    try:
        block = dict(
            _strict_json_object(
                Path(args.control_block).read_bytes(), where="control block"
            )
        )
        raw = Path(args.control_record).read_bytes()
        payload = dict(_strict_json_object(raw, where="control record"))
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2
    producer_record = "slot" in payload or "measurement_schema" in payload

    _control, _match, layout_error = parse_uniform_control_block(block)
    if layout_error is not None:
        print(f"[shipcard] REFUSED: {layout_error}", file=sys.stderr)
        return 2
    verdict = block.get("verdict")
    if not isinstance(verdict, dict):
        print("[shipcard] REFUSED: control block verdict must be an object", file=sys.stderr)
        return 2
    measured = verdict.get("measured")
    if type(measured) is not bool:
        print(
            f"[shipcard] REFUSED: control block verdict.measured must be a JSON "
            f"boolean, got {measured!r}",
            file=sys.stderr,
        )
        return 2
    if not measured and not args.allow_unserved:
        print(
            f"[shipcard] REFUSED: {args.control_block} carries an UNSERVED "
            "verdict — the control was built and priced but neither arm was "
            "served. A built control is not a passed gate. Re-run Tessera's "
            "`python -m tessera.uniform_control verify` with both served KLs, or "
            "pass --allow-unserved to record the absence (verify will still "
            "refuse).",
            file=sys.stderr)
        return 2

    control_model_dir = args.control_model_dir
    if control_model_dir is None:
        candidate = payload.get("measured_model") if producer_record else payload.get("model")
        if candidate and Path(str(candidate)).is_dir():
            control_model_dir = str(candidate)
    if control_model_dir is None:
        print("[shipcard] ERROR: cannot resolve the CONTROL checkpoint's "
              "directory — the record JSON has no local 'model' path; pass "
              "--control-model-dir", file=sys.stderr)
        return 2

    has_control_layout = "control" in block or "match" in block
    require_manifests = has_control_layout and measured is True
    try:
        cand_snap = snapshot_checkpoint_identity(
            model_dir, card=card, require_serving_manifest=require_manifests
        )
        ctrl_snap = snapshot_checkpoint_identity(
            control_model_dir, require_serving_manifest=require_manifests
        )
    except (OSError, ValueError) as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2

    manifest_binding = None
    sidecar_out: dict[str, object] = {}
    if require_manifests:
        try:
            manifest_binding = build_uniform_control_manifest_binding(
                block,
                model_dir=model_dir,
                control_model_dir=control_model_dir,
                candidate_summary=cand_snap["manifest_summary"],
                control_summary=ctrl_snap["manifest_summary"],
                candidate_weight_content_sha256=cand_snap["weight_content_sha256"],
                control_weight_content_sha256=ctrl_snap["weight_content_sha256"],
                sidecar_out=sidecar_out,
            )
        except ValueError as exc:
            print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
            return 2
    sidecar_bytes = (
        bytes(sidecar_out["bytes"])
        if isinstance(sidecar_out.get("bytes"), (bytes, bytearray))
        else None
    )

    receipt_model_sha, receipt_weight_sha, receipt_manifest_sha, bind_err = (
        extract_receipt_checkpoint_binding(payload)
    )
    if bind_err is not None:
        print(f"[shipcard] REFUSED: control record: {bind_err}", file=sys.stderr)
        return 2
    if receipt_model_sha is not None and receipt_model_sha != ctrl_snap["model_sha"]:
        print(
            f"[shipcard] REFUSED: control record model_sha {receipt_model_sha[:12]} != "
            f"control checkpoint {ctrl_snap['model_sha'][:12]}",
            file=sys.stderr,
        )
        return 2
    if (
        receipt_weight_sha is not None
        and receipt_weight_sha != ctrl_snap["weight_content_sha256"]
    ):
        print(
            f"[shipcard] REFUSED: control record weight_content_sha256 "
            f"{receipt_weight_sha[:12]} != control checkpoint "
            f"{str(ctrl_snap['weight_content_sha256'])[:12]}",
            file=sys.stderr,
        )
        return 2
    if (
        receipt_manifest_sha is not None
        and ctrl_snap["manifest_summary"] is not None
        and receipt_manifest_sha != ctrl_snap["manifest_summary"]["manifest_sha256"]
    ):
        print(
            f"[shipcard] REFUSED: control record tessera_serving_manifest_sha256 "
            f"{receipt_manifest_sha[:12]} != control manifest "
            f"{ctrl_snap['manifest_summary']['manifest_sha256'][:12]}",
            file=sys.stderr,
        )
        return 2

    if producer_record:
        problems = verify_gold_producer_record(
            payload,
            slot="gold.kl",
            model_dir=control_model_dir,
            checkpoint_snapshot=ctrl_snap,
        )
        if problems:
            print("[shipcard] REFUSED: " + "; ".join(problems), file=sys.stderr)
            return 2
        if require_manifests and (receipt_weight_sha is None or receipt_manifest_sha is None):
            print(
                "[shipcard] REFUSED: control producer record lacks cryptographic "
                "weight_content_sha256 and tessera_serving_manifest_sha256 binding",
                file=sys.stderr,
            )
            return 2
        control_arm = payload
    else:
        if require_manifests:
            if (
                receipt_model_sha is None
                or receipt_weight_sha is None
                or receipt_manifest_sha is None
            ):
                print(
                    "[shipcard] REFUSED: measured uniform_control control record "
                    "must carry cryptographic model_sha, weight_content_sha256, "
                    "and tessera_serving_manifest_sha256",
                    file=sys.stderr,
                )
                return 2
        elif receipt_model_sha is None:
            measured_path = payload.get("model")
            if (
                not isinstance(measured_path, str)
                or not measured_path.strip()
                or Path(measured_path).resolve() != Path(control_model_dir).resolve()
            ):
                print(
                    f"[shipcard] REFUSED: control record 'model' {measured_path!r} "
                    f"does not match control checkpoint {str(control_model_dir)!r} "
                    "and carries no matching cryptographic model_sha",
                    file=sys.stderr,
                )
                return 2
        carried_metrics = {k: payload[k] for k in CARRIED_METRIC_KEYS if k in payload}
        if receipt_weight_sha is not None:
            carried_metrics.setdefault("weight_content_sha256", receipt_weight_sha)
        if receipt_manifest_sha is not None:
            carried_metrics.setdefault("tessera_serving_manifest_sha256", receipt_manifest_sha)
        if "calibration_contract_sha256" not in carried_metrics:
            te = payload.get("teacher_evidence")
            if isinstance(te, dict) and isinstance(te.get("calibration_contract_sha256"), str):
                carried_metrics["calibration_contract_sha256"] = te["calibration_contract_sha256"]
        if "corpus_sha256" not in carried_metrics:
            for container in (payload.get("corpus"), payload.get("calibration_contract")):
                if isinstance(container, dict) and isinstance(container.get("corpus_sha256"), str):
                    carried_metrics["corpus_sha256"] = container["corpus_sha256"]
                    break
        control_arm = {
            "tool": infer_gold_tool(
                payload, tool=args.tool, record_path=args.control_record
            ),
            "model_sha": ctrl_snap["model_sha"],
            "git_commit": (payload.get("git_commit")
                           or (payload.get("git") or {}).get("commit")),
            "serve_fingerprint": payload.get("serve_fingerprint"),
            "spec_decode_detected": payload.get("spec_decode_detected"),
            "metrics": carried_metrics,
            "measured_model": payload.get("model"),
            "record_path": str(Path(args.control_record).resolve()),
        }

    def _build_locked(live_card):
        live_gold = (live_card.get("slots") or {}).get("gold.kl")
        if require_manifests and not isinstance(live_gold, dict):
            raise ValueError(
                "card carries no gold.kl record; fill gold.kl before fill-control"
            )
        with open_checkpoint_snapshot(
            model_dir,
            card=live_card,
            require_serving_manifest=require_manifests,
        ) as live_snap:
            if (
                live_snap["model_sha"] != cand_snap["model_sha"]
                or live_snap["weight_content_sha256"] != cand_snap["weight_content_sha256"]
                or live_snap["manifest_sha256"] != cand_snap["manifest_sha256"]
            ):
                raise ValueError("candidate checkpoint changed before fill-control commit")
            kwargs = {
                "tool": args.tool or f"uniform_control:{Path(args.control_block).name}",
                "model_sha": live_snap["model_sha"],
                "control_block": block,
                "control_arm": control_arm,
                "gold_metric_key": args.gold_metric_key,
                "git_commit": (payload.get("git_commit")
                               or (payload.get("git") or {}).get("commit")),
                "manifest_binding": manifest_binding,
                "sidecar_bytes": sidecar_bytes,
                "model_dir": model_dir,
                "checkpoint_snapshot": live_snap,
            }
            if isinstance(live_gold, dict):
                kwargs["gold_record"] = live_gold
            record = make_uniform_control_record(**kwargs)
            drift = live_snap["check_unchanged"]()
            if drift:
                raise ValueError(drift[0])
            return record, sidecar_bytes

    try:
        updated_card, record = fill_uniform_control_slot(
            args.shipcard, build_record=_build_locked
        )
    except ValueError as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2
    summary = uniform_control_summary(updated_card, model_dir=model_dir)
    print(f"[shipcard] filled {UNIFORM_CONTROL_SLOT} from "
          f"{args.control_block} (passed={record['passed']})")
    print(f"[shipcard]   {summary['detail']}")
    return 0


def _cmd_fill_route_sweep(args: argparse.Namespace) -> int:
    """Close `route.sweep` from every rank's served route sweep (#631)."""
    from prismaquant.compressed_route_sweep_gate import (
        CompressedRouteSweepError,
        RouteSweepNotVerified,
    )

    def make(rows, *, card, config_json, model_sha):
        return make_route_sweep_record(
            tool=args.tool or "fill-route-sweep",
            model_sha=model_sha,
            sweeps=rows,
            expected_ranks=args.expected_ranks,
            config_json=config_json,
        )

    return fill_rank_slot(args, ROUTE_SWEEP_SLOT, "compressed-tensors",
                          args.sweep, make, RouteSweepNotVerified,
                          CompressedRouteSweepError)


def _confirm_artifact_name(model_dir: str, typed: str | None) -> str | None:
    """Re-typing the basename is the confirmation, as `publish_artifact` has it."""
    expected = Path(model_dir).resolve().name
    if typed is None:
        if not sys.stdin.isatty():
            print(
                "[shipcard] REFUSED: override-control needs the artifact "
                f"directory basename re-typed ({expected!r}); no tty, so pass "
                "--confirm-name", file=sys.stderr)
            return None
        typed = input(
            "[shipcard] Type the artifact directory name to ship an "
            f"allocation that LOST to its uniform control ({expected}): ")
    if str(typed).strip() != expected:
        print(f"[shipcard] REFUSED: typed {str(typed).strip()!r} != "
              f"{expected!r}; the confirmation must match the artifact "
              "directory basename", file=sys.stderr)
        return None
    return expected


def _override_control_summary(card, model_dir):
    summary = uniform_control_summary(card, model_dir=model_dir)
    if not summary["filled"]:
        raise ValueError("no uniform_control record to override; fill the slot first (fill-control)")
    if not summary["measured"]:
        raise ValueError(
            "this control was never SERVED. An override forgives a measured loss; "
            "it is not a way to skip the measurement. Serve the control arm, or "
            "publish with --force-unverified and wear that stamp instead."
        )
    if summary["beat_control"]:
        raise ValueError(
            "this allocation BEAT its uniform control "
            f"({summary['candidate_over_control']!r}x); there is nothing to override."
        )
    return summary


def _cmd_override_control(args: argparse.Namespace) -> int:
    """Ship an allocation that lost to its control — deliberately, and stamped."""
    model_dir = args.model_dir or str(Path(args.shipcard).resolve().parent)
    try:
        _override_control_summary(load_shipcard(args.shipcard), model_dir)
    except ValueError as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2

    typed = _confirm_artifact_name(model_dir, args.confirm_name)
    if typed is None:
        return 1

    def override(card):
        _override_control_summary(card, model_dir)
        if card.get("weight_stat_attestation") is not None:
            assert_weight_stat_attestation(card, model_dir)
        record_uniform_control_override(
            card,
            reason=args.reason,
            authorized_by=args.authorized_by,
            confirmed_artifact_name=typed,
            model_dir=model_dir,
        )

    try:
        card = update_shipcard(args.shipcard, override, artifact_dir=Path(model_dir))
    except ValueError as exc:
        print(f"[shipcard] REFUSED: {exc}", file=sys.stderr)
        return 2
    summary = uniform_control_summary(card, model_dir=model_dir)
    ratio = summary["candidate_over_control"]
    override_rec = ((card.get("slots") or {}).get(UNIFORM_CONTROL_SLOT) or {}).get("override") or {}
    ratio_desc = (
        f"{ratio!r}x worse"
        if ratio is not None
        else f"({override_rec.get('candidate_over_control_status') or 'non-finite'})"
    )
    print(f"[shipcard] stamped uniform_control_override=true into "
          f"{args.shipcard}: this artifact ships an allocation "
          f"{ratio_desc} than spending the same bytes at one rung")
    problems = verify(card, model_dir=model_dir)
    print(f"[shipcard] remaining problems: {problems or 'none'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p_show = sub.add_parser("show", help="print slot state")
    p_show.add_argument("shipcard")
    p_show.set_defaults(func=_cmd_show)

    p_verify = sub.add_parser("verify", help="refuse unless every slot is closed")
    p_verify.add_argument("shipcard")
    p_verify.add_argument("--model-dir", default=None,
                          help="recompute model_sha from this directory and "
                               "require the records to match it")
    p_verify.add_argument(
        "--require-slot",
        action="append",
        choices=sorted(OPTIONAL_SLOTS),
        default=None,
        help="also require a named optional claim (repeatable)",
    )
    p_verify.set_defaults(func=_cmd_verify)

    p_reattest = sub.add_parser(
        "reattest",
        help="full-hash a legitimately copied CB artifact and refresh its stat cache",
    )
    p_reattest.add_argument("shipcard")
    p_reattest.add_argument("--model-dir", default=None)
    p_reattest.set_defaults(func=_cmd_reattest)

    p_fill = sub.add_parser("fill", help="close a slot from a result JSON")
    p_fill.add_argument("shipcard")
    # Native/ship-gate slots carry structured evidence and may only be closed
    # by their validators.  The generic record importer is deliberately
    # limited to the two metric slots it owns.
    p_fill.add_argument("--slot", required=True, choices=sorted(GOLD_SLOTS))
    p_fill.add_argument("--record", required=True,
                        help="result JSON written by the serve-lane tool")
    p_fill.add_argument("--model-dir", default=None,
                        help="artifact directory the record was measured on "
                             "(default: the record's own 'model' path)")
    p_fill.add_argument("--tool", default=None)
    p_fill.add_argument("--detail", default=None)
    p_fill.add_argument("--passed", dest="passed", action="store_true",
                        default=None)
    p_fill.add_argument("--failed", dest="passed", action="store_false")
    p_fill.add_argument("--allow-spec-decode", action="store_true",
                        help="record a gold number measured under spec-decode "
                             "anyway (verify still refuses it)")
    p_fill.set_defaults(func=_cmd_fill)

    p_control = sub.add_parser(
        "fill-control",
        help="close uniform_control from Tessera's control block plus the "
             "control checkpoint's own served KL",
    )
    p_control.add_argument("shipcard")
    p_control.add_argument(
        "--control-block", required=True,
        help="JSON from tessera.control.control_block() / Tessera's "
             "python -m tessera.uniform_control verify")
    p_control.add_argument(
        "--control-record", required=True,
        help="the CONTROL checkpoint's gold KL result JSON, written by the "
             "same tool that filled this card's gold.kl")
    p_control.add_argument(
        "--control-model-dir", default=None,
        help="the control checkpoint's directory (default: the record's own "
             "'model' path)")
    p_control.add_argument("--model-dir", default=None)
    p_control.add_argument(
        "--gold-metric-key", default="kl_mean",
        choices=sorted(UNIFORM_CONTROL_METRIC_KEYS),
        help="which gold KL metric both arms are compared on")
    p_control.add_argument("--tool", default=None)
    p_control.add_argument(
        "--allow-unserved", action="store_true",
        help="record a control that was built but never served (verify still "
             "refuses it)")
    p_control.set_defaults(func=_cmd_fill_control)

    p_override = sub.add_parser(
        "override-control",
        help="ship an allocation that LOST to its byte-matched uniform "
             "control; requires the artifact basename re-typed and stamps "
             "the card",
    )
    p_override.add_argument("shipcard")
    p_override.add_argument("--reason", required=True)
    p_override.add_argument("--authorized-by", required=True)
    p_override.add_argument(
        "--confirm-name", default=None,
        help="re-typed artifact directory basename (required with no tty)")
    p_override.add_argument("--model-dir", default=None)
    p_override.set_defaults(func=_cmd_override_control)

    # A lane's own evidence slots are filled by commands its plugin registers
    # (decoupling step 6, PQ #1553): `fill-route-census` and
    # `fill-route-trace` come from the Tessera lane, which is why this module
    # names neither.
    from prismaquant.lane_spec import lane_hooks

    for _lane, register in lane_hooks("shipcard_cli_commands"):
        register(sub)

    p_sweep = sub.add_parser(
        "fill-route-sweep",
        help="close route.sweep from every rank's served route sweep "
             "(compressed-tensors lane: principle 14's serve-side leg). "
             "Exit 0 agree, 1 refused, 2 usage, 3 not verified",
    )
    p_sweep.add_argument("shipcard")
    p_sweep.add_argument(
        "--sweep", action="append", required=True,
        help="one rank's prismaquant.compressed_route_sweep/1 JSON, written "
             "by `validate_native_export --route-sweep-out` (repeatable; a "
             "path that does not exist is a missing rank)")
    p_sweep.add_argument(
        "--expected-ranks", type=int, default=1,
        help="the serve's world size; fewer sweeps than this is NOT VERIFIED")
    p_sweep.add_argument("--model-dir", default=None)
    p_sweep.add_argument("--tool", default=None)
    p_sweep.set_defaults(func=_cmd_fill_route_sweep)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
