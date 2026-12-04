"""Run the CPU stages of a PACT v2 campaign from pinned measurement inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .pact_campaign_io import runtime_command, SPARK_STAGES, campaign_label, pin, campaign_json, read_pin, require, write, require_spark_host
from .pact_campaign_select import select
from .pact_campaign_plan import export_plan, build_campaign_plan
from .pact_campaign_offload import arm_view, body_source
from .pact_campaign_report import compare_variant_frontiers, report_campaign
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_exact_v2 import Limits
from .pact_v2_binder import WorkloadCaps, WorkloadSpec, replay_pareto_v2, solve_and_publish_v2
from .pact_v2_cli import proposal_bytes


def solve_case(item, *, root, inputs):
    require_spark_host()
    name, case = item
    name = campaign_label(name)
    original = dict(**inputs, workload=WorkloadSpec(**case["workload"]), caps=WorkloadCaps(**case["caps"]),
                    objective=case["objective"], max_loss_rel=case.get("max_loss_rel"))
    doc = solve_and_publish_v2(**original)
    if not doc["complete"]:
        raise ValueError(f"{name}: {doc['status']} {doc['first_refusal']}")
    raw = codec.encoded(doc)
    frontier = write(root, Path(name) / "frontier.json", raw)
    checks = replay_pareto_v2(doc, raw, frontier["sha256"], point_id=None, **original)
    stamp = {key: doc[key] for key in ("scope_digest", "receipt_sha256", "schedule_sha256",
                                       "workload_sha256", "workload_file_sha256", "time_claim")}
    points = {}
    for point, check in zip(doc["points"], checks, strict=True):
        subdir = Path(name) / check.point_id
        assignment = point["assignment"]
        proposal = proposal_bytes(assignment, prefill_frontier_replay={
            **stamp, **asdict(check), "schema": "prismaquant.prefill_frontier.replay.v1",
            "selection_status": "proposal", "certifies_p95": False})
        points[check.point_id] = {
            "assignment": write(root, subdir / "assignment.json", codec.encoded(assignment)),
            "proposal": write(root, subdir / "replay_proposal.json", proposal)}
    print(f"{name} {doc['status']} {len(points)} replayed", flush=True)
    return name, {"status": doc["status"], "frontier": frontier, "points": points}


def solve_campaign(spec, base, output, *, schedule_base=None):
    require_spark_host()
    receipt = pin(base, spec["receipt"])
    scope = read_pin(base, spec["scope"])
    cases = spec["cases"]
    require(cases, "specify solve cases")
    inputs = dict(receipt=receipt, expected_scope=scope, schedule=pin(schedule_base or base, spec["schedule"]),
                  mode=scope["execution_mode"], goal=spec["goal"], limits=Limits(**spec["limits"]),
                  backend=spec.get("backend", "python"))
    results = dict(solve_case(case, root=output, inputs=inputs) for case in cases.items())
    write(output, "stage3_frontier_summary.json", codec.encoded({
        "schema": "prismaquant.pact_campaign.frontier.v1", "inputs": spec, "cases": results}))


def price(spec, base, output, *, replay_recipe=None):
    runtime_command(["-m", "tools.pact_runtime_prices"],
                    dict(spec=spec, base=str(base), output=str(output), replay_recipe=replay_recipe))


def replay_campaign(spec, base, output):
    """Link measured prices, solve, replay proofs, and served selection in one transaction."""
    require_spark_host()
    def generated(name):
        path = output / name
        return dict(path=name, sha256=file_sha256hex(path))

    shared = {key: spec[key] for key in ("scope", "receipt")}
    price(shared | spec["price"], base, output / "prices", replay_recipe=spec)
    solve_campaign(shared | spec["solve"] | {"schedule": generated("prices/schedule.json")},
          base, output / "solve", schedule_base=output)
    solved = generated("solve/stage3_frontier_summary.json")
    report_campaign(spec["report"] | {"prices": generated("prices/prices.json"), "solved": solved},
           output, output / "report", spec_base=base)
    select(spec["select"] | {"scope": spec["scope"], "frontier_summary": solved, "prices": generated("prices/prices.json")},
           base, output / "select", frontier_base=output, replay_recipe=spec)
    for path, digest in spec.get("expected_outputs", {}).items():
        require(file_sha256hex(output / path) == digest, f"recorded result differs at {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("wire-shard", "capture-routes", "capture-hessians", "placements", "jobs",
                                          "join-stage1", "join-stage2", "stage1", "stage2", "stage4", "plan",
                                          "export-plan", "export-arm", "body-source", "arm-view", "price", "report",
                                          "solve", "select", "replay", "compare-variants"))
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.stage in SPARK_STAGES:
            require_spark_host()
        spec = campaign_json(args.spec.read_bytes())
        base = args.spec.resolve().parent
        output = args.output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            staged = Path(tmp) / "result"
            staged.mkdir()
            if args.stage == "capture-hessians":
                from .pact_campaign_hessian import capture_hessians
                capture_hessians(spec, base, staged, final_output=output.resolve())
            elif args.stage == "placements":
                from .pact_campaign_jobs import plan_placements
                plan_placements(spec, base, staged)
            elif args.stage == "jobs":
                from .pact_campaign_jobs import jobs
                jobs(spec, base, staged, output)
            elif args.stage == "join-stage1":
                from .pact_campaign_jobs import join_stage1
                join_stage1(spec, base, staged)
            elif args.stage == "join-stage2":
                from .pact_campaign_receipt import assemble_stage2
                assemble_stage2(spec, base, staged)
            elif args.stage in ("capture-routes", "stage2", "stage4"):
                runtime_command(["-m", "tools.pact_runtime_measure", args.stage],
                                dict(spec=spec, base=str(base), output=str(staged)))
            elif args.stage == "wire-shard":
                from .pact_campaign_wire import wire_shard
                wire_shard(spec, base, staged)
            elif args.stage == "stage1":
                from .pact_campaign_probe import stage1
                stage1(spec, base, staged)
            elif args.stage == "replay":
                replay_campaign(spec, base, staged)
            elif args.stage == "solve":
                solve_campaign(spec, base, staged)
            elif args.stage == "report":
                report_campaign(spec, base, staged)
            elif args.stage == "compare-variants":
                comparison = compare_variant_frontiers(spec["variants"], base)
                write(staged, "variant_frontier_comparison.json", codec.encoded(comparison))
            elif args.stage == "price":
                price(spec, base, staged)
            elif args.stage == "export-arm":
                from .pact_campaign_offload import export_arm
                export_plan(spec, base, staged)
                export_arm(spec, base, staged)
            elif args.stage == "export-plan":
                export_plan(spec, base, staged)
            elif args.stage == "body-source":
                body_source(spec, base, staged)
            elif args.stage == "arm-view":
                arm_view(spec, base, staged)
            elif args.stage == "plan":
                build_campaign_plan(spec, base, staged)
            else:
                select(spec, base, staged)
            if output.exists() or output.is_symlink():
                raise ValueError(f"output exists at {output}")
            staged.rename(output)
            if args.stage == "capture-hessians":
                try:
                    from .tessera_calibration_cache import open_hessian_reference
                    with open_hessian_reference(output.resolve() / "hessian_capture.references.json"):
                        pass
                except BaseException:
                    output.rename(staged)
                    raise
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
