"""Run the CPU stages of a PACT v2 campaign from pinned measurement inputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from tempfile import TemporaryDirectory

from .pact_campaign_io import (
    SPARK_STAGES, campaign_case_inputs, campaign_label, campaign_json, pin, read_pin, require, require_spark_host,
    runtime_command, write,
)
from .pact_campaign_select import select
from .pact_campaign_plan import export_plan, build_campaign_plan
from .pact_campaign_offload import arm_view, body_source
from .pact_campaign_report import compare_variant_frontiers, report_campaign
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_v2_binder import replay_pareto_v2, solve_and_publish_v2
from .pact_v2_cli import replay_proposal_bytes


def solve_case(name, *, root, inputs):
    require_spark_host()
    name = campaign_label(name)
    doc = solve_and_publish_v2(**inputs)
    if not doc["complete"]:
        raise ValueError(f"{name}: {doc['status']} {doc['first_refusal']}")
    raw = codec.encoded(doc)
    frontier = write(root, Path(name) / "frontier.json", raw)
    checks = replay_pareto_v2(doc, raw, frontier["sha256"], point_id=None, **inputs)
    points = {}
    for point, check in zip(doc["points"], checks, strict=True):
        subdir = Path(name) / check.point_id
        assignment = point["assignment"]
        proposal = replay_proposal_bytes(doc, point, check.frontier_sha256)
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
    schedule = pin(schedule_base or base, spec["schedule"])
    results = dict(solve_case(name, root=output,
                   inputs=campaign_case_inputs(spec, case, receipt=receipt, schedule=schedule, scope=scope))
                   for name, case in cases.items())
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
           output, output / "report", spec_base=base, replay_recipe=spec)
    select(spec["select"] | {"scope": spec["scope"], "frontier_summary": solved, "prices": generated("prices/prices.json")},
           base, output / "select", frontier_base=output, replay_recipe=spec)
    for path, digest in spec.get("expected_outputs", {}).items():
        require(file_sha256hex(output / path) == digest, f"recorded result differs at {path}")


_SCRATCH_DEFAULTS = (
    ("TMPDIR", "tmp"),
    ("PRISMAQUANT_TMPDIR", "tmp"),
    ("HOME", "home"),
    ("XDG_CACHE_HOME", "cache"),
    ("HF_HOME", "hf"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("VLLM_CACHE_ROOT", "vllm"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
)


_LOCAL_CACHE_KEYS = frozenset(("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"))


@contextmanager
def _stage_scratch(root: Path, *, vllm_rpc: bool = False, local_kernel_cache: bool = False):
    """Bind writable job-owned temp, cache and local socket dirs outside a read-only checkout."""
    scratch = root / "scratch"
    saved = {}
    previous_tempdir = tempfile.tempdir
    rpc_dir = None
    kernel_cache_dir = None
    try:
        caller_tmpdir = os.environ.get("TMPDIR")
        need_local_cache = local_kernel_cache and any(not os.environ.get(key) for key in _LOCAL_CACHE_KEYS)
        if need_local_cache and os.path.isdir("/tmp") and os.access("/tmp", os.W_OK | os.X_OK):
            kernel_cache_dir = TemporaryDirectory(dir="/tmp", prefix="pq-cache-", ignore_cleanup_errors=True)
        for key, subdir in _SCRATCH_DEFAULTS:
            current = os.environ.get(key)
            if key == "PRISMAQUANT_TMPDIR" and not current and caller_tmpdir:
                continue
            if current and (key != "HOME" or (os.path.isdir(current) and os.access(current, os.W_OK | os.X_OK))):
                continue
            base_dir = Path(kernel_cache_dir.name) if (kernel_cache_dir is not None and key in _LOCAL_CACHE_KEYS) else scratch
            path = base_dir / subdir
            path.mkdir(parents=True, exist_ok=True)
            saved[key] = current
            os.environ[key] = str(path)
        if vllm_rpc and not os.environ.get("VLLM_RPC_BASE_PATH"):
            rpc_dir = TemporaryDirectory(dir="/tmp", prefix="pq-rpc-", ignore_cleanup_errors=True)
            saved["VLLM_RPC_BASE_PATH"] = os.environ.get("VLLM_RPC_BASE_PATH")
            os.environ["VLLM_RPC_BASE_PATH"] = rpc_dir.name
        tempfile.tempdir = None
        yield scratch
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        tempfile.tempdir = previous_tempdir
        if rpc_dir is not None:
            rpc_dir.cleanup()
        if kernel_cache_dir is not None:
            kernel_cache_dir.cleanup()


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
        from .campaign_container_spec import PACT_CONTAINER_STAGES
        with TemporaryDirectory(
            dir=output.parent, prefix=f".{output.name}-", ignore_cleanup_errors=True
        ) as tmp, _stage_scratch(
            Path(tmp),
            vllm_rpc=args.stage in ("stage2", "stage4"),
            local_kernel_cache=args.stage in PACT_CONTAINER_STAGES,
        ):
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
