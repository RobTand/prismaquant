"""Run the CPU stages of a PACT v2 campaign from pinned measurement inputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import re
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from .pact_campaign_io import (
    RESOURCE_EXIT, SPARK_STAGES, campaign_case_inputs, campaign_label, campaign_json, campaign_solve_json, pin, pinned_bytes, require,
    require_spark_host, resource_refusal, runtime_command, write,
)
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex

MEASURE_COMMAND = ["-m", "tools.pact_runtime_measure"]
_LAZY_STAGE_EXPORTS = frozenset((
    "select", "export_plan", "build_campaign_plan", "arm_view", "body_source",
    "compare_variant_frontiers", "report_campaign",
    "replay_pareto_v2", "solve_and_publish_v2", "solve_and_publish_batch_v2", "replay_proposal_bytes",
))


def _stage_attr(name: str):
    if name in globals():
        return globals()[name]
    if name == "select":
        from .pact_campaign_select import select
        return select
    if name == "export_plan":
        from .pact_campaign_plan import export_plan
        return export_plan
    if name == "build_campaign_plan":
        from .pact_campaign_plan import build_campaign_plan
        return build_campaign_plan
    if name == "arm_view":
        from .pact_campaign_offload import arm_view
        return arm_view
    if name == "body_source":
        from .pact_campaign_offload import body_source
        return body_source
    if name == "compare_variant_frontiers":
        from .pact_campaign_report import compare_variant_frontiers
        return compare_variant_frontiers
    if name == "report_campaign":
        from .pact_campaign_report import report_campaign
        return report_campaign
    if name == "replay_pareto_v2":
        from .pact_v2_binder import replay_pareto_v2
        return replay_pareto_v2
    if name == "solve_and_publish_v2":
        from .pact_v2_binder import solve_and_publish_v2
        return solve_and_publish_v2
    if name == "solve_and_publish_batch_v2":
        from .pact_v2_binder import solve_and_publish_batch_v2
        return solve_and_publish_batch_v2
    if name == "replay_proposal_bytes":
        from .pact_v2_cli import replay_proposal_bytes
        return replay_proposal_bytes
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __getattr__(name: str):
    if name in _LAZY_STAGE_EXPORTS:
        return _stage_attr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def solve_case(name, *, root, inputs):
    return _publish_case(name, _stage_attr("solve_and_publish_v2")(**inputs), root=root, inputs=inputs)


def _publish_case(name, doc, *, root, inputs):
    name = campaign_label(name)
    if not doc["complete"]:
        raise ValueError(f"{name}: {doc['status']} {doc['first_refusal']}")
    raw = codec.encoded(doc)
    frontier = write(root, Path(name) / "frontier.json", raw)
    if doc.get("independent_python_verified") is not True:  # Python already checked the native solve of these bytes.
        _stage_attr("replay_pareto_v2")(doc, raw, frontier["sha256"], point_id=None, **inputs)
    points = {}
    for point in doc["points"]:
        subdir = Path(name) / point["point_id"]
        assignment = point["assignment"]
        proposal = _stage_attr("replay_proposal_bytes")(doc, point, frontier["sha256"])
        points[point["point_id"]] = {
            "assignment": write(root, subdir / "assignment.json", codec.encoded(assignment)),
            "proposal": write(root, subdir / "replay_proposal.json", proposal)}
    print(f"{name} {doc['status']} {len(points)} replayed", flush=True)
    return name, {"status": doc["status"], "frontier": frontier, "points": points}


def solve_campaign(spec, base, output, *, schedule_base=None):
    """Solve every case on one verified snapshot of the receipt and schedule, in one engine run per plan."""
    if spec.get("lane") == "pqx":
        from .pqx_tiered_solve import solve_tiers

        return solve_tiers(spec, base, output, _publish_case)
    from .pact_v2_binder import ReplayBindingCache

    receipt = pin(base, spec["receipt"])
    scope = pin(base, spec["scope"])
    cases = spec["cases"]
    require(cases, "specify solve cases")
    schedule = pin(schedule_base or base, spec["schedule"])
    cache = ReplayBindingCache(receipt, schedule, scope)
    inputs = [campaign_case_inputs(spec, case, receipt=receipt, schedule=schedule, scope=scope, replay_cache=cache)
              for case in cases.values()]
    docs = _stage_attr("solve_and_publish_batch_v2")(inputs)
    results = dict(_publish_case(name, doc, root=output, inputs=case)
                   for name, doc, case in zip(cases, docs, inputs, strict=True))
    _write_frontier_summary(output, spec, results)


def _write_frontier_summary(output, spec, results):
    write(output, "stage3_frontier_summary.json", codec.encoded({
        "schema": FRONTIER_SUMMARY_SCHEMA, "inputs": spec, "cases": results}))


FRONTIER_SUMMARY_SCHEMA = "prismaquant.pact_campaign.frontier.v1"


def _read_under(root_fd, relative):
    """Read ``relative`` (``/``-separated) below ``root_fd``, following no link in any component."""
    *directories, leaf = relative.split("/")
    fd = os.dup(root_fd)
    try:
        for part in directories:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        file_fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)
    with os.fdopen(file_fd, "rb") as handle:
        require(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), f"{relative} is not a regular file")
        return handle.read()


def _case_files(name, result):
    """The exact files ``solve_case`` writes for one case: ``{relative path: pin}``."""
    require(isinstance(result, dict) and set(result) == {"status", "frontier", "points"}
            and isinstance(result["status"], str) and isinstance(result["points"], dict), f"{name}: malformed case result")
    files = {f"{name}/frontier.json": result["frontier"]}
    for point_id, point in result["points"].items():
        campaign_label(point_id)
        require(isinstance(point, dict) and set(point) == {"assignment", "proposal"}, f"{name}: malformed point {point_id}")
        files[f"{name}/{point_id}/assignment.json"] = point["assignment"]
        files[f"{name}/{point_id}/replay_proposal.json"] = point["proposal"]
    for path, ref in files.items():
        require(isinstance(ref, dict) and ref.get("path") == path, f"{name}: case result names {path} at another path")
    return files


def _require_frontier_points(name, frontier, points):
    """The summary lists exactly the points its frontier holds, so no point's files are left behind."""
    rows = frontier.get("points") if isinstance(frontier, dict) else None
    ids = [row.get("point_id") for row in rows] if isinstance(rows, list) and all(isinstance(row, dict) for row in rows) else None
    require(ids is not None and len(ids) == len(set(ids)) == len(points) and set(ids) == points.keys(),
            f"{name}: case result points differ from its frontier")


def join_solve(spec, base, output):
    """Write the Stage 3 summary from one ``solve`` job per case, in the declared case order (#5819).

    Each case job solved the full spec narrowed to its one case. The join checks that every declared
    case has exactly that result, copies the files ``solve_case`` wrote for it -- each read below its
    case root without following a link -- and writes the summary ``solve_campaign`` writes for the
    full spec.
    """
    require(isinstance(spec, dict) and set(spec) == {"solve", "case_results"}, "invalid join-solve spec")
    full = campaign_solve_json(pinned_bytes(base, spec["solve"]))
    cases, roots = full.get("cases"), spec["case_results"]
    require(isinstance(cases, dict) and cases and isinstance(roots, dict) and list(roots) == list(cases),
            "join-solve needs one case result per declared case, in the declared order")
    results = {}
    for name, case in cases.items():
        campaign_label(name)
        root = roots[name]
        require(isinstance(root, str) and os.path.isabs(root) and os.path.normpath(root) == root,
                f"{name}: case result must be a normalized absolute directory")
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            summary = campaign_solve_json(_read_under(root_fd, "stage3_frontier_summary.json"), stage="solved")
            require(set(summary) == {"schema", "inputs", "cases"} and summary["schema"] == FRONTIER_SUMMARY_SCHEMA
                    and codec.encoded(summary["inputs"]) == codec.encoded(full | {"cases": {name: case}})
                    and isinstance(summary["cases"], dict) and list(summary["cases"]) == [name],
                    f"{name}: case result belongs to another solve")
            result = summary["cases"][name]
            for path, ref in _case_files(name, result).items():
                raw = _read_under(root_fd, path)
                require(write(output, path, raw) == ref, f"{name}: {path} differs from its pin")
                if path == f"{name}/frontier.json":
                    _require_frontier_points(name, campaign_json(raw), result["points"])
        finally:
            os.close(root_fd)
        results[name] = result
    _write_frontier_summary(output, full, results)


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
    _stage_attr("report_campaign")(spec["report"] | {"prices": generated("prices/prices.json"), "solved": solved},
           output, output / "report", spec_base=base, replay_recipe=spec)
    _stage_attr("select")(spec["select"] | {"scope": spec["scope"], "frontier_summary": solved, "prices": generated("prices/prices.json")},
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


@contextmanager
def _staging_dir(parent: Path, prefix: str):
    """Owned staging directory: surface cleanup failures on success, preserve stage errors on failure."""
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=prefix))
    stage_failed = False
    try:
        yield tmp
    except BaseException:
        stage_failed = True
        raise
    finally:
        try:
            shutil.rmtree(tmp)
        except OSError as exc:
            if stage_failed:
                print(f"warning: failed to remove staging directory {tmp}: {exc}", file=sys.stderr)
            else:
                raise


@contextmanager
def _stage_scratch(root: Path, *, vllm_rpc: bool = False, resolve_fla_config: bool = False):
    """Bind writable job-owned temp, cache and local socket dirs outside a read-only checkout."""
    scratch = root / "scratch"
    saved = {}
    previous_tempdir = tempfile.tempdir
    rpc_dir: Path | None = None
    stage_failed = False
    try:
        caller_tmpdir = os.environ.get("TMPDIR")
        for key, subdir in _SCRATCH_DEFAULTS:
            current = os.environ.get(key)
            if key == "PRISMAQUANT_TMPDIR" and not current and caller_tmpdir:
                continue
            if current and (key != "HOME" or (os.path.isdir(current) and os.access(current, os.W_OK | os.X_OK))):
                continue
            path = scratch / subdir
            path.mkdir(parents=True, exist_ok=True)
            saved[key] = current
            os.environ[key] = str(path)
        if vllm_rpc and not os.environ.get("VLLM_RPC_BASE_PATH"):
            rpc_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="pq-rpc-"))
            saved["VLLM_RPC_BASE_PATH"] = os.environ.get("VLLM_RPC_BASE_PATH")
            os.environ["VLLM_RPC_BASE_PATH"] = str(rpc_dir)
        if resolve_fla_config and os.environ.get("FLA_CACHE_MODE") == "strict":
            from .fla_config_pin import (
                dir_matches_triton_version, installed_triton_version, resolve_fla_config_dir, triton_importable,
            )
            triton_ver = installed_triton_version()
            if triton_ver is None and triton_importable():
                raise ValueError("strict FLA capture requires a parseable installed Triton version")
            if triton_ver is not None:
                inherited = os.environ.get("FLA_CONFIG_DIR")
                if inherited:
                    if not dir_matches_triton_version(Path(inherited), triton_ver):
                        raise ValueError(
                            f"inherited FLA_CONFIG_DIR={inherited!r} does not match installed Triton {triton_ver!r}"
                        )
                else:
                    resolved = resolve_fla_config_dir(arch="gb10", triton_version=triton_ver)
                    if resolved is None:
                        raise ValueError(
                            f"no pinned GB10 FLA config set matches installed Triton {triton_ver!r}"
                        )
                    saved["FLA_CONFIG_DIR"] = inherited
                    os.environ["FLA_CONFIG_DIR"] = str(resolved)
        tempfile.tempdir = None
        yield scratch
    except BaseException:
        stage_failed = True
        raise
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        tempfile.tempdir = previous_tempdir
        if rpc_dir is not None:
            try:
                shutil.rmtree(rpc_dir)
            except OSError as exc:
                if stage_failed:
                    print(f"warning: failed to remove vLLM RPC directory {rpc_dir}: {exc}", file=sys.stderr)
                else:
                    raise


def _require_pinned_producer(stage):
    """Recheck the producer tree that tools.pact_host_stage checked, and that Tessera came from it."""
    from importlib.util import find_spec
    from .campaign_container_spec import pinned_tessera_mount

    tree = Path(pinned_tessera_mount(Path(__file__).resolve().parents[1], stage)["source"])
    found = find_spec("tessera")
    require(found is not None and found.origin is not None
            and Path(found.origin).resolve() == tree / "tessera" / "__init__.py",
            f"{stage} imported Tessera from outside its provisioned producer tree")


def _cached_producer_tree(spec):
    """The tree of the Tessera that wrote the cached units: the launcher's mount in a container, the checked tree on a host."""
    from .campaign_container_spec import CACHED_PRODUCER_ENV, TESSERA_CACHED_PRODUCER_TARGET, pinned_cached_producer_mount
    from .pact_campaign_io import container_stage

    commit = spec.get("cached_producer_commit")
    require("cached_producer_commit" not in spec or isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit),
            "cached_producer_commit must be a full Git SHA")
    if container_stage():  # the launcher checked its commit and its mount; the job file must name that commit or none
        require(os.environ.get(CACHED_PRODUCER_ENV) == commit, "cached producer commit differs from the launcher")
        return None if commit is None else TESSERA_CACHED_PRODUCER_TARGET
    return None if commit is None else Path(pinned_cached_producer_mount(Path(__file__).resolve().parents[1], commit)["source"])


def main(argv=None, *, stage1=None):
    """``stage1`` replaces Stage 1 (``pact_stage1b_run`` passes the folding Stage 1)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] and argv[0] in ("run", "status", "resolve"):
        sys.dont_write_bytecode = True
        from importlib import import_module
        controller = import_module(".pact_campaign_reconcile", __package__)
        if argv[:2] == ["run", "--worker"]:
            return controller.run_worker(main, *argv[2:])
        return controller.main(argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("wire-shard", "wire-mtp", "wire-embedding", "capture-routes", "capture-hessians",
                                          "capture-mtp-hessians", "placements", "jobs",
                                          "join-stage1", "join-stage2", "stage1", "stage2", "stage4", "plan",
                                          "export-plan", "export-arm", "body-source", "body-view", "arm-view", "price", "report",
                                          "solve", "rco", "join-solve", "select", "replay", "compare-variants", "package"))
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    if next((arg for arg in argv if arg != "--"), None) == "rco":
        from .pact_rco_runner import add_rco_arguments, rco_cli_inputs, run_rco_campaign
        add_rco_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.stage in SPARK_STAGES:
            require_spark_host()
        raw = args.spec.read_bytes()
        spec = campaign_solve_json(raw, stage=args.stage) if args.stage in ("solve", "replay", "jobs") else campaign_json(raw)
        base = args.spec.resolve().parent
        output = args.output.absolute()
        if args.stage == "rco" and (output.exists() or output.is_symlink()):
            raise ValueError(f"output exists at {output}")
        if args.stage == "wire-shard" and "shards" in spec:
            require(not output.parent.is_symlink() and not output.is_symlink(), "bundle output directory must not be a symlink")
        output.parent.mkdir(parents=True, exist_ok=True)
        from .campaign_container_spec import PACT_CAPTURE_STAGES, PACT_HOST_STAGES, PACT_LANE_ENV, PACT_LANES
        from .pact_campaign_io import container_stage, read_pin
        if container_stage():
            lane = os.environ.get(PACT_LANE_ENV, "tessera")
            require(lane in PACT_LANES, f"invalid container pact_lane {lane!r}")
            if "lane" in spec:
                spec_lane = spec["lane"]
                require(type(spec_lane) is str and spec_lane in PACT_LANES, f"invalid spec lane {spec_lane!r}")
                require(spec_lane == lane, f"container pact_lane {lane!r} differs from spec lane {spec_lane!r}")
            if "plan_inputs" in spec:
                plan = read_pin(base, spec["plan_inputs"])
                require(isinstance(plan, dict), "plan_inputs must be a JSON object")
                plan_lane = plan.get("lane", "tessera")
                require(type(plan_lane) is str and plan_lane in PACT_LANES, f"invalid plan lane {plan_lane!r}")
                require(plan_lane == lane, f"container pact_lane {lane!r} differs from plan lane {plan_lane!r}")
        if args.stage in PACT_HOST_STAGES and spec.get("lane") != "pqx" and not container_stage():
            _require_pinned_producer(args.stage)
        with _staging_dir(output.parent, f".{output.name}-") as tmp, _stage_scratch(
            tmp,
            vllm_rpc=args.stage in ("stage2", "stage4"),
            resolve_fla_config=args.stage in PACT_CAPTURE_STAGES,
        ):
            staged = Path(tmp) / "result"
            staged.mkdir()
            if args.stage == "capture-hessians":
                from .pact_campaign_hessian import capture_hessians
                capture_hessians(spec, base, staged, final_output=output.resolve())
            elif args.stage == "capture-mtp-hessians":
                from .pact_campaign_hessian import capture_mtp_hessians
                capture_mtp_hessians(spec, base, staged, final_output=output.resolve())
            elif args.stage == "placements":
                from .pact_campaign_jobs import plan_placements
                plan_placements(spec, base, staged)
            elif args.stage == "jobs":
                from .pact_campaign_jobs import jobs
                jobs(spec, base, staged, output)
            elif args.stage == "join-stage1":
                from .pact_campaign_jobs import join_stage1
                join_stage1(spec, base, staged, final_output=output.resolve())
            elif args.stage == "join-stage2":
                from .pact_campaign_receipt import assemble_stage2
                assemble_stage2(spec, base, staged)
            elif args.stage in ("capture-routes", "stage2", "stage4"):
                runtime_command([*MEASURE_COMMAND, args.stage],
                                dict(spec=spec, base=str(base), output=str(staged)))
            elif args.stage == "wire-shard":
                from .pact_campaign_wire import wire_shard
                wire_shard(spec, base, staged)
            elif args.stage == "wire-mtp":
                from .pact_campaign_wire import wire_mtp
                wire_mtp(spec, base, staged)
            elif args.stage == "wire-embedding":
                from .pact_campaign_wire import wire_embedding
                wire_embedding(spec, base, staged)
            elif args.stage == "stage1":
                if stage1 is None:
                    from .pact_campaign_probe import stage1
                stage1(spec, base, staged)
            elif args.stage == "replay":
                replay_campaign(spec, base, staged)
            elif args.stage == "solve":
                solve_campaign(spec, base, staged)
            elif args.stage == "rco":
                run_rco_campaign(spec, base, staged, **rco_cli_inputs(args))
            elif args.stage == "join-solve":
                join_solve(spec, base, staged)
            elif args.stage == "report":
                _stage_attr("report_campaign")(spec, base, staged)
            elif args.stage == "compare-variants":
                comparison = _stage_attr("compare_variant_frontiers")(spec["variants"], base, tier_by_variant=spec.get("tier_by_variant"))
                write(staged, "variant_frontier_comparison.json", codec.encoded(comparison))
            elif args.stage == "package":
                from . import shipcard
                from .pact_campaign_package import package_campaign
                package_campaign(spec, base, staged, shipcard=shipcard)
            elif args.stage == "price":
                price(spec, base, staged)
            elif args.stage == "export-arm" and spec.get("lane") == "pqx":
                from .pqx_export import export_pqx_arm
                export_pqx_arm(spec, base, staged)
            elif args.stage == "export-arm":
                from .pact_campaign_offload import export_arm
                _stage_attr("export_plan")(spec, base, staged)
                export_arm(spec, base, staged, cached_producer=_cached_producer_tree(spec))
            elif args.stage == "export-plan":
                _stage_attr("export_plan")(spec, base, staged)
            elif args.stage == "body-source":
                _stage_attr("body_source")(spec, base, staged)
            elif args.stage == "body-view":
                from .pact_campaign_offload import body_view
                body_view(spec, base, staged)
            elif args.stage == "arm-view":
                _stage_attr("arm_view")(spec, base, staged)
            elif args.stage == "plan":
                _stage_attr("build_campaign_plan")(spec, base, staged)
            else:
                _stage_attr("select")(spec, base, staged)
            if output.exists() or output.is_symlink():
                raise ValueError(f"output exists at {output}")
            parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                staged.rename(output)
                try:
                    os.fsync(parent_fd)
                    if args.stage in ("capture-hessians", "capture-mtp-hessians"):
                        from .tessera_calibration_cache import open_hessian_reference
                        with open_hessian_reference(output.resolve() / "hessian_capture.references.json"):
                            pass
                except BaseException:
                    output.rename(staged)
                    os.fsync(parent_fd)
                    raise
            finally:
                os.close(parent_fd)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, MemoryError) as exc:
        parser.exit(RESOURCE_EXIT if resource_refusal(exc) else 2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
