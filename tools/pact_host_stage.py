"""Run a host PACT stage on the provisioned Tessera producer tree.

The container launcher checks the mounted tree before a container stage
starts. A host stage has no container, and importing PrismaQuant imports
Tessera, so this standard-library step checks the tree first. It then runs
the stage with only the checkout and that tree on the import path, and with
no bytecode writes.
"""
import json
import os
from pathlib import Path
import platform
import runpy
import socket
import sys

CHECKOUT = Path(__file__).resolve().parents[1]
_spec = runpy.run_path(str(CHECKOUT / "prismaquant/campaign_container_spec.py"))


def host_stage_command(stage, operands, *, environ, executable):
    """Return the stage command and its environment, or refuse."""
    if stage == "run" and operands[:1] == ["--python-map"]:
        host = socket.gethostname().split(".")[0]
        executable = _spec["worker_python"](json.loads(operands[1]), host, platform.machine())
        if not Path(executable).is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"execution.python is not executable on {host}: {executable}")
        operands = operands[2:]
    probe = operands[:1] == ["--check-worker"] and operands[1:] in ([], ["host"], ["container"])
    worker = stage == "run" and (probe or len(operands) == 5 and operands[0] == "--worker")
    if not (worker or stage in _spec["PACT_HOST_STAGES"] and len(operands) == 2):
        raise SystemExit(f"usage: python -I -B {Path(__file__).name} (export-arm|wire-embedding) SPEC OUTPUT | run --worker ... | run --check-worker")
    if "PACT_IMAGE_DIGEST" in environ:
        raise SystemExit("a launcher image digest names a container stage, not a host stage")
    # All host imports need the full producer tree used by export-arm.
    tree = _spec["pinned_tessera_mount"](CHECKOUT, "export-arm")["source"]
    # Native solver and Rayon threads use the CPUs that Flux admitted, unless the caller sets them.
    try:
        threads = str(max(1, len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        threads = str(os.cpu_count() or 1)
    env = {"PACT_SOLVE_THREADS": threads, "RAYON_NUM_THREADS": threads} | dict(
        environ, PYTHONPATH=f"{CHECKOUT}{os.pathsep}{tree}", PYTHONDONTWRITEBYTECODE="1", **{_spec["SAFE_PATH_ENV"]: "1"})
    if operands[:2] == ["--worker", "g3_harness"]:
        harness = CHECKOUT / "tools/g3job"
        env["G3_PROGRESS_LAUNCH"] = str(harness / "g3_progress_launch.py")
        env["PYTHONPATH"] += os.pathsep + str(harness)  # PYTHONSAFEPATH excludes the script directory.
    if worker:
        if not (Path(tree) / "tessera/__init__.py").is_file():
            raise ValueError("missing pinned Tessera package")
        env["PYTHONNOUSERSITE"] = "1"
    return [executable, "-B", "-m", _spec["PACT_MODULE"], stage, *operands], env


if __name__ == "__main__":
    argv, env = host_stage_command(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:],
                                   environ=os.environ, executable=sys.executable)
    os.execve(argv[0], argv, env)
