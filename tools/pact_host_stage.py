"""Run a host PACT stage on the provisioned Tessera producer tree.

The container launcher checks the mounted tree before a container stage
starts. A host stage has no container, and importing PrismaQuant imports
Tessera, so this standard-library step checks the tree first. It then runs
the stage with only the checkout and that tree on the import path, and with
no bytecode writes.
"""
import os
from pathlib import Path
import runpy
import sys

CHECKOUT = Path(__file__).resolve().parents[1]
_spec = runpy.run_path(str(CHECKOUT / "prismaquant/campaign_container_spec.py"))


def host_stage_command(stage, operands, *, environ, executable):
    """Return the stage command and its environment, or refuse."""
    worker = stage == "run" and len(operands) == 5 and operands[0] == "--worker"
    probe = stage == "--check-worker" and not operands
    if not (worker or probe or stage == "export-arm" and len(operands) == 2):
        raise SystemExit(f"usage: python -I -B {Path(__file__).name} export-arm SPEC OUTPUT | run --worker ... | --check-worker")
    if "PACT_IMAGE_DIGEST" in environ:
        raise SystemExit("a launcher image digest names a container stage, not a host stage")
    # All host imports need the full producer tree used by export-arm.
    tree = _spec["pinned_tessera_mount"](CHECKOUT, "export-arm")["source"]
    env = dict(environ, PYTHONPATH=f"{CHECKOUT}{os.pathsep}{tree}", PYTHONDONTWRITEBYTECODE="1",
               **{_spec["SAFE_PATH_ENV"]: "1"})
    if worker or probe:
        if not (Path(tree) / "tessera/__init__.py").is_file():
            raise ValueError("missing pinned Tessera package")
        env["PYTHONNOUSERSITE"] = "1"
    if probe:
        return [executable, "-B", "-c", "from prismaquant import pact_campaign, pact_campaign_reconcile\n"
                "import safetensors.torch, scipy.optimize, sys\nprint(sys.executable)"], env
    return [executable, "-B", "-m", _spec["PACT_MODULE"], stage, *operands], env


if __name__ == "__main__":
    argv, env = host_stage_command(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:],
                                   environ=os.environ, executable=sys.executable)
    os.execve(argv[0], argv, env)
