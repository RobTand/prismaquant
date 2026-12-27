"""Container caches under the declared local scratch (PQ #1072, #1014 item f).

When a row declares bounded local scratch (PB #911), the launcher binds HF,
Triton, inductor, XDG and PrismaQuant's temp parent under
``<scratch root>/container-cache/`` for each one the spec leaves unset. A spec
value wins. A row with no scratch launches exactly as before. The dispatcher
warned when a spec pinned one of them to ``/tmp``, ``/var/tmp`` or a path no
writable mount covers; it now refuses unless the spec names a reason
(PQ #1129, ``tests/test_overlay_cache_refusal_1129.py``).
"""
from __future__ import annotations

from container_admission import ADMISSION, CIDFILE
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


CACHES = ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
          "XDG_CACHE_HOME", "PRISMAQUANT_TMPDIR")


def _runner():
    return importlib.import_module("prismaquant.pact_campaign_container")


def _spec(env=None, roots=()):
    return {"env": {"OMP_NUM_THREADS": "4", **(env or {})},
            "container": {"image": "qualified:fixed", "mounts": [
                {"source": "/mnt/shared", "target": "/mnt/shared"},
                {"source": "/producer", "target": "/producer", "readonly": True},
                *({"source": root, "target": root} for root in roots)]}}


def _docker_env(declared, environ):
    argv = _runner().podman_command(declared, ["python3"], cwd="/worker/snapshot",
                                    admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved",
                                    environ=environ)
    return dict(argv[i + 1].split("=", 1) for i, value in enumerate(argv[:-1])
                if value == "--env")


def _scratch(names, root, ceiling):
    return {names[0]: root, names[1]: str(ceiling)}


@pytest.mark.parametrize("value,overlay", [
    ("/tmp/x", True), ("/var/tmp/x", True), ("/scratch/unmounted", True),
    ("/producer/cache", True), ("/mnt/shared/cache", False)],
    ids=["tmp", "var-tmp", "unmounted", "readonly-mount", "writable-mount"])
def test_overlay_pins_are_named(value, overlay):
    _defaults, pinned = _runner().container_cache_environment(
        _spec({"TORCHINDUCTOR_CACHE_DIR": value}), {})
    assert pinned == (["TORCHINDUCTOR_CACHE_DIR"] if overlay else [])


def test_no_scratch_launches_exactly_as_before(monkeypatch):
    runner = _runner()
    declared = _spec()
    argv = runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
                                 admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved", environ={})
    monkeypatch.setattr(runner, "CONTAINER_CACHE_ENV", ())
    assert runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
                                 admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved",
                                 environ={}) == argv
    assert not any(part.split("=", 1)[0] in CACHES for part in argv)
