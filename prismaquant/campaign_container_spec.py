"""The container spec a campaign row declares, and the image PB admits it on.

Stdlib-only on purpose. Planners, dispatchers and row builders import it; the
host-side launcher ``tools/tessera_campaign_container.py`` loads this file by
path, as it loads ``container_runtime_identity.py``, so the launcher validates
the same contract without importing ``prismaquant`` before Docker starts
(#601).
"""
from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
import re
import runpy


PACT_PRODUCER_STAGES = frozenset(("capture-hessians", "stage1", "wire-shard", "export-arm"))
PACT_SERVING_STAGES = frozenset(("stage2", "stage4"))
PACT_CAPTURE_STAGES = frozenset(("capture-routes", "capture-hessians", "stage1"))
PACT_CONTAINER_STAGES = PACT_CAPTURE_STAGES | PACT_PRODUCER_STAGES | PACT_SERVING_STAGES
PACT_MODULE = "prismaquant.pact_campaign"
TESSERA_PINS_ROOT = Path("/mnt/shared/tessera-pins")
TESSERA_PRODUCER_TARGET = Path("/tessera-producer")
TESSERA_CONTRACT_TARGET = Path("/run/prismaquant/tessera_runtime_contract.json")
TESSERA_IMAGE_COMMIT = Path("/opt/tessera/commit")
PACT_KERNEL_CACHE_TARGET = Path("/run/prismaquant/kernel-cache")
PACT_KERNEL_CACHE_ENV = (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
)
PACT_PROTECTED_TARGETS = (
    TESSERA_PRODUCER_TARGET, TESSERA_CONTRACT_TARGET, PACT_KERNEL_CACHE_TARGET,
    Path("/usr"), Path("/opt"), Path("/workspace"),
)


def pact_tessera_mount(stage, producer_commit, contract_sha256):
    if not isinstance(producer_commit, str) or not re.fullmatch("[0-9a-f]{40}", producer_commit):
        raise ValueError("the Tessera producer commit must be a full Git SHA")
    src = TESSERA_PINS_ROOT / producer_commit / "src"
    contract = src / "tessera/serving/runtime_contract.json"
    if contract.resolve(strict=True) != contract or not contract.is_file():
        raise ValueError("the Tessera producer contract must be a regular file at the pinned path")
    tree = runpy.run_path(str(Path(__file__).with_name("tessera_producer_tree.py")))
    if tree["file_sha256hex"](contract) != contract_sha256:
        raise ValueError("the mounted contract is not the pinned Tessera contract")
    if stage in PACT_PRODUCER_STAGES and not tree["source_manifest_holds"](src.parent, producer_commit, strict=True):
        raise ValueError("the Tessera producer tree differs from its provisioned manifest")
    source, target = ((src, TESSERA_PRODUCER_TARGET) if stage in PACT_PRODUCER_STAGES
                      else (contract, TESSERA_CONTRACT_TARGET))
    return dict(source=str(source), target=str(target), readonly=True)


#: Stage 1 plane tiers the jobs request declares (``hardware_tiers.scratch_tiers``).
SCRATCH_TIERS_ENV = "PRISMAQUANT_SCRATCH_TIERS"


def pinned_tessera_mount(checkout, stage):
    """The checked Tessera mount for ``stage``, from the checkout's tracked pin."""
    pin = json.loads((Path(checkout) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
    return pact_tessera_mount(stage, pin.get("producer_commit", pin.get("commit")), pin["contract_sha256"])


def pact_container_environment(stage, image, scratch_tiers=None):
    """``scratch_tiers`` is the planner's encoded tier list, passed through unchanged."""
    path = "/workspace"
    if stage in PACT_PRODUCER_STAGES:
        path += f":{TESSERA_PRODUCER_TARGET}"
    env = dict(PYTHONPATH=path, PACT_IMAGE_DIGEST=image.rpartition("@")[2])
    if stage in PACT_CAPTURE_STAGES:
        env["FLA_CACHE_MODE"] = "strict"
    if stage in PACT_SERVING_STAGES:
        env["TESSERA_SERVE_MODE"] = "resident"
    if scratch_tiers is not None:
        env[SCRATCH_TIERS_ENV] = scratch_tiers
    return env


def pact_container_stage(spec, command):
    stage = spec.get("pact_stage")
    if "pact_stage" in spec:
        if (not isinstance(stage, str) or stage not in PACT_CONTAINER_STAGES
                or len(command) != 6 or command[:4] != ["python3", "-m", PACT_MODULE, stage]
                or any(not isinstance(path, str) or not path.strip() or path.startswith("-") or "\x00" in path
                       for path in command[4:])):
            raise RuntimeError("command differs from the declared PACT container stage")
        return stage
    if any(re.fullmatch(r"(?:prismaquant\.|.*/)?pact_campaign(?:\.py|_\w+)?|"
                        r"(?:tools\.|.*/)?pact_runtime_\w+(?:\.py)?", arg) for arg in command):
        raise RuntimeError("PACT command requires a declared PACT container stage")
    return None


def mount_paths_overlap(left, right):
    return left.is_relative_to(right) or right.is_relative_to(left)


def validate_pact_mounts(spec, stage, mounts, checkout):
    image = spec["container"]["image"]
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise RuntimeError("PACT container image must have a digest")
    tiers = (spec.get("env") or {}).get(SCRATCH_TIERS_ENV)
    if spec.get("env") != pact_container_environment(stage, image, tiers):
        raise RuntimeError("PACT container environment or PYTHONPATH differs from the stage")
    for tier in json.loads(tiers or "[]"):
        path = Path(tier["path"])
        # The resolved directory decides: a symlink must not lead into the pool, the pins or the checkout.
        resolved = path.resolve()
        protected = (Path("/mnt/shared"), Path(TESSERA_PINS_ROOT).resolve(), Path(checkout).resolve())
        inputs = [Path(m[side]) if side == "target" else Path(m[side]).resolve()
                  for m in mounts if m.get("readonly") for side in ("source", "target")]
        if (stage != "stage1" or type(tier.get("max_bytes")) is not int or tier["max_bytes"] <= 0
                or any(mount_paths_overlap(place, root) for place in (path, resolved) for root in protected)
                or any(mount_paths_overlap(place, other) for place in (path, resolved) for other in inputs)
                or not any(mount == dict(source=str(path), target=str(path), readonly=False) for mount in mounts)):
            raise RuntimeError("a Stage 1 scratch tier needs a writable identity mount outside /mnt/shared, the pins, "
                               "the checkout and every read-only mount, and a positive max_bytes")
    expected = None
    if stage != "capture-routes":
        expected = pinned_tessera_mount(checkout, stage)
        if expected not in spec["container"].get("mounts", []) or mounts.count(expected) != 1:
            raise RuntimeError("missing read-only pinned Tessera mount")
    for mount in mounts:
        if mount == expected:
            continue
        target = Path(mount["target"])
        source = Path(mount["source"]).resolve()
        if (any(mount_paths_overlap(target, path) for path in PACT_PROTECTED_TARGETS)
                or not mount.get("readonly") and mount_paths_overlap(source, TESSERA_PINS_ROOT)):
            raise RuntimeError("PACT mount overlaps the Tessera source, contract, or image runtime")


#: The native staged-input names the launcher alone supplies (``staged_launch.launch`` exports
#: the same five); a spec naming one is forged or conflicting, never a default.
LAUNCHER_STAGED_ENV = ("PRISMAQUANT_STAGED_MANIFEST", "PRISMAQUANT_STAGED_MANIFEST_SHA256",
                       "PRISMAQUANT_READ_CONTRACT_SHA256", "PRISMAQUANT_READ_CONTRACT_PATH",
                       "PRISMAQUANT_STAGED_ALLOWED_TIERS")


#: Python's safe-path mode, which drops the implicit ``sys.path[0]`` entry that
#: ``python -m`` sets to the working directory.  The container's working
#: directory is the PB sealed checkout, which carries its own ``prismaquant``
#: package, so without this the pinned mount named first in ``PYTHONPATH``
#: never wins and the campaign runs the sealed checkout's code (#519).
SAFE_PATH_ENV = "PYTHONSAFEPATH"


#: The commit the sealed checkout is at, read on the host and handed to the
#: container. The campaign image ships no git binary, and the joint pass binds
#: every unit checkpoint to ``aura_provenance.checkpoint_git_commit()``, which
#: resolves the commit with git unless this variable names it. Inside the
#: container the variable also skips that function's own exactness check
#: (``git diff`` of the declared AURA checkpoint owners against HEAD), so the
#: launcher checks the whole ``prismaquant/`` package here instead, refusing
#: a checkout whose tracked package bytes differ from HEAD.
CHECKOUT_COMMIT_ENV = "PRISMAQUANT_IDENTITY_GIT_COMMIT"


#: The environment a bounded capture row's process must have been started with,
#: per ``prismaquant/autoscale.py``: torch wheels may statically link mimalloc,
#: whose delayed purge otherwise retains completed H/X after every owner is
#: gone, and the release-source-pages policy is the other half of the same
#: bounded phase plan. ``prismaquant.tessera_joint_aura`` calls
#: ``require_bounded_capture_environment`` before metadata intake and device
#: allocation; the joint submission adapter supplies missing names from the
#: plan's qualification-window or retained-execution requirement.
#:
#: Carried here rather than imported from ``prismaquant.autoscale`` because
#: this module stays stdlib-only: the host launcher loads it by path before
#: the qualified container starts (#601). The two constants are held together by
#: ``tests/test_tessera_campaign_container.py``, which imports both and fails if
#: they drift -- a second copy is only a defect when nothing compares them.
#:
#: The launcher SUPPLIES these for a BOUNDED row rather than requiring the spec
#: to restate them, and refuses a bounded spec that declares a different value.
#: A bounded row cannot start without them, and refusing a sealed spec for
#: omitting one would turn a fixable launch into a re-seal. They are the
#: bounded path's environment and nothing else's: a legacy row that declares
#: ``MIMALLOC_PURGE_DELAY=10`` on purpose keeps 10 in the container it starts.
#: The launcher states which contract it is under from the row's own sealed
#: environment (``main``), because that is the only marker the host-side
#: adapter sees -- it is deliberately importable without ``prismaquant``.
BOUNDED_CAPTURE_ENV = {
    "PRISMAQUANT_RELEASE_SOURCE_PAGES": "1",
    "MIMALLOC_PURGE_DELAY": "0",
}


#: How a container reaches the GPU it was admitted for, per GPU runtime.
#:
#: ``--gpus all`` is the NVIDIA container runtime's flag and nothing else's. A
#: WSL2 ROCm box has no amdgpu driver and no NVIDIA runtime: the device is the
#: Windows GPU paravirtualization node ``/dev/dxg`` and the userspace half of
#: the driver lives on the host under ``/usr/lib/wsl/lib``, so a container
#: there needs both and is refused the device by the other flag. The mapping
#: is per runtime rather than per image because it is a property of the box.
GPU_RUNTIME_FLAGS = {
    "nvidia": ("--gpus", "all"),
    "rocm-wsl": ("--device", "/dev/dxg",
                 "--mount", "type=bind,src=/usr/lib/wsl/lib,dst=/usr/lib/wsl/lib,readonly"),
}
DEFAULT_GPU_RUNTIME = "nvidia"


def container_memory_budget_gb(spec: dict) -> float | None:
    """The cgroup memory cap this row runs under, or ``None`` when it declares none.

    A joint row cannot be bounded without one. ``CaptureMemoryGuard`` refuses at
    construction rather than running without a budget ("bounded capture requires
    a finite cgroup memory budget") and holds its physical margin back from this
    cap on every later check, so the cap is what makes the guard exist at all.
    It is NOT the aggregate physical bound: on GB10 the cgroup does not charge
    device memory (measured -- a 16 GiB ``HostConfig.Memory`` container held
    78.87 GiB of model and 6 GiB of KV), so this cap bounds the CPU side and the
    aggregate is ``cap + device envelope + external headroom``, carried by the
    plan's ``aggregate_memory_bytes`` and checked against the box by
    ``memory_management.require_aggregate_budget``.

    TWO FIELDS, TWO MEANINGS. ``cpu_memory_gb`` is this cap: what the container's
    cgroup may charge, which on GB10 is the CPU side. ``box_memory_gb`` is the
    box's total unified capacity. A row's admission demand must fit this capacity.
    A PrismaBuild reservation must cover device residency plus the CPU cap.
    For example, 80 GiB of device residency plus a 34 GiB CPU cap needs 114 GiB.
    Do not use ``box_memory_gb`` as the CPU cap.

    ``box_memory_gb`` remains the fallback so a spec sealed before
    ``cpu_memory_gb`` existed keeps the invocation it was sealed with. A spec
    that declares neither keeps the previous behaviour, which is what every row
    that ran before either field existed relies on.
    """
    raw = spec.get("cpu_memory_gb", spec.get("box_memory_gb"))
    if raw is None:
        return None
    if (isinstance(raw, bool) or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw)) or raw <= 0):
        raise RuntimeError(
            "the container memory cap must be a positive number of GiB when a spec "
            f"declares one, got {raw!r}")
    return float(raw)


def validate_container(spec: dict, *, bounded: bool = False) -> None:
    """Check a container spec, with the bounded-capture env gate opt-in.

    ``bounded`` is the caller stating that this row is a bounded capture row.
    The environment contract below belongs to THAT path -- a legacy row that
    declares ``MIMALLOC_PURGE_DELAY=10`` on purpose is not a bounded capture
    row, and refusing it here would break unrelated work for a rule it does
    not fall under. The dispatch path already knows which it is building and
    passes it.
    """
    container = spec.get("container")
    if not isinstance(container, dict) or set(container) - {"image", "mounts", "content_sha256", "archive", "gpu_runtime"}:
        raise RuntimeError("container must declare image and optional mounts/content_sha256/archive/gpu_runtime only")
    if "gpu_runtime" in container and container["gpu_runtime"] not in GPU_RUNTIME_FLAGS:
        raise RuntimeError(
            "container.gpu_runtime must be one of "
            f"{sorted(GPU_RUNTIME_FLAGS)}; a runtime with no declared flags "
            "would silently start the container without its device")
    image = container.get("image")
    if not isinstance(image, str) or not image or image.startswith("-"):
        raise RuntimeError("container.image must name a Docker image")
    if "content_sha256" in container:
        digest = container["content_sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RuntimeError("container.content_sha256 must be a lowercase SHA256 digest")
    if 'archive' in container:
        bound = container['archive']
        if (not isinstance(bound, dict) or set(bound) != {'path', 'sha256'} or
                not isinstance(bound.get('path'), str) or not bound['path'].startswith('/') or
                str(PurePosixPath(bound['path'])) != bound['path'] or '..' in PurePosixPath(bound['path']).parts or
                not isinstance(bound.get('sha256'), str) or re.fullmatch(r'[0-9a-f]{64}', bound['sha256']) is None or
                'content_sha256' not in container):
            raise RuntimeError('container archive requires canonical path/SHA256 and image content digest')
    mounts = container.get("mounts", [])
    if not isinstance(mounts, list):
        raise RuntimeError("container.mounts must be a list")
    targets = set()
    for mount in mounts:
        if not isinstance(mount, dict) or set(mount) - {"source", "target", "readonly"}:
            raise RuntimeError("container mount must declare source, target and optional readonly")
        for field in ("source", "target"):
            value = mount.get(field)
            if (not isinstance(value, str) or not value.startswith("/")
                    or "," in value or "\x00" in value
                    or str(PurePosixPath(value)) != value or ".." in PurePosixPath(value).parts):
                raise RuntimeError(f"container mount {field} must be a canonical absolute path")
        target = PurePosixPath(mount["target"])
        workspace = PurePosixPath("/workspace")
        if target == workspace or target in workspace.parents or workspace in target.parents:
            raise RuntimeError("container mount cannot hide /workspace sealed source")
        if str(target) in targets:
            raise RuntimeError(f"duplicate container mount target: {target}")
        targets.add(str(target))
        if not isinstance(mount.get("readonly", False), bool):
            raise RuntimeError("container mount readonly must be boolean")
    runtime = container.get("gpu_runtime", DEFAULT_GPU_RUNTIME)
    for flag, value in zip(GPU_RUNTIME_FLAGS[runtime], GPU_RUNTIME_FLAGS[runtime][1:]):
        if flag == "--mount":
            target = value.split("dst=", 1)[1].split(",", 1)[0]
            if target in targets:
                raise RuntimeError(
                    f"container mount target {target} is the one the "
                    f"{runtime} GPU runtime supplies; declaring it twice is a "
                    "duplicate bind Docker refuses at launch")
    env = spec.get("env", {})
    if not isinstance(env, dict) or any(
            not isinstance(k, str) or not k or "=" in k or "\x00" in k
            or not isinstance(v, str) or "\x00" in v for k, v in env.items()):
        raise RuntimeError("container env must map environment names to strings")
    if 'PRISMAQUANT_CONTAINER_CONTENT_SHA256' in env:
        raise RuntimeError('actual container content is supplied by the inspected launcher')
    if SAFE_PATH_ENV in env:
        raise RuntimeError('the import guard is supplied by the launcher, not by a spec')
    if CHECKOUT_COMMIT_ENV in env:
        raise RuntimeError('the checkout commit is supplied by the inspected launcher, not by a spec')
    for name in LAUNCHER_STAGED_ENV:
        if name in env:
            raise RuntimeError(f"the {name} setting is supplied by the launcher, not by a spec")
    for name, expected in BOUNDED_CAPTURE_ENV.items():
        # Declaring it is optional -- the launcher supplies it -- but a spec may
        # not weaken it, and the refusal names the field so a reader of the spec
        # does not have to diff the container's environment to find out.
        if bounded and name in env and env[name] != expected:
            raise RuntimeError(
                f"spec env {name}={env[name]!r} contradicts the bounded capture "
                f"contract ({name}={expected!r}); the launcher would have to "
                "override the spec to run the row, and a bounded row that starts "
                "with the wrong value is refused by the pass before metadata intake")


def admission_image_reference(
    spec: object, *, portable_refusal: type[Exception] = RuntimeError,
) -> str | None:
    """The image reference a launch must admit this spec against, or ``None``.

    One reader for every submission path (the joint dispatcher's stage-A and
    quantum rows, the campaign dispatcher's direct commands and its generated
    manifest rows), so the image a submission declares is the image its own
    launcher spec will inspect, and it comes from the same parsed document
    that is serialized into ``--spec``.

    An explicit ``container_admission_reference`` takes precedence: the
    joint dispatcher's existing portable spelling is ``content:sha256:<hex64>``
    and requires an inspected ``container.content_sha256``. ``portable_refusal``
    preserves that caller's error type; container validation keeps its own.
    This also preserves
    an explicit declaration beside an archive; without an override,
    ``None`` -- declare nothing -- applies in exactly two cases:

    * the spec runs no container at all; and
    * the spec binds a validated ``container.archive``.  The launcher's
      ``inspect_or_load`` verifies the archive's bytes against its declared
      digest, loads it and then checks the inspected content against
      ``container.content_sha256``; that path establishes the image *inside*
      the action, on whichever worker claims it, so a local-presence
      prerequisite would refuse the claim before the loader ever ran and
      strand the load-from-archive route (PrismaBuild #714).  The loader
      remains the responsible party for that spec.

    The spec is validated with :func:`validate_container`, which the launcher
    also runs,
    before anything is read from it, so a malformed archive or container
    refuses here rather than silently skipping the declaration. Without an
    explicit portable reference, a mutable tag is returned as declared -- the
    reference the launcher will
    resolve -- and PrismaBuild's admission refuses it, because a tag is not an
    identity that can be sealed into an action key.
    """
    if not isinstance(spec, dict):
        return None
    container = spec.get("container")
    if container is not None:
        validate_container(spec)
    admission = spec.get("container_admission_reference")
    if admission is not None:
        if (not isinstance(admission, str)
                or re.fullmatch(r"content:sha256:[0-9a-f]{64}", admission) is None
                or not isinstance(container, dict) or "content_sha256" not in container):
            raise portable_refusal("explicit portable image admission requires content SHA and inspected scientific image identity")
        return admission
    if container is None or "archive" in container:
        return None
    return container["image"]
