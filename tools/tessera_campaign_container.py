"""Run an admitted campaign quantum in its declared rootless Podman container.

The native Flux job owns placement and its CPU allocation. This adapter
authenticates that admission, maps the sealed checkout and explicit data
mounts into one owned container, and cleans up only the container it created.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time

import runpy

# Authenticate before importing PQ: its initializer needs the producer stack,
# which the small host interpreter deliberately does not install (#601).
_runtime_identity = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "prismaquant/container_runtime_identity.py"))
# The spec contract planners import too: stdlib-only package knowledge, loaded
# by path for the same host-side reason as the identity helper above.
_spec_contract = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "prismaquant/campaign_container_spec.py"))
SAFE_PATH_ENV = _spec_contract["SAFE_PATH_ENV"]
CHECKOUT_COMMIT_ENV = _spec_contract["CHECKOUT_COMMIT_ENV"]
canonical_absolute = _spec_contract["canonical_absolute"]
BOUNDED_CAPTURE_ENV = _spec_contract["BOUNDED_CAPTURE_ENV"]
GPU_RUNTIME_FLAGS = _spec_contract["GPU_RUNTIME_FLAGS"]
DEFAULT_GPU_RUNTIME = _spec_contract["DEFAULT_GPU_RUNTIME"]
container_memory_budget_gb = _spec_contract["container_memory_budget_gb"]
validate_container = _spec_contract["validate_container"]
PACT_KERNEL_CACHE_TARGET = _spec_contract["PACT_KERNEL_CACHE_TARGET"]
PACT_KERNEL_CACHE_ENV = _spec_contract["PACT_KERNEL_CACHE_ENV"]
TESSERA_LOAD_BUILT_TARGET = _spec_contract["TESSERA_LOAD_BUILT_TARGET"]
TESSERA_LOAD_BUILT_ENV = _spec_contract["TESSERA_LOAD_BUILT_ENV"]
TESSERA_BUILT_SHA256_ENV = _spec_contract["TESSERA_BUILT_SHA256_ENV"]
NATIVE_LIBRARY_RECORD_ENV = _spec_contract["NATIVE_LIBRARY_RECORD_ENV"]
NATIVE_LIBRARY_RECORD_SUBDIR = _spec_contract["NATIVE_LIBRARY_RECORD_SUBDIR"]

from tools.tessera_campaign_namespace import (
    establish_namespace_temporaries, namespace_adapter_request,
    refuse_path_symlinks as _refuse_scratch_symlinks,
    validate_namespace_request,
)


#: The owner's rapid-iteration switch (Rob, 2026-09-19): when the submitting
#: environment holds ``PRISMAQUANT_DEV_MODE=1``, the provenance gates inside
#: the container -- the joint pass's source-proof, prepared-digest and
#: checkpoint-lineage gates -- stamp and record instead of refusing. The
#: submitter seals it into the spec env it hands this launcher, which is exactly
#: how ``PRISMAQUANT_LAYER_READ_THREADS`` travels. The launcher itself neither
#: requires nor interprets the value; the gates in ``prismaquant.dev_mode`` do.
#: The name is held together with ``prismaquant.dev_mode.DEV_MODE_ENV`` by
#: ``tests/test_dev_mode_provenance_gates.py``.
DEV_MODE_ENV = "PRISMAQUANT_DEV_MODE"


#: The native staged-input names (``staged_launch.launch`` exports the same five). The
#: manifest is immutable and published offline; the adapter forwards only what a
#: ``retained_shared_phase`` manifest can honestly cross into a container.
STAGED_ENV = _spec_contract["LAUNCHER_STAGED_ENV"]
STAGED_MANIFEST_ENV, STAGED_SHA_ENV, STAGED_READ_SHA_ENV, STAGED_READ_PATH_ENV, STAGED_TIERS_ENV = STAGED_ENV


def _declared_target(mounts, path: PurePosixPath, label: str) -> PurePosixPath:
    """The container path one host path appears at, through a declared mount."""
    for mount in mounts:
        source = PurePosixPath(mount["source"])
        if path == source or source in path.parents:
            return PurePosixPath(mount["target"]) / path.relative_to(source)
    raise RuntimeError(
        f"the staged {label} {path} is not inside any declared container mount, so the "
        "reader inside could not open it; declare a mount covering it")


def staged_input_environment(spec: dict, environ) -> "tuple[dict, list[dict]]":
    """The immutable staged manifest this container reads, and the mount it needs.

    Empty when the launcher bound no manifest. Otherwise all five names must be
    present, the manifest must load against its digest, and its lifetime must be
    ``retained_shared_phase``: a host-local cache descriptor cannot cross the
    container boundary, and that descriptor transfer is an unbuilt unit 4D
    obligation, never an implicit fallback. The manifest and read-contract paths
    must sit inside declared mounts; the phase namespace is bound read-only at its
    own path because the manifest names its objects by absolute path.
    """
    if not environ.get(STAGED_MANIFEST_ENV):
        return {}, []
    missing = [name for name in STAGED_ENV if not environ.get(name)]
    if missing:
        raise RuntimeError("the launcher holds a partial staged-input binding "
                           f"(missing {', '.join(missing)}); refusing rather than guessing")
    if environ[STAGED_TIERS_ENV] != "ssd":
        raise RuntimeError("staged inputs are admitted from the ssd tier only")
    from prismaquant.staged_manifest import load_staged_manifest
    manifest = load_staged_manifest(environ[STAGED_MANIFEST_ENV], environ[STAGED_SHA_ENV])
    if manifest.read_contract_sha256 != environ[STAGED_READ_SHA_ENV]:
        raise RuntimeError("the read contract digest differs from the staged manifest")
    life = manifest.lifetime
    if life["mode"] != "retained_shared_phase":
        raise RuntimeError(
            "a host_local_cache staged manifest cannot cross the container boundary: its "
            "pins are descriptors of the owning process, and unit 4D has not built a descriptor "
            "transfer; use a retained_shared_phase manifest")
    mounts = spec["container"].get("mounts", [])
    env = {STAGED_MANIFEST_ENV: str(_declared_target(mounts, PurePosixPath(environ[STAGED_MANIFEST_ENV]), "manifest")),
           STAGED_SHA_ENV: environ[STAGED_SHA_ENV], STAGED_READ_SHA_ENV: environ[STAGED_READ_SHA_ENV],
           STAGED_READ_PATH_ENV: str(_declared_target(mounts, PurePosixPath(environ[STAGED_READ_PATH_ENV]), "read contract")),
           STAGED_TIERS_ENV: "ssd"}
    namespace = PurePosixPath(life["namespace"])
    covering = [m for m in mounts if PurePosixPath(m["target"]) == namespace or PurePosixPath(m["target"]) in namespace.parents]
    if not covering:
        return env, [{"source": str(namespace), "target": str(namespace), "readonly": True}]
    nearest = max(covering, key=lambda m: len(PurePosixPath(m["target"]).parts))
    translated = PurePosixPath(nearest["source"]) / namespace.relative_to(nearest["target"])
    if translated != namespace or not nearest.get("readonly", False):
        raise RuntimeError("the staged phase namespace must be covered by a readonly identity mount or none")
    return env, []


COTANGENT_SCRATCH_ENV = ("PRISMAQUANT_STAGE_B_COTANGENT_ROOT",
                         "PRISMAQUANT_STAGE_B_COTANGENT_MAX_BYTES")

#: The Stage B one-pass replay spill (PQ #994); the names
#: ``prismaquant.joint_replay_spill.SPILL_ENV`` reads.
STAGE_B_SPILL_ENV = ("PRISMAQUANT_STAGE_B_SPILL_ROOT",
                     "PRISMAQUANT_STAGE_B_SPILL_MAX_BYTES")


def cotangent_scratch_environment(spec: dict, environ) -> dict:
    """Forward only an explicitly sealed, identity-mounted local workspace."""
    return _bounded_local_environment(spec, environ, COTANGENT_SCRATCH_ENV,
                                      "cotangent scratch")


def stage_b_spill_environment(spec: dict, environ) -> dict:
    """Forward the Stage B replay spill through a writable identity bind.

    Declared exactly like the cotangent scratch. The root must also not be
    under ``/mnt/shared``: the spill is local-NVMe scratch, never NFS and
    never the ZFS pool behind it. The process refuses any other non-local
    filesystem when it opens the scratch.
    """
    forwarded = _bounded_local_environment(spec, environ, STAGE_B_SPILL_ENV,
                                           "Stage B spill")
    root = forwarded.get(STAGE_B_SPILL_ENV[0])
    if root is not None and PurePosixPath("/mnt/shared") in PurePosixPath(root).parents:
        raise RuntimeError("Stage B spill root must not be under /mnt/shared")
    return forwarded


#: Every bounded-local scratch kind a campaign container may write on the
#: executing box's disk. A kind added here is validated and forwarded by the
#: same call (``local_scratch_environment``).
#: The produced spool is not listed: its root and bound live in the launch-bound declaration.
CONTAINER_CACHE_SCRATCH_ENV = (
    "PRISMAQUANT_CONTAINER_CACHE_ROOT", "PRISMAQUANT_CONTAINER_CACHE_MAX_BYTES")


def container_cache_scratch_environment(spec: dict, environ) -> dict:
    """Validate an explicitly priced compilation-cache root, not its lifetime."""
    names = CONTAINER_CACHE_SCRATCH_ENV
    if not any(name in environ or name in spec.get("env", {}) for name in names):
        return {}
    maximum = environ.get(names[1])
    if (not isinstance(maximum, str) or re.fullmatch(r"[0-9]+", maximum) is None
            or int(maximum) <= 0):
        raise RuntimeError("container cache needs a sealed positive byte ceiling")
    root = canonical_absolute(environ.get(names[0]))
    if root is not None:
        cache = PurePosixPath(root)
        for other_names, _ in LOCAL_SCRATCH_KINDS:
            other = environ.get(other_names[0])
            if other_names == names or canonical_absolute(other) is None:
                continue
            path = PurePosixPath(other)
            if cache == path or cache in path.parents or path in cache.parents:
                raise RuntimeError("container cache root must be disjoint from other scratch")
    declared = _bounded_local_environment(spec, environ, names, "container cache")
    _refuse_scratch_symlinks(declared[names[0]])
    return declared


LOCAL_SCRATCH_KINDS = (
    (COTANGENT_SCRATCH_ENV, cotangent_scratch_environment),
    (STAGE_B_SPILL_ENV, stage_b_spill_environment),
    (CONTAINER_CACHE_SCRATCH_ENV, container_cache_scratch_environment),
)

#: The scratch tier list. A Stage B spill tries each ``rdma`` tier of it before its declared root
#: (``prismaquant.joint_replay_spill.spill_homes``).
SCRATCH_TIERS_ENV = _spec_contract["SCRATCH_TIERS_ENV"]


def stage_b_spill_tiers_environment(spec: dict, environ) -> dict:
    """Forward the scratch tier list that a declared Stage B spill reads.

    Only the ``rdma`` tiers are homes of the spill. Each one is bound as the spill root is: a canonical root, a
    positive ``max_bytes`` and a writable identity bind with no mount below it. Each one is also apart from the
    Tessera pins, this checkout and each other scratch root, holds the source of no read-only mount, and has no
    symlink in its path. An ``rdma`` tier can be under ``/mnt/shared``, below a read-only bind of it: the
    process accepts only an NFS mount over RDMA there when it opens the scratch. Without a declared spill the
    list is not checked here: a PACT stage checks its own (``campaign_container_spec.validate_pact_mounts``).
    """
    declared, tiers = spec.get("env", {}), environ.get(SCRATCH_TIERS_ENV)
    if (not (environ.get(STAGE_B_SPILL_ENV[0]) or declared.get(STAGE_B_SPILL_ENV[0]))
            or tiers is None and SCRATCH_TIERS_ENV not in declared):
        return {}
    if tiers is None or declared.get(SCRATCH_TIERS_ENV, tiers) != tiers:
        raise RuntimeError("Stage B scratch tiers spec disagrees with the sealed launch")
    try:
        homes = [(tier["path"], tier["max_bytes"]) for tier in json.loads(tiers) if tier.get("rdma")]
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError("Stage B scratch tiers must be a JSON list of objects, and an rdma tier declares "
                           "path and max_bytes") from exc
    apart = [_spec_contract["TESSERA_PINS_ROOT"], Path(__file__).resolve().parents[1],
             *(Path(environ[names[0]]) for names, _ in LOCAL_SCRATCH_KINDS if canonical_absolute(environ.get(names[0])))]
    inputs = [place for mount in spec["container"].get("mounts", []) if mount.get("readonly")
              for place in (Path(mount["source"]), Path(mount["source"]).resolve())]
    for path, max_bytes in homes:
        # The rule of a bounded scratch root. A tier has no variable of its own, so the spec env is empty here.
        sealed = {"root": str(path), "bound": str(max_bytes) if type(max_bytes) is int else ""}
        _bounded_local_environment({**spec, "env": {}}, sealed, tuple(sealed), "Stage B rdma tier")
        _refuse_scratch_symlinks(path)
        if (any(_spec_contract["mount_paths_overlap"](Path(path), place) for place in apart)
                or any(place.is_relative_to(path) for place in inputs)):
            raise RuntimeError("Stage B rdma tier overlaps the Tessera pins, the checkout, other scratch or the "
                               "source of a read-only mount")
    return {SCRATCH_TIERS_ENV: tiers}


def local_scratch_environment(spec: dict, environ) -> dict:
    """Every declared bounded-local scratch kind's root and byte ceiling.

    Each kind in :data:`LOCAL_SCRATCH_KINDS` is validated by its own
    function, so a root without a sealed positive byte ceiling is refused
    here, as it is at launch. With no scratch declared this is ``{}``.
    Nothing prices scratch bytes at placement: the roots are operator
    provisioned and each ceiling is enforced where the scratch is opened.
    """

    forwarded: dict = {}
    roots = []
    for names, environment in LOCAL_SCRATCH_KINDS:
        declared = environment(spec, environ)
        if declared:
            forwarded.update(declared)
            roots.append(declared[names[0]])
    if len(set(roots)) != len(roots):
        raise RuntimeError(
            "two bounded-local scratch kinds name the same root; each needs "
            "its own root so each ceiling bounds its own bytes")
    return {**forwarded, **stage_b_spill_tiers_environment(spec, environ)}


def local_scratch_request_environment(spec: dict) -> dict:
    """Project sealed spec declarations into the row's explicit environment.

    Unlike payload forwarding, the row never consults the coordinator's
    environment. Keep preflight and row construction on this same path.
    """
    return local_scratch_environment(spec, spec.get("env", {}))


def _forwarded_local_scratch_environment(spec: dict, environ) -> dict:
    """Forward every registered scratch kind's root and ceiling."""
    return local_scratch_environment(spec, environ)


#: The container's write caches and PrismaQuant's temp parent, each with the
#: subdirectory it gets under a declared scratch root (PQ #1072, #1014 item f).
#: Left unset, each one lands in the container's writable overlay, which is
#: bounded by nothing and invisible to the declared scratch ceilings.
CONTAINER_CACHE_ENV = (
    ("HF_HOME", "hf"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("XDG_CACHE_HOME", "xdg"),
    ("PRISMAQUANT_TMPDIR", "tmp"),
)
#: The directory under the scratch root that holds the caches.
CONTAINER_CACHE_DIRNAME = "container-cache"
#: Container paths that are always the overlay, whatever the spec mounts.
_OVERLAY_TEMP_ROOTS = (PurePosixPath("/tmp"), PurePosixPath("/var/tmp"))


def _on_writable_mount(spec: dict, value: str) -> bool:
    path = PurePosixPath(value)
    if any(path == root or root in path.parents for root in _OVERLAY_TEMP_ROOTS):
        return False
    covering = [mount for mount in spec.get("container", {}).get("mounts", [])
                if (PurePosixPath(mount["target"]) == path
                    or PurePosixPath(mount["target"]) in path.parents)]
    if not covering:
        return False
    nearest = max(covering, key=lambda item: len(PurePosixPath(item["target"]).parts))
    return not nearest.get("readonly", False)


def container_cache_environment(spec: dict, scratch: dict) -> "tuple[dict, list[str]]":
    """Default cache roots under the declared scratch, and the overlay pins.

    ``scratch`` is the forwarded bounded-local environment
    (:func:`local_scratch_environment` or the per-kind calls). For legacy
    declarations without a separate compilation-cache pair, each variable
    left unset gets ``<root>/container-cache/<subdir>``. That root is the
    first declared legacy kind: cotangent scratch, then Stage B spill. It sits on a writable
    identity bind, which the kind's own check has already required.

    A variable the spec sets keeps its value, so the default never overrides
    a declaration. The second return value names each variable the spec
    points at ``/tmp``, ``/var/tmp`` or a path that no writable mount
    covers, that is, the overlay. The launcher only lists them in its
    preamble; the joint dispatcher's spec check refuses them unless the spec
    names an ``overlay_cache_reason`` (PQ #1129).

    An explicit compilation-cache pair instead selects its own charged root.
    Four cache variables must stay there; TMPDIR must explicitly name another
    charged workspace. This declaration reserves bytes, not a filesystem quota
    or durable cleanup. Without it, the legacy defaults below are unchanged.
    """

    declared = spec.get("env", {}) if isinstance(spec, dict) else {}
    pinned = [name for name, _ in CONTAINER_CACHE_ENV
              if isinstance(declared.get(name), str)
              and not _on_writable_mount(spec, declared[name])]
    cache_root = scratch.get(CONTAINER_CACHE_SCRATCH_ENV[0])
    if cache_root:
        cache = PurePosixPath(cache_root)
        defaults = {}
        for name, subdir in CONTAINER_CACHE_ENV:
            if name == "PRISMAQUANT_TMPDIR":
                value = canonical_absolute(declared.get(name))
                if value is None:
                    raise RuntimeError("TMPDIR needs an explicit separate charged workspace")
                workspaces = [PurePosixPath(scratch[names[0]])
                              for names, _ in LOCAL_SCRATCH_KINDS
                              if names != CONTAINER_CACHE_SCRATCH_ENV
                              and scratch.get(names[0])]
                path = PurePosixPath(value)
                if (not _on_writable_mount(spec, value)
                        or path == cache or cache in path.parents
                        or not any(path == root or root in path.parents
                                   for root in workspaces)):
                    raise RuntimeError("TMPDIR needs an explicit separate charged workspace")
            else:
                value = canonical_absolute(declared.get(name, str(cache / subdir)))
                if value is None:
                    raise RuntimeError(f"{name} must stay within the charged cache root")
                path = PurePosixPath(value)
                if (not _on_writable_mount(spec, value)
                        or not (path == cache or cache in path.parents)):
                    raise RuntimeError(f"{name} must stay within the charged cache root")
                if name not in declared:
                    defaults[name] = value
            _refuse_scratch_symlinks(value)
        return defaults, []
    root = next((scratch[names[0]] for names, _ in LOCAL_SCRATCH_KINDS
                 if scratch.get(names[0])), None)
    if root is None:
        return {}, pinned
    base = PurePosixPath(root) / CONTAINER_CACHE_DIRNAME
    defaults = {name: str(base / subdir) for name, subdir in CONTAINER_CACHE_ENV
                if name not in declared}
    return defaults, pinned


def _bounded_local_environment(spec, environ, names, label):
    declared = spec.get("env", {})
    if not any(environ.get(name) or declared.get(name) for name in names):
        return {}
    root, maximum = (environ.get(name) for name in names)
    if canonical_absolute(root) is None or root in ("/", "/mnt/shared"):
        raise RuntimeError(f"{label} needs a sealed canonical absolute root")
    if not isinstance(maximum, str) or not maximum.isdecimal() or int(maximum) <= 0:
        raise RuntimeError(f"{label} needs a sealed positive byte ceiling")
    for name, value in zip(names, (root, maximum)):
        if name in declared and declared[name] != value:
            raise RuntimeError(f"{label} spec disagrees with the sealed launch")
    path = PurePosixPath(root)
    candidates = [mount for mount in spec["container"].get("mounts", [])
                  if (PurePosixPath(mount["target"]) == path
                      or PurePosixPath(mount["target"]) in path.parents)]
    if not candidates:
        raise RuntimeError(f"{label} requires an explicit writable identity bind")
    mount = max(candidates, key=lambda item: len(PurePosixPath(item["target"]).parts))
    translated = PurePosixPath(mount["source"]) / path.relative_to(mount["target"])
    if str(translated) != root or mount.get("readonly", False):
        raise RuntimeError(f"{label} requires an explicit writable identity bind")
    # A nested bind can replace individual payload groups after the root
    # check. Refuse it rather than sealing ambiguous source-host paths.
    if any(path in PurePosixPath(mount["target"]).parents
           for mount in spec["container"].get("mounts", [])):
        raise RuntimeError(f"{label} cannot contain nested container mounts")
    return dict(zip(names, (root, maximum)))


def host_path(container_path: str, *, cwd: str, mounts: list) -> "Path | None":
    """The host path the container engine binds behind one absolute container path.

    The sealed checkout is bound at ``/workspace``; every other visible path
    comes from a declared mount. The longest matching target wins, so a
    ``/producer/src`` entry resolves through a ``/producer`` mount.
    """

    target = PurePosixPath(container_path)
    if not target.is_absolute():
        return None
    best: "tuple[int, Path] | None" = None
    candidates = [(PurePosixPath("/workspace"), Path(cwd))]
    candidates += [(PurePosixPath(mount["target"]), Path(mount["source"]))
                   for mount in mounts]
    for prefix, source in candidates:
        if target != prefix and prefix not in target.parents:
            continue
        remainder = target.parts[len(prefix.parts):]
        if best is None or len(prefix.parts) > best[0]:
            best = (len(prefix.parts), source.joinpath(*remainder))
    return None if best is None else best[1]


def import_search_roots(spec: dict, *, cwd: str, safe_path: bool) -> list:
    """The host directories the launched ``python -m`` searches, in order.

    ``sys.path[0]`` is the working directory unless safe-path mode is active;
    the ``PYTHONPATH`` entries follow it. An empty or relative entry means the
    working directory, which is why safe-path mode alone does not decide the
    question: a ``.`` written into ``PYTHONPATH`` reaches the same tree.
    Entries that name nothing this launcher can see are dropped, since Python
    would find no package there either.
    """

    mounts = spec.get("container", {}).get("mounts", [])
    entries = [] if safe_path else [""]
    raw = spec.get("env", {}).get("PYTHONPATH", "")
    entries += [entry for entry in raw.split(":")] if raw else []
    roots = []
    for entry in entries:
        resolved = (Path(cwd) if entry in ("", ".")
                    else host_path(entry, cwd=cwd, mounts=mounts))
        if resolved is not None:
            roots.append((entry, resolved))
    return roots


def _source_package(root: Path) -> bool:
    """The supported source-package candidate at one mounted search entry."""
    return (root / "prismaquant" / "__init__.py").is_file()


def _native_import_candidates(directory: Path, stem: str) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir()
                  if path.name == stem + ".so"
                  or (path.name.startswith(stem + ".") and path.name.endswith(".so")))


def _package_root(roots: list, *, refuse_shadows: bool = False) -> tuple[str, Path] | None:
    for entry, root in roots:
        if refuse_shadows:
            # Reject native initializers without checking the container ABI.
            try:
                package = root / "prismaquant"
                native_initializers = _native_import_candidates(package, "__init__")
                candidates = [(path, "ambiguous native initializer")
                              for path in native_initializers]
                if not _source_package(root):
                    candidates += [(package / "__init__.pyc", "sourceless package shadow"),
                                   (root / "prismaquant.py", "source module shadow"),
                                   (root / "prismaquant.pyc", "sourceless module shadow")]
                    candidates += [(path, "ambiguous native module shadow")
                                   for path in _native_import_candidates(root, "prismaquant")]
                for path, reason in candidates:
                    if path.is_file():
                        raise RuntimeError(f"namespace guarded imports {reason}: {path}")
            except OSError as exc:
                raise RuntimeError(f"namespace guarded imports cannot inspect root: {root}") from exc
        if _source_package(root):
            return entry, root
    return None


def guarded_import_root(spec: dict, *, cwd: str,
                        require_checkout: bool = False) -> tuple[str, Path] | None:
    """Replay safe-path imports; opt-in ownership requires known checkout resolution."""
    roots = import_search_roots(spec, cwd=cwd, safe_path=True)
    guarded = _package_root(roots, refuse_shadows=require_checkout)
    if require_checkout:
        if guarded is None or guarded[1].resolve() != Path(cwd).resolve():
            raise RuntimeError("namespace guarded imports do not resolve to the executed checkout")
        known_entries = {entry for entry, _ in roots}
        for entry in spec.get("env", {}).get("PYTHONPATH", "").split(":"):
            if entry not in known_entries:
                raise RuntimeError("namespace guarded imports have an unknown earlier root")
            if entry == guarded[0]:
                break
    return guarded


def pinned_source_root(spec: dict, *, cwd: str) -> "tuple[str | None, Path, bool]":
    """The PrismaQuant tree this launch is expected to run, and how it was chosen.

    Returns the entry that declared it, its host path, and whether it was
    defaulted. A declared tree is the first ``PYTHONPATH`` entry that names a
    mount the spec declares and that holds a PrismaQuant package;
    ``/workspace`` is the sealed checkout, not a declared mount, so an entry
    resolving into it is not a candidate.

    When no declared mount holds a PrismaQuant package there is nothing for
    the sealed checkout to shadow, so the checkout is the tree to run and is
    returned with ``pinned_by_default`` set. Every container ``PYTHONPATH``
    recorded in this repository has that shape: the 2026-09-08 census
    invocations name ``/workspace`` and then Tessera source trees, which hold
    no ``prismaquant`` package. Refusing them would refuse the launch shape
    the campaign actually uses.
    """

    mounts = spec.get("container", {}).get("mounts", [])
    workspace = PurePosixPath("/workspace")
    raw = spec.get("env", {}).get("PYTHONPATH", "")
    for entry in raw.split(":") if raw else []:
        target = PurePosixPath(entry)
        if not target.is_absolute() or target == workspace or workspace in target.parents:
            continue
        root = host_path(entry, cwd=cwd, mounts=mounts)
        if root is not None and _source_package(root):
            return entry, root, False
    return None, Path(cwd), True


def verify_pinned_import(spec: dict, *, cwd: str) -> dict:
    """Refuse a launch whose import would resolve outside the pinned mount.

    111 completed rows of ``extension-r1024-02`` executed the sealed checkout
    rather than the pinned tree, because ``python -m`` puts the working
    directory ahead of every ``PYTHONPATH`` entry and the working directory
    carries its own ``prismaquant`` package (#519). The guard the launcher now
    sets removes that entry; this replays the interpreter's search rules over
    the launched environment and working directory and compares what would be
    imported against the pinned mount, byte for byte, using the same package
    digest the row stamps as ``prismaquant_source_sha256``.

    The launcher runs before the container, so these digests are a prediction
    from the launched environment, not an observation of the executed process.
    The row's own stamped digest remains the observation, and the two agreeing
    is what closes the loop.

    The refusal is narrow on purpose. It fires when a declared mount holds a
    PrismaQuant package and the import resolves to something else, which is
    #519 exactly: the reseal named a tree and the row ran another. It does not
    fire when no declared mount holds a PrismaQuant package, because nothing
    is being shadowed -- the sealed checkout is the only PrismaQuant there is,
    and its digest already enters the action key. That case is not silent: the
    receipt names the checkout as ``pinned_source_root`` and sets
    ``pinned_by_default``, so a reader or a later gate can tell a defaulted
    root from a declared one and catch an operator who meant to pin a tree and
    mistyped the path. The launcher states the fact and does not guess intent.

    The question only arises for a launch that can import PrismaQuant at all.
    When the guarded search reaches no package, the guard has already removed
    the working directory from the search, so there is no tree to shadow and
    nothing pinned to compare against; the launch proceeds and the receipt
    records that nothing was pinned. One route stays outside the replay either
    way: a ``PYTHONPATH`` entry that exists only inside the image, such as a
    pip-installed package under ``dist-packages``, maps to no declared mount,
    and the row's stamped digest is what catches that after the fact.
    """

    guarded = guarded_import_root(spec, cwd=cwd)
    unguarded = _package_root(import_search_roots(spec, cwd=cwd, safe_path=False))
    shadow_sha = (None if unguarded is None
                  else _runtime_identity["prismaquant_source_sha256"](unguarded[1] / "prismaquant"))
    if guarded is None:
        return {"pinned_source_entry": None, "pinned_source_root": None,
                "pinned_source_sha256": None,
                "pinned_by_default": False,
                "import_resolution_source_sha256": None,
                "import_resolution_root": None,
                "working_directory_source_sha256": shadow_sha,
                "safe_path_guard_is_load_bearing": shadow_sha is not None}
    entry, pinned, by_default = pinned_source_root(spec, cwd=cwd)
    pinned_sha = _runtime_identity["prismaquant_source_sha256"](pinned / "prismaquant")
    resolved_sha = _runtime_identity["prismaquant_source_sha256"](guarded[1] / "prismaquant")
    if resolved_sha != pinned_sha:
        raise RuntimeError(
            "the launched environment imports PrismaQuant from "
            f"{guarded[1]} ({resolved_sha}), not from the pinned mount "
            f"{entry} -> {pinned} ({pinned_sha}); a PYTHONPATH entry ahead of "
            "the pinned mount reaches another tree, and safe-path mode does "
            "not remove it")
    return {"pinned_source_entry": entry, "pinned_source_root": str(pinned),
            "pinned_source_sha256": pinned_sha,
            "pinned_by_default": by_default,
            "import_resolution_source_sha256": resolved_sha,
            "import_resolution_root": str(guarded[1]),
            "working_directory_source_sha256": shadow_sha,
            "safe_path_guard_is_load_bearing": shadow_sha != pinned_sha}


PODMAN = "/usr/bin/podman"
ADMISSION_SCHEMA = "prismaquant.campaign_container_admission.v1"
EXECUTION_SCHEMA = "prismaquant.campaign_container_execution.v1"
#: Exit codes owned by this adapter. A payload's own return code passes through;
#: these name a clean payload whose container cleanup failed, and a container
#: that could not be created or inspected.
EXIT_CLEANUP_FAILED = 91
EXIT_CREATE_FAILED = 92
INTERRUPTED_CLEANUP_BUDGET_S = 4.0
NORMAL_CLEANUP_BUDGET_S = 45.0
NORMAL_RM_RESERVE_S = 35.0
NORMAL_RM_STEP_S = 15.0
NORMAL_EXISTS_RESERVE_S = 2.0
_TRANSIENT_RM = ("state removing", 'state "removing"', "is removing", "being removed",
                 "device or resource busy", "no such container", "already been removed", "already removed")
#: The only ambient names this adapter reads. Nothing else crosses from the
#: launching process into the container; a spec's own ``env`` is application data.
AMBIENT_SETTINGS = ("FLUX_JOB_ID", "OUT", "TMPDIR", "PACT_CONTAINER_RECORD_DIR",
                    "FLUX_JOB_NNODES", "FLUX_TASK_RANK", "FLUX_TASK_LOCAL_ID", "FLUX_JOB_SIZE", *STAGED_ENV,
                    *COTANGENT_SCRATCH_ENV, *STAGE_B_SPILL_ENV,
                    *CONTAINER_CACHE_SCRATCH_ENV, SCRATCH_TIERS_ENV)
_CID = re.compile(r"[0-9a-f]{64}")


def native_admission(environ) -> dict:
    """Authenticate the running native job; refuse any launch outside one.

    The saved launch, original jobspec, event log, cgroup scope and R allocation
    are checked by ``native_results.execution_context`` (through
    ``flux_jobs.verify_current_job``). Nothing here is read from a PB context.
    """
    job_id, out = environ.get("FLUX_JOB_ID"), environ.get("OUT")
    if not job_id or not out:
        raise RuntimeError("a container launch requires an admitted native job "
                           "(FLUX_JOB_ID and OUT); an unadmitted launch is refused")
    if os.environ.get("FLUX_JOB_ID") != job_id or os.environ.get("OUT") != out:
        raise RuntimeError("the launch environment differs from the running native job")
    from prismaquant import native_results
    context = native_results.execution_context()
    from prismaquant.digests import bytes_sha256hex
    raw = (Path(context["record_dir"]) / "launch.json").read_bytes()
    if bytes_sha256hex(raw) != context["launch_sha256"]:
        raise RuntimeError("the saved native launch changed during admission")
    saved_profile = json.loads(raw)["profile"]
    resources = context["resources"]
    directory = Path(out)
    allocation = {}
    if (nodes := resources.get("nodes", 1)) > 1:
        from prismaquant.staged_manifest import decode_document, read_document
        # verify_current_job authenticated and retained this job's R. Placement order can differ.
        active = decode_document(read_document(directory / "active-allocation.json", 16 << 20)[0])
        hosts = native_results.flux_jobs.allocation_hosts(active["execution"])
        host = socket.gethostname().split(".")[0]
        directory /= host
        if (len(hosts) != nodes or set(hosts) != set(resources["placement"].removeprefix("host:").split(","))
                or host not in hosts or environ.get("PACT_CONTAINER_RECORD_DIR") != str(directory)
                or directory.is_symlink() or not directory.is_dir()):
            raise RuntimeError("container directory or hosts differ from the native allocation")
        allocation["hosts"] = tuple(hosts)
    return {"schema": ADMISSION_SCHEMA, "job_id": context["job_id"],
            "launch_sha256": context["launch_sha256"], "source": context["source"],
            "record_dir": str(directory), **allocation,
            "affinity": sorted(os.sched_getaffinity(0)),
            "cores": resources["cores"], "memory_gib": resources["memory_gib"],
            "gpus": resources["gpus"], "walltime_s": resources["walltime_s"],
            "profile": {key: saved_profile[key]
                        for key in ("profile", "config_sha256", "r_sha256")}}


def _require_admission(admission: dict) -> None:
    fields = {"schema", "job_id", "launch_sha256", "source", "record_dir", "affinity",
              "cores", "memory_gib", "gpus", "walltime_s", "profile"}
    if (not isinstance(admission, dict) or set(admission) - {"hosts"} != fields
            or admission["schema"] != ADMISSION_SCHEMA
            or not isinstance(admission["affinity"], list) or not admission["affinity"]
            or any(type(cpu) is not int or cpu < 0 for cpu in admission["affinity"])
            or admission["affinity"] != sorted(set(admission["affinity"]))):
        raise RuntimeError("container admission is missing or malformed")


def _rocm_visibility(environ):
    masks = {key: environ[key] for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES") if key in environ}
    indices = set(masks.values())
    if "CUDA_VISIBLE_DEVICES" in environ:
        indices.add(environ["CUDA_VISIBLE_DEVICES"])
    if len(indices) != 1 or not re.fullmatch("[0-9]+", index := indices.pop()):
        raise RuntimeError("ROCm requires one consistent native GPU visibility index")
    return masks or {"HIP_VISIBLE_DEVICES": index}


def gpu_attachment(admission: dict, environ, producer_platform=None) -> tuple:
    """Whether to attach a GPU, decided by the native admission.

    A CPU admission withholds every device. The native visibility mask selects one GPU.
    """
    _require_admission(admission)
    if producer_platform is not None:
        grant = admission["gpus"]
        expected = 1
        if producer_platform == "aarch64-cuda" and "FLUX_GPU_SHARES" in environ:
            # The Flux shell saves the virtual IDs before it maps them to one CUDA device.
            if environ["FLUX_GPU_SHARES"] not in ("0,1,2,3", "0-3"):
                raise RuntimeError("CUDA producer requires all native GPU shares")
            expected = 4
        if (type(grant) is not int or grant != expected
                or os.uname().machine != producer_platform.split("-")[0]):
            raise RuntimeError("worker architecture or native GPU grant differs from the producer platform")
        if producer_platform == "x86_64-rocm":
            if not Path("/dev/kfd").is_char_device() or not Path("/dev/dri").is_dir():
                raise RuntimeError("ROCm producer requires /dev/kfd and /dev/dri")
            _rocm_visibility(environ)
            return True, "/dev/kfd"
    if admission["gpus"] == 0:
        return False, "native admission reserved no GPU"
    index = environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch("[0-9]+", index):
        raise RuntimeError("a GPU admission needs exactly one CUDA_VISIBLE_DEVICES index")
    return True, f"nvidia.com/gpu={index}"


_NETWORK_FS_TYPES = frozenset(("nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "ceph", "glusterfs", "lustre"))
_PACT_LOCAL_CACHE_ROOTS = ("/var/tmp", "/tmp")


def _filesystem_type_for_path(path: Path) -> str | None:
    resolved = path.resolve()
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return None
    best_len = -1
    best_fs = None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = Path(parts[1].replace("\040", " "))
        try:
            resolved.relative_to(mount_point)
        except ValueError:
            continue
        depth = len(mount_point.parts)
        if depth >= best_len:
            best_len = depth
            best_fs = parts[2]
    return best_fs


def _select_pact_local_cache_parent() -> str:
    for candidate in _PACT_LOCAL_CACHE_ROOTS:
        if not (os.path.isdir(candidate) and os.access(candidate, os.W_OK | os.X_OK)):
            continue
        fs_type = _filesystem_type_for_path(Path(candidate))
        if fs_type is None or fs_type in _NETWORK_FS_TYPES:
            continue
        return candidate
    raise RuntimeError("no verified writable local non-network directory available for PACT kernel cache")


def _prepare_pact_kernel_cache(spec: dict, command: list[str]) -> Path | None:
    if not _spec_contract["pact_container_stage"](spec, command):
        return None
    parent = _select_pact_local_cache_parent()
    root = Path(tempfile.mkdtemp(prefix="pq-pact-cache-", dir=parent))
    try:
        os.chmod(root, 0o700)
        for _key, subdir in PACT_KERNEL_CACHE_ENV:
            (root / subdir).mkdir(parents=True, exist_ok=True)
        if spec.get("tessera_built") is not None:
            (root / NATIVE_LIBRARY_RECORD_SUBDIR).mkdir(parents=True, exist_ok=True)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def _container_never_created(create_started: bool, record: dict, cidfile: Path) -> bool:
    if not create_started:
        return True
    rc = record.get("creation_returncode")
    return type(rc) is int and rc > 0 and record.get("cid") is None and not cidfile.exists()


def _chmod_tree_writable(root: Path) -> None:
    if root.exists():
        os.chmod(root, 0o700)
        for cur, dirs, files in os.walk(root):
            cur_p = Path(cur)
            os.chmod(cur_p, 0o700)
            for name in dirs:
                os.chmod(cur_p / name, 0o700)
            for name in files:
                os.chmod(cur_p / name, 0o600)


def _prepare_pact_built_bank(spec: dict, command: list[str], cwd: str) -> Path | None:
    """Copy and single-read verify a pinned TESSERA_LOAD_BUILT bank into a private sibling directory (#5973)."""
    _spec_contract["pact_container_lane"](spec)
    stage = _spec_contract["pact_container_stage"](spec, command)
    built = spec.get("tessera_built")
    if not stage or built is None:
        return None
    if not isinstance(built, dict) or set(built) != {"path", "build_json_sha256"}:
        raise RuntimeError("tessera_built must declare path and build_json_sha256 only")
    expected = _spec_contract["pinned_tessera_mount"](Path(cwd), stage)
    pin = json.loads((Path(cwd) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
    expectations = _spec_contract["_contract_built_expectations"](Path(expected["source"]), spec["container"]["image"], pin)
    required_names = _spec_contract["_pinned_built_extension_names"](Path(cwd))
    parent = _select_pact_local_cache_parent()
    root = Path(tempfile.mkdtemp(prefix="pq-pact-built-", dir=parent))
    try:
        os.chmod(root, 0o700)
        _spec_contract["stage_verified_built_extensions"](
            stage, built["path"], built["build_json_sha256"], root,
            required_names=required_names, **expectations,
        )
    except BaseException:
        _chmod_tree_writable(root)
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def _cleanup_pact_built_bank(built_dir: Path | None, record: dict) -> None:
    if built_dir is None:
        return
    if not record.get("removed", False):
        record["cleanup_errors"].append(
            f"pact-built-bank: retained {built_dir} because container removal was not confirmed"
        )
        return
    try:
        _chmod_tree_writable(built_dir)
        shutil.rmtree(built_dir)
    except OSError as exc:
        record["cleanup_errors"].append(f"pact-built-bank: {exc}")


def _cleanup_pact_kernel_cache(cache_dir: Path | None, record: dict) -> None:
    if cache_dir is None:
        return
    if not record.get("removed", False):
        record["cleanup_errors"].append(
            f"pact-kernel-cache: retained {cache_dir} because container removal was not confirmed"
        )
        return
    try:
        shutil.rmtree(cache_dir)
    except OSError as exc:
        record["cleanup_errors"].append(f"pact-kernel-cache: {exc}")


_RENDEZVOUS = ("master_addr", "master_port", "rank", "world_size", "local_rank")
_FABRIC_ENV = {"NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "GLOO_SOCKET_IFNAME", "UCX_NET_DEVICES"}
_IB = Path("/dev/infiniband")


def _serving_network(spec, stage, admission, environ):
    """Authorize one external launcher rank per Flux host. Never copy ambient tuning."""
    if ("network" in spec or "rdma_devices" in spec
            or spec.get("env", {}).keys() & (_FABRIC_ENV | {key.upper() for key in _RENDEZVOUS})):
        raise RuntimeError("network settings require a distributed serving declaration")
    if "distributed" not in spec:
        return {}, ()
    config = spec["distributed"]
    required = {"ep_size", "nodes", "hosts", *_RENDEZVOUS}
    if (stage not in _spec_contract["PACT_SERVING_STAGES"] or type(admission["gpus"]) is not int or admission["gpus"] < 1
            or not isinstance(config, dict) or not required <= config.keys() <= required | {"env", "rdma_devices"}):
        raise RuntimeError("distributed networking requires an admitted serving stage")

    def clean(value):
        return isinstance(value, str) and value.isprintable() and re.fullmatch(r"\S+", value)

    nodes, hosts, rank = config["nodes"], config["hosts"], config["rank"]
    if (any(type(config[k]) is not int for k in ("ep_size", "nodes", "master_port", "rank", "world_size", "local_rank"))
            or nodes <= 1 or not 1 <= config["ep_size"] <= nodes == config["world_size"] or nodes % config["ep_size"]
            or not 0 <= rank < nodes or config["local_rank"] != 0 or not 1024 <= config["master_port"] <= 65535
            or not clean(config["master_addr"])):
        raise RuntimeError("invalid distributed serving dimensions or rendezvous")
    if (not isinstance(hosts, (list, tuple)) or len(hosts) != nodes or not all(map(clean, hosts))
            or len(set(hosts)) != nodes or tuple(hosts) != admission.get("hosts")
            or hosts[rank] != socket.gethostname().split(".")[0]
            or environ.get("FLUX_JOB_NNODES") != str(nodes) or environ.get("FLUX_TASK_RANK") != str(rank)
            or environ.get("FLUX_JOB_SIZE", str(nodes)) != str(nodes)
            or environ.get("FLUX_TASK_LOCAL_ID", str(config["local_rank"])) != str(config["local_rank"])):
        raise RuntimeError("distributed serving hosts or rank differ from the Flux allocation")
    tuning = config.get("env", {})
    if not isinstance(tuning, dict) or not tuning.keys() <= _FABRIC_ENV or not all(map(clean, tuning.values())):
        raise RuntimeError("invalid distributed serving environment")
    devices = config.get("rdma_devices", [])
    if not isinstance(devices, list):
        raise RuntimeError("rdma_devices must be a list")
    for name in devices:
        if canonical_absolute(name) is None:
            raise RuntimeError("invalid RDMA device path")
        path = Path(name)
        if not (path == _IB and path.is_dir() or path.parent == _IB and path.is_char_device()) or path.resolve() != path:
            raise RuntimeError("missing or unapproved RDMA device")
    return tuning | {key.upper(): str(config[key]) for key in _RENDEZVOUS}, devices


def podman_command(spec: dict, command: list[str], *, cwd: str, image_id: str,
                   admission: dict, cidfile, content_sha256=None, environ=None,
                   bounded=False, checkout_commit=None, pact_kernel_cache_dir=None,
                   pact_built_bank_dir=None) -> list[str]:
    validate_container(spec, bounded=bounded)
    environ = environ if environ is not None else {}
    attached, device = gpu_attachment(admission, environ, spec.get("producer_platform"))
    stage = _spec_contract["pact_container_stage"](spec, command)
    network_env, devices = _serving_network(spec, stage, admission, environ)
    budget_gb = container_memory_budget_gb(spec)
    if budget_gb is not None and budget_gb > admission["memory_gib"]:
        raise RuntimeError(
            f"the container memory cap {budget_gb:g} GiB exceeds the admitted "
            f"{admission['memory_gib']} GiB; refusing rather than running a larger cap than was reserved")
    argv = [PODMAN, "create", "--pull=never", "--cidfile", str(cidfile),
            "--cgroups=disabled", "--network=host" if network_env else "--network=none", "--env-host=false",
            *(f"--device={path}" for path in devices),
            "--cpuset-cpus", ",".join(map(str, admission["affinity"])),
            "--entrypoint", "", "--workdir", "/workspace"]
    device_env = {}
    if device == "/dev/kfd":
        argv += ["--device=/dev/kfd", "--device=/dev/dri", "--group-add", str(Path(device).stat().st_gid)]
        device_env = {"TMPDIR": "/tmp", **_rocm_visibility(environ)}
    elif attached:
        argv += ["--device", device]
    if os.uname().machine == "aarch64":
        argv += ["--userns=keep-id", "--user=1000:1000"]
    else:
        argv += ["--user=0:0"]
    workspace = dict(source=cwd, target="/workspace", readonly=True)
    if stage and "checkout_mount" not in spec:
        raise RuntimeError("PACT campaign requires the admitted checkout mount")
    if "checkout_mount" in spec:
        source = admission["source"]
        if (source["checkout"] != cwd or spec["checkout_mount"] != dict(workspace, commit=source["commit"])
                or not stage and spec.get("env", {}).get("PYTHONPATH") != workspace["target"]):
            raise RuntimeError("checkout mount or PYTHONPATH differs from the admitted source")
        workspace = spec["checkout_mount"]
    staged_env, staged_mounts = staged_input_environment(spec, environ)
    mounts = [*spec["container"].get("mounts", []), *staged_mounts]
    pact_cache_env = {}
    if stage:
        staged_bank = None
        if spec.get("tessera_built") is not None:
            if pact_kernel_cache_dir is None:
                raise RuntimeError(
                    f"{TESSERA_LOAD_BUILT_ENV} requires a writable PACT kernel cache for {NATIVE_LIBRARY_RECORD_ENV}"
                )
            if pact_built_bank_dir is None:
                raise RuntimeError(f"{TESSERA_LOAD_BUILT_ENV} requires a private staged read-only bank snapshot")
            staged_bank = Path(pact_built_bank_dir).resolve(strict=True)
        _spec_contract["validate_pact_mounts"](spec, stage, mounts, Path(cwd), staged_built_dir=staged_bank)
        if staged_bank is not None:
            cache_resolved = Path(pact_kernel_cache_dir).resolve()
            if (_spec_contract["mount_paths_overlap"](cache_resolved, Path(spec["tessera_built"]["path"]).resolve())
                    or _spec_contract["mount_paths_overlap"](cache_resolved, staged_bank)):
                raise RuntimeError(f"{NATIVE_LIBRARY_RECORD_ENV} must lie outside the built extension bank")
            mounts = [
                (dict(m, source=str(staged_bank), readonly=True) if m["target"] == str(TESSERA_LOAD_BUILT_TARGET) else m)
                for m in mounts
            ]
        if pact_kernel_cache_dir is not None:
            mounts = [*mounts, dict(source=str(pact_kernel_cache_dir),
                                    target=str(PACT_KERNEL_CACHE_TARGET), readonly=False)]
            pact_cache_env = {key: str(PACT_KERNEL_CACHE_TARGET / subdir)
                              for key, subdir in PACT_KERNEL_CACHE_ENV}
            if spec.get("tessera_built") is not None:
                pact_cache_env[NATIVE_LIBRARY_RECORD_ENV] = str(PACT_KERNEL_CACHE_TARGET / NATIVE_LIBRARY_RECORD_SUBDIR)
                pact_cache_env[TESSERA_BUILT_SHA256_ENV] = spec["tessera_built"]["build_json_sha256"]
            if stage in ("stage1", "capture-hessians"):
                pact_cache_env.update(TMPDIR=str(PACT_KERNEL_CACHE_TARGET), PYTHONDONTWRITEBYTECODE="1")
                command = [command[0], "-B", *command[1:]]
    for mount in [workspace, *mounts]:
        value = f"type=bind,src={mount['source']},dst={mount['target']}"
        if mount.get("readonly", False):
            value += ",readonly"
        argv += ["--mount", value]
    bounded_defaults = BOUNDED_CAPTURE_ENV if bounded else {}
    scratch = _forwarded_local_scratch_environment(spec, environ)
    cache_defaults, _pinned = container_cache_environment(spec, scratch)
    publication = {key: environ[key] for key in ("FLUX_JOB_ID", "OUT") if key in environ}
    forwarded = {SAFE_PATH_ENV: "1", **cache_defaults, **pact_cache_env, **spec.get("env", {}),
                 **bounded_defaults, **staged_env, **scratch, **publication, **device_env, **network_env}
    if stage == "wire-shard":
        forwarded[_spec_contract["PRODUCER_IMAGE_ENV"]] = spec["container"]["image"]
    for key, value in sorted(forwarded.items()):
        argv += ["--env", f"{key}={value}"]
    if content_sha256 is not None:
        argv += ["--env", "PRISMAQUANT_CONTAINER_CONTENT_SHA256=" + content_sha256]
    if checkout_commit is not None:
        argv += ["--env", f"{CHECKOUT_COMMIT_ENV}={checkout_commit}"]
    return [*argv, image_id, *command]


def _save_record(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(record, indent=1) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _cleanup_container(record: dict, stop_seconds: int = 2, attached=None,
                       cleanup_budget_seconds: float | None = None) -> None:
    """Use one pass within the Flux kill grace. Allow slow removal after normal exit."""
    interrupted = record.get("interrupted_signal") is not None
    default = INTERRUPTED_CLEANUP_BUDGET_S if interrupted else NORMAL_CLEANUP_BUDGET_S
    budget = default if cleanup_budget_seconds is None else cleanup_budget_seconds
    if type(budget) not in (int, float) or not 0 < budget < float("inf"):
        raise ValueError("cleanup_budget_seconds must be positive and finite")
    deadline = time.monotonic() + budget
    scale = min(1.0, budget / default)
    rm_reserve = (1.5 if interrupted else NORMAL_RM_RESERVE_S) * scale
    exists_reserve = (0.5 if interrupted else NORMAL_EXISTS_RESERVE_S) * scale
    errors = record["cleanup_errors"]
    try:
        if attached is not None and attached.poll() is None:
            attached.kill()
            attached.wait(timeout=0.4 * scale)
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"attach: {exc}")
    path = Path(record["cidfile"])
    record["removed"] = False
    try:
        if path.is_symlink():
            raise ValueError("owned cidfile replaced by symlink")
        cid = path.read_text().strip() if path.exists() else record.get("cid")
        if cid is None:
            raise ValueError("container creation scope unknown: no captured CID")
        if _CID.fullmatch(cid) is None:
            raise ValueError("invalid captured CID")
        if record.get("cid") not in (None, cid):
            raise ValueError("owned cidfile replaced")
        record["cid"] = cid
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        return

    def invoke(*args, reserve=0.0, limit=budget):
        try:
            remaining = deadline - time.monotonic() - reserve
            if remaining <= 0:
                raise TimeoutError("cleanup deadline reached")
            done = subprocess.run([PODMAN, *args, cid], capture_output=True, text=True,
                                  timeout=min(remaining, limit))
            return done.returncode, (done.stderr or "").strip()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return None, exc

    pending = []

    def still_present():
        rc, detail = invoke("container", "exists")
        record["removed"] = rc == 1
        if rc != 1:
            pending.append(f"container: {detail}" if rc is None else f"container absence unconfirmed (exit {rc})")
        return rc == 0

    rc, detail = invoke("stop", "--time", str(stop_seconds), reserve=rm_reserve,
                        limit=budget if interrupted else max(stop_seconds + 3.0, 10.0))
    if rc != 0:
        errors.append(f"stop: {detail}")
    sleep = getattr(time, "sleep", None)
    backoff = 0.25
    while True:
        rc, detail = invoke("rm", "--force", reserve=exists_reserve,
                            limit=budget if interrupted else NORMAL_RM_STEP_S)
        retry = not interrupted and (
            rc == 0 or isinstance(detail, subprocess.TimeoutExpired)
            or (rc is not None and any(message in detail.lower() for message in _TRANSIENT_RM))
        )
        if rc != 0:
            (pending if retry else errors).append(f"rm: {detail}")
        if not still_present() or not retry:
            break
        # Podman can finish the unlink after the client times out. Check before another rm.
        before = time.monotonic()
        delay = min(backoff, deadline - before - exists_reserve)
        if delay <= 0 or sleep is None:
            break
        sleep(delay)
        backoff = min(2.0, backoff * 2)
        if not still_present() or not before < time.monotonic() < deadline - exists_reserve:
            break
    if not record["removed"]:
        errors.extend(pending)


def run_owned_container(spec: dict, command: list[str], *, cwd: str, image_id: str,
                        content_sha256, admission: dict, record_dir, environ,
                        bounded=False, checkout_commit=None, image=None) -> int:
    """Create, run and reap one container owned by captured CID (the G01 controls)."""
    _require_admission(admission)
    record_dir = Path(record_dir)
    if "hosts" in admission and record_dir != Path(admission["record_dir"]):
        raise RuntimeError("container record directory differs from the per-host admission")
    cidfile, path = record_dir / "container.cid", record_dir / "container.json"
    if path.exists() or path.is_symlink() or cidfile.exists() or cidfile.is_symlink():
        raise RuntimeError("container record already exists; refusing to reuse an owned handle")
    image = image or {}
    record = {"schema": EXECUTION_SCHEMA, "job_id": admission["job_id"],
              "launch_sha256": admission["launch_sha256"], "source": admission["source"],
              "image": {"Id": image_id, "Architecture": image.get("Architecture"),
                        "Os": image.get("Os"), "content_sha256": content_sha256},
              "cidfile": str(cidfile), "cid": None, "affinity": admission["affinity"],
              "memory_gib": admission["memory_gib"], "gpus": admission["gpus"],
              "creation_returncode": None, "inspection": None, "returncode": None,
              "interrupted_signal": None, "cleanup_errors": [], "removed": False}
    _save_record(path, record)  # the cidfile handle is registered before the first create

    class Interrupted(BaseException):
        pass

    def interrupt(signum, frame):
        record["interrupted_signal"] = signum
        raise Interrupted

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    attached = None
    pact_cache_dir = None
    pact_built_dir = None
    create_started = False
    code = EXIT_CREATE_FAILED
    try:
        pact_cache_dir = _prepare_pact_kernel_cache(spec, command)
        if pact_cache_dir is not None:
            record["pact_kernel_cache_dir"] = str(pact_cache_dir)
        pact_built_dir = _prepare_pact_built_bank(spec, command, cwd)
        if pact_built_dir is not None:
            record["pact_built_bank_dir"] = str(pact_built_dir)
        argv = podman_command(spec, command, cwd=cwd, image_id=image_id, admission=admission,
                              cidfile=cidfile, content_sha256=content_sha256, environ=environ,
                              bounded=bounded, checkout_commit=checkout_commit,
                              pact_kernel_cache_dir=pact_cache_dir,
                              pact_built_bank_dir=pact_built_dir)
        if "distributed" in spec:
            record.update(network="host", **spec["distributed"])
            _save_record(path, record)
        create_started = True
        made = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        record["creation_returncode"] = made.returncode
        (record_dir / "container.create.stdout").write_text(made.stdout)
        (record_dir / "container.create.stderr").write_text(made.stderr)
        if made.returncode:
            raise RuntimeError("rootless container create failed: " + made.stderr.strip())
        cid = cidfile.read_text().strip()
        if _CID.fullmatch(cid) is None:
            raise RuntimeError("create returned no captured CID")
        record["cid"] = cid
        inspected = subprocess.run([PODMAN, "inspect", cid], capture_output=True, text=True, timeout=30)
        if inspected.returncode:
            raise RuntimeError("created container inspect failed")
        actual, = json.loads(inspected.stdout)
        host = actual["HostConfig"]
        record["inspection"] = {"Id": actual["Id"], "Image": actual["Image"],
                                "CpusetCpus": host["CpusetCpus"],
                                "Devices": host.get("Devices") or []}
        if host.get("NetworkMode", "none") != record.get("network", "none"):
            raise RuntimeError("actual container network differs from admission")
        allowed = record.get("rdma_devices", ())
        for entry in record["inspection"]["Devices"]:
            name = entry.get("PathOnHost") if isinstance(entry, dict) else None
            if (canonical_absolute(name) is None or entry.get("PathInContainer") != name
                    or not (name in allowed or str(_IB) in allowed and Path(name).parent == _IB)):
                raise RuntimeError("actual container devices differ from admission")
        if (actual["Id"] != cid
                or actual["Image"].removeprefix("sha256:") != image_id.removeprefix("sha256:")
                or host["CpusetCpus"] != ",".join(map(str, admission["affinity"]))):
            raise RuntimeError("actual container id, image or cpuset differs from admission")
        if spec.get("producer_platform") == "x86_64-rocm":
            record["inspection"]["GroupAdd"] = host.get("GroupAdd")
            if record["inspection"]["GroupAdd"] != [argv[argv.index("--group-add") + 1]]:
                raise RuntimeError("actual container group differs from the ROCm producer grant")
        _save_record(path, record)
        attached = subprocess.Popen([PODMAN, "start", "--attach", cid])
        record["returncode"] = attached.wait()
        code = record["returncode"]
    except Interrupted:
        code = 128 + record["interrupted_signal"]
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        record["cleanup_errors"].append("launch: " + str(exc))
        code = EXIT_CREATE_FAILED
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if record["cid"] is not None or cidfile.exists():
                _cleanup_container(record, 1 if record["interrupted_signal"] else 2, attached)
            elif _container_never_created(create_started, record, cidfile):
                record["removed"] = True  # nothing was ever created
            else:
                record["cleanup_errors"].append("container creation scope unknown: missing CID after create")
        except (OSError, subprocess.SubprocessError) as exc:
            record["cleanup_errors"].append(str(exc))
        finally:
            _cleanup_pact_kernel_cache(pact_cache_dir, record)
            _cleanup_pact_built_bank(pact_built_dir, record)
            _save_record(path, record)
            from prismaquant.digests import bytes_sha256hex
            digest = bytes_sha256hex(path.read_bytes())
            print(f"campaign container evidence {path} sha256={digest}", flush=True)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    clean = record["removed"] and not [e for e in record["cleanup_errors"] if not e.startswith("launch: ")]
    if code == 0 and not clean:
        return EXIT_CLEANUP_FAILED
    return code


def checkout_commit(cwd: str) -> str | None:
    """The commit of the git checkout at ``cwd``, or None when it is not one.

    Read on the host, where git exists, for a container that has none. A
    checkout whose tracked ``prismaquant/`` bytes differ from HEAD is refused:
    the variable this value is handed over as also disables the joint pass's
    own exactness check, so the launcher is where that check now happens, and
    a commit the package bytes do not match must not be stamped on a checkpoint.
    Untracked files are not part of a commit and are not compared here; the
    package digest the pass stamps (``prismaquant_source_sha256``) covers them.
    """
    root = Path(cwd)
    if not (root / ".git").exists():
        return None

    def _git(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, timeout=60)
        if done.returncode != 0:
            raise RuntimeError(
                f"the working directory {root} has a .git entry but git cannot read "
                f"it ({' '.join(args)}: {done.stderr.strip() or done.returncode})")
        return done.stdout.strip()

    commit = _git("rev-parse", "HEAD").lower()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise RuntimeError(f"the working directory {root} resolves to no commit: {commit!r}")
    changed = _git("status", "--porcelain", "--untracked-files=no", "--", "prismaquant")
    if changed:
        raise RuntimeError(
            f"the working directory {root} is at {commit} but its tracked prismaquant/ "
            f"files differ from that commit; commit them before launching:\n{changed}")
    return commit


def inspect_or_load(container, *, producer_platform=None):
    requested = container["image"]
    found = subprocess.run([PODMAN, "image", "inspect", requested], capture_output=True, text=True)
    if found.returncode:
        bound = container.get("archive")
        if bound is None:
            raise RuntimeError("declared container image is unavailable: " + found.stderr)
        from prismaquant.digests import file_sha256hex
        if file_sha256hex(bound["path"]) != bound["sha256"]:
            raise RuntimeError("declared image archive bytes changed")
        subprocess.run([PODMAN, "load", "--input", bound["path"]], check=True)
        found = subprocess.run([PODMAN, "image", "inspect", requested], capture_output=True, text=True, check=True)
    rows = json.loads(found.stdout)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise RuntimeError("the container engine returned no unique image inspection")
    if producer_platform is not None:
        _runtime_identity["require_producer_image"](rows[0], requested, producer_platform)
    image_id = rows[0].get("Id")
    if isinstance(image_id, str):
        rows[0]["Id"] = "sha256:" + image_id.removeprefix("sha256:")
    return rows


def validate_namespace_launch(spec: dict, command: list[str], *, cwd: str, environ) -> str | None:
    """Opt-in ownership refusal before image inspection or campaign entry."""
    if "namespace_binding" not in spec:
        if "namespace_profile" in spec:
            raise RuntimeError("namespace profile requires bound published ownership")
        return None
    row = namespace_adapter_request(spec, command, environ)
    commit = checkout_commit(cwd)
    if commit is None:
        raise RuntimeError("namespace requires a committed executed checkout")
    validate_namespace_request(row, executed_commit=commit)
    # The legacy helper checks package bytes only. Namespace ownership is over
    # the full source, including this adapter and the preparation contract.
    try:
        changed = subprocess.run(["git", "-C", cwd, "status", "--porcelain",
                                  "--untracked-files=normal"],
                                 capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("namespace cannot inspect executed source") from exc
    if changed.returncode != 0 or changed.stdout.strip():
        raise RuntimeError("namespace full executed source differs from its commit")
    guarded_import_root(spec, cwd=cwd, require_checkout=True)
    establish_namespace_temporaries(row)
    return commit


def require_namespace_native_profile(spec: dict, admission: dict) -> None:
    """A namespace row's sealed native profile must be the one that admitted this job."""
    binding = spec.get("namespace_binding")
    if binding is not None and binding["provenance"]["native_profile"] != admission["profile"]:
        raise RuntimeError("namespace native profile differs from the admitting launch")


def stage2_l3(affinity, cpu_root=Path("/sys/devices/system/cpu")):
    """Read the last-level cache shared by the CPUs in a Spark Stage 2 grant."""
    clusters = set()
    for cpu in affinity:
        cache = cpu_root / f"cpu{cpu}" / "cache"
        shared, = [entry / "shared_cpu_list" for entry in cache.glob("index*")
                   if (entry / "level").read_text().strip() == "3"]
        clusters.add(shared.read_text().strip())
    if len(clusters) != 1:
        raise RuntimeError(f"Spark Stage 2 requires one L3 cluster, got {sorted(clusters)} for {affinity}")
    return clusters.pop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--cpu-only", action="store_true",
                        help="accepted for old callers; native admission decides the device")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec)
    forwarded_env = spec.get("env") if isinstance(spec.get("env"), dict) else {}
    bounded = all(name in forwarded_env for name in BOUNDED_CAPTURE_ENV)
    validate_container(spec, bounded=bounded)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a container command is required")
    admission = native_admission(os.environ)
    namespace_commit = validate_namespace_launch(spec, command, cwd=str(Path.cwd()), environ=os.environ)
    require_namespace_native_profile(spec, admission)
    if spec.get("pact_stage") == "stage2":
        print(json.dumps({"stage2_l3": stage2_l3(admission["affinity"]), "affinity": admission["affinity"]}), flush=True)
    requested = spec["container"]["image"]
    if spec.get("pact_stage") == "wire-shard":
        inspected = inspect_or_load(spec["container"], producer_platform=spec.get("producer_platform", "aarch64-cuda"))
    else:
        inspected = inspect_or_load(spec["container"])
    if not isinstance(inspected, list) or len(inspected) != 1 or not isinstance(inspected[0], dict):
        raise RuntimeError("the container engine returned no unique image inspection")
    image_id = inspected[0].get("Id")
    if not isinstance(image_id, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None:
        raise RuntimeError("the container engine returned no immutable image ID")
    content_digest = _runtime_identity["image_content_sha256"](inspected[0])
    declared = spec["container"].get("content_sha256")
    if declared is not None and declared != content_digest:
        raise RuntimeError(f"container image content differs for {requested!r}: "
                           f"expected {declared}, observed {content_digest}")
    with_gpu, gpu_reason = gpu_attachment(admission, os.environ, spec.get("producer_platform"))
    imports = verify_pinned_import(spec, cwd=str(Path.cwd()))
    commit = namespace_commit if namespace_commit is not None else checkout_commit(str(Path.cwd()))
    print(json.dumps({"schema": "prismaquant.tessera_campaign_container.v1",
                      "requested_image": requested, "image_id": image_id,
                      "image_content_sha256": content_digest,
                      "declared_content_sha256": declared,
                      "uid": os.getuid(), "gid": os.getgid(),
                      "gpu_attached": with_gpu, "gpu_decision": gpu_reason,
                      "checkout_commit": commit,
                      "overlay_pinned_caches": container_cache_environment(
                          spec, _forwarded_local_scratch_environment(spec, os.environ))[1],
                      **imports}), flush=True)
    return run_owned_container(spec, command, cwd=str(Path.cwd()), image_id=image_id,
                               content_sha256=content_digest, admission=admission,
                               record_dir=admission["record_dir"], environ=os.environ,
                               bounded=bounded, checkout_commit=commit, image=inspected[0])


if __name__ == "__main__":
    raise SystemExit(main())
