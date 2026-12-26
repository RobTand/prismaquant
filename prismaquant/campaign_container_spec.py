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
import os
import posixpath
from pathlib import Path, PurePosixPath
import re
import runpy
import stat


PACT_LANES = frozenset(("tessera", "pqx"))
PACT_LANE_ENV = "PACT_LANE"
PACT_HOST_STAGES = frozenset(("wire-embedding", "export-arm"))
PACT_PRODUCER_STAGES = PACT_HOST_STAGES | {"capture-routes", "capture-hessians", "capture-mtp-hessians", "stage1", "wire-shard", "wire-mtp"}
PACT_SERVING_STAGES = frozenset(("stage2", "stage4"))
PACT_CAPTURE_STAGES = frozenset(("capture-routes", "capture-hessians", "capture-mtp-hessians", "stage1"))
PACT_CONTAINER_STAGES = PACT_CAPTURE_STAGES | PACT_PRODUCER_STAGES | PACT_SERVING_STAGES
_wire_producer = runpy.run_path(str(Path(__file__).with_name("wire_producer_contract.py")))
PRODUCER_IMAGE_ENV = _wire_producer["PRODUCER_IMAGE_ENV"]
PACT_MODULE = "prismaquant.pact_campaign"
G3_WORKER_MODULE = "prismaquant.g3_dag_workers"
TESSERA_PINS_ROOT = Path("/mnt/shared/tessera-pins")
TESSERA_PRODUCER_TARGET = _wire_producer["TESSERA_PRODUCER_TARGET"]
TESSERA_CACHED_PRODUCER_TARGET = Path("/tessera-cached-producer")
#: The launcher's checked ``cached_producer_commit``. A container export-arm job compares its job file with it.
CACHED_PRODUCER_ENV = "PACT_CACHED_PRODUCER_COMMIT"
TESSERA_CONTRACT_TARGET = Path("/run/prismaquant/tessera_runtime_contract.json")
TESSERA_IMAGE_COMMIT = Path("/opt/tessera/commit")
PACT_KERNEL_CACHE_TARGET = Path("/run/prismaquant/kernel-cache")
PACT_KERNEL_CACHE_ENV = (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
)
TESSERA_LOAD_BUILT_TARGET = Path("/run/prismaquant/tessera-built")
TESSERA_LOAD_BUILT_ENV = "TESSERA_LOAD_BUILT"
TESSERA_BUILT_SHA256_ENV = "PRISMAQUANT_TESSERA_BUILT_SHA256"
NATIVE_LIBRARY_RECORD_ENV = "NATIVE_LIBRARY_RECORD_DIR"
NATIVE_LIBRARY_RECORD_SUBDIR = "native-records"
PACT_PROTECTED_TARGETS = (
    TESSERA_PRODUCER_TARGET, TESSERA_CACHED_PRODUCER_TARGET, TESSERA_CONTRACT_TARGET, PACT_KERNEL_CACHE_TARGET,
    TESSERA_LOAD_BUILT_TARGET,
    Path("/usr"), Path("/opt"), Path("/workspace"),
)
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_IMAGE_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_BARE_EXT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLATFORM_TOKEN_RE = re.compile(r"[a-z0-9_]+")
REQUIRED_BANK_PACKAGES = frozenset(("python", "torch", "cuda"))


def worker_python(paths, host, arch):
    path = paths if isinstance(paths, str) else paths.get(host, paths.get(arch, paths.get("default")))
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError(f"execution.python has no absolute path for {host} ({arch})")
    return path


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


def pact_cached_producer_mount(commit, producer_commit):
    """The provisioned tree of the Tessera that wrote a campaign's cached units, for export-arm to verify them."""
    if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit) or commit == producer_commit:
        raise ValueError("the cached producer commit must be a full Git SHA other than the pinned producer")
    src = TESSERA_PINS_ROOT / commit / "src"
    tree = runpy.run_path(str(Path(__file__).with_name("tessera_producer_tree.py")))
    if (src.resolve(strict=True) != src or not src.is_dir()
            or not tree["source_manifest_holds"](src.parent, commit, strict=True)):
        raise ValueError("the cached producer tree differs from its provisioned manifest")
    return dict(source=str(src), target=str(TESSERA_CACHED_PRODUCER_TARGET), readonly=True)


def pinned_cached_producer_mount(checkout, commit):
    """The checked cached producer mount, for a commit other than the producer of the checkout's tracked pin."""
    pin = json.loads((Path(checkout) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
    return pact_cached_producer_mount(commit, pin.get("producer_commit", pin.get("commit")))


#: Replay plane tiers the jobs request declares (``hardware_tiers.scratch_tiers``).
SCRATCH_TIERS_ENV = "PRISMAQUANT_SCRATCH_TIERS"


def pinned_tessera_mount(checkout, stage):
    """The checked Tessera mount for ``stage``, from the checkout's tracked pin."""
    pin = json.loads((Path(checkout) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
    return pact_tessera_mount(stage, pin.get("producer_commit", pin.get("commit")), pin["contract_sha256"])


def _read_regular_file_nofollow(path: Path, *, label: str) -> bytes:
    """Single-open regular-file read refusing symlinks and FIFOs at the syscall boundary."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{label} must be an existing regular non-symlink file") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must be a regular non-symlink file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _retained_flags_match(token: str, flags: list[str]) -> bool:
    """Match Tessera's retained_flags_match rule: exact HIP --offload-arch or CUDA code=<token>a?."""
    if token.startswith("gfx"):
        return f"--offload-arch={token}" in flags
    return re.search(rf"(?:^|[\s,])code={re.escape(token)}a?(?:$|[\s,])", " ".join(flags)) is not None


def _pinned_built_extension_names(checkout: Path) -> frozenset[str]:
    pin = json.loads((Path(checkout) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
    names = frozenset(
        row["module_name_prefix"]
        for row in pin.get("serving_native_extensions", ())
        if isinstance(row, dict)
        and isinstance(row.get("module_name_prefix"), str)
        and not row["module_name_prefix"].endswith("_")
    )
    if not names:
        raise ValueError("pinned Tessera runtime declares no bare serving native extensions")
    return names


def _contract_built_expectations(contract_path: Path, image: str, pin: dict) -> dict:
    """Derive expected commit, source digest, platform token, and torch pin for an image from the pinned contract."""
    contract = json.loads(Path(contract_path).read_bytes())
    image_digest = image.rpartition("@")[2]
    matched = []
    for cell in contract.get("lane_eligibility", {}).get("cells", ()):
        if cell.get("qualification") != "device_qualified" or cell.get("requires_plugin") != "tessera":
            continue
        rt = cell.get("runtime") or {}
        cell_img = rt.get("image")
        if cell_img == image or (
            not rt.get("exact_image_only")
            and isinstance(cell_img, str)
            and cell_img.endswith("@" + image_digest)
        ):
            matched.append(cell)
    if not matched:
        raise ValueError(f"serving image {image!r} matches no device_qualified cell in the pinned contract")
    platforms = {cell.get("platform") for cell in matched}
    commits = {cell.get("runtime", {}).get("tessera_commit") or pin["commit"] for cell in matched}
    sources = {cell.get("runtime", {}).get("serving_source_sha256") for cell in matched}
    torches = {cell.get("runtime", {}).get("torch") for cell in matched if cell.get("runtime", {}).get("torch")}
    if len(platforms) != 1 or not isinstance(next(iter(platforms)), str):
        raise ValueError(f"serving image {image!r} cells disagree on platform_token: {sorted(map(str, platforms))}")
    if len(commits) != 1:
        raise ValueError(f"serving image {image!r} cells disagree on tessera_commit")
    if len(sources) != 1:
        raise ValueError(f"serving image {image!r} cells disagree on serving_source_sha256")
    source_sha = next(iter(sources))
    return dict(
        image_digest=image_digest,
        contract_sha256=pin["contract_sha256"],
        tessera_commit=next(iter(commits)),
        serving_source_sha256=source_sha,
        platform_token=next(iter(platforms)),
        packages={"torch": next(iter(torches))} if len(torches) == 1 else {},
    )


def verify_built_extensions_bank(
    stage, bank_dir, build_json_sha256, *,
    image_digest=None, contract_sha256=None, tessera_commit=None,
    serving_source_sha256=None, platform_token=None, packages=None,
    required_names=None,
):
    """Single-read validate a TESSERA_LOAD_BUILT bank and return (root, manifest_raw, doc, so_bytes_by_name)."""
    if stage not in PACT_SERVING_STAGES:
        raise ValueError("TESSERA_LOAD_BUILT is only supported for serving stages (stage2, stage4)")
    if (not isinstance(bank_dir, str) or not bank_dir.startswith("/")
            or "," in bank_dir or "\x00" in bank_dir
            or str(PurePosixPath(bank_dir)) != bank_dir or ".." in PurePosixPath(bank_dir).parts):
        raise ValueError("the Tessera built extension bank path must be a canonical absolute directory")
    if not isinstance(build_json_sha256, str) or _HEX64_RE.fullmatch(build_json_sha256) is None:
        raise ValueError("the Tessera built extension bank requires a lowercase SHA-256 build_json_sha256")
    root = Path(bank_dir)
    if root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root:
        raise ValueError("the Tessera built extension bank must be an existing non-symlink directory")
    digests = runpy.run_path(str(Path(__file__).with_name("digests.py")))
    raw = _read_regular_file_nofollow(root / "build.json", label="the Tessera built extension bank build.json")
    if digests["bytes_sha256hex"](raw) != build_json_sha256:
        raise ValueError("the Tessera built extension bank build.json digest differs from its pin")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("schema") != "prismaquant.tessera_extension_bank.v1":
        raise ValueError("the Tessera built extension bank build.json requires schema prismaquant.tessera_extension_bank.v1")
    if not isinstance(doc.get("image_digest"), str) or _IMAGE_DIGEST_RE.fullmatch(doc["image_digest"]) is None:
        raise ValueError("build.json image_digest must be a sha256:<hex64> digest")
    if image_digest is not None and doc["image_digest"] != image_digest:
        raise ValueError("the Tessera built extension bank image_digest differs from the serving image")
    if not isinstance(doc.get("contract_sha256"), str) or _HEX64_RE.fullmatch(doc["contract_sha256"]) is None:
        raise ValueError("build.json contract_sha256 must be a lowercase SHA-256 digest")
    if contract_sha256 is not None and doc["contract_sha256"] != contract_sha256:
        raise ValueError("the Tessera built extension bank contract_sha256 differs from the pinned contract")
    if not isinstance(doc.get("tessera_commit"), str) or _HEX40_RE.fullmatch(doc["tessera_commit"]) is None:
        raise ValueError("build.json tessera_commit must be a 40-char Git SHA")
    if tessera_commit is not None and doc["tessera_commit"] != tessera_commit:
        raise ValueError("the Tessera built extension bank tessera_commit differs from the serving runtime")
    if not isinstance(doc.get("serving_source_sha256"), str) or _HEX64_RE.fullmatch(doc["serving_source_sha256"]) is None:
        raise ValueError("build.json serving_source_sha256 must be a lowercase SHA-256 digest")
    if serving_source_sha256 is not None and doc["serving_source_sha256"] != serving_source_sha256:
        raise ValueError("the Tessera built extension bank serving_source_sha256 differs from the serving runtime")
    token = doc.get("platform_token")
    if not isinstance(token, str) or _PLATFORM_TOKEN_RE.fullmatch(token) is None:
        raise ValueError("build.json platform_token must be a valid target architecture token")
    if platform_token is not None and token != platform_token:
        raise ValueError("the Tessera built extension bank platform_token differs from the target platform")
    bank_pkgs = doc.get("packages")
    if (not isinstance(bank_pkgs, dict) or set(bank_pkgs) != REQUIRED_BANK_PACKAGES
            or any(not isinstance(v, str) or not v for v in bank_pkgs.values())):
        raise ValueError("build.json packages must declare non-empty python, torch, and cuda versions")
    if packages:
        for pkg_name, want in packages.items():
            if pkg_name in bank_pkgs and bank_pkgs[pkg_name] != want:
                raise ValueError(f"the Tessera built extension bank package {pkg_name!r} differs from the serving runtime")
    libraries = doc.get("libraries")
    if not isinstance(libraries, list) or not libraries:
        raise ValueError("build.json must declare a non-empty libraries list")
    seen = set()
    so_bytes = {}
    required = frozenset(required_names) if required_names is not None else None
    for row in libraries:
        if not isinstance(row, dict):
            raise ValueError("build.json libraries entries must be JSON objects")
        name = row.get("name")
        if (not isinstance(name, str) or not _BARE_EXT_NAME_RE.fullmatch(name)
                or Path(name).name != name or name in seen):
            raise ValueError(f"build.json has duplicate or non-bare extension name: {name!r}")
        if required is not None and name not in required:
            raise ValueError(f"build.json extension name {name!r} is not an exact pinned bare native extension")
        seen.add(name)
        if row.get("key") != f"{name}:{token}":
            raise ValueError(f"{name}: build.json key must equal {name}:{token}")
        cflags = row.get("cflags")
        if (not isinstance(cflags, list) or not cflags
                or any(not isinstance(flag, str) or not flag for flag in cflags)
                or not _retained_flags_match(token, cflags)):
            raise ValueError(f"{name}: build.json cflags must target platform_token {token!r}")
        so_sha = row.get("library_so_sha256")
        canonical = row.get("library_canonical_code_sha256")
        cubins = row.get("cubin_canonical_sha256s")
        if (not isinstance(so_sha, str) or _HEX64_RE.fullmatch(so_sha) is None
                or not isinstance(canonical, str) or _HEX64_RE.fullmatch(canonical) is None
                or not isinstance(cubins, list) or not cubins
                or any(not isinstance(c, str) or _HEX64_RE.fullmatch(c) is None for c in cubins)):
            raise ValueError(f"{name}: build.json has incomplete code identity digests")
        mod_dir = root / name
        if mod_dir.is_symlink() or not mod_dir.is_dir():
            raise ValueError(f"{name}: retained library {name}/{name}.so must be a regular non-symlink file")
        data = _read_regular_file_nofollow(mod_dir / f"{name}.so", label=f"{name}: retained library {name}/{name}.so")
        if digests["bytes_sha256hex"](data) != so_sha:
            raise ValueError(f"{name}: retained library sha256 does not match build.json")
        so_bytes[name] = data
    if required is not None:
        missing = sorted(required - seen)
        if missing:
            raise ValueError(f"build.json is missing required pinned native extensions: {missing}")
    return root, raw, doc, so_bytes


def pact_built_extensions_mount(
    stage, bank_dir, build_json_sha256, *,
    image_digest=None, contract_sha256=None, tessera_commit=None,
    serving_source_sha256=None, platform_token=None, packages=None,
    required_names=None,
):
    """Validate and return the read-only mount for a pre-built TESSERA_LOAD_BUILT bank (#5973)."""
    root, _raw, _doc, _so_bytes = verify_built_extensions_bank(
        stage, bank_dir, build_json_sha256,
        image_digest=image_digest, contract_sha256=contract_sha256,
        tessera_commit=tessera_commit, serving_source_sha256=serving_source_sha256,
        platform_token=platform_token, packages=packages, required_names=required_names,
    )
    return dict(source=str(root), target=str(TESSERA_LOAD_BUILT_TARGET), readonly=True)


def stage_verified_built_extensions(
    stage, bank_dir, build_json_sha256, dest_dir: Path, *,
    image_digest=None, contract_sha256=None, tessera_commit=None,
    serving_source_sha256=None, platform_token=None, packages=None,
    required_names=None,
) -> Path:
    """Single-read validate and copy a TESSERA_LOAD_BUILT bank into a private read-only snapshot."""
    _root, raw, _doc, so_bytes = verify_built_extensions_bank(
        stage, bank_dir, build_json_sha256,
        image_digest=image_digest, contract_sha256=contract_sha256,
        tessera_commit=tessera_commit, serving_source_sha256=serving_source_sha256,
        platform_token=platform_token, packages=packages, required_names=required_names,
    )
    dest = Path(dest_dir)
    (dest / "build.json").write_bytes(raw)
    os.chmod(dest / "build.json", 0o444)
    for name, data in sorted(so_bytes.items()):
        mod_dir = dest / name
        mod_dir.mkdir(mode=0o700)
        so_dst = mod_dir / f"{name}.so"
        so_dst.write_bytes(data)
        os.chmod(so_dst, 0o444)
        os.chmod(mod_dir, 0o555)
    os.chmod(dest, 0o555)
    return dest


def pact_container_lane(spec):
    lane = spec.get("pact_lane", "tessera")
    if not isinstance(lane, str) or lane not in PACT_LANES:
        raise RuntimeError(f"invalid pact_lane {lane!r}")
    if lane == "pqx" and {"tessera_built", "tessera_cached_producer"} & spec.keys():
        raise RuntimeError("PQX refuses Tessera extensions and cached producers")
    return lane


def pact_container_environment(stage, image, scratch_tiers=None, *, built_extensions=False, cached_producer=None,
                               lane="tessera"):
    """``scratch_tiers`` is the planner's encoded tier list, passed through unchanged."""
    pact_container_lane({"pact_lane": lane})
    if lane == "pqx" and (built_extensions or cached_producer is not None):
        raise RuntimeError("PQX refuses Tessera extensions and cached producers")
    path = "/workspace"
    if lane == "tessera" and stage in PACT_PRODUCER_STAGES:
        path += f":{TESSERA_PRODUCER_TARGET}"
    env = dict(PYTHONPATH=path, PACT_IMAGE_DIGEST=image.rpartition("@")[2])
    if lane == "pqx":
        env[PACT_LANE_ENV] = lane
    if stage in PACT_CAPTURE_STAGES:
        env["FLA_CACHE_MODE"] = "strict"
    if lane == "tessera" and stage in PACT_SERVING_STAGES:
        env["TESSERA_SERVE_MODE"] = "resident"
    if built_extensions:
        if stage not in PACT_SERVING_STAGES:
            raise ValueError("TESSERA_LOAD_BUILT is only supported for serving stages (stage2, stage4)")
        env[TESSERA_LOAD_BUILT_ENV] = str(TESSERA_LOAD_BUILT_TARGET)
    if cached_producer is not None:
        env[CACHED_PRODUCER_ENV] = cached_producer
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


def canonical_absolute(value):
    """The value when it is an absolute POSIX path in one spelling, else ``None``.

    No ``//`` prefix (Linux reads it as ``/``), no ``.`` or ``..`` part, no NUL byte and no edge whitespace.
    """
    ok = (isinstance(value, str) and value.startswith("/") and not value.startswith("//") and "\x00" not in value
          and value == value.strip() and posixpath.normpath(value) == value)
    return value if ok else None


def published_engine_roots(checkout):
    """Each architecture's engine root in the checkout's ``rust_bins_manifests.json``, as ``rust_engines.fleet_root``."""
    def unique(pairs):
        if len({key for key, _ in pairs}) != len(pairs):
            raise RuntimeError("rust_bins_manifests.json repeats a key")
        return dict(pairs)
    raw = _read_regular_file_nofollow(Path(checkout) / "prismaquant/rust_bins_manifests.json", label="rust_bins_manifests.json")
    doc = json.loads(raw, object_pairs_hook=unique)
    arches = doc.get("architectures") if doc.get("schema") == "prismaquant.rust_bins_manifests.v1" else None
    if not isinstance(arches, dict) or not arches:
        raise RuntimeError("rust_bins_manifests.json publishes no architecture")
    roots = set()
    for arch, row in arches.items():
        crates = row.get("crates") if isinstance(row, dict) else None
        paths = [entry.get("path") if isinstance(entry, dict) else None for entry in (crates or {}).values()]
        if not paths or not all(canonical_absolute(path) and posixpath.dirname(path) != path for path in paths):
            raise RuntimeError(f"rust_bins_manifests.json has no canonical {arch} engine paths")
        root = posixpath.commonpath([posixpath.dirname(path) for path in paths])
        if root in ("/", "/mnt", "/mnt/shared"):
            raise RuntimeError(f"the published {arch} engines share no private directory: {root}")
        roots |= {Path(root), Path(root).resolve()}
    return roots


def require_unwritable_rust_engines(mounts, checkout):
    """Refuse a writable bind beneath or over the engine root of any published architecture."""
    roots = published_engine_roots(checkout)
    for mount in mounts:
        if not all(canonical_absolute(mount[field]) for field in ("source", "target")):
            raise RuntimeError(f"PACT mount paths must be canonical absolute paths: {mount['source']} -> {mount['target']}")
        paths = (Path(mount["source"]), Path(mount["source"]).resolve(), Path(mount["target"]))
        if not mount.get("readonly") and any(mount_paths_overlap(path, root) for path in paths for root in roots):
            raise RuntimeError(f"writable PACT mount {mount['target']} overlaps the Rust engines")


def validate_pact_mounts(spec, stage, mounts, checkout, *, staged_built_dir=None):
    image = spec["container"]["image"]
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise RuntimeError("PACT container image must have a digest")
    lane = pact_container_lane(spec)
    expected = None
    if lane == "tessera":
        expected = pinned_tessera_mount(checkout, stage)
        if expected not in spec["container"].get("mounts", []) or mounts.count(expected) != 1:
            raise RuntimeError("missing read-only pinned Tessera mount")
    expected_cached = None
    if "tessera_cached_producer" in spec:
        if stage != "export-arm":
            raise RuntimeError("tessera_cached_producer is only supported for export-arm")
        expected_cached = pinned_cached_producer_mount(checkout, spec["tessera_cached_producer"])
        if expected_cached not in spec["container"].get("mounts", []) or mounts.count(expected_cached) != 1:
            raise RuntimeError("missing read-only cached Tessera producer mount")
    built = spec.get("tessera_built")
    expected_built = None
    bank_roots = []
    if built is not None:
        if not isinstance(built, dict) or set(built) != {"path", "build_json_sha256"}:
            raise RuntimeError("tessera_built must declare path and build_json_sha256 only")
        if stage not in PACT_SERVING_STAGES:
            raise RuntimeError("tessera_built is only supported for serving stages (stage2, stage4)")
        pin = json.loads((Path(checkout) / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())
        expectations = _contract_built_expectations(Path(expected["source"]), image, pin)
        expected_built = pact_built_extensions_mount(
            stage, built["path"], built["build_json_sha256"],
            required_names=_pinned_built_extension_names(checkout),
            **expectations,
        )
        bank_roots.append(Path(expected_built["source"]).resolve())
        if staged_built_dir is not None:
            bank_roots.append(Path(staged_built_dir).resolve(strict=True))
    tiers = (spec.get("env") or {}).get(SCRATCH_TIERS_ENV)
    if spec.get("env") != pact_container_environment(stage, image, tiers, built_extensions=expected_built is not None,
                                                     cached_producer=spec.get("tessera_cached_producer"), lane=lane):
        raise RuntimeError("PACT container environment or PYTHONPATH differs from the stage")
    for tier in json.loads(tiers or "[]"):
        path = Path(tier["path"])
        # The resolved directory decides: a symlink must not lead into the pool, the pins or the checkout.
        resolved = path.resolve()
        protected = (Path("/mnt/shared"), Path(TESSERA_PINS_ROOT).resolve(), Path(checkout).resolve())
        inputs = [Path(m[side]) if side == "target" else Path(m[side]).resolve()
                  for m in mounts if m.get("readonly") for side in ("source", "target")]
        if (stage not in ("stage1", "capture-hessians") or type(tier.get("max_bytes")) is not int or tier["max_bytes"] <= 0
                or any(mount_paths_overlap(place, root) for place in (path, resolved) for root in protected)
                or any(mount_paths_overlap(place, other) for place in (path, resolved) for other in inputs)
                or not any(mount == dict(source=str(path), target=str(path), readonly=False) for mount in mounts)):
            raise RuntimeError("a replay scratch tier needs a writable identity mount outside /mnt/shared, the pins, "
                               "the checkout and every read-only mount, and a positive max_bytes")
    if expected_built is not None:
        if expected_built not in spec["container"].get("mounts", []) or mounts.count(expected_built) != 1:
            raise RuntimeError("missing read-only pinned Tessera built extension bank mount")
    require_unwritable_rust_engines(mounts, checkout)
    for mount in mounts:
        if mount in (expected, expected_built, expected_cached):
            continue
        target = Path(mount["target"])
        source = Path(mount["source"]).resolve()
        if (any(mount_paths_overlap(target, path) for path in PACT_PROTECTED_TARGETS)
                or not mount.get("readonly") and mount_paths_overlap(source, TESSERA_PINS_ROOT)
                or not mount.get("readonly") and any(mount_paths_overlap(source, root) for root in bank_roots)):
            raise RuntimeError("PACT mount overlaps the Tessera source, contract, built bank, or image runtime")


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
    pact_container_lane(spec)
    if "producer_platform" in spec and (spec.get("pact_stage") != "wire-shard"
            or spec["producer_platform"] not in _wire_producer["WIRE_GPU_ARCH"]):
        raise RuntimeError("producer_platform requires a supported wire-shard producer")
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
            if canonical_absolute(value) is None or "," in value:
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
    if PRODUCER_IMAGE_ENV in env:
        raise RuntimeError("the inspected launcher supplies the wire producer image")
    if NATIVE_LIBRARY_RECORD_ENV in env:
        raise RuntimeError(f"the {NATIVE_LIBRARY_RECORD_ENV} setting is supplied by the launcher, not by a spec")
    if TESSERA_BUILT_SHA256_ENV in env:
        raise RuntimeError(f"the {TESSERA_BUILT_SHA256_ENV} setting is supplied by the launcher, not by a spec")
    if "tessera_built" in spec:
        if spec.get("pact_stage") not in PACT_SERVING_STAGES:
            raise RuntimeError("tessera_built is only supported for PACT serving stages (stage2, stage4)")
        built = spec["tessera_built"]
        if not isinstance(built, dict) or set(built) != {"path", "build_json_sha256"}:
            raise RuntimeError("tessera_built must declare path and build_json_sha256 only")
        if env.get(TESSERA_LOAD_BUILT_ENV) != str(TESSERA_LOAD_BUILT_TARGET):
            raise RuntimeError(f"tessera_built requires {TESSERA_LOAD_BUILT_ENV}={TESSERA_LOAD_BUILT_TARGET}")
    elif TESSERA_LOAD_BUILT_ENV in env:
        raise RuntimeError(f"{TESSERA_LOAD_BUILT_ENV} requires a pinned tessera_built bank on a serving stage")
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
