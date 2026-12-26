"""Bind PACT output and profile directories to a published campaign request."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from contextlib import suppress
from pathlib import Path

from prismaquant import pact_campaign_container as runner
from prismaquant.campaign_container_spec import (
    PACT_NAMESPACE_ENV as WRITABLE_ENV, canonical_absolute, pact_container_stage,
    pact_namespace_environment, refuse_path_symlinks,
)
from prismaquant.digests import canonical_json_bytes, canonical_json_sha256
from tools.pq_profile_artifact import (
    NAMESPACE_LAUNCHER, PACT_CONTAINER_MODULES, profile_local_destination,
    profiled_row_command, profiled_workload_parts,
)

SCHEMA = "prismaquant.pact_campaign_namespace.v1"
PROFILE_SCHEMA = "prismaquant.pact_namespace_profile.v1"
RECONCILIATION_SCHEMA = "prismaquant.pact_namespace_reconciliation.v1"
OUTPUT_DIRECTORY = "output"


def namespace_absolute_path(value: object) -> Path:
    """Validate path syntax without opening or authenticating input artifacts."""
    if canonical_absolute(value) is None:
        raise RuntimeError("namespace paths must be canonical absolute paths")
    return Path(value)


def namespace_path(value: object, *, directory: bool = True) -> Path:
    path = namespace_absolute_path(value)
    refuse_path_symlinks(str(path), directory=directory)
    return path


def namespace_request_parts(row: dict) -> tuple[int, dict, int]:
    """Accept only the existing single container-wrapper campaign command shape."""
    argv = row.get("argv", [])
    if (not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv)
            or len(argv) < 12 or argv[:2] != ["python3", "-m"]
            or argv[2] not in PACT_CONTAINER_MODULES or argv[3] != "--spec" or argv[5] != "--"):
        raise RuntimeError("namespace requires an unambiguous container campaign request")
    try:
        spec = json.loads(argv[4])
    except (ValueError, TypeError) as exc:
        raise RuntimeError("namespace container spec is not valid JSON") from exc
    if not isinstance(spec, dict):
        raise RuntimeError("namespace container spec must be a mapping")
    if "namespace_binding" in spec and argv[2] != NAMESPACE_LAUNCHER:
        raise RuntimeError("bound namespace requires the validating launcher")
    profile = namespace_profile_record(spec)
    payload = 6
    if profile is not None:
        payload = profiled_workload_parts(argv,
            destination=str(Path(profile["observations"]) / "child-profile.speedscope"),
            profiler_executable=profile["profiler"]["path"])
    if not pact_container_stage(spec, argv[payload:]):
        raise RuntimeError("namespace requires a direct PACT campaign command")
    namespace_absolute_path(argv[-2])
    if not isinstance(row.get("env"), dict):
        raise RuntimeError("namespace requires an explicit environment mapping")
    if row.get("env") != spec.get("env"):
        raise RuntimeError("namespace outer/spec environment differs")
    if any(name.startswith("PRISMAQUANT_") and ("SCRATCH" in name or "SPILL" in name
               or "CONTAINER_CACHE" in name) for name in row["env"]):
        raise RuntimeError("namespace slice does not admit bounded-local scratch overrides")
    return 4, spec, payload


def namespace_profile_record(spec: dict) -> dict | None:
    """Typed declared instrumentation, not evidence of input byte qualification."""
    if "namespace_profile" not in spec:
        return None
    profile = spec["namespace_profile"]
    if (not isinstance(profile, dict)
            or set(profile) != {"schema", "profiler", "observations", "profile_local", "row_s"}
            or profile["schema"] != PROFILE_SCHEMA
            or type(profile["row_s"]) is not int or profile["row_s"] <= 0
            or any(not isinstance(profile[name], str) or not profile[name]
                   for name in ("observations", "profile_local"))):
        raise RuntimeError("namespace profile declaration is missing or unsupported")
    namespace_reference(profile["profiler"])
    return profile


def prepare_namespace_profile_request(row: dict, *, profiler_reference: dict,
                                      observations: str, profile_local: str, row_s: int) -> dict:
    """Compose before roster/reconciliation binding; no published row is adopted."""
    result = copy.deepcopy(row)
    index, spec, _ = namespace_request_parts(result)
    if "namespace_binding" in spec or "namespace_profile" in spec:
        raise RuntimeError("namespace profiling requires a direct unbound request")
    spec["namespace_profile"] = {"schema": PROFILE_SCHEMA,
        "profiler": copy.deepcopy(profiler_reference), "observations": observations,
        "profile_local": profile_local, "row_s": row_s}
    namespace_profile_record(spec)
    result["argv"][2] = NAMESPACE_LAUNCHER
    result["argv"][index] = canonical_json_bytes(spec, where="namespace profile spec").decode()
    result["argv"] = profiled_row_command(result["argv"],
        destination=str(Path(observations) / "child-profile.speedscope"),
        profiler_executable=profiler_reference["path"])
    namespace_request_parts(result)
    return result


def namespace_unbound_request(row: dict) -> dict:
    result = copy.deepcopy(row)
    index, spec, _ = namespace_request_parts(result)
    spec.pop("namespace_binding", None)
    result["argv"][index] = canonical_json_bytes(spec, where="namespace spec").decode()
    return result


def namespace_retarget(row: dict, destination: str, *, checkout_mount: dict | None = None) -> dict:
    result = copy.deepcopy(row)
    index, spec, payload = namespace_request_parts(result)
    spec.pop("namespace_binding", None)
    if checkout_mount is not None:
        result["cwd"] = checkout_mount["source"]
        spec["checkout_mount"] = checkout_mount
    result["argv"][2] = NAMESPACE_LAUNCHER
    result["argv"][-1] = str(Path(destination) / OUTPUT_DIRECTORY)
    result["env"].update(pact_namespace_environment(destination))
    profile = namespace_profile_record(spec)
    if profile is not None:
        profile["observations"] = destination + "/profile/observations"
        # The normalized template contains a placeholder, never its own future key.
        profile["profile_local"] = str(profile_local_destination(Path(destination).name))
        result["argv"][payload - 2] = str(Path(profile["observations"]) / "child-profile.speedscope")
    spec["env"] = result["env"]
    result["argv"][index] = canonical_json_bytes(spec, where="namespace spec").decode()
    return result


def namespace_reference(record: object) -> None:
    if (not isinstance(record, dict) or set(record) != {"path", "sha256"}
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
        raise RuntimeError("namespace needs an explicit path/SHA256 input reference")
    namespace_absolute_path(record["path"])


def prepare_namespace_requests(*, requests: list[dict], selected: list[str],
                               reconciliation: dict, expected_evidence: dict,
                               readsets: dict, provenance: dict, expected_provenance: dict,
                               reviewed_commit: str, executed_commit: str,
                               checkout: str, root: str) -> list[dict]:
    """Bind the request roster to independent input and runtime evidence.

    The caller supplies the evidence. This step does not read the input files.
    """
    namespace_path(root)
    namespace_path(checkout)
    if root == "/":
        raise RuntimeError("namespace root cannot own the filesystem")
    for commit in (reviewed_commit, executed_commit):
        if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
            raise RuntimeError("namespace requires full source commits")
    if not isinstance(requests, list) or not requests:
        raise RuntimeError("namespace requires a complete request roster")
    hashes = [canonical_json_sha256(row, where="namespace original request") for row in requests]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError("namespace duplicate original request identities")
    if (not isinstance(selected, list) or not selected or len(set(selected)) != len(selected)
            or not set(selected) <= set(hashes)):
        raise RuntimeError("namespace selected identities are missing or duplicate")
    roster_sha256 = canonical_json_sha256(requests, where="namespace original roster")
    if (not isinstance(reconciliation, dict)
            or set(reconciliation) != {"schema", "requests_sha256", "evidence", "status"}
            or reconciliation["schema"] != RECONCILIATION_SCHEMA
            or not isinstance(reconciliation["status"], dict)
            or set(reconciliation["status"]) != set(hashes)
            or any(value not in ("completed", "unfinished") for value in reconciliation["status"].values())):
        raise RuntimeError("namespace needs complete explicit reconciliation")
    if reconciliation["requests_sha256"] != roster_sha256:
        raise RuntimeError("namespace reconciliation roster digest differs")
    namespace_reference(expected_evidence)
    if reconciliation["evidence"] != expected_evidence:
        raise RuntimeError("namespace independent reconciliation evidence differs")
    if any(reconciliation["status"][key] != "unfinished" for key in selected):
        raise RuntimeError("namespace may select only reconciled unfinished requests")
    if provenance != expected_provenance:
        raise RuntimeError("namespace independent dependency provenance differs")
    profile = provenance.get("native_profile") if isinstance(provenance, dict) else None
    if (not isinstance(provenance, dict)
            or set(provenance) != {"runtime_commit", "container_content_sha256",
                                   "native_profile", "native_runtime_sha256"}
            or not isinstance(profile, dict)
            or set(profile) != {"profile", "config_sha256", "r_sha256"}
            or not isinstance(profile["profile"], str) or not profile["profile"]
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{" + str(size) + r"}", value) is None
                   for value, size in ((provenance["runtime_commit"], 40),
                                       (provenance["container_content_sha256"], 64),
                                       (provenance["native_runtime_sha256"], 64),
                                       (profile["config_sha256"], 64),
                                       (profile["r_sha256"], 64)))):
        raise RuntimeError("namespace requires exact dependency provenance")
    if set(readsets) != set(selected):
        raise RuntimeError("namespace selected readset roster differs")
    result = []
    for key in sorted(selected):
        original = requests[hashes.index(key)]
        _, spec, _ = namespace_request_parts(original)
        if "namespace_binding" in spec:
            raise RuntimeError("namespace cannot retarget an already bound request")
        namespace_reference(readsets[key])
        if original.get("data_manifest") != readsets[key]["path"]:
            raise RuntimeError("namespace independent readset path differs")
        if spec["container"].get("content_sha256") != provenance["container_content_sha256"]:
            raise RuntimeError("namespace container provenance differs")
        # Bind the executed checkout and its mount together. Keep the stage input unchanged.
        mount = dict(source=checkout, target="/workspace", readonly=True, commit=executed_commit)
        normalized = namespace_retarget(original, "{namespace-row}", checkout_mount=mount)
        base = {"schema": SCHEMA, "root": root, "reviewed_commit": reviewed_commit,
                "executed_commit": executed_commit, "original_request_sha256": key,
                "roster_sha256": roster_sha256, "selected": sorted(selected), "reconciliation": reconciliation,
                "readset": readsets[key], "provenance": provenance,
                "normalized_request": normalized}
        request_key = canonical_json_sha256(base, where="namespace row binding")
        request = namespace_retarget(normalized, root + "/" + request_key)
        binding = {**base, "request_key": request_key, "request": request,
                   "request_sha256": canonical_json_sha256(request, where="namespace request")}
        index, output_spec, _ = namespace_request_parts(request)
        row = copy.deepcopy(request)
        output_spec["namespace_binding"] = binding
        row["argv"][index] = canonical_json_bytes(output_spec, where="namespace bound spec").decode()
        validate_namespace_request(row)
        result.append(row)
    return result


def namespace_destinations(request: dict, binding: dict) -> list[tuple[Path, bool]]:
    """The same owned destinations drive path and mount validation."""
    _, spec, _ = namespace_request_parts(request)
    destinations = [(Path(binding["root"]) / binding["request_key"] / OUTPUT_DIRECTORY, True)]
    destinations.extend((Path(request["env"][name]), True) for name in WRITABLE_ENV)
    profile = namespace_profile_record(spec)
    if profile is not None:
        destinations.extend((Path(profile[name]), True) for name in ("observations", "profile_local"))
    return destinations


def validate_namespace_request(row: dict, *, executed_commit: str | None = None) -> dict:
    """Reproduce immutable ownership and request bytes, without admitting inputs."""
    _, spec, _ = namespace_request_parts(row)
    binding = spec.get("namespace_binding")
    fields = {"schema", "root", "reviewed_commit", "executed_commit", "original_request_sha256",
              "roster_sha256", "selected", "reconciliation", "readset", "provenance", "normalized_request",
              "request_key", "request", "request_sha256"}
    if not isinstance(binding, dict) or set(binding) != fields or binding["schema"] != SCHEMA:
        raise RuntimeError("namespace binding is missing or malformed")
    namespace_path(binding["root"])
    for field in ("reviewed_commit", "executed_commit"):
        if not isinstance(binding[field], str) or re.fullmatch(r"[0-9a-f]{40}", binding[field]) is None:
            raise RuntimeError("namespace requires full source commits")
    base = {key: value for key, value in binding.items() if key not in ("request_key", "request", "request_sha256")}
    request_key = canonical_json_sha256(base, where="namespace row binding")
    if binding["request_key"] != request_key:
        raise RuntimeError("namespace row binding digest differs")
    if executed_commit is not None and binding["executed_commit"] != executed_commit:
        raise RuntimeError("namespace executed source commit differs")
    request = namespace_unbound_request(row)
    request_sha256 = canonical_json_sha256(request, where="namespace request")
    if binding["request_sha256"] != request_sha256:
        raise RuntimeError("namespace request digest differs")
    if binding["request"] != request:
        raise RuntimeError("namespace published request bytes differ")
    directory = namespace_path(binding["root"] + "/" + request_key)
    expected = namespace_retarget(binding["normalized_request"], str(directory))
    if request != expected:
        raise RuntimeError("namespace destinations or request differ from owned row")
    destinations = namespace_destinations(request, binding)
    for path, is_directory in destinations:
        namespace_path(str(path), directory=is_directory)
    # Keep input evidence outside the writable directories.
    profile = namespace_profile_record(spec)
    owned_roots = [Path(binding["root"])]
    references = [binding["readset"], binding["reconciliation"]["evidence"]]
    if profile is not None:
        owned_roots.append(Path(profile["profile_local"]))
        references.append(profile["profiler"])
    for reference in references:
        namespace_reference(reference)
        if any(Path(reference["path"]).is_relative_to(root) for root in owned_roots):
            raise RuntimeError("namespace input evidence overlaps owned outputs")
    stage_spec = Path(request["argv"][-2])
    if any(stage_spec.is_relative_to(root) for root in owned_roots):
        raise RuntimeError("namespace input overlaps owned outputs")
    writable = []
    for mount in spec["container"].get("mounts", []):
        source = namespace_absolute_path(mount["source"])
        target = namespace_absolute_path(mount["target"])
        if any(target.is_relative_to(root) for root in owned_roots):
            raise RuntimeError("namespace output is hidden by a declared mount")
        if source == target and not mount.get("readonly", False):
            writable.append(target)
        elif any(destination.is_relative_to(target) for destination, _ in destinations):
            raise RuntimeError("namespace needs writable identity-mapped output mounts")
    for destination, _ in destinations:
        if not any(destination.is_relative_to(target) for target in writable):
            raise RuntimeError("namespace destination lacks a writable identity-mapped mount")
    return binding


def namespace_publication_record(rows: list[dict]) -> dict:
    bindings = [validate_namespace_request(row) for row in rows]
    if not bindings or len({binding["root"] for binding in bindings}) != 1:
        raise RuntimeError("namespace publication needs one nonempty owner root")
    if len({binding["request_key"] for binding in bindings}) != len(bindings):
        raise RuntimeError("namespace publication has duplicate request identities")
    if any(binding["selected"] != bindings[0]["selected"] for binding in bindings):
        raise RuntimeError("namespace publication selected roster differs")
    if sorted(binding["original_request_sha256"] for binding in bindings) != bindings[0]["selected"]:
        raise RuntimeError("namespace publication is missing selected requests")
    return {"schema": SCHEMA, "root": bindings[0]["root"],
            "bindings": {binding["request_key"]: canonical_json_sha256(binding, where="namespace ownership")
                         for binding in bindings}}


def namespace_adapter_request(spec: dict, command: list[str], environ) -> dict:
    binding = spec.get("namespace_binding")
    if not isinstance(binding, dict) or not isinstance(binding.get("request"), dict):
        raise RuntimeError("namespace binding is missing or malformed")
    row = copy.deepcopy(binding["request"])
    namespace_request_parts(row)
    row["env"] = spec.get("env")
    row["argv"][4] = canonical_json_bytes(spec, where="namespace adapter spec").decode()
    row["argv"][6:] = command
    validate_namespace_request(row)
    for name, expected in row["env"].items():
        if environ.get(name) != expected:
            raise RuntimeError(f"namespace outer/spec environment differs for {name}")
    require_namespace_publication(row)
    return row


def require_namespace_publication(row: dict) -> dict:
    binding = validate_namespace_request(row)
    root = namespace_path(binding["root"])
    record_path = namespace_path(str(root / "namespace.json"), directory=False)
    try:
        record = json.loads(record_path.read_bytes())
        row_root = root / binding["request_key"]
        for filename, expected in (("binding.json", binding), ("request.json", row)):
            path = namespace_path(str(row_root / filename), directory=False)
            if path.read_bytes() != canonical_json_bytes(expected, where="namespace publication"):
                raise RuntimeError("namespace published ownership/request bytes differ")
    except (OSError, ValueError) as exc:
        raise RuntimeError("namespace published ownership is unavailable") from exc
    binding_sha256 = canonical_json_sha256(binding, where="namespace ownership")
    if (not isinstance(record, dict) or set(record) != {"schema", "root", "bindings"}
            or record["schema"] != SCHEMA or record["root"] != str(root)
            or not isinstance(record["bindings"], dict)):
        raise RuntimeError("namespace owner record is malformed")
    if record["bindings"].get(binding["request_key"]) != binding_sha256:
        raise RuntimeError("namespace published binding digest differs")
    return binding


def establish_namespace_temporaries(row: dict) -> None:
    """Create writable temps only after ownership; never follow raced symlinks.

    Directory descriptors anchor each mkdir/open to the admitted owner tree.
    Concurrent same-binding callers may reuse directories, never replace them.
    """
    binding = require_namespace_publication(row)
    root = namespace_absolute_path(binding["root"]) / binding["request_key"]
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)

    def open_directory(name: str, parent_fd: int, *, create: bool = False) -> int:
        if create:
            with suppress(FileExistsError):
                os.mkdir(name, dir_fd=parent_fd)
        return os.open(name, flags, dir_fd=parent_fd)

    try:
        steps = [(component, False) for component in root.parts[1:]] + [("environment", True)]
        for component, create in steps:
            next_fd = open_directory(component, fd, create=create)
            os.close(fd)
            fd = next_fd
        for name in ("TMPDIR", "TMP", "TEMP"):
            temporary_fd = open_directory(name, fd, create=True)
            try:
                if not os.access(".", os.W_OK, dir_fd=temporary_fd, effective_ids=True):
                    raise RuntimeError("namespace owned temporary directory is not writable")
            finally:
                os.close(temporary_fd)
    except OSError as exc:
        raise RuntimeError("namespace cannot establish owned temporary directories") from exc
    finally:
        os.close(fd)


def validate_namespace_launch(spec: dict, command: list[str], *, cwd: str, environ) -> str | None:
    """Opt-in ownership refusal before image inspection or campaign entry."""
    if "namespace_binding" not in spec:
        if "namespace_profile" in spec:
            raise RuntimeError("namespace profile requires bound published ownership")
        return None
    row = namespace_adapter_request(spec, command, environ)
    commit = runner.container_checkout_commit(cwd)
    if commit is None:
        raise RuntimeError("namespace requires a committed executed checkout")
    validate_namespace_request(row, executed_commit=commit)
    # The namespace covers the entire checkout, including the launcher and profiler.
    try:
        changed = subprocess.run(["git", "-C", cwd, "status", "--porcelain",
                                  "--untracked-files=normal"],
                                 capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("namespace cannot inspect executed source") from exc
    if changed.returncode != 0 or changed.stdout.strip():
        raise RuntimeError("namespace full executed source differs from its commit")
    runner.guarded_import_root(spec, cwd=cwd, require_checkout=True)
    establish_namespace_temporaries(row)
    return commit
