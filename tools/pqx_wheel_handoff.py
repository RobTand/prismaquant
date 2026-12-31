"""Validate pqx-ext wheel handoffs and emit worker image build settings."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import stat
import sys


TARGETS = ("worker-cuda-amd64", "worker-cuda-arm64", "worker-rocm-amd64")
ARCHES = {"x86_64": "amd64", "aarch64": "arm64"}
SHA = r"[0-9a-f]{64}"
WHEEL = re.compile(
    r"pqx_ext-((?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?)"
    r"(?:-[0-9][A-Za-z0-9_]*)?"
    r"-([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)-([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)"
    r"-([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\.whl"
)
FIELDS = set("wheel_filename wheel_sha256 version backend arch target wheel_url wheel_file "
             "manifest_filename manifest_sha256 supported_isas schema_version git_commit".split())
ENVELOPE_FIELDS = set("schema_version version git_commit manifest_filename manifest_sha256".split())


@dataclass(frozen=True)
class Wheel:
    wheel_filename: str
    wheel_sha256: str
    version: str
    backend: str
    arch: str
    target: str
    py_tag: str
    abi_tag: str
    wheel_url: str
    wheel_file: str
    manifest_filename: str
    manifest_sha256: str


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _loads(raw):
    try:
        return json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting limit exceeded") from exc


def _match(field, value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {field} {value!r}")
    return value


def _wheel_path(path, name):
    _match("wheel_file", path, r"[A-Za-z0-9._+][A-Za-z0-9._/+-]*\.whl")
    if set(path.split("/")) & {".", ".."} or posixpath.basename(path) != name:
        raise ValueError(f"unsafe wheel_file or wrong filename for {name}")
    return path


def _url(url, name):
    _match("wheel_url", url, r"https://[A-Za-z0-9._~:/@!$&()*+,;=%-]+\.whl")
    host, _, path = url[8:].partition("/")
    base = posixpath.basename(path)
    if (not host or not base.startswith("pqx_ext-")
            or re.sub(r"%([0-9a-fA-F]{2})", lambda m: chr(int(m[1], 16)), base) != name):
        raise ValueError(f"wheel_url must point to {name}")
    return url


def _wheel(doc, mapped_target=None):
    if not isinstance(doc, dict):
        raise ValueError("expected a wheel object")
    if unknown := doc.keys() - FIELDS:
        raise ValueError(f"unknown wheel fields {sorted(unknown)}")
    name = doc.get("wheel_filename")
    match = WHEEL.fullmatch(name) if isinstance(name, str) else None
    if not match or ".." in name:
        raise ValueError(f"invalid pqx_ext wheel_filename {name!r}")
    version, py, abi, platform = match.groups()
    if doc.get("version", version) not in (version, version.split("+")[0]):
        raise ValueError(f"version disagrees with {name}")
    backend = "rocm" if "+rocm" in version.lower() else "cuda"
    arches = {next((value for key, value in ARCHES.items() if tag == key or tag.endswith("_" + key)), None)
              for tag in platform.split(".")}
    if None in arches or len(arches) != 1:
        raise ValueError(f"unknown or conflicting platform tags in {name}")
    arch, = arches
    target = f"worker-{backend}-{arch}"
    if target not in TARGETS or mapped_target not in (None, target):
        raise ValueError(f"unsupported or conflicting target {mapped_target!r} for {target}")
    for key, value in (("arch", arch), ("backend", backend), ("target", target)):
        given = doc.get(key, value)
        if given != value and not (key == "arch" and isinstance(given, str) and ARCHES.get(given) == arch):
            raise ValueError(f"{key} {given!r} disagrees with {name}")
    if "supported_isas" in doc:
        isas = doc["supported_isas"]
        if not isinstance(isas, list) or not isas:
            raise ValueError("supported_isas must be a nonempty array")
        for isa in isas:
            _match("supported_isas", isa, r"(?:sm_[0-9]{2,3}|gfx[0-9]{3,4})[a-z]?")
    schema = doc.get("schema_version", 1)
    if not (type(schema) is int and schema > 0 or isinstance(schema, str) and schema.strip()):
        raise ValueError("invalid schema_version")
    if "git_commit" in doc:
        _match("git_commit", doc["git_commit"], r"[0-9a-f]{7,64}")
    manifest = digest = ""
    if "manifest_filename" in doc or "manifest_sha256" in doc:
        manifest = _match("manifest_filename", doc.get("manifest_filename", "manifest.json"),
                          r"[A-Za-z0-9_][A-Za-z0-9_.+-]*\.json")
        digest = _match("manifest_sha256", doc.get("manifest_sha256"), SHA)
    return Wheel(name, _match("wheel_sha256", doc.get("wheel_sha256"), SHA), version, backend, arch, target,
                 py, abi, _url(doc["wheel_url"], name) if "wheel_url" in doc else "",
                 _wheel_path(doc["wheel_file"], name) if "wheel_file" in doc else "", manifest, digest)


def _merge_envelope(row, envelope):
    if not isinstance(row, dict):
        raise ValueError("expected a wheel object")
    merged = dict(envelope)
    for key, value in row.items():
        if key in merged and merged[key] != value:
            if not (key == "version" and isinstance(value, str) and isinstance(merged[key], str)
                    and value.split("+")[0] == merged[key]):
                raise ValueError(f"wheel {key} {value!r} disagrees with top-level {merged[key]!r}")
        merged[key] = value
    return merged


def parse_handoff(doc):
    if not isinstance(doc, dict):
        raise ValueError("expected a wheel handoff object")
    has_wheels, has_targets = "wheels" in doc, "targets" in doc
    if has_wheels and has_targets:
        raise ValueError("handoff cannot specify both 'wheels' and 'targets'")
    if has_wheels or has_targets:
        container = "wheels" if has_wheels else "targets"
        extra = doc.keys() - {container} - ENVELOPE_FIELDS
        if extra:
            raise ValueError(f"unknown handoff envelope fields {sorted(extra)}")
        envelope = {key: doc[key] for key in doc.keys() & ENVELOPE_FIELDS}
        if has_wheels:
            if not isinstance(doc["wheels"], list):
                raise ValueError("expected 'wheels' to be a list")
            entries = tuple(_wheel(_merge_envelope(row, envelope)) for row in doc["wheels"])
        else:
            if not isinstance(doc["targets"], dict):
                raise ValueError("expected 'targets' to be an object")
            entries = tuple(_wheel(_merge_envelope(row, envelope), key) for key, row in doc["targets"].items())
    else:
        entries = (_wheel(doc),)
    if not entries or len({(e.target, e.py_tag, e.abi_tag) for e in entries}) != len(entries):
        raise ValueError("empty wheel set or duplicate target/ABI entry")
    if len({e.wheel_filename for e in entries}) != len(entries):
        raise ValueError("duplicate wheel_filename in handoff")
    return entries


def load_handoff(path):
    return parse_handoff(_loads(Path(path).read_bytes()))


def is_worker_abi_compatible(entry, worker_python=(3, 12)):
    major, minor = worker_python
    py, abi = set(entry.py_tag.split(".")), set(entry.abi_tag.split("."))
    cp = f"cp{major}{minor}"
    stable = {f"cp{major}", f"py{major}"} | {f"cp{major}{i}" for i in range(minor + 1)}
    return (cp in py and cp in abi or "abi3" in abi and bool(py & stable)
            or "none" in abi and bool(py & {cp, f"py{major}", f"py{major}{minor}"}))


def _require_abi(entry, allow):
    if not allow and not is_worker_abi_compatible(entry):
        raise ValueError(f"{entry.wheel_filename} is incompatible. Dockerfile.pq-worker* runs Ubuntu 24.04 "
                         "Python 3.12 (cp312). Supply a compatible wheel or use --allow-incompatible-abi.")


def select_worker_entries(handoff, *, allow_incompatible_abi=False, worker_python=(3, 12)):
    grouped = {}
    for entry in handoff:
        grouped.setdefault(entry.target, []).append(entry)
    selected = []
    for target, entries in grouped.items():
        compatible = [entry for entry in entries if is_worker_abi_compatible(entry, worker_python)]
        if len(compatible) == 1:
            selected.append(compatible[0])
        elif len(compatible) > 1:
            raise ValueError(f"ambiguous cp{worker_python[0]}{worker_python[1]}-compatible wheels for {target}")
        elif allow_incompatible_abi and len(entries) == 1:
            selected.append(entries[0])
        elif allow_incompatible_abi:
            raise ValueError(f"ambiguous wheels for {target}; cannot pick without a compatible cp"
                             f"{worker_python[0]}{worker_python[1]} wheel")
        else:
            _require_abi(entries[0], False)
    return tuple(selected)


def _verified_file(directory, name, digest, *, manifest=False):
    """Hash the wheel as a stream. Parse a manifest only from its verified bytes."""
    def verify(measure, *args):
        actual = measure(*args).hexdigest()
        if actual != digest:
            raise ValueError(f"{name} SHA-256 mismatch, expected {digest}, got {actual}")

    try:
        fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{name} is not a regular file")
            if manifest:
                raw = stream.read()
                verify(hashlib.sha256, raw)
                return _loads(raw)
            verify(hashlib.file_digest, stream, "sha256")
    except OSError as exc:
        raise ValueError(f"cannot read {name}: {exc}") from exc


def _check_manifest(doc, entry):
    if not isinstance(doc, dict):
        raise ValueError("expected a manifest object")
    name = entry.wheel_filename

    def check(record, linked=False):
        if isinstance(record, list):
            for item in record:
                check(item)
        elif isinstance(record, dict):
            named = [record[key] for key in ("wheel_filename", "filename", "name")
                     if isinstance(record.get(key), str)]
            matches = name in named if named else (linked or record.get("target") == entry.target)
            if matches:
                for key in ("wheel_sha256", "sha256"):
                    if key in record and record[key] != entry.wheel_sha256:
                        raise ValueError(f"manifest {key} disagrees with {name}")
            for key, value in record.items():
                check(value, key in (name, entry.target))
        elif linked and record != entry.wheel_sha256:
            raise ValueError(f"manifest digest disagrees with {name}")

    if "wheels" in doc and not isinstance(doc["wheels"], (list, dict)):
        raise ValueError("invalid manifest wheels")
    check(doc, True)


def verify_handoff_dir(handoff, directory):
    directory = Path(directory)
    for entry in handoff:
        _verified_file(directory, entry.wheel_filename, entry.wheel_sha256)
        if entry.manifest_filename:
            doc = _verified_file(directory, entry.manifest_filename, entry.manifest_sha256, manifest=True)
            _check_manifest(doc, entry)


def _wheel_source(entry, wheel_dir_rel, mode):
    if mode == "auto":
        mode = "file" if entry.wheel_file or wheel_dir_rel is not None else "url"
    if mode == "file":
        if entry.wheel_file:
            return "FILE", entry.wheel_file
        if wheel_dir_rel:
            return "FILE", _wheel_path(posixpath.join(str(wheel_dir_rel), entry.wheel_filename), entry.wheel_filename)
        raise ValueError(f"{entry.target} requires wheel_file or --wheel-dir-rel")
    if mode == "url":
        if not entry.wheel_url:
            raise ValueError(f"{entry.target} requires wheel_url or a local wheel source")
        return "URL", entry.wheel_url
    if mode == "pypi" and entry.backend == "cuda":
        if "+" in entry.version:
            raise ValueError(f"PyPI does not accept local version {entry.version!r}; use source_mode 'url' or 'file'")
        return "PYPI", ""
    raise ValueError(f"invalid source mode {mode!r} for {entry.target}")


def build_bake_vars(handoff, *, wheel_dir_rel=None, source_mode="auto", allow_incompatible_abi=False):
    values, versions = {}, {}
    for entry in select_worker_entries(handoff, allow_incompatible_abi=allow_incompatible_abi):
        kind, value = _wheel_source(entry, wheel_dir_rel, source_mode)
        backend = "PQX_EXT_" + entry.backend.upper()
        versions.setdefault(backend, set()).add(entry.version)
        prefix = backend + "_" + entry.arch.upper()
        if kind == "PYPI":
            values[prefix + "_SHA256"] = entry.wheel_sha256
        values[prefix + "_WHEEL_FILE"] = value if kind == "FILE" else ""
        values[prefix + "_WHEEL_URL"] = value if kind == "URL" else ""
        values[prefix + "_WHEEL_SHA256"] = "" if kind == "PYPI" else entry.wheel_sha256
    for backend, pins in versions.items():
        if len(pins) == 1:
            values[backend + "_VERSION"] = next(iter(pins))
        elif source_mode == "pypi":
            raise ValueError("PyPI requires the same CUDA version for both architectures")
    return {"variable": {key: {"default": value} for key, value in sorted(values.items())}}


def build_docker_args(handoff, target, *, wheel_dir_rel=None, source_mode="auto", allow_incompatible_abi=False):
    matching = tuple(e for e in handoff if e.target == target)
    if not matching:
        raise ValueError(f"missing target {target}")
    entry, = select_worker_entries(matching, allow_incompatible_abi=allow_incompatible_abi)
    kind, value = _wheel_source(entry, wheel_dir_rel, source_mode)
    args = [f"PQX_EXT_VERSION={entry.version}"]
    if kind == "PYPI":
        args.append(f"PQX_EXT_SHA256_{entry.arch.upper()}={entry.wheel_sha256}")
    else:
        args.extend((f"PQX_EXT_WHEEL_SHA256={entry.wheel_sha256}", f"PQX_EXT_WHEEL_{kind}={value}"))
    return args


def check_repo_pins(repo_root):
    root = Path(repo_root)
    cuda = root / "docker/Dockerfile.pq-worker"
    rocm = root / "docker/Dockerfile.pq-worker-rocm"
    bake = root / "docker/docker-bake.hcl"
    release = root / ".github/workflows/release.yml"
    try:
        sources = {path: path.read_text() for path in (cuda, rocm, bake, release)}
    except OSError as exc:
        raise ValueError(f"cannot read worker pins: {exc}") from exc

    def pin(path, key, expected=None):
        if path == bake:
            pattern = rf'^\s*variable\s+"{key}"\s*\{{\s*default\s*=\s*"([^"]*)"\s*\}}\s*$'
        elif path == release:
            pattern = rf"^[ \t]*{key}:([^ \t\n]+)[ \t]*\\?[ \t]*$"
        else:
            pattern = rf"^ARG {key}=(.*)$"
        matches = re.findall(pattern, sources[path], re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"{path}: missing, malformed or duplicate pin {key}")
        value, = matches
        if expected is not None and value != expected:
            raise ValueError(f"{path}: {key} expected {expected}, got {value}")
        return value

    version = _match(f"{cuda} PQX_EXT_VERSION", pin(cuda, "PQX_EXT_VERSION"), r"[0-9]+\.[0-9]+\.[0-9]+")
    pin(rocm, "PQX_EXT_VERSION", version)
    for backend in ("CUDA", "ROCM"):
        pin(bake, f"PQX_EXT_{backend}_VERSION", version)
    url = pin(rocm, "PQX_EXT_DEFAULT_WHEEL_URL",
              f"https://github.com/RobTand/pqx-ext/releases/download/v{version}/"
              f"pqx_ext-{version}%2Brocm714-cp312-cp312-manylinux_2_39_x86_64.whl")
    pins = {}
    for target, triplet in zip(TARGETS, ("amd64:cuda", "arm64:worker-cuda-arm64", "amd64:rocm"), strict=True):
        key = target.removeprefix("worker-").replace("-", "_").upper()
        path = cuda if key.startswith("CUDA_") else rocm
        arg = "PQX_EXT_SHA256_" + key.removeprefix("CUDA_")
        digest = _match(f"{path} {arg}", pin(path, arg), SHA)
        pin(bake, f"PQX_EXT_{key}_SHA256", digest)
        pin(release, triplet, digest)
        pins[target] = digest
    return {"rocm_url": url, "sha256": dict(sorted(pins.items())), "version": version}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-pins", action="store_true")
    action.add_argument("--handoff", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).absolute().parents[1])
    parser.add_argument("--verify-dir", type=Path)
    parser.add_argument("--wheel-dir-rel")
    parser.add_argument("--source-mode", choices=("auto", "file", "url", "pypi"), default="auto")
    parser.add_argument("--allow-incompatible-abi", action="store_true")
    parser.add_argument("--emit-bake-vars", metavar="PATH")
    parser.add_argument("--emit-build-args", action="store_true")
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.check_pins:
            if args.emit_bake_vars or args.emit_build_args or args.verify_dir:
                raise ValueError("verification and build outputs require --handoff")
            pins = check_repo_pins(args.repo_root)
            print(json.dumps(pins) if args.json else f"Worker pins agree for {pins['version']}")
            return 0
        if args.emit_build_args != bool(args.target):
            raise ValueError("use --emit-build-args with --target")
        if args.emit_bake_vars == "-" and args.emit_build_args:
            raise ValueError("choose a file for Bake output when printing build arguments")
        handoff = load_handoff(args.handoff)
        if args.verify_dir:
            verify_handoff_dir(handoff, args.verify_dir)
        options = dict(wheel_dir_rel=args.wheel_dir_rel, source_mode=args.source_mode,
                       allow_incompatible_abi=args.allow_incompatible_abi)
        lines = build_docker_args(handoff, args.target, **options) if args.emit_build_args else []
        if args.emit_bake_vars:
            data = json.dumps(build_bake_vars(handoff, **options), indent=2)
            if args.emit_bake_vars == "-":
                print(data)
            else:
                Path(args.emit_bake_vars).write_text(data + "\n")
        if lines:
            for line in lines:
                print("--build-arg", line)
        elif args.emit_bake_vars != "-":
            worker_entries = select_worker_entries(handoff, allow_incompatible_abi=args.allow_incompatible_abi)
            targets = {e.target: e.wheel_sha256 for e in worker_entries}
            print(json.dumps({"targets": dict(sorted(targets.items()))}) if args.json else ", ".join(targets))
        return 0
    except (ValueError, OSError) as exc:
        print(f"pqx_wheel_handoff: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
