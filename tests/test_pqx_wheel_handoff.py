"""CPU only. One process and a short-lived shell per case. No network or GPU."""

import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools import pqx_wheel_handoff as pq


ROOT = Path(__file__).absolute().parents[1]
CUDA = ROOT / "docker/Dockerfile.pq-worker"
ROCM = ROOT / "docker/Dockerfile.pq-worker-rocm"
BAKE = ROOT / "docker/docker-bake.hcl"
RELEASE = ROOT / ".github/workflows/release.yml"
NAME = "pqx_ext-0.5.0+cu130-cp312-cp312-manylinux_2_39_x86_64.whl"
PYPI_NAME = "pqx_ext-0.5.0-cp312-cp312-manylinux_2_39_x86_64.whl"
ARM = NAME.replace("x86_64", "aarch64")
PYPI_ARM = PYPI_NAME.replace("x86_64", "aarch64")
AMD = NAME.replace("+cu130", "+rocm714")
URL = "https://example.org/releases/" + NAME.replace("+", "%2B")
FILE = "dist/" + NAME
HASH = sha256(b"wheel").hexdigest()
ROW = dict(wheel_filename=NAME, wheel_sha256=HASH)
PYPI_ROW = dict(wheel_filename=PYPI_NAME, wheel_sha256=HASH)
TARGET = "worker-cuda-amd64"


def handoff(tmp_path, doc):
    path = tmp_path / "WHEEL_HANDOFF.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_standalone_tool():
    tool = ROOT / "tools/pqx_wheel_handoff.py"
    allowed = set("argparse dataclasses hashlib json os pathlib posixpath re stat sys typing".split())
    for node in ast.walk(ast.parse(tool.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert not node.level and node.module in allowed
        if isinstance(node, ast.Import):
            assert all(a.name in allowed for a in node.names)
    result = subprocess.run([sys.executable, "-I", "-S", tool, "--check-pins", "--repo-root", ROOT, "--json"],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == pq.check_repo_pins(ROOT)


def test_single_and_multiple_targets(tmp_path):
    row = dict(ROW, backend="cuda", arch="x86_64", version="0.5.0", supported_isas=["sm_90", "sm_121a"],
               schema_version=1, git_commit="a" * 40, wheel_file=FILE, wheel_url=URL)
    entry, = pq.load_handoff(handoff(tmp_path, row))
    assert (entry.target, entry.arch, entry.version) == (TARGET, "amd64", "0.5.0+cu130")
    arm = dict(ROW, wheel_filename=ARM.replace("-cp312-", "-1a-cp312-", 1), arch="arm64")
    amd = dict(ROW, wheel_filename=AMD, backend="rocm", arch="amd64", supported_isas=["gfx1100"])
    targets = {TARGET: row, "worker-cuda-arm64": arm, "worker-rocm-amd64": amd}
    parsed = pq.parse_handoff({"targets": targets})
    assert parsed == pq.parse_handoff({"wheels": list(targets.values())})
    enveloped = pq.parse_handoff({
        "schema_version": 1, "version": "0.5.0", "git_commit": "a" * 40,
        "manifest_filename": "manifest.json", "manifest_sha256": HASH,
        "wheels": [ROW, arm, amd],
    })
    assert len(enveloped) == 3 and all(e.manifest_sha256 == HASH for e in enveloped)
    with pytest.raises(ValueError, match="version disagrees with"):
        pq.parse_handoff({"version": "0.6.0", "wheels": [ROW]})
    with pytest.raises(ValueError, match="disagrees with top-level"):
        pq.parse_handoff({"version": "0.6.0", "wheels": [dict(ROW, version="0.5.0")]})
    with pytest.raises(ValueError, match="unknown handoff envelope fields"):
        pq.parse_handoff({"unexpected": 1, "wheels": [ROW]})
    assert [e.target for e in parsed] == list(targets)
    variables = pq.build_bake_vars(parsed, wheel_dir_rel="local")["variable"]
    assert variables["PQX_EXT_CUDA_ARM64_WHEEL_FILE"]["default"] == "local/" + arm["wheel_filename"]
    assert variables["PQX_EXT_ROCM_AMD64_WHEEL_FILE"]["default"] == "local/" + AMD
    assert variables["PQX_EXT_ROCM_VERSION"]["default"] == "0.5.0+rocm714"


@pytest.mark.parametrize("raw", ['"version":"0.5.0","version":"0.5.0"', '"schema_version":NaN',
                                 '"schema_version":Infinity', '"schema_version":-Infinity'])
def test_strict_json(tmp_path, raw):
    path = Path(handoff(tmp_path, ROW))
    path.write_text(path.read_text()[:-1] + "," + raw + "}")
    with pytest.raises(ValueError, match="duplicate|constant"):
        pq.load_handoff(path)


@pytest.mark.parametrize("doc", [
    {}, [], {"wheels": []}, {"targets": {}}, {"wheels": [ROW, ROW]}, {"targets": {"worker-cuda-arm64": ROW}},
    {"wheels": [ROW], "targets": {TARGET: ROW}}, dict(ROW, unknown=True), dict(ROW, target="worker-rocm-amd64"),
    dict(ROW, backend="rocm"), dict(ROW, arch="arm64"), dict(ROW, version="0.5.0+cu128"),
    dict(ROW, wheel_filename=AMD.replace("x86_64", "aarch64")), dict(ROW, wheel_filename=FILE),
    dict(ROW, wheel_filename=NAME.replace(".whl", ".linux_aarch64.whl")), dict(ROW, wheel_filename="other.whl"),
    dict(ROW, wheel_sha256=HASH.upper()), dict(ROW, wheel_sha256=HASH + "\n"), dict(ROW, manifest_sha256="abc"),
    dict(ROW, manifest_filename="../manifest.json", manifest_sha256=HASH), dict(ROW, manifest_filename="manifest.json"),
    dict(ROW, supported_isas=[]), dict(ROW, supported_isas=["sm_12bad"]), dict(ROW, supported_isas="sm_120"),
    *(dict(ROW, wheel_url=u) for u in (URL + "#fragment", URL.replace("https:", "http:"), URL.replace("130", "128"),
                                       URL.replace("releases", "a b"), URL.replace("releases", "a\nb"),
                                       "https://example.org/x?y=/" + NAME)),
    *(dict(ROW, wheel_file=f) for f in ("/" + FILE, "../" + FILE, "./" + FILE, "a/../" + FILE, "a/./" + FILE,
                                        "a\\" + FILE, "dist/" + ARM)),
])
def test_invalid_handoff(doc):
    with pytest.raises(ValueError):
        pq.parse_handoff(doc)


@pytest.mark.parametrize("tags", ["cp312-cp312", "cp39-abi3", "cp3-abi3", "py3-abi3", "cp312-abi3",
                                  "cp310.cp312-cp310.cp312", "py3-none", "py312-none", "cp312-none"])
def test_worker_abi(tags):
    entry, = pq.parse_handoff(dict(ROW, wheel_filename=NAME.replace("cp312-cp312", tags)))
    assert pq.is_worker_abi_compatible(entry)


@pytest.mark.parametrize("tags", ["cp314-cp314", "cp314-abi3", "cp312-cp314", "cp39-none", "py3-cp312"])
def test_incompatible_abi_requires_override(tmp_path, capsys, tags):
    row = dict(PYPI_ROW, wheel_filename=PYPI_NAME.replace("cp312-cp312", tags))
    entries = pq.parse_handoff(row)
    for emit, args in ((pq.build_bake_vars, ()), (pq.build_docker_args, (TARGET,))):
        with pytest.raises(ValueError, match=r"Dockerfile\.pq-worker\*.*Ubuntu 24.04 Python 3.12 .*cp312"):
            emit(entries, *args, source_mode="pypi")
    cli = ["--handoff", handoff(tmp_path, row), "--source-mode", "pypi", "--emit-bake-vars", "-"]
    assert pq.main(cli) != 0 and "--allow-incompatible-abi" in capsys.readouterr().err
    assert pq.main([*cli, "--allow-incompatible-abi"]) == 0
    assert json.loads(capsys.readouterr().out)["variable"]["PQX_EXT_CUDA_AMD64_SHA256"]["default"] == HASH


def test_combined_cp312_and_cp314_handoff_selects_worker_wheel(tmp_path):
    cp312_name = ARM
    cp314_name = ARM.replace("cp312-cp312", "cp314-cp314")
    cp312_sha = sha256(b"wheel-cp312").hexdigest()
    cp314_sha = sha256(b"wheel-cp314").hexdigest()
    (tmp_path / cp312_name).write_bytes(b"wheel-cp312")
    (tmp_path / cp314_name).write_bytes(b"wheel-cp314")
    manifest_raw = json.dumps({
        "wheels": [
            {"target": "worker-cuda-arm64", "wheel_filename": cp312_name, "wheel_sha256": cp312_sha},
            {"target": "worker-cuda-arm64", "wheel_filename": cp314_name, "wheel_sha256": cp314_sha},
        ],
    }).encode()
    (tmp_path / "manifest.json").write_bytes(manifest_raw)
    doc = {
        "schema_version": 1,
        "version": "0.5.0",
        "manifest_filename": "manifest.json",
        "manifest_sha256": sha256(manifest_raw).hexdigest(),
        "wheels": [
            {"wheel_filename": cp312_name, "wheel_sha256": cp312_sha},
            {"wheel_filename": cp314_name, "wheel_sha256": cp314_sha},
        ],
    }
    parsed = pq.parse_handoff(doc)
    assert len(parsed) == 2
    pq.verify_handoff_dir(parsed, tmp_path)
    # Tampering the cp314 digest in manifest.json fails verification even when manifest_sha256 is updated.
    bad_manifest_raw = json.dumps({
        "wheels": [
            {"target": "worker-cuda-arm64", "wheel_filename": cp312_name, "wheel_sha256": cp312_sha},
            {"target": "worker-cuda-arm64", "wheel_filename": cp314_name, "wheel_sha256": "0" * 64},
        ],
    }).encode()
    (tmp_path / "manifest.json").write_bytes(bad_manifest_raw)
    with pytest.raises(ValueError, match="disagrees"):
        pq.verify_handoff_dir(pq.parse_handoff(doc | {"manifest_sha256": sha256(bad_manifest_raw).hexdigest()}), tmp_path)
    (tmp_path / "manifest.json").write_bytes(manifest_raw)
    # Tampering the cp314 sibling wheel still fails verification.
    (tmp_path / cp314_name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pq.verify_handoff_dir(parsed, tmp_path)
    # Worker image outputs automatically pick the single cp312 wheel.
    bake = pq.build_bake_vars(parsed, wheel_dir_rel="dist")["variable"]
    assert bake["PQX_EXT_CUDA_ARM64_WHEEL_FILE"]["default"] == "dist/" + cp312_name
    assert bake["PQX_EXT_CUDA_ARM64_WHEEL_SHA256"]["default"] == cp312_sha
    assert pq.build_docker_args(parsed, "worker-cuda-arm64", wheel_dir_rel="dist") == [
        "PQX_EXT_VERSION=0.5.0+cu130",
        "PQX_EXT_WHEEL_SHA256=" + cp312_sha,
        "PQX_EXT_WHEEL_FILE=dist/" + cp312_name,
    ]
    # Two cp312-compatible wheels for the same target still fail closed as ambiguous.
    abi3_row = {"wheel_filename": ARM.replace("cp312-cp312", "cp39-abi3"), "wheel_sha256": cp314_sha}
    with pytest.raises(ValueError, match="ambiguous"):
        pq.build_bake_vars(pq.parse_handoff({"wheels": [{"wheel_filename": cp312_name, "wheel_sha256": cp312_sha}, abi3_row]}),
                           wheel_dir_rel="dist")


@pytest.mark.parametrize("bad", [None, "wheel", "manifest", "wheel-link", "manifest-link", "missing", "directory",
                                 "fifo", "wheel_sha256", "sha256", "wheels", "by-name", "nested", "duplicate", "nonfinite"])
def test_verify_dir(tmp_path, capsys, bad):
    wheel, manifest = tmp_path / NAME, tmp_path / "manifest.json"
    wheel.write_bytes(b"wheel")
    other = "0" * 64
    raw = {
        "wheel_sha256": json.dumps({"wheel_sha256": other}),
        "sha256": json.dumps({"sha256": other}),
        "wheels": json.dumps({"wheels": [{"filename": NAME, "sha256": other}]}),
        "by-name": json.dumps({"wheels": {NAME: other}}),
        "nested": json.dumps({"assets": [dict(ROW, wheel_sha256=other)]}),
        "duplicate": '{"x":1,"x":2}',
        "nonfinite": '{"x":NaN}',
    }.get(bad, json.dumps({"wheels": {NAME: {"sha256": HASH}}}))
    manifest.write_text(raw)
    doc = dict(ROW, manifest_filename=manifest.name, manifest_sha256=sha256(raw.encode()).hexdigest())
    if bad in ("wheel", "manifest"):
        (wheel if bad == "wheel" else manifest).write_bytes(b"tampered")
    if bad in ("wheel-link", "manifest-link"):
        path = wheel if bad == "wheel-link" else manifest
        path.symlink_to(path.rename(tmp_path / "original"))
    if bad in ("missing", "directory", "fifo"):
        wheel.unlink()
        if bad == "directory":
            wheel.mkdir()
        if bad == "fifo":
            os.mkfifo(wheel)
    code = pq.main(["--handoff", handoff(tmp_path, doc), "--verify-dir", str(tmp_path), "--json"])
    log = capsys.readouterr()
    if bad is None:
        assert code == 0 and json.loads(log.out) == {"targets": {TARGET: HASH}}
    else:
        assert code != 0 and log.err and not log.out


@pytest.mark.parametrize("mode,options,kind", [
    ("file", ["--wheel-dir-rel", "dist"], "FILE"), ("url", [], "URL"), ("pypi", [], "PYPI"),
    ("auto", ["--wheel-dir-rel", "dist"], "FILE"), ("auto", [], "URL"),
])
def test_build_outputs(tmp_path, capsys, mode, options, kind):
    base = PYPI_ROW if kind == "PYPI" else dict(ROW, wheel_url=URL)
    expected_version = "0.5.0" if kind == "PYPI" else "0.5.0+cu130"
    path = handoff(tmp_path, base)
    cli = ["--handoff", path, "--source-mode", mode, *options]
    out = tmp_path / "bake.json"
    assert pq.main([*cli, "--emit-bake-vars", str(out), "--emit-build-args", "--target", TARGET]) == 0
    values = dict(PQX_EXT_CUDA_VERSION=expected_version, PQX_EXT_CUDA_AMD64_WHEEL_FILE=FILE if kind == "FILE" else "",
                  PQX_EXT_CUDA_AMD64_WHEEL_URL=URL if kind == "URL" else "",
                  PQX_EXT_CUDA_AMD64_WHEEL_SHA256="" if kind == "PYPI" else HASH)
    lines = ["--build-arg PQX_EXT_VERSION=" + expected_version]
    if kind == "PYPI":
        values["PQX_EXT_CUDA_AMD64_SHA256"] = HASH
        lines.append("--build-arg PQX_EXT_SHA256_AMD64=" + HASH)
    else:
        lines.extend(["--build-arg PQX_EXT_WHEEL_SHA256=" + HASH,
                      "--build-arg PQX_EXT_WHEEL_" + kind + "=" + (FILE if kind == "FILE" else URL)])
    assert capsys.readouterr().out.splitlines() == lines
    assert json.loads(out.read_text()) == {"variable": {k: {"default": v} for k, v in values.items()}}
    assert values.keys() <= set(re.findall(r'variable "(\w+)"', BAKE.read_text()))


def test_source_selection():
    both = pq.parse_handoff(dict(ROW, wheel_file=FILE, wheel_url=URL))
    assert pq.build_docker_args(both, TARGET, wheel_dir_rel="elsewhere")[-1] == "PQX_EXT_WHEEL_FILE=" + FILE
    for mode in ("file", "url", "auto"):
        with pytest.raises(ValueError):
            pq.build_bake_vars(pq.parse_handoff(ROW), source_mode=mode)
    with pytest.raises(ValueError):
        pq.build_bake_vars(pq.parse_handoff(ROW), wheel_dir_rel="../escape")
    for doc in (dict(ROW, wheel_filename=AMD), ROW,
                {"wheels": [PYPI_ROW, dict(PYPI_ROW, wheel_filename=PYPI_ARM.replace("0.5", "0.6"))]}):
        with pytest.raises(ValueError):
            pq.build_bake_vars(pq.parse_handoff(doc), source_mode="pypi")


def test_repo_pins(tmp_path):
    pins = pq.check_repo_pins(ROOT)
    assert pins["version"] == "0.4.1" and set(pins["sha256"]) == set(pq.TARGETS)
    sources = {}
    for source in (CUDA, ROCM, BAKE, RELEASE):
        path = tmp_path / source.relative_to(ROOT)
        path.parent.mkdir(parents=True, exist_ok=True)
        sources[path] = source.read_text()
        path.write_text(sources[path])
    changed = 0
    for path, text in sources.items():
        for match in re.finditer(r'(?<=PQX_EXT_VERSION=)0\.4\.1|(?<=default = ")0\.4\.1|https://github\.com/RobTand/pqx-ext/'
                                 r'[^ \n]+\.whl|(?<=[=":])[0-9a-f]{64}', text):
            if match[0] not in (pins["version"], pins["rocm_url"], *pins["sha256"].values()):
                continue
            replacement = "0.5.0" if match[0] == pins["version"] else "f" * 64
            path.write_text(text[:match.start()] + replacement + text[match.end():])
            with pytest.raises(ValueError):
                pq.check_repo_pins(tmp_path)
            path.write_text(text)
            changed += 1
    assert changed == 14


@pytest.fixture(params=[CUDA, ROCM], ids=["cuda", "rocm"])
def install(request, tmp_path):
    source = request.param.read_text()
    defaults = dict(re.findall(r"^ARG (\w+)=(.*)$", source, re.M))
    context = tmp_path.resolve() / "context"
    (context / "dist").mkdir(parents=True)
    (context / FILE).write_bytes(b"wheel")
    (context / "dist" / AMD).write_bytes(b"wheel")
    (context / "unsafe.whl").symlink_to("dist/pqx_ext-unsafe\nname.whl")
    (context / "dist/pqx_ext-unsafe\nname.whl").write_bytes(b"wheel")
    (context / "other.whl").write_bytes(b"wheel")
    outside = context.parent / NAME
    outside.write_bytes(b"wheel")
    (context / NAME).symlink_to(outside)
    log, provenance = tmp_path / "pip.log", tmp_path / "installed.sha256"
    pip = tmp_path / "pip"
    pip.write_text('#!/bin/sh\n[ "$PIP_CACHE_DIR" = /root/.cache/pip ] || echo "PIP_CACHE_DIR=$PIP_CACHE_DIR" >&2\n'
                   'printf "%s\\n" "$*" >> "$LOG"\n'
                   'case "$*" in *--require-hashes*) cat >> "$LOG" ;; esac\n')
    pip.chmod(0o755)
    snippet = source[source.index("set -eu;"):source.index("WORKDIR")].replace("\\\n", "")
    snippet = snippet.replace("/src", str(context)).replace("/opt/prismaquant/pqx-ext-wheel.sha256", str(provenance))

    def run(*, arch="amd64", file="", url="", digest="", version=None, fails=False):
        env = dict(defaults, TARGETARCH=arch, PQX_EXT_WHEEL_URL=url, PQX_EXT_WHEEL_FILE=file,
                   PQX_EXT_WHEEL_SHA256=digest, PATH=f"{tmp_path}:/usr/bin:/bin", LOG=str(log))
        if version is not None:
            env["PQX_EXT_VERSION"] = version
        result = subprocess.run(["/bin/sh", "-c", snippet], env=env, capture_output=True, text=True,
                                stdin=subprocess.DEVNULL, timeout=10)
        assert "PIP_CACHE_DIR=" not in result.stderr, result.stderr
        calls = log.read_text().splitlines() if log.exists() else []
        if fails:
            assert result.returncode != 0 and not provenance.exists(), result
            assert not any("--no-deps" in call for call in calls)
            if request.param == ROCM:
                assert calls == []
            return
        assert result.returncode == 0, result.stderr
        if not digest:
            digest = defaults["PQX_EXT_SHA256_" + ("ROCM_AMD64" if request.param == ROCM else arch.upper())]
        assert re.fullmatch("[0-9a-f]{64}", digest) and provenance.read_text() == digest + "\n"
        assert provenance.stat().st_mode & 0o777 == 0o444
        base = "install --only-binary=:all: --no-deps "
        if request.param == ROCM:
            index = "--index-url https://download.pytorch.org/whl/rocm7.14 "
            assert calls[:4] == [
                base + index + "torch==2.14.1+rocm7.14 triton-rocm==3.8.0 rocm-sdk-core==7.14.1 "
                "rocm-sdk-libraries==7.14.1 rocm-sdk-device-gfx1100==7.14.1 rocm-sdk-device-gfx1151==7.14.1 "
                "rocm-sdk-device-gfx1200==7.14.1 rocm-sdk-device-gfx1201==7.14.1",
                "install --only-binary=:all: filelock==4.7.0 typing-extensions==4.16.0 setuptools==84.2.1 "
                "sympy==1.14.0 networkx==3.7 jinja2==3.1.6 fsspec==2026.9.0 numpy==2.3.5 urllib3==2.6.3 "
                "packaging==25.0 cryptography==46.0.5",
                "install --only-binary=:all: --no-binary=rocm --no-deps --no-build-isolation --require-hashes "
                + index + "-r /dev/stdin",
                "rocm==7.14.1 --hash=sha256:ffea97f6a9da9987a9260f9e635995b27a44dd6985d1b2b1663431356aaf669b",
            ]
            wheel_calls = calls[4:]
        else:
            wheel_calls = calls[2:]
        if file:
            assert wheel_calls == [base + "--no-index " + str(context / file)]
        elif url or request.param == ROCM:
            assert wheel_calls == [base + (url or defaults["PQX_EXT_DEFAULT_WHEEL_URL"]) + "#sha256=" + digest]
        else:
            assert wheel_calls == [base + "--require-hashes -r /dev/stdin",
                                   f"pqx-ext=={env['PQX_EXT_VERSION']} --hash=sha256:{digest}"]

    return run, request.param


@pytest.mark.parametrize("source", ["default", "file", "url"])
def test_worker_install(install, source):
    run, image = install
    if source == "default":
        run()
    elif source == "file":
        run(file="dist/" + AMD if image == ROCM else FILE, digest=HASH, version="0.5.0")
    else:
        url = URL.replace("cu130", "rocm714") if image == ROCM else URL
        run(url=url, digest=HASH, version="0.5.0")


@pytest.mark.parametrize("invalid", [False, True])
def test_platform_defaults(install, invalid):
    run, image = install
    if image == CUDA:
        run(arch="s390x" if invalid else "arm64", fails=invalid)
    else:
        run(version="0.5.0" if invalid else "0.4.1", digest=HASH, fails=invalid)


@pytest.mark.parametrize("options", [
    dict(file=FILE, url=URL, digest=HASH), dict(url=URL), dict(file=FILE),
    dict(digest=HASH.upper()), dict(digest="a" * 63), dict(digest=HASH + "\n" + HASH),
    dict(file="../" + NAME, digest=HASH), dict(file="dist/../" + FILE, digest=HASH),
    dict(file="./" + FILE, digest=HASH), dict(file="/" + FILE, digest=HASH),
    dict(file="unsafe.whl", digest=HASH), dict(file=NAME, digest=HASH), dict(file="other.whl", digest=HASH), dict(file=FILE, digest="f" * 64),
    dict(url=URL.replace("https:", "http:"), digest=HASH), dict(url=URL + "#fragment.whl", digest=HASH),
    dict(url="https://example.org/x?y=/" + NAME, digest=HASH),
    dict(url=URL.replace("pqx_ext-", "other-"), digest=HASH), dict(url=URL + "\n" + URL, digest=HASH),
    dict(version="0.4.1 --extra-index-url"),
])
def test_worker_install_refuses_invalid_sources(install, options):
    run, _ = install
    run(**options, fails=True)


def test_native_image_pins():
    pins = pq.check_repo_pins(ROOT)
    images = ROOT / "docker"
    bake = (images / "docker-bake.hcl").read_text()
    for target in pins["sha256"]:
        _, backend, arch = target.upper().split("-")
        block = bake.split(f'target "{target}" {{', 1)[1].split("\n}", 1)[0]
        assert "inherits" not in block and f'platforms = ["linux/{arch.lower()}"]' in block
        prefix = f"PQX_EXT_{backend}_{arch}"
        sha_arg = arch if backend == "CUDA" else "ROCM_AMD64"
        assert dict(re.findall(r"(PQX_EXT_\w+)\s*=\s*(PQX_EXT_\w+)", block)) == {
            "PQX_EXT_VERSION": f"PQX_EXT_{backend}_VERSION",
            f"PQX_EXT_SHA256_{sha_arg}": f"{prefix}_SHA256",
            **{f"PQX_EXT_WHEEL_{k}": f"{prefix}_WHEEL_{k}" for k in ("URL", "FILE", "SHA256")},
        }
    cuda = (images / "Dockerfile.pq-worker").read_text()
    assert "ARG TARGETARCH" in cuda and "--require-hashes" in cuda
    for arch, sha in (("amd64", "e3ec9b662234fdd4b147414ad53ac78ff5aa17cd9286762d8257b92418f5d4e9"),
                      ("arm64", "3b14005dace6178e6481e7930bcbf38890889d87e53a4f9afe137c75c19fff63")):
        assert f"ARG PQX_EXT_SHA256_{arch.upper()}={sha}" in cuda
    rocm = (images / "Dockerfile.pq-worker-rocm").read_text()
    assert "ARG PQX_EXT_SHA256_ROCM_AMD64=126f00ae5c014c4ec919e30ab08dd59a934f0686ffd16ee2eedcc71c1c83e6ee" in rocm
    assert "ARG PQX_EXT_DEFAULT_WHEEL_URL=https://github.com/RobTand/pqx-ext/releases/download/v0.4.1/" in rocm
    for image in (cuda, rocm):
        for arg in ("VERSION=0.4.1", "WHEEL_FILE=", "WHEEL_URL=", "WHEEL_SHA256="):
            assert f"ARG PQX_EXT_{arg}" in image.splitlines()
        mount = "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
        install, = (line for line in image.replace("\\\n", "").splitlines() if line.startswith(mount))
        install = " ".join(install.split())
        assert install.index("set -eu; export PIP_CACHE_DIR=/root/.cache/pip;") < install.index("pip install")
        for token in ("--mount=type=bind,source=.,target=/src,readonly", "sha256sum --check",
                      "chmod 0444 /opt/prismaquant/pqx-ext-wheel.sha256"):
            assert token in install
    relay = (images / "Dockerfile.pq-relay").read_text()
    for token in ("USER 65532:65532", "HEALTHCHECK", "8443/healthz", '"--host", "0.0.0.0", "--port", "8443"',
                  "prismaquant.dag_federated_relay", "/var/lib/prismaquant/relay"):
        assert token in relay
    assert all("--only-binary=:all:" in line for image in (cuda, rocm, relay)
               for line in image.splitlines() if "pip install" in line)
    assert "--no-binary" not in cuda and "--no-binary" not in relay
    assert rocm.count("--no-binary") == 1
    assert "libatomic1" in rocm
    rocm = " ".join(rocm.replace("\\\n", "").split())
    deps = rocm.split("pip install --only-binary=:all: ")[2].split(";", 1)[0].split()
    assert "setuptools==84.2.1" in deps
    assert all(re.fullmatch(r"[\w-]+==\d+(\.\d+)*", dep) for dep in deps)
    assert (
        r"printf 'rocm==7.14.1 --hash=sha256:ffea97f6a9da9987a9260f9e635995b27a44dd6985d1b2b1663431356aaf669b\n' | "
        "pip install --only-binary=:all: --no-binary=rocm --no-deps --no-build-isolation --require-hashes "
        "--index-url https://download.pytorch.org/whl/rocm7.14 -r /dev/stdin;"
    ) in rocm
