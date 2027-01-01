"""CPU checks of the shipped image modules and release commands. One child Python process per case."""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).absolute().parents[1]


def _dockerfile_copied_modules(path):
    text = path.read_text().replace("\\\n", " ")
    copies = "\n".join(re.findall(r"^COPY .+$", text, re.M))
    return set(re.findall(r"prismaquant/([A-Za-z0-9_]+\.py)\b", copies))


def _prismaquant_import_closure(roots):
    pkg = ROOT / "prismaquant"
    seen, stack = set(), list(roots)
    while stack:
        mod = stack.pop()
        if mod in seen or not (pkg / mod).is_file():
            continue
        seen.add(mod)
        for node in ast.walk(ast.parse((pkg / mod).read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    stack.append(f"{node.module.split('.')[0]}.py")
                if node.level == 1 or (node.level == 0 and node.module == "prismaquant"):
                    stack.extend(f"{alias.name.split('.')[0]}.py" for alias in node.names)
                elif node.level == 0 and node.module and node.module.startswith("prismaquant."):
                    stack.append(f"{node.module.split('.')[1]}.py")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("prismaquant."):
                        stack.append(f"{alias.name.split('.')[1]}.py")
    return seen


def test_import_closure_follows_package_aliases(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    pkg = tmp_path / "prismaquant"
    pkg.mkdir()
    (pkg / "entry.py").write_text("from prismaquant import first as renamed, second")
    (pkg / "first.py").write_text("from . import entry")
    (pkg / "second.py").touch()
    assert _prismaquant_import_closure(["entry.py"]) == {"entry.py", "first.py", "second.py"}


@pytest.mark.parametrize("path", [ROOT / "docker/Dockerfile.pq-worker", ROOT / "docker/Dockerfile.pq-worker-rocm"])
def test_nonroot_offline_worker_images(path):
    text = path.read_text()
    assert re.search(r"^FROM \S+@sha256:[0-9a-f]{64}$", text, re.M)
    assert re.findall(r"^USER (.+)$", text, re.M) == ["65532:65532"]
    for token in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "PYTHONDONTWRITEBYTECODE=1",
                  "ENV PQ_WORKER_MODE=v2", 'CMD ["--v2-config", "/run/secrets/pq-worker.json"]',
                  "PQ_REQUIRE_HOST_PID=1", "bubblewrap", "bwrap --unshare-all --proc /proc", "PQ_WORKER_IMAGE_DIGEST",
                  "/etc/pq-worker-image-digest", "systempaths=unconfined", "pq_worker_sandbox.py", "pq_worker_daemon.py",
                  "pq_worker_daemon_v2.py", "dag_federated_protocol_v2.py", "dag_federated_r2_meter.py",
                  "trust_policy_env.py", "vendored_pin_contract.py",
                  "dag_boinc_adapter.py", "dag_federated_compute_entry.py", "dag_federated_contracts.py",
                  "dag_federated_enrollment.py", "mount_facts.py", "staged_launch.py",
                  "federated_release_contracts.py", "trust_policy.py", "site-packages/prismaquant/"):
        assert token in text
    assert "trust_remote_code" not in text.lower()
    copied = _dockerfile_copied_modules(path)
    required = _prismaquant_import_closure(("pq_worker_daemon_v2.py", "pq_worker_daemon.py",
                                            "dag_federated_compute_entry.py", "wire_producer_contract.py"))
    assert not (required - copied), f"{path.name} missing COPY modules: {sorted(required - copied)}"
    relay_copied = _dockerfile_copied_modules(ROOT / "docker/Dockerfile.pq-relay")
    relay_required = _prismaquant_import_closure(("dag_federated_relay.py",))
    assert not (relay_required - relay_copied), f"Dockerfile.pq-relay missing: {sorted(relay_required - relay_copied)}"
    rocm = path.name.endswith("-rocm")
    for token in (("rocm-smi", "/dev/kfd", "/dev/dri", "--group-add") if rocm else ("nvidia-ml-py", "nvidia-smi")):
        assert token in text


def test_github_release_requires_enabled_registry_publish():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    condition = " ".join(jobs["github-release"]["if"].split())
    enabled = " ".join(jobs["registry-publish"]["if"].split())
    assert f"!({enabled})" in condition

    def evaluate(node):
        if isinstance(node, ast.BoolOp):
            return {ast.And: all, ast.Or: any}[type(node.op)](map(evaluate, node.values))
        return ast.literal_eval(node)

    def releases(public, registry, publish="success", cancelled=False):
        expr = condition.replace(f"!({enabled})", str(not public)).replace("!cancelled()", str(not cancelled))
        expr = expr.replace("needs.publish.result == 'success'", str(publish == "success"))
        for result in ("success", "skipped"):
            expr = expr.replace(f"needs.registry-publish.result == '{result}'", str(registry == result))
        return evaluate(ast.parse(expr.replace("&&", "and").replace("||", "or"), mode="eval").body)

    assert not releases(True, "skipped")
    assert releases(True, "success")
    assert releases(False, "skipped")
    assert not releases(False, "failure")
    assert not releases(True, "success", publish="failure")
    assert not releases(True, "success", cancelled=True)


def test_release_job_and_keyless_handoff():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    assert {"build", "wheel", "verify", "dist", "publish", "github-release"} <= jobs.keys()
    for job in jobs.values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"])
    job = jobs["volunteer-runtime"]
    assert job["needs"] == "build" and job["runs-on"] == "ubuntu-24.04"
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert set(job["strategy"]["matrix"]["artifact"]) == {"boinc", "cuda", "rocm"}
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    for token in ("build_static_launcher.sh", "readelf -l", "INTERP", "sha256sum", "docker buildx build",
                  "--sbom=true", "--provenance=", "attest-blob", "verify-blob-attestation", "slsaprovenance1",
                  "--certificate-identity", "--certificate-oidc-issuer", "target.json", "boinc.tar"):
        assert token in commands
    assert not re.search(r"secrets[.\[]|private[_ -]?key|crypt_prog\s+-sign|--key\b", str(job), re.I)
    assert job["steps"][-1]["uses"].startswith("actions/upload-artifact@")
    assert [k for k, v in jobs.items() if v.get("permissions", {}).get("packages") == "write"] == ["registry-publish"]
    job = jobs["registry-publish"]
    assert all(x in job["if"] for x in ("RobTand/prismaquant", "refs/tags/v", "PQ_FREE_PUBLIC_RELEASE", "!github.event.repository.private"))
    assert job["permissions"]["id-token"] == "write"
    assert all(x in str(job) for x in ("ghcr.io/robtand/pq-worker-cuda", "imagetools create", "sign-blob", "deploy-catalog.json"))
    native = jobs["volunteer-runtime-native"]
    assert native["permissions"] == {"contents": "read", "id-token": "write"}
    assert {row["target"]: row["runner"] for row in native["strategy"]["matrix"]["include"]} == {
        "worker-cuda-arm64": "ubuntu-24.04-arm", "relay-arm64": "ubuntu-24.04-arm", "relay-amd64": "ubuntu-24.04"}
    assert native["steps"][-1]["with"]["path"] == "handoff/"
    assert native["steps"][-2] == jobs["volunteer-runtime"]["steps"][-2]
    commands = "\n".join(step.get("run", "") for step in native["steps"])
    for token in ("cosign-linux-arm64", "cosign-linux-amd64", "sha256sum --check", "handoff/oci/blobs/sha256/",
                  "attest-blob", "verify-blob-attestation", "slsaprovenance1", "provenance.json", "sigstore.json",
                  "slsa.dsse.json", "SHA256SUMS", "target.json"):
        assert token in commands
    for sha in ("c84ae4e7cf6e53144927a255cc74f160d737d916332d2e78eec681ec33b90977",
                "51c91de4d1a42872db0067b48518175e8cb08f6c1d53c21bdc8cb1c552f53afe"):
        assert sha in commands


_ROOT = Path(__file__).absolute().parents[1]
_RELAY_DOCKERFILE = _ROOT / "docker/Dockerfile.pq-relay"


def _check_docker_imports(tmp_path, path, imports):
    text = path.read_text().replace("\\\n", " ")
    copies = "\n".join(re.findall(r"^COPY .+$", text, re.M))
    modules = sorted(set(re.findall(r"prismaquant/([A-Za-z0-9_]+\.py)\b", copies)))
    assert "dag_federated_r2_meter.py" in modules
    pkg = tmp_path / "prismaquant"
    pkg.mkdir()
    src_pkg = _ROOT / "prismaquant"
    for mod in modules:
        (pkg / mod).write_bytes((src_pkg / mod).read_bytes())
    extra = [p for p in sys.path if p and not (Path(p) / "prismaquant").is_dir()]
    probe = """
import json, pathlib, sys
stage = pathlib.Path(sys.argv[1]).resolve()
base = [p for p in sys.path if p and not (pathlib.Path(p) / 'prismaquant').is_dir()]
sys.path[:] = [str(stage)] + base + [p for p in json.loads(sys.argv[2]) if p not in base]
""" + imports + """
copied = {stage / 'prismaquant' / name for name in sys.argv[3:]}
for name, module in sys.modules.copy().items():
    if name == 'prismaquant' or name.startswith('prismaquant.'):
        assert pathlib.Path(module.__file__).resolve() in copied, (name, module.__file__)
print(main.__name__)
"""
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-u", "-c", probe, str(tmp_path), json.dumps(extra), *modules],
        capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == 0 and run.stdout.strip() == "main", run.stderr


@pytest.mark.parametrize("path", [_ROOT / "docker/Dockerfile.pq-worker", _ROOT / "docker/Dockerfile.pq-worker-rocm"])
def test_worker_dockerfiles_copy_complete_importable_entrypoint(tmp_path, path):
    _check_docker_imports(tmp_path, path, """
import prismaquant.wire_producer_contract
from prismaquant.pq_worker_daemon_v2 import main
from prismaquant.dag_federated_compute_entry import run_compute_child
assert callable(run_compute_child)
""")


def test_relay_dockerfile_copy_complete_importable_entrypoint(tmp_path):
    _check_docker_imports(tmp_path, _RELAY_DOCKERFILE, "from prismaquant.dag_federated_relay import main")
