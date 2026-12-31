"""CPU release checks. Each worker needs one CPU and 256 MiB. No network or GPU."""

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import re
import struct
import subprocess

import pytest
import yaml

from prismaquant import boinc_app_signing as app
from prismaquant import dag_federated_protocol as wire
from prismaquant import wire_producer_contract as producer
from prismaquant.digests import bytes_sha256hex


ROOT = Path(__file__).absolute().parents[1]
ISSUER = "https://token.actions.githubusercontent.com"
IDENTITY = "https://github.com/example/runtime/.github/workflows/release.yml@refs/tags/v2.9.0"
IMAGE, DSSE = "a" * 64, "b" * 64
REF = wire.SoftwareProvenanceRef(IMAGE, ISSUER, IDENTITY, DSSE, 8, "2.9.0")
POLICY = producer.ReleaseSigningPolicy(ISSUER, IDENTITY, DSSE, IMAGE, 8, "2.9.0")
SEEDS = [bytes([i]) * 32 for i in range(13)]
KEYS = [wire.ed25519_public_key(seed) for seed in SEEDS]
RSA = b"1024\n" + (b"b" * 64 + b"\n") * 4 + (b"0" * 64 + b"\n") * 3 + b"0" * 59 + b"10001\n.\n"
OFFLINE = {"rsa": RSA, "ed": KEYS[6]}
ONLINE = {"server": KEYS[7], "controller": KEYS[8], "relay": KEYS[12]}


@pytest.mark.parametrize("isa", [
    "sm_75", "sm_80", "sm_86", "sm_87", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_103", "sm_110",
    "sm_120", "sm_121", "sm_121a", "gfx90a", "gfx942", "gfx1030", "gfx1036", "gfx1100", "gfx1103",
    "gfx1150", "gfx1151", "gfx1200", "gfx1201",
])
def test_isa(isa):
    assert producer.validate_volunteer_gpu_isa(isa) == isa
    assert producer.validate_volunteer_encoder_isa(isa, encoding=False) == isa


@pytest.mark.parametrize("isa", [
    "sm_120", "sm_120a", "sm_121", "sm_121a", "gfx1100", "gfx1151", "gfx1201",
])
def test_qualified_encoder(isa):
    assert producer.validate_volunteer_encoder_isa(isa) == isa


@pytest.mark.parametrize("isa", [
    "sm_86", "sm_75", "gfx1030", "gfx90a", "gfx942",
    "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1152", "gfx1153", "gfx1200",
])
def test_discovery_only(isa):
    with pytest.raises(ValueError, match="lacks a qualified pqx-ext encoder kernel"):
        producer.validate_volunteer_encoder_isa(isa, encoding=True)


@pytest.mark.parametrize("isa", [
    None, 89, [], "", "sm_70", "sm_76", "sm_99", "sm_122", "sm_090", "sm_90x", "sm_121 ",
    "sm_121\n", "SM_75", "sm75", "gfx900", "gfx940", "gfx1037", "gfx1111", "gfx1202", "gfx90A", "gfx942:xnack+",
])
def test_unknown_isa(isa):
    with pytest.raises(ValueError, match="ISA"):
        producer.validate_volunteer_encoder_isa(isa, encoding=False)


def test_volunteer_isa_does_not_expand_wire_plan():
    assert producer.WIRE_GPU_ARCH == {"aarch64-cuda": "sm_121", "x86_64-rocm": "gfx1201", "x86_64-cuda": "sm_86"}
    assert producer.PRODUCER_IMAGE_ENV == "PACT_WIRE_PRODUCER_IMAGE"
    image = "registry.example/worker@sha256:" + IMAGE
    plan = {"producers": {"x86_64-cuda": image}, "serving": {"image": image}}
    assert producer.wire_producer_images(plan, plan) == plan["producers"]
    plan["producers"]["sm_75"] = image
    with pytest.raises(ValueError):
        producer.wire_producer_images(plan, plan)


def verify_ref(ref=REF, client="2.10.0", digest=IMAGE):
    app.verify_software_provenance(ref, trusted_policy=POLICY, observed_image_digest=digest, client_version=client)


def test_numeric_versions_and_exact_release_pins():
    verify_ref()
    verify_ref(client="2.9.0", digest="sha256:" + IMAGE)
    verify_ref(replace(REF, tuf_metadata_version=9, min_client_version="2.10.0"))
    for client in ("2.8.99", "2.9.0rc1", "bogus", "2.9.0\n"):
        with pytest.raises(ValueError):
            verify_ref(client=client)
    with pytest.raises(ValueError, match="client"):
        verify_ref(replace(REF, min_client_version="2.10.0"), client="2.9.0")
    for change in (dict(min_client_version="2.0.0"), dict(cosign_oidc_identity=IDENTITY + ".other"),
                   dict(cosign_oidc_issuer="https://other.example"), dict(slsa_v1_1_dsse_sha256=IMAGE),
                   dict(tuf_metadata_version=7), dict(image_or_wheel_sha256=DSSE)):
        with pytest.raises(ValueError):
            verify_ref(replace(REF, **change))
    with pytest.raises(ValueError, match="artifact"):
        verify_ref(digest=DSSE)
    with pytest.raises(ValueError, match="artifact"):
        verify_ref(replace(REF, image_or_wheel_sha256=DSSE), digest=DSSE)


def sign(metadata, *indices):
    return replace(metadata, signatures=tuple(
        app.TufSignature(KEYS[i].hex(), wire.sign_dsse_ed25519(metadata.payload_type, metadata.signed_bytes(), SEEDS[i]))
        for i in indices))


def elf(tag=1):
    header = struct.pack("<16sHHIQQQI6H", b"\x7fELF\x02\x01\x01", 2, 62, 1, 0x4000, 64, 0, 0, 64, 56, 2, 0, 0, 0)
    return header + b"".join(struct.pack("<II6Q", kind, 5, 0, 0x4000, 0, 176, 176, 1) for kind in (1, tag))


def release(data, ref=REF):
    bundle = app.BoincOfflineReleaseBundle(
        app_name="pq_routed_encode", app_version=901, launcher_elf_sha256=bytes_sha256hex(data),
        launcher_static_verified=True, buda_disabled=True, offline_code_sign_key_id="rsa", offline_ed25519_key_id="ed",
        boinc_signature_hex="c" * 256, ed25519_signature_hex="0" * 128, tuf_targets_version=8, software_provenance=ref)
    signature = wire.sign_dsse_ed25519(bundle.payload_type, bundle.signed_bytes(), SEEDS[6])
    return replace(bundle, ed25519_signature_hex=signature)


def metadata(bundle, data):
    old = app.TufRootMetadata(version=3, expires_utc_s=101, threshold=2, root_keys=tuple(k.hex() for k in KEYS[:3]),
                              targets_key=KEYS[3].hex(), snapshot_key=KEYS[4].hex(), timestamp_key=KEYS[5].hex(),
                              targets_version=7)
    root = sign(replace(old, version=4, targets_version=8, expires_utc_s=120), 0, 2)
    launcher = app.TufTarget(app.LAUNCHER, bytes_sha256hex(data), len(data), ISSUER, IDENTITY, "c" * 64, "2.9.0")
    runtime = app.TufTarget("pq-worker-cuda@sha256:" + IMAGE, IMAGE, 512, ISSUER, IDENTITY, DSSE, "2.9.0")
    targets = app.TufTargetsMetadata(version=8, expires_utc_s=110, targets=(launcher, runtime),
                                     bundle_sha256s=(bundle.sha256,))
    return old, root, sign(targets, 3)


@pytest.fixture(scope="module")
def signed():
    data = elf()
    bundle = release(data)
    return bundle, *metadata(bundle, data)


def test_canonical_immutable_metadata_and_two_of_three(signed):
    bundle, old, root, targets = signed
    for record in signed:
        assert type(record).parse(wire.loads(record.canonical_bytes())) == record
    with pytest.raises(FrozenInstanceError):
        bundle.buda_disabled = False
    assert app.verify_tuf_update(old, root, targets, now_utc_s=100).metadata == targets
    for bad in (sign(root, 0), sign(root, 0, 0), sign(root, 0, 3), replace(root, expires_utc_s=130)):
        with pytest.raises(ValueError):
            app.verify_tuf_update(old, bad, targets, now_utc_s=100)
    for bad in (sign(targets), sign(targets, 4), replace(targets, bundle_sha256s=(IMAGE,))):
        with pytest.raises(ValueError):
            app.verify_tuf_update(old, root, bad, now_utc_s=100)


def test_rotation_needs_both_quorums_and_disjoint_roles(signed):
    _, old, root, targets = signed
    rotated = replace(root, root_keys=tuple(k.hex() for k in KEYS[9:12]))
    app.verify_tuf_update(old, sign(rotated, 0, 1, 9, 10), targets, now_utc_s=100)
    for pair in ((0, 1), (9, 10)):
        with pytest.raises(ValueError, match="threshold"):
            app.verify_tuf_update(old, sign(rotated, *pair), targets, now_utc_s=100)
    for change in (dict(threshold=1), dict(threshold=4), dict(root_keys=(KEYS[0].hex(),) * 3),
                   dict(targets_key=root.timestamp_key), dict(snapshot_key=root.root_keys[1])):
        with pytest.raises(ValueError):
            replace(root, **change)
    swapped = replace(root, timestamp_key=root.snapshot_key, snapshot_key=root.timestamp_key)
    with pytest.raises(ValueError, match="roles"):
        app.verify_tuf_update(old, sign(swapped, 0, 2), targets, now_utc_s=100)


def test_expired_intermediate_still_needs_both_quorums_at_each_step(signed):
    _, old, root, targets = signed
    mid = sign(replace(root, expires_utc_s=99, root_keys=tuple(k.hex() for k in KEYS[9:12])), 0, 2, 9, 10)
    final = sign(replace(root, version=5), 9, 10, 0, 2)
    verified = app.verify_tuf_update(old, [mid, final], targets, now_utc_s=100)
    assert (verified.root, verified.metadata) == (final, targets)
    for pair in ((0, 2), (9, 10)):
        for chain in ((sign(mid, *pair), final), (mid, sign(final, *pair))):
            with pytest.raises(ValueError, match="threshold"):
                app.verify_tuf_update(old, chain, targets, now_utc_s=100)
    with pytest.raises(ValueError, match="rollback"):
        app.verify_tuf_update(old, (mid, sign(replace(final, targets_version=7), 9, 10, 0, 2)), targets, now_utc_s=100)


def test_restart_and_targets_only_update(signed):
    _, old, root, targets = signed
    verified = app.verify_tuf_update(old, root, targets, now_utc_s=100)
    assert app.verify_tuf_update(verified.root, (), targets, now_utc_s=101) == verified
    newer = sign(replace(targets, version=9), 3)
    assert app.verify_tuf_update(root, [], newer, now_utc_s=101).metadata == newer
    with pytest.raises(ValueError, match="rollback"):
        app.verify_tuf_update(root, (), sign(replace(targets, version=7), 3), now_utc_s=101)


def test_rollback_expiry_and_ambiguity(signed):
    _, old, root, targets = signed
    for bad in (replace(root, version=3), replace(root, version=5), replace(root, expires_utc_s=100)):
        with pytest.raises(ValueError):
            app.verify_tuf_update(old, sign(bad, 0, 2), targets, now_utc_s=100)
    with pytest.raises(ValueError, match="rollback"):
        app.verify_tuf_update(old, sign(replace(root, targets_version=6), 0, 2), targets, now_utc_s=100)
    with pytest.raises(ValueError, match="rollback"):
        app.verify_tuf_update(old, root, sign(replace(targets, version=7), 3), now_utc_s=100)
    with pytest.raises(ValueError, match="expired"):
        app.verify_tuf_update(old, root, targets, now_utc_s=110)
    with pytest.raises(ValueError, match="duplicate"):
        replace(targets, targets=targets.targets * 2)
    with pytest.raises(ValueError, match="digest"):
        replace(targets.targets[1], artifact_sha256=DSSE)


def verify_bundle(bundle, verified, data=elf(), *, keys=OFFLINE, forbidden=ONLINE, now=100):
    app.verify_boinc_release_bundle(bundle, tuf_targets=verified, trusted_code_sign_keys=keys,
                                    forbidden_server_keys=forbidden, observed_launcher_bytes=data, now_utc_s=now)


def test_required_launcher_and_current_metadata(signed):
    bundle, old, root, targets = signed
    verified = app.verify_tuf_update(old, root, targets, now_utc_s=100)
    with pytest.raises(TypeError, match="observed_launcher_bytes"):
        app.verify_boinc_release_bundle(bundle, tuf_targets=verified, trusted_code_sign_keys=OFFLINE,
                                        forbidden_server_keys=ONLINE, now_utc_s=100)
    with pytest.raises(ValueError, match="verify TUF"):
        verify_bundle(bundle, targets)
    for data in (None, bytearray(elf()), elf()[:-1] + b"x", elf()[:-1]):
        with pytest.raises(ValueError, match="bytes"):
            verify_bundle(bundle, verified, data)
    with pytest.raises(ValueError, match="expired"):
        verify_bundle(bundle, verified, now=110)
    early = sign(replace(root, expires_utc_s=105), 0, 2)
    with pytest.raises(ValueError, match="expired"):
        verify_bundle(bundle, app.verify_tuf_update(old, early, targets, now_utc_s=100), now=105)


def test_offline_signature_and_key_separation(signed):
    bundle, old, root, targets = signed
    verified = app.verify_tuf_update(old, root, targets, now_utc_s=100)
    for role in ONLINE:
        incomplete = ONLINE.copy()
        del incomplete[role]
        with pytest.raises(ValueError, match="online roles"):
            verify_bundle(bundle, verified, forbidden=incomplete)
        for key in OFFLINE.values():
            with pytest.raises(ValueError, match="reused"):
                verify_bundle(bundle, verified, forbidden={**ONLINE, role: key})
    for forbidden in (list(ONLINE.values()), dict(ONLINE, extra=KEYS[9]), dict(ONLINE, server=b"bad")):
        with pytest.raises(ValueError):
            verify_bundle(bundle, verified, forbidden=forbidden)
    for keys in (dict(OFFLINE, rsa=KEYS[9]), dict(OFFLINE, ed=RSA), dict(OFFLINE, rsa=RSA.replace(b"b", b"0")),
                 dict(OFFLINE, rsa=RSA.replace(b"10001", b"00001"))):
        with pytest.raises(ValueError, match="RSA"):
            verify_bundle(bundle, verified, keys=keys)
    with pytest.raises(ValueError, match="reused"):
        verify_bundle(bundle, verified, keys=dict(OFFLINE, ed=KEYS[4]))
    with pytest.raises(ValueError, match="signature"):
        verify_bundle(bundle, verified, keys=dict(OFFLINE, ed=KEYS[9]))


@pytest.fixture
def crypt_prog(monkeypatch):
    results = []

    def verify(args, *, cwd, timeout, capture_output):
        assert args == ["crypt_prog", "-verify", "pq_routed_encode", "signature", "key"]
        assert timeout == 30 and capture_output
        assert (cwd / "pq_routed_encode").read_bytes() == elf()
        assert (cwd / "signature").read_bytes() == (b"c" * 64 + b"\n") * 4 + b".\n"
        assert (cwd / "key").read_bytes() == RSA
        return subprocess.CompletedProcess(args, *results.pop(0))

    monkeypatch.setattr(app.subprocess, "run", verify)
    return results


def test_one_update_binds_both_gpu_releases(signed, crypt_prog):
    cuda, old, root, targets = signed
    amd = replace(targets.targets[1], logical_name="pq-worker-rocm@sha256:" + DSSE,
                  artifact_sha256=DSSE, slsa_v1_1_dsse_sha256=IMAGE)
    rocm = release(elf(), amd.provenance(8))
    both = replace(targets, targets=(*targets.targets, amd), bundle_sha256s=(cuda.sha256, rocm.sha256))
    verified = app.verify_tuf_update(old, root, sign(both, 3), now_utc_s=100)
    for bundle in (cuda, rocm):
        crypt_prog.append((0, b"signature is valid\n"))
        verify_bundle(bundle, verified)
        assert not crypt_prog


def test_tampered_bundle_even_with_fresh_targets(signed):
    bundle, old, root, targets = signed
    for change in (dict(boinc_signature_hex="a" * 128), dict(ed25519_signature_hex="A" * 128)):
        with pytest.raises(ValueError, match="signature"):
            replace(bundle, **change)
    for change in (dict(app_name="wrapper"), dict(app_version=902), dict(launcher_static_verified=False),
                   dict(buda_disabled=False), dict(launcher_elf_sha256=IMAGE), dict(boinc_signature_hex="0" * 256),
                   dict(ed25519_signature_hex="0" * 128), dict(offline_ed25519_key_id="unknown"),
                   dict(offline_code_sign_key_id="unknown"), dict(tuf_targets_version=9),
                   dict(software_provenance=replace(REF, cosign_oidc_identity="another"))):
        bad = replace(bundle, **change)
        updated = sign(replace(targets, bundle_sha256s=(bad.sha256,)), 3)
        with pytest.raises(ValueError):
            verify_bundle(bad, app.verify_tuf_update(old, root, updated, now_utc_s=100), elf())
    with pytest.raises(ValueError, match="bundle digest"):
        verify_bundle(replace(bundle, app_version=903), app.verify_tuf_update(old, root, targets, now_utc_s=100))


def test_crypt_prog_file_protocol_and_rejection(signed, crypt_prog):
    bundle, old, root, targets = signed
    output = (b"c" * 64 + b"\n") * 4 + b".\n"
    assert app.crypt_prog_signature_hex(output) == bundle.boinc_signature_hex
    with pytest.raises(ValueError):
        app.crypt_prog_signature_hex(output + b"trailing")
    verified = app.verify_tuf_update(old, root, targets, now_utc_s=100)
    for result in ((1, b"signature is valid\n"), (0, b"signature is invalid\n")):
        crypt_prog.append(result)
        with pytest.raises(ValueError, match="crypt_prog signature"):
            verify_bundle(bundle, verified)


def test_offline_sigstore_handoff_checks_the_envelope_and_subject(signed, monkeypatch, tmp_path):
    launcher, runtime = signed[-1].targets
    assert runtime.policy(8) == POLICY and runtime.provenance(8) == REF
    proof = b'{"dsseEnvelope":{"payload":"e30="}}'
    target = replace(launcher, slsa_v1_1_dsse_sha256=bytes_sha256hex(b'{"payload":"e30="}'))
    trusted = tmp_path / "roots.json"

    statuses = [0, 1]

    def verify(args, *, timeout):
        assert timeout == 30
        assert args[:4] == ["cosign", "verify-blob-attestation", "--type", "slsaprovenance1"]
        assert args[args.index("--certificate-identity") + 1] == IDENTITY
        assert args[args.index("--certificate-oidc-issuer") + 1] == ISSUER
        assert args[args.index("--trusted-root") + 1] == trusted
        assert args[args.index("--bundle") + 1].read_bytes() == proof
        assert args[-1].read_bytes() == elf()
        return subprocess.CompletedProcess(args, statuses.pop(0))

    monkeypatch.setattr(app.subprocess, "run", verify)
    with pytest.raises(ValueError, match="DSSE"):
        target.verify_attestation(elf(), proof.replace(b"e30=", b"e31="), trusted_root=trusted)
    with pytest.raises(ValueError, match="bytes"):
        target.verify_attestation(elf(3), proof, trusted_root=trusted)
    target.verify_attestation(elf(), proof, trusted_root=trusted)
    with pytest.raises(ValueError, match="Cosign"):
        target.verify_attestation(elf(), proof, trusted_root=trusted)
    assert not statuses


@pytest.mark.parametrize("data", [elf(3), elf(2), elf()[:90], b"#!/bin/sh\n"])
def test_even_a_signed_dynamic_or_invalid_elf_fails(data):
    bundle = release(data)
    verified = app.verify_tuf_update(*metadata(bundle, data), now_utc_s=100)
    with pytest.raises(ValueError, match="ELF"):
        verify_bundle(bundle, verified, data)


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


def test_native_image_pins():
    from tools.pqx_wheel_handoff import check_repo_pins

    pins = check_repo_pins(ROOT)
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
        for token in ("--mount=type=bind,source=.,target=/src,readonly", "sha256sum --check",
                      "chmod 0444 /opt/prismaquant/pqx-ext-wheel.sha256"):
            assert token in image
    relay = (images / "Dockerfile.pq-relay").read_text()
    for token in ("USER 65532:65532", "HEALTHCHECK", "8443/healthz", '"--host", "0.0.0.0", "--port", "8443"',
                  "prismaquant.dag_federated_relay", "/var/lib/prismaquant/relay"):
        assert token in relay
    assert all("--only-binary=:all:" in line for image in (cuda, rocm, relay)
               for line in image.splitlines() if "pip install" in line)


@pytest.mark.parametrize("isa,uma", [("gfx1151", True), ("sm_121", True), ("sm_120", False)])
def test_device_memory_and_qualification_evidence(isa, uma):
    from types import SimpleNamespace as Obj
    cuda = Obj(is_available=lambda: True, get_device_properties=lambda i: {2: Obj(gcnArchName=isa + ":xnack-")}[i],
               get_device_capability=lambda i: {2: (12, int(isa[-1]))}[i], mem_get_info=lambda i: {2: (5, 8)}[i])
    torch = Obj(cuda=cuda, version=Obj(hip=isa.startswith("gfx")))
    assert producer.probed_wire_gpu_arch(torch, device=2) == isa
    domain = producer.detect_device_memory_domain(2, torch_module=torch)
    assert domain["is_uma"] == uma and domain["vram_free_bytes"] == 5
    assert not uma or domain["host_spill_bytes"] == 0
    role = dict(image="example.org/worker@sha256:" + IMAGE, kernel=DSSE, numeric_class=isa, rate=1.5)
    host = dict(host="new", device=isa, gpus=1, shares_per_gpu=1, device_bytes=8, host_bytes=0 if uma else 4,
                uma=uma, platform="x86_64-rocm" if isa.startswith("gfx") else "aarch64-cuda",
                qualifications={"encode": role})
    proof = producer.measured_host_evidence(host, "encode", schema="prismaquant.host_evidence.v1")
    assert proof["image"] == role["image"] and proof["device"] == isa and proof["rate"] == 1.5
