"""BuildBuddy CPU tests. Each worker needs one CPU and 512 MiB. No network or GPU."""

from contextlib import closing
import ctypes
from dataclasses import FrozenInstanceError, asdict, replace
from itertools import count
import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock, call
import xml.etree.ElementTree as ET

import pytest
import yaml

from prismaquant import dag_federated_protocol as wire
from prismaquant.dag_boinc_adapter import (
    BoincAdvisoryOutcome, BoincServerSubmissionClient, build_boinc_workunit_payload, outbound_sender,
    record_advisory_boinc_result, validate_boinc_workunit_is_data_only, validate_signed_boinc_app_bundle,
)
from prismaquant.digests import file_sha256hex


ROOT = Path(__file__).absolute().parents[1]
DEPLOY = ROOT / "deploy/boinc"
PLAN = "buda_app_manifest.json"
MAIN = "pq_routed_encode_main.c"
WU = "pq_routed_encode_wu_template.xml"
RESULT = "pq_routed_encode_result_template.xml"
SEED = bytes(range(32))
URL = "https://boinc.example.org/pq/"
QUEUE = wire.TrustClass.PUBLIC_VOLUNTEER
NOW = 1800000000


@pytest.fixture
def golden():
    return wire.loads((ROOT / "tests/dag_fixtures/dag_federated_v2_golden.json").read_bytes())


@pytest.fixture
def bundle(golden):
    return wire.codec.encoded(dict(offer_ref=golden["boinc_offer"], work_manifest=golden["manifest"]))


def test_signed_single_offer_and_exact_wire_bytes(golden, bundle):
    ref = wire.BoincWorkOfferRef.parse(golden["boinc_offer"])
    manifest = wire.WorkManifestV2.parse(golden["manifest"])
    keys = dict(boinc_project_url=URL, controller_public_key=bytes.fromhex(golden["public_keys"]["controller"]))
    payload = build_boinc_workunit_payload(ref, manifest, **keys)
    name = "pq_0123456789abcdef0123456789abcdef"
    assert payload.argv == ["create_work", "--appname", "pq_routed_encode", "--wu_name", name, name + ".json"]
    assert payload.bundle == bundle
    assert validate_boinc_workunit_is_data_only({"offer_bundle.json": bundle}) == (ref, manifest)
    other = replace(manifest, cell_id="another").signed(SEED)
    with pytest.raises(ValueError, match="differ"):
        build_boinc_workunit_payload(ref, other, **keys)
    forged = replace(manifest, signature="0" * 128)
    with pytest.raises(ValueError, match="signature"):
        build_boinc_workunit_payload(replace(ref, manifest_sha256=forged.sha256).signed(SEED), forged, **keys)
    token = "a" * 64
    oversized = replace(ref, offer_id=token, boinc_wu_name="pq_" + token, boinc_result_name="pq_" + token + "_0")
    with pytest.raises(ValueError, match="offer_id"):
        build_boinc_workunit_payload(oversized.signed(SEED), manifest, **keys)


def test_only_one_nonexecutable_bundle(bundle, tmp_path):
    files = {"offer_bundle.json": bundle}
    for name in ("job.xml", "json.py", "run.sh", "Dockerfile", "../offer_bundle.json", "other.json"):
        with pytest.raises(ValueError):
            validate_boinc_workunit_is_data_only(files | {name: b""})
    for args in ("--device 0", " ", "-c pass"):
        with pytest.raises(ValueError, match="command line"):
            validate_boinc_workunit_is_data_only(files, args)
    for bad in (b"#!/bin/sh", b'{"offer_ref":{},' + bundle[1:], bundle[:-1] + b',"command_line":"sh"}',
                bundle.replace(b'"operation":', b'"script":"run.sh","operation":')):
        with pytest.raises(ValueError):
            validate_boinc_workunit_is_data_only({"offer_bundle.json": bad})
    path = tmp_path / "offer_bundle.json"
    path.write_bytes(bundle)
    path.chmod(0o601)
    with pytest.raises(ValueError, match="executable"):
        validate_boinc_workunit_is_data_only({path.name: path})


@pytest.fixture
def server():
    client = Mock(spec=BoincServerSubmissionClient)
    client.clock = Mock(return_value=NOW)
    client.relay = Mock(return_value=True)
    client.send = outbound_sender(client, boinc_project_url=URL, controller_public_key=wire.ed25519_public_key(SEED),
                                  clock=client.clock, relay_send=client.relay)
    return client


def test_publish_retries_and_relays_only_other_messages(server, golden, bundle):
    msg = dict(offer=golden["boinc_offer"], manifest=golden["manifest"])
    server.submit_workunit.side_effect = [TimeoutError(), None]
    assert server.send(QUEUE, 1, "offer_publish", msg) is False
    assert server.send(QUEUE, 1, "offer_publish", msg) is True
    name = msg["offer"]["boinc_wu_name"]
    argv = ["create_work", "--appname", "pq_routed_encode", "--wu_name", name, name + ".json"]
    server.clock.return_value = msg["offer"]["offer_expires_utc_s"]
    assert server.send(QUEUE, 1, "offer", msg) is True
    assert server.submit_workunit.call_args_list == [call(argv, bundle)] * 2
    assert server.send(QUEUE, 2, "grant", golden["lease_grant"]) is True
    assert server.send("TRUSTED_REMOTE_FLEET", 3, "offer", msg) is True
    assert server.relay.call_args_list == [call(QUEUE, 2, "grant", golden["lease_grant"]),
                                           call("TRUSTED_REMOTE_FLEET", 3, "offer", msg)]
    for bad in (msg | {"command_line": "sh"}, msg | {"offer": msg["offer"] | {"signature": "0" * 128}}):
        with pytest.raises(ValueError):
            server.send(QUEUE, 4, "offer", bad)


def test_replacement_never_acknowledges_a_failed_cancel(server, golden):
    previous = "a" * 32
    ref = replace(wire.BoincWorkOfferRef.parse(golden["boinc_offer"]), offer_generation=2,
                  supersedes_offer_id_or_none=previous).signed(SEED)
    msg = dict(offer=asdict(ref), manifest=golden["manifest"])
    server.cancel_workunit.side_effect = [OSError(), None]
    assert server.send(QUEUE, 1, "offer_replace", msg) is False
    server.submit_workunit.assert_not_called()
    assert server.send(QUEUE, 1, "offer_replace", msg) is True
    assert server.cancel_workunit.call_args_list == [call("pq_" + previous)] * 2
    assert server.submit_workunit.call_args.args[0][-2] == ref.boinc_wu_name
    server.relay.assert_not_called()


def test_fallback_cancel_retries_without_a_replacement(server, golden):
    ref = golden["boinc_offer"]
    msg = dict(kind="offer_cancel", offer_id=ref["offer_id"], workunit_name=ref["boinc_wu_name"])
    for invalid in (msg | {"workunit_name": "pq_" + "b" * 32}, msg | {"command_line": "sh"}):
        with pytest.raises(ValueError):
            server.send(QUEUE, 1, "offer_cancel", invalid)
    server.cancel_workunit.side_effect = [ConnectionError(), None]
    assert server.send(QUEUE, 1, "offer_cancel", msg) is False
    assert server.send(QUEUE, 1, "offer_cancel", msg) is True
    assert server.cancel_workunit.call_args_list == [call(ref["boinc_wu_name"])] * 2
    server.submit_workunit.assert_not_called()
    server.relay.assert_not_called()


@pytest.mark.parametrize("generations", [1, 2], ids=["fallback", "replace"])
def test_controller_retains_outbox_row_until_cancel_succeeds(tmp_path, monkeypatch, server, golden, generations):
    from prismaquant.dag_federated_backend import FederatedPullBackend

    numbers = count(1)
    monkeypatch.setattr(wire.secrets, "token_hex", lambda n: next(numbers).to_bytes(n, "big").hex())
    manifest = wire.WorkManifestV2.parse(golden["manifest"])
    consent = wire.VolunteerCampaignConsent.parse(golden["consent"])
    worker = wire.WorkerIdentity(consent.worker_key_id, QUEUE, (manifest.operation,))
    root = tmp_path.resolve() / "storage_pool" / "pq-campaigns"
    root.mkdir(parents=True)
    config = dict(keys={QUEUE: SEED}, workers=[(worker, bytes.fromhex(golden["public_keys"]["worker"]))],
                  project_url=URL, object_root=root, offer_s=10, max_generations=generations, send=server.send,
                  campaign_registry=Mock(authorize_work=Mock(return_value=None)))
    with closing(FederatedPullBackend(tmp_path / "state", clock=server.clock, v2=config)) as backend:
        controller = backend.v2
        first = controller.offer(manifest)
        assert first.offer_id == "0" * 31 + "1" and controller.reconcile_outbound()
        assert server.submit_workunit.call_args.args[0][-2] == first.boinc_wu_name
        server.clock.return_value = first.offer_expires_utc_s
        controller.sweep(manifest.sha256)
        pending = "SELECT * FROM v2_outbound"
        row, = backend.db.execute(pending)
        server.cancel_workunit.side_effect = [OSError(), None]
        assert controller.reconcile_outbound() is False
        assert backend.db.execute(pending).fetchall() == [row] and server.submit_workunit.call_count == 1
        assert controller.reconcile_outbound() and not backend.db.execute(pending).fetchall()
        assert server.cancel_workunit.call_args_list == [call(first.boinc_wu_name)] * 2
        server.relay.assert_not_called()
        if generations == 1:
            assert row["kind"] == "offer_cancel" and server.submit_workunit.call_count == 1
            return
        argv, raw = server.submit_workunit.call_args.args
        second, work = validate_boinc_workunit_is_data_only({"offer_bundle.json": raw})
        assert work == manifest and second.supersedes_offer_id_or_none == first.offer_id
        assert argv[-2] == second.boinc_wu_name and second.offer_generation == 2
        start = replace(wire.SupervisorStartRequest.parse(golden["supervisor_start"]), offer_id=second.offer_id,
                        requested_utc_s=server.clock()).signed(bytes(range(32, 64)))
        grant = controller.start(start, consent, wire.HardwareCapabilityRecord.parse(golden["capability"]))
        assert grant.boinc_offer_id_or_none == second.offer_id and controller.reconcile_outbound()
        assert server.relay.call_args.args[2] == "grant"
        assert wire.ControllerSignedLeaseGrant.parse(server.relay.call_args.args[3]) == grant
        before = backend.db.total_changes
        for name, code in [(second.boinc_result_name, 1)] * 2 + [("unknown\nclaim", -1)]:
            outcome = record_advisory_boinc_result(second.boinc_wu_name, name, code)
            assert outcome == BoincAdvisoryOutcome(second.boinc_wu_name, name, code)
            assert outcome.authority == "ADVISORY_ONLY"
            with pytest.raises(FrozenInstanceError):
                outcome.outcome_code = 0
        assert backend.db.total_changes == before
        assert not backend.db.execute("SELECT 1 FROM sqlite_master WHERE name='boinc_offers'").fetchone()


def test_static_release_matches_only_the_reviewed_application(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for path in DEPLOY.iterdir():
        shutil.copyfile(path, source / path.name)
    release = tmp_path / "release"
    output = subprocess.check_output(["/bin/sh", source / "build_static_launcher.sh", release], text=True, timeout=60)
    binary = release / "pq_routed_encode"
    digest = file_sha256hex(binary)
    assert output.split()[0] == digest

    def validate():
        validate_signed_boinc_app_bundle(source, release, binary_sha256=digest)

    validate()
    manifest = release / PLAN
    plan = wire.loads(manifest.read_bytes())
    native = plan["native"]
    assert native["main_program"] == binary.name and native["signed_app_files"] == [binary.name]
    assert native["sha256"] == digest and all(native[k] is True for k in ("static_linked", "no_wrapper_app", "no_job_xml"))
    assert "buda" not in plan and plan["buda_enabled"] is False
    assert "MUST NEVER sign any generic wrapper, shell script, or interpreter" in plan["signing"]
    assert plan["workunit_files"] == ["offer_bundle.json"] and plan["result_files"] == ["result.json"]
    assert plan["result_authority"] == "ADVISORY_ONLY" and plan["trust_class"] == "PUBLIC_VOLUNTEER"
    for bad in (plan | {"buda": {"main_program": "dockerwrapper"}}, plan | {"buda_enabled": True},
                plan | {"native": native | {"sha256": None}}, plan | {"native": native | {"static_linked": False}},
                plan | {"native": native | {"main_program": "WrapperApp"}},
                plan | {"native": native | {"signed_app_files": ["pq_routed_encode", "job.xml", "launcher.sh"]}}):
        manifest.write_bytes(wire.codec.encoded(bad))
        with pytest.raises(ValueError, match="manifest"):
            validate()
    manifest.write_bytes(wire.codec.encoded(plan))
    for folder in (release, source):
        for name in ("job.xml", "wrapper", "dockerwrapper", "pq_routed_encode_launcher.sh"):
            extra = folder / name
            extra.touch()
            with pytest.raises(ValueError):
                validate()
            extra.unlink()
    for name in (PLAN, MAIN, "build_static_launcher.sh", WU, RESULT):
        path = source / name
        saved = path.read_bytes()
        path.write_bytes(saved + b"<append_cmdline_args/>")
        with pytest.raises(ValueError, match="unapproved"):
            validate()
        path.write_bytes(saved)
    binary.write_bytes(b"#!/bin/sh\n")
    with pytest.raises(ValueError, match="binary"):
        validate()
    native["sha256"] = file_sha256hex(binary)
    manifest.write_bytes(wire.codec.encoded(plan))
    with pytest.raises(ValueError, match="static ELF"):
        validate_signed_boinc_app_bundle(source, release, binary_sha256=native["sha256"])


def test_deployment_limits_and_database_isolation():
    work = ET.parse(DEPLOY / WU).find("workunit")
    assert [node.text for node in work.findall("file_ref/open_name")] == ["offer_bundle.json"]
    assert work.find("file_ref/copy_file") is not None
    for tag in ("min_quorum", "target_nresults", "max_total_results", "max_success_results", "max_error_results"):
        assert work.findtext(tag) == "1"
    for tag, limit in (("delay_bound", 900), ("rsc_fpops_bound", 10**16),
                       ("rsc_memory_bound", 8 << 30), ("rsc_disk_bound", 2 << 30)):
        assert 0 < int(work.findtext(tag)) <= limit
    result = ET.parse(DEPLOY / RESULT)
    assert [node.text for node in result.findall(".//open_name")] == ["result.json"]
    assert result.findtext("file_info/max_nbytes") == "128" and result.find("result/file_ref/copy_file") is not None
    project = DEPLOY / "project_config.xml"
    config = ET.parse(project)
    assert config.findtext("config/key_dir") == "/run/boinc/keys"
    assert config.findtext("config/ignore_upload_certificates") == "0"
    assert config.findtext("config/no_web_account_creation") == "1"
    assert config.find("config/disable_web_account_creation") is None
    assert "sample_trivial_validator -app pq_routed_encode -d 3" in [node.text for node in config.findall(".//cmd")]
    assert "cs_scheduler.cpp:825" in project.read_text() and "TOFU" in project.read_text()
    compose = yaml.safe_load((DEPLOY / "docker-compose.boinc.yml").read_text())
    assert compose["networks"] == {"boinc_ingress": {}, "boinc_internal": {"internal": True}}
    server, db = compose["services"]["server"], compose["services"]["mysql"]
    assert db["networks"] == ["boinc_internal"] and "ports" not in db
    assert set(server["networks"]) == {"boinc_internal", "boinc_ingress"}
    assert "@sha256:" in server["image"] and server["restart"] == "no"
    assert server["ports"] == ["127.0.0.1:18080:80"]
    assert set(server["volumes"]) == {
        "upload_private:/run/boinc/keys:ro", "project:/home/boincadm/project",
        f"./{WU}:/home/boincadm/project/templates/pq_routed_encode_in:ro",
        f"./{RESULT}:/home/boincadm/project/templates/pq_routed_encode_out:ro",
    }
    assert db["volumes"] == ["database:/var/lib/mysql"]
    assert not any(key in server for key in ("environment", "env_file", "privileged", "devices", "gpus"))
    assert not any(s in str(compose) for s in ("docker.sock", "HF_TOKEN", "code_sign_private"))


def test_static_main_refuses_hostile_slot_and_discards_environment_and_arguments(tmp_path, bundle):
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc, "The BuildBuddy image must provide a C compiler and static libc."
    probe, report, marker = (tmp_path / name for name in ("probe", "report", "pwned"))
    launcher = tmp_path / "pq_routed_encode"
    slot = tmp_path / "slot"
    slot.mkdir()
    offer = slot / "offer_bundle.json"
    offer.write_bytes(bundle)

    def compile_fixture(target, source, *flags):
        subprocess.run([cc, *flags, "-x", "c", "-", "-o", target], input=source, text=True, check=True, timeout=60)

    # Record the exact execve arguments before an interpreter can change the environment.
    compile_fixture(probe, r"""#include <stdio.h>
int main(int argc, char **argv, char **env) {
    FILE *f = fopen(REPORT, "w");
    if (!f) return 1;
    for (int i = 0; i < argc; ++i) fprintf(f, "%s\n", argv[i]);
    fputc('\n', f);
    for (; *env; ++env) fprintf(f, "%s\n", *env);
    return fclose(f) != 0;
}
""", f"-DREPORT={json.dumps(str(report))}")
    library = slot / "x.so"
    compile_fixture(library, """#include <stdio.h>
__attribute__((constructor)) static void loaded(void) {
    FILE *f = fopen(MARKER, "w");
    if (f) fclose(f);
}
""", "-shared", "-fPIC", f"-DMARKER={json.dumps(str(marker))}")
    subprocess.run([cc, "-static", "-O2", "-Wall", "-Wextra", "-Werror", "-fstack-protector-strong",
                    f"-DPQ_PYTHON_BIN={json.dumps(str(probe))}", DEPLOY / MAIN, "-o", launcher], check=True, timeout=60)
    headers = subprocess.check_output(["readelf", "-W", "-l", launcher], text=True, timeout=30)
    assert "LOAD" in headers and "INTERP" not in headers and "DYNAMIC" not in headers

    def run(*, accepted=False):
        env = dict(LD_PRELOAD=str(library), LD_LIBRARY_PATH=str(library.parent), PATH=str(slot),
                   PYTHONPATH=str(slot) if library.parent == slot else "/evil", PYTHONSTARTUP="/evil.py",
                   PYTHONHOME="/evil", HF_TOKEN="forbidden", HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        result = subprocess.run([launcher, "--evil", "arg1"], cwd=slot, env=env, capture_output=True, timeout=30)
        assert not marker.exists()
        assert report.exists() == accepted
        assert (result.returncode == 0 if accepted else result.returncode > 0), result.stderr

    (slot / "job.xml").write_text("<job_desc/>")
    (slot / "json.py").write_text("raise RuntimeError\n")
    run()
    library = library.rename(tmp_path / "x.so")
    (slot / "job.xml").unlink()
    (slot / "json.py").unlink()
    for name in ("job.xml", "x.so", "x.so.1", "json.py", "json.pyc", "run.sh", "Dockerfile", "job.toml", "extra"):
        (slot / name).touch()
        run()
        (slot / name).unlink()
    run(accepted=True)
    argv, env = report.read_text().split("\n\n")
    assert argv.splitlines() == [str(probe), "-I", "-m", "prismaquant.pq_worker_daemon_v2",
                                 "--boinc-offer", "offer_bundle.json"]
    assert sorted(env.splitlines()) == sorted(["PATH=/usr/bin:/bin", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
                                                "PYTHONDONTWRITEBYTECODE=1", "HOME=/nonexistent", "LC_ALL=C"])
    report.unlink()
    offer.unlink()
    run()
    offer.symlink_to(DEPLOY / WU)
    run()
    offer.unlink()
    os.mkfifo(offer)
    run()
    offer.unlink()
    for bad in (b"", b"0" * ((1 << 20) + 1)):
        offer.write_bytes(bad)
        run()
    offer.write_bytes(bundle)
    offer.chmod(0o700)
    run()
    offer.chmod(0o600)
    for name in ("init_data.xml", "boinc_lockfile", "stderr.txt", "boinc_finish_called", "boinc_temporary_exit",
                 "result.json", "pq_routed_encode"):
        (slot / name).touch()
    offer.write_bytes(bundle.ljust(1 << 20))
    run(accepted=True)
    ctypes.CDLL(str(library))
    assert marker.exists(), "The test library must create the marker when loaded."
