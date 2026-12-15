"""The owned container lifetime: one captured CID, failed start, cancel, cleanup, evidence."""
import hashlib
import importlib
import json
import signal

import pytest

from container_admission import ADMISSION
from fake_podman import CID, calls, install

runner = importlib.import_module("tools.tessera_campaign_container")
IMAGE = "sha256:" + "b" * 64


def spec():
    return {"container": {"image": "qualified:fixed", "mounts": []}, "env": {}}


def launch(tmp_path, **kwargs):
    record_dir = tmp_path / "record"
    record_dir.mkdir(exist_ok=True)
    return runner.run_owned_container(
        spec(), ["python3", "-c", "pass"], cwd="/snapshot", image_id=IMAGE, content_sha256="c" * 64,
        admission={**ADMISSION, "record_dir": str(record_dir)}, record_dir=record_dir, environ={}, **kwargs), record_dir


def record_of(record_dir):
    return json.loads((record_dir / "container.json").read_text())


def test_positive_run_captures_the_cid_inspects_and_removes_it(monkeypatch, tmp_path, capsys):
    install(monkeypatch, runner, tmp_path)
    code, record_dir = launch(tmp_path)
    record = record_of(record_dir)
    assert code == 0 and record["cid"] == CID and record["removed"] is True and not record["cleanup_errors"]
    assert record["schema"] == runner.EXECUTION_SCHEMA and record["gpus"] == 0
    assert record["affinity"] == ADMISSION["affinity"] and record["memory_gib"] == 16
    assert record["inspection"] == {"Id": CID, "Image": "b" * 64, "CpusetCpus": "21,22,23,30", "Devices": []}
    assert set(record) == {"schema", "job_id", "launch_sha256", "source", "image", "cidfile", "cid", "affinity",
                           "memory_gib", "gpus", "creation_returncode", "inspection", "returncode",
                           "interrupted_signal", "cleanup_errors", "removed"}
    verbs = [c[0] for c in calls(tmp_path)]
    assert verbs[:3] == ["create", "inspect", "start"] and verbs[-1] == "container"
    out = capsys.readouterr().out.splitlines()[-1]
    path = record_dir / "container.json"
    assert out == f"campaign container evidence {path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}"


def test_the_record_with_its_cidfile_exists_before_create(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    seen = {}
    real = runner.subprocess.run

    def spy(argv, **kwargs):
        if argv[1] == "create":
            seen["record"] = json.loads((tmp_path / "record" / "container.json").read_text())
        return real(argv, **kwargs)
    monkeypatch.setattr(runner.subprocess, "run", spy)
    launch(tmp_path)
    assert seen["record"]["cid"] is None and seen["record"]["cidfile"].endswith("container.cid")


def test_a_payload_failure_passes_through_and_the_container_is_still_removed(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path, start_rc=7)
    code, record_dir = launch(tmp_path)
    record = record_of(record_dir)
    assert code == 7 and record["returncode"] == 7 and record["removed"] is True


def test_failed_start_records_the_unknown_scope_and_exits_92(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    (tmp_path / "create.fail").write_text("")
    code, record_dir = launch(tmp_path)
    record = record_of(record_dir)
    assert code == runner.EXIT_CREATE_FAILED and record["cid"] is None and record["creation_returncode"] == 125
    assert any("create failed" in error for error in record["cleanup_errors"])
    assert [c[0] for c in calls(tmp_path)] == ["create"]  # nothing was ever stopped or removed


def test_a_wrong_cpuset_or_a_device_is_refused_and_the_owned_cid_is_removed(monkeypatch, tmp_path):
    for case, kwargs in (("cpuset", dict(cpuset="1,2")), ("device", dict(devices=[{"PathOnHost": "/dev/nvidia0"}]))):
        directory = tmp_path / case
        directory.mkdir()
        install(monkeypatch, runner, directory, **kwargs)
        code, record_dir = launch(directory)
        record = record_of(record_dir)
        assert code == runner.EXIT_CREATE_FAILED, case
        assert record["cid"] == CID and record["removed"] is True, case
        assert "start" not in [c[0] for c in calls(directory)], case


def test_a_wrong_image_is_refused(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path, image="sha256:" + "d" * 64)
    code, record_dir = launch(tmp_path)
    assert code == runner.EXIT_CREATE_FAILED and record_of(record_dir)["removed"] is True


def test_a_clean_payload_with_failed_cleanup_is_not_a_success(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    (tmp_path / "rm.fail").write_text("")
    code, record_dir = launch(tmp_path)
    record = record_of(record_dir)
    assert code == runner.EXIT_CLEANUP_FAILED and record["removed"] is False
    assert any(error.startswith("rm:") for error in record["cleanup_errors"])


def test_interruption_stops_and_removes_only_the_captured_cid(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    (tmp_path / "start.sleep").write_text("")
    popen = runner.subprocess.Popen

    class InterruptOnAttach(popen):
        def wait(self, timeout=None):
            if self.args[1] == "start" and timeout is None:
                signal.raise_signal(signal.SIGTERM)
            return super().wait(timeout)

    monkeypatch.setattr(runner.subprocess, "Popen", InterruptOnAttach)
    code, record_dir = launch(tmp_path)
    record = record_of(record_dir)
    assert code == 128 + signal.SIGTERM and record["interrupted_signal"] == signal.SIGTERM
    assert record["removed"] is True and not record["cleanup_errors"]
    touched = {c[-1] for c in calls(tmp_path) if c[0] in ("stop", "rm", "container")}
    assert touched == {CID}
    stop = next(c for c in calls(tmp_path) if c[0] == "stop")
    assert stop[:3] == ("stop", "--time", "1")  # inside the native kill grace


def test_a_normal_exit_keeps_the_g01_stop_time(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    launch(tmp_path)
    stop = next(c for c in calls(tmp_path) if c[0] == "stop")
    assert stop[:3] == ("stop", "--time", "2")


def test_an_existing_record_or_cidfile_refuses_before_any_podman_call(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    (record_dir / "container.cid").write_text(CID)
    with pytest.raises(RuntimeError, match="already exists"):
        launch(tmp_path)
    assert calls(tmp_path) == []


def test_a_cidfile_replaced_by_a_symlink_is_not_followed(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    cidfile = tmp_path / "c.cid"
    cidfile.symlink_to(tmp_path / "elsewhere")
    record = {"cidfile": str(cidfile), "cid": None, "cleanup_errors": [], "removed": False}
    runner._cleanup_container(record)
    assert record["removed"] is False and any("symlink" in e for e in record["cleanup_errors"])
    assert calls(tmp_path) == []


@pytest.mark.parametrize("absent", [False, True])
def test_attach_and_stop_timeouts_leave_time_to_remove_and_verify(monkeypatch, tmp_path, absent):
    install(monkeypatch, runner, tmp_path)
    cache, bank = tmp_path / "cache", tmp_path / "bank"
    cache.mkdir()
    bank.mkdir()
    monkeypatch.setattr(runner, "_prepare_pact_kernel_cache", lambda *_: cache)
    monkeypatch.setattr(runner, "_prepare_pact_built_bank", lambda *_: bank)
    now, attempts = [0], []
    monkeypatch.setattr(runner, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    run, spawn = runner.subprocess.run, runner.subprocess.Popen

    class Attach:
        def wait(self, timeout=None):
            if timeout is None:
                signal.raise_signal(signal.SIGTERM)
            now[0] += timeout
            raise runner.subprocess.TimeoutExpired("attach", timeout)

        def poll(self):
            return None

        def kill(self):
            pass

    def invoke(argv, **kwargs):
        if argv[1] not in ("stop", "rm", "container"):
            return run(argv, **kwargs)
        attempts.append((argv[1], argv[-1]))
        now[0] += kwargs["timeout"]
        if argv[1] == "container" and absent:
            return runner.subprocess.CompletedProcess(argv, 1)
        raise runner.subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "Popen", lambda argv, **kw: Attach() if argv[1] == "start" else spawn(argv, **kw))
    monkeypatch.setattr(runner.subprocess, "run", invoke)
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert attempts == [("stop", CID), ("rm", CID), ("container", CID)]
    assert code == 128 + signal.SIGTERM and record["cid"] == CID
    assert record["removed"] is absent and cache.exists() == bank.exists() == (not absent)
    assert [error.split(":")[0] for error in record["cleanup_errors"]][:3] == ["attach", "stop", "rm"]


@pytest.fixture
def cleanup(monkeypatch, tmp_path):
    install(monkeypatch, runner, tmp_path)
    cache, bank = tmp_path / "pact-kernel-cache", tmp_path / "pact-built-bank"
    cache.mkdir()
    bank.mkdir()
    monkeypatch.setattr(runner, "_prepare_pact_kernel_cache", lambda *_: cache)
    monkeypatch.setattr(runner, "_prepare_pact_built_bank", lambda *_: bank)
    run = runner.subprocess.run

    class Clock:
        now = 1112.5  # Payload time does not consume the cleanup budget.

        def monotonic(self):
            return self.now

        def sleep(self, delay):
            sleeps.append(delay)
            self.now += delay

    clock = Clock()
    monkeypatch.setattr(runner, "time", clock)
    attempts, sleeps = [], []

    def script(*, stop=3, rm, exists):
        replies = {"rm": iter(rm), "container": iter(exists)}

        def invoke(argv, **kwargs):
            verb = argv[1]
            if verb not in ("stop", "rm", "container"):
                return run(argv, **kwargs)
            assert argv[-1] == CID
            timeout = kwargs["timeout"]
            assert timeout > 0
            attempts.append((verb, timeout))
            reply = stop if verb == "stop" else next(replies[verb])
            if reply == "timeout":
                clock.now += timeout
                raise runner.subprocess.TimeoutExpired(argv, timeout)
            if verb == "stop" and isinstance(reply, int):
                assert timeout >= stop
                clock.now += stop
                reply = 0
            if isinstance(reply, str):
                return runner.subprocess.CompletedProcess(argv, 1, stderr=reply)
            return runner.subprocess.CompletedProcess(argv, reply)

        monkeypatch.setattr(runner.subprocess, "run", invoke)
        return attempts, sleeps

    return script


def test_slow_stop_leaves_time_for_two_removals_and_verification(cleanup, tmp_path):
    attempts, sleeps = cleanup(rm=["timeout", 0], exists=[0, 0, 1])
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert attempts == [("stop", 10), ("rm", 15), ("container", 27), ("container", 26.75),
                        ("rm", 15), ("container", 26.75)]
    assert sleeps == [0.25]
    assert code == 0 and record["removed"] is True and record["cleanup_errors"] == []
    assert not (tmp_path / "pact-kernel-cache").exists()
    assert not (tmp_path / "pact-built-bank").exists()


@pytest.mark.parametrize("exists", [[1], [0, 1]])
@pytest.mark.parametrize("result", [
    0, "timeout", "container is in state Removing", 'container state "removing"',
    "container is removing", "container is already being removed", "Device or resource busy",
    "No such container", "container has already been removed", f"Storage for container {CID} already removed",
])
def test_absence_confirms_removal_without_another_rm(cleanup, tmp_path, result, exists):
    attempts, sleeps = cleanup(rm=[result], exists=exists)
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert [verb for verb, _ in attempts] == ["stop", "rm"] + ["container"] * len(exists)
    assert sleeps == [0.25] * (len(exists) - 1)
    assert code == 0 and record["removed"] is True and record["cleanup_errors"] == []
    assert not (tmp_path / "pact-kernel-cache").exists()


def test_removal_deadline_preserves_evidence_and_both_caches(cleanup, tmp_path):
    attempts, sleeps = cleanup(rm=[0] * 4 + ["timeout"] * 3, exists=[0] * 13)
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert sleeps == [0.25, 0.5, 1, 2, 2, 2]
    assert attempts[-2:] == [("rm", 2.25), ("container", 2)]
    assert code == runner.EXIT_CLEANUP_FAILED == 91 and record["removed"] is False
    assert "container absence unconfirmed (exit 0)" in record["cleanup_errors"]
    assert any("timed out" in error for error in record["cleanup_errors"])
    assert (tmp_path / "pact-kernel-cache").is_dir() and (tmp_path / "pact-built-bank").is_dir()


@pytest.mark.parametrize("probe", [125, "timeout"])
def test_unknown_presence_stops_retries_and_keeps_the_rm_error(cleanup, tmp_path, probe):
    detail = "container is in state Removing"
    attempts, sleeps = cleanup(rm=[detail], exists=[0, probe])
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert sleeps == [0.25] and attempts[-1][0] == "container"
    assert code == runner.EXIT_CLEANUP_FAILED and record["removed"] is False
    assert record["cleanup_errors"][0] == f"rm: {detail}"
    assert ("exit 125" if probe == 125 else "timed out") in record["cleanup_errors"][2]


@pytest.mark.parametrize("exists", [0, 1])
@pytest.mark.parametrize("suffix", ["", " root filesystem"])
def test_permanent_refusal_verifies_once_without_waiting(cleanup, tmp_path, exists, suffix):
    detail = f"Error: removing container {CID}{suffix}: permission denied"
    attempts, sleeps = cleanup(rm=[detail], exists=[exists])
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert [verb for verb, _ in attempts] == ["stop", "rm", "container"] and not sleeps
    assert code == runner.EXIT_CLEANUP_FAILED == 91 and record["removed"] is (exists == 1)
    expected = [f"rm: {detail}"]
    if exists == 0:
        expected += ["container absence unconfirmed (exit 0)", *retained_cache_errors(tmp_path)]
    assert record["cleanup_errors"] == expected


def retained_cache_errors(tmp_path):
    return [f"{name}: retained {tmp_path / name} because container removal was not confirmed"
            for name in ("pact-kernel-cache", "pact-built-bank")]


def test_stalled_clock_checks_presence_and_stops_retries(cleanup, monkeypatch, tmp_path):
    attempts, _ = cleanup(rm=["container is in state Removing"], exists=[0, 0])
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert [verb for verb, _ in attempts] == ["stop", "rm", "container", "container"]
    assert code == runner.EXIT_CLEANUP_FAILED and record["removed"] is False
    assert record["cleanup_errors"] == [
        "rm: container is in state Removing", "container absence unconfirmed (exit 0)",
        "container absence unconfirmed (exit 0)", *retained_cache_errors(tmp_path),
    ]


def test_stop_error_fails_cleanup_even_after_removal(cleanup, tmp_path):
    attempts, sleeps = cleanup(stop="permission denied", rm=[0], exists=[1])
    code, directory = launch(tmp_path)
    record = record_of(directory)
    assert [verb for verb, _ in attempts] == ["stop", "rm", "container"] and not sleeps
    assert code == runner.EXIT_CLEANUP_FAILED == 91 and record["removed"] is True
    assert record["cleanup_errors"] == ["stop: permission denied"]


@pytest.mark.parametrize("signal_number, budget, timeouts", [
    (None, None, [10, 15, 20]),
    (None, 4.5, [1, 3.3, 0.2]),
    (signal.SIGTERM, None, [2.5, 1, 0.5]),
])
def test_hung_stop_reserves_removal_and_verification(cleanup, tmp_path, signal_number, budget, timeouts):
    attempts, sleeps = cleanup(stop="timeout", rm=["timeout"], exists=[1])
    record = dict(cidfile=str(tmp_path / "c.cid"), cid=CID, interrupted_signal=signal_number, cleanup_errors=[])
    runner._cleanup_container(record, cleanup_budget_seconds=budget)
    assert [verb for verb, _ in attempts] == ["stop", "rm", "container"] and not sleeps
    assert [timeout for _, timeout in attempts] == pytest.approx(timeouts)
    assert record["removed"] is True
    expected = ["stop", "rm"] if signal_number else ["stop"]
    assert [error.split(":")[0] for error in record["cleanup_errors"]] == expected


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf"), True, "4"])
def test_invalid_cleanup_budget_is_refused(budget):
    with pytest.raises(ValueError, match="cleanup_budget_seconds"):
        runner._cleanup_container({}, cleanup_budget_seconds=budget)
