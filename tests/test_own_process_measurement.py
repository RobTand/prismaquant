"""Child-inclusive evidence for the suite cost census (PQ #2803)."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import pstats
import signal
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
ISOLATED = Path("tests/own_process_samples/sample_isolated.py")
SAMPLES = ROOT / ISOLATED.parent
EXPECTED = {
    "test_passes": (None, ""), "test_param[1]": (None, ""),
    "test_param[2]": (None, ""), "test_shared": (None, ""),
    "test_fails": ("failure", "sample failure text 7f3a"),
    "test_skips": ("skipped", "sample skip reason 91c2"),
    "test_xfails": ("xfailed", "sample xfail reason 4be0"),
}


def _session(tmp_path, *, workers=0, measure=True, coverage_file=None):
    out = tmp_path / "out"
    out.mkdir(parents=True)
    junit = tmp_path / "junit.xml"
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("PYTEST_")
           and name not in {"PQ_OWN_PROCESS_MEASURE", "PQ_OWN_PROCESS_REPORT"}}
    env.update(OWN_PROCESS_SAMPLE_OUT=str(out), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    if measure:
        env["PQ_OWN_PROCESS_MEASURE"] = "1"
    extra = ["-p", "xdist", "-n", str(workers)] if workers else []
    if coverage_file is not None:
        env["COVERAGE_FILE"] = str(coverage_file)
        extra += ["-p", "pytest_cov", f"--cov={SAMPLES}", "--cov-context=test", "--cov-report="]
    argv = [sys.executable, "-s", "-m", "pytest", "-q", "--no-header",
            "-p", "no:cacheprovider", "-c", str(ROOT / "pytest.ini"),
            "--rootdir", str(ROOT), "--basetemp", str(tmp_path / "base"),
            f"--junitxml={junit}", "-k", "not deselected", *extra,
            str(ROOT / ISOLATED), str(SAMPLES / "sample_shared.py")]
    with subprocess.Popen(argv, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True) as proc:
        try:
            output, _ = proc.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
            pytest.fail(f"the sample session ran past 900 s:\n{output[-4000:]}")
    assert proc.returncode == 1 and junit.is_file(), output
    cases = {case.get("name"): case for case in ET.parse(junit).iter("testcase")}
    assert set(cases) == set(EXPECTED), output
    for name, (expected, message) in EXPECTED.items():
        case = cases[name]
        detail = next((element for tag in ("failure", "error", "skipped")
                       if (element := case.find(tag)) is not None), None)
        if expected is None:
            assert detail is None, output
            continue
        assert detail is not None, output
        outcome = {"error": "failure", "pytest.xfail": "xfailed"}.get(
            detail.get("type") if detail.tag == "skipped" else detail.tag, detail.tag)
        assert outcome == expected, output
        assert message in (detail.get("message") or "") + (detail.text or ""), output
    return out


@pytest.mark.parametrize("returncode", [0, 7], ids=["passed", "unexpected-exit"])
def test_diagnostic_write_failure_does_not_relaunch_finished_child(
        tmp_path, monkeypatch, returncode):
    import conftest

    monkeypatch.setenv("PQ_OWN_PROCESS_MEASURE", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    root = tmp_path / "own-process"
    launches, failures, terminals = [], [], []
    original_write = Path.write_text
    nodeids = ("sample.py::test_passes",)

    def write(path, content, *args, **kwargs):
        if path.name.endswith(".child-measurement.json") and not failures:
            failures.append(path)
            raise OSError(errno.ENOSPC, "injected diagnostic write failure")
        return original_write(path, content, *args, **kwargs)

    def child(argv, **kwargs):
        launches.append(argv)
        rows = [{"nodeid": nodeids[0], "when": phase, "outcome": "passed",
                 "duration": 0.0} for phase in ("setup", "call", "teardown")]
        Path(kwargs["env"]["PQ_OWN_PROCESS_REPORT"]).write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        return SimpleNamespace(returncode=returncode)

    config = SimpleNamespace(
        _tmp_path_factory=SimpleNamespace(getbasetemp=lambda: tmp_path),
        option=SimpleNamespace(), rootpath=tmp_path, inipath=None)
    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(conftest.subprocess, "run", child)
    errors = []
    for _ in range(2):
        try:
            conftest._run_own_process(config, nodeids)
        except OSError as exc:
            errors.append(exc)
        terminals.append([json.loads(path.read_text())
                          for path in root.glob("*.done.json")])

    assert len(failures) == 1 and errors[0].errno == errno.ENOSPC
    assert len(launches) == 1, "missing diagnostics relaunched a completed child"
    state = {"returncode": returncode, "error": None}
    assert terminals == [[state], [state]]
    monkeypatch.delenv("PQ_OWN_PROCESS_MEASURE")
    result = conftest._run_own_process(config, nodeids)
    assert len(launches) == 1 and result["state"] == state
    assert result["outcomes"][nodeids[0]]["outcome"] == (
        "passed" if returncode == 0 else "failed")


@pytest.mark.parametrize("workers", [0, 2], ids=["serial", "xdist"])
def test_measurement_retains_child_phases_and_profile(tmp_path, workers):
    if workers:
        pytest.importorskip("xdist")
    out = _session(tmp_path, workers=workers)
    assert len((out / "child-imports").read_text().split()) == 1

    root = tmp_path / "base" / "own-process"
    metrics = [json.loads(path.read_text())
               for path in root.glob("*.measurement.json")]
    assert metrics, "the parent omitted its isolated child's cost"
    executed = [row for row in metrics if row["executed_child"]]
    assert len(executed) == 1
    assert all(row["child_returncode"] == 1 for row in metrics)
    assert {row["child_profile"] for row in metrics} == {
        executed[0]["child_profile"]}
    stats = pstats.Stats(executed[0]["child_profile"])
    assert any(name == "test_passes" and file.endswith("sample_isolated.py")
               for file, line, name in stats.stats)
    reports = [json.loads(line) for path in root.glob("*.jsonl")
               for line in path.read_text().splitlines()]
    phases = [row for row in reports if row["when"] != "collect"]
    assert all("duration" in row for row in phases)
    for row in metrics:
        assert set(row["child_phase_s"]) == {"setup", "call", "teardown"}
        for phase in row["child_phase_s"]:
            assert row["child_phase_s"][phase] == pytest.approx(sum(
                report["duration"] for report in phases
                if report["when"] == phase))
        assert row["child_unattributed_s"] == pytest.approx(
            row["child_elapsed_s"] - sum(row["child_phase_s"].values()))
        assert row["parent_elapsed_s"] >= row["lock_wait_s"] >= 0


def test_disabled_measurement_preserves_reports_without_artifacts(tmp_path):
    _session(tmp_path, measure=False)
    root = tmp_path / "base" / "own-process"
    assert not list(root.glob("*.measurement.json"))
    assert not list(root.glob("*.child-measurement.json"))
    assert not list(root.glob("*.pstats"))
    reports = [json.loads(line) for path in root.glob("*.jsonl")
               for line in path.read_text().splitlines()]
    assert all("duration" not in row for row in reports)


def test_collection_skip_preserves_reason_without_phase_duration(monkeypatch):
    import conftest

    monkeypatch.setenv("PQ_OWN_PROCESS_MEASURE", "1")
    report = pytest.CollectReport(
        nodeid="sample.py", outcome="skipped",
        longrepr=("sample.py", 1, "Skipped: child collection evidence"), result=[])
    record = conftest._own_process_record(report)
    assert record["when"] == "collect" and record["outcome"] == "skipped"
    assert record["reason"] == "child collection evidence"
    assert "duration" not in record


@pytest.mark.parametrize("workers", [0, 2], ids=["serial", "xdist"])
def test_child_only_line_has_its_test_coverage_context(tmp_path, workers):
    coverage = pytest.importorskip("coverage")
    pytest.importorskip("pytest_cov")
    if workers:
        pytest.importorskip("xdist")
    parent = tmp_path / "parent.coverage"
    _session(tmp_path, workers=workers, coverage_file=parent)
    files = list((tmp_path / "base" / "own-process").glob("*.coverage"))
    assert len(files) == 1, "isolated child coverage must be retained separately"
    data = coverage.CoverageData(basename=str(files[0]))
    data.read()
    sample = ROOT / ISOLATED
    function = next(node for node in ast.parse(sample.read_text()).body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "test_passes")
    contexts = data.contexts_by_lineno(str(sample.resolve()))
    assert f"{ISOLATED}::test_passes|run" in contexts[function.body[0].lineno]
    combined = coverage.Coverage(data_file=str(tmp_path / "combined.coverage"))
    combined.combine(data_paths=[str(parent), str(files[0])], keep=True, strict=True)
    combined.save()
    assert f"{ISOLATED}::test_passes|run" in combined.get_data().contexts_by_lineno(
        str(sample.resolve()))[function.body[0].lineno]
    assert parent.is_file() and files[0].is_file()


@pytest.mark.parametrize("sources,disabled,expected", [
    (["prismaquant", "tools"], False, ["--cov=prismaquant", "--cov=tools"]),
    (None, False, ["--cov="]),
    ([], False, []),
    (["prismaquant"], True, []),
])
def test_child_coverage_arguments_preserve_selection(tmp_path, sources, disabled,
                                                    expected):
    import conftest

    option = SimpleNamespace(cov_source=sources, no_cov=disabled,
                             cov_config="custom.coveragerc", cov_branch=True,
                             cov_context="test")
    launcher, args, env = conftest._own_process_measure_args(
        SimpleNamespace(option=option), tmp_path, "child")
    assert launcher == ["-m", "tests._own_process_profile",
                        str(tmp_path / "child.pstats")]
    assert [arg for arg in args if arg.startswith("--cov=")] == expected
    if expected:
        assert args[:2] == ["-p", "pytest_cov"]
        assert "--cov-config=custom.coveragerc" in args
        assert "--cov-branch" in args and "--cov-context=test" in args
        assert "--cov-report=" in args and "--cov-fail-under=0" in args
        assert env == {"COVERAGE_FILE": str(tmp_path / "child.coverage")}
    else:
        assert args == [] and env == {}


def test_concurrent_sessions_keep_independent_artifacts(tmp_path):
    roots = [tmp_path / name for name in ("one", "two")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_session, roots))
    profiles = []
    for root in roots:
        rows = list((root / "base" / "own-process").glob("*.measurement.json"))
        assert len(rows) == 1
        record = json.loads(rows[0].read_text())
        assert record["executed_child"] is True
        profile = record["child_profile"]
        assert any(name == "test_passes" for _, _, name in pstats.Stats(profile).stats)
        profiles.append(profile)
    assert profiles[0] != profiles[1]
