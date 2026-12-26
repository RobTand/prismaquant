"""G3 on the campaign controller. Four cores, 8 GiB, CPU arrays and a virtual Flux broker."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest

from prismaquant import dag_flux_backend as adapter, dag_telemetry as tel, g3_dag as dag, g3_v2
from prismaquant import pact_campaign_reconcile as controller
from tests.staged_native_fixtures import fixture
from tests.test_g3_quality_replay import g3_comparison_case  # noqa: F401
from tests.test_g3_v2 import bind, make_retained_configuration, put
from tests.test_pqx_dsv41_dag import broker  # noqa: F401


def read(path):
    return json.loads(Path(path).read_bytes())


def campaign(root, broker, doc, **options):
    spec = root / "campaign.json"
    put(spec, dict(schema=dag.SCHEMA, execution=dict(python="/usr/bin/python3")) | doc)
    records = root / "records"
    backend = adapter.FluxBackend(Path(broker.source["checkout"]), records)
    return controller.run_campaign(spec, root / "out", backend=backend, ledger=root / "ledger",
                                   records=records, **options)


def result(root, status, name):
    attempt = status["attempts"][name]
    return Path(read(attempt["pin"]["path"])["outputs"]["result"]["path"])


def telemetry(root, status):
    assert status["exit_code"] == 0, status["attempts"]
    assert controller.campaign_status(root / "out")["target"] == status["target"]
    events, bad = tel.read_events(root / "out" / tel.EVENTS_FILE)
    summary = read(root / "out" / tel.SUMMARY_FILE)
    assert bad == 0 and summary["reason"] == "campaign ended" and not summary["failed"]
    for name in status["nodes"]:
        assert {"completed", "compute_start", "verify_end"} <= {e["event"] for e in events if e.get("node") == name}
    return events


@pytest.fixture
def doc(tmp_path):
    return dict(arms=dict(one=put(tmp_path / "config", make_retained_configuration(tmp_path))))


@pytest.mark.parametrize("change,reason", [
    (dict(schema="other"), "unknown campaign"), (dict(other=1), "section"),
    (dict(execution=dict(telemetry=False)), "setting"), (dict(mode="other"), "mode"),
    (dict(comparisons=dict(delta=dict(pick="one", baseline="absent"))), "comparison"),
])
def test_wrong_recipe(tmp_path, broker, doc, change, reason):
    with pytest.raises(ValueError, match=reason):
        campaign(tmp_path, broker, doc | change, dry_run=True)


@pytest.mark.parametrize("change", [dict(shards=0), dict(shards=True), dict(shards=1.5),
                                     dict(sha256="a" * 64), dict(sha256="bad"), dict(extra=True)])
def test_wrong_arm(tmp_path, broker, doc, change):
    doc["arms"]["one"].update(change)
    with pytest.raises(ValueError):
        campaign(tmp_path, broker, doc, dry_run=True)


def test_duplicate_arms_and_unknown_target(tmp_path, broker, doc):
    spec = tmp_path / "bad.json"
    spec.write_text('{"schema":"prismaquant.g3_campaign.v1","arms":{"a":{},"a":{}}}')
    with pytest.raises(ValueError, match="duplicate field a"):
        controller._family(spec, None)
    with pytest.raises(ValueError, match="not a target"):
        campaign(tmp_path, broker, doc, until="unknown")
    with pytest.raises(ValueError, match="needs comparisons"):
        campaign(tmp_path, broker, doc, until="g3_compare")


def test_paired_measurements_and_target_previews(tmp_path, broker, g3_comparison_case):
    paths, names, _ = g3_comparison_case
    arms = {label: bind(paths[0].parent / f"{label}-config.json") for label in ("pick", "baseline")}
    doc = dict(arms=arms, comparisons=dict(delta=dict(pick="pick", baseline="baseline")))
    expected = set()
    for target in dag.TARGETS:
        preview = campaign(tmp_path, broker, doc, until=target, dry_run=True)
        expected.update({target, *(f"{target}[{n}]" for n in (arms if target != "g3_compare" else ["delta"]))})
        assert set(preview["missing"]) == expected and not broker.jobs
    status = campaign(tmp_path, broker, doc)
    telemetry(tmp_path, status)
    assert status["nodes"]["g3_measure[pick]"]["after"] == ("g3_preflight[pick]",)
    manifest = read(result(tmp_path, status, "g3_measure"))
    for label, original in zip(arms, paths, strict=True):
        measured = result(tmp_path, status, f"g3_measure[{label}]")
        assert manifest["results"][label] == bind(measured)
        for observed, reference in zip(read(measured)["artifacts"], read(original)["artifacts"], strict=True):
            assert observed == bind(Path(observed["path"])) and observed["sha256"] == reference["sha256"]
    report = read(result(tmp_path, status, "g3_compare[delta]"))["report"]
    assert [row["window_id"] for row in report["per_window"]] == names
    assert all((-1) ** i * row["delta_kl"] > 0 for i, row in enumerate(report["per_window"]))
    assert read(result(tmp_path, status, "g3_compare"))["results"]["delta"] == bind(result(tmp_path, status, "g3_compare[delta]"))
    assert not campaign(tmp_path, broker, doc, dry_run=True)["missing"]
    array = Path(read(measured)["artifacts"][0]["path"])
    array.write_bytes(bytes(array.stat().st_size))
    with pytest.raises(ValueError, match="tree changed"):
        campaign(tmp_path, broker, doc, dry_run=True)


def test_missing_runner(tmp_path, monkeypatch, broker, doc):
    doc["arms"]["one"]["shards"] = 2
    monkeypatch.delattr(g3_v2, "join_g3", raising=False)
    refused = campaign(tmp_path, broker, doc)
    assert refused["exit_code"] == 2 and refused["first_unmet"] == "g3_preflight[one]"
    assert read(tmp_path / "out" / tel.SUMMARY_FILE)["failed"]


def test_shard_join(tmp_path, monkeypatch, broker, doc):
    doc["arms"]["one"]["shards"] = 2
    original = g3_v2.measure_g3

    def measure(config, output, *, shard):
        index, count = shard
        assert count == 2
        return dict(binding=dict(config=config), units=[[f"w{index}", index]])

    def join(config, output, shards):
        assert [s["units"] for s in shards] == [[["w0", 0]], [["w1", 1]]]
        assert all(s["binding"]["config"] == config for s in shards)
        return original(config, output)

    monkeypatch.setattr(g3_v2, "measure_g3", measure)
    monkeypatch.setattr(g3_v2, "join_g3", join, raising=False)
    status = campaign(tmp_path, broker, doc)
    telemetry(tmp_path, status)
    assert status["nodes"]["g3_measure[one]"]["after"] == ("g3_shard[one.0]", "g3_shard[one.1]")
    row = read(result(tmp_path, status, "g3_measure[one]"))
    assert np.load(row["artifacts"][0]["path"]).shape == (2, 4)


def harness(root):
    _, _, binding, plan = fixture(root)
    job = dict(staged_launch=put(root / "binding", binding), read_plan=str(plan),
               read_plan_sha256=bind(plan)["sha256"], launch_args=["--reader-smoke", "{}"],
               resources=dict(cores=2, memory_gib=4, walltime_s=600, placement="host:dl380g10"))
    return dict(mode="staged_harness", harness=dict(smoke=job))


def test_harness_checks_ownership_before_dispatch(tmp_path, broker):
    doc = harness(tmp_path)
    job = doc["harness"]["smoke"]
    with pytest.raises(ValueError, match="pilot"):
        campaign(tmp_path, broker, dict(doc, harness=dict(smoke=dict(job, launch_args=["--pilot"]))))
    for option in (["--run-tag=../../other"], ["--arm=../other"], ["--output-root=/tmp"]):
        with pytest.raises(ValueError):
            campaign(tmp_path, broker, dict(doc, harness=dict(smoke=dict(job, launch_args=job["launch_args"] + option))))
    with pytest.raises(ValueError, match="read plan"):
        campaign(tmp_path, broker, dict(doc, harness=dict(smoke=dict(job, read_plan_sha256="0" * 64))))
    job["staged_launch"] = put(tmp_path / "bad", dict(read(tmp_path / "binding"), allowed_tiers="ram"))
    with pytest.raises(ValueError, match="staged launch"):
        campaign(tmp_path, broker, doc)
    assert not broker.jobs


def test_worker_resolves_both_harness_scripts_under_safe_path(tmp_path, monkeypatch, capfd):
    """A v1 read contract is valid for staging. The G3 application needs a separate v2 plan."""
    tool = runpy.run_path(str(Path(controller.__file__).resolve().parents[1] / "tools/pact_host_stage.py"))
    monkeypatch.setitem(tool["_spec"], "pinned_tessera_mount", lambda *_: dict(source=str(tmp_path)))
    (tmp_path / "tessera").mkdir()
    (tmp_path / "tessera/__init__.py").touch()
    _, env = tool["host_stage_command"]("run", ["--worker", "g3_harness", "request", "digest", "1"],
                                       environ={}, executable=sys.executable)
    assert env["PYTHONSAFEPATH"] == "1"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(subprocess.CalledProcessError):
        dag._run_harness(harness(tmp_path)["harness"]["smoke"], tmp_path / "output")
    assert "the G3 read plan schema or phases are unsupported" in capfd.readouterr().out


def test_harness_uses_the_staged_wrapper_and_resumes(tmp_path, monkeypatch, broker):
    doc = harness(tmp_path)
    calls = []
    script = "/checkout/tools/g3job/g3_progress_launch.py"
    monkeypatch.setenv("G3_PROGRESS_LAUNCH", script)

    def run(args, *, check):
        calls.append(args)
        assert check and args[2:4] == ["-m", "prismaquant.staged_launch"]
        assert json.loads(args[4]) == read(tmp_path / "binding")
        assert args[6:11] == ["-s", script, "--reader-smoke", "{}", "--output-root"]
        job = doc["harness"]["smoke"]
        assert args[12:] == ["--read-plan", job["read_plan"], "--read-plan-sha256", job["read_plan_sha256"]]
        (Path(args[11]) / "semantic-progress.jsonl").write_text('{"phase":"smoke","units_completed":1}\n')

    monkeypatch.setattr(dag, "subprocess", type("Process", (), dict(run=staticmethod(run))))
    status = campaign(tmp_path, broker, doc)
    telemetry(tmp_path, status)
    assert read(result(tmp_path, status, "g3_measure"))["results"]["smoke"] == bind(result(tmp_path, status, "g3_harness[smoke]"))
    assert campaign(tmp_path, broker, doc)["exit_code"] == 0 and len(calls) == 1


def test_gpu_shards_fill_both_admitted_hosts(tmp_path, broker, doc, monkeypatch):
    ref = doc["arms"]["one"]
    doc["arms"]["one"] = dict(put(tmp_path / "gpu", dict(read(ref["path"]), device="cuda")), shards=2)
    doc["execution"] = dict(python="/usr/bin/python3", eligible_hosts=["sparky", "sparklina"])
    original = g3_v2.measure_g3
    monkeypatch.setattr(g3_v2, "measure_g3", lambda config, output, *, shard: dict(units=[[shard[0], {}]]))
    monkeypatch.setattr(g3_v2, "join_g3", lambda config, output, shards: original(dict(config, device="cpu"), output), raising=False)
    status = campaign(tmp_path, broker, doc)
    events = telemetry(tmp_path, status)
    scheduled = [job for job in broker.jobs.values() if "g3_shard" in job["args"]]
    assert {j["host"] for j in scheduled} == {"sparky", "sparklina"} and len({j["start"] for j in scheduled}) == 1
    hardware = [e for e in events if e["event"] == "hardware" and e["node"].startswith("g3_shard[")]
    assert [e["units"] for e in hardware] == [1, 1]
    assert status["nodes"]["g3_measure[one]"]["resources"]["gpus"] == 1
