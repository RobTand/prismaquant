"""G3 on the campaign controller. Four cores, 8 GiB, CPU arrays and a virtual Flux broker."""
import json
from pathlib import Path

import pytest

from prismaquant import dag_flux_backend as adapter, dag_telemetry as tel, g3_dag as dag, g3_dag_workers, g3_v2
from prismaquant import pact_campaign_reconcile as controller
from tests.dag_fixtures.dag_kernel import eligibility, held, trixie
from tests.dag_fixtures.g3_quality_replay import g3_comparison_case  # noqa: F401
from tests.dag_fixtures.g3_v2 import bind, make_retained_configuration, put
from tests.dag_fixtures.virtual_flux_broker import VirtualFluxBroker


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "require_share", lambda _p: None)
    return VirtualFluxBroker(tmp_path, monkeypatch, run_stage=g3_dag_workers.execute_g3)


RESOURCES = dict(cores=4, memory_gib=8, walltime_s=600)


def read(path):
    return json.loads(Path(path).read_bytes())


def campaign(root, broker, doc, **options):
    spec = root / "campaign.json"
    put(spec, dict(schema=dag.SCHEMA, execution=dict(python="/usr/bin/python3", resources=RESOURCES)) | doc)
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
    (dict(execution=dict(image="unused")), "setting"), (dict(execution=dict(kernel="unused")), "setting"),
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
    monkeypatch.delattr(g3_v2, "join_g3")
    refused = campaign(tmp_path, broker, doc)
    assert refused["exit_code"] == 2 and refused["first_unmet"] == "g3_preflight[one]"
    assert read(tmp_path / "out" / tel.SUMMARY_FILE)["failed"]


@pytest.mark.parametrize("missing", RESOURCES)
def test_measurements_need_explicit_resources(tmp_path, broker, doc, missing):
    resources = RESOURCES.copy()
    del resources[missing]
    doc["execution"] = dict(python="/usr/bin/python3", resources=resources)
    with pytest.raises(ValueError, match=missing):
        campaign(tmp_path, broker, doc, dry_run=True)
    doc["arms"]["one"].update(resources={missing: RESOURCES[missing]}, shards=2)
    nodes = campaign(tmp_path, broker, doc, dry_run=True)["nodes"]
    for name in ("g3_shard[one.0]", "g3_shard[one.1]", "g3_measure[one]"):
        assert RESOURCES.items() <= nodes[name]["resources"].items()


def test_failed_criteria_preserve_the_measurement(tmp_path, broker, doc):
    from prismaquant.quality_stage import verify_result

    config = read(doc["arms"]["one"]["path"])
    config["criteria"] = [dict(metric="mean_kl", op="le", threshold=0)]
    pin = doc["arms"]["one"] = put(tmp_path / "strict", config)
    status = campaign(tmp_path, broker, doc)
    assert status["exit_code"] == 2 and status["first_unmet"] == "g3_measure[one]"
    attempt = status["attempts"]["g3_measure[one]"]
    directory = tmp_path / "out/objects" / attempt["key"] / str(attempt["attempt"])
    row = read(directory / "result/result.json")
    assert row["gate"]["status"] == "failed" and row["measurement"]["metrics"]["mean_kl"] > 0
    assert verify_result(row, config, config_sha256=pin["sha256"]) == row["gate"]
    assert len(row["artifacts"]) == 2 and all(a == bind(Path(a["path"])) for a in row["artifacts"])
    assert not (directory / "completion.json").exists()


@pytest.mark.parametrize("count", [2, 12, 25])
def test_shards_match_serial(tmp_path, broker, g3_comparison_case, count):
    paths, names, _ = g3_comparison_case
    pin = bind(paths[0].parent / "pick-config.json")
    arms = dict(serial=dict(pin, shards=1), split=dict(pin, shards=count))
    status = campaign(tmp_path, broker, dict(arms=arms))
    telemetry(tmp_path, status)
    assert status["nodes"]["g3_measure[split]"]["after"] == tuple(f"g3_shard[split.{i}]" for i in range(count))
    serial, split = [read(result(tmp_path, status, f"g3_measure[{arm}]")) for arm in arms]
    assert split["population"]["window_ids"] == names
    assert split["population"]["per_window"] == serial["population"]["per_window"]
    assert split["measurement"]["metrics"] == serial["measurement"]["metrics"]
    assert split["identity"] == serial["identity"]
    assert len(split["artifacts"]) == 2
    for a, b in zip(split["artifacts"], serial["artifacts"], strict=True):
        assert bind(Path(a["path"]))["sha256"] == a["sha256"] == b["sha256"] == bind(Path(b["path"]))["sha256"]


def test_gpu_shards_fill_both_admitted_hosts(tmp_path, broker, doc, monkeypatch):
    ref = doc["arms"]["one"]
    pin = put(tmp_path / "gpu", dict(read(ref["path"]), device="cuda"))
    doc["arms"] = dict(one=dict(pin, shards=2), serial=pin)
    extra = trixie(tmp_path, qualifications=dict(probe=held(tmp_path, numeric_class="sm_121")))
    doc["execution"] = dict(python="/usr/bin/python3", resources=RESOURCES, host_eligibility=eligibility(tmp_path, extra))
    preview = campaign(tmp_path, broker, doc, dry_run=True)
    assert set(preview["nodes"]["g3_measure[one]"]["resources"]["eligible_hosts"]) == {"sparky", "sparklina"}
    # The virtual broker schedules CUDA jobs. Only the tensor device changes for the CPU fixture.
    prepare = g3_v2.prepare_g3
    monkeypatch.setattr(g3_v2, "prepare_g3", lambda config, **kw: prepare(dict(config, device="cpu"), **kw))
    status = campaign(tmp_path, broker, doc)
    events = telemetry(tmp_path, status)
    scheduled = [job for job in broker.jobs.values() if "g3_shard" in job["args"]]
    assert {j["host"] for j in scheduled} == {"sparky", "sparklina"} and len({j["start"] for j in scheduled}) == 1
    work = {e["node"]: e["tokens"] for e in events if e["event"] == "hardware"}
    assert work == {"g3_shard[one.0]": 4, "g3_shard[one.1]": 4, "g3_measure[one]": 8, "g3_measure[serial]": 8}
    assert status["nodes"]["g3_measure[one]"]["resources"]["gpus"] == 1
