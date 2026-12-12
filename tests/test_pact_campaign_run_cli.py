"""One CPU worker. These campaign fixtures use less than 32 MiB of data."""

from hashlib import sha256
import json

import pytest

from prismaquant import pact_campaign, dag_flux_backend


def recipe(root):
    def pinned(name, doc):
        data = json.dumps(doc).encode()
        (root / name).write_bytes(data)
        return dict(path=name, sha256=sha256(data).hexdigest())

    (root / "model").mkdir()
    (root / "model/config.json").write_bytes(b"{}")
    sections = dict(plan=dict(model="model", tensor_parallel=1),
                    draw=dict(fit_ids=pinned("ids", [1, 2])),
                    measurement=dict(canary="uniform", arms=dict(
                        uniform=dict(layout="uniform", pattern=[0], run_length=1))),
                    cases=dict(cases=dict(mixed=dict(objective="workload_ms"))),
                    selection=dict(controls=["uniform"]), package=dict(flagship="mixed"),
                    execution=dict(resources=dict(output_bytes=1, filesystem=str(root))))
    spec = root / "recipe.json"
    spec.write_text(json.dumps(dict(schema="prismaquant.pact_campaign.v1", **{
        name: pinned(name, doc) for name, doc in sections.items()})))
    return str(spec), str(root / "out")


def test_dry_run_closes_dependencies_without_side_effects(tmp_path, monkeypatch, capsys):
    args = recipe(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(dag_flux_backend, "FluxBackend", lambda *a: pytest.fail("opened backend"))
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["target"] == "verify" and plan["deferred"]
    assert pact_campaign.main(["run", *args, "--until", "report", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["targets"] == ["plan", "capture", "wire", "stage1", "canary", "stage2", "price", "solve", "report"]
    assert plan["missing"][0] == "plan"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    (tmp_path / "ids").write_bytes(b"wrong")
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 2
    assert "SHA-256" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_saved_status_and_replay_need_no_live_job_or_local_ledger(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from types import SimpleNamespace

    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_protocol import JobState, JobStatus
    from prismaquant.dag_protocol import SubmissionRecord

    spec, out = recipe(tmp_path)
    db = tmp_path / "ledger"
    backend = SimpleNamespace(jobs={}, records={}, reconcile=lambda key: backend.records.get(key),
                              poll=lambda ids: backend.jobs, reclaim_expired_leases=lambda **kw: None)
    records = tmp_path / "domain"

    def make_plan(spec, base, output):
        (output / "topology.json").write_bytes(b'{"blocks":["A"]}')
        (output / "plan_inputs.json").write_text(json.dumps(dict(
            model=spec["model"], tensor_parallel=1, config_sha256=sha256(b"{}").hexdigest(),
            topology_sha256=sha256(b'{"blocks":["A"]}').hexdigest())))

    def submit(job, *, after):
        assert not after and not backend.jobs
        record = SubmissionRecord(job.node_key, "plan-id")
        backend.records[job.node_key] = record
        monkeypatch.setenv("OUT", str(records / job.node_key / str(job.attempt)))
        assert pact_campaign.main(list(job.argv[4:])) == 0
        backend.jobs[record.submission_id] = JobStatus(JobState.SUCCEEDED)
        return record

    monkeypatch.setitem(vars(pact_campaign), "build_campaign_plan", make_plan)
    backend.submit = submit
    monkeypatch.setattr(controller, "time", SimpleNamespace(time=lambda: 33, sleep=lambda _: None))
    kwargs = dict(backend=backend, ledger=db, records=records, until="plan")
    first = controller.run_campaign(spec, out, **kwargs)
    assert first["exit_code"] == 0 and first["first_unmet"] is None
    attempt = first["attempts"]["plan"]
    assert attempt["logs"] == [str(records / attempt["key"] / "1" / stream) for stream in ("stdout", "stderr")]
    db.unlink()
    backend.records.clear()
    monkeypatch.setattr(backend, "poll", lambda ids: pytest.fail("queried prior attempt"))
    assert pact_campaign.main(["status", out]) == 0
    assert json.loads(capsys.readouterr().out)["observed_at"] == 33 and not db.exists()
    assert controller.run_campaign(spec, out, dry_run=True, until="plan")["missing"] == []
    assert not db.exists()
    assert controller.run_campaign(spec, out, **kwargs)["exit_code"] == 0
    assert len(backend.jobs) == 1
    root = Path(out) / "objects" / attempt["key"] / "1/result"
    (root / "topology.json").unlink()
    assert pact_campaign.main(["run", spec, out, "--dry-run", "--until", "plan"]) == 2
    assert "output tree changed" in capsys.readouterr().out
    changed = controller.run_campaign(spec, out, **kwargs)
    assert changed["exit_code"] == 2 and changed["first_unmet"] == "plan"
    assert len(backend.jobs) == 1


@pytest.mark.parametrize("held", [False, True])
def test_actual_per_case_binding_refuses_prefill_without_changing_decode(tmp_path, held):
    from dataclasses import asdict
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.dag_reconciler import CampaignStatus
    from tests.pact_v2_fixtures import BLEND, P, build_menu_case, pin, price

    menu = build_menu_case(tmp_path)
    if held:
        next(row for row in menu.wire["checkpoint_rows"] if row["phase"] == P)["price"] = price(0, hold=True)
    else:
        edges = menu.wire["boundary_rows"]
        edges.remove(next(row for row in edges if row["phase"] == P))
    data = menu.inputs()
    decode = dict(workload=asdict(data["workload"]), objective="decode_ms", caps=asdict(data["caps"]))
    mix = dict(decode, objective="workload_ms", workload=asdict(BLEND))
    spec = dict(scope=asdict(pin(tmp_path, "scope", data["expected_scope"])),
                receipt=asdict(data["receipt"]), schedule=asdict(data["schedule"]), cases=dict(decode=decode, mix=mix))
    missing = controller.coverage(spec)
    assert missing.keys() == {"mix"} and missing["mix"]["objective"] == "workload_ms"
    why, = missing["mix"]["errors"]
    assert (f"{P} active_set" in why and "hold" in why) if held else (f"{P} edge" in why and "missing" in why)
    result = controller.campaign_snapshot(dict(nodes=["solve"]), CampaignStatus(coverage=missing), tmp_path)
    assert result["exit_code"] == 5 and result["reason"] == "INSUFFICIENT_COVERAGE"
    assert controller.coverage(dict(spec, cases=dict(decode=decode))) == {}


def test_canary_cannot_substitute_for_full_receipt_even_with_the_same_roster(tmp_path):
    from prismaquant.pact_campaign_reconcile import accept

    arms = {"base": {"purpose": "canary"}}
    (tmp_path / "protocol.json").write_text(json.dumps(dict(arms=arms)))
    with pytest.raises(ValueError, match="purpose"):
        accept("stage2", dict(arms=arms), tmp_path)


def test_replay_retains_exact_decimal_and_never_enters_controller(tmp_path, monkeypatch):
    spec = tmp_path / "replay.json"
    decimal = "0.10000000000000000000001"
    spec.write_text('{"solve":{"cases":{"test":{"balanced_selection":{"p":' + decimal + '}}}}}')
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    monkeypatch.setattr(pact_campaign, "replay_campaign", lambda spec, base, output:
                        (output / "exact").write_text(spec["solve"]["cases"]["test"]["balanced_selection"]["p"]))
    out = tmp_path / "historical"
    pact_campaign.main(["replay", str(spec), str(out)])
    assert (out / "exact").read_text() == decimal


def test_tree_recovery_and_contested_install_never_replace_winner(tmp_path):
    from prismaquant.artifact_store import ArtifactStore, artifact_tree_sha256
    from prismaquant.io_buffers import rename_new_at
    store = ArtifactStore(tmp_path)
    stage = tmp_path / "stage"
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"first")
    expected = artifact_tree_sha256(stage)
    winner = store.install(stage, "result", expected, rename_new_at=rename_new_at)
    assert store.install(stage, "result", expected, rename_new_at=rename_new_at) == winner
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"other")
    with pytest.raises(ValueError, match="conflicting"):
        store.install(stage, "result", artifact_tree_sha256(stage), rename_new_at=rename_new_at)
    assert (winner / "inner/pin").read_bytes() == b"first"
    assert (stage / "inner/pin").read_bytes() == b"other"
    (winner / "inner/pin").unlink()
    with pytest.raises(ValueError, match="conflicting"):
        store.install(tmp_path / "gone", "result", expected, rename_new_at=rename_new_at)
    (stage / "loop").symlink_to(stage)
    with pytest.raises(ValueError, match="regular"):
        artifact_tree_sha256(stage)
